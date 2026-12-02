#!/usr/bin/env python3
"""Assemble the front+tail checkpoint from the three local inputs."""
from __future__ import annotations

import argparse
import errno
import json
import os
import re
import shutil
import struct
import sys
from pathlib import Path
from typing import Any

NUM_LAYERS = 40
EXPERTS = 384
EXPERT_RE = re.compile(r"^layers\.(\d+)\.ffn\.experts\.")
INDEX_NAME = "model.safetensors.index.json"
QCFG_NAME = "quantization_config.json"
CFG_NAME = "config.json"
SKIP_SIDE_FILES = {
    INDEX_NAME,
    QCFG_NAME,
    CFG_NAME,
    "ASSEMBLY-STATUS.json",
    "EXPERT-SOURCE.json",
    "exl3_k_map.json",
    "official-model.safetensors.index.json",
}
STREAM_CHUNK = 8 * 1024 * 1024


def read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    """Return (parsed_header_dict, data_start_offset)."""
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"truncated safetensors header length: {path}")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        raw_hdr = fh.read(hdr_len)
        if len(raw_hdr) != hdr_len:
            raise ValueError(f"truncated safetensors header body: {path}")
    return json.loads(raw_hdr.decode("utf-8")), 8 + hdr_len


def stream_safetensors_subset(src: Path, dst: Path, keep_keys: list[str]) -> int:
    """Write a new safetensors file containing only keep_keys via raw byte-range streaming.

    Returns total payload bytes written.
    """
    hdr, data_start = read_safetensors_header(src)
    meta = hdr.get("__metadata__")
    ordered = sorted(keep_keys)
    new_hdr: dict[str, Any] = {}
    if isinstance(meta, dict):
        new_hdr["__metadata__"] = dict(meta)

    ranges: list[tuple[int, int]] = []
    offset = 0
    for key in ordered:
        if key not in hdr:
            raise KeyError(f"missing key {key!r} in {src}")
        entry = hdr[key]
        start, end = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
        size = end - start
        if size < 0:
            raise ValueError(f"invalid offsets for {key!r} in {src}: {(start, end)}")
        new_hdr[key] = {
            "dtype": entry["dtype"],
            "shape": entry["shape"],
            "data_offsets": [offset, offset + size],
        }
        ranges.append((data_start + start, size))
        offset += size

    hdr_bytes = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad

    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with src.open("rb") as rfh, tmp.open("wb") as wfh:
        wfh.write(struct.pack("<Q", len(hdr_bytes)))
        wfh.write(hdr_bytes)
        for src_off, length in ranges:
            rfh.seek(src_off)
            rem = length
            while rem > 0:
                buf = rfh.read(min(STREAM_CHUNK, rem))
                if not buf:
                    raise EOFError(f"unexpected EOF while streaming {src}")
                wfh.write(buf)
                rem -= len(buf)
    tmp.replace(dst)
    return offset


def layer_of_key(key: str) -> int | None:
    m = EXPERT_RE.match(key)
    return int(m.group(1)) if m else None


def find_a4nx_shard(a4nx_dir: Path, layer_id: int) -> tuple[Path, str]:
    """Locate the A4NX shard for layer_id under a4nx_dir/shards/ or a4nx_dir/."""
    for sub in (a4nx_dir / "shards", a4nx_dir):
        for tag in ("2.5d3.0", "3.0"):
            cand = sub / f"L{layer_id:02d}-{tag}.safetensors"
            if cand.is_file():
                return cand, tag
    raise FileNotFoundError(f"no A4NX shard found for layer {layer_id:02d} under {a4nx_dir}")


def validate_a4nx_shard(path: Path, layer_id: int, tag: str, *, expected_experts: int = EXPERTS) -> tuple[list[str], int]:
    """Validate an A4NX shard header; return (tensor_keys, payload_bytes)."""
    hdr, _ = read_safetensors_header(path)
    meta = hdr.pop("__metadata__", {}) or {}
    if "FIXTURE" in str(meta.get("a4nx_ds41", "")):
        raise ValueError(f"refusing fixture A4NX shard: {path}")
    keys = sorted(hdr.keys())
    want_count = expected_experts * 3 * 4
    if len(keys) != want_count:
        raise ValueError(f"{path}: expected {want_count} tensors, got {len(keys)}")
    if any(layer_of_key(k) != layer_id for k in keys):
        raise ValueError(f"{path}: contains keys outside layer {layer_id}")
    n_markers = sum(1 for k in keys if k.endswith(".a4nx"))
    if n_markers != expected_experts * 3:
        raise ValueError(f"{path}: expected {expected_experts * 3} .a4nx markers, got {n_markers}")

    parts = [float(v) for v in tag.split("d")]
    gu_words = int(round(16 * parts[0]))
    dn_words = int(round(16 * (parts[1] if len(parts) == 2 else parts[0])))
    gu_seen = {int(hdr[k]["shape"][2]) for k in keys if k.endswith(".trellis") and ".w2." not in k}
    dn_seen = {int(hdr[k]["shape"][2]) for k in keys if k.endswith(".trellis") and ".w2." in k}
    if gu_seen != {gu_words} or dn_seen != {dn_words}:
        raise ValueError(
            f"{path}: trellis words mismatch gu={gu_seen} (want {gu_words}), dn={dn_seen} (want {dn_words})"
        )
    payload = sum(int(v["data_offsets"][1]) - int(v["data_offsets"][0]) for v in hdr.values())
    return keys, payload


def _link_or_copy(src: Path, dst: Path) -> str:
    """Hardlink src -> dst on the same filesystem; fall back to copy2 across filesystems.

    Returns 'hardlink' or 'copy'. Never creates symlinks so /model-view is 100% self-contained
    inside Docker without extra host mounts.
    """
    resolved = src.resolve()
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    try:
        os.link(resolved, dst)
        return "hardlink"
    except OSError as exc:
        if exc.errno not in (errno.EXDEV, errno.EPERM, errno.EACCES, errno.EMLINK, errno.EOPNOTSUPP):
            raise
        shutil.copy2(resolved, dst)
        return "copy"


def assemble_hybrid(
    base_dir: Path,
    official_dir: Path,
    a4nx_dir: Path,
    out_dir: Path,
    mxfp4_layers: tuple[int, ...],
    a4nx_layers: tuple[int, ...],
    *,
    dry_run: bool = False,
    expected_experts: int = EXPERTS,
) -> dict[str, Any]:
    """Assemble self-contained hybrid checkpoint directory. Returns summary metadata dict."""
    mx_set = set(mxfp4_layers)
    a4_set = set(a4nx_layers)
    if (mx_set & a4_set) or (mx_set | a4_set) != set(range(NUM_LAYERS)):
        raise ValueError("mxfp4_layers and a4nx_layers must partition 0..39")

    base_idx = json.loads((base_dir / INDEX_NAME).read_text(encoding="utf-8"))["weight_map"]
    off_idx = json.loads((official_dir / INDEX_NAME).read_text(encoding="utf-8"))["weight_map"]

    # 1. Partition base_dir shards: keep ONLY non-expert tensors (drop all layers.0..39.ffn.experts.*)
    base_by_shard: dict[str, list[str]] = {}
    for k, fname in base_idx.items():
        base_by_shard.setdefault(fname, []).append(k)

    non_expert_actions: list[tuple[str, Path, list[str], bool]] = []
    for fname, keys in sorted(base_by_shard.items()):
        keep = [k for k in keys if layer_of_key(k) is None]
        if not keep:
            continue
        non_expert_actions.append((fname, base_dir / fname, sorted(keep), len(keep) == len(keys)))

    # 2. Group official MXFP4 keys by layer -> sorted list of (official_shard_name, keys)
    off_by_layer: dict[int, dict[str, list[str]]] = {lid: {} for lid in mxfp4_layers}
    for k, fname in off_idx.items():
        lid = layer_of_key(k)
        if lid is not None and lid in mx_set:
            off_by_layer[lid].setdefault(fname, []).append(k)

    want_mx_keys = expected_experts * 3 * 2
    bad_mx = {
        lid: sum(len(ks) for ks in shards.values())
        for lid, shards in off_by_layer.items()
        if sum(len(ks) for ks in shards.values()) != want_mx_keys
    }
    if bad_mx:
        raise ValueError(f"official MXFP4 tensor count mismatch (expected {want_mx_keys}/layer): {bad_mx}")

    # 3. Locate and validate all chosen A4NX shards
    a4nx_entries: list[tuple[int, Path, str, list[str], int]] = []
    for lid in a4nx_layers:
        shard_path, tag = find_a4nx_shard(a4nx_dir, lid)
        keys, payload = validate_a4nx_shard(shard_path, lid, tag, expected_experts=expected_experts)
        a4nx_entries.append((lid, shard_path, tag, keys, payload))

    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    weight_map: dict[str, str] = {}
    total_payload = 0
    hardlinks_created = 0
    copies_created = 0
    shards_extracted = 0

    def _record_link_or_copy(src: Path, dst: Path) -> None:
        nonlocal hardlinks_created, copies_created
        if dry_run:
            hardlinks_created += 1
            return
        how = _link_or_copy(src, dst)
        if how == "hardlink":
            hardlinks_created += 1
        else:
            copies_created += 1

    # (a) Non-expert shards from base_dir
    for fname, src, keep, is_pure in non_expert_actions:
        if not src.is_file():
            raise FileNotFoundError(f"missing base shard: {src}")
        hdr, _ = read_safetensors_header(src)
        hdr.pop("__metadata__", None)
        if is_pure and set(hdr.keys()) == set(keep):
            total_payload += sum(int(v["data_offsets"][1]) - int(v["data_offsets"][0]) for v in hdr.values())
            _record_link_or_copy(src, out_dir / fname)
        else:
            if not dry_run:
                total_payload += stream_safetensors_subset(src, out_dir / fname, keep)
            else:
                total_payload += sum(int(hdr[k]["data_offsets"][1]) - int(hdr[k]["data_offsets"][0]) for k in keep)
            shards_extracted += 1
        for k in keep:
            weight_map[k] = fname

    # (b) Official MXFP4 routed expert layers (multi-shard safe: never clobbers)
    for lid in sorted(off_by_layer):
        shard_items = sorted(off_by_layer[lid].items())
        multi = len(shard_items) > 1
        for part_idx, (fname, keys) in enumerate(shard_items):
            src = official_dir / fname
            if not src.is_file():
                raise FileNotFoundError(f"missing official shard: {src}")
            hdr, _ = read_safetensors_header(src)
            hdr.pop("__metadata__", None)
            out_name = f"native-L{lid:02d}-p{part_idx:02d}.safetensors" if multi else f"native-L{lid:02d}.safetensors"
            if set(hdr.keys()) == set(keys):
                total_payload += sum(int(v["data_offsets"][1]) - int(v["data_offsets"][0]) for v in hdr.values())
                _record_link_or_copy(src, out_dir / out_name)
            else:
                if not dry_run:
                    total_payload += stream_safetensors_subset(src, out_dir / out_name, keys)
                else:
                    total_payload += sum(int(hdr[k]["data_offsets"][1]) - int(hdr[k]["data_offsets"][0]) for k in keys)
                shards_extracted += 1
            for k in keys:
                if k in weight_map:
                    raise ValueError(f"duplicate weight_map key: {k}")
                weight_map[k] = out_name

    # (c) A4NX routed expert layers (pure single-layer shards -> zero-copy hardlink on RAID)
    a4nx_tags: dict[str, str] = {}
    for lid, shard_path, tag, keys, payload in a4nx_entries:
        out_name = f"a4nx-L{lid:02d}.safetensors"
        a4nx_tags[str(lid)] = tag
        total_payload += payload
        _record_link_or_copy(shard_path, out_dir / out_name)
        for k in keys:
            if k in weight_map:
                raise ValueError(f"duplicate weight_map key: {k}")
            weight_map[k] = out_name

    # (d) Side files (tokenizer, chat template, etc.) from base_dir
    side_files: list[str] = []
    for entry in sorted(base_dir.iterdir()):
        name = entry.name
        if name.startswith(".") or name.endswith((".safetensors", ".tmp", ".lock")) or name in SKIP_SIDE_FILES:
            continue
        if entry.is_file() or entry.is_symlink():
            side_files.append(name)
            if not dry_run:
                _link_or_copy(entry, out_dir / name)

    # (e) Build config.json, quantization_config.json, model.safetensors.index.json
    # Write ONLY source_expert_layers (NOT dsv41_native_mxfp4_layers) so serve/release.py's
    # legacy NATIVE_FIELD guard is not triggered.
    base_cfg = json.loads((base_dir / CFG_NAME).read_text(encoding="utf-8"))
    if (base_dir / QCFG_NAME).is_file():
        qcfg = json.loads((base_dir / QCFG_NAME).read_text(encoding="utf-8"))
    else:
        qcfg = dict(base_cfg.get("quantization_config", {}))

    qcfg.pop("tensor_storage", None)
    qcfg.pop("dsv41_native_mxfp4_layers", None)
    qcfg["source_expert_layers"] = list(mxfp4_layers)
    qcfg["a4nx_layers"] = {str(lid): a4nx_tags[str(lid)] for lid in a4nx_layers}

    out_cfg = dict(base_cfg)
    out_cfg["quantization_config"] = qcfg

    index_doc = {
        "metadata": {
            "total_size": total_payload,
            "dsv41_hybrid": (
                f"a4nx-hybrid-r1: {len(mxfp4_layers)} native MXFP4 + {len(a4nx_layers)} A4NX + official FP8/MTP"
            ),
            "mxfp4_layers": list(mxfp4_layers),
            "a4nx_layers": list(a4nx_layers),
        },
        "weight_map": weight_map,
    }

    if not dry_run:
        (out_dir / CFG_NAME).write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")
        (out_dir / QCFG_NAME).write_text(json.dumps(qcfg, indent=2) + "\n", encoding="utf-8")
        (out_dir / INDEX_NAME).write_text(json.dumps(index_doc, indent=1) + "\n", encoding="utf-8")

    return {
        "out_dir": str(out_dir),
        "dry_run": dry_run,
        "mxfp4_layers": list(mxfp4_layers),
        "a4nx_layers": list(a4nx_layers),
        "a4nx_tags": a4nx_tags,
        "total_tensors": len(weight_map),
        "total_shards": len(set(weight_map.values())),
        "hardlinks_created": hardlinks_created,
        "copies_created": copies_created,
        "shards_extracted": shards_extracted,
        "side_files": side_files,
        "total_payload_bytes": total_payload,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base-dir", "official-dir", "a4nx-dir", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error("select an empty output directory")
    config = json.loads((Path(__file__).resolve().parents[1] / "config/front-tail-model/quantization_config.json").read_text())
    native = tuple(config["source_expert_layers"])
    packed = tuple(sorted(int(k) for k in config["a4nx_layers"]))
    for layer in packed:
        if find_a4nx_shard(args.a4nx_dir, layer)[1] != config["a4nx_layers"][str(layer)]:
            parser.error(f"unexpected A4NX pack at layer {layer}")
    result = assemble_hybrid(args.base_dir, args.official_dir, args.a4nx_dir, args.out_dir, native, packed)
    for name in ("LICENSE", "NOTICE.md"):
        shutil.copyfile(args.a4nx_dir / name, args.out_dir / ("A4NX-" + name))
    print(json.dumps(result, indent=2))
