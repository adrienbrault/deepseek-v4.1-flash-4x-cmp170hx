#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build the promoted model view from two pinned checkpoints."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/front-tail-model"
OFFICIAL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
OFFICIAL_REV = "1bae0e1088993b9b82de08f59de5be5a34e42170"
PACK = "Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB"
PACK_REV = "c58b32dc33dbc7051b3cfd2080f8cc7802c46603"
INDEX = "model.safetensors.index.json"
ROUTED = re.compile(r"layers\.(\d+)\.ffn\.experts\.")
TABLE = re.compile(r"layers\.(1|14)\.engram\.embed\.(weight|scale)$")
META = ("LICENSE", "config.json", INDEX, "tokenizer.json", "tokenizer_config.json")
# Engram remains in the original files outside the 88-shard model view.
ENGRAM = {
    "model-00047-of-00048.safetensors": (101535150936, "76a05106ece259be83d1bfea0dcb54f23377864ee60fd321690f35e6698a2af5"),
    "model-00048-of-00048.safetensors": (101537926640, "9dc51433e195bc78b5ad846b68643cc0351d3b174e5e4309222d3b7402c83afd"),
}
TOKENIZER = {
    "tokenizer.json": (6367257, "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"),
    "tokenizer_config.json": (801, "6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547"),
}
CHUNK = 8 << 20


def layer(key):
    match = ROUTED.match(key)
    if match and int(match[1]) < 40:
        return int(match[1])
    return None


class Source:
    def __init__(self, path, remote=False):
        self.path = path
        self.remote = remote

    @contextmanager
    def span(self, offset, size):
        if self.path.is_file():
            with self.path.open("rb") as f:
                f.seek(offset)
                yield f
        elif self.remote:
            end = offset + size - 1
            url = f"https://huggingface.co/{OFFICIAL}/resolve/{OFFICIAL_REV}/{self.path.name}?bytes={offset}-{end}"
            request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"})
            with urllib.request.urlopen(request, timeout=180) as response:
                if response.status != 206 or not re.fullmatch(
                    rf"bytes {offset}-{end}/[0-9]+", response.headers.get("Content-Range", "")
                ):
                    raise ValueError(f"{self.path.name}: server did not honor byte range {offset}-{end}")
                yield response
        else:
            raise FileNotFoundError(self.path)

    def header(self):
        with self.span(0, 8) as f:
            length, = struct.unpack("<Q", f.read(8))
        if not 0 < length <= 100_000_000:
            raise ValueError(f"invalid header length in {self.path}")
        with self.span(8, length) as f:
            data = f.read(length)
        if len(data) != length:
            raise EOFError(self.path)
        return json.loads(data), 8 + length


def copy_bytes(src, dst, size):
    while size:
        block = src.read(min(CHUNK, size))
        if not block:
            raise EOFError("truncated safetensors payload")
        dst.write(block)
        size -= len(block)


def extract(source, header, start, keys, dest, *, native=False):
    # The qualified native shards used lexical tensor order. The official
    # non-routed shards retained physical order, including metadata position.
    keys = sorted(keys) if native else sorted(keys, key=lambda k: header[k]["data_offsets"])
    target = {}
    if native and "__metadata__" in header:
        target["__metadata__"] = header["__metadata__"]
    offset = 0
    ranges = []
    for key in keys:
        v = header[key]
        a, b = v["data_offsets"]
        length = b - a
        if not 0 <= a <= b:
            raise ValueError(f"invalid offsets for {key}")
        target[key] = dict(dtype=v["dtype"], shape=v["shape"], data_offsets=[offset, offset + length])
        offset += length
        if ranges and ranges[-1][1] == a:
            ranges[-1][1] = b
        else:
            ranges.append([a, b])
    if not native and "__metadata__" in header:
        target["__metadata__"] = header["__metadata__"]
    raw = json.dumps(target, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with dest.open("xb") as output:
        output.write(struct.pack("<Q", len(raw)) + raw)
        for a, b in ranges:
            with source.span(start + a, b - a) as stream:
                copy_bytes(stream, output, b - a)
    return offset


def verified(path, row):
    if path.stat().st_size != row["bytes"]:
        raise ValueError(f"{path.name}: wrong size")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    if h.hexdigest() != row["sha256"]:
        raise ValueError(f"{path.name}: SHA-256 mismatch")


def assemble(official, pack, dest, remote_ranges):
    quant = json.loads((CONFIG / "quantization_config.json").read_text())
    hashes = {x["path"]: x for x in json.loads((CONFIG / "shards.json").read_text())}
    weights = json.loads((official / INDEX).read_text())["weight_map"]
    for name, (size, digest) in (ENGRAM | TOKENIZER).items():
        verified(official / name, {"bytes": size, "sha256": digest})
    grouped = defaultdict(list)
    for k, name in weights.items():
        if not re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", name):
            raise ValueError(f"unexpected shard name {name}")
        grouped[name].append(k)
    output = {}
    payload = 0

    def record(name, keys):
        verified(dest / name, hashes[name])
        for k in keys:
            if k in output:
                raise ValueError(f"duplicate output key {k}")
            output[k] = name
        print(f"Verified {name}", flush=True)

    for name, keys in sorted(grouped.items()):
        source = Source(official / name, remote_ranges)
        header, start = source.header()
        if set(header) - {"__metadata__"} != set(keys):
            raise ValueError(f"{name}: index/header mismatch")
        keep = [k for k in keys if layer(k) is None and not TABLE.fullmatch(k)]
        if keep:
            out = "official-" + name
            payload += extract(source, header, start, keep, dest / out)
            record(out, keep)
        for lid in sorted({layer(k) for k in keys} - {None}):
            if lid in quant["source_expert_layers"]:
                keep = [k for k in keys if layer(k) == lid]
                out = f"native-L{lid:02}.safetensors"
                payload += extract(source, header, start, keep, dest / out, native=True)
                record(out, keep)
    for lid, tag in quant["a4nx_layers"].items():
        name = f"a4nx-L{int(lid):02}.safetensors"
        src = pack / "shards" / f"L{int(lid):02}-{tag}.safetensors"
        try:
            os.link(src.resolve(strict=True), dest / name)
        except OSError:
            shutil.copyfile(src, dest / name)
        header, start = Source(dest / name).header()
        keys = set(header) - {"__metadata__"}
        if len(keys) != 384 * 3 * 4 or any(layer(k) != int(lid) for k in keys):
            raise ValueError(f"{name}: unexpected expert layout")
        payload += (dest / name).stat().st_size - start
        record(name, sorted(keys))
    if set(output.values()) != set(hashes):
        raise ValueError("assembled file set differs from the 88-shard manifest")
    metadata = {
        "total_size": payload,
        "dsv41_hybrid": "a4nx-hybrid-r1: 24 native MXFP4 + 16 A4NX + official FP8/MTP",
        "mxfp4_layers": sorted(quant["source_expert_layers"]),
        "a4nx_layers": sorted(map(int, quant["a4nx_layers"])),
    }
    (dest / INDEX).write_text(json.dumps({"metadata": metadata, "weight_map": output}, indent=1) + "\n")
    for name in ("config.json", "quantization_config.json"):
        shutil.copyfile(CONFIG / name, dest / name)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(official / name, dest / name)
    for src, name in [(official / "LICENSE", "OFFICIAL-LICENSE"), (pack / "LICENSE", "A4NX-LICENSE"),
                      (pack / "NOTICE.md", "A4NX-NOTICE.md")]:
        shutil.copyfile(src, dest / name)


def download(official, pack):
    from huggingface_hub import hf_hub_download, snapshot_download
    official.mkdir(parents=True, exist_ok=True)
    hf_hub_download(OFFICIAL, INDEX, revision=OFFICIAL_REV, local_dir=official)
    weights = json.loads((official / INDEX).read_text())["weight_map"]
    masks = json.loads((CONFIG / "quantization_config.json").read_text())["a4nx_layers"]
    skip = {name for k, name in weights.items() if str(layer(k)) in masks}
    full = sorted(set(weights.values()) - skip)
    if len(skip) != 16 or len(full) != 32:
        raise ValueError("pinned official index has unexpected shard layout")
    snapshot_download(OFFICIAL, revision=OFFICIAL_REV, local_dir=official, allow_patterns=[*META, *full])
    selected = [f"shards/L{int(k):02}-{v}.safetensors" for k, v in masks.items()]
    snapshot_download(PACK, revision=PACK_REV, local_dir=pack, allow_patterns=["LICENSE", "NOTICE.md", *selected])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("official-dir", "a4nx-dir", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="fetch pinned inputs and retained ranges from Hugging Face")
    args = parser.parse_args()
    out = args.out_dir.resolve()
    if out.exists():
        parser.error("output already exists; choose a fresh directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.download:
        download(args.official_dir, args.a4nx_dir)
    with tempfile.TemporaryDirectory(prefix=".front-tail-", dir=out.parent) as work:
        stage = Path(work) / "view"
        stage.mkdir()
        assemble(args.official_dir, args.a4nx_dir, stage, args.download)
        stage.rename(out)


if __name__ == "__main__":
    main()
