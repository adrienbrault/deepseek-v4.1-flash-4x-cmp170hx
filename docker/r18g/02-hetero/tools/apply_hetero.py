#!/usr/bin/env python3
"""Hetero child of the r18c image (2026-11-27): run the stack on cards that differ in SM count.

After the fuse unlocks the four CMP 170HX differ (one card 126 SM, the others 108), and two r18c components refuse:
1. The SM80 split-K sparse decode table records one SKU. Here VLLM_SM80_SPARSE_CONFIG may contain "{sm_count}", and each
   device loads the table tuned for its own SM count (rounds/splitk-sku-r1). Completeness of the 88 served keys + p2
   numerics is checked at boot admission; extra CUDA-graph capture sizes (e.g. 40) fall back to the seed heuristic just
   like the served literal 74-SM table. Without the placeholder: unchanged.
2. The Engram wkv replica requires equal SM counts on all ranks. With DSV41_WKV_REPLICA_MIXED_SM=1 it tolerates a
   difference in sm_count only; its bitwise self-qualification of every served row count (replica.adopt_model step 3)
   still decides, and any mismatch refuses on all ranks. Unset: unchanged.
Exact edits on hash-checked installed files; refuses on any other bytes. Usage (image build): python3 -B apply_hetero.py
"""
import hashlib
import importlib.util
import sys
from pathlib import Path

EDITS = {
    "vllm/v1/attention/ops/sm80_sparse_config.py": (
        "0f06c263a4afca1c9cf4724d0fe1413381b195a9d498aad011ccda4e251d2dc0",
        [('''@functools.cache
def load_table() -> dict:
    path = os.getenv("VLLM_SM80_SPARSE_CONFIG")
    if not path:
        return {}
''', '''@functools.cache
def load_table(sm_count: "int | None" = None) -> dict:
    path = os.getenv("VLLM_SM80_SPARSE_CONFIG")
    if not path:
        return {}
    # hetero child (2026-11-27): "{sm_count}" in the path selects the table tuned for this device's SKU.
    if "{sm_count}" in path:
        if sm_count is None:
            raise ValueError("SM80 sparse decode table path needs the device SM count")
        path = path.replace("{sm_count}", str(int(sm_count)))
''')]),
    "vllm/v1/attention/ops/rocm_aiter_mla_sparse.py": (
        "7a9efbb9053b2c304ca6af4b584b9390fc4c69b50ba7ddd9d48a878d0ee7b6b6",
        [('''    table = load_table()
    expected = dict(''', '''    table = load_table(props.multi_processor_count)
    expected = dict(''')]),
    "dsv41_wkv_replica/replica.py": (
        "9a19c587c9c059f8132d910272ed052e3fa781143cf893bdec810daae025614e",
        [("import json\n", "import json\nimport os\n"),
         ('''    differ = [CONTROL[i] for i in range(1, len(CONTROL)) if len({row[i] for row in rows}) != 1]
''', '''    # hetero child (2026-11-27): DSV41_WKV_REPLICA_MIXED_SM=1 lets ranks differ in SM count only; the bitwise
    # self-qualification of every served row count (adopt_model step 3) still decides.
    mixed = os.environ.get('DSV41_WKV_REPLICA_MIXED_SM') == '1'
    differ = [CONTROL[i] for i in range(1, len(CONTROL))
              if len({row[i] for row in rows}) != 1 and not (mixed and CONTROL[i] == 'sm_count')]
''')]),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main(root=None):
    root = Path(root or Path(importlib.util.find_spec("vllm").origin).parent.parent)
    plan = {}
    for rel, (want, edits) in EDITS.items():
        path = root / rel
        data = path.read_bytes()
        if sha(data) != want:
            sys.exit(f"REFUSED {rel}: sha256 {sha(data)} != {want}")
        text = data.decode()
        for old, new in edits:
            if text.count(old) != 1:
                sys.exit(f"REFUSED {rel}: edit anchor found {text.count(old)} times")
            text = text.replace(old, new)
        plan[path] = text
    for path, text in plan.items():
        path.write_text(text)
        print(f"PASS {path.relative_to(root)} -> {sha(text.encode())}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
