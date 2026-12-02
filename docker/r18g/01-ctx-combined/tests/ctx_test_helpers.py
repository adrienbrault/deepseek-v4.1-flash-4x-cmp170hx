"""Shared fixtures for the ctx CPU replays."""

import ast
from pathlib import Path
from shutil import copytree
from types import SimpleNamespace as NS


KIT = Path(__file__).resolve().parents[1]
WORK = KIT.parent / "work"
ROOTS = tuple(WORK / name for name in ("ported-overlays", "ported"))
GPU = "vllm/v1/worker/gpu/"
MLA = "vllm/v1/attention/backends/mla/"
INDEXER = MLA + "indexer.py"
SHORT = 262_144
WIDE = 1_048_576


def stage_r18b(root):
    """Project the image's Python sources from the frozen stage-1 inputs."""
    from apply_overlays import apply
    from install_overlays import SCHEDULER
    from transform_scheduler import transform

    copytree(WORK / "ported/vllm", root / "vllm")
    copytree(WORK / "plugin-replay/src/vllm_exl3", root / "vllm_exl3")
    apply({"vllm": root, "vllm_exl3": root})
    scheduler = root / SCHEDULER
    scheduler.write_bytes(transform(scheduler, fair_r2=True, prefill_share=True))


def cdiv(n, d):
    return (n + d - 1) // d


def find(nodes, name):
    return next(node for node in nodes if getattr(node, "name", None) == name)


def run(nodes, namespace):
    future = ast.parse("from __future__ import annotations").body
    module = ast.fix_missing_locations(ast.Module(body=[*future, *nodes], type_ignores=[]))
    exec(compile(module, "<vLLM source>", "exec"), namespace)


def config(limit):
    return NS(
        model_config=NS(
            max_model_len=limit, hf_config=NS(model_type="deepseek_v41"),
            hf_text_config=NS(sliding_window=128, head_dim=512, index_head_dim=128),
        ),
        attention_config=NS(sparse_mla_prefill_workspace_factor=5 if limit <= SHORT else 2),
        scheduler_config=NS(max_num_seqs=8, max_num_batched_tokens=2048),
        parallel_config=NS(prefill_context_parallel_size=1, decode_context_parallel_size=1),
    )
