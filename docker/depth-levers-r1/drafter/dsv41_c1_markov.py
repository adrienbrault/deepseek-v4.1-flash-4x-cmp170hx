# SPDX-License-Identifier: Apache-2.0
"""TP4 c1 DSpark Markov sample kernels for the pinned DeepSeek daily."""

import hashlib
import os
from pathlib import Path

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, spec_step_seed

MODE_ENV = "DSV41_C1_MARKOV"
POLICY_SHA = "ca870638c4d333e1d6350e3a5b9f06aa1c0427c47feed020728f7faa9e5197ab"
CHUNK = 512
# Packet fields: winner score, global token ID, raw-logit max, mass at that max.
FIELDS = 4


@triton.jit
def _pick(scores, ids, valid):
    # torch.argmax chooses the first NaN, then the first maximum. Signed
    # zeros compare equal. Invalid IDs never win, even on an all -inf tile.
    nan = valid & (scores != scores)
    has_nan = tl.sum(nan.to(tl.int32), 0) > 0
    maximum = tl.max(tl.where(valid & ~nan, scores, float("-inf")), 0)
    take = valid & tl.where(has_nan, nan, scores == maximum)
    token = tl.min(tl.where(take, ids, 0x7FFFFFFF), 0)
    return tl.where(has_nan, float("nan"), maximum), token


@triton.jit
def _tiles(
    base, bias, rows, temps, seeds, positions, sample_gate, partial,
    base_stride, bias_stride,
    VALID: tl.constexpr, START: tl.constexpr, BLOCKS: tl.constexpr,
    STEP: tl.constexpr, SAMPLE: tl.constexpr, FP64: tl.constexpr, BLOCK: tl.constexpr,
    ROUND_BF16: tl.constexpr, ROUND_FP16: tl.constexpr,
):
    row = tl.program_id(0)
    block = tl.program_id(1)
    col = block * BLOCK + tl.arange(0, BLOCK)
    valid = col < VALID
    x = tl.load(base + row * base_stride + col, valid, other=0)
    b = tl.load(bias + row * bias_stride + col, valid, other=0)
    # Match the single round-to-model-dtype of torch's base + Markov bias.
    value = x.to(tl.float32) + b.to(tl.float32)
    if ROUND_BF16:
        value = value.to(tl.bfloat16).to(tl.float32)
    if ROUND_FP16:
        value = value.to(tl.float16).to(tl.float32)
    value = tl.where(valid, value, float("-inf"))
    ids = START + col

    raw_max = tl.max(value, 0)
    finite_max = tl.where(tl.abs(raw_max) < float("inf"), raw_max, 0.0)
    mass = tl.sum(tl.exp(value - finite_max), 0)
    if SAMPLE:
        slot = tl.load(rows + row)
        temp = tl.load(temps + slot, slot >= 0, other=0.0).to(tl.float32)
        if sample_gate is not None:
            temp = tl.where(tl.load(sample_gate), temp, 0.0)
        seed = tl.load(seeds + slot, slot >= 0, other=0)
        pos = tl.load(positions + row) - 1
        if temp != 0.0:
            score, index = gumbel_noised_argmax(
                value, ids, valid, spec_step_seed(seed, STEP), pos, temp,
                IS_DRAFTING=True, USE_FP64=FP64, APPLY_TEMPERATURE=True,
            )
            token = START + block * BLOCK + index
        else:
            score, token = _pick(value, ids, valid)
            if FP64:
                score = score.to(tl.float64)
    else:
        score, token = _pick(value, ids, valid)
    ptr = partial + (row * BLOCKS + block) * 4
    tl.store(ptr, score)
    tl.store(ptr + 1, token)
    tl.store(ptr + 2, raw_max)
    tl.store(ptr + 3, mass)


@triton.jit
def _merge(values, out, top1, N: tl.constexpr, SIZE: tl.constexpr, FINAL: tl.constexpr):
    row = tl.program_id(0)
    k = tl.arange(0, SIZE)
    ptr = values + (row * N + k) * 4
    scores = tl.load(ptr, k < N, other=float("-inf"))
    ids = tl.load(ptr + 1, k < N, other=0x7FFFFFFF).to(tl.int32)
    raw = tl.load(ptr + 2, k < N, other=float("-inf")).to(tl.float32)
    mass = tl.load(ptr + 3, k < N, other=0).to(tl.float32)

    score, token = _pick(scores, ids, k < N)
    maximum = tl.max(raw, 0)
    safe = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    total = tl.sum(mass * tl.exp(raw - safe), 0)
    if FINAL:
        tl.store(out + row, token)
        # The dense policy computes exp(max - logsumexp) in fp32. Preserve
        # that formula at the final round rather than taking the reciprocal.
        tl.store(top1 + row, tl.exp(maximum - (maximum + tl.log(total))))
    else:
        dst = out + row * 4
        tl.store(dst, score)
        tl.store(dst + 1, token)
        tl.store(dst + 2, maximum)
        tl.store(dst + 3, total)


def shard_draw(base, bias, start, vocab, group, rows, temperatures, seeds, positions,
               step, *, sampled=False, fp64=False, sample_gate=None):
    """Sample each row and reduce pre-temperature top1 mass in one TP exchange."""
    batch, width = base.shape
    valid = min(width, vocab - start)
    if valid < 1:
        raise ValueError("the pinned layout requires a nonempty vocabulary on each rank")
    blocks = triton.cdiv(valid, CHUNK)
    packet_dtype = torch.float64 if sampled and fp64 else torch.float32
    partial = torch.empty((batch, blocks, FIELDS), device=base.device, dtype=packet_dtype)
    packet = partial.new_empty(batch, FIELDS)
    ids = torch.empty(batch, device=base.device, dtype=torch.int64)
    top1 = torch.empty(batch, device=base.device, dtype=torch.float32)
    addition_dtype = torch.promote_types(base.dtype, bias.dtype)
    _tiles[(batch, blocks)](
        base, bias, rows, temperatures, seeds, positions, sample_gate, partial,
        base.stride(0), bias.stride(0), valid, start, blocks, step, sampled, fp64, CHUNK,
        addition_dtype == torch.bfloat16, addition_dtype == torch.float16,
    )
    _merge[(batch,)](partial, packet, top1, blocks, triton.next_power_of_2(blocks), False)
    gathered = group.all_gather(packet, dim=-1)
    _merge[(batch,)](
        gathered, ids, top1, group.world_size, triton.next_power_of_2(group.world_size), True,
    )
    return ids, top1


def validate(spec, model, group, state):
    """Refuse an explicit c1 arm outside the model and policy it was built for."""
    head = model.lm_head
    proc = model.logits_processor
    parallel = spec.vllm_config.parallel_config
    checks = (
        (group.world_size == 4 and head.tp_size == 4, "TP4 vocabulary head"),
        (parallel.pipeline_parallel_size == 1 and parallel.data_parallel_size == 1
         and not parallel.enable_batch_sharded_sampling, "replicated PP1/DP1 sampler"),
        (type(model).__module__ == "vllm.models.deepseek_v41.nvidia.dspark", "DeepSeek V4.1 draft model"),
        (spec._legacy_markov_sampling and spec.sample_from_anchor
         and spec.num_speculative_steps == 5, "legacy K5 anchor layout"),
        (spec.draft_logits is None and not spec.distributed_draft
         and spec._draft_topk is None and spec.draft_watermarker is None
         and spec.acceptance_estimator is None and not spec.use_acceptance_estimator,
         "full-vocabulary one-hot verifier"),
        (model.draft_id_to_target_id is None and not hasattr(model, "sample_sequential")
         and not getattr(model, "has_recurrent_markov_head", False)
         and not hasattr(model, "apply_output_logit_transform"), "plain Markov head"),
        (proc.org_vocab_size == head.org_vocab_size == spec.vocab_size == 129280
         and head.num_embeddings_per_partition * group.world_size == spec.vocab_size
         and head.shard_indices.org_vocab_start_index
         == group.rank_in_group * head.num_embeddings_per_partition
         and head.num_added_embeddings == 0 and proc.scale == 1.0 and proc.soft_cap is None,
         "unpadded token mapping and untransformed logits"),
        (state is not None and state.row_max_batch == 1
         and state.uses_stats and not state.p_hat_width and spec.use_confidence_head,
         "cap-1 row-mask policy with confidence and no entropy input"),
    )
    policy = Path(os.environ["VLLM_DSV41_MOE_ROW_MASK"])
    if hashlib.sha256(policy.read_bytes()).hexdigest() != POLICY_SHA:
        raise RuntimeError(f"{MODE_ENV} requires the served calibrated row-mask policy")
    for ok, description in checks:
        if not ok:
            raise RuntimeError(f"{MODE_ENV} requires {description}")


def set_gumbel_gate(runner, batch):
    """Update the captured scalar only for the scheduled c1 request."""
    slot = int(batch.idx_mapping_np[0])
    names = getattr(runner, "_fly_slots", None)
    fast = getattr(runner, "_fly_fast_slots", None)
    # The fast aliases use a different verifier. Require positive admission
    # metadata from the served FLy plugin before using random proposals.
    allow = names is not None and fast is not None and slot in names and slot not in fast
    runner.speculator._dsv41_markov_sample_enabled.fill_(allow)


def sample_c1(spec, model, group, head_hidden, *, sampled):
    n = spec.num_speculative_steps
    hidden = head_hidden[spec.sample_indices[:n]]
    base = model.compute_draft_logits_local(hidden)
    start = model.lm_head.shard_indices.org_vocab_start_index
    width = base.shape[-1]
    prev = spec.input_buffers.input_ids[spec._anchor_idx[:1]]
    embeds = []
    for step in range(n):
        embed = model.markov_embed(prev)
        embeds.append(embed)
        # Preserve the served GEMM's shape and accumulation. Each rank reads
        # only its own columns of the projection for addition and reduction.
        bias = model.markov_bias(embed)
        prev, top1 = shard_draw(
            base[step:step + 1], bias[:, start:start + width], start,
            spec.vocab_size, group, spec.sample_idx_mapping[step:step + 1],
            spec.temperature, spec.seeds, spec.sample_pos[step:step + 1],
            step, sampled=sampled, fp64=spec.use_fp64_gumbel,
            sample_gate=spec._dsv41_markov_sample_enabled if sampled else None,
        )
        spec.draft_tokens[:1, step].copy_(prev)
        spec._dsv41_row_stats[:1, 0, step].copy_(top1)
    # Match the served lean statistics' nonfinite classification as well.
    stats = spec._dsv41_row_stats[:1, :, :n]
    stats[:, 1].copy_(stats[:, 0] * 0.0)
    confidence = model.compute_confidence(hidden, torch.cat(embeds, dim=0))
    spec.draft_token_confidence_probs[:1, :n].copy_(confidence.view(1, n))
