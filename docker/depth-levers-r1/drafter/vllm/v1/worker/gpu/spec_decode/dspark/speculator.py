# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark speculator: semi-autoregressive parallel drafting.

DSpark drafts a block of ``num_speculative_tokens`` tokens in one parallel pass
(reusing the DFlash machinery: context-KV precompute + a query-block forward),
then injects intra-block dependency with a lightweight sequential Markov head.

Differences from DFlash:
  * Anchor-as-first-prediction: each request emits exactly ``N =
    num_speculative_tokens`` query tokens (anchor + N-1 noise), NOT ``1 + N``.
    Every query position is a prediction (the anchor predicts the first draft
    token), so we sample at all N positions and ``sample_pos = query_pos + 1``
    (standard next-token), whereas DFlash's masks sit AT the predicted position.
    This is the ``sample_from_anchor`` path in the shared prepare-inputs kernel.
    Speculators-format checkpoints instead use the DFlash ``1 + N`` fill-in
    layout (anchor is the bonus token).
  * Sequential Markov sampling: instead of DFlash's single parallel sample, we
    sample left-to-right, adding a prefix-dependent Markov bias derived from the
    previously sampled token at each step.

CUDA graphs (FULL, mirroring DFlash) cover the whole draft step: the parallel
backbone forward AND the sequential Markov sampling.

Under batch-sharded sampling, draft steps also shard the sequential sampling
across TP ranks: each rank runs the Markov loop only for the requests it owns
(the same owners as verification), see ``_sample_sequential_sharded``.
"""

from pathlib import Path
from typing import Any

import json
import os

import torch
from vllm.utils import dsv41_row_mask as _dsv41_row_mask

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.gpu.sample.batch_shard import (
    all_to_all_vocab_shards,
    batch_sharded_sampling_enabled,
    get_tp_pynccl_comm,
)
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax
from vllm.utils.dsv41_diagnostics import debug_call
from vllm.v1.worker.gpu.sample.distributed import VocabParallelSampler
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.utils import load_dspark_model

logger = init_logger(__name__)

DRAFT_CAP_SWITCH = "VLLM_DSV41_DRAFT_CAP_TO_POLICY"


def _max_reachable_k(policy: Any, b: int, cost_tables: list[Any]) -> int:
    """Largest verify width k in policy.k_choices that can ever be chosen at batch b.

    For k' < k, E(p, k) / E(p, k') <= (k + 1) / (k' + 1) for all p in [0, 1].
    Thus if cost(b, k) / cost(b, k') > (k + 1) / (k' + 1) in every cost table
    (base policy and every depth bucket), k is strictly dominated by k' and can
    never be selected by AdaptiveVerify.choose().
    """
    if b < policy.min_batch:
        return policy.max_k
    row_cap = policy.row_cap(b)
    candidates = [k for k in policy.k_choices if k <= row_cap]
    if not candidates:
        return policy.k_choices[0]
    reachable = [candidates[0]]
    for k in candidates[1:]:
        dominated_everywhere = True
        for tbl in cost_tables:
            cost_k = tbl.step_ms(b, k)
            dominated = any(
                cost_k * (k_prev + 1) > tbl.step_ms(b, k_prev) * (k + 1)
                for k_prev in candidates
                if k_prev < k
            )
            if not dominated:
                dominated_everywhere = False
                break
        if not dominated_everywhere:
            reachable.append(k)
    return max(reachable)


def compute_draft_cap_schedule(
    max_num_reqs: int,
    num_speculative_steps: int,
    *,
    policy_path: str | None = None,
    depth_table_path: str | None = None,
) -> tuple[int, ...]:
    """Return 1-indexed per-batch-size draft step caps (length max_num_reqs + 1).

    Reads VLLM_DSV41_ADAPTIVE_VERIFY_POLICY (and VLLM_DSV41_AV_DEPTH_TABLE if set)
    and returns the widest legal/non-dominated verify width K for each batch size
    b in 1..max_num_reqs, clamped to [1, num_speculative_steps].
    """
    uncapped = (num_speculative_steps,) * (max_num_reqs + 1)
    if policy_path is None:
        policy_path = os.environ.get("VLLM_DSV41_ADAPTIVE_VERIFY_POLICY", "").strip()
    if not policy_path:
        logger.warning(
            "%s=1 but VLLM_DSV41_ADAPTIVE_VERIFY_POLICY is unset; keeping full draft width %d.",
            DRAFT_CAP_SWITCH,
            num_speculative_steps,
        )
        return uncapped
    from vllm.v1.core.sched import dsv41_adaptive_verify as av

    raw_policy = json.loads(Path(policy_path).read_text())
    policy = av.parse_policy(raw_policy, max_num_reqs, num_speculative_steps, policy_path)
    cost_tables = [policy]
    if depth_table_path is None:
        depth_table_path = os.environ.get("VLLM_DSV41_AV_DEPTH_TABLE", "").strip()
    if depth_table_path:
        depth = av.load_depth_table(
            depth_table_path, raw_policy, max_num_reqs, num_speculative_steps
        )
        cost_tables.extend(depth.costs)
    schedule = [num_speculative_steps]
    for b in range(1, max_num_reqs + 1):
        cap_k = _max_reachable_k(policy, b, cost_tables)
        schedule.append(max(1, min(num_speculative_steps, cap_k)))
    return tuple(schedule)


def compute_capture_query_lens(
    schedule: tuple[int, ...],
    max_num_reqs: int,
    full_steps: int,
    *,
    row_mask_active: bool = False,
) -> dict[int, int]:
    """Map each required uniform draft query length to its max captured request count.

    When VLLM_DSV41_MOE_ROW_MASK is active, dsv41_row_mask.check_off_above_cap()
    verifies FULL graph coverage for n in 1..min(8, max_num_reqs) at width
    full_steps, so full_steps is ensured up to min(8, max_num_reqs).
    """
    lens: dict[int, int] = {}
    for b in range(1, max_num_reqs + 1):
        k = schedule[b]
        if b > lens.get(k, 0):
            lens[k] = b
    if row_mask_active:
        min_full_reqs = min(8, max_num_reqs)
        if lens.get(full_steps, 0) < min_full_reqs:
            lens[full_steps] = min_full_reqs
    return dict(sorted(lens.items()))


class DSparkSpeculator(DFlashSpeculator):
    _speculator_name = "DSpark"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)

        # Whether to sample from the anchor position. When True, uses anchor-as-first
        # (N slots, each position predicts the next token). When False, uses 1+N
        # fill-in block (anchor is a bonus token).
        self.sample_from_anchor = getattr(
            self.draft_model_config.hf_config, "sample_from_anchor", True
        )
        if self.sample_from_anchor:
            self.num_query_per_req = self.num_speculative_steps
        else:
            self.num_query_per_req = 1 + self.num_speculative_steps

        # DSpark consumes mean-pooled target aux hidden states at the target
        # layers, combined to hidden_size via main_proj. Store that combined
        # main_x (hidden_size wide). DSpark does not use the same pre-allocated buffer
        # that DeepSeek-V4's MTP uses.
        draft_hidden = self.draft_model_config.get_hidden_size()
        self.hidden_states = torch.zeros(
            self.max_num_tokens, draft_hidden, dtype=self.dtype, device=device
        )

        self._step_cols = torch.arange(
            self.num_speculative_steps, dtype=torch.int32, device=device
        )

        self._anchor_idx = (
            torch.arange(self.max_num_reqs, dtype=torch.int64, device=device)
            * self.num_query_per_req
        )
        self._draft_cap_enabled: bool = False
        self._draft_cap_schedule: tuple[int, ...] = (
            (self.num_speculative_steps,) * (self.max_num_reqs + 1)
        )
        self._anchor_idx_by_steps: dict[int, torch.Tensor] = {
            self.num_speculative_steps: self._anchor_idx
        }
        if (
            os.environ.get(DRAFT_CAP_SWITCH, "0") == "1"
            and self.sample_from_anchor
        ):
            schedule = compute_draft_cap_schedule(
                self.max_num_reqs,
                self.num_speculative_steps,
            )
            if any(k < self.num_speculative_steps for k in schedule[1:]):
                self._draft_cap_enabled = True
                self._draft_cap_schedule = schedule
                for k in sorted(set(schedule[1:])):
                    if k not in self._anchor_idx_by_steps:
                        self._anchor_idx_by_steps[k] = (
                            torch.arange(
                                self.max_num_reqs, dtype=torch.int64, device=device
                            )
                            * self._query_len_for_steps(k)
                        )

        # Reduced-vocab probabilistic drafting only; set in load_draft_model.
        self._d2t_scatter_index: torch.Tensor | None = None
        self._draft_scatter_buf: torch.Tensor | None = None
        self._draft_topk: int | None = getattr(
            self.draft_model_config.hf_config, "dspark_draft_topk", None
        )

        self.use_confidence_head: bool = False
        self.distributed_draft = False
        self.local_draft_logits: torch.Tensor | None = None

        # Set when the sequential sampling can be batch-sharded across TP.
        self._sharded_sequential_comm: PyNcclCommunicator | None = None

        # Whether the markov bias is fused into the Gumbel sample kernel.
        self._fuse_markov_bias: bool = False
        self._legacy_markov_sampling = (
            vllm_config.model_config.hf_text_config.model_type == "deepseek_v41"
        )

    def _draft_steps_for_reqs(self, num_reqs: int) -> int:
        if not self._draft_cap_enabled or num_reqs <= 0:
            return self.num_speculative_steps
        return self._draft_cap_schedule[min(num_reqs, self.max_num_reqs)]

    def _decode_query_lens_for_capture(self) -> dict[int, int]:
        if not self._draft_cap_enabled:
            return {self.num_query_per_req: self.max_num_reqs}
        row_mask_active = bool(os.environ.get("VLLM_DSV41_MOE_ROW_MASK", ""))
        lens = compute_capture_query_lens(
            self._draft_cap_schedule,
            self.max_num_reqs,
            self.num_speculative_steps,
            row_mask_active=row_mask_active,
        )
        logger.info(
            "DSV41_DRAFT_CAP_READY enabled=1 schedule=%s capture_query_lens=%s",
            ",".join(
                f"{b}:{self._draft_cap_schedule[b]}"
                for b in range(1, self.max_num_reqs + 1)
            ),
            lens,
        )
        return lens

    def _active_steps_for_tokens(self, num_reqs: int, num_tokens_padded: int) -> int:
        if not self._draft_cap_enabled or num_reqs <= 0:
            return self.num_speculative_steps
        if num_tokens_padded % num_reqs != 0:
            return self.num_speculative_steps
        q = num_tokens_padded // num_reqs
        steps = q if self.sample_from_anchor else q - 1
        if 1 <= steps <= self.num_speculative_steps and steps in self._anchor_idx_by_steps:
            return steps
        return self.num_speculative_steps

    def load_model(self, target_model: torch.nn.Module) -> None:
        super().load_model(target_model)
        tp_size = get_tp_group().world_size
        if tp_size > 1 and batch_sharded_sampling_enabled(
            self.vllm_config, target_model
        ):
            self._try_enable_sharded_sequential_sampling()

        self._fuse_markov_bias = (
            self.draft_logits is not None
            and self._d2t_scatter_index is None
            and self.draft_watermarker is None
            and self.acceptance_estimator is None
            and not hasattr(self.model, "apply_output_logit_transform")
            and not self._legacy_markov_sampling
        )

    def _try_enable_sharded_sequential_sampling(self) -> None:
        tp_size = get_tp_group().world_size
        lm_head = getattr(self.model, "lm_head", None)
        pynccl_comm = get_tp_pynccl_comm()
        reason = None
        if self.draft_logits is not None and self.draft_logits.row_mapping is None:
            reason = "the draft logits cache is replicated"
        elif self.use_acceptance_estimator:
            reason = (
                "the online acceptance estimator fits on every request's "
                "draft logits on every rank"
            )
        elif self._draft_topk is not None:
            reason = "top-k Markov sampling is not supported"
        elif hasattr(self.model, "sample_sequential"):
            reason = "the draft model fuses its own sequential sampling"
        elif not hasattr(self.model, "compute_draft_logits_local") or (
            getattr(lm_head, "tp_size", None) != tp_size
        ):
            reason = "the draft model cannot compute vocab-sharded draft logits"
        elif pynccl_comm is None:
            reason = "PyNCCL is unavailable"

        if reason is not None:
            logger.info(
                "DSpark sequential sampling stays replicated across TP ranks: %s.",
                reason,
            )
            return

        self._sharded_sequential_comm = pynccl_comm
        logger.info(
            "DSpark sequential sampling is batch-sharded across %d TP ranks.",
            tp_size,
        )

    def load_draft_model(
        self,
        target_model: torch.nn.Module,
        target_attn_layer_names: set[str],
    ) -> torch.nn.Module:
        model = load_dspark_model(target_model, self.vllm_config)
        # Reduced draft vocab: probabilistic rejection sampling indexes draft
        # logits by target id, so precompute the draft->target column map and a
        # scratch buffer to scatter logits into target vocab before sampling.
        if self.use_draft_logits and model.draft_id_to_target_id is not None:
            d2t = model.draft_id_to_target_id
            self._d2t_scatter_index = (
                torch.arange(d2t.shape[0], device=d2t.device) + d2t
            )
            # -inf once; the per-step scatter overwrites the draft->target
            # columns. Kept separate from draft_logits to avoid aliasing.
            self._draft_scatter_buf = torch.full(
                (self.max_num_reqs, self.vocab_size),
                float("-inf"),
                dtype=self.draft_logits_spec(self.vllm_config)[0],
                device=self.device,
            )
        self.use_confidence_head = (
            self.enable_adaptive_verification
            and model.model.confidence_head is not None
        )
        if self.use_confidence_head:
            # The acceptance estimator is not needed when a trained confidence head
            # is available.
            self.use_acceptance_estimator = False
        self.distributed_draft = (
            envs.VLLM_TP_DISTRIBUTED_SAMPLING
            and get_tp_group().world_size > 1
            and self.vllm_config.parallel_config.pipeline_parallel_size == 1
            and not self.vllm_config.parallel_config.enable_batch_sharded_sampling
            and hasattr(model, "compute_draft_logits_local")
            and self._draft_topk is None
            and not hasattr(model, "sample_sequential")
            and not getattr(model, "has_recurrent_markov_head", False)
            and not hasattr(model, "apply_output_logit_transform")
            and model.draft_id_to_target_id is None
            and self.draft_watermarker is None
            and not self.use_acceptance_estimator
            and self.vllm_config.lora_config is None
            and model.lm_head.tp_size == get_tp_group().world_size
            and model.lm_head.org_vocab_size == self.vocab_size
            and model.lm_head.num_added_embeddings == 0
            and self.vocab_size <= 2**24
        )
        if self.distributed_draft and self.draft_logits is not None:
            self.local_draft_logits = torch.empty(
                *self.draft_logits.values.shape[:-1],
                model.lm_head.num_embeddings_per_partition,
                dtype=self.draft_logits.values.dtype,
                device=self.device,
            )
        _dsv41_row_mask.configure_drafter(self, model)
        self._dsv41_c1_markov = os.environ.get("DSV41_C1_MARKOV", "")
        if self._dsv41_c1_markov:
            from dsv41_c1_markov import validate

            if self._dsv41_c1_markov not in ("greedy", "gumbel"):
                raise ValueError("invalid DSV41_C1_MARKOV mode")
            group = get_tp_group()
            validate(self, model, group, _dsv41_row_mask.get_state())
            if self._dsv41_c1_markov == "gumbel":
                self._dsv41_markov_sample_enabled = torch.zeros(
                    (), device=self.device, dtype=torch.bool
                )
            logger.info("DSV41_C1_MARKOV_READY rank=%s mode=%s",
                        group.rank_in_group, self._dsv41_c1_markov)
        return model

    def supports_batch_sharded_draft_logits(self) -> bool:
        # A model's own sample_sequential kernels write the full-size cache.
        return not hasattr(self.model, "sample_sequential")

    def materialize_draft_logits(self, idx_mapping: torch.Tensor) -> None:
        """Populate today's cache only for a batch taking the dense fallback."""
        if self.local_draft_logits is not None:
            logits = get_tp_group().all_gather(
                self.local_draft_logits[idx_mapping], dim=-1
            )[..., : self.vocab_size]
            self.draft_logits.values.index_copy_(0, idx_mapping, logits)

    def _sample_logits(
        self,
        logits: torch.Tensor,
        idx_map: torch.Tensor,
        sample_pos: torch.Tensor,
        step: int,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample draft ids from the logits. If `bias` is provided, the Gumbel
        kernel adds it."""
        if _dsv41_row_mask.features_enabled(logits.shape[0]):
            _dsv41_row_mask.record_top1(self, logits, step)
        self._maybe_predict_acceptance(logits, idx_map, self._step_cols[step])
        if self.draft_logits is None:
            draft_ids = (
                logits.argmax(dim=-1)
                if self._legacy_markov_sampling
                else greedy_argmax(logits)
            )
            return self.model.map_draft_to_target(draft_ids)

        # Probabilistic sampling and rejection operate in target-vocabulary
        # space. A reduced draft vocabulary is scattered into its target rows.
        if self._d2t_scatter_index is not None:
            assert self._draft_scatter_buf is not None
            buf = self._draft_scatter_buf[: logits.shape[0]]
            buf.index_copy_(1, self._d2t_scatter_index, logits.to(buf.dtype))
            logits = buf

        # sample_pos is the predicted token's position P. Sampling keys a draw
        # by the position before the sampled token, P-1.
        if self.draft_watermarker is not None:
            return self.draft_watermarker.sample(
                logits,
                idx_map,
                self.temperature,
                self.seeds,
                sample_pos - 1,
                apply_temperature=True,
                is_drafting=True,
                logits_cache=self.draft_logits.values,
                logits_cache_col=self._step_cols[step],
                use_fp64=self.use_fp64_gumbel,
            )
        return gumbel_sample(
            logits,
            idx_map,
            self.temperature,
            self.seeds,
            sample_pos - 1,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=self.draft_logits.values,
            logits_cache_col=self._step_cols[step],
            use_fp64=self.use_fp64_gumbel,
            logits_cache_row_mapping=self.draft_logits.row_mapping,
            bias=bias,
        )

    def _markov_step(
        self,
        prev: torch.Tensor,
        draft_hidden: torch.Tensor,
        state: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Markov embedding of the previous token at one draft position.

        Recurrent heads also read the backbone hidden state and carry a state
        across the positions of one proposal, starting from None (zeros).
        """
        if getattr(self.model, "has_recurrent_markov_head", False):
            return self.model.markov_step(prev, draft_hidden, state)
        return self.model.markov_embed(prev), None

    @debug_call("dspark", "DSV41_DEBUG_DSPARK")
    def _sample_sequential(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        if self._draft_topk is not None:
            self._sample_sequential_topk(num_reqs, head_hidden)
            return
        # A draft model can run the Markov steps below with its own kernels.
        # It returns False, having done nothing, for a step that the loop
        # below must run.
        sample_sequential = getattr(self.model, "sample_sequential", None)
        if sample_sequential is not None and sample_sequential(
            self, num_reqs, head_hidden
        ):
            return

        # Sequential Markov sampling over the backbone's output hidden states.
        n_spec = self.num_speculative_steps
        num_sample = num_reqs * n_spec
        # Per-(req, position) head hidden, ordered (req, step).
        sample_hidden = head_hidden[self.sample_indices[:num_sample]]
        # Draft-vocab logits; sampled ids are remapped to target vocab below.
        if self.distributed_draft:
            base_logits = self.model.compute_draft_logits_local(sample_hidden)
        else:
            base_logits = self.model.compute_draft_logits(sample_hidden)
        vocab_size = base_logits.shape[-1]
        base_logits = base_logits.view(num_reqs, n_spec, vocab_size)

        # Anchor (bonus) token per request = the input id at query offset 0,
        # read via the precomputed persistent index (fixed buffer for capture).
        confidence = self._sample_markov_chain(
            base_logits,
            sample_hidden,
            self.input_buffers.input_ids[self._anchor_idx[:num_reqs]],
            self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec),
            self.sample_pos[:num_sample].view(num_reqs, n_spec),
            self.draft_tokens[:num_reqs, :n_spec],
        )
        if confidence is not None:
            self.draft_token_confidence_probs[:num_reqs, :n_spec] = confidence

    def _sample_markov_chain(
        self,
        base_logits: torch.Tensor,
        hidden: torch.Tensor,
        prev: torch.Tensor,
        idx_map: torch.Tensor,
        sample_pos: torch.Tensor,
        out_tokens: torch.Tensor,
    ) -> torch.Tensor | None:
        """Run the sequential Markov steps for a block of requests, writing the
        drafts to `out_tokens`.

        Returns:
            [num_rows, num_speculative_steps] draft confidences, or None
            without a confidence head.

        """
        markov_embeds = []
        use_confidence = self.use_confidence_head and _dsv41_row_mask.confidence_enabled(
            out_tokens.shape[0]
        )
        hidden_by_step = hidden.view(*out_tokens.shape, -1)
        state: torch.Tensor | None = None
        for i in range(self.num_speculative_steps):
            # Sequential stage: Markov bias from the previously sampled token.
            markov_embed, state = self._markov_step(prev, hidden_by_step[:, i], state)
            if use_confidence:
                markov_embeds.append(markov_embed)
            bias = self.model.markov_bias(markov_embed)
            if self.distributed_draft:
                vocab_size = base_logits.shape[-1]
                start = self.model.lm_head.shard_indices.org_vocab_start_index
                bias = bias[:, start : start + vocab_size]
                bias = torch.nn.functional.pad(
                    bias, (0, vocab_size - bias.shape[-1]), value=0
                )
                logits_i = base_logits[:, i] + bias
                parallel = VocabParallelSampler(get_tp_group(), start, self.vocab_size)
                logits_i = parallel.mask_padding(logits_i)
                if self.local_draft_logits is None:

                    def draw(x, start=start):
                        value, ids = x.max(-1)
                        return value.float(), ids + start
                else:

                    def draw(x, i=i, start=start):
                        temp = self.temperature[idx_map[:, i]]
                        scaled = x.float() / torch.where(temp == 0, 1, temp)[:, None]
                        return gumbel_sample(
                            scaled,
                            idx_map[:, i],
                            self.temperature,
                            self.seeds,
                            sample_pos[:, i] - 1,
                            apply_temperature=False,
                            is_drafting=True,
                            logits_cache=self.local_draft_logits,
                            logits_cache_source=x,
                            logits_cache_col=self._step_cols[i],
                            use_fp64=self.use_fp64_gumbel,
                            vocab_start=start,
                            return_max=True,
                        )

                draft_sampled_i = parallel.sample(logits_i, draw)
            else:
                logits_i = base_logits[:, i]
                # The kernel rounds the sum to the logits dtype, as `logits + bias`
                # does only when the dtypes match.
                if not self._fuse_markov_bias or bias.dtype != logits_i.dtype:
                    logits_i = logits_i + bias
                    if hasattr(self.model, "apply_output_logit_transform"):
                        logits_i = self.model.apply_output_logit_transform(logits_i)
                    bias = None
                draft_sampled_i = self._sample_logits(
                    logits_i, idx_map[:, i], sample_pos[:, i], i, bias
                )
            out_tokens[:, i] = draft_sampled_i
            prev = draft_sampled_i

        confidence = None
        if use_confidence:
            confidence = self.model.compute_confidence(
                hidden, torch.stack(markov_embeds, dim=1).flatten(0, 1)
            ).view(out_tokens.shape)
        return confidence

    def _sample_sequential_sharded(
        self, num_reqs: int, head_hidden: torch.Tensor
    ) -> None:
        """_sample_sequential with each TP rank sampling only its own requests.

        Request i is owned by rank shard_owner(i), as in DraftLogitsCache, so no
        rank owns more than cdiv(num_reqs, tp_size) requests. Each rank computes
        vocab-shard base logits for every request, in owner-sorted order. An
        all-to-all then gives each rank the full-vocab rows of the requests it
        owns, the Markov loop runs on just those rows, and an all-gather returns
        the drafts in batch order. All shapes depend only on num_reqs, so the
        step can be captured.
        """
        assert self._sharded_sequential_comm is not None
        tp_group = get_tp_group()
        tp_size, tp_rank = tp_group.world_size, tp_group.rank_in_group
        n_spec = self.num_speculative_steps
        capacity = cdiv(num_reqs, tp_size)
        # Rank r owns requests r, r + tp_size, r + 2 * tp_size, ...
        send_reqs = torch.arange(capacity, device=self.device) * tp_size + torch.arange(
            tp_size, device=self.device
        ).unsqueeze(-1)
        # Mark padding slots with -1.
        send_reqs = torch.where(send_reqs < num_reqs, send_reqs, -1)
        req_idxs = torch.arange(num_reqs, device=self.device)
        # Inverse of send_reqs (ignoring padding), used for restoring the
        # all-gathered drafts/confidences into the original request order.
        gathered_src_idxs = (req_idxs % tp_size) * capacity + req_idxs // tp_size

        # Re-shard the draft logits from the vocab dimension to the batch dimension.
        # Afterwards, each rank holds the full-vocab logits of its own requests.
        # Padding slots read request 0's rows, and their results are discarded.
        send_rows = send_reqs.clamp(min=0).unsqueeze(-1) * n_spec + self._step_cols
        send_hidden = head_hidden[self.sample_indices[send_rows.flatten()]]
        local_logits = self.model.compute_draft_logits_local(send_hidden)
        num_local_rows = capacity * n_spec
        base_logits = all_to_all_vocab_shards(
            local_logits, [num_local_rows] * tp_size, num_local_rows
        ).view(capacity, n_spec, -1)[..., : self.model.logits_processor.org_vocab_size]

        # Sample draft tokens for the locally assigned requests.
        local_reqs = send_reqs[tp_rank]
        local_rows = send_rows[tp_rank]
        local_tokens = self.draft_tokens.new_empty(capacity, n_spec)
        local_hidden = send_hidden.view(tp_size, capacity * n_spec, -1)[tp_rank]
        confidence = self._sample_markov_chain(
            base_logits,
            local_hidden,
            self.input_buffers.input_ids[self._anchor_idx[local_reqs.clamp(min=0)]],
            # Empty slots are inert: no draft logits cache writes.
            torch.where(
                local_reqs.view(-1, 1) >= 0, self.sample_idx_mapping[local_rows], -1
            ),
            self.sample_pos[local_rows],
            local_tokens,
        )

        # Gather the draft tokens and confidences sampled by each rank.
        packed = local_tokens
        if confidence is not None:
            packed = torch.cat(
                [local_tokens, confidence.float().view(torch.int32).long()], dim=1
            )
        gathered = packed.new_empty(tp_size * capacity, packed.shape[1])
        self._sharded_sequential_comm.all_gather(gathered, packed.contiguous())

        # Write the output draft tokens and confidences.
        packed = gathered[gathered_src_idxs]
        self.draft_tokens[:num_reqs, :n_spec] = packed[:, :n_spec]
        if confidence is not None:
            self.draft_token_confidence_probs[:num_reqs, :n_spec] = (
                packed[:, n_spec:].int().view(torch.float32)
            )

    @debug_call("dspark", "DSV41_DEBUG_DSPARK")
    def _sample_sequential_topk(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        """Apply the sequential Markov head only to top-k base-logit candidates.

        Candidate selection is done once for all draft positions. At each
        sequential step, the selected logits are corrected in place and every
        other entry is set to ``-inf``. The normal dense sampling and rejection
        paths then consume that truncated distribution unchanged.
        """
        assert self._draft_topk is not None
        n_spec = self.num_speculative_steps
        num_sample = num_reqs * n_spec
        sample_hidden = head_hidden[self.sample_indices[:num_sample]]
        base_logits = self.model.compute_draft_logits(sample_hidden)
        base_logits = base_logits.view(num_reqs, n_spec, -1)
        base_values, draft_indices = base_logits.topk(self._draft_topk, dim=-1)
        # Reuse the dense backbone output as the normal sampler's input. Fill
        # once for all positions, then scatter only the corrected candidates
        # during the sequential loop.
        base_logits.fill_(float("-inf"))
        idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
        sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_spec)
        confidence_markov_embeds = []
        use_confidence = self.use_confidence_head and _dsv41_row_mask.confidence_enabled(
            num_reqs
        )
        prev = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
        hidden_by_step = sample_hidden.view(num_reqs, n_spec, -1)
        state: torch.Tensor | None = None

        for i in range(n_spec):
            markov_embed, state = self._markov_step(prev, hidden_by_step[:, i], state)
            if use_confidence:
                confidence_markov_embeds.append(markov_embed)
            logits_i = self.model.apply_markov_bias_gathered(
                markov_embed,
                base_logits[:, i],
                base_values[:, i],
                draft_indices[:, i],
            )
            draft_sampled_i = self._sample_logits(
                logits_i, idx_map[:, i], sample_pos[:, i], i
            )
            self.draft_tokens[:num_reqs, i] = draft_sampled_i
            prev = draft_sampled_i

        if use_confidence:
            confidence = self.model.compute_confidence(
                sample_hidden,
                torch.stack(confidence_markov_embeds, dim=1).flatten(0, 1),
            )
            self.draft_token_confidence_probs[:num_reqs, :n_spec] = confidence.view(
                num_reqs, n_spec
            )

    @debug_call("dspark", "DSV41_DEBUG_DSPARK")
    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        # Full draft step (captured under CUDA graph): parallel backbone forward
        # then sequential Markov sampling over its hidden state outputs.
        head_hidden = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        active_steps = self._active_steps_for_tokens(num_reqs, num_tokens_padded)
        saved_steps = self.num_speculative_steps
        saved_anchor_idx = self._anchor_idx
        if active_steps != saved_steps:
            self.num_speculative_steps = active_steps
            self._anchor_idx = self._anchor_idx_by_steps[active_steps]
        try:
            if num_reqs == 1 and self._dsv41_c1_markov:
                from dsv41_c1_markov import sample_c1

                sample_c1(self, self.model, get_tp_group(), head_hidden,
                          sampled=self._dsv41_c1_markov == "gumbel")
            elif self._sharded_sequential_comm is not None:
                self._sample_sequential_sharded(num_reqs, head_hidden)
            else:
                self._sample_sequential(num_reqs, head_hidden)
        finally:
            if active_steps != saved_steps:
                self.num_speculative_steps = saved_steps
                self._anchor_idx = saved_anchor_idx
        if active_steps < saved_steps:
            # Fill trailing columns with valid token id 0 (never -1) so an
            # async step that shrinks batch size across a cap boundary never
            # feeds a negative token id into embed_tokens.
            self.draft_tokens[:num_reqs, active_steps:].zero_()
        if _dsv41_row_mask.draft_features(num_reqs):
            _dsv41_row_mask.publish(self, num_reqs)
