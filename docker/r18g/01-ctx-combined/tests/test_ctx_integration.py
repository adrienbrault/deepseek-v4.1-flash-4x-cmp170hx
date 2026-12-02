"""Execute the r18b mixed-step and decoder replay paths with CPU tensors."""

import ast
from contextlib import nullcontext
from dataclasses import dataclass, field, make_dataclass, replace
import enum
import functools
import importlib.util
import json
from math import ceil
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import PropertyMock, patch

from ctx_test_helpers import GPU, INDEXER, KIT, MLA, SHORT, WIDE, cdiv, config, find, run, stage_r18b

sys.path.insert(0, str(KIT / "tools"))
from apply_overlays import load_series
from ctx_receipts import RECEIPT, overlay_pins


MODEL_STATE = "vllm/models/deepseek_v41/nvidia/model_state.py"
REPLAY_LAYERS = "vllm/models/deepseek_v41/decoder_replay_layers.py"
INDEXER_OP = "vllm/model_executor/layers/sparse_attn_indexer.py"
CANDIDATE_BLOCKS = "vllm/model_executor/kernels/attention/dsa/candidate_blocks.py"
INSTALLED = os.environ.get("R18_CTX_TEST_IMAGE")
Batch = make_dataclass("Batch", """
    num_tokens num_tokens_after_padding query_start_loc query_start_loc_np
    max_query_len positions is_padding fast_prefill seq_lens
    seq_lens_cpu_upper_bound num_reqs idx_mapping_np is_prefilling_np
    pcp dcp_local_seq_lens prompt_lens indexer_context_bucket
""".split())


@dataclass
class DecodeCall:
    operands: tuple  # Tensor layouts, next_n and k at the selector boundary.
    selector: str
    grid: tuple
    logits: object
    lens: object
    indices: object


def local_sources(root):
    import build_ctx_bucket as bucket
    import build_ctx_combined as combined
    import build_ctx_workspace as workspace

    with tempfile.TemporaryDirectory() as tmp:
        yield "bucket", bucket.project((root,), Path(tmp))
    yield "workspace", workspace.patched_sources(root)
    with tempfile.TemporaryDirectory() as tmp:
        yield "combined", combined.project((root,), Path(tmp))


class IndexerGroup:
    layer_names = ("indexer",)

    def __init__(self, builder, build, observations, plan_swa):
        self.builder, self.build, self.observations = builder, build, observations
        self.plan_swa = plan_swa

    def get_metadata_builder(self, _):
        return self.builder

    def build_metadata(self, common, _):
        result = self.build(self.builder, 0, common)
        self.observations.append((common, result, self.plan_swa(common, result)))
        return result


class FirstSwaGroup:
    layer_names = ("first-swa",)

    def get_metadata_builder(self, _):
        return NS(supports_update_block_table=False)

    def build_metadata(self, common, _):
        return common


class CPUWorkerState:
    def __init__(self, config, _model, _encoder_cache, _device):
        self.vllm_config = config
        self.max_model_len = config.model_config.max_model_len
        self.max_num_reqs = config.scheduler_config.max_num_seqs
        self.max_num_tokens = config.scheduler_config.max_num_batched_tokens
        self.supports_mm_inputs = False

    def add_request(self, _req_index, _request):
        pass


@unittest.skipUnless(INSTALLED or (importlib.util.find_spec("torch") and importlib.util.find_spec("numpy")),
                     "requires real CPU torch and numpy")
class MixedStepTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if INSTALLED:
            spec = importlib.util.find_spec("vllm")
            if spec is None or spec.origin is None:
                raise RuntimeError("Installed vLLM package is missing")
            cls.site = Path(spec.origin).resolve().parent.parent
            receipt = json.loads((KIT / RECEIPT).read_text())
            if receipt["variant"] != INSTALLED:
                raise ValueError("Installed ctx receipt does not match the requested test variant")
            overlay_pins(KIT, {"vllm": cls.site}, {
                rel: record for entry in load_series()
                for rel, record in entry["files"].items()
            })
            cls.variants = {
                INSTALLED: {rel: (cls.site / rel).read_bytes() for rel in receipt["files"]},
            }
        else:
            scratch = tempfile.TemporaryDirectory()
            cls.addClassCleanup(scratch.cleanup)
            cls.site = Path(scratch.name)
            stage_r18b(cls.site)
            cls.variants = dict(local_sources(cls.site))

    def replay(self, variant, sources, *, wide_decode, trimmed, with_adapter, daily_case=None):
        import numpy as np
        import torch

        def extract(path, *names):
            content = sources.get(path)
            if content is None:
                content = (self.site / path).read_bytes()
            node = ast.parse(content)
            for name in names:
                node = find(node.body, name)
            return node

        def bind_class(path, owner, base, *names):
            cls = extract(path, owner)
            cls.bases = [ast.Name(id=base, ctx=ast.Load())]
            cls.body = [find(cls.body, name) for name in names]
            run([cls], scope)

        def prefill_chunk(start, stop, q, q_cpu, lens, compressed, upper, table, ratio,
                          *, query_slice, skip_kv_gather, **kwargs):
            return (start, stop, query_slice, skip_kv_gather, upper[start:stop].tolist(),
                    table[start:stop, 0].tolist(), q_cpu[start:stop + 1].tolist())

        def gather_replay(q, dropped, lens, starts, positions, slots, stride, rows,
                          kept_q, kept_positions, kept_slots, kept_stride, kv_start,
                          window, **kwargs):
            # CPU substitute for just the Triton gather launch.
            for req in range(len(lens)):
                out = slice(int(q[req] - dropped[req]), int(q[req + 1] - dropped[req + 1]))
                indices = torch.arange(q[req + 1] - (out.stop - out.start), q[req + 1])
                kept_q[req + 1] = out.stop
                rows[out], kept_positions[out] = indices, positions[indices]
                kept_slots[:, out] = slots[:, indices]
                kv_start[req] = starts[req]
                if dropped[req + 1] > dropped[req]:
                    kv_start[req] = max(starts[req], lens[req] - window)

        def prepare_uniform(lens, flat_lens, table, flat_table, queries, rows, next_n):
            # CPU substitute for the uniform flattening kernel.
            flat_lens[:rows] = (lens[:, None] - next_n + 1 + torch.arange(next_n)).flatten()
            flat_table[:rows] = table.repeat_interleave(next_n, dim=0)
            queries[:rows] = 1

        deltas = {}
        for module in (GPU + "dsv41_ctx_bucket.py", MLA + "ctx_workspace.py"):
            if module in sources:
                exec(sources[module], deltas)
        scope = dict(
            deltas, __name__=__name__, torch=torch, np=np, dataclass=dataclass, field=field,
            enum=enum, replace=replace, Mapping=dict, CPUWorkerState=CPUWorkerState,
            MambaSpec=type("MambaSpec", (), {}),
            triton=NS(cdiv=cdiv), cdiv=cdiv, ceil=ceil,
            envs=NS(VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=512),
            current_platform=NS(is_cuda=lambda: True, is_device_capability_family=lambda cap: cap == 80),
            _supports_native_decode=lambda _: False, is_deep_gemm_supported=lambda: False,
            get_compressed_slot_mapping=lambda tokens, slots, *a, **k: slots,
            build_prefill_chunk_metadata=prefill_chunk,
            tp_prefill_row_sharding_supported=lambda *a: False,
            UvaBufferPool=lambda *_: NS(
                copy_to_uva=torch.from_numpy,
                copy_to_gpu=lambda values, *, out: out.copy_(torch.from_numpy(values)),
            ),
            create_forward_context=lambda metadata, config, **kw: NS(metadata=metadata, **kw),
            BatchDescriptor=NS, build_slot_mappings_by_layer=lambda slots, _: slots,
            _gather_replay_batch_kernel={(3,): gather_replay}, PAD_SLOT_ID=-1,
            _PREPARE_UNIFORM_DECODE_KERNEL=prepare_uniform,
            DeepseekSparseSWAMetadataBuilder=type("SWABuilder", (), {}),
        )
        run([
            extract("vllm/config/compilation.py", "CUDAGraphMode"),
            extract("vllm/v1/attention/backend.py", "CommonAttentionMetadata"),
            extract("vllm/v1/attention/backends/utils.py", "split_decodes_and_prefills"),
            extract(GPU + "attn_utils.py", "build_attn_metadata"),
            extract(GPU + "model_states/interface.py", "ModelSpecificAttnMetadata"),
            extract(MODEL_STATE, "ReplayAttnMetadata"),
            extract(REPLAY_LAYERS, "ReplayBatch"),
            *(extract(INDEXER, name) for name in (
                "get_max_prefill_buffer_size", "dense_logits_rows", "DeepseekV32IndexerPrefillMetadata",
                "DeepSeekV32IndexerDecodeMetadata", "DeepseekV32IndexerMetadata",
            )),
            extract(MLA + "sparse_swa.py", "DeepseekSparseSWAMetadata", "get_prefill_chunk_plan"),
        ], scope)
        bind_class(INDEXER, "DeepseekV32IndexerMetadataBuilder", "object",
                   "build", "_prefill_split_seq_lens", "_split_indexer_prefill_chunks",
                   "_prepare_global_decode_seq_lens", "_prepare_decode_tensors")
        bind_class(REPLAY_LAYERS, "DecoderReplayLayers", "object", "__init__")
        bind_class(GPU + "model_states/default.py", "DefaultModelState", "CPUWorkerState", "prepare_attn")
        bind_class(MODEL_STATE, "DeepseekV41ModelState", "DefaultModelState",
                   "__init__", "add_request", "prepare_attn", "_upload_replay_start",
                   "_build_attn_metadata", "_prepare_replay_batch", "_kept_input_batch")
        mode = scope["CUDAGraphMode"]
        capacity = {"daily": SHORT, "bucket": 524_288}.get(variant, WIDE)
        cfg = config(capacity)
        cfg.parallel_config.data_parallel_size = 1
        cfg.parallel_config.tensor_parallel_size = 4
        cfg.speculative_config = NS(enable_adaptive_verification=False)
        cfg.compilation_config = NS(cudagraph_decoder_replay=True, cudagraph_mode=mode.FULL_DECODE_ONLY)
        cfg.aux_output_config = NS(enable_return_routed_experts=False)
        cfg.lora_config = NS(target_modules=["wo_b"], max_loras=1)
        bucket_on = variant in ("bucket", "combined")
        workspace_on = variant in ("workspace", "combined")
        with patch.dict(os.environ, {"DSV41_CTX_WORKSPACE": str(int(workspace_on))}):
            fixed = workspace_on and scope["ctx_workspace_enabled"](cfg, scope["current_platform"])
        self.assertEqual(fixed, workspace_on)

        prefill_len, decode_queries = daily_case or (510_512, (1, 3))
        decode_len = SHORT + 1 if wide_decode else 10_001
        second_decode_len = 4096 if daily_case else 900
        seq_lens = torch.tensor([decode_len, second_decode_len, prefill_len], dtype=torch.int32)
        upper_bounds = seq_lens.clone()
        if daily_case:
            upper_bounds[:2] += 2  # Conservative CPU bounds can exceed the live lengths.
        offsets = np.array([0, decode_queries[0], sum(decode_queries), 516], dtype=np.int32)
        slots = torch.arange(516).reshape(1, -1) + 1000
        positions = torch.cat([torch.arange(length - rows, length)
                               for length, rows in zip(seq_lens, np.diff(offsets), strict=True)])
        batch = Batch(
            516, 516, torch.from_numpy(offsets), offsets, 512, positions, None, None,
            seq_lens, upper_bounds, 3, np.arange(3), np.array([False, False, True]),
            None, None, None, scope["DecodeContextBucket"].EAGER if bucket_on else None,
        )
        # Page IDs are independent of the allocated table stride.
        table = torch.arange(cdiv(capacity, 128), dtype=torch.int32).expand(3, -1).clone()
        table += torch.arange(3, dtype=torch.int32)[:, None] * cdiv(WIDE, 128)
        observations = []
        eager_calls = []
        select = self.cpu_decode_selector(filtered=True) if daily_case else None
        # r18b binds the replay context at worker initialization for both base and
        # adapter requests. Punica uses it later, during the model forward.
        def lora_context(_rows, _num_tokens):
            return nullcontext()

        wrapper = NS(make_token_replay_context=lambda: lora_context)
        layers = scope["DecoderReplayLayers"](
            128, None, None, {"indexer"}, "first-swa", get_lora_wrapper=lambda: wrapper,
        )
        model = NS(token_lookback_depth=0, decoder_replay_layers=layers)
        state = scope["DeepseekV41ModelState"](cfg, model, None, torch.device("cpu"))
        self.assertIs(layers.lora_context, lora_context)
        self.assertIsNone(state._has_lora_np)
        state._replay = (0, None)
        state._kept_slot_mappings = torch.zeros_like(slots)
        for idx, replay_start in enumerate((100, 200, prefill_len - 512)):
            state.add_request(idx, NS(
                replay_start=replay_start,
                lora_request=NS(lora_int_id=1) if idx == 2 and with_adapter else None,
                sampling_params=(NS(prompt_logprobs=1, prompt_logprob_token_ids=None)
                                 if idx == 2 and not trimmed else None),
            ))
        for ratio in (1, 2):
            def indexer_group():
                builder = scope["DeepseekV32IndexerMetadataBuilder"]()
                builder.__dict__.update(
                    vllm_config=cfg, compress_ratio=ratio, use_pcp=False, use_shardq=False,
                    pcp_world_size=1, dcp_rank=0, dcp_world_size=1, cp_kv_cache_interleave_size=1,
                    compressed_cp_interleave_size=1, compressed_slot_mapping_buffer=None,
                    kv_cache_spec=NS(block_size=128, num_states=128 // ratio),
                    decode_threshold=6, num_speculative_tokens=5, use_adaptive_verification=False,
                    use_flattening=True, supports_varlen=False, use_device_decode_metadata=False,
                    _fixed_prefill_workspace=fixed, fused_mqa_topk_eligible=False,
                    max_prefill_buffer_size=(scope["INDEXER_KEY_ROWS"] if fixed else
                                             scope["get_max_prefill_buffer_size"](cfg) // ratio),
                    expanded_block_table_buffer=torch.empty((48, table.size(1)), dtype=torch.int32),
                    scheduler_metadata_buffer=None, arange_buffer=torch.arange(48, dtype=torch.int32),
                    supports_update_block_table=False,
                    **{key: torch.zeros(48, dtype=torch.int32) for key in (
                        "decode_lens_buffer", "per_req_decode_lens_buffer", "decode_seq_lens_buffer")},
                )
                plan_indexer = builder._split_indexer_prefill_chunks

                def check_indexer_plan(keys, queries, rows, *args, **kwargs):
                    self.assertEqual(kwargs.get("strict_workspace", False), fixed)
                    if fixed:
                        self.assertEqual(rows, 8_388_608)
                    return plan_indexer(keys, queries, rows, *args, **kwargs)

                builder._split_indexer_prefill_chunks = check_indexer_plan

                def plan_swa(common, result):
                    first = result.num_decodes
                    ends = common.seq_lens_cpu_upper_bound[first:]
                    queries = torch.diff(common.query_start_loc_cpu[first:])
                    metadata = NS(num_prefills=len(ends), prefill_seq_lens_cpu=ends,
                                  prefill_query_lens_cpu=queries, prefill_max_model_len=capacity,
                                  prefill_window_size=128, prefill_max_num_batched_tokens=2048)
                    kwargs = {"workspace_rows": scope["MLA_GATHER_ROWS"]} if fixed else {}
                    return scope["get_prefill_chunk_plan"](metadata, ratio, 4, True, **kwargs)

                return IndexerGroup(builder, scope["DeepseekV32IndexerMetadataBuilder"].build,
                                    observations, plan_swa)

            observations.clear()
            state._replay_attn_groups = ([[indexer_group()]], [[FirstSwaGroup()]])
            state.prepare_attn(batch, mode.NONE, (table,), slots, [[indexer_group()]],
                               NS(kv_cache_groups=[object()]))
            self.assertEqual(len(observations), 2 if trimmed else 1)
            for (common, result, plan), prefill_rows in zip(observations, (512, 128)):
                self.assertEqual((result.num_decodes, result.num_decode_tokens, result.num_prefills,
                                  result.num_prefill_tokens), (2, 4, 1, prefill_rows))
                batch_bound = int(upper_bounds.max().item())
                self.assertEqual(result.max_seq_len, batch_bound)
                self.assertEqual(result.prefill.max_prefill_seq_len, prefill_len)
                expected_lens = [end // ratio for length, queries in
                                 zip(seq_lens[:2].tolist(), decode_queries, strict=True)
                                 for end in range(length - queries + 1, length + 1)]
                self.assertEqual(result.decode.seq_lens.flatten().tolist(), expected_lens)
                expected_width = None
                if bucket_on:
                    expected_width = batch_bound if daily_case else max(SHORT, decode_len)
                self.assertEqual(getattr(result.decode, "max_seq_len", None), expected_width)
                stride = cdiv(SHORT if bucket_on and not wide_decode else capacity, 128)
                self.assertEqual(result.decode.block_table.stride(0), stride)
                request_rows = [0] * decode_queries[0] + [1] * decode_queries[1]
                self.assertTrue(torch.equal(result.decode.block_table, table[request_rows, :stride]))
                if select is not None:
                    eager_calls.append(select(extract(INDEXER_OP, "sparse_attn_indexer"),
                                              result.decode, result.max_seq_len, ratio))
                self.assertEqual([(start, stop, rows, pages, q)
                                  for start, stop, _, _, rows, pages, q in result.prefill.chunks],
                                 [(2, 3, [prefill_len // ratio], [table[2, 0].item()],
                                   [4, 4 + prefill_rows])] * len(result.prefill.chunks))
                expected_q = list(range(prefill_rows))
                self.assertEqual([i for chunk in result.prefill.chunks
                                  for i in range(chunk[2].start, chunk[2].stop)], expected_q)
                self.assertEqual([chunk[3] for chunk in result.prefill.chunks],
                                 [False] + [True] * (len(result.prefill.chunks) - 1))
                self.assertEqual(plan, [(0, 1, prefill_len // ratio,
                                        prefill_len // ratio + prefill_rows + 127)])
                self.assertIs(getattr(common, "indexer_context_bucket", None),
                              batch.indexer_context_bucket)
            if trimmed:
                replay = layers.replay_batch
                self.assertEqual(replay.forward_context.cudagraph_runtime_mode, mode.NONE)
                kept = torch.cat((torch.arange(4), torch.arange(388, 516)))
                self.assertTrue(torch.equal(replay.rows, kept))
                self.assertTrue(torch.equal(replay.forward_context.slot_mapping, slots[:, kept]))
                self.assertEqual(state._kept_kv_start[:batch.num_reqs].tolist(),
                                 [0, 0, prefill_len - 128])
            else:
                self.assertIsNone(layers.replay_batch)
        self.assertFalse(torch.cuda.is_initialized())
        return eager_calls

    def check_variants(self, *, trimmed):
        for variant, sources in self.variants.items():
            for wide in (False, True):
                for with_adapter in (False, True):
                    with self.subTest(variant=variant, wide_decode=wide, with_adapter=with_adapter):
                        self.replay(variant, sources, wide_decode=wide, trimmed=trimmed,
                                    with_adapter=with_adapter)

    def test_mixed_prefill_and_decode(self):
        self.check_variants(trimmed=False)

    def test_decoder_replay_rebuilds_mixed_metadata_for_kept_rows(self):
        self.check_variants(trimmed=True)

    def test_eager_selector_matches_daily_for_mixed_batches_and_decoder_replay(self):
        variants = {name: sources for name, sources in self.variants.items()
                    if name in ("bucket", "combined")}
        if not variants:
            self.skipTest("requires a bucket patch")
        for prefill_len, queries, width in ((8_000, (2, 2), 10_003),
                                           (12_288, (1, 3), 12_288),
                                           (SHORT, (1, 3), SHORT)):
            args = dict(wide_decode=False, trimmed=True, with_adapter=True,
                        daily_case=(prefill_len, queries))
            daily = None if INSTALLED else self.replay("daily", {}, **args)
            for variant, sources in variants.items():
                with self.subTest(variant=variant, bound=width, queries=queries):
                    calls = self.replay(variant, sources, **args)
                    self.assertEqual(len(calls), 4)  # Mixed forward and kept replay, both ratios.
                    for call in calls:
                        self.assertEqual(call.logits.shape, (4, width))
                        self.assertEqual(call.selector, "native" if width == SHORT else "torch")
                    if daily is not None:
                        for actual, parent in zip(calls, daily, strict=True):
                            self.assert_same_decode_call(actual, parent)

    def assert_same_decode_call(self, actual, daily):
        import torch

        self.assertEqual((actual.operands, actual.selector, actual.grid),
                         (daily.operands, daily.selector, daily.grid))
        torch.testing.assert_close((actual.logits, actual.lens, actual.indices),
                                   (daily.logits, daily.lens, daily.indices), rtol=0, atol=0)

    def cpu_decode_selector(self, *, filtered=False):
        import torch

        overlays = KIT / "overlays"
        attn = ((self.site if INSTALLED else overlays / "dsv41_attn_port") /
                "dsv41_attn_port")
        qv = Path("/opt/qv") if INSTALLED else overlays / "rootfs/opt/qv"
        runtime = ast.parse((qv / "indexer_runtime.py").read_bytes()).body
        common = ast.parse((qv / "indexer_common.py").read_bytes()).body
        glue_tree = ast.parse((attn / "topk_glue.py").read_bytes())
        integration = ast.parse((attn / "integration.py").read_bytes())
        forward = next(n for n in ast.walk(integration)
                       if isinstance(n, ast.FunctionDef) and n.name == "forward")
        scorer = ast.parse(
            (self.site / "vllm/v1/attention/ops/mqa_logits_triton.py").read_bytes())
        candidates = ast.parse((self.site / CANDIDATE_BLOCKS).read_bytes())
        rows, k = 4, 512

        class Launch:
            def __init__(self, cpu):
                self.cpu = cpu
                self.grid = None

            def __getitem__(self, grid):
                self.grid = grid
                return self.cpu

        def score(*args, **kwargs):
            logits = args[7]
            if filtered:
                # Retained blocks tie at the top-k cutoff. The dropped block
                # would win without the candidate mask.
                logits[:, :1536] = 1
                logits[:, 512:1024] = 2
            else:
                logits[:, :1024] = torch.arange(1024, dtype=torch.float32)

        def candidate_flags(ids, starts, flags, _rs, _cs, _ss, _width, nblocks,
                            _block_size, _k, has_starts, repeat):
            self.assertIsNone(starts)
            self.assertEqual((has_starts, repeat), (False, 1))
            flags.zero_().scatter_(1, ids.long().clamp(max=nblocks), 1)

        def mask_candidates(logits, starts, ends, flags, _rs, _cs, _ss, _es,
                            width, _nblocks, block_size, has_starts, repeat, _tile):
            self.assertIsNone(starts)
            self.assertEqual((has_starts, repeat), (False, 1))
            cols = torch.arange(width)
            keep = flags[:, cols // block_size].bool() & (cols < ends[:, None])
            logits.masked_fill_(~keep, -torch.inf)

        def mask(x, lens, masked, width, *_):
            masked.copy_(x)
            masked.masked_fill_(torch.arange(width) >= lens, -torch.inf)

        def store(columns, lens, out, *_args, **_kwargs):
            out.copy_(columns.masked_fill(torch.arange(k) >= lens, -1))

        def unexpected(*_):
            self.fail("the decode must enter the SM80 glue wrapper")

        scope = dict(torch=torch, functools=functools, sm80=lambda: True,
                     triton=NS(cdiv=cdiv, next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
                     _mask=Launch(mask), _store=Launch(store),
                     _candidate_flags_kernel=Launch(candidate_flags),
                     _mask_candidates_kernel=Launch(mask_candidates),
                     _fp8_paged_mqa_logits_kernel=Launch(score), _get_e4m3fn_bf16_lut=lambda _: None,
                     original_topk=unexpected)
        run([find(glue_tree.body, "supported"), find(glue_tree.body, "run")], scope)
        glue = NS(supported=scope["supported"], run=scope["run"])
        scope.update(topk_glue=glue,
                     need=lambda ok, msg: self.assertTrue(ok, msg))
        row_allowlist = next(n for n in common if isinstance(n, ast.Assign)
                             and ast.unparse(n.targets[0]) == "ROWS")
        run([row_allowlist, find(runtime, "supported"), find(runtime, "Binding"), forward,
             find(scorer.body, "fp8_paged_mqa_logits_triton"),
             find(candidates.body, "apply_candidate_mask")], scope)
        self.assertIn(rows, scope["ROWS"])
        def native(x, lens, _values, _ids, out, _hist, _state, _counts):
            self.assertTrue(scope["supported"](torch, x, lens, 1, out, k))
            self.assertEqual((x.shape, x.stride(), x.storage_offset(), x.dtype),
                             ((rows, SHORT), (SHORT, 1), 0, torch.float32))
            store(x.topk(k, dim=-1).indices, lens, out)

        # The sealed r18b image's Binding takes no rows argument; its default is ROWS.
        binding = scope["Binding"](torch, NS(run=native), torch.device("cpu"))
        binding.on = True
        binding.install(glue)
        out = torch.empty((rows, k), dtype=torch.int32)
        scope.update(
            has_decode=True, kv_cache_as_quant_view=lambda kv, *_: kv, head_dim=128,
            use_fp4_cache=False, num_decode_tokens=rows, q_scale=None, chunk_decode=False,
            current_platform=NS(is_xpu=lambda: False), is_deep_gemm_supported=lambda: False,
            q_quant=torch.empty((rows, 16, 128), dtype=torch.uint8),
            weights=torch.empty((rows, 16)),
            topk_tokens=k, topk_indices_buffer=out, topk_backend="torch",
            candidate_blocks=torch.tensor([[0, 2]] * rows, dtype=torch.int32) if filtered else None,
            candidate_block_size=512, candidate_write=False,
            _apply_candidate_mask=scope["apply_candidate_mask"],
            get_indexer_topk=lambda _: functools.partial(scope["forward"], NS(_backend="torch")),
        )

        def decode(op, metadata, common_max, ratio):
            branch = next(n for n in op.body if isinstance(n, ast.If)
                          and ast.unparse(n.test) == "has_decode")
            call = ast.parse("def decode(kv_cache): pass").body[0]
            call.body = [branch]
            run([call], scope)
            cache = torch.empty((1, 128 // ratio, 1, 132), dtype=torch.uint8)
            scope["attn_metadata_narrowed"] = NS(decode=metadata, max_seq_len=common_max)
            original = glue.run
            inputs = []

            def observe(x, lens, next_n, indices, topk):
                signatures = tuple((tuple(t.shape), t.stride(), t.storage_offset(), t.dtype)
                                   for t in (x, lens, indices))
                inputs.append((*signatures, next_n, topk))
                if filtered:
                    self.assertTrue(x[:, 512:1024].isneginf().all())
                    self.assertTrue((x[:, :512] == 1).all())
                    self.assertTrue((x[:, 1024:1536] == 1).all())
                inputs.append((x.clone(), lens.clone()))
                return original(x, lens, next_n, indices, topk)

            before = binding.calls, binding.fallbacks, binding.eligible_calls
            with (patch.object(glue, "run", observe),
                  patch.object(torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True)):
                scope["decode"](cache)
            self.assertEqual(len(inputs), 2)
            after = binding.calls, binding.fallbacks, binding.eligible_calls
            selector = "native" if after[0] > before[0] else "torch"
            self.assertEqual(tuple(a - b for a, b in zip(after, before, strict=True)),
                             (1, 0, 1) if selector == "native" else (0, 1, 0))
            return DecodeCall(inputs[0], selector, scope["_fp8_paged_mqa_logits_kernel"].grid,
                              *inputs[1], out.clone())

        return decode

    def test_ampere_decode_allocation_reaches_the_sealed_binding(self):
        import torch

        if not ({"bucket", "combined"} & self.variants.keys()):
            self.skipTest("requires a bucket patch")
        select = self.cpu_decode_selector()
        rows, k = 4, 512

        def decode(source, width, lengths, table_width, common_max, ratio=1):
            table = torch.zeros((rows, table_width // 128), dtype=torch.int32)
            metadata = NS(seq_lens=lengths // ratio, decode_lens=torch.ones(rows, dtype=torch.int32),
                          requires_padding=False, block_table=table,
                          max_seq_len=width, global_seq_lens=None)
            return select(find(ast.parse(source).body, "sparse_attn_indexer"), metadata, common_max, ratio)

        lengths = torch.tensor([8192, 4096, SHORT, 2048], dtype=torch.int32).reshape(rows, 1)
        expected = torch.arange(1023, 511, -1, dtype=torch.int32).expand(rows, k)
        for variant, sources in self.variants.items():
            if variant == "workspace":
                continue
            capacity = WIDE if variant == "combined" else 524_288
            helper = {}
            exec(sources[GPU + "dsv41_ctx_bucket.py"], helper)
            lane = helper["DecodeContextBucket"]
            width_for = helper["decode_max_seq_len"]
            source = sources[INDEXER_OP]
            with self.subTest(variant=variant):
                for ratio in (1, 2):
                    width = width_for(lane.SHORT, capacity, lengths.flatten(), rows)
                    call = decode(source, width, lengths, SHORT, capacity, ratio)
                    self.assertEqual(call.logits.shape, (rows, SHORT))
                    self.assertEqual((call.selector, call.grid), ("native", (rows, 2048)))
                    torch.testing.assert_close(call.indices, expected)
                    if not INSTALLED:
                        daily = decode((self.site / INDEXER_OP).read_bytes(), None,
                                       lengths, SHORT, SHORT, ratio)
                        self.assert_same_decode_call(call, daily)
                long = lengths.clone()
                long[2] += 1
                width = width_for(lane.EAGER, capacity, long.flatten(), rows)
                call = decode(source, width, long, capacity, capacity)
                self.assertEqual(call.logits.shape, (rows, SHORT + 1))
                self.assertEqual(call.selector, "torch")
                off = decode(source, None, lengths, capacity, capacity)
                self.assertEqual(off.logits.shape, (rows, capacity))
                self.assertEqual(off.selector, "torch")
                torch.testing.assert_close(off.indices, expected)
                if not INSTALLED:
                    parent = decode((self.site / INDEXER_OP).read_bytes(), None, lengths, capacity, capacity)
                    self.assert_same_decode_call(off, parent)
        self.assertFalse(torch.cuda.is_initialized())
