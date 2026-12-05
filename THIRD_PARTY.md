# Third-party attribution and pins

## December 2 model and native code

| Input | Revision and role | Licence |
|---|---|---|
| [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/1bae0e1088993b9b82de08f59de5be5a34e42170) | Official reference, non-routed weights and 24 MXFP4 expert layers. The deployment pins its assembled bytes separately. | [DeepSeek MIT](licenses/DeepSeek-MIT.txt) |
| [Matt Belli’s A4NX checkpoint](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB/tree/c58b32dc33dbc7051b3cfd2080f8cc7802c46603) | Thirteen 2.5d3.0 expert shards and three 3.0 shards. | [Matt Belli MIT](licenses/Matt-Belli-MIT.txt) and [upstream notices](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB/blob/c58b32dc33dbc7051b3cfd2080f8cc7802c46603/NOTICE.md) |
| [LibertAI EXL3 3.5 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw/tree/04a492fc3b4d25ddbab8f2d2f07f235ec77c9010) | Source of the checked-in hybrid metadata. The assembler reads this metadata locally. | DeepSeek MIT in the upstream model snapshot |
| [Matt Belli’s TP3 A4NX integration](https://github.com/mattbelli/ds41-flash-3x80gb/tree/a97a277b04b29b7d5ba1735e06602b8d9beb8ce9) | Kernel integration, build helpers and notices used for the uneven TP4 port. | Repo MIT, kernel subtree Apache-2.0 with MIT codec portions. [Vendored licences and notices](docker/front-tail/a4nx-rung1-r1/vendor) |
| [Alex Brandes’s vLLM plugin kernel](https://github.com/AlexBrandes/vllm/tree/8fcc3cfa3be5b58c50899c6ee26b54a1aae0bee7) | Source of the routed Tensor Core kernel. The upstream notice also cites the separate plugin branch at `0342f80c51`. | Apache-2.0 |
| [Alex Brandes’s A4NX ExLlamaV3 fork](https://github.com/AlexBrandes/exllamav3/tree/6cfd44b2fca93bf5420f416a0c05e3563af2f4a0) | Codec reference derived from Turboderp’s ExLlamaV3. | [ExLlamaV3 MIT](docker/front-tail/a4nx-rung1-r1/vendor/licenses/exl3/LICENSE) |
| [canoziia’s SM80 implementation](https://github.com/canoziia/vllm-sm80/tree/14049d333576c1aeec232af3fc8111c295020d82) | Historical image included the optional decode extension. The source build uses stock Marlin. | [Apache-2.0 and source revision](docker/front-tail/mxfp4-v2-r1/NOTICE) |

vLLM runtime files retain Apache-2.0, vllm-exl3 retains AGPL-3.0-only, and original recipe scripts retain MIT. Local port changes specialize widths 384, 512 and 640, select INT8 activation variants, integrate layer-specific A4NX loading and use rank-specific unpadded Marlin banks. Runtime overlays add breakable mixed graph replay and preserve Engram, collectives, row statistics, LoRA and rank voting. [Source inventory](docs/SOURCE-INVENTORY.json) · [vllm-exl3 notice](licenses/vllm-exl3-NOTICE.txt).

The solo-prefill runner and ten modified API modules carry forward vLLM 0.34.0 at revision `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` under Apache-2.0. The API budget helper is original MIT code. The protocol modules retain their upstream FastChat attribution. [vLLM source](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca) · [Apache-2.0 licence](licenses/Apache-2.0.txt) · [Source hashes](docs/SOURCE-INVENTORY.json) · [Numbered patches](docs/PATCHES.md).

The four small-batch long-decode runtime files extend the Apache-2.0 vLLM graph manager, target runner, context selector and sparse indexer from the same revision. The ordered patch records the exact preimage hashes for the parent image and serving mounts. [Numbered patch](patches/vllm/0030-small-long-decode-graphs.patch) · [Source hashes](docs/SOURCE-INVENTORY.json) · [Apache-2.0 licence](licenses/Apache-2.0.txt).

The eight-session long-decode update to the same three runtime files and the two DeepSeek V4.1 model files with `max_tp_shards=1` remain Apache-2.0 vLLM code from revision `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`. The KV-spec field and its use by the native KV offload connector come from that revision's DeepSeek V4 model and offloading code. [0031](patches/vllm/0031-c8-long-decode-graphs.patch) · [0032](patches/vllm/0032-replicated-mla-kv-specs.patch) · [Source hashes](docs/SOURCE-INVENTORY.json) · [Apache-2.0 licence](licenses/Apache-2.0.txt).

## Source build

The Dockerfile fetches ExLlamaV3 and vllm-exl3 from their pinned public revisions. Native Engram batched reads and true-ring collective code derive from GNmac-lab at `bbaf3672914eb1bbbca11de685be5f0c150f577a` (MIT), with vLLM and FlashInfer 0.7.3 code under Apache-2.0. The bounded indexer adapts PyTorch’s CUDA top-k and sort at `08187d9e0fba026dc8217405802ab5381dc88d90` (BSD-3-Clause). The image uses the CUDA toolkit’s CCCL headers. The two ring timing receipts supply the shape table checked by the loader. [GNmac source](https://github.com/GNmac-lab/deepseek-v41-flash-1017-cmp170hx/tree/bbaf3672914eb1bbbca11de685be5f0c150f577a) · [Ring licences and policy](docker/native/ring) · [Engram notice](docker/native/runtime/row-store-NOTICE.md) · [PyTorch copyright and licence](docker/native/runtime/indexer/PYTORCH-LICENSE).

## Serving tokenizer child

vLLM contributors authored the V4.1 tokenizer and renderer correction in commit `6cddaa4dd48c6494433765f318ff6efcbc5e9be0` under Apache-2.0. The backport adapts this change to the earlier tool listing and renderer API used by the promoted parent. [Upstream change](https://github.com/vllm-project/vllm/commit/6cddaa4dd48c6494433765f318ff6efcbc5e9be0), [Apache-2.0 licence](licenses/Apache-2.0.txt), [source and build](docker/tokenizer-special/README.md).

## Historical record

Original recipe documentation and scripts use [MIT](LICENSE). Modified runtime files retain their own licences. This repository does not redistribute model weights, adapters or native binaries. The table below records the provenance of the earlier image chain.

| project | repository and exact pin | licence | role |
| --- | --- | --- | --- |
| vLLM | [vllm-project/vllm](https://github.com/vllm-project/vllm), `df3bd094aeea829f27baa0a5282830464f601d9f`; installed image ID `sha256:f760136967d6c4cac9f4de317e2b9a19a170d27519ddeb0ba9aad3e420ec3c27` | Apache-2.0 | Engine base and source overlays; f760 includes subsequent local modifications. |
| vllm-exl3 | [vcruz305/vllm-exl3](https://github.com/vcruz305/vllm-exl3), `3c60e6b45b5ec9e845b07aa70b4f974819010ffe` plus the exported patches and installed source snapshot | **AGPL-3.0-only** | EXL3 integration and cooperative-kernel loader. Modified sources and images retain applicable AGPL obligations. |
| ExLlamaV3 fork | [vcruz305/exllamav3](https://github.com/vcruz305/exllamav3), `d968d96dbe56072317329d573bd06e1403eb949b` | MIT | Kernels, mixed-K and cooperative MoE extensions; upstream Turboderp and contributors retain credit. |
| GNmac cooperative source | [GNmac-lab/deepseek-v41-flash-1017-cmp170hx](https://github.com/GNmac-lab/deepseek-v41-flash-1017-cmp170hx), baseline `bbaf3672914eb1bbbca11de685be5f0c150f577a`, loop-trim source `2ad5741ab1a278d64f33b842706a41717dfbf181` | MIT | Native source lineage and the first four cooperative trim ideas. Native layers five through eight are original local work. |
| Curtis tensor-core port | [CurtisAccelerate/DeepSeekv41-Flash-EXL3-TC-MoE](https://github.com/CurtisAccelerate/DeepSeekv41-Flash-EXL3-TC-MoE), `88eb6e13de0ea5491579fddb195116a4176f4bc7` | Apache-2.0; EXL3 codec MIT | DeepSeek shape port and original hook by Curtis White. |
| Morrowmake kernels | [Morrowmake/vllm-cmp170hx](https://github.com/Morrowmake/vllm-cmp170hx), `18305948acba3f4c4d912cdd56f2202d2ebd94e8` | Apache-2.0 | Tensor-core kernel/reference ancestry used by the Curtis port. |
| Morrowmake calibrated policy | [Morrowmake/vllm-cmp170hx](https://github.com/Morrowmake/vllm-cmp170hx), v1.0.2 plugin `e11b375ab98ce84a3ee5792364e21bc25dcc78fa` | Apache-2.0 | Calibrated depth policy and Engram methodology; pin recorded by the local release-provenance note. |
| EAQ routed experts | [Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1.1-2.9-bpw](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1.1-2.9-bpw), `aee640e2afba93be683bb5b9b420115fe7fbac20` | model terms require verification at this revision; earlier EAQ card recorded MIT | Routed experts of the releases before 2026-11-30; revision from the retained download manifest. No weights exported. |
| Official checkpoint | [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), full repository revision unresolved | MIT recorded by the original recipe; revision-specific notice unresolved | Attention, shared experts, head, DSpark draft and Engram tables in the earlier image chain. The current release pins revision `1bae0e1088993b9b82de08f59de5be5a34e42170` under the DeepSeek MIT licence (first table). |
| Heretic direction | [pqhaz/DeepSeek-V4.1-Flash-1017-heretic](https://huggingface.co/pqhaz/DeepSeek-V4.1-Flash-1017-heretic), `12d58ad0878b5008e80d720251adb969a0069412` | unresolved in retained non-output records | Direction used by the external rank-one adapter; no tensors exported. |
| SM80 overlay | [zebgop-ops/dsv41reap-pp](https://github.com/zebgop-ops/dsv41reap-pp), original upstream commit unresolved | Apache-2.0, supplied overlay licence retained | Ancestry of the r17 SM80, pipeline source-shadow and SSD row-store patches; 0xSero row-store attribution retained. |

## Notices retained with source

`licenses/` contains vLLM/SM80 Apache-2.0, ExLlamaV3 MIT, the vllm-exl3 AGPL text, its historical Apache text, NOTICE and third-party notices. The historical Apache file does not relicense vllm-exl3. The cumulative native series applies to the qualified MIT EXL3/GNmac source header whose hash is recorded in [the patch documentation](docs/PATCHES.md). The modified installed AGPL loader has additional local code; the exported source inventory records its exact bytes.

The local attention, row-statistics, wkv, dispatch, target/draft-argmax and r7a plugins are MIT orchestration and kernels over the pinned runtime APIs. Their file-level origins are in [SOURCE-INVENTORY.json](docs/SOURCE-INVENTORY.json). No claim is made that every file in f760 comes directly from the unmodified upstream commit.

## Historical attribution

The retained October documents and instruments also reference [LibertAIDAI's EXL3 pack](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw), the earlier Mia-AiLab EAQ v1 revision `45ee5d0f`, [CurtisAccelerate's checkpoint-layout recipe](https://github.com/CurtisAccelerate/DeepSeekv41-Flash-1017-EXL3-CMP170HX), [liumorrisclaw's NVMe recipe](https://github.com/liumorrisclaw/dsv41-flash-cmp170hx) and [cmpunlocker](https://github.com/amoghmunikote/cmpunlocker). Their full historical revision/licence receipts are not established by this export; those references are not pinned current build inputs. The upstream [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) project supplies the EXL3 format and MIT kernel ancestry.

The existing optional decode instrument fetches `MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks` at `6278ecb`, file `tests/bench_decode.py`, blob `d9b24cf29a56c6e215144b267bc874e428b9dcb4`, AGPL-3.0. It is not vendored or executed for the current qualification. See the historical instrument documentation before use.

## Official model documentation

The [DeepSeek-V4.1 technical report](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf) is retained in the official Flash repository at reference revision `314113f8a7dadb388215396ba5fbee2c610a04d6`. The [DSpark reference implementation](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/inference/model.py#L1022) is in `inference/model.py` at reference revision `1bae0e1088993b9b82de08f59de5be5a34e42170`. These paths and revisions come from the retained official-source survey. They establish documentation and reference-code links, not the unresolved installed official-weight revision. No remote URL check was performed for this update.

## Current-r7d MoE kernel stack

The original `dsv41_moe_stack` single-bank adapter, shared binding, semantic selectors and source generators are MIT. They originate in the `moe-stack-confirm-r1`, `moe-stack-live-r1`, `moe-rows-family-r1`, `moe-k2-fixed16-r1` and `c8-moe24-r1` source packets, with exact source commits and content hashes in [SOURCE-INVENTORY.json](docs/SOURCE-INVENTORY.json). The capture-only eager repair is pinned at `8a44b36ee5fd81ae0ae2f0fa9f50cbb4908a56be`. Native source derives from the pinned MIT ExLlamaV3/GNmac fixed640 series above; the two builders change dispatch guards/instantiations and retain the arithmetic bodies. K2 r2 reused r1's measured native bytes. The stack calls the existing modified vllm-exl3 integration, which remains AGPL-3.0-only. No native binary, model weight or private execution receipt is redistributed.


## Current-r7e eager prefill and current-r7f memory cap

The serving bootstrap, borrowed-workspace adapter, graph policy and identity seams are original MIT orchestration, pinned by source commit and SHA256 in [SOURCE-INVENTORY.json](docs/SOURCE-INVENTORY.json). `prefill-bitwise/layers.py` is Apache-2.0 and adapts GNmac's schedule hook from `GNmac-lab/deepseek-v41-flash-1017-cmp170hx` commit `2ad5741ab1a278d64f33b842706a41717dfbf181`. Its native `tc_moe_try` lineage is Morrowmake `vllm-cmp170hx` commit `a0c57b52376efd67c57735bc949d4bafa22ae29e`, Apache-2.0, instantiated for expert widths 512/640 and K2/K3, with the EXL3 MIT codec attribution retained. The runtime/native library remains external. The container-cap change is original MIT configuration. The existing **vllm-exl3 AGPL-3.0-only** licence still applies.

Headline code tasks derive from OpenAI HumanEval commit `b9453e8f1865df0a0057a1383767caa400acfbcf` (MIT), used only for performance without correctness scoring, on an ExLlamaV3 MIT source corpus. Their frozen SHA256 values are recorded in the exporter and each summary. No task statements, corpus text, model outputs or token IDs are exported by this workflow. Spec-Bench remains a separately supplied benchmark input; the exporter includes only numeric summaries and selection hashes.

## Current-r18b engine and runtime

| Input | Repository and pin | Licence and use |
| --- | --- | --- |
| vLLM 0.34.0 | [vllm-project/vllm](https://github.com/vllm-project/vllm), `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`; Linux amd64 image manifest digest `sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484` | Apache-2.0. Base for the port, scheduler, engine metrics and CUDA graph changes. The installed image ID is recorded separately in [the plan](config/served.json). |
| FlashInfer 0.7.3 | [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer), exact installed 0.7.3 inputs pinned by [file hashes](docker/r18/native/ring/flashinfer-073.json) in the vLLM release image above | Apache-2.0. PCIe IPC entry points and build ABI. Upstream Git revision unresolved in the retained receipt. |
| Ring all-reduce | [GNmac-lab/deepseek-v41-flash-1017-cmp170hx](https://github.com/GNmac-lab/deepseek-v41-flash-1017-cmp170hx), `bbaf3672914eb1bbbca11de685be5f0c150f577a`, `patches/patch_true_ring.py` | [GNmac-lab MIT kernel](licenses/GNmac-ring-MIT.txt) over FlashInfer Apache-2.0. The v0.34 port maps the existing row policy to the rebuilt FlashInfer variant. |
| Fair prefill | [Morrowmake/vllm-cmp170hx](https://github.com/Morrowmake/vllm-cmp170hx), donor queue `0af5991c009e0c3ff4181f026a8e7dffe1370b45` on vLLM base `330c5bffeeb48725c0502a351e8ead2b54bd81eb` | Apache-2.0 scheduler and step ideas, adapted locally for long-prefill allowance and short-request sharing. The donor snapshot's scheduler and step files are pinned by SHA256 `4a9314b76c7ee1b48a1579e2752bdd41c98bf6a424eba639083cac954c5f1eeb` and `c26055bc49cc6b2ee68f8455b75173b684a5c9100ba53ce86a7393f8d04595f7`; its exact plugin revision is unresolved. |
| vllm-exl3 ABI and coop replay | [vcruz305/vllm-exl3](https://github.com/vcruz305/vllm-exl3), `3c60e6b45b5ec9e845b07aa70b4f974819010ffe` plus the ordered patch series | **AGPL-3.0-only**. Retain the [licence](licenses/vllm-exl3-AGPL-3.0-only.txt), [upstream notice](licenses/vllm-exl3-NOTICE.txt) and corresponding source. Cooperative code retains the ExLlamaV3 and GNmac MIT ancestry. |

The r18 kit includes Apache-2.0 vLLM and SM80 changes and MIT runtime plugins. Its SSD and row-store code retains the credits to 0xSero, Morrowmake and GNmac established above. The overlay-series changes for decode replay, request timing and speculative counters extend Apache-2.0 vLLM. The TabbyAPI-style timing patch uses field names compatible with [TabbyAPI](https://github.com/theroyallab/tabbyAPI) and implements them in vLLM. File-level source revision, licence and content hashes are recorded in [the source inventory](docs/SOURCE-INVENTORY.json).
