# Reproducing the recorded serving definition

## December 2 front+tail serving profile with a 512K API budget

Use Python 3.10+ and `bash scripts/serve.sh --print` to validate all serving-overlay and policy hashes and print the portable profile. Each container mount names its local input. Obtain the external original model, the A4NX pack, the hybrid base’s original non-routed shards and rank-one adapter separately. Resolve the 64 GiB GPU serial locally. [Sources](../THIRD_PARTY.md) · [88 indexed shard digests](../config/front-tail-model/shards.json).

Run `python3 scripts/assemble_front_tail.py --base-dir BASE --official-dir OFFICIAL --a4nx-dir A4NX --out-dir EMPTY_VIEW`. BASE is the existing hybrid input with official non-routed and MTP weights, EXL3 quantization metadata and tokenizer. The assembler replaces every routed layer and retains the model licences. Compare each output shard with the published SHA-256 before use. [Target model configuration](../config/front-tail-model/config.json).

The final native image extends parent `sha256:60f8da4c1a0c0333f62ba1dbdba38a7a766eaf259156b762ce407f4775e48ceb`. With that parent available locally as `dsv41:k4-tc-r2`, run the four builds below in order. The first builds the native libraries, the second checks their binary digests, and the third adds capacity-aware stock Marlin. The fourth builds the tokenizer child. The native parent image ID was `sha256:29a2de2d093f5d8e35e067e7a64c404a0e39bb800a56e0498676e43b8a3ec7c3`. Docker image IDs refer to local builds. External parent build inputs and the adapter remain prerequisites for independent reproduction.

```sh
sh docker/front-tail/a4nx-rung1-r1/build.sh
bash docker/front-tail/a4nx-hybrid-r1/build_image.sh
bash docker/front-tail/mxfp4-capmap-r1/build.sh
bash docker/tokenizer-special/build.sh
python3 scripts/check-source-package.py
```

The tokenizer build uses that native image and produced child `sha256:4f22494bbff3a020fb4246e1f58e5c5acc44369826d9c636b530e13047bd05db`. Mount the verified long-decode graph modules and API overlays at the destinations in the serving plan alongside the remaining piecewise modules, sparse tables and policies. The API caps rendered input plus requested output at 524,288 tokens. The engine is configured for 1,048,576 tokens. The parameterized plan records the full model-server command, internal loopback port, graph settings, NVIDIA caps and NUMA layout. The production host also supplies its supervisor, access proxy and boot-time hardware checks. [Tokenizer build](../docker/tokenizer-special/README.md) · [Runtime overlays](../config/served.json) · [Production receipt](../bench/results/2026-12-02-long-decode/production.json).

## Historical record

The November 24 archived export records current-r18b. [Historical headline and configuration](../bench/results/2026-11-24-current-r18b-headline/NOTES.md). It contains the arguments reconstructed from the redacted incumbent, the vLLM 0.34.0 derivation and the sealed r18b policy. The recorded installed image ID and the pinned release manifest digest are distinct. The release image is the first layer of the [Dockerfile](../docker/r18/Dockerfile). The rest of the image depends on the inputs below.

## Inspect the plan

Use a Linux x86-64 machine with four memory-unlocked CMP 170HX GPUs and the NVIDIA container runtime for serving. Use four Gen2 x16 links and a 175 W cap per card to compare to the headline boot. Keep the checkpoint, adapter, two Engram tables and writable compiler caches outside the repository. Copy [`scripts/host.env.example`](../scripts/host.env.example) to ignored `scripts/host.env` for local input paths.

```sh
bash scripts/serve.sh --print
bash scripts/serve.sh --check
python3 scripts/check-source-package.py
python3 bench/plot.py --headline bench/results/2026-11-24-current-r18b-headline/summary.json
```

`--print` emits the parameterized settings. `--check` verifies the policy hash and checks local directories, then reports missing export inputs. `--run` refuses while the authenticated lifecycle and required inputs are pending. The original lifecycle acquires the exclusive GPU lock, pins workers to their local CPUs, warms the server, checks ring activation and both adapter states, and owns cleanup. The portable launcher has no executor for that lifecycle.

## External build and launch inputs

| Required input | Available in this export | Remaining evidence or asset |
| --- | --- | --- |
| vLLM 0.34.0 for Linux amd64 | vLLM commit and registry digest in `config/served.json`, core source patches and checked source hashes | Base image and exact final build-context receipt for the installed image |
| EXL3 and build dependencies | vllm-exl3 and ExLlamaV3 revisions and licences, inherited and r18 integration patches, verified source-file hashes | Staged `vendor/vllm-exl3`, `vendor/exllamav3` and offline wheel set with original pins and notices |
| Native row store, cooperative MoE and bounded indexer | Integration and source selectors, native build scripts, digest checks and fixed640 delta | Qualified source snapshots, source receipts and rebuilt native seals |
| True-ring implementation | FlashInfer 0.7.3 base file hashes, CUDA delta, loader delta and gate harness | Pinned loader base, policy and extra geometry, native input bundles and original build receipt |
| Measured decode and eager prefill MoE | Runtime packages, graph guards and selectors | Measured stack libraries and authenticated seal, eager-prefill build source and original native receipt |
| Engine data and policy | SHA-verified adaptive verification and calibrated row setting | Complete launch configuration mount and tuned sparse-attention shape table |
| Model and adapter | EAQ revision, reference code and direction revision in [third-party pins](../THIRD_PARTY.md) | Full official weight revision, adapter build receipt and revision-specific terms for the unresolved model inputs |
| Host lifecycle | Sanitized bind targets, reconstructed environment and server arguments | Authenticated final argv and private lifecycle receipt for the seal |

The Dockerfile is for an assembled offline build context. It expects the [`docker/r18/`](../docker/r18/) source files, inherited [vllm-exl3 patches 0001–0009](../patches/vllm-exl3/) staged before 0010–0011, and the external `vendor/`, `offline/`, `native/` and `adaptive-verify/` inputs listed above. The pinned image default and true-ring build default reflect the recorded r18b recipe. An image built from this checkout alone would lack those external inputs. [Provenance and source inventory](PROVENANCE.md)

The local checks cover source bytes, Python syntax, the launch plan and archived measurements. Image build, native compilation, hardware acceptance and server execution require the external environment.
