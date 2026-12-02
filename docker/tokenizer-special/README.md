# DeepSeek V4.1 serving tokenizer

The tokenizer child builds from local image ID `sha256:29a2de2d093f5d8e35e067e7a64c404a0e39bb800a56e0498676e43b8a3ec7c3`. Its three Python source changes come from vLLM commit `6cddaa4dd48c6494433765f318ff6efcbc5e9be0`, parent `f794b8ad7b22061c4bb40a9c0ca35b95b1a772b0`. The repaired tokenizer represents added-token spellings in message text as ordinary BPE. The template retains ownership of its structural IDs and placeholders for image parts. [Upstream source and copyright](https://github.com/vllm-project/vllm/commit/6cddaa4dd48c6494433765f318ff6efcbc5e9be0), [Apache-2.0 licence](../../licenses/Apache-2.0.txt).

The backport keeps the earlier renderer superclass, existing tool-reference name handling and the installed all-tools system listing. Its installer verifies all three input hashes, stages and parses the outputs, then verifies their hashes before installing them together in a Docker image layer. [Patch 0027](../../patches/vllm/0027-tokenize-client-content-as-text.patch), [file digests](pins.json).

Run the build on Linux with the parent image already present. Pass an absolute path to the model tokenizer directory and a fresh output directory to the offline checks. The first container records ordinary token IDs from the parent. The second runs the regression checks only on the patched child. Both use the checkpoint mounted read-only and expose no GPUs.

```sh
bash docker/tokenizer-special/build.sh
bash docker/tokenizer-special/check.sh "$model_directory" "$results_directory"
```

The December 2 UTC CPU results record the tokenizer checks. The production profile selected this child image later the same day. [Production check](../../bench/results/2026-12-02-512k-api/production.json). [Reported checks](../../bench/results/2026-12-02-tokenizer-special/NOTES.md).
