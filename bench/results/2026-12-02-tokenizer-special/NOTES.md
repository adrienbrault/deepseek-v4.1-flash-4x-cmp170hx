# Offline DeepSeek V4.1 tokenizer checks

On December 2, 2026 UTC, the child of the promoted hybrid image passed CPU checks against the real checkpoint tokenizer. The child image ID is `sha256:4f22494bbff3a020fb4246e1f58e5c5acc44369826d9c636b530e13047bd05db`. This was a build and renderer check in offline containers. The production profile later selected this child. [Production receipt](../2026-12-02-512k-api/production.json). [Check receipt](cpu.json), [backport and build instructions](../../../docker/tokenizer-special/README.md).

The unmodified parent supplied reference IDs for four ordinary conversations. The child matched all 38, 43, 53 and 344 IDs for a simple request, pasted code, a conversation with retained reasoning and a structured tool call. The comparisons use the full token sequences. [Counts and SHA-256 values](cpu.json).

Further checks on the patched child covered literal BPE in source code, a typed text part, a tool response, reasoning text, DSML call structure and a genuine image part beside its literal spelling. Both synchronous and asynchronous chat renderer entry points returned token IDs. The image test checked placeholder count and ordering at the renderer’s model-specific template. Model inference, visual encoding and GPU throughput were outside the CPU test. [Functional checks](../../../docker/tokenizer-special/check.py).
