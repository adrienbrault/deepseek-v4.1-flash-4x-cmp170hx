# December 10, 2026 UTC qualification

The four-card serving configuration shards decode indexer steps from 12 rows. All four ranks score and select keys for their share of evenly divisible batches. The earlier threshold was 24 rows. The model weights, adapter and verification policy were the same in both runs. [Serving configuration](../../../config/served.json) · [December 7 qualification](../2026-12-07-qualify/qualify.json)

The promoted image passed 90 strict gate checks. The benchmark recorded an advisory for variation across identical greedy requests. The qualification used the rank-one adapter mounted and sent requests to the base model name. The portable launcher defaults to base-only serving. [Qualification](qualify.json) · [Context and health checks](gate.txt)

GHCR published the qualified image under `2026-12-10-15950dea268a` and `latest`. The two Python overlay sources in the public checkout differ from the image only in comments and a module docstring. [Registry digest](publish.json)
