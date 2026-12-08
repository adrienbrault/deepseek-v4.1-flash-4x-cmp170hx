# Working agreement — DeepSeek-V4.1-Flash on four CMP 170HX cards

Read this agreement before changing the repository. `AGENTS.md` is a symlink to this file.

## Scope

This repository holds the serving recipe for DeepSeek-V4.1-Flash-1017 on the 4x CMP 170HX box: image build, launcher, patch series, benchmark instruments and measurements. The box has 64 GB of host RAM and the container runs under a 52 GiB cap, so the two Engram tables (about 203 GB) are served from NVMe. The README describes the served release.

## Visibility

This repository is public. Treat its contents and every commit as published. Commit identity: `Adrien Brault <adrien.brault@gmail.com>`; do not substitute a noreply address. Do not push until the owner asks.

- Run `bash scripts/check-public-hygiene.sh` before every commit and `bash scripts/check-public-hygiene.sh --tree` before publication. It also reads the owner's private pattern list from `~/.config/public-hygiene/patterns` (or `$PUBLIC_HYGIENE_PATTERNS`) and fails without it. A contributor without that list runs it with `PUBLIC_HYGIENE_PATTERNS=none`, which applies the built-in patterns only. Never copy that list, or any string from it, into this repository.
- Stage explicit paths only. Never use `git add .` or `git add -A`.
- Keep host paths, private infrastructure references, nonpublic addresses, credentials, machine identifiers, session links and assistant attribution out of published files and commit messages. Refer to the host as "the 4x CMP 170HX box".
- `scripts/host.env` is local and ignored. Never publish boot logs or generated benchmark text without reviewing and removing private data.
- Keep `LICENSE` (MIT for original work) and `THIRD_PARTY.md`. Credit every patch, kernel, overlay and idea with its origin, commit and license in the same change that introduces it.

## README

Every section except `## Changes, configs, and patches applied` and `## Progression across served configurations` describes only the current release (owner, 2026-12-03): the introduction, `## Numbers`, `## Quick start`, `## Hardware` and `## Method, caveats and repository map`. Full launch settings and how the configuration fits live in `docs/CONFIGURATION.md`. Comparisons with earlier releases belong in the changes list and the progression table. A row not yet re-measured on the served configuration is omitted, not labelled. Promotion history belongs in `docs/HISTORY.md`, measurement analysis in `bench/results/<dir>/NOTES.md`, instrument traps in `docs/GOTCHAS.md`.

Per-stream decode rate and a directly measured decode aggregate (sum of concurrent stream decode rates) are the preferred decode metrics. Never multiply a per-stream statistic by concurrency. Report time to first token separately.

## Prose

- Run `bash scripts/check-prose.sh <file>` on every Markdown file written.
- Declarative, factual sentences. No promotional language, rhetorical questions, exclamation marks or jokes.
- Every performance number carries its UTC date, results directory, workload, concurrency, output length, sampler and configuration.
- A paragraph occupies one source line.

## Patches

Patches form one ordered, numbered series. Each has a one-line purpose, the upstream file it targets and the base it applies to. Pin every third-party input (repository, commit or image digest, license). A local static check does not establish that an image builds or a GPU workload runs; say which checks ran where.
