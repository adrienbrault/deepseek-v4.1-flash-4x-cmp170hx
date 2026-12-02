#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
if [[ $# != 1 ]]; then echo "Usage: $0 MODEL_STORAGE_DIRECTORY" >&2; exit 2; fi
exec python3 -B "$(dirname "$0")/assemble_front_tail.py" --download \
  --official-dir "$1/official" --a4nx-dir "$1/a4nx" --out-dir "$1/front-tail"
