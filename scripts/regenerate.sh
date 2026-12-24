#!/usr/bin/env bash
set -euo pipefail

# Explicit regeneration pipeline: rebuilds dist/american_arm64, compiles matched C baselines,
# runs interleaved hardware-timer benchmarks, regenerates charts + README, and runs verify.sh.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ -x "$ROOT/.venv/bin/python" ]; then
    PY="$ROOT/.venv/bin/python"
else
    PY="python3"
fi

echo "=== [1/4] Emit and ad-hoc codesign dist/american_arm64 ==="
python3 src/build_american.py

echo "=== [2/4] Compile matched Scalar-C and NEON-C baselines (-O3 -mcpu=native -Werror) ==="
clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror \
    -o baselines/c/american_c baselines/c/american_c.c -lm
clang -O3 -mcpu=native -Wall -Wextra -Werror \
    -o baselines/c/american_c_simd baselines/c/american_c_simd.c -lm

echo "=== [3/4] Run interleaved multi-rep benchmark and regenerate charts + README ==="
"$PY" scripts/benchmark.py
"$PY" scripts/generate_docs.py

echo "=== [4/4] Run read-only verify.sh ==="
bash scripts/verify.sh
