#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== [1/6] Verify pinned primary-source data manifest (offline, fail-closed) ==="
python3 scripts/fetch_data.py --verify

echo "=== [2/6] Emit and codesign dist/american_arm64 ==="
python3 src/build_american.py

echo "=== [3/6] Compile matched Scalar-C and NEON-C baselines (-Werror) ==="
clang -O3 -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror \
    -o baselines/c/american_c baselines/c/american_c.c -lm
clang -O3 -Wall -Wextra -Werror \
    -o baselines/c/american_c_simd baselines/c/american_c_simd.c -lm

echo "=== [4/6] Run full binary, ULP, Class A/B math, and hardening test suite ==="
python3 tests/test_american.py

echo "=== [5/6] Run interleaved benchmark and regenerate docs/charts ==="
python3 scripts/benchmark.py
python3 scripts/generate_docs.py

echo "=== [6/6] Repository hygiene & zero-workflow check ==="
if [ -d ".github/workflows" ]; then
    echo "FAIL: .github/workflows must not exist in this repository" >&2
    exit 1
fi
if grep -rnE --exclude="verify.sh" '(@gmail\.com|dotfiles|/Users/|/home/|\bdulalm5\b|\bdulalm4\b|\bagentbox\b|\bmacmini\b|\bmm4\b)' \
    README.md src/ baselines/c/*.c tests/ scripts/ 2>/dev/null; then
    echo "FAIL: private path, email, or machine name detected in tracked sources" >&2
    exit 1
fi
echo "PASS: zero .github/workflows, zero private paths/emails/machine names."
echo "ALL GATES PASSED 100%."
