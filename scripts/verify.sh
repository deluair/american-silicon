#!/usr/bin/env bash
set -euo pipefail

# Strictly READ-ONLY verification gate: does NOT mutate tracked receipts, README,
# charts, or dist/american_arm64! To regenerate benchmarks/docs, run scripts/regenerate.sh.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ -x "$ROOT/.venv/bin/python" ]; then
    PY="$ROOT/.venv/bin/python"
else
    PY="python3"
fi

echo "=== [1/5] Verify pinned exact-15-file data manifest (offline, stdlib-only, fail-closed) ==="
python3 scripts/fetch_data.py --verify

echo "=== [2/5] Verify dist/american_arm64 reproducibility against src/build_american.py (read-only) ==="
python3 - <<'EOF'
import hashlib, sys
from pathlib import Path
sys.path.insert(0, "src")
import build_american as ba

a = ba.Asm()
ba.emit_main(a)
ba.emit_exp_f64(a)
ba.emit_log_f64(a)
ba.emit_boundary_interp(a)
ba.emit_crr_solver(a)
ba.emit_trinomial_solver(a)
ba.emit_cn_psor_solver(a)
ba.emit_cn_psor_pair_solver(a)
ba.emit_ulp_probe(a)
code, const_data, pad_bytes = a.finalize()
expected_unsigned = ba.build_macho(code, const_data, pad_bytes)
shipped = Path("dist/american_arm64").read_bytes()
# __TEXT segment (first 0x4000 bytes, excluding LC_CODE_SIGNATURE load cmd appended by codesign)
# Verify exact __text and __const bytes match byte-for-byte!
CODE_OFF = 0x400
const_off = CODE_OFF + len(code) + pad_bytes
assert shipped[CODE_OFF : CODE_OFF + len(code)] == code, "Shipped __text does not match src/build_american.py!"
assert shipped[const_off : const_off + len(const_data)] == const_data, "Shipped __const does not match src/build_american.py!"
print(
    f"PASS: dist/american_arm64 __text ({len(code)} B) and __const ({len(const_data)} B) "
    f"match src/build_american.py bit-for-bit (sha256={hashlib.sha256(shipped).hexdigest()[:16]}...)"
)
EOF

echo "=== [3/5] Compile matched Scalar-C and NEON-C baselines (-O3 -mcpu=native -Werror) ==="
clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror \
    -o baselines/c/american_c baselines/c/american_c.c -lm
clang -O3 -mcpu=native -Wall -Wextra -Werror \
    -o baselines/c/american_c_simd baselines/c/american_c_simd.c -lm

echo "=== [4/5] Run full binary, ULP, Class A/B math, monotonicity & hardening test suite ==="
"$PY" tests/test_american.py

echo "=== [5/5] Repository hygiene & zero-workflow check ==="
if [ -d ".github/workflows" ]; then
    echo "FAIL: .github/workflows must not exist in this repository" >&2
    exit 1
fi
# Check all tracked text files (including scripts/ and data/*.csv, data/manifest.json);
# note data/raw/RND_1.2.tar.gz is an unmodified upstream CRAN archive.
PATTERN='(@gmail\.com|dotfiles|/Users/|/home/|\bdulalm5\b|\bdulalm4\b|\bagentbox\b|\bmacmini\b|\bmm4\b)'
if grep -rnE --exclude-dir=__pycache__ "$PATTERN" README.md requirements.txt src/ baselines/c/*.c tests/ data/*.csv data/manifest.json 2>/dev/null; then
    echo "FAIL: private path, email, or machine name detected in tracked files" >&2
    exit 1
fi
# Also check scripts/ excluding only the pattern definition line in verify.sh
if grep -rnE --exclude-dir=__pycache__ "$PATTERN" scripts/ 2>/dev/null | grep -v '^scripts/verify\.sh:.*PATTERN='; then
    echo "FAIL: private path, email, or machine name detected in scripts/" >&2
    exit 1
fi
echo "PASS: zero .github/workflows, zero private paths/emails/machine names."
echo "ALL READ-ONLY VERIFICATION GATES PASSED 100%."
