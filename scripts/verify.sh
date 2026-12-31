#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="$PWD/target"
export RAYON_NUM_THREADS=4
export RUSTFLAGS="-C target-cpu=native"
if [[ -d .github/workflows ]] && [[ -n "$(find .github/workflows \( -iname '*.yml' -o -iname '*.yaml' \) -print)" ]]; then
  echo "Hosted CI is forbidden" >&2
  exit 1
fi
if git ls-files | grep -E '(^|/)(\.(status|prompt\.txt|runner\.sh|run\.log|events\.jsonl|last\.md)|target/.*|__pycache__/.*|.*\.(DONE|log|dta))$'; then
  echo "Tracked runner or build artifacts" >&2
  exit 1
fi
cargo fmt --all --check
cargo clippy --locked --release --all-targets -- -D warnings
cargo build --locked --release
cargo test --locked --release
case "$(uname -m)" in
  arm64|aarch64) cpu=-mcpu=native ;;
  *) cpu=-march=native ;;
esac
export C_FLAGS="-std=c11 -O3 $cpu -ffp-contract=off -pthread -Wall -Wextra -Werror"
clang $C_FLAGS benchmarks/reference.c -lm -o target/reference
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
unset PYTHONOPTIMIZE
python_bin="${PYTHON_BIN:-/tmp/sota-venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then python_bin=python3; fi
"$python_bin" benchmarks/check.py "$@"
