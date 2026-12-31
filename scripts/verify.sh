#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="$PWD/target"
export RAYON_NUM_THREADS=4
cargo fmt --all --check
cargo clippy --locked --release --all-targets -- -D warnings
cargo build --locked --release
cargo test --locked --release
clang -std=c11 -O3 -ffp-contract=off -Wall -Wextra -Werror benchmarks/reference.c -o target/reference
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/target/uv-cache}"
unset PYTHONOPTIMIZE
uv run --no-project --with scipy --with numpy python benchmarks/check.py
if [[ -d .github/workflows ]] && [[ -n "$(find .github/workflows \( -iname '*.yml' -o -iname '*.yaml' \) -print)" ]]; then
  echo "Hosted CI is forbidden" >&2
  exit 1
fi
