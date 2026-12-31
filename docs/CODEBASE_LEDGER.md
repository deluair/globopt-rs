# Codebase ledger

## Workspace map

- `crates/globopt-core/src/lib.rs` owns bound projection, option validation, SplitMix64 streams and the public API. Coordinates and objective rows use contiguous row-major storage.
- `design.rs` builds Latin permutations and Sobol direction vectors from primitive binary polynomials. `direct.rs` runs lower-triangular MADS with parallel polls or parallel starts.
- `evo.rs` shares variation and survivor buffers between feasibility-first GA and NSGA-II. `swarm.rs` separates evaluation from ordered personal and global best updates.
- `surrogate.rs` normalizes inputs and responses, solves augmented RBF and ordinary Kriging systems by pivoted LU and reuses candidate and solve buffers.
- `crates/globopt-cli/src/main.rs` exposes built-in problems. `src/bin/kernel.rs` in the same crate times the library in process. The C and NumPy implementations are independent references.

## VERIFIED 2026-12-30 (America/New_York)

`scripts/verify.sh` exited 0. Formatting, warning-free release Clippy, locked build, release tests and the no-workflow check passed.

- Three Rust documentation tests verified marginal strata, a nonsmooth minimum, domain validation and rejection of incomplete or nonfinite objective output.
- `benchmarks/check.py` compared all nine CLI modes at 100 iterations on one and four Rayon workers. Outputs matched exactly. Scalar results passed bounds, loss, feasibility and budget checks. The mixed optimum is (1, −0.25) with loss 0.0625. The sampled Pareto front retained both extremes and opposing objective order.
- [Benchmark receipt](../benchmarks/results.json) records nine timed PSO runs after warmup, all objective and coordinate checksums, compiler versions and medians. SciPy recomputed the returned loss. Performance evidence covers only this single-worker swarm workload.
