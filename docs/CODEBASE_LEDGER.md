# Codebase ledger

## Workspace map

- `crates/globopt-core/src/lib.rs` owns bound projection, option validation, SplitMix64 streams and the public API. Coordinates and objective rows use contiguous row-major storage.
- `design.rs` builds Latin permutations and Sobol direction vectors from primitive binary polynomials. `direct.rs` runs lower-triangular MADS with parallel polls or parallel starts.
- `evo.rs` shares variation and survivor buffers between feasibility-first GA and NSGA-II. `swarm.rs` separates evaluation from ordered personal and global best updates.
- `surrogate.rs` normalizes inputs and responses, solves augmented RBF and ordinary Kriging systems by pivoted LU and reuses candidate and solve buffers.
- `crates/globopt-cli/src/main.rs` exposes built-in problems and the daily return panel. `src/bin/kernel.rs` in the same crate times the library in process. The C and NumPy implementations are independent references.

## VERIFIED 2026-12-31 (America/New_York)

- [Data provenance](../data/MANIFEST.md) covers the October 2026 French archive and the staged daily CSV. Exact decimal comparison found zero mismatches in 330,652 value-weighted returns. The committed gzip expands to the staged SHA-256.
- The CLI library reads wide CSV or JSON, optionally gzipped, into date-major lag columns. Returns enter as decimals. Targets and lag summaries use absolute percentage points. The 22-session history leaves 329,574 complete rows. A manual JSON check on the first 50 dates of Agric and Food with one masked Agric observation excluded exactly 23 windows and retained 33. Duplicate dates were rejected. One industry over 23 sessions produced rank one and null standard errors.
- `inference.rs` reports minimum-norm OLS and rank from a thin SVD. Date influences use the left singular vectors and a four-dimensional projection adjustment. The absolute-error optimizer has no OLS standard errors. Against statsmodels and NumPy, the largest discrepancy across OLS coefficients, MAE and nine standard-error vectors was below 3.25e-13.
- Integer swarm draws now use the same inclusive bins as the design samplers. Integer bounds beyond exact unit resolution and overflowing poll capacities are rejected. Surrogates reject duplicate initial sites before evaluation, compare rounded proposals, reuse squared distances and skip unused variance solves. NSGA-II now supports feasibility-first fronts and handles tied pairs together in its O(N log N) two-objective ranking.
- `particleswarm_batch` supplies a full generation to one callback. The panel implementation transposes coefficients once per generation, scores eight particles per tile and reduces 1,024-row blocks in fixed order. The C reference independently implements PSO with pthreads on the NumPy-built feature columns. The Rust kernel builds its own features from the gzip.
- `scripts/verify.sh --record` exited 0. All nine empirical methods matched on one and four workers at five updates, with losses recomputed from the panel. The [measurement file](../benchmarks/results.json) includes nine samples per engine at one and 18 workers. All coefficients matched exactly. The largest MAE discrepancy was 2.22e-16 pp to three significant figures. Rscript was absent from PATH.
- Timing applies only to the 40-update swarm. The earlier Rosenbrock timing has been superseded. Default verification writes a separate local receipt under `target/`.

## Historical verification, 2026-12-30 (America/New_York)

`scripts/verify.sh` exited 0. Formatting, warning-free release Clippy, locked build, release tests and the no-workflow check passed.

- Three Rust documentation tests verified marginal strata, a nonsmooth minimum, domain validation and rejection of incomplete or nonfinite objective output.
- `benchmarks/check.py` compared all nine CLI modes at 100 iterations on one and four Rayon workers. Outputs matched exactly. Scalar results passed bounds, loss, feasibility and budget checks. The mixed optimum is (1, −0.25) with loss 0.0625. The sampled Pareto front retained both extremes and opposing objective order.
- The original Rosenbrock receipt recorded nine timed PSO runs after warmup, all objective and coordinate checksums, compiler versions and medians. SciPy recomputed the returned loss. Performance evidence covers only this single-worker swarm workload.
