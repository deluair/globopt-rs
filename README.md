# globopt-rs

Bounded derivative-free optimization in Rust. The solver crate depends only on Rayon. The CLI runs the same algorithms on a panel of daily returns or on built-in problems.

## Fit the industry panel

```sh
cargo build --locked --release
file=data/ff49_daily_2000_2026.csv.gz
target/release/globopt-cli panel "$file"
target/release/globopt-cli panel "$file" 40 42 mixed
target/release/globopt-cli panel "$file" 40 42 gamultiobj
```

The [Kenneth French daily industry extract](data/MANIFEST.md) contains 49 value-weighted series on 6,748 trading dates from 2000-01-03 through 2026-10-30. For each industry and session, the model estimates the absolute return in percentage points (pp) from an intercept, the previous session's absolute return and the mean absolute returns over the preceding 5 and 22 sessions. All three windows end before the target date. The pooled fit uses 329,574 complete industry-days.

### In-sample estimates

The swarm minimizes mean absolute error (MAE) with each coefficient in [0, 1]. The unrestricted least-squares fit minimizes squared error. Its lag-one coefficient is negative, while the swarm lands on the lower bound. Both the loss and the constraints differ between fits. These are descriptive results on the training sample.

| Fit | Intercept (pp) | Lag 1 | Mean 5 | Mean 22 | MAE (pp) |
|---|---:|---:|---:|---:|---:|
| PSO, 40 updates | 0.11252708 | 0.00000000 | 0.18006987 | 0.51065533 | 0.70962143 |
| OLS | 0.16580746 | -0.01639277 | 0.30661080 | 0.56338954 | 0.73423175 |

The OLS design has rank 4. The companion fit reports singular values, maximum leverage and standard errors for OLS coefficients only. It uses a minimum-norm SVD solution with cutoff ε × max(rows, columns) × largest singular value. It returns null standard errors for rank deficiency or exhausted residual degrees of freedom. Singular leverage adjustments also return null.

- HC0–HC3 use individual residuals and diagonal leverage.
- CRV1–CRV3 cluster by target date (6,726 clusters here). CRV1 uses G/(G−1) × (N−1)/(N−4). CRV2 uses the inverse square root of the residual projection block. CRV3 uses its inverse and the (G−1)/G variance factor in [MacKinnon, Nielsen and Webb, equation 10](https://arxiv.org/pdf/2205.03288).
- HAC applies Bartlett weights to date-summed scores over up to five session lags. The wild bootstrap uses 999 fixed-design draws with one Rademacher sign per date. Date clustering alone leaves serial dependence across dates unaddressed.

### Input and methods

`globopt-cli panel FILE [iterations] [seed] [method]` prints JSON. Defaults are 40 updates, seed 42 and `particleswarm`. Population-based methods use 32 members. MultiStart runs 32 local searches with the iteration cap per start.

CSV requires a leading `date` column and unique series names. JSON accepts an array of objects with a `date` key and numeric series fields. Both formats accept gzip. Use strictly increasing YYYYMMDD or YYYY-MM-DD dates and decimal simple returns. Empty cells, missing JSON series, null, NA, N/A, NaN strings and a single dot break the affected series' 23-session window. Use JSON null for missing numbers. Invalid dates, infinities, returns below −1 and panels without a complete window are rejected. Sessions follow the supplied rows. The reader does not infer holidays or fill omitted dates.

| Method | Panel objective and restrictions |
|---|---|
| `patternsearch`, `sobol`, `latin`, `rbf`, `kriging`, `particleswarm` | Minimize MAE over the coefficient box. |
| `ga` | Minimize MAE with the additional restriction that the three slopes sum to at most one. |
| `mixed` | An integer gene selects which horizon to omit. The two remaining slopes obey the same sum restriction. |
| `gamultiobj` | Return feasible tradeoffs between MAE and root mean squared error under the slope restriction. An empty front means no feasible point was found. |

## Library

Run `cargo add globopt-core --git https://github.com/deluair/globopt-rs` in a Rust project.

```rust
use globopt_core::*;

let bounds = [Bound { lo: -3., hi: 3., integer: false }; 2];
let opt = Options::default();
let cost = |x: &[f64]| (x[0]-1.).abs() + (x[1]+0.5).abs();
let best = multistart(&bounds, opt, Design::Sobol, cost).unwrap();
assert!(best.value < 1e-6);
assert_eq!(best.value, cost(&best.x));
```

Use finite bounds with positive finite width. Integer endpoints must be integral, with magnitude at most 2⁵³ and width below 2⁵³. Scalar callbacks must be thread-safe and return finite values. Set `RAYON_NUM_THREADS` or run inside `ThreadPool::install`. Library defaults are population 48, 150 iterations, seed 42 and relative frame tolerance 1e-8. Population must be at least four.

| Entry point | Search rule |
|---|---|
| `patternsearch` | Randomized lower-triangular MADS polls both signs of a permuted basis on a normalized Δ² mesh plus axis moves. The frame doubles on improvement and halves on failure. |
| `multistart` | Run MADS in parallel from a Latin hypercube or digitally shifted Sobol design. Count all starts' evaluations. |
| `surrogateopt` | Fit a cubic RBF with affine tail or ordinary Kriging with Gaussian correlation exp(−4r²/d). Cycle exploration weights on distance or predictive deviation after a parallel Latin initialization. |
| `ga` | Elitist tournaments, bounded simulated binary crossover, polynomial and shrinking mutations, and integer steps. Rank by nonnegative violation before loss. |
| `gamultiobj`, `gamultiobj_constrained` | NSGA-II ranks parents and offspring by dominance and crowding distance. Return distinct decisions on the first front. The constrained variant selects feasible candidates first. |
| `particleswarm`, `particleswarm_batch` | Synchronous global best with inertia 0.7298, both attraction coefficients 1.49618 and speed capped at half the range. The batch callback fills one finite loss per row of the complete generation. |

For nonlinear constraints, supply a violation such as `|x| (x[0]*x[0] + x[1]*x[1] - 1.0).max(0.0)`. Check `solution.violation` before using a GA result. The least infeasible point can win. GA, NSGA-II and PSO evaluate population × (iterations + 1) points. Surrogates add one call per update. Only MADS uses the frame tolerance.

The built-in examples remain available via `target/release/globopt-cli mixed 100 42` and `target/release/globopt-cli gamultiobj 100 42`. Scalar output is `x y loss violation evaluations`. The Pareto example emits x, x² and (x−2)².

## Same-host performance

[Recorded samples and exact hexadecimal checksums](benchmarks/results.json), 2026-12-31, Apple M5 Max, macOS 27.3.1. Each run initializes the swarm and evaluates 32 particles over 41 generations, including initialization. That gives 1,312 objective calls and 432,401,088 industry-day residuals per run. The timer excludes process startup, file parsing, feature construction, OLS diagnostics and printing. Each median uses nine in-process runs after one warmup.

| Engine | Workers | Median ms | Time / Rust time | Absolute MAE difference (pp) | Max coefficient difference |
|---|---:|---:|---:|---:|---:|
| Rust 1.98.1 | 1 | 84.606250 | 1.0000× | 0 | 0 |
| Apple Clang 21.0.0 | 1 | 85.632000 | 1.0121× | 0 | 0 |
| Python 3.12.14 / NumPy 2.6.0 | 1 | 222.477666 | 2.6296× | 2.22045e-16 | 0 |
| Rust 1.98.1 | 18 | 7.954791 | 1.0000× | 0 | 0 |
| Apple Clang 21.0.0 | 18 | 9.737000 | 1.2240× | 0 | 0 |
| Python 3.12.14 / NumPy 2.6.0 | 18 | 98.014083 | 12.3214× | 2.22045e-16 | 0 |

Ratios use Rust at the same worker count. The single-worker native medians are close. The measured NumPy speedup exceeds 10× only at 18 workers. Rust and C use identical SplitMix64 streams, explicit fused multiply-adds, eight-particle tiles and 1,024-row blocks with ordered reduction. Rust uses Rayon and `-C target-cpu=native` with fat LTO. C uses pthreads and `-O3 -mcpu=native -ffp-contract=off`. NumPy uses blocked matrix multiplication through Accelerate, 4,096-row buffers and a Python thread pool for the parallel run. BLAS thread limits are set to one.

The comparison covers fixed-budget PSO throughput on this panel. It does not establish convergence, out-of-sample accuracy, or speedups for the other solvers. Rscript was absent from PATH. MATLAB and Stata were not timed.

## Local verification

Run `./scripts/verify.sh` with Rust, rustfmt, Clippy, Clang and Python 3.11+ with NumPy 2, SciPy and statsmodels. Set `PYTHON_BIN` to select the interpreter. The script checks runner artifacts and hosted workflows, builds and tests release code, compares all nine methods on one and four workers, verifies the data hashes and checks each benchmark coordinate and loss to absolute tolerance 1e-10. Statsmodels and NumPy independently check the OLS coefficients, MAE and all nine sets of standard errors. A normal run writes `target/results.json`. Use `./scripts/verify.sh --record` to replace the tracked measurement file.

## Search limits

Search is heuristic. Integer repair can stall and thin feasible regions may require reparameterization. Sobol supports up to 1,024 dimensions with seeded direction numbers. Surrogates require continuous bounds, use a fixed kernel scale and a 1e-10 diagonal nugget, and retain at most max(128, twice the polynomial basis size) training sites. RBF initialization needs at least d+1 points. Collapsed designs or ill-conditioned fits can return `Error::Singular`. Two-objective ranking takes O(N log N). Higher-dimensional dominance ranking takes O(mN²) for m objectives and N candidates.
