# globopt-rs

Bounded, derivative-free minimization in Rust. Supply a scalar loss, a constrained loss or a vector of competing objectives. Rayon is the only direct dependency of the solver crate.

## Library

From another Cargo project, run `cargo add globopt-core --git https://github.com/deluair/globopt-rs`.

```rust
use globopt_core::*;

let bounds = [Bound { lo: -3., hi: 3., integer: false }; 2];
let opt = Options::default();
let cost = |x: &[f64]| (x[0]-1.).abs() + (x[1]+0.5).abs();
let best = multistart(&bounds, opt, Design::Sobol, cost).unwrap();
assert!(best.value < 1e-6);
assert_eq!(best.value, cost(&best.x));
```

Use finite bounds with `lo < hi` and integral endpoints on integer coordinates. Callbacks must be thread-safe and return finite values. Set `RAYON_NUM_THREADS` or run the solver inside `ThreadPool::install`. For simulation losses, control the simulator's random stream separately from the optimizer seed.

## Solvers

| Entry point | Search rule |
|---|---|
| `patternsearch` | Randomized lower-triangular MADS. Poll both signs of a permuted basis on a normalized mesh of spacing Δ², augmented by axis moves. Double the frame Δ on improvement and halve it on failure. |
| `multistart` | Run independent MADS searches in parallel from a Latin hypercube or digitally shifted Sobol design. Return the best point and total evaluation count. |
| `surrogateopt` | Start with a parallel Latin hypercube. Fit a cubic RBF, φ(r) = r³, with affine tail or ordinary Kriging with correlation exp(−4r²/d). Rank global and local candidates by prediction minus a cycling weight times normalized distance or predictive standard deviation. |
| `ga` | Elitist tournaments, bounded simulated binary crossover, polynomial and shrinking mutations, and integer steps. Rank by nonnegative constraint violation first, then loss. |
| `gamultiobj` | NSGA-II with non-dominated sorting and normalized crowding distance on parents and offspring. Return distinct decisions on the surviving first front. |
| `particleswarm` | Synchronous global best. Update v ← 0.7298v + 1.49618[r₁(p−x) + r₂(g−x)] with independent uniform draws per coordinate. Limit speed to half the range and zero velocity on boundary crossings. |

For `ga`, supply a violation function such as `|x| (x[0]*x[0] + x[1]*x[1] - 1.0).max(0.0)`. Check `solution.violation` before using the result. The least infeasible candidate can win when no feasible point is sampled.

Defaults are population 48, 150 iterations, seed 42 and relative frame tolerance 1e-8. Population must be at least four. GA, NSGA-II and PSO evaluate population × (iterations + 1) points. Surrogate search adds one evaluation per iteration after initialization. Only MADS uses the frame tolerance. MultiStart applies the iteration cap per start.

## CLI

```sh
cargo build --release
target/release/globopt-cli mixed 100 42
target/release/globopt-cli gamultiobj 100 42
target/release/globopt-cli --help
```

The CLI exercises built-in problems. Pass the method, optional iteration limit and optional seed. Scalar modes minimize (x−1)² + (y+0.5)² on [−3,3]² and print `x y loss violation evaluations`. The mixed mode requires integral x and x²+y² ≤ 1.0625. The Pareto mode prints one row per decision with x, x² and (x−2)². Use the library for custom problems.

## Performance

[Measured samples, toolchains and exact checksums](benchmarks/results.json) on an Apple M5 Max, one worker, one warmup and nine timed runs per implementation. Each in-process run includes initialization, 512 particles and 120 updates on the eight-dimensional Rosenbrock function. Compilation, process startup and printing are excluded.

| Implementation | Median (ms) | Time / Rust time |
|---|---:|---:|
| Rust release | 0.956584 | 1.00× |
| Clang -O3, FP contraction off | 1.136000 | 1.19× |
| Python with vectorized NumPy | 7.521625 | 7.86× |

The final loss (2.018399709286101) and all eight coordinates match bit for bit. SciPy independently recomputes the loss outside the timer. This benchmark measures swarm throughput at a fixed budget. The global minimum is zero. Timing and convergence depend on workload and machine.

Run `scripts/verify.sh` with Rust, rustfmt, Clippy, Clang and uv to check the workspace, compare solver outputs across worker counts and regenerate the measurement file. All checks run locally.

## Limits

Search is heuristic. Integer repair can stall, and thin feasible regions may require a problem-specific parameterization. Sobol supports up to 1,024 dimensions with seeded direction numbers. Surrogates require continuous bounds and use a fixed kernel scale, a 1e-10 diagonal nugget and at most max(128, twice the polynomial basis size) training sites. RBF initialization needs at least d+1 points. Ill-conditioned fits can return `Error::Singular`. NSGA-II ranking costs O(mN²) for m objectives and N candidates.
