"""Validate the solver suite and time a fixed-budget empirical PSO in process."""

import gzip
import hashlib
import itertools
import json
import platform
import shutil
import statistics
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from os import cpu_count, environ
from pathlib import Path

import numpy as np
import scipy
import statsmodels.api as sm

DATA = Path("data/ff49_daily_2000_2026.csv.gz")
CLI = "target/release/globopt-cli"
EPS = 1e-10


def verify_solvers():

    def solve(method, workers):
        return subprocess.check_output(
            ["target/release/globopt-cli", method, "100"],
            text=True,
            env=dict(environ, RAYON_NUM_THREADS=str(workers)),
        )

    for method in (
        "ga",
        "mixed",
        "particleswarm",
        "rbf",
        "kriging",
        "patternsearch",
        "sobol",
        "latin",
        "gamultiobj",
    ):
        output = solve(method, 4)
        assert output == solve(method, 1), method
        if method == "gamultiobj":
            front = np.array([line.split() for line in output.splitlines()], float)
            x, f, g = front.T
            assert len(x) >= 24 and min(f) < 1e-6 and min(g) < 1e-6
            assert (np.diff(f) > 0).all() and (np.diff(g) < 0).all()
            assert (x * x == f).all() and ((x - 2) * (x - 2) == g).all()
            continue
        x, y, value, violation, count = map(float, output.split())
        assert abs(x) <= 3 and abs(y) <= 3 and violation == 0
        assert value == (x - 1) * (x - 1) + (y + 0.5) * (y + 0.5)
        if method == "mixed":
            assert x == 1 and x * x + y * y <= 1.0625 and abs(value - 0.0625) < 1e-6, (
                output
            )
        else:
            assert value < 1e-7, (method, output)
        if method in ("ga", "mixed", "particleswarm"):
            assert count == 48 * 101
        elif method in ("rbf", "kriging"):
            assert count == 48 + 100
        else:
            assert count > 1
    print("Verified all solver modes on one and four Rayon workers")


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def swarm(design, target, pool, workers):
    n, d = 32, 4
    counter = 0

    def random(count):
        nonlocal counter
        z = np.arange(counter + 1, counter + count + 1, dtype=np.uint64)
        counter += count
        z *= np.uint64(0x9E3779B97F4A7C15)
        z += 42
        z = (z ^ (z >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
        return ((z ^ (z >> 31)) >> 11) * (2.0**-53)

    x = random(n * d).reshape(n, d)
    v = random(n * d).reshape(n, d) - 0.5
    p = x.copy()
    scores = np.full(n, np.inf)
    best = np.inf
    block = 4096
    scratch = np.empty((workers, n, block))
    starts = range(0, len(target), block)
    parts = np.empty((len(starts), n))

    def evaluate(worker):
        for k in range(worker, len(starts), workers):
            start = starts[k]
            rows = slice(start, start + block)
            y = target[rows]
            errors = scratch[worker, :, : len(y)]
            np.matmul(x, design[:, rows], out=errors)
            np.subtract(errors, y, out=errors)
            np.abs(errors, out=errors)
            errors.sum(axis=1, out=parts[k])

    for t in range(41):
        if workers == 1:
            evaluate(0)
        else:
            list(pool.map(evaluate, range(workers)))
        values = parts.sum(axis=0)
        values /= len(target)
        improved = values < scores
        p[improved] = x[improved]
        scores[improved] = values[improved]
        i = values.argmin()
        if values[i] < best:
            best, g = values[i], x[i].copy()
        if t == 40:
            break
        r = random(2 * n * d).reshape(n, d, 2)
        v = 0.7298 * v + 1.49618 * r[:, :, 0] * (p - x) + 1.49618 * r[:, :, 1] * (g - x)
        np.clip(v, -0.5, 0.5, out=v)
        x += v
        v[(x < 0) | (x > 1)] = 0
        np.clip(x, 0, 1, out=x)
    return (best, *g)


def python_runs(design, target, workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in range(10):
            start = time.perf_counter_ns()
            result = swarm(design, target, pool, workers)
            yield time.perf_counter_ns() - start, result


def native_runs(args, count, workers, payload=None):
    env = dict(environ, RAYON_NUM_THREADS=str(workers))
    for line in (
        subprocess.check_output(args, input=payload, env=env).decode().splitlines()
    ):
        elapsed, rows, *result = line.split()
        assert int(rows) == count
        yield int(elapsed), tuple(map(float, result))


def load():
    raw = DATA.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    csv_digest = hashlib.sha256(gzip.decompress(raw)).hexdigest()
    manifest = Path("data/MANIFEST.md").read_text()
    assert digest in manifest and csv_digest in manifest
    data = np.loadtxt(DATA, delimiter=",", skiprows=1)
    assert data.shape == (6748, 50) and (np.diff(data[:, 0]) > 0).all()
    x = np.abs(data[:, 1:]) * 100
    lags = [
        sum(x[22 - i : len(x) - i] for i in range(1, n + 1)) / n for n in (1, 5, 22)
    ]
    columns = np.array(lags + [x[22:]]).reshape(4, -1)
    assert columns.shape == (4, 329574) and np.isfinite(columns).all()
    return columns, {
        "file": str(DATA),
        "gzip_sha256": digest,
        "csv_sha256": csv_digest,
        "panel_soa_f64_native_sha256": hashlib.sha256(columns.tobytes()).hexdigest(),
    }


def compare_ols(design, y, fit):
    model = sm.OLS(y, design.T).fit()
    dates = np.arange(len(y)) // 49
    g = int(dates[-1]) + 1
    assert fit["rank"] == model.model.rank == 4 and fit["clusters"] == g
    reference = {
        name: getattr(model, name + "_se") for name in ("HC0", "HC1", "HC2", "HC3")
    }
    reference["CRV1"] = model.get_robustcov_results(
        cov_type="cluster", groups=dates
    ).bse
    reference["HAC"] = model.get_robustcov_results(
        cov_type="hac-groupsum", time=dates, maxlags=5, use_correction=False
    ).bse
    # Date blocks of the hat matrix, evaluated via the thin QR of X.
    q, r = np.linalg.qr(design.T)
    blocks = q.reshape(g, 49, 4)
    eigen, vectors = np.linalg.eigh(np.eye(4) - blocks.transpose(0, 2, 1) @ blocks)
    scores = (q * model.resid[:, None]).reshape(g, 49, 4).sum(axis=1)
    for name, power, scale in (("CRV2", 0.5, 1), ("CRV3", 1, (g - 1) / g)):
        tmp = np.einsum("gji,gj->gi", vectors, scores) / eigen**power
        influence = np.linalg.solve(r, np.einsum("gij,gj->gi", vectors, tmp).T)
        reference[name] = np.sqrt(scale * (influence**2).sum(axis=1))
    z = np.arange(1, 999 * g + 1, dtype=np.uint64)
    z *= np.uint64(0x9E3779B97F4A7C15)
    z += 42
    z = (z ^ (z >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
    signs = (z.reshape(999, g) >> 63).astype(float) * 2 - 1
    reference["wild_bootstrap"] = (signs @ scores @ np.linalg.inv(r).T).std(
        axis=0, ddof=1
    )
    diffs = {
        key: float(np.max(np.abs(expected - fit["standard_errors"][key])))
        for key, expected in reference.items()
    }
    diffs["coefficients"] = float(np.max(np.abs(model.params - fit["coefficients"])))
    diffs["mae_pp"] = abs(float(np.abs(model.resid).mean()) - fit["mae_pp"])
    assert all(diff <= EPS for diff in diffs.values()), diffs
    return diffs


def verify_panel(design, y):
    summary = {}
    for method in (
        "ga",
        "mixed",
        "gamultiobj",
        "rbf",
        "kriging",
        "patternsearch",
        "sobol",
        "latin",
        "particleswarm",
    ):
        args = [CLI, "panel", DATA, "5", "42", method]
        outputs = [
            subprocess.check_output(args, env=dict(environ, RAYON_NUM_THREADS=str(k)))
            for k in (1, 4)
        ]
        assert outputs[0] == outputs[1], method
        solution = json.loads(outputs[0])["solution"]
        rows = solution.get("front", [solution])
        assert rows
        for row in rows:
            x = np.array(row["coefficients"])
            residuals = y - x @ design
            assert np.all((0 <= x) & (x <= 1))
            assert abs(abs(residuals).mean() - row["mae_pp"]) <= EPS
            if method in ("ga", "mixed", "gamultiobj"):
                assert x[1:].sum() <= 1
            if method == "mixed":
                assert 0 in x[1:]
            if method == "gamultiobj":
                assert abs(np.sqrt(np.mean(residuals**2)) - row["rmse_pp"]) <= EPS
        if method == "gamultiobj":
            assert all(
                r["mae_pp"] < t["mae_pp"] and r["rmse_pp"] > t["rmse_pp"]
                for r, t in itertools.pairwise(rows)
            )
        summary[method] = solution
    print("Verified all nine empirical modes on one and four Rayon workers")
    return summary


def main():
    verify_solvers()
    columns, source = load()
    y = columns[-1]
    design = np.vstack((np.ones_like(y), columns[:3]))
    payload = struct.pack("Q", len(y)) + columns.tobytes()
    fit = json.loads(command(CLI, "panel", str(DATA)))
    assert fit["observations"] == len(y) and fit["solution"]["evaluations"] == 32 * 41
    suite = verify_panel(design, y)
    ols_diffs = compare_ols(design, y, fit["ols"])
    timings, checksums, errors = {}, {}, {}
    expected = np.array([fit["solution"]["mae_pp"], *fit["solution"]["coefficients"]])
    engines = {}
    for workers in (1, min(18, max(2, cpu_count() or 2))):
        for engine, runs in [
            ("rust", native_runs(["target/release/kernel", DATA], len(y), workers)),
            (
                "clang",
                native_runs(
                    ["target/reference", str(workers)], len(y), workers, payload
                ),
            ),
            ("numpy", python_runs(design, y, workers)),
        ]:
            name = f"{engine}_{workers}"
            engines[name] = workers
            samples = []
            for elapsed, result in runs:
                assert elapsed > 0 and len(result) == 5
                bits = [float(v).hex() for v in result]
                assert bits == checksums.setdefault(name, bits)
                diff = np.abs(expected - result)
                assert np.max(diff) <= EPS, (name, diff)
                samples.append(elapsed)
            assert len(samples) == 10
            timings[name] = samples[1:]
            errors[name] = diff.tolist()
    assert abs(np.abs(y - expected[1:] @ design).mean() - expected[0]) <= EPS
    medians = {k: statistics.median(v) / 1e6 for k, v in timings.items()}
    ratios = {k: v / medians[f"rust_{engines[k]}"] for k, v in medians.items()}
    report = {
        "measured_utc": datetime.now(UTC).isoformat(),
        "kernel": "PSO pooled absolute-return MAE (pp), [0,1]^4, 32 particles, 40 updates, seed 42",
        "workers": engines,
        "native_rows_per_block": 1024,
        "numpy_rows_per_block": 4096,
        "warmups": 1,
        "runs": 9,
        "data": source,
        "platform": platform.platform(),
        "cpu": command("sysctl", "-n", "machdep.cpu.brand_string")
        if platform.system() == "Darwin"
        else platform.processor() or platform.machine(),
        "logical_cpus": cpu_count(),
        "physical_cores": int(command("sysctl", "-n", "hw.physicalcpu"))
        if platform.system() == "Darwin"
        else None,
        "memory_bytes": int(command("sysctl", "-n", "hw.memsize"))
        if platform.system() == "Darwin"
        else None,
        "rustc": command("rustc", "-V"),
        "rustflags": environ["RUSTFLAGS"],
        "clang": command("clang", "--version").splitlines()[0],
        "c_flags": environ["C_FLAGS"],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numpy_blas": np.show_config(mode="dicts")["Build Dependencies"]["blas"][
            "name"
        ],
        "scipy": scipy.__version__,
        "statsmodels": sm.__version__,
        "Rscript": shutil.which("Rscript"),
        "panel_5_updates_seed_42": suite,
        "fit": fit,
        "ols_max_abs_diff_vs_python": ols_diffs,
        "checksums_hex_objective_then_x": checksums,
        "abs_diff_objective_then_x_vs_rust": errors,
        "samples_ns": timings,
        "median_ms": medians,
        "speedup_rust_vs": ratios,
    }
    output = Path(
        "benchmarks/results.json" if "--record" in sys.argv else "target/results.json"
    )
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        "Median ms",
        medians,
        "speedup",
        ratios,
        "max absolute errors",
        {k: max(v) for k, v in errors.items()},
    )


if __name__ == "__main__":
    main()
