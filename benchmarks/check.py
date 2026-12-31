"""Single-thread synchronous PSO, matching Rust and C operation order."""

import json
from os import environ
import platform
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import rosen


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


def swarm():
    n, d = 512, 8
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

    x = -3 + random(n * d).reshape(n, d) * 6
    v = (random(n * d).reshape(n, d) - 0.5) * 6
    p = x.copy()
    scores = np.full(n, np.inf)
    best = np.inf
    for t in range(121):
        a = x[:, 1:] - x[:, :-1] * x[:, :-1]
        c = 1 - x[:, :-1]
        values = (100 * (a * a) + c * c).sum(axis=1)
        improved = values < scores
        p[improved] = x[improved]
        scores[improved] = values[improved]
        i = values.argmin()
        if values[i] < best:
            best, g = values[i], x[i].copy()
        if t == 120:
            break
        r = random(2 * n * d).reshape(n, d, 2)
        v = 0.7298 * v + 1.49618 * r[:, :, 0] * (p - x) + 1.49618 * r[:, :, 1] * (g - x)
        np.clip(v, -3, 3, out=v)
        x += v
        v[np.abs(x) > 3] = 0
        np.clip(x, -3, 3, out=x)
    return (best, *g)


def python_runs():
    for _ in range(10):
        start = time.perf_counter_ns()
        result = swarm()
        yield time.perf_counter_ns() - start, result


def native_runs(binary):
    for line in command(binary).splitlines():
        elapsed, *result = line.split()
        yield int(elapsed), tuple(map(float, result))


def main():
    verify_solvers()
    timings = {}
    checksums = {}
    for name, runs in [
        ("rust", native_runs("target/release/kernel")),
        ("clang", native_runs("target/reference")),
        ("numpy", python_runs()),
    ]:
        samples = []
        for elapsed, result in runs:
            assert elapsed > 0 and len(result) == 9
            bits = [float(v).hex() for v in result]
            assert bits == checksums.setdefault(name, bits)
            assert bits == checksums["rust"], (name, bits)
            samples.append(elapsed)
        assert len(samples) == 10
        timings[name] = samples[1:]
    assert rosen(np.array(result[1:])) == result[0]
    medians = {k: statistics.median(v) for k, v in timings.items()}
    ratios = {k: v / medians["rust"] for k, v in medians.items()}
    report = {
        "kernel": "PSO Rosenbrock [-3,3]^8, 512 particles, 120 updates, seed 42",
        "threads": 1,
        "warmups": 1,
        "runs": 9,
        "platform": platform.platform(),
        "cpu": command("sysctl", "-n", "machdep.cpu.brand_string")
        if platform.system() == "Darwin"
        else platform.processor() or platform.machine(),
        "rustc": command("rustc", "-V"),
        "clang": command("clang", "--version").splitlines()[0],
        "c_flags": "-std=c11 -O3 -ffp-contract=off",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "objective": float(result[0]),
        "checksums_hex_objective_then_x": checksums,
        "samples_ns": timings,
        "median_ns": medians,
        "speedup_rust_vs": ratios,
    }
    Path("benchmarks/results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(medians, ratios)


if __name__ == "__main__":
    main()
