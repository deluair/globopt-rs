use crate::*;

/// Synchronous global-best swarm. Evaluate on the calling Rayon pool.
pub fn particleswarm<F: Fn(&[f64]) -> f64 + Sync>(
    b: &[Bound],
    o: Options,
    f: F,
) -> Result<Solution, Error> {
    let parallel = rayon::current_num_threads() > 1;
    let d = b.len();
    particleswarm_batch(b, o, |x, values| {
        if parallel {
            values
                .par_iter_mut()
                .zip(x.par_chunks_exact(d))
                .for_each(|(y, row)| *y = f(row));
        } else {
            for (y, row) in values.iter_mut().zip(x.chunks_exact(d)) {
                *y = f(row)
            }
        }
    })
}

/// Evaluate the whole synchronous generation in a single call. Input rows
/// are contiguous decisions of width b.len(). Fill one finite loss per row.
/// The callback controls any parallelism and may reuse its own workspace.
pub fn particleswarm_batch(
    b: &[Bound],
    o: Options,
    mut evaluate: impl FnMut(&[f64], &mut [f64]),
) -> Result<Solution, Error> {
    validate(b, o)?;
    let (n, d) = (o.population, b.len());
    let mut rng = Rng(o.seed);
    let mut x = vec![0.; n * d];
    let mut v = vec![0.; n * d];
    for row in x.chunks_exact_mut(d) {
        for (xi, a) in row.iter_mut().zip(b) {
            *xi = a.scale_unit(rng.unit())
        }
    }
    for row in v.chunks_exact_mut(d) {
        for (vi, a) in row.iter_mut().zip(b) {
            *vi = (rng.unit() - 0.5) * a.width()
        }
    }
    let mut personal = x.clone();
    let mut scores = vec![f64::INFINITY; n];
    let mut values = vec![0.; n];
    let mut global = vec![0.; d];
    let mut best = f64::INFINITY;
    let uniform = !b[0].integer
        && b.iter()
            .all(|a| !a.integer && a.lo == b[0].lo && a.hi == b[0].hi);
    for generation in 0..=o.iterations {
        values.fill(f64::NAN);
        evaluate(&x, &mut values);
        for (((&value, score), p), row) in values
            .iter()
            .zip(&mut scores)
            .zip(personal.chunks_exact_mut(d))
            .zip(x.chunks_exact(d))
        {
            if !value.is_finite() {
                return Err(Error::NonFinite);
            }
            if value < *score {
                *score = value;
                p.copy_from_slice(row);
                if value < best {
                    best = value;
                    global.copy_from_slice(row)
                }
            }
        }
        if generation == o.iterations {
            break;
        }
        if uniform {
            let (lo, hi) = (b[0].lo, b[0].hi);
            let limit = 0.5 * (hi - lo);
            for (((xi, vi), pi), gi) in x
                .iter_mut()
                .zip(&mut v)
                .zip(&personal)
                .zip(global.iter().cycle())
            {
                let speed = 0.7298 * *vi
                    + 1.49618 * rng.unit() * (pi - *xi)
                    + 1.49618 * rng.unit() * (gi - *xi);
                let speed = speed.clamp(-limit, limit);
                let next = *xi + speed;
                *xi = next.clamp(lo, hi);
                *vi = if next == *xi { speed } else { 0. };
            }
            continue;
        }
        for ((row, vel), p) in x
            .chunks_exact_mut(d)
            .zip(v.chunks_exact_mut(d))
            .zip(personal.chunks_exact(d))
        {
            for j in 0..d {
                let a = b[j];
                let limit = 0.5 * a.width();
                let speed = 0.7298 * vel[j]
                    + 1.49618 * rng.unit() * (p[j] - row[j])
                    + 1.49618 * rng.unit() * (global[j] - row[j]);
                vel[j] = speed.clamp(-limit, limit);
                let next = row[j] + vel[j];
                row[j] = a.project(next);
                if next < a.lo || next > a.hi {
                    vel[j] = 0.;
                }
            }
        }
    }
    Ok(Solution {
        x: global,
        value: best,
        violation: 0.,
        evaluations: n * (o.iterations + 1),
    })
}
