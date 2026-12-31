use crate::*;

/// Minimize from a feasible point using randomized lower-triangular MADS.
/// Each iteration evaluates a full poll in parallel. Tolerance applies to
/// the poll radius as a fraction of each coordinate's range.
pub fn patternsearch<F: Fn(&[f64]) -> f64 + Sync>(
    b: &[Bound],
    o: Options,
    start: &[f64],
    f: F,
) -> Result<Solution, Error> {
    validate(b, o)?;
    if start.len() != b.len()
        || b.iter()
            .zip(start)
            .any(|(&a, &x)| !x.is_finite() || a.project(x) != x)
    {
        return Err(Error::InvalidInput);
    }
    search(b, o, start, &f, true)
}

/// Run one independent local search per design point. The iteration limit
/// applies per start and the evaluation count includes all starts.
pub fn multistart<F: Fn(&[f64]) -> f64 + Sync>(
    b: &[Bound],
    o: Options,
    design: Design,
    f: F,
) -> Result<Solution, Error> {
    validate(b, o)?;
    poll_capacity(b.len(), o.iterations, o.population)?;
    let starts = sample(b, o.population, design, o.seed)?;
    let runs: Vec<_> = starts
        .par_chunks_exact(b.len())
        .enumerate()
        .map(|(i, x)| {
            let seed = Rng(o.seed.wrapping_add(i as u64)).next();
            search(b, Options { seed, ..o }, x, &f, false)
        })
        .collect();
    let mut runs = runs.into_iter();
    let mut best = runs.next().unwrap()?;
    for run in runs {
        let result = run?;
        let count = best.evaluations + result.evaluations;
        if result.value < best.value {
            best = result;
        }
        best.evaluations = count;
    }
    Ok(best)
}

fn poll_capacity(d: usize, iterations: usize, starts: usize) -> Result<usize, Error> {
    let limit = isize::MAX as usize / size_of::<f64>();
    if d > limit / 4 / d || iterations > (usize::MAX / starts - 1) / 4 / d {
        return Err(Error::InvalidInput);
    }
    Ok(4 * d * d)
}

fn search<F: Fn(&[f64]) -> f64 + Sync>(
    b: &[Bound],
    o: Options,
    start: &[f64],
    f: &F,
    parallel: bool,
) -> Result<Solution, Error> {
    let capacity = poll_capacity(b.len(), o.iterations, 1)?;
    let mut best = Solution {
        x: start.to_vec(),
        value: f(start),
        evaluations: 1,
        violation: 0.0,
    };
    if !best.value.is_finite() {
        return Err(Error::NonFinite);
    }
    let n = b.len();
    let mut order: Vec<_> = (0..n).collect();
    let mut rng = Rng(o.seed);
    let mut poll = Vec::with_capacity(capacity);
    let mut scores = vec![0.; 4 * n];
    let mut radius: f64 = 0.25;
    for _ in 0..o.iterations {
        if radius <= o.tolerance.max(f64::EPSILON) {
            break;
        }
        poll.clear();
        for i in (1..n).rev() {
            order.swap(i, rng.index(i + 1));
        }
        // Before projection, the basis has diagonal k and strict lower
        // entries in (-k,k) on the radius² mesh. As k grows, the first
        // column can approach any direction after permutation and sign.
        let k = radius.recip();
        let mesh = radius * radius;
        for (i, &axis) in order.iter().enumerate() {
            let a = b[axis];
            let step = if a.integer {
                (radius * a.width()).round().max(1.)
            } else {
                radius * a.width()
            };
            // Axis polls retain feasible descent directions near box faces.
            for sign in [-1., 1.] {
                let next = a.project(best.x[axis] + sign * step);
                if next != best.x[axis] {
                    let offset = poll.len();
                    poll.extend_from_slice(&best.x);
                    poll[offset + axis] = next;
                }
            }
            if i + 1 == n || k == 1. {
                continue;
            }
            let offset = poll.len();
            poll.extend_from_slice(&best.x);
            poll.extend_from_slice(&best.x);
            let (plus, minus) = poll[offset..].split_at_mut(n);
            plus[axis] = a.project(best.x[axis] + step);
            minus[axis] = a.project(best.x[axis] - step);
            let mut changed = [false; 2];
            for &j in &order[i + 1..] {
                let entry = (rng.unit() * (2. * k - 1.)).floor() - (k - 1.);
                let delta = entry * mesh * b[j].width();
                plus[j] = b[j].project(best.x[j] + delta);
                minus[j] = b[j].project(best.x[j] - delta);
                changed[0] |= plus[j] != best.x[j];
                changed[1] |= minus[j] != best.x[j];
            }
            // A projected column with no off-diagonal displacement
            // duplicates either an axis poll or the incumbent.
            if !changed[0] && changed[1] {
                poll.copy_within(offset + n.., offset);
            }
            poll.truncate(offset + n * (changed[0] as usize + changed[1] as usize));
        }
        let values = &mut scores[..poll.len() / n];
        if parallel {
            values
                .par_iter_mut()
                .zip(poll.par_chunks_exact(n))
                .for_each(|(y, x)| *y = f(x));
        } else {
            for (y, x) in values.iter_mut().zip(poll.chunks_exact(n)) {
                *y = f(x);
            }
        }
        best.evaluations += values.len();
        let mut winner = None;
        for (i, &value) in values.iter().enumerate() {
            if !value.is_finite() {
                return Err(Error::NonFinite);
            }
            if value < best.value {
                best.value = value;
                winner = Some(i);
            }
        }
        if let Some(i) = winner {
            best.x.copy_from_slice(&poll[i * n..(i + 1) * n]);
            radius = (2. * radius).min(1.);
        } else {
            if b.iter().all(|a| a.integer && radius * a.width() < 0.5) {
                break;
            }
            radius *= 0.5;
        }
    }
    Ok(best)
}
