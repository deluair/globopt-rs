use crate::*;

/// Interpolant used to select new expensive evaluations.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Model {
    /// Cubic polyharmonic spline with a linear polynomial tail.
    Rbf,
    /// Ordinary Kriging with an isotropic Gaussian correlation.
    Kriging,
}

fn dist2(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(&a, &b)| (a - b) * (a - b)).sum()
}

impl Model {
    fn kernel(self, r2: f64, d: usize) -> f64 {
        match self {
            Self::Rbf => r2 * r2.sqrt(),
            Self::Kriging => (-4.0 * r2 / d as f64).exp(),
        }
    }
    fn tail(self, row: &mut [f64], x: &[f64]) {
        row[0] = 1.0;
        if self == Self::Rbf {
            row[1..].copy_from_slice(x);
        }
    }
}

// The polynomial block makes both augmented interpolation systems indefinite.
// Keep multipliers in the lower triangle for repeated Kriging variance solves.
fn factor(a: &mut [f64], pivots: &mut [usize]) -> bool {
    let n = pivots.len();
    for k in 0..n {
        let mut p = k;
        for i in k + 1..n {
            if a[i * n + k].abs() > a[p * n + k].abs() {
                p = i;
            }
        }
        if !a[p * n + k].is_finite() || a[p * n + k].abs() < 1e-13 {
            return false;
        }
        pivots[k] = p;
        if p != k {
            for j in 0..n {
                a.swap(k * n + j, p * n + j);
            }
        }
        let (head, rest) = a.split_at_mut((k + 1) * n);
        let pivot = &head[k * n..];
        for row in rest.chunks_exact_mut(n) {
            row[k] /= pivot[k];
            let m = row[k];
            for (v, &u) in row[k + 1..].iter_mut().zip(&pivot[k + 1..]) {
                *v -= m * u;
            }
        }
    }
    true
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn solve(a: &[f64], pivots: &[usize], rhs: &mut [f64]) {
    let n = pivots.len();
    for (i, &p) in pivots.iter().enumerate() {
        rhs.swap(i, p);
    }
    for (i, row) in a.chunks_exact(n).enumerate() {
        rhs[i] -= dot(&row[..i], &rhs[..i]);
    }
    for (i, row) in a.chunks_exact(n).enumerate().rev() {
        rhs[i] = (rhs[i] - dot(&row[i + 1..], &rhs[i + 1..])) / row[i];
    }
}

/// Minimize on a continuous box. The initial Latin hypercube is evaluated
/// in parallel. Each following iteration updates the fit and evaluates one
/// selected point. Cubic interpolation requires at least d+1 initial sites.
pub fn surrogateopt<F: Fn(&[f64]) -> f64 + Sync>(
    b: &[Bound],
    o: Options,
    model: Model,
    f: F,
) -> Result<Solution, Error> {
    validate(b, o)?;
    let d = b.len();
    let tail = if model == Model::Rbf { d + 1 } else { 1 };
    if b.iter().any(|a| a.integer) || o.population < tail {
        return Err(Error::InvalidInput);
    }
    let total = o
        .population
        .checked_add(o.iterations)
        .ok_or(Error::InvalidInput)?;
    let cap = total.min(128.max(2 * tail));
    let size = cap + tail;
    let count = (32 * d).clamp(96, 512);
    let max_len = isize::MAX as usize / size_of::<f64>();
    if total.max(count) > max_len / d || size > max_len / size {
        return Err(Error::InvalidInput);
    }
    let mut rng = Rng(o.seed ^ 0x29b37c8d);
    let mut sites = sample(b, o.population, Design::Latin, o.seed)?;
    // Detect collapsed Latin sites before spending any objective calls.
    let mut order: Vec<_> = (0..total).collect();
    let initial = &mut order[..o.population];
    let site = |i: usize| &sites[i * d..][..d];
    initial.sort_unstable_by(|&i, &j| site(i).partial_cmp(site(j)).unwrap());
    if initial
        .windows(2)
        .any(|pair| site(pair[0]) == site(pair[1]))
    {
        return Err(Error::Singular);
    }
    for (i, index) in initial.iter_mut().enumerate() {
        *index = i;
    }
    let mut values = vec![0.; total];
    values[..o.population]
        .par_iter_mut()
        .zip(sites.par_chunks_exact(d))
        .for_each(|(y, x)| *y = f(x));
    if values[..o.population].iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }
    let mut best = (0..o.population)
        .min_by(|&i, &j| values[i].total_cmp(&values[j]))
        .unwrap();
    let mut answer = sites[best * d..][..d].to_vec();
    for x in sites.chunks_exact_mut(d) {
        for (v, a) in x.iter_mut().zip(b) {
            *v = (*v - a.lo) / a.width();
        }
    }
    sites.resize(total * d, 0.);
    let mut distances = vec![0.; total];
    let mut a = vec![0.; size * size];
    let mut piv = vec![0; size];
    let mut coef = vec![0.; size];
    let mut row = vec![0.; size];
    let mut weights = vec![0.; size];
    let mut candidates = vec![0.; count * d];
    let mut physical = vec![0.; count * d];
    for step in 0..o.iterations {
        let num = o.population + step;
        let k = num.min(cap);
        let n = k + tail;
        let center = &sites[best * d..][..d];
        let points = &sites[..num * d];
        // Retain the local half and subsample the remaining distance ranks.
        let active = &mut order[..num];
        if num > cap {
            for (r, x) in distances.iter_mut().zip(points.chunks_exact(d)) {
                *r = dist2(center, x);
            }
            active.sort_unstable_by(|&i, &j| distances[i].total_cmp(&distances[j]).then(i.cmp(&j)));
            let mid = cap / 2;
            for i in mid..cap {
                active.swap(i, mid + (i - mid) * (num - mid - 1) / (cap - mid - 1));
            }
        }
        let train = &active[..k];
        let matrix = &mut a[..n * n];
        matrix.fill(0.);
        let rhs = &mut coef[..n];
        rhs.fill(0.);
        let min = values[best];
        let max = train.iter().map(|&i| values[i]).fold(min, f64::max);
        let range = max - min;
        let response = |i: usize| {
            if range == 0. {
                0.
            } else if range.is_finite() {
                (values[i] - min) / range
            } else {
                (values[i] * 0.5 - min * 0.5) / (max * 0.5 - min * 0.5)
            }
        };
        for (i, &ix) in train.iter().enumerate() {
            let x = &points[ix * d..][..d];
            rhs[i] = response(ix);
            for (j, &jx) in train[..=i].iter().enumerate() {
                let v = model.kernel(dist2(x, &points[jx * d..][..d]), d);
                matrix[i * n + j] = v;
                matrix[j * n + i] = v;
            }
            matrix[i * n + i] += 1e-10;
            model.tail(&mut matrix[i * n + k..(i + 1) * n], x);
            for j in k..n {
                matrix[j * n + i] = matrix[i * n + j];
            }
        }
        if !factor(matrix, &mut piv[..n]) {
            return Err(Error::Singular);
        }
        solve(matrix, &piv[..n], rhs);
        if rhs.iter().any(|v| !v.is_finite()) {
            return Err(Error::Singular);
        }
        // Profile variance for ordinary Kriging. The fitted constant
        // drops out because the kernel coefficients sum to zero.
        let variance = train
            .iter()
            .enumerate()
            .map(|(i, &ix)| response(ix) * rhs[i])
            .sum::<f64>()
            / k as f64;
        let radius = 0.25 * 1e-4_f64.powf(step as f64 / o.iterations as f64);
        for (i, x) in candidates.chunks_exact_mut(d).enumerate() {
            for (j, ((v, &c), bound)) in x.iter_mut().zip(center).zip(b).enumerate() {
                *v = match i % 4 {
                    0 => rng.unit(),
                    1 => (c + 0.2 * (rng.unit() - 0.5)).clamp(0., 1.),
                    _ => (c + radius * (2. * rng.unit() - 1.)).clamp(0., 1.),
                };
                // Distinct normalized proposals can round to the same physical site.
                physical[i * d + j] = bound.scale_unit(*v);
                *v = (physical[i * d + j] - bound.lo) / bound.width();
            }
        }
        let mut winner = None;
        let mut low = f64::INFINITY;
        let q = &mut row[..n];
        for (i, x) in candidates.chunks_exact(d).enumerate() {
            let mut nearest = f64::INFINITY;
            for (r, site) in distances.iter_mut().zip(points.chunks_exact(d)) {
                *r = dist2(x, site);
                nearest = nearest.min(*r);
            }
            let distance = nearest.sqrt();
            if distance < 1e-10 {
                continue;
            }
            for (v, &ix) in q.iter_mut().zip(train) {
                *v = model.kernel(distances[ix], d);
            }
            model.tail(&mut q[k..], x);
            let mu = dot(q, rhs);
            let score = match model {
                Model::Kriging if step % 4 == 3 || variance <= 0. => mu,
                Model::Kriging => {
                    let w = &mut weights[..n];
                    w.copy_from_slice(q);
                    solve(matrix, &piv[..n], w);
                    let std = (variance.max(0.) * (1. - dot(q, w)).max(0.)).sqrt();
                    mu - [2., 1., 0.25, 0.][step % 4] * std
                }
                Model::Rbf => mu - [1., 0.2, 0.02, 0.][step % 4] * distance / (d as f64).sqrt(),
            };
            if score.is_finite() && score < low {
                low = score;
                winner = Some(i);
            }
        }
        let selected = winner.ok_or(Error::Singular)?;
        let x = &candidates[selected * d..][..d];
        sites[num * d..][..d].copy_from_slice(x);
        let trial = &physical[selected * d..][..d];
        values[num] = f(trial);
        if !values[num].is_finite() {
            return Err(Error::NonFinite);
        }
        if values[num] < values[best] {
            best = num;
            answer.copy_from_slice(trial);
        }
    }
    Ok(Solution {
        x: answer,
        value: values[best],
        violation: 0.,
        evaluations: total,
    })
}
