use crate::*;

/// A non-dominated decision vector and its objective values (all minimized).
#[derive(Debug, Clone, PartialEq)]
pub struct Pareto {
    pub x: Vec<f64>,
    pub values: Vec<f64>,
}

fn dominates(a: &[f64], b: &[f64]) -> bool {
    let mut better = false;
    for (&x, &y) in a.iter().zip(b) {
        if x > y {
            return false;
        }
        better |= x < y;
    }
    better
}

// Lexicographic order visits every dominator first. The longest dominance
// chain ending at each row gives its front in O(m N²) time and O(N) scratch.
fn sort_fronts(
    values: &[f64],
    m: usize,
    order: &mut [usize],
    ranks: &mut [usize],
    crowding: &mut [f64],
) {
    let row = |i: usize| &values[i * m..(i + 1) * m];
    order.sort_unstable_by(|&i, &j| row(i).partial_cmp(row(j)).unwrap().then(i.cmp(&j)));
    for (k, &i) in order.iter().enumerate() {
        let mut rank = 0;
        for &j in order[..k].iter().rev() {
            if ranks[j] >= rank && dominates(row(j), row(i)) {
                rank = ranks[j] + 1;
            }
        }
        ranks[i] = rank;
        crowding[i] = 0.;
    }
    order.sort_unstable_by_key(|&i| ranks[i]);
    for front in order.chunk_by_mut(|&a, &b| ranks[a] == ranks[b]) {
        for axis in 0..m {
            let v = |i| row(i)[axis];
            front.sort_unstable_by(|&a, &b| v(a).total_cmp(&v(b)).then(a.cmp(&b)));
            let lo = front[0];
            let hi = front[front.len() - 1];
            if v(lo) == v(hi) {
                continue;
            }
            crowding[lo] = f64::INFINITY;
            crowding[hi] = f64::INFINITY;
            let scale = v(lo).abs().max(v(hi).abs());
            let width = v(hi) / scale - v(lo) / scale;
            for triple in front.windows(3) {
                crowding[triple[1]] += (v(triple[2]) / scale - v(triple[0]) / scale) / width;
            }
        }
        front.sort_unstable_by(|&a, &b| crowding[b].total_cmp(&crowding[a]).then(a.cmp(&b)));
    }
}

// One randomly oriented offspring from bounded simulated binary crossover
// (distribution index 15), followed by mutation at rate 1/d per coordinate.
fn breed(child: &mut [f64], a: &[f64], b: &[f64], bounds: &[Bound], rng: &mut Rng, radius: f64) {
    let cross = rng.unit() < 0.9;
    for (i, &bound) in bounds.iter().enumerate() {
        let (p, q) = if rng.unit() < 0.5 {
            (a[i], b[i])
        } else {
            (b[i], a[i])
        };
        let mut x = p;
        if cross && p != q && rng.unit() < 0.5 {
            let room = if p < q { p - bound.lo } else { bound.hi - p };
            let beta = 1. + 2. * (room / (p - q).abs());
            let u = rng.unit() * (2. - beta.powi(-16));
            let spread = if u <= 1. { u } else { 1. / (2. - u) }.powf(1. / 16.);
            x = (p + (p - q) * (0.5 * (spread - 1.))).clamp(bound.lo, bound.hi);
        }
        if rng.index(child.len()) == 0 {
            let u = 2. * rng.unit() - 1.;
            if bound.integer && rng.unit() < 0.5 {
                x += u.signum();
            } else if rng.unit() < 0.5 {
                x += u * radius * bound.width();
            } else {
                // Polynomial mutation truncated at the nearer endpoint in
                // the chosen direction (distribution index 20).
                let room = if u < 0. { x - bound.lo } else { bound.hi - x };
                let tail = (1. - room / bound.width()).powi(21);
                x +=
                    u.signum() * (1. - (1. - u.abs() * (1. - tail)).powf(1. / 21.)) * bound.width();
            }
        }
        child[i] = bound.project(x);
    }
}

struct Population {
    x: Vec<f64>,
    scores: Vec<f64>,
    front: usize,
}

fn evolve(
    b: &[Bound],
    o: Options,
    m: usize,
    constrained: bool,
    evaluate: impl Fn(&[f64], &mut [f64]) + Sync,
) -> Result<Population, Error> {
    validate(b, o)?;
    let n = o.population;
    let d = b.len();
    if m < 2 || n > (isize::MAX as usize / 16) / d.max(m) || o.iterations >= usize::MAX / n {
        return Err(Error::InvalidInput);
    }
    let mut rng = Rng(o.seed ^ 0x510e527fade682d1);
    let mut x = vec![0.; 2 * n * d];
    x[..n * d].copy_from_slice(&sample(b, n, Design::Latin, o.seed)?);
    let mut y = vec![0.; 2 * n * m];
    let mut order: Vec<_> = (0..2 * n).collect();
    let mut ranks = vec![0; 2 * n];
    let mut crowding = vec![0.; 2 * n];
    let mut survivors = Population {
        x: vec![0.; n * d],
        scores: vec![0.; n * m],
        front: 1,
    };
    for generation in 0..=o.iterations {
        let start = if generation == 0 { 0 } else { n };
        let end = start + n;
        let scores = &mut y[start * m..end * m];
        scores.fill(f64::NAN);
        scores
            .par_chunks_mut(m)
            .zip(x[start * d..end * d].par_chunks(d))
            .for_each(|(out, point)| evaluate(point, out));
        if !scores.iter().all(|s| s.is_finite()) {
            return Err(Error::NonFinite);
        }
        if constrained {
            if scores.chunks_exact(m).any(|row| row[0] < 0.) {
                return Err(Error::InvalidInput);
            }
            order[..end].sort_unstable_by(|&i, &j| {
                y[i * m]
                    .partial_cmp(&y[j * m])
                    .unwrap()
                    .then_with(|| y[i * m + 1].total_cmp(&y[j * m + 1]))
                    .then(i.cmp(&j))
            });
        } else {
            sort_fronts(&y, m, &mut order[..end], &mut ranks, &mut crowding);
            survivors.front = order[..n].partition_point(|&i| ranks[i] == 0);
        }
        for (i, &src) in order[..n].iter().enumerate() {
            survivors.x[i * d..(i + 1) * d].copy_from_slice(&x[src * d..(src + 1) * d]);
            survivors.scores[i * m..(i + 1) * m].copy_from_slice(&y[src * m..(src + 1) * m]);
        }
        if generation == o.iterations {
            break;
        }
        x[..n * d].copy_from_slice(&survivors.x);
        y[..n * m].copy_from_slice(&survivors.scores);
        let radius = 0.25 * 10f64.powf(-9. * generation as f64 / o.iterations as f64);
        let (parents, offspring) = x.split_at_mut(n * d);
        for child in offspring.chunks_exact_mut(d) {
            // Binary tournaments over survivors in fitness order.
            let mut select = || rng.index(n).min(rng.index(n)) * d;
            let i = select();
            let j = select();
            breed(
                child,
                &parents[i..i + d],
                &parents[j..j + d],
                b,
                &mut rng,
                radius,
            );
        }
    }
    Ok(survivors)
}

/// Elitist genetic minimization. Supply a finite nonnegative aggregate
/// violation (zero means feasible). Smaller violations always take precedence.
/// If no feasible point is found, the least violating solution is returned.
pub fn ga<F: Fn(&[f64]) -> f64 + Sync, C: Fn(&[f64]) -> f64 + Sync>(
    b: &[Bound],
    o: Options,
    f: F,
    violation: C,
) -> Result<Solution, Error> {
    let pop = evolve(b, o, 2, true, |x, row| {
        row[0] = violation(x);
        row[1] = f(x);
    })?;
    Ok(Solution {
        x: pop.x[..b.len()].to_vec(),
        value: pop.scores[1],
        violation: pop.scores[0],
        evaluations: o.population * (o.iterations + 1),
    })
}

/// NSGA-II with elitist survival and crowding distance. Fill all m (at least
/// two) objective slots with finite values. Returns the first front of the
/// final population, omitting repeated decision vectors.
pub fn gamultiobj<F: Fn(&[f64], &mut [f64]) + Sync>(
    b: &[Bound],
    o: Options,
    m: usize,
    f: F,
) -> Result<Vec<Pareto>, Error> {
    let pop = evolve(b, o, m, false, f)?;
    let mut front = Vec::<Pareto>::with_capacity(pop.front);
    for (x, values) in pop
        .x
        .chunks_exact(b.len())
        .zip(pop.scores.chunks_exact(m))
        .take(pop.front)
    {
        if !front.iter().any(|p| p.x == x) {
            front.push(Pareto {
                x: x.to_vec(),
                values: values.to_vec(),
            });
        }
    }
    front.sort_unstable_by(|a, b| a.values.partial_cmp(&b.values).unwrap());
    Ok(front)
}
