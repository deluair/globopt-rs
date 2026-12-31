//! Pooled absolute-return calibration for the CLI and in-process benchmark.
use flate2::read::MultiGzDecoder;
use globopt_core::{Bound, Options, Solution, particleswarm_batch};
use rayon::prelude::*;
use serde_json::Value;
use std::{error::Error, fs::File, io::Read};

mod inference;
type Result<T> = std::result::Result<T, Box<dyn Error>>;

pub const BOUNDS: [Bound; 4] = [Bound {
    lo: 0.,
    hi: 1.,
    integer: false,
}; 4];
pub const POPULATION: usize = 32;
pub const UPDATES: usize = 40;
const BLOCK: usize = 1024;
const LANES: usize = 8;
type Tiles = [[[f64; LANES]; 4]; POPULATION / LANES];

#[derive(Default)]
pub struct Panel {
    daily: Vec<f64>,
    weekly: Vec<f64>,
    monthly: Vec<f64>,
    target: Vec<f64>,
    pub dates: Vec<u32>,
    pub industries: usize,
    pub missing: usize,
    groups: Vec<std::ops::Range<usize>>,
}

fn number(text: &str) -> Result<f64> {
    let s = text.trim();
    if s.is_empty()
        || ["na", "nan", "n/a", "null", "."]
            .iter()
            .any(|key| s.eq_ignore_ascii_case(key))
    {
        return Ok(f64::NAN);
    }
    let r = s.parse::<f64>()?;
    if !r.is_finite() || r < -1. || r > f64::MAX / 2200. {
        return Err(format!("invalid decimal simple return {s}").into());
    }
    Ok(r.abs() * 100.)
}

fn date(s: &str) -> Result<u32> {
    let s = s.trim();
    let compact = if s.len() == 10 && s.as_bytes()[4] == b'-' && s.as_bytes()[7] == b'-' {
        s.replace('-', "")
    } else {
        s.to_string()
    };
    if compact.len() != 8 || !compact.bytes().all(|v| v.is_ascii_digit()) {
        return Err("expected YYYYMMDD or YYYY-MM-DD".into());
    }
    let d = compact.parse::<u32>()?;
    let y = d / 10000;
    let leap = y.is_multiple_of(4) && (!y.is_multiple_of(100) || y.is_multiple_of(400));
    let days = match d / 100 % 100 {
        2 => 28 + u32::from(leap),
        4 | 6 | 9 | 11 => 30,
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        _ => 0,
    };
    if y == 0 || d % 100 == 0 || d % 100 > days {
        return Err("invalid calendar date".into());
    }
    Ok(d)
}

impl Panel {
    /// A date column followed by decimal simple-return series, or a JSON array
    /// of records. Missing observations break the affected series' lag window.
    pub fn load(path: &str) -> Result<Self> {
        let file = File::open(path)?;
        let (mut reader, name): (Box<dyn Read>, _) = match path.strip_suffix(".gz") {
            Some(name) => (Box::new(MultiGzDecoder::new(file)), name),
            None => (Box::new(file), path),
        };
        let mut panel = Self::default();
        let mut rows = Vec::new();
        if name.ends_with(".json") {
            let mut buf = String::new();
            reader.read_to_string(&mut buf)?;
            let records: Vec<serde_json::Map<String, Value>> = serde_json::from_str(&buf)?;
            let keys: std::collections::BTreeSet<_> = records
                .iter()
                .flat_map(|r| r.keys())
                .filter(|k| *k != "date")
                .collect();
            panel.industries = keys.len();
            for record in &records {
                let d = record.get("date").ok_or("missing date")?;
                panel
                    .dates
                    .push(date(d.as_str().unwrap_or(&d.to_string()))?);
                for &k in &keys {
                    let v = record.get(k).unwrap_or(&Value::Null);
                    rows.push(number(v.as_str().unwrap_or(&v.to_string()))?);
                }
            }
        } else if name.ends_with(".csv") {
            let mut csv = csv::ReaderBuilder::new()
                .trim(csv::Trim::All)
                .from_reader(reader);
            let header = csv.headers()?;
            if header.get(0) != Some("date")
                || header.iter().any(str::is_empty)
                || header
                    .iter()
                    .collect::<std::collections::HashSet<_>>()
                    .len()
                    != header.len()
            {
                return Err("expected date first and distinct nonempty column names".into());
            }
            panel.industries = header.len() - 1;
            for record in csv.records() {
                let row = record?;
                panel.dates.push(date(&row[0])?);
                for v in row.iter().skip(1) {
                    rows.push(number(v)?);
                }
            }
        } else {
            return Err("expected .csv or .json with optional .gz".into());
        }
        if panel.dates.windows(2).any(|w| w[0] >= w[1]) {
            return Err("dates must increase strictly".into());
        }
        panel.missing = rows.iter().filter(|v| v.is_nan()).count();
        let n = panel.industries;
        for t in 22..panel.dates.len() {
            let first = panel.target.len();
            for j in 0..n {
                let get = |lag: usize| rows[(t - lag) * n + j];
                let y = get(0);
                let week: f64 = (1..=5).map(get).sum();
                let month: f64 = (1..=22).map(get).sum();
                if y.is_nan() || month.is_nan() {
                    continue;
                }
                if !month.is_finite() {
                    return Err("lag sum overflow".into());
                }
                panel.target.push(y);
                panel.daily.push(get(1));
                panel.weekly.push(week / 5.);
                panel.monthly.push(month / 22.);
            }
            panel.groups.push(first..panel.target.len());
        }
        if panel.target.is_empty() {
            return Err("need at least one complete 23-session window".into());
        }
        Ok(panel)
    }

    pub fn observations(&self) -> usize {
        self.target.len()
    }

    pub fn mae(&self, x: &[f64]) -> f64 {
        self.losses::<false>(x)[0]
    }

    pub fn mae_rmse(&self, x: &[f64]) -> [f64; 2] {
        self.losses::<true>(x)
    }

    fn losses<const RMSE: bool>(&self, x: &[f64]) -> [f64; 2] {
        let mut squares = 0.;
        let mut sum = 0.;
        for start in (0..self.observations()).step_by(BLOCK) {
            let mut partial = 0.;
            for i in start..self.observations().min(start + BLOCK) {
                let estimate = x[3].mul_add(
                    self.monthly[i],
                    x[2].mul_add(self.weekly[i], x[1].mul_add(self.daily[i], x[0])),
                );
                let residual = self.target[i] - estimate;
                partial += residual.abs();
                if RMSE {
                    squares += residual * residual;
                }
            }
            sum += partial;
        }
        let n = self.observations() as f64;
        [sum / n, (squares / n).sqrt()]
    }

    // Broadcast each observation over a block of particles. Each accumulator
    // visits dates in order, independent of the compiler's SIMD lane count.
    fn batch(&self, tiles: &Tiles, scores: &mut [f64; POPULATION], index: usize) {
        let start = index * BLOCK;
        let rows = start..(start + BLOCK).min(self.observations());
        for (b, out) in tiles.iter().zip(scores.as_chunks_mut::<LANES>().0) {
            let mut sum = [0.; LANES];
            for (((&day, &week), &month), &target) in self.daily[rows.clone()]
                .iter()
                .zip(&self.weekly[rows.clone()])
                .zip(&self.monthly[rows.clone()])
                .zip(&self.target[rows.clone()])
            {
                for (j, s) in sum.iter_mut().enumerate() {
                    let estimate = b[3][j]
                        .mul_add(month, b[2][j].mul_add(week, b[1][j].mul_add(day, b[0][j])));
                    *s += (target - estimate).abs();
                }
            }
            for (s, value) in out.iter_mut().zip(sum) {
                *s = value;
            }
        }
    }

    pub fn calibrate(&self, iterations: usize, seed: u64) -> Result<Solution> {
        let options = Options {
            population: POPULATION,
            iterations,
            seed,
            ..Default::default()
        };
        let mut partials = vec![[0.; POPULATION]; self.observations().div_ceil(BLOCK)];
        let parallel = rayon::current_num_threads() > 1 && partials.len() > 1;
        let mut run = || {
            particleswarm_batch(&BOUNDS, options, |points, scores| {
                let mut tiles = [[[0.; LANES]; 4]; POPULATION / LANES];
                for (j, x) in points.as_chunks::<4>().0.iter().enumerate() {
                    for (k, &v) in x.iter().enumerate() {
                        tiles[j / LANES][k][j % LANES] = v;
                    }
                }
                if parallel {
                    partials
                        .par_iter_mut()
                        .with_max_len(1)
                        .enumerate()
                        .for_each(|(i, part)| self.batch(&tiles, part, i));
                } else {
                    for (i, part) in partials.iter_mut().enumerate() {
                        self.batch(&tiles, part, i);
                    }
                }
                scores.fill(0.);
                for part in &partials {
                    for (s, v) in scores.iter_mut().zip(part) {
                        *s += v;
                    }
                }
                for s in scores {
                    *s /= self.observations() as f64;
                }
            })
        };
        (if parallel {
            rayon::scope(|_| run())
        } else {
            run()
        })
        .map_err(|e| format!("swarm failed: {e:?}").into())
    }
}
