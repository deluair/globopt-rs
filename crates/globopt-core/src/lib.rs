//! Bounded minimization with deterministic random streams and parallel evaluation.
//! All objectives must return finite values. Wrap a call in a Rayon thread pool's
//! `install` to select its workers. A smaller objective is always better.
//!
//! ```
//! use globopt_core::*;
//! let bounds = [Bound { lo: -3., hi: 3., integer: false }; 2];
//! let opt = Options::default();
//! let cost = |x: &[f64]| (x[0]-1.).abs() + (x[1]+0.5).abs();
//! let best = multistart(&bounds, opt, Design::Sobol, cost).unwrap();
//! assert!(best.value < 1e-6);
//! assert_eq!(best.value, cost(&best.x));
//! ```
//!
//! A power-of-two design gives one sample per marginal stratum with either sampler.
//!
//! ```
//! use globopt_core::*;
//! let unit = [Bound { lo: 0., hi: 1., integer: false }; 6];
//! for design in [Design::Latin, Design::Sobol] {
//!     let points = sample(&unit, 64, design, 42).unwrap();
//!     for j in 0..unit.len() {
//!         let mut bins: Vec<_> = points.chunks_exact(unit.len())
//!             .map(|x| (64. * x[j]) as usize).collect();
//!         bins.sort_unstable();
//!         assert!(bins.into_iter().eq(0..64));
//!     }
//! }
//! ```
//!
//! Reject out-of-bounds starts and missing or nonfinite objective values.
//!
//! ```
//! use globopt_core::*;
//! let b = [Bound { lo: -1., hi: 1., integer: true }];
//! let opt = Options::default();
//! assert_eq!(patternsearch(&b, opt, &[0.5], |_| 0.).unwrap_err(), Error::InvalidInput);
//! assert_eq!(gamultiobj(&b, opt, 2, |_, y| y[0]=0.).unwrap_err(), Error::NonFinite);
//! assert_eq!(particleswarm(&b, opt, |_| f64::NAN).unwrap_err(), Error::NonFinite);
//! ```
use rayon::prelude::*;
#[derive(Clone, Copy, Debug)]
pub struct Bound {
    pub lo: f64,
    pub hi: f64,
    pub integer: bool,
}
impl Bound {
    pub fn project(self, x: f64) -> f64 {
        (if self.integer { x.round() } else { x }).clamp(self.lo, self.hi)
    }
    fn scale_unit(self, u: f64) -> f64 {
        if self.integer {
            (self.lo + (u * (self.width() + 1.)).floor()).min(self.hi)
        } else {
            self.project(self.lo + u * self.width())
        }
    }
    pub fn width(self) -> f64 {
        self.hi - self.lo
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub population: usize,
    pub iterations: usize,
    pub seed: u64,
    pub tolerance: f64,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            population: 48,
            iterations: 150,
            seed: 42,
            tolerance: 1e-8,
        }
    }
}
#[derive(Clone, Debug)]
pub struct Solution {
    pub x: Vec<f64>,
    pub value: f64,
    pub violation: f64,
    pub evaluations: usize,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Error {
    InvalidInput,
    NonFinite,
    Singular,
}
#[derive(Clone, Copy, Debug)]
pub enum Design {
    Sobol,
    Latin,
}
struct Rng(u64);
impl Rng {
    #[inline(always)]
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    #[inline(always)]
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / 9007199254740992.
    }
    fn index(&mut self, n: usize) -> usize {
        ((self.next() as u128 * n as u128) >> 64) as usize
    }
}
fn validate(b: &[Bound], o: Options) -> Result<(), Error> {
    if b.is_empty()
        || b.iter().any(|a| {
            !a.width().is_finite()
                || a.width() <= 0.
                || (a.integer
                    && (a.lo.fract() != 0.
                        || a.hi.fract() != 0.
                        || a.lo.abs().max(a.hi.abs()) > (1u64 << 53) as f64
                        || a.width() >= (1u64 << 53) as f64))
        })
        || o.population < 4
        || o.population > isize::MAX as usize / 8 / b.len()
        || o.iterations >= usize::MAX / o.population
        || o.iterations == 0
        || !o.tolerance.is_finite()
        || o.tolerance <= 0.
    {
        Err(Error::InvalidInput)
    } else {
        Ok(())
    }
}
mod design;
pub use design::sample;
mod swarm;
pub use swarm::{particleswarm, particleswarm_batch};
mod direct;
mod evo;
pub use direct::*;
pub use evo::*;
mod surrogate;
pub use surrogate::*;
