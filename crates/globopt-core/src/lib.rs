pub use rayon::prelude::*;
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
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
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
                || (a.integer && (a.lo.fract() != 0. || a.hi.fract() != 0.))
        })
        || o.population < 4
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
