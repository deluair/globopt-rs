use crate::*;

// The orbit of x modulo a primitive polynomial visits every nonzero residue.
fn primitive(p: u32) -> bool {
    let top = 1 << (31 - p.leading_zeros());
    let mut x = 1;
    for i in 1..top {
        x <<= 1;
        if x & top != 0 {
            x ^= p
        }
        if x == 1 {
            return i == top - 1;
        }
    }
    false
}
/// Flat, row-major design. Sobol uses a digital shift and seeded odd initial directions.
pub fn sample(b: &[Bound], n: usize, design: Design, seed: u64) -> Result<Vec<f64>, Error> {
    validate(b, Options::default())?;
    let d = b.len();
    if n == 0 || n > isize::MAX as usize / 8 / d || (matches!(design, Design::Sobol) && d > 1024) {
        return Err(Error::InvalidInput);
    }
    let mut out = vec![0.; n * d];
    let mut rng = Rng(seed);
    let mut poly = 1u32;
    for (j, &a) in b.iter().enumerate() {
        let scale = |u: f64| {
            if a.integer {
                (a.lo + (u * (a.width() + 1.)).floor()).min(a.hi)
            } else {
                a.project(a.lo + u * a.width())
            }
        };
        match design {
            Design::Latin => {
                for i in 0..n {
                    let k = rng.index(i + 1);
                    out[i * d + j] = out[k * d + j];
                    out[k * d + j] = scale((i as f64 + rng.unit()) / n as f64);
                }
            }
            Design::Sobol => {
                let mut v = [0u64; 64];
                if j == 0 {
                    for (i, x) in v.iter_mut().enumerate() {
                        *x = 1 << (63 - i)
                    }
                } else {
                    loop {
                        poly += 2;
                        if primitive(poly) {
                            break;
                        }
                    }
                    let s = poly.ilog2() as usize;
                    for (i, x) in v[..s].iter_mut().enumerate() {
                        *x = (rng.next() | 1) << (63 - i)
                    }
                    for i in s..64 {
                        let mut x = v[i - s] ^ (v[i - s] >> s);
                        for k in 1..s {
                            if poly & (1 << (s - k)) != 0 {
                                x ^= v[i - k]
                            }
                        }
                        v[i] = x;
                    }
                }
                let mut state = rng.next();
                for i in 0..n {
                    out[i * d + j] = scale((state >> 11) as f64 / 9007199254740992.);
                    state ^= v[(i + 1).trailing_zeros() as usize];
                }
            }
        }
    }
    Ok(out)
}
