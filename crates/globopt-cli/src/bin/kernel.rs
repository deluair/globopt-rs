use globopt_core::*;
use std::{hint::black_box, time::Instant};

fn main() {
    let b = [Bound {
        lo: -3.,
        hi: 3.,
        integer: false,
    }; 8];
    let o = Options {
        population: 512,
        iterations: 120,
        ..Default::default()
    };
    for _ in 0..10 {
        let start = Instant::now();
        let s = particleswarm(black_box(&b), black_box(o), |x| {
            let mut sum = 0.;
            for w in x.windows(2) {
                let a = w[1] - w[0] * w[0];
                let c = 1. - w[0];
                sum += 100. * (a * a) + c * c;
            }
            sum
        })
        .unwrap();
        let ns = start.elapsed().as_nanos();
        print!("{ns} {:.17e}", s.value);
        for x in s.x {
            print!(" {x:.17e}")
        }
        println!();
    }
}
