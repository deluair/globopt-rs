use globopt_cli::{Panel, UPDATES};
use std::{hint::black_box, time::Instant};

fn main() {
    let panel = Panel::load(&std::env::args().nth(1).expect("panel file")).unwrap();
    for _ in 0..10 {
        let start = Instant::now();
        let s = black_box(&panel).calibrate(UPDATES, 42).unwrap();
        let ns = start.elapsed().as_nanos();
        assert_eq!(panel.mae(&s.x), s.value);
        print!("{ns} {} {:.17e}", panel.observations(), s.value);
        for x in s.x {
            print!(" {x:.17e}")
        }
        println!();
    }
}
