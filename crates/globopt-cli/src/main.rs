use globopt_core::*;
use std::process::ExitCode;
const USAGE: &str = "globopt-cli <patternsearch|rbf|kriging|ga|mixed|gamultiobj|particleswarm|sobol|latin> [iterations] [seed]";

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if matches!(args.first().map(String::as_str), Some("-h" | "--help")) {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e:?}\n{USAGE}");
            ExitCode::FAILURE
        }
    }
}
fn run(args: &[String]) -> Result<(), Error> {
    let mut o = Options::default();
    if args.is_empty() || args.len() > 3 {
        return Err(Error::InvalidInput);
    }
    if let Some(s) = args.get(1) {
        o.iterations = s.parse().map_err(|_| Error::InvalidInput)?
    }
    if let Some(s) = args.get(2) {
        o.seed = s.parse().map_err(|_| Error::InvalidInput)?
    }
    let mut b = [Bound {
        lo: -3.,
        hi: 3.,
        integer: false,
    }; 2];
    let f = |x: &[f64]| (x[0] - 1.).powi(2) + (x[1] + 0.5).powi(2);
    let sol = match args[0].as_str() {
        "patternsearch" => patternsearch(&b, o, &[-2., 2.], f),
        "rbf" => surrogateopt(&b, o, Model::Rbf, f),
        "kriging" => surrogateopt(&b, o, Model::Kriging, f),
        "particleswarm" => particleswarm(&b, o, f),
        "ga" => ga(&b, o, f, |_| 0.),
        "mixed" => {
            b[0].integer = true;
            ga(&b, o, f, |x| (x[0] * x[0] + x[1] * x[1] - 1.0625).max(0.))
        }
        "sobol" => multistart(&b, o, Design::Sobol, f),
        "latin" => multistart(&b, o, Design::Latin, f),
        "gamultiobj" => {
            for p in gamultiobj(&b[..1], o, 2, |x, out| {
                out[0] = x[0] * x[0];
                out[1] = (x[0] - 2.).powi(2)
            })? {
                println!("{} {} {}", p.x[0], p.values[0], p.values[1])
            }
            return Ok(());
        }
        _ => return Err(Error::InvalidInput),
    }?;
    println!(
        "{} {} {} {} {}",
        sol.x[0], sol.x[1], sol.value, sol.violation, sol.evaluations
    );
    Ok(())
}
