use globopt_cli::{BOUNDS, POPULATION, Panel};
use globopt_core::*;
use serde_json::json;
use std::process::ExitCode;
const USAGE: &str = "globopt-cli <patternsearch|rbf|kriging|ga|mixed|gamultiobj|particleswarm|sobol|latin> [iterations] [seed]\nglobopt-cli panel <returns.csv|returns.json|returns.csv.gz|returns.json.gz> [iterations] [seed] [method]";

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if matches!(args.first().map(String::as_str), Some("-h" | "--help")) {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    if args.first().is_some_and(|s| s == "panel") {
        return match panel(&args[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("{e}\n{USAGE}");
                ExitCode::FAILURE
            }
        };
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

fn panel(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    if !(1..=4).contains(&args.len()) {
        return Err("expected file and optional iterations, seed and method".into());
    }
    let iterations = args
        .get(1)
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(globopt_cli::UPDATES);
    let seed = args.get(2).map(|s| s.parse()).transpose()?.unwrap_or(42);
    let method = args.get(3).map(String::as_str).unwrap_or("particleswarm");
    let data = Panel::load(&args[0])?;
    let options = Options {
        iterations,
        seed,
        population: POPULATION,
        ..Default::default()
    };
    let solution = fit_panel(&data, options, method)?;
    let result = json!({
        "dates": data.dates.len(), "first_date": data.dates.first(), "last_date": data.dates.last(),
        "series":data.industries, "missing_returns":data.missing,"observations":data.observations(),
        "excluded_windows":(data.dates.len()-22)*data.industries-data.observations(),
        "terms":["intercept_pp","lag1","mean5","mean22"],
        "seed":seed, "iterations":iterations,
        "method":method, "solution":solution,
        "ols":data.ols(seed)?
    });
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

fn fit_panel(
    data: &Panel,
    o: Options,
    method: &str,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    let mae = |x: &[f64]| data.mae(x);
    let violation = |x: &[f64]| (x[1..].iter().sum::<f64>() - 1.).max(0.);
    let solve_error = |e| format!("{method} failed: {e:?}");
    let fit = match method {
        "particleswarm" => data.calibrate(o.iterations, o.seed)?,
        "patternsearch" => patternsearch(&BOUNDS, o, &[0.25; 4], mae).map_err(solve_error)?,
        "sobol" => multistart(&BOUNDS, o, Design::Sobol, mae).map_err(solve_error)?,
        "latin" => multistart(&BOUNDS, o, Design::Latin, mae).map_err(solve_error)?,
        "rbf" => surrogateopt(&BOUNDS, o, Model::Rbf, mae).map_err(solve_error)?,
        "kriging" => surrogateopt(&BOUNDS, o, Model::Kriging, mae).map_err(solve_error)?,
        "ga" => ga(&BOUNDS, o, mae, violation).map_err(solve_error)?,
        "mixed" => {
            // The integer gene selects one of the three horizons to omit.
            let mut bounds = BOUNDS;
            bounds[3] = Bound {
                lo: 1.,
                hi: 3.,
                integer: true,
            };
            let expand = |x: &[f64]| {
                let mut beta = [x[0], 0., 0., 0.];
                let mut slopes = x[1..3].iter();
                for (j, b) in beta.iter_mut().enumerate().skip(1) {
                    if j != x[3] as usize {
                        *b = *slopes.next().unwrap();
                    }
                }
                beta
            };
            let mut fit = ga(&bounds, o, |x| mae(&expand(x)), |x| violation(&expand(x)))
                .map_err(solve_error)?;
            fit.x = expand(&fit.x).to_vec();
            fit
        }
        "gamultiobj" => {
            let front = gamultiobj_constrained(
                &BOUNDS,
                o,
                2,
                |x, out| out.copy_from_slice(&data.mae_rmse(x)),
                violation,
            )
            .map_err(solve_error)?;
            let rows: Vec<_> = front
                .into_iter()
                .map(|p| {
                    json!({
                        "coefficients":p.x, "mae_pp":p.values[0], "rmse_pp":p.values[1]
                    })
                })
                .collect();
            return Ok(json!({"front":rows, "evaluations":o.population*(o.iterations+1)}));
        }
        _ => return Err("unknown solver".into()),
    };
    Ok(
        json!({"coefficients":fit.x, "mae_pp":fit.value,"evaluations":fit.evaluations, "violation":fit.violation}),
    )
}
