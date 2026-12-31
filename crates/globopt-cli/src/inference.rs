use crate::{Panel, Result};
use nalgebra::{DMatrix, DVector, Matrix4, Vector4};
use serde_json::{Value, json};

type V = Vector4<f64>;
type M = Matrix4<f64>;

fn squared(v: V) -> V {
    v.component_mul(&v)
}

fn se(variance: V) -> Value {
    if variance.iter().all(|x| x.is_finite() && *x >= 0.) {
        json!(variance.map(f64::sqrt).as_slice())
    } else {
        Value::Null
    }
}

// A Rademacher sign per date and draw. In a fixed design, multiplying the
// residual blocks by signs changes beta by the sum of signed influences.
fn wild(scores: &[V], mut seed: u64) -> V {
    let mut mean = V::zeros();
    let mut m2 = V::zeros();
    for draw in 1..=999 {
        let mut delta = V::zeros();
        for score in scores {
            seed = seed.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            if z >> 63 == 0 {
                delta -= score;
            } else {
                delta += score;
            }
        }
        let diff = delta - mean;
        mean += diff / f64::from(draw);
        m2 += diff.component_mul(&(delta - mean));
    }
    m2 / 998.
}

impl Panel {
    /// Companion unrestricted least squares model. No linear-model standard
    /// errors are attached to the bounded absolute-loss solution.
    pub fn ols(&self, seed: u64) -> Result<Value> {
        let n = self.observations();
        let design = DMatrix::from_fn(n, 4, |i, j| match j {
            0 => 1.,
            1 => self.daily[i],
            2 => self.weekly[i],
            _ => self.monthly[i],
        });
        let y = DVector::from_column_slice(&self.target);
        let svd = design
            .try_svd(true, true, f64::EPSILON, 1000)
            .ok_or("SVD failed to converge")?;
        let s = &svd.singular_values;
        let cutoff = s[0] * n.max(4) as f64 * f64::EPSILON;
        let rank = s.iter().filter(|&&v| v > cutoff).count();
        let beta = svd.solve(&y, cutoff)?;
        let mae = self.mae(beta.as_slice());
        if !mae.is_finite() {
            return Err("nonfinite OLS fit".into());
        }
        let mut result = json!({
            "coefficients":beta.as_slice(), "mae_pp":mae,
            "rank":rank, "singular_values":s.as_slice(), "standard_errors":null
        });
        if rank < 4 || n <= 4 {
            return Ok(result);
        }
        let u = svd.u.as_ref().unwrap();
        let vt = svd.v_t.as_ref().unwrap();
        let transform = M::from_fn(|i, j| vt[(j, i)] / s[j]);
        let mut hc0 = V::zeros();
        let mut hc2 = V::zeros();
        let mut hc3 = V::zeros();
        let mut cr1 = V::zeros();
        let mut cr2 = V::zeros();
        let mut cr3 = V::zeros();
        let mut max_leverage: f64 = 0.;
        let mut valid_blocks = true;
        let mut scores = Vec::with_capacity(self.groups.len());
        let mut groups = 0;
        for group in &self.groups {
            let mut score = V::zeros();
            let mut block = M::identity();
            for i in group.clone() {
                let q = V::from_fn(|j, _| u[(i, j)]);
                let e = y[i]
                    - (beta[0]
                        + beta[1] * self.daily[i]
                        + beta[2] * self.weekly[i]
                        + beta[3] * self.monthly[i]);
                let leverage = q.norm_squared();
                max_leverage = max_leverage.max(leverage);
                let contribution = squared(transform * (q * e));
                hc0 += contribution;
                if 1. - leverage > 1e-12 {
                    hc2 += contribution / (1. - leverage);
                    hc3 += contribution / (1. - leverage).powi(2);
                }
                score += q * e;
                block -= q * q.transpose();
            }
            let influence = transform * score;
            scores.push(influence);
            if group.is_empty() {
                continue;
            }
            groups += 1;
            cr1 += squared(influence);
            // U_g' (I-U_g U_g')^(-a) = (I-U_g' U_g)^(-a) U_g'.
            // The right hand form only needs a 4 by 4 eigendecomposition.
            let eig = block.symmetric_eigen();
            if eig.eigenvalues.min() <= 1e-12 {
                valid_blocks = false;
                continue;
            }
            let rotate = transform * eig.eigenvectors;
            let z = eig.eigenvectors.transpose() * score;
            cr2 += squared(rotate * z.component_div(&eig.eigenvalues.map(f64::sqrt)));
            cr3 += squared(rotate * z.component_div(&eig.eigenvalues));
        }
        result["max_leverage"] = json!(max_leverage);
        result["clusters"] = json!(groups);
        let mut errors = json!({
            "HC0": se(hc0), "HC1": se(hc0*(n as f64/(n-4) as f64)),
            "HC2": null, "HC3": null, "CRV1":null, "CRV2":null, "CRV3":null,
            "HAC":null, "wild_bootstrap":null
        });
        if 1. - max_leverage > 1e-12 {
            errors["HC2"] = se(hc2);
            errors["HC3"] = se(hc3);
        }
        if groups > 1 {
            let g = groups as f64;
            errors["CRV1"] = se(cr1 * (g / (g - 1.) * (n - 1) as f64 / (n - 4) as f64));
            if valid_blocks {
                errors["CRV2"] = se(cr2);
                errors["CRV3"] = se(cr3 * ((g - 1.) / g));
            }
            let mut hac = cr1;
            let lags = 5.min(scores.len() - 1);
            for lag in 1..=lags {
                let w = 1. - lag as f64 / (lags + 1) as f64;
                for i in lag..scores.len() {
                    hac += scores[i].component_mul(&scores[i - lag]) * (2. * w);
                }
            }
            result["hac_lags"] = json!(lags);
            errors["HAC"] = se(hac);
            errors["wild_bootstrap"] = se(wild(&scores, seed));
        }
        result["standard_errors"] = errors;
        Ok(result)
    }
}
