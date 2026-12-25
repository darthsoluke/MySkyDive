use crate::abi::*;
#[derive(Clone, Copy, Default)]
pub struct Hand {
    pub key: usize,
    pub force: [f64; 5],
    pub centre: [f64; 15],
    pub load: [f64; 3],
    pub opposed: bool,
}
pub struct Patch {
    pub side: usize,
    pub row: usize,
    pub ix: usize,
    pub geom: usize,
    pub item: usize,
    pub sign: f64,
}
impl Hand {
    pub fn risk(&self, old: &Hand, saturated: f64, slip: f64) -> f64 {
        if self.key == 0 || old.key != self.key {
            return 0.;
        }
        let mut loss = 0f64;
        let mut travel = 0f64;
        for i in 0..5 {
            loss = loss.max(old.force[i] - self.force[i]);
            if old.force[i] > 0.1 && self.force[i] > 0.1 {
                travel = travel.max(
                    (3 * i..3 * i + 3)
                        .map(|j| (self.centre[j] - old.centre[j]).powi(2))
                        .sum::<f64>()
                        .sqrt(),
                );
            }
        }
        let change = (0..3)
            .map(|j| (self.load[j] - old.load[j]).powi(2))
            .sum::<f64>()
            .sqrt();
        (0.18 * saturated
            + 0.08 * (travel / 0.001).min(1.)
            + 0.36 * (slip / 0.004).min(1.)
            + 0.12 * loss.min(1.)
            + 0.55 * ((change - 0.05) / 0.18).clamp(0., 1.)
            + if old.opposed && !self.opposed {
                0.6
            } else {
                0.
            })
        .min(1.)
    }
}
pub fn wrist(v: &[View], x: &mut [f64]) -> Result<Hand> {
    let r = v[0].get::<f64>(9)?;
    let f = v[1].get::<f64>(3)?;
    let t = v[2].get::<f64>(3)?;
    let com = v[3].get::<f64>(3)?;
    let pos = v[4].get::<f64>(3)?;
    let bias = v[5].get::<f64>(3)?;
    x[..3].copy_from_slice(&mv(r, f));
    x[3..6].copy_from_slice(&mv(r, t));
    let delta: [f64; 3] = std::array::from_fn(|i| com[i] - pos[i]);
    let torque = cross(&delta, bias);
    for i in 0..3 {
        x[6 + i] = x[i] - bias[i];
        x[9 + i] = x[3 + i] - torque[i];
    }
    Ok(Hand {
        load: x[6..9].try_into().unwrap(),
        ..Default::default()
    })
}
