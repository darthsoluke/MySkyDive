use crate::{abi::*, ControlContext};

// Rotation vector of target * actual^T, using the best conditioned quaternion component.
pub(crate) fn angular(t: &[f64], a: &[f64]) -> [f64; 3] {
    let m: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| dot(&t[3 * i..3 * i + 3], &a[3 * j..3 * j + 3]))
    });
    let trace = m[0][0] + m[1][1] + m[2][2];
    let mut v = [m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1]];
    let w = if trace >= 0. {
        1. + trace
    } else {
        let i = if m[0][0] >= m[1][1] && m[0][0] >= m[2][2] {
            0
        } else if m[1][1] >= m[2][2] {
            1
        } else {
            2
        };
        let w = v[i];
        for j in 0..3 {
            v[j] = m[i][j] + m[j][i];
        }
        v[i] = 1. + 2. * m[i][i] - trace;
        w
    };
    let norm = dot(&v, &v).sqrt();
    if norm == 0. {
        return [0.; 3];
    }
    let mut angle = 2. * norm.atan2(w);
    if angle > std::f64::consts::PI {
        angle -= std::f64::consts::TAU;
    }
    v.map(|x| x * angle / norm)
}
pub(crate) fn solve(g: &mut [[f64; 6]; 6], rhs: &mut [[f64; 6]; 2]) -> Result {
    for i in 0..6 {
        for j in 0..=i {
            let x = g[i][j] - dot(&g[i][..j], &g[j][..j]);
            if i == j {
                if !x.is_finite() || x <= 0. {
                    return Err(FACTOR);
                }
                g[i][j] = x.sqrt();
            } else {
                g[i][j] = x / g[j][j];
            }
        }
    }
    for b in rhs {
        for j in 0..6 {
            b[j] = (b[j] - dot(&g[j][..j], &b[..j])) / g[j][j];
        }
        for j in (0..6).rev() {
            for h in j + 1..6 {
                b[j] -= g[h][j] * b[h];
            }
            b[j] /= g[j][j];
        }
    }
    Ok(())
}
pub fn step(_: &mut ControlContext, i: &Frame, o: &mut Frame) -> Result {
    let [params, targets, prev, sites, jacs, cols, ctrl, q, rest, lag, limits, v, a, rows, ..] =
        &i.v;
    let p = params.get::<f64>(21)?;
    check(p)?;
    let (dt, vmax, amax, jmax) = (p[0], p[1], p[2], p[3]);
    if dt <= 0. || vmax <= 0. || amax <= 0. || jmax <= 0. || i.n > 8 || i.m > 1_000_000 {
        return Err(INVALID);
    }
    let enabled = p[4] as usize;
    let held = p[5] as usize;
    if !(1..=3).contains(&enabled) || held > 2 {
        return Err(INVALID);
    }
    let (base, pivot, axis) = (&p[11..14], &p[14..17], &p[17..20]);
    let t = targets.get::<f64>(24)?;
    let last = prev.get::<f64>(24)?;
    let sites = sites.get::<f64>(24)?;
    let jac = jacs.get::<f64>(12 * i.m)?;
    let cols = cols.get::<i32>(14)?;
    let ctrl = ctrl.get::<f64>(14)?;
    let q = q.get::<f64>(14)?;
    let rest = rest.get::<f64>(14)?;
    let lag = lag.get::<f64>(14)?;
    let limits = limits.get::<f64>(14)?;
    let v = v.get::<f64>(19)?;
    let a = a.get::<f64>(19)?;
    let barriers = rows.get::<f64>(i.n * 20)?;
    for b in [t, last, sites, ctrl, q, rest, lag, limits, v, a, barriers] {
        check(b)?;
    }
    let mut rate = [0.; 19];
    rate[..5].copy_from_slice(&p[6..11]);
    for s in 0..2 {
        if enabled & (1 << s) == 0 {
            continue;
        }
        let off = 7 * s;
        let target = &t[12 * s..12 * s + 12];
        let mut old = &last[12 * s..12 * s + 12];
        let site = &sites[12 * s..12 * s + 12];
        let mut feed = [0.; 6];
        for k in 0..3 {
            feed[k] = target[k] - old[k];
        }
        feed[3..].copy_from_slice(&angular(&target[3..], &old[3..]));
        if dot(&feed[..3], &feed[..3]) > (dt * 1.1).powi(2)
            || dot(&feed[3..], &feed[3..]) > (dt * vmax).powi(2)
        {
            feed = [0.; 6];
            old = target;
        }
        let mut err = [0.; 6];
        for k in 0..3 {
            err[k] = old[k] - site[k];
        }
        err[3..].copy_from_slice(&angular(&old[3..], &site[3..]));
        let (x, y, z) = (site[0] - pivot[0], site[1] - pivot[1], site[2] - pivot[2]);
        let (sx, sy) = (axis[0], axis[1]);
        let bv = [
            rate[0] + rate[2] * (base[1] - site[1]) + rate[4] * sy * z,
            rate[1] + rate[2] * (site[0] - base[0]) - rate[4] * sx * z,
            rate[3] + rate[4] * (sx * y - sy * x),
            rate[4] * sx,
            rate[4] * sy,
            rate[2] + rate[4] * axis[2],
        ];
        let mut mat = [[0.; 7]; 6];
        let mut rhs = [[0.; 6]; 2];
        let posture: [f64; 7] =
            std::array::from_fn(|j| 0.1 * (rest[off + j] - ctrl[off + j]).clamp(-0.45, 0.45));
        for k in 0..6 {
            for j in 0..7 {
                let col = cols[off + j] as usize;
                if col >= i.m {
                    return Err(INVALID);
                }
                mat[k][j] = finite(jac[(6 * s + k) * i.m + col])?;
                err[k] -= mat[k][j] * (ctrl[off + j] - q[off + j]);
            }
            rhs[0][k] = feed[k] / dt - bv[k];
            rhs[1][k] = 38. * err[k] - dot(&mat[k], &posture);
        }
        let mut gram = std::array::from_fn(|j| {
            std::array::from_fn(|k| dot(&mat[j], &mat[k]) + if j == k { p[20] } else { 0. })
        });
        solve(&mut gram, &mut rhs)?;
        for j in 0..7 {
            let proj = |b: &[f64]| (0..6).map(|k| mat[k][j] * b[k]).sum::<f64>();
            rate[5 + off + j] =
                posture[j] + proj(&rhs[0]) * (1. + 38. * lag[off + j]) + proj(&rhs[1]);
        }
    }
    let mut lo = [0.; 14];
    let mut hi = lo;
    for j in 0..14 {
        let k = 5 + j;
        lo[j] = (-vmax)
            .max((-limits[j] - ctrl[j]) / dt)
            .max(v[k] + dt * (-amax).max(a[k] - jmax * dt));
        hi[j] = vmax
            .min((limits[j] - ctrl[j]) / dt)
            .min(v[k] + dt * amax.min(a[k] + jmax * dt));
        if lo[j] > hi[j] {
            return Err(CONSTRAINT);
        }
        let dv = finite(rate[k])?.clamp(-vmax, vmax) - v[k];
        let limit = (jmax * dv.abs()).sqrt() * dt;
        rate[k] = (v[k] + dv.clamp(-limit, limit)).clamp(lo[j], hi[j]);
    }
    for _ in 0..4 {
        let mut changed = false;
        for r in barriers.chunks_exact(20) {
            let gap = r[19] - dot(r, &rate);
            if gap <= 1e-8 {
                continue;
            }
            let mut dir = [0.; 14];
            for j in 0..14 {
                let k = 5 + j;
                let side = 1 << (j / 7);
                if enabled & side != 0
                    && if r[k] > 0. {
                        rate[k] < hi[j]
                    } else {
                        rate[k] > lo[j]
                    }
                {
                    dir[j] = r[k]
                        * if enabled == 3 && side == held {
                            0.1
                        } else {
                            1.
                        };
                }
            }
            let denom = dot(&r[5..19], &dir);
            if denom < 1e-12 {
                return Err(CONSTRAINT);
            }
            for j in 0..14 {
                rate[j + 5] = (rate[j + 5] + dir[j] * (gap / denom)).clamp(lo[j], hi[j]);
            }
            changed = true;
        }
        if !changed {
            break;
        }
    }
    if barriers
        .chunks_exact(20)
        .any(|r| dot(r, &rate) < r[19] - 1e-6)
    {
        return Err(CONSTRAINT);
    }
    let result = o.v[0].put::<f64>(52)?;
    result[..19].copy_from_slice(&rate);
    for j in 0..19 {
        result[j + 19] = (rate[j] - v[j]) / dt;
    }
    for j in 0..14 {
        result[j + 38] = ctrl[j] + rate[j + 5] * dt;
    }
    check(result)
}
