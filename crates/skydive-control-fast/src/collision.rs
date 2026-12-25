use crate::{abi::*, ControlContext};
pub fn step(c: &mut ControlContext, i: &Frame, o: &mut Frame) -> Result {
    let ng = c.weights[0].len() - 1;
    let n = i.n;
    if n > 16_777_216 {
        return Err(CAP);
    }
    match i.m {
        // Swept X-axis interval of all reachable poses.
        0 => {
            let [ids, xpos, radii, limits, shoulder_a, shoulder_b, cargo, wrist, bounds, ..] = &i.v;
            let ids = ids.get::<i32>(n)?;
            let p = xpos.get::<f64>(3 * ng)?;
            let r = radii.get::<f64>(n)?;
            let lim = limits.get::<f64>(3)?;
            let a = finite(shoulder_a.get::<f64>(3)?[0])?;
            let b = finite(shoulder_b.get::<f64>(3)?[0])?;
            let mut span = lim[0];
            if cargo.len > 0 {
                let w = wrist.get::<f64>(3)?;
                let radius = bounds.get::<f64>(ng)?;
                for &id in cargo.get::<i32>(cargo.len)? {
                    let id = id as usize;
                    if id >= ng {
                        return Err(INVALID);
                    }
                    let d2 = (0..3).map(|k| (p[id * 3 + k] - w[k]).powi(2)).sum::<f64>();
                    span = span.max(finite(lim[1] + (d2.sqrt() + radius[id]) + lim[2])?);
                }
            }
            o.n = 0;
            check(lim)?;
            let mask = o.v[0].put::<u8>(n)?;
            for j in 0..n {
                let g = ids[j] as usize;
                if g >= ng {
                    return Err(INVALID);
                }
                let x = finite(p[3 * g])?;
                let radius = finite(r[j])?;
                let active = (x + radius >= a.min(b) - span && x - radius <= a.max(b) + span) as u8;
                o.n |= usize::from(active != mask[j]);
                mask[j] = active;
            }
        }
        1 => {
            let [ids, p, r, oldp, oldr, lever, margin, base, turn, p0, r0, bound, ..] = &i.v;
            let ids = ids.get::<i32>(n)?;
            let p = p.get::<f64>(3 * ng)?;
            let r = r.get::<f64>(9 * ng)?;
            let op = oldp.get::<f64>(3 * n)?;
            let or = oldr.get::<f64>(9 * n)?;
            let lever = lever.get::<f64>(n)?;
            let margin = margin.get::<f64>(n)?;
            let diff = |x: &[f64], y: &[f64]| {
                x.iter()
                    .zip(y)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    .sqrt()
            };
            let d =
                diff(base.get(3)?, p0.get(3)?) + 0.8 * diff(turn.get(9)?, r0.get(9)?) / 2f64.sqrt();
            let mut valid = finite(d)? < finite(bound.get::<f64>(1)?[0])?;
            for j in 0..n {
                let g = ids[j] as usize;
                if g >= ng {
                    return Err(INVALID);
                }
                let d = diff(&p[g * 3..g * 3 + 3], &op[j * 3..])
                    + lever[j] * diff(&r[g * 9..g * 9 + 9], &or[j * 9..]);
                valid &= finite(d)? < finite(margin[j])?;
            }
            o.n = valid as usize;
        }
        2 => {
            let [ids, p, r, local, size, ..] = &i.v;
            let ids = ids.get::<i32>(n)?;
            let p = p.get::<f64>(ng * 3)?;
            let r = r.get::<f64>(ng * 9)?;
            let l = local.get::<f64>(3 * n)?;
            let s = size.get::<f64>(3 * n)?;
            let [mid, ext, ..] = &mut o.v;
            let mid = mid.put::<f64>(ng * 3)?;
            let ext = ext.put::<f64>(ng * 3)?;
            for j in 0..n {
                let g = ids[j] as usize;
                if g >= ng {
                    return Err(INVALID);
                }
                for k in 0..3 {
                    let a = g * 3 + k;
                    let rot = &r[3 * a..3 * a + 3];
                    mid[a] = finite(p[a] + dot(rot, &l[3 * j..]))?;
                    ext[a] = finite((0..3).map(|b| rot[b].abs() * s[3 * j + b]).sum())?;
                }
            }
        }
        3 => {
            let [a, b, mid, ext, pad, ..] = &i.v;
            let a = a.get::<i32>(n)?;
            let b = b.get::<i32>(n)?;
            let count = mid.len / 3;
            let mid = mid.get::<f64>(count * 3)?;
            let ext = ext.get::<f64>(count * 3)?;
            let pad = pad.get::<f64>(if pad.len == 1 { 1 } else { n })?;
            let result = o.v[0].put::<i32>(n)?;
            o.n = 0;
            for j in 0..n {
                let x = a[j] as usize;
                let y = b[j] as usize;
                if x >= count || y >= count {
                    return Err(INVALID);
                }
                let limit = finite(pad[if pad.len() == 1 { 0 } else { j }])?;
                let mut hit = true;
                for k in 0..3 {
                    let (u, v) = (3 * x + k, 3 * y + k);
                    if finite(mid[u] - mid[v])?.abs() > finite(ext[u] + ext[v] + limit)? {
                        hit = false;
                        break;
                    }
                }
                if hit {
                    result[o.n] = j as i32;
                    o.n += 1;
                }
            }
        }
        _ => return Err(INVALID),
    }
    Ok(())
}
