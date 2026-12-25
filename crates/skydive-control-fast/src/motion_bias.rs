use crate::{abi::*, ControlContext};
// Match the multiply-add order of small matrix-vector and matrix-matrix
// products. Rounding before the dt division affects long sliding grasps.
fn product(a: &[f64], b: &[f64], vector: bool) -> f64 {
    let (i, j) = if vector { (1, 0) } else { (0, 1) };
    a[2].mul_add(b[2], a[j].mul_add(b[j], a[i] * b[i]))
}
pub fn step(c: &mut ControlContext, i: &Frame, o: &mut Frame) -> Result {
    let (n, m) = (i.n, i.m);
    if n > c.pairs.capacity() || m > i32::MAX as usize {
        return Err(CAP);
    }
    let [geom, dim, addr, point, frame, mount, rotation, prev, shift, twist, params, vel, aref, kb, ..] =
        &i.v;
    let geom = geom.rows::<i32, 2>(n)?;
    let dim = dim.rows::<i32, 1>(n)?;
    let addr = addr.rows::<i32, 1>(n)?;
    let point = point.rows::<f64, 3>(n)?;
    let frame = frame.rows::<f64, 9>(n)?;
    let mount = mount.get::<u8>(c.weights[0].len() - 1)?;
    let rot = rotation.get::<f64>(9)?;
    let prev = prev.get::<f64>(3)?;
    let shift = shift.get::<f64>(3)?;
    let twist = twist.get::<f64>(6)?;
    let params = params.get::<f64>(3)?;
    for b in [rot, prev, shift, twist, params] {
        check(b)?;
    }
    let dt = finite(params[0])?;
    if dt <= 0. {
        return Err(INVALID);
    }
    let vel = vel.get::<f64>(m)?;
    let aref = aref.get::<f64>(m)?;
    let kb = kb.get::<f64>(4 * m)?;
    let [v, a, ..] = &mut o.v;
    let v = v.put::<f64>(m)?;
    let a = a.put::<f64>(m)?;
    v.copy_from_slice(vel);
    a.copy_from_slice(aref);
    for j in 0..n {
        let [g, h] = geom.at(j);
        let sign = *mount.get(h as usize).ok_or(INVALID)? as f64
            - *mount.get(g as usize).ok_or(INVALID)? as f64;
        let [row] = addr.at(j);
        if sign == 0. || row < 0 {
            continue;
        }
        let [d] = dim.at(j);
        let row = row as usize;
        if !matches!(d, 1 | 3 | 4 | 6) || row + d as usize > m {
            return Err(INVALID);
        }
        let mut t: [f64; 6] = twist.try_into().unwrap();
        if params[1] == 0. {
            let p = point.at(j);
            let delta: [f64; 3] = std::array::from_fn(|k| p[k] - prev[k]);
            let q: [f64; 3] =
                std::array::from_fn(|k| product(&rot[k * 3..], &delta, params[2] == 0.));
            for k in 0..3 {
                t[k] = (shift[k] + q[k] - p[k]) / dt;
            }
        }
        let axes = frame.at(j);
        for k in 0..d as usize {
            let axis = &axes[3 * (k % 3)..3 * (k % 3) + 3];
            let speed = &t[3 * (k / 3)..];
            let x = sign
                * if params[2] == 0. {
                    product(axis, speed, false)
                } else if k >= 3 || params[1] != 0. {
                    product(axis, speed, true)
                } else {
                    dot(axis, speed)
                };
            let z = row + k;
            v[z] += x;
            a[z] -= kb[z * 4 + 1] * x;
        }
    }
    check(v)?;
    check(a)
}
