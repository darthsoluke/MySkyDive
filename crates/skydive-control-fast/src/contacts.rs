use crate::{abi::*, tactile::*, ControlContext};
pub fn step(c: &mut ControlContext, i: &Frame, o: &mut Frame) -> Result {
    let (n, m) = (i.n, i.m);
    if n > c.pairs.capacity() || m > i32::MAX as usize {
        return Err(CAP);
    }
    let ng = c.weights[0].len() - 1;
    let [geom, dim, addr, point, frame, friction, force, velocity, map, rest @ ..] = &i.v;
    let geom = geom.rows::<i32, 2>(n)?;
    let dim = dim.rows::<i32, 1>(n)?;
    let addr = addr.rows::<i32, 1>(n)?;
    let point = point.rows::<f64, 3>(n)?;
    let frame = frame.rows::<f64, 9>(n)?;
    let friction = friction.rows::<f64, 5>(n)?;
    let f = force.get::<f64>(m)?;
    let vel = velocity.get::<f64>(m)?;
    check(f)?;
    check(vel)?;
    let map = map.get::<i32>(ng * 4)?;
    let [codes, unique, hands, lambda, ix, ids, ..] = &mut o.v;
    let codes = codes.put::<i32>(n)?;
    let unique = unique.put::<i32>(n)?;
    let published = hands.put::<f64>(148)?;
    let mut hands = [0.; 148];
    let lambda = lambda.put::<f64>(m * 2)?;
    let ix = ix.put::<i32>(2 * n)?;
    let ids = ids.put::<i32>(2 * n)?;
    lambda.fill(0.);

    c.pairs.clear();
    c.scratch.clear();
    for w in &mut c.weights {
        w.fill(0.);
    }
    for (j, code) in codes.iter_mut().enumerate() {
        *code = -1;
        let [a, b] = geom.at(j);
        if a as usize >= ng || b as usize >= ng {
            return Err(INVALID);
        }
        let [row] = addr.at(j);
        if row < 0 {
            continue;
        }
        let row = row as usize;
        let [d] = dim.at(j);
        if !matches!(d, 1 | 3 | 4 | 6) || row + d as usize > m {
            return Err(INVALID);
        }
        let normal = finite(f[row])?;
        if normal > 1e-6 {
            *code = a.min(b) * ng as i32 + a.max(b);
            c.pairs.push(*code);
        }
        if normal <= 0. {
            continue;
        }
        for (g, h, sign) in [(a, b, 1.), (b, a, -1.)] {
            let g = g as usize;
            let h = h as usize;
            let side = map[4 * g];
            if side < 0 || side == map[4 * h] {
                continue;
            }
            let side = side as usize;
            let item = map[4 * h + 3] as usize;
            if side >= 2 || item > ng || d < 3 {
                return Err(INVALID);
            }
            c.weights[side][item] += normal;
            c.scratch.push(Patch {
                side,
                row,
                ix: j,
                geom: g,
                item,
                sign,
            });
        }
    }
    c.pairs.sort_unstable();
    c.pairs.dedup();
    o.n = c.pairs.len();
    unique[..o.n].copy_from_slice(&c.pairs);
    let mut next = [Hand::default(); 2];
    for s in 0..2 {
        let x = &mut hands[74 * s..74 * (s + 1)];
        let view = &rest[6 * s..];
        let mut hand = wrist(view, x)?;
        let r = view[0].get::<f64>(9)?;
        let origin = view[4].get::<f64>(3)?;
        let w = &c.weights[s];
        let mut key = 0;
        let mut best = 0.001;
        for (j, &load) in w.iter().enumerate().skip(1) {
            if load > best {
                best = load;
                key = j;
            }
        }
        let mut oppose = [[0.; 3]; 2];
        let mut valid = 0;
        if w[key] >= 0.001 {
            hand.key = key;
            for p in &c.scratch {
                if p.side != s || p.item != key {
                    continue;
                }
                let digit = map[p.geom * 4 + 1] as usize;
                let kind = map[p.geom * 4 + 2] as usize;
                if digit >= 5 || kind >= 3 {
                    return Err(INVALID);
                }
                let j = p.ix;
                let a = p.row;
                let normal = f[a];
                let u = f[a + 1];
                let v = f[a + 2];
                let rot = frame.at(j);
                let pos = point.at(j);
                let mu = friction.at(j);
                if finite(mu[0])? <= 0. || finite(mu[1])? <= 0. {
                    return Err(INVALID);
                }
                hand.force[digit] += normal;
                x[17 + digit] += u.hypot(v);
                x[22 + digit * 3 + kind] += normal;
                let delta: [f64; 3] = std::array::from_fn(|l| pos[l] - origin[l]);
                for k in 0..3 {
                    let h = 3 * digit + k;
                    x[37 + h] += p.sign * (normal * rot[k] + (u * rot[3 + k] + v * rot[6 + k]));
                    oppose[usize::from(digit != 0)][k] += p.sign * normal * rot[k];
                    hand.centre[h] +=
                        normal * (delta[0] * r[k] + delta[1] * r[3 + k] + delta[2] * r[6 + k]);
                }
                lambda[s * m + a] = -normal;
                x[68] += 1.;
                if (u / mu[0]).hypot(v / mu[1]) > 0.9 * normal {
                    x[70] += normal;
                }
                x[71] += normal * vel[a + 1].hypot(vel[a + 2]);
                if normal > 0.03 {
                    ix[s * n + valid] = j as i32;
                    ids[s * n + valid] = p.geom as i32;
                    valid += 1;
                }
            }
            for j in 0..15 {
                hand.centre[j] /= hand.force[j / 3].max(1e-8);
            }
            hand.opposed = key > 0
                && hand.force[0] > 0.05
                && hand.force[1..].iter().any(|f| *f > 0.05)
                && dot(&oppose[0], &oppose[1]) < 0.;
            x[12..17].copy_from_slice(&hand.force);
            x[52..67].copy_from_slice(&hand.centre);
            x[67] = key as f64;
            x[69] = hand.opposed as u8 as f64;
            x[70] /= w[key];
            x[71] /= w[key];
            x[72] = hand.risk(&c.prev[s], x[70], x[71]);
            x[73] = valid as f64;
        }
        check(x)?;
        next[s] = hand;
    }
    published.copy_from_slice(&hands);
    c.prev = next;
    Ok(())
}
