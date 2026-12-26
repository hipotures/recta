//! Recut a rank-47 binary bundle in a prescribed triple of GL frames.
//! Usage: rank47_recut INPUT P Q R NEW_OUTPUT
#[path = "support/gl.rs"]
mod gl;
use gl::{frames, leg, units};
use recta_core::{
    algebra::{BigRat, RingKind::F2},
    bundle::verify_bundle,
    circuit::{Circuit, LinearOp::Add},
};
use std::{fs, path::Path};
fn close(tri: &[u128], mut p: u128, allowed: u128) -> u128 {
    loop {
        let old = p;
        for t in tri {
            let need = t & !p;
            if need & allowed != 0 && need.is_power_of_two() {
                p |= need;
            }
        }
        if old == p {
            return p;
        }
    }
}
fn cut(xs: &[u16], u: &[u16; 16], budget: usize, extra: u16) -> Option<Vec<u16>> {
    assert!(xs.len() + 17 < 128);
    let mut d = xs.to_vec();
    let mut input = 0;
    for &x in u {
        let i = d.iter().position(|&y| y == x).unwrap_or_else(|| {
            d.push(x);
            d.len() - 1
        });
        input |= 1u128 << i;
    }
    if extra != 0 {
        d.push(extra);
    }
    let mut tri = vec![];
    for (i, &x) in d.iter().enumerate() {
        for (j, &y) in d[..i].iter().enumerate() {
            if let Some(k) = d[..j].iter().position(|&z| z == x ^ y) {
                tri.push((1u128 << i) | (1 << j) | (1 << k));
            }
        }
    }
    let s = (1u128 << xs.len()) - 1;
    // Any realization of all signals from 16 inputs has at least
    // |S|-16 independent gate rows on the formal signal symbols.
    let mut pivots = [0u128; 128];
    let mut rank = 0;
    for &t in &tri {
        if t & !s != 0 {
            continue;
        }
        let mut r = t;
        while r != 0 {
            let slot = &mut pivots[r.trailing_zeros() as usize];
            if *slot == 0 {
                *slot = r;
                rank += 1;
                break;
            }
            r ^= *slot;
        }
    }
    if rank + 16 < xs.len() {
        return None;
    }
    if close(&tri, input, u128::MAX) & s != s {
        return None;
    }
    fn visit(
        tri: &[u128],
        u: u128,
        s: u128,
        start: u128,
        budget: usize,
        seen: &mut std::collections::HashSet<u128>,
    ) -> Option<u128> {
        if start.count_ones() == 16 {
            return (close(tri, start, s) == s).then_some(start);
        }
        if budget == 0 || !seen.insert(start) {
            return None;
        }
        let known = start | u;
        let derived = close(tri, start, s);
        for &t in tri {
            let next = t & !known;
            if next & s != 0 && next.is_power_of_two() && derived & next == 0 {
                if let Some(b) = visit(tri, u, s, start | next, budget - 1, seen) {
                    return Some(b);
                }
            }
        }
        None
    }
    let more = if extra == 0 {
        0
    } else {
        1u128 << (d.len() - 1)
    };
    let b = visit(
        &tri,
        input | more,
        s,
        input & s,
        budget,
        &mut Default::default(),
    )?;
    if close(&tri, input, b | more) & b != b {
        return None;
    }
    Some(
        (0..d.len())
            .filter(|&i| b >> i & 1 == 1)
            .map(|i| d[i])
            .collect(),
    )
}

// Enumerate new independent interface rows computed from available units
// and earlier rows. Core closure is restricted to the selected signal set.
// Try substituting one non-target signal by a missing unit before paying
// for a boundary-only helper.
fn recut(
    signals: &[u16],
    targets: &[u16],
    inputs: &[u16; 16],
) -> Option<(Vec<u16>, Vec<u16>, u16)> {
    let mut trial = signals.to_vec();
    for (i, &old) in signals.iter().enumerate() {
        if targets.contains(&old) || inputs.contains(&old) {
            continue;
        }
        for &x in inputs {
            if signals.contains(&x) {
                continue;
            }
            trial[i] = x;
            if let Some(b) = cut(&trial, inputs, 16, 0) {
                return Some((trial, b, 0));
            }
        }
        trial[i] = old;
    }
    if let Some(b) = cut(signals, inputs, 16, 0) {
        return Some((trial, b, 0));
    }
    // Move a boundary helper into the core interface by evicting an
    // internal helper. The new signal can itself be a pair of units.
    for (i, &x) in inputs.iter().enumerate() {
        for &y in &inputs[..i] {
            let z = x ^ y;
            if signals.contains(&z) {
                continue;
            }
            for (j, &old) in signals.iter().enumerate() {
                if targets.contains(&old) || inputs.contains(&old) {
                    continue;
                }
                trial[j] = z;
                if let Some(b) = cut(&trial, inputs, 16, 0) {
                    return Some((trial, b, 0));
                }
                trial[j] = old;
            }
        }
    }
    for (i, &x) in inputs.iter().enumerate() {
        for &y in &inputs[..i] {
            let extra = x ^ y;
            if !signals.contains(&extra)
                && let Some(b) = cut(signals, inputs, 16, extra)
            {
                return Some((trial, b, extra));
            }
        }
    }
    None
}

fn emit(inputs: &[u16], allowed: &[u16], targets: &[u16], transpose: bool) -> String {
    let mut v = inputs.to_vec();
    let mut ops = vec![];
    while targets.iter().any(|x| !v.contains(x)) {
        let prev = v.len();
        for &x in allowed {
            if v.contains(&x) {
                continue;
            }
            for a in 0..v.len() {
                if let Some(b) = v.iter().position(|&y| y == x ^ v[a]) {
                    ops.push(Add(a, b));
                    v.push(x);
                    break;
                }
            }
        }
        assert!(v.len() > prev);
    }
    let out = targets
        .iter()
        .map(|x| Some((v.iter().position(|y| y == x).unwrap(), BigRat::from_i64(1))))
        .collect();
    let c = Circuit::new(inputs.len(), F2, ops, out);
    (if transpose { c.transpose() } else { c }).to_slp_string(false)
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    assert_eq!(args.len(), 5, "expected INPUT P Q R NEW_OUTPUT");
    let b = verify_bundle(Path::new(&args[0]), F2, Some((4, 4, 4))).unwrap();
    let out = Path::new(&args[4]);
    assert!(!out.exists());
    let fs = frames();
    let axes = [1, 2, 3].map(|i| fs[args[i].parse::<usize>().unwrap()]);
    let mut texts = vec![];
    for i in 0..3 {
        let (t, s) = leg(&b, i);
        let mut u = units(axes[i].0, axes[(i + 1) % 3].1);
        if i == 2 {
            let old = u;
            u = std::array::from_fn(|k| old[k % 4 * 4 + k / 4]);
        }
        let (signals, frame, extra) =
            recut(&s, &t, &u).unwrap_or_else(|| panic!("no cut for leg {i}"));
        let mut allowed = frame.clone();
        if extra != 0 {
            allowed.push(extra);
        }
        texts.push((i, emit(&frame, &signals, &t, i == 2)));
        texts.push((i + 3, emit(&u, &allowed, &frame, i == 2)));
    }
    let stage = out.with_extension(format!("stage-{}", std::process::id()));
    fs::create_dir(&stage).unwrap();
    for (i, text) in texts {
        fs::write(stage.join(format!("{}.slp", b.legs[i].name)), text).unwrap();
    }
    let after = verify_bundle(&stage, F2, Some((4, 4, 4))).unwrap();
    assert_eq!(
        (
            after.rank,
            after.brent_ok,
            after.core_stats.unary_neg + after.cob_stats.unary_neg
        ),
        (47, 4096, 0)
    );
    assert_eq!(after.legs[1].stats.add_sub, b.legs[1].stats.add_sub);
    println!(
        "core={} total={} legs={:?} Brent=4096/4096",
        after.core_ops(),
        after.one_shot(),
        after
            .legs
            .iter()
            .map(|l| l.stats.add_sub)
            .collect::<Vec<_>>()
    );
    fs::rename(stage, out).unwrap();
}
