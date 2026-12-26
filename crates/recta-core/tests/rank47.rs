//! A restricted lower bound on square-basis cores for the committed C5 tensor.
//! See results/ROUND2.md through results/ROUND4.md for the projection argument.
use recta_core::{
    algebra::RingKind::F2,
    bundle::verify_bundle,
    circuit::Circuit,
    sat_lns::{circuit_to_f2_circuit, eval_dag_f2},
};
use std::path::Path;

#[derive(Clone)]
struct Span {
    pivots: [u64; 64],
    rank: usize,
}

impl Span {
    fn default() -> Self {
        Self {
            pivots: [0; 64],
            rank: 0,
        }
    }
    fn insert(&mut self, mut x: u64) -> bool {
        while x != 0 {
            let p = &mut self.pivots[x.trailing_zeros() as usize];
            if *p == 0 {
                *p = x;
                self.rank += 1;
                return true;
            }
            x ^= *p;
        }
        false
    }
}

// A profile fixes the outside value, its formal anchor, the forced
// dictionary helpers and independent projected differences.
type Profile = (u64, u64, Vec<usize>, Vec<u64>);
fn triples(leg: usize, d: &Dictionary, profiles: &[Profile], ids: &[Option<usize>]) {
    // With eleven W dictionary helpers, the highest possible rank
    // including the target triangles is 26. At most 27 on U or V.
    // Charge a loss for each low slot, allowing one exceptional
    // triangle for every two such slots.
    let budget: usize = if leg == 2 { 11 } else { 3 };
    if leg == 2 {
        for high in 0..=7 {
            for low in 0..=budget - high {
                let medium = budget - high - low;
                assert!((3 + 3 * high).min(7) + 2 * medium + low + low / 2 + low.div_ceil(2) <= 26);
            }
        }
    }
    let mut low_index = vec![0; d.reps.len()];
    let mut n = 0;
    for i in d.group(1) {
        low_index[i] = 1u128 << n;
        n += 1;
    }
    let lows: Vec<_> = profiles
        .iter()
        .map(|p| p.2.iter().fold(0, |v, &i| v | low_index[i]))
        .collect();
    let required = |low: u128| {
        if leg == 2 {
            5 + (low.count_ones() as usize).div_ceil(2)
        } else {
            4
        }
    };
    // In x+y=z there can be no pair edge to D. Without an anchor on
    // every outsider, the triangle only eliminates a free symbol.
    let mut best = vec![0usize; 65536];
    let mut anchored = vec![];
    for (x, _, f, rows) in profiles {
        if f.len() <= budget {
            let i = *x as usize;
            if best[i] == 0 {
                anchored.push(i);
            }
            best[i] = best[i].max(rows.len() + 1);
        }
    }
    assert!(best.iter().copied().max().unwrap() < required(0));
    anchored.sort_unstable();
    let mut triangles = 0usize;
    let mut candidates = 0;
    for (i, &x) in anchored.iter().enumerate() {
        for &y in &anchored[..i] {
            let z = x ^ y;
            if z > x && best[z] > 0 {
                triangles += 1;
                if best[x] + best[y] + best[z] >= required(0) + 2 {
                    candidates += 1;
                }
            }
        }
    }
    eprintln!("leg={leg} anchored triangles={triangles} potential={candidates}");
    let mut checked = [0usize; 3];
    for (i, (x, a, fx, rx)) in profiles.iter().enumerate() {
        let g = rx.len();
        if 3 * g + 2 < required(lows[i]) {
            continue;
        }
        for (j, (y, b, fy, ry)) in profiles.iter().enumerate().skip(i + 1) {
            let h = ry.len();
            if g + 2 * h + 2 < required(lows[i]) {
                break;
            }
            if x == y {
                continue;
            }
            let low = lows[i] | lows[j];
            if g + 2 * h + 2 < required(low) {
                continue;
            }
            let mut forced = fx.clone();
            for &u in fy {
                if !forced.contains(&u) {
                    forced.push(u);
                }
            }
            if forced.len() > budget {
                continue;
            }
            let mut s = d.base.clone();
            for &u in &forced {
                d.add(&mut s, u);
            }
            let initial = s.rank;
            for &r in rx.iter().chain(ry) {
                s.insert(r);
            }
            let gain = s.rank - initial;
            // An unanchored third outsider can supply at most one
            // projected relation through both edges.
            assert!(gain + 1 < required(low), "unanchored");
            if gain + h + 2 < required(low) {
                continue;
            }
            let ab = ids[(x ^ y) as usize];
            for (k, (z, c, fz, rz)) in profiles.iter().enumerate().skip(j + 1) {
                let potential = gain + rz.len();
                if potential + 2 < required(low) {
                    break;
                }
                if z == x || z == y {
                    continue;
                }
                let need = required(low | lows[k]);
                if potential + 2 < need {
                    continue;
                }
                let triangle = x ^ y == *z;
                let ac = ids[(x ^ z) as usize];
                let bc = ids[(y ^ z) as usize];
                let edges = [ab, ac, bc].iter().flatten().count().min(2);
                if potential + edges + usize::from(triangle) < need {
                    continue;
                }
                let mut trial = s.clone();
                let mut f = forced.clone();
                for &u in fz {
                    if !f.contains(&u) {
                        f.push(u);
                        d.add(&mut trial, u);
                    }
                }
                if f.len() > budget {
                    continue;
                }
                for &r in rz {
                    trial.insert(r);
                }
                if triangle {
                    trial.insert(a ^ b ^ c);
                }
                let links: Vec<_> = [(ab, a ^ b), (ac, a ^ c), (bc, b ^ c)]
                    .into_iter()
                    .filter_map(|(u, r)| Some((u?, r)))
                    .collect();
                for mask in 0usize..(1 << links.len()) {
                    if potential + mask.count_ones() as usize + usize::from(triangle) < need {
                        continue;
                    }
                    let mut span = trial.clone();
                    let mut used = f.clone();
                    for (i, &(u, r)) in links.iter().enumerate() {
                        if mask >> i & 1 != 0 {
                            if u >= 47 && !used.contains(&u) {
                                used.push(u);
                                d.add(&mut span, u);
                            }
                            span.insert(d.reps[u] ^ r);
                        }
                    }
                    if used.len() > budget {
                        continue;
                    }
                    checked[if triangle {
                        2
                    } else if mask == 0 {
                        0
                    } else {
                        1
                    }] += 1;
                    d.check(leg, &span, &used, budget);
                }
            }
        }
    }
    eprintln!("leg={leg} triples={checked:?}");
}
struct Dictionary {
    base: Span,
    // Indices 0..47 are targets. Each helper is represented by one
    // target pair. Other decompositions induce relations on 47 symbols.
    reps: Vec<u64>,
    rels: Vec<Vec<u64>>,
    exceptional: Vec<([usize; 3], u64)>,
}

impl Dictionary {
    fn add(&self, span: &mut Span, id: usize) {
        for &r in &self.rels[id] {
            span.insert(r);
        }
    }
    fn group(&self, gain: usize) -> impl Iterator<Item = usize> + '_ {
        (47..self.reps.len()).filter(move |&i| self.rels[i].len() == gain)
    }
    fn extend(&self, s: &Span, gain: usize) -> Span {
        let mut larger = s.clone();
        for id in self.group(gain) {
            self.add(&mut larger, id);
        }
        larger
    }
    // Resolve the few borderline bounds by trying the remaining rich
    // helper and each exceptional triangle that can fit in the low slots.
    fn refine(&self, span: &Span, forced: &[usize], rich: usize, low: usize, medium: usize) {
        assert_eq!(rich, 1);
        assert!(low <= 2);
        for id in self.group(3).filter(|i| !forced.contains(i)) {
            let mut s = span.clone();
            self.add(&mut s, id);
            let projected = (s.rank + 2 * medium).min(self.extend(&s, 2).rank);
            assert!(
                projected + low < 31,
                "unresolved even without exceptional triangles"
            );
            for &(triple, rel) in &self.exceptional {
                let mut trial = s.clone();
                let mut needed = 0;
                for i in triple {
                    if i >= 47 && i != id && !forced.contains(&i) {
                        if self.rels[i].len() != 1 {
                            needed = usize::MAX;
                            break;
                        }
                        needed += 1;
                        self.add(&mut trial, i);
                    }
                }
                if needed > low {
                    continue;
                }
                trial.insert(rel);
                assert!(
                    (trial.rank + 2 * medium).min(self.extend(&trial, 2).rank) + low - needed < 31
                );
            }
        }
    }

    fn check(&self, leg: usize, span: &Span, forced: &[usize], limit: usize) {
        if forced.len() > limit {
            return;
        }
        let free = limit - forced.len();
        if leg != 2 {
            assert!(span.rank + free < 31);
            return;
        }
        let low0 = forced.iter().filter(|&&i| self.rels[i].len() == 1).count();
        let rich0 = forced.iter().filter(|&&i| self.rels[i].len() == 3).count();
        let high_rank = self.extend(span, 3).rank;
        let mid_rank = self.extend(span, 2).rank;
        let both = self.extend(&self.extend(span, 2), 3).rank;
        for rich in 0..=free.min(7 - rich0) {
            for low in 0..=free - rich {
                let medium = free - rich - low;
                let bound =
                    ((span.rank + 3 * rich).min(high_rank) + 2 * medium).min(mid_rank + 3 * rich);
                if bound.min(both) + low + (low + low0) / 2 >= 31 {
                    assert_eq!(
                        (low + low0) / 2,
                        1,
                        "{forced:?} low={low} rich={rich} medium={medium} rank={}",
                        span.rank
                    );
                    self.refine(span, forced, rich, low, medium);
                }
            }
        }
    }
}

fn certify(leg: usize, targets: &[u64], signals: &[u64]) {
    let mut pairs = vec![vec![]; 65536];
    let mut base = Span::default();
    for (i, &x) in targets.iter().enumerate() {
        assert!(!targets[..i].contains(&x) && x != 0);
        for (j, &y) in targets[..i].iter().enumerate() {
            let pair = (1 << i) | (1 << j);
            pairs[(x ^ y) as usize].push(pair);
            if let Some(k) = targets[..j].iter().position(|&z| z == x ^ y) {
                base.insert(pair | (1 << k));
            }
        }
    }
    let mut coordinates = Span::default();
    for &x in targets {
        coordinates.insert(x);
    }
    assert_eq!(coordinates.rank, 16);
    let mut values = targets.to_vec();
    let mut d = Dictionary {
        base,
        reps: (0..47).map(|i| 1 << i).collect(),
        rels: vec![vec![]; 47],
        exceptional: vec![],
    };
    for (v, p) in pairs.iter().enumerate() {
        if p.len() >= 2 && !targets.contains(&(v as u64)) {
            values.push(v as u64);
            d.reps.push(p[0]);
            d.rels.push(p[1..].iter().map(|x| x ^ p[0]).collect());
        }
    }
    assert!(signals.iter().all(|x| values.contains(x)));
    assert_eq!(d.base.rank, [24, 24, 3][leg]);
    let mut outside = vec![vec![]; 65536];
    let mut touched = vec![false; values.len()];
    for (i, &x) in values.iter().enumerate() {
        for (j, &y) in values[..i].iter().enumerate() {
            let Some(k) = values.iter().position(|&z| z == x ^ y) else {
                outside[(x ^ y) as usize].push((i, j));
                continue;
            };
            if k >= j {
                continue;
            }
            let mut s = d.base.clone();
            for a in [i, j, k] {
                d.add(&mut s, a);
            }
            let rel = d.reps[i] ^ d.reps[j] ^ d.reps[k];
            if s.insert(rel) {
                let mut low = 0;
                for a in [i, j, k] {
                    if d.rels[a].len() == 1 {
                        assert!(!touched[a]);
                        touched[a] = true;
                        low += 1;
                    }
                }
                assert!(low >= 2);
                assert!([i, j, k].iter().all(|&a| d.rels[a].len() != 2));
                d.exceptional.push(([i, j, k], rel));
            }
        }
    }
    if leg == 2 {
        assert_eq!(d.group(3).count(), 7);
        assert_eq!(d.extend(&d.base, 3).rank, 7);
        assert_eq!(d.extend(&d.base, 2).rank, 26);
        assert!(d.rels.iter().all(|r| r.len() <= 3));
        assert_eq!(d.exceptional.len(), 21);
    } else {
        assert!(d.exceptional.is_empty());
        for i in 47..values.len() {
            let mut s = d.base.clone();
            d.add(&mut s, i);
            assert!(s.rank <= 25);
        }
    }
    let limit = [6, 6, 14][leg];
    d.check(leg, &d.base, &[], limit);
    let mut cases = 0;
    let mut profiles = vec![];
    for (x, links) in outside.iter().enumerate() {
        // Distinct pairs for one outside value have disjoint endpoints.
        // Keep one anchor even for zero gain, for a possible joint equation.
        assert!(links.len() < usize::BITS as usize);
        for mask in 1usize..(1 << links.len()) {
            let mut s = d.base.clone();
            let mut forced = vec![];
            let (a, b) = links[mask.trailing_zeros() as usize];
            for (p, &(i, j)) in links.iter().enumerate() {
                if mask >> p & 1 == 0 {
                    continue;
                }
                for h in [i, j] {
                    if h >= 47 {
                        forced.push(h);
                        d.add(&mut s, h);
                    }
                }
                s.insert(d.reps[i] ^ d.reps[j] ^ d.reps[a] ^ d.reps[b]);
            }
            if forced.len() <= limit - 2 {
                let mut span = d.base.clone();
                for &h in &forced {
                    d.add(&mut span, h);
                }
                let gain = s.rank - span.rank;
                // Keep a basis of differences modulo the forced rows. Removing
                // redundant links can only reduce the forced set, which
                // preserves independence. d.check can buy those helpers back.
                if mask.count_ones() as usize == gain + 1 {
                    let mut rows = vec![];
                    for (p, &(i, j)) in links.iter().enumerate() {
                        if mask >> p & 1 == 1 && (i, j) != (a, b) {
                            rows.push(d.reps[i] ^ d.reps[j] ^ d.reps[a] ^ d.reps[b]);
                        }
                    }
                    profiles.push((x as u64, d.reps[a] ^ d.reps[b], forced.clone(), rows));
                }
            }
            if mask.count_ones() < 2 {
                continue;
            }
            d.check(leg, &s, &forced, limit - 1);
            cases += 1;
        }
    }
    // A full solution must contribute at least three new dimensions.
    // Twelve W helpers have rank at most 28 even with exceptional
    // triangles. Four input helpers have rank at most 28 as well.
    if leg == 2 {
        for high in 0..=7 {
            for low in 0..=12 - high {
                let medium = 12 - high - low;
                assert!((3 + 3 * high).min(7) + 2 * medium + low + low / 2 <= 28);
            }
        }
    }
    let mut checks = 0;
    let mut ids = vec![None; 65536];
    for (i, &v) in values.iter().enumerate() {
        ids[v as usize] = Some(i);
    }
    profiles.sort_by_key(|p| std::cmp::Reverse(p.3.len()));
    triples(leg, &d, &profiles, &ids);
    let mut tested = 0usize;
    for (i, (x, a, fx, rx)) in profiles.iter().enumerate() {
        for (y, b, fy, ry) in &profiles[..i] {
            if x == y {
                continue;
            }
            if rx.len() + ry.len() < 2 {
                break;
            }
            let edge = ids[(x ^ y) as usize];
            if rx.len() + ry.len() + usize::from(edge.is_some()) < 3 {
                continue;
            }
            let mut forced = fx.clone();
            for &h in fy {
                if !forced.contains(&h) {
                    forced.push(h);
                }
            }
            if forced.len() > limit - 2 {
                continue;
            }
            tested += 1;
            let mut s = d.base.clone();
            for &h in &forced {
                d.add(&mut s, h);
            }
            let initial = s.rank;
            for &r in rx.iter().chain(ry) {
                s.insert(r);
            }
            if s.rank >= initial + 3 {
                d.check(leg, &s, &forced, limit - 2);
                checks += 1;
            }
            if let Some(h) = edge {
                if h >= 47 && !forced.contains(&h) {
                    forced.push(h);
                    d.add(&mut s, h);
                }
                if s.insert(a ^ b ^ d.reps[h]) {
                    d.check(leg, &s, &forced, limit - 2);
                    checks += 1;
                }
            }
        }
    }
    eprintln!(
        "profiles={} tested={tested} checks={checks}",
        profiles.len()
    );
    eprintln!(
        "leg={leg} reusable={} link subsets={cases}",
        values.len() - 47
    );
}

#[test]
fn repeated_pair_dictionary_plus_three_arbitrary_helpers() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../results/4x4x4_47_f2_153_174");
    let b = verify_bundle(&path, F2, Some((4, 4, 4))).unwrap();
    assert_eq!((b.rank, b.core_ops(), b.brent_ok), (47, 153, 4096));
    for (leg, l) in b.legs[..3].iter().enumerate() {
        let mut c = Circuit::from_slp_text(
            &std::fs::read_to_string(&l.slp_path).unwrap(),
            l.cols,
            l.rows,
            F2,
        )
        .unwrap();
        if leg == 2 {
            c = c.transpose();
        }
        let c = circuit_to_f2_circuit(&c).unwrap();
        let signals = eval_dag_f2(&c.gates, 16);
        let targets: Vec<_> = c.outputs.iter().map(|x| signals[x.unwrap()]).collect();
        certify(leg, &targets, &signals);
    }
}

// An empty prefix allows every XOR circuit on the original 16 coordinates.
// Composing the two SLPs witnesses the upper bound. P is transposed.
#[test]
fn standard_frame_costs_are_tight() {
    use recta_core::sat_lns::{PreReduceResult, Window, pre_reduce_window_f2};
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../results");
    for (name, costs) in [
        ("4x4x4_47_f2_158_166", [43, 48, 44]),
        ("4x4x4_47_f2_157_166", [44, 48, 43]),
    ] {
        let b = verify_bundle(&root.join(name), F2, Some((4, 4, 4))).unwrap();
        assert_eq!((b.brent_ok, b.one_shot()), (4096, 166));
        let units = eval_dag_f2(&[], 16);
        for (i, cost) in costs.into_iter().enumerate() {
            let mut rows = units.clone();
            let mut gates = 0;
            for k in [i + 3, i] {
                let l = &b.legs[k];
                let c = Circuit::from_slp_text(
                    &std::fs::read_to_string(&l.slp_path).unwrap(),
                    l.cols,
                    l.rows,
                    F2,
                )
                .unwrap();
                let c = circuit_to_f2_circuit(&if i == 2 { c.transpose() } else { c }).unwrap();
                gates += c.gates.len();
                for (u, v) in c.gates {
                    rows.push(rows[u] ^ rows[v]);
                }
                rows = c.outputs.iter().map(|x| rows[x.unwrap()]).collect();
            }
            assert_eq!(gates, cost);
            let win = Window {
                kept_mask: vec![],
                kept_old_ids: vec![],
                q_rem: cost - 1,
                t_rem: rows.iter().filter(|x| !x.is_power_of_two()).count(),
            };
            assert!(
                matches!(
                    pre_reduce_window_f2(&win, &[], &units, 16, &rows),
                    PreReduceResult::FastUnsat { .. }
                ),
                "{name} leg {i}"
            );
        }
    }
}

#[path = "../examples/support/gl.rs"]
mod gl;

#[test]
fn coupled_frames_and_four_helper_projection() {
    use recta_core::sat_lns::reject_four_by_rank;
    let fs = gl::frames();
    assert_eq!(fs.len(), 840);
    for &(a, b, _) in &fs {
        for (i, &x) in a.iter().enumerate() {
            for (j, &y) in b.iter().enumerate() {
                assert_eq!((x & y).count_ones() % 2, u32::from(i == j));
            }
        }
    }
    let u = gl::units(fs[0].0, fs[0].1);
    // A six-term sum needs exactly four helpers.
    assert!(!reject_four_by_rank(&u, &[63]));
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../results");
    for name in ["4x4x4_47_f2_157_166", "4x4x4_47_f2_158_166"] {
        let b = verify_bundle(&root.join(name), F2, Some((4, 4, 4))).unwrap();
        let (t, _) = gl::leg(&b, 1);
        assert!(reject_four_by_rank(&u, &t));
    }
}

// A 45+2 program contains at most 63 distinct signals including units.
// Keep at least 59 of the seed's 61 core signals. Dropping a unit does
// not free a slot because every unit is present before the first gate.
#[test]
fn c3_two_signal_exchanges_cannot_reach_a_two_xor_right_boundary() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../results/4x4x4_47_f2_154_174");
    let b = verify_bundle(&path, F2, Some((4, 4, 4))).unwrap();
    let (t, s) = gl::leg(&b, 1);
    let mut present = [false; 65536];
    assert_eq!(s.len(), 61);
    for &x in &s {
        assert!(!present[x as usize]);
        present[x as usize] = true;
    }
    let fs = gl::frames();
    let mut counts = [0; 5];
    for &(a, _, _) in &fs {
        for &(_, b, _) in &fs {
            let u = gl::units(a, b);
            let loss = u.iter().filter(|&&x| !present[x as usize]).count();
            if loss > 4 {
                continue;
            }
            counts[loss] += 1;
            assert!(loss >= 3);
            // Without a fresh value even the full seed cannot cover t.
            let close = |p: &mut Vec<u16>, allowed: &[u16]| loop {
                let old = p.len();
                for &x in allowed {
                    if !p.contains(&x) && p.iter().any(|a| p.contains(&(x ^ a))) {
                        p.push(x);
                    }
                }
                if p.len() == old {
                    break;
                }
            };
            let mut p = u.to_vec();
            close(&mut p, &s);
            assert!(t.iter().any(|x| !p.contains(x)));
            if loss == 4 {
                continue;
            }
            // Exactly two nonunit helpers must be absent to afford
            // one fresh value. Its operands precede it in the closure.
            let removable: Vec<_> = s
                .iter()
                .copied()
                .filter(|x| !u.contains(x) && !t.contains(x))
                .collect();
            for (i, &x) in removable.iter().enumerate() {
                for &y in &removable[..i] {
                    let keep: Vec<_> = s.iter().copied().filter(|&z| z != x && z != y).collect();
                    let mut pool = u.to_vec();
                    close(&mut pool, &keep);
                    let mut tried = [false; 65536];
                    for (j, &v) in pool.iter().enumerate() {
                        for &w in &pool[..j] {
                            let z = v ^ w;
                            if present[z as usize]
                                || std::mem::replace(&mut tried[z as usize], true)
                            {
                                continue;
                            }
                            let mut trial = pool.clone();
                            trial.push(z);
                            close(&mut trial, &keep);
                            assert!(keep.iter().any(|x| !trial.contains(x)));
                        }
                    }
                }
            }
        }
    }
    assert_eq!(counts, [0, 0, 0, 2, 9]);
}

#[path = "../examples/support/project.rs"]
mod project;

// Replay independently of the depth-four cache, starting only with the
// mandatory nonunit outputs. One entry per leg and ordered frame pair.
#[test]
fn distance_two_optimality() {
    use project::{Outcome, project};
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../results");
    let fs: Vec<_> = gl::frames().into_iter().take_while(|x| x.2 <= 2).collect();
    assert_eq!(fs[49], ([1, 3, 4, 12], [3, 2, 12, 8], 2));
    for name in ["4x4x4_47_f2_157_166", "4x4x4_47_f2_158_166"] {
        let b = verify_bundle(&root.join(name), F2, Some((4, 4, 4))).unwrap();
        assert_eq!((b.brent_ok, b.one_shot()), (4096, 166));
        let t: Vec<_> = (0..3).map(|l| gl::leg(&b, l).0).collect();
        for row in &t {
            assert!(
                row.iter()
                    .enumerate()
                    .all(|(i, x)| *x != 0 && !row[..i].contains(x))
            );
        }
        let mut open = vec![];
        let mut data = std::collections::BTreeMap::new();
        let mut counts = [0; 3];
        for (i, &(_, _, d)) in fs.iter().enumerate() {
            for (j, &(_, _, e)) in fs.iter().enumerate() {
                for (k, &(_, _, f)) in fs.iter().enumerate() {
                    if d + e + f > 2 {
                        break;
                    }
                    counts[d + e + f] += 1;
                    let ids = [(0, i, j), (1, j, k), (2, k, i)];
                    for id @ (l, x, y) in ids {
                        data.entry(id).or_insert_with(|| {
                            let u = gl::units(fs[x].0, fs[y].1);
                            let base = t[l].iter().filter(|x| !u.contains(x)).count();
                            (base, base)
                        });
                    }
                    open.push(ids);
                }
            }
        }
        assert_eq!(counts, [1, 36, 684]);
        for h in 0..=6 {
            let mut tried = std::collections::BTreeSet::new();
            open.retain(|ids| {
                for id @ (l, x, y) in [ids[1], ids[0], ids[2]] {
                    if ids.iter().map(|i| data[i].1).sum::<usize>() >= 135 {
                        return false;
                    }
                    let (base, cost) = data.get_mut(&id).unwrap();
                    if *cost == *base + h && tried.insert(id) {
                        let u = gl::units(fs[x].0, fs[y].1);
                        let budget = if h == 6 { 2500000 } else { 100000 };
                        if project(&u, &t[l], h, budget, true) == Outcome::Excluded {
                            *cost += 1;
                        }
                    }
                }
                ids.iter().map(|i| data[i].1).sum::<usize>() < 135
            });
        }
        assert!(open.is_empty());
    }
}

#[path = "../examples/support/escape.rs"]
mod escape;

#[test]
fn rank_48_flip_components() {
    use escape::*;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../results");
    let group = group();
    let mut seeds = vec![];
    for (name, nodes) in [
        ("4x4x4_47_f2_158_166", 16123),
        ("4x4x4_47_f2_157_166", 16123),
        ("4x4x4_47_f2_153_174", 14595),
    ] {
        let seed = read(&root.join(name));
        verify(&seed);
        assert_eq!(hop(&seed, &group, 20000), (nodes, 0, 1, true));
        seeds.push(seed);
    }
    assert!(equivalent(&seeds[0], &seeds[1], &group).is_some());
    assert!(equivalent(&seeds[0], &seeds[2], &group).is_none());
    let km = read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/km47.scheme.txt"));
    verify(&km);
    assert_eq!(triangles(&km), [23, 22, 5]);
}

#[test]
fn catalog_classes_and_sandwich() {
    use escape::*;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../results");
    let group = group();
    let seeds = [
        "4x4x4_47_f2_157_166",
        "4x4x4_47_f2_158_166",
        "round6/C4",
        "4x4x4_47_f2_163_168",
        "round6/KM47",
        "round6/AT47",
    ]
    .map(|p| read(&root.join(p)));
    for (i, s) in seeds.iter().enumerate() {
        verify(s);
        for (j, t) in seeds[..i].iter().enumerate() {
            let expected = ((j, i) == (0, 1)).then_some((false, 0, [0xce3b, 0x8b7d, 0x97ab]));
            assert_eq!(equivalent(t, s, &group), expected);
        }
    }
    let km = read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/km47.scheme.txt"));
    assert!(equivalent(&seeds[4], &km, &group).is_some());
}

#[test]
fn catalog_square_costs() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../results/round6");
    for (name, core, total) in [
        ("AT47", 159, 168),
        ("KM47", 161, 169),
        ("C4", 163, 171),
        ("AT47-core", 157, 182),
        ("KM47-core", 158, 172),
        ("C4-core", 161, 181),
        ("KM47-167", 159, 167),
        ("KM47-156", 156, 173),
        ("AT47-155", 155, 172),
        ("C4-158", 158, 174),
        ("C4-171", 160, 171),
    ] {
        let b = verify_bundle(&root.join(name), F2, Some((4, 4, 4))).unwrap();
        assert_eq!(
            (b.rank, b.d, b.brent_ok, b.core_ops(), b.one_shot()),
            (47, [16; 3], 4096, core, total)
        );
        assert_eq!(b.core_stats.unary_neg + b.cob_stats.unary_neg, 0);
    }
}

#[path = "../examples/support/walk.rs"]
mod walk;

#[test]
fn shell_five_by_layer_convolution() {
    let mut layers = [0usize; 6];
    for (_, _, d) in gl::frames() {
        if d <= 5 {
            layers[d] += 1;
        }
    }
    let mut pairs = 0;
    let mut triples = 0;
    for i in 0..=5 {
        for j in 0..=5 - i {
            let k = 5 - i - j;
            triples += layers[i] * layers[j] * layers[k];
            if layers[k] > 0 {
                pairs += layers[i] * layers[j];
            }
        }
    }
    assert_eq!((triples, 3 * pairs), (590424, 249399));
}

#[test]
fn transported_frame_reconstructs_all_targets() {
    use recta_core::basis_exchange::exchange_binary_frame;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../results/round6/AT47");
    let b = verify_bundle(&root, F2, Some((4, 4, 4))).unwrap();
    let fs = gl::frames();
    for i in 0..3 {
        let (t, mut signals, boundary) = gl::stages(&b, i);
        signals.extend(boundary);
        let u = gl::units(fs[1].0, fs[0].1);
        let gates =
            exchange_binary_frame(&u, signals[..16].try_into().unwrap(), &t, &signals).unwrap();
        let mut wires = u.to_vec();
        for (x, y) in gates {
            wires.push(wires[x] ^ wires[y]);
        }
        assert!(t.iter().all(|v| wires.contains(v)));
    }
}

#[test]
fn seeded_greedy_ties_are_reproducible() {
    use recta_core::synth_f2::greedy_xor_f2;
    let targets = [3, 5, 6, 9, 10, 12, 15];
    let replay = || greedy_xor_f2(4, &targets, 8, 606).to_slp_string();
    let first = replay();
    for _ in 0..10 {
        assert_eq!(first, replay());
    }
}

#[test]
fn structural_witnesses() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../results");
    let mut bundles = 0;
    for dir in [root.clone(), root.join("round6")] {
        for item in std::fs::read_dir(&dir).unwrap() {
            let path = item.unwrap().path();
            if !path.join("ALT_P.slp").exists()
                || (dir == root
                    && !path
                        .file_name()
                        .unwrap()
                        .to_str()
                        .unwrap()
                        .starts_with("4x4x4_47_f2_"))
            {
                continue;
            }
            let b = verify_bundle(&path, F2, Some((4, 4, 4))).unwrap();
            assert_eq!(b.brent_ok, 4096);
            bundles += 1;
            for i in 0..3 {
                let targets = gl::leg(&b, i).0;
                let units: Vec<u16> = (0..16).map(|j| 1 << j).collect();
                let base = targets.iter().filter(|x| !units.contains(x)).count();
                let actual = b.core_split[i] + b.cob_split[i] - if i == 2 { 31 } else { 0 };
                project::check_branches(&units, &targets, (actual - base).max(7), 100);
                for h in 0..=16 {
                    if project::refine(&units, &targets, h, 100) == project::Outcome::Excluded {
                        assert!(base + h < actual, "{path:?} leg {i} h={h}");
                    }
                    if project::structural(&units, &targets, h, 100) == project::Outcome::Excluded {
                        assert!(base + h < actual, "{path:?} leg {i} h={h}");
                    }
                }
            }
        }
    }
    assert!(bundles >= 21);
    eprintln!("witnesses={bundles}");
}
