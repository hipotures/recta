//! A restricted lower bound on square-basis cores for the committed C5 tensor.
//! See results/ROUND2.md for the projection and rank argument.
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
                    assert_eq!((low + low0) / 2, 1);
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
    for links in outside.iter().filter(|a| a.len() >= 2) {
        // Distinct pairs for one outside value have disjoint endpoints.
        // Zero or one incident equation gives no projected constraint.
        assert!(links.len() < usize::BITS as usize);
        for mask in 1usize..(1 << links.len()) {
            if mask.count_ones() < 2 {
                continue;
            }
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
            d.check(leg, &s, &forced, limit - 1);
            cases += 1;
        }
    }
    eprintln!(
        "leg={leg} reusable={} link subsets={cases}",
        values.len() - 47
    );
}

#[test]
fn repeated_pair_dictionary_plus_one_arbitrary_helper() {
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
