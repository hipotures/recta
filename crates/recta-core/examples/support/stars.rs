//! Terminal rank bound for six remaining helpers.
use super::{Search, Span};
impl Search {
    // All six helpers must have gain one to attain 15 without high
    // values. Nine independent mixed rows then require K3,3. A triple
    // permits at most three crossing edges and two edges on the other
    // three vertices. The pair budget then gives at most eight rows.
    fn possible_biclique(&self, s: Span, ones: &[u16]) -> bool {
        if ones.len() < 6 {
            return false;
        }
        let mut edges = Vec::new();
        let mut degrees = vec![0usize; ones.len()];
        for (i, &x) in ones.iter().enumerate() {
            let px = &self.profiles[x as usize];
            let sx = px.extend(s);
            for (j, &y) in ones[..i].iter().enumerate() {
                let z = x ^ y;
                if !self.profiles[z as usize].blocked {
                    continue;
                }
                let Some(k) = self.d.iter().position(|&w| w == z) else {
                    continue;
                };
                let py = &self.profiles[y as usize];
                let mut ss = py.extend(sx);
                let old = ss.rank;
                if old != s.rank + 2 {
                    continue;
                }
                ss.add(px.anchor.unwrap() ^ py.anchor.unwrap() ^ self.labels[k]);
                if ss.rank > old {
                    degrees[i] += 1;
                    degrees[j] += 1;
                    edges.push((i, j));
                }
            }
        }
        loop {
            let count = edges.len();
            if count < 9 {
                return false;
            }
            edges.retain(|&(i, j)| {
                if degrees[i] >= 3 && degrees[j] >= 3 {
                    return true;
                }
                degrees[i] -= 1;
                degrees[j] -= 1;
                false
            });
            if count == edges.len() {
                return true;
            }
        }
    }

    // Adjoin every selected high value (gain >=2) conceptually. Give
    // the other values all possible new pair representations, charging
    // each at most once per selected high. Remove only differences
    // dependent on the direct spans of the very endpoints involved.
    pub(super) fn stars(&self, s: Span, need: usize) -> bool {
        if need < 15 {
            return false;
        }
        let mut high = vec![];
        let mut ones = vec![];
        for &x in &self.rich {
            let p = &self.profiles[x as usize];
            if p.blocked {
                continue;
            }
            let sx = p.extend(s);
            match sx.rank - s.rank {
                0 => (),
                1 => ones.push(x),
                g => high.push((g, x, p.anchor.unwrap())),
            }
        }
        if need == 15 && self.possible_biclique(s, &ones) {
            return false;
        }
        high.sort_unstable_by(|a, b| b.cmp(a));
        let mut mixed = s;
        let mut extra = Vec::new();
        let mut loose = Vec::new();
        for (i, &(_, x, a)) in high.iter().enumerate() {
            let sx = self.profiles[x as usize].extend(s);
            let mut add = |z: u16, row: u64, b: Span| {
                let p = &self.profiles[z as usize];
                if p.blocked {
                    if let Some(k) = self.d.iter().position(|&w| w == z) {
                        let mut q = b;
                        q.add(row ^ self.labels[k]);
                        if q.rank > b.rank {
                            mixed.add(row ^ self.labels[k]);
                        }
                    }
                    return;
                }
                let Some(anchor) = p.anchor else {
                    loose.push((z, row));
                    return;
                };
                let mut l = p.extend(b);
                let old = l.rank;
                l.add(row ^ anchor);
                if l.rank == old {
                    return;
                }
                if p.extend(s).rank > s.rank + 1 {
                    mixed.add(row ^ anchor);
                } else {
                    extra.push((z, row ^ anchor));
                }
            };
            for (&y, &label) in self.d.iter().zip(&self.labels) {
                add(x ^ y, a ^ label, sx);
            }
            for &(_, y, b) in &high[..i] {
                add(x ^ y, a ^ b, self.profiles[y as usize].extend(sx));
            }
        }
        extra.sort_unstable();
        loose.sort_unstable();
        let mut gains = vec![(1, 1); ones.len().min(6)];
        for rows in extra.chunk_by(|a, b| a.0 == b.0) {
            let mut l = self.profiles[rows[0].0 as usize].extend(s);
            let direct = l.rank - s.rank;
            for &(_, d) in rows {
                l.add(d);
            }
            if l.rank > s.rank + 1 {
                gains.push((l.rank - s.rank, direct));
            }
        }
        for rows in loose.chunk_by(|a, b| a.0 == b.0) {
            if rows.len() < 3 {
                continue;
            }
            let mut l = s;
            for &(_, v) in &rows[1..] {
                l.add(v ^ rows[0].1);
            }
            if l.rank > s.rank + 1 {
                gains.push((l.rank - s.rank, 0));
            }
        }
        // Values with no initial anchor can gain one from two new
        // representations. Include six such slots even if none exist.
        gains.extend([(1, 0); 6]);
        let mut total = 0;
        for r in 1..=high.len().min(6) {
            total += high[r - 1].0;
            let n = 6 - r;
            let base = total + (r * r / 4).min(mixed.rank - s.rank);
            let mut top = [0; 6];
            for &(g, d) in &gains {
                let mut v = g.min(d + r);
                for q in &mut top[..n] {
                    if v > *q {
                        std::mem::swap(q, &mut v)
                    }
                }
            }
            if (base + top[..n].iter().sum::<usize>() + n * n / 4).min(total + n + 9) >= need {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Span, build};
    #[test]
    fn terminal_rank_on_realizable_six_helper_dags() {
        // Use the entire quotient as the required gain. The six hidden
        // gates include dependent values and chains of up to six XORs.
        let pool = std::array::from_fn::<_, 16, _>(|i| 1u16 << i);
        let mut seed = 10007u64;
        let mut pick = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize % n
        };
        let mut nontrivial = 0;
        for i in 0..400 {
            let mut have = pool.to_vec();
            let mut targets = Vec::new();
            let mut last = 0;
            for step in 0..6 {
                for j in 0..=4 {
                    let x = loop {
                        let a = if j != 0 || (step != 0 && i % 2 == 0) {
                            last
                        } else {
                            have[pick(have.len())]
                        };
                        let x = a ^ have[pick(have.len())];
                        if x != 0 && !have.contains(&x) {
                            break x;
                        }
                    };
                    have.push(x);
                    if j == 0 {
                        last = x;
                    } else {
                        targets.push(x);
                    }
                }
            }
            let q = build(&pool, &targets, 1, false, true, true).unwrap();
            nontrivial += usize::from(q.k >= 15);
            assert!(!q.stars(Span::default(), q.k));
        }
        assert!(nontrivial > 100);
    }

    #[test]
    fn no_repeated_pair_rules_out_fifteen() {
        let pool = std::array::from_fn::<_, 16, _>(|i| 1u16 << i);
        let mut t = Vec::new();
        let mut d = pool.to_vec();
        let mut sums = std::collections::BTreeSet::new();
        for (i, &x) in pool.iter().enumerate() {
            for y in &pool[..i] {
                sums.insert(x ^ y);
            }
        }
        for x in 1u16..=u16::MAX {
            if d.contains(&x) || sums.contains(&x) || d.iter().any(|y| sums.contains(&(x ^ y))) {
                continue;
            }
            sums.extend(d.iter().map(|y| x ^ y));
            d.push(x);
            t.push(x);
            if t.len() == 15 {
                break;
            }
        }
        let q = build(&pool, &t, 1, false, true, true).unwrap();
        assert_eq!(q.k, 15);
        assert!(q.stars(Span::default(), q.k));
    }
}
