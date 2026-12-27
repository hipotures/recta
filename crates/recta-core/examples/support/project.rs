//! Rank projection with a bounded exhaustive extension to helper sets.
//! An exhausted node budget is never evidence of infeasibility.

#[derive(Debug, PartialEq, Eq)]
pub enum Outcome {
    Excluded,
    Survives(Vec<u16>),
    Limit,
}

#[derive(Clone, Copy)]
struct Span {
    rows: [u64; 64],
    rank: usize,
}
impl Default for Span {
    fn default() -> Self {
        Self {
            rows: [0; 64],
            rank: 0,
        }
    }
}
impl Span {
    fn add(&mut self, mut x: u64) {
        while x != 0 {
            let p = &mut self.rows[x.trailing_zeros() as usize];
            if *p == 0 {
                *p = x;
                self.rank += 1;
                return;
            }
            x ^= *p;
        }
    }
}

#[derive(Default)]
struct Profile {
    anchor: Option<u64>,
    differences: Vec<u64>,
    blocked: bool,
}
impl Profile {
    fn extend(&self, mut s: Span) -> Span {
        for &v in &self.differences {
            s.add(v);
        }
        s
    }
}
#[path = "cycles.rs"]
mod cycles;
#[path = "stars.rs"]
mod stars;
struct Search {
    d: Vec<u16>,
    pool: usize,
    original: usize,
    k: usize,
    labels: Vec<u64>,
    profiles: Profiles,
    anchored: Vec<u16>,
    rich: Vec<u16>,
    budget: usize,
    exact: bool,
    structural: bool,
    refine: bool,
    report: Option<Branch>,
}

#[derive(Default, Debug)]
pub struct Branch {
    terminal: bool,
    parent: Option<usize>,
    pub index: usize,
    pub roots: Vec<u16>,
    pub nodes: usize,
    pub cuts: usize,
    pub depth_limits: usize,
}

// Only pair sums need a profile. Slot zero is the default for unseen
// values. Zero itself cannot occur as a pair sum of distinct signals.
struct Profiles {
    slots: Vec<u16>,
    entries: Vec<Profile>,
}
impl std::ops::Index<usize> for Profiles {
    type Output = Profile;
    fn index(&self, x: usize) -> &Profile {
        &self.entries[self.slots[x] as usize]
    }
}
impl std::ops::IndexMut<usize> for Profiles {
    fn index_mut(&mut self, x: usize) -> &mut Profile {
        if self.slots[x] == 0 {
            self.slots[x] = self.entries.len().try_into().unwrap();
            self.entries.push(Profile::default());
        }
        &mut self.entries[self.slots[x] as usize]
    }
}

// After eliminating one anchor per anchored helper, the only other rows
// use two helpers and a value of D, or three helpers. Three edges on a
// triangle sum to an old relation in D. A triple uses three pairs which
// cannot occur in any other triple or edge. Count the largest possible
// independent family under these restrictions. Unanchored helpers can
// only consume rows. The test enumerates every graph and triple packing.
fn capacity(h: usize) -> usize {
    [0, 0, 1, 2, 4, 7, 11][h]
}
// In structural mode select independent mixed rows modulo ALL rows
// with at most one helper. Edges xy with x+y in D form a triangle-free
// graph. A triple xyz forbids a common edge-neighbor w of x and y:
// the two edges and triple sum to a one-helper row z=(w+x)+(w+y).
// Thus for an edge uv its two disjoint neighborhoods exclude both
// other endpoints of each triple through u (and likewise v). Those
// pairs are disjoint at u, so the two incidence degrees (edges plus
// triples) sum to at most h. Without edges the degrees are <=(h-1)/2.
// Delete a vertex of degree <=floor(h/2) and induct to get floor(h²/4).
// Unanchored helpers still need their own pivots and cannot add rank.
impl Search {
    fn pair(&mut self, x: u16, v: u64) {
        let a = &mut self.profiles[x as usize];
        if a.blocked {
            return;
        }
        if let Some(old) = a.anchor {
            if old != v {
                if a.differences.is_empty() {
                    self.rich.push(x);
                }
                a.differences.push(old ^ v);
            }
        } else {
            self.anchored.push(x);
            a.anchor = Some(v);
        }
    }
    // Any realization has an earliest remaining helper. Its operands
    // are in the closure of the input pool within D. Use this rule only
    // when no positive individual gain is required of the next pivot.
    fn reachable_pairs(&self) -> Vec<u16> {
        let mut d = self.d.clone();
        let mut i = self.pool;
        let mut pairs = Vec::new();
        for j in 0..i {
            for k in 0..j {
                pairs.push(d[j] ^ d[k]);
            }
        }
        let mut cursor = 0;
        while cursor < pairs.len() {
            let x = pairs[cursor];
            cursor += 1;
            if let Some(j) = d[i..].iter().position(|&y| y == x) {
                d.swap(i, i + j);
                pairs.extend(d[..i].iter().map(|&y| y ^ x));
                i += 1;
            }
        }
        pairs.sort_unstable();
        pairs.dedup();
        pairs
    }
    fn closes(&self) -> bool {
        let mut d = self.d.clone();
        let mut i = self.pool;
        while i < d.len() {
            let Some(j) =
                (i..d.len()).find(|&j| d[..i].iter().any(|&a| d[..i].contains(&(a ^ d[j]))))
            else {
                return false;
            };
            d.swap(i, j);
            i += 1;
        }
        true
    }
    // D includes every target, even one not yet reachable. Eliminate a
    // chosen helper by its first pair in D. Every other representation
    // contributes a difference of labels. Extend D, retaining the original
    // labels modulo the growing span. There is no topological constraint
    // on this elimination order. If a realization exists, some remaining
    // helper has a pair in D (the earliest remaining gate).
    //
    // With h slots, the remaining rank is at most h times the largest
    // individual gain plus capacity(h). Thus the first candidate in a
    // feasible set, in descending gain order, passes the cutoff. Block
    // earlier siblings for the entire subtree to enumerate each set once.
    fn visit(&mut self, s: Span, h: usize) -> Outcome {
        let out = self.expand(s, h);
        if out == Outcome::Excluded
            && let Some(r) = &mut self.report
        {
            r.cuts += 1;
        }
        out
    }

    fn expand(&mut self, s: Span, h: usize) -> Outcome {
        let need = self.k - s.rank;
        if need == 0 && (!self.exact || self.closes()) {
            return Outcome::Survives(self.d[self.original..].to_vec());
        }
        if h == 0 {
            return Outcome::Excluded;
        }
        if self.budget == 0 {
            return Outcome::Limit;
        }
        self.budget -= 1;
        if self.refine && self.budget % 65536 == 0 && std::path::Path::new(".a2/stop").exists() {
            return Outcome::Limit;
        }
        // An independent family of two-helper edges is triangle-free.
        // For h <= 6, even including three-helper rows, the bound is
        // capacity(h). See the exhaustive combinatorial test below.
        let cap = if self.refine {
            if h >= 6 && self.d.len() == self.original {
                let m = self
                    .rich
                    .iter()
                    .map(|&x| self.profiles[x as usize].extend(s).rank - s.rank)
                    .max()
                    .unwrap_or(0);
                cycles::capacity(h, m)
            } else {
                h * h / 4
            }
        } else if self.structural {
            h * h / 4
        } else {
            capacity(h)
        };
        let depth = self.d.len() - self.original;
        // The partition is by the earliest reachable outside value, even
        // when a large-gain pivot might be available later in the circuit.
        let parent = self.report.as_ref().and_then(|r| r.parent);
        let split = self.report.is_some() && depth <= usize::from(parent.is_some());
        let at_parent = depth == 0 && parent.is_some();
        let min = if split {
            0
        } else {
            need.saturating_sub(cap).div_ceil(h)
        };
        if self.structural && self.report.is_some() && depth >= 6 && min == 0 {
            self.report.as_mut().unwrap().depth_limits += 1;
            return Outcome::Limit;
        }
        if self.report.is_none()
            && self.structural
            && min == 0
            && (!self.refine || self.d.len() > self.original)
        {
            return Outcome::Limit;
        }
        let mut candidates = vec![];
        let reachable;
        let list = if min == 0 && self.refine {
            reachable = self.reachable_pairs();
            &reachable
        } else if min == 0 {
            &self.anchored
        } else {
            &self.rich
        };
        for &x in list {
            let a = &self.profiles[x as usize];
            if a.blocked || a.differences.len() < min {
                continue;
            }
            let gain = a.extend(s).rank - s.rank;
            if gain >= min {
                candidates.push((gain, x));
            }
        }
        candidates.sort_unstable();
        if split && !at_parent {
            let r = self.report.as_mut().unwrap();
            r.roots = candidates.iter().rev().map(|&(_, x)| x).collect();
            if r.index >= r.roots.len() {
                return Outcome::Limit;
            }
        }
        if self.structural && min > 0 {
            // Every omitted profile gains at most min-1. Bound the union
            // by the h largest marginal ranks and by the joint span of
            // all profiles above a threshold plus h times the threshold.
            let mut span = s;
            let mut upper = h * (min - 1);
            for (i, &(gain, x)) in candidates.iter().rev().enumerate() {
                if span.rank - s.rank + h * gain + cap < need {
                    return Outcome::Excluded;
                }
                if i < h {
                    upper += gain - (min - 1);
                }
                span = self.profiles[x as usize].extend(span);
                if i + 1 >= h && span.rank == self.k {
                    break;
                }
            }
            if upper.min(span.rank - s.rank + h * (min - 1)) + cap < need {
                return Outcome::Excluded;
            }
            if self.d.len() - self.original >= 6 {
                if h == 6 && self.report.as_ref().is_some_and(|r| r.terminal) && self.stars(s, need)
                {
                    return Outcome::Excluded;
                }
                if self.refine && self.partition(s, h, need) {
                    return Outcome::Excluded;
                }
                if self.report.is_some() {
                    if self.pivot_bound(s, h, need, &candidates) {
                        return Outcome::Excluded;
                    }
                    self.report.as_mut().unwrap().depth_limits += 1;
                }
                return Outcome::Limit;
            }
        }
        let mut result = Outcome::Excluded;
        for (i, &(_, x)) in candidates.iter().rev().enumerate() {
            let a = &mut self.profiles[x as usize];
            if split
                && i != if at_parent {
                    parent.unwrap()
                } else {
                    self.report.as_ref().unwrap().index
                }
            {
                a.blocked = true;
                continue;
            }
            let next = a.extend(s);
            let label = a.anchor.unwrap();
            a.blocked = true;
            if h == 1 {
                if self.exact && need == 0 {
                    if self.budget == 0 {
                        result = Outcome::Limit;
                        break;
                    }
                    self.budget -= 1;
                }
                self.d.push(x);
                if !self.exact || self.closes() {
                    result = Outcome::Survives(self.d[self.original..].to_vec());
                }
                self.d.pop();
            } else {
                let lengths = (self.rich.len(), self.anchored.len());
                for i in 0..self.d.len() {
                    self.pair(x ^ self.d[i], label ^ self.labels[i]);
                }
                self.d.push(x);
                self.labels.push(label);
                result = self.visit(next, h - 1);
                self.d.pop();
                self.labels.pop();
                for (&y, &v) in self.d.iter().zip(&self.labels) {
                    let a = &mut self.profiles[(x ^ y) as usize];
                    if !a.blocked && a.anchor != Some(label ^ v) {
                        a.differences.pop().unwrap();
                    }
                }
                self.rich.truncate(lengths.0);
                for y in self.anchored.drain(lengths.1..) {
                    self.profiles[y as usize].anchor = None;
                }
            }
            if split || result != Outcome::Excluded {
                break;
            }
        }
        for (_, x) in candidates {
            self.profiles[x as usize].blocked = false;
        }
        result
    }

    // At the peel cutoff a feasible completion has a maximum-gain
    // anchored pivot x. No other value initially gains more than x.
    // Adding x creates at most one new representation per value, and
    // only at x+D. Count neighbors that can reach gain g(x)+1, without
    // adjoining a seventh helper or enumerating any remaining tuples.
    fn pivot_bound(&self, s: Span, h: usize, need: usize, candidates: &[(usize, u16)]) -> bool {
        let rest = h - 1;
        for &(g, x) in candidates.iter().rev() {
            let base = h * g + rest * rest / 4;
            if base >= need {
                return false;
            }
            if base + rest < need {
                break;
            }
            let px = &self.profiles[x as usize];
            let sx = px.extend(s);
            let mut can = 0;
            for (&y, &label) in self.d.iter().zip(&self.labels) {
                let p = &self.profiles[(x ^ y) as usize];
                if p.blocked || p.differences.len() < g || p.extend(s).rank != s.rank + g {
                    continue;
                }
                let mut after = p.extend(sx);
                after.add(p.anchor.unwrap() ^ px.anchor.unwrap() ^ label);
                if after.rank > sx.rank + g {
                    can += 1;
                    if base + can >= need {
                        return false;
                    }
                }
            }
        }
        true
    }
}

/// Try to rule out all XOR programs using at most h distinct non-target
/// intermediate values. In exact mode also check monotone closure and
/// return helper values on success. A rank survivor alone is inconclusive.
/// Repeated inputs, targets and input targets are free. The quotient is
/// limited to 32 dimensions and the formal target set to 63 values.
pub fn project(pool: &[u16], targets: &[u16], h: usize, budget: usize, exact: bool) -> Outcome {
    assert!(h <= 6);
    solve(pool, targets, h, budget, exact, false, false)
}

/// Fixed-depth rank relaxation. A limit, including the depth cutoff,
/// is inconclusive. The budget counts expanded nodes.
pub fn structural(pool: &[u16], targets: &[u16], h: usize, budget: usize) -> Outcome {
    assert!(h <= 63);
    solve(pool, targets, h, budget, false, true, false)
}

/// Topological search through six helpers and a bounded rank relaxation above.
pub fn refine(pool: &[u16], targets: &[u16], h: usize, budget: usize) -> Outcome {
    assert!(h <= 63);
    solve(pool, targets, h, budget, h <= 6, h > 6, true)
}

fn solve(
    pool: &[u16],
    targets: &[u16],
    h: usize,
    budget: usize,
    exact: bool,
    structural: bool,
    refine: bool,
) -> Outcome {
    build(pool, targets, budget, exact, structural, refine).map_or(Outcome::Limit, |mut search| {
        search.visit(Span::default(), h)
    })
}

/// One necessary-condition test per canonical first reachable helper.
/// A global exclusion requires all branches, including the final one.
pub fn branch(
    pool: &[u16],
    targets: &[u16],
    h: usize,
    budget: usize,
    parent: Option<usize>,
    index: usize,
    terminal: bool,
) -> (Branch, Outcome) {
    assert!((7..=63).contains(&h) && budget > 0);
    let mut search = build(pool, targets, budget, false, true, true).expect("unsupported map");
    search.report = Some(Branch {
        terminal,
        parent,
        index,
        ..Branch::default()
    });
    let result = search.visit(Span::default(), h);
    let mut report = search.report.unwrap();
    report.nodes = budget - search.budget;
    (report, result)
}

fn build(
    pool: &[u16],
    targets: &[u16],
    budget: usize,
    exact: bool,
    structural: bool,
    refine: bool,
) -> Option<Search> {
    let mut d = pool.to_vec();
    d.sort_unstable();
    d.dedup();
    let pool = d.len();
    for &x in targets {
        if !d.contains(&x) {
            d.push(x);
        }
    }
    if d.contains(&0) || d.len() - pool > 63 {
        return None;
    }
    let size = 1usize << (16 - d.iter().copied().max().unwrap_or(0).leading_zeros());
    let mut pos = vec![u16::MAX; size];
    let mut labels = vec![0; pool];
    labels.extend((0..d.len() - pool).map(|i| 1u64 << i));
    for (i, &x) in d.iter().enumerate() {
        pos[x as usize] = i as u16;
    }
    let mut base = [0u64; 63];
    for (i, &x) in d.iter().enumerate() {
        for (j, &y) in d[..i].iter().enumerate() {
            let z = pos[(x ^ y) as usize] as usize;
            if z >= j {
                continue;
            }
            let mut r = labels[i] ^ labels[j] ^ labels[z];
            while r != 0 {
                let p = &mut base[r.trailing_zeros() as usize];
                if *p == 0 {
                    *p = r;
                    break;
                }
                r ^= *p;
            }
        }
    }
    let mut k = 0;
    for i in (0..d.len() - pool).rev() {
        labels[pool + i] = if base[i] == 0 {
            k += 1;
            1 << (k - 1)
        } else {
            let mut v = base[i] ^ (1 << i);
            let mut a = 0;
            while v != 0 {
                a ^= labels[pool + v.trailing_zeros() as usize];
                v &= v - 1;
            }
            a
        };
    }
    if k > 32 && !structural && !refine {
        return None;
    }
    let mut search = Search {
        original: d.len(),
        pool,
        k,
        d,
        labels,
        profiles: Profiles {
            slots: vec![0; size],
            entries: vec![Profile::default()],
        },
        anchored: vec![],
        rich: vec![],
        budget,
        exact,
        structural,
        refine,
        report: None,
    };
    for &x in &search.d {
        search.profiles[x as usize].blocked = true;
    }
    for i in 0..search.d.len() {
        for j in 0..i {
            search.pair(
                search.d[i] ^ search.d[j],
                search.labels[i] ^ search.labels[j],
            );
        }
    }
    Some(search)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn edge_capacity() {
        for n in 1usize..=6 {
            let pairs: Vec<_> = (0..n)
                .flat_map(|i| (0..i).map(move |j| (1usize << i) | (1 << j)))
                .collect();
            let triples: Vec<_> = (0usize..1 << n).filter(|x| x.count_ones() == 3).collect();
            let mut max = 0;
            for set in 0usize..1 << pairs.len() {
                let mut free = vec![];
                let mut valid = true;
                for &t in &triples {
                    let degree = pairs
                        .iter()
                        .enumerate()
                        .filter(|&(i, p)| set >> i & 1 == 1 && p & t == *p)
                        .count();
                    if degree == 3 {
                        valid = false;
                        break;
                    }
                    if degree == 0 {
                        free.push(t);
                    }
                }
                if valid {
                    // Two all-helper triangles cannot share a pair.
                    fn count(rest: &[usize]) -> usize {
                        let Some((&x, tail)) = rest.split_first() else {
                            return 0;
                        };
                        count(tail).max(
                            1 + count(
                                &tail
                                    .iter()
                                    .copied()
                                    .filter(|y| (x & y).count_ones() < 2)
                                    .collect::<Vec<_>>(),
                            ),
                        )
                    }
                    max = max.max(set.count_ones() as usize + count(&free));
                }
            }
            assert_eq!(max, capacity(n));
        }
    }

    #[test]
    fn planted_dependent() {
        let mut seed = 1234567u32;
        let mut pick = |n: usize| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as usize % n
        };
        for r in 0..300 {
            let n = 7 + pick(10);
            let mut p: Vec<u16> = (0..n).map(|i| 1 << i).collect();
            p.extend([3, 5, 12, 12]);
            let mut v = p.clone();
            let mut t = vec![];
            let h = 4 + r % 3;
            let mut used = 0;
            for _ in 0..28 {
                let x = v[pick(v.len())] ^ v[pick(v.len())];
                if x == 0 || v.contains(&x) {
                    continue;
                }
                if used < h && (used == 0 || pick(3) == 0) {
                    used += 1;
                } else {
                    t.push(x);
                }
                v.push(x);
            }
            assert!(
                matches!(project(&p, &t, h, 5000, false), Outcome::Survives(_)),
                "{p:?} {t:?}"
            );
        }
    }

    #[test]
    fn subset_dp() {
        for p in [
            vec![1u16, 2, 4, 8],
            vec![1, 2, 4, 8, 3, 5],
            vec![1, 2, 4, 7],
        ] {
            let start = p.iter().fold(0usize, |s, x| s | 1 << x);
            let mut cost = vec![100usize; 65536];
            cost[start] = 0;
            for mask in start..65536 {
                if cost[mask] == 100 {
                    continue;
                }
                for i in 1..16 {
                    for j in 1..i {
                        if mask >> i & mask >> j & 1 != 0 {
                            let m = mask | 1 << (i ^ j);
                            cost[m] = cost[m].min(cost[mask] + 1);
                        }
                    }
                }
            }
            for mask in (0..65536).rev() {
                for i in 1..16 {
                    cost[mask] = cost[mask].min(cost[mask | 1 << i]);
                }
            }
            for mask in (2..65536).step_by(34) {
                let t: Vec<_> = (1..16).filter(|x| mask >> x & 1 == 1).collect();
                for h in 0..=6 {
                    let sat = cost[mask] <= h + (mask & !start).count_ones() as usize;
                    let result = project(&p, &t, h, 10000, true);
                    let r = refine(&p, &t, h, 10000);
                    assert_ne!(r, Outcome::Limit);
                    assert_eq!(matches!(r, Outcome::Survives(_)), sat);
                    assert_ne!(result, Outcome::Limit);
                    assert_eq!(
                        matches!(result, Outcome::Survives(_)),
                        sat,
                        "{p:?} {t:?} {h}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod structural_tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    #[test]
    fn pivot_capacity() {
        // A tight six-vertex bipartite graph needs three improving neighbors.
        // Plant six helpers, up to six direct gains and nine mixed gains.
        let pool = std::array::from_fn::<_, 12, _>(|i| 1u16 << i);
        let set = std::array::from_fn::<_, 6, _>(|i| pool[i] ^ pool[i + 6]);
        for mask in 1usize..64 {
            let mut t = Vec::new();
            for i in 0..6 {
                if mask >> i & 1 != 0 {
                    t.push(set[i] ^ pool[3 * (i / 3) + (i + 1) % 3]);
                }
                if i < 3 {
                    for &y in &set[3..] {
                        t.push(set[i] ^ y);
                    }
                }
            }
            let mut search = build(&pool, &t, 1000, false, true, true).unwrap();
            let s = Span::default();
            let mut candidates = Vec::new();
            for &x in &search.rich {
                let g = search.profiles[x as usize].extend(s).rank;
                if g > 0 {
                    candidates.push((g, x));
                }
            }
            candidates.sort_unstable();
            let mut span = s;
            for &x in &set {
                let p = &search.profiles[x as usize];
                let a = p.anchor.unwrap();
                span = p.extend(span);
                search.profiles[x as usize].blocked = true;
                for j in 0..search.d.len() {
                    search.pair(x ^ search.d[j], a ^ search.labels[j]);
                }
                search.d.push(x);
                search.labels.push(a);
            }
            let base = build(&pool, &t, 1000, false, true, true).unwrap();
            assert_eq!(span.rank, t.len());
            assert!(!base.pivot_bound(s, 6, span.rank, &candidates));
            assert!(!base.stars(s, span.rank));
        }
    }

    // Enumerate reachable sets in increasing gate count. Every subset
    // of each reachable set has an exact optimum when first encountered.
    #[test]
    fn small_dp() {
        for (n, limit) in [(4, 11), (5, 4), (6, 4)] {
            let p: Vec<u16> = (0..n).map(|i| 1 << i).collect();
            let start = p.iter().fold(0u64, |m, x| m | 1 << x);
            let mut layer = BTreeSet::from([start]);
            let mut opt = BTreeMap::new();
            for cost in 0..=limit {
                let mut next = BTreeSet::new();
                for m in layer {
                    let mut subset = m ^ start;
                    while subset != 0 {
                        opt.entry(subset).or_insert(cost);
                        subset = (subset - 1) & (m ^ start);
                    }
                    if cost == limit {
                        continue;
                    }
                    let mut a = m;
                    while a != 0 {
                        let x = a.trailing_zeros();
                        a &= a - 1;
                        let mut b = a;
                        while b != 0 {
                            let z = 1u64 << (x ^ b.trailing_zeros());
                            b &= b - 1;
                            if m & z == 0 {
                                next.insert(m | z);
                            }
                        }
                    }
                }
                layer = next;
            }
            if n == 4 {
                assert_eq!(opt.len(), 2047);
            }
            eprintln!("inputs={n} exact={}", opt.len());
            for (m, cost) in opt {
                let t: Vec<_> = (1..64).filter(|x| m >> x & 1 == 1).collect();
                for h in cost - t.len()..=7 {
                    assert_ne!(structural(&p, &t, h, 100), Outcome::Excluded);
                    assert_ne!(refine(&p, &t, h, 100), Outcome::Excluded);
                    if h == 7 {
                        check_branches(&p, &t, h, 100);
                    }
                }
            }
        }
    }

    #[test]
    fn planted_chains() {
        let mut seed = 983u64;
        let mut pick = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize % n
        };
        for i in 0..400 {
            let h = 7 + i % 10;
            let mut p: Vec<u16> = (0..16).map(|i| 1 << i).collect();
            if i % 4 >= 2 {
                p.extend([3, 5, 12, 12]);
            }
            let mut v = p.clone();
            let mut t = vec![];
            let mut last = 0;
            for j in 0..h {
                let x = loop {
                    let a = if i % 2 == 0 && j > 0 {
                        last
                    } else {
                        v[pick(v.len())]
                    };
                    let x = a ^ v[pick(v.len())];
                    if x != 0 && !v.contains(&x) {
                        break x;
                    }
                };
                last = x;
                v.push(x);
                for _ in 0..(if i % 3 == 0 { 48 } else { 32 } / h) {
                    let y = loop {
                        let y = x ^ v[pick(v.len())];
                        if y != 0 && !v.contains(&y) {
                            break y;
                        }
                    };
                    t.push(y);
                    v.push(y);
                }
            }
            assert_ne!(structural(&p, &t, h, 200), Outcome::Excluded, "{i}");
            assert_ne!(refine(&p, &t, h, 200), Outcome::Excluded, "{i}");
            check_branches(&p, &t, h, 200);
        }
    }
}

#[cfg(test)]
pub fn check_branches(p: &[u16], t: &[u16], h: usize, budget: usize) {
    let (a, r) = branch(p, t, h, budget, None, 0, true);
    if a.roots.is_empty() {
        assert_ne!(r, Outcome::Excluded);
        return;
    }
    assert!((0..a.roots.len()).any(|i| {
        if branch(p, t, h, budget, None, i, true).1 == Outcome::Excluded {
            return false;
        }
        let (children, out) = branch(p, t, h, budget, Some(i), 0, true);
        out != Outcome::Excluded
            || (1..children.roots.len())
                .any(|j| branch(p, t, h, budget, Some(i), j, true).1 != Outcome::Excluded)
    }));
}

impl Search {
    // At the peel limit split remaining values into high (gain >=2)
    // and low. For r selected high values bound the high-only mixed
    // gain by the span of all possible high edges and triples. Drop
    // those already dependent on their own endpoints' differences.
    // For each low value include every possible representation using
    // D and any high values, even ones that won't fit. Use the original
    // quotient to avoid losing dimensions from unselected high helpers.
    fn partition(&self, s: Span, h: usize, need: usize) -> bool {
        use std::collections::BTreeMap;
        if h + h * h / 4 >= need {
            return false;
        }
        let mut high = vec![];
        for &x in &self.rich {
            let p = &self.profiles[x as usize];
            if !p.blocked && p.differences.len() >= 2 {
                let g = p.extend(s).rank - s.rank;
                if g >= 2 {
                    high.push((g, x, p.anchor.unwrap()));
                }
            }
        }
        high.sort_unstable_by(|a, b| b.cmp(a));
        let mut mixed = s;
        let mut extra = BTreeMap::<u16, Vec<u64>>::new();
        for (i, &(_, x, a)) in high.iter().enumerate() {
            for (&y, &b) in self.d.iter().zip(&self.labels) {
                extra.entry(x ^ y).or_default().push(a ^ b);
            }
            for &(_, y, b) in &high[..i] {
                let z = x ^ y;
                extra.entry(z).or_default().push(a ^ b);
                let mut local =
                    self.profiles[x as usize].extend(self.profiles[y as usize].extend(s));
                let c = if let Some(j) = self.d.iter().position(|&w| w == z) {
                    self.labels[j]
                } else if let Some(&(_, _, c)) = high.iter().find(|t| t.1 == z) {
                    local = self.profiles[z as usize].extend(local);
                    c
                } else {
                    continue;
                };
                let old = local.rank;
                local.add(a ^ b ^ c);
                if local.rank != old {
                    mixed.add(a ^ b ^ c);
                }
            }
        }
        let mut lows = vec![1; h];
        for (y, rows) in extra {
            let p = &self.profiles[y as usize];
            if p.blocked {
                continue;
            }
            let mut l = p.extend(s);
            if l.rank > s.rank + 1 {
                continue;
            }
            let a = p.anchor.unwrap_or(rows[0]);
            for v in rows {
                l.add(v ^ a);
            }
            if l.rank > s.rank + 1 {
                lows.push(l.rank - s.rank);
            }
        }
        lows.sort_unstable_by(|a, b| b.cmp(a));
        let mut sum = 0;
        for r in 0..=h.min(high.len()) {
            if r > 0 {
                sum += high[r - 1].0;
            }
            let n = h - r;
            let anchors = sum + n;
            let upper = sum
                + (r * r / 4).min(mixed.rank - s.rank)
                + lows[..n].iter().sum::<usize>()
                + n * n / 4;
            if upper.min(anchors + h * h / 4) >= need {
                return false;
            }
        }
        true
    }
}
