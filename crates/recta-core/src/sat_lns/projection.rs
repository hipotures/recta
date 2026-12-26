//! A necessary rank test for a peeled suffix with at most three helpers.
//! Give every target a formal symbol, kill the pool and quotient by all
//! existing triangles. A circuit must kill the entire remaining space.
#[derive(Clone, Copy)]
struct Span([u64; 64], usize);
impl Default for Span {
    fn default() -> Self {
        Self([0; 64], 0)
    }
}
impl Span {
    fn reduce(&self, mut x: u64) -> u64 {
        let mut bits = x;
        while bits != 0 {
            let i = bits.trailing_zeros();
            x ^= self.0[i as usize];
            bits = x & !((2u64 << i) - 1);
        }
        x
    }
    fn add(&mut self, x: u64) {
        let x = self.reduce(x);
        if x != 0 {
            self.0[x.trailing_zeros() as usize] = x;
            self.1 += 1;
        }
    }
}

#[derive(Default)]
pub(super) struct Projection {
    // First label for each pair sum. Reserve the high bit for a sentinel.
    label: Vec<u64>,
    touched: Vec<u16>,
    // Index into the short list of helpers with a nonzero gain.
    index: Vec<usize>,
    rich: Vec<(u16, Span)>,
}
impl Projection {
    pub fn rejects(&mut self, p: &[u16], t: &[u16]) -> bool {
        if !(3..=63).contains(&t.len()) {
            return false;
        }
        if self.label.is_empty() {
            self.label.resize(65536, u64::MAX);
            self.index.resize(65536, 0);
        }
        for x in self.touched.drain(..) {
            self.label[x as usize] = u64::MAX;
        }
        for (x, _) in self.rich.drain(..) {
            self.index[x as usize] = 0;
        }
        let mut base = Span::default();
        let d: Vec<_> = p.iter().chain(t).copied().collect();
        let mut labels = vec![0u64; p.len()];
        labels.extend((0..t.len()).map(|i| 1 << i));
        for (&x, &v) in d.iter().zip(&labels) {
            self.put(x, v);
        }
        for (i, &x) in d.iter().enumerate() {
            for (j, &y) in d[..i].iter().enumerate() {
                let z = self.label[(x ^ y) as usize];
                if z != u64::MAX {
                    base.add(labels[i] ^ labels[j] ^ z);
                }
            }
        }
        let k = t.len() - base.1;
        if k < 3 {
            return false;
        }
        for (i, &x) in d.iter().enumerate() {
            labels[i] = base.reduce(labels[i]);
            self.label[x as usize] = labels[i];
        }

        let mut max = 0;
        for (i, &x) in d.iter().enumerate() {
            for (j, &y) in d[..i].iter().enumerate() {
                let z = x ^ y;
                let v = labels[i] ^ labels[j];
                let old = self.label[z as usize];
                if old == u64::MAX {
                    self.put(z, v);
                } else if old != v {
                    let id = &mut self.index[z as usize];
                    if *id == 0 {
                        self.rich.push((z, Span::default()));
                        *id = self.rich.len();
                    }
                    let span = &mut self.rich[*id - 1].1;
                    span.add(old ^ v);
                    max = max.max(span.1);
                }
            }
        }
        // Three helpers add their individual gains plus at most two
        // independent edges. A triangle of edges sums to an old relation.
        // A three-helper equation excludes any edge and adds at most one.
        if 3 * max + 2 < k {
            return true;
        }
        if max + 2 >= k {
            return false;
        }
        // At least two positive-gain helpers are necessary. Eliminate
        // them first and check every way the last symbol could add rank.
        for (i, &(x, initial)) in self.rich.iter().enumerate() {
            for &(y, sy) in &self.rich[..i] {
                let mut sx = initial;
                if sx.1 + sy.1 + max + 2 < k {
                    continue;
                }
                for r in sy.0 {
                    if r != 0 {
                        sx.add(r);
                    }
                }
                // If two edges are necessary and every helper has positive
                // gain, we can pick an adjacent pair first.
                if 3 * max + 1 < k && !d.contains(&(x ^ y)) {
                    continue;
                }
                let a = self.label[x as usize];
                let b = self.label[y as usize];
                if d.contains(&(x ^ y)) {
                    sx.add(a ^ b ^ self.label[(x ^ y) as usize]);
                }
                let need = k - sx.1;
                if need == 0 {
                    return false;
                }
                if need > max + 2 {
                    continue;
                }
                // Additional representations use x, y or both. With no
                // such representation a gain cannot exceed max.
                if need <= max {
                    return false;
                }
                for (u, l) in [(x, a), (y, b)] {
                    for (&v, &m) in d.iter().zip(&labels) {
                        let z = u ^ v;
                        // z = u + v. The edge to the other helper uses
                        // z + (x + y + u) = v + x + y.
                        let other = v ^ x ^ y;
                        let id = self.index[z as usize];
                        let mut s = sx;
                        if id != 0 {
                            let more = self.rich[id - 1].1;
                            if more.1 + 2 < need {
                                continue;
                            }
                            for r in more.0 {
                                if r != 0 {
                                    s.add(r);
                                }
                            }
                        } else if need > 2 {
                            continue;
                        }
                        let old = self.label[z as usize];
                        if old != u64::MAX {
                            s.add(old ^ l ^ m);
                        }
                        if d.contains(&other) {
                            s.add(a ^ b ^ m ^ self.label[other as usize]);
                        }
                        if s.1 >= k {
                            return false;
                        }
                    }
                }
                let z = x ^ y;
                let id = self.index[z as usize];
                if id != 0 {
                    let mut s = sx;
                    for r in self.rich[id - 1].1.0 {
                        if r != 0 {
                            s.add(r);
                        }
                    }
                    s.add(self.label[z as usize] ^ a ^ b);
                    if s.1 >= k {
                        return false;
                    }
                }
            }
        }
        true
    }
    fn put(&mut self, x: u16, v: u64) {
        self.touched.push(x);
        self.label[x as usize] = v;
    }
}

#[cfg(test)]
mod tests {
    use super::Projection;
    use crate::sat_lns::solve_three_helper_u16;
    #[test]
    fn projected_rejections_match_exhaustive_search() {
        let mut rank = Projection::default();
        let mut seed = 123u32;
        let mut rejected = 0;
        let mut sat = 0;
        for n in 7..=10 {
            let mut p: Vec<u16> = (0..n).map(|i| 1 << i).collect();
            p.extend([3, 5, 12]);
            for trial in 0..64 {
                let mut t = vec![];
                while t.len() < 4 + trial % 6 {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let x = (seed >> (32 - n)) as u16;
                    if !p.contains(&x) && !t.contains(&x) && !p.iter().any(|a| p.contains(&(a ^ x)))
                    {
                        t.push(x);
                    }
                }
                let no = rank.rejects(&p, &t);
                let witness = solve_three_helper_u16(&p, &t);
                rejected += usize::from(no);
                if let Some((gates, _)) = witness {
                    assert!(!no, "{p:?} {t:?} {gates:?}");
                    let mut values = p.clone();
                    for (i, j) in gates {
                        values.push(values[i] ^ values[j]);
                    }
                    assert!(t.iter().all(|x| values.contains(x)));
                    sat += 1;
                }
            }
        }
        assert!(sat > 0 && rejected > 0, "sat={sat} rejected={rejected}");
    }
}

#[test]
fn planted_three_helper_dags_survive_projection() {
    let mut rank = Projection::default();
    let mut seed = 78u32;
    let mut sample = |n: usize| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as usize % n
    };
    for trial in 0..8192 {
        let n = 7 + sample(10);
        let mut p: Vec<u16> = (0..n).map(|i| 1 << i).collect();
        p.extend([3, 5, 12]);
        let mut v = p.clone();
        let mut t = vec![];
        // Seed a helper and then interleave helpers and outputs.
        let mut helpers = 0;
        for _ in 0..(8 + trial % 20) {
            let x = v[sample(v.len())] ^ v[sample(v.len())];
            if x == 0 || v.contains(&x) {
                continue;
            }
            if helpers < 3 && (helpers == 0 || sample(3) == 0) {
                helpers += 1;
            } else {
                t.push(x);
            }
            v.push(x);
        }
        assert!(!rank.rejects(&p, &t), "{p:?} {t:?}");
    }
}
