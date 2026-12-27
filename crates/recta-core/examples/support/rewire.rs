//! Replace three terms on a binary plane by a new local factorization.
//! The fixed leg has values x, y, x+y. In the two other legs the old
//! slices are E00, E11, E22 in the selected triples of vectors. Adding
//! the same 3 by 3 matrix Q to all three slices preserves the tensor
//! since (x+y+(x+y)) tensor Q = 0. No inverse or division is needed.
use super::*;

type Outer = (u16, u16);
type Pattern = [Vec<Outer>; 3];

fn outer((u, v): Outer) -> usize {
    (0..3)
        .map(|k| usize::from(((u >> k) & 1) * v) << (3 * k))
        .sum()
}

// Enumerate unordered independent factorizations of ranks one and two.
// Reject unchanged terms, duplicate products and low-diversity encodings.
// At cost one no encoding has all four factors distinct on both sides.
fn catalog() -> &'static [Vec<Pattern>; 3] {
    static TABLE: std::sync::OnceLock<[Vec<Pattern>; 3]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut factors = vec![vec![]; 512];
        for u in 1..8 {
            for v in 1..8 {
                let x = outer((u, v));
                factors[x].push(vec![(u, v)]);
                for a in 1..u {
                    for b in 1..8 {
                        if b != v {
                            factors[x ^ outer((a, b))].push(vec![(u, v), (a, b)]);
                        }
                    }
                }
            }
        }
        let mut table = [vec![], vec![], vec![]];
        for q in 1..512 {
            for a in &factors[q ^ 1] {
                for b in &factors[q ^ 16] {
                    for c in &factors[q ^ 256] {
                        let slices = [a, b, c];
                        if slices
                            .iter()
                            .enumerate()
                            .any(|(i, f)| f.contains(&(1 << i, 1 << i)))
                        {
                            continue;
                        }
                        let n = a.len() + b.len() + c.len();
                        let mut pairs = 0u64;
                        let mut left = 0u8;
                        let mut right = 0u8;
                        for &(u, v) in slices.into_iter().flatten() {
                            pairs |= 1u64 << (8 * u + v);
                            left |= 1 << u;
                            right |= 1 << v;
                        }
                        if pairs.count_ones() as usize == n
                            && left.count_ones() + right.count_ones()
                                == (2 * n - usize::from(n == 4)) as u32
                        {
                            table[n - 4].push([a.clone(), b.clone(), c.clone()]);
                        }
                    }
                }
            }
        }
        table
    })
}

fn combine(mask: u16, triple: &[Term; 3], l: usize) -> u16 {
    let mut x = 0;
    for (i, t) in triple.iter().enumerate() {
        if mask >> i & 1 != 0 {
            x ^= t[l];
        }
    }
    x
}

pub(super) struct Rewrite {
    ids: [usize; 3],
    terms: [Term; 6],
    pub(super) cost: usize,
    pub(super) fresh: usize,
    score: usize,
}

impl Rewrite {
    pub(super) fn apply(&self, v: &mut Scheme) {
        for (i, &id) in self.ids.iter().enumerate() {
            v[id] = self.terms[i];
        }
        v.extend_from_slice(&self.terms[3..3 + self.cost]);
    }
}

// Explore at most eight planes, each with four random refactorizations.
// A fresh match connects a new factor to a term outside the plane. Such
// connections allow later flips to move away from the original three terms.
pub(super) fn choose(v: &Scheme, index: &Index, rng: &mut Rng, room: usize) -> Option<Rewrite> {
    if room == 0 {
        return None;
    }
    let cost = 1 + rng.pick(room.min(3));
    choose_cost(v, index, rng, cost, !0)
}

fn choose_cost(
    v: &Scheme,
    index: &Index,
    rng: &mut Rng,
    cost: usize,
    touch: u64,
) -> Option<Rewrite> {
    let mut best: Option<Rewrite> = None;
    let choices = &catalog()[cost - 1];
    let mut sampled = 0;
    for _ in 0..16 {
        let l = rng.pick(3);
        let x = (l + 1) % 3;
        let y = (l + 2) % 3;
        let i = rng.pick(v.len());
        let start = rng.pick(v.len());
        for shift in 0..v.len() {
            let j = (start + shift) % v.len();
            let mask = index.groups[l][(v[i][l] ^ v[j][l]) as usize];
            if mask == 0 {
                continue;
            }
            let k = member(mask, rng);
            if ((1 << i) | (1 << j) | (1 << k)) & touch == 0 {
                continue;
            }
            let triple = [v[i], v[j], v[k]];
            if [x, y].into_iter().any(|axis| {
                let [a, b, c] = triple.map(|t| t[axis]);
                a == b || b == c || c == a || a ^ b == c
            }) {
                continue;
            }
            let outside = !((1u64 << i) | (1u64 << j) | (1u64 << k));
            for _ in 0..4 {
                let pattern = &choices[rng.pick(choices.len())];
                let mut terms = [[0; 3]; 6];
                let (mut n, mut score, mut fresh) = (0, 0, 0);
                for (p, slice) in pattern.iter().enumerate() {
                    for &(u, w) in slice {
                        let t = &mut terms[n];
                        t[l] = triple[p][l];
                        t[x] = combine(u, &triple, x);
                        t[y] = combine(w, &triple, y);
                        for (axis, coeff) in [(x, u), (y, w)] {
                            if index.groups[axis][t[axis] as usize] & outside != 0 {
                                score += 1;
                                if coeff.count_ones() > 1 {
                                    fresh += 1;
                                }
                            }
                        }
                        n += 1;
                    }
                }
                score += 16 * fresh;
                if best.as_ref().is_none_or(|b| score > b.score) {
                    best = Some(Rewrite {
                        ids: [i, j, k],
                        terms,
                        cost,
                        fresh,
                        score,
                    });
                }
            }
            sampled += 1;
            if sampled == 8 {
                return best;
            }
            break;
        }
    }
    best
}

// Extend the support of the initial replacement at fixed rank. Reject
// flips that would immediately reduce, including reversals into the source.
fn spread(v: &mut Scheme, m: &Rewrite, rng: &mut Rng, index: &mut Index) -> usize {
    let tail = ((1u64 << m.cost) - 1) << (v.len() - m.cost);
    let mut touched = m.ids.iter().fold(tail, |mask, i| mask | (1 << i));
    let mut flips = 0;
    for _ in 0..64 {
        let l = rng.pick(3);
        let active = index.active[l] & touched;
        if active == 0 {
            continue;
        }
        let i = member(active, rng);
        let group = index.groups[l][v[i][l] as usize] & !(1 << i);
        let j = member(
            if group & !touched != 0 {
                group & !touched
            } else {
                group
            },
            rng,
        );
        let mv = if rng.pick(2) == 0 {
            (i, j, l)
        } else {
            (j, i, l)
        };
        let changed = (1 << i) | (1 << j);
        index.flip(v, mv);
        if index.reduction(v, changed).is_some() {
            index.flip(v, mv);
        } else {
            touched |= changed;
            flips += 1;
        }
    }
    flips
}

pub(in super::super) fn starts(args: Vec<String>) {
    assert!(args.len() >= 4, "expected SEED COUNT RANK INPUT...");
    let seed = args[0].parse::<u64>().unwrap();
    let count = args[1].parse::<usize>().unwrap();
    let rank = args[2].parse::<usize>().unwrap();
    assert!(matches!(rank, 50 | 52));
    assert!(count > 0);
    let mut index = Index::new();
    let mut seen = BTreeSet::new();
    for (source, path) in args[3..].iter().enumerate() {
        let base = read(Path::new(path));
        assert_eq!(base.len(), 47);
        verify(&base);
        let mut rng = Rng(seed.wrapping_add((source as u64).wrapping_mul(0xd1342543de82ef95)));
        let mut saved = 0;
        'attempt: for attempt in 0..count.saturating_mul(512) {
            if Path::new(".a2/stop").exists() {
                std::process::exit(75)
            }
            let mut v = base.clone();
            let mut flips = 0;
            let mut active = false;
            while v.len() < rank {
                // Force the second shift to intersect the first replacement.
                let touch = if v.len() == 47 {
                    !0
                } else {
                    v.iter().enumerate().fold(0u64, |mask, (i, t)| {
                        mask | ((!base.contains(t)) as u64) << i
                    })
                };
                index.toggle_all(&v);
                let m = choose_cost(&v, &index, &mut rng, (rank - v.len()).min(3), touch);
                index.toggle_all(&v);
                let Some(m) = m else { continue 'attempt };
                if m.fresh == 0 {
                    continue 'attempt;
                }
                m.apply(&mut v);
                let all = (1u64 << v.len()) - 1;
                index.toggle_all(&v);
                if index.reduction(&v, all).is_some() {
                    index.toggle_all(&v);
                    continue 'attempt;
                }
                flips += spread(&mut v, &m, &mut rng, &mut index);
                assert!(index.reduction(&v, all).is_none());
                active = index.active != [0; 3];
                index.toggle_all(&v);
            }
            assert_eq!(v.len(), rank);
            let removed = base.iter().filter(|t| !v.contains(t)).count();
            if !active || removed < rank - 46 {
                continue;
            }
            v.sort_unstable();
            if !seen.insert(v.clone()) {
                continue;
            }
            verify(&v);
            println!(
                "{}",
                json!({"source":source,"attempt":attempt,"rank":rank,"state":v,"flips":flips,
                "removed":removed,"eligible":true,"brent":4096})
            );
            saved += 1;
            if saved == count {
                break;
            }
        }
        assert_eq!(saved, count, "insufficient eligible checkpoints for {path}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn coupled_plane_starts() {
        let parent =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../results/4x4x4_47_f2_163_168");
        for rank in [50, 52] {
            super::super::super::planes(vec![
                "1010".into(),
                "2".into(),
                rank.to_string(),
                parent.display().to_string(),
            ]);
        }
    }
    #[test]
    fn plane_shifts_preserve_all_three_slices_together() {
        assert_eq!(catalog().each_ref().map(Vec::len), [12, 6, 14]);
        for (i, patterns) in catalog().iter().enumerate() {
            for pattern in patterns {
                let q: [usize; 3] = std::array::from_fn(|j| {
                    pattern[j]
                        .iter()
                        .copied()
                        .map(outer)
                        .fold(1 << (4 * j), |a, b| a ^ b)
                });
                assert_eq!(q, [q[0]; 3]);
                assert_ne!(q[0], 0);
                assert_eq!(pattern.iter().map(Vec::len).sum::<usize>(), i + 4);
            }
        }
    }
    #[test]
    fn plane_shifts_pass_brent_on_every_checkpoint() {
        let mut count = 0;
        let mut ix = Index::new();
        let mut rng = Rng(1010);
        for line in include_str!("../../../../results/round9/trace.jsonl").lines() {
            let mut r: serde_json::Value = serde_json::from_str(line).unwrap();
            if r["eligible"] != true {
                continue;
            }
            let start: Scheme = serde_json::from_value(r["state"].take()).unwrap();
            ix.toggle_all(&start);
            for room in 1..=3 {
                let mut v = start.clone();
                let m = choose(&v, &ix, &mut rng, room).unwrap();
                m.apply(&mut v);
                assert_eq!(v.len(), start.len() + m.cost);
                assert!((1..=room).contains(&m.cost));
                verify(&v);
            }
            ix.toggle_all(&start);
            count += 1;
        }
        assert_eq!(count, 114);
    }
}
