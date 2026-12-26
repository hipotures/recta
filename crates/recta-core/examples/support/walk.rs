//! Seeded downward walks, with optional interacting plus moves.
use super::escape::{Scheme, equivalent, group, read, transforms, verify};
use serde_json::json;
use std::{collections::BTreeSet, path::Path};

type Term = [u16; 3];
type Move = (usize, usize, usize);

struct Rng(u64);
impl Rng {
    fn pick(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((x ^ (x >> 31)) % n as u64) as usize
    }
}

// Strassen's seven products in trace order, followed by a Kronecker square.
fn strassen() -> Scheme {
    product(false, false)
}

fn product(outer_school: bool, inner_school: bool) -> Scheme {
    let v = [
        [9u16, 9, 9],
        [12, 1, 10],
        [1, 10, 12],
        [8, 5, 3],
        [3, 8, 5],
        [5, 3, 8],
        [10, 12, 1],
    ];
    let mut out = vec![];
    let school = std::array::from_fn::<_, 8, _>(|t| {
        let (i, j, k) = (t / 4, t / 2 % 2, t % 2);
        [1 << (2 * i + j), 1 << (2 * j + k), 1 << (2 * k + i)]
    });
    for a in if outer_school { &school[..] } else { &v[..] } {
        for b in if inner_school { &school[..] } else { &v[..] } {
            out.push(std::array::from_fn(|l| {
                let mut x = 0;
                for i in 0..4 {
                    for j in 0..4 {
                        x |= ((a[l] >> i) & (b[l] >> j) & 1)
                            << (8 * (i / 2) + 4 * (j / 2) + 2 * (i % 2) + j % 2);
                    }
                }
                x
            }));
        }
    }
    out
}

fn insert(p: &mut [u64], mut v: u64) -> bool {
    while v != 0 {
        let r = &mut p[v.trailing_zeros() as usize];
        if *r == 0 {
            *r = v;
            return true;
        }
        v ^= *r;
    }
    false
}

// Matrix rank and independent target triangles are invariant. Coordinate
// weights are useful for reporting only, never for rejecting equivalence.
fn profile(s: &[Term]) -> [(usize, [usize; 5]); 3] {
    let mut profile = [0, 1, 2].map(|l| {
        let mut ranks = [0; 5];
        let mut piv = [0; 64];
        let mut count = 0;
        for (i, t) in s.iter().enumerate() {
            let mut basis = [0; 4];
            let rank = (0..4)
                .filter(|k| insert(&mut basis, u64::from(t[l] >> (4 * k) & 15)))
                .count();
            ranks[rank] += 1;
            for (j, u) in s[..i].iter().enumerate() {
                for (k, w) in s[..j].iter().enumerate() {
                    if t[l] ^ u[l] == w[l] && insert(&mut piv, (1 << i) | (1 << j) | (1 << k)) {
                        count += 1;
                    }
                }
            }
        }
        (count, ranks)
    });
    profile.sort_unstable();
    profile
}

// For common factor a and sum b_i=0, remove one b_j*c_j and add
// c_j to each other c_i in the dependency. Includes duplicate pairs.
fn dependency(s: &[Term], mut members: u64, axis: usize) -> Option<u64> {
    let mut piv = [(0u16, 0u64); 16];
    while members != 0 {
        let i = members.trailing_zeros() as usize;
        members &= members - 1;
        let (mut value, mut mask) = (s[i][axis], 1u64 << i);
        while value != 0 {
            let p = &mut piv[value.trailing_zeros() as usize];
            if p.0 == 0 {
                *p = (value, mask);
                break;
            }
            value ^= p.0;
            mask ^= p.1;
        }
        if value == 0 {
            return Some(mask);
        }
    }
    None
}

#[derive(Default)]
struct Stats {
    flips: usize,
    merges: usize,
    hits: usize,
    stalls: usize,
    visits48: usize,
    min: usize,
}

struct Walker {
    masks: [Vec<u64>; 3],
    moves: Vec<Move>,
}
impl Walker {
    fn new() -> Self {
        Self {
            masks: std::array::from_fn(|_| vec![0; 65536]),
            moves: vec![],
        }
    }
    fn step(&mut self, s: &mut Scheme, rng: &mut Rng, stats: &mut Stats) -> bool {
        self.moves.clear();
        let mut reduction = None;
        for l in 0..3 {
            let m = &mut self.masks[l];
            for (i, t) in s.iter().enumerate() {
                let group = &mut m[t[l] as usize];
                let mut prev = *group;
                while prev != 0 {
                    let j = prev.trailing_zeros() as usize;
                    prev &= prev - 1;
                    self.moves.extend([(i, j, l), (j, i, l)]);
                }
                *group |= 1 << i;
                if group.count_ones() >= 2 && reduction.is_none() {
                    for k in [(l + 1) % 3, (l + 2) % 3] {
                        if let Some(dep) = dependency(s, *group, k) {
                            reduction = Some((dep, 3 - l - k));
                            break;
                        }
                    }
                }
            }
        }
        let mut choice = None;
        if reduction.is_none() && !self.moves.is_empty() {
            let mut best = 0;
            for _ in 0..4 {
                let (i, j, l) = self.moves[rng.pick(self.moves.len())];
                let score = [(l + 1) % 3, (l + 2) % 3]
                    .iter()
                    .map(|&k| self.masks[k][(s[i][k] ^ s[j][k]) as usize].count_ones())
                    .sum::<u32>();
                if choice.is_none() || score > best {
                    best = score;
                    choice = Some((i, j, l));
                }
            }
        }
        for t in s.iter() {
            for l in 0..3 {
                self.masks[l][t[l] as usize] = 0;
            }
        }
        if let Some((mut dep, k)) = reduction {
            let i = dep.trailing_zeros() as usize;
            let value = s[i][k];
            while dep != 0 {
                let j = dep.trailing_zeros() as usize;
                dep &= dep - 1;
                s[j][k] ^= value;
            }
            s.retain(|t| !t.contains(&0));
            stats.merges += 1;
        } else if let Some((i, j, l)) = choice {
            let x = (l + 1) % 3;
            let y = (l + 2) % 3;
            s[i][x] ^= s[j][x];
            s[j][y] ^= s[i][y];
            stats.flips += 1;
        } else {
            stats.stalls += 1;
            return false;
        }
        true
    }
}

// Split i on a donor factor from j and immediately flip the borrowed
// copy against j. The three resulting terms occupy i, j and the tail.
fn plus(s: &mut Scheme, (i, j, l): Move, reverse: bool) {
    let x = (l + 1 + usize::from(reverse)) % 3;
    let y = 3 - l - x;
    let mut t = s[i];
    t[l] = s[j][l];
    s[i][l] ^= t[l];
    t[x] ^= s[j][x];
    s[j][y] ^= t[y];
    s.push(t);
}

fn starts(s: &[Term], g: &[(u16, u16)], quotient: bool) -> (usize, Vec<Move>) {
    let mut autos = vec![];
    if quotient {
        transforms(s, s, g, |r, c, _, moved| {
            let axes = [0, 1, 2].map(|l| (if r { 2 - l } else { l } + 3 - c) % 3);
            let terms: Vec<_> = moved
                .iter()
                .map(|t| s.iter().position(|u| t == u).unwrap())
                .collect();
            autos.push((axes, terms));
            false
        });
    }
    let mut out = vec![];
    for i in 0..s.len() {
        for j in 0..s.len() {
            if s[i].iter().zip(s[j]).any(|(&a, b)| a == b) {
                continue;
            }
            for l in 0..3 {
                if autos.iter().all(|(a, p)| (i, j, l) <= (p[i], p[j], a[l])) {
                    out.push((i, j, l));
                }
            }
        }
    }
    (autos.len(), out)
}

pub(super) fn run(args: Vec<String>) {
    assert_eq!(args.len(), 6, "--walk INPUT SEED FIRST TRIALS STEPS PLUS");
    let [seed, first, trials, steps, lifts] =
        std::array::from_fn(|i| args[i + 1].parse::<usize>().unwrap());
    assert!(steps > 0 && trials > 0 && lifts <= 2);
    let mut start = if args[0] == "strassen" {
        strassen()
    } else {
        read(Path::new(&args[0]))
    };
    verify(&start);
    assert!((48..=49).contains(&start.len()) || (start.len() == 47 && lifts == 2));
    start.sort_unstable();
    let g = group();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../results");
    let mut reps = catalog(&root);
    let (autos, starts) = if lifts == 0 {
        (0, vec![])
    } else {
        starts(&start, &g, start.len() == 47)
    };
    let mut walker = Walker::new();
    let mut stats = Stats {
        min: start.len() + lifts,
        ..Stats::default()
    };
    let mut seen = BTreeSet::new();
    for trial in first..first.checked_add(trials).unwrap() {
        let mut rng =
            Rng((seed as u64).wrapping_add((trial as u64).wrapping_mul(0xd1342543de82ef95)));
        let mut v = start.clone();
        if lifts != 0 {
            let m = starts[rng.pick(starts.len())];
            plus(&mut v, m, rng.pick(2) == 0);
            if lifts == 2 {
                let i = [m.0, m.1, v.len() - 1][rng.pick(3)];
                let mut j = rng.pick(start.len());
                let first_donor = j;
                while v[i].iter().zip(v[j]).any(|(&a, b)| a == b) {
                    j = (j + 1) % start.len();
                    assert_ne!(j, first_donor, "no disjoint donor for second move");
                }
                let (a, b) = if rng.pick(2) == 0 { (i, j) } else { (j, i) };
                plus(&mut v, (a, b, rng.pick(3)), rng.pick(2) == 0);
            }
        }
        let mut reached = v.len() == 48;
        for _ in 0..steps {
            if !walker.step(&mut v, &mut rng, &mut stats) {
                break;
            }
            stats.min = stats.min.min(v.len());
            reached |= v.len() == 48;
            if v.len() <= 47 {
                break;
            }
        }
        stats.visits48 += usize::from(reached);
        verify(&v);
        if v.len() <= 47 {
            assert_eq!(
                v.len(),
                47,
                "unexpected shorter trace decomposition {v:?} at trial {trial}"
            );
            stats.hits += 1;
            v.sort_unstable();
            if seen.insert(v.clone()) {
                let p = profile(&v);
                let weights = [0, 1, 2].map(|k| {
                    let mut hist = [0; 17];
                    for t in &v {
                        hist[t[k].count_ones() as usize] += 1;
                    }
                    hist
                });
                let class = reps
                    .iter()
                    .position(|(q, u)| p == *q && (v == *u || equivalent(&v, u, &g).is_some()));
                println!(
                    "{}",
                    json!({"trial":trial,"class":class,"profile":p,"weights":weights,"brent":4096})
                );
                if class.is_none() {
                    println!("{}", json!({"trial":trial,"trace_terms":v}));
                    reps.push((p, v));
                }
            }
        }
    }
    println!(
        "{}",
        json!({"input":args[0],"rank":start.len(),"seed":seed,"first":first,"next":first+trials,
        "trials":trials,"steps":steps,"plus":lifts,"automorphisms":autos,"split_reps":starts.len(),
        "flips":stats.flips,"reductions":stats.merges,"stalls":stats.stalls,"reached48":stats.visits48,
        "minimum":stats.min,"hits47":stats.hits,"distinct47":seen.len(),"new_classes":reps.len()-6})
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn three_way_dependence_reduces() {
        let mut v = vec![[1, 1, 1], [1, 2, 2], [1, 3, 4]];
        let mut w = Walker::new();
        assert!(w.step(&mut v, &mut Rng(0), &mut Stats::default()));
        assert_eq!(v, vec![[1, 2, 3], [1, 3, 5]]);
    }
    #[test]
    fn rigid_and_lifted_strassen() {
        let mut v = strassen();
        verify(&v);
        let mut w = Walker::new();
        let mut stats = Stats::default();
        let mut rng = Rng(7);
        assert!(!w.step(&mut v, &mut rng, &mut stats));
        plus(&mut v, (0, 1, 2), true);
        verify(&v);
        for _ in 0..16 {
            if !w.step(&mut v, &mut rng, &mut stats) {
                break;
            }
            verify(&v);
        }
        assert!(stats.flips > 0);
    }
    #[test]
    fn c3_stabilizer_and_trial_replay() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../results/4x4x4_47_f2_157_166");
        let mut s = read(&p);
        s.sort_unstable();
        let (autos, moves) = starts(&s, &group(), true);
        assert_eq!((autos, moves.len()), (4, 1662));
        run(vec![
            p.display().to_string(),
            "606".into(),
            "17".into(),
            "3".into(),
            "256".into(),
            "2".into(),
        ]);
    }
}

type Fingerprint = [(usize, [usize; 5]); 3];
fn catalog(root: &Path) -> Vec<(Fingerprint, Scheme)> {
    let mut reps = vec![];
    for name in [
        "4x4x4_47_f2_157_166",
        "4x4x4_47_f2_158_166",
        "round6/C4",
        "4x4x4_47_f2_163_168",
        "round6/KM47",
        "round6/AT47",
    ] {
        let mut v = read(&root.join(name));
        verify(&v);
        v.sort_unstable();
        reps.push((profile(&v), v));
    }
    reps
}

#[path = "descent.rs"]
pub(super) mod descent;
