use super::gl;
use recta_core::{algebra::RingKind::F2, bundle::verify_bundle};
use std::path::Path;

type Term = [u16; 3];
pub(super) type Scheme = Vec<Term>;

pub(super) fn transpose(x: u16) -> u16 {
    (0..16).fold(0, |v, i| v | ((x >> i & 1) << (4 * (i % 4) + i / 4)))
}
pub(super) fn read(path: &Path) -> Scheme {
    if path.is_dir() {
        let b = verify_bundle(path, F2, Some((4, 4, 4))).unwrap();
        let legs: [Vec<_>; 3] = std::array::from_fn(|i| gl::leg(&b, i).0);
        return (0..b.rank)
            .map(|i| std::array::from_fn(|l| legs[l][i]))
            .collect();
    }
    let text = std::fs::read_to_string(path).unwrap();
    if path.extension().is_some_and(|ext| ext == "json") {
        return path_states(&text).pop().unwrap();
    }
    if path.extension().is_some_and(|ext| ext == "exp") {
        return expressions(&text);
    }
    assert!(text.lines().any(|l| l == "shape=4x4x4"));
    text.lines()
        .filter_map(|line| {
            if line.starts_with('#') || line.starts_with("shape=") || line.is_empty() {
                return None;
            }
            let (_, row) = line.split_once(':').unwrap();
            let [a, b, c]: Term = row
                .split_whitespace()
                .map(|x| u16::from_str_radix(x, 16).unwrap())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            Some([a, b, transpose(c)])
        })
        .collect()
}
pub(super) fn verify(v: &[Term]) {
    assert!(v.iter().flatten().all(|&x| x != 0));
    for i in 0..16 {
        for j in 0..16 {
            let got = v
                .iter()
                .filter(|x| x[0] >> i & x[1] >> j & 1 != 0)
                .fold(0, |p, x| p ^ x[2]);
            let want = if i % 4 == j / 4 {
                1 << (4 * (j % 4) + i / 4)
            } else {
                0
            };
            assert_eq!(got, want);
        }
    }
}

pub(super) fn triangles(v: &[Term]) -> [usize; 3] {
    std::array::from_fn(|l| {
        let mut count = 0;
        for (i, a) in v.iter().enumerate() {
            for (j, b) in v[..i].iter().enumerate() {
                count += v[..j].iter().filter(|c| a[l] ^ b[l] == c[l]).count();
            }
        }
        count
    })
}

// Rows of a binary 4 by 4 matrix are consecutive low-to-high nibbles.
fn apply(a: u16, x: u16) -> u16 {
    (0..4).fold(0, |y, i| {
        y | ((a >> (4 * i) & x & 15).count_ones() as u16 & 1) << i
    })
}
pub(super) fn mul(a: u16, b: u16) -> u16 {
    (0..4).fold(0, |v, i| v | (apply(transpose(b), a >> (4 * i)) << (4 * i)))
}
pub(super) fn group() -> Vec<(u16, u16)> {
    let mut group = vec![];
    for (x, y, _) in gl::frames() {
        for i in 0..4 {
            for j in 0..4 {
                for k in 0..4 {
                    if i == j || j == k || k == i {
                        continue;
                    }
                    let pack = |a: [u16; 4]| a[i] | a[j] << 4 | a[k] << 8 | a[6 - i - j - k] << 12;
                    let a = transpose(pack(x));
                    let b = pack(y);
                    assert_eq!(mul(a, b), 0x8421);
                    group.push((a, b));
                }
            }
        }
    }
    assert_eq!(group.len(), 20160);
    group
}

// Under A_i -> G_i A_i G_{i+1}^{-1}, the image of A_i and the kernel
// of A_{i-1} both transform by G_i. Represent each subspace by a bit set.
fn spaces(v: &[Term], i: usize) -> Vec<[u16; 2]> {
    v.iter()
        .map(|x| {
            let mut pair = [0; 2];
            for w in 0..16 {
                pair[0] |= 1 << apply(x[i], w);
                if apply(x[(i + 2) % 3], w) == 0 {
                    pair[1] |= 1 << w;
                }
            }
            pair
        })
        .collect()
}
fn matches_axis(a: &[Term], b: &[Term], i: usize, group: &[(u16, u16)]) -> Vec<(u16, u16)> {
    let from = spaces(a, i);
    let mut goal = spaces(b, i);
    goal.sort_unstable();
    let mut moved = vec![[0; 2]; a.len()];
    group
        .iter()
        .copied()
        .filter(|&(g, _)| {
            let images: [u16; 16] = std::array::from_fn(|j| 1 << apply(g, j as u16));
            for (out, &pair) in moved.iter_mut().zip(&from) {
                *out = pair.map(|mut x| {
                    let mut y = 0;
                    while x != 0 {
                        y |= images[x.trailing_zeros() as usize];
                        x &= x - 1;
                    }
                    y
                });
            }
            moved.sort_unstable();
            moved == goal
        })
        .collect()
}
pub(super) fn equivalent(
    a: &[Term],
    b: &[Term],
    group: &[(u16, u16)],
) -> Option<(bool, usize, [u16; 3])> {
    let mut result = None;
    transforms(a, b, group, |r, c, g, _| {
        result = Some((r, c, g));
        true
    });
    result
}

// Keep term order in the callback so a stabilizer can act on split indices.
pub(super) fn transforms(
    a: &[Term],
    b: &[Term],
    group: &[(u16, u16)],
    mut found: impl FnMut(bool, usize, [u16; 3], &[Term]) -> bool,
) {
    let mut a = a.to_vec();
    let mut b = b.to_vec();
    b.sort_unstable();
    let goal = triangles(&b);
    for reverse in [false, true] {
        if reverse {
            for t in &mut a {
                t.reverse();
                *t = t.map(transpose);
            }
        }
        for cycle in 0..3 {
            if triangles(&a) == goal {
                let [left, middle, right]: [Vec<_>; 3] =
                    std::array::from_fn(|i| matches_axis(&a, &b, i, group));
                for &x in &left {
                    for &y in &middle {
                        for &z in &right {
                            let g = [x, y, z];
                            let unpack = |x: u16| std::array::from_fn(|i| x >> (4 * i) & 15);
                            let basis: [_; 3] = std::array::from_fn(|i| {
                                gl::units(unpack(transpose(g[i].0)), unpack(g[(i + 1) % 3].1))
                            });
                            let moved: Scheme = a
                                .iter()
                                .map(|t| {
                                    std::array::from_fn(|i| {
                                        let mut x = t[i];
                                        let mut r = 0;
                                        while x != 0 {
                                            r ^= basis[i][x.trailing_zeros() as usize];
                                            x &= x - 1;
                                        }
                                        r
                                    })
                                })
                                .collect();
                            let mut sorted = moved.clone();
                            sorted.sort_unstable();
                            if sorted == b && found(reverse, cycle, g.map(|p| p.0), &moved) {
                                return;
                            }
                        }
                    }
                }
            }
            for t in &mut a {
                t.rotate_left(1);
            }
        }
    }
}

// Split a term along a factor taken from another term. Flipping the
// borrowed copy against its donor gives the usual three-term plus move.
fn split(v: &[Term], i: usize, j: usize, l: usize) -> Scheme {
    let mut next = v.to_vec();
    let mut part = v[i];
    part[l] = v[j][l];
    next[i][l] ^= part[l];
    next.push(part);
    next.sort_unstable();
    next
}

// With shared factor a, replace b*c + d*e by (b+d)*c + d*(c+e).
// If the two terms share another factor, one term vanishes.
fn flip(v: &[Term], i: usize, j: usize, l: usize) -> Scheme {
    let mut next = v.to_vec();
    let x = (l + 1) % 3;
    let y = (l + 2) % 3;
    next[i][x] ^= v[j][x];
    next[j][y] ^= v[i][y];
    next.retain(|t| !t.contains(&0));
    next.sort_unstable();
    next
}

pub(super) fn hop(
    seed: &[Term],
    group: &[(u16, u16)],
    limit: usize,
) -> (usize, usize, usize, bool) {
    use std::collections::{HashSet, VecDeque};
    let mut original = seed.to_vec();
    original.sort_unstable();
    let mut seen = HashSet::new();
    let mut queue = VecDeque::new();
    for i in 0..47 {
        for j in 0..47 {
            for l in 0..3 {
                if i == j {
                    continue;
                }
                assert_ne!(seed[i][l], seed[j][l]);
                let next = split(seed, i, j, l);
                if seen.insert(next.clone()) {
                    queue.push_back((next, 0usize));
                }
            }
        }
    }
    let starts = queue.len();
    let mut ends = HashSet::new();
    let mut flips = 0;
    let mut merges = 0;
    let mut depth = 0;
    let mut nodes = 0;
    while nodes < limit {
        let Some((v, d)) = queue.pop_front() else {
            break;
        };
        nodes += 1;
        verify(&v);
        for l in 0..3 {
            for i in 0..48 {
                assert!(
                    v[..i].iter().filter(|x| x[l] == v[i][l]).count() <= 1,
                    "group larger than a pair"
                );
            }
        }
        depth = d;
        for i in 0..48 {
            for j in 0..i {
                for l in 0..3 {
                    if v[i][l] != v[j][l] {
                        continue;
                    }
                    for (a, b) in [(i, j), (j, i)] {
                        let next = flip(&v, a, b, l);
                        if next.len() == 48 {
                            flips += 1;
                            if seen.insert(next.clone()) {
                                queue.push_back((next, d + 1));
                            }
                        } else {
                            merges += 1;
                            if ends.insert(next.clone()) {
                                verify(&next);
                                if next != original {
                                    println!(
                                        "return rank={} triangles={:?} equivalent={:?} terms={next:04x?}",
                                        next.len(),
                                        triangles(&next),
                                        equivalent(&next, &original, group)
                                    );
                                }
                            }
                            // The other orientation and any other shared
                            // factor give the same reduced multiset.
                            break;
                        }
                    }
                    break;
                }
            }
        }
    }
    println!(
        "splits={starts} nodes={nodes} depth={depth} flips={flips} reductions={merges} pending={} distinct_returns={} original={}",
        queue.len(),
        ends.len(),
        ends.contains(&original)
    );
    (nodes, queue.len(), ends.len(), ends.contains(&original))
}

// Kauers and Moosbauer .exp files list cyclic matrix coordinates with
// one product per line. Parse the small grammar directly over F2.
fn expressions(text: &str) -> Scheme {
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            let mut parts = line.trim().split('*');
            let t = [b'a', b'b', b'c'].map(|letter| {
                let part = parts
                    .next()
                    .unwrap()
                    .strip_prefix('(')
                    .unwrap()
                    .strip_suffix(')')
                    .unwrap();
                part.split('+').fold(0, |mask, x| {
                    let [l, i, j] = *x.trim().as_bytes() else {
                        panic!("expected a matrix entry")
                    };
                    assert!(
                        l == letter && (b'1'..=b'4').contains(&i) && (b'1'..=b'4').contains(&j)
                    );
                    mask ^ (1 << (4 * (i - b'1') + j - b'1'))
                })
            });
            assert!(parts.next().is_none());
            t
        })
        .collect()
}

// Replay a binary schoolbook path. Preserve the file's order of terms
// until the entire path has been validated, including the final rank.
pub(super) fn path_states(text: &str) -> Vec<Scheme> {
    let obj: serde_json::Value = serde_json::from_str(text).unwrap();
    assert_eq!(obj["dimension"], serde_json::json!([4, 4, 4]));
    assert_eq!(obj["mod"], 2);
    let mut s: Scheme = (0..64)
        .map(|p| {
            let (i, j, k) = (p / 16, p % 4, p / 4 % 4);
            [1 << (4 * i + j), 1 << (4 * j + k), 1 << (4 * k + i)]
        })
        .collect();
    let mut states = vec![];
    for (step, op) in obj["path"].as_array().unwrap().iter().enumerate() {
        let [a, b, i, j, k] =
            ["index1", "index2", "i", "j", "k"].map(|key| op[key].as_u64().unwrap() as usize);
        assert!(a != b && i != j && j != k && i != k);
        assert_eq!(s[a][i], s[b][i], "step {step}");
        match op["op"].as_str().unwrap() {
            "flip" => {
                s[a][j] ^= s[b][j];
                s[b][k] ^= s[a][k];
            }
            "reduce" => {
                assert_eq!(s[a][j], s[b][j]);
                s[a][k] ^= s[b][k];
                s.remove(b);
            }
            _ => panic!("unsupported move"),
        }
        verify(&s);
        states.push(s.clone());
    }
    assert_eq!(s.len(), 47);
    states
}

#[test]
fn binary_expression_coordinates() {
    assert_eq!(
        expressions("(a12 + a11)*(b23)*(c31+c44)\n"),
        vec![[3, 64, 0x8100]]
    );
}
