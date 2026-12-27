//! Finite two-factor changes by conditioning the binary Brent system.
use super::*;

// Flatten opposite products into 256 rows. Each u64 is a row of
// coefficients, and each u16 carries all sixteen right-hand sides.
fn system(v: &[Term], y: usize) -> ([u64; 256], [u16; 256]) {
    let mut a = [0u64; 256];
    let mut b = [0u16; 256];
    for (i, t) in v.iter().enumerate() {
        let mut x = t[(y + 1) % 3];
        while x != 0 {
            let j = x.trailing_zeros() as usize;
            x &= x - 1;
            let mut z = t[(y + 2) % 3];
            while z != 0 {
                let k = 16 * j + z.trailing_zeros() as usize;
                z &= z - 1;
                a[k] |= 1 << i;
                b[k] ^= t[y];
            }
        }
    }
    (a, b)
}

// M' dY = (M + M')Y. The columns of M' already include dX,
// so their product with dY includes the full quadratic correction.
fn complete(w: &mut [Term], y: usize, target: &[u16; 256]) -> bool {
    let (a, b) = system(w, y);
    let mut rows = [(0u64, 0u16); 64];
    for i in 0..256 {
        let (mut r, mut u) = (a[i], b[i] ^ target[i]);
        loop {
            if r == 0 {
                if u != 0 {
                    return false;
                }
                break;
            }
            let p = r.trailing_zeros() as usize;
            if rows[p].0 == 0 {
                rows[p] = (r, u);
                break;
            }
            r ^= rows[p].0;
            u ^= rows[p].1;
        }
    }
    // Zero correction on free columns selects one particular solution.
    let mut dy = [0u16; 64];
    for i in (0..w.len()).rev() {
        let (r, mut u) = rows[i];
        let mut rest = r & (r.wrapping_sub(1));
        while rest != 0 {
            u ^= dy[rest.trailing_zeros() as usize];
            rest &= rest - 1
        }
        dy[i] = u;
        w[i][y] ^= u;
    }
    true
}

fn nonlinear(v: &[Term], w: &[Term], y: usize, slots: &[usize]) -> bool {
    let mut q = [0; 64];
    for ((a, b), &x) in v.iter().zip(w).zip(slots) {
        if a[x] != b[x] && a[y] != b[y] {
            let mut t = *a;
            t[x] ^= b[x];
            t[y] ^= b[y];
            add(&mut q, &outer(t));
        }
    }
    pivot(&q).is_some()
}

// If the m changed tensor differences have rank m-1, their sum is
// the only nonempty zero subset in this alignment.
fn coupled(v: &[Term], w: &[Term]) -> bool {
    let mut span = Span::default();
    let mut n = 0;
    for (&a, &b) in v.iter().zip(w) {
        if a != b {
            let mut d = outer(a);
            add(&mut d, &outer(b));
            span.insert(d);
            n += 1
        }
    }
    span.0.len() + 1 == n
}

fn search(
    v: &Scheme,
    id: usize,
    seed: u64,
    tries: usize,
    ix: &mut Index,
) -> Vec<serde_json::Value> {
    let mut rng = Rng(seed.wrapping_add((id as u64).wrapping_mul(0xd1342543de82ef95)));
    let basis = kernel(v);
    let (known, _) = familiar(v);
    let target: [_; 3] = std::array::from_fn(|y| system(v, y).1);
    let mut results = BTreeMap::new();
    let mut counts = [0usize; 5];
    for step in 0..tries {
        let y = step % 3;
        let slots: Vec<_> = (0..v.len()).map(|_| (y + 1 + rng.pick(2)) % 3).collect();
        // Pin one nonzero bit of X to remove the scale freedom between
        // X and Y. An unmodified third factor is chosen per term.
        let masks = v
            .iter()
            .zip(&slots)
            .map(|(t, &x)| pack(3 - x - y, u16::MAX) | pack(x, t[x] & t[x].wrapping_neg()));
        let directions = constrain(basis.clone(), masks);
        let mut s = Span(known.0.clone());
        let extra: Vec<_> = directions.iter().filter(|d| s.insert(**d)).collect();
        if extra.is_empty() {
            continue;
        }
        for sample in 0..32 {
            let mut d = *extra[sample % extra.len()];
            for _ in 0..rng.pick(5) {
                add(&mut d, &directions[rng.pick(directions.len())]);
            }
            let mut w = v.clone();
            for (i, &x) in slots.iter().enumerate() {
                w[i][x] ^= (d[i] >> (16 * x)) as u16
            }
            counts[0] += 1;
            if !complete(&mut w, y, &target[y]) {
                continue;
            }
            counts[1] += 1;
            if !nonlinear(v, &w, y, &slots) {
                continue;
            }
            counts[2] += 1;
            if w.iter().any(|t| t.contains(&0)) {
                continue;
            }
            verify(&w);
            if !w.iter().any(|b| {
                v.iter()
                    .all(|a| (0..3).filter(|&j| a[j] == b[j]).count() < 2)
            }) {
                continue;
            }
            counts[3] += 1;
            if !coupled(v, &w) {
                continue;
            }
            counts[4] += 1;
            ix.toggle_all(&w);
            let ok = ix.active != [0; 3] && ix.reduction(&w, (1 << w.len()) - 1).is_none();
            ix.toggle_all(&w);
            if !ok {
                continue;
            }
            let both = v
                .iter()
                .zip(&w)
                .filter(|(a, b)| (0..3).filter(|&j| a[j] != b[j]).count() == 2)
                .count();
            let changed = v.iter().zip(&w).filter(|(a, b)| a != b).count();
            let mut permutation: Vec<_> = (0..w.len()).collect();
            permutation.sort_unstable_by_key(|&i| w[i]);
            w.sort_unstable();
            results
                .entry(w)
                .or_insert(((changed, both, y), permutation));
        }
    }
    let mut best: Vec<_> = results.into_iter().collect();
    best.sort_by_key(|(_, (score, _))| std::cmp::Reverse(*score));
    let [attempts, consistent, nonlinear, fresh, coupled] = counts;
    let mut out = vec![
        json!({"source":id,"attempts":attempts,"consistent":consistent,
        "nonlinear":nonlinear,"fresh":fresh,"coupled":coupled,"unique":best.len()}),
    ];
    for (w, ((changed, both, y), permutation)) in best.into_iter().take(4) {
        out.push(
            json!({"source":id,"state":w,"rank":w.len(),"changed":changed,"both":both,
            "axis":y,"parent_index":permutation,"brent":4096,"eligible":true}),
        );
    }
    out
}
pub(crate) fn run(args: Vec<String>) {
    let [seed, tries, path]: [String; 3] = args.try_into().expect("SEED TRIES INPUT.jsonl");
    let seed = seed.parse().unwrap();
    let tries = tries.parse().unwrap();
    let mut starts = Vec::new();
    for line in std::fs::read_to_string(path).unwrap().lines() {
        let mut r: serde_json::Value = serde_json::from_str(line).unwrap();
        if r["eligible"] == true {
            let v: Scheme = serde_json::from_value(r["state"].take()).unwrap();
            assert!((49..=54).contains(&v.len()));
            verify(&v);
            starts.push(v);
        }
    }
    assert!(!starts.is_empty() && tries > 0);
    let workers = std::env::var("RECTA_THREADS")
        .unwrap_or_else(|_| "1".into())
        .parse::<std::num::NonZeroUsize>()
        .unwrap()
        .get();
    let mut seen = BTreeSet::new();
    let mut done = 0;
    ordered(
        0..starts.len(),
        workers,
        |i, ix| search(&starts[i], i, seed, tries, ix),
        |_, rows| {
            for row in rows {
                if row["eligible"] == true && !seen.insert(row["state"].to_string()) {
                    continue;
                }
                println!("{row}");
            }
            done += 1;
        },
    );
    if done != starts.len() {
        std::process::exit(75)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn completion_matches_exhaustive_two_bit_search() {
        // Include dependent columns, zero corrections and inconsistency.
        for y in 0..3 {
            let x = (y + 1) % 3;
            let z = (y + 2) % 3;
            let mut template = [[1; 3]; 2];
            template[1][z] = 3;
            for fixed in [1, 3] {
                template[1][z] = fixed;
                for u in 0..16 {
                    let mut original = template;
                    original[0][y] = u & 3;
                    original[1][y] = u >> 2;
                    let rhs = system(&original, y).1;
                    for p in 0..16 {
                        let mut w = original;
                        w[0][x] = p & 3;
                        w[1][x] = p >> 2;
                        let possible = (0..16).any(|q| {
                            let mut a = w;
                            a[0][y] = q & 3;
                            a[1][y] = q >> 2;
                            let tensor = |t: [Term; 2]| {
                                let mut value = outer(t[0]);
                                add(&mut value, &outer(t[1]));
                                value
                            };
                            tensor(a) == tensor(original)
                        });
                        assert_eq!(complete(&mut w, y, &rhs), possible);
                        if possible {
                            assert_eq!(system(&w, y).1, rhs);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn quadratic_c3_transition() {
        let trace = include_str!("../../../../results/round9/trace.jsonl");
        let v: Scheme = serde_json::from_value(
            trace
                .lines()
                .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
                .filter(|r| r["eligible"] == true)
                .nth(48)
                .unwrap()["state"]
                .take(),
        )
        .unwrap();
        let mut ix = Index::new();
        let rows = search(&v, 48, 1212, 48, &mut ix);
        let row = &rows[1];
        let mut w: Scheme = serde_json::from_value(row["state"].clone()).unwrap();
        let mut aligned = vec![[0; 3]; v.len()];
        for (t, index) in w.iter().zip(row["parent_index"].as_array().unwrap()) {
            aligned[index.as_u64().unwrap() as usize] = *t;
        }
        let mut linear = [0; 64];
        let mut changed = [0; 4];
        for (&a, &b) in v.iter().zip(&aligned) {
            let mut n = 0;
            for l in 0..3 {
                if a[l] != b[l] {
                    let mut delta = a;
                    delta[l] ^= b[l];
                    add(&mut linear, &outer(delta));
                    n += 1
                }
            }
            changed[n] += 1;
        }
        assert_eq!(changed, [11, 37, 4, 0]);
        assert!(pivot(&linear).is_some());
        assert!(coupled(&v, &aligned));
        verify(&w);
        let mut rng = Rng(1212u64.wrapping_add(392u64.wrapping_mul(0xd1342543de82ef95)));
        assert_eq!(rng.pick(404), 188);
        let mut counts = Counts::default();
        mix::Metrics::default().search(
            "rewire",
            &mut ix,
            &mut w,
            &mut rng,
            (100000, 512),
            &mut counts,
        );
        assert_eq!(w.len(), 47);
        verify(&w);
        let reps = catalog(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../results"));
        let hit = equivalent(&w, &reps[0].1, &group()).unwrap();
        println!("C3 transform {hit:04x?}");
    }
    #[test]
    fn quadratic_cli() {
        run(vec![
            "1212".into(),
            "3".into(),
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../results/round10/tangent/cross.jsonl")
                .display()
                .to_string(),
        ]);
    }
}
