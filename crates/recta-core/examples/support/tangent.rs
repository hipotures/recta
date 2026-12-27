//! Tangent space of the binary Brent system, and finite one-leg changes.
use super::super::super::escape::mul;
use super::*;
#[path = "quadratic.rs"]
pub(crate) mod quadratic;

// A row in the space of changes carries three 16-bit masks per term.
type Change = [u64; 64];
type Tensor = [u64; 64];
fn pack(l: usize, x: u16) -> u64 {
    (x as u64) << (16 * l)
}
fn outer([mut a, b, c]: Term) -> Tensor {
    let mut row = [0; 64];
    while a != 0 {
        let i = a.trailing_zeros() as usize;
        a &= a - 1;
        let mut y = b;
        while y != 0 {
            let j = y.trailing_zeros() as usize;
            y &= y - 1;
            row[i * 4 + j / 4] |= (c as u64) << (16 * (j % 4));
        }
    }
    row
}
fn add(a: &mut [u64; 64], b: &[u64; 64]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x ^= y
    }
}
fn pivot(x: &[u64; 64]) -> Option<usize> {
    x.iter()
        .position(|&w| w != 0)
        .map(|p| 64 * p + x[p].trailing_zeros() as usize)
}

// One column per coefficient. Retain the column combinations that
// reduce to zero, including the two infinitesimal scalings per term.
fn kernel(v: &Scheme) -> Vec<Change> {
    let mut basis = vec![None; 4096];
    let mut deps = vec![];
    for (i, t) in v.iter().enumerate() {
        for l in 0..3 {
            for bit in 0..16 {
                let mut a = *t;
                a[l] = 1 << bit;
                let mut row = outer(a);
                let mut d = [0; 64];
                d[i] = pack(l, a[l]);
                loop {
                    let Some(j) = pivot(&row) else {
                        deps.push(d);
                        break;
                    };
                    if let Some((r, f)) = &basis[j] {
                        add(&mut row, r);
                        add(&mut d, f);
                    } else {
                        basis[j] = Some((row, d));
                        break;
                    }
                }
            }
        }
    }
    deps
}

#[derive(Default)]
struct Span(BTreeMap<usize, Change>);
impl Span {
    fn insert(&mut self, mut x: Change) -> bool {
        while let Some(p) = pivot(&x) {
            if let Some(y) = self.0.get(&p) {
                add(&mut x, y)
            } else {
                self.0.insert(p, x);
                return true;
            }
        }
        false
    }
}
fn familiar(v: &Scheme) -> (Span, usize) {
    let mut s = Span::default();
    for (i, t) in v.iter().enumerate() {
        for l in 1..3 {
            let mut d = [0; 64];
            d[i] = pack(0, t[0]) ^ pack(l, t[l]);
            s.insert(d);
        }
    }
    for l in 0..3 {
        let k = (l + 2) % 3;
        for b in 0..16 {
            let mut d = [0; 64];
            for (i, t) in v.iter().enumerate() {
                d[i] = pack(l, mul(1 << b, t[l])) ^ pack(k, mul(t[k], 1 << b));
            }
            s.insert(d);
        }
    }
    let orbit = s.0.len();
    for (i, t) in v.iter().enumerate() {
        for (j, u) in v.iter().enumerate() {
            if i == j {
                continue;
            }
            for l in 0..3 {
                if t[l] == u[l] {
                    let mut d = [0; 64];
                    let a = (l + 1) % 3;
                    let b = (l + 2) % 3;
                    d[i] = pack(a, u[a]);
                    d[j] = pack(b, t[b]);
                    s.insert(d);
                }
            }
        }
    }
    (s, orbit)
}

// Intersect a linear space with the constraints that two legs per
// term are fixed. All mixed and cubic parts of Brent then vanish.
fn restrict(basis: Vec<Change>, slots: &[usize]) -> Vec<Change> {
    constrain(basis, slots.iter().map(|&l| !pack(l, u16::MAX)))
}
fn constrain(mut basis: Vec<Change>, masks: impl Iterator<Item = u64>) -> Vec<Change> {
    for (i, mask) in masks.enumerate() {
        let mut rows = [None; 48];
        basis.retain_mut(|d| {
            while d[i] & mask != 0 {
                let p = (d[i] & mask).trailing_zeros() as usize;
                if let Some(x) = &rows[p] {
                    add(d, x)
                } else {
                    rows[p] = Some(*d);
                    return false;
                }
            }
            true
        });
    }
    basis
}
fn shift(mut v: Scheme, d: &Change) -> Scheme {
    for (t, &x) in v.iter_mut().zip(d) {
        for (l, w) in t.iter_mut().enumerate() {
            *w ^= (x >> (16 * l)) as u16
        }
    }
    v.retain(|t| !t.contains(&0));
    v.sort_unstable();
    verify(&v);
    v
}

// Report direct returns separately. Only nonrigid ranks 49 through
// 54 with no immediate reduction are valid --mix checkpoint inputs.
fn terminal(w: &Scheme) -> Option<usize> {
    let root = std::env::var_os("RECTA_RESULTS")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../results"));
    let mut reps = catalog(&root);
    reps.remove(1);
    let g = group();
    reps.iter()
        .position(|(_, v)| equivalent(w, v, &g).is_some())
}

pub(crate) fn run(args: Vec<String>) {
    assert!(args.len() >= 3, "expected SEED TRIES INPUT...");
    let mut rng = Rng(args[0].parse().unwrap());
    let tries: usize = args[1].parse().unwrap();
    let mut ix = Index::new();
    let mut seen = BTreeSet::new();
    for file in &args[2..] {
        let mut inputs = Vec::<Scheme>::new();
        if file.ends_with(".jsonl") {
            for line in std::fs::read_to_string(file).unwrap().lines() {
                let mut r: serde_json::Value = serde_json::from_str(line).unwrap();
                if r["eligible"] == true {
                    inputs.push(serde_json::from_value(r["state"].take()).unwrap())
                }
            }
        } else {
            inputs.push(read(Path::new(file)))
        }
        assert!(!inputs.is_empty(), "no eligible inputs in {file}");
        for (id, v) in inputs.iter().enumerate() {
            if Path::new(".a2/stop").exists() {
                std::process::exit(75)
            }
            verify(v);
            assert!((47..=54).contains(&v.len()));
            let basis = kernel(v);
            let (mut span, orbit) = familiar(v);
            let known = span.0.len();
            assert!(known <= basis.len());
            let mut outputs = 0;
            let mut ranks = BTreeMap::<usize, usize>::new();
            for _ in 0..tries {
                if span.0.len() == basis.len() {
                    break;
                }
                let slots: Vec<_> = (0..v.len()).map(|_| rng.pick(3)).collect();
                for d in restrict(basis.clone(), &slots) {
                    if !span.insert(d) {
                        continue;
                    }
                    let w = shift(v.clone(), &d);
                    if !seen.insert(w.clone()) {
                        continue;
                    }
                    *ranks.entry(w.len()).or_default() += 1;
                    if w.len() <= 47 {
                        let class = if w.len() == 47 { terminal(&w) } else { None };
                        println!(
                            "{}",
                            json!({"source":id,"trace_terms":w,"rank":w.len(),"brent":4096,"class":class})
                        );
                        if class.is_none() {
                            return;
                        }
                        continue;
                    }
                    if w.len() == 48 {
                        continue;
                    }
                    ix.toggle_all(&w);
                    let ok = ix.active != [0; 3] && ix.reduction(&w, (1 << w.len()) - 1).is_none();
                    ix.toggle_all(&w);
                    if ok {
                        outputs += 1;
                        println!(
                            "{}",
                            json!({"state":w,"eligible":true,"source":id,"rank":w.len(),"brent":4096})
                        );
                    }
                }
            }
            println!(
                "{}",
                json!({"source":id,"file":file,"rank":v.len(),"kernel":basis.len(),"orbit":orbit,"flips":known-orbit,"extra":basis.len()-known,"independent":span.0.len()-known,"distinct_ranks":ranks,"outputs":outputs})
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn vanishes(v: &Scheme, d: &Change) -> bool {
        let mut r = [[0u16; 16]; 16];
        for (&[a, b, c], &w) in v.iter().zip(d) {
            let [da, db, dc] = [0, 16, 32].map(|s| (w >> s) as u16);
            for (i, row) in r.iter_mut().enumerate() {
                for (j, p) in row.iter_mut().enumerate() {
                    if (da >> i & b >> j ^ a >> i & db >> j) & 1 != 0 {
                        *p ^= c
                    }
                    if (a >> i & b >> j) & 1 != 0 {
                        *p ^= dc
                    }
                }
            }
        }
        r == [[0; 16]; 16]
    }
    #[test]
    fn catalog_tangent_dimensions() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../results");
        let mut reps = catalog(&root);
        run(vec![
            "1111".into(),
            "0".into(),
            root.join("round6/C4").display().to_string(),
        ]);
        reps.remove(1);
        for (_, v) in reps {
            let k = kernel(&v);
            let (mut s, orbit) = familiar(&v);
            assert_eq!((k.len(), s.0.len(), orbit), (139, 139, 139));
            assert!(s.0.values().all(|d| vanishes(&v, d)));
            assert!(k.into_iter().all(|d| !s.insert(d)));
        }
    }
    #[test]
    fn tangent_switches_are_exact() {
        let line = include_str!("../../../../results/round9/trace.jsonl")
            .lines()
            .next()
            .unwrap();
        let mut r: serde_json::Value = serde_json::from_str(line).unwrap();
        let v: Scheme = serde_json::from_value(r["state"].take()).unwrap();
        let (mut s, orbit) = familiar(&v);
        let k = kernel(&v);
        assert_eq!((k.len(), orbit, s.0.len()), (247, 153, 213));
        assert!(k.iter().chain(s.0.values()).all(|d| vanishes(&v, d)));
        let mut rng = Rng(1111);
        for _ in 0..16 {
            let slots: Vec<_> = (0..v.len()).map(|_| rng.pick(3)).collect();
            for d in restrict(k.clone(), &slots) {
                assert!(
                    slots
                        .iter()
                        .enumerate()
                        .all(|(i, &l)| d[i] & !pack(l, u16::MAX) == 0)
                );
                verify(&shift(v.clone(), &d));
                s.insert(d);
            }
        }
        assert!(s.0.len() > 213);
    }
}
