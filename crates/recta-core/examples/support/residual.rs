//! Quotient linear maps by input and output wire permutations. Row
//! weights only prune the search. Accept only equality of all 47 rows.
use super::{Seed, frames, ids, project, units};
use std::collections::{BTreeMap, BTreeSet};

fn coordinates(pool: [u16; 16], targets: &[u16]) -> Vec<u16> {
    let mut basis = [(0u16, 0u16); 16];
    for (i, mut x) in pool.into_iter().enumerate() {
        let mut y = 1 << i;
        loop {
            let p = &mut basis[x.trailing_zeros() as usize];
            if p.0 == 0 {
                *p = (x, y);
                break;
            }
            x ^= p.0;
            y ^= p.1;
        }
    }
    let mut out: Vec<_> = targets
        .iter()
        .map(|&x| {
            let (mut v, mut w) = (x, 0);
            while v != 0 {
                let (a, b) = basis[v.trailing_zeros() as usize];
                v ^= a;
                w ^= b;
            }
            w
        })
        .collect();
    out.sort_unstable();
    out
}

fn equivalent(a: &[u16], b: &[u16]) -> bool {
    let signatures = |rows: &[u16]| {
        std::array::from_fn::<_, 16, _>(|i| {
            let mut counts = [0usize; 17];
            for &v in rows {
                if v >> i & 1 == 1 {
                    counts[v.count_ones() as usize] += 1;
                }
            }
            counts
        })
    };
    let (left, right) = (signatures(a), signatures(b));
    let choices: [u16; 16] = left.map(|r| {
        right
            .iter()
            .enumerate()
            .fold(0, |m, (j, s)| m | ((r == *s) as u16) << j)
    });
    if choices.contains(&0) {
        return false;
    }
    fn visit(a: &[u16], b: &[u16], choices: &[u16; 16], mask: u16, mapping: &mut Vec<u16>) -> bool {
        if mapping.len() == 16 {
            return true;
        }
        let mut options = choices[mapping.len()] & !mask;
        while options != 0 {
            let bit = options & options.wrapping_neg();
            options ^= bit;
            mapping.push(bit);
            let mut x: Vec<_> = a
                .iter()
                .map(|&v| {
                    mapping
                        .iter()
                        .enumerate()
                        .fold(0, |s, (i, r)| s | ((v >> i & 1) * r))
                })
                .collect();
            let mut y: Vec<_> = b.iter().map(|&v| v & (mask | bit)).collect();
            x.sort_unstable();
            y.sort_unstable();
            if x == y && visit(a, b, choices, mask | bit, mapping) {
                return true;
            }
            mapping.pop();
        }
        false
    }
    visit(a, b, &choices, 0, &mut vec![])
}

pub(super) fn screen(s: &mut Seed, exact_cap: usize, rank_cap: usize, only: Option<usize>) {
    let fs: Vec<_> = frames().into_iter().take_while(|x| x.2 <= 1).collect();
    let n = fs.len();
    let unit = std::array::from_fn::<_, 16, _>(|i| 1u16 << i);
    let mut groups = Vec::<(Vec<u16>, Vec<usize>)>::new();
    let mut id_group = BTreeMap::new();
    for id in s
        .open
        .iter()
        .flat_map(|&f| ids(f, n))
        .collect::<BTreeSet<_>>()
    {
        let p = units(fs[id / n % n].0, fs[id % n].1);
        let x = coordinates(p, &s.targets[id / n / n]);
        let g = groups
            .iter()
            .position(|(r, _)| equivalent(&x, r))
            .unwrap_or_else(|| {
                groups.push((x, vec![]));
                groups.len() - 1
            });
        groups[g].1.push(id);
        id_group.insert(id, g);
    }
    println!(
        "frames={} maps={} orbits={}",
        s.open.len(),
        id_group.len(),
        groups.len()
    );
    for (g, (x, keys)) in groups.iter().enumerate() {
        let base = x.iter().filter(|v| !unit.contains(v)).count();
        let mut q = keys.iter().map(|&id| s.data[id].cost).max().unwrap();
        let mut upper = keys.iter().map(|&id| s.upper[id]).min().unwrap();
        println!("group={g} maps={keys:?} base={base} lower={q}");
        if only.is_none_or(|i| i == g) {
            while q < upper
                && s.open.iter().any(|&f| {
                    let a = ids(f, n);
                    a.iter().any(|i| id_group[i] == g)
                        && 31
                            + a.iter()
                                .map(|i| if id_group[i] == g { q } else { s.data[*i].cost })
                                .sum::<usize>()
                            < 166
                })
            {
                let h = q - base;
                let cap = if h <= 6 { exact_cap } else { rank_cap };
                let res = project::refine(&unit, x, h, cap);
                println!("group={g} h={h} nodes={cap} {res:?}");
                match res {
                    project::Outcome::Excluded => q += 1,
                    project::Outcome::Survives(helpers) if h <= 6 => {
                        upper = base + helpers.len();
                        break;
                    }
                    _ => break,
                }
            }
        }
        assert!(q <= upper);
        for &id in keys {
            s.data[id].cost = q;
            s.upper[id] = upper;
        }
    }
    let mut by = BTreeMap::new();
    for &f in &s.open {
        let a = ids(f, n);
        let costs = a.map(|id| s.data[id].cost);
        let lb = 31 + costs.iter().sum::<usize>();
        println!(
            "frame={f:?} groups={:?} legs={costs:?} lower={lb}",
            a.map(|id| id_group[&id])
        );
        *by.entry(lb).or_insert(0usize) += 1;
    }
    println!(
        "remaining={} histogram={by:?}",
        by.range(..166).map(|(_, n)| n).sum::<usize>()
    );
}
