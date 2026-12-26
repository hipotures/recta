//! Cache whole-leg lower bounds across coupled transvection paths.
//! Run gl_bounds INPUT DEPTH on either verified rank-47 total-166 seed.
//! Use gl_bounds --round5 DEPTH INPUT... for the sorted frontier replay.
//! Open triples are inconclusive. The output transposition adds 31 XORs.
use recta_core::{algebra::RingKind::F2, bundle::verify_bundle, sat_lns::*};
use std::path::Path;
#[path = "support/gl.rs"]
mod gl;
use gl::{frames, leg, units};
#[derive(Clone, Copy, Default)]
struct Bound {
    cost: usize,
    base: usize,
}
// Formal target labels modulo the available triangles. Each repeated
// pair label different from the first adds at most one dimension.
// hist[r] counts candidates with at least r+1 such differences, so the
// sum of min(hist[r],h) bounds the gain of h distinct helpers.
// Independent helper-pair edges are triangle-free. For h <= 4 a single
// all-helper triangle consumes three pair slots, leaving the same bound
// floor(h*h/4). For larger h just charge one row per unordered pair.
fn bound(
    rows: &[u16],
    u: &[u16],
    index: &mut [u64],
    touched: &mut Vec<u16>,
    gains: &mut [usize],
) -> Bound {
    let mut span = [0u64; 47];
    let mut k = 47;
    let mut add = |mut r: u64| {
        while r != 0 {
            let p = &mut span[r.trailing_zeros() as usize];
            if *p == 0 {
                *p = r;
                k -= 1;
                break;
            }
            r ^= *p;
        }
    };
    let mut d = rows.to_vec();
    let mut base = 47;
    for (i, &x) in rows.iter().enumerate() {
        assert!(x != 0 && index[x as usize] == u64::MAX);
        index[x as usize] = 1 << i;
    }
    for &x in u {
        if index[x as usize] != u64::MAX {
            add(index[x as usize]);
            base -= 1;
        } else {
            d.push(x);
            index[x as usize] = 0;
        }
    }
    for (i, &x) in d.iter().enumerate() {
        for &y in &d[..i] {
            let z = index[(x ^ y) as usize];
            if z != u64::MAX {
                add(z ^ index[x as usize] ^ index[y as usize]);
            }
        }
    }
    for &x in &d {
        let mut v = index[x as usize];
        let mut b = v;
        while b != 0 {
            let i = b.trailing_zeros();
            v ^= span[i as usize];
            b = v & !((2 << i) - 1);
        }
        index[x as usize] = v;
    }
    let mut hist = [0; 64];
    for (i, &x) in d.iter().enumerate() {
        for &y in &d[..i] {
            let v = x ^ y;
            let z = v as usize;
            let r = index[x as usize] ^ index[y as usize];
            if index[z] == u64::MAX {
                index[z] = r;
                touched.push(v);
            } else if index[z] != r {
                hist[gains[z]] += 1;
                gains[z] += 1;
            }
        }
    }
    for v in touched.drain(..).chain(d) {
        index[v as usize] = u64::MAX;
        gains[v as usize] = 0;
    }
    let mut h = 0;
    while hist.iter().map(|&x| x.min(h)).sum::<usize>()
        + (if h <= 4 { h * h / 4 } else { h * (h - 1) / 2 })
        < k
    {
        h += 1;
    }
    Bound {
        cost: base + h,
        base,
    }
}
fn excludes(p: [u16; 16], t: &[u16], q: usize) -> bool {
    let t: Vec<_> = t.iter().copied().map(u64::from).collect();
    let w = Window {
        kept_mask: vec![],
        kept_old_ids: vec![],
        q_rem: q,
        t_rem: t.iter().filter(|&&x| !p.contains(&(x as u16))).count(),
    };
    matches!(
        pre_reduce_window_f2(&w, &[], &p.map(u64::from), 16, &t),
        PreReduceResult::FastUnsat { .. }
    )
}
#[path = "support/project.rs"]
mod project;

struct Seed {
    targets: Vec<Vec<u16>>,
    data: Vec<Bound>,
    upper: Vec<usize>,
    open: Vec<[usize; 3]>,
}
fn round4(path: &str, depth: usize) -> Seed {
    let b = verify_bundle(Path::new(path), F2, Some((4, 4, 4))).unwrap();
    assert_eq!(b.one_shot(), 166);
    let mut open = vec![];
    assert!(depth <= 18);
    let mut fs = frames();
    fs.retain(|f| f.2 <= depth);
    let n = fs.len();
    let mut data = vec![Bound::default(); 3 * n * n];
    let mut index = vec![u64::MAX; 65536];
    let mut gains = vec![0; 65536];
    let mut touched = vec![];
    let targets: Vec<_> = (0..3).map(|l| leg(&b, l).0).collect();
    let mut cached = 0;
    let mut initial = 0;
    for l in 0..3 {
        let cost =
            b.legs[l].stats.add_sub + b.legs[l + 3].stats.add_sub - if l == 2 { 31 } else { 0 };
        for (i, &(a, _, d)) in fs.iter().enumerate() {
            for (j, &(_, b, e)) in fs.iter().enumerate() {
                if d + e > depth {
                    break;
                }
                let p = units(a, b);
                let mut s = bound(&targets[l], &p, &mut index, &mut touched, &mut gains);
                if d + e <= 1
                    && cost > s.cost
                    && cost <= s.base + 6
                    && excludes(p, &targets[l], cost - 1)
                {
                    s.cost = cost;
                    initial += 1;
                }
                cached += 1;
                data[(l * n + i) * n + j] = s;
            }
        }
    }
    println!("cached={cached} initial_refinements={initial}");
    let mut upper = vec![usize::MAX; data.len()];
    for limit in 2..=5 {
        let mut by = vec![0; depth + 1];
        let mut bad = by.clone();
        let mut todo = std::collections::BTreeMap::new();
        for (i, &(_, _, d)) in fs.iter().enumerate() {
            for (j, &(_, _, e)) in fs.iter().enumerate() {
                if d + e > depth {
                    break;
                }
                for (k, &(_, _, f)) in fs.iter().enumerate() {
                    let dep = d + e + f;
                    if dep > depth {
                        break;
                    }
                    by[dep] += 1;
                    let ids = [i * n + j, (n + j) * n + k, (2 * n + k) * n + i];
                    let sum = ids.iter().map(|&id| data[id].cost).sum::<usize>();
                    if sum < 135 {
                        if limit == 5 {
                            open.push([i, j, k]);
                        }
                        if dep <= 2 && limit == 5 {
                            println!("open ({i},{j},{k}) bound={}", sum + 31);
                        }
                        bad[dep] += 1;
                        for id in ids {
                            let s = data[id];
                            todo.entry(id)
                                .and_modify(|q: &mut usize| *q = (*q).max(s.cost + 134 - sum))
                                .or_insert(s.cost + 134 - sum);
                        }
                    }
                }
            }
        }
        println!(
            "frames={by:?} open={bad:?} cache_reuses={}",
            3 * by.iter().sum::<usize>() - cached
        );
        if limit == 5 {
            break;
        }
        let mut count = 0;
        let mut unsat = 0;
        for (id, q) in todo {
            let s = data[id];
            let q = (s.base + limit).min(q).min(upper[id] - 1);
            if s.cost > q {
                continue;
            }
            let l = id / n / n;
            if limit == 4 && fs[id / n % n].2 + fs[id % n].2 > 2 {
                continue;
            }
            let p = units(fs[id / n % n].0, fs[id % n].1);
            count += 1;
            let rejected = if q - s.base == 4 {
                reject_four_by_rank(&p, &targets[l])
            } else {
                excludes(p, &targets[l], q)
            };
            if rejected {
                data[id].cost = q + 1;
                unsat += 1;
            } else if q - s.base < 4 {
                upper[id] = q;
            }
        }
        println!("h<={limit} tried={count} unsat={unsat}");
    }
    Seed {
        data,
        upper,
        open,
        targets,
    }
}

fn ids([i, j, k]: [usize; 3], n: usize) -> [usize; 3] {
    [i * n + j, (n + j) * n + k, (2 * n + k) * n + i]
}

fn sweep(seeds: &mut [Seed], depth: usize) {
    use project::{Outcome, project};
    let fs: Vec<_> = frames().into_iter().take_while(|x| x.2 <= depth).collect();
    let n = fs.len();
    let mut todo = vec![];
    for (index, s) in seeds.iter().enumerate() {
        for &f in &s.open {
            let legs = ids(f, n);
            let sum = 31 + legs.iter().map(|&id| s.data[id].cost).sum::<usize>();
            // With unknown upper costs, order by the smallest unresolved
            // helper budget (gap above mandatory nonunit gates).
            let gap = legs
                .iter()
                .filter(|&&id| s.upper[id] > s.data[id].cost)
                .map(|&id| s.data[id].cost - s.data[id].base)
                .min()
                .unwrap_or(0);
            todo.push((sum, gap, index, f));
        }
    }
    todo.sort_unstable();
    for index in 0..seeds.len() {
        let mut hist = std::collections::BTreeMap::new();
        for &(q, _, i, _) in &todo {
            if index == i {
                *hist.entry(q).or_insert(0) += 1;
            }
        }
        println!("seed={index} initial={hist:?}");
    }
    // Never use a rank survivor as an upper bound. Only exact closure
    // establishes feasibility. Charge each frame to the first decisive pass.
    for (h, exact, limit) in [
        (4, false, 100_000),
        (5, false, 200_000),
        (4, true, 100_000),
        (5, true, 200_000),
        (6, false, 2_500_000),
        (6, true, 2_500_000),
    ] {
        let mut tried = std::collections::BTreeSet::new();
        let mut stats = vec![[0usize; 6]; seeds.len()];
        todo.retain(|&(_, _, index, f)| {
            let s = &mut seeds[index];
            let stat = &mut stats[index];
            let mut legs = ids(f, n);
            let mut sum = 31 + legs.iter().map(|&id| s.data[id].cost).sum::<usize>();
            if sum >= 166 {
                stat[1] += 1;
                return false;
            }
            legs.sort_by_key(|&id| {
                (
                    s.upper[id] - s.data[id].cost,
                    s.data[id].cost - s.data[id].base,
                    id,
                )
            });
            for id in legs {
                let b = s.data[id];
                let q = (b.base + h).min(165 - sum + b.cost).min(s.upper[id] - 1);
                if q < b.cost || !tried.insert((index, id, q)) {
                    continue;
                }
                let l = id / n / n;
                let p = units(fs[id / n % n].0, fs[id % n].1);
                stat[2] += 1;
                match project(&p, &s.targets[l], q - b.base, limit, exact) {
                    Outcome::Excluded => {
                        stat[3] += 1;
                        sum += q + 1 - b.cost;
                        s.data[id].cost = q + 1;
                    }
                    Outcome::Survives(xs) if exact => {
                        s.upper[id] = b.base + xs.len();
                        assert!(s.upper[id] >= b.cost);
                    }
                    Outcome::Survives(_) => {}
                    Outcome::Limit => stat[4] += 1,
                }
                if sum >= 166 {
                    stat[0] += 1;
                    return false;
                }
            }
            stat[5] += 1;
            true
        });
        for (index, [direct, cached, queries, excluded, capped, open]) in
            stats.into_iter().enumerate()
        {
            println!(
                "seed={index} h<={h} exact={exact} direct={direct} cached={cached} queries={queries} excluded={excluded} capped={capped} open={open}"
            );
        }
        if todo.is_empty() {
            break;
        }
    }
    for (i, s) in seeds.iter().enumerate() {
        for &f in &s.open {
            if f.iter().map(|&x| fs[x].2).sum::<usize>() == 2 {
                let by = ids(f, n).map(|id| s.data[id].cost);
                println!(
                    "seed={i} distance-two {f:?} bounds={by:?} total={}",
                    by.iter().sum::<usize>() + 31
                );
            }
        }
    }
    for (q, _, index, f) in todo {
        let s = &seeds[index];
        let by = ids(f, n).map(|id| (s.data[id].base, s.data[id].cost, s.upper[id].min(99)));
        println!("seed={index} remaining {f:?} initial={q} legs={by:?}");
    }
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|x| x == "--round5") {
        assert!(args.len() >= 3, "expected --round5 DEPTH INPUT...");
        let depth = args[1].parse().unwrap();
        let mut seeds: Vec<_> = args[2..].iter().map(|p| round4(p, depth)).collect();
        sweep(&mut seeds, depth);
    } else {
        assert_eq!(args.len(), 2, "expected INPUT DEPTH");
        round4(&args[0], args[1].parse().unwrap());
    }
}
