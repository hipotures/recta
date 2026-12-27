//! --branches INPUT H NODES FIRST COUNT [PARENT] splits by first or second helper.
//! --terminal takes the same arguments and enables the six-slot star bound.
//! --identity INPUT [H NODES] checks the three flattened circuits and optionally
//! tests H helpers for the output transpose with a bounded rank relaxation.
//! --residual INPUT EXACT_NODES RANK_NODES [GROUP] quotients the local survivors.
//! --frontier NODES INPUT [EXACT_NODES] screens the full distance-four ball.
//! --focus NODES INPUT EXACT_NODES rechecks only identity and distance one.
//! --polish INPUT NODES I,J,K ... synthesizes a list of coupled frames.
//! Cache whole-leg lower bounds across coupled transvection paths.
//! Run gl_bounds --catalog DEPTH NODES INPUT... for bounded catalog synthesis.
//! Use --shell5 FIRST COUNT NODES INPUT for a zero-based slice of distance
//! five only. The last line is a JSON summary with the next offset.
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
    matches!(reduce(p, t, q), PreReduceResult::FastUnsat { .. })
}
fn reduce(p: [u16; 16], t: &[u16], q: usize) -> PreReduceResult {
    let t: Vec<_> = t.iter().copied().map(u64::from).collect();
    let w = Window {
        kept_mask: vec![],
        kept_old_ids: vec![],
        q_rem: q,
        t_rem: t.iter().filter(|&&x| !p.contains(&(x as u16))).count(),
    };
    pre_reduce_window_f2(&w, &[], &p.map(u64::from), 16, &t)
}
#[path = "support/project.rs"]
mod project;

struct Seed {
    signals: Vec<(Vec<u16>, Vec<u16>)>,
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
        signals: vec![],
        data,
        upper,
        open,
        targets,
    }
}

fn ids([i, j, k]: [usize; 3], n: usize) -> [usize; 3] {
    [i * n + j, (n + j) * n + k, (2 * n + k) * n + i]
}

fn sweep(seeds: &mut [Seed], depth: usize, cap: Option<usize>) -> usize {
    passes(seeds, depth, cap, false)
}
fn passes(seeds: &mut [Seed], depth: usize, cap: Option<usize>, projection_only: bool) -> usize {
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
    let mut passes = vec![
        (4, false, 100_000),
        (5, false, 200_000),
        (4, true, 100_000),
        (5, true, 200_000),
        (6, false, 2_500_000),
        (6, true, 2_500_000),
    ];
    if let Some(cap) = cap {
        passes = (1..=6).map(|h| (h, false, cap)).collect();
        passes.extend((3..=6).map(|h| (h, true, cap)));
    }
    for (h, exact, limit) in passes {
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
                let outcome = if cap.is_some() && q - b.base <= 2 {
                    match reduce(p, &s.targets[l], q) {
                        PreReduceResult::FastUnsat { .. } => Outcome::Excluded,
                        PreReduceResult::FastSat { full_gates, .. } => {
                            s.upper[id] = full_gates.len();
                            continue;
                        }
                        _ => Outcome::Limit,
                    }
                } else {
                    project(&p, &s.targets[l], q - b.base, limit, exact)
                };
                match outcome {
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
            if projection_only {
                seeds[0].open.clear();
                return 0;
            }
            break;
        }
        if cap.is_some() && h == 6 && !exact {
            if projection_only {
                seeds[0].open = todo.iter().map(|x| x.3).collect();
                return todo.len();
            }
            let parent = parents(&fs);
            let mut tried = std::collections::BTreeSet::new();
            let mut saved = 0;
            for &(_, _, index, f) in &todo {
                let s = &mut seeds[index];
                for (l, id) in ids(f, n).into_iter().enumerate() {
                    if tried.insert((index, id)) {
                        let (cost, improved) = synthesize(s, l, id / n % n, id % n, &fs, &parent);
                        assert!(cost >= s.data[id].cost);
                        s.upper[id] = s.upper[id].min(cost);
                        saved += usize::from(improved);
                    }
                }
            }
            println!(
                "synthesis frames={} exchange_legs={} lns_savings={saved}",
                todo.len(),
                tried.len()
            );
        }
    }
    if cap.is_none() {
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
    }
    if cap.is_some() {
        let mut remaining = 0;
        for (index, s) in seeds.iter().enumerate() {
            let mut by = vec![0; depth + 1];
            let mut best = None;
            let mut bounds = std::collections::BTreeMap::new();
            for &(_, _, i, f) in &todo {
                if i != index {
                    continue;
                }
                let legs = ids(f, n);
                let lb = 31 + legs.iter().map(|&id| s.data[id].cost).sum::<usize>();
                let ub = 31 + legs.iter().map(|&id| s.upper[id]).sum::<usize>();
                assert!(lb <= ub);
                if lb >= 166 {
                    continue;
                }
                *bounds.entry(lb).or_insert(0) += 1;
                remaining += 1;
                by[f.iter().map(|&j| fs[j].2).sum::<usize>()] += 1;
                if best.is_none_or(|x| (ub, f) < x) {
                    best = Some((ub, f));
                }
            }
            println!("seed={index} remaining={by:?} lower={bounds:?} best_attempt={best:?}");
        }
        return remaining;
    }
    let remaining = todo.len();
    for (q, _, index, f) in todo {
        let s = &seeds[index];
        let by = ids(f, n).map(|id| (s.data[id].base, s.data[id].cost, s.upper[id].min(99)));
        println!("seed={index} remaining {f:?} initial={q} legs={by:?}");
    }
    remaining
}

#[path = "support/residual.rs"]
mod residual;
fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args
        .first()
        .is_some_and(|x| x == "--branches" || x == "--terminal")
    {
        let terminal = args[0] == "--terminal";
        assert!((6..=7).contains(&args.len()));
        let parent = args.get(6).map(|p| p.parse().unwrap());
        let b = verify_bundle(Path::new(&args[1]), F2, Some((4, 4, 4))).unwrap();
        assert_eq!((b.rank, b.brent_ok), (47, 4096));
        let t = leg(&b, 2).0;
        let pool = std::array::from_fn::<_, 16, _>(|i| 1u16 << i);
        let [h, budget, first, count] =
            std::array::from_fn(|i| args[i + 2].parse::<usize>().unwrap());
        let (root, _) = project::branch(&pool, &t, h, 2, parent, usize::MAX, terminal);
        assert!(!root.roots.is_empty());
        println!(
            "{}",
            serde_json::json!({"roots":root.roots,"parent":parent,"budget":budget,"h":h})
        );
        for i in first..first.saturating_add(count).min(root.roots.len()) {
            if Path::new(".a2/stop").exists() {
                std::process::exit(75)
            }
            let (r, out) = project::branch(&pool, &t, h, budget, parent, i, terminal);
            assert_eq!(root.roots, r.roots);
            println!(
                "{}",
                serde_json::json!({"index":i,"root":r.roots[i],"nodes":r.nodes,
                "cuts":r.cuts,"depth_limits":r.depth_limits,"outcome":format!("{out:?}")})
            );
        }
        return;
    }
    if args[0] == "--identity" {
        assert!(args.len() == 2 || args.len() == 4);
        let b = verify_bundle(Path::new(&args[1]), F2, Some((4, 4, 4))).unwrap();
        assert_eq!((b.rank, b.brent_ok), (47, 4096));
        let pool = std::array::from_fn::<_, 16, _>(|i| 1u16 << i);
        for i in 0..3 {
            let (t, s, edge) = gl::stages(&b, i);
            let mut have = pool.to_vec();
            let mut helpers = vec![];
            for x in edge.into_iter().chain(s) {
                if have.contains(&x) {
                    continue;
                }
                assert!(have.iter().any(|a| have.contains(&(x ^ a))));
                if !t.contains(&x) {
                    helpers.push(x)
                }
                have.push(x);
            }
            assert!(t.iter().all(|x| have.contains(x)));
            let gates = have.len() - 16;
            println!("leg={i} gates={gates} helpers={helpers:?} targets={t:?}");
            if i == 2 && args.len() == 4 {
                let h = args[2].parse().unwrap();
                let budget = args[3].parse().unwrap();
                let result = project::refine(&pool, &t, h, budget);
                assert!(result != project::Outcome::Excluded || h < helpers.len());
                println!("transpose h={h} budget={budget} {result:?}");
            }
        }
        return;
    }
    if args.first().is_some_and(|x| x == "--residual") {
        assert!(
            (4..=5).contains(&args.len()),
            "--residual INPUT EXACT_NODES RANK_NODES [GROUP]"
        );
        let mut s = catalog(&args[1], 1, None);
        passes(std::slice::from_mut(&mut s), 1, Some(1000), true);
        frontier(&mut s, 2000000, Some(100000), 1);
        residual::screen(
            &mut s,
            args[2].parse().unwrap(),
            args[3].parse().unwrap(),
            args.get(4).map(|x| x.parse().unwrap()),
        );
        return;
    }
    if args.first().is_some_and(|x| x == "--focus") {
        assert_eq!(args.len(), 4, "--focus NODES INPUT EXACT_NODES");
        let mut s = catalog(&args[2], 1, None);
        passes(std::slice::from_mut(&mut s), 1, Some(1000), true);
        frontier(
            &mut s,
            args[1].parse().unwrap(),
            Some(args[3].parse().unwrap()),
            1,
        );
        return;
    }
    if args.first().is_some_and(|x| x == "--polish") {
        assert!(args.len() >= 4, "--polish INPUT NODES I,J,K ...");
        let fs = frames();
        let depth = args[3..]
            .iter()
            .map(|x| {
                x.split(',')
                    .map(|i| fs[i.parse::<usize>().unwrap()].2)
                    .sum::<usize>()
            })
            .max()
            .unwrap();
        let s = catalog(&args[1], depth, None);
        let parent = parents(&fs);
        let mut cache = std::collections::BTreeMap::new();
        for f in &args[3..] {
            let a: [usize; 3] = f
                .split(',')
                .map(|x| x.parse().unwrap())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            let q = [0, 1, 2].map(|l| {
                let (i, j) = (a[l], a[(l + 1) % 3]);
                *cache.entry((l, i, j)).or_insert_with(|| {
                    let (u, gates) = transported(&s, l, i, j, &fs, &parent);
                    polish(&u, &s.targets[l], gates, args[2].parse().unwrap())
                })
            });
            println!(
                "frame={a:?} legs={q:?} joined={}",
                31 + q.iter().sum::<usize>()
            );
        }
        return;
    }
    if args.first().is_some_and(|x| x == "--frontier") {
        assert!(
            (3..=4).contains(&args.len()),
            "--frontier NODES INPUT [EXACT_NODES]"
        );
        let mut s = catalog(&args[2], 4, None);
        passes(std::slice::from_mut(&mut s), 4, Some(1000), true);
        frontier(
            &mut s,
            args[1].parse().unwrap(),
            args.get(3).map(|x| x.parse().unwrap()),
            4,
        );
        return;
    }
    if args.first().is_some_and(|x| x == "--shell5") {
        assert_eq!(args.len(), 5, "expected --shell5 FIRST COUNT NODES INPUT");
        let [first, count, cap] = std::array::from_fn(|i| args[i + 1].parse::<usize>().unwrap());
        assert!(count > 0 && cap > 0);
        let mut summary = serde_json::Value::Null;
        let seed = catalog(
            &args[4],
            5,
            Some((first..first.saturating_add(count), &mut summary)),
        );
        let left = sweep(&mut [seed], 5, Some(cap));
        summary["remaining"] = left.into();
        summary["cap"] = cap.into();
        println!("{summary}");
    } else if args.first().is_some_and(|x| x == "--catalog") {
        assert!(args.len() >= 4, "expected --catalog DEPTH NODES INPUT...");
        let depth = args[1].parse().unwrap();
        let cap = args[2].parse().unwrap();
        assert!(depth <= 4 && cap > 0);
        let mut seeds: Vec<_> = args[3..].iter().map(|p| catalog(p, depth, None)).collect();
        sweep(&mut seeds, depth, Some(cap));
    } else if args.first().is_some_and(|x| x == "--round5") {
        assert!(args.len() >= 3, "expected --round5 DEPTH INPUT...");
        let depth = args[1].parse().unwrap();
        let mut seeds: Vec<_> = args[2..].iter().map(|p| round4(p, depth)).collect();
        sweep(&mut seeds, depth, None);
    } else {
        assert_eq!(args.len(), 2, "expected INPUT DEPTH");
        round4(&args[0], args[1].parse().unwrap());
    }
}

// Construct each required leg once. At depth five visit only the selected
// interval of the outer shell in lexicographic frame order.
fn catalog(
    path: &str,
    depth: usize,
    slice: Option<(std::ops::Range<usize>, &mut serde_json::Value)>,
) -> Seed {
    let b = verify_bundle(Path::new(path), F2, Some((4, 4, 4))).unwrap();
    assert_eq!(
        (b.rank, b.d, b.core_stats.unary_neg + b.cob_stats.unary_neg),
        (47, [16; 3], 0)
    );
    assert!(depth <= 5);
    let fs: Vec<_> = frames().into_iter().take_while(|x| x.2 <= depth).collect();
    let n = fs.len();
    let targets: Vec<_> = (0..3).map(|i| leg(&b, i).0).collect();
    let mut data = vec![Bound::default(); 3 * n * n];
    let mut index = vec![u64::MAX; 65536];
    let mut gains = vec![0; 65536];
    let mut touched = vec![];
    let mut by = vec![0; depth + 1];
    let mut cached = 0;
    let mut open = vec![];
    let mut shell = 0;
    let mut used = vec![false; data.len()];
    for (i, &(_, _, d)) in fs.iter().enumerate() {
        for (j, &(_, _, e)) in fs.iter().enumerate() {
            if d + e > depth {
                break;
            }
            for (k, &(_, _, f)) in fs.iter().enumerate() {
                let dist = d + e + f;
                if dist > depth {
                    break;
                }
                if let Some((range, _)) = &slice {
                    if dist != depth {
                        continue;
                    }
                    for id in ids([i, j, k], n) {
                        used[id] = true;
                    }
                    shell += 1;
                    if !range.contains(&(shell - 1)) {
                        continue;
                    }
                }
                by[dist] += 1;
                let mut sum = 31;
                for (l, id) in ids([i, j, k], n).into_iter().enumerate() {
                    if data[id].base == 0 {
                        let p = units(fs[id / n % n].0, fs[id % n].1);
                        data[id] = bound(&targets[l], &p, &mut index, &mut touched, &mut gains);
                        cached += 1;
                    }
                    sum += data[id].cost;
                }
                if sum < 166 {
                    open.push([i, j, k]);
                }
            }
        }
    }
    let upper = vec![usize::MAX; data.len()];
    let hits = 3 * by.iter().sum::<usize>() - cached;
    if let Some((range, out)) = slice {
        assert!(range.start < shell, "offset past shell of {shell} frames");
        let pairs = used.iter().filter(|&&b| b).count();
        *out = serde_json::json!({"input":path,"distance":depth,"first":range.start,"next":range.end.min(shell),
            "frames":by[depth],"cached":cached,"hits":hits,"initial_open":open.len(),"shell":shell,
            "shell_pairs":pairs,"shell_hits":3*shell-pairs});
    }
    println!(
        "{path} core={:?} basis={:?} total={} Brent=4096/4096 negations=0 frames={by:?} cached={cached} hits={hits} open={}",
        b.core_split,
        b.cob_split,
        b.one_shot(),
        open.len()
    );
    let signals = (0..3)
        .map(|l| {
            let (_, core, boundary) = gl::stages(&b, l);
            (core, boundary)
        })
        .collect();
    Seed {
        data,
        upper,
        targets,
        open,
        signals,
    }
}

// A shortest path to each input frame supplies the intermediate unit
// forms needed to replay the original DAG in the new coordinates.
fn parents(fs: &[(gl::Frame, gl::Frame, usize)]) -> Vec<usize> {
    let ids: std::collections::BTreeMap<_, _> =
        fs.iter().enumerate().map(|(i, f)| (f.0, i)).collect();
    fs.iter()
        .map(|&(a, _, d)| {
            if d == 0 {
                return 0;
            }
            for i in 0..4 {
                for j in 0..4 {
                    if i == j {
                        continue;
                    }
                    let mut x = a;
                    x[i] ^= x[j];
                    x.sort_unstable();
                    if let Some(&k) = ids.get(&x)
                        && fs[k].2 + 1 == d
                    {
                        return k;
                    }
                }
            }
            unreachable!()
        })
        .collect()
}

fn transported(
    s: &Seed,
    l: usize,
    mut i: usize,
    mut j: usize,
    fs: &[(gl::Frame, gl::Frame, usize)],
    parent: &[usize],
) -> ([u16; 16], Vec<(usize, usize)>) {
    let (core, boundary) = &s.signals[l];
    let u = units(fs[i].0, fs[j].1);
    let mut allowed = core.clone();
    allowed.extend(boundary);
    while i + j > 0 {
        if i != 0 {
            i = parent[i];
        } else {
            j = parent[j];
        }
        allowed.extend(units(fs[i].0, fs[j].1));
    }
    let gates = recta_core::basis_exchange::exchange_binary_frame(
        &u,
        core[..16].try_into().unwrap(),
        &s.targets[l],
        &allowed,
    )
    .unwrap();
    (u, gates)
}
// Try a one-helper suffix after freezing a prefix.
fn synthesize(
    s: &Seed,
    l: usize,
    i: usize,
    j: usize,
    fs: &[(gl::Frame, gl::Frame, usize)],
    parent: &[usize],
) -> (usize, bool) {
    let (u, gates) = transported(s, l, i, j, fs, parent);
    let mut vals = u.map(u64::from).to_vec();
    for &(a, b) in &gates {
        vals.push(vals[a] ^ vals[b]);
    }
    let t: Vec<_> = s.targets[l].iter().copied().map(u64::from).collect();
    assert!(t.iter().all(|x| vals.contains(x)));
    let Some(k) = (0..gates.len())
        .rev()
        .filter(|&j| !t.contains(&vals[j + 16]))
        .nth(1)
    else {
        return (gates.len(), false);
    };
    let w = Window {
        kept_mask: vec![],
        kept_old_ids: (0..k).collect(),
        q_rem: gates.len() - 1 - k,
        t_rem: t.iter().filter(|x| !vals[..k + 16].contains(x)).count(),
    };
    if let PreReduceResult::FastSat { full_gates, .. } =
        pre_reduce_window_f2(&w, &gates, &vals, 16, &t)
    {
        vals.truncate(16);
        for &(a, b) in &full_gates {
            vals.push(vals[a] ^ vals[b]);
        }
        assert!(t.iter().all(|x| vals.contains(x)));
        return (full_gates.len(), true);
    }
    (gates.len(), false)
}

fn frontier(s: &mut Seed, cap: usize, exact_cap: Option<usize>, depth: usize) {
    use std::collections::{BTreeMap, BTreeSet};
    let fs: Vec<_> = frames().into_iter().take_while(|x| x.2 <= depth).collect();
    let n = fs.len();
    let pool = |id: usize| units(fs[id / n % n].0, fs[id % n].1);
    let mut todo = std::mem::take(&mut s.open);
    let cost = |data: &[Bound], f| 31 + ids(f, n).map(|id| data[id].cost).iter().sum::<usize>();
    todo.retain(|&f| cost(&s.data, f) < 166);
    let unique = [0, 1, 2].map(|l| {
        todo.iter()
            .map(|&f| {
                let mut p = pool(ids(f, n)[l]);
                p.sort_unstable();
                p
            })
            .collect::<BTreeSet<_>>()
            .len()
    });
    println!(
        "frontier={} unique={unique:?} cap={cap} exact_cap={exact_cap:?}",
        todo.len()
    );
    for (exact, h) in (5..=16)
        .map(|h| (false, h))
        .chain((3..=6).filter(|_| exact_cap.is_some()).map(|h| (true, h)))
    {
        let mut queries = [0; 3];
        let mut excluded = [0; 3];
        let mut limited = [0; 3];
        let mut solved = [0; 3];
        for l in [2, 0, 1] {
            let keys: BTreeSet<_> = todo
                .iter()
                .filter_map(|&f| {
                    let id = ids(f, n)[l];
                    // Concentrate the expensive exact passes on the repeatedly
                    // shared identity legs.
                    if exact && h >= 5 && id % (n * n) != 0 {
                        return None;
                    }
                    let b = s.data[id];
                    let q = b.base + h;
                    (b.cost <= q && q < s.upper[id] && cost(&s.data, f) + q - b.cost <= 165)
                        .then_some(id)
                })
                .collect();
            for id in keys {
                let b = s.data[id];
                let p = pool(id);
                queries[l] += 1;
                let result = if exact {
                    project::project(&p, &s.targets[l], h, exact_cap.unwrap(), true)
                } else {
                    project::structural(
                        &p,
                        &s.targets[l],
                        h,
                        if l == 2 || depth == 4 {
                            cap
                        } else {
                            cap.min(50000)
                        },
                    )
                };
                match result {
                    project::Outcome::Excluded => {
                        s.data[id].cost = b.base + h + 1;
                        excluded[l] += 1;
                    }
                    project::Outcome::Limit => limited[l] += 1,
                    project::Outcome::Survives(xs) if exact => {
                        s.upper[id] = b.base + xs.len();
                        solved[l] += 1;
                    }
                    _ => {}
                }
                assert!(s.upper[id] >= s.data[id].cost);
            }
            todo.retain(|&f| cost(&s.data, f) < 166);
        }
        if queries != [0; 3] {
            println!(
                "exact={exact} h={h} queries={queries:?} excluded={excluded:?} limits={limited:?} solved={solved:?} open={}",
                todo.len()
            );
        }
    }
    let mut hist = BTreeMap::new();
    let mut distances = [0; 5];
    todo.sort_by_key(|&f| (cost(&s.data, f), f));
    for &f in &todo {
        *hist.entry(cost(&s.data, f)).or_insert(0usize) += 1;
        distances[f.iter().map(|&i| fs[i].2).sum::<usize>()] += 1;
    }
    println!(
        "remaining={} layers={distances:?} lower={hist:?}",
        todo.len()
    );
    println!("{}", serde_json::json!({"frames":todo}));
    for &f in todo.iter().take(7) {
        println!(
            "frame={f:?} base_lower={:?}",
            ids(f, n).map(|id| (s.data[id].base, s.data[id].cost))
        );
    }
    s.open = todo;
}

// Search a stratified selection of non-prefix SAT-LNS windows. The
// exact zero-, one- and two-helper solvers also return a reconstruction.
fn polish(u: &[u16; 16], targets: &[u16], mut gates: Vec<(usize, usize)>, nodes: usize) -> usize {
    let t: Vec<_> = targets.iter().copied().map(u64::from).collect();
    let base = targets.iter().filter(|x| !u.contains(x)).count();
    let mut lower = base;
    for h in 0..=6 {
        if base + h >= gates.len() {
            break;
        }
        match project::project(u, targets, h, nodes, true) {
            project::Outcome::Excluded => lower = base + h + 1,
            project::Outcome::Survives(helpers) => {
                // Reconstruct from the closed set by ordinary forward peeling.
                let mut vals = u.to_vec();
                gates.clear();
                while !targets.iter().all(|x| vals.contains(x)) {
                    let (a, b, x) = targets
                        .iter()
                        .chain(&helpers)
                        .find_map(|&x| {
                            if vals.contains(&x) {
                                return None;
                            }
                            vals.iter().enumerate().find_map(|(a, &v)| {
                                vals.iter().position(|&y| y == v ^ x).map(|b| (a, b, x))
                            })
                        })
                        .unwrap();
                    vals.push(x);
                    gates.push((a, b));
                }
                break;
            }
            project::Outcome::Limit => {}
        }
    }
    let mut tried = 0;
    loop {
        let mut vals = u.map(u64::from).to_vec();
        for &(a, b) in &gates {
            vals.push(vals[a] ^ vals[b]);
        }
        assert!(t.iter().all(|v| vals.contains(v)));
        assert!(gates.len() >= lower);
        if gates.len() == lower {
            break;
        }
        let windows = generate_windows(&gates, 16, &t, &vals, gates.len() - 1, 1, 24)
            .into_iter()
            .filter(|w| w.q_rem <= w.t_rem + 2)
            .collect();
        let Some(next) = stratified_sample_windows(windows, 256)
            .into_iter()
            .find_map(|w| {
                tried += 1;
                match pre_reduce_window_f2(&w, &gates, &vals, 16, &t) {
                    PreReduceResult::FastSat { full_gates, .. } => Some(full_gates),
                    _ => None,
                }
            })
        else {
            break;
        };
        assert!(next.len() < gates.len());
        gates = next;
    }
    println!(
        "base={base} lower={lower} windows={tried} gates={}",
        gates.len()
    );
    gates.len()
}
