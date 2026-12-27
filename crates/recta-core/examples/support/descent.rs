//! Incremental membership masks. Only two factor values change in a flip.
//! Rebuild after a reduction or a lift, when term indices can change.
use super::*;
use std::collections::BTreeMap;

#[derive(Default)]
struct Index {
    groups: [Vec<u64>; 3],
    active: [u64; 3],
}

fn member(mut mask: u64, rng: &mut Rng) -> usize {
    for _ in 0..rng.pick(mask.count_ones() as usize) {
        mask &= mask - 1;
    }
    mask.trailing_zeros() as usize
}

impl Index {
    fn new() -> Self {
        Self {
            groups: std::array::from_fn(|_| vec![0; 65536]),
            ..Self::default()
        }
    }

    fn toggle(&mut self, l: usize, x: u16, i: usize) {
        let m = &mut self.groups[l][x as usize];
        self.active[l] &= !*m;
        *m ^= 1 << i;
        if m.count_ones() > 1 {
            self.active[l] |= *m;
        }
    }

    fn toggle_all(&mut self, v: &[Term]) {
        for (i, t) in v.iter().enumerate() {
            for (l, &x) in t.iter().enumerate() {
                self.toggle(l, x, i);
            }
        }
    }

    fn reduction(&self, v: &[Term], mut changed: u64) -> Option<(u64, usize)> {
        while changed != 0 {
            let i = changed.trailing_zeros() as usize;
            changed &= changed - 1;
            for l in 0..3 {
                let m = self.groups[l][v[i][l] as usize];
                if m.count_ones() < 2 {
                    continue;
                }
                for k in [(l + 1) % 3, (l + 2) % 3] {
                    if m.count_ones() == 2 {
                        if self.groups[k][v[i][k] as usize] & m == m {
                            return Some((m, 3 - l - k));
                        }
                    } else if let Some(dep) = dependency(v, m, k) {
                        return Some((dep, 3 - l - k));
                    }
                }
            }
        }
        None
    }

    fn choose(&self, v: &[Term], prev: Option<Move>, rng: &mut Rng) -> Option<Move> {
        if self.active == [0; 3] {
            return None;
        }
        // Both directed flips are legal. Skip the involution just used.
        for _ in 0..8 {
            let mut l = rng.pick(3);
            while self.active[l] == 0 {
                l = (l + 1) % 3;
            }
            let i = member(self.active[l], rng);
            let j = member(self.groups[l][v[i][l] as usize] ^ (1 << i), rng);
            if Some((i, j, l)) != prev {
                return Some((i, j, l));
            }
        }
        prev.map(|(i, j, l)| (j, i, l))
    }

    fn flip(&mut self, v: &mut [Term], (i, j, l): Move) {
        for (a, b, k) in [(i, j, (l + 1) % 3), (j, i, (l + 2) % 3)] {
            self.toggle(k, v[a][k], a);
            v[a][k] ^= v[b][k];
            self.toggle(k, v[a][k], a);
        }
    }

    fn trial(
        &mut self,
        v: &mut Scheme,
        rng: &mut Rng,
        steps: usize,
        patience: usize,
        stats: &mut Counts,
    ) -> usize {
        let mut min = v.len();
        let stop = if min == 8 { 7 } else { 47 };
        let mut age = 0;
        let mut prev = None;
        let mut changed = u64::MAX >> (64 - v.len());
        self.toggle_all(v);
        for _ in 0..steps {
            if let Some((mut dep, k)) = self.reduction(v, changed) {
                self.toggle_all(v);
                let x = v[dep.trailing_zeros() as usize][k];
                while dep != 0 {
                    v[dep.trailing_zeros() as usize][k] ^= x;
                    dep &= dep - 1;
                }
                v.retain(|t| !t.contains(&0));
                stats.reductions += 1;
                min = min.min(v.len());
                if min <= stop {
                    return min;
                }
            } else if (age < patience || v.len() >= 64 || v.len() >= min + 3)
                && let Some(m) = self.choose(v, prev, rng)
            {
                self.flip(v, m);
                changed = (1 << m.0) | (1 << m.1);
                prev = Some(m);
                age += 1;
                stats.flips += 1;
                continue;
            } else {
                if v.len() >= 64 || v.len() >= min + 3 {
                    stats.stalls += 1;
                    break;
                }
                let (i, j) = loop {
                    let i = rng.pick(v.len());
                    let j = rng.pick(v.len());
                    if (0..3).all(|l| v[i][l] != v[j][l]) {
                        break (i, j);
                    }
                };
                self.toggle_all(v);
                plus(v, (i, j, rng.pick(3)), rng.pick(2) == 0);
                stats.lifts += 1;
            }
            age = 0;
            prev = None;
            changed = u64::MAX >> (64 - v.len());
            self.toggle_all(v);
        }
        self.toggle_all(v);
        min
    }
}

#[derive(Default)]
struct Counts {
    flips: u64,
    lifts: u64,
    reductions: u64,
    stalls: u64,
}

// Claim trials on demand. A long trial can delay publication but does not
// stall other workers. Bound the reorder buffer by processing one window
// at a time. On interruption publish only the completed contiguous prefix.
fn ordered<T: Send>(
    range: std::ops::Range<usize>,
    workers: usize,
    compute: impl Fn(usize, &mut Index) -> T + Sync,
    mut record: impl FnMut(usize, T),
) {
    let workers = workers.min(range.len());
    let stopped = || Path::new(".a2/stop").exists();
    if workers <= 1 {
        let mut index = Index::new();
        for trial in range {
            if stopped() {
                break;
            }
            record(trial, compute(trial, &mut index));
        }
        return;
    }
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut next = range.start;
    let mut indices: Vec<_> = (0..workers).map(|_| Index::new()).collect();
    while next < range.end && !stopped() {
        let start = next;
        let len = (range.end - start).min(workers.saturating_mul(64));
        let cursor = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            let (tx, rx) = std::sync::mpsc::channel();
            let (compute, cursor) = (&compute, &cursor);
            for index in indices.iter_mut().take(len) {
                let tx = tx.clone();
                scope.spawn(move || {
                    loop {
                        let offset = cursor.fetch_add(1, Ordering::Relaxed);
                        if offset >= len || stopped() {
                            break;
                        }
                        let trial = start + offset;
                        if tx.send((trial, compute(trial, index))).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(tx);
            let mut pending = BTreeMap::new();
            for (trial, result) in rx {
                pending.insert(trial, result);
                while let Some(data) = pending.remove(&next) {
                    record(next, data);
                    next += 1;
                }
            }
        });
        if next != start + len {
            break;
        }
    }
}

pub(crate) fn run(args: Vec<String>) {
    execute(args, false)
}
#[path = "mix.rs"]
mod mix;
pub(crate) fn planes(args: Vec<String>) {
    mix::rewire::starts(args);
}
pub(crate) fn mix(args: Vec<String>) {
    execute(args, true)
}
#[path = "tangent.rs"]
pub(crate) mod tangent;
fn execute(args: Vec<String>, mixing: bool) {
    let mut args = args;
    let mut states = Vec::new();
    let branching = mixing && matches!(args[0].as_str(), "branch" | "novel" | "rewire");
    if branching {
        let text = std::fs::read_to_string(args.remove(1)).unwrap();
        let mut ix = Index::new();
        for line in text.lines() {
            let mut row: serde_json::Value = serde_json::from_str(line).unwrap();
            if row["eligible"] != true {
                continue;
            }
            let v: Scheme = serde_json::from_value(row["state"].take()).unwrap();
            assert!((49..=54).contains(&v.len()));
            verify(&v);
            ix.toggle_all(&v);
            assert!(ix.active != [0; 3] && ix.reduction(&v, u64::MAX >> (64 - v.len())).is_none());
            ix.toggle_all(&v);
            states.push(v);
        }
        assert!(!states.is_empty());
    } else if mixing && matches!(args[0].as_str(), "path" | "trace") {
        let root = args.remove(1);
        for name in ["nearest.json", "AlphaTensor.json"] {
            let text = std::fs::read_to_string(Path::new(&root).join(name)).unwrap();
            let path = super::super::escape::path_states(&text);
            states.extend(path.into_iter().filter(|v| (50..=55).contains(&v.len())));
        }
        assert!(!states.is_empty());
    }
    assert_eq!(
        args.len(),
        6,
        "expected START SEED FIRST TRIALS STEPS PATIENCE"
    );
    let start = match args[0].as_str() {
        "plain" | "guided" | "twist" | "partial" | "elite" | "hybrid" if mixing => {
            product(true, false)
        }
        "path" | "trace" | "branch" | "novel" | "rewire" if mixing => states[0].clone(),
        _ if mixing => panic!("unknown mix mode"),
        "school" | "blocks" => product(true, true),
        "7x8" => product(false, true),
        "8x7" => product(true, false),
        _ => panic!("expected school, blocks, 7x8 or 8x7"),
    };
    verify(&start);
    let [seed, first, trials, steps, patience] =
        std::array::from_fn(|i| args[i + 1].parse::<usize>().unwrap());
    assert!(steps > 0 && patience > 0 && trials > 0);
    if args[0] == "trace" {
        assert_eq!(trials, 1);
    }
    let workers = std::env::var("RECTA_THREADS")
        .map(|s| {
            s.parse::<std::num::NonZeroUsize>()
                .expect("positive RECTA_THREADS")
                .get()
        })
        .unwrap_or(1);
    let mut stats = Counts::default();
    let mut metrics = mix::Metrics::default();
    let mut inputs = BTreeMap::<usize, usize>::new();
    let mut depths = BTreeMap::<usize, usize>::new();
    let root = std::env::var_os("RECTA_RESULTS")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../results"));
    let mut reps = catalog(&root);
    reps.remove(1); // 166b belongs to C3.
    let g = group();
    let mut seen = BTreeMap::new();
    let mut hits = vec![0usize; 5];
    let mut next = first;
    let mut origins = BTreeMap::<usize, [usize; 7]>::new();
    let compute = |trial: usize, index: &mut Index| {
        let mut stats = Counts::default();
        let mut metrics = mix::Metrics::default();
        let mut rng =
            Rng((seed as u64).wrapping_add((trial as u64).wrapping_mul(0xd1342543de82ef95)));
        let source = if states.is_empty() {
            0
        } else {
            rng.pick(states.len())
        };
        let mut v = if states.is_empty() {
            start.clone()
        } else {
            states[source].clone()
        };
        let input = v.len();
        let mut left = steps;
        if args[0] == "blocks" {
            // In school order each contiguous octet is an embedded 2x2 product.
            // Descend locally before allowing cross-block moves.
            v.clear();
            for octet in start.chunks_exact(8) {
                let mut part = octet.to_vec();
                let budget = left.min(patience);
                let before = stats.flips + stats.reductions + stats.lifts;
                index.trial(&mut part, &mut rng, budget, patience, &mut stats);
                let used = (stats.flips + stats.reductions + stats.lifts - before) as usize;
                left -= used;
                v.extend(part);
            }
        }
        let min = if mixing {
            metrics.search(
                &args[0],
                index,
                &mut v,
                &mut rng,
                (left, patience),
                &mut stats,
            )
        } else {
            index.trial(&mut v, &mut rng, left, patience, &mut stats)
        };
        verify(&v);
        (source, input, min, v, stats, metrics)
    };
    ordered(
        first..first.checked_add(trials).unwrap(),
        workers,
        compute,
        |trial, (source, input, min, mut v, counts, sample)| {
            stats.flips += counts.flips;
            stats.reductions += counts.reductions;
            stats.lifts += counts.lifts;
            stats.stalls += counts.stalls;
            metrics.merge(sample);
            *inputs.entry(input).or_default() += 1;
            *depths.entry(min).or_default() += 1;
            if branching {
                origins.entry(source).or_default()[0] += 1;
            }
            if min <= 47 {
                assert_eq!(min, 47, "shorter verified trace at trial {trial}: {v:?}");
                v.sort_unstable();
                let id = *seen.entry(v.clone()).or_insert_with(|| {
                    let p = profile(&v);
                    let weights = [0, 1, 2].map(|l| {
                        let mut w = [0; 17];
                        for t in &v {
                            w[t[l].count_ones() as usize] += 1;
                        }
                        w
                    });
                    let id = reps
                        .iter()
                        .position(|(q, u)| p == *q && equivalent(&v, u, &g).is_some())
                        .unwrap_or_else(|| {
                            assert!(reps.iter().all(|(_, u)| equivalent(&v, u, &g).is_none()));
                            reps.push((p, v.clone()));
                            hits.push(0);
                            println!("{}", json!({"trial":trial,"trace_terms":v}));
                            reps.len() - 1
                        });
                    println!(
                        "{}",
                        json!({"trial":trial,"class":id,"profile":p,"weights":weights,"brent":4096})
                    );
                    id
                });
                hits[id] += 1;
                if branching {
                    origins.entry(source).or_default()[(id + 1).min(6)] += 1;
                }
                if args[0] == "trace" {
                    println!("{}", json!({"terminal":v,"class":id,"flips":stats.flips}));
                }
            }
            next = trial + 1;
        },
    );
    if branching {
        println!("{}", json!({"origins":origins}));
        for (gap, v) in metrics.archive.values() {
            verify(v);
            println!("{}", json!({"eligible":true,"gap":gap,"state":v}));
        }
    }
    if mixing {
        metrics.report(&args[0], &g);
    }
    println!(
        "{}",
        json!({"start":args[0],"rank":if states.is_empty(){json!(start.len())}else{json!(inputs)},"seed":seed,"first":first,"next":next,
        "trials":next-first,"steps":steps,"patience":patience,"flips":stats.flips,"reductions":stats.reductions,
        "lifts":stats.lifts,"stalls":stats.stalls,"minima":depths,"hits47":hits.iter().sum::<usize>(),
        "by_class":hits,"distinct47":seen.len(),"new_classes":reps.len()-5})
    );
    if next - first < trials {
        std::process::exit(75);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ordered_descent_matches_serial() {
        let replay = |workers| {
            let mut out = vec![];
            ordered(
                73..92,
                workers,
                |trial, index| {
                    let mut v = product(true, false);
                    let mut stats = Counts::default();
                    let rank = index.trial(&mut v, &mut Rng(trial as u64), 1000, 64, &mut stats);
                    verify(&v);
                    (rank, stats.flips, v)
                },
                |id, data| out.push((id, data)),
            );
            out
        };
        let reference = replay(1);
        assert_eq!(reference.len(), 19);
        assert_eq!(reference, replay(6));
    }
    #[test]
    fn ordered_descent_multiple_windows() {
        let mut log = vec![];
        let range = usize::MAX - 391..usize::MAX;
        ordered(
            range.clone(),
            3,
            |i, _| i,
            |i, j| {
                assert_eq!(i, j);
                log.push(i);
            },
        );
        assert!(log.into_iter().eq(range));
    }
    #[test]
    fn descent_replay() {
        mix(["elite", "801", "0", "2", "5000", "64"]
            .map(String::from)
            .to_vec());
        run(["blocks", "707", "0", "2", "20000", "128"]
            .map(String::from)
            .to_vec());
        let mut index = Index::new();
        for (a, b, n) in [(true, true, 64), (true, false, 56), (false, true, 56)] {
            let start = product(a, b);
            verify(&start);
            assert_eq!(start.len(), n);
            let mut stats = Counts::default();
            let mut v = start.clone();
            index.trial(&mut v, &mut Rng(123), 10000, 64, &mut stats);
            verify(&v);
            assert!(stats.flips > 0);
            if n == 56 {
                assert!(stats.reductions > 0);
            }
            let mut replay = start;
            index.trial(&mut replay, &mut Rng(123), 10000, 64, &mut stats);
            assert_eq!(v, replay);
        }
    }
}
