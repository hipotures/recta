//! Independent GL(2)^3 twists of each inner Strassen product and
//! population restarts within a trial. No state crosses a trial boundary.
use super::super::super::escape::mul;
use super::*;

// A row transvection repeated on the two diagonal 2x2 blocks is
// self-inverse. Multiply one leg on the left and its predecessor on
// the right, acting only on the seven terms of this block product.
fn twist(v: &mut Scheme, rng: &mut Rng, partial: bool) {
    assert_eq!(v.len(), 56);
    let single = if partial {
        Some((rng.pick(8), rng.pick(3)))
    } else {
        None
    };
    for (b, block) in v.chunks_exact_mut(7).enumerate() {
        for axis in 0..3 {
            let code = if let Some(pair) = single {
                if pair != (b, axis) {
                    continue;
                }
                1 + rng.pick(2)
            } else {
                rng.pick(6)
            };
            for j in 0..[0, 1, 1, 2, 2, 3][code] {
                let g = 0x8421 ^ if (code + j) % 2 == 0 { 0x0802 } else { 0x4010 };
                for t in &mut *block {
                    t[axis] = mul(g, t[axis]);
                    let prev = (axis + 2) % 3;
                    t[prev] = mul(t[prev], g);
                }
            }
        }
    }
}

// Infer support from the current values, independent of move history.
// A pure term is confined to blocks (i,j),(j,k),(k,i) for a single
// schoolbook multiplication (i,j,k). All other terms count as mixed.
fn block(t: Term) -> Option<usize> {
    let mut axes = [0; 3];
    for (i, x) in t.into_iter().enumerate() {
        let bit = x.trailing_zeros() as usize;
        let shift = bit & 10;
        if x & !(0x33u16 << shift) != 0 {
            return None;
        }
        axes[i] = shift;
    }
    (0..3)
        .all(|i| (axes[i] & 2) * 4 == (axes[(i + 1) % 3] & 8))
        .then_some((axes[0] >> 3) * 4 + (axes[1] >> 3) * 2 + (axes[2] >> 3))
}

fn score(v: &[Term], (i, j, l): Move) -> i32 {
    let (mut a, mut b) = (v[i], v[j]);
    let old = i32::from(block(a).is_some()) + i32::from(block(b).is_some());
    let x = (l + 1) % 3;
    let y = (l + 2) % 3;
    a[x] ^= b[x];
    b[y] ^= a[y];
    old - i32::from(block(a).is_some()) - i32::from(block(b).is_some())
}

#[derive(Default)]
pub(super) struct Metrics {
    profiles: BTreeMap<usize, BTreeSet<Fingerprint>>,
    first49: Option<Scheme>,
    rigid49: usize,
    mixed49: usize,
    restarts: usize,
    peak: usize,
    cross_flips: usize,
    best_mixed: BTreeMap<usize, usize>,
}

type Elite = (usize, usize, [u32; 3], Scheme);

impl Metrics {
    // Merge in trial order so the sample at rank 49 remains reproducible.
    pub(super) fn merge(&mut self, other: Self) {
        for (rank, profiles) in other.profiles {
            self.profiles.entry(rank).or_default().extend(profiles);
        }
        for (rank, count) in other.best_mixed {
            let peak = self.best_mixed.entry(rank).or_default();
            *peak = (*peak).max(count);
        }
        if self.first49.is_none() {
            self.first49 = other.first49;
        }
        self.rigid49 += other.rigid49;
        self.mixed49 += other.mixed49;
        self.restarts += other.restarts;
        self.peak = self.peak.max(other.peak);
        self.cross_flips += other.cross_flips;
    }

    pub(super) fn report(&self, mode: &str, g: &[(u16, u16)]) {
        let diversity: BTreeMap<_, _> = self.profiles.iter().map(|(r, p)| (r, p.len())).collect();
        let same = self
            .first49
            .as_ref()
            .map(|v| equivalent(v, &strassen(), g).is_some());
        println!(
            "{}",
            json!({"mode":mode,"profiles_at_min":diversity,"rigid_first49":self.rigid49,
            "mixed_first49":self.mixed49,"sample49_equals_square":same,"elite_restarts":self.restarts,
            "peak_mixed":self.peak,"mix_increasing_flips":self.cross_flips,"max_mixed_at_min":self.best_mixed})
        );
    }

    pub(super) fn search(
        &mut self,
        mode: &str,
        index: &mut Index,
        v: &mut Scheme,
        rng: &mut Rng,
        (steps, patience): (usize, usize),
        stats: &mut Counts,
    ) -> usize {
        let guided = mode != "plain";
        if matches!(mode, "twist" | "partial" | "hybrid") {
            twist(v, rng, mode != "twist");
        }
        verify(v);
        let mut elites: Vec<Elite> = vec![];
        let mut best = v.clone();
        let mut prev = None;
        let mut age = 0;
        let mut stale = 0;
        let mut changed = u64::MAX >> (64 - v.len());
        index.toggle_all(v);
        let mut spent = 0;
        while spent < steps {
            let step = spent;
            spent += 1;
            if let Some((mut dep, k)) = index.reduction(v, changed) {
                index.toggle_all(v);
                let x = v[dep.trailing_zeros() as usize][k];
                while dep != 0 {
                    v[dep.trailing_zeros() as usize][k] ^= x;
                    dep &= dep - 1;
                }
                v.retain(|t| !t.contains(&0));
                stats.reductions += 1;
                index.toggle_all(v);
                if v.len() < best.len() {
                    best = v.clone();
                    stale = 0;
                    if best.len() == 49 {
                        verify(v);
                        self.rigid49 += usize::from(index.active == [0; 3]);
                        self.mixed49 += usize::from(v.iter().any(|&t| block(t).is_none()));
                        self.first49.get_or_insert_with(|| v.clone());
                    }
                    if best.len() <= 47 {
                        break;
                    }
                }
            } else {
                stale += 1;
                let rigid = index.active == [0; 3];
                if step % 128 == 0 || rigid {
                    let mixed = v.iter().filter(|&&t| block(t).is_none()).count();
                    self.peak = self.peak.max(mixed);
                    if matches!(mode, "elite" | "hybrid" | "path")
                        && (49..=53).contains(&v.len())
                        && !rigid
                    {
                        let signature = index.active.map(u64::count_ones);
                        if !elites
                            .iter()
                            .any(|(r, m, s, _)| (*r, *m, *s) == (v.len(), mixed, signature))
                        {
                            elites.push((v.len(), mixed, signature, v.clone()));
                            elites.sort_by_key(|(r, m, a, _)| {
                                (*r, std::cmp::Reverse((*m, a.iter().sum::<u32>())))
                            });
                            elites.truncate(12);
                        }
                    }
                }
                let room = best.len() + if guided { 5 } else { 3 };
                if !elites.is_empty() && stale >= patience.saturating_mul(8) {
                    index.toggle_all(v);
                    *v = elites[rng.pick(elites.len())].3.clone();
                    index.toggle_all(v);
                    stale = 0;
                    self.restarts += 1;
                } else if !rigid && (age < patience || v.len() >= room) {
                    let mut m = index.choose(v, prev, rng).unwrap();
                    let mut gain = score(v, m);
                    if guided && rng.pick(4) == 0 {
                        for _ in 0..3 {
                            let other = index.choose(v, prev, rng).unwrap();
                            let s = score(v, other);
                            if s > gain {
                                m = other;
                                gain = s;
                            }
                        }
                    }
                    self.cross_flips += usize::from(gain > 0);
                    index.flip(v, m);
                    prev = Some(m);
                    changed = (1 << m.0) | (1 << m.1);
                    stats.flips += 1;
                    age += 1;
                    continue;
                } else if v.len() >= room {
                    stats.stalls += 1;
                    break;
                } else {
                    // Count each plus as a step. At rigidity use interacting
                    // lifts, forcing the next donor pair to touch the last lift.
                    let burst = if guided && (rigid || stale > patience.saturating_mul(2)) {
                        2 + rng.pick(4)
                    } else {
                        1
                    };
                    let count = burst.min(room - v.len()).min(steps - step);
                    spent += count - 1;
                    index.toggle_all(v);
                    for k in 0..count {
                        let i = if k == 0 {
                            rng.pick(v.len())
                        } else {
                            v.len() - 1
                        };
                        let mut j = rng.pick(v.len());
                        while (0..3).any(|l| v[i][l] == v[j][l])
                            || (guided && block(v[i]).is_some() && block(v[i]) == block(v[j]))
                        {
                            j = (j + 1) % v.len();
                        }
                        plus(v, (i, j, rng.pick(3)), rng.pick(2) == 0);
                        stats.lifts += 1;
                    }
                    index.toggle_all(v);
                }
            }
            age = 0;
            prev = None;
            changed = u64::MAX >> (64 - v.len());
        }
        index.toggle_all(v);
        verify(&best);
        self.profiles
            .entry(best.len())
            .or_default()
            .insert(profile(&best));
        let m = best.iter().filter(|&&t| block(t).is_none()).count();
        let peak = self.best_mixed.entry(best.len()).or_default();
        *peak = (*peak).max(m);
        best.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn block_twists_and_restarts() {
        let mut rng = Rng(42);
        for i in 0..64 {
            let mut s = product(true, false);
            twist(&mut s, &mut rng, i % 2 == 0);
            verify(&s);
            for (j, &t) in s.iter().enumerate() {
                assert_eq!(block(t), Some(j / 7));
            }
        }
        let replay = || {
            let mut s = product(true, false);
            let mut m = Metrics::default();
            let mut stats = Counts::default();
            let r = m.search(
                "elite",
                &mut Index::new(),
                &mut s,
                &mut Rng(808),
                (50000, 512),
                &mut stats,
            );
            verify(&s);
            (s, r, m.restarts, stats.flips)
        };
        let a = replay();
        assert_eq!(a, replay());
        assert!(a.2 > 0);
    }
}
