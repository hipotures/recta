//! Exact reductions on residual XOR windows. All caches are worker-local.
use super::{HashMap, solve_three_helper_u16};

#[derive(Default, Debug, Clone)]
pub struct FrontierStats {
    pub dual_nodes: usize,
    pub dual_rejects: usize,
    pub extended_rejects: usize,
    pub rank_rejects: usize,
    pub h4_hits: usize,
    pub h4_solves: usize,
    pub h5_sat: usize,
    pub h5_unsat: usize,
    pub suffix_hits: usize,
    pub suffix_solves: usize,
    pub h4_sat: usize,
    pub h4_unsat: usize,
    pub backend_windows: usize,
    pub capped: usize,
}

impl FrontierStats {
    pub(super) fn merge(&mut self, other: Self) {
        self.dual_nodes += other.dual_nodes;
        self.dual_rejects += other.dual_rejects;
        self.extended_rejects += other.extended_rejects;
        self.rank_rejects += other.rank_rejects;
        self.h4_hits += other.h4_hits;
        self.h4_solves += other.h4_solves;
        self.h5_sat += other.h5_sat;
        self.h5_unsat += other.h5_unsat;
        self.suffix_hits += other.suffix_hits;
        self.suffix_solves += other.suffix_solves;
        self.h4_sat += other.h4_sat;
        self.h4_unsat += other.h4_unsat;
        self.backend_windows += other.backend_windows;
        self.capped += other.capped;
    }
}

type Gates = Vec<(usize, usize)>;

#[derive(Default)]
pub(super) struct Frontier {
    pub stats: FrontierStats,
    pub(super) projection: super::projection::Projection,
    four: HashMap<(Vec<u16>, Vec<u16>), Option<Gates>>,
    cache: HashMap<(Vec<u16>, Vec<u16>), Option<Gates>>,
}

impl Frontier {
    // Sort coordinates by their incidences in the non-unit pool and targets.
    // The full transformed vectors, never the signatures, determine equality.
    // A coordinate permutation commutes with XOR. Only the original input
    // references need remapping, since gate order is unchanged.
    pub fn cached(&mut self, pool: &[u16], targets: &[u16], four: bool) -> Option<Gates> {
        let mut rows: Vec<_> = pool
            .iter()
            .copied()
            .filter(|x| !x.is_power_of_two())
            .collect();
        rows.sort_unstable();
        let mut goals = targets.to_vec();
        goals.sort_unstable();
        let mut signatures = [0u128; 16];
        for &v in goals.iter().chain(&rows) {
            for (i, s) in signatures.iter_mut().enumerate() {
                *s = (*s << 1) | u128::from((v >> i) & 1);
            }
        }
        let mut order: [usize; 16] = std::array::from_fn(|i| i);
        order.sort_unstable_by_key(|&i| signatures[i]);
        let permute = |x: u16| {
            order
                .iter()
                .enumerate()
                .fold(0, |v, (i, j)| v | ((x >> j) & 1) << i)
        };
        let mut pairs: Vec<_> = pool
            .iter()
            .enumerate()
            .map(|(i, &x)| (permute(x), i))
            .collect();
        pairs.sort_unstable();
        let sorted: Vec<_> = pairs.iter().map(|x| x.0).collect();
        goals.iter_mut().for_each(|v| *v = permute(*v));
        goals.sort_unstable();
        let key = (sorted, goals);
        let cache = if four {
            &mut self.four
        } else {
            &mut self.cache
        };
        if cache.len() >= if four { 4096 } else { 131072 } {
            cache.clear();
        }
        let answer = if let Some(value) = cache.get(&key) {
            if four {
                self.stats.h4_hits += 1;
            } else {
                self.stats.suffix_hits += 1;
            }
            value.clone()
        } else {
            let (p, t) = &key;
            let result = if four {
                self.stats.h4_solves += 1;
                super::solve_four_helper_u16(self, p, t)
            } else {
                self.stats.suffix_solves += 1;
                if self.projection.rejects(p, t) {
                    self.stats.rank_rejects += 1;
                    None
                } else {
                    solve_three_helper_u16(p, t).map(|x| x.0)
                }
            };
            (if four {
                &mut self.four
            } else {
                &mut self.cache
            })
            .insert(key, result.clone());
            result
        };
        let idx = |i: usize| pairs.get(i).map_or(i, |x| x.1);
        Some(
            answer
                .as_ref()?
                .iter()
                .map(|&(i, j)| (idx(i), idx(j)))
                .collect(),
        )
    }

    /// For XP=T, a pruned circuit using s pool wires and q gates transposes
    /// in q+m-s gates. Hence u+d <= q+m for the number u of nonzero columns
    /// and d of distinct columns of weight >= 2. Both are monotone on row
    /// prefixes. Branch on one row's free coefficients at a time.
    pub fn rejects(&mut self, pool: &[u64], targets: &[u64], n: usize, q: usize) -> bool {
        let m = targets.len();
        if m == 0
            || m > 64
            || n > 64
            || pool.len() < n
            || pool.len() - n > 16
            || pool[..n].iter().enumerate().any(|(i, &v)| v != 1 << i)
        {
            return false;
        }
        let mut rows = targets.to_vec();
        rows.sort_unstable_by_key(|x| std::cmp::Reverse(x.count_ones()));
        let mut budget = 1 << 17;
        let rejected = reject_rows(
            &pool[n..],
            &rows,
            &mut [0; 80][..pool.len()],
            q + m,
            &mut budget,
        );
        self.stats.dual_nodes += (1 << 17) - budget;
        if rejected {
            self.stats.dual_rejects += 1;
            self.stats.extended_rejects += usize::from(m * (pool.len() - n) > 16);
        }
        rejected
    }
}

fn reject_rows(
    extra: &[u64],
    rows: &[u64],
    cols: &mut [u64],
    limit: usize,
    budget: &mut usize,
) -> bool {
    let n = cols.len() - extra.len();
    let bit = 1u64 << (rows.len() - 1);
    let mut row = rows[0];
    for a in 0usize..1 << extra.len() {
        // At most 131070 nodes for <=16 free bits with nonempty extra.
        // On larger instances exhaustion is inconclusive, never UNSAT.
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        if a != 0 {
            row ^= extra[a.trailing_zeros() as usize];
        }
        let gray = a ^ (a >> 1);
        let mut cost = 0;
        for i in 0..cols.len() {
            let one = if i < n {
                (row >> i) & 1
            } else {
                ((gray >> (i - n)) & 1) as u64
            };
            // Clear this level and every descendant left by a previous branch.
            cols[i] = (cols[i] & !(bit | (bit - 1))) | (one * bit);
            let col = cols[i];
            if col != 0 {
                cost += 1 + usize::from(!col.is_power_of_two() && !cols[..i].contains(&col));
            }
        }
        if cost <= limit
            && (rows.len() == 1 || !reject_rows(extra, &rows[1..], cols, limit, budget))
        {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::super::*;

    #[test]
    fn tight_dependent_frontiers() {
        for n in 7..=16 {
            // Compress two inputs into one frozen XOR. The target needs
            // six leaves even with that shortcut, hence five more gates.
            for k in 0..n {
                let gates = [(k, (k + 1) % n)];
                let pool = eval_dag_f2(&gates, n);
                let t = (0..7).fold(0, |v, i| v | 1 << ((i + k) % n));
                let mut win = Window {
                    kept_mask: vec![1],
                    kept_old_ids: vec![0],
                    q_rem: 4,
                    t_rem: 1,
                };
                assert!(matches!(
                    pre_reduce_window_f2(&win, &gates, &pool, n, &[t]),
                    PreReduceResult::FastUnsat { .. }
                ));
                win.q_rem = 5;
                let PreReduceResult::FastSat { full_gates, .. } =
                    pre_reduce_window_f2(&win, &gates, &pool, n, &[t])
                else {
                    panic!("missed h4")
                };
                assert_eq!(full_gates.len(), 6);
                let c = build_f2_circuit_from_gates(full_gates, &[t], n).unwrap();
                verify_slp_text(
                    &c.to_slp_string(),
                    &SmsMatrix::from_f2_rows(n, &[t]),
                    RingKind::F2,
                )
                .unwrap();
            }
        }
    }

    #[test]
    fn tight_h5_dependent_pool_and_cached_witness() {
        let mut f = Frontier::default();
        for n in 9..=16 {
            let mut p: Vec<u16> = (0..n).map(|i| 1 << i).collect();
            p.push(3);
            // Eight bits need seven pool leaves. Nine need eight.
            let w = Window {
                kept_mask: vec![1],
                kept_old_ids: vec![0],
                q_rem: 6,
                t_rem: 1,
            };
            let vals = eval_dag_f2(&[(0, 1)], n);
            assert!(matches!(
                pre_reduce_window_f2(&w, &[(0, 1)], &vals, n, &[511]),
                PreReduceResult::FastUnsat { .. }
            ));
            let PreReduceResult::FastSat { full_gates, .. } =
                pre_reduce_window_f2(&w, &[(0, 1)], &vals, n, &[255])
            else {
                panic!("missed h5")
            };
            assert_eq!(full_gates.len(), 7);
            assert!(eval_dag_f2(&full_gates, n).contains(&255));
            p.push(12);
            for _ in 0..p.len() {
                p.rotate_left(1);
                let mut v = p.clone();
                for (i, j) in f.cached(&p, &[255], true).unwrap() {
                    v.push(v[i] ^ v[j]);
                }
                assert!(v.contains(&255));
            }
        }
        assert_eq!(f.stats.h4_solves, 8);
        assert_eq!(f.stats.h4_hits, 108);
    }

    #[test]
    fn cached_suffix_rebinds_wires() {
        let mut f = Frontier::default();
        let mut p = vec![1, 2, 4, 8, 16, 32, 64, 3];
        for _ in 0..p.len() {
            p.rotate_left(1);
            let mut have = p.clone();
            for (i, j) in f.cached(&p, &[63], false).unwrap() {
                have.push(have[i] ^ have[j]);
            }
            assert!(have.contains(&63));
        }
        assert_eq!((f.stats.suffix_solves, f.stats.suffix_hits), (1, 7));
    }

    #[test]
    fn dual_prunes_large_prefix_and_accepts_feasible_rows() {
        let mut f = Frontier::default();
        let mut p = eval_dag_f2(&[], 16);
        p.extend([3, 5, 6, 9, 10, 12]);
        assert!(f.rejects(&p, &[65535, 31, 63], 16, 7));
        assert_eq!(f.stats.extended_rejects, 1);
        assert_eq!(f.stats.dual_nodes, 64);
        assert!(!f.rejects(&p, &[19, 37, 70], 16, 3));
    }

    #[test]
    fn full_lns_installs_h4_witness() {
        let mat = SmsMatrix::from_f2_rows(7, &[63]);
        let text =
            "t0:=i0+i6;\nt1:=t0+i1;\nt2:=t1+i2;\nt3:=t2+i3;\nt4:=t3+i4;\nt5:=t4+i5;\no0:=t5+i6;\n";
        let cfg = SatLnsConfig {
            sat_backend: SatBackendKind::Nodus,
            transpose: false,
            grind: false,
            target_q: Some(5),
            min_q_rem: 5,
            max_q_rem: 5,
            max_windows: 1,
            timeout_ms: 1,
            threads: 1,
            sat_threads: 1,
            max_helpers: Some(4),
            enable_xor: false,
            solver_bin: PathBuf::new(),
            tmp_dir: std::env::temp_dir(),
            dump_cnfs: None,
            telemetry_interval_s: 1.,
        };
        let r = run_sat_lns_f2(&mat, text, &cfg, &AtomicBool::new(false), |_| {}).unwrap();
        assert_eq!((r.frontier.h4_sat, r.frontier.backend_windows), (1, 0));
        assert_eq!((r.initial_out_q, r.best_out_q), (7, 5));
        verify_slp_text(&r.verified_slp, &mat, RingKind::F2).unwrap();
    }
}
