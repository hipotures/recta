//! Boyar-Peralta randomized XOR-SLP synthesis (exact `2^n_in` distance table for `n_in <= 16`)
//! plus portable greedy-intersection fallback for arbitrary `n_in`.

use crate::backend::{KernelBounds, ResourceLimitNotice};
use crate::circuit::F2Circuit;
use crate::format::SmsMatrix;
use crate::rng::Rng;
use crate::topology::{PinMode, pin_current_thread, worker_pin_list};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

#[derive(Clone, Debug)]
pub struct BpConfig {
    pub runs: usize,
    pub slack: u8,
    pub prob: f64,
    pub seed: u64,
    pub threads: usize,
    pub pin: PinMode,
}

impl Default for BpConfig {
    fn default() -> Self {
        Self {
            runs: 64,
            slack: 1,
            prob: 0.4,
            seed: 42,
            threads: 1,
            pin: PinMode::Off,
        }
    }
}

/// Update exact XOR distance table in place after adding signal `s`.
/// Portable scalar implementation (vectorized AVX-512 path lives in `simd.rs` in Phase 2).
#[inline]
pub fn update_dist_inplace_portable(dist: &mut [u8], s: usize) {
    debug_assert!(s != 0 && s < dist.len());
    let msb = 1usize << (usize::BITS - 1 - s.leading_zeros());
    let n = dist.len();
    let mut v = 0usize;
    while v < n {
        let block_end = (v | (msb - 1)) + 1;
        for u in v..block_end {
            let w = u ^ s;
            let a = dist[u];
            let b = dist[w];
            let nb = b.saturating_add(1);
            let na = a.saturating_add(1);
            if nb < a {
                dist[u] = nb;
            }
            if na < b {
                dist[w] = na;
            }
        }
        v = block_end + msb;
    }
}

pub fn bp_once_f2(n_in: usize, targets: &[u64], cfg: &BpConfig, rng: &mut Rng) -> F2Circuit {
    assert!(
        n_in <= KernelBounds::BP_F2_EXACT_MAX_INPUTS,
        "exact BP distance table requires n_in <= {}",
        KernelBounds::BP_F2_EXACT_MAX_INPUTS
    );
    let tbl_len = 1usize << n_in;
    let mut dist = vec![0u8; tbl_len];
    for (v, d) in dist.iter_mut().enumerate().skip(1) {
        *d = (v.count_ones() as u8).saturating_sub(1);
    }
    let mut base: Vec<u16> = (0..n_in).map(|i| 1u16 << i).collect();
    let mut gates: Vec<(usize, usize)> = Vec::new();
    let mut sig_idx: HashMap<u16, usize> = HashMap::with_capacity(n_in + 64);
    for (i, &b) in base.iter().enumerate() {
        sig_idx.insert(b, i);
    }

    let mut rem_targets: Vec<u16> = Vec::new();
    let mut seen_t: HashSet<u16> = HashSet::new();
    for &t in targets {
        let t16 = t as u16;
        if t16 != 0 && !sig_idx.contains_key(&t16) && seen_t.insert(t16) {
            rem_targets.push(t16);
        }
    }

    let mut tdist: Vec<u8> = rem_targets.iter().map(|&t| dist[t as usize]).collect();

    while !rem_targets.is_empty() {
        if let Some(pos) = tdist.iter().position(|&d| d == 1) {
            let t = rem_targets[pos];
            let mut found = None;
            for (i, &bi) in base.iter().enumerate() {
                let need = t ^ bi;
                if let Some(&j) = sig_idx.get(&need)
                    && i != j
                {
                    found = Some((i, j));
                    break;
                }
            }
            let (i, j) = found.expect("distance 1 target must be a pair sum");
            let new_idx = base.len();
            base.push(t);
            gates.push((i, j));
            sig_idx.insert(t, new_idx);
            update_dist_inplace_portable(&mut dist, t as usize);
            rem_targets.swap_remove(pos);
            tdist.swap_remove(pos);
            for (k, &rt) in rem_targets.iter().enumerate() {
                tdist[k] = dist[rt as usize];
            }
            continue;
        }

        let cur_sum: usize = tdist.iter().map(|&d| d as usize).sum();
        let mut best_sum = usize::MAX;
        let mut best_sq = 0usize;
        let mut best_pair = (0usize, 1usize, 0u16);
        let mut candidates: Vec<(usize, usize, usize, u16)> = Vec::new();
        let use_rand = cfg.slack > 0 && cfg.prob > 0.0 && rng.gen_bool(cfg.prob);
        let mut seen_cand: HashSet<u16> = HashSet::with_capacity(base.len() * 4);

        for i in 0..base.len() {
            for j in (i + 1)..base.len() {
                let s = base[i] ^ base[j];
                if s == 0 || sig_idx.contains_key(&s) || !seen_cand.insert(s) {
                    continue;
                }
                let mut nsum = 0usize;
                let mut nsq = 0usize;
                let su = s as usize;
                for k in 0..rem_targets.len() {
                    let old_d = tdist[k];
                    let alt_d = dist[(rem_targets[k] as usize) ^ su].saturating_add(1);
                    let nd = old_d.min(alt_d) as usize;
                    nsum += nd;
                    nsq += nd * nd;
                }
                if nsum >= cur_sum {
                    continue;
                }
                if use_rand {
                    if nsum <= best_sum.saturating_add(cfg.slack as usize) {
                        candidates.push((nsum, i, j, s));
                    }
                    if nsum < best_sum {
                        best_sum = nsum;
                        best_pair = (i, j, s);
                    }
                } else if nsum < best_sum || (nsum == best_sum && nsq > best_sq) {
                    best_sum = nsum;
                    best_sq = nsq;
                    best_pair = (i, j, s);
                }
            }
        }

        let (i, j, s) = if use_rand && !candidates.is_empty() {
            let cutoff = best_sum + cfg.slack as usize;
            let good: Vec<_> = candidates.into_iter().filter(|c| c.0 <= cutoff).collect();
            let pick = &good[rng.gen_range_usize(good.len())];
            (pick.1, pick.2, pick.3)
        } else if best_sum < usize::MAX {
            best_pair
        } else {
            let pos = tdist
                .iter()
                .enumerate()
                .max_by_key(|&(_, &d)| d)
                .unwrap()
                .0;
            let t = rem_targets[pos];
            let mut bits = Vec::new();
            for b in 0..n_in {
                if (t >> b) & 1 == 1 {
                    bits.push(b);
                }
            }
            let s = base[bits[0]] ^ base[bits[1]];
            (bits[0], bits[1], s)
        };

        let new_idx = base.len();
        base.push(s);
        gates.push((i, j));
        sig_idx.insert(s, new_idx);
        update_dist_inplace_portable(&mut dist, s as usize);
        let mut k = 0;
        while k < rem_targets.len() {
            if rem_targets[k] == s {
                rem_targets.swap_remove(k);
                tdist.swap_remove(k);
            } else {
                tdist[k] = dist[rem_targets[k] as usize];
                k += 1;
            }
        }
    }

    let outputs = targets
        .iter()
        .map(|&t| if t == 0 { None } else { Some(sig_idx[&(t as u16)]) })
        .collect();
    F2Circuit { n_in, gates, outputs }.prune()
}

pub fn bp_optimize_f2(n_in: usize, targets: &[u64], cfg: &BpConfig) -> F2Circuit {
    if n_in > KernelBounds::BP_F2_EXACT_MAX_INPUTS {
        return greedy_xor_f2(n_in, targets, cfg.runs, cfg.seed);
    }
    let threads = cfg.threads.max(1).min(cfg.runs.max(1));
    let runs = cfg.runs.max(1);
    let next = AtomicUsize::new(0);
    let pins = worker_pin_list(cfg.pin, threads, 1usize << n_in);
    let results: Vec<F2Circuit> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let next = &next;
            let pin_cpu = pins[tid];
            handles.push(scope.spawn(move || {
                if let Some(cpu) = pin_cpu {
                    pin_current_thread(cpu);
                }
                let mut best: Option<F2Circuit> = None;
                loop {
                    let id = next.fetch_add(1, Ordering::Relaxed);
                    if id >= runs {
                        break;
                    }
                    let mut rng = Rng::stream(cfg.seed, tid as u64, id as u64);
                    let run_cfg = if id == 0 {
                        BpConfig { runs: 1, slack: 0, prob: 0.0, ..*cfg }
                    } else {
                        BpConfig { runs: 1, ..*cfg }
                    };
                    let c = bp_once_f2(n_in, targets, &run_cfg, &mut rng);
                    if best.as_ref().is_none_or(|b| c.gate_count() < b.gate_count()) {
                        best = Some(c);
                    }
                }
                best
            }));
        }
        handles
            .into_iter()
            .filter_map(|h| h.join().unwrap())
            .collect()
    });
    results.into_iter().min_by_key(F2Circuit::gate_count).unwrap()
}

/// Fast greedy-intersection XOR-SLP optimizer for `n_in <= 64`.
pub fn greedy_xor_f2(n_in: usize, targets: &[u64], runs: usize, seed: u64) -> F2Circuit {
    let mut best: Option<F2Circuit> = None;
    for run in 0..runs.max(1) {
        let mut rng = Rng::stream(seed, 0, run as u64);
        let mut gates: Vec<(usize, usize)> = Vec::new();
        let mut uniq: Vec<u64> = Vec::new();
        let mut uniq_map: HashMap<u64, usize> = HashMap::new();
        for &t in targets {
            if t != 0 && !uniq_map.contains_key(&t) {
                let id = uniq.len();
                uniq_map.insert(t, id);
                uniq.push(t);
            }
        }
        // Represent each target as a bitmask over active signals (`Vec<bool>` when > 128 signals).
        let mut cur: Vec<Vec<usize>> = uniq
            .iter()
            .map(|&t| {
                let mut v = Vec::new();
                let mut tmp = t;
                while tmp != 0 {
                    let b = tmp.trailing_zeros() as usize;
                    v.push(b);
                    tmp &= tmp - 1;
                }
                v
            })
            .collect();
        let mut sig_val: Vec<u64> = (0..n_in).map(|i| 1u64 << i).collect();
        let mut sig_map: HashMap<u64, usize> = HashMap::new();
        for (i, &v) in sig_val.iter().enumerate() {
            sig_map.insert(v, i);
        }

        let mut counts: HashMap<(usize, usize), usize> = HashMap::new();
        while cur.iter().any(|v| v.len() > 1) {
            counts.clear();
            for v in &cur {
                if v.len() <= 1 {
                    continue;
                }
                for i in 0..v.len() {
                    for j in (i + 1)..v.len() {
                        let a = v[i];
                        let b = v[j];
                        let key = if a < b { (a, b) } else { (b, a) };
                        *counts.entry(key).or_insert(0) += 1;
                    }
                }
            }
            let max_c = counts.values().copied().max().unwrap_or(1);
            let top: Vec<(usize, usize)> = counts
                .iter()
                .filter(|&(_, &c)| c == max_c || (run > 0 && c + 1 >= max_c && max_c > 2))
                .map(|(&p, _)| p)
                .collect();
            let (a, b) = if run == 0 {
                top[0]
            } else {
                top[rng.gen_range_usize(top.len())]
            };
            let new_val = sig_val[a] ^ sig_val[b];
            let new_id = if let Some(&ex) = sig_map.get(&new_val) {
                ex
            } else {
                let id = sig_val.len();
                gates.push((a, b));
                sig_val.push(new_val);
                sig_map.insert(new_val, id);
                id
            };
            for v in &mut cur {
                if let (Some(pa), Some(pb)) = (
                    v.iter().position(|&x| x == a),
                    v.iter().position(|&x| x == b),
                ) {
                    if pa > pb {
                        v.swap_remove(pa);
                        v.swap_remove(pb);
                    } else {
                        v.swap_remove(pb);
                        v.swap_remove(pa);
                    }
                    if let Some(pn) = v.iter().position(|&x| x == new_id) {
                        v.swap_remove(pn);
                    } else {
                        v.push(new_id);
                    }
                }
            }
        }
        let outputs: Vec<Option<usize>> = targets
            .iter()
            .map(|&t| if t == 0 { None } else { sig_map.get(&t).copied() })
            .collect();
        let circ = F2Circuit { n_in, gates, outputs }.prune();
        if best.as_ref().is_none_or(|b| circ.gate_count() < b.gate_count()) {
            best = Some(circ);
        }
    }
    best.expect("greedy_xor_f2 must produce a valid circuit")
}

/// General portable XOR-SLP synthesizer for arbitrary dimensions (`n_in` may exceed 64).
pub fn synthesize_f2_matrix(mat: &SmsMatrix, cfg: &BpConfig) -> (F2Circuit, Option<ResourceLimitNotice>) {
    if mat.cols <= KernelBounds::BP_F2_EXACT_MAX_INPUTS {
        let rows = mat.to_f2_rows().expect("F2 matrix conversion");
        return (bp_optimize_f2(mat.cols, &rows, cfg), None);
    }
    if mat.cols <= 64 {
        let rows = mat.to_f2_rows().expect("F2 matrix conversion");
        let notice = ResourceLimitNotice {
            kernel: "bp_f2_exact_dist_table",
            reason: format!(
                "n_in={} exceeds exact 2^16 distance-table limit ({})",
                mat.cols,
                KernelBounds::BP_F2_EXACT_MAX_INPUTS
            ),
            fallback: "using portable greedy-XOR intersection solver",
        };
        return (greedy_xor_f2(mat.cols, &rows, cfg.runs, cfg.seed), Some(notice));
    }
    // Wide arbitrary-dimension portable greedy XOR synthesizer.
    let notice = ResourceLimitNotice {
        kernel: "bp_f2_u64_bitmask",
        reason: format!("n_in={} exceeds 64-bit word limit", mat.cols),
        fallback: "using general portable wide-vector greedy-XOR solver",
    };
    let rows = mat.to_f2_wide_rows().expect("F2 wide matrix conversion");
    (greedy_xor_f2_wide(mat.cols, &rows, cfg.runs, cfg.seed), Some(notice))
}

pub fn greedy_xor_f2_wide(n_in: usize, targets: &[Vec<u64>], runs: usize, seed: u64) -> F2Circuit {
    let words = n_in.div_ceil(64);
    let zero = vec![0u64; words];
    let mut best: Option<F2Circuit> = None;
    for run in 0..runs.max(1) {
        let mut rng = Rng::stream(seed, 0, run as u64);
        let mut gates: Vec<(usize, usize)> = Vec::new();
        let mut cur: Vec<Vec<usize>> = Vec::with_capacity(targets.len());
        let mut sig_val: Vec<Vec<u64>> = (0..n_in)
            .map(|i| {
                let mut v = vec![0u64; words];
                v[i / 64] = 1u64 << (i % 64);
                v
            })
            .collect();
        let mut sig_map: HashMap<Vec<u64>, usize> = HashMap::new();
        for (i, v) in sig_val.iter().enumerate() {
            sig_map.insert(v.clone(), i);
        }
        let mut uniq_idx: HashMap<Vec<u64>, usize> = HashMap::new();
        for t in targets {
            if t == &zero || uniq_idx.contains_key(t) {
                continue;
            }
            let id = cur.len();
            uniq_idx.insert(t.clone(), id);
            let mut bits = Vec::new();
            for (wi, &w) in t.iter().enumerate() {
                let mut tmp = w;
                while tmp != 0 {
                    let b = tmp.trailing_zeros() as usize;
                    bits.push(wi * 64 + b);
                    tmp &= tmp - 1;
                }
            }
            cur.push(bits);
        }
        let mut counts: HashMap<(usize, usize), usize> = HashMap::new();
        while cur.iter().any(|v| v.len() > 1) {
            counts.clear();
            for v in &cur {
                if v.len() <= 1 {
                    continue;
                }
                for i in 0..v.len() {
                    for j in (i + 1)..v.len() {
                        let key = if v[i] < v[j] { (v[i], v[j]) } else { (v[j], v[i]) };
                        *counts.entry(key).or_insert(0) += 1;
                    }
                }
            }
            let max_c = counts.values().copied().max().unwrap_or(1);
            let top: Vec<(usize, usize)> = counts
                .iter()
                .filter(|&(_, &c)| c == max_c || (run > 0 && c + 1 >= max_c && max_c > 2))
                .map(|(&p, _)| p)
                .collect();
            let (a, b) = if run == 0 {
                top[0]
            } else {
                top[rng.gen_range_usize(top.len())]
            };
            let new_val: Vec<u64> = (0..words).map(|i| sig_val[a][i] ^ sig_val[b][i]).collect();
            let new_id = if let Some(&ex) = sig_map.get(&new_val) {
                ex
            } else {
                let id = sig_val.len();
                gates.push((a, b));
                sig_val.push(new_val.clone());
                sig_map.insert(new_val, id);
                id
            };
            for v in &mut cur {
                if let (Some(pa), Some(pb)) = (
                    v.iter().position(|&x| x == a),
                    v.iter().position(|&x| x == b),
                ) {
                    if pa > pb {
                        v.swap_remove(pa);
                        v.swap_remove(pb);
                    } else {
                        v.swap_remove(pb);
                        v.swap_remove(pa);
                    }
                    if let Some(pn) = v.iter().position(|&x| x == new_id) {
                        v.swap_remove(pn);
                    } else {
                        v.push(new_id);
                    }
                }
            }
        }
        let outputs: Vec<Option<usize>> = targets
            .iter()
            .map(|t| if t == &zero { None } else { sig_map.get(t).copied() })
            .collect();
        let circ = F2Circuit { n_in, gates, outputs }.prune();
        if best.as_ref().is_none_or(|b| circ.gate_count() < b.gate_count()) {
            best = Some(circ);
        }
    }
    best.expect("greedy_xor_f2_wide must produce a valid circuit")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::verify_slp_text_f2;

    #[test]
    fn bp_f2_exact_and_wide_fallback() {
        let mut rng = Rng::from_seed(42);
        let targets: Vec<u64> = (0..12).map(|_| rng.gen_range_usize(255) as u64 + 1).collect();
        let cfg = BpConfig { runs: 16, slack: 1, prob: 0.4, seed: 7, threads: 1, pin: PinMode::Off };
        let circ = bp_optimize_f2(8, &targets, &cfg);
        let slp = circ.to_slp_string();
        let st = verify_slp_text_f2(&slp, 8, &targets).unwrap();
        assert_eq!(st.total(), circ.gate_count());
        assert_eq!(st.scalings, 0);
        assert_eq!(st.unary_neg, 0);

        // Wide 70-col matrix check
        let mut wide_mat = SmsMatrix::zeros(4, 70, 'M');
        wide_mat.data[0] = crate::algebra::BigRat::one();
        wide_mat.data[69] = crate::algebra::BigRat::one();
        wide_mat.data[70] = crate::algebra::BigRat::one();
        wide_mat.data[70 + 69] = crate::algebra::BigRat::one();
        wide_mat.data[140 + 3] = crate::algebra::BigRat::one();
        wide_mat.data[210 + 3] = crate::algebra::BigRat::one();
        wide_mat.data[210 + 69] = crate::algebra::BigRat::one();
        let (wc, notice) = synthesize_f2_matrix(&wide_mat, &cfg);
        assert!(notice.is_some());
        let wslp = wc.to_slp_string();
        crate::format::verify_slp_text(&wslp, &wide_mat, crate::algebra::RingKind::F2).unwrap();
    }
}
