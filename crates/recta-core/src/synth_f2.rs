//! Boyar-Peralta randomized XOR-SLP synthesis (exact `2^n_in` distance table for `n_in <= 16`)
//! plus portable greedy-intersection fallback for arbitrary `n_in`.
//!
//! Uses a reusable per-thread `BpScratch` with zero hot-loop heap allocations,
//! direct `u16` lookup tables, and `[u64; 1024]` bitmaps for `O(1)` candidate dedup.

use crate::backend::{KernelBounds, ResourceLimitNotice};
use crate::circuit::F2Circuit;
use crate::format::SmsMatrix;
use crate::rng::Rng;
use crate::synth_q::OptProgress;
use crate::topology::{PinMode, pin_current_thread, worker_pin_list};
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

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

/// Reusable per-thread scratchpad for exact `n_in <= 16` Boyar-Peralta synthesis.
pub struct BpScratch {
    init_dist: Vec<u8>,
    dist: Vec<u8>,
    /// Direct lookup: `sig_present[v]` bit is 1 iff `v` is currently in `base`.
    sig_present: Box<[u64; 1024]>,
    sig_idx: Box<[u16; 65536]>,
    /// Candidate dedup bitmap (8 KiB, stays in L1d).
    seen_cand: Box<[u64; 1024]>,
    base: Vec<u16>,
    gates: Vec<(usize, usize)>,
    rem_targets: Vec<u16>,
    tdist: Vec<u8>,
    candidates: Vec<(usize, usize, usize, u16)>,
    seen_words_dirty: Vec<u16>,
    sig_words_dirty: Vec<u16>,
}

impl BpScratch {
    pub fn new(n_in: usize) -> Self {
        let tbl_len = 1usize << n_in.min(16);
        let mut init_dist = vec![0u8; tbl_len];
        for (v, d) in init_dist.iter_mut().enumerate().skip(1) {
            *d = (v.count_ones() as u8).saturating_sub(1);
        }
        Self {
            init_dist,
            dist: vec![0u8; tbl_len],
            sig_present: Box::new([0u64; 1024]),
            sig_idx: Box::new([0u16; 65536]),
            seen_cand: Box::new([0u64; 1024]),
            base: Vec::with_capacity(128),
            gates: Vec::with_capacity(128),
            rem_targets: Vec::with_capacity(64),
            tdist: Vec::with_capacity(64),
            candidates: Vec::with_capacity(256),
            seen_words_dirty: Vec::with_capacity(256),
            sig_words_dirty: Vec::with_capacity(128),
        }
    }

    #[inline]
    fn ensure_n_in(&mut self, n_in: usize) {
        let tbl_len = 1usize << n_in;
        if self.init_dist.len() != tbl_len {
            self.init_dist.resize(tbl_len, 0);
            self.init_dist[0] = 0;
            for (v, d) in self.init_dist.iter_mut().enumerate().skip(1) {
                *d = (v.count_ones() as u8).saturating_sub(1);
            }
            self.dist.resize(tbl_len, 0);
        }
    }

    #[inline]
    fn mark_sig(&mut self, v: u16, idx: usize) {
        let w = (v >> 6) as usize;
        let b = 1u64 << (v & 63);
        if self.sig_present[w] == 0 {
            self.sig_words_dirty.push(w as u16);
        }
        self.sig_present[w] |= b;
        self.sig_idx[v as usize] = idx as u16;
    }

    #[inline]
    fn has_sig(&self, v: u16) -> bool {
        (self.sig_present[(v >> 6) as usize] >> (v & 63)) & 1 != 0
    }

    #[inline]
    fn clear_sigs(&mut self) {
        for &w in &self.sig_words_dirty {
            self.sig_present[w as usize] = 0;
        }
        self.sig_words_dirty.clear();
    }

    #[inline]
    fn clear_seen(&mut self) {
        for &w in &self.seen_words_dirty {
            self.seen_cand[w as usize] = 0;
        }
        self.seen_words_dirty.clear();
    }

    #[inline]
    fn insert_seen(&mut self, v: u16) -> bool {
        let w = (v >> 6) as usize;
        let b = 1u64 << (v & 63);
        let old = self.seen_cand[w];
        if old & b != 0 {
            return false;
        }
        if old == 0 {
            self.seen_words_dirty.push(w as u16);
        }
        self.seen_cand[w] = old | b;
        true
    }
}

/// Update exact XOR distance table in place after adding signal `s`.
/// Portable scalar implementation (vectorized AVX-512 path lives in `simd.rs`).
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

#[inline]
pub(crate) fn update_dist_inplace(dist: &mut [u8], s: usize) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if crate::simd::use_avx512() && dist.len() >= 64 {
            unsafe {
                crate::simd::update_dist_inplace_avx512(dist, s);
            }
            return;
        }
    }
    update_dist_inplace_portable(dist, s);
}

pub fn bp_once_f2_with_scratch(
    n_in: usize,
    targets: &[u64],
    cfg: &BpConfig,
    rng: &mut Rng,
    sc: &mut BpScratch,
) -> F2Circuit {
    assert!(
        n_in <= KernelBounds::BP_F2_EXACT_MAX_INPUTS,
        "exact BP distance table requires n_in <= {}",
        KernelBounds::BP_F2_EXACT_MAX_INPUTS
    );
    sc.ensure_n_in(n_in);
    sc.dist.copy_from_slice(&sc.init_dist);
    sc.clear_sigs();
    sc.base.clear();
    sc.gates.clear();
    sc.rem_targets.clear();
    sc.tdist.clear();

    for i in 0..n_in {
        let b = 1u16 << i;
        sc.base.push(b);
        sc.mark_sig(b, i);
    }

    // Deduplicate nonzero targets using `seen_cand` bitmap.
    sc.clear_seen();
    for &t in targets {
        let t16 = t as u16;
        if t16 != 0 && !sc.has_sig(t16) && sc.insert_seen(t16) {
            sc.rem_targets.push(t16);
            sc.tdist.push(sc.dist[t16 as usize]);
        }
    }

    while !sc.rem_targets.is_empty() {
        if let Some(pos) = sc.tdist.iter().position(|&d| d == 1) {
            let t = sc.rem_targets[pos];
            let mut found = None;
            for i in 0..sc.base.len() {
                let need = t ^ sc.base[i];
                if sc.has_sig(need) {
                    let j = sc.sig_idx[need as usize] as usize;
                    if i != j {
                        found = Some((i, j));
                        break;
                    }
                }
            }
            let (i, j) = found.expect("distance 1 target must be a pair sum");
            let new_idx = sc.base.len();
            sc.base.push(t);
            sc.gates.push((i, j));
            sc.mark_sig(t, new_idx);
            update_dist_inplace(&mut sc.dist, t as usize);
            sc.rem_targets.swap_remove(pos);
            sc.tdist.swap_remove(pos);
            for k in 0..sc.rem_targets.len() {
                sc.tdist[k] = sc.dist[sc.rem_targets[k] as usize];
            }
            continue;
        }

        let cur_sum: usize = sc.tdist.iter().map(|&d| d as usize).sum();
        let mut best_sum = usize::MAX;
        let mut best_sq = 0usize;
        let mut best_pair = (0usize, 1usize, 0u16);
        let use_rand = cfg.slack > 0 && cfg.prob > 0.0 && rng.gen_bool(cfg.prob);
        if use_rand {
            sc.candidates.clear();
        }
        sc.clear_seen();

        let blen = sc.base.len();
        let rlen = sc.rem_targets.len();
        for i in 0..blen {
            let bi = sc.base[i];
            for j in (i + 1)..blen {
                let s = bi ^ sc.base[j];
                if s == 0 || sc.has_sig(s) || !sc.insert_seen(s) {
                    continue;
                }
                let mut nsum = 0usize;
                let mut nsq = 0usize;
                let su = s as usize;
                let mut k = 0usize;
                // Early exit when deterministic if nsum already exceeds best_sum (with slack).
                let limit = if use_rand {
                    best_sum.saturating_add(cfg.slack as usize)
                } else {
                    best_sum
                };
                while k < rlen {
                    let old_d = sc.tdist[k];
                    let alt_d = unsafe { *sc.dist.get_unchecked((sc.rem_targets[k] as usize) ^ su) }.saturating_add(1);
                    let nd = old_d.min(alt_d) as usize;
                    nsum += nd;
                    nsq += nd * nd;
                    if nsum > limit {
                        break;
                    }
                    k += 1;
                }
                if k < rlen || nsum >= cur_sum {
                    continue;
                }
                if use_rand {
                    if nsum <= best_sum.saturating_add(cfg.slack as usize) {
                        sc.candidates.push((nsum, i, j, s));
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

        let (i, j, s) = if use_rand && !sc.candidates.is_empty() {
            let cutoff = best_sum + cfg.slack as usize;
            let mut n_good = 0usize;
            for idx in 0..sc.candidates.len() {
                if sc.candidates[idx].0 <= cutoff {
                    sc.candidates.swap(n_good, idx);
                    n_good += 1;
                }
            }
            let pick = sc.candidates[rng.gen_range_usize(n_good)];
            (pick.1, pick.2, pick.3)
        } else if best_sum < usize::MAX {
            best_pair
        } else {
            let pos = sc
                .tdist
                .iter()
                .enumerate()
                .max_by_key(|&(_, &d)| d)
                .unwrap()
                .0;
            let t = sc.rem_targets[pos];
            let b0 = t.trailing_zeros() as usize;
            let rem = t & (t - 1);
            let b1 = rem.trailing_zeros() as usize;
            let s = sc.base[b0] ^ sc.base[b1];
            (b0, b1, s)
        };

        let new_idx = sc.base.len();
        sc.base.push(s);
        sc.gates.push((i, j));
        sc.mark_sig(s, new_idx);
        update_dist_inplace(&mut sc.dist, s as usize);
        let mut k = 0;
        while k < sc.rem_targets.len() {
            if sc.rem_targets[k] == s {
                sc.rem_targets.swap_remove(k);
                sc.tdist.swap_remove(k);
            } else {
                sc.tdist[k] = sc.dist[sc.rem_targets[k] as usize];
                k += 1;
            }
        }
    }

    let outputs = targets
        .iter()
        .map(|&t| if t == 0 { None } else { Some(sc.sig_idx[t as usize] as usize) })
        .collect();
    F2Circuit {
        n_in,
        gates: sc.gates.clone(),
        outputs,
    }
    .prune()
}

pub fn bp_once_f2(n_in: usize, targets: &[u64], cfg: &BpConfig, rng: &mut Rng) -> F2Circuit {
    let mut sc = BpScratch::new(n_in);
    bp_once_f2_with_scratch(n_in, targets, cfg, rng, &mut sc)
}

pub fn bp_optimize_f2(n_in: usize, targets: &[u64], cfg: &BpConfig) -> F2Circuit {
    bp_optimize_f2_with_progress(n_in, targets, cfg, "f2-bp", Instant::now(), &mut |_| {})
}

pub fn bp_optimize_f2_with_progress(
    n_in: usize,
    targets: &[u64],
    cfg: &BpConfig,
    phase: &'static str,
    start_time: Instant,
    on_progress: &mut (dyn FnMut(&OptProgress) + Send),
) -> F2Circuit {
    const MIN_EMIT_MS: u64 = 250;
    const HEARTBEAT_MS: u64 = 2_000;

    if n_in > KernelBounds::BP_F2_EXACT_MAX_INPUTS {
        return greedy_xor_f2_with_progress(
            n_in,
            targets,
            cfg.runs,
            cfg.seed,
            "f2-greedy",
            start_time,
            on_progress,
        );
    }
    let threads = cfg.threads.max(1).min(cfg.runs.max(1));
    let runs = cfg.runs.max(1);
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let best_gates = AtomicUsize::new(usize::MAX);
    let last_hb_ms = AtomicU64::new(0);
    let pins = worker_pin_list(cfg.pin, threads, 1usize << n_in);

    struct ProgressState<'a> {
        cb: &'a mut (dyn FnMut(&OptProgress) + Send),
        best: usize,
        last_emit_ms: u64,
        emitted_any: bool,
    }
    let progress = Mutex::new(ProgressState {
        cb: on_progress,
        best: usize::MAX,
        last_emit_ms: 0,
        emitted_any: false,
    });

    let results: Vec<F2Circuit> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let next = &next;
            let done = &done;
            let best_gates = &best_gates;
            let last_hb_ms = &last_hb_ms;
            let progress = &progress;
            let pin_cpu = pins[tid];
            handles.push(scope.spawn(move || {
                if let Some(cpu) = pin_cpu {
                    pin_current_thread(cpu);
                }
                let mut sc = BpScratch::new(n_in);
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
                    let c = bp_once_f2_with_scratch(n_in, targets, &run_cfg, &mut rng, &mut sc);
                    let gc = c.gate_count();
                    let done_now = done.fetch_add(1, Ordering::Relaxed) + 1;
                    if best.as_ref().is_none_or(|b| gc < b.gate_count()) {
                        best = Some(c);
                        let prev = best_gates.fetch_min(gc, Ordering::Relaxed);
                        if gc < prev {
                            let elapsed = start_time.elapsed();
                            let now_ms = elapsed.as_millis() as u64;
                            if let Ok(mut ps) = progress.lock()
                                && gc < ps.best
                            {
                                ps.best = gc;
                                if !ps.emitted_any || now_ms.saturating_sub(ps.last_emit_ms) >= MIN_EMIT_MS {
                                    ps.emitted_any = true;
                                    ps.last_emit_ms = now_ms;
                                    (ps.cb)(&OptProgress {
                                        status: "running",
                                        phase,
                                        elapsed_s: elapsed.as_secs_f64(),
                                        trials_done: done_now,
                                        trials_per_phase: runs,
                                        best_total: gc,
                                        best_adds: gc,
                                        best_shifts: 0,
                                        best_scalings: 0,
                                        best_unary_neg: 0,
                                    });
                                }
                            }
                        }
                    } else if tid == 0 {
                        let elapsed = start_time.elapsed();
                        let now_ms = elapsed.as_millis() as u64;
                        let prev_hb = last_hb_ms.load(Ordering::Relaxed);
                        if now_ms.saturating_sub(prev_hb) >= HEARTBEAT_MS
                            && last_hb_ms
                                .compare_exchange(prev_hb, now_ms, Ordering::Relaxed, Ordering::Relaxed)
                                .is_ok()
                            && let Ok(mut ps) = progress.lock()
                            && ps.best < usize::MAX
                            && now_ms.saturating_sub(ps.last_emit_ms) >= MIN_EMIT_MS
                        {
                            ps.emitted_any = true;
                            ps.last_emit_ms = now_ms;
                            let b = ps.best;
                            (ps.cb)(&OptProgress {
                                status: "running",
                                phase,
                                elapsed_s: elapsed.as_secs_f64(),
                                trials_done: done_now,
                                trials_per_phase: runs,
                                best_total: b,
                                best_adds: b,
                                best_shifts: 0,
                                best_scalings: 0,
                                best_unary_neg: 0,
                            });
                        }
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
    let best = results.into_iter().min_by_key(F2Circuit::gate_count).unwrap();
    let gc = best.gate_count();
    on_progress(&OptProgress {
        status: "running",
        phase,
        elapsed_s: start_time.elapsed().as_secs_f64(),
        trials_done: runs,
        trials_per_phase: runs,
        best_total: gc,
        best_adds: gc,
        best_shifts: 0,
        best_scalings: 0,
        best_unary_neg: 0,
    });
    best
}

/// Fast greedy-intersection XOR-SLP optimizer for `n_in <= 64`.
pub fn greedy_xor_f2(n_in: usize, targets: &[u64], runs: usize, seed: u64) -> F2Circuit {
    greedy_xor_f2_with_progress(n_in, targets, runs, seed, "f2-greedy", Instant::now(), &mut |_| {})
}

pub fn greedy_xor_f2_with_progress(
    n_in: usize,
    targets: &[u64],
    runs: usize,
    seed: u64,
    phase: &'static str,
    start_time: Instant,
    on_progress: &mut dyn FnMut(&OptProgress),
) -> F2Circuit {
    const MIN_EMIT_MS: u64 = 250;
    let total_runs = runs.max(1);
    let mut last_emit_ms = 0u64;
    let mut best: Option<F2Circuit> = None;
    for run in 0..total_runs {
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
            let mut top: Vec<(usize, usize)> = counts
                .iter()
                .filter(|&(_, &c)| c == max_c || (run > 0 && c + 1 >= max_c && max_c > 2))
                .map(|(&p, _)| p)
                .collect();
            // Seeded choices must be independent of randomized hash iteration.
            top.sort_unstable();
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
        let gc = circ.gate_count();
        if best.as_ref().is_none_or(|b| gc < b.gate_count()) {
            let first = best.is_none();
            best = Some(circ);
            let elapsed = start_time.elapsed();
            let now_ms = elapsed.as_millis() as u64;
            if first || now_ms.saturating_sub(last_emit_ms) >= MIN_EMIT_MS {
                last_emit_ms = now_ms;
                on_progress(&OptProgress {
                    status: "running",
                    phase,
                    elapsed_s: elapsed.as_secs_f64(),
                    trials_done: run + 1,
                    trials_per_phase: total_runs,
                    best_total: gc,
                    best_adds: gc,
                    best_shifts: 0,
                    best_scalings: 0,
                    best_unary_neg: 0,
                });
            }
        }
    }
    let best = best.expect("greedy_xor_f2 must produce a valid circuit");
    let gc = best.gate_count();
    on_progress(&OptProgress {
        status: "running",
        phase,
        elapsed_s: start_time.elapsed().as_secs_f64(),
        trials_done: total_runs,
        trials_per_phase: total_runs,
        best_total: gc,
        best_adds: gc,
        best_shifts: 0,
        best_scalings: 0,
        best_unary_neg: 0,
    });
    best
}

/// General portable XOR-SLP synthesizer for arbitrary dimensions (`n_in` may exceed 64).
pub fn synthesize_f2_matrix(mat: &SmsMatrix, cfg: &BpConfig) -> (F2Circuit, Option<ResourceLimitNotice>) {
    synthesize_f2_matrix_with_progress(mat, cfg, "f2-bp", Instant::now(), |_| {})
}

/// Same as [`synthesize_f2_matrix`], emitting coarse-grained [`OptProgress`] checkpoints.
pub fn synthesize_f2_matrix_with_progress(
    mat: &SmsMatrix,
    cfg: &BpConfig,
    phase: &'static str,
    start_time: Instant,
    mut on_progress: impl FnMut(&OptProgress) + Send,
) -> (F2Circuit, Option<ResourceLimitNotice>) {
    if mat.cols <= KernelBounds::BP_F2_EXACT_MAX_INPUTS {
        let rows = mat.to_f2_rows().expect("F2 matrix conversion");
        return (
            bp_optimize_f2_with_progress(mat.cols, &rows, cfg, phase, start_time, &mut on_progress),
            None,
        );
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
        return (
            greedy_xor_f2_with_progress(
                mat.cols,
                &rows,
                cfg.runs,
                cfg.seed,
                phase,
                start_time,
                &mut on_progress,
            ),
            Some(notice),
        );
    }
    let notice = ResourceLimitNotice {
        kernel: "bp_f2_u64_bitmask",
        reason: format!("n_in={} exceeds 64-bit word limit", mat.cols),
        fallback: "using general portable wide-vector greedy-XOR solver",
    };
    let rows = mat.to_f2_wide_rows().expect("F2 wide matrix conversion");
    (
        greedy_xor_f2_wide_with_progress(
            mat.cols,
            &rows,
            cfg.runs,
            cfg.seed,
            phase,
            start_time,
            &mut on_progress,
        ),
        Some(notice),
    )
}

pub fn greedy_xor_f2_wide(n_in: usize, targets: &[Vec<u64>], runs: usize, seed: u64) -> F2Circuit {
    greedy_xor_f2_wide_with_progress(n_in, targets, runs, seed, "f2-wide", Instant::now(), &mut |_| {})
}

pub fn greedy_xor_f2_wide_with_progress(
    n_in: usize,
    targets: &[Vec<u64>],
    runs: usize,
    seed: u64,
    phase: &'static str,
    start_time: Instant,
    on_progress: &mut dyn FnMut(&OptProgress),
) -> F2Circuit {
    const MIN_EMIT_MS: u64 = 250;
    let total_runs = runs.max(1);
    let mut last_emit_ms = 0u64;
    let words = n_in.div_ceil(64);
    let zero = vec![0u64; words];
    let mut best: Option<F2Circuit> = None;
    for run in 0..total_runs {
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
            let mut top: Vec<(usize, usize)> = counts
                .iter()
                .filter(|&(_, &c)| c == max_c || (run > 0 && c + 1 >= max_c && max_c > 2))
                .map(|(&p, _)| p)
                .collect();
            // Seeded choices must be independent of randomized hash iteration.
            top.sort_unstable();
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
        let gc = circ.gate_count();
        if best.as_ref().is_none_or(|b| gc < b.gate_count()) {
            let first = best.is_none();
            best = Some(circ);
            let elapsed = start_time.elapsed();
            let now_ms = elapsed.as_millis() as u64;
            if first || now_ms.saturating_sub(last_emit_ms) >= MIN_EMIT_MS {
                last_emit_ms = now_ms;
                on_progress(&OptProgress {
                    status: "running",
                    phase,
                    elapsed_s: elapsed.as_secs_f64(),
                    trials_done: run + 1,
                    trials_per_phase: total_runs,
                    best_total: gc,
                    best_adds: gc,
                    best_shifts: 0,
                    best_scalings: 0,
                    best_unary_neg: 0,
                });
            }
        }
    }
    let best = best.expect("greedy_xor_f2_wide must produce a valid circuit");
    let gc = best.gate_count();
    on_progress(&OptProgress {
        status: "running",
        phase,
        elapsed_s: start_time.elapsed().as_secs_f64(),
        trials_done: total_runs,
        trials_per_phase: total_runs,
        best_total: gc,
        best_adds: gc,
        best_shifts: 0,
        best_scalings: 0,
        best_unary_neg: 0,
    });
    best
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

    #[test]
    fn bp_once_f2_avx512_matches_portable_bit_for_bit() {
        if !crate::simd::use_avx512() {
            return;
        }
        let mut rng = Rng::from_seed(31415);
        let targets: Vec<u64> = (0..28)
            .map(|_| (rng.next_u32() as u64 & 0xFFFF).max(1))
            .collect();
        let cfg = BpConfig { runs: 1, slack: 1, prob: 0.4, seed: 77, threads: 1, pin: PinMode::Off };
        let c_port = crate::simd::with_backend_mode(true, || {
            let mut r = Rng::from_seed(77);
            bp_once_f2(16, &targets, &cfg, &mut r)
        });
        let c_avx = crate::simd::with_backend_mode(false, || {
            let mut r = Rng::from_seed(77);
            bp_once_f2(16, &targets, &cfg, &mut r)
        });
        assert_eq!(c_port.gates, c_avx.gates);
        assert_eq!(c_port.outputs, c_avx.outputs);
        assert_eq!(c_port.to_slp_string(), c_avx.to_slp_string());
    }
}
