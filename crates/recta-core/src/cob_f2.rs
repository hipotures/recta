//! Alternative-basis (`CoB`) search over `F_2`:
//! - Square (`d = 16`) and rectangular (`d = 17..=32`) basis optimization
//! - Exact reverse-peeling triangle-DAG builder (`cob-exact-f2`)
//! - `GL_4(F_2)^3` isotropy sweeps (`cob-iso-f2`)

use crate::algebra::{exact_leading_constant};
use crate::backend::KernelBounds;
use crate::circuit::F2Circuit;
use crate::fast_hash::CachePaddedAtomicUsize;
use crate::format::{SmsMatrix, verify_brent_f2, verify_slp_text_f2, write_atomic_text};
use crate::rng::Rng;
use crate::synth_f2::{BpConfig, bp_optimize_f2, greedy_xor_f2};
use crate::topology::{PinMode, pin_current_thread, worker_pin_list};
use anyhow::{Context, Result, bail};
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct CobF2Progress {
    pub status: &'static str,
    pub elapsed_s: f64,
    pub d: usize,
    pub rank: usize,
    pub core_l: usize,
    pub core_r: usize,
    pub core_p: usize,
    pub cob_l: usize,
    pub cob_r: usize,
    pub cob_p: usize,
    pub c_num: u64,
    pub c_den: u64,
    pub c_val: f64,
    pub bases_evaluated: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CobF2Leg {
    #[default]
    All,
    L,
    R,
    P,
}

impl CobF2Leg {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "all" => Ok(Self::All),
            "l" => Ok(Self::L),
            "r" => Ok(Self::R),
            "p" => Ok(Self::P),
            other => bail!("invalid --leg {other:?}; expected all, l, r, or p"),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::L => "L",
            Self::R => "R",
            Self::P => "P",
        }
    }
}

/// Deterministic order-independent hash of an ALT matrix's row set (used to deduplicate top-K bases).
pub fn alt_row_set_hash_u64(rows: &[u64]) -> u64 {
    let mut sorted = rows.to_vec();
    sorted.sort_unstable();
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for v in sorted {
        h ^= v;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// Exact F_2 matrix product `A * B` where `A` has `a_cols` columns (row bitmasks `a_rows`)
/// and `B` has `b_cols` columns (`b_rows.len() == a_cols`). Supports up to 64 columns.
pub fn matmul_f2_u64(a_rows: &[u64], b_rows: &[u64], a_cols: usize) -> Vec<u64> {
    let mut out = vec![0u64; a_rows.len()];
    for (i, &ar) in a_rows.iter().enumerate() {
        let mut acc = 0u64;
        let mut m = ar;
        while m != 0 {
            let k = m.trailing_zeros() as usize;
            if k < a_cols && k < b_rows.len() {
                acc ^= b_rows[k];
            }
            m &= m - 1;
        }
        out[i] = acc;
    }
    out
}

/// Transpose an `F_2` row-bitmask matrix of shape `rows x cols` into `cols x rows`.
pub fn transpose_f2_u64(rows: &[u64], cols: usize) -> Vec<u64> {
    let mut out = vec![0u64; cols];
    for (r, &mask) in rows.iter().enumerate() {
        let mut m = mask;
        while m != 0 {
            let c = m.trailing_zeros() as usize;
            if c < cols {
                out[c] |= 1u64 << r;
            }
            m &= m - 1;
        }
    }
    out
}

/// Verify exact `F_2` factorization: `ALT * CoB == M` for L/R, or `CoB * ALT == M` for P.
pub fn verify_cob_factorization_f2(
    alt_rows: &[u64],
    alt_cols: usize,
    cob_rows: &[u64],
    cob_cols: usize,
    target_rows: &[u64],
    is_p: bool,
) -> Result<()> {
    let prod = if is_p {
        if cob_cols != alt_rows.len() {
            bail!("CoB_P * ALT_P dim mismatch: cob_cols={cob_cols} != alt_rows={}", alt_rows.len());
        }
        matmul_f2_u64(cob_rows, alt_rows, cob_cols)
    } else {
        if alt_cols != cob_rows.len() {
            bail!("ALT * CoB dim mismatch: alt_cols={alt_cols} != cob_rows={}", cob_rows.len());
        }
        matmul_f2_u64(alt_rows, cob_rows, alt_cols)
    };
    if prod != target_rows {
        let eq_name = if is_p { "CoB_P * ALT_P == P" } else { "ALT * CoB == M" };
        bail!("exact F2 factorization failed: {eq_name}");
    }
    Ok(())
}

/// Verified single-leg `(ALT, CoB)` candidate stored in the top-K pool.
#[derive(Clone, Debug)]
pub struct TopKLegEntry {
    pub alt_hash: u64,
    pub alt_ops: usize,
    pub cob_ops: usize,
    pub alt_cols: usize,
    pub alt_rows: Vec<u64>,
    pub alt_slp: String,
    pub cob_cols: usize,
    pub cob_rows: Vec<u64>,
    pub cob_slp: String,
}

/// Insert a candidate into a deduplicated, ranked top-K pool.
/// Deduplicates by `alt_hash` (retaining the better `(alt_ops, cob_ops)`),
/// ranks by `(alt_ops, cob_ops, alt_hash)`, and returns `true` if the pool changed.
pub fn insert_top_k(pool: &mut Vec<TopKLegEntry>, cand: TopKLegEntry, top_k: usize) -> bool {
    let k = top_k.max(1);
    let cand_key = (cand.alt_ops, cand.cob_ops);
    if let Some(pos) = pool.iter().position(|e| e.alt_hash == cand.alt_hash) {
        let cur_key = (pool[pos].alt_ops, pool[pos].cob_ops);
        if cand_key < cur_key {
            pool[pos] = cand;
            pool.sort_by_key(|e| (e.alt_ops, e.cob_ops, e.alt_hash));
            return true;
        }
        return false;
    }
    let qualifies = pool.len() < k || {
        let worst = pool.last().unwrap();
        (cand.alt_ops, cand.cob_ops, cand.alt_hash) < (worst.alt_ops, worst.cob_ops, worst.alt_hash)
    };
    if !qualifies {
        return false;
    }
    pool.push(cand);
    pool.sort_by_key(|e| (e.alt_ops, e.cob_ops, e.alt_hash));
    pool.truncate(k);
    true
}

#[derive(Clone, Debug)]
pub struct CobF2Config {
    pub prefix: PathBuf,
    pub dims: Option<(usize, usize, usize)>,
    pub d: usize,
    pub leg: CobF2Leg,
    pub top_k: usize,
    pub restarts: usize,
    pub swaps: usize,
    pub bp_runs: usize,
    pub threads: usize,
    pub seed: u64,
    pub time_budget_s: f64,
    pub telemetry_interval_s: f64,
    pub out_prefix: Option<PathBuf>,
    pub pin: PinMode,
}

#[derive(Clone, Debug)]
pub struct CobF2Summary {
    pub rank: usize,
    pub d: [usize; 3],
    pub core_l: usize,
    pub core_r: usize,
    pub core_p: usize,
    pub cob_l: usize,
    pub cob_r: usize,
    pub cob_p: usize,
    pub c_num: u64,
    pub c_den: u64,
    pub c_val: f64,
    pub bases_evaluated: usize,
    pub elapsed_s: f64,
    pub interrupted: bool,
}

impl CobF2Summary {
    pub fn core_total(&self) -> usize {
        self.core_l + self.core_r + self.core_p
    }
    pub fn cob_total(&self) -> usize {
        self.cob_l + self.cob_r + self.cob_p
    }
    pub fn one_shot(&self) -> usize {
        self.core_total() + self.cob_total()
    }
}

pub fn load_triple(prefix: &Path) -> Result<(SmsMatrix, SmsMatrix, SmsMatrix)> {
    let base = prefix.to_string_lossy();
    let l = SmsMatrix::from_file(Path::new(&format!("{base}_L.sms")))?;
    let r = SmsMatrix::from_file(Path::new(&format!("{base}_R.sms")))?;
    let p = SmsMatrix::from_file(Path::new(&format!("{base}_P.sms")))?;
    Ok((l, r, p))
}

pub fn dims_from_cols(cols: usize) -> Result<(usize, usize, usize)> {
    match cols {
        4 => Ok((2, 2, 2)),
        9 => Ok((3, 3, 3)),
        16 => Ok((4, 4, 4)),
        _ => bail!("cannot infer (m,k,p) from cols={cols}; pass --dims"),
    }
}

#[inline]
fn invert_f2_dim(rows: &[u16], dim: usize) -> Option<[u16; 16]> {
    let mut a = [0u16; 16];
    let mut inv = [0u16; 16];
    for i in 0..dim {
        a[i] = rows[i];
        inv[i] = 1u16 << i;
    }
    for col in 0..dim {
        let piv = (col..dim).find(|&r| (a[r] >> col) & 1 == 1)?;
        if piv != col {
            a.swap(piv, col);
            inv.swap(piv, col);
        }
        let ar = a[col];
        let ir = inv[col];
        for r in 0..dim {
            if r != col && (a[r] >> col) & 1 == 1 {
                a[r] ^= ar;
                inv[r] ^= ir;
            }
        }
    }
    Some(inv)
}

#[inline]
#[allow(dead_code)]
fn invert_f2_16(rows: &[u16; 16]) -> Option<[u16; 16]> {
    invert_f2_dim(rows, 16)
}

#[inline]
fn matmul_f2_m16(m_rows: &[u16], b_inv: &[u16; 16]) -> Vec<u16> {
    m_rows
        .iter()
        .map(|&r| {
            let mut out = 0u16;
            let mut x = r;
            while x != 0 {
                let c = x.trailing_zeros() as usize;
                out ^= b_inv[c];
                x &= x - 1;
            }
            out
        })
        .collect()
}

#[inline]
fn matmul_f2_rect_d(alt: &[u64], cob: &[u16]) -> Vec<u16> {
    alt.iter()
        .map(|&row| {
            let mut out = 0u16;
            let mut x = row;
            while x != 0 {
                let c = x.trailing_zeros() as usize;
                out ^= cob[c];
                x &= x - 1;
            }
            out
        })
        .collect()
}

#[inline]
fn transpose_f2_dim(rows: &[u16], dim: usize) -> [u16; 16] {
    let mut out = [0u16; 16];
    for (r, &m) in rows.iter().take(dim).enumerate() {
        for c in 0..dim {
            if (m >> c) & 1 == 1 {
                out[c] |= 1u16 << r;
            }
        }
    }
    out
}

#[inline]
#[allow(dead_code)]
fn transpose_f2_16(rows: &[u16; 16]) -> [u16; 16] {
    transpose_f2_dim(rows, 16)
}

#[inline]
fn naive_excess_u16(m_alt: &[u16]) -> usize {
    let mut s = 0usize;
    for &v in m_alt {
        let p = v.count_ones() as usize;
        if p > 1 {
            s += p - 1;
        }
    }
    s
}

#[inline]
pub(crate) fn basis_swap_weight_portable(m_alt: &[u16], slot: usize, r_idx: usize) -> usize {
    let mask = m_alt[r_idx] ^ (1u16 << slot);
    let mut w = 0usize;
    for (idx, &v) in m_alt.iter().enumerate() {
        let nv = if idx == r_idx {
            1u16 << slot
        } else if (v >> slot) & 1 == 1 {
            v ^ mask
        } else {
            v
        };
        let pop = nv.count_ones() as usize;
        if pop > 1 {
            w += pop;
        }
    }
    w
}

#[inline]
pub(crate) fn apply_basis_swap_portable(m_alt: &mut [u16], basis_rows: &mut [usize; 16], slot: usize, r_idx: usize) {
    let mask = m_alt[r_idx] ^ (1u16 << slot);
    for (idx, v) in m_alt.iter_mut().enumerate() {
        if idx == r_idx {
            *v = 1u16 << slot;
        } else if (*v >> slot) & 1 == 1 {
            *v ^= mask;
        }
    }
    basis_rows[slot] = r_idx;
}

fn random_invertible_basis_dim(m_rows: &[u16], dim: usize, rng: &mut Rng) -> ([usize; 16], [u16; 16]) {
    let r = m_rows.len();
    let mut perm: Vec<usize> = (0..r).collect();
    rng.shuffle(&mut perm);
    let mut basis_rows = [0usize; 16];
    let mut basis_mat = [0u16; 16];
    let mut rank = 0usize;
    let mut piv_rows = [0u16; 16];
    for &idx in &perm {
        let mut v = m_rows[idx];
        for &pr in &piv_rows[..rank] {
            let lsb = pr.trailing_zeros();
            if (v >> lsb) & 1 == 1 {
                v ^= pr;
            }
        }
        if v != 0 {
            piv_rows[rank] = v;
            basis_mat[rank] = m_rows[idx];
            basis_rows[rank] = idx;
            rank += 1;
            if rank == dim {
                break;
            }
        }
    }
    assert_eq!(rank, dim, "matrix must have full rank {dim}");
    let b_inv = invert_f2_dim(&basis_mat, dim).expect("basis must be invertible");
    (basis_rows, b_inv)
}

#[derive(Clone)]
struct SqLegBest {
    gates: usize,
    cob_w: usize,
    m_alt: Vec<u16>,
    b_mat: [u16; 16],
    alt_circ: F2Circuit,
}

#[derive(Clone)]
struct RectLegBest {
    gates: usize,
    resid_excess: usize,
    cob_w: usize,
    m_alt: Vec<u64>,
    cob_rows: Vec<u16>,
    alt_circ: F2Circuit,
}

#[inline]
pub(crate) fn basis_swap_weight(m_alt: &[u16], slot: usize, r_idx: usize) -> usize {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if crate::simd::use_avx512() && m_alt.len() >= 16 {
            return unsafe { crate::simd::basis_swap_weight_avx512(m_alt, slot, r_idx) };
        }
    }
    basis_swap_weight_portable(m_alt, slot, r_idx)
}

#[inline]
pub(crate) fn apply_basis_swap(m_alt: &mut [u16], basis_rows: &mut [usize; 16], slot: usize, r_idx: usize) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if crate::simd::use_avx512() && m_alt.len() >= 16 {
            unsafe { crate::simd::apply_basis_swap_avx512(m_alt, basis_rows, slot, r_idx); }
            return;
        }
    }
    apply_basis_swap_portable(m_alt, basis_rows, slot, r_idx);
}

#[inline]
pub(crate) fn cob_metrics_f2(rows: &[u16], m: &[u16; 16]) -> (usize, usize) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if crate::simd::use_avx512() {
            return unsafe { crate::simd::cob_metrics_f2_avx512(rows, m) };
        }
    }
    cob_metrics_f2_portable(rows, m)
}

fn search_sq_chunk(
    m_rows: &[u16],
    dim: usize,
    batch_restarts: usize,
    swaps: usize,
    threads: usize,
    seed: u64,
    current_best_gates: usize,
    pin: PinMode,
) -> (Option<SqLegBest>, usize) {
    let (mut list, evals) =
        search_sq_chunk_topk(m_rows, dim, batch_restarts, swaps, threads, seed, current_best_gates, 1, pin);
    (list.pop(), evals)
}

#[allow(clippy::too_many_arguments)]
fn search_sq_chunk_topk(
    m_rows: &[u16],
    dim: usize,
    batch_restarts: usize,
    swaps: usize,
    threads: usize,
    seed: u64,
    current_best_gates: usize,
    top_k: usize,
    pin: PinMode,
) -> (Vec<SqLegBest>, usize) {
    let r = m_rows.len();
    let k = top_k.max(1);
    let local_cap = k.max(3);
    let slack = if k > 1 { 4 } else { 2 };
    let threads = threads.max(1).min(batch_restarts.max(1));
    let next = CachePaddedAtomicUsize::new(0);
    let pins = worker_pin_list(pin, threads, 64 * 1024);

    let results: Vec<(Vec<SqLegBest>, usize)> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let next = &next.inner;
            let pin_cpu = pins[tid];
            handles.push(scope.spawn(move || {
                if let Some(cpu) = pin_cpu {
                    pin_current_thread(cpu);
                }
                let mut evaluated = 0usize;
                let mut local_top: Vec<(usize, u64, [usize; 16], Vec<u16>)> = Vec::new();
                loop {
                    let id = next.fetch_add(1, Ordering::Relaxed);
                    if id >= batch_restarts {
                        break;
                    }
                    let mut rng = Rng::stream(seed, tid as u64, id as u64);
                    let (mut basis_rows, b_inv) = random_invertible_basis_dim(m_rows, dim, &mut rng);
                    let mut basis_mask = 0u64;
                    for &br in &basis_rows[..dim] {
                        basis_mask |= 1u64 << br;
                    }
                    let mut m_alt = matmul_f2_m16(m_rows, &b_inv);
                    let mut cur_w = naive_excess_u16(&m_alt);
                    let mut stagnant = 0usize;
                    for _ in 0..swaps {
                        let slot = rng.gen_range_usize(dim);
                        let mut best_r = None;
                        let mut best_w = cur_w;
                        for cand in 0..r {
                            if (basis_mask >> cand) & 1 != 0 || (m_alt[cand] >> slot) & 1 == 0 {
                                continue;
                            }
                            let nw = if dim == 16 {
                                basis_swap_weight(&m_alt, slot, cand)
                            } else {
                                basis_swap_weight_portable(&m_alt, slot, cand)
                            };
                            if nw < best_w || (nw == best_w && rng.gen_bool(0.05)) {
                                best_w = nw;
                                best_r = Some(cand);
                            }
                        }
                        if let Some(cand) = best_r {
                            let improved = best_w < cur_w;
                            let old_r = basis_rows[slot];
                            basis_mask &= !(1u64 << old_r);
                            basis_mask |= 1u64 << cand;
                            if dim == 16 {
                                apply_basis_swap(&mut m_alt, &mut basis_rows, slot, cand);
                            } else {
                                apply_basis_swap_portable(&mut m_alt, &mut basis_rows, slot, cand);
                            }
                            cur_w = best_w;
                            if improved {
                                stagnant = 0;
                            } else {
                                stagnant += 1;
                            }
                        } else {
                            stagnant += 1;
                        }
                        if stagnant > 80 {
                            break;
                        }
                    }
                    evaluated += 1;
                    if local_top.len() < local_cap || cur_w < local_top.last().unwrap().0 {
                        let u64_rows: Vec<u64> = m_alt.iter().map(|&x| x as u64).collect();
                        let h = alt_row_set_hash_u64(&u64_rows);
                        if let Some(pos) = local_top.iter().position(|x| x.1 == h) {
                            if cur_w < local_top[pos].0 {
                                local_top[pos] = (cur_w, h, basis_rows, m_alt);
                                local_top.sort_by_key(|x| x.0);
                            }
                        } else {
                            local_top.push((cur_w, h, basis_rows, m_alt));
                            local_top.sort_by_key(|x| x.0);
                            local_top.truncate(local_cap);
                        }
                    }
                }
                let mut cands: Vec<SqLegBest> = Vec::new();
                let mut rng = Rng::from_seed(seed ^ 0xBEEF_CAFE ^ (tid as u64));
                let mut bp_sc = crate::synth_f2::BpScratch::new(dim);
                let bp_det = BpConfig { runs: 1, slack: 0, prob: 0.0, seed: 0, threads: 1, pin: PinMode::Off };
                let bp_rnd = BpConfig { runs: 1, slack: 1, prob: 0.4, seed: 0, threads: 1, pin: PinMode::Off };
                for (_, _, basis_rows, m_alt) in local_top {
                    let targets_u64: Vec<u64> = m_alt.iter().map(|&x| x as u64).collect();
                    let mut best_c = crate::synth_f2::bp_once_f2_with_scratch(dim, &targets_u64, &bp_det, &mut rng, &mut bp_sc);
                    for _ in 0..2 {
                        let c = crate::synth_f2::bp_once_f2_with_scratch(dim, &targets_u64, &bp_rnd, &mut rng, &mut bp_sc);
                        if c.gate_count() < best_c.gate_count() {
                            best_c = c;
                        }
                    }
                    let mut b_mat = [0u16; 16];
                    for (i, &ri) in basis_rows.iter().take(dim).enumerate() {
                        b_mat[i] = m_rows[ri];
                    }
                    let cob_w: usize = b_mat.iter().map(|&x| x.count_ones() as usize).sum();
                    let g = best_c.gate_count();
                    if g <= current_best_gates.saturating_add(slack) {
                        cands.push(SqLegBest { gates: g, cob_w, m_alt, b_mat, alt_circ: best_c });
                    }
                }
                cands.sort_by_key(|c| (c.gates, c.cob_w));
                cands.truncate(k);
                (cands, evaluated)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut total_eval = 0usize;
    let mut merged: Vec<(u64, SqLegBest)> = Vec::new();
    for (list, e) in results {
        total_eval += e;
        for cand in list {
            let u64_rows: Vec<u64> = cand.m_alt.iter().map(|&x| x as u64).collect();
            let h = alt_row_set_hash_u64(&u64_rows);
            if let Some(pos) = merged.iter().position(|(eh, _)| *eh == h) {
                if (cand.gates, cand.cob_w) < (merged[pos].1.gates, merged[pos].1.cob_w) {
                    merged[pos].1 = cand;
                }
            } else {
                merged.push((h, cand));
            }
        }
    }
    merged.sort_by_key(|(_, c)| (c.gates, c.cob_w));
    merged.truncate(k);
    (merged.into_iter().map(|(_, c)| c).collect(), total_eval)
}

fn eval_rect_basis(
    m_rows: &[u16],
    base_alt: &[u16],
    b_rows: &[usize; 16],
    extras: &[usize],
) -> (usize, Vec<u64>, Vec<u16>) {
    let r = m_rows.len();
    let extra_k = extras.len();
    let d = 16 + extra_k;
    let extra_vecs: Vec<u16> = extras.iter().map(|&i| base_alt[i]).collect();

    let mut cob_rows = Vec::with_capacity(d);
    let mut row_to_slot = vec![usize::MAX; r];
    for (slot, &ri) in b_rows.iter().enumerate() {
        cob_rows.push(m_rows[ri]);
        row_to_slot[ri] = slot;
    }
    for (j, &ri) in extras.iter().enumerate() {
        cob_rows.push(m_rows[ri]);
        row_to_slot[ri] = 16 + j;
    }

    let exact_span = extra_k <= 10;
    let mut span: Vec<(u16, u16)> = Vec::new();
    if exact_span {
        let n_sub = 1usize << extra_k;
        span.reserve(n_sub);
        span.push((0, 0));
        for mask in 1..n_sub {
            let lsb = mask.trailing_zeros() as usize;
            let prev = span[mask ^ (1 << lsb)];
            span.push((prev.0 ^ extra_vecs[lsb], mask as u16));
        }
    }

    let mut m_alt = vec![0u64; r];
    let mut resid_excess = 0usize;
    for i in 0..r {
        if row_to_slot[i] != usize::MAX {
            m_alt[i] = 1u64 << row_to_slot[i];
            continue;
        }
        let target = base_alt[i];
        let (mask, w) = if exact_span {
            let mut best_w = usize::MAX;
            let mut best_mask = 0u64;
            for &(sv, emask) in &span {
                let rem = target ^ sv;
                let w = rem.count_ones() as usize + emask.count_ones() as usize;
                if w < best_w {
                    best_w = w;
                    best_mask = (rem as u64) | ((emask as u64) << 16);
                }
            }
            (best_mask, best_w)
        } else {
            let mut rem = target;
            let mut emask = 0u64;
            loop {
                let cur = rem.count_ones() as usize + emask.count_ones() as usize;
                if cur <= 2 {
                    break;
                }
                let mut best_j = None;
                let mut best_nw = cur;
                for (j, &ev) in extra_vecs.iter().enumerate() {
                    let nrem = rem ^ ev;
                    let nemask = emask ^ (1u64 << j);
                    let nw = nrem.count_ones() as usize + nemask.count_ones() as usize;
                    if nw < best_nw {
                        best_nw = nw;
                        best_j = Some(j);
                    }
                }
                if let Some(j) = best_j {
                    rem ^= extra_vecs[j];
                    emask ^= 1u64 << j;
                    continue;
                }
                let mut best_pair = None;
                for j1 in 0..extra_k {
                    let r1 = rem ^ extra_vecs[j1];
                    let e1 = emask ^ (1u64 << j1);
                    for j2 in (j1 + 1)..extra_k {
                        let nrem = r1 ^ extra_vecs[j2];
                        let nemask = e1 ^ (1u64 << j2);
                        let nw = nrem.count_ones() as usize + nemask.count_ones() as usize;
                        if nw < best_nw {
                            best_nw = nw;
                            best_pair = Some((j1, j2));
                        }
                    }
                }
                if let Some((j1, j2)) = best_pair {
                    rem ^= extra_vecs[j1] ^ extra_vecs[j2];
                    emask ^= (1u64 << j1) | (1u64 << j2);
                } else {
                    break;
                }
            }
            let mask = (rem as u64) | (emask << 16);
            (mask, mask.count_ones() as usize)
        };
        m_alt[i] = mask;
        if w > 1 {
            resid_excess += w - 1;
        }
    }
    (resid_excess, m_alt, cob_rows)
}

#[allow(clippy::too_many_arguments)]
fn search_rect_chunk(
    m_rows: &[u16],
    d: usize,
    batch_restarts: usize,
    swaps: usize,
    threads: usize,
    seed: u64,
    current_best_gates: usize,
    pin: PinMode,
) -> (Option<RectLegBest>, usize) {
    let (mut list, evals) = search_rect_chunk_topk(
        m_rows, d, batch_restarts, swaps, threads, seed, current_best_gates, 1, pin,
    );
    (list.pop(), evals)
}

#[allow(clippy::too_many_arguments)]
fn search_rect_chunk_topk(
    m_rows: &[u16],
    d: usize,
    batch_restarts: usize,
    swaps: usize,
    threads: usize,
    seed: u64,
    current_best_gates: usize,
    top_k: usize,
    pin: PinMode,
) -> (Vec<RectLegBest>, usize) {
    let r = m_rows.len();
    let extra_k = d - 16;
    let k = top_k.max(1);
    let local_cap = k.max(1);
    let slack = if k > 1 { 6 } else { 4 };
    let threads = threads.max(1).min(batch_restarts.max(1));
    let next = CachePaddedAtomicUsize::new(0);
    let pins = worker_pin_list(pin, threads, 64 * 1024);

    let results: Vec<(Vec<RectLegBest>, usize)> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let next = &next.inner;
            let pin_cpu = pins[tid];
            handles.push(scope.spawn(move || {
                if let Some(cpu) = pin_cpu {
                    pin_current_thread(cpu);
                }
                let mut evaluated = 0usize;
                let mut local_top: Vec<(usize, u64, Vec<u64>, Vec<u16>)> = Vec::new();
                loop {
                    let id = next.fetch_add(1, Ordering::Relaxed);
                    if id >= batch_restarts {
                        break;
                    }
                    let mut rng = Rng::stream(seed, tid as u64, id as u64);
                    let (b_rows, b_inv) = random_invertible_basis_dim(m_rows, 16, &mut rng);
                    let base_alt = matmul_f2_m16(m_rows, &b_inv);
                    let mut chosen = vec![false; r];
                    for &ri in &b_rows {
                        chosen[ri] = true;
                    }
                    let mut remaining: Vec<usize> = (0..r).filter(|&i| !chosen[i]).collect();
                    remaining.sort_by_key(|&i| std::cmp::Reverse(base_alt[i].count_ones()));
                    let mut extras: Vec<usize> = Vec::with_capacity(extra_k);
                    for _ in 0..extra_k {
                        let pool = remaining.len().min(extra_k + 10);
                        let pick = rng.gen_range_usize(pool);
                        let ri = remaining.remove(pick);
                        chosen[ri] = true;
                        extras.push(ri);
                    }
                    let (mut cur_ex, mut cur_alt, mut cur_cob) =
                        eval_rect_basis(m_rows, &base_alt, &b_rows, &extras);
                    let max_swaps = swaps.min(64);
                    for _ in 0..max_swaps {
                        if cur_ex == r - d || remaining.is_empty() {
                            break;
                        }
                        let ei = rng.gen_range_usize(extra_k);
                        let rj = rng.gen_range_usize(remaining.len());
                        let old_e = extras[ei];
                        let new_e = remaining[rj];
                        extras[ei] = new_e;
                        let (nex, nalt, ncob) =
                            eval_rect_basis(m_rows, &base_alt, &b_rows, &extras);
                        if nex < cur_ex || (nex == cur_ex && rng.gen_bool(0.05)) {
                            remaining[rj] = old_e;
                            cur_ex = nex;
                            cur_alt = nalt;
                            cur_cob = ncob;
                        } else {
                            extras[ei] = old_e;
                        }
                    }
                    evaluated += 1;
                    if local_top.len() < local_cap || cur_ex < local_top.last().unwrap().0 {
                        let h = alt_row_set_hash_u64(&cur_alt);
                        if let Some(pos) = local_top.iter().position(|x| x.1 == h) {
                            if cur_ex < local_top[pos].0 {
                                local_top[pos] = (cur_ex, h, cur_alt, cur_cob);
                                local_top.sort_by_key(|x| x.0);
                            }
                        } else {
                            local_top.push((cur_ex, h, cur_alt, cur_cob));
                            local_top.sort_by_key(|x| x.0);
                            local_top.truncate(local_cap);
                        }
                    }
                }
                let mut cands = Vec::with_capacity(local_top.len());
                for (resid_excess, _, m_alt, cob_rows) in local_top {
                    let circ = greedy_xor_f2(d, &m_alt, 16, seed ^ (tid as u64));
                    let cob_w: usize = cob_rows.iter().map(|&x| x.count_ones() as usize).sum();
                    let g = circ.gate_count();
                    if g <= current_best_gates.saturating_add(slack) {
                        cands.push(RectLegBest {
                            gates: g,
                            resid_excess,
                            cob_w,
                            m_alt,
                            cob_rows,
                            alt_circ: circ,
                        });
                    }
                }
                cands.sort_by_key(|c| (c.gates, c.cob_w));
                cands.truncate(k);
                (cands, evaluated)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut total_eval = 0usize;
    let mut merged: Vec<(u64, RectLegBest)> = Vec::new();
    for (list, e) in results {
        total_eval += e;
        for cand in list {
            let h = alt_row_set_hash_u64(&cand.m_alt);
            if let Some(pos) = merged.iter().position(|(eh, _)| *eh == h) {
                if (cand.gates, cand.cob_w) < (merged[pos].1.gates, merged[pos].1.cob_w) {
                    merged[pos].1 = cand;
                }
            } else {
                merged.push((h, cand));
            }
        }
    }
    merged.sort_by_key(|(_, c)| (c.gates, c.cob_w));
    merged.truncate(k);
    (merged.into_iter().map(|(_, c)| c).collect(), total_eval)
}

#[allow(clippy::too_many_arguments)]
fn checkpoint_sq(
    out_prefix: Option<&Path>,
    dim: usize,
    rank: usize,
    lf16: &[u16],
    rf16: &[u16],
    ptf16: &[u16],
    bl: &SqLegBest,
    br: &SqLegBest,
    bp: &SqLegBest,
    bp_runs: usize,
    threads: usize,
    seed: u64,
    pin: PinMode,
) -> Result<(usize, usize, usize, usize, usize, usize, u64, u64, f64)> {
    let recom_l = matmul_f2_m16(&bl.m_alt, &bl.b_mat);
    let recom_r = matmul_f2_m16(&br.m_alt, &br.b_mat);
    let recom_pt = matmul_f2_m16(&bp.m_alt, &bp.b_mat);
    if recom_l != lf16 || recom_r != rf16 || recom_pt != ptf16 {
        bail!("CoB factorization mismatch");
    }
    let bp_cfg = BpConfig { runs: bp_runs.max(16), slack: 1, prob: 0.5, seed, threads, pin };
    let cob_l_u64: Vec<u64> = bl.b_mat[..dim].iter().map(|&x| x as u64).collect();
    let cob_r_u64: Vec<u64> = br.b_mat[..dim].iter().map(|&x| x as u64).collect();
    let cob_p = transpose_f2_dim(&bp.b_mat, dim);
    let cob_p_u64: Vec<u64> = cob_p[..dim].iter().map(|&x| x as u64).collect();
    let cl_cob = bp_optimize_f2(dim, &cob_l_u64, &bp_cfg);
    let cr_cob = bp_optimize_f2(dim, &cob_r_u64, &bp_cfg);
    let cp_cob = bp_optimize_f2(dim, &cob_p_u64, &bp_cfg);

    let mut alt_p_rows = vec![0u64; dim];
    for (t, &mask) in bp.m_alt.iter().enumerate() {
        for c in 0..dim {
            if (mask >> c) & 1 == 1 {
                alt_p_rows[c] |= 1u64 << t;
            }
        }
    }
    let slp_alt_l = bl.alt_circ.to_slp_string_compact(true);
    let slp_alt_r = br.alt_circ.to_slp_string_compact(true);
    let slp_alt_p = bp.alt_circ.transpose_to_slp();
    let slp_cob_l = cl_cob.to_slp_string_compact(true);
    let slp_cob_r = cr_cob.to_slp_string_compact(true);
    let slp_cob_p = cp_cob.to_slp_string_compact(true);
    let alt_l_u64: Vec<u64> = bl.m_alt.iter().map(|&x| x as u64).collect();
    let alt_r_u64: Vec<u64> = br.m_alt.iter().map(|&x| x as u64).collect();

    let st_al = verify_slp_text_f2(&slp_alt_l, dim, &alt_l_u64)?;
    let st_ar = verify_slp_text_f2(&slp_alt_r, dim, &alt_r_u64)?;
    let st_ap = verify_slp_text_f2(&slp_alt_p, rank, &alt_p_rows)?;
    let st_cl = verify_slp_text_f2(&slp_cob_l, dim, &cob_l_u64)?;
    let st_cr = verify_slp_text_f2(&slp_cob_r, dim, &cob_r_u64)?;
    let st_cp = verify_slp_text_f2(&slp_cob_p, dim, &cob_p_u64)?;

    let core_tot = st_al.total() + st_ar.total() + st_ap.total();
    let (cn, cd, cf) = exact_leading_constant(&[(core_tot, rank - dim)]);

    if let Some(op) = out_prefix {
        let base = op.to_string_lossy();
        SmsMatrix::from_f2_rows(dim, &alt_l_u64).write_sms(Path::new(&format!("{base}-{dim}ALT_L.sms")))?;
        SmsMatrix::from_f2_rows(dim, &alt_r_u64).write_sms(Path::new(&format!("{base}-{dim}ALT_R.sms")))?;
        SmsMatrix::from_f2_rows(rank, &alt_p_rows).write_sms(Path::new(&format!("{base}-{dim}ALT_P.sms")))?;
        SmsMatrix::from_f2_rows(dim, &cob_l_u64).write_sms(Path::new(&format!("{base}-{dim}CoB_L.sms")))?;
        SmsMatrix::from_f2_rows(dim, &cob_r_u64).write_sms(Path::new(&format!("{base}-{dim}CoB_R.sms")))?;
        SmsMatrix::from_f2_rows(dim, &cob_p_u64).write_sms(Path::new(&format!("{base}-{dim}CoB_P.sms")))?;
        write_atomic_text(Path::new(&format!("{base}-{dim}ALT_L.slp")), &slp_alt_l)?;
        write_atomic_text(Path::new(&format!("{base}-{dim}ALT_R.slp")), &slp_alt_r)?;
        write_atomic_text(Path::new(&format!("{base}-{dim}ALT_P.slp")), &slp_alt_p)?;
        write_atomic_text(Path::new(&format!("{base}-{dim}CoB_L.slp")), &slp_cob_l)?;
        write_atomic_text(Path::new(&format!("{base}-{dim}CoB_R.slp")), &slp_cob_r)?;
        write_atomic_text(Path::new(&format!("{base}-{dim}CoB_P.slp")), &slp_cob_p)?;
    }
    Ok((st_al.total(), st_ar.total(), st_ap.total(), st_cl.total(), st_cr.total(), st_cp.total(), cn, cd, cf))
}

#[allow(clippy::too_many_arguments)]
fn checkpoint_rect(
    out_prefix: Option<&Path>,
    d: usize,
    rank: usize,
    lf16: &[u16],
    rf16: &[u16],
    ptf16: &[u16],
    bl: &RectLegBest,
    br: &RectLegBest,
    bp: &RectLegBest,
    bp_runs: usize,
    threads: usize,
    seed: u64,
    pin: PinMode,
) -> Result<(usize, usize, usize, usize, usize, usize, u64, u64, f64)> {
    let recom_l = matmul_f2_rect_d(&bl.m_alt, &bl.cob_rows);
    let recom_r = matmul_f2_rect_d(&br.m_alt, &br.cob_rows);
    let recom_pt = matmul_f2_rect_d(&bp.m_alt, &bp.cob_rows);
    if recom_l != lf16 || recom_r != rf16 || recom_pt != ptf16 {
        bail!("rectangular CoB factorization mismatch");
    }
    let bp_cfg = BpConfig { runs: bp_runs.max(16), slack: 1, prob: 0.4, seed, threads, pin };
    let cob_l_u64: Vec<u64> = bl.cob_rows.iter().map(|&x| x as u64).collect();
    let cob_r_u64: Vec<u64> = br.cob_rows.iter().map(|&x| x as u64).collect();
    let cob_pt_u64: Vec<u64> = bp.cob_rows.iter().map(|&x| x as u64).collect();
    let cl_cob = bp_optimize_f2(16, &cob_l_u64, &bp_cfg);
    let cr_cob = bp_optimize_f2(16, &cob_r_u64, &bp_cfg);
    let cpt_cob = bp_optimize_f2(16, &cob_pt_u64, &bp_cfg);

    let mut alt_p_rows = vec![0u64; d];
    for (t, &mask) in bp.m_alt.iter().enumerate() {
        for c in 0..d {
            if (mask >> c) & 1 == 1 {
                alt_p_rows[c] |= 1u64 << t;
            }
        }
    }
    let mut cob_p_rows = vec![0u64; 16];
    for (j, &mask) in bp.cob_rows.iter().enumerate() {
        for c in 0..16 {
            if (mask >> c) & 1 == 1 {
                cob_p_rows[c] |= 1u64 << j;
            }
        }
    }
    let slp_alt_l = bl.alt_circ.to_slp_string_compact(true);
    let slp_alt_r = br.alt_circ.to_slp_string_compact(true);
    let slp_alt_p = bp.alt_circ.transpose_to_slp();
    let slp_cob_l = cl_cob.to_slp_string_compact(true);
    let slp_cob_r = cr_cob.to_slp_string_compact(true);
    let slp_cob_p = cpt_cob.transpose_to_slp();

    let st_al = verify_slp_text_f2(&slp_alt_l, d, &bl.m_alt)?;
    let st_ar = verify_slp_text_f2(&slp_alt_r, d, &br.m_alt)?;
    let st_ap = verify_slp_text_f2(&slp_alt_p, rank, &alt_p_rows)?;
    let st_cl = verify_slp_text_f2(&slp_cob_l, 16, &cob_l_u64)?;
    let st_cr = verify_slp_text_f2(&slp_cob_r, 16, &cob_r_u64)?;
    let st_cp = verify_slp_text_f2(&slp_cob_p, d, &cob_p_rows)?;

    let (cn, cd, cf) = exact_leading_constant(&[
        (st_al.total(), rank - d),
        (st_ar.total(), rank - d),
        (st_ap.total(), rank - d),
    ]);

    if let Some(op) = out_prefix {
        let base = op.to_string_lossy();
        SmsMatrix::from_f2_rows(d, &bl.m_alt).write_sms(Path::new(&format!("{base}-{d}ALT_L.sms")))?;
        SmsMatrix::from_f2_rows(d, &br.m_alt).write_sms(Path::new(&format!("{base}-{d}ALT_R.sms")))?;
        SmsMatrix::from_f2_rows(rank, &alt_p_rows).write_sms(Path::new(&format!("{base}-{d}ALT_P.sms")))?;
        SmsMatrix::from_f2_rows(16, &cob_l_u64).write_sms(Path::new(&format!("{base}-{d}CoB_L.sms")))?;
        SmsMatrix::from_f2_rows(16, &cob_r_u64).write_sms(Path::new(&format!("{base}-{d}CoB_R.sms")))?;
        SmsMatrix::from_f2_rows(d, &cob_p_rows).write_sms(Path::new(&format!("{base}-{d}CoB_P.sms")))?;
        write_atomic_text(Path::new(&format!("{base}-{d}ALT_L.slp")), &slp_alt_l)?;
        write_atomic_text(Path::new(&format!("{base}-{d}ALT_R.slp")), &slp_alt_r)?;
        write_atomic_text(Path::new(&format!("{base}-{d}ALT_P.slp")), &slp_alt_p)?;
        write_atomic_text(Path::new(&format!("{base}-{d}CoB_L.slp")), &slp_cob_l)?;
        write_atomic_text(Path::new(&format!("{base}-{d}CoB_R.slp")), &slp_cob_r)?;
        write_atomic_text(Path::new(&format!("{base}-{d}CoB_P.slp")), &slp_cob_p)?;
    }
    Ok((st_al.total(), st_ar.total(), st_ap.total(), st_cl.total(), st_cr.total(), st_cp.total(), cn, cd, cf))
}

pub fn run_cob_f2(
    cfg: &CobF2Config,
    stop: &AtomicBool,
    mut on_progress: impl FnMut(&CobF2Progress),
) -> Result<CobF2Summary> {
    let (l, r, p) = load_triple(&cfg.prefix)?;
    let (m, k, pp) = match cfg.dims {
        Some(t) => t,
        None => dims_from_cols(l.cols)?,
    };
    let rank = l.rows;
    if rank > KernelBounds::COB_F2_MAX_RANK_ROWS {
        bail!(
            "cob-f2 specialized bitmask path requires rank <= {}, got {rank}",
            KernelBounds::COB_F2_MAX_RANK_ROWS
        );
    }
    let lf = l.to_f2_rows()?;
    let rf = r.to_f2_rows()?;
    let pf = p.to_f2_rows()?;
    let ptf = p.transpose().to_f2_rows()?;
    verify_brent_f2(&lf, &rf, &pf, m, k, pp)?;

    let lf16: Vec<u16> = lf.iter().map(|&x| x as u16).collect();
    let rf16: Vec<u16> = rf.iter().map(|&x| x as u16).collect();
    let ptf16: Vec<u16> = ptf.iter().map(|&x| x as u16).collect();

    let d = cfg.d;
    if cfg.leg != CobF2Leg::All {
        let (target_u16, target_orig, target_cols, is_p) = match cfg.leg {
            CobF2Leg::L => (&lf16, &lf, l.cols, false),
            CobF2Leg::R => (&rf16, &rf, r.cols, false),
            CobF2Leg::P => (&ptf16, &pf, p.rows, true),
            CobF2Leg::All => unreachable!(),
        };
        if target_cols > KernelBounds::COB_F2_SQUARE_DIM {
            bail!("cob-f2 single-leg supports input dim <= {}, got {target_cols}", KernelBounds::COB_F2_SQUARE_DIM);
        }
        if d < target_cols || d > KernelBounds::COB_F2_RECT_MAX_DIM || d >= rank {
            bail!(
                "--d for leg {} must be in {target_cols}..=min({},{}) (rank={rank}), got {d}",
                cfg.leg.label(),
                KernelBounds::COB_F2_RECT_MAX_DIM,
                rank - 1
            );
        }
        return run_cob_f2_single_leg(
            cfg,
            rank,
            target_cols,
            target_u16,
            target_orig,
            is_p,
            stop,
            &mut on_progress,
        );
    }

    if !(l.cols == r.cols && r.cols == p.rows && l.cols <= KernelBounds::COB_F2_SQUARE_DIM) {
        bail!(
            "cob-f2 --leg all requires equal leg dims <= {} (got L={} R={} P={}); use --leg l|r|p for rectangular <{m},{k},{pp}>",
            KernelBounds::COB_F2_SQUARE_DIM,
            l.cols,
            r.cols,
            p.rows
        );
    }
    let sq_dim = l.cols;
    if d < sq_dim || d > KernelBounds::COB_F2_RECT_MAX_DIM || d >= rank {
        bail!(
            "--d must be in {sq_dim}..=min({},{}) (rank={rank}), got {d}",
            KernelBounds::COB_F2_RECT_MAX_DIM,
            rank - 1
        );
    }

    let start = Instant::now();
    let use_budget = cfg.time_budget_s > 0.0;
    let deadline = use_budget.then(|| start + Duration::from_secs_f64(cfg.time_budget_s));
    let interval = Duration::from_secs_f64(cfg.telemetry_interval_s.max(1.0));
    let mut last_emit = Instant::now() - interval;
    let batch_size = if use_budget {
        (cfg.threads.max(1) * 16).min(512)
    } else {
        cfg.restarts.max(1)
    };
    let mut bases_evaluated = 0usize;
    let mut chunk_idx = 0u64;
    let mut interrupted = false;
    let uniq_nz_u16 = |rows: &[u16]| -> usize {
        let mut s = std::collections::HashSet::with_capacity(rows.len());
        for &r in rows {
            if r != 0 {
                s.insert(r);
            }
        }
        s.len()
    };
    let floor_leg = rank - d;
    let stop_floor_l = uniq_nz_u16(&lf16).saturating_sub(d);
    let stop_floor_r = uniq_nz_u16(&rf16).saturating_sub(d);
    let stop_floor_p = uniq_nz_u16(&ptf16).saturating_sub(d);
    let stop_floor_core = stop_floor_l + stop_floor_r + stop_floor_p + floor_leg;

    let mut last_s: Option<(usize, usize, usize, usize, usize, usize, u64, u64, f64)> = None;

    if d == sq_dim {
        let mut best_l: Option<SqLegBest> = None;
        let mut best_r: Option<SqLegBest> = None;
        let mut best_p: Option<SqLegBest> = None;
        loop {
            let cs = cfg.seed.wrapping_add(chunk_idx.wrapping_mul(0x517C_C1B7_2722_0A95));
            let (cl, el) = if best_l.as_ref().is_some_and(|b| b.gates <= stop_floor_l) {
                (None, 0)
            } else {
                search_sq_chunk(&lf16, sq_dim, batch_size, cfg.swaps, cfg.threads, cs, best_l.as_ref().map_or(usize::MAX, |b| b.gates), cfg.pin)
            };
            let (cr, er) = if best_r.as_ref().is_some_and(|b| b.gates <= stop_floor_r) {
                (None, 0)
            } else {
                search_sq_chunk(&rf16, sq_dim, batch_size, cfg.swaps, cfg.threads, cs ^ 0x1111, best_r.as_ref().map_or(usize::MAX, |b| b.gates), cfg.pin)
            };
            let (cp, ep) = if best_p.as_ref().is_some_and(|b| b.gates <= stop_floor_p) {
                (None, 0)
            } else {
                search_sq_chunk(&ptf16, sq_dim, batch_size, cfg.swaps, cfg.threads, cs ^ 0x2222, best_p.as_ref().map_or(usize::MAX, |b| b.gates), cfg.pin)
            };
            bases_evaluated += el + er + ep;
            let mut improved = false;
            if let Some(c) = cl && best_l.as_ref().is_none_or(|b| (c.gates, c.cob_w) < (b.gates, b.cob_w)) {
                best_l = Some(c);
                improved = true;
            }
            if let Some(c) = cr && best_r.as_ref().is_none_or(|b| (c.gates, c.cob_w) < (b.gates, b.cob_w)) {
                best_r = Some(c);
                improved = true;
            }
            if let Some(c) = cp && best_p.as_ref().is_none_or(|b| (c.gates, c.cob_w) < (b.gates, b.cob_w)) {
                best_p = Some(c);
                improved = true;
            }
            let elapsed_s = start.elapsed().as_secs_f64();
            if improved && best_l.is_some() && best_r.is_some() && best_p.is_some() {
                let s = checkpoint_sq(
                    cfg.out_prefix.as_deref(),
                    sq_dim,
                    rank,
                    &lf16,
                    &rf16,
                    &ptf16,
                    best_l.as_ref().unwrap(),
                    best_r.as_ref().unwrap(),
                    best_p.as_ref().unwrap(),
                    cfg.bp_runs,
                    cfg.threads,
                    cs ^ 0x3333,
                    cfg.pin,
                )?;
                last_s = Some(s);
            }
            if let Some(s) = last_s && last_emit.elapsed() >= interval {
                on_progress(&CobF2Progress {
                    status: "running",
                    elapsed_s,
                    d,
                    rank,
                    core_l: s.0,
                    core_r: s.1,
                    core_p: s.2,
                    cob_l: s.3,
                    cob_r: s.4,
                    cob_p: s.5,
                    c_num: s.6,
                    c_den: s.7,
                    c_val: s.8,
                    bases_evaluated,
                });
                last_emit = Instant::now();
            }
            chunk_idx += 1;
            if stop.load(Ordering::Relaxed) {
                interrupted = true;
                break;
            }
            if let Some(dl) = deadline {
                if Instant::now() >= dl {
                    break;
                }
            } else {
                break;
            }
        }
    } else {
        let mut best_l: Option<RectLegBest> = None;
        let mut best_r: Option<RectLegBest> = None;
        let mut best_p: Option<RectLegBest> = None;
        loop {
            let cs = cfg.seed.wrapping_add(chunk_idx.wrapping_mul(0x517C_C1B7_2722_0A95));
            let (cl, el) = if best_l.as_ref().is_some_and(|b| b.gates <= stop_floor_l) {
                (None, 0)
            } else {
                search_rect_chunk(&lf16, d, batch_size, cfg.swaps, cfg.threads, cs, best_l.as_ref().map_or(usize::MAX, |b| b.gates), cfg.pin)
            };
            let (cr, er) = if best_r.as_ref().is_some_and(|b| b.gates <= stop_floor_r) {
                (None, 0)
            } else {
                search_rect_chunk(&rf16, d, batch_size, cfg.swaps, cfg.threads, cs ^ 0x1111, best_r.as_ref().map_or(usize::MAX, |b| b.gates), cfg.pin)
            };
            let (cp, ep) = if best_p.as_ref().is_some_and(|b| b.gates <= stop_floor_p) {
                (None, 0)
            } else {
                search_rect_chunk(&ptf16, d, batch_size, cfg.swaps, cfg.threads, cs ^ 0x2222, best_p.as_ref().map_or(usize::MAX, |b| b.gates), cfg.pin)
            };
            bases_evaluated += el + er + ep;
            let mut improved = false;
            if let Some(c) = cl && best_l.as_ref().is_none_or(|b| (c.gates, c.resid_excess, c.cob_w) < (b.gates, b.resid_excess, b.cob_w)) {
                best_l = Some(c);
                improved = true;
            }
            if let Some(c) = cr && best_r.as_ref().is_none_or(|b| (c.gates, c.resid_excess, c.cob_w) < (b.gates, b.resid_excess, b.cob_w)) {
                best_r = Some(c);
                improved = true;
            }
            if let Some(c) = cp && best_p.as_ref().is_none_or(|b| (c.gates, c.resid_excess, c.cob_w) < (b.gates, b.resid_excess, b.cob_w)) {
                best_p = Some(c);
                improved = true;
            }
            let elapsed_s = start.elapsed().as_secs_f64();
            if improved && best_l.is_some() && best_r.is_some() && best_p.is_some() {
                let s = checkpoint_rect(
                    cfg.out_prefix.as_deref(),
                    d,
                    rank,
                    &lf16,
                    &rf16,
                    &ptf16,
                    best_l.as_ref().unwrap(),
                    best_r.as_ref().unwrap(),
                    best_p.as_ref().unwrap(),
                    cfg.bp_runs,
                    cfg.threads,
                    cs ^ 0x3333,
                    cfg.pin,
                )?;
                last_s = Some(s);
            }
            if let Some(s) = last_s && last_emit.elapsed() >= interval {
                on_progress(&CobF2Progress {
                    status: "running",
                    elapsed_s,
                    d,
                    rank,
                    core_l: s.0,
                    core_r: s.1,
                    core_p: s.2,
                    cob_l: s.3,
                    cob_r: s.4,
                    cob_p: s.5,
                    c_num: s.6,
                    c_den: s.7,
                    c_val: s.8,
                    bases_evaluated,
                });
                last_emit = Instant::now();
            }
            chunk_idx += 1;
            if stop.load(Ordering::Relaxed) {
                interrupted = true;
                break;
            }
            if last_s.is_some_and(|s| s.0 + s.1 + s.2 <= stop_floor_core) {
                break;
            }
            if let Some(dl) = deadline {
                if Instant::now() >= dl {
                    break;
                }
            } else {
                break;
            }
        }
    }

    let s = last_s.context("cob-f2 did not produce a valid basis triple")?;
    let elapsed_s = start.elapsed().as_secs_f64();
    on_progress(&CobF2Progress {
        status: if interrupted { "interrupted" } else { "completed" },
        elapsed_s,
        d,
        rank,
        core_l: s.0,
        core_r: s.1,
        core_p: s.2,
        cob_l: s.3,
        cob_r: s.4,
        cob_p: s.5,
        c_num: s.6,
        c_den: s.7,
        c_val: s.8,
        bases_evaluated,
    });
    Ok(CobF2Summary {
        rank,
        d: [d, d, d],
        core_l: s.0,
        core_r: s.1,
        core_p: s.2,
        cob_l: s.3,
        cob_r: s.4,
        cob_p: s.5,
        c_num: s.6,
        c_den: s.7,
        c_val: s.8,
        bases_evaluated,
        elapsed_s,
        interrupted,
    })
}

/// Build and strictly verify a single-leg checkpoint entry from a raw factorization.
#[allow(clippy::too_many_arguments)]
fn build_verified_single_leg_entry(
    d: usize,
    rank: usize,
    orig_cols: usize,
    m_alt_rows: Vec<u64>,
    cob_work_rows: Vec<u64>,
    alt_work_circ: &F2Circuit,
    target_orig: &[u64],
    is_p: bool,
    bp_runs: usize,
    threads: usize,
    seed: u64,
    pin: PinMode,
) -> Result<TopKLegEntry> {
    let bp_cfg = BpConfig { runs: bp_runs.max(16), slack: 1, prob: 0.4, seed, threads, pin };
    let cob_work_circ = bp_optimize_f2(orig_cols, &cob_work_rows, &bp_cfg);
    let (alt_cols, alt_rows, alt_slp, cob_cols, cob_rows, cob_slp) = if is_p {
        let alt_p = transpose_f2_u64(&m_alt_rows, d);
        let cob_p = transpose_f2_u64(&cob_work_rows, orig_cols);
        (
            rank,
            alt_p,
            alt_work_circ.transpose_to_slp(),
            d,
            cob_p,
            cob_work_circ.transpose_to_slp(),
        )
    } else {
        (
            d,
            m_alt_rows.clone(),
            alt_work_circ.to_slp_string_compact(true),
            orig_cols,
            cob_work_rows.clone(),
            cob_work_circ.to_slp_string_compact(true),
        )
    };
    verify_cob_factorization_f2(&alt_rows, alt_cols, &cob_rows, cob_cols, target_orig, is_p)?;
    let st_alt = verify_slp_text_f2(&alt_slp, alt_cols, &alt_rows)?;
    let st_cob = verify_slp_text_f2(&cob_slp, cob_cols, &cob_rows)?;
    let alt_hash = alt_row_set_hash_u64(&m_alt_rows);
    Ok(TopKLegEntry {
        alt_hash,
        alt_ops: st_alt.total(),
        cob_ops: st_cob.total(),
        alt_cols,
        alt_rows,
        alt_slp,
        cob_cols,
        cob_rows,
        cob_slp,
    })
}

fn write_single_leg_topk(out_prefix: &Path, leg: CobF2Leg, pool: &[TopKLegEntry]) -> Result<()> {
    let base = out_prefix.to_string_lossy();
    let leg_lbl = leg.label();
    for (idx, e) in pool.iter().enumerate() {
        SmsMatrix::from_f2_rows(e.alt_cols, &e.alt_rows)
            .write_sms(Path::new(&format!("{base}_top{idx}_ALT_{leg_lbl}.sms")))?;
        SmsMatrix::from_f2_rows(e.cob_cols, &e.cob_rows)
            .write_sms(Path::new(&format!("{base}_top{idx}_CoB_{leg_lbl}.sms")))?;
        write_atomic_text(Path::new(&format!("{base}_top{idx}_ALT_{leg_lbl}.slp")), &e.alt_slp)?;
        write_atomic_text(Path::new(&format!("{base}_top{idx}_CoB_{leg_lbl}.slp")), &e.cob_slp)?;
    }
    Ok(())
}

fn run_cob_f2_single_leg(
    cfg: &CobF2Config,
    rank: usize,
    target_cols: usize,
    target_u16: &[u16],
    target_orig: &[u64],
    is_p: bool,
    stop: &AtomicBool,
    on_progress: &mut impl FnMut(&CobF2Progress),
) -> Result<CobF2Summary> {
    let d = cfg.d;
    let top_k = cfg.top_k.max(1);
    let floor_leg = rank - d;
    let uniq_nz = {
        let mut s = std::collections::HashSet::with_capacity(target_u16.len());
        for &r in target_u16 {
            if r != 0 {
                s.insert(r);
            }
        }
        s.len()
    };
    let stop_floor_leg = uniq_nz.saturating_sub(d) + if is_p { floor_leg } else { 0 };
    let start = Instant::now();
    let use_budget = cfg.time_budget_s > 0.0;
    let deadline = use_budget.then(|| start + Duration::from_secs_f64(cfg.time_budget_s));
    let interval = Duration::from_secs_f64(cfg.telemetry_interval_s.max(1.0));
    let mut last_emit = Instant::now() - interval;
    let batch_size = if use_budget {
        (cfg.threads.max(1) * 16).min(512)
    } else {
        cfg.restarts.max(1)
    };
    let mut bases_evaluated = 0usize;
    let mut chunk_idx = 0u64;
    let mut interrupted = false;
    let mut pool: Vec<TopKLegEntry> = Vec::new();
    let leg_seed_xor = match cfg.leg {
        CobF2Leg::L => 0x0u64,
        CobF2Leg::R => 0x1111u64,
        CobF2Leg::P => 0x2222u64,
        CobF2Leg::All => 0x0u64,
    };

    loop {
        let cs = cfg
            .seed
            .wrapping_add(chunk_idx.wrapping_mul(0x517C_C1B7_2722_0A95))
            ^ leg_seed_xor;
        let cutoff = if pool.len() < top_k {
            usize::MAX
        } else {
            pool.last().unwrap().alt_ops
        };
        let mut changed = false;
        if d == target_cols {
            let (cands, evals) = search_sq_chunk_topk(
                target_u16,
                target_cols,
                batch_size,
                cfg.swaps,
                cfg.threads,
                cs,
                cutoff,
                top_k,
                cfg.pin,
            );
            bases_evaluated += evals;
            for (ci, c) in cands.into_iter().enumerate() {
                let m_alt_u64: Vec<u64> = c.m_alt.iter().map(|&x| x as u64).collect();
                let cob_u64: Vec<u64> = c.b_mat[..target_cols].iter().map(|&x| x as u64).collect();
                let entry = build_verified_single_leg_entry(
                    d,
                    rank,
                    target_cols,
                    m_alt_u64,
                    cob_u64,
                    &c.alt_circ,
                    target_orig,
                    is_p,
                    cfg.bp_runs,
                    cfg.threads,
                    cs ^ 0x3333 ^ (ci as u64),
                    cfg.pin,
                )?;
                if insert_top_k(&mut pool, entry, top_k) {
                    changed = true;
                }
            }
        } else {
            let (cands, evals) = search_rect_chunk_topk(
                target_u16,
                d,
                batch_size,
                cfg.swaps,
                cfg.threads,
                cs,
                cutoff,
                top_k,
                cfg.pin,
            );
            bases_evaluated += evals;
            for (ci, c) in cands.into_iter().enumerate() {
                let cob_u64: Vec<u64> = c.cob_rows.iter().map(|&x| x as u64).collect();
                let entry = build_verified_single_leg_entry(
                    d,
                    rank,
                    target_cols,
                    c.m_alt,
                    cob_u64,
                    &c.alt_circ,
                    target_orig,
                    is_p,
                    cfg.bp_runs,
                    cfg.threads,
                    cs ^ 0x3333 ^ (ci as u64),
                    cfg.pin,
                )?;
                if insert_top_k(&mut pool, entry, top_k) {
                    changed = true;
                }
            }
        }
        if changed && let Some(ref op) = cfg.out_prefix {
            write_single_leg_topk(op, cfg.leg, &pool)?;
        }
        let elapsed_s = start.elapsed().as_secs_f64();
        if let Some(best) = pool.first()
            && last_emit.elapsed() >= interval
        {
            let (cl, cr, cp, cbl, cbr, cbp) = match cfg.leg {
                CobF2Leg::L => (best.alt_ops, 0, 0, best.cob_ops, 0, 0),
                CobF2Leg::R => (0, best.alt_ops, 0, 0, best.cob_ops, 0),
                CobF2Leg::P => (0, 0, best.alt_ops, 0, 0, best.cob_ops),
                CobF2Leg::All => unreachable!(),
            };
            let (cn, cd, cf) = exact_leading_constant(&[(best.alt_ops, floor_leg)]);
            on_progress(&CobF2Progress {
                status: "running",
                elapsed_s,
                d,
                rank,
                core_l: cl,
                core_r: cr,
                core_p: cp,
                cob_l: cbl,
                cob_r: cbr,
                cob_p: cbp,
                c_num: cn,
                c_den: cd,
                c_val: cf,
                bases_evaluated,
            });
            last_emit = Instant::now();
        }
        chunk_idx += 1;
        if stop.load(Ordering::Relaxed) {
            interrupted = true;
            break;
        }
        if pool.len() >= top_k && pool.last().is_some_and(|e| e.alt_ops <= stop_floor_leg) {
            break;
        }
        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                break;
            }
        } else {
            break;
        }
    }

    let best = pool
        .first()
        .context("cob-f2 single-leg search did not produce a valid basis")?;
    if let Some(ref op) = cfg.out_prefix {
        write_single_leg_topk(op, cfg.leg, &pool)?;
    }
    let (cl, cr, cp, cbl, cbr, cbp) = match cfg.leg {
        CobF2Leg::L => (best.alt_ops, 0, 0, best.cob_ops, 0, 0),
        CobF2Leg::R => (0, best.alt_ops, 0, 0, best.cob_ops, 0),
        CobF2Leg::P => (0, 0, best.alt_ops, 0, 0, best.cob_ops),
        CobF2Leg::All => unreachable!(),
    };
    let (cn, cd, cf) = exact_leading_constant(&[(best.alt_ops, floor_leg)]);
    let elapsed_s = start.elapsed().as_secs_f64();
    on_progress(&CobF2Progress {
        status: if interrupted { "interrupted" } else { "completed" },
        elapsed_s,
        d,
        rank,
        core_l: cl,
        core_r: cr,
        core_p: cp,
        cob_l: cbl,
        cob_r: cbr,
        cob_p: cbp,
        c_num: cn,
        c_den: cd,
        c_val: cf,
        bases_evaluated,
    });
    Ok(CobF2Summary {
        rank,
        d: [d, d, d],
        core_l: cl,
        core_r: cr,
        core_p: cp,
        cob_l: cbl,
        cob_r: cbr,
        cob_p: cbp,
        c_num: cn,
        c_den: cd,
        c_val: cf,
        bases_evaluated,
        elapsed_s,
        interrupted,
    })
}

// ---------------------------------------------------------------------------
// Exact F_2 reverse-peeling triangle DAGs (`cob-exact-f2`)
// ---------------------------------------------------------------------------

fn rank_f2_u16(vecs: &[u16]) -> usize {
    let mut piv = [0u16; 16];
    let mut rk = 0usize;
    for &v in vecs {
        let mut x = v;
        for &p in &piv[..rk] {
            let lsb = p.trailing_zeros();
            if (x >> lsb) & 1 == 1 {
                x ^= p;
            }
        }
        if x != 0 {
            piv[rk] = x;
            rk += 1;
            if rk == 16 {
                return 16;
            }
        }
    }
    rk
}

fn find_best_exact_triangle_dags(
    m_rows: &[u16],
    trials: usize,
    keep: usize,
    seed: u64,
) -> Result<Vec<(Vec<usize>, Vec<(usize, usize, usize)>, usize, usize)>> {
    let n = m_rows.len();
    if n > 64 {
        bail!("exact triangle-DAG subset mask supports up to 64 rows, got {n}");
    }
    let mut idx_map: HashMap<u16, usize> = HashMap::with_capacity(n);
    for (i, &v) in m_rows.iter().enumerate() {
        idx_map.insert(v, i);
    }
    let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    for i in 0..n {
        for j in (i + 1)..n {
            if let Some(&k) = idx_map.get(&(m_rows[i] ^ m_rows[j]))
                && k > j
            {
                adj[i].push((j, k));
                adj[j].push((i, k));
                adj[k].push((i, j));
            }
        }
    }

    let mut best_d = usize::MAX;
    let mut seen: HashMap<u64, (usize, Vec<usize>, Vec<(usize, usize, usize)>)> = HashMap::new();
    let mut rng = Rng::from_seed(seed);
    let mut rem_buf: Vec<u16> = Vec::with_capacity(n);

    for t in 0..trials.max(1) {
        let mut alive = vec![true; n];
        let mut rev_ops: Vec<(usize, usize, usize)> = Vec::new();
        loop {
            let mut cands: Vec<(usize, u32, usize, usize, usize)> = Vec::new();
            for u in 0..n {
                if !alive[u] {
                    continue;
                }
                for &(a, b) in &adj[u] {
                    if alive[a] && alive[b] {
                        let score = if t % 3 == 0 {
                            adj[u].len()
                        } else if t % 3 == 1 {
                            100usize.saturating_sub(m_rows[u].count_ones() as usize)
                        } else {
                            0
                        };
                        cands.push((score, rng.next_u32(), u, a, b));
                        break;
                    }
                }
            }
            if cands.is_empty() {
                break;
            }
            cands.sort_unstable();
            let mut peeled = false;
            for (_, _, u, a, b) in cands {
                rem_buf.clear();
                for (i, &ok) in alive.iter().enumerate() {
                    if ok && i != u {
                        rem_buf.push(m_rows[i]);
                    }
                }
                if rank_f2_u16(&rem_buf) == 16 {
                    alive[u] = false;
                    rev_ops.push((u, a, b));
                    peeled = true;
                    break;
                }
            }
            if !peeled {
                break;
            }
        }
        let mut s_mask = 0u64;
        let mut s_idx = Vec::new();
        let mut cob_nnz = 0usize;
        for (i, &ok) in alive.iter().enumerate() {
            if ok {
                s_mask |= 1u64 << i;
                s_idx.push(i);
                cob_nnz += m_rows[i].count_ones() as usize;
            }
        }
        let d = s_idx.len();
        if d < best_d {
            best_d = d;
            seen.clear();
        }
        if d == best_d && !seen.contains_key(&s_mask) {
            rev_ops.reverse();
            seen.insert(s_mask, (cob_nnz, s_idx, rev_ops));
        }
    }
    if seen.is_empty() {
        bail!("failed to build triangle DAG");
    }
    let mut cands: Vec<(usize, Vec<usize>, Vec<(usize, usize, usize)>)> =
        seen.into_values().collect();
    cands.sort_by_key(|c| c.0);
    let take_front = keep.max(1).min(cands.len());
    Ok(cands
        .drain(..take_front)
        .map(|(_, s_idx, ops)| {
            let d = s_idx.len();
            let q = ops.len();
            (s_idx, ops, d, q)
        })
        .collect())
}

fn build_exact_dag_leg(
    m_rows: &[u16],
    s_idx: &[usize],
    ops: &[(usize, usize, usize)],
) -> Result<(Vec<u64>, Vec<u16>, F2Circuit)> {
    let n = m_rows.len();
    let d = s_idx.len();
    let mut cob_rows: Vec<u16> = Vec::with_capacity(d);
    let mut sig_of: Vec<Option<usize>> = vec![None; n];
    let mut alt_rows: Vec<u64> = vec![0u64; n];
    for (slot, &ri) in s_idx.iter().enumerate() {
        cob_rows.push(m_rows[ri]);
        sig_of[ri] = Some(slot);
        alt_rows[ri] = 1u64 << slot;
    }
    let mut gates = Vec::with_capacity(ops.len());
    for &(u, a, b) in ops {
        let sa = sig_of[a].context("DAG input a not ready")?;
        let sb = sig_of[b].context("DAG input b not ready")?;
        let new_sig = d + gates.len();
        gates.push((sa, sb));
        sig_of[u] = Some(new_sig);
        alt_rows[u] = alt_rows[a] ^ alt_rows[b];
        if (m_rows[a] ^ m_rows[b]) != m_rows[u] {
            bail!("triangle DAG invariant failed at row {u}");
        }
    }
    let outputs: Vec<Option<usize>> = sig_of;
    if outputs.iter().any(Option::is_none) {
        bail!("triangle DAG missed an output row");
    }
    Ok((alt_rows, cob_rows, F2Circuit { n_in: d, gates, outputs }.prune()))
}

fn select_best_exact_dag_leg(
    m_rows: &[u16],
    trials: usize,
    bp_runs: usize,
    threads: usize,
    seed: u64,
) -> Result<(Vec<u64>, Vec<u16>, F2Circuit, F2Circuit, usize, usize)> {
    let cands = find_best_exact_triangle_dags(m_rows, trials, 48, seed)?;
    let screen_runs = bp_runs.clamp(16, 48);
    let mut best_cob: Option<(usize, usize, Vec<usize>, Vec<(usize, usize, usize)>, F2Circuit)> = None;
    for (ci, (s_idx, ops, _, _)) in cands.into_iter().enumerate() {
        let cob_u64: Vec<u64> = s_idx.iter().map(|&i| m_rows[i] as u64).collect();
        let cfg = BpConfig {
            runs: screen_runs,
            slack: 1,
            prob: 0.4,
            seed: seed ^ 0x9e3779b97f4a7c15u64.wrapping_mul((ci as u64) + 1),
            threads,
            pin: PinMode::Off,
        };
        let circ = bp_optimize_f2(16, &cob_u64, &cfg);
        let c_ops = circ.gate_count();
        let c_nnz: usize = cob_u64.iter().map(|x| x.count_ones() as usize).sum();
        if best_cob.as_ref().is_none_or(|b| (c_ops, c_nnz) < (b.0, b.1)) {
            best_cob = Some((c_ops, c_nnz, s_idx, ops, circ));
        }
    }
    let (_, _, s_idx, ops, mut best_circ) = best_cob.context("no exact DAG candidate selected")?;
    let (alt, cob, alt_circ) = build_exact_dag_leg(m_rows, &s_idx, &ops)?;
    let cob_u64: Vec<u64> = cob.iter().map(|&x| x as u64).collect();
    if bp_runs > screen_runs {
        let cfg = BpConfig { runs: bp_runs, slack: 1, prob: 0.4, seed: seed ^ 0x3333, threads, pin: PinMode::Off };
        let polished = bp_optimize_f2(16, &cob_u64, &cfg);
        if polished.gate_count() < best_circ.gate_count() {
            best_circ = polished;
        }
    }
    Ok((alt, cob, alt_circ, best_circ, s_idx.len(), ops.len()))
}

pub fn run_cob_exact_f2(
    prefix: &Path,
    trials: usize,
    bp_runs: usize,
    threads: usize,
    seed: u64,
    out_prefix: Option<&Path>,
) -> Result<CobF2Summary> {
    let t0 = Instant::now();
    let (l, r, p) = load_triple(prefix)?;
    let (m, k, pp) = dims_from_cols(l.cols)?;
    let rank = l.rows;
    if m * pp != 16 {
        bail!("cob-exact-f2 targets 4x4 (m*p=16), got {}", m * pp);
    }
    let lf = l.to_f2_rows()?;
    let rf = r.to_f2_rows()?;
    let pf = p.to_f2_rows()?;
    let ptf = p.transpose().to_f2_rows()?;
    verify_brent_f2(&lf, &rf, &pf, m, k, pp)?;

    let lf16: Vec<u16> = lf.iter().map(|&x| x as u16).collect();
    let rf16: Vec<u16> = rf.iter().map(|&x| x as u16).collect();
    let ptf16: Vec<u16> = ptf.iter().map(|&x| x as u16).collect();

    let (alt_l, cob_l, cl_alt, cl_cob, dl, _ql) = select_best_exact_dag_leg(&lf16, trials, bp_runs, threads, seed)?;
    let (alt_r, cob_r, cr_alt, cr_cob, dr, _qr) = select_best_exact_dag_leg(&rf16, trials, bp_runs, threads, seed ^ 0x1111)?;
    let (alt_pt, cob_pt, cpt_alt, cpt_cob, dp, _qp) = select_best_exact_dag_leg(&ptf16, trials, bp_runs, threads, seed ^ 0x2222)?;

    if matmul_f2_rect_d(&alt_l, &cob_l) != lf16
        || matmul_f2_rect_d(&alt_r, &cob_r) != rf16
        || matmul_f2_rect_d(&alt_pt, &cob_pt) != ptf16
    {
        bail!("exact triangle-DAG factorization mismatch");
    }

    let cob_l_u64: Vec<u64> = cob_l.iter().map(|&x| x as u64).collect();
    let cob_r_u64: Vec<u64> = cob_r.iter().map(|&x| x as u64).collect();
    let mut alt_p_rows = vec![0u64; dp];
    for (t, &mask) in alt_pt.iter().enumerate() {
        for c in 0..dp {
            if (mask >> c) & 1 == 1 {
                alt_p_rows[c] |= 1u64 << t;
            }
        }
    }
    let mut cob_p_rows = vec![0u64; 16];
    for (j, &mask) in cob_pt.iter().enumerate() {
        for c in 0..16 {
            if (mask >> c) & 1 == 1 {
                cob_p_rows[c] |= 1u64 << j;
            }
        }
    }
    let slp_alt_l = cl_alt.to_slp_string_compact(true);
    let slp_alt_r = cr_alt.to_slp_string_compact(true);
    let slp_alt_p = cpt_alt.transpose_to_slp();
    let slp_cob_l = cl_cob.to_slp_string_compact(true);
    let slp_cob_r = cr_cob.to_slp_string_compact(true);
    let slp_cob_p = cpt_cob.transpose_to_slp();

    let st_al = verify_slp_text_f2(&slp_alt_l, dl, &alt_l)?;
    let st_ar = verify_slp_text_f2(&slp_alt_r, dr, &alt_r)?;
    let st_ap = verify_slp_text_f2(&slp_alt_p, rank, &alt_p_rows)?;
    let st_cl = verify_slp_text_f2(&slp_cob_l, 16, &cob_l_u64)?;
    let st_cr = verify_slp_text_f2(&slp_cob_r, 16, &cob_r_u64)?;
    let st_cp = verify_slp_text_f2(&slp_cob_p, dp, &cob_p_rows)?;

    let (cn, cd, cf) = exact_leading_constant(&[
        (st_al.total(), rank - dl),
        (st_ar.total(), rank - dr),
        (st_ap.total(), rank - dp),
    ]);

    if let Some(op) = out_prefix {
        let base = op.to_string_lossy();
        SmsMatrix::from_f2_rows(dl, &alt_l).write_sms(Path::new(&format!("{base}-ALT_L.sms")))?;
        SmsMatrix::from_f2_rows(dr, &alt_r).write_sms(Path::new(&format!("{base}-ALT_R.sms")))?;
        SmsMatrix::from_f2_rows(rank, &alt_p_rows).write_sms(Path::new(&format!("{base}-ALT_P.sms")))?;
        SmsMatrix::from_f2_rows(16, &cob_l_u64).write_sms(Path::new(&format!("{base}-CoB_L.sms")))?;
        SmsMatrix::from_f2_rows(16, &cob_r_u64).write_sms(Path::new(&format!("{base}-CoB_R.sms")))?;
        SmsMatrix::from_f2_rows(dp, &cob_p_rows).write_sms(Path::new(&format!("{base}-CoB_P.sms")))?;
        write_atomic_text(Path::new(&format!("{base}-ALT_L.slp")), &slp_alt_l)?;
        write_atomic_text(Path::new(&format!("{base}-ALT_R.slp")), &slp_alt_r)?;
        write_atomic_text(Path::new(&format!("{base}-ALT_P.slp")), &slp_alt_p)?;
        write_atomic_text(Path::new(&format!("{base}-CoB_L.slp")), &slp_cob_l)?;
        write_atomic_text(Path::new(&format!("{base}-CoB_R.slp")), &slp_cob_r)?;
        write_atomic_text(Path::new(&format!("{base}-CoB_P.slp")), &slp_cob_p)?;
    }

    Ok(CobF2Summary {
        rank,
        d: [dl, dr, dp],
        core_l: st_al.total(),
        core_r: st_ar.total(),
        core_p: st_ap.total(),
        cob_l: st_cl.total(),
        cob_r: st_cr.total(),
        cob_p: st_cp.total(),
        c_num: cn,
        c_den: cd,
        c_val: cf,
        bases_evaluated: trials * 3,
        elapsed_s: t0.elapsed().as_secs_f64(),
        interrupted: false,
    })
}

// ---------------------------------------------------------------------------
// GL_4(F_2)^3 isotropy sweep (`cob-iso-f2`)
// ---------------------------------------------------------------------------

fn inv_gl4_f2(m: [u8; 4]) -> Option<[u8; 4]> {
    let mut a = m;
    let mut inv = [1u8, 2, 4, 8];
    for col in 0..4 {
        let p = (col..4).find(|&r| ((a[r] >> col) & 1) == 1)?;
        a.swap(col, p);
        inv.swap(col, p);
        for r in 0..4 {
            if r != col && ((a[r] >> col) & 1) == 1 {
                a[r] ^= a[col];
                inv[r] ^= inv[col];
            }
        }
    }
    Some(inv)
}

fn transp_gl4_f2(m: [u8; 4]) -> [u8; 4] {
    let mut t = [0u8; 4];
    for (r, &mr) in m.iter().enumerate() {
        for c in 0..4 {
            if ((mr >> c) & 1) == 1 {
                t[c] |= 1u8 << r;
            }
        }
    }
    t
}

fn kron_4x4_f2(a: [u8; 4], b: [u8; 4]) -> [u16; 16] {
    let mut out = [0u16; 16];
    for i in 0..4 {
        for j in 0..4 {
            let mut row = 0u16;
            for ip in 0..4 {
                if ((a[i] >> ip) & 1) == 1 {
                    row |= (b[j] as u16) << (ip * 4);
                }
            }
            out[i * 4 + j] = row;
        }
    }
    out
}

#[inline]
fn vec_mul_16_f2(v: u16, m: &[u16; 16]) -> u16 {
    let mut out = 0u16;
    let mut x = v;
    while x != 0 {
        let bit = x.trailing_zeros() as usize;
        out ^= m[bit];
        x &= x - 1;
    }
    out
}

#[inline]
pub(crate) fn cob_metrics_f2_portable(rows: &[u16], m: &[u16; 16]) -> (usize, usize) {
    let mut nnz = 0usize;
    let mut canon = 0usize;
    for &row in rows {
        let v = vec_mul_16_f2(row, m);
        let w = v.count_ones() as usize;
        nnz += w;
        if w == 1 {
            canon += 1;
        }
    }
    (nnz, canon)
}

fn all_gl4_f2() -> Vec<([u8; 4], [u8; 4])> {
    let mut out = Vec::with_capacity(20160);
    for r0 in 1u8..16 {
        for r1 in 1u8..16 {
            if r1 == r0 {
                continue;
            }
            let span1 = r0 ^ r1;
            for r2 in 1u8..16 {
                if r2 == r0 || r2 == r1 || r2 == span1 {
                    continue;
                }
                let s02 = r0 ^ r2;
                let s12 = r1 ^ r2;
                let s012 = span1 ^ r2;
                for r3 in 1u8..16 {
                    if r3 == r0 || r3 == r1 || r3 == span1 || r3 == r2 || r3 == s02 || r3 == s12 || r3 == s012 {
                        continue;
                    }
                    let m = [r0, r1, r2, r3];
                    out.push((m, inv_gl4_f2(m).unwrap()));
                }
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn run_cob_iso_f2(
    prefix: &Path,
    time_budget_s: u64,
    threads: usize,
    bp_runs: usize,
    seed: u64,
    top_k: usize,
    out_prefix: Option<&Path>,
    pin: PinMode,
    stop: &AtomicBool,
) -> Result<CobF2Summary> {
    let (l, r, p) = load_triple(prefix)?;
    let (m, k, pp) = dims_from_cols(l.cols)?;
    let rank = l.rows;
    if m * pp != 16 || k != 4 {
        bail!("cob-iso-f2 targets 4x4 matrix multiplication");
    }
    let lf: Vec<u16> = l.to_f2_rows()?.into_iter().map(|x| x as u16).collect();
    let rf: Vec<u16> = r.to_f2_rows()?.into_iter().map(|x| x as u16).collect();
    let pf = p.to_f2_rows()?;
    let ptf: Vec<u16> = p.transpose().to_f2_rows()?.into_iter().map(|x| x as u16).collect();
    verify_brent_f2(
        &lf.iter().map(|&x| x as u64).collect::<Vec<_>>(),
        &rf.iter().map(|&x| x as u64).collect::<Vec<_>>(),
        &pf,
        4, 4, 4,
    )?;

    let (alt_l, cob_l, cl_alt, cl_cob0, dl, ql) =
        select_best_exact_dag_leg(&lf, 4_000, bp_runs.max(64), threads, seed)?;
    let (alt_r, cob_r, cr_alt, cr_cob0, dr, qr) =
        select_best_exact_dag_leg(&rf, 4_000, bp_runs.max(64), threads, seed ^ 0x1111)?;
    let (alt_pt, cob_pt, cpt_alt, cpt_cob0, dp, qp_t) =
        select_best_exact_dag_leg(&ptf, 4_000, bp_runs.max(64), threads, seed ^ 0x2222)?;

    let p_tell = dp.saturating_sub(16);
    let init_cob = cl_cob0.gate_count() + cr_cob0.gate_count() + cpt_cob0.gate_count() + p_tell;
    let (cn, cd, cf) = exact_leading_constant(&[
        (ql, rank - dl),
        (qr, rank - dr),
        (qp_t + (rank - dp), rank - dp),
    ]);
    let gl4 = all_gl4_f2();
    let n_gl4 = gl4.len();
    let k_keep = top_k.clamp(16, 1024);
    let nt = threads.max(1);
    let pins = worker_pin_list(pin, nt, 128 * 1024);
    let start = Instant::now();
    let deadline = start + Duration::from_secs(time_budget_s.max(1));
    let mut best_cob = init_cob;
    let mut best_split = (cl_cob0.gate_count(), cr_cob0.gate_count(), cpt_cob0.gate_count() + p_tell);
    let mut total_eval = 0usize;
    let mut rng = Rng::from_seed(seed);
    let save_lock = Mutex::new(());
    let slp_alt_l = cl_alt.to_slp_string_compact(true);
    let slp_alt_r = cr_alt.to_slp_string_compact(true);
    let slp_alt_p = cpt_alt.transpose_to_slp();

    let eval_triple = |x: [u8; 4], xi: [u8; 4], y: [u8; 4], yi: [u8; 4], z: [u8; 4], zi: [u8; 4], runs: usize, s0: u64| {
        let ml = kron_4x4_f2(x, y);
        let mr = kron_4x4_f2(transp_gl4_f2(yi), z);
        let mp = kron_4x4_f2(transp_gl4_f2(xi), transp_gl4_f2(zi));
        let bl: Vec<u64> = cob_l.iter().map(|&r| vec_mul_16_f2(r, &ml) as u64).collect();
        let br: Vec<u64> = cob_r.iter().map(|&r| vec_mul_16_f2(r, &mr) as u64).collect();
        let bp: Vec<u64> = cob_pt.iter().map(|&r| vec_mul_16_f2(r, &mp) as u64).collect();
        let cl = bp_optimize_f2(16, &bl, &BpConfig { runs, slack: 1, prob: 0.4, seed: s0, threads: 1, pin: PinMode::Off });
        let cr = bp_optimize_f2(16, &br, &BpConfig { runs, slack: 1, prob: 0.4, seed: s0 ^ 0x1111, threads: 1, pin: PinMode::Off });
        let cp = bp_optimize_f2(16, &bp, &BpConfig { runs, slack: 1, prob: 0.4, seed: s0 ^ 0x2222, threads: 1, pin: PinMode::Off });
        (ml, mr, mp, cl, cr, cp)
    };

    let save_winner = |ml: &[u16; 16], mr: &[u16; 16], mp: &[u16; 16], cl_c: &F2Circuit, cr_c: &F2Circuit, cp_c: &F2Circuit| -> Result<(usize, usize, usize)> {
        let _g = save_lock.lock().unwrap();
        let cob_lp: Vec<u64> = cob_l.iter().map(|&x| vec_mul_16_f2(x, ml) as u64).collect();
        let cob_rp: Vec<u64> = cob_r.iter().map(|&x| vec_mul_16_f2(x, mr) as u64).collect();
        let cob_ptp: Vec<u16> = cob_pt.iter().map(|&x| vec_mul_16_f2(x, mp)).collect();
        let mut cob_p_rows = vec![0u64; 16];
        for (j, &mask) in cob_ptp.iter().enumerate() {
            for c in 0..16 {
                if (mask >> c) & 1 == 1 {
                    cob_p_rows[c] |= 1u64 << j;
                }
            }
        }
        let s_cl = cl_c.to_slp_string_compact(true);
        let s_cr = cr_c.to_slp_string_compact(true);
        let s_cp = cp_c.transpose_to_slp();
        let st_cl = verify_slp_text_f2(&s_cl, 16, &cob_lp)?;
        let st_cr = verify_slp_text_f2(&s_cr, 16, &cob_rp)?;
        let st_cp = verify_slp_text_f2(&s_cp, dp, &cob_p_rows)?;
        if let Some(op) = out_prefix {
            let base = op.to_string_lossy();
            let mut alt_p_rows = vec![0u64; dp];
            for (t, &mask) in alt_pt.iter().enumerate() {
                for c in 0..dp {
                    if (mask >> c) & 1 == 1 {
                        alt_p_rows[c] |= 1u64 << t;
                    }
                }
            }
            SmsMatrix::from_f2_rows(dl, &alt_l).write_sms(Path::new(&format!("{base}-ALT_L.sms")))?;
            SmsMatrix::from_f2_rows(dr, &alt_r).write_sms(Path::new(&format!("{base}-ALT_R.sms")))?;
            SmsMatrix::from_f2_rows(rank, &alt_p_rows).write_sms(Path::new(&format!("{base}-ALT_P.sms")))?;
            SmsMatrix::from_f2_rows(16, &cob_lp).write_sms(Path::new(&format!("{base}-CoB_L.sms")))?;
            SmsMatrix::from_f2_rows(16, &cob_rp).write_sms(Path::new(&format!("{base}-CoB_R.sms")))?;
            SmsMatrix::from_f2_rows(dp, &cob_p_rows).write_sms(Path::new(&format!("{base}-CoB_P.sms")))?;
            write_atomic_text(Path::new(&format!("{base}-ALT_L.slp")), &slp_alt_l)?;
            write_atomic_text(Path::new(&format!("{base}-ALT_R.slp")), &slp_alt_r)?;
            write_atomic_text(Path::new(&format!("{base}-ALT_P.slp")), &slp_alt_p)?;
            write_atomic_text(Path::new(&format!("{base}-CoB_L.slp")), &s_cl)?;
            write_atomic_text(Path::new(&format!("{base}-CoB_R.slp")), &s_cr)?;
            write_atomic_text(Path::new(&format!("{base}-CoB_P.slp")), &s_cp)?;
        }
        Ok((st_cl.total(), st_cr.total(), st_cp.total()))
    };

    let mut interrupted = false;
    let screen_runs = 24usize;
    let pol_runs = bp_runs.max(64);
    let mut restart = 0usize;

    while Instant::now() < deadline && !stop.load(Ordering::Relaxed) {
        let (mut cur_x, mut cur_xi, mut cur_y, mut cur_yi, mut cur_z, mut cur_zi) = if restart == 0 {
            let id = [1u8, 2, 4, 8];
            (id, id, id, id, id, id)
        } else {
            let (x, xi) = gl4[rng.gen_range_usize(n_gl4)];
            let (y, yi) = gl4[rng.gen_range_usize(n_gl4)];
            let (z, zi) = gl4[rng.gen_range_usize(n_gl4)];
            (x, xi, y, yi, z, zi)
        };
        let (ml0, mr0, mp0, cl0, cr0, cp0) = eval_triple(cur_x, cur_xi, cur_y, cur_yi, cur_z, cur_zi, screen_runs, rng.next_u64());
        let mut cur_cl = cl0.gate_count();
        let mut cur_cr = cr0.gate_count();
        let mut cur_cp = cp0.gate_count();
        let mut cur_tot = cur_cl + cur_cr + cur_cp + p_tell;
        if cur_tot <= best_cob {
            let sp = save_winner(&ml0, &mr0, &mp0, &cl0, &cr0, &cp0)?;
            best_cob = sp.0 + sp.1 + sp.2;
            best_split = sp;
        }
        for _round in 0..4 {
            if Instant::now() >= deadline || stop.load(Ordering::Relaxed) {
                break;
            }
            let mut improved_round = false;
            for axis in 0..3usize {
                let tx_yi = transp_gl4_f2(cur_yi);
                let tx_xi = transp_gl4_f2(cur_xi);
                let tx_zi = transp_gl4_f2(cur_zi);
                let chunk = n_gl4.div_ceil(nt);
                let mut scored = Vec::with_capacity(n_gl4);
                thread::scope(|s| {
                    let mut hs = Vec::new();
                    for tid in 0..nt {
                        let lo = tid * chunk;
                        let hi = (lo + chunk).min(n_gl4);
                        if lo >= hi { continue; }
                        let gl4_ref = &gl4;
                        let cl_ref = &cob_l;
                        let cr_ref = &cob_r;
                        let cp_ref = &cob_pt;
                        let pin_cpu = pins[tid];
                        hs.push(s.spawn(move || {
                            if let Some(cpu) = pin_cpu { pin_current_thread(cpu); }
                            let mut out = Vec::with_capacity(hi - lo);
                            for (offset, &(m, mi)) in gl4_ref[lo..hi].iter().enumerate() {
                                let idx = lo + offset;
                                let (sc, s1, s2) = match axis {
                                    0 => {
                                        let ml = kron_4x4_f2(m, cur_y);
                                        let mp = kron_4x4_f2(transp_gl4_f2(mi), tx_zi);
                                        let (nl, cnl) = cob_metrics_f2(cl_ref, &ml);
                                        let (np, cnp) = cob_metrics_f2(cp_ref, &mp);
                                        (3 * (np - cnp) + (nl - cnl), np - cnp, nl - cnl)
                                    }
                                    1 => {
                                        let mr = kron_4x4_f2(tx_yi, m);
                                        let mp = kron_4x4_f2(tx_xi, transp_gl4_f2(mi));
                                        let (nr, cnr) = cob_metrics_f2(cr_ref, &mr);
                                        let (np, cnp) = cob_metrics_f2(cp_ref, &mp);
                                        (3 * (np - cnp) + (nr - cnr), np - cnp, nr - cnr)
                                    }
                                    _ => {
                                        let ml = kron_4x4_f2(cur_x, m);
                                        let mr = kron_4x4_f2(transp_gl4_f2(mi), cur_z);
                                        let (nl, cnl) = cob_metrics_f2(cl_ref, &ml);
                                        let (nr, cnr) = cob_metrics_f2(cr_ref, &mr);
                                        ((nl - cnl) + (nr - cnr), nl - cnl, nr - cnr)
                                    }
                                };
                                out.push((sc, s1, s2, idx));
                            }
                            out
                        }));
                    }
                    for h in hs {
                        scored.extend(h.join().unwrap());
                    }
                });
                total_eval += n_gl4;
                scored.sort_unstable_by_key(|t| (t.0, t.1, t.3));
                let mut keep = BTreeSet::new();
                for t in scored.iter().take(k_keep) {
                    keep.insert(t.3);
                }
                let cands: Vec<usize> = keep.into_iter().collect();
                let base_seed = rng.next_u64();
                let mut best_cand: Option<(usize, usize, usize, usize, usize)> = None;
                for (ci, &idx) in cands.iter().enumerate() {
                    let (m, mi) = gl4[idx];
                    let sd = base_seed ^ 0x9e3779b97f4a7c15u64.wrapping_mul((ci + 1) as u64);
                    let (ncl, ncr, ncp) = match axis {
                        0 => {
                            let ml = kron_4x4_f2(m, cur_y);
                            let mp = kron_4x4_f2(transp_gl4_f2(mi), tx_zi);
                            let bl: Vec<u64> = cob_l.iter().map(|&r| vec_mul_16_f2(r, &ml) as u64).collect();
                            let bp: Vec<u64> = cob_pt.iter().map(|&r| vec_mul_16_f2(r, &mp) as u64).collect();
                            (
                                bp_optimize_f2(16, &bl, &BpConfig { runs: screen_runs, slack: 1, prob: 0.4, seed: sd, threads: 1, pin: PinMode::Off }).gate_count(),
                                cur_cr,
                                bp_optimize_f2(16, &bp, &BpConfig { runs: screen_runs, slack: 1, prob: 0.4, seed: sd ^ 0x55, threads: 1, pin: PinMode::Off }).gate_count(),
                            )
                        }
                        1 => {
                            let mr = kron_4x4_f2(tx_yi, m);
                            let mp = kron_4x4_f2(tx_xi, transp_gl4_f2(mi));
                            let br: Vec<u64> = cob_r.iter().map(|&r| vec_mul_16_f2(r, &mr) as u64).collect();
                            let bp: Vec<u64> = cob_pt.iter().map(|&r| vec_mul_16_f2(r, &mp) as u64).collect();
                            (
                                cur_cl,
                                bp_optimize_f2(16, &br, &BpConfig { runs: screen_runs, slack: 1, prob: 0.4, seed: sd, threads: 1, pin: PinMode::Off }).gate_count(),
                                bp_optimize_f2(16, &bp, &BpConfig { runs: screen_runs, slack: 1, prob: 0.4, seed: sd ^ 0x55, threads: 1, pin: PinMode::Off }).gate_count(),
                            )
                        }
                        _ => {
                            let ml = kron_4x4_f2(cur_x, m);
                            let mr = kron_4x4_f2(transp_gl4_f2(mi), cur_z);
                            let bl: Vec<u64> = cob_l.iter().map(|&r| vec_mul_16_f2(r, &ml) as u64).collect();
                            let br: Vec<u64> = cob_r.iter().map(|&r| vec_mul_16_f2(r, &mr) as u64).collect();
                            (
                                bp_optimize_f2(16, &bl, &BpConfig { runs: screen_runs, slack: 1, prob: 0.4, seed: sd, threads: 1, pin: PinMode::Off }).gate_count(),
                                bp_optimize_f2(16, &br, &BpConfig { runs: screen_runs, slack: 1, prob: 0.4, seed: sd ^ 0x55, threads: 1, pin: PinMode::Off }).gate_count(),
                                cur_cp,
                            )
                        }
                    };
                    let tot = ncl + ncr + ncp + p_tell;
                    if best_cand.is_none_or(|b| (tot, ncp) < (b.0, b.3)) {
                        best_cand = Some((tot, ncl, ncr, ncp, idx));
                    }
                }
                if let Some((tot, ncl, ncr, ncp, idx)) = best_cand {
                    if tot < cur_tot {
                        let (m, mi) = gl4[idx];
                        match axis {
                            0 => { cur_x = m; cur_xi = mi; }
                            1 => { cur_z = m; cur_zi = mi; }
                            _ => { cur_y = m; cur_yi = mi; }
                        }
                        cur_cl = ncl;
                        cur_cr = ncr;
                        cur_cp = ncp;
                        cur_tot = tot;
                        improved_round = true;
                    }
                    if tot <= best_cob + 2 {
                        let (m, mi) = gl4[idx];
                        let (tx, txi, ty, tyi, tz, tzi) = match axis {
                            0 => (m, mi, cur_y, cur_yi, cur_z, cur_zi),
                            1 => (cur_x, cur_xi, cur_y, cur_yi, m, mi),
                            _ => (cur_x, cur_xi, m, mi, cur_z, cur_zi),
                        };
                        let (ml, mr, mp, clp, crp, cpp) = eval_triple(tx, txi, ty, tyi, tz, tzi, pol_runs, rng.next_u64());
                        let ptot = clp.gate_count() + crp.gate_count() + cpp.gate_count() + p_tell;
                        if ptot < best_cob {
                            let sp = save_winner(&ml, &mr, &mp, &clp, &crp, &cpp)?;
                            best_cob = sp.0 + sp.1 + sp.2;
                            best_split = sp;
                        }
                    }
                }
            }
            if !improved_round {
                break;
            }
        }
        restart += 1;
    }
    if stop.load(Ordering::Relaxed) {
        interrupted = true;
    }

    Ok(CobF2Summary {
        rank,
        d: [dl, dr, dp],
        core_l: ql,
        core_r: qr,
        core_p: qp_t + (rank - dp),
        cob_l: best_split.0,
        cob_r: best_split.1,
        cob_p: best_split.2,
        c_num: cn,
        c_den: cd,
        c_val: cf,
        bases_evaluated: total_eval,
        elapsed_s: start.elapsed().as_secs_f64(),
        interrupted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cob_f2_leg_parse() {
        assert_eq!(CobF2Leg::parse("all").unwrap(), CobF2Leg::All);
        assert_eq!(CobF2Leg::parse("L").unwrap(), CobF2Leg::L);
        assert_eq!(CobF2Leg::parse("r").unwrap(), CobF2Leg::R);
        assert_eq!(CobF2Leg::parse("P").unwrap(), CobF2Leg::P);
        assert!(CobF2Leg::parse("x").is_err());
    }

    #[test]
    fn single_leg_factorization_and_transpose_verify() {
        // Rectangular L/R: M (3x3) = ALT (3x2) * CoB (2x3)
        let alt_lr = vec![0b01u64, 0b10u64, 0b11u64];
        let cob_lr = vec![0b011u64, 0b110u64];
        let m_lr = matmul_f2_u64(&alt_lr, &cob_lr, 2);
        verify_cob_factorization_f2(&alt_lr, 2, &cob_lr, 3, &m_lr, false).unwrap();

        // Corrupt a bit -> must fail exact verification.
        let mut bad_alt = alt_lr.clone();
        bad_alt[2] ^= 1;
        assert!(verify_cob_factorization_f2(&bad_alt, 2, &cob_lr, 3, &m_lr, false).is_err());

        // P leg: P = (M^T) = (ALT_Pt * CoB_Pt)^T = CoB_P * ALT_P
        let alt_pt = alt_lr;
        let cob_pt = cob_lr;
        let pt = matmul_f2_u64(&alt_pt, &cob_pt, 2);
        let p_orig = transpose_f2_u64(&pt, 3);
        let alt_p = transpose_f2_u64(&alt_pt, 2); // 2x3
        let cob_p = transpose_f2_u64(&cob_pt, 3); // 3x2
        verify_cob_factorization_f2(&alt_p, 3, &cob_p, 2, &p_orig, true).unwrap();

        let mut bad_cob_p = cob_p;
        bad_cob_p[0] ^= 1;
        assert!(verify_cob_factorization_f2(&alt_p, 3, &bad_cob_p, 2, &p_orig, true).is_err());
    }

    #[test]
    fn alt_hash_order_invariant_and_topk_dedup_ranking() {
        let h1 = alt_row_set_hash_u64(&[0b101, 0b011, 0b110]);
        let h2 = alt_row_set_hash_u64(&[0b110, 0b101, 0b011]);
        let h3 = alt_row_set_hash_u64(&[0b111, 0b011, 0b110]);
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);

        let mk = |h: u64, alt_ops: usize, cob_ops: usize| TopKLegEntry {
            alt_hash: h,
            alt_ops,
            cob_ops,
            alt_cols: 16,
            alt_rows: vec![],
            alt_slp: String::new(),
            cob_cols: 16,
            cob_rows: vec![],
            cob_slp: String::new(),
        };
        let mut pool = Vec::new();
        assert!(insert_top_k(&mut pool, mk(10, 40, 15), 2));
        assert!(insert_top_k(&mut pool, mk(20, 39, 20), 2));
        // Duplicate hash with worse cob_ops -> ignored.
        assert!(!insert_top_k(&mut pool, mk(20, 39, 25), 2));
        // Duplicate hash with better cob_ops -> replaces existing.
        assert!(insert_top_k(&mut pool, mk(20, 39, 12), 2));
        // New distinct basis beating rank-2 entry -> evicts (40, 15).
        assert!(insert_top_k(&mut pool, mk(30, 39, 14), 2));
        // Worse distinct basis -> rejected.
        assert!(!insert_top_k(&mut pool, mk(40, 42, 10), 2));

        assert_eq!(pool.len(), 2);
        assert_eq!((pool[0].alt_hash, pool[0].alt_ops, pool[0].cob_ops), (20, 39, 12));
        assert_eq!((pool[1].alt_hash, pool[1].alt_ops, pool[1].cob_ops), (30, 39, 14));
    }
}
