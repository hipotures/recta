//! Exact `F_2` flip-graph explorer for rank-47 `4x4x4` matrix multiplication schemes.
//!
//! Features:
//! - Compact L1-resident representation: `Vec<(u16, u16, u16)>` (282 bytes for rank 47).
//! - Importer/exporter for `.scheme.txt` (`idx: u_hex v_hex w_hex`) and PLinOpt `.sms` triples,
//!   verifying all 4096 `F_2` Brent tensor equations on load (canonicalizing `ColMajor` -> `RowMajor`).
//! - Exact rank-preserving flips and exact plus-transitions (`47 -> 48 -> 47`) to jump across
//!   flip-graph components.
//! - Fast CoB-friendly scoring: microsecond `unique_nonzero_rows` filter + zero-alloc
//!   [`bp_once_f2_with_scratch`] estimate on `(U, V, W)` (`est_core = bp(L) + bp(R) + bp(P^T) + 31`).
//! - Multi-threaded, structurally diverse top-K candidate retention.

use crate::algebra::RingKind;
use crate::format::{COrder, SmsMatrix, verify_brent_f2, write_atomic_text};
use crate::rng::Rng;
use crate::synth_f2::{BpConfig, BpScratch, bp_once_f2_with_scratch};
use anyhow::{Context, Result, bail};
use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

/// Transpose a 4x4 bitmask packed in `u16` (`RowMajor` <-> `ColMajor`).
#[inline]
pub fn transpose_4x4_mask(m: u16) -> u16 {
    let mut out = 0u16;
    for r in 0..4 {
        for c in 0..4 {
            if (m >> (r * 4 + c)) & 1 != 0 {
                out |= 1u16 << (c * 4 + r);
            }
        }
    }
    out
}

/// Exact `F_2` `4x4x4` bilinear scheme stored as `(u_r, v_r, w_r): (u16, u16, u16)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct F2Scheme4x4 {
    pub terms: Vec<(u16, u16, u16)>,
}

impl F2Scheme4x4 {
    /// Load a scheme from either a `.scheme.txt` file or a `<prefix>` for `<prefix>_{L,R,P}.sms`.
    pub fn load_auto(path: &Path) -> Result<Self> {
        let s = path.to_string_lossy();
        if s.ends_with(".scheme.txt") || (path.is_file() && !s.ends_with(".sms")) {
            let text = fs::read_to_string(path)
                .with_context(|| format!("failed to read scheme file {}", path.display()))?;
            Self::from_scheme_txt(&text)
        } else {
            let pfx = s.strip_suffix("_L.sms").map(Path::new).unwrap_or(path);
            Self::from_sms_prefix(pfx)
        }
    }

    /// Parse a `.scheme.txt` (`idx: u_hex v_hex w_hex`), verify exact `4x4x4` `F_2` Brent
    /// equations (`4096/4096`), and canonicalize `w` to `COrder::RowMajor`.
    pub fn from_scheme_txt(text: &str) -> Result<Self> {
        let mut terms: Vec<(u16, u16, u16)> = Vec::with_capacity(48);
        for raw in text.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with("shape=") {
                continue;
            }
            let after_colon = line.split_once(':').map(|(_, r)| r.trim()).unwrap_or(line);
            let toks: Vec<&str> = after_colon.split_whitespace().collect();
            if toks.len() < 3 {
                bail!("invalid .scheme.txt term line: {line:?}");
            }
            let u = u16::from_str_radix(toks[0], 16)
                .with_context(|| format!("invalid hex u {:?} in {line:?}", toks[0]))?;
            let v = u16::from_str_radix(toks[1], 16)
                .with_context(|| format!("invalid hex v {:?} in {line:?}", toks[1]))?;
            let w = u16::from_str_radix(toks[2], 16)
                .with_context(|| format!("invalid hex w {:?} in {line:?}", toks[2]))?;
            terms.push((u, v, w));
        }
        if terms.is_empty() {
            bail!("empty .scheme.txt");
        }
        let mut scheme = Self { terms };
        let order = scheme.verify_brent()?;
        if order == COrder::ColMajor {
            for t in &mut scheme.terms {
                t.2 = transpose_4x4_mask(t.2);
            }
            let check = scheme.verify_brent()?;
            if check != COrder::RowMajor {
                bail!("internal error: failed to canonicalize ColMajor scheme to RowMajor");
            }
        }
        Ok(scheme)
    }

    /// Load `<prefix>_{L,R,P}.sms`, verify exact `4x4x4` `F_2` Brent equations, and
    /// canonicalize `w` to `COrder::RowMajor`.
    pub fn from_sms_prefix(prefix: &Path) -> Result<Self> {
        let base = prefix.to_string_lossy();
        let l = SmsMatrix::from_file(Path::new(&format!("{base}_L.sms")))?;
        let r = SmsMatrix::from_file(Path::new(&format!("{base}_R.sms")))?;
        let p = SmsMatrix::from_file(Path::new(&format!("{base}_P.sms")))?;
        if l.cols != 16 || r.cols != 16 || p.rows != 16 {
            bail!(
                "expected standard 4x4x4 triple (cols=16, cols=16, P.rows=16), got L={}x{} R={}x{} P={}x{}",
                l.rows, l.cols, r.rows, r.cols, p.rows, p.cols
            );
        }
        let rank = l.rows;
        if r.rows != rank || p.cols != rank {
            bail!("mismatched ranks in triple: L.rows={rank} R.rows={} P.cols={}", r.rows, p.cols);
        }
        let lf = l.to_f2_rows()?;
        let rf = r.to_f2_rows()?;
        let pt_rows = p.transpose().to_f2_rows()?;
        let mut terms = Vec::with_capacity(rank);
        for idx in 0..rank {
            terms.push((lf[idx] as u16, rf[idx] as u16, pt_rows[idx] as u16));
        }
        let mut scheme = Self { terms };
        let order = scheme.verify_brent()?;
        if order == COrder::ColMajor {
            for t in &mut scheme.terms {
                t.2 = transpose_4x4_mask(t.2);
            }
            scheme.verify_brent()?;
        }
        Ok(scheme)
    }

    #[inline]
    pub fn rank(&self) -> usize {
        self.terms.len()
    }

    /// Exact verification of all 4096 `4x4x4` `F_2` Brent tensor equations.
    pub fn verify_brent(&self) -> Result<COrder> {
        let rank = self.terms.len();
        if rank > 64 {
            bail!("verify_brent supports rank <= 64, got {rank}");
        }
        let mut l = vec![0u64; rank];
        let mut r = vec![0u64; rank];
        let mut p_rows = vec![0u64; 16];
        for (idx, &(u, v, w)) in self.terms.iter().enumerate() {
            l[idx] = u as u64;
            r[idx] = v as u64;
            for c in 0..16 {
                if (w >> c) & 1 != 0 {
                    p_rows[c] |= 1u64 << idx;
                }
            }
        }
        verify_brent_f2(&l, &r, &p_rows, 4, 4, 4)
    }

    /// Convert to standard `(L, R, P)` `SmsMatrix` triple (`rank x 16`, `rank x 16`, `16 x rank`).
    pub fn to_sms_triple(&self) -> (SmsMatrix, SmsMatrix, SmsMatrix) {
        let rank = self.terms.len();
        let u_rows: Vec<u64> = self.terms.iter().map(|&(u, _, _)| u as u64).collect();
        let v_rows: Vec<u64> = self.terms.iter().map(|&(_, v, _)| v as u64).collect();
        let w_rows: Vec<u64> = self.terms.iter().map(|&(_, _, w)| w as u64).collect();
        let l = SmsMatrix::from_f2_rows(16, &u_rows);
        let r = SmsMatrix::from_f2_rows(16, &v_rows);
        let pt = SmsMatrix::from_f2_rows(16, &w_rows);
        debug_assert_eq!(l.rows, rank);
        (l, r, pt.transpose())
    }

    /// Write `<prefix>_{L,R,P}.sms` atomically.
    pub fn write_sms_prefix(&self, prefix: &Path) -> Result<()> {
        let (l, r, p) = self.to_sms_triple();
        let base = prefix.to_string_lossy();
        l.write_sms(Path::new(&format!("{base}_L.sms")))?;
        r.write_sms(Path::new(&format!("{base}_R.sms")))?;
        p.write_sms(Path::new(&format!("{base}_P.sms")))?;
        Ok(())
    }

    /// Format as `.scheme.txt` (`idx: u_hex v_hex w_hex`).
    pub fn to_scheme_txt(&self, name: &str) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "# name={name}");
        let _ = writeln!(s, "# rank={}", self.terms.len());
        let _ = writeln!(s, "# field=F2");
        let _ = writeln!(s, "shape=4x4x4");
        for (i, &(u, v, w)) in self.terms.iter().enumerate() {
            let _ = writeln!(s, "{i}: {u:x} {v:x} {w:x}");
        }
        s
    }

    /// Count unique non-zero, non-unit vectors on each leg (duplicate and unit rows cost 0 gates).
    #[inline]
    pub fn unique_counts(&self) -> [usize; 3] {
        unique_counts_raw(&self.terms)
    }

    /// Total non-zero entries across `(U, V, W)`.
    #[inline]
    pub fn nnz(&self) -> usize {
        nnz_raw(&self.terms)
    }
}

#[inline]
fn unique_counts_raw(terms: &[(u16, u16, u16)]) -> [usize; 3] {
    let mut su = [0u64; 1024];
    let mut sv = [0u64; 1024];
    let mut sw = [0u64; 1024];
    let mut cu = 0usize;
    let mut cv = 0usize;
    let mut cw = 0usize;
    for &(u, v, w) in terms {
        if u.count_ones() > 1 {
            let word = &mut su[(u >> 6) as usize];
            let bit = 1u64 << (u & 63);
            if (*word & bit) == 0 {
                *word |= bit;
                cu += 1;
            }
        }
        if v.count_ones() > 1 {
            let word = &mut sv[(v >> 6) as usize];
            let bit = 1u64 << (v & 63);
            if (*word & bit) == 0 {
                *word |= bit;
                cv += 1;
            }
        }
        if w.count_ones() > 1 {
            let word = &mut sw[(w >> 6) as usize];
            let bit = 1u64 << (w & 63);
            if (*word & bit) == 0 {
                *word |= bit;
                cw += 1;
            }
        }
    }
    [cu, cv, cw]
}

#[inline]
fn nnz_raw(terms: &[(u16, u16, u16)]) -> usize {
    terms
        .iter()
        .map(|&(u, v, w)| (u.count_ones() + v.count_ones() + w.count_ones()) as usize)
        .sum()
}

/// Fast order-invariant canonical hash for deduplicating discovered schemes.
#[inline]
fn leg_set_hash(terms: &[(u16, u16, u16)], leg: usize) -> u64 {
    let mut sum = 0u64;
    let mut xor = 0u64;
    for &t in terms {
        let x = match leg {
            0 => t.0,
            1 => t.1,
            _ => t.2,
        } as u64;
        let h = x.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17);
        sum = sum.wrapping_add(h);
        xor ^= h;
    }
    sum ^ xor.rotate_left(31)
}

#[inline]
fn scheme_canonical_sig(terms: &[(u16, u16, u16)]) -> ([usize; 3], usize, u64) {
    let mut u = unique_counts_raw(terms);
    u.sort_unstable();
    let mut lh = [
        leg_set_hash(terms, 0),
        leg_set_hash(terms, 1),
        leg_set_hash(terms, 2),
    ];
    lh.sort_unstable();
    let h = lh[0]
        ^ lh[1].wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ lh[2].wrapping_mul(0x94D0_49BB_1331_11EB);
    (u, nnz_raw(terms), h)
}

/// Simplify any zero terms or pairs agreeing on 2 legs (instant rank reduction).
fn reduce_terms(terms: &mut Vec<(u16, u16, u16)>) {
    let mut changed = true;
    while changed {
        changed = false;
        terms.retain(|&(u, v, w)| {
            let keep = u != 0 && v != 0 && w != 0;
            if !keep {
                changed = true;
            }
            keep
        });
        let n = terms.len();
        'outer: for i in 0..n {
            let (ui, vi, wi) = terms[i];
            for j in (i + 1)..n {
                let (uj, vj, wj) = terms[j];
                if ui == uj && vi == vj {
                    terms[i].2 ^= wj;
                    terms.swap_remove(j);
                    changed = true;
                    break 'outer;
                }
                if ui == uj && wi == wj {
                    terms[i].1 ^= vj;
                    terms.swap_remove(j);
                    changed = true;
                    break 'outer;
                }
                if vi == vj && wi == wj {
                    terms[i].0 ^= uj;
                    terms.swap_remove(j);
                    changed = true;
                    break 'outer;
                }
            }
        }
    }
}

/// Apply one exact rank-preserving flip to `(terms[i], terms[j])` on `leg` with orientation `variant`.
#[inline]
fn apply_flip(terms: &mut [(u16, u16, u16)], i: usize, j: usize, leg: usize, variant: bool) {
    match (leg, variant) {
        (0, false) => {
            terms[i].1 ^= terms[j].1;
            terms[j].2 ^= terms[i].2;
        }
        (0, true) => {
            terms[j].1 ^= terms[i].1;
            terms[i].2 ^= terms[j].2;
        }
        (1, false) => {
            terms[i].0 ^= terms[j].0;
            terms[j].2 ^= terms[i].2;
        }
        (1, true) => {
            terms[j].0 ^= terms[i].0;
            terms[i].2 ^= terms[j].2;
        }
        (_, false) => {
            terms[i].0 ^= terms[j].0;
            terms[j].1 ^= terms[i].1;
        }
        (_, true) => {
            terms[j].0 ^= terms[i].0;
            terms[i].1 ^= terms[j].1;
        }
    }
}

/// Collect all valid flip pairs `(i, j, leg)` into `out` (reused buffer, zero allocs).
#[inline]
fn collect_flip_pairs(terms: &[(u16, u16, u16)], out: &mut Vec<(usize, usize, u8)>) {
    out.clear();
    let n = terms.len();
    for i in 0..n {
        let (ui, vi, wi) = terms[i];
        for (j, &(uj, vj, wj)) in terms.iter().enumerate().skip(i + 1) {
            if ui == uj {
                out.push((i, j, 0));
            }
            if vi == vj {
                out.push((i, j, 1));
            }
            if wi == wj {
                out.push((i, j, 2));
            }
        }
    }
}

/// Apply one exact plus-transition (`R -> R + 1`) to a pair of distinct terms `(a, b)`.
///
/// Over `F_2`:
/// `u_a ⊗ v_a ⊗ w_a + u_b ⊗ v_b ⊗ w_b = u_a ⊗ v_a ⊗ (w_a^w_b) + (u_a^u_b) ⊗ v_a ⊗ w_b + u_b ⊗ (v_a^v_b) ⊗ w_b`
/// (and cyclic leg permutations via `mode in 0..3`).
pub fn apply_plus_move(terms: &mut Vec<(u16, u16, u16)>, a: usize, b: usize, mode: usize) {
    let (ua, va, wa) = terms[a];
    let (ub, vb, wb) = terms[b];
    let (t1, t2, t3) = match mode % 3 {
        0 => (
            (ua, va, wa ^ wb),
            (ua ^ ub, va, wb),
            (ub, va ^ vb, wb),
        ),
        1 => (
            (ua ^ ub, va, wa),
            (ub, va ^ vb, wa),
            (ub, vb, wa ^ wb),
        ),
        _ => (
            (ua, va ^ vb, wa),
            (ua, vb, wa ^ wb),
            (ua ^ ub, vb, wb),
        ),
    };
    terms[a] = t1;
    terms[b] = t2;
    terms.push(t3);
}

/// Score all 3 legs `(U, V, W)` using zero-alloc [`bp_once_f2_with_scratch`].
fn eval_bp_est_core(
    terms: &[(u16, u16, u16)],
    bp_runs: usize,
    rng: &mut Rng,
    sc: &mut BpScratch,
) -> ([usize; 3], usize) {
    let cfg = BpConfig {
        runs: 1,
        slack: 1,
        prob: 0.4,
        seed: 0,
        threads: 1,
        pin: crate::topology::PinMode::Off,
    };
    let mut tbuf = Vec::with_capacity(terms.len());
    let mut split = [usize::MAX; 3];
    for leg in 0..3 {
        tbuf.clear();
        for &t in terms {
            let x = match leg {
                0 => t.0,
                1 => t.1,
                _ => t.2,
            } as u64;
            if x.count_ones() > 1 {
                tbuf.push(x);
            }
        }
        let mut best_g = usize::MAX;
        for _ in 0..bp_runs.max(1) {
            let c = bp_once_f2_with_scratch(16, &tbuf, &cfg, rng, sc);
            best_g = best_g.min(c.gate_count());
        }
        split[leg] = best_g;
    }
    let est_core = split[0] + split[1] + split[2] + 31;
    (split, est_core)
}

/// Configuration for [`run_flip_hunt`].
#[derive(Clone, Debug)]
pub struct FlipHuntConfig {
    pub seeds: Vec<F2Scheme4x4>,
    pub time_budget_s: f64,
    pub top_k: usize,
    pub bp_runs: usize,
    pub threads: usize,
    pub seed: u64,
    pub out_dir: Option<PathBuf>,
}

/// A discovered, Brent-verified rank-47 (or better!) `4x4x4` `F_2` scheme.
#[derive(Clone, Debug)]
pub struct FlipHuntCandidate {
    pub scheme: F2Scheme4x4,
    pub rank: usize,
    pub bp_split: [usize; 3],
    pub est_core: usize,
    pub unique_counts: [usize; 3],
    pub uniq_sum: usize,
    pub nnz: usize,
    pub sig: ([usize; 3], usize, u64),
}

/// Summary of a [`run_flip_hunt`] execution.
#[derive(Clone, Debug)]
pub struct FlipHuntSummary {
    pub candidates: Vec<FlipHuntCandidate>,
    pub total_flips: u64,
    pub plus_attempts: u64,
    pub plus_success: u64,
    pub unique_seen: u64,
    pub bp_evals: u64,
    pub elapsed_s: f64,
    pub min_rank_seen: usize,
}

/// Run a multi-threaded `F_2` flip-graph walk with plus-transitions and CoB-friendly BP scoring.
pub fn run_flip_hunt(cfg: &FlipHuntConfig, stop: &AtomicBool) -> Result<FlipHuntSummary> {
    if cfg.seeds.is_empty() {
        bail!("flip-hunt requires at least one seed scheme");
    }
    for (i, s) in cfg.seeds.iter().enumerate() {
        s.verify_brent()
            .with_context(|| format!("seed {i} failed exact F2 4x4x4 Brent verification"))?;
    }

    let t0 = Instant::now();
    let deadline = t0 + Duration::from_secs_f64(cfg.time_budget_s.max(0.0));
    let n_threads = cfg.threads.max(1);
    let total_flips = AtomicU64::new(0);
    let plus_attempts = AtomicU64::new(0);
    let plus_success = AtomicU64::new(0);
    let unique_seen = AtomicU64::new(0);
    let bp_evals = AtomicU64::new(0);
    let best_uniq_global = AtomicU64::new(u64::MAX);
    let best_nnz_global = AtomicU64::new(u64::MAX);

    let seed_rank = cfg.seeds.iter().map(|s| s.rank()).min().unwrap_or(47);
    let pool: Mutex<Vec<FlipHuntCandidate>> = Mutex::new(Vec::new());
    let seen_pool_sigs: Mutex<HashSet<([usize; 3], usize, u64)>> = Mutex::new(HashSet::new());

    // Pre-score all input seeds so the pool always starts with exact verified baselines.
    {
        let mut sc = BpScratch::new(16);
        let mut rng = Rng::from_seed(cfg.seed ^ 0xA5A5_5A5A);
        let mut pg = pool.lock().unwrap();
        let mut sg = seen_pool_sigs.lock().unwrap();
        for s in &cfg.seeds {
            let sig = scheme_canonical_sig(&s.terms);
            if !sg.insert(sig) {
                continue;
            }
            let uniq = s.unique_counts();
            let usum = uniq[0] + uniq[1] + uniq[2];
            let nnz = s.nnz();
            best_uniq_global.fetch_min(usum as u64, Ordering::Relaxed);
            best_nnz_global.fetch_min(nnz as u64, Ordering::Relaxed);
            let (bp_split, est_core) = eval_bp_est_core(&s.terms, cfg.bp_runs.max(2), &mut rng, &mut sc);
            bp_evals.fetch_add(1, Ordering::Relaxed);
            pg.push(FlipHuntCandidate {
                scheme: s.clone(),
                rank: s.rank(),
                bp_split,
                est_core,
                unique_counts: uniq,
                uniq_sum: usum,
                nnz,
                sig,
            });
        }
    }

    let seeds_ref = &cfg.seeds;
    let pool_cap = cfg.top_k.max(1).saturating_mul(2).max(16);

    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for tid in 0..n_threads {
            let pool_ref = &pool;
            let seen_ref = &seen_pool_sigs;
            let flips_ref = &total_flips;
            let pa_ref = &plus_attempts;
            let ps_ref = &plus_success;
            let uniq_ref = &unique_seen;
            let bp_ref = &bp_evals;
            let bu_ref = &best_uniq_global;
            let bn_ref = &best_nnz_global;
            handles.push(scope.spawn(move || {
                let mut rng = Rng::from_seed(
                    cfg.seed ^ ((tid as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                );
                let mut sc = BpScratch::new(16);
                let mut cur = seeds_ref[tid % seeds_ref.len()].terms.clone();
                let mut flip_buf: Vec<(usize, usize, u8)> = Vec::with_capacity(256);
                let mut trial_buf: Vec<(u16, u16, u16)> = Vec::with_capacity(50);
                let mut local_seen: HashSet<u64> = HashSet::with_capacity(4096);
                let mut local_flips = 0u64;
                let mut local_pa = 0u64;
                let mut local_ps = 0u64;
                let mut local_uniq = 0u64;
                let mut local_bp = 0u64;
                let mut steps_since_restart = 0usize;
                let pure_random_worker = tid % 2 == 1;

                while Instant::now() < deadline && !stop.load(Ordering::Relaxed) {
                    // Periodic restart from a seed or strong pool member for wide exploration.
                    if steps_since_restart > 4000 {
                        steps_since_restart = 0;
                        if rng.next_u64() % 3 == 0 {
                            cur = seeds_ref[(rng.next_u64() as usize) % seeds_ref.len()].terms.clone();
                        } else {
                            let pg = pool_ref.lock().unwrap();
                            if !pg.is_empty() {
                                let pick = (rng.next_u64() as usize) % pg.len();
                                cur = pg[pick].scheme.terms.clone();
                            }
                        }
                        if local_seen.len() > 200_000 {
                            local_seen.clear();
                        }
                    }
                    steps_since_restart += 1;

                    let cur_uniq = unique_counts_raw(&cur);
                    let cur_usum = cur_uniq[0] + cur_uniq[1] + cur_uniq[2];
                    let cur_nnz = nnz_raw(&cur);
                    let cur_obj = cur_usum * 4 + cur_nnz;

                    // Decide between a standard rank-preserving flip vs a plus-transition (R -> R+1 -> R).
                    collect_flip_pairs(&cur, &mut flip_buf);
                    let do_plus = flip_buf.is_empty() || (rng.next_u64() % 24 == 0);
                    let mut accepted = false;
                    let mut candidate_terms: Option<Vec<(u16, u16, u16)>> = None;

                    if !do_plus {
                        let &(i, j, leg) = &flip_buf[(rng.next_u64() as usize) % flip_buf.len()];
                        let variant = (rng.next_u64() & 1) != 0;
                        trial_buf.clear();
                        trial_buf.extend_from_slice(&cur);
                        apply_flip(&mut trial_buf, i, j, leg as usize, variant);
                        local_flips += 1;
                        if trial_buf.len() < cur.len() {
                            reduce_terms(&mut trial_buf);
                        } else {
                            // Fast check if this flip created a zero leg or duplicate pair (rank drop!).
                            let (ui, vi, wi) = trial_buf[i];
                            let (uj, vj, wj) = trial_buf[j];
                            if ui == 0 || vi == 0 || wi == 0 || uj == 0 || vj == 0 || wj == 0 {
                                reduce_terms(&mut trial_buf);
                            }
                        }
                        let nu = unique_counts_raw(&trial_buf);
                        let nusum = nu[0] + nu[1] + nu[2];
                        let nnnz = nnz_raw(&trial_buf);
                        let nobj = nusum * 4 + nnnz;
                        if trial_buf.len() < cur.len()
                            || pure_random_worker
                            || nobj <= cur_obj + ((rng.next_u64() as usize) % 24)
                        {
                            accepted = true;
                            candidate_terms = Some(trial_buf.clone());
                        }
                    } else {
                        local_pa += 1;
                        let n = cur.len();
                        if n >= 2 {
                            let a = (rng.next_u64() as usize) % n;
                            let mut b = (rng.next_u64() as usize) % (n - 1);
                            if b >= a {
                                b += 1;
                            }
                            let mode = (rng.next_u64() as usize) % 3;
                            trial_buf.clear();
                            trial_buf.extend_from_slice(&cur);
                            apply_plus_move(&mut trial_buf, a, b, mode);
                            let burst = 2 + ((rng.next_u64() as usize) % 14);
                            let mut reduced = false;
                            for _ in 0..burst {
                                reduce_terms(&mut trial_buf);
                                if trial_buf.len() <= seed_rank {
                                    reduced = true;
                                    break;
                                }
                                collect_flip_pairs(&trial_buf, &mut flip_buf);
                                if flip_buf.is_empty() {
                                    break;
                                }
                                let &(i, j, leg) = &flip_buf[(rng.next_u64() as usize) % flip_buf.len()];
                                let variant = (rng.next_u64() & 1) != 0;
                                apply_flip(&mut trial_buf, i, j, leg as usize, variant);
                                local_flips += 1;
                            }
                            reduce_terms(&mut trial_buf);
                            if reduced || trial_buf.len() <= seed_rank {
                                local_ps += 1;
                                accepted = true;
                                candidate_terms = Some(trial_buf.clone());
                            }
                        }
                    }

                    if !accepted {
                        continue;
                    }
                    let next_terms = candidate_terms.unwrap();
                    cur = next_terms;

                    let sig = scheme_canonical_sig(&cur);
                    if !local_seen.insert(sig.2) {
                        continue;
                    }
                    local_uniq += 1;

                    let usum = sig.0[0] + sig.0[1] + sig.0[2];
                    let nnz = sig.1;
                    let rank_drop = cur.len() < seed_rank;
                    let bu = bu_ref.load(Ordering::Relaxed) as usize;
                    let bn = bn_ref.load(Ordering::Relaxed) as usize;

                    // Stage 1 ultra-fast filter before BP scoring.
                    let interesting = rank_drop
                        || usum <= bu.saturating_add(8)
                        || nnz <= bn.saturating_add(24)
                        || (local_uniq & 63) == 0;
                    if !interesting {
                        continue;
                    }
                    bu_ref.fetch_min(usum as u64, Ordering::Relaxed);
                    bn_ref.fetch_min(nnz as u64, Ordering::Relaxed);

                    let (bp_split, est_core) =
                        eval_bp_est_core(&cur, cfg.bp_runs, &mut rng, &mut sc);
                    local_bp += 1;

                    // Quick check against pool bounds before taking mutex.
                    let mut should_insert = rank_drop;
                    if !should_insert {
                        let pg = pool_ref.lock().unwrap();
                        if pg.len() < pool_cap {
                            should_insert = true;
                        } else if let Some(worst_core) = pg.iter().map(|c| c.est_core).max()
                            && est_core < worst_core
                        {
                            should_insert = true;
                        } else if let Some(worst_u) = pg.iter().map(|c| c.uniq_sum).max()
                            && usum < worst_u
                        {
                            should_insert = true;
                        }
                    }
                    if !should_insert {
                        continue;
                    }

                    let cand_scheme = F2Scheme4x4 { terms: cur.clone() };
                    if cand_scheme.verify_brent().is_err() {
                        continue;
                    }

                    let mut sg = seen_ref.lock().unwrap();
                    if !sg.insert(sig) {
                        continue;
                    }
                    drop(sg);

                    let mut pg = pool_ref.lock().unwrap();
                    pg.push(FlipHuntCandidate {
                        scheme: cand_scheme,
                        rank: cur.len(),
                        bp_split,
                        est_core,
                        unique_counts: unique_counts_raw(&cur),
                        uniq_sum: usum,
                        nnz,
                        sig,
                    });
                    if pg.len() > pool_cap {
                        // Retain a balanced mix: best half by est_core, best half by uniq_sum.
                        pg.sort_by_key(|c| (c.rank, c.est_core, c.uniq_sum, c.nnz));
                        let keep_core = pool_cap / 2;
                        let mut kept: Vec<FlipHuntCandidate> = Vec::with_capacity(pool_cap);
                        let mut kept_sigs: HashSet<([usize; 3], usize, u64)> = HashSet::new();
                        for c in pg.iter().take(keep_core) {
                            if kept_sigs.insert(c.sig) {
                                kept.push(c.clone());
                            }
                        }
                        let mut by_uniq = pg.clone();
                        by_uniq.sort_by_key(|c| (c.rank, c.uniq_sum, c.est_core, c.nnz));
                        for c in by_uniq {
                            if kept.len() >= pool_cap {
                                break;
                            }
                            if kept_sigs.insert(c.sig) {
                                kept.push(c);
                            }
                        }
                        *pg = kept;
                    }
                }

                flips_ref.fetch_add(local_flips, Ordering::Relaxed);
                pa_ref.fetch_add(local_pa, Ordering::Relaxed);
                ps_ref.fetch_add(local_ps, Ordering::Relaxed);
                uniq_ref.fetch_add(local_uniq, Ordering::Relaxed);
                bp_ref.fetch_add(local_bp, Ordering::Relaxed);
            }));
        }
        for h in handles {
            let _ = h.join();
        }
    });

    let mut all = pool.into_inner().unwrap();
    // Deduplicate strictly and pick top_k balancing est_core and unique_counts diversity.
    all.sort_by_key(|c| (c.rank, c.est_core, c.uniq_sum, c.nnz));
    let mut final_cands: Vec<FlipHuntCandidate> = Vec::with_capacity(cfg.top_k);
    let mut used_sigs: HashSet<([usize; 3], usize, u64)> = HashSet::new();
    let core_quota = (cfg.top_k * 2).div_ceil(3);
    for c in &all {
        if final_cands.len() >= core_quota {
            break;
        }
        if used_sigs.insert(c.sig) {
            final_cands.push(c.clone());
        }
    }
    all.sort_by_key(|c| (c.rank, c.uniq_sum, c.est_core, c.nnz));
    for c in all {
        if final_cands.len() >= cfg.top_k {
            break;
        }
        if used_sigs.insert(c.sig) {
            final_cands.push(c);
        }
    }
    final_cands.sort_by_key(|c| (c.rank, c.est_core, c.uniq_sum, c.nnz));

    let min_rank_seen = final_cands.iter().map(|c| c.rank).min().unwrap_or(seed_rank);

    if let Some(ref od) = cfg.out_dir {
        fs::create_dir_all(od)
            .with_context(|| format!("failed to create flip-hunt out dir {}", od.display()))?;
        let mut manifest = String::new();
        for (i, c) in final_cands.iter().enumerate() {
            let pfx = od.join(format!("cand{i:02}"));
            c.scheme.write_sms_prefix(&pfx)?;
            let txt = c.scheme.to_scheme_txt(&format!("flip_cand{i:02}"));
            write_atomic_text(&od.join(format!("cand{i:02}.scheme.txt")), &txt)?;
            let _ = writeln!(
                manifest,
                "cand{i:02} rank={} est_core={} bp={:?} uniq={:?} (sum={}) nnz={}",
                c.rank, c.est_core, c.bp_split, c.unique_counts, c.uniq_sum, c.nnz
            );
        }
        write_atomic_text(&od.join("manifest.txt"), &manifest)?;
    }

    let _ = RingKind::F2;
    Ok(FlipHuntSummary {
        candidates: final_cands,
        total_flips: total_flips.load(Ordering::Relaxed),
        plus_attempts: plus_attempts.load(Ordering::Relaxed),
        plus_success: plus_success.load(Ordering::Relaxed),
        unique_seen: unique_seen.load(Ordering::Relaxed),
        bp_evals: bp_evals.load(Ordering::Relaxed),
        elapsed_s: t0.elapsed().as_secs_f64(),
        min_rank_seen,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_RAD_47: &str = "\
# name=4x4x4_r47_74cbbf40ebe01b5e
# rank=47
# field=F2
shape=4x4x4
0: 2346 bbb8 2000
1: a0f5 998 30f0
2: 13fd 9999 b068
3: 364 696a 2022
4: af5 995 80c8
5: 505 90c c0cc
6: 504 f0c cecc
7: 500 f48 cccc
8: ff 999 b0f8
9: 6306 b08 ceee
10: a34e b888 a878
11: 6305 908 c0ff
12: 1045 3 20e0
13: 6006 808 ce11
14: 630a 4948 f0ff
15: 44 333 a8e8
16: 300 838 31e1
17: 50a 948 c3cc
18: 1bf5 9995 8088
19: a3c6 b998 f0
20: 88 a999 90
21: 365 90a 20c2
22: 93f5 9998 3000
23: 36c 6948 3333
24: eb0a 4448 4000
25: 303 909 20f1
26: a00a 888 3878
27: af0a 448 c888
28: 6b02 4848 5e11
29: 366 928 33c3
30: a0a 959 83c8
31: 1405 c c088
32: be4 6995 40
33: 55 993 c0
34: 404 c0c ce88
35: b6c 6959 1351
36: 808 5959 9099
37: ab4e b448 8888
38: 8008 8888 9000
39: 66 939 13c1
40: 100 f3f 8ac8
41: 144 ff3 88c8
42: 800 7848 9999
43: f00 848 c788
44: 5005 8 c000
45: 6302 4b48 eeee
46: 1375 999a e0
";

    #[test]
    fn scheme_txt_parse_verify_and_sms_roundtrip() {
        let s = F2Scheme4x4::from_scheme_txt(SAMPLE_RAD_47).unwrap();
        assert_eq!(s.rank(), 47);
        assert_eq!(s.verify_brent().unwrap(), COrder::RowMajor);

        let dir = std::env::temp_dir().join(format!("recta_flip_rt_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let pfx = dir.join("rad47");
        s.write_sms_prefix(&pfx).unwrap();
        let s2 = F2Scheme4x4::from_sms_prefix(&pfx).unwrap();
        assert_eq!(s, s2);
        assert_eq!(s2.verify_brent().unwrap(), COrder::RowMajor);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn flips_and_plus_transitions_preserve_brent_4096() {
        let base = F2Scheme4x4::from_scheme_txt(SAMPLE_RAD_47).unwrap();
        let mut rng = Rng::from_seed(12345);
        let mut flip_buf = Vec::new();

        // 100 random rank-preserving flips.
        let mut terms = base.terms.clone();
        for _ in 0..100 {
            collect_flip_pairs(&terms, &mut flip_buf);
            if flip_buf.is_empty() {
                break;
            }
            let &(i, j, leg) = &flip_buf[(rng.next_u64() as usize) % flip_buf.len()];
            apply_flip(&mut terms, i, j, leg as usize, (rng.next_u64() & 1) != 0);
            reduce_terms(&mut terms);
            assert_eq!(F2Scheme4x4 { terms: terms.clone() }.verify_brent().unwrap(), COrder::RowMajor);
        }

        // 50 random plus-transitions (47 -> 48 -> burst of flips -> reduce).
        for _ in 0..50 {
            let mut t = base.terms.clone();
            let a = (rng.next_u64() as usize) % t.len();
            let mut b = (rng.next_u64() as usize) % (t.len() - 1);
            if b >= a {
                b += 1;
            }
            apply_plus_move(&mut t, a, b, (rng.next_u64() as usize) % 3);
            assert_eq!(t.len(), 48);
            assert_eq!(F2Scheme4x4 { terms: t.clone() }.verify_brent().unwrap(), COrder::RowMajor);
            for _ in 0..5 {
                collect_flip_pairs(&t, &mut flip_buf);
                if flip_buf.is_empty() {
                    break;
                }
                let &(i, j, leg) = &flip_buf[(rng.next_u64() as usize) % flip_buf.len()];
                apply_flip(&mut t, i, j, leg as usize, (rng.next_u64() & 1) != 0);
                reduce_terms(&mut t);
            }
            assert_eq!(F2Scheme4x4 { terms: t }.verify_brent().unwrap(), COrder::RowMajor);
        }
    }

    #[test]
    fn flip_hunt_smoke_emits_verified_candidates() {
        let base = F2Scheme4x4::from_scheme_txt(SAMPLE_RAD_47).unwrap();
        let cfg = FlipHuntConfig {
            seeds: vec![base],
            time_budget_s: 0.25,
            top_k: 4,
            bp_runs: 1,
            threads: 2,
            seed: 99,
            out_dir: None,
        };
        let stop = AtomicBool::new(false);
        let sum = run_flip_hunt(&cfg, &stop).unwrap();
        assert!(!sum.candidates.is_empty());
        assert!(sum.total_flips > 0);
        for c in &sum.candidates {
            assert_eq!(c.scheme.verify_brent().unwrap(), COrder::RowMajor);
        }
    }
}
