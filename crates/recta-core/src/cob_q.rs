//! Alternative-basis (`CoB`) search over `Z`, `Z[1/2]`, and `Q`:
//! - `run_cob_q`: exact `Q`/`Z[1/2]` CoB search using `M`-rows and shared pair-sum vectors `H`
//! - `run_cob_ambient_q`: Ambient-space signed BP CoB evaluator/searcher (never freezes `ker(CoB^T)`)
//! - `run_cob_exact_zt`: exact reverse-peeling triangle-DAG builder + Tellegen transposition over `Z`

use crate::algebra::{BigRat, RingKind, gcd_i64, mod_inv_u64, mod_mul_u64, mod_norm_i128};
use crate::format::{
    SmsMatrix, parse_zt_scheme_4x4, verify_alt_cob_exact_q, verify_brent_4x4_int,
    verify_slp_text, verify_slp_text_opts, write_atomic_text,
};
use crate::fast_hash::CachePaddedAtomicUsize;
use crate::rng::Rng;
use crate::synth_ambient::{
    AmbientScratchPool, Vec32, add32, circuit_to_alt_sms, l1_32, sign_norm32,
    solve_once_ambient_with_pool, sub32, to_vec32,
};
use crate::synth_q::{IntCircuit, find_exact_triangles, local_search_int_circuit_opts, opt_cob_mat_q, solve_once_signed_bp, solve_once_signed_gi};
use crate::topology::{PinMode, pin_current_thread, worker_pin_list};
use anyhow::{Context, Result, bail};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

const MOD_P: u64 = 1_000_000_007;

#[derive(Clone, Debug)]
pub struct CobQProgress {
    pub status: &'static str,
    pub elapsed_s: f64,
    pub d: usize,
    pub rows: usize,
    pub cols: usize,
    pub rem_dim: usize,
    pub best_q: usize,
    pub best_canon: usize,
    pub evals: usize,
    pub ring_label: String,
}

#[derive(Clone, Debug)]
pub struct CobQConfig {
    pub matrix_path: PathBuf,
    pub transpose: bool,
    pub cob_init_path: Option<PathBuf>,
    pub fixed_cob: bool,
    pub d: usize,
    pub eval_only: bool,
    pub trials: usize,
    pub time_budget_s: u64,
    pub threads: usize,
    pub seed: u64,
    pub bp_mode: bool,
    pub ambient: bool,
    pub out_prefix: Option<PathBuf>,
    pub pin: PinMode,
}

#[derive(Clone, Debug)]
pub struct CobQSummary {
    pub rows: usize,
    pub cols: usize,
    pub d: usize,
    pub rem_dim: usize,
    pub best_q: usize,
    pub adds: usize,
    pub shifts: usize,
    pub unary_neg: usize,
    pub best_canon: usize,
    pub evals: usize,
    pub elapsed_s: f64,
    pub interrupted: bool,
}

#[derive(Clone, Debug)]
pub struct CobExactZtSummary {
    pub rank: usize,
    pub d: [usize; 3],
    pub core_split: [usize; 3],
    pub cob_split: [usize; 3],
    pub c_exact: String,
    pub c_val: f64,
    pub elapsed_s: f64,
}

fn build_h_vectors(m_int: &[Vec<i64>]) -> Vec<(Vec<i64>, usize)> {
    let mut map: HashMap<Vec<i64>, usize> = HashMap::new();
    let n = m_int.len();
    let k = m_int[0].len();
    let mut tmp = vec![0i64; k];
    for i in 0..n {
        for j in (i + 1)..n {
            for sgn in [1i64, -1i64] {
                let mut nz = false;
                for c in 0..k {
                    tmp[c] = m_int[i][c] + sgn * m_int[j][c];
                    if tmp[c] != 0 {
                        nz = true;
                    }
                }
                if nz
                    && let Some(first) = tmp.iter().find(|&&x| x != 0).copied() {
                        let mut g = 0i64;
                        for &x in &tmp {
                            if x != 0 {
                                g = if g == 0 { x.abs() } else { gcd_i64(g, x) };
                            }
                        }
                        let sg = if first < 0 { -1i64 } else { 1i64 };
                        let cv: Vec<i64> = tmp.iter().map(|&x| (x / g) * sg).collect();
                        *map.entry(cv).or_insert(0) += 1;
                    }
            }
        }
    }
    let mut out: Vec<(Vec<i64>, usize)> = map.into_iter().filter(|(_, c)| *c >= 2).collect();
    out.sort_by_key(|(v, c)| (std::cmp::Reverse(*c), v.iter().filter(|&&x| x != 0).count()));
    out
}

pub fn factor_alt_fast_int(m_int: &[Vec<i64>], cob_int: &[Vec<i64>], k: usize) -> Option<Vec<Vec<i64>>> {
    let m = m_int.len();
    let d = cob_int.len();
    if d < k {
        return None;
    }
    let mut basis_idx = Vec::with_capacity(k);
    let mut rref_rows: Vec<Vec<u64>> = Vec::with_capacity(k);
    let mut piv_cols: Vec<usize> = Vec::with_capacity(k);
    for (idx, crow) in cob_int.iter().enumerate() {
        let mut row: Vec<u64> = crow.iter().map(|&x| mod_norm_i128(x as i128, MOD_P)).collect();
        for (ri, &pc) in piv_cols.iter().enumerate() {
            let f = row[pc];
            if f != 0 {
                for c in 0..k {
                    let sub = mod_mul_u64(f, rref_rows[ri][c], MOD_P);
                    row[c] = if row[c] >= sub { row[c] - sub } else { row[c] + (MOD_P - sub) };
                }
            }
        }
        if let Some(pc) = (0..k).find(|&c| row[c] != 0) {
            let inv = mod_inv_u64(row[pc], MOD_P)?;
            for x in &mut row {
                *x = mod_mul_u64(*x, inv, MOD_P);
            }
            rref_rows.push(row);
            piv_cols.push(pc);
            basis_idx.push(idx);
            if basis_idx.len() == k {
                break;
            }
        }
    }
    if basis_idx.len() < k {
        return None;
    }
    let mut a = vec![vec![0u64; 2 * k]; k];
    for (i, &bi) in basis_idx.iter().enumerate() {
        for c in 0..k {
            a[i][c] = mod_norm_i128(cob_int[bi][c] as i128, MOD_P);
            a[i][k + c] = if i == c { 1 } else { 0 };
        }
    }
    for col in 0..k {
        let piv = (col..k).find(|&r| a[r][col] != 0)?;
        a.swap(col, piv);
        let inv = mod_inv_u64(a[col][col], MOD_P)?;
        for c in 0..(2 * k) {
            a[col][c] = mod_mul_u64(a[col][c], inv, MOD_P);
        }
        for r in 0..k {
            if r != col && a[r][col] != 0 {
                let f = a[r][col];
                for c in 0..(2 * k) {
                    let sub = mod_mul_u64(f, a[col][c], MOD_P);
                    a[r][c] = if a[r][c] >= sub { a[r][c] - sub } else { a[r][c] + (MOD_P - sub) };
                }
            }
        }
    }
    let inv_b: Vec<Vec<u64>> = a.iter().map(|r| r[k..].to_vec()).collect();
    let express = |v: &[i64]| -> Option<Vec<i64>> {
        let mut out = vec![0i64; k];
        for j in 0..k {
            let mut acc = 0u64;
            for c in 0..k {
                let t = mod_mul_u64(mod_norm_i128(v[c] as i128, MOD_P), inv_b[c][j], MOD_P);
                acc += t;
                if acc >= MOD_P {
                    acc -= MOD_P;
                }
            }
            let signed = if acc > MOD_P / 2 { acc as i128 - MOD_P as i128 } else { acc as i128 };
            if signed.abs() > 8 {
                return None;
            }
            out[j] = signed as i64;
        }
        Some(out)
    };
    let exact_ok = |coeffs: &[i64], v: &[i64]| -> bool {
        for c in 0..k {
            let mut s = 0i128;
            for j in 0..k {
                s += (coeffs[j] as i128) * (cob_int[basis_idx[j]][c] as i128);
            }
            if s != v[c] as i128 {
                return false;
            }
        }
        true
    };
    let sign_norm = |v: &[i64]| -> Option<Vec<i64>> {
        let first = v.iter().find(|&&x| x != 0).copied()?;
        Some(if first > 0 { v.to_vec() } else { v.iter().map(|&x| -x).collect() })
    };
    let mut cob_map: HashMap<Vec<i64>, usize> = HashMap::with_capacity(d);
    let mut extra_expr: Vec<(usize, Vec<i64>)> = Vec::new();
    for (j, crow) in cob_int.iter().enumerate() {
        if let Some(sv) = sign_norm(crow) {
            cob_map.entry(sv).or_insert(j);
        }
        if !basis_idx.contains(&j)
            && let Some(ej) = express(crow)
            && exact_ok(&ej, crow)
        {
            extra_expr.push((j, ej));
        }
    }

    let mut alt = vec![vec![0i64; d]; m];
    for (i, mrow) in m_int.iter().enumerate() {
        if let Some(sv) = sign_norm(mrow)
            && let Some(&j) = cob_map.get(&sv)
        {
            if mrow == &cob_int[j] {
                alt[i][j] = 1;
                continue;
            }
            if mrow.iter().zip(&cob_int[j]).all(|(&a, &b)| a == -b) {
                alt[i][j] = -1;
                continue;
            }
        }
        let c16 = express(mrow)?;
        if !exact_ok(&c16, mrow) {
            return None;
        }
        let mut row = vec![0i64; d];
        for (slot, &bj) in basis_idx.iter().enumerate() {
            row[bj] = c16[slot];
        }
        let cur_cost = |r: &[i64]| -> i64 { r.iter().filter(|&&x| x != 0).map(|&x| x.abs() * 2 + 1).sum() };
        let mut cc = cur_cost(&row);
        for _ in 0..4 {
            let mut improved = false;
            for &(ej_col, ref ej_vec) in &extra_expr {
                for sgn in [1i64, -1i64] {
                    let mut cand = row.clone();
                    cand[ej_col] += sgn;
                    for (slot, &bj) in basis_idx.iter().enumerate() {
                        cand[bj] -= sgn * ej_vec[slot];
                    }
                    let nc = cur_cost(&cand);
                    if nc < cc && cand.iter().all(|&x| x.abs() <= 4) {
                        row = cand;
                        cc = nc;
                        improved = true;
                    }
                }
            }
            if !improved {
                break;
            }
        }
        alt[i] = row;
    }
    Some(alt)
}

fn alt_metrics(alt: &[Vec<i64>]) -> (usize, i64, i64) {
    let mut nnz = 0usize;
    let mut l1 = 0i64;
    let mut max_abs = 0i64;
    for r in alt {
        for &v in r {
            if v != 0 {
                nnz += 1;
                let a = v.abs();
                l1 += a;
                if a > max_abs {
                    max_abs = a;
                }
            }
        }
    }
    (nnz, l1, max_abs)
}

fn apply_unimodular_step(
    cob: &mut [Vec<i64>],
    alt: &mut [Vec<i64>],
    i: usize,
    j: usize,
    s: i64,
    max_cob_abs: i64,
    max_alt_abs: i64,
) -> bool {
    let k = cob[0].len();
    for c in 0..k {
        let nv = cob[i][c].saturating_add(s * cob[j][c]);
        if nv.abs() > max_cob_abs {
            return false;
        }
    }
    for r in alt.iter() {
        let nv = r[j].saturating_sub(s * r[i]);
        if nv.abs() > max_alt_abs {
            return false;
        }
    }
    for c in 0..k {
        cob[i][c] += s * cob[j][c];
    }
    let mut col_j_even = true;
    for r in alt.iter_mut() {
        r[j] -= s * r[i];
        if (r[j] & 1) != 0 {
            col_j_even = false;
        }
    }
    if col_j_even && cob[j].iter().all(|&v| v.abs() * 2 <= max_cob_abs) {
        for r in alt.iter_mut() {
            r[j] /= 2;
        }
        for c in 0..k {
            cob[j][c] *= 2;
        }
    }
    true
}

pub fn run_cob_q(
    cfg: &CobQConfig,
    stop: &AtomicBool,
    mut on_progress: impl FnMut(&CobQProgress),
) -> Result<CobQSummary> {
    if cfg.ambient {
        return run_cob_ambient_q(cfg, stop, on_progress);
    }
    let raw = SmsMatrix::from_file(&cfg.matrix_path)?;
    let mat = if cfg.transpose { raw.transpose() } else { raw };
    let (m_int, scale_exp) = mat.to_dyadic_scaled_global()?;
    let m_rows = mat.rows;
    let k = mat.cols;
    let d = cfg.d;
    if d < k || d >= m_rows {
        bail!("require {k} <= d < {m_rows}, got d={d}");
    }
    let scale_int = 1i64 << scale_exp;
    let scale_rat = BigRat::from_i128(1i128 << scale_exp);
    let ring_label = if scale_exp == 0 { "Z" } else { "Z[1/2]" }.to_string();
    let h_vecs = build_h_vectors(&m_int);
    let h4_count = h_vecs.iter().filter(|(_, c)| *c >= 4).count();
    let mut pool: Vec<Vec<i64>> = Vec::with_capacity(m_rows + k + h_vecs.len());
    pool.extend(m_int.iter().cloned());
    // Standard unit vectors (both primitive 1/scale_int and integer 1) for sparse bases.
    for j in 0..k {
        let mut e = vec![0i64; k];
        e[j] = 1;
        pool.push(e);
        if scale_int > 1 {
            let mut es = vec![0i64; k];
            es[j] = scale_int;
            pool.push(es);
        }
    }
    let h_start = pool.len();
    pool.extend(h_vecs.into_iter().map(|(v, _)| v));

    let cob_init: Option<Vec<Vec<i64>>> = if let Some(ref cp) = cfg.cob_init_path {
        let cm = SmsMatrix::from_file(cp)?;
        if cm.rows != d || cm.cols != k {
            bail!("cob_init dims {}x{} != {d}x{k}", cm.rows, cm.cols);
        }
        let mut rows = vec![vec![0i64; k]; d];
        for r in 0..d {
            for c in 0..k {
                rows[r][c] = cm
                    .at(r, c)
                    .mul(&scale_rat)
                    .to_i64()
                    .context("cob_init entry not integer at matrix scale")?;
            }
        }
        Some(rows)
    } else {
        None
    };

    let rem_dim = m_rows - d;
    let best_q = AtomicUsize::new(usize::MAX);
    let best_adds = AtomicUsize::new(0);
    let best_shifts = AtomicUsize::new(0);
    let best_uneg = AtomicUsize::new(0);
    let best_canon = AtomicUsize::new(0);
    let total_eval = AtomicUsize::new(0);
    let stop_local = AtomicBool::new(false);
    let save_lock = Mutex::new(());
    let best_pair: Mutex<Option<(Vec<Vec<i64>>, Vec<Vec<i64>>)>> = Mutex::new(None);
    let start = Instant::now();
    let deadline = start + Duration::from_secs(cfg.time_budget_s.max(1));

    let save_best = |alt_i: &[Vec<i64>], cob_i: &[Vec<i64>], ic: &IntCircuit| -> Result<(usize, usize, usize, usize)> {
        let alt_sms = SmsMatrix::from_i64_rows(alt_i);
        let mut cob_data = vec![BigRat::zero(); d * k];
        for i in 0..d {
            for j in 0..k {
                if cob_i[i][j] != 0 {
                    cob_data[i * k + j] = BigRat::from_i64(cob_i[i][j]).div(&scale_rat);
                }
            }
        }
        let cob_sms = SmsMatrix { rows: d, cols: k, kind: 'Q', data: cob_data };
        verify_alt_cob_exact_q(&alt_sms, &cob_sms, &mat)?;
        let circ = ic.to_circuit(RingKind::Q).optimize_peephole().eliminate_unary_negs(true, cfg.seed);
        let slp = circ.to_slp_string(true);
        let st = verify_slp_text_opts(&slp, &alt_sms, RingKind::Q, true)?;
        let canon = alt_i.iter().filter(|r| r.iter().filter(|&&x| x != 0).count() == 1).count();
        if let Some(ref op) = cfg.out_prefix {
            let base = op.to_string_lossy();
            alt_sms.write_sms(Path::new(&format!("{base}-d{d}ALT.sms")))?;
            cob_sms.write_sms(Path::new(&format!("{base}-d{d}CoB.sms")))?;
            write_atomic_text(Path::new(&format!("{base}-d{d}ALT.slp")), &slp)?;
        }
        Ok((st.add_sub, st.shifts + st.scalings, st.unary_neg, canon))
    };

    let mut init_alt_pair: Option<(Vec<Vec<i64>>, Vec<Vec<i64>>)> = None;
    if let Some(ref ci) = cob_init {
        let alt_i = factor_alt_fast_int(&m_int, ci, k).context("cob_init failed exact integer factorization ALT*CoB==M")?;
        init_alt_pair = Some((ci.clone(), alt_i.clone()));
        *best_pair.lock().unwrap() = Some((ci.clone(), alt_i.clone()));
        let zero_scales = vec![BigRat::one(); m_rows];
        let adj = find_exact_triangles(&alt_i);
        let mut rng = Rng::from_seed(cfg.seed);
        let mut best_ic: Option<IntCircuit> = None;
        for t in 0..64 {
            if let Some(ic) = solve_once_signed_gi(
                d, &alt_i, &zero_scales, &adj, (t % 3) != 0, &mut rng,
                [1, 2, 3, 5, 8][t % 5], [0, 25, 80, 150][(t / 5) % 4], (t & 1) == 0, best_q.load(Ordering::Relaxed),
            ) {
                let q = ic.gates.len();
                if q < best_q.load(Ordering::Relaxed) {
                    best_q.store(q, Ordering::Relaxed);
                    best_ic = Some(ic);
                }
            }
        }
        if cfg.bp_mode {
            for t in 0..32 {
                if let Some(ic) = solve_once_signed_bp(d, &alt_i, &zero_scales, true, &mut rng, [1, 2, 3, 4][t % 4], best_q.load(Ordering::Relaxed)) {
                    let q = ic.gates.len();
                    if q < best_q.load(Ordering::Relaxed) {
                        best_q.store(q, Ordering::Relaxed);
                        best_ic = Some(ic);
                    }
                }
            }
        }
        if let Some(ic) = best_ic {
            let ic = local_search_int_circuit_opts(&ic, true, cfg.seed, cfg.threads.max(1), 64);
            let (a, sh, u, canon) = save_best(&alt_i, ci, &ic)?;
            best_q.store(a + sh, Ordering::Relaxed);
            best_adds.store(a, Ordering::Relaxed);
            best_shifts.store(sh, Ordering::Relaxed);
            best_uneg.store(u, Ordering::Relaxed);
            best_canon.store(canon, Ordering::Relaxed);
        }
    }

    let nt = cfg.threads.max(1);
    let pins = worker_pin_list(cfg.pin, nt, 64 * 1024);
    let zero_scales = vec![BigRat::one(); m_rows];
    let emit_every_s = 5.0;
    let square_cob = d == k;
    let max_cob_abs = (16 * scale_int).clamp(16, 256);

    thread::scope(|s| {
        let mut hs = Vec::with_capacity(nt);
        for tid in 0..nt {
            let m_ref = &m_int;
            let pool_ref = &pool;
            let init_pair_ref = &init_alt_pair;
            let bp_ref = &best_pair;
            let bq_ref = &best_q;
            let ba_ref = &best_adds;
            let bs_ref = &best_shifts;
            let bu_ref = &best_uneg;
            let bc_ref = &best_canon;
            let te_ref = &total_eval;
            let stop_ref = &stop_local;
            let lock_ref = &save_lock;
            let zs_ref = &zero_scales;
            let pin_cpu = pins[tid];
            hs.push(s.spawn(move || {
                if let Some(cpu) = pin_cpu { pin_current_thread(cpu); }
                let mut rng = Rng::stream(cfg.seed, tid as u64, 0);
                let make_identity = || -> (Vec<Vec<i64>>, Vec<Vec<i64>>) {
                    let mut id = vec![vec![0i64; k]; k];
                    let mut alt = m_ref.to_vec();
                    for j in 0..k {
                        let mut step = 1i64;
                        while step < scale_int && alt.iter().all(|r| (r[j] & 1) == 0) {
                            for r in alt.iter_mut() {
                                r[j] /= 2;
                            }
                            step *= 2;
                        }
                        id[j][j] = step;
                    }
                    (id, alt)
                };
                let mut cur_cob: Vec<Vec<i64>>;
                let mut cur_alt: Option<Vec<Vec<i64>>>;
                if let Some((ci, ai)) = init_pair_ref {
                    cur_cob = ci.clone();
                    cur_alt = Some(ai.clone());
                } else {
                    let mut idxs: Vec<usize> = (0..m_rows).collect();
                    rng.shuffle(&mut idxs);
                    let c: Vec<Vec<i64>> = idxs.into_iter().take(d).map(|i| pool_ref[i].clone()).collect();
                    if let Some(a) = factor_alt_fast_int(m_ref, &c, k) {
                        cur_cob = c;
                        cur_alt = Some(a);
                    } else if square_cob {
                        let (id, ma) = make_identity();
                        cur_cob = id;
                        cur_alt = Some(ma);
                    } else {
                        cur_cob = c;
                        cur_alt = None;
                    }
                }
                let mut local_eval = 0usize;
                let mut stagnant = 0usize;
                let mut local_best_q = bq_ref.load(Ordering::Relaxed);
                while !stop_ref.load(Ordering::Relaxed) {
                    if (local_eval & 0x1f) == 0 && (Instant::now() >= deadline || stop.load(Ordering::Relaxed)) {
                        stop_ref.store(true, Ordering::Relaxed);
                        break;
                    }

                    let mut cand_cob: Vec<Vec<i64>>;
                    let mut cand_alt: Option<Vec<Vec<i64>>> = None;

                    if square_cob && cur_alt.is_some() {
                        // Intensify around global best or diversify when stuck.
                        if stagnant >= 96 {
                            stagnant = 0;
                            let use_best = rng.gen_bool(if init_pair_ref.is_some() { 0.85 } else { 0.65 });
                            if use_best && let Some((bc, ba)) = bp_ref.lock().unwrap().clone() {
                                cur_cob = bc;
                                cur_alt = Some(ba);
                                local_best_q = bq_ref.load(Ordering::Relaxed);
                                let kicks = rng.gen_range_inclusive_usize(2, 4);
                                if let Some(ref mut a) = cur_alt {
                                    for _ in 0..kicks {
                                        let i = rng.gen_range_usize(d);
                                        let mut j = rng.gen_range_usize(d - 1);
                                        if j >= i { j += 1; }
                                        let s = if rng.gen_bool(0.5) { 1 } else { -1 };
                                        apply_unimodular_step(&mut cur_cob, a, i, j, s, max_cob_abs, 16);
                                    }
                                }
                            } else {
                                let mut idxs: Vec<usize> = (0..h_start).collect();
                                rng.shuffle(&mut idxs);
                                let c: Vec<Vec<i64>> = idxs.into_iter().take(d).map(|i| pool_ref[i].clone()).collect();
                                if let Some(a) = factor_alt_fast_int(m_ref, &c, k) {
                                    cur_cob = c;
                                    cur_alt = Some(a);
                                    local_best_q = usize::MAX;
                                }
                            }
                        }

                        let roll = rng.gen_range_usize(100);
                        if roll < 50 {
                            // Guided unimodular move: sample 16 elementary moves and pick one with low L1 / high canon.
                            let base_a = cur_alt.as_ref().unwrap();
                            let alt_cap = base_a
                                .iter()
                                .flat_map(|r| r.iter())
                                .map(|v| v.abs())
                                .max()
                                .unwrap_or(1)
                                .clamp(6, 32);
                            let mut picks: Vec<(i64, usize, usize, i64)> = Vec::with_capacity(16);
                            for _ in 0..16 {
                                let i = rng.gen_range_usize(d);
                                let mut j = rng.gen_range_usize(d - 1);
                                if j >= i { j += 1; }
                                let s = if rng.gen_bool(0.5) { 1i64 } else { -1i64 };
                                if (0..k).any(|c| (cur_cob[i][c] + s * cur_cob[j][c]).abs() > max_cob_abs) {
                                    continue;
                                }
                                let mut dl1 = 0i64;
                                let mut ok = true;
                                let mut all_even = true;
                                for r in base_a {
                                    let nv = r[j] - s * r[i];
                                    let na = nv.abs();
                                    if na > alt_cap {
                                        ok = false;
                                        break;
                                    }
                                    if (nv & 1) != 0 {
                                        all_even = false;
                                    }
                                    dl1 += na - r[j].abs();
                                }
                                if ok {
                                    let score = if all_even { dl1 - 24 } else { dl1 };
                                    picks.push((score, i, j, s));
                                }
                            }
                            cand_cob = cur_cob.clone();
                            let mut a = base_a.clone();
                            if !picks.is_empty() {
                                picks.sort_unstable_by_key(|x| x.0);
                                let idx = rng.gen_range_usize(picks.len().min(3));
                                let (_, i, j, s) = picks[idx];
                                if apply_unimodular_step(&mut cand_cob, &mut a, i, j, s, max_cob_abs, alt_cap) {
                                    cand_alt = Some(a);
                                }
                            }
                        } else if roll < 80 {
                            // Random 1-2 step unimodular kick to escape L1 local minima.
                            cand_cob = cur_cob.clone();
                            let mut a = cur_alt.as_ref().unwrap().clone();
                            let steps = rng.gen_range_inclusive_usize(1, 2);
                            let mut moved = false;
                            for _ in 0..steps {
                                let i = rng.gen_range_usize(d);
                                let mut j = rng.gen_range_usize(d - 1);
                                if j >= i { j += 1; }
                                let s = if rng.gen_bool(0.5) { 1 } else { -1 };
                                if apply_unimodular_step(&mut cand_cob, &mut a, i, j, s, max_cob_abs, 32) {
                                    moved = true;
                                }
                            }
                            if moved {
                                cand_alt = Some(a);
                            }
                        } else {
                            // Pool row swap (M rows, unit vectors, H vectors).
                            cand_cob = cur_cob.clone();
                            let swaps = rng.gen_range_inclusive_usize(1, 2);
                            for _ in 0..swaps {
                                let pos = rng.gen_range_usize(d);
                                let ni = if rng.gen_bool(0.30) && pool_ref.len() > h_start {
                                    let lim = if rng.gen_bool(0.7) && h4_count > 0 { h4_count } else { pool_ref.len() - h_start };
                                    h_start + rng.gen_range_usize(lim)
                                } else {
                                    rng.gen_range_usize(h_start)
                                };
                                cand_cob[pos] = pool_ref[ni].clone();
                            }
                        }
                    } else if (local_eval & 0x1ff) == 0 && init_pair_ref.is_none() {
                        let mut idxs: Vec<usize> = (0..h_start).collect();
                        rng.shuffle(&mut idxs);
                        let mut c: Vec<Vec<i64>> = idxs.into_iter().take(d).map(|i| pool_ref[i].clone()).collect();
                        let kh = rng.gen_range_inclusive_usize(0, (d - k).min(6).min(h4_count.max(1)));
                        for slot in 0..kh {
                            let hi = h_start + rng.gen_range_usize(h4_count.max(1));
                            if hi < pool_ref.len() {
                                c[d - 1 - slot] = pool_ref[hi].clone();
                            }
                        }
                        cand_cob = c;
                    } else {
                        cand_cob = cur_cob.clone();
                        let swaps = rng.gen_range_inclusive_usize(1, 3);
                        for _ in 0..swaps {
                            let pos = rng.gen_range_usize(d);
                            let pick_h = rng.gen_bool(0.35) && pool_ref.len() > h_start;
                            let ni = if pick_h {
                                let lim = if rng.gen_bool(0.7) && h4_count > 0 { h4_count } else { pool_ref.len() - h_start };
                                h_start + rng.gen_range_usize(lim)
                            } else {
                                rng.gen_range_usize(h_start)
                            };
                            cand_cob[pos] = pool_ref[ni].clone();
                        }
                    }

                    local_eval += 1;
                    if (local_eval & 0x3f) == 0 {
                        te_ref.fetch_add(0x40, Ordering::Relaxed);
                    }

                    let alt_i = if let Some(a) = cand_alt {
                        a
                    } else {
                        let mut dup = false;
                        for i in 0..d {
                            for j in (i + 1)..d {
                                if cand_cob[i] == cand_cob[j] { dup = true; break; }
                            }
                            if dup { break; }
                        }
                        if dup { continue; }
                        let Some(a) = factor_alt_fast_int(m_ref, &cand_cob, k) else { continue };
                        a
                    };

                    let (nnz, l1, max_abs) = alt_metrics(&alt_i);
                    let cur_bq = bq_ref.load(Ordering::Relaxed);
                    if cur_bq <= 65 && (nnz > 310 || l1 > 440 || max_abs > 8) {
                        stagnant += 1;
                        continue;
                    }

                    let adj = find_exact_triangles(&alt_i);
                    let mut best_local_c: Option<IntCircuit> = None;
                    let mut best_local_g = usize::MAX;
                    let gi_trials = if cfg.bp_mode { 4 } else { 8 };
                    for t in 0..gi_trials {
                        if let Some(c) = solve_once_signed_gi(
                            d, &alt_i, zs_ref, &adj, (t % 3) != 0, &mut rng,
                            [1, 2, 3, 5, 8][t % 5], [0, 25, 80, 150][(t / 5) % 4], (t & 1) == 0,
                            best_local_g.min(cur_bq.saturating_add(4)),
                        ) {
                            let g = c.gates.len();
                            if g < best_local_g { best_local_g = g; best_local_c = Some(c); }
                        }
                    }
                    if cfg.bp_mode {
                        for t in 0..6 {
                            if let Some(c) = solve_once_signed_bp(
                                d, &alt_i, zs_ref, true, &mut rng, [1, 2, 3, 4][t % 4],
                                best_local_g.min(cur_bq.saturating_add(6)),
                            ) {
                                let g = c.gates.len();
                                if g < best_local_g { best_local_g = g; best_local_c = Some(c); }
                            }
                        }
                    }
                    if let Some(mut c) = best_local_c {
                        let mut g = c.gates.len();
                        let cur_global = bq_ref.load(Ordering::Relaxed);
                        if cur_global < usize::MAX / 2 && g <= cur_global.saturating_add(2) {
                            let polished = local_search_int_circuit_opts(&c, true, rng.next_u64(), 1, 24);
                            if polished.gates.len() < g {
                                g = polished.gates.len();
                                c = polished;
                            }
                        }
                        if g < local_best_q {
                            local_best_q = g;
                            cur_cob = cand_cob.clone();
                            cur_alt = Some(alt_i.clone());
                            stagnant = 0;
                        } else if g <= local_best_q.saturating_add(2) || (g <= local_best_q.saturating_add(3) && rng.gen_bool(0.08)) {
                            cur_cob = cand_cob.clone();
                            cur_alt = Some(alt_i.clone());
                            stagnant += 1;
                        } else {
                            stagnant += 1;
                        }
                        if g < bq_ref.load(Ordering::Relaxed) {
                            let _guard = lock_ref.lock().unwrap();
                            if g < bq_ref.load(Ordering::Relaxed)
                                && let Ok((a, sh, u, canon)) = save_best(&alt_i, &cand_cob, &c)
                            {
                                bq_ref.store(a + sh, Ordering::Relaxed);
                                ba_ref.store(a, Ordering::Relaxed);
                                bs_ref.store(sh, Ordering::Relaxed);
                                bu_ref.store(u, Ordering::Relaxed);
                                bc_ref.store(canon, Ordering::Relaxed);
                                *bp_ref.lock().unwrap() = Some((cand_cob.clone(), alt_i.clone()));
                            }
                        }
                    } else {
                        stagnant += 1;
                    }
                }
                te_ref.fetch_add(local_eval & 0x3f, Ordering::Relaxed);
            }));
        }

        // Main thread emits live Visualis telemetry without requiring `on_progress: Send`.
        let mut last_reported_q = usize::MAX;
        let mut last_emit = Instant::now();
        while !stop_local.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(250));
            if Instant::now() >= deadline || stop.load(Ordering::Relaxed) {
                stop_local.store(true, Ordering::Relaxed);
                break;
            }
            let bq = best_q.load(Ordering::Relaxed);
            if bq < usize::MAX && (bq < last_reported_q || last_emit.elapsed().as_secs_f64() >= emit_every_s) {
                last_reported_q = bq;
                last_emit = Instant::now();
                on_progress(&CobQProgress {
                    status: "running",
                    elapsed_s: start.elapsed().as_secs_f64(),
                    d,
                    rows: m_rows,
                    cols: k,
                    rem_dim,
                    best_q: bq,
                    best_canon: best_canon.load(Ordering::Relaxed),
                    evals: total_eval.load(Ordering::Relaxed),
                    ring_label: ring_label.clone(),
                });
            }
        }
        for h in hs { h.join().unwrap(); }
    });

    let evals = total_eval.load(Ordering::Relaxed);
    let elapsed_s = start.elapsed().as_secs_f64();
    let bq = best_q.load(Ordering::Relaxed);
    let interrupted = stop.load(Ordering::Relaxed);
    if bq == usize::MAX {
        on_progress(&CobQProgress {
            status: if interrupted { "interrupted" } else { "failed" },
            elapsed_s,
            d,
            rows: m_rows,
            cols: k,
            rem_dim,
            best_q: 0,
            best_canon: 0,
            evals,
            ring_label,
        });
        bail!("no valid CoB factorization found within budget (evals={evals})");
    }
    on_progress(&CobQProgress {
        status: if interrupted { "interrupted" } else { "completed" },
        elapsed_s,
        d,
        rows: m_rows,
        cols: k,
        rem_dim,
        best_q: bq,
        best_canon: best_canon.load(Ordering::Relaxed),
        evals,
        ring_label,
    });
    Ok(CobQSummary {
        rows: m_rows,
        cols: k,
        d,
        rem_dim,
        best_q: bq,
        adds: best_adds.load(Ordering::Relaxed),
        shifts: best_shifts.load(Ordering::Relaxed),
        unary_neg: best_uneg.load(Ordering::Relaxed),
        best_canon: best_canon.load(Ordering::Relaxed),
        evals,
        elapsed_s,
        interrupted,
    })
}

pub fn run_cob_ambient_q(
    cfg: &CobQConfig,
    stop: &AtomicBool,
    mut on_progress: impl FnMut(&CobQProgress),
) -> Result<CobQSummary> {
    let raw = SmsMatrix::from_file(&cfg.matrix_path)?;
    let mat = if cfg.transpose { raw.transpose() } else { raw };
    let (m_int, scale_exp) = mat.to_dyadic_scaled_global()?;
    let m_rows = mat.rows;
    let k = mat.cols;
    if k > 32 {
        bail!("cob-ambient-q specialized vector kernel supports cols <= 32, got {k}");
    }
    let d = cfg.d;
    if d < k || d >= m_rows {
        bail!("require {k} <= d < {m_rows}, got d={d}");
    }
    let scale_rat = BigRat::from_i128(1i128 << scale_exp);
    let ring_label = if scale_exp == 0 { "Z" } else { "Z[1/2]" }.to_string();
    let m_v32: Vec<Vec32> = m_int.iter().map(|r| to_vec32(r)).collect();

    let cob_init: Option<Vec<Vec32>> = if let Some(ref cp) = cfg.cob_init_path {
        let cm = SmsMatrix::from_file(cp)?;
        if cm.rows != d || cm.cols != k {
            bail!("cob_init dims {}x{} != {d}x{k}", cm.rows, cm.cols);
        }
        let mut rows = Vec::with_capacity(d);
        for r in 0..d {
            let mut v = [0i64; 32];
            for c in 0..k {
                v[c] = cm.at(r, c).mul(&scale_rat).to_i64().context("cob_init entry not integer at matrix scale")?;
            }
            rows.push(v);
        }
        Some(rows)
    } else {
        None
    };

    if cfg.fixed_cob && cob_init.is_none() {
        bail!("--fixed-cob requires --cob-init");
    }
    let rem_dim = m_rows - d;
    let max_ambient_gates = (m_rows * 3).clamp(96, 256);
    let save_best = |ic: &IntCircuit, cob_rows: &[Vec32]| -> Result<(usize, usize, usize, usize)> {
        let alt_sms = circuit_to_alt_sms(ic, m_rows, d);
        let mut cob_data = vec![BigRat::zero(); d * k];
        for i in 0..d {
            for j in 0..k {
                if cob_rows[i][j] != 0 {
                    cob_data[i * k + j] = BigRat::from_i64(cob_rows[i][j]).div(&scale_rat);
                }
            }
        }
        let cob_sms = SmsMatrix { rows: d, cols: k, kind: 'Q', data: cob_data };
        verify_alt_cob_exact_q(&alt_sms, &cob_sms, &mat)?;
        let circ = ic.to_circuit(RingKind::Q).optimize_peephole().eliminate_unary_negs(true, cfg.seed);
        let slp = circ.to_slp_string(true);
        let st = verify_slp_text_opts(&slp, &alt_sms, RingKind::Q, true)?;
        let canon = (0..m_rows)
            .filter(|&r| (0..d).filter(|&c| !alt_sms.at(r, c).is_zero()).count() == 1)
            .count();
        if let Some(ref op) = cfg.out_prefix {
            let base = op.to_string_lossy();
            alt_sms.write_sms(Path::new(&format!("{base}-d{d}ALT.sms")))?;
            cob_sms.write_sms(Path::new(&format!("{base}-d{d}CoB.sms")))?;
            write_atomic_text(Path::new(&format!("{base}-d{d}ALT.slp")), &slp)?;
        }
        Ok((st.add_sub, st.shifts + st.scalings, st.unary_neg, canon))
    };

    if cfg.eval_only {
        let ci = cob_init.as_ref().context("--eval-only requires --cob-init")?;
        let t0 = Instant::now();
        let best_q = CachePaddedAtomicUsize::new(usize::MAX);
        let best_circ: Mutex<Option<IntCircuit>> = Mutex::new(None);
        let nt = cfg.threads.max(1).min(cfg.trials.max(1));
        let per = cfg.trials.max(1).div_ceil(nt);
        let pins = worker_pin_list(cfg.pin, nt, 64 * 1024);
        thread::scope(|s| {
            let mut hs = Vec::new();
            for tid in 0..nt {
                let bq = &best_q.inner;
                let bc = &best_circ;
                let m_ref = &m_v32;
                let pin_cpu = pins[tid];
                hs.push(s.spawn(move || {
                    if let Some(cpu) = pin_cpu { pin_current_thread(cpu); }
                    let mut rng = Rng::stream(cfg.seed, tid as u64, 0);
                    let mut pool = AmbientScratchPool::new(d, m_rows);
                    for t in 0..per {
                        let cur = bq.load(Ordering::Relaxed).min(max_ambient_gates);
                        if let Some(c) = solve_once_ambient_with_pool(
                            ci, m_ref, k, &mut rng, [1, 2, 3, 5, 8, 12][t % 6], (t & 1) == 0, cur, &mut pool,
                        ) {
                            let q = c.gates.len();
                            if q < bq.load(Ordering::Relaxed) {
                                let mut g = bc.lock().unwrap();
                                if q < bq.load(Ordering::Relaxed) {
                                    bq.store(q, Ordering::Relaxed);
                                    *g = Some(c);
                                }
                            }
                        }
                    }
                }));
            }
            for h in hs { h.join().unwrap(); }
        });
        let circ = best_circ.into_inner().unwrap().context("ambient BP failed to synthesize a circuit")?;
        let (a, sh, u, canon) = save_best(&circ, ci)?;
        let elapsed_s = t0.elapsed().as_secs_f64();
        on_progress(&CobQProgress {
            status: "completed",
            elapsed_s,
            d,
            rows: m_rows,
            cols: k,
            rem_dim,
            best_q: a + sh,
            best_canon: canon,
            evals: cfg.trials,
            ring_label,
        });
        return Ok(CobQSummary {
            rows: m_rows,
            cols: k,
            d,
            rem_dim,
            best_q: a + sh,
            adds: a,
            shifts: sh,
            unary_neg: u,
            best_canon: canon,
            evals: cfg.trials,
            elapsed_s,
            interrupted: false,
        });
    }

    // Build H-vector pool
    let mut h_map: HashMap<Vec32, usize> = HashMap::new();
    for i in 0..m_rows {
        for j in (i + 1)..m_rows {
            if let Some((sp, _)) = sign_norm32(add32(&m_v32[i], &m_v32[j])) {
                *h_map.entry(sp).or_insert(0) += 1;
            }
            if let Some((sm, _)) = sign_norm32(sub32(&m_v32[i], &m_v32[j])) {
                *h_map.entry(sm).or_insert(0) += 1;
            }
        }
    }
    let mut h_sorted: Vec<(Vec32, usize)> = h_map.into_iter().filter(|(_, c)| *c >= 2).collect();
    h_sorted.sort_unstable_by_key(|(v, c)| (std::cmp::Reverse(*c), l1_32(v)));
    let h4_count = h_sorted.iter().filter(|(_, c)| *c >= 4).count();
    let mut pool: Vec<Vec32> = Vec::with_capacity(m_rows + h_sorted.len());
    for &r in &m_v32 {
        if let Some((nv, _)) = sign_norm32(r)
            && !pool.contains(&nv)
        {
            pool.push(nv);
        }
    }
    let m_pool = pool.len();
    for (hv, _) in &h_sorted {
        if !pool.contains(hv) {
            pool.push(*hv);
        }
    }

    let best_q = CachePaddedAtomicUsize::new(usize::MAX);
    let best_adds = AtomicUsize::new(0);
    let best_shifts = AtomicUsize::new(0);
    let best_uneg = AtomicUsize::new(0);
    let best_canon = AtomicUsize::new(0);
    let total_eval = CachePaddedAtomicUsize::new(0);
    let stop_local = AtomicBool::new(false);
    let save_lock = Mutex::new(());
    let start = Instant::now();
    let deadline = start + Duration::from_secs(cfg.time_budget_s.max(1));

    if let Some(ref ci) = cob_init {
        let mut rng = Rng::from_seed(cfg.seed);
        let mut amb_pool = AmbientScratchPool::new(d, m_rows);
        let mut init_best: Option<IntCircuit> = None;
        for t in 0..32 {
            let cur = best_q.inner.load(Ordering::Relaxed).min(max_ambient_gates);
            if let Some(c) = solve_once_ambient_with_pool(ci, &m_v32, k, &mut rng, [1, 2, 3, 5, 8][t % 5], (t & 1) == 0, cur, &mut amb_pool) {
                let q = c.gates.len();
                if q < cur {
                    best_q.inner.store(q, Ordering::Relaxed);
                    init_best = Some(c);
                }
            }
        }
        if let Some(c) = init_best {
            let (a, sh, u, canon) = save_best(&c, ci)?;
            best_q.inner.store(a + sh, Ordering::Relaxed);
            best_adds.store(a, Ordering::Relaxed);
            best_shifts.store(sh, Ordering::Relaxed);
            best_uneg.store(u, Ordering::Relaxed);
            best_canon.store(canon, Ordering::Relaxed);
        }
    }

    let nt = cfg.threads.max(1);
    let pins = worker_pin_list(cfg.pin, nt, 64 * 1024);
    thread::scope(|s| {
        let mut hs = Vec::with_capacity(nt);
        for tid in 0..nt {
            let m_ref = &m_v32;
            let pool_ref = &pool;
            let ci_ref = &cob_init;
            let bq_ref = &best_q.inner;
            let ba_ref = &best_adds;
            let bs_ref = &best_shifts;
            let bu_ref = &best_uneg;
            let bc_ref = &best_canon;
            let te_ref = &total_eval.inner;
            let stop_ref = &stop_local;
            let lock_ref = &save_lock;
            let pin_cpu = pins[tid];
            hs.push(s.spawn(move || {
                if let Some(cpu) = pin_cpu { pin_current_thread(cpu); }
                let mut rng = Rng::stream(cfg.seed, tid as u64, 0);
                let mut amb_pool = AmbientScratchPool::new(d, m_rows);
                let mut cur_cob: Vec<Vec32> = if let Some(ci) = ci_ref {
                    ci.clone()
                } else {
                    let mut idxs: Vec<usize> = (0..m_pool).collect();
                    rng.shuffle(&mut idxs);
                    idxs.into_iter().take(d).map(|i| pool_ref[i]).collect()
                };
                let mut local_eval = 0usize;
                let mut local_best_q = bq_ref.load(Ordering::Relaxed);
                while !stop_ref.load(Ordering::Relaxed) {
                    if (local_eval & 0x3) == 0 && (Instant::now() >= deadline || stop.load(Ordering::Relaxed)) {
                        stop_ref.store(true, Ordering::Relaxed);
                        break;
                    }
                    let cand = if cfg.fixed_cob {
                        ci_ref.as_ref().unwrap().clone()
                    } else if (local_eval & 0x1ff) == 0 {
                        let mut idxs: Vec<usize> = (0..m_pool).collect();
                        rng.shuffle(&mut idxs);
                        idxs.into_iter().take(d).map(|i| pool_ref[i]).collect()
                    } else {
                        let mut c = cur_cob.clone();
                        let swaps = rng.gen_range_inclusive_usize(1, 2);
                        for _ in 0..swaps {
                            let pos = rng.gen_range_usize(d);
                            let pick_h = rng.gen_bool(0.35) && pool_ref.len() > m_pool;
                            let ni = if pick_h {
                                let h_len = pool_ref.len() - m_pool;
                                let lim = if rng.gen_bool(0.7) && h4_count > 0 { h4_count.min(h_len) } else { h_len };
                                m_pool + rng.gen_range_usize(lim)
                            } else {
                                rng.gen_range_usize(m_pool)
                            };
                            c[pos] = pool_ref[ni];
                        }
                        c
                    };
                    local_eval += 1;
                    if (local_eval & 0x3f) == 0 {
                        te_ref.fetch_add(0x40, Ordering::Relaxed);
                    }
                    if !cfg.fixed_cob {
                        let mut dup = false;
                        for i in 0..d {
                            for j in (i + 1)..d {
                                if cand[i] == cand[j] { dup = true; break; }
                            }
                            if dup { break; }
                        }
                        if dup { continue; }
                    }
                    let cur_bq = bq_ref.load(Ordering::Relaxed);
                    let mut best_c: Option<IntCircuit> = None;
                    if cfg.fixed_cob {
                        let tie_k = [1, 2, 3, 5, 8, 13][rng.gen_range_usize(6)];
                        let allow_sub = rng.gen_bool(0.5);
                        best_c = solve_once_ambient_with_pool(&cand, m_ref, k, &mut rng, tie_k, allow_sub, cur_bq.min(max_ambient_gates), &mut amb_pool);
                    } else {
                        let mut best_g = usize::MAX;
                        let cutoff = cur_bq.saturating_add(4).min(max_ambient_gates);
                        for t in 0..4 {
                            if stop_ref.load(Ordering::Relaxed) { break; }
                            if let Some(c) = solve_once_ambient_with_pool(&cand, m_ref, k, &mut rng, [1, 2, 3, 5][t], (t & 1) == 0, best_g.min(cutoff), &mut amb_pool) {
                                let g = c.gates.len();
                                if g < best_g { best_g = g; best_c = Some(c); }
                            }
                        }
                    }
                    if let Some(c) = best_c {
                        let g = c.gates.len();
                        if g <= local_best_q + 2 {
                            cur_cob = cand.clone();
                            if g < local_best_q { local_best_q = g; }
                        }
                        if g < bq_ref.load(Ordering::Relaxed) {
                            let mut win_c = c;
                            let mut win_g = g;
                            if !cfg.fixed_cob {
                                for t in 0..16 {
                                    if stop_ref.load(Ordering::Relaxed) { break; }
                                    if let Some(c2) = solve_once_ambient_with_pool(&cand, m_ref, k, &mut rng, [1, 2, 3, 5, 8][t % 5], (t & 1) == 0, win_g, &mut amb_pool)
                                        && c2.gates.len() < win_g
                                    {
                                        win_g = c2.gates.len();
                                        win_c = c2;
                                    }
                                }
                            }
                            let _guard = lock_ref.lock().unwrap();
                            if win_g < bq_ref.load(Ordering::Relaxed)
                                && let Ok((a, sh, u, canon)) = save_best(&win_c, &cand)
                            {
                                bq_ref.store(a + sh, Ordering::Relaxed);
                                ba_ref.store(a, Ordering::Relaxed);
                                bs_ref.store(sh, Ordering::Relaxed);
                                bu_ref.store(u, Ordering::Relaxed);
                                bc_ref.store(canon, Ordering::Relaxed);
                            }
                        }
                    }
                }
                te_ref.fetch_add(local_eval & 0x3f, Ordering::Relaxed);
            }));
        }
        let emit_every_s = 2.0;
        let mut last_reported_q = usize::MAX;
        let mut last_emit = Instant::now();
        while !stop_local.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(250));
            if Instant::now() >= deadline || stop.load(Ordering::Relaxed) {
                stop_local.store(true, Ordering::Relaxed);
                break;
            }
            let bq = best_q.inner.load(Ordering::Relaxed);
            if bq < usize::MAX && (bq < last_reported_q || last_emit.elapsed().as_secs_f64() >= emit_every_s) {
                last_reported_q = bq;
                last_emit = Instant::now();
                on_progress(&CobQProgress {
                    status: "running",
                    elapsed_s: start.elapsed().as_secs_f64(),
                    d,
                    rows: m_rows,
                    cols: k,
                    rem_dim,
                    best_q: bq,
                    best_canon: best_canon.load(Ordering::Relaxed),
                    evals: total_eval.inner.load(Ordering::Relaxed),
                    ring_label: ring_label.clone(),
                });
            }
        }
        for h in hs { h.join().unwrap(); }
    });

    let evals = total_eval.inner.load(Ordering::Relaxed);
    let elapsed_s = start.elapsed().as_secs_f64();
    let bq = best_q.inner.load(Ordering::Relaxed);
    let interrupted = stop.load(Ordering::Relaxed);
    if bq == usize::MAX {
        on_progress(&CobQProgress {
            status: if interrupted { "interrupted" } else { "failed" },
            elapsed_s,
            d,
            rows: m_rows,
            cols: k,
            rem_dim,
            best_q: 0,
            best_canon: 0,
            evals,
            ring_label,
        });
        bail!("no valid ambient CoB circuit found within budget (evals={evals})");
    }
    on_progress(&CobQProgress {
        status: if interrupted { "interrupted" } else { "completed" },
        elapsed_s,
        d,
        rows: m_rows,
        cols: k,
        rem_dim,
        best_q: bq,
        best_canon: best_canon.load(Ordering::Relaxed),
        evals,
        ring_label,
    });
    Ok(CobQSummary {
        rows: m_rows,
        cols: k,
        d,
        rem_dim,
        best_q: bq,
        adds: best_adds.load(Ordering::Relaxed),
        shifts: best_shifts.load(Ordering::Relaxed),
        unary_neg: best_uneg.load(Ordering::Relaxed),
        best_canon: best_canon.load(Ordering::Relaxed),
        evals,
        elapsed_s,
        interrupted,
    })
}

// ---------------------------------------------------------------------------
// Exact Z_T reverse-peeling triangle-DAG builder (`cob-exact-zt`)
// ---------------------------------------------------------------------------

fn transpose_4x4_rows(rows: &[Vec<i64>]) -> Vec<Vec<i64>> {
    rows.iter()
        .map(|r| {
            let mut out = vec![0i64; 16];
            for i in 0..4 {
                for j in 0..4 {
                    out[j * 4 + i] = r[i * 4 + j];
                }
            }
            out
        })
        .collect()
}

fn canonicalize_rows_zt(rows: &[Vec<i64>]) -> (Vec<Vec<i64>>, Vec<usize>, Vec<i8>) {
    let mut keys: Vec<Vec<i64>> = Vec::new();
    let mut key_map: HashMap<Vec<i64>, usize> = HashMap::new();
    let mut row_to_key = Vec::with_capacity(rows.len());
    let mut row_to_sign = Vec::with_capacity(rows.len());
    for r in rows {
        let sgn = r.iter().find(|&&v| v != 0).map(|&v| if v > 0 { 1i8 } else { -1i8 }).unwrap_or(1i8);
        let key: Vec<i64> = r.iter().map(|&v| v * sgn as i64).collect();
        let idx = if let Some(&i) = key_map.get(&key) {
            i
        } else {
            let i = keys.len();
            key_map.insert(key.clone(), i);
            keys.push(key);
            i
        };
        row_to_key.push(idx);
        row_to_sign.push(sgn);
    }
    (keys, row_to_key, row_to_sign)
}

fn find_zt_triangles(keys: &[Vec<i64>]) -> Vec<(usize, usize, usize)> {
    let u = keys.len();
    let dim = keys[0].len();
    let mut kmap: HashMap<Vec<i64>, usize> = HashMap::with_capacity(u);
    for (i, k) in keys.iter().enumerate() {
        kmap.insert(k.clone(), i);
    }
    let mut tris = Vec::new();
    let mut seen: HashSet<(usize, usize, usize)> = HashSet::new();
    let mut sm = vec![0i64; dim];
    let mut cr = vec![0i64; dim];
    for i in 0..u {
        for j in (i + 1)..u {
            for &s in &[1i64, -1i64] {
                let mut ok = true;
                let mut first_nz = 0i64;
                for t in 0..dim {
                    let v = keys[i][t] + s * keys[j][t];
                    if !(-1..=1).contains(&v) { ok = false; break; }
                    sm[t] = v;
                    if first_nz == 0 && v != 0 { first_nz = v; }
                }
                if !ok || first_nz == 0 { continue; }
                for t in 0..dim { cr[t] = sm[t] * first_nz; }
                if let Some(&k) = kmap.get(&cr) && k != i && k != j {
                    let mut tri = [i, j, k];
                    tri.sort_unstable();
                    let tup = (tri[0], tri[1], tri[2]);
                    if seen.insert(tup) { tris.push(tup); }
                }
            }
        }
    }
    tris
}

#[derive(Clone, Copy, Debug)]
struct ZtPeelStep {
    rem: usize,
    a: usize,
    b: usize,
    s_a: i8,
    s_b: i8,
}

fn zt_relation_signs(keys: &[Vec<i64>], rem: usize, a: usize, b: usize) -> (i8, i8) {
    let dim = keys[0].len();
    for &s_a in &[1i8, -1i8] {
        for &s_b in &[1i8, -1i8] {
            if (0..dim).all(|t| keys[rem][t] == (s_a as i64) * keys[a][t] + (s_b as i64) * keys[b][t]) {
                return (s_a, s_b);
            }
        }
    }
    unreachable!("triangle vertices must satisfy a +/- b = +/- c");
}

fn peel_zt_best(keys: &[Vec<i64>], tris: &[(usize, usize, usize)], trials: usize, seed: u64) -> (Vec<usize>, Vec<ZtPeelStep>) {
    let u = keys.len();
    let mut inc: Vec<Vec<usize>> = vec![Vec::new(); u];
    for (ti, &(a, b, c)) in tris.iter().enumerate() {
        inc[a].push(ti);
        inc[b].push(ti);
        inc[c].push(ti);
    }
    let mut rng = Rng::from_seed(seed);
    let mut best_d = u;
    let mut best_steps = Vec::new();
    let mut best_alive = vec![true; u];
    for mode in 0..trials.max(1) {
        let mut alive = vec![true; u];
        let mut deg = vec![0usize; u];
        let mut steps = Vec::new();
        let mut rem_cnt = u;
        loop {
            deg.fill(0);
            for &(a, b, c) in tris {
                if alive[a] && alive[b] && alive[c] {
                    deg[a] += 1;
                    deg[b] += 1;
                    deg[c] += 1;
                }
            }
            let cands: Vec<usize> = (0..u).filter(|&v| deg[v] > 0).collect();
            if cands.is_empty() { break; }
            let pick = if mode == 0 {
                *cands.iter().min_by_key(|&&v| (deg[v], v)).unwrap()
            } else if mode == 1 {
                *cands.iter().max_by_key(|&&v| (deg[v], std::cmp::Reverse(v))).unwrap()
            } else {
                let weights: Vec<f64> = cands.iter().map(|&v| 1.0 / ((deg[v] as f64) * (deg[v] as f64))).collect();
                let sum: f64 = weights.iter().sum();
                let mut draw = rng.next_f64() * sum;
                let mut chosen = *cands.last().unwrap();
                for (idx, &w) in weights.iter().enumerate() {
                    if draw <= w { chosen = cands[idx]; break; }
                    draw -= w;
                }
                chosen
            };
            let active_tris: Vec<_> = inc[pick]
                .iter()
                .map(|&ti| tris[ti])
                .filter(|&(a, b, c)| alive[a] && alive[b] && alive[c])
                .collect();
            let (a, b, c) = if mode < 2 { active_tris[0] } else { active_tris[rng.gen_range_usize(active_tris.len())] };
            let (x, y) = if a == pick { (b, c) } else if b == pick { (a, c) } else { (a, b) };
            let (s_x, s_y) = zt_relation_signs(keys, pick, x, y);
            steps.push(ZtPeelStep { rem: pick, a: x, b: y, s_a: s_x, s_b: s_y });
            alive[pick] = false;
            rem_cnt -= 1;
        }
        if rem_cnt < best_d {
            best_d = rem_cnt;
            best_steps = steps;
            best_alive = alive;
        }
    }
    ((0..u).filter(|&v| best_alive[v]).collect(), best_steps)
}

fn mat_mul_i64(a: &[Vec<i64>], b: &[Vec<i64>]) -> Vec<Vec<i64>> {
    let m = a.len();
    let k = a[0].len();
    let n = b[0].len();
    let mut out = vec![vec![0i64; n]; m];
    for i in 0..m {
        for t in 0..k {
            let av = a[i][t];
            if av == 0 { continue; }
            for j in 0..n {
                out[i][j] += av * b[t][j];
            }
        }
    }
    out
}

fn build_input_alt_zt(
    rank: usize,
    keys: &[Vec<i64>],
    row_to_key: &[usize],
    row_to_sign: &mut [i8],
    p_sign: &mut [i8],
    base_keys: &[usize],
    peel_steps: &[ZtPeelStep],
) -> (Vec<Vec<i64>>, Vec<Vec<i64>>, String) {
    let u = keys.len();
    let d = base_keys.len();
    let k_dim = keys[0].len();
    let mut cob = vec![vec![0i64; k_dim]; d];
    let mut wire_name = vec![String::new(); u];
    let mut wire_sign = vec![1i8; u];
    let mut key_vec = vec![vec![0i64; d]; u];
    for (j, &bk) in base_keys.iter().enumerate() {
        cob[j] = keys[bk].clone();
        wire_name[bk] = format!("i{j}");
        wire_sign[bk] = 1;
        key_vec[bk][j] = 1;
    }
    let mut lines = Vec::new();
    for (si, st) in peel_steps.iter().rev().enumerate() {
        let ea = st.s_a * wire_sign[st.a];
        let eb = st.s_b * wire_sign[st.b];
        let tname = format!("t{si}");
        let (ws, expr) = match (ea, eb) {
            (1, 1) => (1i8, format!("{}+{}", wire_name[st.a], wire_name[st.b])),
            (1, -1) => (1i8, format!("{}-{}", wire_name[st.a], wire_name[st.b])),
            (-1, 1) => (1i8, format!("{}-{}", wire_name[st.b], wire_name[st.a])),
            (-1, -1) => (-1i8, format!("{}+{}", wire_name[st.a], wire_name[st.b])),
            _ => unreachable!(),
        };
        lines.push(format!("{tname}:={expr};"));
        wire_name[st.rem] = tname;
        wire_sign[st.rem] = ws;
        for j in 0..d {
            key_vec[st.rem][j] = (ws as i64) * ((ea as i64) * key_vec[st.a][j] + (eb as i64) * key_vec[st.b][j]);
        }
    }
    let mut alt = vec![vec![0i64; d]; rank];
    for t in 0..rank {
        let key = row_to_key[t];
        if row_to_sign[t] != wire_sign[key] {
            row_to_sign[t] = wire_sign[key];
            p_sign[t] = -p_sign[t];
        }
        lines.push(format!("o{t}:={};", wire_name[key]));
        alt[t] = key_vec[key].clone();
    }
    (alt, cob, lines.join("\n") + "\n")
}

fn build_output_alt_zt_tellegen(
    rank: usize,
    keys: &[Vec<i64>],
    row_to_key: &[usize],
    p_sign: &[i8],
    base_keys: &[usize],
    peel_steps: &[ZtPeelStep],
) -> (Vec<Vec<i64>>, Vec<Vec<i64>>, String) {
    let u = keys.len();
    let d = base_keys.len();
    let k_dim = keys[0].len();
    let mut groups: Vec<Vec<(usize, i8)>> = vec![Vec::new(); u];
    for t in 0..rank {
        groups[row_to_key[t]].push((t, p_sign[t]));
    }
    let mut lines = Vec::new();
    let mut tmp_id = 0usize;
    let mut acc_name = vec![String::new(); u];
    let mut acc_sign = vec![1i8; u];
    let mut acc_vec = vec![vec![0i64; rank]; u];
    for k in 0..u {
        let g = &mut groups[k];
        if let Some(pos_i) = g.iter().position(|&(_, s)| s > 0) {
            g.swap(0, pos_i);
            acc_sign[k] = 1;
        } else {
            acc_sign[k] = -1;
        }
        let (t0, s0) = g[0];
        let mut cur = format!("i{t0}");
        acc_vec[k][t0] = s0 as i64 * acc_sign[k] as i64;
        for &(tm, sm) in &g[1..] {
            let eff = sm * acc_sign[k];
            let nt = format!("t{tmp_id}");
            tmp_id += 1;
            let op = if eff > 0 { '+' } else { '-' };
            lines.push(format!("{nt}:={cur}{op}i{tm};"));
            acc_vec[k][tm] += eff as i64;
            cur = nt;
        }
        acc_name[k] = cur;
    }
    for st in peel_steps {
        let rname = acc_name[st.rem].clone();
        let rs = acc_sign[st.rem];
        for &(dst, s_dst) in &[(st.a, st.s_a), (st.b, st.s_b)] {
            let eff = acc_sign[dst] * rs * s_dst;
            let nt = format!("t{tmp_id}");
            tmp_id += 1;
            let op = if eff > 0 { '+' } else { '-' };
            lines.push(format!("{nt}:={}{op}{rname};", acc_name[dst]));
            for col in 0..rank {
                acc_vec[dst][col] += (eff as i64) * acc_vec[st.rem][col];
            }
            acc_name[dst] = nt;
        }
    }
    let mut alt = vec![vec![0i64; rank]; d];
    let mut cob = vec![vec![0i64; d]; k_dim];
    for (j, &bk) in base_keys.iter().enumerate() {
        lines.push(format!("o{j}:={};", acc_name[bk]));
        alt[j] = acc_vec[bk].clone();
        for r in 0..k_dim {
            cob[r][j] = (acc_sign[bk] as i64) * keys[bk][r];
        }
    }
    (alt, cob, lines.join("\n") + "\n")
}

#[allow(clippy::too_many_arguments)]
pub fn run_cob_exact_zt(
    scheme: &Path,
    p_mode: &str,
    peel_p: bool,
    trials: usize,
    bp_trials: usize,
    threads: usize,
    seed: u64,
    out_prefix: Option<&Path>,
) -> Result<CobExactZtSummary> {
    let t0 = Instant::now();
    let (rank, raw_legs) = parse_zt_scheme_4x4(scheme)?;
    verify_brent_4x4_int(&raw_legs[0], &raw_legs[1], &raw_legs[2])?;
    let uniq_cnts: [usize; 3] = [
        canonicalize_rows_zt(&raw_legs[0]).0.len(),
        canonicalize_rows_zt(&raw_legs[1]).0.len(),
        canonicalize_rows_zt(&raw_legs[2]).0.len(),
    ];
    let tri_cnts: [usize; 3] = [
        find_zt_triangles(&canonicalize_rows_zt(&raw_legs[0]).0).len(),
        find_zt_triangles(&canonicalize_rows_zt(&raw_legs[1]).0).len(),
        find_zt_triangles(&canonicalize_rows_zt(&raw_legs[2]).0).len(),
    ];
    let p_idx = match p_mode {
        "auto" => (0..3).min_by_key(|&i| (uniq_cnts[i], tri_cnts[i])).unwrap(),
        "0" => 0,
        "1" => 1,
        "2" => 2,
        other => bail!("invalid --p-mode {other}, expected auto|0|1|2"),
    };
    let (l_mat, r_mat, p_mat) = match p_idx {
        2 => (raw_legs[0].clone(), raw_legs[1].clone(), raw_legs[2].clone()),
        0 => (raw_legs[1].clone(), transpose_4x4_rows(&raw_legs[2]), transpose_4x4_rows(&raw_legs[0])),
        _ => (transpose_4x4_rows(&raw_legs[2]), raw_legs[0].clone(), transpose_4x4_rows(&raw_legs[1])),
    };
    verify_brent_4x4_int(&l_mat, &r_mat, &p_mat)?;

    let (l_keys, l_rk, mut l_rs) = canonicalize_rows_zt(&l_mat);
    let (r_keys, r_rk, mut r_rs) = canonicalize_rows_zt(&r_mat);
    let (p_keys, p_rk, mut p_rs) = canonicalize_rows_zt(&p_mat);
    let l_tris = find_zt_triangles(&l_keys);
    let r_tris = find_zt_triangles(&r_keys);
    let p_tris = find_zt_triangles(&p_keys);

    let (l_base, l_steps) = peel_zt_best(&l_keys, &l_tris, trials, seed.wrapping_add(11));
    let (r_base, r_steps) = peel_zt_best(&r_keys, &r_tris, trials, seed.wrapping_add(23));
    let (p_base, p_steps) = if peel_p {
        peel_zt_best(&p_keys, &p_tris, trials, seed.wrapping_add(37))
    } else {
        ((0..p_keys.len()).collect(), Vec::new())
    };

    let (alt_l, cob_l, slp_alt_l) = build_input_alt_zt(rank, &l_keys, &l_rk, &mut l_rs, &mut p_rs, &l_base, &l_steps);
    let (alt_r, cob_r, slp_alt_r) = build_input_alt_zt(rank, &r_keys, &r_rk, &mut r_rs, &mut p_rs, &r_base, &r_steps);
    let (alt_p, cob_p, slp_alt_p) = build_output_alt_zt_tellegen(rank, &p_keys, &p_rk, &p_rs, &p_base, &p_steps);

    let (dl, dr, dp) = (l_base.len(), r_base.len(), p_base.len());
    let alt_l_sms = SmsMatrix::from_i64_rows(&alt_l);
    let alt_r_sms = SmsMatrix::from_i64_rows(&alt_r);
    let alt_p_sms = SmsMatrix::from_i64_rows(&alt_p);
    let cob_l_sms = SmsMatrix::from_i64_rows(&cob_l);
    let cob_r_sms = SmsMatrix::from_i64_rows(&cob_r);
    let cob_p_sms = SmsMatrix::from_i64_rows(&cob_p);

    let st_al = verify_slp_text(&slp_alt_l, &alt_l_sms, RingKind::Z)?;
    let st_ar = verify_slp_text(&slp_alt_r, &alt_r_sms, RingKind::Z)?;
    let st_ap = verify_slp_text(&slp_alt_p, &alt_p_sms, RingKind::Z)?;
    if st_al.mult_like() != 0 || st_ar.mult_like() != 0 || st_ap.mult_like() != 0 || st_al.unary_neg != 0 || st_ar.unary_neg != 0 || st_ap.unary_neg != 0 {
        bail!("unexpected shift/scaling/unary negation in exact Z ALT SLPs");
    }

    let rec_l = mat_mul_i64(&alt_l, &cob_l);
    let rec_r = mat_mul_i64(&alt_r, &cob_r);
    let rec_p_t = mat_mul_i64(&cob_p, &alt_p);
    let mut rec_p = vec![vec![0i64; 16]; rank];
    for t in 0..rank {
        for r in 0..16 { rec_p[t][r] = rec_p_t[r][t]; }
    }
    verify_brent_4x4_int(&rec_l, &rec_r, &rec_p)?;

    let (ql, qr, qp) = (st_al.add_sub, st_ar.add_sub, st_ap.add_sub);
    let c_num = (rank - dl) * (rank - dr) * (rank - dp)
        + ql * (rank - dr) * (rank - dp)
        + qr * (rank - dl) * (rank - dp)
        + qp * (rank - dl) * (rank - dr);
    let c_den = (rank - dl) * (rank - dr) * (rank - dp);
    let g_c = gcd_i64(c_num as i64, c_den as i64) as usize;
    let c_exact = format!("{}/{}", c_num / g_c, c_den / g_c);
    let c_val = c_num as f64 / c_den as f64;

    let (slp_cl, cl_ops, _) = opt_cob_mat_q(&cob_l_sms, false, bp_trials, threads, seed.wrapping_add(101))?;
    let (slp_cr, cr_ops, _) = opt_cob_mat_q(&cob_r_sms, false, bp_trials, threads, seed.wrapping_add(202))?;
    let (slp_cp_dir, cp_dir, _) = opt_cob_mat_q(&cob_p_sms, false, bp_trials, threads, seed.wrapping_add(303))?;
    let (slp_cp_tr, cp_tr_ops, _) = opt_cob_mat_q(&cob_p_sms, true, bp_trials, threads, seed.wrapping_add(404))?;
    let cp_best = cp_dir.min(cp_tr_ops + dp.saturating_sub(16));

    if let Some(op) = out_prefix {
        let base = op.to_string_lossy();
        alt_l_sms.write_sms(Path::new(&format!("{base}-ALT_L.sms")))?;
        alt_r_sms.write_sms(Path::new(&format!("{base}-ALT_R.sms")))?;
        alt_p_sms.write_sms(Path::new(&format!("{base}-ALT_P.sms")))?;
        cob_l_sms.write_sms(Path::new(&format!("{base}-CoB_L.sms")))?;
        cob_r_sms.write_sms(Path::new(&format!("{base}-CoB_R.sms")))?;
        cob_p_sms.write_sms(Path::new(&format!("{base}-CoB_P.sms")))?;
        write_atomic_text(Path::new(&format!("{base}-ALT_L.slp")), &slp_alt_l)?;
        write_atomic_text(Path::new(&format!("{base}-ALT_R.slp")), &slp_alt_r)?;
        write_atomic_text(Path::new(&format!("{base}-ALT_P.slp")), &slp_alt_p)?;
        write_atomic_text(Path::new(&format!("{base}-CoB_L.slp")), &slp_cl)?;
        write_atomic_text(Path::new(&format!("{base}-CoB_R.slp")), &slp_cr)?;
        write_atomic_text(Path::new(&format!("{base}-CoB_P.slp")), &slp_cp_dir)?;
        write_atomic_text(Path::new(&format!("{base}-CoB_PT.slp")), &slp_cp_tr)?;
    }

    Ok(CobExactZtSummary {
        rank,
        d: [dl, dr, dp],
        core_split: [ql, qr, qp],
        cob_split: [cl_ops, cr_ops, cp_best],
        c_exact,
        c_val,
        elapsed_s: t0.elapsed().as_secs_f64(),
    })
}
