//! Exact bundle verification (`recta verify-bundle`) for 3-file (`{L,R,P}`) and
//! 6-file CoB (`ALT_{L,R,P}`, `CoB_{L,R,P}`) linear-factorization bundles over `F_2` and `Q`/`Z`.
//!
//! Features:
//! - Auto-discovers 6-file CoB bundles or plain 3-file bundles in a directory.
//! - Verifies every `.slp` against its companion `.sms` when present, or evaluates the
//!   `.slp` AST directly over exact `F_2` / exact `BigRat` when `.sms` is absent.
//! - Reconstructs `L = ALT_L * CoB_L`, `R = ALT_R * CoB_R`, `P = CoB_P * ALT_P`.
//! - Checks all `(m*k)*(k*n)*(m*n)` exact Brent tensor equations (zero floating point)
//!   across both `RowMajor` and `ColMajor` layouts.
//! - Computes exact rational leading constant `C = 1 + sum_i q_i / (R - d_i)`.

use crate::algebra::{BigRat, RingKind, exact_leading_constant};
use crate::format::{
    COrder, Expr, SlpStats, SmsMatrix, extract_const_expr, parse_slp_statements,
    verify_slp_text_opts,
};
use anyhow::{Context, Result, bail};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

/// Parsed `(m, k, n)` matrix-multiplication dimensions.
pub fn parse_dims_triple(s: &str) -> Result<(usize, usize, usize)> {
    let sep = if s.contains('x') || s.contains('X') {
        |c: char| c == 'x' || c == 'X'
    } else {
        |c: char| c == ','
    };
    let parts: Vec<&str> = s.split(sep).map(str::trim).filter(|p| !p.is_empty()).collect();
    if parts.len() != 3 {
        bail!("invalid --dims {s:?}; expected MxKxN (e.g. 4x4x4)");
    }
    let m = parts[0].parse::<usize>().context("invalid M in --dims")?;
    let k = parts[1].parse::<usize>().context("invalid K in --dims")?;
    let n = parts[2].parse::<usize>().context("invalid N in --dims")?;
    if m == 0 || k == 0 || n == 0 {
        bail!("--dims must be positive, got {m}x{k}x{n}");
    }
    Ok((m, k, n))
}

/// Verified per-factor report.
#[derive(Clone, Debug)]
pub struct LegVerifyReport {
    pub name: String,
    pub slp_path: PathBuf,
    pub sms_path: Option<PathBuf>,
    pub stats: SlpStats,
    pub rows: usize,
    pub cols: usize,
    pub sms_matched_exact: bool,
    pub sms_matched_row_sign: bool,
}

/// Complete verified bundle report.
#[derive(Clone, Debug)]
pub struct BundleVerifyReport {
    pub dir: PathBuf,
    pub ring: RingKind,
    pub is_cob_bundle: bool,
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub rank: usize,
    pub d: [usize; 3],
    pub legs: Vec<LegVerifyReport>,
    pub core_split: [usize; 3],
    pub cob_split: [usize; 3],
    pub core_stats: SlpStats,
    pub cob_stats: SlpStats,
    pub c_num: u64,
    pub c_den: u64,
    pub c_val: f64,
    pub floor_core: usize,
    pub brent_ok: usize,
    pub brent_total: usize,
    pub c_order: COrder,
}

impl BundleVerifyReport {
    pub fn core_ops(&self) -> usize {
        self.core_split.iter().sum()
    }
    pub fn cob_ops(&self) -> usize {
        self.cob_split.iter().sum()
    }
    pub fn one_shot(&self) -> usize {
        self.core_ops() + self.cob_ops()
    }
}

/// Infer `(n_in, n_out)` from `i*` and `o*` variable indices in parsed SLP statements.
fn infer_slp_io_dims(stmts: &[(String, Expr)]) -> (usize, usize) {
    fn scan_expr(e: &Expr, max_in: &mut Option<usize>) {
        match e {
            Expr::Var(name) => {
                if let Some(rest) = name.strip_prefix('i')
                    && let Ok(idx) = rest.parse::<usize>()
                {
                    *max_in = Some(max_in.map_or(idx, |m| m.max(idx)));
                }
            }
            Expr::Const(_) => {}
            Expr::Neg(inner) => scan_expr(inner, max_in),
            Expr::Bin(_, l, r) => {
                scan_expr(l, max_in);
                scan_expr(r, max_in);
            }
        }
    }
    let mut max_in: Option<usize> = None;
    let mut max_out: Option<usize> = None;
    for (lhs, expr) in stmts {
        scan_expr(expr, &mut max_in);
        if let Some(rest) = lhs.strip_prefix('o')
            && let Ok(idx) = rest.parse::<usize>()
        {
            max_out = Some(max_out.map_or(idx, |m| m.max(idx)));
        }
    }
    (max_in.map_or(0, |x| x + 1), max_out.map_or(0, |x| x + 1))
}

fn account_scalar_stats(c: &BigRat, stats: &mut SlpStats) {
    if c.is_one() || c.is_zero() {
        return;
    }
    if c.is_neg_one() {
        stats.unary_neg += 1;
        return;
    }
    if c.neg {
        stats.unary_neg += 1;
    }
    if let Some((_, e)) = c.as_signed_pow2() {
        if e != 0 {
            stats.shifts += 1;
        }
    } else {
        stats.scalings += 1;
    }
}

fn eval_expr_q_vec(
    e: &Expr,
    env: &HashMap<String, Vec<BigRat>>,
    n_in: usize,
    stats: &mut SlpStats,
) -> Result<Vec<BigRat>> {
    match e {
        Expr::Var(name) => env
            .get(name)
            .cloned()
            .with_context(|| format!("undefined variable {name:?} in SLP")),
        Expr::Const(_) => bail!("bare constant vector not supported in linear SLP"),
        Expr::Neg(inner) => {
            if matches!(inner.as_ref(), Expr::Const(_)) {
                bail!("bare constant negation not supported in linear SLP");
            }
            let v = eval_expr_q_vec(inner, env, n_in, stats)?;
            stats.unary_neg += 1;
            Ok(v.into_iter().map(|x| x.neg()).collect())
        }
        Expr::Bin(op, lhs, rhs) => match op {
            '+' | '-' => {
                let l = eval_expr_q_vec(lhs, env, n_in, stats)?;
                let r = eval_expr_q_vec(rhs, env, n_in, stats)?;
                stats.add_sub += 1;
                Ok((0..n_in)
                    .map(|i| if *op == '+' { l[i].add(&r[i]) } else { l[i].sub(&r[i]) })
                    .collect())
            }
            '*' => {
                let (c, ve) = if let Some(c) = extract_const_expr(lhs) {
                    (c, rhs)
                } else if let Some(c) = extract_const_expr(rhs) {
                    (c, lhs)
                } else {
                    bail!("nonlinear '*' in linear SLP");
                };
                let v = eval_expr_q_vec(ve, env, n_in, stats)?;
                account_scalar_stats(&c, stats);
                Ok(v.into_iter().map(|x| x.mul(&c)).collect())
            }
            '/' => {
                let c = extract_const_expr(rhs).context("non-constant divisor in SLP")?;
                if c.is_zero() {
                    bail!("division by zero in SLP");
                }
                let v = eval_expr_q_vec(lhs, env, n_in, stats)?;
                let inv = c.inv();
                account_scalar_stats(&inv, stats);
                Ok(v.into_iter().map(|x| x.mul(&inv)).collect())
            }
            _ => bail!("unknown operator {op}"),
        },
    }
}

fn eval_expr_f2_vec(
    e: &Expr,
    env: &HashMap<String, Vec<u64>>,
    words: usize,
    stats: &mut SlpStats,
) -> Result<Vec<u64>> {
    match e {
        Expr::Var(name) => env
            .get(name)
            .cloned()
            .with_context(|| format!("undefined variable {name:?} in SLP")),
        Expr::Const(c) => {
            if c.is_zero() {
                Ok(vec![0u64; words])
            } else {
                bail!("nonzero bare constant in F2 SLP")
            }
        }
        Expr::Neg(inner) => {
            stats.unary_neg += 1;
            eval_expr_f2_vec(inner, env, words, stats)
        }
        Expr::Bin('+' | '-', lhs, rhs) => {
            let l = eval_expr_f2_vec(lhs, env, words, stats)?;
            let r = eval_expr_f2_vec(rhs, env, words, stats)?;
            stats.add_sub += 1;
            Ok((0..words).map(|i| l[i] ^ r[i]).collect())
        }
        Expr::Bin('*', _, _) | Expr::Bin('/', _, _) => bail!("scaling not supported in F2 SLP"),
        Expr::Bin(op, _, _) => bail!("unknown operator {op}"),
    }
}

/// Evaluate an `.slp` directly into its exact [`SmsMatrix`] and [`SlpStats`] over `F_2` or `Q`.
pub fn eval_slp_to_matrix(
    text: &str,
    ring: RingKind,
    expected_dims: Option<(usize, usize)>,
) -> Result<(SmsMatrix, SlpStats)> {
    let stmts = parse_slp_statements(text)?;
    let (inf_in, inf_out) = infer_slp_io_dims(&stmts);
    let (n_out, n_in) = expected_dims.unwrap_or((inf_out, inf_in));
    if n_in == 0 || n_out == 0 {
        bail!("cannot infer positive (rows, cols) from SLP (got {n_out}x{n_in})");
    }
    if ring == RingKind::F2 {
        let words = n_in.div_ceil(64);
        let mut env: HashMap<String, Vec<u64>> = HashMap::new();
        for i in 0..n_in {
            let mut e = vec![0u64; words];
            e[i / 64] = 1u64 << (i % 64);
            env.insert(format!("i{i}"), e);
        }
        let mut stats = SlpStats::default();
        for (lhs, expr) in &stmts {
            let v = eval_expr_f2_vec(expr, &env, words, &mut stats)?;
            env.insert(lhs.clone(), v);
        }
        let mut mat = SmsMatrix::zeros(n_out, n_in, 'M');
        for r in 0..n_out {
            if let Some(row) = env.get(&format!("o{r}")) {
                for c in 0..n_in {
                    if ((row[c / 64] >> (c % 64)) & 1) != 0 {
                        mat.data[r * n_in + c] = BigRat::one();
                    }
                }
            }
        }
        Ok((mat, stats))
    } else {
        let mut env: HashMap<String, Vec<BigRat>> = HashMap::new();
        for i in 0..n_in {
            let mut e = vec![BigRat::zero(); n_in];
            e[i] = BigRat::one();
            env.insert(format!("i{i}"), e);
        }
        let mut stats = SlpStats::default();
        for (lhs, expr) in &stmts {
            let v = eval_expr_q_vec(expr, &env, n_in, &mut stats)?;
            env.insert(lhs.clone(), v);
        }
        let mut mat = SmsMatrix::zeros(n_out, n_in, 'Q');
        for r in 0..n_out {
            if let Some(row) = env.get(&format!("o{r}")) {
                for (c, val) in row.iter().enumerate() {
                    mat.data[r * n_in + c] = val.clone();
                }
            }
        }
        Ok((mat, stats))
    }
}

/// Exact `F_2` Brent check returning `(ok_count, total_count, matched_order)`.
pub fn count_brent_f2(
    l: &[u64],
    r: &[u64],
    p_rows: &[u64],
    m: usize,
    k: usize,
    n: usize,
) -> (usize, usize, COrder) {
    let rank = l.len();
    let total = (m * k) * (k * n) * (m * n);
    let mut best_ok = 0usize;
    let mut best_order = COrder::RowMajor;
    for order in [COrder::RowMajor, COrder::ColMajor] {
        let mut ok = 0usize;
        for a in 0..(m * k) {
            let ai = a / k;
            let aj = a % k;
            for b in 0..(k * n) {
                let bi = b / n;
                let bj = b % n;
                let target_c = if aj == bi {
                    Some(match order {
                        COrder::RowMajor => ai * n + bj,
                        COrder::ColMajor => bj * m + ai,
                    })
                } else {
                    None
                };
                for c in 0..(m * n) {
                    let mut acc = 0u64;
                    for t in 0..rank {
                        acc ^= ((l[t] >> a) & 1) & ((r[t] >> b) & 1) & ((p_rows[c] >> t) & 1);
                    }
                    let want = if target_c == Some(c) { 1 } else { 0 };
                    if acc == want {
                        ok += 1;
                    }
                }
            }
        }
        if ok > best_ok {
            best_ok = ok;
            best_order = order;
        }
        if ok == total {
            return (ok, total, order);
        }
    }
    (best_ok, total, best_order)
}

/// Exact sparse `Q` (`BigRat`) Brent check returning `(ok_count, total_count, matched_order)`.
/// Zero floating-point arithmetic.
pub fn count_brent_q(
    l: &SmsMatrix,
    r: &SmsMatrix,
    p_mat: &SmsMatrix,
    m: usize,
    k: usize,
    n: usize,
) -> (usize, usize, COrder) {
    let rank = l.rows;
    let mk = m * k;
    let kn = k * n;
    let mn = m * n;
    let total = mk * kn * mn;

    // Sparse column-wise indexing for fast exact BigRat evaluation.
    let mut l_col: Vec<Vec<(usize, &BigRat)>> = vec![Vec::new(); mk];
    let mut r_col: Vec<Vec<(usize, &BigRat)>> = vec![Vec::new(); kn];
    let mut p_row: Vec<Vec<(usize, &BigRat)>> = vec![Vec::new(); mn];
    for t in 0..rank {
        for (a, slot) in l_col.iter_mut().enumerate().take(mk) {
            let v = l.at(t, a);
            if !v.is_zero() {
                slot.push((t, v));
            }
        }
        for (b, slot) in r_col.iter_mut().enumerate().take(kn) {
            let v = r.at(t, b);
            if !v.is_zero() {
                slot.push((t, v));
            }
        }
    }
    for c in 0..mn {
        for t in 0..rank {
            let v = p_mat.at(c, t);
            if !v.is_zero() {
                p_row[c].push((t, v));
            }
        }
    }

    let mut prod_t: Vec<Option<BigRat>> = vec![None; rank];
    let mut best_ok = 0usize;
    let mut best_order = COrder::RowMajor;

    for order in [COrder::RowMajor, COrder::ColMajor] {
        let mut ok = 0usize;
        for a in 0..mk {
            let ai = a / k;
            let aj = a % k;
            for b in 0..kn {
                let bi = b / n;
                let bj = b % n;
                let target_c = if aj == bi {
                    Some(match order {
                        COrder::RowMajor => ai * n + bj,
                        COrder::ColMajor => bj * m + ai,
                    })
                } else {
                    None
                };
                // Merge sorted sparse lists l_col[a] and r_col[b] into prod_t.
                let mut touched: Vec<usize> = Vec::new();
                let (mut i, mut j) = (0usize, 0usize);
                let la_list = &l_col[a];
                let rb_list = &r_col[b];
                while i < la_list.len() && j < rb_list.len() {
                    match la_list[i].0.cmp(&rb_list[j].0) {
                        std::cmp::Ordering::Less => i += 1,
                        std::cmp::Ordering::Greater => j += 1,
                        std::cmp::Ordering::Equal => {
                            let t = la_list[i].0;
                            prod_t[t] = Some(la_list[i].1.mul(rb_list[j].1));
                            touched.push(t);
                            i += 1;
                            j += 1;
                        }
                    }
                }
                for (c, pr) in p_row.iter().enumerate().take(mn) {
                    let mut acc = BigRat::zero();
                    if !touched.is_empty() {
                        for &(t, pc) in pr {
                            if let Some(ref lt_rb) = prod_t[t] {
                                acc = acc.add(&lt_rb.mul(pc));
                            }
                        }
                    }
                    let is_one_want = target_c == Some(c);
                    let matches = if is_one_want { acc.is_one() } else { acc.is_zero() };
                    if matches {
                        ok += 1;
                    }
                }
                for t in touched {
                    prod_t[t] = None;
                }
            }
        }
        if ok > best_ok {
            best_ok = ok;
            best_order = order;
        }
        if ok == total {
            return (ok, total, order);
        }
    }
    (best_ok, total, best_order)
}

fn find_factor_files(dir: &Path, suffix: &str) -> Option<(PathBuf, Option<PathBuf>)> {
    let target_slp = format!("{suffix}.slp");
    let mut slp_matches = Vec::new();
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if let Some(name) = p.file_name().and_then(|s| s.to_str())
            && name.ends_with(&target_slp)
        {
            if suffix.len() == 2 && (name.contains("ALT_") || name.contains("CoB_")) {
                continue;
            }
            slp_matches.push(p);
        }
    }
    slp_matches.sort();
    let slp = slp_matches.into_iter().next()?;
    let sms_cand = slp.with_extension("sms");
    let sms = sms_cand.is_file().then_some(sms_cand);
    Some((slp, sms))
}

fn load_and_verify_factor(
    name: &str,
    slp_path: &Path,
    sms_path: Option<&Path>,
    ring: RingKind,
) -> Result<(SmsMatrix, LegVerifyReport)> {
    let slp_text = fs::read_to_string(slp_path)
        .with_context(|| format!("failed to read {}", slp_path.display()))?;
    if let Some(sp) = sms_path {
        let sms_mat = SmsMatrix::from_file(sp)?;
        let (stats, exact, row_sign) = match verify_slp_text_opts(&slp_text, &sms_mat, ring, false) {
            Ok(st) => (st, true, false),
            Err(orig_err) => {
                if ring != RingKind::F2 {
                    match verify_slp_text_opts(&slp_text, &sms_mat, ring, true) {
                        Ok(st) => (st, false, true),
                        Err(_) => return Err(orig_err),
                    }
                } else {
                    return Err(orig_err);
                }
            }
        };
        let (eval_mat, _) = eval_slp_to_matrix(&slp_text, ring, Some((sms_mat.rows, sms_mat.cols)))?;
        let report = LegVerifyReport {
            name: name.to_string(),
            slp_path: slp_path.to_path_buf(),
            sms_path: Some(sp.to_path_buf()),
            stats,
            rows: eval_mat.rows,
            cols: eval_mat.cols,
            sms_matched_exact: exact,
            sms_matched_row_sign: row_sign,
        };
        Ok((eval_mat, report))
    } else {
        let (eval_mat, stats) = eval_slp_to_matrix(&slp_text, ring, None)?;
        let report = LegVerifyReport {
            name: name.to_string(),
            slp_path: slp_path.to_path_buf(),
            sms_path: None,
            stats,
            rows: eval_mat.rows,
            cols: eval_mat.cols,
            sms_matched_exact: false,
            sms_matched_row_sign: false,
        };
        Ok((eval_mat, report))
    }
}

/// Exact `F_2` matrix product `A * B` (supports arbitrary column count via `SmsMatrix`).
fn mul_exact_f2(a: &SmsMatrix, b: &SmsMatrix) -> Result<SmsMatrix> {
    if a.cols != b.rows {
        bail!("F2 matrix multiply dim mismatch: {}x{} * {}x{}", a.rows, a.cols, b.rows, b.cols);
    }
    let mut out = SmsMatrix::zeros(a.rows, b.cols, 'M');
    for i in 0..a.rows {
        for t in 0..a.cols {
            let av = a.at(i, t).to_mod_p(2).unwrap_or(0);
            if av == 0 {
                continue;
            }
            for j in 0..b.cols {
                let bv = b.at(t, j).to_mod_p(2).unwrap_or(0);
                if bv == 0 {
                    continue;
                }
                let idx = i * b.cols + j;
                let cur = out.data[idx].to_mod_p(2).unwrap_or(0);
                out.data[idx] = if (cur ^ 1) == 1 { BigRat::one() } else { BigRat::zero() };
            }
        }
    }
    Ok(out)
}

/// Count `(distinct_nonzero_up_to_sign, total_nonzero)` rows of `mat` over `ring`.
/// Over `F_2`, two non-zero rows are equivalent iff equal modulo 2.
/// Over `Q`/`Z`/`Z[1/2]`, two non-zero rows are equivalent iff `v1 == ±v2` (exact `BigRat`).
fn count_nonzero_rows_up_to_sign(mat: &SmsMatrix, ring: RingKind) -> (usize, usize) {
    let mut seen: HashSet<String> = HashSet::new();
    let mut total_nz = 0usize;
    for r in 0..mat.rows {
        let row = mat.row_slice(r);
        if ring == RingKind::F2 {
            let bits: Vec<u8> = row
                .iter()
                .map(|x| x.to_mod_p(2).unwrap_or(0) as u8)
                .collect();
            if bits.iter().all(|&b| b == 0) {
                continue;
            }
            total_nz += 1;
            let key: String = bits.iter().map(|&b| if b != 0 { '1' } else { '0' }).collect();
            seen.insert(key);
        } else {
            let first_nz = row.iter().position(|x| !x.is_zero());
            let Some(piv) = first_nz else {
                continue;
            };
            total_nz += 1;
            let negate = row[piv].neg;
            let mut key = String::with_capacity(row.len() * 3);
            for (c, v) in row.iter().enumerate() {
                if c > 0 {
                    key.push(',');
                }
                if v.is_zero() {
                    key.push('0');
                } else {
                    let norm = if negate { v.neg() } else { v.clone() };
                    key.push_str(&norm.to_string());
                }
            }
            seen.insert(key);
        }
    }
    (seen.len(), total_nz)
}

/// Exact CoB-invariant transposition lower bound for 0-shift, 0-scaling add/sub SLPs.
pub fn compute_floor_core(
    l_mat: &SmsMatrix,
    r_mat: &SmsMatrix,
    p_mat: &SmsMatrix,
    d: [usize; 3],
    ring: RingKind,
) -> usize {
    let (u_l, _) = count_nonzero_rows_up_to_sign(l_mat, ring);
    let (u_r, _) = count_nonzero_rows_up_to_sign(r_mat, ring);
    let pt = p_mat.transpose();
    let (u_p, r_p) = count_nonzero_rows_up_to_sign(&pt, ring);
    u_l.saturating_sub(d[0])
        + u_r.saturating_sub(d[1])
        + u_p.saturating_sub(d[2])
        + r_p.saturating_sub(d[2])
}

/// Auto-discover and verify a 6-file CoB bundle or 3-file plain bundle in `dir`.
pub fn verify_bundle(
    dir: &Path,
    ring: RingKind,
    dims_override: Option<(usize, usize, usize)>,
) -> Result<BundleVerifyReport> {
    if !dir.is_dir() {
        bail!("bundle directory does not exist: {}", dir.display());
    }
    let cob_names = ["ALT_L", "ALT_R", "ALT_P", "CoB_L", "CoB_R", "CoB_P"];
    let cob_found: Vec<Option<(PathBuf, Option<PathBuf>)>> =
        cob_names.iter().map(|s| find_factor_files(dir, s)).collect();
    let is_cob = cob_found.iter().all(Option::is_some);

    let (l_mat, r_mat, p_mat, legs, core_split, cob_split, core_stats, cob_stats, d) = if is_cob {
        let mut mats = Vec::with_capacity(6);
        let mut legs = Vec::with_capacity(6);
        for (name, found) in cob_names.iter().zip(cob_found.into_iter()) {
            let (slp, sms) = found.unwrap();
            let (mat, rep) = load_and_verify_factor(name, &slp, sms.as_deref(), ring)?;
            mats.push(mat);
            legs.push(rep);
        }
        let alt_l = &mats[0];
        let alt_r = &mats[1];
        let alt_p = &mats[2];
        let cob_l = &mats[3];
        let cob_r = &mats[4];
        let cob_p = &mats[5];

        let (l_full, r_full, p_full) = if ring == RingKind::F2 {
            (mul_exact_f2(alt_l, cob_l)?, mul_exact_f2(alt_r, cob_r)?, mul_exact_f2(cob_p, alt_p)?)
        } else {
            (alt_l.mul_exact(cob_l)?, alt_r.mul_exact(cob_r)?, cob_p.mul_exact(alt_p)?)
        };

        let mut core_stats = SlpStats::default();
        let mut cob_stats = SlpStats::default();
        for l in &legs[0..3] {
            core_stats.add_all(l.stats);
        }
        for l in &legs[3..6] {
            cob_stats.add_all(l.stats);
        }
        let core_split = [legs[0].stats.total(), legs[1].stats.total(), legs[2].stats.total()];
        let cob_split = [legs[3].stats.total(), legs[4].stats.total(), legs[5].stats.total()];
        let d = [alt_l.cols, alt_r.cols, alt_p.rows];
        (l_full, r_full, p_full, legs, core_split, cob_split, core_stats, cob_stats, d)
    } else {
        let plain_names = ["_L", "_R", "_P"];
        let mut mats = Vec::with_capacity(3);
        let mut legs = Vec::with_capacity(3);
        for name in plain_names {
            let (slp, sms) = find_factor_files(dir, name)
                .with_context(|| format!("missing bundle factor *{name}.slp in {}", dir.display()))?;
            let (mat, rep) = load_and_verify_factor(&name[1..], &slp, sms.as_deref(), ring)?;
            mats.push(mat);
            legs.push(rep);
        }
        let mut core_stats = SlpStats::default();
        for l in &legs {
            core_stats.add_all(l.stats);
        }
        let core_split = [legs[0].stats.total(), legs[1].stats.total(), legs[2].stats.total()];
        let l_full = mats.remove(0);
        let r_full = mats.remove(0);
        let p_full = mats.remove(0);
        (l_full, r_full, p_full, legs, core_split, [0, 0, 0], core_stats, SlpStats::default(), [0, 0, 0])
    };

    let (m, k, n) = match dims_override {
        Some(t) => t,
        None => crate::cob_f2::dims_from_cols(l_mat.cols)?,
    };
    let rank = l_mat.rows;
    if r_mat.rows != rank || p_mat.cols != rank {
        bail!(
            "rank mismatch across legs: L.rows={} R.rows={} P.cols={}",
            l_mat.rows,
            r_mat.rows,
            p_mat.cols
        );
    }
    if l_mat.cols != m * k || r_mat.cols != k * n || p_mat.rows != m * n {
        bail!(
            "dimension mismatch for <{m},{k},{n}>: L={}x{} R={}x{} P={}x{}",
            l_mat.rows, l_mat.cols, r_mat.rows, r_mat.cols, p_mat.rows, p_mat.cols
        );
    }

    let (brent_ok, brent_total, c_order) = if ring == RingKind::F2 {
        let lf = l_mat.to_f2_rows()?;
        let rf = r_mat.to_f2_rows()?;
        let pf = p_mat.to_f2_rows()?;
        count_brent_f2(&lf, &rf, &pf, m, k, n)
    } else {
        count_brent_q(&l_mat, &r_mat, &p_mat, m, k, n)
    };
    if brent_ok != brent_total {
        bail!("Brent verification FAILED over {ring}: {brent_ok}/{brent_total} OK");
    }

    let c_items = if is_cob {
        [
            (core_split[0], rank.saturating_sub(d[0])),
            (core_split[1], rank.saturating_sub(d[1])),
            (core_split[2], rank.saturating_sub(d[2])),
        ]
    } else {
        [(core_split[0] + core_split[1] + core_split[2], rank.saturating_sub(m * n)), (0, 0), (0, 0)]
    };
    let (c_num, c_den, c_val) = exact_leading_constant(&c_items);
    let floor_d = if is_cob { d } else { [m * k, k * n, m * n] };
    let floor_core = compute_floor_core(&l_mat, &r_mat, &p_mat, floor_d, ring);

    Ok(BundleVerifyReport {
        dir: dir.to_path_buf(),
        ring,
        is_cob_bundle: is_cob,
        m,
        k,
        n,
        rank,
        d,
        legs,
        core_split,
        cob_split,
        core_stats,
        cob_stats,
        c_num,
        c_den,
        c_val,
        floor_core,
        brent_ok,
        brent_total,
        c_order,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strassen_2x2_f2_and_q() -> (SmsMatrix, SmsMatrix, SmsMatrix) {
        let l = SmsMatrix::from_i64_rows(&[
            vec![1, 0, 0, 1],
            vec![0, 0, 1, 1],
            vec![1, 0, 0, 0],
            vec![0, 0, 0, 1],
            vec![1, 1, 0, 0],
            vec![-1, 0, 1, 0],
            vec![0, 1, 0, -1],
        ]);
        let r = SmsMatrix::from_i64_rows(&[
            vec![1, 0, 0, 1],
            vec![1, 0, 0, 0],
            vec![0, 1, 0, -1],
            vec![-1, 0, 1, 0],
            vec![0, 0, 0, 1],
            vec![1, 1, 0, 0],
            vec![0, 0, 1, 1],
        ]);
        let p = SmsMatrix::from_i64_rows(&[
            vec![1, 0, 0, 1],
            vec![0, 0, 1, -1],
            vec![0, 1, 0, 1],
            vec![1, 0, 1, 0],
            vec![-1, 1, 0, 0],
            vec![0, 0, 0, 1],
            vec![1, 0, 0, 0],
        ])
        .transpose();
        (l, r, p)
    }

    #[test]
    fn brent_f2_and_q_exact_and_detect_corruption() {
        let (l, r, p) = strassen_2x2_f2_and_q();
        let (ok_q, tot_q, _) = count_brent_q(&l, &r, &p, 2, 2, 2);
        assert_eq!((ok_q, tot_q), (64, 64));

        let lf = l.to_f2_rows().unwrap();
        let rf = r.to_f2_rows().unwrap();
        let pf = p.to_f2_rows().unwrap();
        let (ok_f2, tot_f2, _) = count_brent_f2(&lf, &rf, &pf, 2, 2, 2);
        assert_eq!((ok_f2, tot_f2), (64, 64));

        let mut bad_p = p;
        bad_p.data[0] = BigRat::zero();
        let (bok_q, _, _) = count_brent_q(&l, &r, &bad_p, 2, 2, 2);
        assert!(bok_q < 64, "corrupted Q entry must fail Brent check");

        let mut bad_pf = pf;
        bad_pf[0] ^= 1;
        let (bok_f2, _, _) = count_brent_f2(&lf, &rf, &bad_pf, 2, 2, 2);
        assert!(bok_f2 < 64, "corrupted F2 entry must fail Brent check");
    }

    #[test]
    fn verify_bundle_strassen_3file_and_corruption() {
        let dir = std::env::temp_dir().join(format!(
            "recta-bundle-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let (l, r, p) = strassen_2x2_f2_and_q();
        l.write_sms(&dir.join("s_L.sms")).unwrap();
        r.write_sms(&dir.join("s_R.sms")).unwrap();
        p.write_sms(&dir.join("s_P.sms")).unwrap();
        fs::write(
            dir.join("s_L.slp"),
            "o0:=i0+i3;\no1:=i2+i3;\no2:=i0;\no3:=i3;\no4:=i0+i1;\no5:=i2-i0;\no6:=i1-i3;\n",
        )
        .unwrap();
        fs::write(
            dir.join("s_R.slp"),
            "o0:=i0+i3;\no1:=i0;\no2:=i1-i3;\no3:=i2-i0;\no4:=i3;\no5:=i0+i1;\no6:=i2+i3;\n",
        )
        .unwrap();
        fs::write(
            dir.join("s_P.slp"),
            "t0:=i0+i3;\nt1:=t0-i4;\no0:=t1+i6;\no1:=i2+i4;\no2:=i1+i3;\nt2:=i0-i1;\nt3:=t2+i2;\no3:=t3+i5;\n",
        )
        .unwrap();

        let rep_q = verify_bundle(&dir, RingKind::Q, Some((2, 2, 2))).unwrap();
        assert_eq!((rep_q.brent_ok, rep_q.brent_total), (64, 64));
        assert_eq!(rep_q.core_ops(), 18);

        let rep_f2 = verify_bundle(&dir, RingKind::F2, Some((2, 2, 2))).unwrap();
        assert_eq!((rep_f2.brent_ok, rep_f2.brent_total), (64, 64));

        // Corrupt P.sms -> must fail verification.
        let mut bad_p = p;
        bad_p.data[0] = BigRat::zero();
        bad_p.write_sms(&dir.join("s_P.sms")).unwrap();
        assert!(verify_bundle(&dir, RingKind::Q, Some((2, 2, 2))).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn floor_core_distinct_and_duplicate_signed_rows() {
        // Distinct non-zero rows -> reduces identically to (r - d0) + (r - d1) + 2*(r - d2).
        let l = SmsMatrix::from_i64_rows(&[
            vec![1, 0],
            vec![0, 1],
            vec![1, 1],
            vec![1, 2],
        ]);
        let r = l.clone();
        let p = l.transpose();
        assert_eq!(compute_floor_core(&l, &r, &p, [2, 2, 2], RingKind::Q), 8);
        assert_eq!(compute_floor_core(&l, &r, &p, [2, 2, 2], RingKind::F2), 5); // [1,2]==[1,0] mod 2 -> (3-2)+(3-2)+(3-2)+(4-2)=5

        // Over Q: row 2 = -row 0, row 3 = row 1 -> u_L = 2; P has 1 zero col & 1 negated dup -> u_P = 2, r_P = 3.
        let l_dup = SmsMatrix::from_i64_rows(&[
            vec![1, 2],
            vec![0, 1],
            vec![-1, -2],
            vec![0, 1],
        ]);
        let r_dup = SmsMatrix::from_i64_rows(&[
            vec![1, 0],
            vec![0, 1],
            vec![1, 1],
            vec![-1, -1],
        ]);
        let p_dup = SmsMatrix::from_i64_rows(&[
            vec![1, 0],
            vec![0, 1],
            vec![-1, 0],
            vec![0, 0],
        ])
        .transpose();
        // floor_L = 2-2=0, floor_R = 3-2=1, floor_P = (2-2) + (3-2) = 1 -> total 2 < 8
        assert_eq!(compute_floor_core(&l_dup, &r_dup, &p_dup, [2, 2, 2], RingKind::Q), 2);
        // Over F2: same matrices -> u_L=2, u_R=3, u_P=2, r_P=3 -> total 2 < 8
        assert_eq!(compute_floor_core(&l_dup, &r_dup, &p_dup, [2, 2, 2], RingKind::F2), 2);
    }
}
