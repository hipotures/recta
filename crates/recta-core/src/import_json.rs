//! Pure-Rust importer for `dronperminov/FastMatrixMultiplication` JSON schemes
//! (dense `u/v/w` and sparse `_reduced.json` with `u_fresh/v_fresh/w_fresh` DAGs),
//! plus rectangular `<m,k,n>` `F_2` `.scheme.txt` exporter and directory orbit scanner.
//!
//! Verifies exact Brent tensor equations over `Q` (`verify_brent_q`) or `F_2`
//! (`verify_brent_f2`) on every imported or scanned scheme.

use crate::algebra::RingKind;
use crate::export_npy::{RawFactorTriple, VerifiedExport, f2_vec_invariants, write_verified_export};
use crate::format::{COrder, SmsMatrix, verify_brent_f2, verify_brent_q, write_atomic_text};
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

fn parse_i64_value(v: &Value, ctx: &str) -> Result<i64> {
    if let Some(i) = v.as_i64() {
        return Ok(i);
    }
    if let Some(u) = v.as_u64() {
        return i64::try_from(u).with_context(|| format!("{ctx}: u64 {u} overflows i64"));
    }
    if let Some(s) = v.as_str() {
        return s
            .trim()
            .parse::<i64>()
            .with_context(|| format!("{ctx}: invalid integer string {s:?}"));
    }
    bail!("{ctx}: expected integer, got {v}");
}

/// Evaluate one factor (`u`/`v`/`w`) into a dense `rank x dim` integer matrix.
/// Supports:
/// - Dense format: `[[c0, c1, ...], ...]`
/// - Sparse format: `[[{"index": idx, "value": val}, ...], ...]` with optional `*_fresh` DAG
fn eval_factor_matrix(
    root: &Value,
    key: &str,
    fresh_key: &str,
    dim: usize,
    rank: usize,
) -> Result<Vec<Vec<i64>>> {
    let arr = root
        .get(key)
        .and_then(|v| v.as_array())
        .with_context(|| format!("missing array field {key:?}"))?;
    if arr.len() != rank {
        bail!("field {key:?} length {} != rank {rank}", arr.len());
    }

    let first_is_sparse = arr
        .iter()
        .find_map(|row| row.as_array().and_then(|r| r.first()))
        .is_some_and(|elem| elem.is_object());

    if !first_is_sparse {
        let mut out = Vec::with_capacity(rank);
        for (r, row_v) in arr.iter().enumerate() {
            let row_a = row_v
                .as_array()
                .with_context(|| format!("{key}[{r}] is not an array"))?;
            if row_a.len() != dim {
                bail!("{key}[{r}] len {} != expected dim {dim}", row_a.len());
            }
            let mut row = Vec::with_capacity(dim);
            for (c, ev) in row_a.iter().enumerate() {
                row.push(parse_i64_value(ev, &format!("{key}[{r}][{c}]"))?);
            }
            out.push(row);
        }
        return Ok(out);
    }

    // Build basis vectors for indices `0..dim` plus any `*_fresh` intermediate nodes.
    let fresh_len = root
        .get(fresh_key)
        .and_then(|v| v.as_array())
        .map_or(0, Vec::len);
    let mut nodes: Vec<Vec<i64>> = Vec::with_capacity(dim + fresh_len);
    for i in 0..dim {
        let mut e = vec![0i64; dim];
        e[i] = 1;
        nodes.push(e);
    }
    if let Some(fresh_arr) = root.get(fresh_key).and_then(|v| v.as_array()) {
        for (fi, row_v) in fresh_arr.iter().enumerate() {
            let terms = row_v
                .as_array()
                .with_context(|| format!("{fresh_key}[{fi}] is not an array"))?;
            let mut acc = vec![0i64; dim];
            for (ti, term) in terms.iter().enumerate() {
                let idx = term
                    .get("index")
                    .and_then(|v| v.as_u64())
                    .with_context(|| format!("{fresh_key}[{fi}][{ti}] missing index"))?
                    as usize;
                let val = parse_i64_value(
                    term.get("value")
                        .with_context(|| format!("{fresh_key}[{fi}][{ti}] missing value"))?,
                    &format!("{fresh_key}[{fi}][{ti}].value"),
                )?;
                let src = nodes.get(idx).with_context(|| {
                    format!(
                        "{fresh_key}[{fi}][{ti}] references index {idx} >= {}",
                        nodes.len()
                    )
                })?;
                for c in 0..dim {
                    acc[c] = acc[c]
                        .checked_add(val.checked_mul(src[c]).context("i64 mul overflow")?)
                        .context("i64 add overflow")?;
                }
            }
            nodes.push(acc);
        }
    }

    let mut out = Vec::with_capacity(rank);
    for (r, row_v) in arr.iter().enumerate() {
        let terms = row_v
            .as_array()
            .with_context(|| format!("{key}[{r}] is not an array"))?;
        let mut acc = vec![0i64; dim];
        for (ti, term) in terms.iter().enumerate() {
            let idx = term
                .get("index")
                .and_then(|v| v.as_u64())
                .with_context(|| format!("{key}[{r}][{ti}] missing index"))?
                as usize;
            let val = parse_i64_value(
                term.get("value")
                    .with_context(|| format!("{key}[{r}][{ti}] missing value"))?,
                &format!("{key}[{r}][{ti}].value"),
            )?;
            let src = nodes.get(idx).with_context(|| {
                format!("{key}[{r}][{ti}] references index {idx} >= {}", nodes.len())
            })?;
            for c in 0..dim {
                acc[c] = acc[c]
                    .checked_add(val.checked_mul(src[c]).context("i64 mul overflow")?)
                    .context("i64 add overflow")?;
            }
        }
        out.push(acc);
    }
    Ok(out)
}

fn transpose_i64(mat: &[Vec<i64>]) -> Vec<Vec<i64>> {
    if mat.is_empty() {
        return Vec::new();
    }
    let rows = mat.len();
    let cols = mat[0].len();
    let mut out = vec![vec![0i64; rows]; cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c][r] = mat[r][c];
        }
    }
    out
}

/// Permute rows of a `(rows*cols) x rank` matrix interpreting row index `r*cols+c` as `c*rows+r`.
fn transpose_entry_index(d_rows: usize, d_cols: usize, mat: &[Vec<i64>]) -> Vec<Vec<i64>> {
    let mut out = vec![Vec::new(); mat.len()];
    for r in 0..d_rows {
        for c in 0..d_cols {
            out[c * d_rows + r] = mat[r * d_cols + c].clone();
        }
    }
    out
}

fn rows_to_f2_sms(rows: &[Vec<i64>]) -> SmsMatrix {
    let mapped: Vec<Vec<i64>> = rows
        .iter()
        .map(|row| row.iter().map(|&v| v.rem_euclid(2)).collect())
        .collect();
    SmsMatrix::from_i64_rows(&mapped)
}

/// Parse a `dronperminov` JSON scheme into `(m, k, n, RawFactorTriple)`.
///
/// The returned `u/v/w` in `RawFactorTriple` have shapes `(m*k) x rank`, `(k*n) x rank`,
/// and `(m*n) x rank` (matching `export_npy::RawFactorTriple`).
pub fn parse_dronperminov_json(text: &str, label: &str) -> Result<(usize, usize, usize, RawFactorTriple)> {
    let root: Value = serde_json::from_str(text)
        .with_context(|| format!("invalid JSON in scheme {label:?}"))?;
    let dims = root
        .get("n")
        .and_then(|v| v.as_array())
        .context("missing 'n' dimension array")?;
    if dims.len() != 3 {
        bail!("expected 'n' to have 3 elements, got {}", dims.len());
    }
    let m = dims[0].as_u64().context("invalid n[0]")? as usize;
    let k = dims[1].as_u64().context("invalid n[1]")? as usize;
    let n = dims[2].as_u64().context("invalid n[2]")? as usize;
    let rank = root.get("m").and_then(|v| v.as_u64()).context("missing 'm' rank")? as usize;

    let u_rm = eval_factor_matrix(&root, "u", "u_fresh", m * k, rank)?;
    let v_rm = eval_factor_matrix(&root, "v", "v_fresh", k * n, rank)?;
    let w_len = root
        .get("w")
        .and_then(|v| v.as_array())
        .context("missing array field \"w\"")?
        .len();
    let w_mn_by_rank = if w_len == m * n {
        // Sparse `_reduced.json` stores `w` directly as `(m*n) x rank` over `rank` product inputs.
        eval_factor_matrix(&root, "w", "w_fresh", rank, m * n)?
    } else {
        // Dense JSON stores `w` as `rank x (m*n)`.
        let w_rm = eval_factor_matrix(&root, "w", "w_fresh", m * n, rank)?;
        transpose_i64(&w_rm)
    };

    Ok((
        m,
        k,
        n,
        RawFactorTriple {
            label: label.to_owned(),
            u: transpose_i64(&u_rm),
            v: transpose_i64(&v_rm),
            w: w_mn_by_rank,
        },
    ))
}

/// Orient and verify a parsed `RawFactorTriple` over `Q` or `F_2`.
/// Handles standard AND cyclic `W` (`C^T`) orderings for both square and rectangular `(m,k,n)`.
pub fn verify_raw_triple(
    raw: &RawFactorTriple,
    m: usize,
    k: usize,
    n: usize,
    ring: RingKind,
) -> Result<VerifiedExport> {
    let mk = m * k;
    let kn = k * n;
    let mn = m * n;
    let rank = raw.u.first().map_or(0, Vec::len);
    if raw.u.len() != mk || raw.v.len() != kn || raw.w.len() != mn {
        bail!(
            "triple {:?} shape mismatch for <{m},{k},{n}>: ({},{},{})",
            raw.label,
            raw.u.len(),
            raw.v.len(),
            raw.w.len()
        );
    }

    // Standard order: u[r, i*k+j], v[r, j*n+l], w[r, i*n+l] (RowMajor) or w[r, l*m+i] (ColMajor).
    // Cyclic order (`dronperminov` ZT/reduced): w[r, l*m+i] is already ColMajor!
    let mut w_cands = vec![raw.w.clone(), transpose_entry_index(m, n, &raw.w)];
    if m == n {
        w_cands.dedup();
    } else {
        w_cands.push(transpose_entry_index(n, m, &raw.w));
    }
    let l_cands = vec![raw.u.clone(), transpose_entry_index(m, k, &raw.u)];
    let r_cands = vec![raw.v.clone(), transpose_entry_index(k, n, &raw.v)];

    for lc in &l_cands {
        let l_t = transpose_i64(lc);
        for rc in &r_cands {
            let r_t = transpose_i64(rc);
            for wc in &w_cands {
                if ring == RingKind::F2 {
                    let l_mat = rows_to_f2_sms(&l_t);
                    let r_mat = rows_to_f2_sms(&r_t);
                    let p_mat = rows_to_f2_sms(wc);
                    let lf = l_mat.to_f2_rows()?;
                    let rf = r_mat.to_f2_rows()?;
                    let pf = p_mat.to_f2_rows()?;
                    if let Ok(order) = verify_brent_f2(&lf, &rf, &pf, m, k, n) {
                        let p_t = p_mat.transpose().to_f2_rows()?;
                        let (pl, dl) = f2_vec_invariants(&lf);
                        let (pr, dr) = f2_vec_invariants(&rf);
                        let (pp, dp) = f2_vec_invariants(&p_t);
                        let nnz = lf.iter().map(|x| x.count_ones() as usize).sum::<usize>()
                            + rf.iter().map(|x| x.count_ones() as usize).sum::<usize>()
                            + p_t.iter().map(|x| x.count_ones() as usize).sum::<usize>();
                        return Ok(VerifiedExport {
                            label: raw.label.clone(),
                            m,
                            k,
                            n,
                            rank,
                            ring,
                            c_order: order,
                            l: l_mat,
                            r: r_mat,
                            p: p_mat,
                            nnz,
                            pairs: [pl, pr, pp],
                            deps3: [dl, dr, dp],
                        });
                    }
                } else {
                    let l_mat = SmsMatrix::from_i64_rows(&l_t);
                    let r_mat = SmsMatrix::from_i64_rows(&r_t);
                    let p_mat = SmsMatrix::from_i64_rows(wc);
                    if let Ok(order) = verify_brent_q(&l_mat, &r_mat, &p_mat, m, k, n) {
                        let lf = l_t.iter().map(|row| row.iter().enumerate().fold(0u64, |a, (c, &v)| if v.rem_euclid(2) != 0 { a | (1u64 << c) } else { a })).collect::<Vec<_>>();
                        let rf = r_t.iter().map(|row| row.iter().enumerate().fold(0u64, |a, (c, &v)| if v.rem_euclid(2) != 0 { a | (1u64 << c) } else { a })).collect::<Vec<_>>();
                        let p_t_rows = transpose_i64(wc);
                        let pf = p_t_rows.iter().map(|row| row.iter().enumerate().fold(0u64, |a, (c, &v)| if v.rem_euclid(2) != 0 { a | (1u64 << c) } else { a })).collect::<Vec<_>>();
                        let (pl, dl) = f2_vec_invariants(&lf);
                        let (pr, dr) = f2_vec_invariants(&rf);
                        let (pp, dp) = f2_vec_invariants(&pf);
                        let nnz = l_mat.nnz() + r_mat.nnz() + p_mat.nnz();
                        return Ok(VerifiedExport {
                            label: raw.label.clone(),
                            m,
                            k,
                            n,
                            rank,
                            ring,
                            c_order: order,
                            l: l_mat,
                            r: r_mat,
                            p: p_mat,
                            nnz,
                            pairs: [pl, pr, pp],
                            deps3: [dl, dr, dp],
                        });
                    }
                }
            }
        }
    }
    bail!(
        "Brent verification failed for {:?} (<{m},{k},{n}:{rank}>, {ring:?}) under all tested orientations",
        raw.label
    )
}

/// Format an `F_2` `VerifiedExport` into `fmm`-compatible `.scheme.txt` (`COrder::RowMajor`).
pub fn format_f2_scheme_txt(exp: &VerifiedExport) -> Result<String> {
    if exp.ring != RingKind::F2 {
        bail!("format_f2_scheme_txt requires RingKind::F2");
    }
    let lf = exp.l.to_f2_rows()?;
    let rf = exp.r.to_f2_rows()?;
    let pt = exp.p.transpose().to_f2_rows()?;
    let mut out = String::new();
    let _ = writeln!(out, "# name={}", exp.label);
    let _ = writeln!(out, "# rank={}", exp.rank);
    let _ = writeln!(out, "# field=F2");
    let _ = writeln!(out, "# source=recta import-json");
    let _ = writeln!(out, "shape={}x{}x{}", exp.m, exp.k, exp.n);
    for t in 0..exp.rank {
        let mut w = pt[t];
        if exp.c_order == COrder::ColMajor {
            // Convert ColMajor (j*m + i) -> RowMajor (i*n + j).
            let mut rm = 0u64;
            for j in 0..exp.n {
                for i in 0..exp.m {
                    if (w >> (j * exp.m + i)) & 1 != 0 {
                        rm |= 1u64 << (i * exp.n + j);
                    }
                }
            }
            w = rm;
        }
        let _ = writeln!(out, "{t}: {:x} {:x} {:x}", lf[t], rf[t], w);
    }
    Ok(out)
}

/// Import one `.json` file or every `.json` file inside a directory.
pub fn import_json_path(
    input: &Path,
    ring: RingKind,
    out_dir: &Path,
    emit_scheme_txt: bool,
) -> Result<Vec<VerifiedExport>> {
    let mut files: Vec<PathBuf> = Vec::new();
    if input.is_file() {
        files.push(input.to_path_buf());
    } else if input.is_dir() {
        for entry in fs::read_dir(input).with_context(|| format!("read_dir {}", input.display()))? {
            let p = entry?.path();
            if p.extension().and_then(|e| e.to_str()) == Some("json") {
                files.push(p);
            }
        }
        files.sort();
    } else {
        bail!("input path not found: {}", input.display());
    }

    fs::create_dir_all(out_dir)?;
    let mut results = Vec::new();
    for path in files {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("scheme")
            .to_owned();
        let text = fs::read_to_string(&path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        let (m, k, n, raw) = parse_dronperminov_json(&text, &stem)?;
        let exp = verify_raw_triple(&raw, m, k, n, ring)?;
        write_verified_export(&exp, out_dir, &stem)?;
        if emit_scheme_txt && ring == RingKind::F2 {
            let txt = format_f2_scheme_txt(&exp)?;
            write_atomic_text(&out_dir.join(format!("{stem}.scheme.txt")), &txt)?;
        }
        results.push(exp);
    }
    Ok(results)
}

/// Summary of one unique verified scheme discovered by `scan_f2_scheme_txt_dir`.
#[derive(Clone, Debug)]
pub struct ScannedF2Scheme {
    pub path: PathBuf,
    pub label: String,
    pub rank: usize,
    pub nnz: usize,
    pub pairs: [usize; 3],
    pub deps3: [usize; 3],
    pub c_order: COrder,
    pub orbit_key: ([usize; 3], [usize; 3]),
}

#[derive(Clone, Debug)]
pub struct ScanF2DirSummary {
    pub files_seen: usize,
    pub verified: usize,
    pub invalid: usize,
    pub unique_schemes: usize,
    pub unique_orbits: usize,
    pub min_rank: usize,
    pub exported: Vec<ScannedF2Scheme>,
}

fn collect_scheme_txt_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    if dir.is_file() {
        out.push(dir.to_path_buf());
        return Ok(());
    }
    for entry in fs::read_dir(dir).with_context(|| format!("read_dir {}", dir.display()))? {
        let p = entry?.path();
        if p.is_dir() {
            collect_scheme_txt_files(&p, out)?;
        } else if p.to_string_lossy().ends_with(".scheme.txt") {
            out.push(p);
        }
    }
    Ok(())
}

/// Parse an `F_2` `.scheme.txt` file for arbitrary `<m,k,n>` (with `m*k, k*n, m*n <= 64`).
pub fn parse_f2_scheme_txt(
    text: &str,
    want_m: usize,
    want_k: usize,
    want_n: usize,
    label: &str,
) -> Result<(Vec<u64>, Vec<u64>, Vec<u64>, COrder)> {
    let mut lf = Vec::new();
    let mut rf = Vec::new();
    let mut pf = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(s) = line.strip_prefix("shape=") {
            let parts: Vec<&str> = s.trim().split('x').collect();
            if parts.len() == 3 {
                let sm = parts[0].parse::<usize>().unwrap_or(0);
                let sk = parts[1].parse::<usize>().unwrap_or(0);
                let sn = parts[2].parse::<usize>().unwrap_or(0);
                if (sm, sk, sn) != (want_m, want_k, want_n) {
                    bail!("shape mismatch: got {sm}x{sk}x{sn}, want {want_m}x{want_k}x{want_n}");
                }
            }
            continue;
        }
        if line.starts_with("field=") {
            let f = line.trim_start_matches("field=").trim();
            if !f.eq_ignore_ascii_case("F2") {
                bail!("unsupported field {f:?} (want F2)");
            }
            continue;
        }
        let after = line.split_once(':').map(|(_, r)| r.trim()).unwrap_or(line);
        let toks: Vec<&str> = after.split_whitespace().collect();
        if toks.len() < 3 {
            bail!("invalid term line in {label}: {line:?}");
        }
        lf.push(u64::from_str_radix(toks[0], 16).with_context(|| format!("bad hex u {line:?}"))?);
        rf.push(u64::from_str_radix(toks[1], 16).with_context(|| format!("bad hex v {line:?}"))?);
        pf.push(u64::from_str_radix(toks[2], 16).with_context(|| format!("bad hex w {line:?}"))?);
    }
    if lf.is_empty() {
        bail!("empty scheme {label}");
    }
    let mn = want_m * want_n;
    let rank = lf.len();
    let mut p_rows = vec![0u64; mn];
    for t in 0..rank {
        let mut mask = pf[t];
        while mask != 0 {
            let c = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if c >= mn {
                bail!("w bit {c} out of range {mn} in {label}");
            }
            p_rows[c] |= 1u64 << t;
        }
    }
    let order = verify_brent_f2(&lf, &rf, &p_rows, want_m, want_k, want_n)?;
    // Canonicalize RowMajor in `pf` if file was ColMajor.
    if order == COrder::ColMajor {
        for w in &mut pf {
            let mut rm = 0u64;
            for j in 0..want_n {
                for i in 0..want_m {
                    if (*w >> (j * want_m + i)) & 1 != 0 {
                        rm |= 1u64 << (i * want_n + j);
                    }
                }
            }
            *w = rm;
        }
        let mut p_rows2 = vec![0u64; mn];
        for t in 0..rank {
            let mut mask = pf[t];
            while mask != 0 {
                let c = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                p_rows2[c] |= 1u64 << t;
            }
        }
        verify_brent_f2(&lf, &rf, &p_rows2, want_m, want_k, want_n)?;
        return Ok((lf, rf, pf, COrder::RowMajor));
    }
    Ok((lf, rf, pf, order))
}

fn canonical_orbit_key(pairs: [usize; 3], deps3: [usize; 3]) -> ([usize; 3], [usize; 3]) {
    let mut p = pairs;
    let mut d = deps3;
    p.sort_unstable();
    d.sort_unstable();
    (p, d)
}

/// Scan `.scheme.txt` files recursively under `dirs`, verify exact Brent `F_2` equations,
/// deduplicate exact schemes & group by `GL(d, F_2)`-invariant `(sorted_pairs, sorted_deps3)`,
/// and export one representative per top orbit (up to `top_k`) as `<out_dir>/orbXXX_{L,R,P}.sms`.
pub fn scan_f2_scheme_txt_dirs(
    dirs: &[PathBuf],
    m: usize,
    k: usize,
    n: usize,
    max_rank: Option<usize>,
    top_k: usize,
    out_dir: Option<&Path>,
) -> Result<ScanF2DirSummary> {
    scan_f2_scheme_txt_dirs_opts(dirs, m, k, n, max_rank, top_k, out_dir, false)
}

/// Same as [`scan_f2_scheme_txt_dirs`], optionally swapping `L <-> P^T` (when `k == n`)
/// so the leg with more duplicate rows sits on `P` (minimizing `floor_core`).
pub fn scan_f2_scheme_txt_dirs_opts(
    dirs: &[PathBuf],
    m: usize,
    k: usize,
    n: usize,
    max_rank: Option<usize>,
    top_k: usize,
    out_dir: Option<&Path>,
    orient_max_p: bool,
) -> Result<ScanF2DirSummary> {
    let mut files = Vec::new();
    for d in dirs {
        collect_scheme_txt_files(d, &mut files)?;
    }
    files.sort();
    files.dedup();

    let mut seen_exact: HashSet<Vec<(u64, u64, u64)>> = HashSet::new();
    let mut best_by_orbit: BTreeMap<(usize, [usize; 3], [usize; 3]), (ScannedF2Scheme, Vec<u64>, Vec<u64>, Vec<u64>)> = BTreeMap::new();
    let mut verified = 0usize;
    let mut invalid = 0usize;
    let mut unique_schemes = 0usize;
    let mut min_rank = usize::MAX;

    for path in &files {
        let label = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("scheme")
            .trim_end_matches(".scheme")
            .to_owned();
        let Ok(text) = fs::read_to_string(path) else {
            invalid += 1;
            continue;
        };
        let Ok((lf, rf, pf, order)) = parse_f2_scheme_txt(&text, m, k, n, &label) else {
            invalid += 1;
            continue;
        };
        let rank = lf.len();
        if max_rank.is_some_and(|mr| rank > mr) {
            continue;
        }
        verified += 1;
        min_rank = min_rank.min(rank);

        let mut canon: Vec<(u64, u64, u64)> = (0..rank).map(|t| (lf[t], rf[t], pf[t])).collect();
        canon.sort_unstable();
        if !seen_exact.insert(canon) {
            continue;
        }
        unique_schemes += 1;

        let (mut lf, mut rf, mut pf) = (lf, rf, pf);
        let (mut pl, mut dl) = f2_vec_invariants(&lf);
        let (pr, dr) = f2_vec_invariants(&rf);
        let (mut pp, mut dp) = f2_vec_invariants(&pf);
        if orient_max_p && k == n && pl > pp {
            // Valid `<m,k,n>` symmetry when `k == n`: `(L, R, P^T) -> (P^T, R_mat^T, L)`.
            let mut rf_t = vec![0u64; rf.len()];
            for (t, &rv) in rf.iter().enumerate() {
                let mut tr = 0u64;
                for j in 0..k {
                    for l in 0..n {
                        if (rv >> (j * n + l)) & 1 != 0 {
                            tr |= 1u64 << (l * k + j);
                        }
                    }
                }
                rf_t[t] = tr;
            }
            let mn = m * n;
            let mut p_rows_new = vec![0u64; mn];
            for (t, &lv) in lf.iter().enumerate() {
                let mut mask = lv;
                while mask != 0 {
                    let c = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    p_rows_new[c] |= 1u64 << t;
                }
            }
            verify_brent_f2(&pf, &rf_t, &p_rows_new, m, k, n)?;
            std::mem::swap(&mut lf, &mut pf);
            rf = rf_t;
            std::mem::swap(&mut pl, &mut pp);
            std::mem::swap(&mut dl, &mut dp);
        }
        let pairs = [pl, pr, pp];
        let deps3 = [dl, dr, dp];
        let nnz = lf.iter().map(|x| x.count_ones() as usize).sum::<usize>()
            + rf.iter().map(|x| x.count_ones() as usize).sum::<usize>()
            + pf.iter().map(|x| x.count_ones() as usize).sum::<usize>();
        let orbit_key = canonical_orbit_key(pairs, deps3);
        let info = ScannedF2Scheme {
            path: path.clone(),
            label,
            rank,
            nnz,
            pairs,
            deps3,
            c_order: order,
            orbit_key,
        };
        let key = (rank, orbit_key.0, orbit_key.1);
        match best_by_orbit.get(&key) {
            Some((prev, _, _, _)) if prev.nnz <= info.nnz => {}
            _ => {
                best_by_orbit.insert(key, (info, lf, rf, pf));
            }
        }
    }

    let mut ranked: Vec<(ScannedF2Scheme, Vec<u64>, Vec<u64>, Vec<u64>)> =
        best_by_orbit.into_values().collect();
    ranked.sort_by_key(|(s, _, _, _)| {
        let sum_pairs: usize = s.pairs.iter().sum();
        let sum_deps3: usize = s.deps3.iter().sum();
        let min_deps3: usize = *s.deps3.iter().min().unwrap_or(&0);
        (
            s.rank,
            std::cmp::Reverse(sum_pairs),
            std::cmp::Reverse(sum_deps3),
            std::cmp::Reverse(min_deps3),
            s.nnz,
        )
    });
    let unique_orbits = ranked.len();
    let keep = top_k.min(ranked.len());
    let mut exported = Vec::with_capacity(keep);
    if let Some(dir) = out_dir {
        fs::create_dir_all(dir)?;
    }
    let mk = m * k;
    let kn = k * n;
    let mn = m * n;
    for (idx, (info, lf, rf, pf)) in ranked.into_iter().take(keep).enumerate() {
        if let Some(dir) = out_dir {
            let l_sms = SmsMatrix::from_f2_rows(mk, &lf);
            let r_sms = SmsMatrix::from_f2_rows(kn, &rf);
            let mut p_rows = vec![0u64; mn];
            for (t, &w) in pf.iter().enumerate() {
                let mut mask = w;
                while mask != 0 {
                    let c = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    p_rows[c] |= 1u64 << t;
                }
            }
            let p_sms = SmsMatrix::from_f2_rows(info.rank, &p_rows);
            let stem = format!(
                "orb{:03}_r{}_p{}_d{}_{}",
                idx,
                info.rank,
                info.pairs.iter().sum::<usize>(),
                info.deps3.iter().sum::<usize>(),
                info.label.chars().take(24).collect::<String>()
            );
            l_sms.write_sms(&dir.join(format!("{stem}_L.sms")))?;
            r_sms.write_sms(&dir.join(format!("{stem}_R.sms")))?;
            p_sms.write_sms(&dir.join(format!("{stem}_P.sms")))?;
        }
        exported.push(info);
    }

    Ok(ScanF2DirSummary {
        files_seen: files.len(),
        verified,
        invalid,
        unique_schemes,
        unique_orbits,
        min_rank: if min_rank == usize::MAX { 0 } else { min_rank },
        exported,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_dense_and_sparse_json_strassen_2x2x2() {
        let dense = r#"{
            "n": [2, 2, 2],
            "m": 7,
            "z2": false,
            "u": [
                [1,0,0,1], [0,0,1,1], [1,0,0,0], [0,0,0,1],
                [1,1,0,0], [-1,0,1,0], [0,1,0,-1]
            ],
            "v": [
                [1,0,0,1], [1,0,0,0], [0,1,0,-1], [-1,0,1,0],
                [0,0,0,1], [1,1,0,0], [0,0,1,1]
            ],
            "w": [
                [1,0,0,1], [0,0,1,-1], [0,1,0,1], [1,0,1,0],
                [-1,1,0,0], [0,0,0,1], [1,0,0,0]
            ]
        }"#;
        let (m, k, n, raw) = parse_dronperminov_json(dense, "strassen").unwrap();
        assert_eq!((m, k, n), (2, 2, 2));
        let exp_q = verify_raw_triple(&raw, m, k, n, RingKind::Q).unwrap();
        assert_eq!(exp_q.rank, 7);
        let exp_f2 = verify_raw_triple(&raw, m, k, n, RingKind::F2).unwrap();
        let txt = format_f2_scheme_txt(&exp_f2).unwrap();
        let (lf, rf, pf, _) = parse_f2_scheme_txt(&txt, 2, 2, 2, "rt").unwrap();
        assert_eq!(lf.len(), 7);
        assert_eq!(rf.len(), 7);
        assert_eq!(pf.len(), 7);

        let sparse = r#"{
            "n": [2, 2, 2],
            "m": 7,
            "z2": false,
            "u_fresh": [[{"index": 0, "value": 1}, {"index": 3, "value": 1}]],
            "u": [
                [{"index": 4, "value": 1}],
                [{"index": 2, "value": 1}, {"index": 3, "value": 1}],
                [{"index": 0, "value": 1}],
                [{"index": 3, "value": 1}],
                [{"index": 0, "value": 1}, {"index": 1, "value": 1}],
                [{"index": 0, "value": -1}, {"index": 2, "value": 1}],
                [{"index": 1, "value": 1}, {"index": 3, "value": -1}]
            ],
            "v": [
                [{"index": 0, "value": 1}, {"index": 3, "value": 1}],
                [{"index": 0, "value": 1}],
                [{"index": 1, "value": 1}, {"index": 3, "value": -1}],
                [{"index": 0, "value": -1}, {"index": 2, "value": 1}],
                [{"index": 3, "value": 1}],
                [{"index": 0, "value": 1}, {"index": 1, "value": 1}],
                [{"index": 2, "value": 1}, {"index": 3, "value": 1}]
            ],
            "w": [
                [{"index": 0, "value": 1}, {"index": 3, "value": 1}, {"index": 4, "value": -1}, {"index": 6, "value": 1}],
                [{"index": 2, "value": 1}, {"index": 4, "value": 1}],
                [{"index": 1, "value": 1}, {"index": 3, "value": 1}],
                [{"index": 0, "value": 1}, {"index": 1, "value": -1}, {"index": 2, "value": 1}, {"index": 5, "value": 1}]
            ]
        }"#;
        let (ms, ks, ns, raws) = parse_dronperminov_json(sparse, "strassen_sp").unwrap();
        let exps = verify_raw_triple(&raws, ms, ks, ns, RingKind::Q).unwrap();
        assert_eq!(exps.rank, 7);
    }

    #[test]
    fn verify_f2_scheme_txt_dir_dedup_and_rank() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("recta_scan_f2_test_{}_{nanos}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let txt = "# name=strassen\nshape=2x2x2\nfield=F2\n0: 9 9 9\n1: c 1 c\n2: 1 a a\n3: 8 5 5\n4: 3 8 3\n5: 5 3 8\n6: a c 1\n";
        fs::write(dir.join("a.scheme.txt"), txt).unwrap();
        fs::write(dir.join("b.scheme.txt"), txt).unwrap();
        let out_dir = dir.join("out");
        let sum = scan_f2_scheme_txt_dirs(&[dir.clone()], 2, 2, 2, None, 5, Some(&out_dir)).unwrap();
        assert_eq!(sum.files_seen, 2);
        assert_eq!(sum.verified, 2);
        assert_eq!(sum.unique_schemes, 1);
        assert_eq!(sum.unique_orbits, 1);
        assert_eq!(sum.min_rank, 7);
        assert_eq!(sum.exported.len(), 1);
        let _ = fs::remove_dir_all(&dir);
    }
}
