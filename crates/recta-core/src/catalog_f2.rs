//! Pure-Rust NumPy `.npy` reader and `GL(16, F_2)`-invariant catalog scanner
//! for `4x4x4` `F_2` matrix-multiplication tensor factorizations.
//!
//! Computes exact `GL(16, F_2)`-invariant features (`unique_rows`, `pairs`,
//! `deps3`, `sum_deps3`, `min_deps3`, and quick RREF-normalized `bp` scores)
//! across thousands of factorizations in parallel, auto-detects layout
//! (`RowMajor` / `ColMajor` / `W^T`) via exact `4096/4096` Brent `F_2`
//! verification, and exports a diverse top-K subset for `cob` / `sat-lns` /
//! `flip-hunt`.

use crate::flip_f2::{F2Scheme4x4, reduce_terms_pub};
use crate::format::write_atomic_text;
use crate::rng::Rng;
use crate::synth_f2::{BpConfig, BpScratch, bp_once_f2_with_scratch};
use anyhow::{Context, Result, bail};
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Pure-Rust NumPy `.npy` (v1/v2/v3) parser -> mod-2 parity bytes
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct NpyHeader {
    pub descr: String,
    pub fortran_order: bool,
    pub shape: Vec<usize>,
    pub data_offset: usize,
}

#[derive(Clone, Debug)]
pub struct NpyMod2 {
    pub shape: Vec<usize>,
    /// Row-major (C-order) entries reduced modulo 2 (`0` or `1`).
    pub data: Vec<u8>,
}

/// Parse a NumPy `.npy` v1/v2/v3 header from the start of a byte slice.
pub fn parse_npy_header(bytes: &[u8]) -> Result<NpyHeader> {
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        bail!("invalid .npy magic header");
    }
    let major = bytes[6];
    let (header_len, prefix_len) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        2 | 3 => {
            if bytes.len() < 12 {
                bail!("truncated .npy v{major} header length");
            }
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12usize,
            )
        }
        other => bail!("unsupported .npy format version {other}"),
    };
    let end = prefix_len
        .checked_add(header_len)
        .context(".npy header length overflow")?;
    if bytes.len() < end {
        bail!("truncated .npy header ({} < {end})", bytes.len());
    }
    let hdr_str = std::str::from_utf8(&bytes[prefix_len..end])
        .context(".npy header is not valid UTF-8")?;
    let descr = extract_py_str_field(hdr_str, "descr")
        .context("missing 'descr' in .npy header")?;
    let fortran_order = extract_py_bool_field(hdr_str, "fortran_order")
        .context("missing 'fortran_order' in .npy header")?;
    let shape = extract_py_shape_field(hdr_str)
        .context("missing 'shape' in .npy header")?;
    Ok(NpyHeader {
        descr,
        fortran_order,
        shape,
        data_offset: end,
    })
}

fn find_key_value<'a>(hdr: &'a str, key: &str) -> Option<&'a str> {
    let q1 = format!("'{key}'");
    let q2 = format!("\"{key}\"");
    let pos = hdr.find(&q1).or_else(|| hdr.find(&q2))?;
    let after = &hdr[pos + key.len() + 2..];
    let colon = after.find(':')?;
    Some(after[colon + 1..].trim_start())
}

fn extract_py_str_field(hdr: &str, key: &str) -> Result<String> {
    let val = find_key_value(hdr, key).with_context(|| format!("key '{key}' not found"))?;
    let quote = val.chars().next().context("empty string value")?;
    if quote != '\'' && quote != '"' {
        bail!("expected quoted string for '{key}'");
    }
    let rest = &val[1..];
    let end = rest.find(quote).with_context(|| format!("unterminated string for '{key}'"))?;
    Ok(rest[..end].to_string())
}

fn extract_py_bool_field(hdr: &str, key: &str) -> Result<bool> {
    let val = find_key_value(hdr, key).with_context(|| format!("key '{key}' not found"))?;
    if val.starts_with("True") {
        Ok(true)
    } else if val.starts_with("False") {
        Ok(false)
    } else {
        bail!("expected True/False for '{key}'")
    }
}

fn extract_py_shape_field(hdr: &str) -> Result<Vec<usize>> {
    let val = find_key_value(hdr, "shape").context("key 'shape' not found")?;
    if !val.starts_with('(') {
        bail!("expected '(' for shape tuple");
    }
    let end = val.find(')').context("unterminated shape tuple")?;
    let inner = val[1..end].trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    let mut dims = Vec::new();
    for tok in inner.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let d: usize = t.parse().with_context(|| format!("invalid shape dim '{t}'"))?;
        dims.push(d);
    }
    Ok(dims)
}

fn dtype_item_size(descr: &str) -> Result<usize> {
    match descr {
        "|i1" | "|u1" | "<i1" | "<u1" | "|b1" => Ok(1),
        "<i2" | "<u2" | ">i2" | ">u2" => Ok(2),
        "<i4" | "<u4" | ">i4" | ">u4" | "<f4" | ">f4" => Ok(4),
        "<i8" | "<u8" | ">i8" | ">u8" | "<f8" | ">f8" => Ok(8),
        other => bail!("unsupported .npy dtype '{other}'"),
    }
}

#[inline]
fn decode_mod2(descr: &str, chunk: &[u8]) -> Result<u8> {
    let v: i64 = match descr {
        "|i1" | "<i1" => (chunk[0] as i8) as i64,
        "|u1" | "<u1" | "|b1" => chunk[0] as i64,
        "<i2" => i16::from_le_bytes([chunk[0], chunk[1]]) as i64,
        "<u2" => u16::from_le_bytes([chunk[0], chunk[1]]) as i64,
        ">i2" => i16::from_be_bytes([chunk[0], chunk[1]]) as i64,
        ">u2" => u16::from_be_bytes([chunk[0], chunk[1]]) as i64,
        "<i4" => i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as i64,
        "<u4" => u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as i64,
        ">i4" => i32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as i64,
        ">u4" => u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as i64,
        "<i8" => i64::from_le_bytes(chunk[..8].try_into().unwrap()),
        "<u8" => u64::from_le_bytes(chunk[..8].try_into().unwrap()) as i64,
        ">i8" => i64::from_be_bytes(chunk[..8].try_into().unwrap()),
        ">u8" => u64::from_be_bytes(chunk[..8].try_into().unwrap()) as i64,
        "<f4" => {
            let f = f32::from_le_bytes(chunk[..4].try_into().unwrap());
            let r = f.round();
            if (f - r).abs() > 1e-4 {
                bail!("non-integer float32 entry {f} in F_2 .npy");
            }
            r as i64
        }
        "<f8" => {
            let f = f64::from_le_bytes(chunk[..8].try_into().unwrap());
            let r = f.round();
            if (f - r).abs() > 1e-6 {
                bail!("non-integer float64 entry {f} in F_2 .npy");
            }
            r as i64
        }
        other => bail!("unsupported .npy dtype '{other}'"),
    };
    Ok((v.rem_euclid(2)) as u8)
}

fn c_order_from_fortran(shape: &[usize], raw_f: &[u8]) -> Vec<u8> {
    let total = raw_f.len();
    let nd = shape.len();
    if nd <= 1 {
        return raw_f.to_vec();
    }
    let mut f_strides = vec![1usize; nd];
    for d in 1..nd {
        f_strides[d] = f_strides[d - 1] * shape[d - 1];
    }
    let mut c_out = vec![0u8; total];
    let mut idx = vec![0usize; nd];
    for ci in 0..total {
        let mut fi = 0usize;
        for d in 0..nd {
            fi += idx[d] * f_strides[d];
        }
        c_out[ci] = raw_f[fi];
        for d in (0..nd).rev() {
            idx[d] += 1;
            if idx[d] < shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    c_out
}

/// Parse an entire `.npy` byte buffer directly into C-order mod-2 parity bytes.
pub fn parse_npy_mod2_from_bytes(bytes: &[u8]) -> Result<NpyMod2> {
    let hdr = parse_npy_header(bytes)?;
    let elem_sz = dtype_item_size(&hdr.descr)?;
    let count: usize = hdr
        .shape
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .context(".npy element count overflow")?;
    let expected = count
        .checked_mul(elem_sz)
        .context(".npy byte size overflow")?;
    let payload = &bytes[hdr.data_offset..];
    if payload.len() < expected {
        bail!("truncated .npy payload ({} < {expected})", payload.len());
    }
    let mut raw = Vec::with_capacity(count);
    for i in 0..count {
        let s = i * elem_sz;
        raw.push(decode_mod2(&hdr.descr, &payload[s..s + elem_sz])?);
    }
    let data = if hdr.fortran_order {
        c_order_from_fortran(&hdr.shape, &raw)
    } else {
        raw
    };
    Ok(NpyMod2 {
        shape: hdr.shape,
        data,
    })
}

/// Stream a `.npy` file from disk directly into C-order mod-2 parity bytes
/// (avoids allocating the full `i64`/`f64` array in memory).
pub fn load_npy_mod2(path: &Path) -> Result<NpyMod2> {
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut reader = BufReader::with_capacity(1 << 20, file);
    let mut prefix = [0u8; 10];
    reader.read_exact(&mut prefix).context("truncated .npy prefix")?;
    if &prefix[0..6] != b"\x93NUMPY" {
        bail!("invalid .npy magic header in {}", path.display());
    }
    let major = prefix[6];
    let header_len = match major {
        1 => u16::from_le_bytes([prefix[8], prefix[9]]) as usize,
        2 | 3 => {
            let mut ext = [0u8; 2];
            reader.read_exact(&mut ext).context("truncated .npy v2/v3 header len")?;
            u32::from_le_bytes([prefix[8], prefix[9], ext[0], ext[1]]) as usize
        }
        other => bail!("unsupported .npy format version {other}"),
    };
    let mut hdr_bytes = vec![0u8; header_len];
    reader.read_exact(&mut hdr_bytes).context("truncated .npy header")?;
    let hdr_str = std::str::from_utf8(&hdr_bytes).context(".npy header not UTF-8")?;
    let descr = extract_py_str_field(hdr_str, "descr")?;
    let fortran_order = extract_py_bool_field(hdr_str, "fortran_order")?;
    let shape = extract_py_shape_field(hdr_str)?;
    let elem_sz = dtype_item_size(&descr)?;
    let count: usize = shape
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .context(".npy element count overflow")?;

    let mut raw = Vec::with_capacity(count);
    let chunk_elems = (1 << 16).min(count.max(1));
    let mut buf = vec![0u8; chunk_elems * elem_sz];
    let mut rem = count;
    while rem > 0 {
        let take = rem.min(chunk_elems);
        let nbytes = take * elem_sz;
        reader
            .read_exact(&mut buf[..nbytes])
            .with_context(|| format!("truncated .npy payload in {}", path.display()))?;
        for i in 0..take {
            let s = i * elem_sz;
            raw.push(decode_mod2(&descr, &buf[s..s + elem_sz])?);
        }
        rem -= take;
    }
    let data = if fortran_order {
        c_order_from_fortran(&shape, &raw)
    } else {
        raw
    };
    Ok(NpyMod2 { shape, data })
}

// ---------------------------------------------------------------------------
// Orientation auto-detection & exact 4096/4096 Brent F_2 verification
// ---------------------------------------------------------------------------

#[inline]
fn transpose_4x4(m: u16) -> u16 {
    let mut out = 0u16;
    for r in 0..4 {
        for c in 0..4 {
            if (m >> (4 * r + c)) & 1 != 0 {
                out |= 1u16 << (4 * c + r);
            }
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Orientation {
    pub perm: [usize; 3],
    pub tr: [bool; 3],
}

fn apply_orientation(raw: &[[u16; 3]], ori: Orientation) -> F2Scheme4x4 {
    let mut terms = Vec::with_capacity(raw.len());
    for t in raw {
        let mut u = t[ori.perm[0]];
        let mut v = t[ori.perm[1]];
        let mut w = t[ori.perm[2]];
        if ori.tr[0] { u = transpose_4x4(u); }
        if ori.tr[1] { v = transpose_4x4(v); }
        if ori.tr[2] { w = transpose_4x4(w); }
        terms.push((u, v, w));
    }
    reduce_terms_pub(&mut terms);
    F2Scheme4x4 { terms }
}

fn candidate_orientations() -> Vec<Orientation> {
    let mut out = Vec::with_capacity(48);
    // Prioritize standard conventions first.
    let priority = [
        Orientation { perm: [0, 1, 2], tr: [false, false, false] },
        Orientation { perm: [0, 1, 2], tr: [false, false, true] },
        Orientation { perm: [0, 1, 2], tr: [true, true, true] },
        Orientation { perm: [0, 1, 2], tr: [true, true, false] },
    ];
    out.extend_from_slice(&priority);
    let perms = [
        [0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0],
    ];
    for perm in perms {
        for mask in 0..8u8 {
            let o = Orientation {
                perm,
                tr: [(mask & 1) != 0, (mask & 2) != 0, (mask & 4) != 0],
            };
            if !out.contains(&o) {
                out.push(o);
            }
        }
    }
    out
}

/// Extract raw `[u16; 3]` term lists from common `4x4x4` `.npy` shapes.
pub fn extract_raw_schemes(npy: &NpyMod2) -> Result<(Vec<Vec<[u16; 3]>>, usize)> {
    let s = &npy.shape;
    let d = &npy.data;
    match s.as_slice() {
        // `(N, R, 3, 16)` (e.g., alphatensor_14236_factorizations.npz)
        [n, r, 3, 16] => {
            let mut out = Vec::with_capacity(*n);
            for si in 0..*n {
                let mut terms = Vec::with_capacity(*r);
                let base_s = si * (*r) * 48;
                for ri in 0..*r {
                    let base_r = base_s + ri * 48;
                    let mut tri = [0u16; 3];
                    for leg in 0..3 {
                        let base_l = base_r + leg * 16;
                        let mut bits = 0u16;
                        for b in 0..16 {
                            if d[base_l + b] != 0 {
                                bits |= 1u16 << b;
                            }
                        }
                        tri[leg] = bits;
                    }
                    terms.push(tri);
                }
                out.push(terms);
            }
            Ok((out, *r))
        }
        // `(N, 3, 16, R)`
        [n, 3, 16, r] => {
            let mut out = Vec::with_capacity(*n);
            for si in 0..*n {
                let mut terms = vec![[0u16; 3]; *r];
                let base_s = si * 48 * (*r);
                for leg in 0..3 {
                    let base_l = base_s + leg * 16 * (*r);
                    for b in 0..16 {
                        let row = &d[base_l + b * (*r)..base_l + (b + 1) * (*r)];
                        for ri in 0..*r {
                            if row[ri] != 0 {
                                terms[ri][leg] |= 1u16 << b;
                            }
                        }
                    }
                }
                out.push(terms);
            }
            Ok((out, *r))
        }
        // `(N, 3, R, 16)`
        [n, 3, r, 16] => {
            let mut out = Vec::with_capacity(*n);
            for si in 0..*n {
                let mut terms = vec![[0u16; 3]; *r];
                let base_s = si * 48 * (*r);
                for leg in 0..3 {
                    let base_l = base_s + leg * (*r) * 16;
                    for ri in 0..*r {
                        let row = &d[base_l + ri * 16..base_l + (ri + 1) * 16];
                        let mut bits = 0u16;
                        for b in 0..16 {
                            if row[b] != 0 {
                                bits |= 1u16 << b;
                            }
                        }
                        terms[ri][leg] = bits;
                    }
                }
                out.push(terms);
            }
            Ok((out, *r))
        }
        // `(3, 16, R)` (e.g., factorizations_f2.npz's `4,4,4.npy`)
        [3, 16, r] => {
            let mut terms = vec![[0u16; 3]; *r];
            for leg in 0..3 {
                let base_l = leg * 16 * (*r);
                for b in 0..16 {
                    let row = &d[base_l + b * (*r)..base_l + (b + 1) * (*r)];
                    for ri in 0..*r {
                        if row[ri] != 0 {
                            terms[ri][leg] |= 1u16 << b;
                        }
                    }
                }
            }
            Ok((vec![terms], *r))
        }
        // `(3, R, 16)`
        [3, r, 16] => {
            let mut terms = vec![[0u16; 3]; *r];
            for leg in 0..3 {
                let base_l = leg * (*r) * 16;
                for ri in 0..*r {
                    let row = &d[base_l + ri * 16..base_l + (ri + 1) * 16];
                    let mut bits = 0u16;
                    for b in 0..16 {
                        if row[b] != 0 {
                            bits |= 1u16 << b;
                        }
                    }
                    terms[ri][leg] = bits;
                }
            }
            Ok((vec![terms], *r))
        }
        // `(R, 3, 16)`
        [r, 3, 16] => {
            let mut terms = Vec::with_capacity(*r);
            for ri in 0..*r {
                let base_r = ri * 48;
                let mut tri = [0u16; 3];
                for leg in 0..3 {
                    let base_l = base_r + leg * 16;
                    let mut bits = 0u16;
                    for b in 0..16 {
                        if d[base_l + b] != 0 {
                            bits |= 1u16 << b;
                        }
                    }
                    tri[leg] = bits;
                }
                terms.push(tri);
            }
            Ok((vec![terms], *r))
        }
        other => bail!("unsupported 4x4x4 .npy shape {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// GL(16, F_2)-invariant features (`deps3`, `unique_rows`, `pairs`, RREF-BP)
// ---------------------------------------------------------------------------

/// Compute exact `GL(16, F_2)`-invariant `deps3` (number of unordered triples `{i,j,k}`
/// with `x_i ^ x_j ^ x_k == 0`) using an 8 KB L1 `Bitset16` fast path when distinct.
pub fn count_deps3_u16(vecs: &[u16]) -> usize {
    let n = vecs.len();
    if n < 3 {
        return 0;
    }
    // Check if distinct via 8 KB L1 bitset.
    let mut bits = [0u64; 1024];
    let mut has_dup = false;
    for &x in vecs {
        let w = (x >> 6) as usize;
        let m = 1u64 << (x & 63);
        if (bits[w] & m) != 0 {
            has_dup = true;
            break;
        }
        bits[w] |= m;
    }
    if !has_dup {
        let mut hits = 0usize;
        for i in 0..n {
            let xi = vecs[i];
            for &xj in &vecs[(i + 1)..] {
                let need = xi ^ xj;
                if need != xi && need != xj && ((bits[(need >> 6) as usize] >> (need & 63)) & 1) != 0 {
                    hits += 1;
                }
            }
        }
        debug_assert_eq!(hits % 3, 0);
        hits / 3
    } else {
        // Exact multiplicity-aware fallback for schemes with duplicate vectors.
        let mut counts: BTreeMap<u16, usize> = BTreeMap::new();
        for &x in vecs {
            *counts.entry(x).or_insert(0) += 1;
        }
        let mut hits = 0usize;
        for i in 0..n {
            let xi = vecs[i];
            for j in (i + 1)..n {
                let need = xi ^ vecs[j];
                let mut c = *counts.get(&need).unwrap_or(&0);
                if xi == need { c = c.saturating_sub(1); }
                if vecs[j] == need { c = c.saturating_sub(1); }
                hits += c;
            }
        }
        hits / 3
    }
}

/// Apply canonical RREF row-basis transformation (a `GL(16, F_2)` left action)
/// to a slice of `u16` column vectors.
pub fn rref_normalize_leg(vecs: &[u16]) -> Vec<u16> {
    // View each bit position `b in 0..16` as a row of length `vecs.len()` (as u64).
    let n = vecs.len();
    let mut rows = [0u64; 16];
    for (c, &v) in vecs.iter().enumerate() {
        for b in 0..16 {
            if ((v >> b) & 1) != 0 && c < 64 {
                rows[b] |= 1u64 << c;
            }
        }
    }
    let mut r = 0usize;
    for col in 0..n.min(64) {
        let mut pivot = None;
        for row in r..16 {
            if ((rows[row] >> col) & 1) != 0 {
                pivot = Some(row);
                break;
            }
        }
        if let Some(p) = pivot {
            rows.swap(r, p);
            let pr = rows[r];
            for row in 0..16 {
                if row != r && ((rows[row] >> col) & 1) != 0 {
                    rows[row] ^= pr;
                }
            }
            r += 1;
            if r == 16 {
                break;
            }
        }
    }
    let mut out = vec![0u16; n];
    for b in 0..16 {
        let row = rows[b];
        for (c, slot) in out.iter_mut().enumerate().take(n.min(64)) {
            if ((row >> c) & 1) != 0 {
                *slot |= 1u16 << b;
            }
        }
    }
    out
}

/// Count unique nonzero vectors and duplicate collisions on one leg.
#[inline]
pub fn unique_nonzero_and_pairs(vecs: &[u16]) -> (usize, usize) {
    let mut seen = [0u64; 1024];
    let mut uniq = 0usize;
    let mut nz = 0usize;
    for &x in vecs {
        if x == 0 {
            continue;
        }
        nz += 1;
        let w = (x >> 6) as usize;
        let m = 1u64 << (x & 63);
        if (seen[w] & m) == 0 {
            seen[w] |= m;
            uniq += 1;
        }
    }
    (uniq, nz - uniq)
}

#[derive(Clone, Debug)]
pub struct CatalogEntry {
    pub orig_idx: usize,
    pub rank: usize,
    pub deps3: [usize; 3],
    pub sum_deps3: usize,
    pub min_deps3: usize,
    pub max_deps3: usize,
    pub uniq: [usize; 3],
    pub sum_uniq: usize,
    pub pairs: [usize; 3],
    pub sum_pairs: usize,
    pub rref_bp: [usize; 3],
    pub rref_bp_sum: usize,
    pub nnz: usize,
    pub reason: String,
    pub scheme: F2Scheme4x4,
}

#[derive(Clone, Debug)]
pub struct CatalogScanConfig {
    pub top_k: usize,
    pub bucket_deps3: usize,
    pub bucket_balanced: usize,
    pub bucket_low_uniq: usize,
    pub bucket_rref_bp: usize,
    pub threads: usize,
    pub out_dir: Option<std::path::PathBuf>,
    pub compute_rref_bp_all: bool,
    pub export_colmajor_txt: bool,
}

#[derive(Clone, Debug)]
pub struct CatalogScanSummary {
    pub input_shape: Vec<usize>,
    pub raw_rank: usize,
    pub total_schemes: usize,
    pub verified_schemes: usize,
    pub failed_schemes: usize,
    pub orientation: Option<Orientation>,
    pub rank_hist: BTreeMap<usize, usize>,
    pub min_sum_deps3: usize,
    pub max_sum_deps3: usize,
    pub max_leg_deps3: usize,
    pub min_sum_uniq: usize,
    pub max_sum_pairs: usize,
    pub schemes_with_pairs: usize,
    pub selected: Vec<CatalogEntry>,
    pub elapsed_s: f64,
}

#[derive(Clone, Debug)]
struct RawStats {
    orig_idx: usize,
    rank: usize,
    deps3: [usize; 3],
    uniq: [usize; 3],
    pairs: [usize; 3],
    nnz: usize,
    rref_bp: [usize; 3],
    ori: Orientation,
}

#[inline]
fn scheme_dedup_key(e: &RawStats, terms: &[(u16, u16, u16)]) -> (usize, [usize; 3], [usize; 3], usize, u64) {
    let mut u = e.uniq;
    let mut d = e.deps3;
    u.sort_unstable();
    d.sort_unstable();
    let mut hs = [0u64; 3];
    for leg in 0..3 {
        let mut s = 0u64;
        let mut x = 0u64;
        for &t in terms {
            let v = match leg { 0 => t.0, 1 => t.1, _ => t.2 };
            let h = (v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(19);
            s = s.wrapping_add(h);
            x ^= h;
        }
        hs[leg] = s ^ x.rotate_left(29);
    }
    hs.sort_unstable();
    let hh = hs[0]
        ^ hs[1].wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ hs[2].wrapping_mul(0x94D0_49BB_1331_11EB);
    (e.rank, u, d, e.nnz, hh)
}

/// Parse a JSON list of `[u, v, w]` integer bitmask triples following `key`
/// (supports `FastMatrixF2`'s `"scheme_bitmasks"` and `gpu-algebra-search`'s `"best_scheme"`).
/// Zero external crate dependencies.
pub fn extract_bitmask_schemes_from_json(json_text: &str) -> Vec<(String, Vec<[u16; 3]>)> {
    let mut out = Vec::new();
    let bytes = json_text.as_bytes();
    for key in ["\"scheme_bitmasks\"", "\"best_scheme\""] {
        let mut search_from = 0usize;
        let kbytes = key.as_bytes();
        while let Some(rel) = json_text[search_from..].find(key) {
            let mut pos = search_from + rel + kbytes.len();
            search_from = pos;
            while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos >= bytes.len() || bytes[pos] != b':' {
                continue;
            }
            pos += 1;
            while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos >= bytes.len() || bytes[pos] != b'[' {
                continue;
            }
            pos += 1;
            let mut triples: Vec<[u16; 3]> = Vec::new();
            let mut valid = true;
            loop {
                while pos < bytes.len() && (bytes[pos].is_ascii_whitespace() || bytes[pos] == b',') {
                    pos += 1;
                }
                if pos >= bytes.len() {
                    valid = false;
                    break;
                }
                if bytes[pos] == b']' {
                    pos += 1;
                    break;
                }
                if bytes[pos] != b'[' {
                    valid = false;
                    break;
                }
                pos += 1;
                let mut tri = [0u16; 3];
                for slot in &mut tri {
                    while pos < bytes.len() && (bytes[pos].is_ascii_whitespace() || bytes[pos] == b',') {
                        pos += 1;
                    }
                    let start = pos;
                    while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                        pos += 1;
                    }
                    if pos == start {
                        valid = false;
                        break;
                    }
                    let val: u32 = match json_text[start..pos].parse() {
                        Ok(v) if v <= u16::MAX as u32 => v,
                        _ => {
                            valid = false;
                            break;
                        }
                    };
                    *slot = val as u16;
                }
                if !valid {
                    break;
                }
                while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                    pos += 1;
                }
                if pos >= bytes.len() || bytes[pos] != b']' {
                    valid = false;
                    break;
                }
                pos += 1;
                triples.push(tri);
            }
            if valid && !triples.is_empty() {
                out.push((key.trim_matches('"').to_string(), triples));
                search_from = pos;
            }
        }
    }
    out
}

fn collect_scheme_txt_files(dir: &Path, out: &mut Vec<std::path::PathBuf>) -> Result<()> {
    let mut entries: Vec<_> = fs::read_dir(dir)
        .with_context(|| format!("failed to read dir {}", dir.display()))?
        .collect::<std::io::Result<Vec<_>>>()?;
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let p = e.path();
        if p.is_dir() {
            collect_scheme_txt_files(&p, out)?;
        } else if p.to_string_lossy().ends_with(".scheme.txt") {
            out.push(p);
        }
    }
    Ok(())
}

/// Scan one or more `.npy`, `.json`, `.scheme.txt` files, or directories of `.scheme.txt`
/// files in parallel, optionally filtering strictly to `only_rank` (after mod-2 reduction)
/// and excluding schemes matching `exclude_schemes`.
pub fn scan_catalog_files(
    paths: &[std::path::PathBuf],
    only_rank: Option<usize>,
    exclude_schemes: &[F2Scheme4x4],
    cfg: &CatalogScanConfig,
) -> Result<CatalogScanSummary> {
    let t0 = Instant::now();
    let mut raw_schemes: Vec<Vec<[u16; 3]>> = Vec::new();
    let mut input_shape = Vec::new();
    let mut raw_rank = 0usize;

    for path in paths {
        if path.is_dir() {
            let mut files = Vec::new();
            collect_scheme_txt_files(path, &mut files)?;
            for f in files {
                let text = match fs::read_to_string(&f) {
                    Ok(t) => t,
                    Err(_) => continue,
                };
                if let Ok(sch) = F2Scheme4x4::from_scheme_txt(&text) {
                    if let Some(rk) = only_rank
                        && sch.rank() != rk
                    {
                        continue;
                    }
                    raw_rank = raw_rank.max(sch.rank());
                    raw_schemes.push(sch.terms.into_iter().map(|(u, v, w)| [u, v, w]).collect());
                }
            }
            if input_shape.is_empty() {
                input_shape = vec![raw_schemes.len(), raw_rank, 3, 16];
            }
            continue;
        }
        let s_path = path.to_string_lossy();
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if s_path.ends_with(".scheme.txt") || ext == "txt" {
            let text = fs::read_to_string(path)
                .with_context(|| format!("failed to read scheme file {}", path.display()))?;
            let sch = F2Scheme4x4::from_scheme_txt(&text)?;
            raw_rank = raw_rank.max(sch.rank());
            raw_schemes.push(sch.terms.into_iter().map(|(u, v, w)| [u, v, w]).collect());
            if input_shape.is_empty() {
                input_shape = vec![raw_schemes.len(), raw_rank, 3, 16];
            }
        } else if ext == "json" {
            let text = fs::read_to_string(path)
                .with_context(|| format!("failed to read JSON catalog {}", path.display()))?;
            let found = extract_bitmask_schemes_from_json(&text);
            for (_k, triples) in found {
                if let Some(rk) = only_rank
                    && triples.len() < rk
                {
                    continue;
                }
                raw_rank = raw_rank.max(triples.len());
                raw_schemes.push(triples);
            }
            if input_shape.is_empty() {
                input_shape = vec![raw_schemes.len(), raw_rank, 3, 16];
            }
        } else {
            let npy = load_npy_mod2(path)?;
            if input_shape.is_empty() {
                input_shape = npy.shape.clone();
            }
            let (mut rs, rr) = extract_raw_schemes(&npy)?;
            raw_rank = raw_rank.max(rr);
            if let Some(rk) = only_rank {
                rs.retain(|t| t.len() >= rk);
            }
            raw_schemes.extend(rs);
        }
    }
    scan_raw_schemes_inner(raw_schemes, input_shape, raw_rank, only_rank, exclude_schemes, cfg, t0)
}

/// Scan an entire `.npy` catalog of `4x4x4` `F_2` factorizations in parallel.
pub fn scan_catalog_npy(path: &Path, cfg: &CatalogScanConfig) -> Result<CatalogScanSummary> {
    let t0 = Instant::now();
    let npy = load_npy_mod2(path)?;
    let input_shape = npy.shape.clone();
    let (raw_schemes, raw_rank) = extract_raw_schemes(&npy)?;
    scan_raw_schemes_inner(raw_schemes, input_shape, raw_rank, None, &[], cfg, t0)
}

fn scan_raw_schemes_inner(
    raw_schemes: Vec<Vec<[u16; 3]>>,
    input_shape: Vec<usize>,
    raw_rank: usize,
    only_rank: Option<usize>,
    exclude_schemes: &[F2Scheme4x4],
    cfg: &CatalogScanConfig,
    t0: Instant,
) -> Result<CatalogScanSummary> {
    let total_schemes = raw_schemes.len();
    if total_schemes == 0 {
        bail!("catalog contains 0 matching schemes");
    }

    let cands = candidate_orientations();
    // Auto-detect orientation on the first scheme that verifies.
    let mut default_ori = None;
    for rs in raw_schemes.iter().take(16) {
        for &o in &cands {
            let sch = apply_orientation(rs, o);
            if sch.verify_brent().is_ok() {
                default_ori = Some(o);
                break;
            }
        }
        if default_ori.is_some() {
            break;
        }
    }
    let default_ori = default_ori.context("failed to detect valid 4096/4096 F_2 Brent orientation on catalog")?;

    let mut excluded_sigs: HashSet<(usize, [usize; 3], [usize; 3], usize, u64)> = HashSet::new();
    for sch in exclude_schemes {
        let mut bu = Vec::with_capacity(sch.terms.len());
        let mut bv = Vec::with_capacity(sch.terms.len());
        let mut bw = Vec::with_capacity(sch.terms.len());
        for &(u, v, w) in &sch.terms {
            bu.push(u); bv.push(v); bw.push(w);
        }
        let (uu, pu) = unique_nonzero_and_pairs(&bu);
        let (uv, pv) = unique_nonzero_and_pairs(&bv);
        let (uw, pw) = unique_nonzero_and_pairs(&bw);
        let st = RawStats {
            orig_idx: 0,
            rank: sch.rank(),
            deps3: [count_deps3_u16(&bu), count_deps3_u16(&bv), count_deps3_u16(&bw)],
            uniq: [uu, uv, uw],
            pairs: [pu, pv, pw],
            nnz: sch.nnz(),
            rref_bp: [0; 3],
            ori: default_ori,
        };
        excluded_sigs.insert(scheme_dedup_key(&st, &sch.terms));
    }

    let next_idx = AtomicUsize::new(0);
    let failed_cnt = AtomicUsize::new(0);
    let stats_vec: Mutex<Vec<RawStats>> = Mutex::new(Vec::with_capacity(total_schemes));
    let n_threads = cfg.threads.max(1);
    let bp_cfg = BpConfig {
        runs: 1,
        slack: 1,
        prob: 0.4,
        seed: 0,
        threads: 1,
        pin: crate::topology::PinMode::Off,
    };

    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        let rs_ref = &raw_schemes;
        let cands_ref = &cands;
        let bp_cfg_ref = &bp_cfg;
        for tid in 0..n_threads {
            let ni = &next_idx;
            let fc = &failed_cnt;
            let sv = &stats_vec;
            handles.push(scope.spawn(move || {
                let mut local: Vec<RawStats> = Vec::with_capacity((total_schemes / n_threads) + 16);
                let mut sc = BpScratch::new(16);
                let mut rng = Rng::from_seed(0xC47A_106F_0000_0001u64 ^ ((tid as u64 + 1) * 0x9E37_79B9_7F4A_7C15));
                let mut bu = Vec::with_capacity(raw_rank);
                let mut bv = Vec::with_capacity(raw_rank);
                let mut bw = Vec::with_capacity(raw_rank);
                let mut tbuf = Vec::with_capacity(raw_rank);
                loop {
                    let si = ni.fetch_add(1, Ordering::Relaxed);
                    if si >= rs_ref.len() {
                        break;
                    }
                    let raw = &rs_ref[si];
                    let mut chosen_ori = default_ori;
                    let mut sch = apply_orientation(raw, default_ori);
                    if sch.verify_brent().is_err() {
                        let mut found = false;
                        for &o in cands_ref {
                            if o == default_ori { continue; }
                            let alt = apply_orientation(raw, o);
                            if alt.verify_brent().is_ok() {
                                sch = alt;
                                chosen_ori = o;
                                found = true;
                                break;
                            }
                        }
                        if !found {
                            fc.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                    }
                    if let Some(rk) = only_rank
                        && sch.rank() != rk
                    {
                        continue;
                    }
                    bu.clear(); bv.clear(); bw.clear();
                    for &(u, v, w) in &sch.terms {
                        bu.push(u); bv.push(v); bw.push(w);
                    }
                    let (uu, pu) = unique_nonzero_and_pairs(&bu);
                    let (uv, pv) = unique_nonzero_and_pairs(&bv);
                    let (uw, pw) = unique_nonzero_and_pairs(&bw);
                    let d3u = count_deps3_u16(&bu);
                    let d3v = count_deps3_u16(&bv);
                    let d3w = count_deps3_u16(&bw);
                    let mut rref_bp = [0usize; 3];
                    if cfg.compute_rref_bp_all {
                        for (li, leg_v) in [&bu, &bv, &bw].into_iter().enumerate() {
                            let norm = rref_normalize_leg(leg_v);
                            tbuf.clear();
                            for &x in &norm {
                                if x.count_ones() > 1 {
                                    tbuf.push(x as u64);
                                }
                            }
                            let c = bp_once_f2_with_scratch(16, &tbuf, bp_cfg_ref, &mut rng, &mut sc);
                            rref_bp[li] = c.gate_count();
                        }
                    }
                    local.push(RawStats {
                        orig_idx: si,
                        rank: sch.rank(),
                        deps3: [d3u, d3v, d3w],
                        uniq: [uu, uv, uw],
                        pairs: [pu, pv, pw],
                        nnz: sch.nnz(),
                        rref_bp,
                        ori: chosen_ori,
                    });
                }
                sv.lock().unwrap().extend(local);
            }));
        }
        for h in handles {
            let _ = h.join();
        }
    });

    let all_stats = stats_vec.into_inner().unwrap();
    let verified_schemes = all_stats.len();
    let failed_schemes = failed_cnt.load(Ordering::Relaxed);

    let mut rank_hist = BTreeMap::new();
    let mut min_sum_deps3 = usize::MAX;
    let mut max_sum_deps3 = 0usize;
    let mut max_leg_deps3 = 0usize;
    let mut min_sum_uniq = usize::MAX;
    let mut max_sum_pairs = 0usize;
    let mut schemes_with_pairs = 0usize;

    for s in &all_stats {
        *rank_hist.entry(s.rank).or_insert(0) += 1;
        let sd = s.deps3[0] + s.deps3[1] + s.deps3[2];
        let md = s.deps3[0].max(s.deps3[1]).max(s.deps3[2]);
        let su = s.uniq[0] + s.uniq[1] + s.uniq[2];
        let sp = s.pairs[0] + s.pairs[1] + s.pairs[2];
        min_sum_deps3 = min_sum_deps3.min(sd);
        max_sum_deps3 = max_sum_deps3.max(sd);
        max_leg_deps3 = max_leg_deps3.max(md);
        min_sum_uniq = min_sum_uniq.min(su);
        max_sum_pairs = max_sum_pairs.max(sp);
        if sp > 0 {
            schemes_with_pairs += 1;
        }
    }
    if min_sum_deps3 == usize::MAX { min_sum_deps3 = 0; }
    if min_sum_uniq == usize::MAX { min_sum_uniq = 0; }

    // Multi-bucket diverse selection.
    let mut idx_by_deps3: Vec<usize> = (0..all_stats.len()).collect();
    idx_by_deps3.sort_by_key(|&i| {
        let s = &all_stats[i];
        let sd = s.deps3[0] + s.deps3[1] + s.deps3[2];
        let su = s.uniq[0] + s.uniq[1] + s.uniq[2];
        (s.rank, std::cmp::Reverse(sd), su, s.nnz, s.orig_idx)
    });

    let mut idx_by_bal: Vec<usize> = (0..all_stats.len()).collect();
    idx_by_bal.sort_by_key(|&i| {
        let s = &all_stats[i];
        let mn = s.deps3[0].min(s.deps3[1]).min(s.deps3[2]);
        let sd = s.deps3[0] + s.deps3[1] + s.deps3[2];
        let su = s.uniq[0] + s.uniq[1] + s.uniq[2];
        (s.rank, std::cmp::Reverse(mn), std::cmp::Reverse(sd), su, s.orig_idx)
    });

    let mut idx_by_uniq: Vec<usize> = (0..all_stats.len()).collect();
    idx_by_uniq.sort_by_key(|&i| {
        let s = &all_stats[i];
        let su = s.uniq[0] + s.uniq[1] + s.uniq[2];
        let sd = s.deps3[0] + s.deps3[1] + s.deps3[2];
        (s.rank, su, std::cmp::Reverse(sd), s.nnz, s.orig_idx)
    });

    let mut idx_by_bp: Vec<usize> = (0..all_stats.len()).collect();
    idx_by_bp.sort_by_key(|&i| {
        let s = &all_stats[i];
        let bsum = s.rref_bp[0] + s.rref_bp[1] + s.rref_bp[2];
        let sd = s.deps3[0] + s.deps3[1] + s.deps3[2];
        (s.rank, bsum, std::cmp::Reverse(sd), s.nnz, s.orig_idx)
    });

    let mut picked_idx = HashSet::new();
    let mut picked_sigs = excluded_sigs;
    let mut selected: Vec<CatalogEntry> = Vec::with_capacity(cfg.top_k);

    let mut try_pick = |pos: usize, reason: &str| -> bool {
        if selected.len() >= cfg.top_k {
            return false;
        }
        let s = &all_stats[pos];
        if !picked_idx.insert(s.orig_idx) {
            return false;
        }
        let sch = apply_orientation(&raw_schemes[s.orig_idx], s.ori);
        let key = scheme_dedup_key(s, &sch.terms);
        if !picked_sigs.insert(key) {
            return false;
        }
        let mut rref_bp = s.rref_bp;
        if !cfg.compute_rref_bp_all {
            let mut sc = BpScratch::new(16);
            let mut rng = Rng::from_seed(s.orig_idx as u64 + 7);
            let mut tbuf = Vec::with_capacity(sch.terms.len());
            for li in 0..3 {
                let lv: Vec<u16> = sch
                    .terms
                    .iter()
                    .map(|t| match li { 0 => t.0, 1 => t.1, _ => t.2 })
                    .collect();
                let norm = rref_normalize_leg(&lv);
                tbuf.clear();
                for &x in &norm {
                    if x.count_ones() > 1 { tbuf.push(x as u64); }
                }
                rref_bp[li] = bp_once_f2_with_scratch(16, &tbuf, &bp_cfg, &mut rng, &mut sc).gate_count();
            }
        }
        selected.push(CatalogEntry {
            orig_idx: s.orig_idx,
            rank: s.rank,
            deps3: s.deps3,
            sum_deps3: s.deps3[0] + s.deps3[1] + s.deps3[2],
            min_deps3: s.deps3[0].min(s.deps3[1]).min(s.deps3[2]),
            max_deps3: s.deps3[0].max(s.deps3[1]).max(s.deps3[2]),
            uniq: s.uniq,
            sum_uniq: s.uniq[0] + s.uniq[1] + s.uniq[2],
            pairs: s.pairs,
            sum_pairs: s.pairs[0] + s.pairs[1] + s.pairs[2],
            rref_bp,
            rref_bp_sum: rref_bp[0] + rref_bp[1] + rref_bp[2],
            nnz: s.nnz,
            reason: reason.to_string(),
            scheme: sch,
        });
        true
    };

    let mut picked_total = 0usize;
    for (order, cap, label) in [
        (&idx_by_deps3, cfg.bucket_deps3, "sum_deps3"),
        (&idx_by_bal, cfg.bucket_balanced, "balanced_deps3"),
        (&idx_by_uniq, cfg.bucket_low_uniq, "low_uniq"),
        (&idx_by_bp, cfg.bucket_rref_bp, "rref_bp"),
    ] {
        let mut taken = 0usize;
        for &pos in order {
            if taken >= cap || picked_total >= cfg.top_k {
                break;
            }
            if try_pick(pos, label) {
                taken += 1;
                picked_total += 1;
            }
        }
    }
    // Backfill up to top_k from best sum_deps3.
    for &pos in &idx_by_deps3 {
        if picked_total >= cfg.top_k {
            break;
        }
        if try_pick(pos, "backfill") {
            picked_total += 1;
        }
    }

    if let Some(ref od) = cfg.out_dir {
        fs::create_dir_all(od)?;
        let mut manifest = String::new();
        for (i, e) in selected.iter().enumerate() {
            let stem = format!("cat{i:03}_idx{}_{}", e.orig_idx, e.reason);
            let pfx = od.join(&stem);
            e.scheme.write_sms_prefix(&pfx)?;
            let txt = if cfg.export_colmajor_txt {
                e.scheme.to_scheme_txt_colmajor(&stem)
            } else {
                e.scheme.to_scheme_txt(&stem)
            };
            write_atomic_text(&od.join(format!("{stem}.scheme.txt")), &txt)?;
            let _ = writeln!(
                manifest,
                "{stem} orig_idx={} rank={} deps3={:?} (sum={} min={} max={}) uniq={:?} (sum={}) pairs={:?} (sum={}) rref_bp={:?} (sum={}) nnz={} reason={}",
                e.orig_idx,
                e.rank,
                e.deps3,
                e.sum_deps3,
                e.min_deps3,
                e.max_deps3,
                e.uniq,
                e.sum_uniq,
                e.pairs,
                e.sum_pairs,
                e.rref_bp,
                e.rref_bp_sum,
                e.nnz,
                e.reason,
            );
        }
        write_atomic_text(&od.join("manifest.txt"), &manifest)?;
    }

    Ok(CatalogScanSummary {
        input_shape,
        raw_rank,
        total_schemes,
        verified_schemes,
        failed_schemes,
        orientation: Some(default_ori),
        rank_hist,
        min_sum_deps3,
        max_sum_deps3,
        max_leg_deps3,
        min_sum_uniq,
        max_sum_pairs,
        schemes_with_pairs,
        selected,
        elapsed_s: t0.elapsed().as_secs_f64(),
    })
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn build_synthetic_npy_v1_i64(shape: &[usize], vals: &[i64]) -> Vec<u8> {
        let shape_str = if shape.len() == 1 {
            format!("({},)", shape[0])
        } else {
            format!(
                "({})",
                shape
                    .iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        let mut dict = format!("{{'descr': '<i8', 'fortran_order': False, 'shape': {shape_str}, }}");
        while (10 + dict.len() + 1) % 64 != 0 {
            dict.push(' ');
        }
        dict.push('\n');
        let mut out = Vec::with_capacity(10 + dict.len() + vals.len() * 8);
        out.extend_from_slice(b"\x93NUMPY\x01\x00");
        out.extend_from_slice(&(dict.len() as u16).to_le_bytes());
        out.extend_from_slice(dict.as_bytes());
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn npy_v1_parser_roundtrips_synthetic_2x3x16x47() {
        let shape = [2usize, 3, 16, 47];
        let total = 2 * 3 * 16 * 47;
        let mut vals = vec![0i64; total];
        for i in 0..total {
            // Mix negative odd, positive odd, even, and zero entries.
            vals[i] = match i % 5 {
                0 => 0,
                1 => 1,
                2 => -1,
                3 => 2,
                _ => -3,
            };
        }
        let raw = build_synthetic_npy_v1_i64(&shape, &vals);
        let parsed = parse_npy_mod2_from_bytes(&raw).unwrap();
        assert_eq!(parsed.shape, shape);
        assert_eq!(parsed.data.len(), total);
        for i in 0..total {
            assert_eq!(parsed.data[i], (vals[i].rem_euclid(2)) as u8);
        }
        let (schemes, r) = extract_raw_schemes(&parsed).unwrap();
        assert_eq!(r, 47);
        assert_eq!(schemes.len(), 2);
        assert_eq!(schemes[0].len(), 47);
    }

    #[test]
    fn deps3_is_gl16_f2_invariant() {
        let vecs = vec![
            0b0001u16, 0b0010, 0b0011, 0b0100, 0b0101, 0b0110, 0b0111, 0b1000, 0b1001,
        ];
        let d0 = count_deps3_u16(&vecs);
        assert!(d0 > 0);

        // Apply a random invertible 16x16 matrix over F_2 (row-ops product).
        let mut rng = Rng::from_seed(0xDEAD_BEEF_1234_5678);
        let mut mat = [0u16; 16];
        for i in 0..16 {
            mat[i] = 1u16 << i;
        }
        for _ in 0..200 {
            let a = (rng.next_u64() as usize) % 16;
            let b = (rng.next_u64() as usize) % 16;
            if a != b {
                mat[a] ^= mat[b];
            }
        }
        let transformed: Vec<u16> = vecs
            .iter()
            .map(|&v| {
                let mut out = 0u16;
                for i in 0..16 {
                    if (v >> i) & 1 != 0 {
                        out ^= mat[i];
                    }
                }
                out
            })
            .collect();
        assert_eq!(count_deps3_u16(&transformed), d0);
        // Also verify duplicate-path matches distinct invariance.
        let mut with_dup = vecs.clone();
        with_dup.push(vecs[0]);
        let mut with_dup_t = transformed.clone();
        with_dup_t.push(transformed[0]);
        assert_eq!(count_deps3_u16(&with_dup), count_deps3_u16(&with_dup_t));
    }

    #[test]
    fn json_bitmask_extractor_parses_both_schemas() {
        let sample = r#"{
            "scheme_bitmasks": [[1, 2, 3], [4, 5, 6]],
            "cases": [
                {"best_rank": 47, "best_scheme": [[10, 20, 30], [40, 50, 60]]}
            ]
        }"#;
        let found = extract_bitmask_schemes_from_json(sample);
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].0, "scheme_bitmasks");
        assert_eq!(found[0].1, vec![[1, 2, 3], [4, 5, 6]]);
        assert_eq!(found[1].0, "best_scheme");
        assert_eq!(found[1].1, vec![[10, 20, 30], [40, 50, 60]]);
    }

    #[test]
    fn scan_catalog_directory_of_scheme_txt() {
        let dir = std::env::temp_dir().join(format!(
            "recta-cat-dir-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(dir.join("sub")).unwrap();
        let src = std::path::Path::new("/home/user/tmp/plinopt-ref/data/4x4x4_47_mod_2");
        if !std::path::Path::new(&format!("{}_L.sms", src.display())).is_file() {
            let _ = fs::remove_dir_all(&dir);
            return;
        }
        let sch = F2Scheme4x4::from_sms_prefix(src).unwrap();
        let txt_cm = sch.to_scheme_txt_colmajor("s0_cm");
        fs::write(dir.join("sub/s0.scheme.txt"), &txt_cm).unwrap();
        let cfg = CatalogScanConfig {
            top_k: 4,
            bucket_deps3: 2,
            bucket_balanced: 1,
            bucket_low_uniq: 1,
            bucket_rref_bp: 1,
            threads: 2,
            out_dir: None,
            compute_rref_bp_all: false,
            export_colmajor_txt: false,
        };
        let sum = scan_catalog_files(&[dir.clone()], Some(47), &[], &cfg).unwrap();
        assert_eq!(sum.verified_schemes, 1);
        assert_eq!(sum.selected[0].rank, 47);
        assert_eq!(sum.selected[0].deps3, [24, 24, 3]);
        let _ = fs::remove_dir_all(&dir);
    }
}
