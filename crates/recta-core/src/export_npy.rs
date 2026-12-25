//! Pure-Rust NumPy `.npy` (plain numeric and AlphaTensor pickled `|O` 3-array)
//! exact signed-integer / `F_2` exporter to `recta` `{L,R,P}.sms` triples.
//!
//! Zero Python dependency. Verifies exact Brent tensor equations over `Q`
//! (`verify_brent_q`) or `F_2` (`verify_brent_f2`) on every exported scheme.

use crate::algebra::RingKind;
use crate::catalog_f2::parse_npy_header;
use crate::format::{COrder, SmsMatrix, verify_brent_f2, verify_brent_q};
use anyhow::{Context, Result, bail};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// A 2D signed-integer matrix extracted from `.npy` (row-major).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct I64Matrix {
    pub shape: Vec<usize>,
    pub data: Vec<i64>,
}

impl I64Matrix {
    fn from_raw_bytes(descr: &str, fortran_order: bool, shape: Vec<usize>, raw: &[u8]) -> Result<Self> {
        let normalized_dt = match descr {
            "i1" => "|i1",
            "u1" => "|u1",
            "b1" => "|b1",
            "i2" => "<i2",
            "u2" => "<u2",
            "i4" => "<i4",
            "u4" => "<u4",
            "i8" => "<i8",
            "u8" => "<u8",
            "f4" => "<f4",
            "f8" => "<f8",
            other => other,
        };
        let descr = normalized_dt;
        let item_size = match descr {
            "|i1" | "<i1" | "|u1" | "<u1" | "|b1" => 1usize,
            "<i2" | "<u2" | ">i2" | ">u2" => 2,
            "<i4" | "<u4" | ">i4" | ">u4" | "<f4" | ">f4" => 4,
            "<i8" | "<u8" | ">i8" | ">u8" | "<f8" | ">f8" => 8,
            other => bail!("unsupported numeric .npy dtype {other:?}"),
        };
        let count: usize = shape
            .iter()
            .try_fold(1usize, |a, &b| a.checked_mul(b))
            .context("shape overflow")?;
        let need = count.checked_mul(item_size).context("byte size overflow")?;
        if raw.len() < need {
            bail!("truncated array bytes ({} < {need})", raw.len());
        }
        let mut vals = Vec::with_capacity(count);
        for i in 0..count {
            let c = &raw[i * item_size..(i + 1) * item_size];
            let v: i64 = match descr {
                "|i1" | "<i1" => (c[0] as i8) as i64,
                "|u1" | "<u1" | "|b1" => c[0] as i64,
                "<i2" => i16::from_le_bytes([c[0], c[1]]) as i64,
                "<u2" => u16::from_le_bytes([c[0], c[1]]) as i64,
                ">i2" => i16::from_be_bytes([c[0], c[1]]) as i64,
                ">u2" => u16::from_be_bytes([c[0], c[1]]) as i64,
                "<i4" => i32::from_le_bytes(c.try_into().unwrap()) as i64,
                "<u4" => u32::from_le_bytes(c.try_into().unwrap()) as i64,
                ">i4" => i32::from_be_bytes(c.try_into().unwrap()) as i64,
                ">u4" => u32::from_be_bytes(c.try_into().unwrap()) as i64,
                "<i8" => i64::from_le_bytes(c.try_into().unwrap()),
                "<u8" => i64::try_from(u64::from_le_bytes(c.try_into().unwrap()))
                    .context("u64 value overflows i64")?,
                ">i8" => i64::from_be_bytes(c.try_into().unwrap()),
                ">u8" => i64::try_from(u64::from_be_bytes(c.try_into().unwrap()))
                    .context("u64 value overflows i64")?,
                "<f4" => {
                    let f = f32::from_le_bytes(c.try_into().unwrap());
                    let r = f.round();
                    if (f - r).abs() > 1e-4 {
                        bail!("non-integer float32 value {f}");
                    }
                    r as i64
                }
                ">f4" => {
                    let f = f32::from_be_bytes(c.try_into().unwrap());
                    let r = f.round();
                    if (f - r).abs() > 1e-4 {
                        bail!("non-integer float32 value {f}");
                    }
                    r as i64
                }
                "<f8" => {
                    let f = f64::from_le_bytes(c.try_into().unwrap());
                    let r = f.round();
                    if (f - r).abs() > 1e-6 {
                        bail!("non-integer float64 value {f}");
                    }
                    r as i64
                }
                ">f8" => {
                    let f = f64::from_be_bytes(c.try_into().unwrap());
                    let r = f.round();
                    if (f - r).abs() > 1e-6 {
                        bail!("non-integer float64 value {f}");
                    }
                    r as i64
                }
                other => bail!("unsupported numeric dtype {other:?}"),
            };
            vals.push(v);
        }
        let data = if fortran_order && shape.len() > 1 {
            let nd = shape.len();
            let mut f_strides = vec![1usize; nd];
            for d in 1..nd {
                f_strides[d] = f_strides[d - 1] * shape[d - 1];
            }
            let mut c_out = vec![0i64; count];
            let mut idx = vec![0usize; nd];
            for slot in &mut c_out {
                let mut fi = 0usize;
                for d in 0..nd {
                    fi += idx[d] * f_strides[d];
                }
                *slot = vals[fi];
                for d in (0..nd).rev() {
                    idx[d] += 1;
                    if idx[d] < shape[d] {
                        break;
                    }
                    idx[d] = 0;
                }
            }
            c_out
        } else {
            vals
        };
        Ok(Self { shape, data })
    }

    fn as_2d_rows(&self) -> Result<Vec<Vec<i64>>> {
        let shape: Vec<usize> = self
            .shape
            .iter()
            .copied()
            .filter(|&d| d != 1)
            .collect();
        if shape.len() != 2 {
            bail!("expected 2D matrix (after squeezing unit dims), got shape {:?}", self.shape);
        }
        let (rows, cols) = (shape[0], shape[1]);
        Ok((0..rows)
            .map(|r| self.data[r * cols..(r + 1) * cols].to_vec())
            .collect())
    }
}

/// Extracted triple of signed-integer matrices `(U, V, W)` before Brent orientation canonicalization.
#[derive(Clone, Debug)]
pub struct RawFactorTriple {
    pub label: String,
    pub u: Vec<Vec<i64>>,
    pub v: Vec<Vec<i64>>,
    pub w: Vec<Vec<i64>>,
}

/// Canonical verified factorization written in `recta` convention:
/// `L: rank x (m*k)`, `R: rank x (k*n)`, `P: (m*n) x rank`.
#[derive(Clone, Debug)]
pub struct VerifiedExport {
    pub label: String,
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub rank: usize,
    pub ring: RingKind,
    pub c_order: COrder,
    pub l: SmsMatrix,
    pub r: SmsMatrix,
    pub p: SmsMatrix,
    pub nnz: usize,
    pub pairs: [usize; 3],
    pub deps3: [usize; 3],
}

// ---------------------------------------------------------------------------
// Minimal pure-Rust Python pickle VM (specifically for NumPy object arrays)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum PkVal {
    Mark,
    None,
    Bool(bool),
    Int(i64),
    Str(String),
    Bytes(Vec<u8>),
    Tuple(Vec<PkVal>),
    List(Vec<PkVal>),
    Dict(Vec<(PkVal, PkVal)>),
    Global(String, String),
    DType(String),
    NdArray {
        shape: Vec<usize>,
        descr: String,
        fortran: bool,
        raw: Vec<u8>,
        items: Vec<PkVal>,
    },
    EmptyHolder,
}

impl PkVal {
    fn as_usize(&self) -> Result<usize> {
        match self {
            PkVal::Int(v) if *v >= 0 => Ok(*v as usize),
            other => bail!("pickle: expected non-negative int, got {other:?}"),
        }
    }
    fn as_str(&self) -> Result<&str> {
        match self {
            PkVal::Str(s) => Ok(s.as_str()),
            other => bail!("pickle: expected str, got {other:?}"),
        }
    }
}

fn read_line(data: &[u8], pos: &mut usize) -> Result<String> {
    let start = *pos;
    while *pos < data.len() && data[*pos] != b'\n' {
        *pos += 1;
    }
    if *pos >= data.len() {
        bail!("pickle: unexpected EOF reading line");
    }
    let s = std::str::from_utf8(&data[start..*pos])
        .context("pickle: non-UTF8 line")?
        .to_string();
    *pos += 1;
    Ok(s)
}

fn read_exact<'a>(data: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8]> {
    let end = pos.checked_add(n).context("pickle: length overflow")?;
    if end > data.len() {
        bail!("pickle: unexpected EOF ({end} > {})", data.len());
    }
    let s = &data[*pos..end];
    *pos = end;
    Ok(s)
}

fn pop_mark(stack: &mut Vec<PkVal>) -> Result<Vec<PkVal>> {
    let idx = stack
        .iter()
        .rposition(|v| matches!(v, PkVal::Mark))
        .context("pickle: MARK not found on stack")?;
    let items = stack.split_off(idx + 1);
    stack.pop(); // pop Mark
    Ok(items)
}

fn exec_reduce(func: PkVal, args: Vec<PkVal>) -> Result<PkVal> {
    match func {
        PkVal::Global(module, name) => {
            if name == "_reconstruct" && module.contains("numpy") {
                Ok(PkVal::NdArray {
                    shape: Vec::new(),
                    descr: String::new(),
                    fortran: false,
                    raw: Vec::new(),
                    items: Vec::new(),
                })
            } else if name == "dtype" && module.contains("numpy") {
                let raw_dt = args.first().context("numpy.dtype missing arg")?.as_str()?;
                Ok(PkVal::DType(raw_dt.to_string()))
            } else if name == "encode" {
                Ok(args.into_iter().next().unwrap_or(PkVal::Bytes(Vec::new())))
            } else {
                bail!("pickle: unsupported GLOBAL {module}.{name} in REDUCE");
            }
        }
        other => bail!("pickle: unsupported callable {other:?} in REDUCE"),
    }
}

fn exec_build(obj: &mut PkVal, state: PkVal) -> Result<()> {
    match obj {
        PkVal::NdArray { shape, descr, fortran, raw, items } => {
            if let PkVal::Tuple(fields) = state {
                if fields.len() >= 5 {
                    if let PkVal::Tuple(sh) = &fields[1] {
                        *shape = sh.iter().map(|v| v.as_usize()).collect::<Result<Vec<_>>>()?;
                    }
                    let endian = if let PkVal::DType(dt) = &fields[2] {
                        dt.clone()
                    } else {
                        bail!("pickle: expected dtype in ndarray state[2], got {:?}", fields[2]);
                    };
                    *fortran = matches!(&fields[3], PkVal::Bool(true));
                    // endianness stored in state[2] BUILD if present, normalize simple dtype strings.
                    *descr = endian;
                    match &fields[4] {
                        PkVal::Bytes(b) => *raw = b.clone(),
                        PkVal::List(ls) => *items = ls.clone(),
                        PkVal::Str(s) => *raw = s.bytes().collect(),
                        other => bail!("pickle: unexpected ndarray data field {other:?}"),
                    }
                }
            }
            Ok(())
        }
        PkVal::DType(dt) => {
            if let PkVal::Tuple(fields) = state {
                let byteorder = fields.get(1).and_then(|v| match v {
                    PkVal::Str(s) => Some(s.as_str()),
                    _ => None,
                });
                if let Some(bo) = byteorder {
                    let base = dt.trim_start_matches(['<', '>', '|', '=']);
                    let prefix = match bo {
                        "<" | ">" | "|" => bo,
                        _ => "<",
                    };
                    *dt = format!("{prefix}{base}");
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Decode a NumPy pickled `descr: '|O'` array containing 3 `ndarray`s `[U, V, W]`.
fn parse_pickled_triple_npy(data: &[u8]) -> Result<Vec<I64Matrix>> {
    let mut pos = 0usize;
    let mut stack: Vec<PkVal> = Vec::new();
    let mut memo: HashMap<u32, PkVal> = HashMap::new();
    let mut next_memo: u32 = 0;

    loop {
        if pos >= data.len() {
            bail!("pickle: unexpected EOF without STOP");
        }
        let op = data[pos];
        pos += 1;
        match op {
            0x80 => {
                let _proto = read_exact(data, &mut pos, 1)?[0];
            }
            0x95 => {
                // FRAME (protocol 4+): skip 8-byte frame length
                let _ = read_exact(data, &mut pos, 8)?;
            }
            b'(' => stack.push(PkVal::Mark),
            b'N' => stack.push(PkVal::None),
            0x88 => stack.push(PkVal::Bool(true)),
            0x89 => stack.push(PkVal::Bool(false)),
            b'K' => {
                let b = read_exact(data, &mut pos, 1)?[0];
                stack.push(PkVal::Int(b as i64));
            }
            b'M' => {
                let b = read_exact(data, &mut pos, 2)?;
                stack.push(PkVal::Int(u16::from_le_bytes([b[0], b[1]]) as i64));
            }
            b'J' => {
                let b = read_exact(data, &mut pos, 4)?;
                stack.push(PkVal::Int(i32::from_le_bytes(b.try_into().unwrap()) as i64));
            }
            b'c' => {
                let module = read_line(data, &mut pos)?;
                let name = read_line(data, &mut pos)?;
                stack.push(PkVal::Global(module, name));
            }
            0x93 => {
                // STACK_GLOBAL
                let name = stack.pop().context("STACK_GLOBAL name")?.as_str()?.to_string();
                let module = stack.pop().context("STACK_GLOBAL module")?.as_str()?.to_string();
                stack.push(PkVal::Global(module, name));
            }
            b'q' => {
                let k = read_exact(data, &mut pos, 1)?[0] as u32;
                let v = stack.last().cloned().context("BINPUT empty stack")?;
                memo.insert(k, v);
                next_memo = next_memo.max(k + 1);
            }
            b'r' => {
                let b = read_exact(data, &mut pos, 4)?;
                let k = u32::from_le_bytes(b.try_into().unwrap());
                let v = stack.last().cloned().context("LONG_BINPUT empty stack")?;
                memo.insert(k, v);
                next_memo = next_memo.max(k + 1);
            }
            0x94 => {
                // MEMOIZE
                let v = stack.last().cloned().context("MEMOIZE empty stack")?;
                memo.insert(next_memo, v);
                next_memo += 1;
            }
            b'h' => {
                let k = read_exact(data, &mut pos, 1)?[0] as u32;
                let v = memo.get(&k).cloned().with_context(|| format!("BINGET missing memo {k}"))?;
                stack.push(v);
            }
            b'j' => {
                let b = read_exact(data, &mut pos, 4)?;
                let k = u32::from_le_bytes(b.try_into().unwrap());
                let v = memo.get(&k).cloned().with_context(|| format!("LONG_BINGET missing memo {k}"))?;
                stack.push(v);
            }
            b')' => stack.push(PkVal::Tuple(Vec::new())),
            b't' => {
                let items = pop_mark(&mut stack)?;
                stack.push(PkVal::Tuple(items));
            }
            0x85 => {
                let a = stack.pop().context("TUPLE1")?;
                stack.push(PkVal::Tuple(vec![a]));
            }
            0x86 => {
                let b = stack.pop().context("TUPLE2 b")?;
                let a = stack.pop().context("TUPLE2 a")?;
                stack.push(PkVal::Tuple(vec![a, b]));
            }
            0x87 => {
                let c = stack.pop().context("TUPLE3 c")?;
                let b = stack.pop().context("TUPLE3 b")?;
                let a = stack.pop().context("TUPLE3 a")?;
                stack.push(PkVal::Tuple(vec![a, b, c]));
            }
            b']' => stack.push(PkVal::List(Vec::new())),
            b'l' => {
                let items = pop_mark(&mut stack)?;
                stack.push(PkVal::List(items));
            }
            b'a' => {
                let item = stack.pop().context("APPEND item")?;
                if let Some(PkVal::List(ls)) = stack.last_mut() {
                    ls.push(item);
                } else {
                    bail!("pickle: APPEND target is not a list");
                }
            }
            b'e' => {
                let items = pop_mark(&mut stack)?;
                if let Some(PkVal::List(ls)) = stack.last_mut() {
                    ls.extend(items);
                } else {
                    bail!("pickle: APPENDS target is not a list");
                }
            }
            b'}' => stack.push(PkVal::Dict(Vec::new())),
            b's' => {
                let v = stack.pop().context("SETITEM val")?;
                let k = stack.pop().context("SETITEM key")?;
                if let Some(PkVal::Dict(d)) = stack.last_mut() {
                    d.push((k, v));
                }
            }
            b'X' => {
                let b = read_exact(data, &mut pos, 4)?;
                let len = u32::from_le_bytes(b.try_into().unwrap()) as usize;
                let s = std::str::from_utf8(read_exact(data, &mut pos, len)?)
                    .context("BINUNICODE utf8")?
                    .to_string();
                stack.push(PkVal::Str(s));
            }
            0x8c => {
                let len = read_exact(data, &mut pos, 1)?[0] as usize;
                let s = std::str::from_utf8(read_exact(data, &mut pos, len)?)
                    .context("SHORT_BINUNICODE utf8")?
                    .to_string();
                stack.push(PkVal::Str(s));
            }
            0x8d => {
                let b = read_exact(data, &mut pos, 8)?;
                let len = u64::from_le_bytes(b.try_into().unwrap()) as usize;
                let s = std::str::from_utf8(read_exact(data, &mut pos, len)?)
                    .context("BINUNICODE8 utf8")?
                    .to_string();
                stack.push(PkVal::Str(s));
            }
            b'C' => {
                let len = read_exact(data, &mut pos, 1)?[0] as usize;
                let bytes = read_exact(data, &mut pos, len)?.to_vec();
                stack.push(PkVal::Bytes(bytes));
            }
            b'B' => {
                let b = read_exact(data, &mut pos, 4)?;
                let len = u32::from_le_bytes(b.try_into().unwrap()) as usize;
                let bytes = read_exact(data, &mut pos, len)?.to_vec();
                stack.push(PkVal::Bytes(bytes));
            }
            0x8e => {
                let b = read_exact(data, &mut pos, 8)?;
                let len = u64::from_le_bytes(b.try_into().unwrap()) as usize;
                let bytes = read_exact(data, &mut pos, len)?.to_vec();
                stack.push(PkVal::Bytes(bytes));
            }
            b'R' => {
                let args = match stack.pop().context("REDUCE args")? {
                    PkVal::Tuple(t) => t,
                    _ => bail!("pickle: REDUCE args not tuple"),
                };
                let func = stack.pop().context("REDUCE func")?;
                stack.push(exec_reduce(func, args)?);
            }
            b'b' => {
                let state = stack.pop().context("BUILD state")?;
                let top = stack.last_mut().context("BUILD target")?;
                exec_build(top, state)?;
            }
            b'.' => break,
            other => bail!("pickle: unsupported opcode 0x{other:02x} at offset {}", pos - 1),
        }
    }

    let root = stack.pop().unwrap_or(PkVal::EmptyHolder);
    let items = match root {
        PkVal::NdArray { items, .. } if items.len() == 3 => items,
        PkVal::List(ls) if ls.len() == 3 => ls,
        PkVal::Tuple(ts) if ts.len() == 3 => ts,
        other => bail!("expected 3-element object array of ndarrays, got {other:?}"),
    };
    let mut mats = Vec::with_capacity(3);
    for (idx, it) in items.into_iter().enumerate() {
        match it {
            PkVal::NdArray { shape, descr, fortran, raw, .. } => {
                let m = I64Matrix::from_raw_bytes(&descr, fortran, shape, &raw)
                    .with_context(|| format!("failed to decode pickled factor {idx}"))?;
                mats.push(m);
            }
            other => bail!("pickled entry {idx} is not an ndarray: {other:?}"),
        }
    }
    Ok(mats)
}

/// Extract selected factorization triples (exact signed `i64`) from a `.npy` file.
pub fn extract_raw_triples_from_npy(path: &Path, indices: &[usize]) -> Result<Vec<RawFactorTriple>> {
    let bytes = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    let hdr = parse_npy_header(&bytes)?;
    let payload = &bytes[hdr.data_offset..];

    if hdr.descr == "|O" {
        let mats = parse_pickled_triple_npy(payload)?;
        let u = mats[0].as_2d_rows()?;
        let v = mats[1].as_2d_rows()?;
        let w = mats[2].as_2d_rows()?;
        return Ok(vec![RawFactorTriple {
            label: "0".to_string(),
            u,
            v,
            w,
        }]);
    }

    let full = I64Matrix::from_raw_bytes(&hdr.descr, hdr.fortran_order, hdr.shape.clone(), payload)?;
    match full.shape.as_slice() {
        // AlphaTensor catalog format: (N, R, 3, D)
        [n_items, rank, 3, dim] => {
            let sel: Vec<usize> = if indices.is_empty() {
                (0..*n_items).collect()
            } else {
                indices.to_vec()
            };
            let mut out = Vec::with_capacity(sel.len());
            for idx in sel {
                if idx >= *n_items {
                    bail!("index {idx} out of range (N={n_items}) in {}", path.display());
                }
                let mut u = vec![vec![0i64; *dim]; *rank];
                let mut v = vec![vec![0i64; *dim]; *rank];
                let mut w = vec![vec![0i64; *dim]; *rank];
                let base = idx * rank * 3 * dim;
                for r in 0..*rank {
                    let rb = base + r * 3 * dim;
                    u[r].copy_from_slice(&full.data[rb..rb + dim]);
                    v[r].copy_from_slice(&full.data[rb + dim..rb + 2 * dim]);
                    w[r].copy_from_slice(&full.data[rb + 2 * dim..rb + 3 * dim]);
                }
                // Transpose each factor from (rank, dim) -> (dim, rank) so both formats match.
                out.push(RawFactorTriple {
                    label: format!("idx{idx}"),
                    u: transpose_i64(&u),
                    v: transpose_i64(&v),
                    w: transpose_i64(&w),
                });
            }
            Ok(out)
        }
        // AlphaTensor single-scheme format: (3, D, R)
        [3, dim, rank] => {
            let stride = dim * rank;
            let read_mat = |off: usize| -> Vec<Vec<i64>> {
                (0..*dim)
                    .map(|r| full.data[off + r * rank..off + (r + 1) * rank].to_vec())
                    .collect()
            };
            Ok(vec![RawFactorTriple {
                label: "0".to_string(),
                u: read_mat(0),
                v: read_mat(stride),
                w: read_mat(2 * stride),
            }])
        }
        other => bail!("unsupported .npy shape {other:?} in {}", path.display()),
    }
}

fn transpose_i64(m: &[Vec<i64>]) -> Vec<Vec<i64>> {
    if m.is_empty() {
        return Vec::new();
    }
    let rows = m.len();
    let cols = m[0].len();
    let mut out = vec![vec![0i64; rows]; cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c][r] = m[r][c];
        }
    }
    out
}

pub(crate) fn f2_vec_invariants(rows: &[u64]) -> (usize, usize) {
    let mut seen = std::collections::HashSet::new();
    let mut uniq_nz = 0usize;
    for &v in rows {
        if v != 0 && seen.insert(v) {
            uniq_nz += 1;
        }
    }
    let pairs = rows.len().saturating_sub(uniq_nz);
    let mut by_val: HashMap<u64, usize> = HashMap::new();
    for (i, &v) in rows.iter().enumerate() {
        if v != 0 {
            by_val.entry(v).or_insert(i);
        }
    }
    let mut deps3 = 0usize;
    for i in 0..rows.len() {
        for j in (i + 1)..rows.len() {
            let x = rows[i] ^ rows[j];
            if x == 0 {
                continue;
            }
            for &rk in rows.iter().skip(j + 1) {
                if rk == x {
                    deps3 += 1;
                }
            }
        }
    }
    (pairs, deps3)
}

fn rows_to_f2_sms(rows: &[Vec<i64>]) -> SmsMatrix {
    let cols = rows.first().map_or(0, Vec::len);
    let bits: Vec<u64> = rows
        .iter()
        .map(|row| {
            let mut m = 0u64;
            for (c, &v) in row.iter().enumerate() {
                if v.rem_euclid(2) != 0 {
                    m |= 1u64 << c;
                }
            }
            m
        })
        .collect();
    SmsMatrix::from_f2_rows(cols, &bits)
}

/// Auto-orient `(u, v, w)` into canonical `recta` `(L, R, P)` and verify exact Brent over `ring`.
pub fn orient_and_verify_triple(
    raw: &RawFactorTriple,
    m: usize,
    k: usize,
    n: usize,
    ring: RingKind,
) -> Result<VerifiedExport> {
    let mk = m * k;
    let kn = k * n;
    let mn = m * n;
    let (u_rows, v_rows, w_rows) = (&raw.u, &raw.v, &raw.w);
    let rank = u_rows.get(0).map_or(0, Vec::len);
    if u_rows.len() != mk || v_rows.len() != kn || w_rows.len() != mn {
        bail!(
            "triple {:?} shape mismatch for <{m},{k},{n}>: got ({},{},{}), want ({mk},{kn},{mn})",
            raw.label,
            u_rows.len(),
            v_rows.len(),
            w_rows.len()
        );
    }

    // Try W as-is (mn x rank) and W^T (rank x mn) transposed?
    // Wait: AlphaTensor stores W either directly as P (mn x rank) OR with C in col-major order
    // (which verify_brent_q/f2 auto-detects!). Also try permuting rows of A/B/C by transpose if needed.
    let transpose_sq_idx = |d_rows: usize, d_cols: usize, mat: &[Vec<i64>]| -> Vec<Vec<i64>> {
        let mut out = vec![vec![0i64; mat[0].len()]; mat.len()];
        for r in 0..d_rows {
            for c in 0..d_cols {
                out[c * d_rows + r] = mat[r * d_cols + c].clone();
            }
        }
        out
    };

    let mut w_candidates: Vec<(String, Vec<Vec<i64>>)> = vec![("direct".into(), w_rows.clone())];
    if m == n {
        w_candidates.push(("W_mat_transpose".into(), transpose_sq_idx(m, n, w_rows)));
    }
    let l_candidates: Vec<Vec<Vec<i64>>> = if m == k {
        vec![u_rows.clone(), transpose_sq_idx(m, k, u_rows)]
    } else {
        vec![u_rows.clone()]
    };
    let r_candidates: Vec<Vec<Vec<i64>>> = if k == n {
        vec![v_rows.clone(), transpose_sq_idx(k, n, v_rows)]
    } else {
        vec![v_rows.clone()]
    };

    // In `recta`, L is (rank x mk), R is (rank x kn), P is (mn x rank).
    for lc in &l_candidates {
        let l_t = transpose_i64(lc);
        for rc in &r_candidates {
            let r_t = transpose_i64(rc);
            for (_, wc) in &w_candidates {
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
                            pairs: [0, 0, 0],
                            deps3: [0, 0, 0],
                        });
                    }
                }
            }
        }
    }

    // Rectangular fallback: W might already match with A/B transposed as C = (A B) vs (B^T A^T)^T.
    // Try W_mat_transpose even if m != n (mapping (i,j) <-> (j,i) via m*n) — no, handle via transpose_sq_idx above.
    // For rectangular tensors where AlphaTensor uses col-major A or B or C, check row-col swaps explicitly:
    let swap_dims = |rows: usize, cols: usize, mat: &[Vec<i64>]| -> Vec<Vec<i64>> {
        let mut out = vec![vec![0i64; mat[0].len()]; mat.len()];
        for r in 0..rows {
            for c in 0..cols {
                out[c * rows + r] = mat[r * cols + c].clone();
            }
        }
        out
    };
    let u_sw = swap_dims(m, k, u_rows);
    let v_sw = swap_dims(k, n, v_rows);
    let w_sw = swap_dims(m, n, w_rows);
    for lc in [u_rows, &u_sw] {
        let l_t = transpose_i64(lc);
        for rc in [v_rows, &v_sw] {
            let r_t = transpose_i64(rc);
            for wc in [w_rows, &w_sw] {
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
                            pairs: [0, 0, 0],
                            deps3: [0, 0, 0],
                        });
                    }
                }
            }
        }
    }

    bail!(
        "Brent verification FAILED for {:?} over {ring} (<{m},{k},{n}:{rank}>)",
        raw.label
    )
}

/// Write a verified export triple to `<out_dir>/<stem>_{L,R,P}.sms`.
pub fn write_verified_export(exp: &VerifiedExport, out_dir: &Path, stem: &str) -> Result<()> {
    fs::create_dir_all(out_dir)?;
    exp.l.write_sms(&out_dir.join(format!("{stem}_L.sms")))?;
    exp.r.write_sms(&out_dir.join(format!("{stem}_R.sms")))?;
    exp.p.write_sms(&out_dir.join(format!("{stem}_P.sms")))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_npy_v1_i64(shape: &[usize], data: &[i64]) -> Vec<u8> {
        let shape_s = if shape.len() == 1 {
            format!("({},)", shape[0])
        } else {
            format!(
                "({})",
                shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", ")
            )
        };
        let mut hdr = format!(
            "{{'descr': '<i8', 'fortran_order': False, 'shape': {shape_s}, }}"
        );
        while (10 + hdr.len() + 1) % 64 != 0 {
            hdr.push(' ');
        }
        hdr.push('\n');
        let mut out = Vec::with_capacity(10 + hdr.len() + data.len() * 8);
        out.extend_from_slice(b"\x93NUMPY\x01\x00");
        out.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
        out.extend_from_slice(hdr.as_bytes());
        for &v in data {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn export_npy_strassen_3d_q_and_f2() {
        // Strassen 2x2x2 as (3, 4, 7) signed integer array.
        let u = [
            1, 0, 1, 0, 1, -1, 0,
            0, 0, 0, 0, 1, 0, 1,
            0, 1, 0, 0, 0, 1, 0,
            1, 1, 0, 1, 0, 0, -1,
        ];
        let v = [
            1, 1, 0, -1, 0, 1, 0,
            0, 0, 1, 0, 0, 1, 0,
            0, 0, 0, 1, 0, 0, 1,
            1, 0, -1, 0, 1, 0, 1,
        ];
        let w = [
            1, 0, 0, 1, -1, 0, 1,
            0, 0, 1, 0, 1, 0, 0,
            0, 1, 0, 1, 0, 0, 0,
            1, -1, 1, 0, 0, 1, 0,
        ];
        let mut flat = Vec::with_capacity(3 * 4 * 7);
        flat.extend_from_slice(&u);
        flat.extend_from_slice(&v);
        flat.extend_from_slice(&w);
        let bytes = make_npy_v1_i64(&[3, 4, 7], &flat);
        let dir = std::env::temp_dir().join(format!(
            "recta-export-npy-test-{}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        let p = dir.join("strassen.npy");
        fs::write(&p, bytes).unwrap();

        let raws = extract_raw_triples_from_npy(&p, &[]).unwrap();
        assert_eq!(raws.len(), 1);
        let exp_q = orient_and_verify_triple(&raws[0], 2, 2, 2, RingKind::Q).unwrap();
        assert_eq!(exp_q.rank, 7);
        assert_eq!(exp_q.l.rows, 7);
        assert_eq!(exp_q.p.rows, 4);
        let exp_f2 = orient_and_verify_triple(&raws[0], 2, 2, 2, RingKind::F2).unwrap();
        assert_eq!(exp_f2.rank, 7);

        let _ = fs::remove_dir_all(&dir);
    }
}
