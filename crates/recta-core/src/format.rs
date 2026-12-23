//! PLinOpt `.sms` and `.slp` format parsers, writers, exact AST symbolic evaluators,
//! strict operation accounting, and exact Brent tensor verification.

use crate::algebra::{
    BigRat, BigUint, RingKind, gcd_u128, lcm_u128, mod_add_u64, mod_mul_u64, mod_sub_u64,
};
use anyhow::{Context, Result, bail};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::Path;

/// Strict operation counts for a linear straight-line program.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlpStats {
    /// Binary `+` and `-` operations.
    pub add_sub: usize,
    /// Power-of-two scalings (`2^k * x` or `x / 2^k` with `k != 0`).
    pub shifts: usize,
    /// Non-power-of-two scalar multiplications or divisions.
    pub scalings: usize,
    /// Explicit unary negations (`-x`, `-1 * x`, `x / -1`).
    pub unary_neg: usize,
}

impl SlpStats {
    #[inline]
    pub fn total(&self) -> usize {
        self.add_sub + self.shifts + self.scalings + self.unary_neg
    }

    #[inline]
    pub fn mult_like(&self) -> usize {
        self.shifts + self.scalings
    }

    #[inline]
    pub fn add_all(&mut self, other: Self) {
        self.add_sub += other.add_sub;
        self.shifts += other.shifts;
        self.scalings += other.scalings;
        self.unary_neg += other.unary_neg;
    }
}

/// Row-major dense matrix over exact rationals (`BigRat`), compatible with PLinOpt `.sms`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SmsMatrix {
    pub rows: usize,
    pub cols: usize,
    pub kind: char,
    pub data: Vec<BigRat>,
}

impl SmsMatrix {
    pub fn zeros(rows: usize, cols: usize, kind: char) -> Self {
        Self { rows, cols, kind, data: vec![BigRat::zero(); rows * cols] }
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        Self::parse(&text)
    }

    pub fn parse(text: &str) -> Result<Self> {
        let mut lines = text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'));
        let hdr = lines.next().context("empty .sms file")?;
        let parts: Vec<&str> = hdr.split_whitespace().collect();
        if parts.len() < 3 {
            bail!("invalid .sms header: {hdr:?}");
        }
        let rows: usize = parts[0].parse().context("invalid .sms rows")?;
        let cols: usize = parts[1].parse().context("invalid .sms cols")?;
        let kind = parts[2].chars().next().context("empty .sms kind")?;
        if rows == 0 || cols == 0 {
            bail!("zero dimension in .sms header: {rows}x{cols}");
        }
        if rows.saturating_mul(cols) > crate::backend::KernelBounds::DENSE_MATRIX_MAX_ENTRIES {
            bail!(
                ".sms matrix {rows}x{cols} exceeds dense limit ({} entries)",
                crate::backend::KernelBounds::DENSE_MATRIX_MAX_ENTRIES
            );
        }
        let mut data = vec![BigRat::zero(); rows * cols];
        for line in lines {
            let tok: Vec<&str> = line.split_whitespace().collect();
            if tok.len() < 3 {
                bail!("invalid .sms entry: {line:?}");
            }
            let r: usize = tok[0].parse().context("invalid .sms row index")?;
            let c: usize = tok[1].parse().context("invalid .sms col index")?;
            if r == 0 && c == 0 {
                break;
            }
            if r == 0 || r > rows || c == 0 || c > cols {
                bail!(".sms index out of range: ({r},{c}) for {rows}x{cols}");
            }
            let val = BigRat::parse(tok[2])
                .with_context(|| format!("invalid .sms value {:?}", tok[2]))?;
            data[(r - 1) * cols + (c - 1)] = val;
        }
        Ok(Self { rows, cols, kind, data })
    }

    #[inline]
    pub fn at(&self, r: usize, c: usize) -> &BigRat {
        &self.data[r * self.cols + c]
    }

    #[inline]
    pub fn row_slice(&self, r: usize) -> &[BigRat] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    pub fn nnz(&self) -> usize {
        self.data.iter().filter(|x| !x.is_zero()).count()
    }

    pub fn is_dyadic(&self) -> bool {
        self.data.iter().all(|v| {
            if v.is_zero() || v.den.is_one() {
                return true;
            }
            v.den.to_u128().is_some_and(u128::is_power_of_two)
        })
    }

    pub fn is_integer(&self) -> bool {
        self.data.iter().all(|v| v.is_zero() || v.den.is_one())
    }

    pub fn transpose(&self) -> Self {
        let mut data = vec![BigRat::zero(); self.rows * self.cols];
        for r in 0..self.rows {
            for c in 0..self.cols {
                data[c * self.rows + r] = self.at(r, c).clone();
            }
        }
        Self { rows: self.cols, cols: self.rows, kind: self.kind, data }
    }

    pub fn mul_exact(&self, rhs: &Self) -> Result<Self> {
        if self.cols != rhs.rows {
            bail!(
                "matrix multiply dim mismatch: {}x{} * {}x{}",
                self.rows,
                self.cols,
                rhs.rows,
                rhs.cols
            );
        }
        let mut out = Self::zeros(self.rows, rhs.cols, 'Q');
        for i in 0..self.rows {
            for t in 0..self.cols {
                let a = self.at(i, t);
                if a.is_zero() {
                    continue;
                }
                for j in 0..rhs.cols {
                    let b = rhs.at(t, j);
                    if b.is_zero() {
                        continue;
                    }
                    let idx = i * rhs.cols + j;
                    out.data[idx] = out.data[idx].add(&a.mul(b));
                }
            }
        }
        Ok(out)
    }

    pub fn to_f2_rows(&self) -> Result<Vec<u64>> {
        if self.cols > 64 {
            bail!("F2 u64 row bitmask requires cols <= 64, got {}", self.cols);
        }
        let mut out = vec![0u64; self.rows];
        for r in 0..self.rows {
            let mut mask = 0u64;
            for c in 0..self.cols {
                let v = self.at(r, c);
                let i = v.to_mod_p(2).with_context(|| {
                    format!("entry ({},{}) cannot be reduced mod 2", r + 1, c + 1)
                })?;
                if i == 1 {
                    mask |= 1u64 << c;
                }
            }
            out[r] = mask;
        }
        Ok(out)
    }

    /// General F2 row bit-vectors supporting arbitrary number of columns (`Vec<u64>` words).
    pub fn to_f2_wide_rows(&self) -> Result<Vec<Vec<u64>>> {
        let words = self.cols.div_ceil(64);
        let mut out = vec![vec![0u64; words]; self.rows];
        for r in 0..self.rows {
            for c in 0..self.cols {
                let v = self.at(r, c).to_mod_p(2).with_context(|| {
                    format!("entry ({},{}) cannot be reduced mod 2", r + 1, c + 1)
                })?;
                if v == 1 {
                    out[r][c / 64] |= 1u64 << (c % 64);
                }
            }
        }
        Ok(out)
    }

    pub fn to_fp_rows(&self, p: u64) -> Result<Vec<Vec<u64>>> {
        let mut out = vec![vec![0u64; self.cols]; self.rows];
        for r in 0..self.rows {
            for c in 0..self.cols {
                out[r][c] = self.at(r, c).to_mod_p(p).with_context(|| {
                    format!("entry ({},{}) denominator not invertible mod {p}", r + 1, c + 1)
                })?;
            }
        }
        Ok(out)
    }

    pub fn from_f2_rows(cols: usize, rows_bits: &[u64]) -> Self {
        let rows = rows_bits.len();
        let mut data = vec![BigRat::zero(); rows * cols];
        for (r, &mask) in rows_bits.iter().enumerate() {
            for c in 0..cols {
                if (mask >> c) & 1 == 1 {
                    data[r * cols + c] = BigRat::one();
                }
            }
        }
        Self { rows, cols, kind: 'M', data }
    }

    pub fn from_i64_rows(rows_data: &[Vec<i64>]) -> Self {
        let rows = rows_data.len();
        let cols = rows_data.first().map_or(0, Vec::len);
        let mut data = vec![BigRat::zero(); rows * cols];
        for (r, row) in rows_data.iter().enumerate() {
            for (c, &v) in row.iter().enumerate() {
                if v != 0 {
                    data[r * cols + c] = BigRat::from_i64(v);
                }
            }
        }
        Self { rows, cols, kind: 'Q', data }
    }

    /// Factor out a per-row exact rational scalar `row_scales[r]` such that
    /// `M[r, c] == row_scales[r] * int_rows[r][c]` with primitive integer rows.
    /// Works for ALL rationals including non-dyadic denominators like `1/3`, `1/6`, `1/90`.
    pub fn to_scaled_int_rows(&self) -> Result<(Vec<Vec<i64>>, Vec<BigRat>)> {
        let mut rows = Vec::with_capacity(self.rows);
        let mut scales = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            let mut lcm_den = 1u128;
            let mut any_nz = false;
            for c in 0..self.cols {
                let v = self.at(r, c);
                if v.is_zero() {
                    continue;
                }
                any_nz = true;
                let d = v.den.to_u128().context("denominator exceeds u128")?;
                lcm_den = lcm_u128(lcm_den, d).context("row denominator LCM overflow")?;
            }
            if !any_nz {
                rows.push(vec![0i64; self.cols]);
                scales.push(BigRat::zero());
                continue;
            }
            let mut raw = Vec::with_capacity(self.cols);
            let mut g_num = 0u128;
            for c in 0..self.cols {
                let v = self.at(r, c);
                if v.is_zero() {
                    raw.push(0i128);
                } else {
                    let n = v.num.to_u128().context("numerator exceeds u128")?;
                    let d = v.den.to_u128().context("denominator exceeds u128")?;
                    let mag = n
                        .checked_mul(lcm_den / d)
                        .context("scaled integer numerator overflow")?;
                    g_num = if g_num == 0 { mag } else { gcd_u128(g_num, mag) };
                    let s = if v.neg { -(mag as i128) } else { mag as i128 };
                    raw.push(s);
                }
            }
            let g_num = g_num.max(1);
            let mut irow = Vec::with_capacity(self.cols);
            for x in raw {
                let reduced = x / (g_num as i128);
                irow.push(i64::try_from(reduced).context("scaled row entry overflows i64")?);
            }
            let scale = BigRat::normalize(
                false,
                BigUint::from_u128(g_num),
                BigUint::from_u128(lcm_den),
            );
            rows.push(irow);
            scales.push(scale);
        }
        Ok((rows, scales))
    }

    /// Factor out a per-row power-of-two shift `2^{row_shifts[r]}` (requires dyadic entries).
    pub fn to_dyadic_int_rows(&self) -> Result<(Vec<Vec<i64>>, Vec<i32>)> {
        let mut rows = Vec::with_capacity(self.rows);
        let mut shifts = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            let mut max_pow = 0i32;
            for c in 0..self.cols {
                let v = self.at(r, c);
                if v.is_zero() {
                    continue;
                }
                let den = v.den.to_u128().context("denominator exceeds u128")?;
                if !den.is_power_of_two() {
                    bail!(
                        "entry ({},{}) denominator {den} is not a power of two",
                        r + 1,
                        c + 1
                    );
                }
                let p = den.trailing_zeros() as i32;
                if p > max_pow {
                    max_pow = p;
                }
            }
            let scale = 1i128 << max_pow;
            let mut irow = vec![0i64; self.cols];
            for c in 0..self.cols {
                let v = self.at(r, c);
                if !v.is_zero() {
                    let mag = v.num.to_u128().context("numerator exceeds u128")? as i128;
                    let den = v.den.to_u128().context("denominator exceeds u128")? as i128;
                    let num = if v.neg { -mag } else { mag };
                    let sv = num * (scale / den);
                    irow[c] = i64::try_from(sv).context("dyadic scaled entry overflows i64")?;
                }
            }
            rows.push(irow);
            shifts.push(-max_pow);
        }
        Ok((rows, shifts))
    }

    /// Global dyadic scale `M * 2^max_exp` (all rows share the same scale).
    pub fn to_dyadic_scaled_global(&self) -> Result<(Vec<Vec<i64>>, u32)> {
        let mut max_exp = 0u32;
        for val in &self.data {
            if val.is_zero() {
                continue;
            }
            let d = val.den.to_u128().context("denominator exceeds u128")?;
            if !d.is_power_of_two() {
                bail!("expected dyadic (power-of-two) denominator, got {d}");
            }
            let e = d.trailing_zeros();
            if e > max_exp {
                max_exp = e;
            }
        }
        let scale = 1i128 << max_exp;
        let mut rows = vec![vec![0i64; self.cols]; self.rows];
        for r in 0..self.rows {
            for c in 0..self.cols {
                let val = self.at(r, c);
                if val.is_zero() {
                    continue;
                }
                let n = val.num.to_u128().context("numerator exceeds u128")? as i128;
                let d = val.den.to_u128().context("denominator exceeds u128")? as i128;
                let sv = (n * (scale / d)) * if val.neg { -1 } else { 1 };
                rows[r][c] = i64::try_from(sv).context("scaled entry overflows i64")?;
            }
        }
        Ok((rows, max_exp))
    }

    pub fn format_sms(&self) -> String {
        let mut out = format!("{} {} {}\n", self.rows, self.cols, self.kind);
        for r in 0..self.rows {
            for c in 0..self.cols {
                let v = self.at(r, c);
                if !v.is_zero() {
                    out.push_str(&format!("{} {} {}\n", r + 1, c + 1, v.fmt_exact()));
                }
            }
        }
        out.push_str("0 0 0\n");
        out
    }

    pub fn write_sms(&self, path: &Path) -> Result<()> {
        write_atomic_text(path, &self.format_sms())
    }

    /// Count distinct nonzero rows (exact over F2) and canonical weight-1 rows.
    pub fn row_stats_f2(rows_bits: &[u64]) -> (usize, usize) {
        let mut uniq = HashSet::new();
        let mut canon = HashSet::new();
        for &m in rows_bits {
            if m == 0 {
                continue;
            }
            uniq.insert(m);
            if m.count_ones() == 1 {
                canon.insert(m);
            }
        }
        (uniq.len(), canon.len())
    }

    /// Count distinct nonzero rows (up to scalar multiple over Q) and canonical rows.
    pub fn row_stats_q(&self) -> (usize, usize) {
        let mut uniq: HashSet<Vec<BigRat>> = HashSet::new();
        let mut canon: HashSet<usize> = HashSet::new();
        for r in 0..self.rows {
            let row = self.row_slice(r);
            let Some(first) = row.iter().find(|x| !x.is_zero()) else {
                continue;
            };
            let inv = first.inv();
            let norm: Vec<BigRat> = row.iter().map(|x| x.mul(&inv)).collect();
            let nz: Vec<usize> = norm
                .iter()
                .enumerate()
                .filter_map(|(c, x)| if x.is_zero() { None } else { Some(c) })
                .collect();
            if nz.len() == 1 {
                canon.insert(nz[0]);
            }
            uniq.insert(norm);
        }
        (uniq.len(), canon.len())
    }
}

pub fn write_atomic_text(path: &Path, text: &str) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let tmp = path.with_extension(format!("tmp.{pid}.{stamp}"));
    let mut f = fs::OpenOptions::new().create_new(true).write(true).open(&tmp)?;
    let res = (|| -> Result<()> {
        f.write_all(text.as_bytes())?;
        f.sync_all()?;
        fs::rename(&tmp, path)?;
        Ok(())
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res
}

// ---------------------------------------------------------------------------
// Recursive-descent SLP parser & exact AST evaluators
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub enum Expr {
    Var(String),
    Const(BigRat),
    Neg(Box<Expr>),
    Bin(char, Box<Expr>, Box<Expr>),
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(s: &'a str) -> Self {
        Self { bytes: s.as_bytes(), pos: 0 }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_expr(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_term()?;
        while let Some(op) = self.peek() {
            if op == b'+' || op == b'-' {
                self.pos += 1;
                let rhs = self.parse_term()?;
                lhs = Expr::Bin(op as char, Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_unary()?;
        while let Some(op) = self.peek() {
            if op == b'*' || op == b'/' {
                self.pos += 1;
                let rhs = self.parse_unary()?;
                lhs = Expr::Bin(op as char, Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr> {
        match self.peek() {
            Some(b'+') => {
                self.pos += 1;
                self.parse_unary()
            }
            Some(b'-') => {
                self.pos += 1;
                let inner = self.parse_unary()?;
                Ok(Expr::Neg(Box::new(inner)))
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<Expr> {
        self.skip_ws();
        match self.bytes.get(self.pos).copied() {
            Some(b'(') => {
                self.pos += 1;
                let e = self.parse_expr()?;
                if self.peek() != Some(b')') {
                    bail!("missing ')' in SLP expression");
                }
                self.pos += 1;
                Ok(e)
            }
            Some(b) if b.is_ascii_digit() => {
                let start = self.pos;
                while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
                let s = std::str::from_utf8(&self.bytes[start..self.pos])?;
                Ok(Expr::Const(BigRat::parse(s)?))
            }
            Some(b) if b.is_ascii_alphabetic() || b == b'_' => {
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && (self.bytes[self.pos].is_ascii_alphanumeric() || self.bytes[self.pos] == b'_')
                {
                    self.pos += 1;
                }
                let name = std::str::from_utf8(&self.bytes[start..self.pos])?.to_string();
                Ok(Expr::Var(name))
            }
            other => bail!("unexpected token in SLP expression: {:?}", other.map(|x| x as char)),
        }
    }
}

/// Parse an SLP text into a list of `(lhs, expr)` statements, ignoring comments and blanks.
pub fn parse_slp_statements(text: &str) -> Result<Vec<(String, Expr)>> {
    let mut stmts = Vec::new();
    for raw_line in text.lines() {
        let stripped = raw_line.split('#').next().unwrap_or("").trim();
        if stripped.is_empty() {
            continue;
        }
        for raw in stripped.split(';') {
            let stmt = raw.trim();
            if stmt.is_empty() {
                continue;
            }
            let (lhs, rhs) = stmt
                .split_once(":=")
                .with_context(|| format!("missing ':=' in SLP statement {stmt:?}"))?;
            let lhs = lhs.trim();
            if lhs.is_empty() {
                bail!("empty LHS in SLP statement {stmt:?}");
            }
            let mut p = Parser::new(rhs);
            let expr = p.parse_expr()?;
            p.skip_ws();
            if p.pos != p.bytes.len() {
                bail!("trailing characters in SLP statement: {stmt:?}");
            }
            stmts.push((lhs.to_string(), expr));
        }
    }
    Ok(stmts)
}

fn account_scalar(c: &BigRat, stats: &mut SlpStats) {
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

fn eval_q(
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
            if let Expr::Const(_) = inner.as_ref() {
                bail!("bare constant negation not supported in linear SLP");
            }
            let v = eval_q(inner, env, n_in, stats)?;
            stats.unary_neg += 1;
            Ok(v.into_iter().map(|x| x.neg()).collect())
        }
        Expr::Bin(op, lhs, rhs) => match op {
            '+' | '-' => {
                let l = eval_q(lhs, env, n_in, stats)?;
                let r = eval_q(rhs, env, n_in, stats)?;
                stats.add_sub += 1;
                Ok((0..n_in)
                    .map(|i| if *op == '+' { l[i].add(&r[i]) } else { l[i].sub(&r[i]) })
                    .collect())
            }
            '*' => {
                let (c, vec_e) = extract_scalar_mul(lhs, rhs)?;
                let v = eval_q(vec_e, env, n_in, stats)?;
                account_scalar(&c, stats);
                Ok(v.into_iter().map(|x| x.mul(&c)).collect())
            }
            '/' => {
                let c = extract_const_expr(rhs).context("non-constant divisor in SLP")?;
                if c.is_zero() {
                    bail!("division by zero in SLP");
                }
                let v = eval_q(lhs, env, n_in, stats)?;
                let inv = c.inv();
                account_scalar(&inv, stats);
                Ok(v.into_iter().map(|x| x.mul(&inv)).collect())
            }
            _ => bail!("unknown operator {op}"),
        },
    }
}

pub fn extract_const_expr(e: &Expr) -> Option<BigRat> {
    match e {
        Expr::Const(c) => Some(c.clone()),
        Expr::Neg(inner) => extract_const_expr(inner).map(|c| c.neg()),
        Expr::Bin('/', l, r) => {
            let a = extract_const_expr(l)?;
            let b = extract_const_expr(r)?;
            if b.is_zero() { None } else { Some(a.div(&b)) }
        }
        Expr::Bin('*', l, r) => Some(extract_const_expr(l)?.mul(&extract_const_expr(r)?)),
        _ => None,
    }
}

fn extract_scalar_mul<'a>(lhs: &'a Expr, rhs: &'a Expr) -> Result<(BigRat, &'a Expr)> {
    if let Some(c) = extract_const_expr(lhs) {
        Ok((c, rhs))
    } else if let Some(c) = extract_const_expr(rhs) {
        Ok((c, lhs))
    } else {
        bail!("nonlinear '*' in linear SLP")
    }
}

fn eval_f2_wide(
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
        Expr::Const(_) => bail!("bare constant in F2 SLP"),
        Expr::Neg(inner) => {
            stats.unary_neg += 1;
            eval_f2_wide(inner, env, words, stats)
        }
        Expr::Bin('+' | '-', lhs, rhs) => {
            let l = eval_f2_wide(lhs, env, words, stats)?;
            let r = eval_f2_wide(rhs, env, words, stats)?;
            stats.add_sub += 1;
            Ok((0..words).map(|i| l[i] ^ r[i]).collect())
        }
        Expr::Bin('*', _, _) | Expr::Bin('/', _, _) => {
            bail!("scaling operator not supported in F2 SLP")
        }
        Expr::Bin(op, _, _) => bail!("unknown operator {op}"),
    }
}

fn eval_fp(
    e: &Expr,
    env: &HashMap<String, Vec<u64>>,
    n_in: usize,
    p: u64,
    stats: &mut SlpStats,
) -> Result<Vec<u64>> {
    match e {
        Expr::Var(name) => env
            .get(name)
            .cloned()
            .with_context(|| format!("undefined variable {name:?} in SLP")),
        Expr::Const(_) => bail!("bare constant in F{p} SLP"),
        Expr::Neg(inner) => {
            let v = eval_fp(inner, env, n_in, p, stats)?;
            stats.unary_neg += 1;
            Ok(v.into_iter().map(|x| if x == 0 { 0 } else { p - x }).collect())
        }
        Expr::Bin(op, lhs, rhs) => match op {
            '+' | '-' => {
                let l = eval_fp(lhs, env, n_in, p, stats)?;
                let r = eval_fp(rhs, env, n_in, p, stats)?;
                stats.add_sub += 1;
                Ok((0..n_in)
                    .map(|i| {
                        if *op == '+' {
                            mod_add_u64(l[i], r[i], p)
                        } else {
                            mod_sub_u64(l[i], r[i], p)
                        }
                    })
                    .collect())
            }
            '*' => {
                let (c, vec_e) = extract_scalar_mul(lhs, rhs)?;
                let v = eval_fp(vec_e, env, n_in, p, stats)?;
                account_scalar(&c, stats);
                let cm = c.to_mod_p(p).context("scalar not invertible mod p")?;
                Ok(v.into_iter().map(|x| mod_mul_u64(x, cm, p)).collect())
            }
            '/' => {
                let c = extract_const_expr(rhs).context("non-constant divisor in SLP")?;
                if c.is_zero() {
                    bail!("division by zero in SLP");
                }
                let inv = c.inv();
                let v = eval_fp(lhs, env, n_in, p, stats)?;
                account_scalar(&inv, stats);
                let cm = inv.to_mod_p(p).context("divisor not invertible mod p")?;
                Ok(v.into_iter().map(|x| mod_mul_u64(x, cm, p)).collect())
            }
            _ => bail!("unknown operator {op}"),
        },
    }
}

/// Verify an SLP text against a target matrix over any supported `RingKind`.
pub fn verify_slp_text(text: &str, mat: &SmsMatrix, ring: RingKind) -> Result<SlpStats> {
    verify_slp_text_opts(text, mat, ring, false)
}

/// Verify an SLP text, optionally allowing per-row sign flips (`o_r == +/- M[r]`).
pub fn verify_slp_text_opts(
    text: &str,
    mat: &SmsMatrix,
    ring: RingKind,
    allow_row_sign: bool,
) -> Result<SlpStats> {
    let stmts = parse_slp_statements(text)?;
    match ring {
        RingKind::F2 => {
            let words = mat.cols.div_ceil(64);
            let target = mat.to_f2_wide_rows()?;
            let mut env: HashMap<String, Vec<u64>> = HashMap::new();
            for i in 0..mat.cols {
                let mut e = vec![0u64; words];
                e[i / 64] = 1u64 << (i % 64);
                env.insert(format!("i{i}"), e);
            }
            let mut stats = SlpStats::default();
            for (lhs, expr) in &stmts {
                let val = eval_f2_wide(expr, &env, words, &mut stats)?;
                env.insert(lhs.clone(), val);
            }
            let zero = vec![0u64; words];
            for (r, want) in target.iter().enumerate() {
                let name = format!("o{r}");
                let got = if want == &zero {
                    env.get(&name).unwrap_or(&zero)
                } else {
                    env.get(&name)
                        .with_context(|| format!("missing output {name} in F2 SLP"))?
                };
                if got != want {
                    bail!("F2 SLP mismatch at row {name}");
                }
            }
            Ok(stats)
        }
        RingKind::Fp(p) => {
            let target = mat.to_fp_rows(p)?;
            let mut env: HashMap<String, Vec<u64>> = HashMap::new();
            for i in 0..mat.cols {
                let mut e = vec![0u64; mat.cols];
                e[i] = 1;
                env.insert(format!("i{i}"), e);
            }
            let mut stats = SlpStats::default();
            for (lhs, expr) in &stmts {
                let val = eval_fp(expr, &env, mat.cols, p, &mut stats)?;
                env.insert(lhs.clone(), val);
            }
            let zero = vec![0u64; mat.cols];
            for (r, want) in target.iter().enumerate() {
                let name = format!("o{r}");
                let got = if want == &zero {
                    env.get(&name).unwrap_or(&zero)
                } else {
                    env.get(&name)
                        .with_context(|| format!("missing output {name} in F{p} SLP"))?
                };
                let ok_pos = got == want;
                let ok_neg = allow_row_sign
                    && got
                        .iter()
                        .zip(want)
                        .all(|(&a, &b)| (if a == 0 { 0 } else { p - a }) == b);
                if !ok_pos && !ok_neg {
                    bail!("F{p} SLP mismatch at row {name}");
                }
            }
            Ok(stats)
        }
        RingKind::Z | RingKind::ZHalf | RingKind::Q => {
            let mut env: HashMap<String, Vec<BigRat>> = HashMap::new();
            for i in 0..mat.cols {
                let mut e = vec![BigRat::zero(); mat.cols];
                e[i] = BigRat::one();
                env.insert(format!("i{i}"), e);
            }
            let mut stats = SlpStats::default();
            for (lhs, expr) in &stmts {
                let val = eval_q(expr, &env, mat.cols, &mut stats)?;
                env.insert(lhs.clone(), val);
            }
            let zero = vec![BigRat::zero(); mat.cols];
            for r in 0..mat.rows {
                let name = format!("o{r}");
                let want = mat.row_slice(r);
                let is_zero_row = want.iter().all(BigRat::is_zero);
                let got = if is_zero_row {
                    env.get(&name).unwrap_or(&zero)
                } else {
                    env.get(&name)
                        .with_context(|| format!("missing output {name} in SLP"))?
                };
                let ok_pos = got.as_slice() == want;
                let ok_neg = allow_row_sign
                    && got.iter().zip(want).all(|(a, b)| a.neg() == *b);
                if !ok_pos && !ok_neg {
                    bail!("SLP mismatch at row {name} over {ring}");
                }
                if ring == RingKind::Z && !is_zero_row {
                    // Enforce integer outputs strictly.
                    if want.iter().any(|x| !x.is_integer()) {
                        bail!("row {name} is non-integer for ring Z");
                    }
                }
                if ring == RingKind::ZHalf && !is_zero_row {
                    if want.iter().any(|x| {
                        !x.den.is_one() && !x.den.to_u128().is_some_and(u128::is_power_of_two)
                    }) {
                        bail!("row {name} is non-dyadic for ring Z[1/2]");
                    }
                }
            }
            Ok(stats)
        }
    }
}

/// Fast convenience verifier for `F_2` bitmask rows (`n_in <= 64`).
pub fn verify_slp_text_f2(text: &str, n_in: usize, target_rows: &[u64]) -> Result<SlpStats> {
    let mat = SmsMatrix::from_f2_rows(n_in, target_rows);
    verify_slp_text(text, &mat, RingKind::F2)
}

pub fn verify_slp_file_q(slp_path: &Path, mat: &SmsMatrix) -> Result<SlpStats> {
    let text = fs::read_to_string(slp_path)
        .with_context(|| format!("failed to read {}", slp_path.display()))?;
    verify_slp_text(&text, mat, RingKind::Q)
}

/// Exact matrix factorization check `ALT * CoB == M` over `Q`.
pub fn verify_alt_cob_exact_q(alt: &SmsMatrix, cob: &SmsMatrix, m: &SmsMatrix) -> Result<()> {
    let prod = alt.mul_exact(cob)?;
    if prod.rows != m.rows || prod.cols != m.cols {
        bail!("dimension mismatch in ALT*CoB == M");
    }
    for i in 0..m.rows {
        for j in 0..m.cols {
            if prod.at(i, j) != m.at(i, j) {
                bail!(
                    "ALT*CoB != M at ({},{}): got {}, want {}",
                    i + 1,
                    j + 1,
                    prod.at(i, j),
                    m.at(i, j)
                );
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Exact Brent tensor verification & .scheme.txt parser
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum COrder {
    RowMajor,
    ColMajor,
}

fn verify_brent_f2_order(
    l: &[u64],
    r: &[u64],
    p_rows: &[u64],
    m: usize,
    k: usize,
    p: usize,
    order: COrder,
) -> usize {
    let rank = l.len();
    let mut mismatches = 0usize;
    for a in 0..(m * k) {
        let ai = a / k;
        let aj = a % k;
        for b in 0..(k * p) {
            let bi = b / p;
            let bj = b % p;
            let target_c = if aj == bi {
                Some(match order {
                    COrder::RowMajor => ai * p + bj,
                    COrder::ColMajor => bj * m + ai,
                })
            } else {
                None
            };
            for c in 0..(m * p) {
                let mut acc = 0u64;
                for t in 0..rank {
                    acc ^= ((l[t] >> a) & 1) & ((r[t] >> b) & 1) & ((p_rows[c] >> t) & 1);
                }
                let want = if target_c == Some(c) { 1 } else { 0 };
                if acc != want {
                    mismatches += 1;
                }
            }
        }
    }
    mismatches
}

pub fn verify_brent_f2(
    l: &[u64],
    r: &[u64],
    p_rows: &[u64],
    m: usize,
    k: usize,
    p: usize,
) -> Result<COrder> {
    if verify_brent_f2_order(l, r, p_rows, m, k, p, COrder::RowMajor) == 0 {
        return Ok(COrder::RowMajor);
    }
    if verify_brent_f2_order(l, r, p_rows, m, k, p, COrder::ColMajor) == 0 {
        return Ok(COrder::ColMajor);
    }
    bail!("Brent equations failed over F2 for <{m},{k},{p}:{}>", l.len())
}

pub fn verify_brent_q(
    l: &SmsMatrix,
    r: &SmsMatrix,
    p_mat: &SmsMatrix,
    m: usize,
    k: usize,
    p: usize,
) -> Result<COrder> {
    let rank = l.rows;
    for order in [COrder::RowMajor, COrder::ColMajor] {
        let mut ok = true;
        'outer: for a in 0..(m * k) {
            let ai = a / k;
            let aj = a % k;
            for b in 0..(k * p) {
                let bi = b / p;
                let bj = b % p;
                let target_c = if aj == bi {
                    Some(match order {
                        COrder::RowMajor => ai * p + bj,
                        COrder::ColMajor => bj * m + ai,
                    })
                } else {
                    None
                };
                for c in 0..(m * p) {
                    let mut acc = BigRat::zero();
                    for t in 0..rank {
                        let la = l.at(t, a);
                        if la.is_zero() {
                            continue;
                        }
                        let rb = r.at(t, b);
                        if rb.is_zero() {
                            continue;
                        }
                        let pc = p_mat.at(c, t);
                        if pc.is_zero() {
                            continue;
                        }
                        acc = acc.add(&la.mul(rb).mul(pc));
                    }
                    let want = if target_c == Some(c) {
                        BigRat::one()
                    } else {
                        BigRat::zero()
                    };
                    if acc != want {
                        ok = false;
                        break 'outer;
                    }
                }
            }
        }
        if ok {
            return Ok(order);
        }
    }
    bail!("Brent equations failed over Q for <{m},{k},{p}:{rank}>")
}

pub fn verify_brent_fp(
    l: &SmsMatrix,
    r: &SmsMatrix,
    p_mat: &SmsMatrix,
    m: usize,
    k: usize,
    p: usize,
    modulus: u64,
) -> Result<COrder> {
    let lf = l.to_fp_rows(modulus)?;
    let rf = r.to_fp_rows(modulus)?;
    let pf = p_mat.to_fp_rows(modulus)?;
    let rank = l.rows;
    for order in [COrder::RowMajor, COrder::ColMajor] {
        let mut ok = true;
        'outer: for a in 0..(m * k) {
            let ai = a / k;
            let aj = a % k;
            for b in 0..(k * p) {
                let bi = b / p;
                let bj = b % p;
                let target_c = if aj == bi {
                    Some(match order {
                        COrder::RowMajor => ai * p + bj,
                        COrder::ColMajor => bj * m + ai,
                    })
                } else {
                    None
                };
                for c in 0..(m * p) {
                    let mut acc = 0u64;
                    for t in 0..rank {
                        let prod = mod_mul_u64(mod_mul_u64(lf[t][a], rf[t][b], modulus), pf[c][t], modulus);
                        acc = mod_add_u64(acc, prod, modulus);
                    }
                    let want = if target_c == Some(c) { 1 } else { 0 };
                    if acc != want {
                        ok = false;
                        break 'outer;
                    }
                }
            }
        }
        if ok {
            return Ok(order);
        }
    }
    bail!("Brent equations failed over F{modulus} for <{m},{k},{p}:{rank}>")
}

pub fn verify_brent_4x4_int(l: &[Vec<i64>], r: &[Vec<i64>], p: &[Vec<i64>]) -> Result<()> {
    let rank = l.len();
    if r.len() != rank || p.len() != rank {
        bail!("mismatched ranks in Brent check");
    }
    for i in 0..4 {
        for k in 0..4 {
            let a = i * 4 + k;
            for kp in 0..4 {
                for j in 0..4 {
                    let b = kp * 4 + j;
                    for ip in 0..4 {
                        for jp in 0..4 {
                            let c = ip * 4 + jp;
                            let mut s = 0i64;
                            for t in 0..rank {
                                s += l[t][a] * r[t][b] * p[t][c];
                            }
                            let want = if i == ip && k == kp && j == jp { 1 } else { 0 };
                            if s != want {
                                bail!(
                                    "Brent mismatch at ({i},{k})x({kp},{j})->({ip},{jp}): got {s}, want {want}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Parse a `4x4x4` ternary `.scheme.txt` file.
pub fn parse_zt_scheme_4x4(path: &Path) -> Result<(usize, [Vec<Vec<i64>>; 3])> {
    let text = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let mut legs: [Vec<Vec<i64>>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut shape_ok = false;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(sh) = line.strip_prefix("shape=") {
            if sh.trim() != "4x4x4" {
                bail!("expected shape=4x4x4, got {sh}");
            }
            shape_ok = true;
            continue;
        }
        let (_, rest) = line
            .split_once(':')
            .with_context(|| format!("bad scheme line: {line}"))?;
        let parts: Vec<&str> = rest.split_whitespace().collect();
        if parts.len() != 3 {
            bail!("expected 3 legs on line: {line}");
        }
        for m in 0..3 {
            if parts[m].len() != 16 {
                bail!("expected 16 chars in leg {m}: {}", parts[m]);
            }
            let row: Vec<i64> = parts[m]
                .chars()
                .map(|c| match c {
                    '0' => Ok(0i64),
                    '+' => Ok(1i64),
                    '-' => Ok(-1i64),
                    _ => bail!("non-ternary char '{c}' in leg {m}"),
                })
                .collect::<Result<_>>()?;
            legs[m].push(row);
        }
    }
    if !shape_ok {
        bail!("missing shape=4x4x4 header in {}", path.display());
    }
    let rank = legs[0].len();
    if rank == 0 {
        bail!("empty scheme {}", path.display());
    }
    Ok((rank, legs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sms_roundtrip_and_rational_scaling() {
        let txt = "2 3 Q\n1 1 1/3\n1 2 -1/6\n2 1 2\n2 3 -4\n0 0 0\n";
        let m = SmsMatrix::parse(txt).unwrap();
        assert!(!m.is_dyadic());
        let (rows, scales) = m.to_scaled_int_rows().unwrap();
        assert_eq!(rows, vec![vec![2, -1, 0], vec![1, 0, -2]]);
        assert_eq!(scales[0].fmt_exact(), "1/6");
        assert_eq!(scales[1].fmt_exact(), "2");
        let reparsed = SmsMatrix::parse(&m.format_sms()).unwrap();
        assert_eq!(m, reparsed);
    }

    #[test]
    fn verify_slp_strict_stats() {
        let mat = SmsMatrix::parse("2 3 Q\n1 1 1/2\n1 2 -1/2\n2 1 1/3\n2 3 1/3\n0 0 0\n").unwrap();
        let slp = "t0:=i0-i1;\no0:=t0/2;\nt1:=i0+i2;\no1:=t1/3;\n";
        let st = verify_slp_text(slp, &mat, RingKind::Q).unwrap();
        assert_eq!(
            st,
            SlpStats { add_sub: 2, shifts: 1, scalings: 1, unary_neg: 0 }
        );
    }
}
