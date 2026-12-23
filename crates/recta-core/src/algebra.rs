//! Exact arbitrary-precision arithmetic (`BigUint`, `BigRat`), modular arithmetic (`F_p`),
//! and ring descriptors (`F_2`, `F_p`, `Z`, `Z[1/2]`, `Q`).

use anyhow::{Context, Result, bail};
use std::cmp::Ordering;
use std::fmt;

const BASE: u64 = 1_000_000_000;

/// Supported algebraic coefficient domains.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RingKind {
    F2,
    Fp(u64),
    Z,
    ZHalf,
    Q,
}

impl RingKind {
    pub fn parse(s: &str) -> Result<Self> {
        let lower = s.trim().to_ascii_lowercase();
        match lower.as_str() {
            "f2" | "gf2" | "2" => Ok(Self::F2),
            "z" | "int" | "zt" => Ok(Self::Z),
            "z1/2" | "z[1/2]" | "zhalf" | "dyadic" => Ok(Self::ZHalf),
            "q" | "rat" | "rational" => Ok(Self::Q),
            _ => {
                if let Some(rest) = lower.strip_prefix('f') {
                    let p: u64 = rest
                        .parse()
                        .with_context(|| format!("invalid prime field descriptor {s:?}"))?;
                    if p == 2 {
                        return Ok(Self::F2);
                    }
                    if !is_prime_u64(p) {
                        bail!("modulus p={p} in {s:?} is not prime");
                    }
                    Ok(Self::Fp(p))
                } else if let Ok(p) = lower.parse::<u64>() {
                    if p == 2 {
                        Ok(Self::F2)
                    } else if is_prime_u64(p) {
                        Ok(Self::Fp(p))
                    } else {
                        bail!("modulus p={p} is not prime")
                    }
                } else {
                    bail!("unsupported ring {s:?}; expected f2, f<p>, z, z[1/2], or q")
                }
            }
        }
    }

    pub fn label(self) -> String {
        match self {
            Self::F2 => "F2".to_string(),
            Self::Fp(p) => format!("F{p}"),
            Self::Z => "Z".to_string(),
            Self::ZHalf => "Z[1/2]".to_string(),
            Self::Q => "Q".to_string(),
        }
    }
}

impl fmt::Display for RingKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.label())
    }
}

/// Deterministic primality check for `u64` (trial division + Miller-Rabin bases).
pub fn is_prime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    for p in [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
        if n == p {
            return true;
        }
        if n.is_multiple_of(p) {
            return false;
        }
    }
    let mut d = n - 1;
    let mut s = 0u32;
    while d & 1 == 0 {
        d >>= 1;
        s += 1;
    }
    for a in [2u64, 325, 9375, 28178, 450775, 9780504, 1795265022] {
        if a % n == 0 {
            continue;
        }
        let mut x = mod_pow_u64(a % n, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        let mut composite = true;
        for _ in 1..s {
            x = ((x as u128 * x as u128) % n as u128) as u64;
            if x == n - 1 {
                composite = false;
                break;
            }
        }
        if composite {
            return false;
        }
    }
    true
}

#[inline]
pub fn mod_norm_i128(x: i128, p: u64) -> u64 {
    let pm = p as i128;
    let r = x % pm;
    (if r < 0 { r + pm } else { r }) as u64
}

#[inline]
pub fn mod_add_u64(a: u64, b: u64, p: u64) -> u64 {
    let s = a as u128 + b as u128;
    let pm = p as u128;
    (if s >= pm { s - pm } else { s }) as u64
}

#[inline]
pub fn mod_sub_u64(a: u64, b: u64, p: u64) -> u64 {
    if a >= b { a - b } else { a + (p - b) }
}

#[inline]
pub fn mod_mul_u64(a: u64, b: u64, p: u64) -> u64 {
    ((a as u128 * b as u128) % p as u128) as u64
}

pub fn mod_pow_u64(mut a: u64, mut e: u64, p: u64) -> u64 {
    let mut r = 1u64 % p;
    a %= p;
    while e > 0 {
        if e & 1 == 1 {
            r = mod_mul_u64(r, a, p);
        }
        a = mod_mul_u64(a, a, p);
        e >>= 1;
    }
    r
}

#[inline]
pub fn mod_inv_u64(a: u64, p: u64) -> Option<u64> {
    let a = a % p;
    if a == 0 {
        return None;
    }
    Some(mod_pow_u64(a, p - 2, p))
}

/// Signed centered representative in `(-(p/2)..=(p/2)]`.
#[inline]
pub fn mod_centered(a: u64, p: u64) -> i64 {
    let a = a % p;
    if a > p / 2 {
        (a as i128 - p as i128) as i64
    } else {
        a as i64
    }
}

#[inline]
pub fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

#[inline]
pub fn gcd_i64(a: i64, b: i64) -> i64 {
    gcd_u64(a.unsigned_abs(), b.unsigned_abs()) as i64
}

#[inline]
pub fn lcm_u128(a: u128, b: u128) -> Option<u128> {
    if a == 0 || b == 0 {
        return Some(0);
    }
    let g = gcd_u128(a, b);
    (a / g).checked_mul(b)
}

#[inline]
pub fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Exact reduced rational sum `1 + sum(num_i / den_i)` for asymptotic constant `C`.
pub fn exact_leading_constant(items: &[(usize, usize)]) -> (u64, u64, f64) {
    let mut num = 1u128;
    let mut den = 1u128;
    for &(n, d) in items {
        if d == 0 {
            continue;
        }
        let g = gcd_u128(den, d as u128);
        let new_den = den / g * (d as u128);
        let new_num = num * (d as u128 / g) + (n as u128) * (den / g);
        let g2 = gcd_u128(new_num, new_den);
        num = new_num / g2;
        den = new_den / g2;
    }
    (num as u64, den as u64, num as f64 / den as f64)
}

// ---------------------------------------------------------------------------
// Exact arbitrary-precision BigUint / BigRat (base 10^9)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BigUint {
    /// Little-endian limbs in `0..BASE`; empty means zero; no trailing zeros.
    limbs: Vec<u32>,
}

impl BigUint {
    #[inline]
    pub fn zero() -> Self {
        Self { limbs: Vec::new() }
    }

    #[inline]
    pub fn one() -> Self {
        Self { limbs: vec![1] }
    }

    pub fn from_u128(mut v: u128) -> Self {
        let mut limbs = Vec::new();
        while v > 0 {
            limbs.push((v % BASE as u128) as u32);
            v /= BASE as u128;
        }
        Self { limbs }
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    #[inline]
    pub fn is_one(&self) -> bool {
        self.limbs.len() == 1 && self.limbs[0] == 1
    }

    pub fn to_u128(&self) -> Option<u128> {
        let mut v = 0u128;
        for &l in self.limbs.iter().rev() {
            v = v.checked_mul(BASE as u128)?.checked_add(l as u128)?;
        }
        Some(v)
    }

    pub fn to_u64(&self) -> Option<u64> {
        u64::try_from(self.to_u128()?).ok()
    }

    fn trim(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }

    pub fn cmp_mag(&self, other: &Self) -> Ordering {
        self.limbs
            .len()
            .cmp(&other.limbs.len())
            .then_with(|| self.limbs.iter().rev().cmp(other.limbs.iter().rev()))
    }

    pub fn add_mag(&self, other: &Self) -> Self {
        let n = self.limbs.len().max(other.limbs.len());
        let mut out = Vec::with_capacity(n + 1);
        let mut carry = 0u64;
        for i in 0..n {
            let s = carry
                + self.limbs.get(i).copied().unwrap_or(0) as u64
                + other.limbs.get(i).copied().unwrap_or(0) as u64;
            if s >= BASE {
                out.push((s - BASE) as u32);
                carry = 1;
            } else {
                out.push(s as u32);
                carry = 0;
            }
        }
        if carry > 0 {
            out.push(carry as u32);
        }
        Self { limbs: out }
    }

    /// Assumes `self >= other`.
    pub fn sub_mag(&self, other: &Self) -> Self {
        let mut out = Vec::with_capacity(self.limbs.len());
        let mut borrow = 0i64;
        for i in 0..self.limbs.len() {
            let mut d = self.limbs[i] as i64
                - other.limbs.get(i).copied().unwrap_or(0) as i64
                - borrow;
            if d < 0 {
                d += BASE as i64;
                borrow = 1;
            } else {
                borrow = 0;
            }
            out.push(d as u32);
        }
        let mut r = Self { limbs: out };
        r.trim();
        r
    }

    pub fn mul_small(&self, k: u64) -> Self {
        if self.is_zero() || k == 0 {
            return Self::zero();
        }
        let mut out = Vec::with_capacity(self.limbs.len() + 2);
        let mut carry = 0u128;
        for &l in &self.limbs {
            let p = l as u128 * k as u128 + carry;
            out.push((p % BASE as u128) as u32);
            carry = p / BASE as u128;
        }
        while carry > 0 {
            out.push((carry % BASE as u128) as u32);
            carry /= BASE as u128;
        }
        Self { limbs: out }
    }

    pub fn mul_mag(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut out = vec![0u64; self.limbs.len() + other.limbs.len()];
        for (i, &a) in self.limbs.iter().enumerate() {
            let mut carry = 0u64;
            for (j, &b) in other.limbs.iter().enumerate() {
                let v = out[i + j] + a as u64 * b as u64 + carry;
                out[i + j] = v % BASE;
                carry = v / BASE;
            }
            out[i + other.limbs.len()] += carry;
        }
        let mut limbs = Vec::with_capacity(out.len());
        let mut carry = 0u64;
        for v in out {
            let s = v + carry;
            limbs.push((s % BASE) as u32);
            carry = s / BASE;
        }
        while carry > 0 {
            limbs.push((carry % BASE) as u32);
            carry /= BASE;
        }
        let mut r = Self { limbs };
        r.trim();
        r
    }

    pub fn div_rem(&self, d: &Self) -> (Self, Self) {
        assert!(!d.is_zero(), "division by zero");
        if self.cmp_mag(d) == Ordering::Less {
            return (Self::zero(), self.clone());
        }
        if let (Some(a), Some(b)) = (self.to_u128(), d.to_u128()) {
            return (Self::from_u128(a / b), Self::from_u128(a % b));
        }
        let mut rem = Self::zero();
        let mut q = vec![0u32; self.limbs.len()];
        for i in (0..self.limbs.len()).rev() {
            if !rem.is_zero() {
                rem.limbs.insert(0, self.limbs[i]);
            } else if self.limbs[i] != 0 {
                rem.limbs.push(self.limbs[i]);
            }
            if rem.cmp_mag(d) == Ordering::Less {
                continue;
            }
            let (mut lo, mut hi) = (1u64, BASE - 1);
            let mut best = 1u64;
            while lo <= hi {
                let mid = (lo + hi) / 2;
                let prod = d.mul_small(mid);
                if prod.cmp_mag(&rem) != Ordering::Greater {
                    best = mid;
                    lo = mid + 1;
                } else {
                    hi = mid - 1;
                }
            }
            q[i] = best as u32;
            rem = rem.sub_mag(&d.mul_small(best));
        }
        let mut quot = Self { limbs: q };
        quot.trim();
        (quot, rem)
    }

    pub fn gcd(mut a: Self, mut b: Self) -> Self {
        while !b.is_zero() {
            if let (Some(x), Some(y)) = (a.to_u128(), b.to_u128()) {
                return Self::from_u128(gcd_u128(x, y));
            }
            let (_, r) = a.div_rem(&b);
            a = b;
            b = r;
        }
        a
    }

    pub fn lcm(a: &Self, b: &Self) -> Self {
        if a.is_zero() || b.is_zero() {
            return Self::zero();
        }
        let g = Self::gcd(a.clone(), b.clone());
        let (q, _) = a.div_rem(&g);
        q.mul_mag(b)
    }

    pub fn from_decimal(s: &str) -> Result<Self> {
        let s = s.trim();
        if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
            bail!("invalid unsigned integer {s:?}");
        }
        let s = s.trim_start_matches('0');
        if s.is_empty() {
            return Ok(Self::zero());
        }
        let mut limbs = Vec::new();
        let bytes = s.as_bytes();
        let mut end = bytes.len();
        while end > 0 {
            let start = end.saturating_sub(9);
            let chunk = std::str::from_utf8(&bytes[start..end])?.parse::<u32>()?;
            limbs.push(chunk);
            end = start;
        }
        let mut r = Self { limbs };
        r.trim();
        Ok(r)
    }

    pub fn to_decimal(&self) -> String {
        if self.is_zero() {
            return "0".to_string();
        }
        let mut s = self.limbs.last().unwrap().to_string();
        for &l in self.limbs.iter().rev().skip(1) {
            s.push_str(&format!("{l:09}"));
        }
        s
    }

    pub fn rem_u64(&self, p: u64) -> u64 {
        let mut r = 0u128;
        let b = BASE as u128;
        let pm = p as u128;
        for &l in self.limbs.iter().rev() {
            r = (r * b + l as u128) % pm;
        }
        r as u64
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BigRat {
    pub neg: bool,
    pub num: BigUint,
    pub den: BigUint,
}

impl BigRat {
    #[inline]
    pub fn zero() -> Self {
        Self { neg: false, num: BigUint::zero(), den: BigUint::one() }
    }

    #[inline]
    pub fn one() -> Self {
        Self { neg: false, num: BigUint::one(), den: BigUint::one() }
    }

    pub fn from_i64(v: i64) -> Self {
        if v == 0 {
            return Self::zero();
        }
        Self {
            neg: v < 0,
            num: BigUint::from_u128(v.unsigned_abs() as u128),
            den: BigUint::one(),
        }
    }

    pub fn from_i128(v: i128) -> Self {
        if v == 0 {
            return Self::zero();
        }
        Self {
            neg: v < 0,
            num: BigUint::from_u128(v.unsigned_abs()),
            den: BigUint::one(),
        }
    }

    pub fn from_frac_i64(num: i64, den: i64) -> Result<Self> {
        if den == 0 {
            bail!("zero denominator");
        }
        let neg = (num < 0) ^ (den < 0);
        Ok(Self::normalize(
            neg,
            BigUint::from_u128(num.unsigned_abs() as u128),
            BigUint::from_u128(den.unsigned_abs() as u128),
        ))
    }

    pub fn normalize(mut neg: bool, num: BigUint, den: BigUint) -> Self {
        assert!(!den.is_zero(), "zero denominator");
        if num.is_zero() {
            return Self::zero();
        }
        let g = BigUint::gcd(num.clone(), den.clone());
        let (n, _) = num.div_rem(&g);
        let (d, _) = den.div_rem(&g);
        if n.is_zero() {
            neg = false;
        }
        Self { neg, num: n, den: d }
    }

    pub fn parse(s: &str) -> Result<Self> {
        let s = s.trim();
        if s.is_empty() {
            bail!("empty rational");
        }
        if let Some((a, b)) = s.split_once('/') {
            let (na, da) = parse_signed_uint(a)?;
            let (nb, db) = parse_signed_uint(b)?;
            if db.is_zero() {
                bail!("zero denominator in {s:?}");
            }
            Ok(Self::normalize(na ^ nb, da, db))
        } else {
            let (n, u) = parse_signed_uint(s)?;
            Ok(Self::normalize(n, u, BigUint::one()))
        }
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.num.is_zero()
    }

    #[inline]
    pub fn is_one(&self) -> bool {
        !self.neg && self.num.is_one() && self.den.is_one()
    }

    #[inline]
    pub fn is_neg_one(&self) -> bool {
        self.neg && self.num.is_one() && self.den.is_one()
    }

    #[inline]
    pub fn is_unit(&self) -> bool {
        self.num.is_one() && self.den.is_one()
    }

    #[inline]
    pub fn is_integer(&self) -> bool {
        self.den.is_one()
    }

    pub fn neg(&self) -> Self {
        if self.is_zero() {
            self.clone()
        } else {
            Self { neg: !self.neg, num: self.num.clone(), den: self.den.clone() }
        }
    }

    pub fn abs(&self) -> Self {
        Self { neg: false, num: self.num.clone(), den: self.den.clone() }
    }

    pub fn add(&self, other: &Self) -> Self {
        if self.is_zero() {
            return other.clone();
        }
        if other.is_zero() {
            return self.clone();
        }
        let a = self.num.mul_mag(&other.den);
        let b = other.num.mul_mag(&self.den);
        let den = self.den.mul_mag(&other.den);
        if self.neg == other.neg {
            Self::normalize(self.neg, a.add_mag(&b), den)
        } else {
            match a.cmp_mag(&b) {
                Ordering::Equal => Self::zero(),
                Ordering::Greater => Self::normalize(self.neg, a.sub_mag(&b), den),
                Ordering::Less => Self::normalize(other.neg, b.sub_mag(&a), den),
            }
        }
    }

    pub fn sub(&self, other: &Self) -> Self {
        self.add(&other.neg())
    }

    pub fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        Self::normalize(
            self.neg ^ other.neg,
            self.num.mul_mag(&other.num),
            self.den.mul_mag(&other.den),
        )
    }

    pub fn div(&self, other: &Self) -> Self {
        assert!(!other.is_zero(), "division by zero");
        if self.is_zero() {
            return Self::zero();
        }
        Self::normalize(
            self.neg ^ other.neg,
            self.num.mul_mag(&other.den),
            self.den.mul_mag(&other.num),
        )
    }

    pub fn inv(&self) -> Self {
        assert!(!self.is_zero(), "inversion of zero");
        Self { neg: self.neg, num: self.den.clone(), den: self.num.clone() }
    }

    pub fn to_i64(&self) -> Option<i64> {
        if !self.den.is_one() {
            return None;
        }
        let mag = self.num.to_u128()?;
        if self.neg {
            if mag == (i64::MAX as u128) + 1 {
                Some(i64::MIN)
            } else {
                i64::try_from(mag).ok().map(|v| -v)
            }
        } else {
            i64::try_from(mag).ok()
        }
    }

    pub fn to_mod_p(&self, p: u64) -> Option<u64> {
        let d = self.den.rem_u64(p);
        let dinv = mod_inv_u64(d, p)?;
        let n = self.num.rem_u64(p);
        let v = mod_mul_u64(n, dinv, p);
        Some(if self.neg && v != 0 { p - v } else { v })
    }

    /// If `self` is a pure power of two `+/- 2^e` (`e` positive or negative), return `Some((neg, e))`.
    pub fn as_signed_pow2(&self) -> Option<(bool, i32)> {
        if self.is_zero() {
            return None;
        }
        if self.den.is_one() {
            let n = self.num.to_u128()?;
            if n.is_power_of_two() {
                return Some((self.neg, n.trailing_zeros() as i32));
            }
        } else if self.num.is_one() {
            let d = self.den.to_u128()?;
            if d.is_power_of_two() {
                return Some((self.neg, -(d.trailing_zeros() as i32)));
            }
        }
        None
    }

    /// Format as exact PLinOpt-compatible rational string (`0`, `3`, `-5`, `1/2`, `-7/18`).
    pub fn fmt_exact(&self) -> String {
        if self.is_zero() {
            return "0".to_string();
        }
        let s = if self.neg { "-" } else { "" };
        if self.den.is_one() {
            format!("{s}{}", self.num.to_decimal())
        } else {
            format!("{s}{}/{}", self.num.to_decimal(), self.den.to_decimal())
        }
    }
}

impl fmt::Display for BigRat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.fmt_exact())
    }
}

fn parse_signed_uint(s: &str) -> Result<(bool, BigUint)> {
    let s = s.trim();
    if let Some(rest) = s.strip_prefix('-') {
        Ok((true, BigUint::from_decimal(rest)?))
    } else if let Some(rest) = s.strip_prefix('+') {
        Ok((false, BigUint::from_decimal(rest)?))
    } else {
        Ok((false, BigUint::from_decimal(s)?))
    }
}

/// Exact compact signed rational used in fast inner paths (falls back to `BigRat` on overflow).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SmallRat {
    pub num: i64,
    pub den: u64,
}

impl SmallRat {
    pub const ZERO: Self = Self { num: 0, den: 1 };
    pub const ONE: Self = Self { num: 1, den: 1 };

    pub fn from_bigrat(r: &BigRat) -> Option<Self> {
        if r.is_zero() {
            return Some(Self::ZERO);
        }
        let mag = r.num.to_u64()?;
        let den = r.den.to_u64()?;
        let num = if r.neg {
            if mag == (i64::MAX as u64) + 1 {
                i64::MIN
            } else {
                -(i64::try_from(mag).ok()?)
            }
        } else {
            i64::try_from(mag).ok()?
        };
        Some(Self { num, den })
    }

    pub fn to_bigrat(self) -> BigRat {
        BigRat::normalize(
            self.num < 0,
            BigUint::from_u128(self.num.unsigned_abs() as u128),
            BigUint::from_u128(self.den as u128),
        )
    }

    #[inline]
    pub fn is_pow2_shift(self) -> Option<i32> {
        if self.num.unsigned_abs() == 1 && self.den.is_power_of_two() {
            Some(-(self.den.trailing_zeros() as i32))
        } else if self.den == 1 && self.num.unsigned_abs().is_power_of_two() {
            Some(self.num.unsigned_abs().trailing_zeros() as i32)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bigrat_arithmetic_and_parse() {
        let a = BigRat::parse("-7/18").unwrap();
        let b = BigRat::parse("1/9").unwrap();
        let c = a.add(&b);
        assert_eq!(c.fmt_exact(), "-5/18");
        assert_eq!(a.div(&b).fmt_exact(), "-7/2");
        assert_eq!(BigRat::parse("1/8").unwrap().as_signed_pow2(), Some((false, -3)));
        assert_eq!(BigRat::parse("-16").unwrap().as_signed_pow2(), Some((true, 4)));
        assert_eq!(BigRat::parse("1/6").unwrap().as_signed_pow2(), None);
    }

    #[test]
    fn primality_and_mod_inv() {
        assert!(is_prime_u64(2));
        assert!(is_prime_u64(3));
        assert!(is_prime_u64(1_000_000_007));
        assert!(!is_prime_u64(1));
        assert!(!is_prime_u64(561)); // Carmichael
        let p = 1_000_000_007u64;
        let inv = mod_inv_u64(123456, p).unwrap();
        assert_eq!(mod_mul_u64(123456, inv, p), 1);
    }

    #[test]
    fn exact_leading_constant_reduction() {
        assert_eq!(exact_leading_constant(&[(154, 31)]), (185, 31, 185.0 / 31.0));
        assert_eq!(exact_leading_constant(&[(40, 30), (40, 30), (32, 16)]), (17, 3, 17.0 / 3.0));
    }
}
