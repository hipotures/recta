//! Signed Greedy-Intersections, Signed Boyar-Peralta, **internal DAG shift/scalar hoisting**,
//! and general rational (`Z`, `Z[1/2]`, `Q`, `F_p`) SLP synthesis.

use crate::algebra::{BigRat, BigUint, RingKind, mod_add_u64, mod_centered, mod_inv_u64, mod_mul_u64, mod_norm_i128};
use crate::circuit::{Circuit, LinearOp};
use crate::fast_hash::{CachePaddedAtomicUsize, EpochMap, FlatPairTable, hash_i16_16, hash_i16_32};
use crate::format::SmsMatrix;
use crate::rng::Rng;
use crate::simd;
use crate::topology::{PinMode, pin_current_thread, worker_pin_list};
use anyhow::{Context, Result};
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::Ordering;
use std::thread;

#[derive(Clone, Debug)]
pub struct OptQConfig {
    pub trials: usize,
    pub threads: usize,
    pub seed: u64,
    pub allow_row_sign: bool,
    pub hoist_scales: bool,
    pub pin: PinMode,
}

impl Default for OptQConfig {
    fn default() -> Self {
        Self {
            trials: 200,
            threads: 1,
            seed: 42,
            allow_row_sign: false,
            hoist_scales: true,
            pin: PinMode::Off,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct IntGate {
    pub(crate) a: usize,
    pub(crate) b: usize,
    /// `+1` for `a + b`, `-1` for `a - b`.
    pub(crate) sign: i8,
}

#[derive(Clone, Debug)]
pub(crate) struct IntCircuit {
    pub(crate) n_in: usize,
    pub(crate) gates: Vec<IntGate>,
    pub(crate) outputs: Vec<(usize, i8)>,
    pub(crate) out_scales: Vec<BigRat>,
}

impl IntCircuit {
    pub(crate) fn to_circuit(&self, ring: RingKind) -> Circuit {
        let ops: Vec<LinearOp> = self
            .gates
            .iter()
            .map(|g| {
                if g.sign >= 0 {
                    LinearOp::Add(g.a, g.b)
                } else {
                    LinearOp::Sub(g.a, g.b)
                }
            })
            .collect();
        let outputs: Vec<Option<(usize, BigRat)>> = self
            .outputs
            .iter()
            .enumerate()
            .map(|(r, &(sig, sgn))| {
                let sc = self
                    .out_scales
                    .get(r)
                    .cloned()
                    .unwrap_or_else(BigRat::one);
                if sc.is_zero() {
                    None
                } else {
                    Some((sig, if sgn < 0 { sc.neg() } else { sc }))
                }
            })
            .collect();
        Circuit::new(self.n_in, ring, ops, outputs)
    }
}

#[inline]
fn row_l1(row: &[(usize, i64)]) -> i64 {
    row.iter().map(|&(_, c)| c.abs()).sum()
}

fn substitute_row(row: &mut Vec<(usize, i64)>, a: usize, b: usize, sign: i8, new_id: usize) -> i64 {
    let mut ca = 0i64;
    let mut cb = 0i64;
    let mut ia = usize::MAX;
    let mut ib = usize::MAX;
    for (idx, &(col, val)) in row.iter().enumerate() {
        if col == a {
            ca = val;
            ia = idx;
        } else if col == b {
            cb = val;
            ib = idx;
        }
    }
    if ia == usize::MAX || ib == usize::MAX {
        return 0;
    }
    let prod_sign = (if ca > 0 { 1i8 } else { -1i8 }) * (if cb > 0 { 1i8 } else { -1i8 });
    if prod_sign != sign {
        return 0;
    }
    let k = if ca > 0 {
        ca.min(cb.abs())
    } else {
        -ca.abs().min(cb.abs())
    };
    row[ia].1 = ca - k;
    row[ib].1 = cb - (sign as i64) * k;
    if ia > ib {
        if row[ia].1 == 0 {
            row.remove(ia);
        }
        if row[ib].1 == 0 {
            row.remove(ib);
        }
    } else {
        if row[ib].1 == 0 {
            row.remove(ib);
        }
        if row[ia].1 == 0 {
            row.remove(ia);
        }
    }
    if let Some(pos) = row.iter().position(|&(c, _)| c == new_id) {
        row[pos].1 += k;
        if row[pos].1 == 0 {
            row.remove(pos);
        }
    } else if k != 0 {
        row.push((new_id, k));
        row.sort_unstable_by_key(|&(c, _)| c);
    }
    k.abs()
}

fn rank_mod_p(rows: &[Vec<i64>], alive: &[bool], skip: usize, n_in: usize) -> usize {
    const P: u64 = 1_000_000_007;
    let mut piv: Vec<(usize, Vec<u64>)> = Vec::with_capacity(n_in);
    for (r, row) in rows.iter().enumerate() {
        if !alive[r] || r == skip {
            continue;
        }
        let mut x: Vec<u64> = row.iter().map(|&v| mod_norm_i128(v as i128, P)).collect();
        for (col, pr) in &piv {
            let f = x[*col];
            if f != 0 {
                for j in *col..n_in {
                    let sub = mod_mul_u64(f, pr[j], P);
                    x[j] = if x[j] >= sub { x[j] - sub } else { x[j] + (P - sub) };
                }
            }
        }
        if let Some((col, &val)) = x.iter().enumerate().find(|&(_, &v)| v != 0) {
            let inv = mod_inv_u64(val, P).unwrap();
            for j in col..n_in {
                x[j] = mod_mul_u64(x[j], inv, P);
            }
            piv.push((col, x));
            if piv.len() == n_in {
                return n_in;
            }
        }
    }
    piv.len()
}

/// Find exact signed triangles `r_u = sa * r_a + sb * r_b` among integer rows.
pub(crate) fn find_exact_triangles(rows: &[Vec<i64>]) -> Vec<Vec<(usize, usize, i8, i8)>> {
    let n = rows.len();
    if n == 0 || rows[0].is_empty() {
        return Vec::new();
    }
    let mut canon_map: HashMap<Vec<i64>, (usize, i8)> = HashMap::with_capacity(n);
    for (i, r) in rows.iter().enumerate() {
        if let Some(&v) = r.iter().find(|&&x| x != 0) {
            let sgn = if v > 0 { 1i8 } else { -1i8 };
            let cr: Vec<i64> = if sgn > 0 {
                r.clone()
            } else {
                r.iter().map(|&x| -x).collect()
            };
            canon_map.insert(cr, (i, sgn));
        }
    }
    let mut adj: Vec<Vec<(usize, usize, i8, i8)>> = vec![Vec::new(); n];
    let n_in = rows[0].len();
    let mut buf = vec![0i64; n_in];
    for i in 0..n {
        for j in (i + 1)..n {
            for sgn_j in [1i8, -1i8] {
                let mut nz = None;
                let mut overflow = false;
                for c in 0..n_in {
                    let Some(term) = rows[j][c].checked_mul(sgn_j as i64) else {
                        overflow = true;
                        break;
                    };
                    let Some(v) = rows[i][c].checked_add(term) else {
                        overflow = true;
                        break;
                    };
                    buf[c] = v;
                    if nz.is_none() && v != 0 {
                        nz = Some(v);
                    }
                }
                if overflow {
                    continue;
                }
                let Some(fv) = nz else { continue };
                let sgn_w = if fv > 0 { 1i8 } else { -1i8 };
                if sgn_w < 0 {
                    for x in &mut buf {
                        *x = -*x;
                    }
                }
                if let Some(&(k, sk)) = canon_map.get(&buf)
                    && k > j
                {
                    let t = sgn_w * sk;
                    adj[k].push((i, j, t, t * sgn_j));
                    adj[i].push((k, j, t, -sgn_j));
                    adj[j].push((k, i, t * sgn_j, -sgn_j));
                }
            }
        }
    }
    adj
}

fn peel_triangles_once(
    rows: &[Vec<i64>],
    adj: &[Vec<(usize, usize, i8, i8)>],
    rng: &mut Rng,
) -> (Vec<usize>, Vec<(usize, usize, usize, i8, i8)>) {
    let n = rows.len();
    let n_in = rows[0].len();
    let mut alive = vec![true; n];
    let mut rev_ops = Vec::new();
    let mut cands = Vec::new();
    loop {
        cands.clear();
        for u in 0..n {
            if !alive[u] {
                continue;
            }
            let nnz_u = rows[u].iter().filter(|&&x| x != 0).count();
            let is_canon = nnz_u == 1 && rows[u].iter().all(|&x| x == 0 || x.abs() == 1);
            let canon_pen = if is_canon { 1000usize } else { 0usize };
            for &(a, b, sa, sb) in &adj[u] {
                if alive[a] && alive[b] {
                    cands.push((canon_pen + adj[u].len(), rng.next_u32(), u, a, b, sa, sb));
                    break;
                }
            }
        }
        if cands.is_empty() {
            break;
        }
        cands.sort_unstable();
        let mut did = false;
        for (_, _, u, a, b, sa, sb) in &cands {
            if rank_mod_p(rows, &alive, *u, n_in) == n_in {
                alive[*u] = false;
                rev_ops.push((*u, *a, *b, *sa, *sb));
                did = true;
                break;
            }
        }
        if !did {
            break;
        }
    }
    rev_ops.reverse();
    let kept: Vec<usize> = (0..n).filter(|&i| alive[i]).collect();
    (kept, rev_ops)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_once_signed_gi(
    n_in: usize,
    init_rows: &[Vec<i64>],
    out_scales: &[BigRat],
    adj: &[Vec<(usize, usize, i8, i8)>],
    do_peel: bool,
    rng: &mut Rng,
    top_k: usize,
    finish_bonus: i32,
    use_doubling: bool,
    best_limit: usize,
) -> Option<IntCircuit> {
    let n_out = init_rows.len();
    let (kept_idx, peeled_ops) = if do_peel && adj.iter().any(|v| !v.is_empty()) {
        peel_triangles_once(init_rows, adj, rng)
    } else {
        ((0..n_out).collect(), Vec::new())
    };
    let mut active_flag = vec![false; n_out];
    for &ri in &kept_idx {
        active_flag[ri] = true;
    }

    let mut rows: Vec<Vec<(usize, i64)>> = Vec::with_capacity(n_out);
    let mut done: Vec<Option<(usize, i8)>> = vec![None; n_out];
    let mut remaining = 0usize;

    for (r, ir) in init_rows.iter().enumerate() {
        let mut sparse = Vec::new();
        for (c, &v) in ir.iter().enumerate() {
            if v != 0 {
                sparse.push((c, v));
            }
        }
        if sparse.is_empty() {
            done[r] = Some((0, 1));
            rows.push(sparse);
            continue;
        }
        if !active_flag[r] {
            rows.push(sparse);
            continue;
        }
        if sparse.len() == 1 && sparse[0].1.abs() == 1 {
            done[r] = Some((sparse[0].0, if sparse[0].1 > 0 { 1 } else { -1 }));
        } else {
            remaining += 1;
        }
        rows.push(sparse);
    }

    let mut gates: Vec<IntGate> = Vec::with_capacity(64);
    let mut pair_tbl = FlatPairTable::with_capacity_pow2(1024);
    let mut cands: Vec<(i64, u32, usize, usize, i8)> = Vec::with_capacity(256);

    while remaining > 0 {
        if gates.len() + peeled_ops.len() >= best_limit {
            return None;
        }
        let mut direct_done = false;
        let mut single_two: Option<(usize, usize, i8)> = None;
        pair_tbl.clear();

        for (r, row) in rows.iter().enumerate() {
            if !active_flag[r] || done[r].is_some() {
                continue;
            }
            let l1 = row_l1(row);
            if row.len() == 1 && row[0].1.abs() == 2 {
                single_two = Some((r, row[0].0, if row[0].1 > 0 { 1 } else { -1 }));
                if use_doubling {
                    break;
                }
            }
            if l1 == 2 && row.len() == 2 {
                let (a, ca) = row[0];
                let (b, cb) = row[1];
                let sign = if (ca > 0) == (cb > 0) { 1i8 } else { -1i8 };
                let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                pair_tbl.add(lo, hi, sign, 1, 1);
                continue;
            }
            let m = row.len();
            for i in 0..m {
                let (a, ca) = row[i];
                for j in (i + 1)..m {
                    let (b, cb) = row[j];
                    let sign = if (ca > 0) == (cb > 0) { 1i8 } else { -1i8 };
                    let gain = ca.abs().min(cb.abs());
                    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                    pair_tbl.add(lo, hi, sign, gain, 0);
                }
            }
        }

        if let Some((r, a, sgn)) = single_two
            && pair_tbl.max_score() < 2 {
                let new_id = n_in + gates.len();
                gates.push(IntGate { a, b: a, sign: 1 });
                done[r] = Some((new_id, sgn));
                remaining -= 1;
                for (rj, row) in rows.iter_mut().enumerate() {
                    if !active_flag[rj] || done[rj].is_some() {
                        continue;
                    }
                    if let Some(pos) = row.iter().position(|&(c, v)| c == a && v.abs() >= 2) {
                        let k = row[pos].1 / 2;
                        row[pos].1 -= 2 * k;
                        if row[pos].1 == 0 {
                            row.remove(pos);
                        }
                        row.push((new_id, k));
                        row.sort_unstable_by_key(|&(c, _)| c);
                        if row.len() == 1 && row[0].1.abs() == 1 {
                            done[rj] = Some((row[0].0, if row[0].1 > 0 { 1 } else { -1 }));
                            remaining -= 1;
                        }
                    }
                }
                direct_done = true;
            }
        if direct_done {
            continue;
        }

        cands.clear();
        for (a, b, sign, sc, fh) in pair_tbl.iter() {
            let total = sc * 100 + fh * (finish_bonus as i64);
            if total > 0 {
                cands.push((total, rng.next_u32(), a, b, sign));
            }
        }
        if cands.is_empty() {
            let mut doubled = false;
            for r in 0..rows.len() {
                if !active_flag[r] || done[r].is_some() {
                    continue;
                }
                if let Some(pos) = rows[r].iter().position(|&(_, v)| v.abs() >= 2) {
                    let a = rows[r][pos].0;
                    let new_id = n_in + gates.len();
                    gates.push(IntGate { a, b: a, sign: 1 });
                    for (rj, r2) in rows.iter_mut().enumerate() {
                        if !active_flag[rj] || done[rj].is_some() {
                            continue;
                        }
                        if let Some(p2) = r2.iter().position(|&(c, v)| c == a && v.abs() >= 2) {
                            let k = r2[p2].1 / 2;
                            r2[p2].1 -= 2 * k;
                            if r2[p2].1 == 0 {
                                r2.remove(p2);
                            }
                            r2.push((new_id, k));
                            r2.sort_unstable_by_key(|&(c, _)| c);
                            if r2.len() == 1 && r2[0].1.abs() == 1 {
                                done[rj] = Some((r2[0].0, if r2[0].1 > 0 { 1 } else { -1 }));
                                remaining -= 1;
                            }
                        }
                    }
                    doubled = true;
                    break;
                }
            }
            if !doubled {
                return None;
            }
            continue;
        }

        cands.sort_unstable_by(|x, y| y.0.cmp(&x.0).then_with(|| x.1.cmp(&y.1)));
        let pick_max = top_k.min(cands.len());
        let chosen = if pick_max == 1 {
            cands[0]
        } else {
            let r1 = rng.gen_range_usize(pick_max);
            let r2 = rng.gen_range_usize(pick_max);
            cands[r1.min(r2)]
        };
        let (_, _, a, b, sign) = chosen;
        let new_id = n_in + gates.len();
        gates.push(IntGate { a, b, sign });

        for (rj, row) in rows.iter_mut().enumerate() {
            if !active_flag[rj] || done[rj].is_some() {
                continue;
            }
            let red = substitute_row(row, a, b, sign, new_id);
            if red > 0 && row.len() == 1 && row[0].1.abs() == 1 {
                done[rj] = Some((row[0].0, if row[0].1 > 0 { 1 } else { -1 }));
                remaining -= 1;
            }
        }
    }

    for &(u, a, b, sa, sb) in &peeled_ops {
        let (sig_a, sgn_a) = done[a]?;
        let (sig_b, sgn_b) = done[b]?;
        let eff_a = sa * sgn_a;
        let eff_b = sb * sgn_b;
        let new_id = n_in + gates.len();
        let (ga, gb, gsign, out_sgn) = match (eff_a, eff_b) {
            (1, 1) => (sig_a, sig_b, 1i8, 1i8),
            (1, -1) => (sig_a, sig_b, -1i8, 1i8),
            (-1, 1) => (sig_b, sig_a, -1i8, 1i8),
            (-1, -1) => (sig_a, sig_b, 1i8, -1i8),
            _ => (sig_a, sig_b, 1i8, 1i8),
        };
        gates.push(IntGate { a: ga, b: gb, sign: gsign });
        done[u] = Some((new_id, out_sgn));
    }

    let outputs: Vec<(usize, i8)> = done.into_iter().map(|o| o.unwrap_or((0, 1))).collect();
    Some(IntCircuit {
        n_in,
        gates,
        outputs,
        out_scales: out_scales.to_vec(),
    })
}

/// Signed Boyar-Peralta linear-SLP heuristic over exact integers.
/// Uses zero-allocation compact `[i16; 16]` / `[i16; 32]` + `EpochMap` + Zen 4 AVX-512
/// when `n_in <= 32` and all target entries satisfy `|v| <= 4096`; falls back to general
/// `Vec<i64>` otherwise.
pub(crate) fn solve_once_signed_bp(
    n_in: usize,
    targets_in: &[Vec<i64>],
    out_scales: &[BigRat],
    allow_row_sign: bool,
    rng: &mut Rng,
    top_k: usize,
    cutoff: usize,
) -> Option<IntCircuit> {
    if n_in <= 16 {
        let mut s = SignedBpScratch::<[i16; 16]>::new(targets_in.len());
        if let Some(res) = solve_once_signed_bp_compact::<16>(
            n_in,
            targets_in,
            out_scales,
            allow_row_sign,
            rng,
            top_k,
            cutoff,
            &mut s,
        ) {
            return res;
        }
    } else if n_in <= 32 {
        let mut s = SignedBpScratch::<[i16; 32]>::new(targets_in.len());
        if let Some(res) = solve_once_signed_bp_compact::<32>(
            n_in,
            targets_in,
            out_scales,
            allow_row_sign,
            rng,
            top_k,
            cutoff,
            &mut s,
        ) {
            return res;
        }
    }
    solve_once_signed_bp_general(n_in, targets_in, out_scales, allow_row_sign, rng, top_k, cutoff)
}

trait SignedBpVec: Copy + Eq + Default {
    fn from_slice(src: &[i64]) -> Option<Self>;
    fn unit(j: usize) -> Self;
    fn hash_fast(&self) -> u64;
    fn l1(&self) -> i32;
    fn max_abs_lane(&self) -> i16;
    fn sign_norm_inplace(&mut self) -> i8;
    fn add_bounded(&self, other: &Self, max_abs: i16) -> Option<Self>;
    fn sub_bounded(&self, other: &Self, max_abs: i16) -> Option<Self>;
    fn score_unsolved(&self, unsolved_vecs: &[Self], unsolved_l1: &[i32], use_avx512: bool) -> i64;
    fn first_nz_pair(&self) -> (usize, Option<usize>);
    fn same_sign(&self, c0: usize, c1: usize) -> i8;
    fn double_unit(c0: usize) -> Self;
}

impl SignedBpVec for [i16; 16] {
    #[inline(always)]
    fn from_slice(src: &[i64]) -> Option<Self> {
        let mut out = [0i16; 16];
        for (i, &v) in src.iter().enumerate() {
            if v.abs() > 4096 {
                return None;
            }
            out[i] = v as i16;
        }
        Some(out)
    }

    #[inline(always)]
    fn unit(j: usize) -> Self {
        let mut out = [0i16; 16];
        out[j] = 1;
        out
    }

    #[inline(always)]
    fn hash_fast(&self) -> u64 {
        hash_i16_16(self)
    }

    #[inline(always)]
    fn l1(&self) -> i32 {
        simd::l1_i16_16_portable(self)
    }

    #[inline(always)]
    fn max_abs_lane(&self) -> i16 {
        let mut m = 0i16;
        for &x in self {
            let a = x.abs();
            if a > m {
                m = a;
            }
        }
        m
    }

    #[inline(always)]
    fn sign_norm_inplace(&mut self) -> i8 {
        for &x in self.iter() {
            if x != 0 {
                if x > 0 {
                    return 1;
                }
                for v in self.iter_mut() {
                    *v = -*v;
                }
                return -1;
            }
        }
        0
    }

    #[inline(always)]
    fn add_bounded(&self, other: &Self, max_abs: i16) -> Option<Self> {
        let mut out = [0i16; 16];
        for c in 0..16 {
            let v = self[c] + other[c];
            if v.abs() > max_abs {
                return None;
            }
            out[c] = v;
        }
        Some(out)
    }

    #[inline(always)]
    fn sub_bounded(&self, other: &Self, max_abs: i16) -> Option<Self> {
        let mut out = [0i16; 16];
        for c in 0..16 {
            let v = self[c] - other[c];
            if v.abs() > max_abs {
                return None;
            }
            out[c] = v;
        }
        Some(out)
    }

    #[inline(always)]
    fn score_unsolved(&self, unsolved_vecs: &[Self], unsolved_l1: &[i32], use_avx512: bool) -> i64 {
        #[cfg(target_arch = "x86_64")]
        if use_avx512 {
            return unsafe { simd::score_signed_bp_i16_16_avx512(self, unsolved_vecs, unsolved_l1) };
        }
        let _ = use_avx512;
        simd::score_signed_bp_i16_16_portable(self, unsolved_vecs, unsolved_l1)
    }

    #[inline(always)]
    fn first_nz_pair(&self) -> (usize, Option<usize>) {
        let mut first = usize::MAX;
        for (c, &v) in self.iter().enumerate() {
            if v != 0 {
                if first == usize::MAX {
                    first = c;
                } else {
                    return (first, Some(c));
                }
            }
        }
        (first, None)
    }

    #[inline(always)]
    fn same_sign(&self, c0: usize, c1: usize) -> i8 {
        if (self[c0] > 0) == (self[c1] > 0) { 1 } else { -1 }
    }

    #[inline(always)]
    fn double_unit(c0: usize) -> Self {
        let mut out = [0i16; 16];
        out[c0] = 2;
        out
    }
}

impl SignedBpVec for [i16; 32] {
    #[inline(always)]
    fn from_slice(src: &[i64]) -> Option<Self> {
        let mut out = [0i16; 32];
        for (i, &v) in src.iter().enumerate() {
            if v.abs() > 4096 {
                return None;
            }
            out[i] = v as i16;
        }
        Some(out)
    }

    #[inline(always)]
    fn unit(j: usize) -> Self {
        let mut out = [0i16; 32];
        out[j] = 1;
        out
    }

    #[inline(always)]
    fn hash_fast(&self) -> u64 {
        hash_i16_32(self)
    }

    #[inline(always)]
    fn l1(&self) -> i32 {
        simd::l1_i16_32_portable(self)
    }

    #[inline(always)]
    fn max_abs_lane(&self) -> i16 {
        let mut m = 0i16;
        for &x in self {
            let a = x.abs();
            if a > m {
                m = a;
            }
        }
        m
    }

    #[inline(always)]
    fn sign_norm_inplace(&mut self) -> i8 {
        for &x in self.iter() {
            if x != 0 {
                if x > 0 {
                    return 1;
                }
                for v in self.iter_mut() {
                    *v = -*v;
                }
                return -1;
            }
        }
        0
    }

    #[inline(always)]
    fn add_bounded(&self, other: &Self, max_abs: i16) -> Option<Self> {
        let mut out = [0i16; 32];
        for c in 0..32 {
            let v = self[c] + other[c];
            if v.abs() > max_abs {
                return None;
            }
            out[c] = v;
        }
        Some(out)
    }

    #[inline(always)]
    fn sub_bounded(&self, other: &Self, max_abs: i16) -> Option<Self> {
        let mut out = [0i16; 32];
        for c in 0..32 {
            let v = self[c] - other[c];
            if v.abs() > max_abs {
                return None;
            }
            out[c] = v;
        }
        Some(out)
    }

    #[inline(always)]
    fn score_unsolved(&self, unsolved_vecs: &[Self], unsolved_l1: &[i32], use_avx512: bool) -> i64 {
        #[cfg(target_arch = "x86_64")]
        if use_avx512 {
            return unsafe { simd::score_signed_bp_i16_32_avx512(self, unsolved_vecs, unsolved_l1) };
        }
        let _ = use_avx512;
        simd::score_signed_bp_i16_32_portable(self, unsolved_vecs, unsolved_l1)
    }

    #[inline(always)]
    fn first_nz_pair(&self) -> (usize, Option<usize>) {
        let mut first = usize::MAX;
        for (c, &v) in self.iter().enumerate() {
            if v != 0 {
                if first == usize::MAX {
                    first = c;
                } else {
                    return (first, Some(c));
                }
            }
        }
        (first, None)
    }

    #[inline(always)]
    fn same_sign(&self, c0: usize, c1: usize) -> i8 {
        if (self[c0] > 0) == (self[c1] > 0) { 1 } else { -1 }
    }

    #[inline(always)]
    fn double_unit(c0: usize) -> Self {
        let mut out = [0i16; 32];
        out[c0] = 2;
        out
    }
}

pub(crate) struct SignedBpScratch<V: Copy + Eq + Default> {
    base: Vec<V>,
    base_map: EpochMap<V, u32>,
    t_lookup: EpochMap<V, u32>,
    target_next: Vec<u32>,
    target_pos: Vec<u32>,
    target_sgn: Vec<i8>,
    t_orig_sign: Vec<i8>,
    t_vecs: Vec<V>,
    unsolved_vecs: Vec<V>,
    unsolved_l1: Vec<i32>,
    unsolved_row: Vec<usize>,
    done: Vec<bool>,
    outputs: Vec<(usize, i8)>,
    d1_queue: Vec<(usize, usize, i8, V, u64)>,
    best_cands: Vec<(i64, usize, usize, i8, V)>,
    gates: Vec<IntGate>,
}

impl<V: Copy + Eq + Default> SignedBpScratch<V> {
    pub(crate) fn new(m: usize) -> Self {
        let cap = (m + 64).max(128);
        Self {
            base: Vec::with_capacity(cap + 128),
            base_map: EpochMap::with_capacity_pow2(512),
            t_lookup: EpochMap::with_capacity_pow2((m * 4).next_power_of_two().max(128)),
            target_next: Vec::with_capacity(m),
            target_pos: Vec::with_capacity(m),
            target_sgn: Vec::with_capacity(m),
            t_orig_sign: Vec::with_capacity(m),
            t_vecs: Vec::with_capacity(m),
            unsolved_vecs: Vec::with_capacity(m),
            unsolved_l1: Vec::with_capacity(m),
            unsolved_row: Vec::with_capacity(m),
            done: Vec::with_capacity(m),
            outputs: Vec::with_capacity(m),
            d1_queue: Vec::with_capacity(64),
            best_cands: Vec::with_capacity(16),
            gates: Vec::with_capacity(128),
        }
    }
}

/// Returns `None` if any target entry overflows the compact `i16` range (caller falls back to `Vec<i64>`).
/// Returns `Some(None)` if the trial hit `cutoff`.
#[allow(clippy::too_many_arguments)]
fn solve_once_signed_bp_compact<const N: usize>(
    n_in: usize,
    targets_in: &[Vec<i64>],
    out_scales: &[BigRat],
    allow_row_sign: bool,
    rng: &mut Rng,
    top_k: usize,
    cutoff: usize,
    sc: &mut SignedBpScratch<[i16; N]>,
) -> Option<Option<IntCircuit>>
where
    [i16; N]: SignedBpVec,
{
    let m = targets_in.len();
    sc.base.clear();
    sc.base_map.clear();
    sc.t_lookup.clear();
    sc.target_next.clear();
    sc.target_pos.clear();
    sc.target_sgn.clear();
    sc.t_orig_sign.clear();
    sc.t_vecs.clear();
    sc.unsolved_vecs.clear();
    sc.unsolved_l1.clear();
    sc.unsolved_row.clear();
    sc.done.clear();
    sc.outputs.clear();
    sc.d1_queue.clear();
    sc.gates.clear();

    sc.target_next.resize(m, u32::MAX);
    sc.target_pos.resize(m, u32::MAX);
    sc.target_sgn.resize(m, 1);
    sc.t_orig_sign.resize(m, 1);
    sc.done.resize(m, false);
    sc.outputs.resize(m, (0, 1));

    for j in 0..n_in {
        let e = <[i16; N] as SignedBpVec>::unit(j);
        sc.base_map.insert(e, e.hash_fast(), j as u32);
        sc.base.push(e);
    }

    let mut max_abs = 1i16;
    for (r, row) in targets_in.iter().enumerate() {
        let mut v = <[i16; N] as SignedBpVec>::from_slice(row)?;
        if allow_row_sign {
            let sgn = v.sign_norm_inplace();
            sc.t_orig_sign[r] = if sgn == 0 { 1 } else { sgn };
        }
        sc.t_vecs.push(v);
        let mut ck = v;
        let sgn = ck.sign_norm_inplace();
        if sgn == 0 {
            sc.done[r] = true;
            continue;
        }
        let ma = ck.max_abs_lane();
        if ma > max_abs {
            max_abs = ma;
        }
        let h = ck.hash_fast();
        if let Some(idx) = sc.base_map.get(&ck, h) {
            sc.done[r] = true;
            sc.outputs[r] = (idx as usize, if allow_row_sign { sc.t_orig_sign[r] * sgn } else { sgn });
        } else {
            sc.target_sgn[r] = sgn;
            let pos = sc.unsolved_vecs.len() as u32;
            sc.target_pos[r] = pos;
            sc.unsolved_vecs.push(v);
            sc.unsolved_l1.push(v.l1());
            sc.unsolved_row.push(r);
            let prev = sc.t_lookup.insert(ck, h, r as u32);
            sc.target_next[r] = prev.unwrap_or(u32::MAX);
        }
    }

    let cap_abs = max_abs.saturating_mul(2).max(4);
    let max_cand_abs = max_abs;

    let push_d1_for_wire = |wid: usize, sc: &mut SignedBpScratch<[i16; N]>| {
        let vw = sc.base[wid];
        for j in 0..=wid {
            let vj = sc.base[j];
            if let Some(mut sum) = vw.add_bounded(&vj, cap_abs)
                && sum.sign_norm_inplace() != 0 {
                    let h = sum.hash_fast();
                    if sc.t_lookup.contains_key(&sum, h) {
                        sc.d1_queue.push((wid, j, 1, sum, h));
                    }
                }
            if j == wid {
                continue;
            }
            if let Some(mut diff) = vw.sub_bounded(&vj, cap_abs)
                && diff.sign_norm_inplace() != 0 {
                    let h = diff.hash_fast();
                    if sc.t_lookup.contains_key(&diff, h) {
                        sc.d1_queue.push((wid, j, -1, diff, h));
                    }
                }
        }
    };

    for wid in 0..n_in {
        push_d1_for_wire(wid, sc);
    }

    let add_wire = |a: usize,
                    b: usize,
                    sign: i8,
                    ck: [i16; N],
                    wsgn: i8,
                    sc: &mut SignedBpScratch<[i16; N]>| {
        let wid = sc.base.len();
        let (ga, gb, gsign, eff_wsgn) = if wsgn >= 0 {
            (a, b, sign, 1i8)
        } else if sign < 0 {
            (b, a, -1i8, 1i8)
        } else {
            (a, b, 1i8, -1i8)
        };
        sc.gates.push(IntGate { a: ga, b: gb, sign: gsign });
        let h = ck.hash_fast();
        sc.base_map.insert(ck, h, wid as u32);
        sc.base.push(ck);
        if let Some(mut r_u32) = sc.t_lookup.remove(&ck, h) {
            while r_u32 != u32::MAX {
                let r = r_u32 as usize;
                let next = sc.target_next[r];
                if !sc.done[r] {
                    sc.done[r] = true;
                    let tsgn = sc.target_sgn[r];
                    let os = if allow_row_sign {
                        sc.t_orig_sign[r] * tsgn * eff_wsgn
                    } else {
                        tsgn * eff_wsgn
                    };
                    sc.outputs[r] = (wid, os);
                    let pos = sc.target_pos[r] as usize;
                    let last = sc.unsolved_vecs.len() - 1;
                    sc.unsolved_vecs.swap_remove(pos);
                    sc.unsolved_l1.swap_remove(pos);
                    sc.unsolved_row.swap_remove(pos);
                    if pos < last {
                        let moved_r = sc.unsolved_row[pos];
                        sc.target_pos[moved_r] = pos as u32;
                    }
                    sc.target_pos[r] = u32::MAX;
                }
                r_u32 = next;
            }
        }
        push_d1_for_wire(wid, sc);
    };

    let max_gates = cutoff.min(m.saturating_mul(16).saturating_add(128));
    let use_avx512 = simd::use_avx512();
    while !sc.unsolved_vecs.is_empty() {
        if sc.gates.len() >= max_gates {
            return Some(None);
        }
        sc.d1_queue.retain(|e| sc.t_lookup.contains_key(&e.3, e.4));
        if !sc.d1_queue.is_empty() {
            let pick = if sc.d1_queue.len() == 1 {
                0
            } else {
                rng.gen_range_usize(sc.d1_queue.len())
            };
            let (a, b, sgn, ck, _) = sc.d1_queue[pick];
            let raw = if sgn >= 0 {
                sc.base[a].add_bounded(&sc.base[b], cap_abs)
            } else {
                sc.base[a].sub_bounded(&sc.base[b], cap_abs)
            };
            let mut rv = raw.unwrap_or(ck);
            let wsgn = rv.sign_norm_inplace();
            add_wire(a, b, sgn, ck, if wsgn == 0 { 1 } else { wsgn }, sc);
            continue;
        }

        let nb = sc.base.len();
        sc.best_cands.clear();
        let sample_all = nb <= 36;
        let max_pairs = if sample_all { usize::MAX } else { 420 };
        let mut tried = 0usize;
        let k_lim = top_k.max(1);
        'outer: for i in 0..nb {
            let vi = sc.base[i];
            for j in (i + 1)..nb {
                if !sample_all && rng.gen_bool(0.45) {
                    continue;
                }
                let vj = sc.base[j];
                for &sgn in &[1i8, -1i8] {
                    let cand_opt = if sgn > 0 {
                        vi.add_bounded(&vj, max_cand_abs)
                    } else {
                        vi.sub_bounded(&vj, max_cand_abs)
                    };
                    let Some(mut ck) = cand_opt else { continue };
                    let wsgn = ck.sign_norm_inplace();
                    if wsgn == 0 || ck.l1() < 2 {
                        continue;
                    }
                    let h = ck.hash_fast();
                    if sc.base_map.contains_key(&ck, h) {
                        continue;
                    }
                    let score = ck.score_unsolved(&sc.unsolved_vecs, &sc.unsolved_l1, use_avx512);
                    if score > 0 {
                        if sc.best_cands.len() < k_lim {
                            sc.best_cands.push((score, i, j, sgn, ck));
                            sc.best_cands.sort_unstable_by_key(|x| std::cmp::Reverse(x.0));
                        } else if score > sc.best_cands[k_lim - 1].0 {
                            sc.best_cands[k_lim - 1] = (score, i, j, sgn, ck);
                            sc.best_cands.sort_unstable_by_key(|x| std::cmp::Reverse(x.0));
                        }
                    }
                    tried += 1;
                    if tried >= max_pairs {
                        break 'outer;
                    }
                }
            }
        }

        if sc.best_cands.is_empty() {
            let r = sc.unsolved_row[0];
            let tr = sc.t_vecs[r];
            let (c0, c1_opt) = tr.first_nz_pair();
            if c0 == usize::MAX {
                let pos = sc.target_pos[r] as usize;
                let last = sc.unsolved_vecs.len() - 1;
                sc.unsolved_vecs.swap_remove(pos);
                sc.unsolved_l1.swap_remove(pos);
                sc.unsolved_row.swap_remove(pos);
                if pos < last {
                    let moved_r = sc.unsolved_row[pos];
                    sc.target_pos[moved_r] = pos as u32;
                }
                sc.done[r] = true;
            } else if let Some(c1) = c1_opt {
                let sgn = tr.same_sign(c0, c1);
                let mut ck = if sgn > 0 {
                    sc.base[c0].add_bounded(&sc.base[c1], cap_abs)?
                } else {
                    sc.base[c0].sub_bounded(&sc.base[c1], cap_abs)?
                };
                let wsgn = ck.sign_norm_inplace();
                let h = ck.hash_fast();
                if sc.base_map.contains_key(&ck, h) {
                    return Some(None);
                }
                add_wire(c0, c1, sgn, ck, if wsgn == 0 { 1 } else { wsgn }, sc);
            } else {
                let ck = <[i16; N] as SignedBpVec>::double_unit(c0);
                let h = ck.hash_fast();
                if sc.base_map.contains_key(&ck, h) {
                    return Some(None);
                }
                add_wire(c0, c0, 1, ck, 1, sc);
            }
        } else {
            let pick = if sc.best_cands.len() == 1 {
                0
            } else {
                rng.gen_range_usize(sc.best_cands.len().min(k_lim))
            };
            let (_, a, b, sgn, ck) = sc.best_cands[pick];
            let mut rv = if sgn > 0 {
                sc.base[a].add_bounded(&sc.base[b], cap_abs)?
            } else {
                sc.base[a].sub_bounded(&sc.base[b], cap_abs)?
            };
            let wsgn = rv.sign_norm_inplace();
            add_wire(a, b, sgn, ck, if wsgn == 0 { 1 } else { wsgn }, sc);
        }
    }

    Some(Some(IntCircuit {
        n_in,
        gates: sc.gates.clone(),
        outputs: sc.outputs.clone(),
        out_scales: out_scales.to_vec(),
    }))
}

fn solve_once_signed_bp_general(
    n_in: usize,
    targets_in: &[Vec<i64>],
    out_scales: &[BigRat],
    allow_row_sign: bool,
    rng: &mut Rng,
    top_k: usize,
    cutoff: usize,
) -> Option<IntCircuit> {
    let m = targets_in.len();
    let mut base: Vec<Vec<i64>> = Vec::with_capacity(n_in + 128);
    let mut base_map: HashMap<Vec<i64>, usize> = HashMap::with_capacity(n_in + 128);
    for j in 0..n_in {
        let mut e = vec![0i64; n_in];
        e[j] = 1;
        base_map.insert(e.clone(), j);
        base.push(e);
    }
    let vec_key = |v: &[i64]| -> (Vec<i64>, i8) {
        let sgn = v
            .iter()
            .find(|&&x| x != 0)
            .map(|&x| if x > 0 { 1i8 } else { -1i8 })
            .unwrap_or(1i8);
        (v.iter().map(|&x| x * sgn as i64).collect(), sgn)
    };
    let mut t_vecs: Vec<Vec<i64>> = Vec::with_capacity(m);
    let mut t_sign: Vec<i8> = vec![1; m];
    for (r, row) in targets_in.iter().enumerate() {
        if allow_row_sign {
            let sgn = row
                .iter()
                .find(|&&v| v != 0)
                .map(|&v| if v > 0 { 1i8 } else { -1i8 })
                .unwrap_or(1i8);
            t_sign[r] = sgn;
            t_vecs.push(row.iter().map(|&v| v * sgn as i64).collect());
        } else {
            t_vecs.push(row.clone());
        }
    }

    let mut gates: Vec<IntGate> = Vec::new();
    let mut outputs: Vec<(usize, i8)> = vec![(0, 1); m];
    let mut done = vec![false; m];
    let mut rem_targets = 0usize;
    let mut max_abs = 1i64;
    let mut t_lookup: HashMap<Vec<i64>, Vec<(usize, i8)>> = HashMap::new();

    for r in 0..m {
        let (ck, sgn) = vec_key(&t_vecs[r]);
        if ck.iter().all(|&x| x == 0) {
            done[r] = true;
            continue;
        }
        for &v in &ck {
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
        }
        if let Some(&idx) = base_map.get(&ck) {
            done[r] = true;
            outputs[r] = (idx, if allow_row_sign { t_sign[r] * sgn } else { sgn });
        } else {
            t_lookup.entry(ck).or_default().push((r, sgn));
            rem_targets += 1;
        }
    }
    let cap_abs = max_abs.saturating_mul(2).max(4);
    let mut cand_buf = vec![0i64; n_in];
    let mut tmp_key = vec![0i64; n_in];

    let add_wire = |v: Vec<i64>,
                    a: usize,
                    b: usize,
                    sign: i8,
                    base: &mut Vec<Vec<i64>>,
                    base_map: &mut HashMap<Vec<i64>, usize>,
                    gates: &mut Vec<IntGate>,
                    done: &mut [bool],
                    outputs: &mut [(usize, i8)],
                    t_lookup: &mut HashMap<Vec<i64>, Vec<(usize, i8)>>,
                    rem_targets: &mut usize| {
        let wid = base.len();
        let sgn = v
            .iter()
            .find(|&&x| x != 0)
            .map(|&x| if x > 0 { 1i8 } else { -1i8 })
            .unwrap_or(1i8);
        let ck: Vec<i64> = v.iter().map(|&x| x * sgn as i64).collect();
        let (ga, gb, gsign, wsgn) = if sgn >= 0 {
            (a, b, sign, 1i8)
        } else if sign < 0 {
            (b, a, -1i8, 1i8)
        } else {
            (a, b, 1i8, -1i8)
        };
        gates.push(IntGate { a: ga, b: gb, sign: gsign });
        base_map.insert(ck.clone(), wid);
        base.push(ck.clone());
        if let Some(hits) = t_lookup.remove(&ck) {
            for (r, tsgn) in hits {
                if !done[r] {
                    done[r] = true;
                    *rem_targets -= 1;
                    let os = if allow_row_sign {
                        t_sign[r] * tsgn * wsgn
                    } else {
                        tsgn * wsgn
                    };
                    outputs[r] = (wid, os);
                }
            }
        }
    };

    let max_gates = cutoff.min(m.saturating_mul(16).saturating_add(128));
    while rem_targets > 0 {
        if gates.len() >= max_gates {
            return None;
        }
        let nb = base.len();
        let mut d1_cands: Vec<(usize, usize, i8)> = Vec::new();
        for i in 0..nb {
            for j in i..nb {
                let mut ok_p = true;
                let mut fnz_p = 0i64;
                for c in 0..n_in {
                    let vv = base[i][c].saturating_add(base[j][c]);
                    if vv.abs() > cap_abs {
                        ok_p = false;
                        break;
                    }
                    cand_buf[c] = vv;
                    if fnz_p == 0 && vv != 0 {
                        fnz_p = vv;
                    }
                }
                if ok_p && fnz_p != 0 {
                    let s = fnz_p.signum();
                    for c in 0..n_in {
                        tmp_key[c] = cand_buf[c] * s;
                    }
                    if t_lookup.contains_key(&tmp_key) {
                        d1_cands.push((i, j, 1));
                    }
                }
                if i == j {
                    continue;
                }
                let mut ok_m = true;
                let mut fnz_m = 0i64;
                for c in 0..n_in {
                    let vv = base[i][c].saturating_sub(base[j][c]);
                    if vv.abs() > cap_abs {
                        ok_m = false;
                        break;
                    }
                    cand_buf[c] = vv;
                    if fnz_m == 0 && vv != 0 {
                        fnz_m = vv;
                    }
                }
                if ok_m && fnz_m != 0 {
                    let s = fnz_m.signum();
                    for c in 0..n_in {
                        tmp_key[c] = cand_buf[c] * s;
                    }
                    if t_lookup.contains_key(&tmp_key) {
                        d1_cands.push((i, j, -1));
                    }
                }
            }
        }
        if !d1_cands.is_empty() {
            let (a, b, sgn) = d1_cands[rng.gen_range_usize(d1_cands.len())];
            let v: Vec<i64> = (0..n_in)
                .map(|c| base[a][c] + (sgn as i64) * base[b][c])
                .collect();
            add_wire(
                v,
                a,
                b,
                sgn,
                &mut base,
                &mut base_map,
                &mut gates,
                &mut done,
                &mut outputs,
                &mut t_lookup,
                &mut rem_targets,
            );
            continue;
        }
        let unsolved: Vec<usize> = (0..m).filter(|&r| !done[r]).collect();
        let mut best_cands: Vec<(i64, usize, usize, i8)> = Vec::new();
        let sample_all = nb <= 36;
        let max_pairs = if sample_all { usize::MAX } else { 420 };
        let mut tried = 0usize;
        'outer: for i in 0..nb {
            for j in (i + 1)..nb {
                if !sample_all && rng.gen_bool(0.45) {
                    continue;
                }
                for &sgn in &[1i8, -1i8] {
                    let mut ok = true;
                    let mut fnz = 0i64;
                    let mut c_l1 = 0i64;
                    for c in 0..n_in {
                        let vv = base[i][c] + (sgn as i64) * base[j][c];
                        let av = vv.abs();
                        if av > max_abs {
                            ok = false;
                            break;
                        }
                        cand_buf[c] = vv;
                        c_l1 += av;
                        if fnz == 0 && vv != 0 {
                            fnz = vv;
                        }
                    }
                    if !ok || fnz == 0 || c_l1 < 2 {
                        continue;
                    }
                    let s = fnz.signum();
                    for c in 0..n_in {
                        tmp_key[c] = cand_buf[c] * s;
                    }
                    if base_map.contains_key(&tmp_key) {
                        continue;
                    }
                    let mut score = 0i64;
                    for &r in &unsolved {
                        let tr = &t_vecs[r];
                        let mut dp = 0i64;
                        let mut dm = 0i64;
                        let mut t_l1 = 0i64;
                        for c in 0..n_in {
                            let tc = tr[c];
                            let kc = tmp_key[c];
                            let at = tc.abs();
                            t_l1 += at;
                            dp += at - (tc - kc).abs();
                            dm += at - (tc + kc).abs();
                        }
                        let gain = dp.max(dm);
                        if gain > 0 {
                            let rem_l1 = t_l1 - gain;
                            score += gain * 4;
                            if rem_l1 <= 1 {
                                score += 60;
                            } else if rem_l1 == 2 {
                                score += 20;
                            }
                        }
                    }
                    if score > 0 {
                        if best_cands.len() < top_k {
                            best_cands.push((score, i, j, sgn));
                            best_cands.sort_unstable_by_key(|x| std::cmp::Reverse(x.0));
                        } else if score > best_cands[top_k - 1].0 {
                            best_cands[top_k - 1] = (score, i, j, sgn);
                            best_cands.sort_unstable_by_key(|x| std::cmp::Reverse(x.0));
                        }
                    }
                    tried += 1;
                    if tried >= max_pairs {
                        break 'outer;
                    }
                }
            }
        }
        if best_cands.is_empty() {
            let r = unsolved[0];
            let tr = &t_vecs[r];
            let nz_cols: Vec<usize> = (0..n_in).filter(|&c| tr[c] != 0).collect();
            if nz_cols.is_empty() {
                done[r] = true;
                rem_targets -= 1;
            } else if nz_cols.len() < 2 {
                let c0 = nz_cols[0];
                let v: Vec<i64> = (0..n_in).map(|c| if c == c0 { 2 } else { 0 }).collect();
                if base_map.contains_key(&v) {
                    return None;
                }
                add_wire(
                    v,
                    c0,
                    c0,
                    1,
                    &mut base,
                    &mut base_map,
                    &mut gates,
                    &mut done,
                    &mut outputs,
                    &mut t_lookup,
                    &mut rem_targets,
                );
            } else {
                let (c0, c1) = (nz_cols[0], nz_cols[1]);
                let sgn = if (tr[c0] > 0) == (tr[c1] > 0) { 1i8 } else { -1i8 };
                let v: Vec<i64> = (0..n_in)
                    .map(|c| base[c0][c] + (sgn as i64) * base[c1][c])
                    .collect();
                let (ck, _) = vec_key(&v);
                if base_map.contains_key(&ck) {
                    return None;
                }
                add_wire(
                    v,
                    c0,
                    c1,
                    sgn,
                    &mut base,
                    &mut base_map,
                    &mut gates,
                    &mut done,
                    &mut outputs,
                    &mut t_lookup,
                    &mut rem_targets,
                );
            }
        } else {
            let pick = if best_cands.len() == 1 {
                0
            } else {
                rng.gen_range_usize(best_cands.len().min(top_k.max(1)))
            };
            let (_, a, b, sgn) = best_cands[pick];
            let v: Vec<i64> = (0..n_in)
                .map(|c| base[a][c] + (sgn as i64) * base[b][c])
                .collect();
            add_wire(
                v,
                a,
                b,
                sgn,
                &mut base,
                &mut base_map,
                &mut gates,
                &mut done,
                &mut outputs,
                &mut t_lookup,
                &mut rem_targets,
            );
        }
    }
    Some(IntCircuit {
        n_in,
        gates,
        outputs,
        out_scales: out_scales.to_vec(),
    })
}

/// **Internal DAG shift / scalar hoisting:**
/// For a rational matrix `M` (especially dyadic `Z[1/2]` matrices like `48_201_L`,
/// `48_203-16CoB_L`, `48_203-d18-CoB_L`), extract repeated fractional sub-vectors
/// `w_k = sum(c_j * i_j) / d` (e.g., `(i0 + i3 + i4 + i7)/2` or `(i1 + i3)/2`) that
/// appear identically (up to sign) in `>= 2` rows (or even 1 row if it strictly lowers
/// scaling count vs per-row scaling!).
///
/// Returns `Some(Circuit)` if hoisted synthesis produces a strictly valid circuit.
fn try_hoist_fractional_cosets(mat: &SmsMatrix, ring: RingKind, cfg: &OptQConfig) -> Option<Circuit> {
    let rows = mat.rows;
    let cols = mat.cols;
    // Group non-integer entries of each row by their exact reduced denominator `d > 1`.
    // Signature: (denominator, canonical sorted (col, numerator) of the fractional part).
    let mut coset_counts: BTreeMap<(BigUint, Vec<(usize, bool, BigUint)>), Vec<(usize, i8)>> =
        BTreeMap::new();
    let mut row_fracs: Vec<Vec<(BigUint, Vec<(usize, bool, BigUint)>, i8)>> = vec![Vec::new(); rows];

    for r in 0..rows {
        let mut by_den: BTreeMap<BigUint, Vec<(usize, BigRat)>> = BTreeMap::new();
        for c in 0..cols {
            let v = mat.at(r, c);
            if !v.is_zero() && !v.den.is_one() {
                by_den.entry(v.den.clone()).or_default().push((c, v.clone()));
            }
        }
        for (den, entries) in by_den {
            if entries.len() < 2 {
                continue;
            }
            // Canonicalize numerator signs (first entry positive) so `+w` and `-w` match!
            let lead_neg = entries[0].1.neg;
            let sgn = if lead_neg { -1i8 } else { 1i8 };
            let key_vec: Vec<(usize, bool, BigUint)> = entries
                .iter()
                .map(|(c, v)| (*c, v.neg ^ lead_neg, v.num.clone()))
                .collect();
            let key = (den.clone(), key_vec.clone());
            coset_counts.entry(key).or_default().push((r, sgn));
            row_fracs[r].push((den, key_vec, sgn));
        }
    }

    // Select disjoint fractional cosets (preferring highest reuse, then smallest weight).
    let mut cands: Vec<((BigUint, Vec<(usize, bool, BigUint)>), Vec<(usize, i8)>)> = coset_counts
        .into_iter()
        .filter(|(_, uses)| uses.len() >= 2)
        .collect();
    if cands.is_empty() {
        return None;
    }
    cands.sort_by_key(|((_, vec), uses)| (std::cmp::Reverse(uses.len()), vec.len()));

    let mut chosen: Vec<(BigUint, Vec<(usize, bool, BigUint)>)> = Vec::new();
    let mut aug_rows: Vec<Vec<BigRat>> = (0..rows).map(|r| mat.row_slice(r).to_vec()).collect();
    for ((den, vec), _uses) in cands {
        // Compute exact coset vector `w = sum(c_j / den * e_j)`.
        let mut w_entries = vec![BigRat::zero(); cols];
        for (c, neg, num) in &vec {
            w_entries[*c] = BigRat::normalize(*neg, num.clone(), den.clone());
        }
        // Check which rows still contain `+w` or `-w` verbatim on those columns.
        let mut matched: Vec<(usize, i8)> = Vec::new();
        for (r, row) in aug_rows.iter().enumerate() {
            let mut pos_ok = true;
            let mut neg_ok = true;
            for (c, _, _) in &vec {
                if row[*c] != w_entries[*c] {
                    pos_ok = false;
                }
                if row[*c] != w_entries[*c].neg() {
                    neg_ok = false;
                }
            }
            if pos_ok {
                matched.push((r, 1));
            } else if neg_ok {
                matched.push((r, -1));
            }
        }
        if matched.len() < 2 {
            continue;
        }
        let coset_id = chosen.len();
        chosen.push((den, vec));
        // Extend all augmented rows with the new coset column (initially 0).
        for row in &mut aug_rows {
            row.push(BigRat::zero());
        }
        for (r, sgn) in matched {
            let (_, ref cvec) = chosen[coset_id];
            for (c, _, _) in cvec {
                aug_rows[r][*c] = BigRat::zero();
            }
            aug_rows[r][cols + coset_id] = BigRat::from_i64(sgn as i64);
        }
    }
    if chosen.is_empty() {
        return None;
    }

    // Build augmented integer matrix (now pure integer if all denominators were hoisted!).
    let aug_cols = cols + chosen.len();
    let mut aug_data = Vec::with_capacity(rows * aug_cols);
    for row in &aug_rows {
        aug_data.extend(row.iter().cloned());
    }
    let aug_mat = SmsMatrix { rows, cols: aug_cols, kind: mat.kind, data: aug_data };

    // Synthesize each hoisted coset node `w_k = (sum num_j * i_j) / den` (sharing sub-expressions too!).
    let mut prefix_ops: Vec<LinearOp> = Vec::new();
    let mut coset_sigs: Vec<usize> = Vec::with_capacity(chosen.len());
    for (den, cvec) in &chosen {
        // Check if all numerators are 1 (the common dyadic case like `(i0+i3+i4+i7)/2`).
        let mut cur_sig: Option<usize> = None;
        for (c, neg, num) in cvec {
            let term_sig = if num.is_one() {
                *c
            } else {
                let id = cols + prefix_ops.len();
                prefix_ops.push(LinearOp::Scale(*c, BigRat::normalize(false, num.clone(), BigUint::one())));
                id
            };
            cur_sig = Some(match cur_sig {
                None => {
                    if *neg {
                        let id = cols + prefix_ops.len();
                        prefix_ops.push(LinearOp::Neg(term_sig));
                        id
                    } else {
                        term_sig
                    }
                }
                Some(acc) => {
                    let id = cols + prefix_ops.len();
                    if *neg {
                        prefix_ops.push(LinearOp::Sub(acc, term_sig));
                    } else {
                        prefix_ops.push(LinearOp::Add(acc, term_sig));
                    }
                    id
                }
            });
        }
        let sum_sig = cur_sig?;
        let scaled_id = cols + prefix_ops.len();
        prefix_ops.push(LinearOp::Scale(sum_sig, BigRat::normalize(false, BigUint::one(), den.clone())));
        coset_sigs.push(scaled_id);
    }

    // Synthesize the augmented matrix (`rows x (cols + chosen.len())`).
    let aug_cfg = OptQConfig { hoist_scales: false, ..cfg.clone() };
    let aug_circ = synthesize_q_matrix_direct(&aug_mat, ring, &aug_cfg).ok()?;

    // Stitch `prefix_ops` (which defines `coset_sigs`) into `aug_circ`.
    let n_prefix = prefix_ops.len();
    let map_aug_sig = |s: usize| -> usize {
        if s < cols {
            s
        } else if s < aug_cols {
            coset_sigs[s - cols]
        } else {
            cols + n_prefix + (s - aug_cols)
        }
    };
    let mut ops = prefix_ops;
    for op in &aug_circ.ops {
        ops.push(match op {
            LinearOp::Add(a, b) => LinearOp::Add(map_aug_sig(*a), map_aug_sig(*b)),
            LinearOp::Sub(a, b) => LinearOp::Sub(map_aug_sig(*a), map_aug_sig(*b)),
            LinearOp::Neg(a) => LinearOp::Neg(map_aug_sig(*a)),
            LinearOp::Scale(a, c) => LinearOp::Scale(map_aug_sig(*a), c.clone()),
        });
    }
    let outputs = aug_circ
        .outputs
        .iter()
        .map(|o| o.as_ref().map(|(s, c)| (map_aug_sig(*s), c.clone())))
        .collect();
    let stitched = Circuit::new(cols, ring, ops, outputs)
        .optimize_peephole()
        .eliminate_unary_negs(cfg.allow_row_sign, cfg.seed);
    Some(stitched)
}

/// Also try **column-level scale hoisting**: if column `c` has all nonzero entries divisible
/// by the same non-unit factor `s` (e.g., `1/2`, `1/3`), hoist `s * i_c` once!
fn try_hoist_column_scales(mat: &SmsMatrix, ring: RingKind, cfg: &OptQConfig) -> Option<Circuit> {
    let rows = mat.rows;
    let cols = mat.cols;
    let mut col_scales: Vec<BigRat> = vec![BigRat::one(); cols];
    let mut any_hoisted = false;
    for c in 0..cols {
        let mut lcm_den = 1u128;
        let mut g_num = 0u128;
        let mut nz = 0usize;
        let mut ok = true;
        for r in 0..rows {
            let v = mat.at(r, c);
            if v.is_zero() {
                continue;
            }
            nz += 1;
            let (Some(n), Some(d)) = (v.num.to_u128(), v.den.to_u128()) else {
                ok = false;
                break;
            };
            let Some(l) = crate::algebra::lcm_u128(lcm_den, d) else {
                ok = false;
                break;
            };
            lcm_den = l;
            g_num = if g_num == 0 { n } else { crate::algebra::gcd_u128(g_num, n) };
        }
        if ok && nz >= 2 && (lcm_den > 1 || g_num > 1) {
            let sc = BigRat::normalize(false, BigUint::from_u128(g_num), BigUint::from_u128(lcm_den));
            if !sc.is_one() {
                col_scales[c] = sc;
                any_hoisted = true;
            }
        }
    }
    if !any_hoisted {
        return None;
    }
    let mut scaled_data = vec![BigRat::zero(); rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let v = mat.at(r, c);
            if !v.is_zero() {
                scaled_data[r * cols + c] = v.div(&col_scales[c]);
            }
        }
    }
    let scaled_mat = SmsMatrix { rows, cols, kind: mat.kind, data: scaled_data };
    let aug_cfg = OptQConfig { hoist_scales: false, ..cfg.clone() };
    let inner = synthesize_q_matrix_direct(&scaled_mat, ring, &aug_cfg).ok()?;
    let mut prefix = Vec::new();
    let mut in_map = vec![0usize; cols];
    for (c, sc) in col_scales.iter().enumerate() {
        if sc.is_one() {
            in_map[c] = c;
        } else {
            let id = cols + prefix.len();
            prefix.push(LinearOp::Scale(c, sc.clone()));
            in_map[c] = id;
        }
    }
    let n_pref = prefix.len();
    let map_s = |s: usize| if s < cols { in_map[s] } else { s + n_pref };
    let mut ops = prefix;
    for op in &inner.ops {
        ops.push(match op {
            LinearOp::Add(a, b) => LinearOp::Add(map_s(*a), map_s(*b)),
            LinearOp::Sub(a, b) => LinearOp::Sub(map_s(*a), map_s(*b)),
            LinearOp::Neg(a) => LinearOp::Neg(map_s(*a)),
            LinearOp::Scale(a, c) => LinearOp::Scale(map_s(*a), c.clone()),
        });
    }
    let outputs = inner
        .outputs
        .iter()
        .map(|o| o.as_ref().map(|(s, c)| (map_s(*s), c.clone())))
        .collect();
    Some(
        Circuit::new(cols, ring, ops, outputs)
            .optimize_peephole()
            .eliminate_unary_negs(cfg.allow_row_sign, cfg.seed),
    )
}

/// Core integer-matrix synthesis (per-row exact rational scale factor pulled out).
/// Uses dynamic chunked work-stealing across threads with cache-line-isolated atomics
/// so faster CCD1 cores naturally absorb more trials than CCD0 on hybrid X3D CPUs,
/// and deterministic per-trial RNG seeding independent of thread count.
fn synthesize_q_matrix_direct(mat: &SmsMatrix, ring: RingKind, cfg: &OptQConfig) -> Result<Circuit> {
    let (int_rows, out_scales) = mat.to_scaled_int_rows()?;
    let n_in = mat.cols;
    let adj = find_exact_triangles(&int_rows);
    let best_score = CachePaddedAtomicUsize::new(usize::MAX);
    let next_trial = CachePaddedAtomicUsize::new(0);
    let trials = cfg.trials.max(1);
    let nt = cfg.threads.max(1).min(trials);
    // Keep chunks small enough that hybrid CCD0/CCD1 cores balance cleanly without stragglers.
    let chunk = (trials / (nt * 8)).clamp(1, 4);
    let pins = worker_pin_list(cfg.pin, nt, 64 * 1024);

    let winners: Vec<Option<Circuit>> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(nt);
        for tid in 0..nt {
            let rows_ref = &int_rows;
            let scales_ref = &out_scales;
            let adj_ref = &adj;
            let best_ref = &best_score.inner;
            let next_ref = &next_trial.inner;
            let pin_cpu = pins[tid];
            handles.push(s.spawn(move || {
                if let Some(cpu) = pin_cpu {
                    pin_current_thread(cpu);
                }
                let mut bp_s16 = (n_in <= 16).then(|| SignedBpScratch::<[i16; 16]>::new(rows_ref.len()));
                let mut bp_s32 = (n_in > 16 && n_in <= 32).then(|| SignedBpScratch::<[i16; 32]>::new(rows_ref.len()));
                let mut local_best: Option<Circuit> = None;
                let mut local_key = (usize::MAX, usize::MAX, usize::MAX);
                let mut local_best_tot = usize::MAX;
                loop {
                    let start = next_ref.fetch_add(chunk, Ordering::Relaxed);
                    if start >= trials {
                        break;
                    }
                    let end = (start + chunk).min(trials);
                    for t in start..end {
                        // Seed deterministically by trial ID `t` so results do not shift with `--threads`.
                        let mut rng = Rng::stream(cfg.seed, 0, t as u64);
                        let top_k = [1, 2, 3, 5, 8][t % 5];
                        let finish_bonus = [0, 25, 80, 150][(t / 5) % 4];
                        let use_doubling = (t & 1) == 0;
                        let do_peel = (t % 3) != 0;
                        let limit = best_ref.load(Ordering::Relaxed);
                        let cand = if (t & 1) == 1 && n_in <= 32 {
                            let bp_k = [1, 2, 3, 4][t % 4];
                            let bp_cut = limit.saturating_add(if cfg.allow_row_sign { 0 } else { 8 });
                            if let Some(ref mut s16) = bp_s16 {
                                match solve_once_signed_bp_compact::<16>(
                                    n_in, rows_ref, scales_ref, cfg.allow_row_sign, &mut rng, bp_k, bp_cut, s16,
                                ) {
                                    Some(res) => res,
                                    None => solve_once_signed_bp_general(
                                        n_in, rows_ref, scales_ref, cfg.allow_row_sign, &mut rng, bp_k, bp_cut,
                                    ),
                                }
                            } else if let Some(ref mut s32) = bp_s32 {
                                match solve_once_signed_bp_compact::<32>(
                                    n_in, rows_ref, scales_ref, cfg.allow_row_sign, &mut rng, bp_k, bp_cut, s32,
                                ) {
                                    Some(res) => res,
                                    None => solve_once_signed_bp_general(
                                        n_in, rows_ref, scales_ref, cfg.allow_row_sign, &mut rng, bp_k, bp_cut,
                                    ),
                                }
                            } else {
                                solve_once_signed_bp_general(
                                    n_in, rows_ref, scales_ref, cfg.allow_row_sign, &mut rng, bp_k, bp_cut,
                                )
                            }
                        } else {
                            solve_once_signed_gi(
                                n_in,
                                rows_ref,
                                scales_ref,
                                adj_ref,
                                do_peel,
                                &mut rng,
                                top_k,
                                finish_bonus,
                                use_doubling,
                                limit.saturating_add(if cfg.allow_row_sign { 0 } else { 8 }),
                            )
                        };
                        if let Some(ic) = cand {
                            // Only pay for BigRat `optimize_peephole` when raw gate count is competitive!
                            if ic.gates.len() > local_best_tot.saturating_add(6) {
                                continue;
                            }
                            let mut circ = ic.to_circuit(ring).optimize_peephole();
                            let st0 = circ.stats();
                            let base_cost = st0.add_sub + st0.mult_like();
                            if base_cost <= local_key.0 {
                                circ = circ.eliminate_unary_negs(cfg.allow_row_sign, cfg.seed);
                            }
                            let st = circ.stats();
                            let u = if cfg.allow_row_sign { 0 } else { st.unary_neg };
                            let tot = st.add_sub + st.shifts + st.scalings + u;
                            let key = (tot, st.mult_like(), u);
                            if key < local_key {
                                local_key = key;
                                local_best_tot = tot;
                                best_ref.fetch_min(tot, Ordering::Relaxed);
                                local_best = Some(circ);
                            }
                        }
                    }
                }
                local_best
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut best = winners
        .into_iter()
        .flatten()
        .min_by_key(|c| {
            let st = c.stats();
            let u = if cfg.allow_row_sign { 0 } else { st.unary_neg };
            (st.add_sub + st.mult_like() + u, st.mult_like(), u)
        })
        .context("failed to synthesize a valid integer/rational circuit")?;
    best = best.eliminate_unary_negs(cfg.allow_row_sign, cfg.seed);
    Ok(best)
}

/// Optimize a linear matrix over `Z`, `Z[1/2]`, `Q`, or `F_p` with internal DAG shift hoisting,
/// peephole/cancellation rewriting, and zero-`uneg` sign elimination.
pub fn synthesize_matrix(mat: &SmsMatrix, ring: RingKind, cfg: &OptQConfig) -> Result<Circuit> {
    if let RingKind::Fp(p) = ring {
        return synthesize_fp_matrix(mat, p, cfg);
    }
    let mut best = synthesize_q_matrix_direct(mat, ring, cfg)?;
    let rank_key = |c: &Circuit| {
        let st = c.stats();
        let u = if cfg.allow_row_sign { 0 } else { st.unary_neg };
        (st.add_sub + st.mult_like() + u, st.mult_like(), u)
    };

    if cfg.hoist_scales && !mat.is_integer() {
        if let Some(coset) = try_hoist_fractional_cosets(mat, ring, cfg)
            && rank_key(&coset) < rank_key(&best)
        {
            best = coset;
        }
        if let Some(col_h) = try_hoist_column_scales(mat, ring, cfg)
            && rank_key(&col_h) < rank_key(&best)
        {
            best = col_h;
        }
    }
    // Final fast peephole + sign-elimination pass.
    Ok(best.optimize_peephole().eliminate_unary_negs(cfg.allow_row_sign, cfg.seed))
}

/// General `F_p` (odd prime `p`) synthesis via centered signed lift + modular fallback.
fn synthesize_fp_matrix(mat: &SmsMatrix, p: u64, cfg: &OptQConfig) -> Result<Circuit> {
    // Lift entries into centered representatives in [-(p/2)..=(p/2)] and reuse the signed solver!
    let fp_rows = mat.to_fp_rows(p)?;
    let mut lifted = SmsMatrix::zeros(mat.rows, mat.cols, 'Q');
    for r in 0..mat.rows {
        for c in 0..mat.cols {
            let v = mod_centered(fp_rows[r][c], p);
            if v != 0 {
                lifted.data[r * mat.cols + c] = BigRat::from_i64(v);
            }
        }
    }
    // Factor out common row GCD if any; verify strictly over F_p.
    let circ = synthesize_q_matrix_direct(&lifted, RingKind::Fp(p), cfg)?;
    // Verify exact F_p semantics.
    let slp = circ.to_slp_string(true);
    if crate::format::verify_slp_text_opts(&slp, mat, RingKind::Fp(p), cfg.allow_row_sign).is_ok() {
        return Ok(circ);
    }
    // Guaranteed-correct direct modular fallback (build each row sequentially).
    let mut ops = Vec::new();
    let mut outputs = Vec::with_capacity(mat.rows);
    for row in &fp_rows {
        let mut acc: Option<usize> = None;
        for (c, &val) in row.iter().enumerate() {
            if val == 0 {
                continue;
            }
            let term = if val == 1 {
                c
            } else {
                let s = mod_centered(val, p);
                let id = mat.cols + ops.len();
                ops.push(LinearOp::Scale(c, BigRat::from_i64(s)));
                id
            };
            acc = Some(match acc {
                None => term,
                Some(a) => {
                    let id = mat.cols + ops.len();
                    let _ = mod_add_u64(0, 0, p);
                    ops.push(LinearOp::Add(a, term));
                    id
                }
            });
        }
        outputs.push(acc.map(|s| (s, BigRat::one())));
    }
    Ok(Circuit::new(mat.cols, RingKind::Fp(p), ops, outputs).optimize_peephole())
}

/// Optimize a `CoB` matrix directly over `Z`/`Z[1/2]`/`Q` with exact verification.
pub fn opt_cob_mat_q(
    mat: &SmsMatrix,
    transpose: bool,
    trials: usize,
    threads: usize,
    seed: u64,
) -> Result<(String, usize, usize)> {
    let work_mat = if transpose { mat.transpose() } else { mat.clone() };
    let cfg = OptQConfig {
        trials,
        threads,
        seed,
        allow_row_sign: false,
        hoist_scales: true,
        pin: PinMode::Off,
    };
    let circ = synthesize_matrix(&work_mat, RingKind::Q, &cfg)?;
    let slp = circ.to_slp_string(true);
    let st = crate::format::verify_slp_text(&slp, &work_mat, RingKind::Q)?;
    Ok((slp, st.add_sub + st.mult_like(), st.unary_neg))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::verify_slp_text;

    #[test]
    fn non_dyadic_toom4_like_matrix_verified() {
        let txt = "3 3 Q\n1 1 1/2\n1 2 -1/2\n2 1 1/6\n2 2 1/6\n2 3 -1/3\n3 1 1/3\n3 2 1/3\n3 3 2/3\n0 0 0\n";
        let m = SmsMatrix::parse(txt).unwrap();
        let cfg = OptQConfig { trials: 32, threads: 1, seed: 42, ..Default::default() };
        let circ = synthesize_matrix(&m, RingKind::Q, &cfg).unwrap();
        let slp = circ.to_slp_string(true);
        let st = verify_slp_text(&slp, &m, RingKind::Q).unwrap();
        assert!(st.total() <= 12, "unexpectedly bloated Toom4-like SLP: {st:?}\n{slp}");
    }

    #[test]
    fn dyadic_coset_hoisting_reduces_shifts() {
        // Two rows sharing `(i0 + i1 + i2 + i3)/2` should hoist ONE `/2` shift, not two!
        let txt = "2 5 Q\n1 1 1/2\n1 2 1/2\n1 3 1/2\n1 4 1/2\n1 5 1\n2 1 1/2\n2 2 1/2\n2 3 1/2\n2 4 1/2\n2 5 -1\n0 0 0\n";
        let m = SmsMatrix::parse(txt).unwrap();
        let cfg = OptQConfig { trials: 32, threads: 1, seed: 1, hoist_scales: true, ..Default::default() };
        let circ = synthesize_matrix(&m, RingKind::ZHalf, &cfg).unwrap();
        let slp = circ.to_slp_string(true);
        let st = verify_slp_text(&slp, &m, RingKind::ZHalf).unwrap();
        assert_eq!(st.shifts, 1, "expected 1 hoisted /2 shift, got {st:?}\n{slp}");
        assert_eq!(st.unary_neg, 0, "expected 0 uneg, got {st:?}\n{slp}");
    }

    #[test]
    fn signed_bp_terminates_with_unbounded_cutoff() {
        // Regression test: previously a worker starting on an odd BP trial before any thread
        // populated `best_ref` saw `cutoff = usize::MAX` and could loop forever if fallback fired.
        let rows = vec![vec![5i64, -3, 2, 7], vec![11, 0, -4, 1], vec![0, 9, -8, 3]];
        let scales = vec![BigRat::one(); rows.len()];
        let mut rng = Rng::from_seed(17);
        let _ = solve_once_signed_bp(4, &rows, &scales, false, &mut rng, 1, usize::MAX);
    }

    #[test]
    fn signed_bp_i16_16_and_32_avx512_match_portable() {
        if !simd::use_avx512() {
            return;
        }
        // 12-col matrix (i16[16])
        let rows16 = vec![
            vec![1i64, -1, 2, 0, 1, 0, -1, 1, 0, 2, 0, -1],
            vec![0, 1, -1, 1, 0, 2, 0, -1, 1, 0, -1, 1],
            vec![2, 0, 1, -1, 1, -1, 0, 1, 0, -2, 1, 0],
            vec![-1, 2, 0, 1, -1, 0, 2, 0, -1, 1, 0, 1],
            vec![1, 1, -1, 0, 2, 1, -1, 0, 1, -1, 1, -1],
        ];
        let sc16 = vec![BigRat::one(); rows16.len()];
        let c_port = simd::with_backend_mode(true, || {
            let mut r = Rng::from_seed(101);
            solve_once_signed_bp(12, &rows16, &sc16, false, &mut r, 3, 128).unwrap()
        });
        let c_avx = simd::with_backend_mode(false, || {
            let mut r = Rng::from_seed(101);
            solve_once_signed_bp(12, &rows16, &sc16, false, &mut r, 3, 128).unwrap()
        });
        assert_eq!(c_port.gates.len(), c_avx.gates.len());
        assert_eq!(c_port.outputs, c_avx.outputs);

        // 24-col matrix (i16[32])
        let mut rows32 = Vec::new();
        let mut rng = Rng::from_seed(202);
        for _ in 0..8 {
            let mut r = vec![0i64; 24];
            for c in 0..24 {
                if rng.gen_bool(0.35) {
                    r[c] = (rng.gen_range_usize(5) as i64) - 2;
                }
            }
            if r.iter().any(|&x| x != 0) {
                rows32.push(r);
            }
        }
        let sc32 = vec![BigRat::one(); rows32.len()];
        let c32_p = simd::with_backend_mode(true, || {
            let mut r = Rng::from_seed(303);
            solve_once_signed_bp(24, &rows32, &sc32, false, &mut r, 3, 128).unwrap()
        });
        let c32_a = simd::with_backend_mode(false, || {
            let mut r = Rng::from_seed(303);
            solve_once_signed_bp(24, &rows32, &sc32, false, &mut r, 3, 128).unwrap()
        });
        assert_eq!(c32_p.gates.len(), c32_a.gates.len());
        assert_eq!(c32_p.outputs, c32_a.outputs);
    }

    #[test]
    fn signed_bp_overflow_and_wide_cols_fallback() {
        // Values > 4096 and > 32767 force fallback to Vec<i64> solver.
        let mut big_sms = SmsMatrix::zeros(3, 4, 'M');
        big_sms.data[0] = BigRat::from_i64(5000);
        big_sms.data[1] = BigRat::from_i64(-5000);
        big_sms.data[4 + 1] = BigRat::from_i64(40000);
        big_sms.data[4 + 2] = BigRat::from_i64(40000);
        big_sms.data[8] = BigRat::from_i64(5000);
        big_sms.data[8 + 3] = BigRat::from_i64(-40000);
        let cfg = OptQConfig { trials: 12, threads: 1, seed: 42, ..Default::default() };
        let circ = synthesize_matrix(&big_sms, RingKind::Z, &cfg).unwrap();
        let slp = circ.to_slp_string(true);
        verify_slp_text(&slp, &big_sms, RingKind::Z).unwrap();

        // cols > 32 (36 columns) forces fallback past i16[32] completely.
        let mut wide = SmsMatrix::zeros(6, 36, 'M');
        let mut rng = Rng::from_seed(808);
        for r in 0..6 {
            for _ in 0..4 {
                let c = rng.gen_range_usize(36);
                wide.data[r * 36 + c] = BigRat::from_i64(if rng.gen_bool(0.5) { 1 } else { -2 });
            }
        }
        let circ_w = synthesize_matrix(&wide, RingKind::Z, &cfg).unwrap();
        let slp_w = circ_w.to_slp_string(true);
        verify_slp_text(&slp_w, &wide, RingKind::Z).unwrap();
    }
}
