//! Ambient-space signed Boyar-Peralta (exact `dist=1` closure + `dist=2` diff-frequency scoring).
//! Never freezes `ker(CoB^T)`.
//!
//! Fast paths use compact `[i16; 16]` (32 B, `cols <= 16`) and `[i16; 32]` (64 B, `cols <= 32`)
//! vectors backed by O(1)-clear `EpochMap` open-addressing hash tables and reusable per-thread
//! `AmbientScratch` (zero heap allocations per trial, with Zen 4 AVX-512 overflow-checked ops).
//! Inputs whose intermediate sums exceed `i16` range automatically fall back to the `[i64; 32]` path.

use crate::algebra::BigRat;
use crate::fast_hash::{EpochMap, hash_i16_16, hash_i16_32};
use crate::format::SmsMatrix;
use crate::rng::Rng;
use crate::simd;
use crate::synth_q::{IntCircuit, IntGate};
use std::collections::HashMap;

pub type Vec32 = [i64; 32];

#[inline]
pub fn sign_norm32(v: Vec32) -> Option<(Vec32, i8)> {
    let mut sgn = 0i8;
    for &x in &v {
        if x != 0 {
            sgn = if x > 0 { 1 } else { -1 };
            break;
        }
    }
    if sgn == 0 {
        return None;
    }
    if sgn > 0 {
        Some((v, 1))
    } else {
        let mut out = [0i64; 32];
        for c in 0..32 {
            out[c] = -v[c];
        }
        Some((out, -1))
    }
}

#[inline]
pub fn add32(a: &Vec32, b: &Vec32) -> Vec32 {
    let mut o = [0i64; 32];
    for c in 0..32 {
        o[c] = a[c] + b[c];
    }
    o
}

#[inline]
pub fn sub32(a: &Vec32, b: &Vec32) -> Vec32 {
    let mut o = [0i64; 32];
    for c in 0..32 {
        o[c] = a[c] - b[c];
    }
    o
}

#[inline]
pub fn l1_32(a: &Vec32) -> i64 {
    a.iter().map(|x| x.abs()).sum()
}

pub fn to_vec32(row: &[i64]) -> Vec32 {
    let mut out = [0i64; 32];
    for (c, &v) in row.iter().take(32).enumerate() {
        out[c] = v;
    }
    out
}

#[derive(Clone, Copy, Default)]
struct PairInfo {
    a: u16,
    b: u16,
    sgn: i8,
}

trait AmbientVec: Copy + Eq + Default {
    fn from_vec32(src: &Vec32) -> Option<Self>;
    fn hash_fast(&self) -> u64;
    fn sign_norm(self) -> Option<(Self, i8)>;
    fn add_checked(&self, b: &Self) -> Option<Self>;
    fn sub_checked(&self, b: &Self) -> Option<Self>;
    fn l1(&self) -> i32;
}

impl AmbientVec for [i16; 16] {
    #[inline(always)]
    fn from_vec32(src: &Vec32) -> Option<Self> {
        if src[16..].iter().any(|&x| x != 0) {
            return None;
        }
        let mut out = [0i16; 16];
        for c in 0..16 {
            if src[c].abs() > 4096 {
                return None;
            }
            out[c] = src[c] as i16;
        }
        Some(out)
    }

    #[inline(always)]
    fn hash_fast(&self) -> u64 {
        hash_i16_16(self)
    }

    #[inline(always)]
    fn sign_norm(mut self) -> Option<(Self, i8)> {
        for &x in &self {
            if x != 0 {
                if x > 0 {
                    return Some((self, 1));
                }
                for v in &mut self {
                    *v = -*v;
                }
                return Some((self, -1));
            }
        }
        None
    }

    #[inline(always)]
    fn add_checked(&self, b: &Self) -> Option<Self> {
        simd::add_i16_portable(self, b)
    }

    #[inline(always)]
    fn sub_checked(&self, b: &Self) -> Option<Self> {
        simd::sub_i16_portable(self, b)
    }

    #[inline(always)]
    fn l1(&self) -> i32 {
        simd::l1_i16_portable(self)
    }
}

impl AmbientVec for [i16; 32] {
    #[inline(always)]
    fn from_vec32(src: &Vec32) -> Option<Self> {
        let mut out = [0i16; 32];
        for c in 0..32 {
            if src[c].abs() > 4096 {
                return None;
            }
            out[c] = src[c] as i16;
        }
        Some(out)
    }

    #[inline(always)]
    fn hash_fast(&self) -> u64 {
        hash_i16_32(self)
    }

    #[inline(always)]
    fn sign_norm(mut self) -> Option<(Self, i8)> {
        for &x in &self {
            if x != 0 {
                if x > 0 {
                    return Some((self, 1));
                }
                for v in &mut self {
                    *v = -*v;
                }
                return Some((self, -1));
            }
        }
        None
    }

    #[inline(always)]
    fn add_checked(&self, b: &Self) -> Option<Self> {
        simd::add_i16_portable(self, b)
    }

    #[inline(always)]
    fn sub_checked(&self, b: &Self) -> Option<Self> {
        simd::sub_i16_portable(self, b)
    }

    #[inline(always)]
    fn l1(&self) -> i32 {
        simd::l1_i16_portable(self)
    }
}

/// Reusable per-thread scratchpad for zero-allocation ambient BP evaluations.
pub struct AmbientScratchPool {
    s16: AmbientScratch<[i16; 16]>,
    s32: AmbientScratch<[i16; 32]>,
}

impl AmbientScratchPool {
    pub fn new(d: usize, m: usize) -> Self {
        Self {
            s16: AmbientScratch::new(d, m),
            s32: AmbientScratch::new(d, m),
        }
    }
}

struct AmbientScratch<V: Copy + Eq + Default> {
    vecs: Vec<V>,
    vec_zero: Vec<bool>,
    vec_sign: Vec<i8>,
    vset: EpochMap<V, u32>,
    unsolved_map: EpochMap<V, u32>,
    target_next: Vec<u32>,
    target_sgn: Vec<i8>,
    unsolved_list: Vec<(V, u64)>,
    pair_map: EpochMap<V, PairInfo>,
    hits: EpochMap<V, u32>,
    hit_keys: Vec<(V, u64)>,
    d1_buf: Vec<(V, u64)>,
    scored: Vec<(u32, V, u64)>,
    cands3: Vec<(i32, V, u64)>,
    gates: Vec<IntGate>,
    outputs: Vec<(usize, i8)>,
}

impl<V: Copy + Eq + Default> AmbientScratch<V> {
    fn new(d: usize, m: usize) -> Self {
        let pair_cap = ((d + 48) * (d + 48)).next_power_of_two().max(4096);
        Self {
            vecs: Vec::with_capacity(d + 128),
            vec_zero: Vec::with_capacity(d + 128),
            vec_sign: Vec::with_capacity(d + 128),
            vset: EpochMap::with_capacity_pow2(512),
            unsolved_map: EpochMap::with_capacity_pow2((m * 4).next_power_of_two().max(128)),
            target_next: Vec::with_capacity(m),
            target_sgn: Vec::with_capacity(m),
            unsolved_list: Vec::with_capacity(m),
            pair_map: EpochMap::with_capacity_pow2(pair_cap),
            hits: EpochMap::with_capacity_pow2(2048),
            hit_keys: Vec::with_capacity(512),
            d1_buf: Vec::with_capacity(64),
            scored: Vec::with_capacity(256),
            cands3: Vec::with_capacity(512),
            gates: Vec::with_capacity(128),
            outputs: Vec::with_capacity(m),
        }
    }
}

/// Returns `None` if an entry overflows `i16` range (caller falls back to `[i64; 32]`).
/// Returns `Some(None)` if the trial exceeded `cutoff` or encountered a zero target.
fn solve_once_ambient_compact<const N: usize>(
    cob_rows: &[Vec32],
    targets: &[Vec32],
    rng: &mut Rng,
    top_k: usize,
    allow_subopt: bool,
    cutoff: usize,
    sc: &mut AmbientScratch<[i16; N]>,
) -> Option<Option<IntCircuit>>
where
    [i16; N]: AmbientVec,
{
    let d = cob_rows.len();
    let m = targets.len();
    sc.vecs.clear();
    sc.vec_zero.clear();
    sc.vec_sign.clear();
    sc.vset.clear();
    sc.unsolved_map.clear();
    sc.target_next.clear();
    sc.target_sgn.clear();
    sc.unsolved_list.clear();
    sc.pair_map.clear();
    sc.hits.clear();
    sc.hit_keys.clear();
    sc.d1_buf.clear();
    sc.scored.clear();
    sc.cands3.clear();
    sc.gates.clear();
    sc.outputs.clear();

    sc.target_next.resize(m, u32::MAX);
    sc.target_sgn.resize(m, 1);
    sc.outputs.resize(m, (0, 1));

    for (j, r) in cob_rows.iter().enumerate() {
        let v = <[i16; N] as AmbientVec>::from_vec32(r)?;
        if let Some((nv, sgn)) = v.sign_norm() {
            let h = nv.hash_fast();
            sc.vset.insert_if_absent(nv, h, j as u32);
            sc.vecs.push(nv);
            sc.vec_zero.push(false);
            sc.vec_sign.push(sgn);
        } else {
            sc.vecs.push([0i16; N]);
            sc.vec_zero.push(true);
            sc.vec_sign.push(1);
        }
    }

    for (r, t) in targets.iter().enumerate() {
        let tv = <[i16; N] as AmbientVec>::from_vec32(t)?;
        let Some((nt, tsgn)) = tv.sign_norm() else {
            return Some(None);
        };
        let h = nt.hash_fast();
        if let Some(idx) = sc.vset.get(&nt, h) {
            let i = idx as usize;
            sc.outputs[r] = (i, tsgn * sc.vec_sign[i]);
        } else {
            sc.target_sgn[r] = tsgn;
            if let Some(prev) = sc.unsolved_map.insert(nt, h, r as u32) {
                sc.target_next[r] = prev;
            } else {
                sc.unsolved_list.push((nt, h));
            }
        }
    }

    let add_pair = |a: usize,
                    b: usize,
                    sgn: i8,
                    sum_raw: Option<[i16; N]>,
                    vset: &EpochMap<[i16; N], u32>,
                    pair_map: &mut EpochMap<[i16; N], PairInfo>| {
        if let Some(raw) = sum_raw
            && let Some((nv, _)) = raw.sign_norm()
        {
            let h = nv.hash_fast();
            if !vset.contains_key(&nv, h) {
                pair_map.insert_if_absent(nv, h, PairInfo { a: a as u16, b: b as u16, sgn });
            }
        }
    };

    for i in 0..sc.vecs.len() {
        if sc.vec_zero[i] {
            continue;
        }
        let vi = sc.vecs[i];
        // Include self-doubling (j == i) so targets with ±2 coefficients remain reachable.
        add_pair(i, i, 1, vi.add_checked(&vi), &sc.vset, &mut sc.pair_map);
        for j in 0..i {
            if sc.vec_zero[j] {
                continue;
            }
            let vj = sc.vecs[j];
            add_pair(i, j, 1, vi.add_checked(&vj), &sc.vset, &mut sc.pair_map);
            add_pair(i, j, -1, vi.sub_checked(&vj), &sc.vset, &mut sc.pair_map);
        }
    }

    let emit_wire = |nv: [i16; N],
                     h: u64,
                     pinfo: PairInfo,
                     sc: &mut AmbientScratch<[i16; N]>|
     -> Option<()> {
        let a = pinfo.a as usize;
        let b = pinfo.b as usize;
        let sgn = pinfo.sgn;
        let idx = sc.vecs.len();
        let raw = if sgn >= 0 {
            sc.vecs[a].add_checked(&sc.vecs[b])?
        } else {
            sc.vecs[a].sub_checked(&sc.vecs[b])?
        };
        let (_, rsgn) = raw.sign_norm()?;
        let ca = rsgn * sc.vec_sign[a];
        let cb = rsgn * sgn * sc.vec_sign[b];
        let (ga, gb, gsign, wsgn) = match (ca, cb) {
            (1, 1) => (a, b, 1i8, 1i8),
            (1, -1) => (a, b, -1i8, 1i8),
            (-1, 1) => (b, a, -1i8, 1i8),
            (-1, -1) => (a, b, 1i8, -1i8),
            _ => unreachable!(),
        };
        sc.gates.push(IntGate { a: ga, b: gb, sign: gsign });
        sc.vecs.push(nv);
        sc.vec_zero.push(false);
        sc.vec_sign.push(wsgn);
        sc.vset.insert(nv, h, idx as u32);
        sc.pair_map.remove(&nv, h);
        if let Some(mut r_u32) = sc.unsolved_map.remove(&nv, h) {
            while r_u32 != u32::MAX {
                let r = r_u32 as usize;
                sc.outputs[r] = (idx, sc.target_sgn[r] * wsgn);
                r_u32 = sc.target_next[r];
            }
            if let Some(pos) = sc.unsolved_list.iter().position(|&(v, _)| v == nv) {
                sc.unsolved_list.swap_remove(pos);
            }
        }
        add_pair(idx, idx, 1, nv.add_checked(&nv), &sc.vset, &mut sc.pair_map);
        for j in 0..idx {
            if sc.vec_zero[j] {
                continue;
            }
            let vj = sc.vecs[j];
            add_pair(idx, j, 1, nv.add_checked(&vj), &sc.vset, &mut sc.pair_map);
            add_pair(idx, j, -1, nv.sub_checked(&vj), &sc.vset, &mut sc.pair_map);
        }
        Some(())
    };

    while !sc.unsolved_list.is_empty() {
        if sc.gates.len() >= cutoff {
            return Some(None);
        }
        sc.d1_buf.clear();
        for &(tv, th) in &sc.unsolved_list {
            if sc.pair_map.contains_key(&tv, th) {
                sc.d1_buf.push((tv, th));
            }
        }
        if !sc.d1_buf.is_empty() {
            let (pick, ph) = if sc.d1_buf.len() == 1 {
                sc.d1_buf[0]
            } else {
                sc.d1_buf[rng.gen_range_usize(sc.d1_buf.len())]
            };
            let pinfo = sc.pair_map.get(&pick, ph)?;
            emit_wire(pick, ph, pinfo, sc)?;
            continue;
        }

        sc.hits.clear();
        sc.hit_keys.clear();
        for &(tv, _) in &sc.unsolved_list {
            for (j, vj) in sc.vecs.iter().enumerate() {
                if sc.vec_zero[j] {
                    continue;
                }
                if let Some(sp_raw) = tv.add_checked(vj)
                    && let Some((dp, _)) = sp_raw.sign_norm()
                {
                    let dh = dp.hash_fast();
                    if sc.pair_map.contains_key(&dp, dh) {
                        let cnt = sc.hits.get_mut_or_insert(dp, dh, 0);
                        if *cnt == 0 {
                            sc.hit_keys.push((dp, dh));
                        }
                        *cnt += 1;
                    }
                }
                if let Some(sm_raw) = tv.sub_checked(vj)
                    && let Some((dm, _)) = sm_raw.sign_norm()
                {
                    let dh = dm.hash_fast();
                    if sc.pair_map.contains_key(&dm, dh) {
                        let cnt = sc.hits.get_mut_or_insert(dm, dh, 0);
                        if *cnt == 0 {
                            sc.hit_keys.push((dm, dh));
                        }
                        *cnt += 1;
                    }
                }
            }
        }
        if !sc.hit_keys.is_empty() {
            sc.scored.clear();
            for &(k, kh) in &sc.hit_keys {
                if let Some(cnt) = sc.hits.get(&k, kh) {
                    sc.scored.push((cnt, k, kh));
                }
            }
            sc.scored.sort_unstable_by_key(|x| std::cmp::Reverse(x.0));
            let best_sc = sc.scored[0].0;
            let min_sc = if allow_subopt {
                best_sc.saturating_sub(1).max(1)
            } else {
                best_sc
            };
            let mut end = 0usize;
            while end < sc.scored.len() && end < top_k.max(1) && sc.scored[end].0 >= min_sc {
                end += 1;
            }
            let (_, chosen, ch) = if end <= 1 {
                sc.scored[0]
            } else {
                sc.scored[rng.gen_range_usize(end)]
            };
            let pinfo = sc.pair_map.get(&chosen, ch)?;
            emit_wire(chosen, ch, pinfo, sc)?;
            continue;
        }

        let (best_tv, _) = *sc.unsolved_list.iter().min_by_key(|(v, _)| v.l1())?;
        let best_l1 = best_tv.l1();
        sc.cands3.clear();
        for (&pk, _) in sc.pair_map.iter() {
            if pk.l1() > best_l1 + 6 {
                continue;
            }
            let (Some(sm), Some(sp)) = (best_tv.sub_checked(&pk), best_tv.add_checked(&pk)) else {
                continue;
            };
            let d1v = sm.l1().min(sp.l1());
            if d1v < best_l1 {
                sc.cands3.push((d1v, pk, pk.hash_fast()));
            }
        }
        // If the smallest-L1 target stalled, scan remaining unsolved targets before giving up.
        if sc.cands3.is_empty() {
            for &(tv, _) in &sc.unsolved_list {
                let tl1 = tv.l1();
                for (&pk, _) in sc.pair_map.iter() {
                    let (Some(sm), Some(sp)) = (tv.sub_checked(&pk), tv.add_checked(&pk)) else {
                        continue;
                    };
                    let d1v = sm.l1().min(sp.l1());
                    if d1v < tl1 {
                        sc.cands3.push((d1v - tl1, pk, pk.hash_fast()));
                    }
                }
                if !sc.cands3.is_empty() {
                    break;
                }
            }
        }
        if sc.cands3.is_empty() {
            return Some(None);
        }
        sc.cands3.sort_unstable_by_key(|x| x.0);
        let lim = top_k.max(1).min(sc.cands3.len());
        let (_, chosen, ch) = if lim == 1 {
            sc.cands3[0]
        } else {
            sc.cands3[rng.gen_range_usize(lim)]
        };
        let pinfo = sc.pair_map.get(&chosen, ch)?;
        emit_wire(chosen, ch, pinfo, sc)?;
    }

    Some(Some(IntCircuit {
        n_in: d,
        gates: sc.gates.clone(),
        outputs: sc.outputs.clone(),
        out_scales: vec![BigRat::one(); m],
    }))
}

/// Zero-allocation fast ambient BP solver with automatic `[i64; 32]` overflow fallback.
pub(crate) fn solve_once_ambient_with_pool(
    cob_rows: &[Vec32],
    targets: &[Vec32],
    cols: usize,
    rng: &mut Rng,
    top_k: usize,
    allow_subopt: bool,
    cutoff: usize,
    pool: &mut AmbientScratchPool,
) -> Option<IntCircuit> {
    if cols <= 16 {
        if let Some(res) = solve_once_ambient_compact::<16>(
            cob_rows, targets, rng, top_k, allow_subopt, cutoff, &mut pool.s16,
        ) {
            return res;
        }
    } else if cols <= 32
        && let Some(res) = solve_once_ambient_compact::<32>(
            cob_rows, targets, rng, top_k, allow_subopt, cutoff, &mut pool.s32,
        )
    {
        return res;
    }
    solve_once_ambient_32d(cob_rows, targets, rng, top_k, allow_subopt, cutoff)
}

/// General `[i64; 32]` ambient-32D signed BP solver (overflow fallback for compact `i16` path).
pub(crate) fn solve_once_ambient_32d(
    cob_rows: &[Vec32],
    targets: &[Vec32],
    rng: &mut Rng,
    top_k: usize,
    allow_subopt: bool,
    cutoff: usize,
) -> Option<IntCircuit> {
    let d = cob_rows.len();
    let m = targets.len();
    let mut vecs: Vec<Vec32> = Vec::with_capacity(d + cutoff.min(128));
    let mut vec_sign: Vec<i8> = Vec::with_capacity(d + cutoff.min(128));
    let mut vset: HashMap<Vec32, usize> = HashMap::with_capacity(d + 64);
    for (j, &r) in cob_rows.iter().enumerate() {
        if let Some((nv, sgn)) = sign_norm32(r) {
            vset.entry(nv).or_insert(j);
            vecs.push(nv);
            vec_sign.push(sgn);
        } else {
            vecs.push([0i64; 32]);
            vec_sign.push(1);
        }
    }

    let mut outputs: Vec<(usize, i8)> = vec![(0, 1); m];
    let mut unsolved: HashMap<Vec32, Vec<(usize, i8)>> = HashMap::with_capacity(m);
    for (r, &t) in targets.iter().enumerate() {
        let (nt, tsgn) = sign_norm32(t)?;
        if let Some(&idx) = vset.get(&nt) {
            outputs[r] = (idx, tsgn * vec_sign[idx]);
        } else {
            unsolved.entry(nt).or_default().push((r, tsgn));
        }
    }

    let mut pair_map: HashMap<Vec32, (usize, usize, i8)> =
        HashMap::with_capacity((d + 32) * (d + 32));
    for i in 0..vecs.len() {
        if vecs[i] == [0i64; 32] {
            continue;
        }
        for j in 0..i {
            if vecs[j] == [0i64; 32] {
                continue;
            }
            if let Some((sp, _)) = sign_norm32(add32(&vecs[i], &vecs[j]))
                && !vset.contains_key(&sp)
            {
                pair_map.entry(sp).or_insert((i, j, 1));
            }
            if let Some((sm, _)) = sign_norm32(sub32(&vecs[i], &vecs[j]))
                && !vset.contains_key(&sm)
            {
                pair_map.entry(sm).or_insert((i, j, -1));
            }
        }
    }

    let mut gates: Vec<IntGate> = Vec::with_capacity(cutoff.min(64));
    let mut d1_buf: Vec<Vec32> = Vec::with_capacity(32);
    let mut hits: HashMap<Vec32, usize> = HashMap::with_capacity(256);

    #[allow(clippy::too_many_arguments)]
    let emit_wire = |nv: Vec32,
                     a: usize,
                     b: usize,
                     sgn: i8,
                     vecs: &mut Vec<Vec32>,
                     vec_sign: &mut Vec<i8>,
                     vset: &mut HashMap<Vec32, usize>,
                     gates: &mut Vec<IntGate>,
                     pair_map: &mut HashMap<Vec32, (usize, usize, i8)>,
                     unsolved: &mut HashMap<Vec32, Vec<(usize, i8)>>,
                     outputs: &mut [(usize, i8)]| {
        let idx = vecs.len();
        let raw = if sgn >= 0 {
            add32(&vecs[a], &vecs[b])
        } else {
            sub32(&vecs[a], &vecs[b])
        };
        let (_, rsgn) = sign_norm32(raw).unwrap();
        let ca = rsgn * vec_sign[a];
        let cb = rsgn * sgn * vec_sign[b];
        let (ga, gb, gsign, wsgn) = match (ca, cb) {
            (1, 1) => (a, b, 1i8, 1i8),
            (1, -1) => (a, b, -1i8, 1i8),
            (-1, 1) => (b, a, -1i8, 1i8),
            (-1, -1) => (a, b, 1i8, -1i8),
            _ => unreachable!(),
        };
        gates.push(IntGate { a: ga, b: gb, sign: gsign });
        vecs.push(nv);
        vec_sign.push(wsgn);
        vset.insert(nv, idx);
        pair_map.remove(&nv);
        if let Some(tgts) = unsolved.remove(&nv) {
            for (r, tsgn) in tgts {
                outputs[r] = (idx, tsgn * wsgn);
            }
        }
        let vn = vecs[idx];
        for j in 0..idx {
            if vecs[j] == [0i64; 32] {
                continue;
            }
            if let Some((sp, _)) = sign_norm32(add32(&vn, &vecs[j]))
                && !vset.contains_key(&sp)
            {
                pair_map.entry(sp).or_insert((idx, j, 1));
            }
            if let Some((sm, _)) = sign_norm32(sub32(&vn, &vecs[j]))
                && !vset.contains_key(&sm)
            {
                pair_map.entry(sm).or_insert((idx, j, -1));
            }
        }
    };

    while !unsolved.is_empty() {
        if gates.len() >= cutoff {
            return None;
        }
        d1_buf.clear();
        for &tv in unsolved.keys() {
            if pair_map.contains_key(&tv) {
                d1_buf.push(tv);
            }
        }
        if !d1_buf.is_empty() {
            let pick = if d1_buf.len() == 1 {
                d1_buf[0]
            } else {
                d1_buf[rng.gen_range_usize(d1_buf.len())]
            };
            let (a, b, sgn) = pair_map[&pick];
            emit_wire(
                pick,
                a,
                b,
                sgn,
                &mut vecs,
                &mut vec_sign,
                &mut vset,
                &mut gates,
                &mut pair_map,
                &mut unsolved,
                &mut outputs,
            );
            continue;
        }

        hits.clear();
        for &tv in unsolved.keys() {
            for vj in &vecs {
                if *vj == [0i64; 32] {
                    continue;
                }
                if let Some((dp, _)) = sign_norm32(add32(&tv, vj))
                    && pair_map.contains_key(&dp)
                {
                    *hits.entry(dp).or_insert(0) += 1;
                }
                if let Some((dm, _)) = sign_norm32(sub32(&tv, vj))
                    && pair_map.contains_key(&dm)
                {
                    *hits.entry(dm).or_insert(0) += 1;
                }
            }
        }
        if !hits.is_empty() {
            let mut scored: Vec<(usize, Vec32)> = hits.iter().map(|(&k, &sc)| (sc, k)).collect();
            scored.sort_unstable_by_key(|x| std::cmp::Reverse(x.0));
            let best_sc = scored[0].0;
            let min_sc = if allow_subopt {
                best_sc.saturating_sub(1).max(1)
            } else {
                best_sc
            };
            let mut end = 0usize;
            while end < scored.len() && end < top_k.max(1) && scored[end].0 >= min_sc {
                end += 1;
            }
            let chosen = if end <= 1 {
                scored[0].1
            } else {
                scored[rng.gen_range_usize(end)].1
            };
            let (a, b, sgn) = pair_map[&chosen];
            emit_wire(
                chosen,
                a,
                b,
                sgn,
                &mut vecs,
                &mut vec_sign,
                &mut vset,
                &mut gates,
                &mut pair_map,
                &mut unsolved,
                &mut outputs,
            );
            continue;
        }

        let (&best_tv, _) = unsolved.iter().min_by_key(|(v, _)| l1_32(v))?;
        let best_l1 = l1_32(&best_tv);
        let mut cands3: Vec<(i64, Vec32)> = Vec::new();
        for &pk in pair_map.keys() {
            if l1_32(&pk) > best_l1 + 6 {
                continue;
            }
            let d1v = l1_32(&sub32(&best_tv, &pk)).min(l1_32(&add32(&best_tv, &pk)));
            if d1v < best_l1 {
                cands3.push((d1v, pk));
            }
        }
        if cands3.is_empty() {
            return None;
        }
        cands3.sort_unstable_by_key(|x| x.0);
        let lim = top_k.max(1).min(cands3.len());
        let chosen = if lim == 1 {
            cands3[0].1
        } else {
            cands3[rng.gen_range_usize(lim)].1
        };
        let (a, b, sgn) = pair_map[&chosen];
        emit_wire(
            chosen,
            a,
            b,
            sgn,
            &mut vecs,
            &mut vec_sign,
            &mut vset,
            &mut gates,
            &mut pair_map,
            &mut unsolved,
            &mut outputs,
        );
    }

    Some(IntCircuit {
        n_in: d,
        gates,
        outputs,
        out_scales: vec![BigRat::one(); m],
    })
}

/// Replay an `IntCircuit` on `e_0..e_{d-1}` to recover the exact integer `ALT` matrix.
pub(crate) fn circuit_to_alt_sms(circ: &IntCircuit, m_rows: usize, d: usize) -> SmsMatrix {
    let mut basis: Vec<Vec<i64>> = Vec::with_capacity(d + circ.gates.len());
    for j in 0..d {
        let mut e = vec![0i64; d];
        e[j] = 1;
        basis.push(e);
    }
    for g in &circ.gates {
        let mut v = vec![0i64; d];
        for c in 0..d {
            v[c] = if g.sign >= 0 {
                basis[g.a][c] + basis[g.b][c]
            } else {
                basis[g.a][c] - basis[g.b][c]
            };
        }
        basis.push(v);
    }
    let mut data = vec![BigRat::zero(); m_rows * d];
    for (r, &(sig, sgn)) in circ.outputs.iter().enumerate() {
        for c in 0..d {
            let val = basis[sig][c] * (sgn as i64);
            if val != 0 {
                data[r * d + c] = BigRat::from_i64(val);
            }
        }
    }
    SmsMatrix { rows: m_rows, cols: d, kind: 'Q', data }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algebra::RingKind;
    use crate::format::verify_slp_text_opts;

    fn verify_ambient_circ(circ: &IntCircuit, cob_rows: &[Vec32], targets: &[Vec32], d: usize, cols: usize) {
        let mut basis: Vec<Vec<i64>> = cob_rows.iter().map(|r| r[..cols].to_vec()).collect();
        for g in &circ.gates {
            let row: Vec<i64> = (0..cols)
                .map(|c| {
                    if g.sign >= 0 {
                        basis[g.a][c] + basis[g.b][c]
                    } else {
                        basis[g.a][c] - basis[g.b][c]
                    }
                })
                .collect();
            basis.push(row);
        }
        assert_eq!(circ.outputs.len(), targets.len());
        for (r, &(sig, sgn)) in circ.outputs.iter().enumerate() {
            for c in 0..cols {
                assert_eq!(basis[sig][c] * (sgn as i64), targets[r][c], "mismatch at ({r},{c})");
            }
        }
        let alt = circuit_to_alt_sms(circ, targets.len(), d);
        let slp = circ.to_circuit(RingKind::Z).to_slp_string(true);
        verify_slp_text_opts(&slp, &alt, RingKind::Z, true).unwrap();
    }

    #[test]
    fn ambient_i16_16_and_32_match_32d_fallback() {
        // 12-col instance (uses [i16; 16])
        let mut cob16 = Vec::new();
        for j in 0..8 {
            let mut v = [0i64; 32];
            v[j] = 1;
            cob16.push(v);
        }
        let mut t16 = Vec::new();
        for i in 0..6 {
            let mut v = [0i64; 32];
            v[i] = 1;
            v[(i + 1) % 8] = 1;
            v[(i + 3) % 8] = -1;
            t16.push(v);
        }
        let mut pool = AmbientScratchPool::new(8, 6);
        let c_fast = solve_once_ambient_with_pool(&cob16, &t16, 8, &mut Rng::from_seed(11), 2, false, 64, &mut pool).unwrap();
        let c_ref = solve_once_ambient_32d(&cob16, &t16, &mut Rng::from_seed(11), 2, false, 64).unwrap();
        verify_ambient_circ(&c_fast, &cob16, &t16, 8, 8);
        verify_ambient_circ(&c_ref, &cob16, &t16, 8, 8);
        assert_eq!(c_fast.gates.len(), c_ref.gates.len());

        // 20-col instance (uses [i16; 32])
        let mut cob32 = Vec::new();
        for j in 0..20 {
            let mut v = [0i64; 32];
            v[j] = 1;
            cob32.push(v);
        }
        let mut t32 = Vec::new();
        for i in 0..6 {
            let mut v = [0i64; 32];
            v[i] = 1;
            v[i + 10] = -1;
            v[(i + 5) % 20] = 1;
            t32.push(v);
        }
        let mut pool32 = AmbientScratchPool::new(20, 6);
        let c32_fast = solve_once_ambient_with_pool(&cob32, &t32, 20, &mut Rng::from_seed(19), 2, false, 64, &mut pool32).unwrap();
        let c32_ref = solve_once_ambient_32d(&cob32, &t32, &mut Rng::from_seed(19), 2, false, 64).unwrap();
        verify_ambient_circ(&c32_fast, &cob32, &t32, 20, 20);
        verify_ambient_circ(&c32_ref, &cob32, &t32, 20, 20);
        assert_eq!(c32_fast.gates.len(), c32_ref.gates.len());
    }

    #[test]
    fn ambient_overflow_falls_back_to_i64_32d() {
        // Force overflow out of i16[16] (entries > 4096 and > 32767).
        let mut cob = Vec::new();
        for j in 0..4 {
            let mut v = [0i64; 32];
            v[j] = 5000;
            cob.push(v);
        }
        let mut targets = Vec::new();
        let mut t0 = [0i64; 32];
        t0[0] = 5000;
        t0[1] = 5000;
        targets.push(t0);
        let mut t1 = [0i64; 32];
        t1[2] = 5000;
        t1[3] = -5000;
        targets.push(t1);
        let mut t2 = [0i64; 32];
        t2[0] = 10000;
        t2[2] = 5000;
        targets.push(t2);
        let mut pool = AmbientScratchPool::new(4, 3);
        let circ = solve_once_ambient_with_pool(&cob, &targets, 4, &mut Rng::from_seed(5), 2, false, 64, &mut pool).unwrap();
        verify_ambient_circ(&circ, &cob, &targets, 4, 4);

        // Even larger values > i16::MAX (32767)
        let mut cob2 = Vec::new();
        for j in 0..3 {
            let mut v = [0i64; 32];
            v[j] = 40000;
            cob2.push(v);
        }
        let mut tg2 = vec![[0i64; 32]; 2];
        tg2[0][0] = 40000;
        tg2[0][1] = 40000;
        tg2[1][0] = 40000;
        tg2[1][2] = -40000;
        let circ2 = solve_once_ambient_with_pool(&cob2, &tg2, 3, &mut Rng::from_seed(7), 1, false, 64, &mut pool).unwrap();
        verify_ambient_circ(&circ2, &cob2, &tg2, 3, 3);
    }

    #[test]
    fn ambient_handles_doubled_coefficients_like_48_201_pt() {
        // Regression test: targets with ±2 coefficients (as in 48_201_P^T) require self-doubling.
        let mut cob = Vec::new();
        for j in 0..4 {
            let mut v = [0i64; 32];
            v[j] = 1;
            cob.push(v);
        }
        let mut t0 = [0i64; 32];
        t0[0] = 2;
        t0[1] = 1;
        let mut t1 = [0i64; 32];
        t1[2] = -2;
        t1[3] = 1;
        t1[0] = 2;
        let targets = vec![t0, t1];
        let mut pool = AmbientScratchPool::new(4, 2);
        let circ = solve_once_ambient_with_pool(&cob, &targets, 4, &mut Rng::from_seed(42), 2, false, 64, &mut pool).unwrap();
        verify_ambient_circ(&circ, &cob, &targets, 4, 4);
    }
}
