//! Ambient-space signed Boyar-Peralta (exact `dist=1` closure + `dist=2` diff-frequency scoring).
//! Never freezes `ker(CoB^T)`.
//!
//! Phase 1 uses a clean portable `[i64; 32]` specialization (for `dim <= 32`) with a
//! general `Vec<i64>` fallback for larger dimensions. Phase 2 adds compact `[i16; 16]` /
//! `[i16; 32]` SIMD AVX-512 kernels and flat epoch-stamped open-addressing hash tables.

use crate::algebra::BigRat;
use crate::format::SmsMatrix;
use crate::rng::Rng;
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

/// Ambient-32D signed BP solver (portable baseline; replaced in hot CoB loops by Zen 4 fast path).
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
        let Some((nt, tsgn)) = sign_norm32(t) else {
            return None;
        };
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
            scored.sort_unstable_by(|x, y| y.0.cmp(&x.0));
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
