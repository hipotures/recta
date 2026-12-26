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
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Instant;

/// Coarse-grained progress snapshot emitted by `opt` synthesizers.
#[derive(Clone, Debug)]
pub struct OptProgress {
    pub status: &'static str,
    pub phase: &'static str,
    pub elapsed_s: f64,
    pub trials_done: usize,
    pub trials_per_phase: usize,
    pub best_total: usize,
    pub best_adds: usize,
    pub best_shifts: usize,
    pub best_scalings: usize,
    pub best_unary_neg: usize,
}

#[derive(Clone, Debug)]
pub struct OptQConfig {
    pub trials: usize,
    /// Number of trials between phase rotations (zero disables rotation).
    pub phase_rotate: usize,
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
            phase_rotate: 0,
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
    pub(crate) fn from_circuit(c: &Circuit) -> Option<Self> {
        let n_in = c.n_in;
        let mut wire_map: Vec<(usize, i8)> = Vec::with_capacity(n_in + c.ops.len());
        for i in 0..n_in {
            wire_map.push((i, 1i8));
        }
        let mut gates: Vec<IntGate> = Vec::with_capacity(c.ops.len());
        let one = BigRat::one();
        let neg_one = BigRat::from_i64(-1);
        for op in &c.ops {
            match op {
                LinearOp::Neg(a) => {
                    let (wa, sa) = wire_map[*a];
                    wire_map.push((wa, -sa));
                }
                LinearOp::Scale(a, sc) => {
                    let (wa, sa) = wire_map[*a];
                    if *sc == one {
                        wire_map.push((wa, sa));
                    } else if *sc == neg_one {
                        wire_map.push((wa, -sa));
                    } else {
                        return None;
                    }
                }
                LinearOp::Add(a, b) | LinearOp::Sub(a, b) => {
                    let (wa, sa) = wire_map[*a];
                    let (wb, mut sb) = wire_map[*b];
                    if matches!(op, LinearOp::Sub(_, _)) {
                        sb = -sb;
                    }
                    let id = n_in + gates.len();
                    let (ga, gb, gsign, wsgn) = match (sa, sb) {
                        (1, 1) => (wa, wb, 1i8, 1i8),
                        (1, -1) => (wa, wb, -1i8, 1i8),
                        (-1, 1) => (wb, wa, -1i8, 1i8),
                        _ => (wa, wb, 1i8, -1i8),
                    };
                    gates.push(IntGate { a: ga, b: gb, sign: gsign });
                    wire_map.push((id, wsgn));
                }
            }
        }
        let mut outputs = Vec::with_capacity(c.outputs.len());
        let mut out_scales = Vec::with_capacity(c.outputs.len());
        for out in &c.outputs {
            if let Some((sig, sc)) = out {
                let (ws, ss) = wire_map[*sig];
                if sc.is_zero() {
                    outputs.push((0, 1));
                    out_scales.push(BigRat::zero());
                } else if sc.neg {
                    outputs.push((ws, -ss));
                    out_scales.push(sc.neg());
                } else {
                    outputs.push((ws, ss));
                    out_scales.push(sc.clone());
                }
            } else {
                outputs.push((0, 1));
                out_scales.push(BigRat::zero());
            }
        }
        Some(IntCircuit { n_in, gates, outputs, out_scales })
    }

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

/// Remove dead gates from an `IntCircuit` and compact wire indices.
fn compact_int_circuit(ic: &IntCircuit) -> IntCircuit {
    let n_in = ic.n_in;
    let n_gates = ic.gates.len();
    let mut used = vec![false; n_in + n_gates];
    for &(sig, _) in &ic.outputs {
        if sig < used.len() {
            used[sig] = true;
        }
    }
    for g in (0..n_gates).rev() {
        if used[n_in + g] {
            used[ic.gates[g].a] = true;
            used[ic.gates[g].b] = true;
        }
    }
    let mut remap = vec![usize::MAX; n_in + n_gates];
    for i in 0..n_in {
        remap[i] = i;
    }
    let mut new_gates = Vec::with_capacity(n_gates);
    for g in 0..n_gates {
        if used[n_in + g] {
            let id = n_in + new_gates.len();
            remap[n_in + g] = id;
            new_gates.push(IntGate {
                a: remap[ic.gates[g].a],
                b: remap[ic.gates[g].b],
                sign: ic.gates[g].sign,
            });
        }
    }
    let new_outputs = ic
        .outputs
        .iter()
        .map(|&(sig, sgn)| (remap[sig], sgn))
        .collect();
    IntCircuit {
        n_in,
        gates: new_gates,
        outputs: new_outputs,
        out_scales: ic.out_scales.clone(),
    }
}

/// Fast exact local search over a winning `IntCircuit`:
/// 1. Duplicate/CSE elimination and single-fanout parent rewiring (`v_g = ±v_i ± v_j`).
/// 2. Prefix-preserving destroy-and-repair (LNS): keep a DAG prefix as fixed base wires
///    and re-synthesize the remaining suffix targets via randomized signed GI/BP.
fn int_gates_differ(a: &[IntGate], b: &[IntGate]) -> bool {
    a.len() != b.len()
        || a.iter()
            .zip(b.iter())
            .any(|(x, y)| x.a != y.a || x.b != y.b || x.sign != y.sign)
}

/// Return a semantically identical `IntCircuit` with a randomized valid topological gate order.
fn topo_shuffle_int_circuit(ic: &IntCircuit, rng: &mut Rng) -> IntCircuit {
    let n_in = ic.n_in;
    let ng = ic.gates.len();
    let mut indeg = vec![0usize; ng];
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); ng];
    for (h, g) in ic.gates.iter().enumerate() {
        if g.a >= n_in {
            indeg[h] += 1;
            children[g.a - n_in].push(h);
        }
        if g.b >= n_in && g.b != g.a {
            indeg[h] += 1;
            children[g.b - n_in].push(h);
        }
    }
    let mut ready: Vec<usize> = (0..ng).filter(|&g| indeg[g] == 0).collect();
    let mut remap = vec![usize::MAX; n_in + ng];
    for (i, slot) in remap.iter_mut().enumerate().take(n_in) {
        *slot = i;
    }
    let mut new_gates = Vec::with_capacity(ng);
    while !ready.is_empty() {
        let idx = rng.gen_range_usize(ready.len());
        let g = ready.swap_remove(idx);
        let new_id = n_in + new_gates.len();
        remap[n_in + g] = new_id;
        let og = &ic.gates[g];
        new_gates.push(IntGate { a: remap[og.a], b: remap[og.b], sign: og.sign });
        for &ch in &children[g] {
            indeg[ch] -= 1;
            if indeg[ch] == 0 {
                ready.push(ch);
            }
        }
    }
    let new_outputs = ic.outputs.iter().map(|&(sig, sgn)| (remap[sig], sgn)).collect();
    IntCircuit {
        n_in,
        gates: new_gates,
        outputs: new_outputs,
        out_scales: ic.out_scales.clone(),
    }
}

fn phase1_cse_and_rewire(ic: &IntCircuit) -> IntCircuit {
    let n_in = ic.n_in;
    if n_in == 0 || n_in > 64 || ic.gates.len() < 4 || ic.gates.len() > 256 {
        return ic.clone();
    }
    let mut best = compact_int_circuit(ic);
    let mut improved = true;
    let mut passes = 0usize;
    while improved && passes < 8 {
        improved = false;
        passes += 1;
        let ng = best.gates.len();
        let total_w = n_in + ng;
        let mut vecs: Vec<Vec<i64>> = Vec::with_capacity(total_w);
        let mut overflow = false;
        for i in 0..n_in {
            let mut e = vec![0i64; n_in];
            e[i] = 1;
            vecs.push(e);
        }
        for g in &best.gates {
            let mut v = vec![0i64; n_in];
            for c in 0..n_in {
                let s = (g.sign as i64) * vecs[g.b][c];
                let Some(val) = vecs[g.a][c].checked_add(s) else {
                    overflow = true;
                    break;
                };
                if val.abs() > (1i64 << 40) {
                    overflow = true;
                    break;
                }
                v[c] = val;
            }
            if overflow {
                break;
            }
            vecs.push(v);
        }
        if overflow {
            break;
        }

        let mut canon_map: HashMap<Vec<i64>, (usize, i8)> = HashMap::with_capacity(total_w);
        let mut fanout = vec![0usize; total_w];
        for &(sig, _) in &best.outputs {
            fanout[sig] += 1;
        }
        for g in &best.gates {
            fanout[g.a] += 1;
            if g.b != g.a {
                fanout[g.b] += 1;
            }
        }
        let mut next = best.clone();
        for w in 0..total_w {
            let sgn = vecs[w]
                .iter()
                .find(|&&x| x != 0)
                .map(|&x| if x > 0 { 1i8 } else { -1i8 })
                .unwrap_or(1i8);
            let cv: Vec<i64> = vecs[w].iter().map(|&x| x * sgn as i64).collect();
            if w >= n_in {
                let gidx = w - n_in;
                if let Some(&(prev_w, prev_sgn)) = canon_map.get(&cv) {
                    let eff = sgn * prev_sgn;
                    if eff > 0 {
                        for gg in &mut next.gates[(gidx + 1)..] {
                            if gg.a == w {
                                gg.a = prev_w;
                            }
                            if gg.b == w {
                                gg.b = prev_w;
                            }
                        }
                        for out in &mut next.outputs {
                            if out.0 == w {
                                out.0 = prev_w;
                            }
                        }
                        improved = true;
                        break;
                    } else if eff < 0 {
                        let can_neg = next.gates[(gidx + 1)..].iter().all(|gg| {
                            !(gg.a == w && gg.b == w) && !(gg.a == w && gg.sign < 0)
                        });
                        if can_neg {
                            for gg in &mut next.gates[(gidx + 1)..] {
                                if gg.a == w {
                                    gg.a = gg.b;
                                    gg.b = prev_w;
                                    gg.sign = -1;
                                } else if gg.b == w {
                                    gg.b = prev_w;
                                    gg.sign = -gg.sign;
                                }
                            }
                            for out in &mut next.outputs {
                                if out.0 == w {
                                    out.0 = prev_w;
                                    out.1 = -out.1;
                                }
                            }
                            improved = true;
                            break;
                        }
                    }
                }
            }
            canon_map.entry(cv).or_insert((w, sgn));
        }
        if improved {
            best = compact_int_circuit(&next);
            continue;
        }

        let mut consumer = vec![usize::MAX; total_w];
        for (gidx, g) in best.gates.iter().enumerate() {
            let w = n_in + gidx;
            if fanout[g.a] == 1 && g.a >= n_in {
                consumer[g.a] = w;
            }
            if fanout[g.b] == 1 && g.b >= n_in && g.b != g.a {
                consumer[g.b] = w;
            }
        }
        'rewire: for gidx in 0..ng {
            let w = n_in + gidx;
            let g = &best.gates[gidx];
            let dead_parent = if fanout[g.a] == 1 && g.a >= n_in && consumer[g.a] == w {
                g.a
            } else if fanout[g.b] == 1 && g.b >= n_in && consumer[g.b] == w {
                g.b
            } else {
                continue;
            };
            let target = &vecs[w];
            for i in 0..w {
                if i == dead_parent {
                    continue;
                }
                for j in i..w {
                    if j == dead_parent {
                        continue;
                    }
                    for &sgn in &[1i8, -1i8] {
                        if i == j && sgn < 0 {
                            continue;
                        }
                        let mut match_pos = true;
                        let mut match_neg = true;
                        for c in 0..n_in {
                            let val = vecs[i][c] + (sgn as i64) * vecs[j][c];
                            if val != target[c] {
                                match_pos = false;
                            }
                            if val != -target[c] {
                                match_neg = false;
                            }
                            if !match_pos && !match_neg {
                                break;
                            }
                        }
                        if match_pos {
                            let mut next = best.clone();
                            next.gates[gidx] = IntGate { a: i, b: j, sign: sgn };
                            let cand = compact_int_circuit(&next);
                            if cand.gates.len() < best.gates.len() {
                                best = cand;
                                improved = true;
                                break 'rewire;
                            }
                        } else if match_neg && sgn < 0 {
                            let mut next = best.clone();
                            next.gates[gidx] = IntGate { a: j, b: i, sign: -1 };
                            let cand = compact_int_circuit(&next);
                            if cand.gates.len() < best.gates.len() {
                                best = cand;
                                improved = true;
                                break 'rewire;
                            }
                        }
                    }
                }
            }
        }
    }
    best
}

fn lns_repair_once(
    best: &IntCircuit,
    allow_row_sign: bool,
    allow_plateau: bool,
    round: usize,
    rng: &mut Rng,
) -> Option<IntCircuit> {
    let n_in = best.n_in;
    let cur_ng = best.gates.len();
    if cur_ng < 6 {
        return None;
    }
    let lo = if n_in > 32 { (cur_ng / 3).max(1) } else { (cur_ng / 6).max(1) };
    let hi = if n_in > 32 {
        cur_ng.saturating_sub(2).max(lo + 1).min(cur_ng - 1)
    } else {
        ((cur_ng * 5) / 6).min(cur_ng - 1)
    };
    if lo >= hi {
        return None;
    }
    let cut = rng.gen_range_inclusive_usize(lo, hi);
    let base_n = n_in + cut;
    let mut rem_out_indices: Vec<usize> = Vec::new();
    for (r, &(sig, _)) in best.outputs.iter().enumerate() {
        if sig >= base_n {
            rem_out_indices.push(r);
        }
    }
    if rem_out_indices.is_empty() {
        return None;
    }
    let suffix_len = cur_ng - cut;
    let limit = if allow_plateau { suffix_len + 1 } else { suffix_len };

    // True vector-space warm-start BP in Z^{n_in} (preserves AVX-512, d2_map, and all linear
    // dependencies among prefix wires).
    if n_in <= 32 && (round % 3) != 0 {
        let total_w = n_in + cur_ng;
        let mut vecs: Vec<Vec<i64>> = Vec::with_capacity(total_w);
        let mut overflow = false;
        for i in 0..n_in {
            let mut e = vec![0i64; n_in];
            e[i] = 1;
            vecs.push(e);
        }
        for g in &best.gates {
            let mut v = vec![0i64; n_in];
            for c in 0..n_in {
                let s = (g.sign as i64) * vecs[g.b][c];
                let Some(val) = vecs[g.a][c].checked_add(s) else {
                    overflow = true;
                    break;
                };
                if val.abs() > 4096 {
                    overflow = true;
                    break;
                }
                v[c] = val;
            }
            if overflow {
                break;
            }
            vecs.push(v);
        }
        if !overflow {
            let warm_base = &vecs[n_in..base_n];
            let targets: Vec<Vec<i64>> = rem_out_indices
                .iter()
                .map(|&r| vecs[best.outputs[r].0].clone())
                .collect();
            let scales = vec![BigRat::one(); targets.len()];
            let top_k = [1, 2, 3, 4, 6][round % 5];
            let allow_overshoot = (round % 4) == 0;
            if let Some(sub_ic) = solve_once_signed_bp_warm(
                n_in,
                &targets,
                &scales,
                allow_row_sign,
                rng,
                top_k,
                limit,
                allow_overshoot,
                warm_base,
            ) && sub_ic.gates.len() <= suffix_len
            {
                let mut new_gates = best.gates[..cut].to_vec();
                new_gates.extend(sub_ic.gates.into_iter());
                let mut new_outputs = best.outputs.clone();
                for (k, &r) in rem_out_indices.iter().enumerate() {
                    let orig_sgn = best.outputs[r].1;
                    let (sig, sub_sgn) = sub_ic.outputs[k];
                    new_outputs[r] = (sig, orig_sgn * sub_sgn);
                }
                let cand = compact_int_circuit(&IntCircuit {
                    n_in,
                    gates: new_gates,
                    outputs: new_outputs,
                    out_scales: best.out_scales.clone(),
                });
                return Some(phase1_cse_and_rewire(&cand));
            }
        }
        return None;
    }

    // Symbolic suffix repair via signed GI in the active prefix-wire basis.
    let mut exprs: Vec<Vec<(usize, i64)>> = vec![Vec::new(); suffix_len];
    let mut overflow = false;
    for s in 0..suffix_len {
        let g = &best.gates[cut + s];
        let mut map: BTreeMap<usize, i64> = BTreeMap::new();
        if g.a < base_n {
            *map.entry(g.a).or_insert(0) += 1;
        } else {
            for &(col, val) in &exprs[g.a - base_n] {
                *map.entry(col).or_insert(0) += val;
            }
        }
        let sb = g.sign as i64;
        if g.b < base_n {
            *map.entry(g.b).or_insert(0) += sb;
        } else {
            for &(col, val) in &exprs[g.b - base_n] {
                let Some(term) = val.checked_mul(sb) else {
                    overflow = true;
                    break;
                };
                let e = map.entry(col).or_insert(0);
                let Some(nv) = e.checked_add(term) else {
                    overflow = true;
                    break;
                };
                *e = nv;
            }
        }
        if overflow {
            break;
        }
        exprs[s] = map.into_iter().filter(|&(_, v)| v != 0).collect();
    }
    if overflow {
        return None;
    }

    let mut active_base = vec![false; base_n];
    for &r in &rem_out_indices {
        let sig = best.outputs[r].0;
        for &(col, _) in &exprs[sig - base_n] {
            active_base[col] = true;
        }
    }
    let active_cols: Vec<usize> = (0..base_n).filter(|&c| active_base[c]).collect();
    if active_cols.is_empty() || active_cols.len() > 128 {
        return None;
    }
    let mut col_to_local = vec![usize::MAX; base_n];
    for (li, &c) in active_cols.iter().enumerate() {
        col_to_local[c] = li;
    }
    let local_n = active_cols.len();
    let mut targets: Vec<Vec<i64>> = Vec::with_capacity(rem_out_indices.len());
    for &r in &rem_out_indices {
        let sig = best.outputs[r].0;
        let mut row = vec![0i64; local_n];
        for &(col, val) in &exprs[sig - base_n] {
            row[col_to_local[col]] = val;
        }
        targets.push(row);
    }
    let scales = vec![BigRat::one(); targets.len()];
    let adj = find_exact_triangles(&targets);
    let top_k = [1, 2, 3, 4, 6][round % 5];
    let repaired = if local_n <= 32 && (round & 1) == 1 {
        solve_once_signed_bp_opts(
            local_n,
            &targets,
            &scales,
            allow_row_sign,
            rng,
            top_k,
            limit,
            (round % 3) == 0,
        )
    } else {
        solve_once_signed_gi(
            local_n,
            &targets,
            &scales,
            &adj,
            (round % 3) != 0,
            rng,
            top_k,
            [0, 40, 100][round % 3],
            ((round >> 2) & 1) == 0,
            limit,
        )
    };
    if let Some(sub_ic) = repaired
        && sub_ic.gates.len() <= suffix_len
    {
        let mut new_gates = best.gates[..cut].to_vec();
        let map_local = |s: usize| -> usize {
            if s < local_n {
                active_cols[s]
            } else {
                base_n + (s - local_n)
            }
        };
        for g in &sub_ic.gates {
            new_gates.push(IntGate {
                a: map_local(g.a),
                b: map_local(g.b),
                sign: g.sign,
            });
        }
        let mut new_outputs = best.outputs.clone();
        for (k, &r) in rem_out_indices.iter().enumerate() {
            let orig_sgn = best.outputs[r].1;
            let (sig, sub_sgn) = sub_ic.outputs[k];
            new_outputs[r] = (map_local(sig), orig_sgn * sub_sgn);
        }
        let cand = compact_int_circuit(&IntCircuit {
            n_in,
            gates: new_gates,
            outputs: new_outputs,
            out_scales: best.out_scales.clone(),
        });
        return Some(phase1_cse_and_rewire(&cand));
    }
    None
}

#[cfg(test)]
fn local_search_int_circuit(ic: &IntCircuit, allow_row_sign: bool, seed: u64) -> IntCircuit {
    local_search_int_circuit_opts(ic, allow_row_sign, seed, 1, 24)
}

pub(crate) fn local_search_int_circuit_opts(
    ic: &IntCircuit,
    allow_row_sign: bool,
    seed: u64,
    threads: usize,
    batch_rounds: usize,
) -> IntCircuit {
    local_search_int_circuit_pair(ic, allow_row_sign, seed, threads, batch_rounds).0
}

fn local_search_int_circuit_pair(
    ic: &IntCircuit,
    allow_row_sign: bool,
    seed: u64,
    threads: usize,
    batch_rounds: usize,
) -> (IntCircuit, IntCircuit) {
    let n_in = ic.n_in;
    if n_in == 0 || n_in > 64 || ic.gates.len() < 4 || ic.gates.len() > 256 {
        return (ic.clone(), ic.clone());
    }
    let mut best = phase1_cse_and_rewire(ic);
    if best.gates.len() < 6 {
        return (best.clone(), best);
    }
    let mut cur = best.clone();
    let max_waves = if batch_rounds >= 128 { 32 } else { 4 };
    let max_stagnant = if batch_rounds >= 128 { 6 } else { 2 };
    let nt = threads.max(1).min(batch_rounds.max(1));
    let mut stagnant = 0usize;
    for wave in 0..max_waves {
        if cur.gates.len() < 6 {
            break;
        }
        let best_len = best.gates.len();
        let cur_ref = &cur;
        let wave_res: Vec<(Option<(usize, usize, IntCircuit)>, Option<(usize, IntCircuit)>)> =
            thread::scope(|s| {
                let mut handles = Vec::with_capacity(nt);
                for tid in 0..nt {
                    handles.push(s.spawn(move || {
                        let mut strict: Option<(usize, usize, IntCircuit)> = None;
                        let mut neutral: Option<(usize, IntCircuit)> = None;
                        let mut round = tid;
                        while round < batch_rounds {
                            let mut sub_rng =
                                Rng::stream(seed ^ 0x1A5E_0000_u64, wave as u64, round as u64);
                            let work_ic = if (round & 1) == 1 {
                                topo_shuffle_int_circuit(cur_ref, &mut sub_rng)
                            } else {
                                cur_ref.clone()
                            };
                            let allow_plateau = (round % 4) == 0;
                            if let Some(cand) =
                                lns_repair_once(&work_ic, allow_row_sign, allow_plateau, round, &mut sub_rng)
                            {
                                let clen = cand.gates.len();
                                if clen < best_len
                                    && strict.as_ref().is_none_or(|&(bl, br, _)| (clen, round) < (bl, br))
                                {
                                    strict = Some((clen, round, cand));
                                } else if clen == best_len
                                    && neutral.is_none()
                                    && int_gates_differ(&cand.gates, &cur_ref.gates)
                                {
                                    neutral = Some((round, cand));
                                }
                            }
                            round += nt;
                        }
                        (strict, neutral)
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
        let mut strict_best: Option<(usize, usize, IntCircuit)> = None;
        let mut neutral_best: Option<(usize, IntCircuit)> = None;
        for (st, ne) in wave_res {
            if let Some((clen, r, c)) = st
                && strict_best.as_ref().is_none_or(|&(bl, br, _)| (clen, r) < (bl, br))
            {
                strict_best = Some((clen, r, c));
            }
            if let Some((r, c)) = ne
                && neutral_best.as_ref().is_none_or(|&(nr, _)| r < nr)
            {
                neutral_best = Some((r, c));
            }
        }
        if let Some((_, _, better)) = strict_best {
            best = better;
            cur = best.clone();
            stagnant = 0;
        } else {
            stagnant += 1;
            if stagnant >= max_stagnant {
                break;
            }
            if let Some((_, alt)) = neutral_best {
                cur = alt;
            }
        }
    }
    (best, cur)
}

/// Alternate primal LNS (`m x n`) and Tellegen-dual LNS (`n x m`) with neutral plateau drift.
/// Transposing reverses the DAG so former prefixes become suffixes and dual fan-out turns into
/// multi-term cancellations in the primal circuit.
pub fn ping_pong_lns_circuit(
    circ: &Circuit,
    ring: RingKind,
    allow_row_sign: bool,
    ping_pong_iters: usize,
    threads: usize,
    seed: u64,
) -> Circuit {
    let mut best = circ.optimize_peephole().eliminate_unary_negs(allow_row_sign, seed);
    if ping_pong_iters == 0 {
        return best;
    }
    let Some(init_ic) = IntCircuit::from_circuit(&best) else {
        return best;
    };
    let rank = |c: &Circuit| {
        let st = c.stats();
        let u = if allow_row_sign { 0 } else { st.unary_neg };
        (st.add_sub + st.mult_like() + u, st.mult_like(), st.unary_neg)
    };
    let mut best_key = rank(&best);
    let mut cur_ic = init_ic;
    let mut best_ic = cur_ic.clone();
    let mut stagnant_pp = 0usize;
    let batch_rounds = 384usize;

    let try_accept = |cand_ic: &IntCircuit,
                      best: &mut Circuit,
                      best_key: &mut (usize, usize, usize),
                      best_ic: &mut IntCircuit,
                      tag: &str,
                      it: usize|
     -> bool {
        let cand = cand_ic
            .to_circuit(ring)
            .optimize_peephole()
            .eliminate_unary_negs(allow_row_sign, seed);
        let k = rank(&cand);
        if k < *best_key {
            let st = cand.stats();
            eprintln!(
                "  [ping-pong iter={it} {tag}] improved -> adds={} sh={} sc={} u={}",
                st.add_sub, st.shifts, st.scalings, st.unary_neg
            );
            *best_key = k;
            *best = cand;
            *best_ic = cand_ic.clone();
            true
        } else {
            false
        }
    };

    for it in 0..ping_pong_iters {
        let s_primal = seed
            ^ 0x5049_4E47_u64
            ^ ((it as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let (p_best, p_cur) = local_search_int_circuit_pair(
            &cur_ic,
            allow_row_sign,
            s_primal,
            threads,
            batch_rounds,
        );
        let mut improved = false;
        if p_best.gates.len() <= best_ic.gates.len()
            && try_accept(&p_best, &mut best, &mut best_key, &mut best_ic, "primal", it)
        {
            improved = true;
        }
        cur_ic = if p_best.gates.len() < p_cur.gates.len() {
            p_best
        } else {
            p_cur
        };

        let dual_circ = cur_ic.to_circuit(ring).transpose().optimize_peephole();
        if let Some(dual_ic) = IntCircuit::from_circuit(&dual_circ) {
            let s_dual = s_primal ^ 0x4455_414C_0000_0001_u64;
            let (d_best, d_cur) = local_search_int_circuit_pair(
                &dual_ic,
                false,
                s_dual,
                threads,
                batch_rounds,
            );
            let chosen_dual = if d_best.gates.len() < d_cur.gates.len() {
                d_best
            } else {
                d_cur
            };
            let back_circ = chosen_dual.to_circuit(ring).transpose().optimize_peephole();
            if let Some(back_ic) = IntCircuit::from_circuit(&back_circ) {
                if back_ic.gates.len() <= best_ic.gates.len()
                    && try_accept(&back_ic, &mut best, &mut best_key, &mut best_ic, "dual", it)
                {
                    improved = true;
                }
                if back_ic.gates.len() <= best_ic.gates.len() {
                    cur_ic = back_ic;
                }
            }
        }

        if improved {
            stagnant_pp = 0;
        } else {
            stagnant_pp += 1;
            if stagnant_pp >= 4 {
                stagnant_pp = 0;
                cur_ic = best_ic.clone();
            }
        }
    }
    best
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
    solve_once_signed_bp_opts(n_in, targets_in, out_scales, allow_row_sign, rng, top_k, cutoff, false)
}

#[allow(clippy::too_many_arguments)]
fn solve_once_signed_bp_opts(
    n_in: usize,
    targets_in: &[Vec<i64>],
    out_scales: &[BigRat],
    allow_row_sign: bool,
    rng: &mut Rng,
    top_k: usize,
    cutoff: usize,
    allow_overshoot: bool,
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
            allow_overshoot,
            None,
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
            allow_overshoot,
            None,
            &mut s,
        ) {
            return res;
        }
    }
    solve_once_signed_bp_general(
        n_in,
        targets_in,
        out_scales,
        allow_row_sign,
        rng,
        top_k,
        cutoff,
        allow_overshoot,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_once_signed_bp_warm(
    n_in: usize,
    targets_in: &[Vec<i64>],
    out_scales: &[BigRat],
    allow_row_sign: bool,
    rng: &mut Rng,
    top_k: usize,
    cutoff: usize,
    allow_overshoot: bool,
    warm_base: &[Vec<i64>],
) -> Option<IntCircuit> {
    if n_in <= 16 {
        let mut s = SignedBpScratch::<[i16; 16]>::new(targets_in.len() + warm_base.len());
        return solve_once_signed_bp_compact::<16>(
            n_in,
            targets_in,
            out_scales,
            allow_row_sign,
            rng,
            top_k,
            cutoff,
            allow_overshoot,
            Some(warm_base),
            &mut s,
        )
        .flatten();
    } else if n_in <= 32 {
        let mut s = SignedBpScratch::<[i16; 32]>::new(targets_in.len() + warm_base.len());
        return solve_once_signed_bp_compact::<32>(
            n_in,
            targets_in,
            out_scales,
            allow_row_sign,
            rng,
            top_k,
            cutoff,
            allow_overshoot,
            Some(warm_base),
            &mut s,
        )
        .flatten();
    }
    None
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
}

impl<const N: usize> SignedBpVec for [i16; N]
where
    Self: SignedBpSpec + Default,
{
    #[inline(always)]
    fn from_slice(src: &[i64]) -> Option<Self> {
        let mut out = [0i16; N];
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
        let mut out = [0i16; N];
        out[j] = 1;
        out
    }

    #[inline(always)]
    fn hash_fast(&self) -> u64 {
        <Self as SignedBpSpec>::hash_spec(self)
    }

    #[inline(always)]
    fn l1(&self) -> i32 {
        simd::l1_i16_portable(self)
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
        let mut out = [0i16; N];
        for c in 0..N {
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
        let mut out = [0i16; N];
        for c in 0..N {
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
        <Self as SignedBpSpec>::score_spec(self, unsolved_vecs, unsolved_l1, use_avx512)
    }
}

trait SignedBpSpec: Sized {
    fn hash_spec(&self) -> u64;
    fn score_spec(&self, unsolved_vecs: &[Self], unsolved_l1: &[i32], use_avx512: bool) -> i64;
}

impl SignedBpSpec for [i16; 16] {
    #[inline(always)]
    fn hash_spec(&self) -> u64 {
        hash_i16_16(self)
    }

    #[inline(always)]
    fn score_spec(&self, unsolved_vecs: &[Self], unsolved_l1: &[i32], use_avx512: bool) -> i64 {
        #[cfg(target_arch = "x86_64")]
        if use_avx512 {
            return unsafe { simd::score_signed_bp_i16_16_avx512(self, unsolved_vecs, unsolved_l1) };
        }
        let _ = use_avx512;
        simd::score_signed_bp_portable(self, unsolved_vecs, unsolved_l1)
    }
}

impl SignedBpSpec for [i16; 32] {
    #[inline(always)]
    fn hash_spec(&self) -> u64 {
        hash_i16_32(self)
    }

    #[inline(always)]
    fn score_spec(&self, unsolved_vecs: &[Self], unsolved_l1: &[i32], use_avx512: bool) -> i64 {
        #[cfg(target_arch = "x86_64")]
        if use_avx512 {
            return unsafe { simd::score_signed_bp_i16_32_avx512(self, unsolved_vecs, unsolved_l1) };
        }
        let _ = use_avx512;
        simd::score_signed_bp_portable(self, unsolved_vecs, unsolved_l1)
    }
}

pub(crate) struct SignedBpScratch<V: Copy + Eq + Default> {
    base: Vec<V>,
    base_map: EpochMap<V, u32>,
    t_lookup: EpochMap<V, u32>,
    d2_map: EpochMap<V, u32>,
    wire_sign: Vec<i8>,
    base_to_orig: Vec<usize>,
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
            d2_map: EpochMap::with_capacity_pow2((m * 32).next_power_of_two().max(512)),
            wire_sign: Vec::with_capacity(cap + 128),
            base_to_orig: Vec::with_capacity(cap + 128),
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
    allow_overshoot: bool,
    warm_base: Option<&[Vec<i64>]>,
    sc: &mut SignedBpScratch<[i16; N]>,
) -> Option<Option<IntCircuit>>
where
    [i16; N]: SignedBpVec,
{
    let m = targets_in.len();
    sc.base.clear();
    sc.base_map.clear();
    sc.t_lookup.clear();
    sc.d2_map.clear();
    sc.wire_sign.clear();
    sc.base_to_orig.clear();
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
        sc.wire_sign.push(1);
        sc.base_to_orig.push(j);
    }

    let mut max_abs = 1i16;
    if let Some(wb) = warm_base {
        for (k, wrow) in wb.iter().enumerate() {
            let mut wv = <[i16; N] as SignedBpVec>::from_slice(wrow)?;
            let wsgn = wv.sign_norm_inplace();
            if wsgn == 0 {
                continue;
            }
            let ma = wv.max_abs_lane();
            if ma > max_abs {
                max_abs = ma;
            }
            let h = wv.hash_fast();
            if !sc.base_map.contains_key(&wv, h) {
                let wid = sc.base.len();
                sc.base_map.insert(wv, h, wid as u32);
                sc.base.push(wv);
                sc.wire_sign.push(wsgn);
                sc.base_to_orig.push(n_in + k);
            }
        }
    }
    let init_base_len = sc.base.len();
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
            let ws = sc.wire_sign[idx as usize];
            sc.outputs[r] = (idx as usize, if allow_row_sign { sc.t_orig_sign[r] * sgn * ws } else { sgn * ws });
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
    let max_cand_abs = if allow_overshoot { cap_abs } else { max_abs };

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

    for wid in 0..init_base_len {
        push_d1_for_wire(wid, sc);
    }
    for &tv in &sc.unsolved_vecs {
        for j in 0..init_base_len {
            let vj = sc.base[j];
            if let Some(mut s) = tv.add_bounded(&vj, max_cand_abs)
                && s.sign_norm_inplace() != 0
            {
                let hs = s.hash_fast();
                let prev = sc.d2_map.get(&s, hs).unwrap_or(0);
                sc.d2_map.insert(s, hs, prev + 1);
            }
            if let Some(mut d) = tv.sub_bounded(&vj, max_cand_abs)
                && d.sign_norm_inplace() != 0
            {
                let hd = d.hash_fast();
                let prev = sc.d2_map.get(&d, hd).unwrap_or(0);
                sc.d2_map.insert(d, hd, prev + 1);
            }
        }
    }

    let add_wire = |a: usize,
                    b: usize,
                    sign: i8,
                    ck: [i16; N],
                    wsgn: i8,
                    sc: &mut SignedBpScratch<[i16; N]>| {
        let wid = sc.base.len();
        let sa = sc.wire_sign[a];
        let sb = sc.wire_sign[b];
        let fa = wsgn * sa;
        let fb = wsgn * sign * sb;
        let (ga, gb, gsign, eff_wsgn) = match (fa, fb) {
            (1, 1) => (a, b, 1i8, 1i8),
            (1, -1) => (a, b, -1i8, 1i8),
            (-1, 1) => (b, a, -1i8, 1i8),
            _ => (a, b, 1i8, -1i8),
        };
        sc.gates.push(IntGate { a: ga, b: gb, sign: gsign });
        sc.wire_sign.push(eff_wsgn);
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
                    let tv = sc.unsolved_vecs[pos];
                    for j in 0..wid {
                        let vj = sc.base[j];
                        if let Some(mut s) = tv.add_bounded(&vj, max_cand_abs)
                            && s.sign_norm_inplace() != 0
                        {
                            let hs = s.hash_fast();
                            if let Some(cnt) = sc.d2_map.get(&s, hs)
                                && cnt > 0
                            {
                                sc.d2_map.insert(s, hs, cnt - 1);
                            }
                        }
                        if let Some(mut d) = tv.sub_bounded(&vj, max_cand_abs)
                            && d.sign_norm_inplace() != 0
                        {
                            let hd = d.hash_fast();
                            if let Some(cnt) = sc.d2_map.get(&d, hd)
                                && cnt > 0
                            {
                                sc.d2_map.insert(d, hd, cnt - 1);
                            }
                        }
                    }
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
        for &tv in &sc.unsolved_vecs {
            if let Some(mut s) = tv.add_bounded(&ck, max_cand_abs)
                && s.sign_norm_inplace() != 0
            {
                let hs = s.hash_fast();
                let prev = sc.d2_map.get(&s, hs).unwrap_or(0);
                sc.d2_map.insert(s, hs, prev + 1);
            }
            if let Some(mut d) = tv.sub_bounded(&ck, max_cand_abs)
                && d.sign_norm_inplace() != 0
            {
                let hd = d.hash_fast();
                let prev = sc.d2_map.get(&d, hd).unwrap_or(0);
                sc.d2_map.insert(d, hd, prev + 1);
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
        let sample_all = if warm_base.is_some() { nb <= 56 } else { nb <= 36 };
        let k_lim = top_k.max(1);
        let eval_pair = |i: usize, j: usize, sc: &mut SignedBpScratch<[i16; N]>| -> usize {
            let vi = sc.base[i];
            let vj = sc.base[j];
            let mut evals = 0usize;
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
                let mut score = ck.score_unsolved(&sc.unsolved_vecs, &sc.unsolved_l1, use_avx512);
                if let Some(d2_hits) = sc.d2_map.get(&ck, h)
                    && d2_hits > 0
                {
                    score += (d2_hits as i64) * 90;
                }
                if score > 0 && !sc.best_cands.iter().any(|x| x.4 == ck) {
                    if sc.best_cands.len() < k_lim {
                        sc.best_cands.push((score, i, j, sgn, ck));
                        sc.best_cands.sort_unstable_by_key(|x| std::cmp::Reverse(x.0));
                    } else if score > sc.best_cands[k_lim - 1].0 {
                        sc.best_cands[k_lim - 1] = (score, i, j, sgn, ck);
                        sc.best_cands.sort_unstable_by_key(|x| std::cmp::Reverse(x.0));
                    }
                }
                evals += 1;
            }
            evals
        };
        if sample_all {
            for i in 0..nb {
                for j in (i + 1)..nb {
                    eval_pair(i, j, sc);
                }
            }
        } else {
            // Always probe extensions of the newest wire, then sample uniformly across all pairs.
            let max_pairs = (nb * 10).clamp(512, 2048);
            let mut tried = 0usize;
            let last_w = nb - 1;
            for j in 0..last_w {
                tried += eval_pair(j, last_w, sc);
            }
            let max_attempts = max_pairs.saturating_mul(3);
            for _ in 0..max_attempts {
                if tried >= max_pairs {
                    break;
                }
                let mut i = rng.gen_range_usize(nb);
                let mut j = rng.gen_range_usize(nb - 1);
                if j >= i {
                    j += 1;
                } else {
                    std::mem::swap(&mut i, &mut j);
                }
                tried += eval_pair(i, j, sc);
            }
        }

        if sc.best_cands.is_empty() {
            let r = sc.unsolved_row[0];
            let tr = sc.t_vecs[r];
            let mut best_dist = i32::MAX;
            let mut best_w = 0usize;
            let mut best_s = 1i8;
            for (w, bw) in sc.base.iter().enumerate() {
                let mut dp = 0i32;
                let mut dm = 0i32;
                for c in 0..n_in {
                    let tc = tr[c] as i32;
                    let bc = bw[c] as i32;
                    dp += (tc - bc).abs();
                    dm += (tc + bc).abs();
                }
                if dp < best_dist {
                    best_dist = dp;
                    best_w = w;
                    best_s = 1;
                }
                if dm < best_dist {
                    best_dist = dm;
                    best_w = w;
                    best_s = -1;
                }
            }
            let bw = sc.base[best_w];
            let mut step_col = usize::MAX;
            let mut step_sgn = 1i8;
            for c in 0..n_in {
                let rem = (tr[c] as i32) - (best_s as i32) * (bw[c] as i32);
                if rem != 0 {
                    step_col = c;
                    let delta = if rem > 0 { 1i8 } else { -1i8 };
                    step_sgn = best_s * delta;
                    break;
                }
            }
            if step_col == usize::MAX {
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
            } else {
                let mut ck = if step_sgn > 0 {
                    sc.base[best_w].add_bounded(&sc.base[step_col], cap_abs)?
                } else {
                    sc.base[best_w].sub_bounded(&sc.base[step_col], cap_abs)?
                };
                let wsgn = ck.sign_norm_inplace();
                let h = ck.hash_fast();
                if wsgn == 0 || sc.base_map.contains_key(&ck, h) {
                    return Some(None);
                }
                add_wire(best_w, step_col, step_sgn, ck, wsgn, sc);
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

    if let Some(wb) = warm_base {
        let total_in = n_in + wb.len();
        let map_w = |w: usize| -> usize {
            if w < init_base_len {
                sc.base_to_orig[w]
            } else {
                total_in + (w - init_base_len)
            }
        };
        let gates = sc
            .gates
            .iter()
            .map(|g| IntGate { a: map_w(g.a), b: map_w(g.b), sign: g.sign })
            .collect();
        let outputs = sc.outputs.iter().map(|&(sig, sgn)| (map_w(sig), sgn)).collect();
        return Some(Some(IntCircuit {
            n_in: total_in,
            gates,
            outputs,
            out_scales: out_scales.to_vec(),
        }));
    }
    Some(Some(IntCircuit {
        n_in,
        gates: sc.gates.clone(),
        outputs: sc.outputs.clone(),
        out_scales: out_scales.to_vec(),
    }))
}

#[allow(clippy::too_many_arguments)]
fn solve_once_signed_bp_general(
    n_in: usize,
    targets_in: &[Vec<i64>],
    out_scales: &[BigRat],
    allow_row_sign: bool,
    rng: &mut Rng,
    top_k: usize,
    cutoff: usize,
    allow_overshoot: bool,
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
    let max_cand_abs = if allow_overshoot { cap_abs } else { max_abs };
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
        let k_lim = top_k.max(1);
        let mut eval_pair = |i: usize, j: usize| -> usize {
            let mut evals = 0usize;
            for &sgn in &[1i8, -1i8] {
                let mut ok = true;
                let mut fnz = 0i64;
                let mut c_l1 = 0i64;
                for c in 0..n_in {
                    let vv = base[i][c] + (sgn as i64) * base[j][c];
                    let av = vv.abs();
                    if av > max_cand_abs {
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
                    if best_cands.len() < k_lim {
                        best_cands.push((score, i, j, sgn));
                        best_cands.sort_unstable_by_key(|x| std::cmp::Reverse(x.0));
                    } else if score > best_cands[k_lim - 1].0 {
                        best_cands[k_lim - 1] = (score, i, j, sgn);
                        best_cands.sort_unstable_by_key(|x| std::cmp::Reverse(x.0));
                    }
                }
                evals += 1;
            }
            evals
        };
        if sample_all {
            for i in 0..nb {
                for j in (i + 1)..nb {
                    eval_pair(i, j);
                }
            }
        } else {
            let max_pairs = (nb * 10).clamp(512, 2048);
            let max_attempts = max_pairs.saturating_mul(3);
            let mut tried = 0usize;
            for _ in 0..max_attempts {
                if tried >= max_pairs {
                    break;
                }
                let mut i = rng.gen_range_usize(nb);
                let mut j = rng.gen_range_usize(nb - 1);
                if j >= i {
                    j += 1;
                } else {
                    std::mem::swap(&mut i, &mut j);
                }
                tried += eval_pair(i, j);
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

/// Synthesize `prefix_ops` for hoisted fractional cosets, sharing sub-expressions across
/// cosets via fast joint signed GI/BP synthesis when beneficial, falling back to naive chains.
fn synthesize_coset_prefix(
    cols: usize,
    chosen: &[(BigUint, Vec<(usize, bool, BigUint)>)],
    seed: u64,
) -> Option<(Vec<LinearOp>, Vec<(usize, i8)>)> {
    // Build naive per-coset chain as guaranteed fallback.
    let mut naive_ops: Vec<LinearOp> = Vec::new();
    let mut naive_sigs: Vec<(usize, i8)> = Vec::with_capacity(chosen.len());
    for (den, cvec) in chosen {
        let mut cur_sig: Option<usize> = None;
        for (c, neg, num) in cvec {
            let term_sig = if num.is_one() {
                *c
            } else {
                let id = cols + naive_ops.len();
                naive_ops.push(LinearOp::Scale(*c, BigRat::normalize(false, num.clone(), BigUint::one())));
                id
            };
            cur_sig = Some(match cur_sig {
                None => {
                    if *neg {
                        let id = cols + naive_ops.len();
                        naive_ops.push(LinearOp::Neg(term_sig));
                        id
                    } else {
                        term_sig
                    }
                }
                Some(acc) => {
                    let id = cols + naive_ops.len();
                    if *neg {
                        naive_ops.push(LinearOp::Sub(acc, term_sig));
                    } else {
                        naive_ops.push(LinearOp::Add(acc, term_sig));
                    }
                    id
                }
            });
        }
        let sum_sig = cur_sig?;
        let scaled_id = cols + naive_ops.len();
        naive_ops.push(LinearOp::Scale(sum_sig, BigRat::normalize(false, BigUint::one(), den.clone())));
        naive_sigs.push((scaled_id, 1i8));
    }

    if chosen.len() < 2 {
        return Some((naive_ops, naive_sigs));
    }

    // Attempt joint integer synthesis of all coset numerator vectors so shared terms are reused.
    let mut int_rows: Vec<Vec<i64>> = Vec::with_capacity(chosen.len());
    for (_, cvec) in chosen {
        let mut row = vec![0i64; cols];
        for (c, neg, num) in cvec {
            let Some(v) = num.to_u128() else {
                return Some((naive_ops, naive_sigs));
            };
            if v > (1u128 << 30) {
                return Some((naive_ops, naive_sigs));
            }
            row[*c] = if *neg { -(v as i64) } else { v as i64 };
        }
        int_rows.push(row);
    }

    let scales = vec![BigRat::one(); chosen.len()];
    let adj = find_exact_triangles(&int_rows);
    let mut best_ic: Option<IntCircuit> = None;
    let mut best_len = naive_ops.len().saturating_sub(chosen.len());
    for t in 0..24usize {
        let mut rng = Rng::stream(seed ^ 0xC05E_754A_u64, 0, t as u64);
        let top_k = [1, 2, 3, 4][t % 4];
        let ic = if (t & 1) == 1 && cols <= 64 {
            solve_once_signed_bp(cols, &int_rows, &scales, false, &mut rng, top_k, best_len)
        } else {
            let do_peel = (t % 3) != 0;
            let use_doubling = ((t >> 1) & 1) == 0;
            let finish_bonus = [0, 40, 100][(t / 4) % 3];
            solve_once_signed_gi(
                cols,
                &int_rows,
                &scales,
                &adj,
                do_peel,
                &mut rng,
                top_k,
                finish_bonus,
                use_doubling,
                best_len,
            )
        };
        if let Some(cand) = ic
            && cand.gates.len() < best_len
        {
            best_len = cand.gates.len();
            best_ic = Some(cand);
        }
    }

    let Some(ic) = best_ic else {
        return Some((naive_ops, naive_sigs));
    };

    let mut ops: Vec<LinearOp> = ic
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
    let mut sigs: Vec<(usize, i8)> = Vec::with_capacity(chosen.len());
    for (k, (den, _)) in chosen.iter().enumerate() {
        let (sum_sig, out_sgn) = ic.outputs[k];
        let scaled_id = cols + ops.len();
        ops.push(LinearOp::Scale(sum_sig, BigRat::normalize(false, BigUint::one(), den.clone())));
        sigs.push((scaled_id, out_sgn));
    }
    Some((ops, sigs))
}

/// **Internal DAG shift / scalar hoisting:**
/// For a rational matrix `M` (especially dyadic `Z[1/2]` matrices like `48_201_L`,
/// `48_203-16CoB_L`, `48_203-d18-CoB_L`), extract repeated fractional sub-vectors
/// `w_k = sum(c_j * i_j) / d` (e.g., `(i0 + i3 + i4 + i7)/2` or `(i1 + i3)/2`) that
/// appear identically (up to sign) in `>= 2` rows (or even 1 row if it strictly lowers
/// scaling count vs per-row scaling!).
///
/// The outer option indicates whether hoisting applies; an attempted batch may find no circuit.
#[allow(clippy::too_many_arguments)]
fn try_hoist_fractional_cosets(
    mat: &SmsMatrix,
    ring: RingKind,
    cfg: &OptQConfig,
    phase: &'static str,
    trial_offset: usize,
    trial_start: usize,
    start_time: Instant,
    overall_stats: Option<(usize, usize, usize, usize, usize)>,
    phase_best_score: &mut usize,
    on_progress: &mut (dyn FnMut(&OptProgress) + Send),
) -> Option<Option<Circuit>> {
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

    // Synthesize hoisted coset nodes `w_k = (sum num_j * i_j) / den` jointly when beneficial.
    let (prefix_ops, coset_sigs) = synthesize_coset_prefix(cols, &chosen, cfg.seed)?;

    // Account for any sign flip introduced by shared coset synthesis in `aug_rows`.
    for (k, &(_, csgn)) in coset_sigs.iter().enumerate() {
        if csgn < 0 {
            for row in &mut aug_rows {
                if !row[cols + k].is_zero() {
                    row[cols + k] = row[cols + k].neg();
                }
            }
        }
    }

    // Build augmented integer matrix (now pure integer if all denominators were hoisted!).
    let aug_cols = cols + chosen.len();
    let mut aug_data = Vec::with_capacity(rows * aug_cols);
    for row in &aug_rows {
        aug_data.extend(row.iter().cloned());
    }
    let aug_mat = SmsMatrix { rows, cols: aug_cols, kind: mat.kind, data: aug_data };

    // Synthesize the augmented matrix (`rows x (cols + chosen.len())`).
    let aug_cfg = OptQConfig { hoist_scales: false, ..cfg.clone() };
    let Some(aug_circ) = synthesize_q_matrix_direct_with_progress(
        &aug_mat,
        ring,
        &aug_cfg,
        phase,
        trial_offset,
        trial_start,
        start_time,
        overall_stats,
        false,
        phase_best_score,
        &mut *on_progress,
    )
    .ok()? else { return Some(None) };

    // Stitch `prefix_ops` (which defines `coset_sigs`) into `aug_circ`.
    let n_prefix = prefix_ops.len();
    let map_aug_sig = |s: usize| -> usize {
        if s < cols {
            s
        } else if s < aug_cols {
            coset_sigs[s - cols].0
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
        .eliminate_unary_negs(false, cfg.seed);
    Some(Some(stitched))
}

/// Also try **column-level scale hoisting**: selectively hoist `s * i_c` for columns where
/// extracting `s = gcd / lcm_den` is net-beneficial (pure GCD extraction, or fractional
/// entries that benefit at least as much as integers are inflated), and compose with
/// `coset-hoist` when the scaled matrix still contains fractional entries.
/// The outer option indicates whether hoisting applies; an attempted batch may find no circuit.
#[allow(clippy::too_many_arguments)]
fn try_hoist_column_scales(
    mat: &SmsMatrix,
    ring: RingKind,
    cfg: &OptQConfig,
    trial_offset: usize,
    trial_start: usize,
    start_time: Instant,
    overall_stats: Option<(usize, usize, usize, usize, usize)>,
    phase_best_score: &mut usize,
    on_progress: &mut (dyn FnMut(&OptProgress) + Send),
) -> Option<Option<Circuit>> {
    let rows = mat.rows;
    let cols = mat.cols;
    let mut col_scales: Vec<BigRat> = vec![BigRat::one(); cols];
    let mut any_hoisted = false;
    for c in 0..cols {
        let mut lcm_den = 1u128;
        let mut g_num = 0u128;
        let mut nz = 0usize;
        let mut frac_entries = 0usize;
        let mut ok = true;
        for r in 0..rows {
            let v = mat.at(r, c);
            if v.is_zero() {
                continue;
            }
            nz += 1;
            if !v.den.is_one() {
                frac_entries += 1;
            }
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
                // Skip columns where a rare fraction forces many integer entries (e.g. 1 -> 2) to inflate.
                let beneficial = if lcm_den == 1 && g_num > 1 {
                    true
                } else {
                    let mut blown_up = 0usize;
                    for r in 0..rows {
                        let v = mat.at(r, c);
                        if v.is_zero() || !v.den.is_one() {
                            continue;
                        }
                        let scaled = v.div(&sc);
                        if scaled.num > v.num {
                            blown_up += 1;
                        }
                    }
                    frac_entries >= 2 && blown_up <= frac_entries
                };
                if beneficial {
                    col_scales[c] = sc;
                    any_hoisted = true;
                }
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
    // Hybrid col-hoist + coset-hoist when the scaled matrix still has fractional entries.
    let inner_opt = if !scaled_mat.is_integer() {
        if let Some(hybrid) = try_hoist_fractional_cosets(
            &scaled_mat,
            ring,
            &aug_cfg,
            "col-hoist",
            trial_offset,
            trial_start,
            start_time,
            overall_stats,
            phase_best_score,
            &mut *on_progress,
        ) {
            hybrid
        } else {
            synthesize_q_matrix_direct_with_progress(
                &scaled_mat,
                ring,
                &aug_cfg,
                "col-hoist",
                trial_offset,
                trial_start,
                start_time,
                overall_stats,
                false,
                phase_best_score,
                &mut *on_progress,
            )
            .ok()?
        }
    } else {
        synthesize_q_matrix_direct_with_progress(
            &scaled_mat,
            ring,
            &aug_cfg,
            "col-hoist",
            trial_offset,
            trial_start,
            start_time,
            overall_stats,
            false,
            phase_best_score,
            &mut *on_progress,
        )
        .ok()?
    };
    let Some(inner) = inner_opt else {
        return Some(None);
    };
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
    Some(Some(
        Circuit::new(cols, ring, ops, outputs)
            .optimize_peephole()
            .eliminate_unary_negs(false, cfg.seed),
    ))
}

fn circuit_opt_stats(c: &Circuit, allow_row_sign: bool) -> (usize, usize, usize, usize, usize) {
    let st = c.stats();
    let u = if allow_row_sign { 0 } else { st.unary_neg };
    let tot = st.add_sub + st.shifts + st.scalings + u;
    (tot, st.add_sub, st.shifts, st.scalings, st.unary_neg)
}

/// Core integer-matrix synthesis (per-row exact rational scale factor pulled out).
/// Uses dynamic chunked work-stealing across threads with cache-line-isolated atomics
/// so faster CCD1 cores naturally absorb more trials than CCD0 on hybrid X3D CPUs,
/// and deterministic per-trial RNG seeding independent of thread count.
fn synthesize_q_matrix_direct_with_progress(
    mat: &SmsMatrix,
    ring: RingKind,
    cfg: &OptQConfig,
    phase: &'static str,
    trial_offset: usize,
    trial_start: usize,
    start_time: Instant,
    override_stats: Option<(usize, usize, usize, usize, usize)>,
    report_local_best: bool,
    phase_best_score: &mut usize,
    on_progress: &mut (dyn FnMut(&OptProgress) + Send),
) -> Result<Option<Circuit>> {
    const MIN_EMIT_MS: u64 = 250;
    const HEARTBEAT_MS: u64 = 2_000;

    let (int_rows, out_scales) = mat.to_scaled_int_rows()?;
    let n_in = mat.cols;
    let adj = find_exact_triangles(&int_rows);
    let best_score = CachePaddedAtomicUsize::new(*phase_best_score);
    let next_trial = CachePaddedAtomicUsize::new(0);
    let done_trials = CachePaddedAtomicUsize::new(0);
    let batch_start_ms = start_time.elapsed().as_millis() as u64;
    let last_hb_ms = AtomicU64::new(batch_start_ms);
    let trials = cfg.trials.max(1);
    let nt = cfg.threads.max(1).min(trials);
    // Keep chunks small enough that hybrid CCD0/CCD1 cores balance cleanly without stragglers.
    let chunk = (trials / (nt * 8)).clamp(1, 4);
    let pins = worker_pin_list(cfg.pin, nt, 64 * 1024);

    // Publish the phase at its start, so the timeline shows when the switch occurs.
    if let Some(stats) = override_stats {
        on_progress(&OptProgress {
            status: "running",
            phase,
            elapsed_s: start_time.elapsed().as_secs_f64(),
            trials_done: trial_offset,
            trials_per_phase: trials,
            best_total: stats.0,
            best_adds: stats.1,
            best_shifts: stats.2,
            best_scalings: stats.3,
            best_unary_neg: stats.4,
        });
    }

    struct ProgressState<'a> {
        cb: &'a mut (dyn FnMut(&OptProgress) + Send),
        best_key: (usize, usize, usize),
        best_stats: Option<(usize, usize, usize, usize, usize)>,
        last_emit_ms: u64,
        emitted_any: bool,
    }
    let progress = Mutex::new(ProgressState {
        cb: on_progress,
        best_key: (usize::MAX, usize::MAX, usize::MAX),
        best_stats: override_stats,
        last_emit_ms: batch_start_ms,
        emitted_any: override_stats.is_some(),
    });

    let winners: Vec<[Option<((usize, usize, usize, usize), Circuit, IntCircuit)>; 4]> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(nt);
        for tid in 0..nt {
            let rows_ref = &int_rows;
            let scales_ref = &out_scales;
            let adj_ref = &adj;
            let best_ref = &best_score.inner;
            let next_ref = &next_trial.inner;
            let done_ref = &done_trials.inner;
            let hb_ref = &last_hb_ms;
            let prog_ref = &progress;
            let pin_cpu = pins[tid];
            handles.push(s.spawn(move || {
                if let Some(cpu) = pin_cpu {
                    pin_current_thread(cpu);
                }
                let mut bp_s16 = (n_in <= 16).then(|| SignedBpScratch::<[i16; 16]>::new(rows_ref.len()));
                let mut bp_s32 = (n_in > 16 && n_in <= 32).then(|| SignedBpScratch::<[i16; 32]>::new(rows_ref.len()));
                let mut local_buckets: [Option<((usize, usize, usize, usize), Circuit, IntCircuit)>; 4] =
                    [None, None, None, None];
                let mut local_key = (usize::MAX, usize::MAX, usize::MAX, usize::MAX);
                let mut local_best_tot = usize::MAX;
                loop {
                    let start = next_ref.fetch_add(chunk, Ordering::Relaxed);
                    if start >= trials {
                        break;
                    }
                    let end = (start + chunk).min(trials);
                    let mut chunk_done = 0usize;
                    for trial in start..end {
                        chunk_done += 1;
                        let t = trial_start + trial;
                        // Seed deterministically by trial ID `t` so results do not shift with `--threads`.
                        let mut rng = Rng::stream(cfg.seed, 0, t as u64);
                        let top_k = [1, 2, 3, 5, 8][t % 5];
                        let finish_bonus = [0, 25, 80, 150][(t / 5) % 4];
                        let use_doubling = ((t >> 1) & 1) == 0;
                        let do_peel = (t % 3) != 0;
                        let limit = best_ref.load(Ordering::Relaxed);
                        let run_bp = ((t & 1) == 1 && n_in <= 32)
                            || ((t & 3) == 1 && n_in > 32 && n_in <= 96);
                        let cand = if run_bp {
                            let bp_k = [1, 2, 3, 4][t % 4];
                            let allow_overshoot = (t / 2) % 3 == 0;
                            let bp_cut = limit.saturating_add(if cfg.allow_row_sign { 0 } else { 8 });
                            if let Some(ref mut s16) = bp_s16 {
                                match solve_once_signed_bp_compact::<16>(
                                    n_in, rows_ref, scales_ref, cfg.allow_row_sign, &mut rng, bp_k, bp_cut,
                                    allow_overshoot, None, s16,
                                ) {
                                    Some(res) => res,
                                    None => solve_once_signed_bp_general(
                                        n_in, rows_ref, scales_ref, cfg.allow_row_sign, &mut rng, bp_k, bp_cut,
                                        allow_overshoot,
                                    ),
                                }
                            } else if let Some(ref mut s32) = bp_s32 {
                                match solve_once_signed_bp_compact::<32>(
                                    n_in, rows_ref, scales_ref, cfg.allow_row_sign, &mut rng, bp_k, bp_cut,
                                    allow_overshoot, None, s32,
                                ) {
                                    Some(res) => res,
                                    None => solve_once_signed_bp_general(
                                        n_in, rows_ref, scales_ref, cfg.allow_row_sign, &mut rng, bp_k, bp_cut,
                                        allow_overshoot,
                                    ),
                                }
                            } else {
                                solve_once_signed_bp_general(
                                    n_in, rows_ref, scales_ref, cfg.allow_row_sign, &mut rng, bp_k, bp_cut,
                                    allow_overshoot,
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
                                circ = circ.eliminate_unary_negs(false, cfg.seed);
                            }
                            let st = circ.stats();
                            let u = if cfg.allow_row_sign { 0 } else { st.unary_neg };
                            let tot = st.add_sub + st.shifts + st.scalings + u;
                            let key = (tot, st.mult_like(), st.unary_neg);
                            let full_key = (tot, st.mult_like(), st.unary_neg, t);
                            let bkt = t & 3;
                            if full_key >= local_key {
                                if local_buckets[bkt]
                                    .as_ref()
                                    .is_none_or(|(bk, _, _)| full_key < *bk)
                                {
                                    local_buckets[bkt] = Some((full_key, circ, ic));
                                }
                                continue;
                            }
                            if full_key < local_key {
                                local_key = full_key;
                                local_best_tot = tot;
                                let prev_best = best_ref.fetch_min(tot, Ordering::Relaxed);
                                local_buckets[bkt] = Some((full_key, circ, ic));
                                if report_local_best && tot <= prev_best {
                                    let done_now = done_ref.load(Ordering::Relaxed) + chunk_done;
                                    let elapsed = start_time.elapsed();
                                    let now_ms = elapsed.as_millis() as u64;
                                    if let Ok(mut ps) = prog_ref.lock()
                                        && key < ps.best_key
                                    {
                                        ps.best_key = key;
                                        let stats = (tot, st.add_sub, st.shifts, st.scalings, st.unary_neg);
                                        ps.best_stats = Some(stats);
                                        if !ps.emitted_any || now_ms.saturating_sub(ps.last_emit_ms) >= MIN_EMIT_MS {
                                            ps.emitted_any = true;
                                            ps.last_emit_ms = now_ms;
                                            (ps.cb)(&OptProgress {
                                                status: "running",
                                                phase,
                                                elapsed_s: elapsed.as_secs_f64(),
                                                trials_done: trial_offset + done_now,
                                                trials_per_phase: trials,
                                                best_total: stats.0,
                                                best_adds: stats.1,
                                                best_shifts: stats.2,
                                                best_scalings: stats.3,
                                                best_unary_neg: stats.4,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let done_now = done_ref.fetch_add(chunk_done, Ordering::Relaxed) + chunk_done;
                    if tid == 0 {
                        let elapsed = start_time.elapsed();
                        let now_ms = elapsed.as_millis() as u64;
                        let prev_hb = hb_ref.load(Ordering::Relaxed);
                        if now_ms.saturating_sub(prev_hb) >= HEARTBEAT_MS
                            && hb_ref
                                .compare_exchange(prev_hb, now_ms, Ordering::Relaxed, Ordering::Relaxed)
                                .is_ok()
                            && let Ok(mut ps) = prog_ref.lock()
                            && let Some(stats) = ps.best_stats
                            && now_ms.saturating_sub(ps.last_emit_ms) >= MIN_EMIT_MS
                        {
                            ps.emitted_any = true;
                            ps.last_emit_ms = now_ms;
                            (ps.cb)(&OptProgress {
                                status: "running",
                                phase,
                                elapsed_s: elapsed.as_secs_f64(),
                                trials_done: trial_offset + done_now,
                                trials_per_phase: trials,
                                best_total: stats.0,
                                best_adds: stats.1,
                                best_shifts: stats.2,
                                best_scalings: stats.3,
                                best_unary_neg: stats.4,
                            });
                        }
                    }
                }
                local_buckets
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    *phase_best_score = best_score.inner.load(Ordering::Relaxed);
    let mut merged: [Option<((usize, usize, usize, usize), Circuit, IntCircuit)>; 4] =
        [None, None, None, None];
    for wb in winners {
        for (b, slot) in wb.into_iter().enumerate() {
            if let Some((k, c, ic)) = slot
                && merged[b].as_ref().is_none_or(|(mk, _, _)| k < *mk)
            {
                merged[b] = Some((k, c, ic));
            }
        }
    }
    let mut seeds: Vec<((usize, usize, usize, usize), Circuit, IntCircuit)> =
        merged.into_iter().flatten().collect();
    if seeds.is_empty() {
        return Ok(None);
    }
    seeds.sort_by_key(|(k, _, _)| *k);
    let mut best_tri = (seeds[0].0.0, seeds[0].0.1, seeds[0].0.2);
    let seed_ics: Vec<IntCircuit> = seeds.iter().map(|(_, _, ic)| ic.clone()).collect();
    let mut best = seeds.into_iter().next().unwrap().1;
    let lns_rounds = if trials >= 50_000 {
        384
    } else if trials >= 2_000 {
        128
    } else {
        24
    };
    let n_seeds = if trials >= 50_000 { seed_ics.len() } else { 1 };
    for (si, seed_ic) in seed_ics.iter().take(n_seeds).enumerate() {
        let improved_ic = local_search_int_circuit_opts(
            seed_ic,
            cfg.allow_row_sign,
            cfg.seed ^ (trial_start as u64) ^ ((si as u64).wrapping_mul(0x9E37_79B9)),
            nt,
            lns_rounds,
        );
        if improved_ic.gates.len() <= seed_ic.gates.len() {
            let circ = improved_ic
                .to_circuit(ring)
                .optimize_peephole()
                .eliminate_unary_negs(false, cfg.seed);
            let st = circ.stats();
            let u = if cfg.allow_row_sign { 0 } else { st.unary_neg };
            let tot = st.add_sub + st.shifts + st.scalings + u;
            let key = (tot, st.mult_like(), st.unary_neg);
            if key < best_tri {
                best_tri = key;
                *phase_best_score = (*phase_best_score).min(tot);
                best = circ;
            }
        }
    }
    best = best.eliminate_unary_negs(false, cfg.seed);
    if report_local_best {
        let stats = circuit_opt_stats(&best, cfg.allow_row_sign);
        let done_now = done_trials.inner.load(Ordering::Relaxed);
        on_progress(&OptProgress {
            status: "running",
            phase,
            elapsed_s: start_time.elapsed().as_secs_f64(),
            trials_done: trial_offset + done_now,
            trials_per_phase: trials,
            best_total: stats.0,
            best_adds: stats.1,
            best_shifts: stats.2,
            best_scalings: stats.3,
            best_unary_neg: stats.4,
        });
    }
    Ok(Some(best))
}

/// Optimize a linear matrix over `Z`, `Z[1/2]`, `Q`, or `F_p` with internal DAG shift hoisting,
/// peephole/cancellation rewriting, and zero-`uneg` sign elimination.
pub fn synthesize_matrix(mat: &SmsMatrix, ring: RingKind, cfg: &OptQConfig) -> Result<Circuit> {
    synthesize_matrix_with_progress(mat, ring, cfg, |_| {})
}

/// Same as [`synthesize_matrix`], emitting coarse-grained [`OptProgress`] checkpoints.
pub fn synthesize_matrix_with_progress(
    mat: &SmsMatrix,
    ring: RingKind,
    cfg: &OptQConfig,
    mut on_progress: impl FnMut(&OptProgress) + Send,
) -> Result<Circuit> {
    let start_time = Instant::now();
    if let RingKind::Fp(p) = ring {
        return synthesize_fp_matrix_with_progress(mat, p, cfg, start_time, &mut on_progress);
    }
    let trials = cfg.trials.max(1);
    let hoist = cfg.hoist_scales && !mat.is_integer();
    let batch_size = if cfg.phase_rotate == 0 || !hoist {
        trials
    } else {
        cfg.phase_rotate.min(trials)
    };
    let rank_key = |c: &Circuit| {
        let st = c.stats();
        let u = if cfg.allow_row_sign { 0 } else { st.unary_neg };
        (st.add_sub + st.mult_like() + u, st.mult_like(), st.unary_neg)
    };
    let mut best: Option<Circuit> = None;
    let mut cumulative_trials = 0;
    let mut coset_available = hoist;
    let mut column_available = hoist;
    let mut phase_best_scores = [usize::MAX; 3];

    for trial_start in (0..trials).step_by(batch_size) {
        let batch_trials = batch_size.min(trials - trial_start);
        let batch_cfg = OptQConfig { trials: batch_trials, ..cfg.clone() };
        for (phase_index, phase) in ["direct", "coset-hoist", "col-hoist"].into_iter().enumerate() {
            let phase_best_score = &mut phase_best_scores[phase_index];
            let previous_stats = best.as_ref().map(|c| circuit_opt_stats(c, cfg.allow_row_sign));
            // Every batch reports the full per-phase budget.
            let mut emit = |pr: &OptProgress| {
                let mut pr = pr.clone();
                pr.trials_per_phase = trials;
                on_progress(&pr);
            };
            let candidate = match phase {
                "direct" => Some(synthesize_q_matrix_direct_with_progress(
                    mat, ring, &batch_cfg, phase, cumulative_trials, trial_start,
                    start_time, previous_stats, previous_stats.is_none(), phase_best_score, &mut emit,
                )?),
                "coset-hoist" if coset_available => {
                    let candidate = try_hoist_fractional_cosets(
                        mat, ring, &batch_cfg, "coset-hoist", cumulative_trials, trial_start,
                        start_time, previous_stats, phase_best_score, &mut emit,
                    );
                    coset_available = candidate.is_some();
                    candidate
                }
                "col-hoist" if column_available => {
                    let candidate = try_hoist_column_scales(
                        mat, ring, &batch_cfg, cumulative_trials, trial_start,
                        start_time, previous_stats, phase_best_score, &mut emit,
                    );
                    column_available = candidate.is_some();
                    candidate
                }
                _ => None,
            };
            let Some(candidate) = candidate else { continue };
            if phase == "direct" && batch_size == trials && candidate.is_none() {
                anyhow::bail!("failed to synthesize a valid integer/rational circuit");
            }
            cumulative_trials += batch_trials;
            if let Some(candidate) = candidate
                && best.as_ref().is_none_or(|current| rank_key(&candidate) < rank_key(current))
            {
                best = Some(candidate);
            }
            // The first direct batch emits its own final result.
            if (previous_stats.is_some() || phase != "direct")
                && let Some(best) = best.as_ref()
            {
                let stats = circuit_opt_stats(best, cfg.allow_row_sign);
                on_progress(&OptProgress {
                    status: "running",
                    phase,
                    elapsed_s: start_time.elapsed().as_secs_f64(),
                    trials_done: cumulative_trials,
                    trials_per_phase: trials,
                    best_total: stats.0,
                    best_adds: stats.1,
                    best_shifts: stats.2,
                    best_scalings: stats.3,
                    best_unary_neg: stats.4,
                });
            }
        }
    }
    let best = best.context("failed to synthesize a valid integer/rational circuit")?;
    Ok(best.optimize_peephole().eliminate_unary_negs(false, cfg.seed))
}

/// General `F_p` (odd prime `p`) synthesis via centered signed lift + modular fallback.
fn synthesize_fp_matrix_with_progress(
    mat: &SmsMatrix,
    p: u64,
    cfg: &OptQConfig,
    start_time: Instant,
    on_progress: &mut (dyn FnMut(&OptProgress) + Send),
) -> Result<Circuit> {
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
    let mut phase_best_score = usize::MAX;
    let circ = synthesize_q_matrix_direct_with_progress(
        &lifted,
        RingKind::Fp(p),
        cfg,
        "fp-direct",
        0,
        0,
        start_time,
        None,
        true,
        &mut phase_best_score,
        on_progress,
    )?.context("failed to synthesize a valid integer/rational circuit")?;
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
        phase_rotate: 0,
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
    fn phase_rotation_preserves_budget_and_global_best() {
        let txt = "2 5 Q\n1 1 1/2\n1 2 1/2\n1 3 1/2\n1 4 1/2\n1 5 1\n2 1 1/2\n2 2 1/2\n2 3 1/2\n2 4 1/2\n2 5 -1\n0 0 0\n";
        let mat = SmsMatrix::parse(txt).unwrap();
        let cfg = OptQConfig { trials: 7, phase_rotate: 3, ..Default::default() };
        let mut progress = Vec::new();
        let circ = synthesize_matrix_with_progress(&mat, RingKind::Q, &cfg, |pr| {
            progress.push(pr.clone());
        }).unwrap();
        verify_slp_text(&circ.to_slp_string(true), &mat, RingKind::Q).unwrap();
        let expected = [
            ("direct", 3), ("coset-hoist", 6), ("col-hoist", 9),
            ("direct", 12), ("coset-hoist", 15), ("col-hoist", 18),
            ("direct", 19), ("coset-hoist", 20), ("col-hoist", 21),
        ];
        let mut batches = progress.iter().map(|pr| (pr.phase, pr.trials_done));
        for checkpoint in expected {
            assert!(batches.any(|sample| sample == checkpoint), "missing {checkpoint:?}");
        }
        assert_eq!(progress.last().unwrap().trials_done, 21);
        assert!(progress.iter().all(|pr| pr.trials_per_phase == 7));
        assert!(progress.windows(2).all(|pair| pair[0].best_total >= pair[1].best_total));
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

    #[test]
    fn shared_coset_prefix_and_hybrid_col_hoist_verified() {
        // Two cosets sharing `(i0 + i1)` should be synthesized jointly and verify exactly.
        let txt = "\
2 6 Q
1 1 1/2
1 2 1/2
1 3 1/2
1 5 1
2 1 1/2
2 2 1/2
2 4 1/2
2 6 1
0 0 0
";
        let m = SmsMatrix::parse(txt).unwrap();
        let cfg = OptQConfig { trials: 16, threads: 1, seed: 7, hoist_scales: true, ..Default::default() };
        let circ = synthesize_matrix(&m, RingKind::ZHalf, &cfg).unwrap();
        verify_slp_text(&circ.to_slp_string(true), &m, RingKind::ZHalf).unwrap();

        // Column 1 has a single 1/2 and three 1s; column 2 has all 1/2s.
        let mut hm = SmsMatrix::zeros(4, 3, 'Q');
        hm.data[0] = BigRat::from_i64(1);
        hm.data[1] = BigRat::normalize(false, BigUint::one(), BigUint::from_u128(2));
        hm.data[2] = BigRat::normalize(false, BigUint::one(), BigUint::from_u128(2));
        for r in 1..4 {
            hm.data[r * 3] = BigRat::from_i64(1);
            hm.data[r * 3 + 1] = BigRat::normalize(false, BigUint::one(), BigUint::from_u128(2));
            hm.data[r * 3 + 2] = BigRat::from_i64(if r % 2 == 0 { 1 } else { -1 });
        }
        let hcirc = synthesize_matrix(&hm, RingKind::ZHalf, &cfg).unwrap();
        verify_slp_text(&hcirc.to_slp_string(true), &hm, RingKind::ZHalf).unwrap();
    }

    #[test]
    fn local_search_removes_redundant_gate_and_preserves_semantics() {
        // Build an IntCircuit computing o0 = i0 + i1 + i2 twice (with a duplicate gate)
        // plus one more output using the duplicate, so local search eliminates the redundant gate.
        let ic = IntCircuit {
            n_in: 4,
            gates: vec![
                IntGate { a: 0, b: 1, sign: 1 }, // 4: i0 + i1
                IntGate { a: 4, b: 2, sign: 1 }, // 5: i0 + i1 + i2
                IntGate { a: 0, b: 1, sign: 1 }, // 6: i0 + i1 (duplicate of 4)
                IntGate { a: 6, b: 3, sign: 1 }, // 7: i0 + i1 + i3
            ],
            outputs: vec![(5, 1), (7, 1)],
            out_scales: vec![BigRat::one(); 2],
        };
        let improved = local_search_int_circuit(&ic, false, 99);
        assert!(
            improved.gates.len() < ic.gates.len(),
            "expected local search to remove duplicate gate: before={} after={}",
            ic.gates.len(),
            improved.gates.len()
        );
        let mut mat = SmsMatrix::zeros(2, 4, 'M');
        mat.data[0] = BigRat::from_i64(1);
        mat.data[1] = BigRat::from_i64(1);
        mat.data[2] = BigRat::from_i64(1);
        mat.data[4] = BigRat::from_i64(1);
        mat.data[5] = BigRat::from_i64(1);
        mat.data[7] = BigRat::from_i64(1);
        let slp = improved.to_circuit(RingKind::Z).to_slp_string(true);
        verify_slp_text(&slp, &mat, RingKind::Z).unwrap();
    }
}
