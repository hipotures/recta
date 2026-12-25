//! Exact subspace-compressed `F_2` Subset-SAT (`Rank-LNS`) for `4x4x4` rank-47 schemes.
//!
//! For any subset `I` of `m` terms from a verified `4x4x4` `F_2` scheme `S`:
//! 1. Compute canonical RREF `F_2` row bases `B_U (d_U)`, `B_V (d_V)`, `B_W (d_W)` spanning `I`
//!    (optionally augmented with 1 external vector from `S \ I` on the smallest-dim leg to
//!    enable cross-subspace cancellation moves creating `pairs >= 1` flip escapes).
//! 2. Compress `T_sub = ∑_{r ∈ I} u_r ⊗ v_r ⊗ w_r` from `4096` equations down to `d_U * d_V * d_W`.
//! 3. Mine Kruskal-violation subsets (`d_U + d_V + d_W <= 2m + 1`, `d_U * d_V * d_W <= max_vol`).
//! 4. Encode exact rank-`m` decomposition into in-process `nodus::Solver` (or `PortfolioSolver`)
//!    with non-zero guards, strict lex symmetry breaking, and exact blocking clause(s) for the
//!    original solution `I*` (plus multi-solution harvesting).
//! 5. Map every SAT replacement `I'` back to `u16` triples, verify all `4096/4096` `F_2` Brent
//!    equations on `S' = (S \ I) ∪ I'`, and immediately burst-flip if `pairs(S') > 0`.

use crate::flip_f2::{F2Scheme4x4, apply_flip_pub, reduce_terms_pub};
use crate::format::write_atomic_text;
use crate::rng::Rng;
use crate::synth_f2::{BpConfig, BpScratch, bp_once_f2_with_scratch};
use anyhow::{Context, Result, bail};
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// F_2 subspace (RREF) linear algebra helpers over u16
// ---------------------------------------------------------------------------

/// Compute a canonical RREF `F_2` basis for `vecs`, returning `(basis_rows, pivot_cols)`.
pub fn f2_rref_basis(vecs: &[u16]) -> (Vec<u16>, Vec<usize>) {
    let mut rows: Vec<u16> = Vec::new();
    let mut pivots: Vec<usize> = Vec::new();
    for &raw in vecs {
        let mut v = raw;
        for (idx, &p) in pivots.iter().enumerate() {
            if (v >> p) & 1 != 0 {
                v ^= rows[idx];
            }
        }
        if v == 0 {
            continue;
        }
        let p = v.trailing_zeros() as usize;
        // Back-eliminate pivot bit `p` from all existing rows.
        for r in &mut rows {
            if (*r >> p) & 1 != 0 {
                *r ^= v;
            }
        }
        rows.push(v);
        pivots.push(p);
    }
    // Sort by pivot column for canonical determinism.
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.sort_by_key(|&i| pivots[i]);
    let basis = order.iter().map(|&i| rows[i]).collect();
    let pcols = order.iter().map(|&i| pivots[i]).collect();
    (basis, pcols)
}

/// Project `v` (assumed in `span(basis)`) onto canonical RREF basis coordinates.
#[inline]
pub fn f2_project(v: u16, basis: &[u16], pivots: &[usize]) -> Option<u16> {
    let mut coord = 0u16;
    let mut recon = 0u16;
    for (i, &p) in pivots.iter().enumerate() {
        if (v >> p) & 1 != 0 {
            coord |= 1u16 << i;
            recon ^= basis[i];
        }
    }
    if recon == v { Some(coord) } else { None }
}

/// Reconstruct a `u16` vector from coordinates in `basis`.
#[inline]
pub fn f2_reconstruct(coord: u16, basis: &[u16]) -> u16 {
    let mut out = 0u16;
    let mut m = coord;
    while m != 0 {
        let i = m.trailing_zeros() as usize;
        m &= m - 1;
        out ^= basis[i];
    }
    out
}

/// Fast `F_2` span rank of `vecs` (zero heap allocation).
#[inline]
pub fn f2_rank_u16(vecs: &[u16]) -> usize {
    let mut basis = [0u16; 16];
    let mut rank = 0usize;
    for &raw in vecs {
        let mut v = raw;
        for &b in &basis[..rank] {
            let p = b.trailing_zeros();
            if (v >> p) & 1 != 0 {
                v ^= b;
            }
        }
        if v != 0 {
            basis[rank] = v;
            rank += 1;
        }
    }
    rank
}

/// Count exact flip pairs (`u_i==u_j` or `v_i==v_j` or `w_i==w_j`) in a scheme.
#[inline]
pub fn count_flip_pairs(terms: &[(u16, u16, u16)]) -> usize {
    let n = terms.len();
    let mut cnt = 0usize;
    for i in 0..n {
        let (ui, vi, wi) = terms[i];
        for &(uj, vj, wj) in &terms[(i + 1)..] {
            if ui == uj { cnt += 1; }
            if vi == vj { cnt += 1; }
            if wi == wj { cnt += 1; }
        }
    }
    cnt
}

// ---------------------------------------------------------------------------
// Compressed subtensor representation & subset mining
// ---------------------------------------------------------------------------

/// A compressed subset decomposition instance ready for SAT solving.
#[derive(Clone, Debug)]
pub struct SubsetInstance {
    pub seed_idx: usize,
    pub subset_mask: u64,
    pub subset_indices: Vec<usize>,
    pub m: usize,
    pub bu: Vec<u16>,
    pub pu: Vec<usize>,
    pub bv: Vec<u16>,
    pub pv: Vec<usize>,
    pub bw: Vec<u16>,
    pub pw: Vec<usize>,
    /// Optional external term index used when `augment_ext > 0`.
    pub aug_term_idx: Option<usize>,
    /// Projected tensor `T_sub[i * (dv * dw) + j * dw + l]`.
    pub t_sub: Vec<bool>,
    /// Original subset projected into `(bu, bv, bw)` coordinates and sorted lex.
    pub orig_coords: Vec<(u16, u16, u16)>,
}

impl SubsetInstance {
    #[inline]
    pub fn du(&self) -> usize { self.bu.len() }
    #[inline]
    pub fn dv(&self) -> usize { self.bv.len() }
    #[inline]
    pub fn dw(&self) -> usize { self.bw.len() }
    #[inline]
    pub fn dim_sum(&self) -> usize { self.du() + self.dv() + self.dw() }
    #[inline]
    pub fn volume(&self) -> usize { self.du() * self.dv() * self.dw() }
    #[inline]
    pub fn kruskal_slack(&self) -> isize { self.dim_sum() as isize - (2 * self.m) as isize }
}

/// Build a compressed [`SubsetInstance`] for term indices `subset` in `scheme`.
pub fn build_subset_instance(
    scheme: &F2Scheme4x4,
    seed_idx: usize,
    subset: &[usize],
    augment_ext: bool,
    rng: &mut Rng,
) -> Result<SubsetInstance> {
    let m = subset.len();
    let mut u_vecs: Vec<u16> = subset.iter().map(|&r| scheme.terms[r].0).collect();
    let mut v_vecs: Vec<u16> = subset.iter().map(|&r| scheme.terms[r].1).collect();
    let mut w_vecs: Vec<u16> = subset.iter().map(|&r| scheme.terms[r].2).collect();
    let mut mask = 0u64;
    for &r in subset {
        mask |= 1u64 << r;
    }

    let mut aug_term_idx = None;
    if augment_ext {
        let du0 = f2_rank_u16(&u_vecs);
        let dv0 = f2_rank_u16(&v_vecs);
        let dw0 = f2_rank_u16(&w_vecs);
        let leg = if du0 <= dv0 && du0 <= dw0 {
            0
        } else if dv0 <= dw0 {
            1
        } else {
            2
        };
        let (base_b, base_p) = match leg {
            0 => f2_rref_basis(&u_vecs),
            1 => f2_rref_basis(&v_vecs),
            _ => f2_rref_basis(&w_vecs),
        };
        let ext_cands: Vec<usize> = (0..scheme.terms.len())
            .filter(|&r| (mask >> r) & 1 == 0)
            .filter(|&r| {
                let x = match leg {
                    0 => scheme.terms[r].0,
                    1 => scheme.terms[r].1,
                    _ => scheme.terms[r].2,
                };
                f2_project(x, &base_b, &base_p).is_none()
            })
            .collect();
        if !ext_cands.is_empty() {
            let pick = ext_cands[(rng.next_u64() as usize) % ext_cands.len()];
            aug_term_idx = Some(pick);
            match leg {
                0 => u_vecs.push(scheme.terms[pick].0),
                1 => v_vecs.push(scheme.terms[pick].1),
                _ => w_vecs.push(scheme.terms[pick].2),
            }
        }
    }

    let (bu, pu) = f2_rref_basis(&u_vecs);
    let (bv, pv) = f2_rref_basis(&v_vecs);
    let (bw, pw) = f2_rref_basis(&w_vecs);
    let (du, dv, dw) = (bu.len(), bv.len(), bw.len());

    let mut t_sub = vec![false; du * dv * dw];
    let mut orig_coords = Vec::with_capacity(m);
    for &r in subset {
        let (u, v, w) = scheme.terms[r];
        let cu = f2_project(u, &bu, &pu).context("u projection failed")?;
        let cv = f2_project(v, &bv, &pv).context("v projection failed")?;
        let cw = f2_project(w, &bw, &pw).context("w projection failed")?;
        orig_coords.push((cu, cv, cw));
        for i in 0..du {
            if (cu >> i) & 1 == 0 { continue; }
            for j in 0..dv {
                if (cv >> j) & 1 == 0 { continue; }
                for l in 0..dw {
                    if (cw >> l) & 1 != 0 {
                        t_sub[i * (dv * dw) + j * dw + l] ^= true;
                    }
                }
            }
        }
    }
    orig_coords.sort_unstable();

    Ok(SubsetInstance {
        seed_idx,
        subset_mask: mask,
        subset_indices: subset.to_vec(),
        m,
        bu,
        pu,
        bv,
        pv,
        bw,
        pw,
        aug_term_idx,
        t_sub,
        orig_coords,
    })
}

/// Mine Kruskal-violation low-span subsets (`d_U + d_V + d_W <= 2m + 1`, `vol <= max_vol`).
pub fn mine_kruskal_subsets(
    scheme: &F2Scheme4x4,
    seed_idx: usize,
    min_m: usize,
    max_m: usize,
    max_subsets: usize,
    max_vol: usize,
    augment_ext: bool,
    seed: u64,
) -> Vec<SubsetInstance> {
    let n = scheme.terms.len();
    let mut rng = Rng::from_seed(seed);
    let mut seen: HashSet<u64> = HashSet::new();
    let mut out: Vec<SubsetInstance> = Vec::new();

    let mut try_grow = |start: &[usize], rng: &mut Rng| {
        let mut chosen: Vec<usize> = start.to_vec();
        let mut mask = 0u64;
        for &r in &chosen {
            mask |= 1u64 << r;
        }
        let mut u_vecs: Vec<u16> = chosen.iter().map(|&r| scheme.terms[r].0).collect();
        let mut v_vecs: Vec<u16> = chosen.iter().map(|&r| scheme.terms[r].1).collect();
        let mut w_vecs: Vec<u16> = chosen.iter().map(|&r| scheme.terms[r].2).collect();

        while chosen.len() < max_m {
            let cur_du = f2_rank_u16(&u_vecs);
            let cur_dv = f2_rank_u16(&v_vecs);
            let cur_dw = f2_rank_u16(&w_vecs);
            let cur_sum = cur_du + cur_dv + cur_dw;

            // Find term minimizing Δ(d_U + d_V + d_W) with randomized tie-breaking.
            let mut best_d = usize::MAX;
            let mut best_cands: Vec<usize> = Vec::new();
            for r in 0..n {
                if (mask >> r) & 1 != 0 {
                    continue;
                }
                u_vecs.push(scheme.terms[r].0);
                v_vecs.push(scheme.terms[r].1);
                w_vecs.push(scheme.terms[r].2);
                let nd = f2_rank_u16(&u_vecs) + f2_rank_u16(&v_vecs) + f2_rank_u16(&w_vecs);
                u_vecs.pop();
                v_vecs.pop();
                w_vecs.pop();
                let delta = nd - cur_sum;
                if delta < best_d {
                    best_d = delta;
                    best_cands.clear();
                    best_cands.push(r);
                } else if delta == best_d {
                    best_cands.push(r);
                }
            }
            if best_cands.is_empty() {
                break;
            }
            let next_r = best_cands[(rng.next_u64() as usize) % best_cands.len()];
            chosen.push(next_r);
            mask |= 1u64 << next_r;
            u_vecs.push(scheme.terms[next_r].0);
            v_vecs.push(scheme.terms[next_r].1);
            w_vecs.push(scheme.terms[next_r].2);

            let m = chosen.len();
            if m >= min_m && m <= max_m {
                let du = f2_rank_u16(&u_vecs);
                let dv = f2_rank_u16(&v_vecs);
                let dw = f2_rank_u16(&w_vecs);
                let max_allow_sum = 2 * m + 1;
                if du + dv + dw <= max_allow_sum && du * dv * dw <= max_vol && seen.insert(mask) {
                    if let Ok(inst) = build_subset_instance(scheme, seed_idx, &chosen, augment_ext, rng)
                        && inst.volume() <= max_vol
                    {
                        out.push(inst);
                    }
                }
            }
        }
    };

    // 1. Seed from every 3-term linear dependency (x_a ^ x_b ^ x_c == 0) on any leg.
    for leg in 0..3 {
        let vecs: Vec<u16> = scheme
            .terms
            .iter()
            .map(|t| match leg { 0 => t.0, 1 => t.1, _ => t.2 })
            .collect();
        for a in 0..n {
            for b in (a + 1)..n {
                let need = vecs[a] ^ vecs[b];
                if need == 0 {
                    continue;
                }
                for (c, &vc) in vecs.iter().enumerate().skip(b + 1) {
                    if vc == need {
                        try_grow(&[a, b, c], &mut rng);
                    }
                }
            }
        }
    }

    // 2. Seed from every single term (multiple randomized greedy trials each).
    for r in 0..n {
        for _ in 0..6 {
            try_grow(&[r], &mut rng);
        }
    }

    // Sort tightest Kruskal slack first, then smallest volume, then m.
    out.sort_by_key(|inst| (inst.kruskal_slack(), inst.volume(), inst.m, inst.subset_mask));
    if max_subsets > 0 && out.len() > max_subsets {
        out.truncate(max_subsets);
    }
    out
}

/// Spectrum summary bucket `(m, du, dv, dw) -> count` for diagnostic printing.
pub fn subset_spectrum(insts: &[SubsetInstance]) -> BTreeMap<(usize, usize, usize, usize), usize> {
    let mut map = BTreeMap::new();
    for inst in insts {
        let mut dims = [inst.du(), inst.dv(), inst.dw()];
        dims.sort_unstable();
        *map.entry((inst.m, dims[0], dims[1], dims[2])).or_insert(0) += 1;
    }
    map
}

// ---------------------------------------------------------------------------
// Subspace-compressed F_2 rank-m SAT encoder over in-process nodus
// ---------------------------------------------------------------------------

struct SubsetSatEncoder {
    solver: nodus::Solver,
    n_vars: u32,
    enable_xor: bool,
    a: Vec<Vec<nodus::Lit>>,
    b: Vec<Vec<nodus::Lit>>,
    c: Vec<Vec<nodus::Lit>>,
}

impl SubsetSatEncoder {
    fn new(seed: u64, enable_xor: bool) -> Self {
        let cfg = nodus::SolverConfig {
            seed,
            enable_xor,
            ..nodus::SolverConfig::default()
        };
        Self {
            solver: nodus::Solver::new(0, cfg),
            n_vars: 0,
            enable_xor,
            a: Vec::new(),
            b: Vec::new(),
            c: Vec::new(),
        }
    }

    #[inline]
    fn new_var(&mut self) -> nodus::Lit {
        let v = self.n_vars;
        self.n_vars += 1;
        nodus::Lit::pos(v)
    }

    #[inline]
    fn add_clause(&mut self, cl: &[nodus::Lit]) {
        self.solver.add_clause(cl);
    }

    #[inline]
    fn add_and(&mut self, x: nodus::Lit, y: nodus::Lit, out: nodus::Lit) {
        self.add_clause(&[!out, x]);
        self.add_clause(&[!out, y]);
        self.add_clause(&[!x, !y, out]);
    }

    #[inline]
    fn add_xor2(&mut self, x: nodus::Lit, y: nodus::Lit, out: nodus::Lit) {
        if self.enable_xor {
            let rhs = x.is_neg() ^ y.is_neg() ^ out.is_neg();
            self.solver
                .add_xor(&[x.var_idx() as u32, y.var_idx() as u32, out.var_idx() as u32], rhs);
        } else {
            self.add_clause(&[!x, !y, !out]);
            self.add_clause(&[x, y, !out]);
            self.add_clause(&[x, !y, out]);
            self.add_clause(&[!x, y, out]);
        }
    }

    fn encode_strict_lt(&mut self, x: &[nodus::Lit], y: &[nodus::Lit]) {
        let l = x.len();
        debug_assert_eq!(l, y.len());
        if l == 0 {
            self.add_clause(&[]);
            return;
        }
        if l == 1 {
            self.add_clause(&[!x[0]]);
            self.add_clause(&[y[0]]);
            return;
        }
        // MSB-first ripple comparator enforcing x < y strictly.
        self.add_clause(&[!x[0], y[0]]);
        let mut eq_prev = self.new_var();
        self.add_clause(&[!eq_prev, x[0], !y[0]]);
        self.add_clause(&[eq_prev, !x[0]]);
        self.add_clause(&[eq_prev, y[0]]);

        for t in 1..(l - 1) {
            self.add_clause(&[!eq_prev, !x[t], y[t]]);
            let eq_cur = self.new_var();
            self.add_clause(&[!eq_cur, eq_prev]);
            self.add_clause(&[!eq_cur, x[t], !y[t]]);
            self.add_clause(&[eq_cur, !eq_prev, !x[t]]);
            self.add_clause(&[eq_cur, !eq_prev, y[t]]);
            eq_prev = eq_cur;
        }
        self.add_clause(&[!eq_prev, !x[l - 1]]);
        self.add_clause(&[!eq_prev, y[l - 1]]);
    }

    fn build(&mut self, inst: &SubsetInstance, blocked: &[Vec<(u16, u16, u16)>]) {
        let m = inst.m;
        let (du, dv, dw) = (inst.du(), inst.dv(), inst.dw());

        self.a = (0..m).map(|_| (0..du).map(|_| self.new_var()).collect()).collect();
        self.b = (0..m).map(|_| (0..dv).map(|_| self.new_var()).collect()).collect();
        self.c = (0..m).map(|_| (0..dw).map(|_| self.new_var()).collect()).collect();

        // Non-zero guards on every factor vector.
        for k in 0..m {
            let ca = self.a[k].clone();
            let cb = self.b[k].clone();
            let cc = self.c[k].clone();
            self.add_clause(&ca);
            self.add_clause(&cb);
            self.add_clause(&cc);
        }

        // Strict lexicographic symmetry breaking matching `(cu, cv, cw)` tuple order (MSB-first per leg).
        for k in 0..m.saturating_sub(1) {
            let mut x = Vec::with_capacity(du + dv + dw);
            let mut y = Vec::with_capacity(du + dv + dw);
            for i in (0..du).rev() { x.push(self.a[k][i]); y.push(self.a[k + 1][i]); }
            for j in (0..dv).rev() { x.push(self.b[k][j]); y.push(self.b[k + 1][j]); }
            for l in (0..dw).rev() { x.push(self.c[k][l]); y.push(self.c[k + 1][l]); }
            self.encode_strict_lt(&x, &y);
        }

        // Products: p[k][i][j] = a[k][i] & b[k][j], q[k][i][j][l] = p[k][i][j] & c[k][l].
        let mut p_vars = vec![vec![vec![nodus::Lit::pos(0); dv]; du]; m];
        for k in 0..m {
            for i in 0..du {
                for j in 0..dv {
                    let pv = self.new_var();
                    let av = self.a[k][i];
                    let bv = self.b[k][j];
                    self.add_and(av, bv, pv);
                    p_vars[k][i][j] = pv;
                }
            }
        }
        let mut q_vars = vec![vec![vec![vec![nodus::Lit::pos(0); dw]; dv]; du]; m];
        for k in 0..m {
            for i in 0..du {
                for j in 0..dv {
                    let pv = p_vars[k][i][j];
                    for l in 0..dw {
                        let qv = self.new_var();
                        let cv = self.c[k][l];
                        self.add_and(pv, cv, qv);
                        q_vars[k][i][j][l] = qv;
                    }
                }
            }
        }

        // Tensor parity equations via balanced XOR tree.
        let mut cur_layer = Vec::with_capacity(m);
        let mut next_layer = Vec::with_capacity(m);
        for i in 0..du {
            for j in 0..dv {
                for l in 0..dw {
                    let target = inst.t_sub[i * (dv * dw) + j * dw + l];
                    cur_layer.clear();
                    for k in 0..m {
                        cur_layer.push(q_vars[k][i][j][l]);
                    }
                    while cur_layer.len() > 1 {
                        next_layer.clear();
                        let mut idx = 0;
                        while idx + 1 < cur_layer.len() {
                            let out = self.new_var();
                            self.add_xor2(cur_layer[idx], cur_layer[idx + 1], out);
                            next_layer.push(out);
                            idx += 2;
                        }
                        if idx < cur_layer.len() {
                            next_layer.push(cur_layer[idx]);
                        }
                        std::mem::swap(&mut cur_layer, &mut next_layer);
                    }
                    let final_lit = cur_layer[0];
                    self.add_clause(&[if target { final_lit } else { !final_lit }]);
                }
            }
        }

        // Exact blocking clauses for original solution I* and any already-harvested solutions.
        for sol in blocked {
            self.add_blocking_clause(sol, du, dv, dw);
        }
        self.solver.reserve_vars(self.n_vars as usize);
    }

    fn add_blocking_clause(&mut self, sol: &[(u16, u16, u16)], du: usize, dv: usize, dw: usize) {
        let mut cl = Vec::with_capacity(sol.len() * (du + dv + dw));
        for (k, &(cu, cv, cw)) in sol.iter().enumerate() {
            for i in 0..du {
                let lit = self.a[k][i];
                cl.push(if (cu >> i) & 1 != 0 { !lit } else { lit });
            }
            for j in 0..dv {
                let lit = self.b[k][j];
                cl.push(if (cv >> j) & 1 != 0 { !lit } else { lit });
            }
            for l in 0..dw {
                let lit = self.c[k][l];
                cl.push(if (cw >> l) & 1 != 0 { !lit } else { lit });
            }
        }
        self.add_clause(&cl);
    }

    fn decode(&self, m: usize, du: usize, dv: usize, dw: usize) -> Vec<(u16, u16, u16)> {
        let mut out = Vec::with_capacity(m);
        for k in 0..m {
            let mut cu = 0u16;
            for i in 0..du {
                if self.solver.value(self.a[k][i]).unwrap_or(false) {
                    cu |= 1u16 << i;
                }
            }
            let mut cv = 0u16;
            for j in 0..dv {
                if self.solver.value(self.b[k][j]).unwrap_or(false) {
                    cv |= 1u16 << j;
                }
            }
            let mut cw = 0u16;
            for l in 0..dw {
                if self.solver.value(self.c[k][l]).unwrap_or(false) {
                    cw |= 1u16 << l;
                }
            }
            out.push((cu, cv, cw));
        }
        out
    }
}

/// Outcome of solving a single [`SubsetInstance`] for up to `max_alts` distinct replacements.
#[derive(Clone, Debug)]
pub enum SubsetSolveOutcome {
    Sat(Vec<Vec<(u16, u16, u16)>>),
    Unsat,
    Timeout,
}

/// Solve a [`SubsetInstance`] for alternative rank-`m` decompositions distinct from `orig_coords`.
pub fn solve_subset_alternatives(
    inst: &SubsetInstance,
    max_alts: usize,
    timeout_ms: u64,
    enable_xor: bool,
    seed: u64,
) -> SubsetSolveOutcome {
    let deadline = Instant::now() + Duration::from_millis(timeout_ms.max(1));
    let mut blocked = vec![inst.orig_coords.clone()];
    let mut hits: Vec<Vec<(u16, u16, u16)>> = Vec::new();
    let mut saw_timeout = false;

    for alt in 0..max_alts.max(1) {
        let rem_ms = deadline.saturating_duration_since(Instant::now()).as_millis() as u64;
        if rem_ms == 0 {
            saw_timeout = true;
            break;
        }
        let mut enc = SubsetSatEncoder::new(seed.wrapping_add((alt as u64) * 0x9E37_79B9), enable_xor);
        enc.build(inst, &blocked);
        let budget = nodus::SolveBudget {
            timeout_ms: Some(rem_ms.max(1)),
            ..Default::default()
        };
        match enc.solver.solve(budget) {
            nodus::SolveStatus::Sat => {
                let mut sol = enc.decode(inst.m, inst.du(), inst.dv(), inst.dw());
                sol.sort_unstable();
                if !blocked.contains(&sol) {
                    blocked.push(sol.clone());
                    hits.push(sol);
                } else {
                    break;
                }
            }
            nodus::SolveStatus::Unsat => break,
            nodus::SolveStatus::Interrupted => {
                saw_timeout = true;
                break;
            }
        }
    }

    if !hits.is_empty() {
        SubsetSolveOutcome::Sat(hits)
    } else if saw_timeout {
        SubsetSolveOutcome::Timeout
    } else {
        SubsetSolveOutcome::Unsat
    }
}

/// Apply a projected replacement `sol` to `base`, returning the new full `4x4x4` `F_2` scheme.
pub fn apply_subset_replacement(
    base: &F2Scheme4x4,
    inst: &SubsetInstance,
    sol: &[(u16, u16, u16)],
) -> F2Scheme4x4 {
    let mut terms: Vec<(u16, u16, u16)> = Vec::with_capacity(base.terms.len());
    for (r, &t) in base.terms.iter().enumerate() {
        if (inst.subset_mask >> r) & 1 == 0 {
            terms.push(t);
        }
    }
    for &(cu, cv, cw) in sol {
        let u = f2_reconstruct(cu, &inst.bu);
        let v = f2_reconstruct(cv, &inst.bv);
        let w = f2_reconstruct(cw, &inst.bw);
        terms.push((u, v, w));
    }
    reduce_terms_pub(&mut terms);
    F2Scheme4x4 { terms }
}

/// Fast local flip burst (`n_flips`) triggered when a replacement unlocks `pairs(S') > 0`.
fn local_flip_burst(base: &F2Scheme4x4, n_flips: usize, rng: &mut Rng) -> F2Scheme4x4 {
    let mut terms = base.terms.clone();
    let mut best = base.terms.clone();
    let mut partner_buf = Vec::with_capacity(64);
    for _ in 0..n_flips {
        let r = terms.len();
        if r < 2 {
            break;
        }
        let x = (rng.next_u64() as usize) % r;
        let d = (rng.next_u64() as usize) % 3;
        let key = match d { 0 => terms[x].0, 1 => terms[x].1, _ => terms[x].2 };
        partner_buf.clear();
        for (y, &(uy, vy, wy)) in terms.iter().enumerate() {
            if y == x { continue; }
            let yk = match d { 0 => uy, 1 => vy, _ => wy };
            if yk == key { partner_buf.push(y); }
        }
        if partner_buf.is_empty() {
            continue;
        }
        let y = partner_buf[(rng.next_u64() as usize) % partner_buf.len()];
        apply_flip_pub(&mut terms, x, y, d, (rng.next_u64() & 1) != 0);
        reduce_terms_pub(&mut terms);
        if terms.len() < best.len() {
            best = terms.clone();
        } else if terms.len() == best.len() {
            let un = unique_nonunit_sum(&terms);
            let ub = unique_nonunit_sum(&best);
            if un < ub {
                best = terms.clone();
            }
        }
    }
    F2Scheme4x4 { terms: best }
}

#[inline]
fn unique_nonunit_sum(terms: &[(u16, u16, u16)]) -> usize {
    let mut su = [0u64; 1024];
    let mut sv = [0u64; 1024];
    let mut sw = [0u64; 1024];
    let (mut cu, mut cv, mut cw) = (0usize, 0usize, 0usize);
    for &(u, v, w) in terms {
        if u.count_ones() > 1 && (su[(u >> 6) as usize] & (1u64 << (u & 63))) == 0 {
            su[(u >> 6) as usize] |= 1u64 << (u & 63);
            cu += 1;
        }
        if v.count_ones() > 1 && (sv[(v >> 6) as usize] & (1u64 << (v & 63))) == 0 {
            sv[(v >> 6) as usize] |= 1u64 << (v & 63);
            cv += 1;
        }
        if w.count_ones() > 1 && (sw[(w >> 6) as usize] & (1u64 << (w & 63))) == 0 {
            sw[(w >> 6) as usize] |= 1u64 << (w & 63);
            cw += 1;
        }
    }
    cu + cv + cw
}

fn eval_bp_3leg(terms: &[(u16, u16, u16)], runs: usize, rng: &mut Rng, sc: &mut BpScratch) -> ([usize; 3], usize) {
    let cfg = BpConfig {
        runs: 1,
        slack: 1,
        prob: 0.4,
        seed: 0,
        threads: 1,
        pin: crate::topology::PinMode::Off,
    };
    let mut tbuf = Vec::with_capacity(terms.len());
    let mut split = [0usize; 3];
    for leg in 0..3 {
        tbuf.clear();
        for &t in terms {
            let x = match leg { 0 => t.0, 1 => t.1, _ => t.2 } as u64;
            if x.count_ones() > 1 { tbuf.push(x); }
        }
        let mut best_g = usize::MAX;
        for _ in 0..runs.max(1) {
            let c = bp_once_f2_with_scratch(16, &tbuf, &cfg, rng, sc);
            best_g = best_g.min(c.gate_count());
        }
        split[leg] = best_g;
    }
    (split, split[0] + split[1] + split[2] + 31)
}

#[inline]
fn scheme_gl_sig(terms: &[(u16, u16, u16)]) -> ([usize; 3], usize, u64) {
    let mut u = [0usize; 3];
    let mut hs = [0u64; 3];
    for leg in 0..3 {
        let mut seen = [0u64; 1024];
        let mut sum = 0u64;
        let mut xor = 0u64;
        for &t in terms {
            let x = match leg { 0 => t.0, 1 => t.1, _ => t.2 };
            if x.count_ones() > 1 && (seen[(x >> 6) as usize] & (1u64 << (x & 63))) == 0 {
                seen[(x >> 6) as usize] |= 1u64 << (x & 63);
                u[leg] += 1;
            }
            let h = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17);
            sum = sum.wrapping_add(h);
            xor ^= h;
        }
        hs[leg] = sum ^ xor.rotate_left(31);
    }
    u.sort_unstable();
    hs.sort_unstable();
    let nnz: usize = terms.iter().map(|&(a, b, c)| (a.count_ones() + b.count_ones() + c.count_ones()) as usize).sum();
    let h = hs[0]
        ^ hs[1].wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ hs[2].wrapping_mul(0x94D0_49BB_1331_11EB);
    (u, nnz, h)
}

// ---------------------------------------------------------------------------
// High-level multi-threaded Rank-LNS runner & progress reporting
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct RankLnsConfig {
    pub seeds: Vec<(String, F2Scheme4x4)>,
    pub min_m: usize,
    pub max_m: usize,
    pub max_subsets: usize,
    pub max_vol: usize,
    pub augment_ext: bool,
    pub max_alts_per_subset: usize,
    pub timeout_ms: u64,
    pub threads: usize,
    pub enable_xor: bool,
    pub bp_runs: usize,
    pub seed: u64,
    pub out_dir: Option<PathBuf>,
    pub telemetry_interval_s: f64,
}

#[derive(Clone, Debug)]
pub struct RankLnsCandidate {
    pub label: String,
    pub scheme: F2Scheme4x4,
    pub rank: usize,
    pub est_core: usize,
    pub bp_split: [usize; 3],
    pub unique_counts: [usize; 3],
    pub uniq_sum: usize,
    pub nnz: usize,
    pub pairs: usize,
    pub from_m: usize,
    pub sig: ([usize; 3], usize, u64),
}

#[derive(Clone, Debug)]
pub struct RankLnsProgress {
    pub status: &'static str,
    pub elapsed_s: f64,
    pub subsets_tried: usize,
    pub subsets_total: usize,
    pub sat_hits: usize,
    pub unsat: usize,
    pub timeouts: usize,
    pub unique_r47: usize,
    pub pairs_unlocked: usize,
    pub best_est_core: usize,
    pub top: Vec<RankLnsCandidate>,
}

#[derive(Clone, Debug)]
pub struct RankLnsSummary {
    pub subsets_total: usize,
    pub subsets_tried: usize,
    pub sat_hits: usize,
    pub unsat: usize,
    pub timeouts: usize,
    pub unique_new_r47: usize,
    pub pairs_unlocked: usize,
    pub min_rank_seen: usize,
    pub candidates: Vec<RankLnsCandidate>,
    pub spectrum: BTreeMap<(usize, usize, usize, usize), usize>,
    pub elapsed_s: f64,
}

/// Run multi-threaded subspace-compressed `F_2` Subset-SAT (`Rank-LNS`).
pub fn run_rank_lns_f2<P: FnMut(&RankLnsProgress) + Send>(
    cfg: &RankLnsConfig,
    stop: &AtomicBool,
    mut on_progress: P,
) -> Result<RankLnsSummary> {
    if cfg.seeds.is_empty() {
        bail!("rank-lns requires at least one seed scheme");
    }
    let t0 = Instant::now();

    let mut all_insts: Vec<SubsetInstance> = Vec::new();
    let mut seed_sigs: HashSet<([usize; 3], usize, u64)> = HashSet::new();
    let mut min_rank_seen = usize::MAX;
    for (si, (_name, sch)) in cfg.seeds.iter().enumerate() {
        sch.verify_brent()?;
        min_rank_seen = min_rank_seen.min(sch.rank());
        seed_sigs.insert(scheme_gl_sig(&sch.terms));
        let mined = mine_kruskal_subsets(
            sch,
            si,
            cfg.min_m,
            cfg.max_m,
            cfg.max_subsets,
            cfg.max_vol,
            cfg.augment_ext,
            cfg.seed ^ ((si as u64 + 1) * 0xBF58_476D_1CE4_E5B9),
        );
        all_insts.extend(mined);
    }
    // Global sort across all seeds: tightest Kruskal slack & smallest volume first.
    all_insts.sort_by_key(|i| (i.kruskal_slack(), i.volume(), i.m, i.seed_idx, i.subset_mask));
    if cfg.max_subsets > 0 && all_insts.len() > cfg.max_subsets {
        all_insts.truncate(cfg.max_subsets);
    }
    let spectrum = subset_spectrum(&all_insts);
    let total = all_insts.len();

    let next_idx = AtomicUsize::new(0);
    let tried_cnt = AtomicUsize::new(0);
    let sat_cnt = AtomicUsize::new(0);
    let unsat_cnt = AtomicUsize::new(0);
    let to_cnt = AtomicUsize::new(0);
    let pairs_cnt = AtomicUsize::new(0);
    let min_rank_atom = AtomicUsize::new(min_rank_seen);
    let found_sigs: Mutex<HashSet<([usize; 3], usize, u64)>> = Mutex::new(seed_sigs);
    let found_cands: Mutex<Vec<RankLnsCandidate>> = Mutex::new(Vec::new());
    let done_flag = AtomicBool::new(false);
    let on_prog_m: Mutex<&mut P> = Mutex::new(&mut on_progress);
    let interval = Duration::from_secs_f64(cfg.telemetry_interval_s.max(0.25));
    let n_threads = cfg.threads.max(1);

    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads + 1);
        let ticker = (total > 0).then(|| {
            let tr = &tried_cnt;
            let sa = &sat_cnt;
            let un = &unsat_cnt;
            let to = &to_cnt;
            let pa = &pairs_cnt;
            let fc = &found_cands;
            let df = &done_flag;
            let op = &on_prog_m;
            scope.spawn(move || {
                while !df.load(Ordering::Relaxed) {
                    thread::sleep(interval.min(Duration::from_millis(250)));
                    if df.load(Ordering::Relaxed) {
                        break;
                    }
                    let mut top = fc.lock().unwrap().clone();
                    let uniq_n = top.len();
                    top.sort_by_key(|c| (c.rank, c.est_core, c.uniq_sum, c.nnz));
                    let best_core = top.first().map(|c| c.est_core).unwrap_or(0);
                    (op.lock().unwrap())(&RankLnsProgress {
                        status: "running",
                        elapsed_s: t0.elapsed().as_secs_f64(),
                        subsets_tried: tr.load(Ordering::Relaxed),
                        subsets_total: total,
                        sat_hits: sa.load(Ordering::Relaxed),
                        unsat: un.load(Ordering::Relaxed),
                        timeouts: to.load(Ordering::Relaxed),
                        unique_r47: uniq_n,
                        pairs_unlocked: pa.load(Ordering::Relaxed),
                        best_est_core: best_core,
                        top: top.into_iter().take(12).collect(),
                    });
                }
            })
        });

        let insts_ref = &all_insts;
        let seeds_ref = &cfg.seeds;
        for tid in 0..n_threads {
            let ni = &next_idx;
            let tr = &tried_cnt;
            let sa = &sat_cnt;
            let un = &unsat_cnt;
            let to = &to_cnt;
            let pa = &pairs_cnt;
            let mr = &min_rank_atom;
            let fs_m = &found_sigs;
            let fc_m = &found_cands;
            handles.push(scope.spawn(move || {
                let mut sc = BpScratch::new(16);
                let mut rng = Rng::from_seed(cfg.seed ^ ((tid as u64 + 1) * 0x94D0_49BB_1331_11EB));
                loop {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let idx = ni.fetch_add(1, Ordering::Relaxed);
                    if idx >= insts_ref.len() {
                        break;
                    }
                    let inst = &insts_ref[idx];
                    let res = solve_subset_alternatives(
                        inst,
                        cfg.max_alts_per_subset,
                        cfg.timeout_ms,
                        cfg.enable_xor,
                        cfg.seed ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                    );
                    tr.fetch_add(1, Ordering::Relaxed);
                    match res {
                        SubsetSolveOutcome::Unsat => {
                            un.fetch_add(1, Ordering::Relaxed);
                        }
                        SubsetSolveOutcome::Timeout => {
                            to.fetch_add(1, Ordering::Relaxed);
                        }
                        SubsetSolveOutcome::Sat(alts) => {
                            sa.fetch_add(alts.len(), Ordering::Relaxed);
                            let (sname, base_sch) = &seeds_ref[inst.seed_idx];
                            for sol in alts {
                                let mut cand = apply_subset_replacement(base_sch, inst, &sol);
                                if cand.verify_brent().is_err() {
                                    continue;
                                }
                                let pcnt = count_flip_pairs(&cand.terms);
                                if pcnt > 0 {
                                    pa.fetch_add(1, Ordering::Relaxed);
                                    let burst = local_flip_burst(&cand, 2000, &mut rng);
                                    if burst.verify_brent().is_ok()
                                        && (burst.rank() < cand.rank()
                                            || unique_nonunit_sum(&burst.terms) < unique_nonunit_sum(&cand.terms))
                                    {
                                        cand = burst;
                                    }
                                }
                                let sig = scheme_gl_sig(&cand.terms);
                                {
                                    let mut sg = fs_m.lock().unwrap();
                                    if !sg.insert(sig) {
                                        continue;
                                    }
                                }
                                mr.fetch_min(cand.rank(), Ordering::Relaxed);
                                let (bp_split, est_core) = eval_bp_3leg(&cand.terms, cfg.bp_runs, &mut rng, &mut sc);
                                let uniq = cand.unique_counts();
                                let usum = uniq[0] + uniq[1] + uniq[2];
                                let nnz = cand.nnz();
                                let lbl = format!("{sname}_m{}_s{idx}", inst.m);
                                let mut fg = fc_m.lock().unwrap();
                                fg.push(RankLnsCandidate {
                                    label: lbl,
                                    scheme: cand,
                                    rank: base_sch.rank().min(mr.load(Ordering::Relaxed)),
                                    est_core,
                                    bp_split,
                                    unique_counts: uniq,
                                    uniq_sum: usum,
                                    nnz,
                                    pairs: pcnt,
                                    from_m: inst.m,
                                    sig,
                                });
                            }
                        }
                    }
                }
            }));
        }
        for h in handles {
            let _ = h.join();
        }
        done_flag.store(true, Ordering::Relaxed);
        if let Some(th) = ticker {
            let _ = th.join();
        }
    });

    let mut cands = found_cands.into_inner().unwrap();
    // Fix exact rank field per candidate (not global min).
    for c in &mut cands {
        c.rank = c.scheme.rank();
    }
    cands.sort_by_key(|c| (c.rank, c.est_core, c.uniq_sum, c.nnz));

    if let Some(ref od) = cfg.out_dir {
        fs::create_dir_all(od)?;
        let mut manifest = String::new();
        for (i, c) in cands.iter().enumerate() {
            let pfx = od.join(format!("new{i:03}"));
            c.scheme.write_sms_prefix(&pfx)?;
            let txt = c.scheme.to_scheme_txt(&format!("ranklns_new{i:03}_{}", c.label));
            write_atomic_text(&od.join(format!("new{i:03}.scheme.txt")), &txt)?;
            let _ = writeln!(
                manifest,
                "new{i:03} rank={} est_core={} bp={:?} uniq={:?} (sum={}) nnz={} pairs={} from_m={} src={}",
                c.rank, c.est_core, c.bp_split, c.unique_counts, c.uniq_sum, c.nnz, c.pairs, c.from_m, c.label
            );
        }
        write_atomic_text(&od.join("manifest.txt"), &manifest)?;
    }

    let elapsed_s = t0.elapsed().as_secs_f64();
    let best_core = cands.first().map(|c| c.est_core).unwrap_or(0);
    let final_snap = RankLnsProgress {
        status: if stop.load(Ordering::Relaxed) { "interrupted" } else { "completed" },
        elapsed_s,
        subsets_tried: tried_cnt.load(Ordering::Relaxed),
        subsets_total: total,
        sat_hits: sat_cnt.load(Ordering::Relaxed),
        unsat: unsat_cnt.load(Ordering::Relaxed),
        timeouts: to_cnt.load(Ordering::Relaxed),
        unique_r47: cands.len(),
        pairs_unlocked: pairs_cnt.load(Ordering::Relaxed),
        best_est_core: best_core,
        top: cands.iter().take(12).cloned().collect(),
    };
    on_progress(&final_snap);

    Ok(RankLnsSummary {
        subsets_total: total,
        subsets_tried: final_snap.subsets_tried,
        sat_hits: final_snap.sat_hits,
        unsat: final_snap.unsat,
        timeouts: final_snap.timeouts,
        unique_new_r47: cands.len(),
        pairs_unlocked: final_snap.pairs_unlocked,
        min_rank_seen: min_rank_atom.load(Ordering::Relaxed),
        candidates: cands,
        spectrum,
        elapsed_s,
    })
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_synthetic_nonunique_scheme() -> (F2Scheme4x4, Vec<usize>) {
        // Embed a known non-unique rank-4 subtensor in d=(2,2,2):
        // Over F_2, the 2x2x2 tensor e000+e111+... wait: in d=(2,2,2), rank 4 = e0⊗e0⊗e0 + e0⊗e1⊗e0 ...
        // Simplest: 4 terms forming 2 pairs with equal u-vectors so flip gives an alternative rank-4 decomposition!
        // u0=u1=0b01, u2=u3=0b10:
        // (0b01, 0b01, 0b01) + (0b01, 0b10, 0b10) has an exact flip alternative!
        // (0b01, 0b01^0b10, 0b01) + (0b01, 0b10, 0b10^0b01)!
        let terms = vec![
            (0b0001u16, 0b0001u16, 0b0001u16),
            (0b0001u16, 0b0010u16, 0b0010u16),
            (0b0010u16, 0b0001u16, 0b0010u16),
            (0b0010u16, 0b0010u16, 0b0100u16),
        ];
        (F2Scheme4x4 { terms }, vec![0, 1, 2, 3])
    }

    #[test]
    fn nonunique_subtensor_finds_distinct_exact_replacement() {
        let (sch, subset) = mk_synthetic_nonunique_scheme();
        let mut rng = Rng::from_seed(42);
        let inst = build_subset_instance(&sch, 0, &subset, false, &mut rng).unwrap();
        assert_eq!((inst.du(), inst.dv(), inst.dw()), (2, 2, 3));
        assert!(inst.kruskal_slack() <= 1);
        let res = solve_subset_alternatives(&inst, 4, 2000, false, 99);
        let alts = match res {
            SubsetSolveOutcome::Sat(v) => v,
            other => panic!("expected SAT alternative decomposition, got {other:?}"),
        };
        assert!(!alts.is_empty());
        // Check exact subtensor tensor equivalence in u16 coordinates for every alternative.
        let eval_4x4 = |ts: &[(u16, u16, u16)]| -> Vec<u16> {
            let mut out = vec![0u16; 256];
            for a in 0..16 {
                for b in 0..16 {
                    let mut wsum = 0u16;
                    for &(u, v, w) in ts {
                        if ((u >> a) & 1) != 0 && ((v >> b) & 1) != 0 {
                            wsum ^= w;
                        }
                    }
                    out[a * 16 + b] = wsum;
                }
            }
            out
        };
        let want = eval_4x4(&sch.terms);
        for alt in &alts {
            assert_ne!(alt, &inst.orig_coords);
            let repl = apply_subset_replacement(&sch, &inst, alt);
            assert_eq!(eval_4x4(&repl.terms), want);
        }
    }

    #[test]
    fn rigid_diagonal_subtensor_is_unsat() {
        let terms = vec![
            (0b0001u16, 0b0001u16, 0b0001u16),
            (0b0010u16, 0b0010u16, 0b0010u16),
            (0b0100u16, 0b0100u16, 0b0100u16),
            (0b1000u16, 0b1000u16, 0b1000u16),
        ];
        let sch = F2Scheme4x4 { terms };
        let mut rng = Rng::from_seed(7);
        let inst = build_subset_instance(&sch, 0, &[0, 1, 2, 3], false, &mut rng).unwrap();
        assert_eq!((inst.du(), inst.dv(), inst.dw()), (4, 4, 4));
        assert_eq!(inst.kruskal_slack(), 4);
        match solve_subset_alternatives(&inst, 2, 2000, false, 11) {
            SubsetSolveOutcome::Unsat => {}
            other => panic!("expected UNSAT on unique diagonal tensor, got {other:?}"),
        }
    }

    #[test]
    fn augment_ext_soundness_preserves_tensor() {
        let (mut sch, subset) = mk_synthetic_nonunique_scheme();
        // Add an external term outside the subset span on all legs.
        sch.terms.push((0b1000u16, 0b1000u16, 0b1000u16));
        let mut rng = Rng::from_seed(123);
        let inst = build_subset_instance(&sch, 0, &subset, true, &mut rng).unwrap();
        assert_eq!(inst.aug_term_idx, Some(4));
        assert_eq!(inst.du(), 3); // augmented from 2 to 3 with external zero-slice coordinate
        let alts = match solve_subset_alternatives(&inst, 2, 2000, false, 55) {
            SubsetSolveOutcome::Sat(v) => v,
            other => panic!("expected SAT under augment_ext=true, got {other:?}"),
        };
        let eval_4x4 = |ts: &[(u16, u16, u16)]| -> Vec<u16> {
            let mut out = vec![0u16; 256];
            for a in 0..16 {
                for b in 0..16 {
                    let mut wsum = 0u16;
                    for &(u, v, w) in ts {
                        if ((u >> a) & 1) != 0 && ((v >> b) & 1) != 0 {
                            wsum ^= w;
                        }
                    }
                    out[a * 16 + b] = wsum;
                }
            }
            out
        };
        let want = eval_4x4(&sch.terms);
        for alt in &alts {
            let repl = apply_subset_replacement(&sch, &inst, alt);
            assert_eq!(eval_4x4(&repl.terms), want);
        }
    }
}
