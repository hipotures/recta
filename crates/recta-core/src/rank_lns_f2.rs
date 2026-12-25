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

/// Which leg (if any) to pin with basis-aligned quadratic encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum PinLeg {
    #[default]
    None,
    U,
    V,
    W,
    All,
}

impl PinLeg {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "none" => Ok(Self::None),
            "u" | "l" => Ok(Self::U),
            "v" | "r" => Ok(Self::V),
            "w" | "p" => Ok(Self::W),
            "all" => Ok(Self::All),
            _ => bail!("invalid --pin-leg '{s}' (expected: none, u, v, w, all)"),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::U => "u",
            Self::V => "v",
            Self::W => "w",
            Self::All => "all",
        }
    }
}

#[inline]
fn get_leg(t: (u16, u16, u16), leg: usize) -> u16 {
    match leg {
        0 => t.0,
        1 => t.1,
        _ => t.2,
    }
}

#[inline]
fn unpinned_legs(pin_leg: usize) -> (usize, usize) {
    match pin_leg {
        0 => (1, 2), // pin U -> (V, W)
        1 => (0, 2), // pin V -> (U, W)
        _ => (0, 1), // pin W -> (U, V)
    }
}

#[inline]
fn leg_label(leg: usize) -> &'static str {
    match leg {
        0 => "u",
        1 => "v",
        _ => "w",
    }
}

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
// Basis-aligned quadratic pinned-leg instance & dependent-subset miner
// ---------------------------------------------------------------------------

/// A basis-aligned pinned-leg subset instance (purely quadratic SAT encoding).
#[derive(Clone, Debug)]
pub struct PinnedSubsetInstance {
    pub seed_idx: usize,
    /// Pinned leg index: `0 = U`, `1 = V`, `2 = W`.
    pub leg: usize,
    pub subset_mask: u64,
    /// Reordered term indices `[0..d_pin]` (basis) ++ `[d_pin..m]` (dependent).
    pub subset_indices: Vec<usize>,
    pub m: usize,
    /// Exact original vectors from the first `d_pin` linearly independent terms on `leg`.
    pub b_pin: Vec<u16>,
    /// Dependent expansion bitmasks `alpha[s]` over `0..d_pin` for `k = d_pin + s`.
    pub alpha: Vec<u16>,
    /// Pinned coordinate bitmask for every term `k in 0..m`:
    /// `1 << k` for `k < d_pin`, and `alpha[k - d_pin]` for `k >= d_pin`.
    pub coord_pin: Vec<u16>,
    /// Canonical RREF bases for the two unpinned legs `(leg1, leg2)`.
    pub b1: Vec<u16>,
    pub p1: Vec<usize>,
    pub b2: Vec<u16>,
    pub p2: Vec<usize>,
    /// Optional external term index used when `augment_ext` is enabled.
    pub aug_term_idx: Option<usize>,
    /// Target slices `t_slices[i][j * d2 + l]` for `i in 0..d_pin`.
    pub t_slices: Vec<Vec<bool>>,
    /// Original unpinned coordinates `(c1, c2)` ordered by `subset_indices`
    /// (sorted lex within any equal-`coord_pin` group).
    pub orig_coords: Vec<(u16, u16)>,
    /// Equal-`coord_pin` groups of term indices with length >= 2 (empty on rigid seeds).
    pub eq_groups: Vec<Vec<usize>>,
    /// True if the unpruned/pruned subset satisfies `d_pin + d1 + d2 <= 2m + 1`.
    pub is_kruskal: bool,
}

impl PinnedSubsetInstance {
    #[inline]
    pub fn d_pin(&self) -> usize { self.b_pin.len() }
    #[inline]
    pub fn d1(&self) -> usize { self.b1.len() }
    #[inline]
    pub fn d2(&self) -> usize { self.b2.len() }
    #[inline]
    pub fn r(&self) -> usize { self.m - self.d_pin() }
    #[inline]
    pub fn unpinned_prod(&self) -> usize { self.d1() * self.d2() }
    #[inline]
    pub fn kruskal_slack(&self) -> isize {
        (self.d_pin() + self.d1() + self.d2()) as isize - (2 * self.m) as isize
    }
}

/// Build an exact basis-aligned [`PinnedSubsetInstance`] for `subset` pinning `leg`.
///
/// Reorders `subset` so the first `d_pin` terms are linearly independent on `leg`,
/// expresses the remaining `r = m - d_pin` terms as `alpha[s]` over those exact vectors,
/// and prunes any basis term `i` with `alpha[*][i] == 0` (whose slice is uniquely forced).
/// Returns `Ok(None)` if no linear dependency exists on `leg` after pruning.
pub fn build_pinned_instance(
    scheme: &F2Scheme4x4,
    seed_idx: usize,
    leg: usize,
    subset: &[usize],
    augment_ext: bool,
    rng: &mut Rng,
) -> Result<Option<PinnedSubsetInstance>> {
    if subset.len() > 63 {
        bail!("pinned subset size {} exceeds u64 mask limit", subset.len());
    }
    // 1. Greedy Gaussian elimination tracking exact original-basis combinations.
    let mut indep_terms: Vec<usize> = Vec::new();
    let mut b_pin_raw: Vec<u16> = Vec::new();
    let mut elim_rows: Vec<u16> = Vec::new();
    let mut elim_pivots: Vec<usize> = Vec::new();
    let mut elim_comb: Vec<u16> = Vec::new();
    let mut dep_terms: Vec<(usize, u16)> = Vec::new();

    for &r in subset {
        let mut v = get_leg(scheme.terms[r], leg);
        let mut comb = 0u16;
        for idx in 0..elim_rows.len() {
            let p = elim_pivots[idx];
            if (v >> p) & 1 != 0 {
                v ^= elim_rows[idx];
                comb ^= elim_comb[idx];
            }
        }
        if v != 0 {
            let pos = b_pin_raw.len();
            if pos >= 16 {
                bail!("pinned basis rank exceeded 16 bits");
            }
            let p = v.trailing_zeros() as usize;
            indep_terms.push(r);
            b_pin_raw.push(get_leg(scheme.terms[r], leg));
            elim_rows.push(v);
            elim_pivots.push(p);
            elim_comb.push(comb ^ (1u16 << pos));
        } else {
            debug_assert_eq!(f2_reconstruct(comb, &b_pin_raw), get_leg(scheme.terms[r], leg));
            dep_terms.push((r, comb));
        }
    }

    if dep_terms.is_empty() {
        return Ok(None);
    }

    // 2. Prune any independent basis term `i` not referenced by any `alpha[s]`.
    let mut used_mask = 0u16;
    for &(_, a) in &dep_terms {
        used_mask |= a;
    }
    let mut old_to_new = [usize::MAX; 16];
    let mut b_pin: Vec<u16> = Vec::new();
    let mut subset_indices: Vec<usize> = Vec::new();
    for i in 0..b_pin_raw.len() {
        if (used_mask >> i) & 1 != 0 {
            old_to_new[i] = b_pin.len();
            b_pin.push(b_pin_raw[i]);
            subset_indices.push(indep_terms[i]);
        }
    }
    let d_pin = b_pin.len();
    if d_pin == 0 {
        return Ok(None);
    }
    let mut alpha: Vec<u16> = Vec::with_capacity(dep_terms.len());
    let mut coord_pin: Vec<u16> = Vec::with_capacity(d_pin + dep_terms.len());
    for i in 0..d_pin {
        coord_pin.push(1u16 << i);
    }
    for (r, a_old) in dep_terms {
        let mut a_new = 0u16;
        let mut bits = a_old;
        while bits != 0 {
            let i = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            debug_assert_ne!(old_to_new[i], usize::MAX);
            a_new |= 1u16 << old_to_new[i];
        }
        debug_assert_eq!(f2_reconstruct(a_new, &b_pin), get_leg(scheme.terms[r], leg));
        alpha.push(a_new);
        coord_pin.push(a_new);
        subset_indices.push(r);
    }

    let m = subset_indices.len();
    let mut mask = 0u64;
    for &r in &subset_indices {
        mask |= 1u64 << r;
    }

    // 3. Build RREF bases for the two unpinned legs (+ optional external augmentation).
    let (leg1, leg2) = unpinned_legs(leg);
    let mut v1_vecs: Vec<u16> = subset_indices.iter().map(|&r| get_leg(scheme.terms[r], leg1)).collect();
    let mut v2_vecs: Vec<u16> = subset_indices.iter().map(|&r| get_leg(scheme.terms[r], leg2)).collect();

    let mut aug_term_idx = None;
    if augment_ext {
        let d1_0 = f2_rank_u16(&v1_vecs);
        let d2_0 = f2_rank_u16(&v2_vecs);
        let target_is_1 = d1_0 <= d2_0;
        let target_leg = if target_is_1 { leg1 } else { leg2 };
        let (base_b, base_p) = if target_is_1 {
            f2_rref_basis(&v1_vecs)
        } else {
            f2_rref_basis(&v2_vecs)
        };
        let ext_cands: Vec<usize> = (0..scheme.terms.len())
            .filter(|&r| (mask >> r) & 1 == 0)
            .filter(|&r| f2_project(get_leg(scheme.terms[r], target_leg), &base_b, &base_p).is_none())
            .collect();
        if !ext_cands.is_empty() {
            let pick = ext_cands[(rng.next_u64() as usize) % ext_cands.len()];
            aug_term_idx = Some(pick);
            let x = get_leg(scheme.terms[pick], target_leg);
            if target_is_1 {
                v1_vecs.push(x);
            } else {
                v2_vecs.push(x);
            }
        }
    }

    let (b1, p1) = f2_rref_basis(&v1_vecs);
    let (b2, p2) = f2_rref_basis(&v2_vecs);
    let (d1, d2) = (b1.len(), b2.len());

    // 4. Compute exact target slices T_i[j, l] for i in 0..d_pin.
    let mut t_slices = vec![vec![false; d1 * d2]; d_pin];
    let mut orig_coords = Vec::with_capacity(m);
    for (k, &r) in subset_indices.iter().enumerate() {
        let t = scheme.terms[r];
        let c1 = f2_project(get_leg(t, leg1), &b1, &p1).context("unpinned leg1 projection failed")?;
        let c2 = f2_project(get_leg(t, leg2), &b2, &p2).context("unpinned leg2 projection failed")?;
        orig_coords.push((c1, c2));
        let cp = coord_pin[k];
        for i in 0..d_pin {
            if (cp >> i) & 1 == 0 { continue; }
            for j in 0..d1 {
                if (c1 >> j) & 1 == 0 { continue; }
                for l in 0..d2 {
                    if (c2 >> l) & 1 != 0 {
                        t_slices[i][j * d2 + l] ^= true;
                    }
                }
            }
        }
    }

    // 5. Identify equal-coord_pin groups and canonicalize orig_coords inside each group.
    let mut groups_map: BTreeMap<u16, Vec<usize>> = BTreeMap::new();
    for (k, &cp) in coord_pin.iter().enumerate() {
        groups_map.entry(cp).or_default().push(k);
    }
    let mut eq_groups = Vec::new();
    for (_cp, idxs) in groups_map {
        if idxs.len() >= 2 {
            let mut vals: Vec<(u16, u16)> = idxs.iter().map(|&k| orig_coords[k]).collect();
            vals.sort_unstable();
            for (&k, v) in idxs.iter().zip(vals.into_iter()) {
                orig_coords[k] = v;
            }
            eq_groups.push(idxs);
        }
    }

    let is_kruskal = d_pin + d1 + d2 <= 2 * m + 1;

    Ok(Some(PinnedSubsetInstance {
        seed_idx,
        leg,
        subset_mask: mask,
        subset_indices,
        m,
        b_pin,
        alpha,
        coord_pin,
        b1,
        p1,
        b2,
        p2,
        aug_term_idx,
        t_slices,
        orig_coords,
        eq_groups,
        is_kruskal,
    }))
}

/// Mine dependent subsets for basis-aligned quadratic `--pin-leg` solving.
///
/// Seeds from all 3-term linear dependencies `deps3`, unions of `deps3`, randomized
/// greedy growths minimizing `Δ d_pin`, and explicitly includes all `m = 8..=10`
/// Kruskal-violation subsets where `d_pin < m`.
#[allow(clippy::too_many_arguments)]
pub fn mine_pinned_subsets(
    scheme: &F2Scheme4x4,
    seed_idx: usize,
    pin_leg: PinLeg,
    min_m: usize,
    max_m: usize,
    max_subsets: usize,
    max_unpinned_prod: usize,
    augment_ext: bool,
    seed: u64,
) -> Vec<PinnedSubsetInstance> {
    let legs: &[usize] = match pin_leg {
        PinLeg::U => &[0],
        PinLeg::V => &[1],
        PinLeg::W => &[2],
        PinLeg::All => &[0, 1, 2],
        PinLeg::None => return Vec::new(),
    };
    let n = scheme.terms.len();
    let mut rng = Rng::from_seed(seed);
    let mut seen: HashSet<(usize, u64)> = HashSet::new();
    let mut out: Vec<PinnedSubsetInstance> = Vec::new();

    // Helper: attempt to build and record a pinned instance after pruning.
    let mut try_push = |leg: usize, sub: &[usize], force_kruskal: bool, rng: &mut Rng| {
        if sub.len() < 2 || sub.len() > 63 {
            return;
        }
        if let Ok(Some(mut inst)) = build_pinned_instance(scheme, seed_idx, leg, sub, augment_ext, rng) {
            if force_kruskal {
                inst.is_kruskal = true;
            }
            if inst.m >= min_m
                && inst.m <= max_m
                && inst.r() >= 1
                && inst.unpinned_prod() <= max_unpinned_prod
                && seen.insert((leg, inst.subset_mask))
            {
                out.push(inst);
            }
        }
    };

    // 1. Explicitly include all `m = 8..=10` Kruskal-violation subsets (vol <= 256)
    //    so none of the known 36 Kruskal violations across the 3 seeds can ever be missed.
    let k_lo = min_m.max(8);
    let k_hi = max_m.min(10);
    if k_lo <= k_hi {
        let krusk = mine_kruskal_subsets(
            scheme,
            seed_idx,
            k_lo,
            k_hi,
            0, // unlimited internal cap; we filter & sort globally below
            256,
            false, // build_pinned_instance applies augment_ext on the unpinned leg if requested
            seed ^ 0xA5A5_5A5A_1234_5678,
        );
        for ki in krusk {
            for &leg in legs {
                try_push(leg, &ki.subset_indices, true, &mut rng);
            }
        }
    }

    // 2. Per-leg mining from `deps3`, unions of `deps3`, and `Δ d_pin`-minimizing growths.
    for &leg in legs {
        let vecs: Vec<u16> = scheme.terms.iter().map(|&t| get_leg(t, leg)).collect();
        let (leg1, leg2) = unpinned_legs(leg);
        let mut deps3: Vec<[usize; 3]> = Vec::new();
        for a in 0..n {
            for b in (a + 1)..n {
                let need = vecs[a] ^ vecs[b];
                if need == 0 {
                    continue;
                }
                for (c, &vc) in vecs.iter().enumerate().skip(b + 1) {
                    if vc == need {
                        deps3.push([a, b, c]);
                    }
                }
            }
        }

        // 2a. Raw `deps3` (m = 3, r = 1).
        for d in &deps3 {
            try_push(leg, d, false, &mut rng);
        }

        // 2b. Overlapping and sampled disjoint pairs of `deps3` (m = 4..6, r >= 2).
        for i in 0..deps3.len() {
            let di = deps3[i];
            for j in (i + 1)..deps3.len() {
                let dj = deps3[j];
                let mut u = Vec::with_capacity(6);
                let mut msk = 0u64;
                for &x in di.iter().chain(dj.iter()) {
                    if (msk >> x) & 1 == 0 {
                        msk |= 1u64 << x;
                        u.push(x);
                    }
                }
                if u.len() < 6 || (rng.next_u64() & 3) == 0 {
                    try_push(leg, &u, false, &mut rng);
                }
            }
        }

        // 2c. Greedy unions of 3 `deps3` (higher r = 3..4 at m = 6..9).
        if !deps3.is_empty() {
            for i in 0..deps3.len() {
                for _trial in 0..4 {
                    let mut msk = 0u64;
                    let mut u: Vec<usize> = Vec::new();
                    for &x in &deps3[i] {
                        msk |= 1u64 << x;
                        u.push(x);
                    }
                    for _step in 0..3 {
                        let cur_r = u.len() - f2_rank_u16(&u.iter().map(|&x| vecs[x]).collect::<Vec<_>>());
                        let mut best_gain = 0isize;
                        let mut best_d: Option<usize> = None;
                        for (j, dj) in deps3.iter().enumerate() {
                            let mut cand = u.clone();
                            let mut cmsk = msk;
                            for &x in dj {
                                if (cmsk >> x) & 1 == 0 {
                                    cmsk |= 1u64 << x;
                                    cand.push(x);
                                }
                            }
                            if cand.len() == u.len() || cand.len() > max_m {
                                continue;
                            }
                            let nr = cand.len() - f2_rank_u16(&cand.iter().map(|&x| vecs[x]).collect::<Vec<_>>());
                            let gain = (nr as isize) - (cur_r as isize);
                            if gain > best_gain || (gain == best_gain && (rng.next_u64() & 7) == 0) {
                                best_gain = gain;
                                best_d = Some(j);
                            }
                        }
                        if let Some(j) = best_d {
                            for &x in &deps3[j] {
                                if (msk >> x) & 1 == 0 {
                                    msk |= 1u64 << x;
                                    u.push(x);
                                }
                            }
                            try_push(leg, &u, false, &mut rng);
                        } else {
                            break;
                        }
                    }
                }
            }
        }

        // 2d. Randomized greedy growths from each `dep` minimizing Δ d_pin (tie-break Δ(d1+d2)).
        let growth_trials = if deps3.len() <= 25 { 3 } else { 2 };
        for dep in &deps3 {
            for _ in 0..growth_trials {
                let mut chosen: Vec<usize> = dep.to_vec();
                let mut msk = 0u64;
                for &x in &chosen {
                    msk |= 1u64 << x;
                }
                let mut vp: Vec<u16> = chosen.iter().map(|&x| vecs[x]).collect();
                let mut v1: Vec<u16> = chosen.iter().map(|&x| get_leg(scheme.terms[x], leg1)).collect();
                let mut v2: Vec<u16> = chosen.iter().map(|&x| get_leg(scheme.terms[x], leg2)).collect();
                while chosen.len() < max_m {
                    let cur_dp = f2_rank_u16(&vp);
                    let cur_d12 = f2_rank_u16(&v1) + f2_rank_u16(&v2);
                    let mut best_key = (usize::MAX, usize::MAX);
                    let mut best_cands = Vec::new();
                    for r in 0..n {
                        if (msk >> r) & 1 != 0 {
                            continue;
                        }
                        vp.push(vecs[r]);
                        let dp_new = f2_rank_u16(&vp);
                        vp.pop();
                        let d_dp = dp_new - cur_dp;
                        if d_dp > best_key.0 {
                            continue;
                        }
                        v1.push(get_leg(scheme.terms[r], leg1));
                        v2.push(get_leg(scheme.terms[r], leg2));
                        let d_d12 = (f2_rank_u16(&v1) + f2_rank_u16(&v2)) - cur_d12;
                        v1.pop();
                        v2.pop();
                        let key = (d_dp, d_d12);
                        if key < best_key {
                            best_key = key;
                            best_cands.clear();
                            best_cands.push(r);
                        } else if key == best_key {
                            best_cands.push(r);
                        }
                    }
                    if best_cands.is_empty() {
                        break;
                    }
                    let pick = best_cands[(rng.next_u64() as usize) % best_cands.len()];
                    chosen.push(pick);
                    msk |= 1u64 << pick;
                    vp.push(vecs[pick]);
                    v1.push(get_leg(scheme.terms[pick], leg1));
                    v2.push(get_leg(scheme.terms[pick], leg2));
                    if chosen.len() >= min_m {
                        try_push(leg, &chosen, false, &mut rng);
                    }
                }
            }
        }
    }

    // Prioritize Kruskal-violation subsets first, then highest r = m - d_pin, then smallest d1 * d2.
    out.sort_by_key(|inst| {
        (
            !inst.is_kruskal,
            std::cmp::Reverse(inst.r()),
            inst.unpinned_prod(),
            inst.m,
            inst.seed_idx,
            inst.leg,
            inst.subset_mask,
        )
    });
    if max_subsets > 0 && out.len() > max_subsets {
        out.truncate(max_subsets);
    }
    out
}

/// Spectrum summary bucket `(leg, m, d_pin, d1, d2) -> count` for pinned instances.
pub fn pinned_subset_spectrum(insts: &[PinnedSubsetInstance]) -> BTreeMap<(usize, usize, usize, usize, usize), usize> {
    let mut map = BTreeMap::new();
    for inst in insts {
        let (d1, d2) = if inst.d1() <= inst.d2() {
            (inst.d1(), inst.d2())
        } else {
            (inst.d2(), inst.d1())
        };
        *map.entry((inst.leg, inst.m, inst.d_pin(), d1, d2)).or_insert(0) += 1;
    }
    map
}

// ---------------------------------------------------------------------------
// In-process nodus engine (1T Solver or multi-thread PortfolioSolver)
// ---------------------------------------------------------------------------

enum NodusEngine {
    Single(nodus::Solver),
    Portfolio {
        solver: nodus::PortfolioSolver,
        model: Option<Vec<bool>>,
    },
}

impl NodusEngine {
    fn new(seed: u64, enable_xor: bool, sat_threads: usize) -> Self {
        if sat_threads > 1 {
            let pcfg = nodus::PortfolioConfig {
                threads: sat_threads,
                pin: nodus::PinMode::Off,
                base_config: nodus::SolverConfig {
                    seed,
                    enable_xor: false,
                    ..nodus::SolverConfig::default()
                },
            };
            Self::Portfolio {
                solver: nodus::PortfolioSolver::new(0, pcfg),
                model: None,
            }
        } else {
            let cfg = nodus::SolverConfig {
                seed,
                enable_xor,
                ..nodus::SolverConfig::default()
            };
            Self::Single(nodus::Solver::new(0, cfg))
        }
    }

    #[inline]
    fn uses_xor(&self, req_xor: bool) -> bool {
        req_xor && matches!(self, Self::Single(_))
    }

    #[inline]
    fn add_clause(&mut self, cl: &[nodus::Lit]) {
        match self {
            Self::Single(s) => s.add_clause(cl),
            Self::Portfolio { solver, .. } => solver.add_clause(cl),
        }
    }

    #[inline]
    fn add_xor(&mut self, vars: &[u32], rhs: bool) {
        match self {
            Self::Single(s) => s.add_xor(vars, rhs),
            Self::Portfolio { solver, .. } => solver.add_xor(vars, rhs),
        }
    }

    #[inline]
    fn reserve_vars(&mut self, n: usize) {
        if let Self::Single(s) = self {
            s.reserve_vars(n);
        }
    }

    fn solve(&mut self, budget: nodus::SolveBudget) -> nodus::SolveStatus {
        match self {
            Self::Single(s) => s.solve(budget),
            Self::Portfolio { solver, model } => {
                let st = solver.solve(budget);
                if matches!(st, nodus::SolveStatus::Sat) {
                    *model = solver.model();
                } else {
                    *model = None;
                }
                st
            }
        }
    }

    #[inline]
    fn value(&self, lit: nodus::Lit) -> Option<bool> {
        match self {
            Self::Single(s) => s.value(lit),
            Self::Portfolio { solver, model } => {
                if let Some(m) = model {
                    let v = lit.var_idx();
                    if v < m.len() {
                        Some(if lit.is_neg() { !m[v] } else { m[v] })
                    } else {
                        solver.value(lit)
                    }
                } else {
                    solver.value(lit)
                }
            }
        }
    }
}

fn encode_strict_lt_on(
    new_var: &mut impl FnMut() -> nodus::Lit,
    add_cl: &mut impl FnMut(&[nodus::Lit]),
    x: &[nodus::Lit],
    y: &[nodus::Lit],
) {
    let l = x.len();
    debug_assert_eq!(l, y.len());
    if l == 0 {
        add_cl(&[]);
        return;
    }
    if l == 1 {
        add_cl(&[!x[0]]);
        add_cl(&[y[0]]);
        return;
    }
    add_cl(&[!x[0], y[0]]);
    let mut eq_prev = new_var();
    add_cl(&[!eq_prev, x[0], !y[0]]);
    add_cl(&[eq_prev, !x[0]]);
    add_cl(&[eq_prev, y[0]]);

    for t in 1..(l - 1) {
        add_cl(&[!eq_prev, !x[t], y[t]]);
        let eq_cur = new_var();
        add_cl(&[!eq_cur, eq_prev]);
        add_cl(&[!eq_cur, x[t], !y[t]]);
        add_cl(&[eq_cur, !eq_prev, !x[t]]);
        add_cl(&[eq_cur, !eq_prev, y[t]]);
        eq_prev = eq_cur;
    }
    add_cl(&[!eq_prev, !x[l - 1]]);
    add_cl(&[!eq_prev, y[l - 1]]);
}

// ---------------------------------------------------------------------------
// Subspace-compressed F_2 rank-m SAT encoder over in-process nodus
// ---------------------------------------------------------------------------

struct SubsetSatEncoder {
    solver: NodusEngine,
    n_vars: u32,
    enable_xor: bool,
    a: Vec<Vec<nodus::Lit>>,
    b: Vec<Vec<nodus::Lit>>,
    c: Vec<Vec<nodus::Lit>>,
}

impl SubsetSatEncoder {
    fn new(seed: u64, enable_xor: bool, sat_threads: usize) -> Self {
        let solver = NodusEngine::new(seed, enable_xor, sat_threads);
        let eff_xor = solver.uses_xor(enable_xor);
        Self {
            solver,
            n_vars: 0,
            enable_xor: eff_xor,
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
        let mut nv = || {
            let v = self.n_vars;
            self.n_vars += 1;
            nodus::Lit::pos(v)
        };
        let mut ac = |cl: &[nodus::Lit]| self.solver.add_clause(cl);
        encode_strict_lt_on(&mut nv, &mut ac, x, y);
    }

    fn build(&mut self, inst: &SubsetInstance, blocked: &[Vec<(u16, u16, u16)>], force_pair: bool) {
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

        // Optional `--force-pair`: collide a[0] == a[1] to shrink search and force pairs >= 1.
        if force_pair && m >= 2 {
            for i in 0..du {
                let x = self.a[0][i];
                let y = self.a[1][i];
                self.add_clause(&[!x, y]);
                self.add_clause(&[x, !y]);
            }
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
    solve_subset_alternatives_ex(inst, max_alts, timeout_ms, enable_xor, false, 1, seed)
}

/// Extended unconstrained solver supporting `--force-pair` and multi-thread `nodus::PortfolioSolver`.
pub fn solve_subset_alternatives_ex(
    inst: &SubsetInstance,
    max_alts: usize,
    timeout_ms: u64,
    enable_xor: bool,
    force_pair: bool,
    sat_threads: usize,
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
        let mut enc = SubsetSatEncoder::new(
            seed.wrapping_add((alt as u64) * 0x9E37_79B9),
            enable_xor,
            sat_threads,
        );
        enc.build(inst, &blocked, force_pair);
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

// ---------------------------------------------------------------------------
// Basis-aligned quadratic pinned-leg SAT encoder over in-process nodus
// ---------------------------------------------------------------------------

struct PinnedSatEncoder {
    solver: NodusEngine,
    n_vars: u32,
    enable_xor: bool,
    b: Vec<Vec<nodus::Lit>>,
    c: Vec<Vec<nodus::Lit>>,
}

impl PinnedSatEncoder {
    fn new(seed: u64, enable_xor: bool, sat_threads: usize) -> Self {
        let solver = NodusEngine::new(seed, enable_xor, sat_threads);
        let eff_xor = solver.uses_xor(enable_xor);
        Self {
            solver,
            n_vars: 0,
            enable_xor: eff_xor,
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

    fn build(&mut self, inst: &PinnedSubsetInstance, blocked: &[Vec<(u16, u16)>]) {
        let m = inst.m;
        let d_pin = inst.d_pin();
        let (d1, d2) = (inst.d1(), inst.d2());

        self.b = (0..m).map(|_| (0..d1).map(|_| self.new_var()).collect()).collect();
        self.c = (0..m).map(|_| (0..d2).map(|_| self.new_var()).collect()).collect();

        // Non-zero guards on every unpinned factor vector.
        for k in 0..m {
            let cb = self.b[k].clone();
            let cc = self.c[k].clone();
            self.add_clause(&cb);
            self.add_clause(&cc);
        }

        // Strict lex symmetry breaking ONLY between equal pinned-vector pairs.
        for grp in &inst.eq_groups {
            for w in grp.windows(2) {
                let (k0, k1) = (w[0], w[1]);
                let mut x = Vec::with_capacity(d1 + d2);
                let mut y = Vec::with_capacity(d1 + d2);
                for j in (0..d1).rev() { x.push(self.b[k0][j]); y.push(self.b[k1][j]); }
                for l in (0..d2).rev() { x.push(self.c[k0][l]); y.push(self.c[k1][l]); }
                let mut nv = || {
                    let v = self.n_vars;
                    self.n_vars += 1;
                    nodus::Lit::pos(v)
                };
                let mut ac = |cl: &[nodus::Lit]| self.solver.add_clause(cl);
                encode_strict_lt_on(&mut nv, &mut ac, &x, &y);
            }
        }

        // Purely quadratic product vars: p[k][j][l] <-> b[k][j] & c[k][l].
        let mut p_vars = vec![vec![vec![nodus::Lit::pos(0); d2]; d1]; m];
        for k in 0..m {
            for j in 0..d1 {
                let bv = self.b[k][j];
                for l in 0..d2 {
                    let pv = self.new_var();
                    let cv = self.c[k][l];
                    self.add_and(bv, cv, pv);
                    p_vars[k][j][l] = pv;
                }
            }
        }

        // Sparse slice parity equations:
        // p[i][j][l] ⊕ (⊕_{s: alpha[s][i]==1} p[d_pin + s][j][l]) = T_i[j, l].
        let mut terms_i: Vec<usize> = Vec::with_capacity(1 + inst.alpha.len());
        let mut cur_layer: Vec<nodus::Lit> = Vec::with_capacity(1 + inst.alpha.len());
        let mut next_layer: Vec<nodus::Lit> = Vec::with_capacity(1 + inst.alpha.len());
        for i in 0..d_pin {
            terms_i.clear();
            terms_i.push(i);
            for (s, &a) in inst.alpha.iter().enumerate() {
                if (a >> i) & 1 != 0 {
                    terms_i.push(d_pin + s);
                }
            }
            let slice = &inst.t_slices[i];
            for j in 0..d1 {
                for l in 0..d2 {
                    let target = slice[j * d2 + l];
                    match terms_i.len() {
                        1 => {
                            let lit = p_vars[terms_i[0]][j][l];
                            self.add_clause(&[if target { lit } else { !lit }]);
                        }
                        2 => {
                            let p0 = p_vars[terms_i[0]][j][l];
                            let p1 = p_vars[terms_i[1]][j][l];
                            if target {
                                self.add_clause(&[p0, p1]);
                                self.add_clause(&[!p0, !p1]);
                            } else {
                                self.add_clause(&[!p0, p1]);
                                self.add_clause(&[p0, !p1]);
                            }
                        }
                        _ => {
                            cur_layer.clear();
                            for &k in &terms_i {
                                cur_layer.push(p_vars[k][j][l]);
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
            }
        }

        // Exact blocking clauses for original (b_orig, c_orig) and any harvested alternatives.
        for sol in blocked {
            self.add_blocking_clause(sol, d1, d2);
        }
        self.solver.reserve_vars(self.n_vars as usize);
    }

    fn add_blocking_clause(&mut self, sol: &[(u16, u16)], d1: usize, d2: usize) {
        let mut cl = Vec::with_capacity(sol.len() * (d1 + d2));
        for (k, &(c1, c2)) in sol.iter().enumerate() {
            for j in 0..d1 {
                let lit = self.b[k][j];
                cl.push(if (c1 >> j) & 1 != 0 { !lit } else { lit });
            }
            for l in 0..d2 {
                let lit = self.c[k][l];
                cl.push(if (c2 >> l) & 1 != 0 { !lit } else { lit });
            }
        }
        self.add_clause(&cl);
    }

    fn decode(&self, m: usize, d1: usize, d2: usize) -> Vec<(u16, u16)> {
        let mut out = Vec::with_capacity(m);
        for k in 0..m {
            let mut c1 = 0u16;
            for j in 0..d1 {
                if self.solver.value(self.b[k][j]).unwrap_or(false) {
                    c1 |= 1u16 << j;
                }
            }
            let mut c2 = 0u16;
            for l in 0..d2 {
                if self.solver.value(self.c[k][l]).unwrap_or(false) {
                    c2 |= 1u16 << l;
                }
            }
            out.push((c1, c2));
        }
        out
    }
}

/// Outcome of solving a [`PinnedSubsetInstance`] for up to `max_alts` distinct replacements.
#[derive(Clone, Debug)]
pub enum PinnedSolveOutcome {
    Sat(Vec<Vec<(u16, u16)>>),
    Unsat,
    Timeout,
}

/// Solve a [`PinnedSubsetInstance`] for alternative factorizations keeping pinned leg fixed.
pub fn solve_pinned_alternatives(
    inst: &PinnedSubsetInstance,
    max_alts: usize,
    timeout_ms: u64,
    enable_xor: bool,
    sat_threads: usize,
    seed: u64,
) -> PinnedSolveOutcome {
    let deadline = Instant::now() + Duration::from_millis(timeout_ms.max(1));
    let mut blocked = vec![inst.orig_coords.clone()];
    let mut hits: Vec<Vec<(u16, u16)>> = Vec::new();
    let mut saw_timeout = false;

    for alt in 0..max_alts.max(1) {
        let rem_ms = deadline.saturating_duration_since(Instant::now()).as_millis() as u64;
        if rem_ms == 0 {
            saw_timeout = true;
            break;
        }
        let mut enc = PinnedSatEncoder::new(
            seed.wrapping_add((alt as u64) * 0x9E37_79B9),
            enable_xor,
            sat_threads,
        );
        enc.build(inst, &blocked);
        let budget = nodus::SolveBudget {
            timeout_ms: Some(rem_ms.max(1)),
            ..Default::default()
        };
        match enc.solver.solve(budget) {
            nodus::SolveStatus::Sat => {
                let mut sol = enc.decode(inst.m, inst.d1(), inst.d2());
                for grp in &inst.eq_groups {
                    let mut vals: Vec<(u16, u16)> = grp.iter().map(|&k| sol[k]).collect();
                    vals.sort_unstable();
                    for (&k, v) in grp.iter().zip(vals.into_iter()) {
                        sol[k] = v;
                    }
                }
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
        PinnedSolveOutcome::Sat(hits)
    } else if saw_timeout {
        PinnedSolveOutcome::Timeout
    } else {
        PinnedSolveOutcome::Unsat
    }
}

/// Apply a pinned-leg replacement `sol` to `base`, returning the new full `4x4x4` `F_2` scheme.
pub fn apply_pinned_replacement(
    base: &F2Scheme4x4,
    inst: &PinnedSubsetInstance,
    sol: &[(u16, u16)],
) -> F2Scheme4x4 {
    let mut terms: Vec<(u16, u16, u16)> = Vec::with_capacity(base.terms.len());
    for (r, &t) in base.terms.iter().enumerate() {
        if (inst.subset_mask >> r) & 1 == 0 {
            terms.push(t);
        }
    }
    let (leg1, leg2) = unpinned_legs(inst.leg);
    for (k, &(c1, c2)) in sol.iter().enumerate() {
        let vp = f2_reconstruct(inst.coord_pin[k], &inst.b_pin);
        let v1 = f2_reconstruct(c1, &inst.b1);
        let v2 = f2_reconstruct(c2, &inst.b2);
        let mut triple = [0u16; 3];
        triple[inst.leg] = vp;
        triple[leg1] = v1;
        triple[leg2] = v2;
        terms.push((triple[0], triple[1], triple[2]));
    }
    reduce_terms_pub(&mut terms);
    F2Scheme4x4 { terms }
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
fn canonical_sorted_triples(terms: &[(u16, u16, u16)]) -> Vec<(u16, u16, u16)> {
    let mut v = terms.to_vec();
    v.sort_unstable();
    v
}

#[inline]
fn scheme_deps3(terms: &[(u16, u16, u16)]) -> [usize; 3] {
    let mut out = [0usize; 3];
    let mut buf = Vec::with_capacity(terms.len());
    for leg in 0..3 {
        buf.clear();
        for &t in terms {
            buf.push(get_leg(t, leg));
        }
        out[leg] = crate::catalog_f2::count_deps3_u16(&buf);
    }
    out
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
pub struct RankLnsBucketStat {
    pub seed_name: String,
    pub leg: String,
    pub m: usize,
    pub r: usize,
    pub sat: usize,
    pub unsat: usize,
    pub timeout: usize,
    pub total_ms: f64,
    pub max_ms: f64,
}

#[derive(Clone, Debug)]
pub struct RankLnsConfig {
    pub seeds: Vec<(String, F2Scheme4x4)>,
    pub pin_leg: PinLeg,
    pub min_m: usize,
    pub max_m: usize,
    pub max_subsets: usize,
    pub max_vol: usize,
    pub max_unpinned_prod: usize,
    pub augment_ext: bool,
    pub force_pair: bool,
    pub max_alts_per_subset: usize,
    pub timeout_ms: u64,
    pub threads: usize,
    pub sat_threads: usize,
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
    pub deps3: [usize; 3],
    pub same_multiset_as_seed: bool,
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
    pub buckets: Vec<RankLnsBucketStat>,
    pub elapsed_s: f64,
}

enum WorkItem {
    Unconstrained(SubsetInstance),
    Pinned(PinnedSubsetInstance),
}

impl WorkItem {
    fn seed_idx(&self) -> usize {
        match self {
            Self::Unconstrained(i) => i.seed_idx,
            Self::Pinned(i) => i.seed_idx,
        }
    }
    fn m(&self) -> usize {
        match self {
            Self::Unconstrained(i) => i.m,
            Self::Pinned(i) => i.m,
        }
    }
    fn r(&self) -> usize {
        match self {
            Self::Unconstrained(_) => 0,
            Self::Pinned(i) => i.r(),
        }
    }
    fn leg_str(&self) -> &'static str {
        match self {
            Self::Unconstrained(_) => "none",
            Self::Pinned(i) => leg_label(i.leg),
        }
    }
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

    let mut work: Vec<WorkItem> = Vec::new();
    let mut seed_gl_sigs: HashSet<([usize; 3], usize, u64)> = HashSet::new();
    let mut seed_triples: HashSet<Vec<(u16, u16, u16)>> = HashSet::new();
    let mut min_rank_seen = usize::MAX;
    let mut spectrum = BTreeMap::new();

    if cfg.pin_leg == PinLeg::None {
        let mut all_insts: Vec<SubsetInstance> = Vec::new();
        for (si, (_name, sch)) in cfg.seeds.iter().enumerate() {
            sch.verify_brent()?;
            min_rank_seen = min_rank_seen.min(sch.rank());
            seed_gl_sigs.insert(scheme_gl_sig(&sch.terms));
            seed_triples.insert(canonical_sorted_triples(&sch.terms));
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
        all_insts.sort_by_key(|i| (i.kruskal_slack(), i.volume(), i.m, i.seed_idx, i.subset_mask));
        if cfg.max_subsets > 0 && all_insts.len() > cfg.max_subsets {
            all_insts.truncate(cfg.max_subsets);
        }
        spectrum = subset_spectrum(&all_insts);
        work.extend(all_insts.into_iter().map(WorkItem::Unconstrained));
    } else {
        let mut all_pinned: Vec<PinnedSubsetInstance> = Vec::new();
        for (si, (_name, sch)) in cfg.seeds.iter().enumerate() {
            sch.verify_brent()?;
            min_rank_seen = min_rank_seen.min(sch.rank());
            seed_gl_sigs.insert(scheme_gl_sig(&sch.terms));
            seed_triples.insert(canonical_sorted_triples(&sch.terms));
            let mined = mine_pinned_subsets(
                sch,
                si,
                cfg.pin_leg,
                cfg.min_m,
                cfg.max_m,
                0, // sort & cap globally across all seeds below
                cfg.max_unpinned_prod,
                cfg.augment_ext,
                cfg.seed ^ ((si as u64 + 1) * 0xBF58_476D_1CE4_E5B9),
            );
            all_pinned.extend(mined);
        }
        all_pinned.sort_by_key(|i| {
            (
                !i.is_kruskal,
                std::cmp::Reverse(i.r()),
                i.unpinned_prod(),
                i.m,
                i.seed_idx,
                i.leg,
                i.subset_mask,
            )
        });
        if cfg.max_subsets > 0 && all_pinned.len() > cfg.max_subsets {
            all_pinned.truncate(cfg.max_subsets);
        }
        for inst in &all_pinned {
            let mut dims = [inst.d_pin(), inst.d1(), inst.d2()];
            dims.sort_unstable();
            *spectrum.entry((inst.m, dims[0], dims[1], dims[2])).or_insert(0) += 1;
        }
        work.extend(all_pinned.into_iter().map(WorkItem::Pinned));
    }
    let total = work.len();

    let next_idx = AtomicUsize::new(0);
    let tried_cnt = AtomicUsize::new(0);
    let sat_cnt = AtomicUsize::new(0);
    let unsat_cnt = AtomicUsize::new(0);
    let to_cnt = AtomicUsize::new(0);
    let pairs_cnt = AtomicUsize::new(0);
    let min_rank_atom = AtomicUsize::new(min_rank_seen);
    let found_triples: Mutex<HashSet<Vec<(u16, u16, u16)>>> = Mutex::new(seed_triples);
    let seed_gl_ref = &seed_gl_sigs;
    let found_cands: Mutex<Vec<RankLnsCandidate>> = Mutex::new(Vec::new());
    let bucket_map: Mutex<BTreeMap<(String, String, usize, usize), (usize, usize, usize, f64, f64)>> =
        Mutex::new(BTreeMap::new());
    let done_flag = AtomicBool::new(false);
    let on_prog_m: Mutex<&mut P> = Mutex::new(&mut on_progress);
    let interval = Duration::from_secs_f64(cfg.telemetry_interval_s.max(0.25));
    let sat_t = cfg.sat_threads.max(1);
    let n_threads = (cfg.threads.max(1) / sat_t).max(1);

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

        let work_ref = &work;
        let seeds_ref = &cfg.seeds;
        for tid in 0..n_threads {
            let ni = &next_idx;
            let tr = &tried_cnt;
            let sa = &sat_cnt;
            let un = &unsat_cnt;
            let to = &to_cnt;
            let pa = &pairs_cnt;
            let mr = &min_rank_atom;
            let fs_m = &found_triples;
            let fc_m = &found_cands;
            let bm_m = &bucket_map;
            handles.push(scope.spawn(move || {
                let mut sc = BpScratch::new(16);
                let mut rng = Rng::from_seed(cfg.seed ^ ((tid as u64 + 1) * 0x94D0_49BB_1331_11EB));
                loop {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let idx = ni.fetch_add(1, Ordering::Relaxed);
                    if idx >= work_ref.len() {
                        break;
                    }
                    let item = &work_ref[idx];
                    let seed_i = item.seed_idx();
                    let (sname, base_sch) = &seeds_ref[seed_i];
                    let s_seed = cfg.seed ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    let w_t0 = Instant::now();
                    let (outcome_tag, new_schemes): (u8, Vec<F2Scheme4x4>) = match item {
                        WorkItem::Unconstrained(inst) => {
                            match solve_subset_alternatives_ex(
                                inst,
                                cfg.max_alts_per_subset,
                                cfg.timeout_ms,
                                cfg.enable_xor,
                                cfg.force_pair,
                                sat_t,
                                s_seed,
                            ) {
                                SubsetSolveOutcome::Unsat => (1, Vec::new()),
                                SubsetSolveOutcome::Timeout => (2, Vec::new()),
                                SubsetSolveOutcome::Sat(alts) => (
                                    0,
                                    alts.into_iter()
                                        .map(|sol| apply_subset_replacement(base_sch, inst, &sol))
                                        .collect(),
                                ),
                            }
                        }
                        WorkItem::Pinned(inst) => {
                            match solve_pinned_alternatives(
                                inst,
                                cfg.max_alts_per_subset,
                                cfg.timeout_ms,
                                cfg.enable_xor,
                                sat_t,
                                s_seed,
                            ) {
                                PinnedSolveOutcome::Unsat => (1, Vec::new()),
                                PinnedSolveOutcome::Timeout => (2, Vec::new()),
                                PinnedSolveOutcome::Sat(alts) => (
                                    0,
                                    alts.into_iter()
                                        .map(|sol| apply_pinned_replacement(base_sch, inst, &sol))
                                        .collect(),
                                ),
                            }
                        }
                    };
                    let dt_ms = w_t0.elapsed().as_secs_f64() * 1000.0;
                    tr.fetch_add(1, Ordering::Relaxed);
                    {
                        let mut bm = bm_m.lock().unwrap();
                        let entry = bm
                            .entry((sname.clone(), item.leg_str().to_string(), item.m(), item.r()))
                            .or_insert((0, 0, 0, 0.0, 0.0));
                        match outcome_tag {
                            0 => entry.0 += 1,
                            1 => entry.1 += 1,
                            _ => entry.2 += 1,
                        }
                        entry.3 += dt_ms;
                        if dt_ms > entry.4 {
                            entry.4 = dt_ms;
                        }
                    }
                    match outcome_tag {
                        1 => {
                            un.fetch_add(1, Ordering::Relaxed);
                        }
                        2 => {
                            to.fetch_add(1, Ordering::Relaxed);
                        }
                        _ => {
                            sa.fetch_add(new_schemes.len(), Ordering::Relaxed);
                            let from_m = item.m();
                            for mut cand in new_schemes {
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
                                let canon = canonical_sorted_triples(&cand.terms);
                                {
                                    let mut sg = fs_m.lock().unwrap();
                                    if !sg.insert(canon) {
                                        continue;
                                    }
                                }
                                let same_multiset_as_seed = seed_gl_ref.contains(&sig);
                                let deps3 = scheme_deps3(&cand.terms);
                                let crank = cand.rank();
                                mr.fetch_min(crank, Ordering::Relaxed);
                                let (bp_split, est_core) = eval_bp_3leg(&cand.terms, cfg.bp_runs, &mut rng, &mut sc);
                                let uniq = cand.unique_counts();
                                let usum = uniq[0] + uniq[1] + uniq[2];
                                let nnz = cand.nnz();
                                let lbl = format!("{sname}_{}_m{from_m}_s{idx}", item.leg_str());
                                let mut fg = fc_m.lock().unwrap();
                                fg.push(RankLnsCandidate {
                                    label: lbl,
                                    scheme: cand,
                                    rank: crank,
                                    est_core,
                                    bp_split,
                                    unique_counts: uniq,
                                    uniq_sum: usum,
                                    deps3,
                                    same_multiset_as_seed,
                                    nnz,
                                    pairs: pcnt,
                                    from_m,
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
    cands.sort_by_key(|c| (c.rank, c.est_core, c.uniq_sum, c.nnz));

    let buckets: Vec<RankLnsBucketStat> = bucket_map
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|((seed_name, leg, m, r), (sat, unsat, timeout, total_ms, max_ms))| RankLnsBucketStat {
            seed_name,
            leg,
            m,
            r,
            sat,
            unsat,
            timeout,
            total_ms,
            max_ms,
        })
        .collect();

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
                "new{i:03} rank={} est_core={} bp={:?} uniq={:?} (sum={}) deps3={:?} same_multiset={} nnz={} pairs={} from_m={} src={}",
                c.rank, c.est_core, c.bp_split, c.unique_counts, c.uniq_sum, c.deps3, c.same_multiset_as_seed, c.nnz, c.pairs, c.from_m, c.label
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
        buckets,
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

    fn eval_4x4(ts: &[(u16, u16, u16)]) -> Vec<u16> {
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
    }

    #[test]
    fn pin_leg_u_finds_exact_alt_on_2x2x2_m3() {
        // u = [e1, e2, e1^e2], v = [e1, e2, e1^e2], w = [f1, f2, f1^f2]
        // Exact distinct alt keeping u pinned: [(e2, f1^f2), (e1^e2, f1), (e1, f2)]
        let terms = vec![
            (0b01u16, 0b01u16, 0b01u16),
            (0b10u16, 0b10u16, 0b10u16),
            (0b11u16, 0b11u16, 0b11u16),
        ];
        let sch = F2Scheme4x4 { terms };
        let mut rng = Rng::from_seed(17);
        let inst = build_pinned_instance(&sch, 0, 0, &[0, 1, 2], false, &mut rng)
            .unwrap()
            .expect("must have r=1 dependency on U");
        assert_eq!(inst.d_pin(), 2);
        assert_eq!(inst.r(), 1);
        assert!(inst.eq_groups.is_empty());
        let alts = match solve_pinned_alternatives(&inst, 4, 2000, false, 1, 99) {
            PinnedSolveOutcome::Sat(v) => v,
            other => panic!("expected SAT alternative on pinned (2,2,2) m=3, got {other:?}"),
        };
        let want = eval_4x4(&sch.terms);
        let mut found_expected_alt = false;
        for alt in &alts {
            let repl = apply_pinned_replacement(&sch, &inst, alt);
            assert_eq!(eval_4x4(&repl.terms), want);
            assert_ne!(alt, &inst.orig_coords);
            // Verify u vectors stay pinned in order.
            assert_eq!(repl.terms[0].0, 0b01);
            assert_eq!(repl.terms[1].0, 0b10);
            assert_eq!(repl.terms[2].0, 0b11);
            if repl.terms[0] == (0b01, 0b10, 0b11)
                && repl.terms[1] == (0b10, 0b11, 0b01)
                && repl.terms[2] == (0b11, 0b01, 0b10)
            {
                found_expected_alt = true;
            }
        }
        assert!(found_expected_alt, "expected canonical alt not found in {alts:?}");
    }

    #[test]
    fn pin_leg_augment_ext_preserves_tensor() {
        let mut terms = vec![
            (0b01u16, 0b01u16, 0b01u16),
            (0b10u16, 0b10u16, 0b10u16),
            (0b11u16, 0b11u16, 0b11u16),
            // External term outside span of {0,1,2} on all legs.
            (0b1000u16, 0b1000u16, 0b1000u16),
        ];
        // Also test basis pruning: an independent term on U outside alpha should be dropped.
        terms.push((0b0100u16, 0b0100u16, 0b0100u16));
        let sch = F2Scheme4x4 { terms };
        let mut rng = Rng::from_seed(33);
        let inst = build_pinned_instance(&sch, 0, 0, &[0, 1, 2, 4], true, &mut rng)
            .unwrap()
            .expect("must keep dependent core");
        assert_eq!(inst.m, 3, "independent term 4 with alpha[*][i]==0 must be pruned");
        assert!(matches!(inst.aug_term_idx, Some(3) | Some(4)));
        assert_eq!(inst.d1(), 3); // augmented from 2 to 3 with external zero-slice vector
        let alts = match solve_pinned_alternatives(&inst, 2, 2000, false, 1, 77) {
            PinnedSolveOutcome::Sat(v) => v,
            other => panic!("expected SAT under pinned augment_ext=true, got {other:?}"),
        };
        let want = eval_4x4(&sch.terms);
        for alt in &alts {
            let repl = apply_pinned_replacement(&sch, &inst, alt);
            assert_eq!(eval_4x4(&repl.terms), want);
        }
    }

    #[test]
    fn force_pair_unconstrained_collides_u_vectors() {
        let (sch, subset) = mk_synthetic_nonunique_scheme();
        let mut rng = Rng::from_seed(42);
        let inst = build_subset_instance(&sch, 0, &subset, false, &mut rng).unwrap();
        let alts = match solve_subset_alternatives_ex(&inst, 2, 2000, false, true, 1, 123) {
            SubsetSolveOutcome::Sat(v) => v,
            other => panic!("expected SAT with force_pair=true, got {other:?}"),
        };
        let want = eval_4x4(&sch.terms);
        for alt in &alts {
            assert_eq!(alt[0].0, alt[1].0, "force_pair must collide u_0 == u_1");
            let repl = apply_subset_replacement(&sch, &inst, alt);
            assert_eq!(eval_4x4(&repl.terms), want);
            assert!(count_flip_pairs(&repl.terms) >= 1);
        }
    }
}
