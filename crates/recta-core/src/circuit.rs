//! Generalized linear `Circuit` IR across `F_2`, `F_p`, `Z`, `Z[1/2]`, and `Q`:
//! - Exact Tellegen transposition (add, sub, shift, arbitrary rational scale)
//! - In-memory peephole / cancellation rewriting passes (replacing external shell loops)
//! - Internal DAG shift & scalar hoisting
//! - Zero-unary-negation sign propagation & WalkSAT sign-parity elimination
//! - Live-variable register / temporary compaction (`compact`)
//! - Fast specialized `F2Circuit`

use crate::algebra::{BigRat, RingKind};
use crate::format::{Expr, SlpStats, extract_const_expr, parse_slp_statements};
use crate::rng::Rng;
use anyhow::{Context, Result, bail};
use std::collections::{BTreeMap, HashMap, HashSet};

/// A single linear gate computing a signal `n_in + gate_idx`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LinearOp {
    /// `sig[a] + sig[b]`
    Add(usize, usize),
    /// `sig[a] - sig[b]`
    Sub(usize, usize),
    /// `scale * sig[a]` (exact non-zero, non-unit rational or power-of-two shift)
    Scale(usize, BigRat),
    /// `-sig[a]`
    Neg(usize),
}

impl LinearOp {
    #[inline]
    pub fn inputs(&self) -> (usize, Option<usize>) {
        match *self {
            Self::Add(a, b) | Self::Sub(a, b) => (a, Some(b)),
            Self::Scale(a, _) | Self::Neg(a) => (a, None),
        }
    }
}

/// Generalized linear circuit computing `o_r = out_scale[r] * sig[out_sig[r]]` (or 0 if `None`).
#[derive(Clone, Debug)]
pub struct Circuit {
    pub n_in: usize,
    pub ring: RingKind,
    pub ops: Vec<LinearOp>,
    /// Output specification: `None` means constant zero; `Some((sig, scale))`.
    pub outputs: Vec<Option<(usize, BigRat)>>,
}

impl Circuit {
    pub fn new(n_in: usize, ring: RingKind, ops: Vec<LinearOp>, outputs: Vec<Option<(usize, BigRat)>>) -> Self {
        Self { n_in, ring, ops, outputs }
    }

    /// Build a `Circuit` by parsing PLinOpt `.slp` text for a known input count and output count.
    pub fn from_slp_text(text: &str, n_in: usize, n_out: usize, ring: RingKind) -> Result<Self> {
        let stmts = parse_slp_statements(text)?;
        let mut env: HashMap<String, (usize, BigRat)> = HashMap::new();
        for i in 0..n_in {
            env.insert(format!("i{i}"), (i, BigRat::one()));
        }
        let mut ops: Vec<LinearOp> = Vec::new();
        let mut emit_scaled = |sig: usize, scale: BigRat, ops: &mut Vec<LinearOp>| -> usize {
            if scale.is_one() {
                sig
            } else if scale.is_neg_one() {
                let id = n_in + ops.len();
                ops.push(LinearOp::Neg(sig));
                id
            } else {
                let id = n_in + ops.len();
                ops.push(LinearOp::Scale(sig, scale));
                id
            }
        };

        fn lower_expr(
            e: &Expr,
            env: &HashMap<String, (usize, BigRat)>,
            n_in: usize,
            ops: &mut Vec<LinearOp>,
            emit_scaled: &mut dyn FnMut(usize, BigRat, &mut Vec<LinearOp>) -> usize,
        ) -> Result<Option<(usize, BigRat)>> {
            match e {
                Expr::Var(name) => env
                    .get(name)
                    .cloned()
                    .map(Some)
                    .with_context(|| format!("undefined variable {name:?} in SLP")),
                Expr::Const(c) => {
                    if c.is_zero() {
                        Ok(None)
                    } else {
                        bail!("nonzero bare constant {c} in linear SLP")
                    }
                }
                Expr::Neg(inner) => {
                    let Some((s, sc)) = lower_expr(inner, env, n_in, ops, emit_scaled)? else {
                        return Ok(None);
                    };
                    Ok(Some((s, sc.neg())))
                }
                Expr::Bin(op, lhs, rhs) => match op {
                    '+' | '-' => {
                        let l = lower_expr(lhs, env, n_in, ops, emit_scaled)?;
                        let r = lower_expr(rhs, env, n_in, ops, emit_scaled)?;
                        match (l, r) {
                            (None, None) => Ok(None),
                            (Some(lv), None) => Ok(Some(lv)),
                            (None, Some((rs, rsc))) => Ok(Some((rs, if *op == '+' { rsc } else { rsc.neg() }))),
                            (Some((ls, lsc)), Some((rs, rsc))) => {
                                let eff_rsc = if *op == '+' { rsc } else { rsc.neg() };
                                if lsc == eff_rsc {
                                    let id = n_in + ops.len();
                                    ops.push(LinearOp::Add(ls, rs));
                                    Ok(Some((id, lsc)))
                                } else if lsc == eff_rsc.neg() {
                                    let id = n_in + ops.len();
                                    ops.push(LinearOp::Sub(ls, rs));
                                    Ok(Some((id, lsc)))
                                } else {
                                    let ls_id = emit_scaled(ls, lsc, ops);
                                    let rs_id = emit_scaled(rs, eff_rsc.abs(), ops);
                                    let id = n_in + ops.len();
                                    if eff_rsc.neg {
                                        ops.push(LinearOp::Sub(ls_id, rs_id));
                                    } else {
                                        ops.push(LinearOp::Add(ls_id, rs_id));
                                    }
                                    Ok(Some((id, BigRat::one())))
                                }
                            }
                        }
                    }
                    '*' => {
                        if let Some(c) = extract_const_expr(lhs) {
                            if c.is_zero() {
                                return Ok(None);
                            }
                            let Some((s, sc)) = lower_expr(rhs, env, n_in, ops, emit_scaled)? else {
                                return Ok(None);
                            };
                            Ok(Some((s, sc.mul(&c))))
                        } else if let Some(c) = extract_const_expr(rhs) {
                            if c.is_zero() {
                                return Ok(None);
                            }
                            let Some((s, sc)) = lower_expr(lhs, env, n_in, ops, emit_scaled)? else {
                                return Ok(None);
                            };
                            Ok(Some((s, sc.mul(&c))))
                        } else {
                            bail!("nonlinear '*' in SLP")
                        }
                    }
                    '/' => {
                        let c = extract_const_expr(rhs).context("non-constant divisor in SLP")?;
                        if c.is_zero() {
                            bail!("division by zero in SLP");
                        }
                        let Some((s, sc)) = lower_expr(lhs, env, n_in, ops, emit_scaled)? else {
                            return Ok(None);
                        };
                        Ok(Some((s, sc.div(&c))))
                    }
                    other => bail!("unknown operator {other}"),
                },
            }
        }

        let mut out_map: HashMap<usize, Option<(usize, BigRat)>> = HashMap::new();
        for (lhs, expr) in &stmts {
            let val = lower_expr(expr, &env, n_in, &mut ops, &mut emit_scaled)?;
            if let Some(rest) = lhs.strip_prefix('o')
                && let Ok(idx) = rest.parse::<usize>()
                && idx < n_out
            {
                out_map.insert(idx, val.clone());
            }
            if let Some(v) = val {
                env.insert(lhs.clone(), v);
            }
        }
        let outputs = (0..n_out)
            .map(|r| out_map.get(&r).cloned().unwrap_or(None))
            .collect();
        Ok(Self { n_in, ring, ops, outputs }.prune())
    }

    pub fn stats(&self) -> SlpStats {
        let mut st = SlpStats::default();
        for op in &self.ops {
            match op {
                LinearOp::Add(_, _) | LinearOp::Sub(_, _) => st.add_sub += 1,
                LinearOp::Neg(_) => st.unary_neg += 1,
                LinearOp::Scale(_, c) => {
                    if c.is_neg_one() {
                        st.unary_neg += 1;
                    } else if c.is_one() || c.is_zero() {
                    } else {
                        if c.neg {
                            st.unary_neg += 1;
                        }
                        if let Some((_, e)) = c.as_signed_pow2() {
                            if e != 0 {
                                st.shifts += 1;
                            }
                        } else {
                            st.scalings += 1;
                        }
                    }
                }
            }
        }
        for (_, sc) in self.outputs.iter().flatten() {
            if sc.is_neg_one() {
                st.unary_neg += 1;
            } else if sc.is_one() || sc.is_zero() {
            } else {
                if sc.neg {
                    st.unary_neg += 1;
                }
                if let Some((_, e)) = sc.as_signed_pow2() {
                    if e != 0 {
                        st.shifts += 1;
                    }
                } else {
                    st.scalings += 1;
                }
            }
        }
        st
    }

    /// Remove unreachable gates and compact signal indices.
    pub fn prune(&self) -> Self {
        let total = self.n_in + self.ops.len();
        let mut live = vec![false; total];
        for (sig, _) in self.outputs.iter().flatten() {
            if *sig < total {
                live[*sig] = true;
            }
        }
        for g in (0..self.ops.len()).rev() {
            let sig = self.n_in + g;
            if live[sig] {
                let (a, b) = self.ops[g].inputs();
                if a < total {
                    live[a] = true;
                }
                if let Some(bv) = b
                    && bv < total
                {
                    live[bv] = true;
                }
            }
        }
        let mut remap = vec![usize::MAX; total];
        for (i, slot) in remap.iter_mut().enumerate().take(self.n_in) {
            *slot = i;
        }
        let mut new_ops = Vec::new();
        for (g, op) in self.ops.iter().enumerate() {
            let sig = self.n_in + g;
            if !live[sig] {
                continue;
            }
            remap[sig] = self.n_in + new_ops.len();
            let mapped = match op {
                LinearOp::Add(a, b) => LinearOp::Add(remap[*a], remap[*b]),
                LinearOp::Sub(a, b) => LinearOp::Sub(remap[*a], remap[*b]),
                LinearOp::Scale(a, c) => LinearOp::Scale(remap[*a], c.clone()),
                LinearOp::Neg(a) => LinearOp::Neg(remap[*a]),
            };
            new_ops.push(mapped);
        }
        let new_outputs = self
            .outputs
            .iter()
            .map(|o| {
                o.as_ref().and_then(|(s, c)| {
                    if c.is_zero() {
                        None
                    } else {
                        Some((remap[*s], c.clone()))
                    }
                })
            })
            .collect();
        Self {
            n_in: self.n_in,
            ring: self.ring,
            ops: new_ops,
            outputs: new_outputs,
        }
    }

    /// Exact **Tellegen transposition** across ALL supported rings (`F_2`, `F_p`, `Z`, `Z[1/2]`, `Q`).
    ///
    /// Given a linear circuit computing `y = M x` (`n_out` outputs, `n_in` inputs),
    /// returns a `Circuit` computing `x' = M^T y'` (`n_in` outputs, `n_out` inputs)
    /// with the exact dual operation sequence in reverse topological order.
    pub fn transpose(&self) -> Self {
        let pruned = self.prune();
        let n_in = pruned.n_in;
        let n_out = pruned.outputs.len();
        let n_ops = pruned.ops.len();
        let total = n_in + n_ops;

        // Gather adjoint terms (src_sig_in_dual, coefficient) for every primal signal.
        let mut adj: Vec<Vec<(usize, BigRat)>> = vec![Vec::new(); total];
        for (r, out) in pruned.outputs.iter().enumerate() {
            if let Some((sig, sc)) = out
                && !sc.is_zero()
            {
                adj[*sig].push((r, sc.clone()));
            }
        }

        let mut dual_ops: Vec<LinearOp> = Vec::new();
        let emit_scaled = |src: usize, c: &BigRat, dual_ops: &mut Vec<LinearOp>| -> usize {
            if c.is_one() {
                src
            } else if c.is_neg_one() {
                let id = n_out + dual_ops.len();
                dual_ops.push(LinearOp::Neg(src));
                id
            } else {
                let id = n_out + dual_ops.len();
                dual_ops.push(LinearOp::Scale(src, c.clone()));
                id
            }
        };

        // Helper: combine adjoint terms for a signal into a single `(sig, scale)`.
        let accumulate = |terms: Vec<(usize, BigRat)>,
                          ring: RingKind,
                          dual_ops: &mut Vec<LinearOp>|
         -> Option<(usize, BigRat)> {
            // Merge identical source signals first (exact cancellation!).
            let mut merged: BTreeMap<usize, BigRat> = BTreeMap::new();
            for (s, c) in terms {
                if c.is_zero() {
                    continue;
                }
                let ent = merged.entry(s).or_insert_with(BigRat::zero);
                *ent = ent.add(&c);
                if ring == RingKind::F2 {
                    let odd = ent.to_mod_p(2).unwrap_or(0) == 1;
                    *ent = if odd { BigRat::one() } else { BigRat::zero() };
                }
            }
            let live: Vec<(usize, BigRat)> = merged
                .into_iter()
                .filter(|(_, c)| !c.is_zero())
                .collect();
            if live.is_empty() {
                return None;
            }
            if live.len() == 1 {
                return Some(live[0].clone());
            }
            // Pull out common scale factor if all terms share the same magnitude!
            let first_abs = live[0].1.abs();
            let all_same_abs = live.iter().all(|(_, c)| c.abs() == first_abs);
            if all_same_abs {
                // Start with a positive term if one exists to avoid unary negations.
                let mut ordered = live;
                if let Some(pos_idx) = ordered.iter().position(|(_, c)| !c.neg) {
                    ordered.swap(0, pos_idx);
                }
                let lead_neg = ordered[0].1.neg;
                let mut acc = ordered[0].0;
                for (s, c) in &ordered[1..] {
                    let same_sign = c.neg == lead_neg;
                    let id = n_out + dual_ops.len();
                    if ring == RingKind::F2 || same_sign {
                        dual_ops.push(LinearOp::Add(acc, *s));
                    } else {
                        dual_ops.push(LinearOp::Sub(acc, *s));
                    }
                    acc = id;
                }
                let out_sc = if lead_neg && ring != RingKind::F2 {
                    first_abs.neg()
                } else {
                    first_abs
                };
                return Some((acc, out_sc));
            }
            // General heterogeneous weights: materialize scaled terms and sum.
            let mut acc_sig = emit_scaled(live[0].0, &live[0].1, dual_ops);
            for (s, c) in &live[1..] {
                let mag = c.abs();
                let term_sig = emit_scaled(*s, &mag, dual_ops);
                let id = n_out + dual_ops.len();
                if c.neg && ring != RingKind::F2 {
                    dual_ops.push(LinearOp::Sub(acc_sig, term_sig));
                } else {
                    dual_ops.push(LinearOp::Add(acc_sig, term_sig));
                }
                acc_sig = id;
            }
            Some((acc_sig, BigRat::one()))
        };

        for g in (0..n_ops).rev() {
            let sig = n_in + g;
            let terms = std::mem::take(&mut adj[sig]);
            let Some((ysig, ysc)) = accumulate(terms, pruned.ring, &mut dual_ops) else {
                continue;
            };
            match &pruned.ops[g] {
                LinearOp::Add(a, b) => {
                    adj[*a].push((ysig, ysc.clone()));
                    adj[*b].push((ysig, ysc));
                }
                LinearOp::Sub(a, b) => {
                    adj[*a].push((ysig, ysc.clone()));
                    adj[*b].push((ysig, if pruned.ring == RingKind::F2 { ysc } else { ysc.neg() }));
                }
                LinearOp::Neg(a) => {
                    adj[*a].push((ysig, if pruned.ring == RingKind::F2 { ysc } else { ysc.neg() }));
                }
                LinearOp::Scale(a, c) => {
                    adj[*a].push((ysig, ysc.mul(c)));
                }
            }
        }

        let mut dual_outputs = Vec::with_capacity(n_in);
        for terms in adj.into_iter().take(n_in) {
            dual_outputs.push(accumulate(terms, pruned.ring, &mut dual_ops));
        }

        Circuit {
            n_in: n_out,
            ring: pruned.ring,
            ops: dual_ops,
            outputs: dual_outputs,
        }
        .optimize_peephole()
    }

    /// Run fast in-memory peephole / cancellation / CSE / scale-hoisting passes to a fixed point.
    /// This is a compiled replacement for PLinOpt's shell-script loops (`mirabelle`/`prune`/`chartreuse`).
    pub fn optimize_peephole(&self) -> Self {
        let mut cur = self.prune();
        for _ in 0..8 {
            let next = cur.peephole_once();
            if next.ops.len() == cur.ops.len() && next.stats() == cur.stats() {
                // One more check: hoist shared internal scales / shifts.
                let hoisted = next.hoist_shared_scales();
                if hoisted.stats().total() < next.stats().total() {
                    cur = hoisted;
                    continue;
                }
                return next;
            }
            cur = next;
        }
        cur.prune()
    }

    fn peephole_once(&self) -> Self {
        let n_in = self.n_in;
        let total = n_in + self.ops.len();
        // Each old signal maps to Option<(new_sig, sign_or_scale)>.
        let mut map: Vec<Option<(usize, BigRat)>> = vec![None; total];
        for (i, slot) in map.iter_mut().enumerate().take(n_in) {
            *slot = Some((i, BigRat::one()));
        }
        // Track how each new signal was constructed (for algebraic cancellation).
        let mut new_ops: Vec<LinearOp> = Vec::with_capacity(self.ops.len());
        // CSE table for canonicalized binary/unary ops.
        let mut cse_add: HashMap<(usize, usize), usize> = HashMap::new();
        let mut cse_sub: HashMap<(usize, usize), (usize, bool)> = HashMap::new();
        let mut cse_scale: HashMap<(usize, BigRat), usize> = HashMap::new();

        let register_add = |a: usize, b: usize, new_ops: &mut Vec<LinearOp>, cse_add: &mut HashMap<(usize, usize), usize>| -> usize {
            let key = if a <= b { (a, b) } else { (b, a) };
            if let Some(&existing) = cse_add.get(&key) {
                existing
            } else {
                let id = n_in + new_ops.len();
                new_ops.push(LinearOp::Add(key.0, key.1));
                cse_add.insert(key, id);
                id
            }
        };

        let register_sub = |a: usize, b: usize, new_ops: &mut Vec<LinearOp>, cse_sub: &mut HashMap<(usize, usize), (usize, bool)>| -> (usize, bool) {
            let (key, flipped) = if a <= b { ((a, b), false) } else { ((b, a), true) };
            if let Some(&(existing, ex_flip)) = cse_sub.get(&key) {
                (existing, flipped != ex_flip)
            } else {
                let id = n_in + new_ops.len();
                new_ops.push(LinearOp::Sub(a, b));
                cse_sub.insert(key, (id, flipped));
                (id, false)
            }
        };

        let register_scale = |a: usize, c: BigRat, new_ops: &mut Vec<LinearOp>, cse_scale: &mut HashMap<(usize, BigRat), usize>| -> usize {
            if let Some(&existing) = cse_scale.get(&(a, c.clone())) {
                existing
            } else {
                let id = n_in + new_ops.len();
                new_ops.push(LinearOp::Scale(a, c.clone()));
                cse_scale.insert((a, c), id);
                id
            }
        };

        // Helper: look up the definition of a new signal if it is an internal gate.
        let def_of = |sig: usize, ops: &[LinearOp]| -> Option<LinearOp> {
            if sig >= n_in {
                ops.get(sig - n_in).cloned()
            } else {
                None
            }
        };

        for (g, op) in self.ops.iter().enumerate() {
            let old_sig = n_in + g;
            let resolved: Option<(usize, BigRat)> = match op {
                LinearOp::Neg(a) => match &map[*a] {
                    None => None,
                    Some((sa, ca)) => {
                        if self.ring == RingKind::F2 {
                            Some((*sa, BigRat::one()))
                        } else {
                            Some((*sa, ca.neg()))
                        }
                    }
                },
                LinearOp::Scale(a, c) => match &map[*a] {
                    None => None,
                    Some((_, _)) if c.is_zero() => None,
                    Some((sa, ca)) => {
                        let prod = ca.mul(c);
                        if self.ring == RingKind::F2 {
                            let odd = prod.to_mod_p(2).unwrap_or(0) == 1;
                            if odd {
                                Some((*sa, BigRat::one()))
                            } else {
                                None
                            }
                        } else {
                            Some((*sa, prod))
                        }
                    }
                },
                LinearOp::Add(a, b) | LinearOp::Sub(a, b) => {
                    let is_sub = matches!(op, LinearOp::Sub(_, _));
                    match (&map[*a], &map[*b]) {
                        (None, None) => None,
                        (Some((sa, ca)), None) => Some((*sa, ca.clone())),
                        (None, Some((sb, cb))) => {
                            let sc = if is_sub && self.ring != RingKind::F2 {
                                cb.neg()
                            } else {
                                cb.clone()
                            };
                            Some((*sb, sc))
                        }
                        (Some((sa, ca)), Some((sb, cb))) => {
                            let eff_cb = if is_sub && self.ring != RingKind::F2 {
                                cb.neg()
                            } else {
                                cb.clone()
                            };
                            if sa == sb {
                                let sum = ca.add(&eff_cb);
                                if sum.is_zero() {
                                    None
                                } else if self.ring == RingKind::F2 {
                                    if sum.to_mod_p(2).unwrap_or(0) == 1 {
                                        Some((*sa, BigRat::one()))
                                    } else {
                                        None
                                    }
                                } else {
                                    Some((*sa, sum))
                                }
                            } else if ca == &eff_cb {
                                // Factor common scale out: c*sa + c*sb = c*(sa + sb)
                                if let Some(res) = try_cancel_add(*sa, *sb, &def_of, &new_ops) {
                                    Some((res.0, res.1.mul(ca)))
                                } else {
                                    let id = register_add(*sa, *sb, &mut new_ops, &mut cse_add);
                                    Some((id, ca.clone()))
                                }
                            } else if ca == &eff_cb.neg() {
                                // Factor common scale out: c*sa - c*sb = c*(sa - sb)
                                if self.ring == RingKind::F2 {
                                    let id = register_add(*sa, *sb, &mut new_ops, &mut cse_add);
                                    Some((id, BigRat::one()))
                                } else if let Some(res) = try_cancel_sub(*sa, *sb, &def_of, &new_ops) {
                                    Some((res.0, res.1.mul(ca)))
                                } else {
                                    let (id, flip) = register_sub(*sa, *sb, &mut new_ops, &mut cse_sub);
                                    Some((id, if flip { ca.neg() } else { ca.clone() }))
                                }
                            } else {
                                // Materialize positive scales, keep sign on the binary op.
                                let pa = if ca.is_unit() {
                                    *sa
                                } else {
                                    register_scale(*sa, ca.abs(), &mut new_ops, &mut cse_scale)
                                };
                                let pb = if eff_cb.is_unit() {
                                    *sb
                                } else {
                                    register_scale(*sb, eff_cb.abs(), &mut new_ops, &mut cse_scale)
                                };
                                match (ca.neg, eff_cb.neg) {
                                    (false, false) => {
                                        let id = register_add(pa, pb, &mut new_ops, &mut cse_add);
                                        Some((id, BigRat::one()))
                                    }
                                    (false, true) => {
                                        let (id, flip) = register_sub(pa, pb, &mut new_ops, &mut cse_sub);
                                        Some((id, if flip { BigRat::one().neg() } else { BigRat::one() }))
                                    }
                                    (true, false) => {
                                        let (id, flip) = register_sub(pb, pa, &mut new_ops, &mut cse_sub);
                                        Some((id, if flip { BigRat::one().neg() } else { BigRat::one() }))
                                    }
                                    (true, true) => {
                                        let id = register_add(pa, pb, &mut new_ops, &mut cse_add);
                                        Some((id, BigRat::one().neg()))
                                    }
                                }
                            }
                        }
                    }
                }
            };
            map[old_sig] = resolved;
        }

        let new_outputs = self
            .outputs
            .iter()
            .map(|o| {
                o.as_ref().and_then(|(s, c)| {
                    map[*s].as_ref().and_then(|(ns, nc)| {
                        let prod = nc.mul(c);
                        if prod.is_zero() {
                            None
                        } else if self.ring == RingKind::F2 {
                            Some((*ns, BigRat::one()))
                        } else {
                            Some((*ns, prod))
                        }
                    })
                })
            })
            .collect();

        Circuit {
            n_in,
            ring: self.ring,
            ops: new_ops,
            outputs: new_outputs,
        }
        .prune()
    }

    /// Factor identical internal scale/shift outputs when two signals with the same scale
    /// are combined via `Add`/`Sub`: e.g. `s*x + s*y` -> `s*(x + y)` saves 1 shift/scaling.
    /// (Because `peephole_once` already keeps scales lazily attached to `(sig, scale)`,
    /// any common scale created by the solver or `from_slp_text` is automatically hoisted!)
    fn hoist_shared_scales(&self) -> Self {
        if self.ring == RingKind::F2 {
            return self.clone();
        }
        let n_in = self.n_in;
        // Count how many times each exact non-unit output scale appears on distinct signals
        // and materialize them only once per `(sig, abs(scale))`.
        let mut cur = self.clone();
        // Also collapse single-use `Scale(a, c)` feeding exclusively into outputs with the same factor
        // — which `peephole_once` already tracks via lazy scales!
        let mut uses = vec![0usize; n_in + cur.ops.len()];
        for op in &cur.ops {
            let (a, b) = op.inputs();
            uses[a] += 1;
            if let Some(bv) = b {
                uses[bv] += 1;
            }
        }
        for (s, _) in cur.outputs.iter().flatten() {
            uses[*s] += 1;
        }
        // Rewrite `Scale(Add(x, y), c)` -> already optimal; check `Add(Scale(x, c), Scale(y, c))`.
        let mut changed = false;
        let ops_snap = cur.ops.clone();
        for g in 0..cur.ops.len() {
            let (a, b, is_sub) = match ops_snap[g] {
                LinearOp::Add(a, b) => (a, b, false),
                LinearOp::Sub(a, b) => (a, b, true),
                _ => continue,
            };
            if a >= n_in && b >= n_in
                && let (LinearOp::Scale(xa, ca), LinearOp::Scale(xb, cb)) =
                    (&ops_snap[a - n_in], &ops_snap[b - n_in])
                && ca == cb
                && !ca.is_unit()
                && uses[a] == 1
                && uses[b] == 1
            {
                let inner_id = n_in + cur.ops.len();
                cur.ops.push(if is_sub {
                    LinearOp::Sub(*xa, *xb)
                } else {
                    LinearOp::Add(*xa, *xb)
                });
                cur.ops[g] = LinearOp::Scale(inner_id, ca.clone());
                changed = true;
            }
        }
        if changed { cur.prune() } else { cur }
    }

    /// Zero-unary-negation sign propagation & WalkSAT-style sign-parity pass.
    ///
    /// Flips subtraction operands (`a - b` -> `b - a`) and pushes negative polarities
    /// backward to eliminate explicit unary negations (`-x`) at zero addition cost.
    /// When `allow_row_sign` is true, output rows may absorb a sign flip freely.
    pub fn eliminate_unary_negs(&self, allow_row_sign: bool, seed: u64) -> Self {
        let pruned = self.prune();
        if pruned.ring == RingKind::F2 {
            return pruned;
        }
        let n_in = pruned.n_in;
        let n_ops = pruned.ops.len();
        if n_ops == 0 {
            return pruned;
        }

        // First: deterministic greedy flip of subtraction gates that only have negative outputs.
        let mut ops = pruned.ops.clone();
        let mut outputs = pruned.outputs.clone();

        let count_uneg = |ops: &[LinearOp], outputs: &[Option<(usize, BigRat)>]| -> usize {
            let mut u = 0usize;
            for op in ops {
                match op {
                    LinearOp::Neg(_) => u += 1,
                    LinearOp::Scale(_, c) if c.neg => u += 1,
                    _ => {}
                }
            }
            if !allow_row_sign {
                for (_, c) in outputs.iter().flatten() {
                    if c.neg {
                        u += 1;
                    }
                }
            }
            u
        };

        // Helper: apply sign vector `flip[g] in {false, true}` representing whether gate g computes -val(g).
        let apply_flips = |base_ops: &[LinearOp],
                           base_outs: &[Option<(usize, BigRat)>],
                           flip: &[bool]|
         -> (Vec<LinearOp>, Vec<Option<(usize, BigRat)>>) {
            let mut nops = Vec::with_capacity(base_ops.len());
            let is_flipped = |sig: usize| -> bool {
                sig >= n_in && flip[sig - n_in]
            };
            for (g, op) in base_ops.iter().enumerate() {
                let fg = flip[g];
                let mapped = match op {
                    LinearOp::Add(a, b) => {
                        let fa = is_flipped(*a) ^ fg;
                        let fb = is_flipped(*b) ^ fg;
                        match (fa, fb) {
                            (false, false) => LinearOp::Add(*a, *b),
                            (false, true) => LinearOp::Sub(*a, *b),
                            (true, false) => LinearOp::Sub(*b, *a),
                            (true, true) => {
                                // -(a + b) -> must keep Neg (counted as uneg)
                                LinearOp::Neg(n_in + g) // placeholder replaced below
                            }
                        }
                    }
                    LinearOp::Sub(a, b) => {
                        let fa = is_flipped(*a) ^ fg;
                        let fb = (!is_flipped(*b)) ^ fg;
                        match (fa, fb) {
                            (false, false) => LinearOp::Add(*a, *b),
                            (false, true) => LinearOp::Sub(*a, *b),
                            (true, false) => LinearOp::Sub(*b, *a),
                            (true, true) => LinearOp::Neg(n_in + g),
                        }
                    }
                    LinearOp::Neg(a) => {
                        let fa = (!is_flipped(*a)) ^ fg;
                        if fa { LinearOp::Neg(*a) } else { LinearOp::Scale(*a, BigRat::one()) }
                    }
                    LinearOp::Scale(a, c) => {
                        let fa = is_flipped(*a) ^ fg;
                        LinearOp::Scale(*a, if fa { c.neg() } else { c.clone() })
                    }
                };
                nops.push(mapped);
            }
            let nouts = base_outs
                .iter()
                .map(|o| {
                    o.as_ref().map(|(s, c)| {
                        (*s, if is_flipped(*s) { c.neg() } else { c.clone() })
                    })
                })
                .collect();
            (nops, nouts)
        };

        // Score a flip assignment (number of forced unary negations on gates and outputs).
        let score_flip = |flip: &[bool]| -> usize {
            let is_flipped = |sig: usize| -> bool { sig >= n_in && flip[sig - n_in] };
            let mut bad = 0usize;
            for (g, op) in ops.iter().enumerate() {
                let fg = flip[g];
                match op {
                    LinearOp::Add(a, b) => {
                        if (is_flipped(*a) ^ fg) && (is_flipped(*b) ^ fg) {
                            bad += 1;
                        }
                    }
                    LinearOp::Sub(a, b) => {
                        if (is_flipped(*a) ^ fg) && ((!is_flipped(*b)) ^ fg) {
                            bad += 1;
                        }
                    }
                    LinearOp::Neg(a) => {
                        if (!is_flipped(*a)) ^ fg {
                            bad += 1;
                        }
                    }
                    LinearOp::Scale(a, c) => {
                        let neg_now = c.neg ^ is_flipped(*a) ^ fg;
                        if neg_now {
                            bad += 1;
                        }
                    }
                }
            }
            if !allow_row_sign {
                for (s, c) in outputs.iter().flatten() {
                    if c.neg ^ is_flipped(*s) {
                        bad += 1;
                    }
                }
            }
            bad
        };

        let init_uneg = count_uneg(&ops, &outputs);
        if init_uneg == 0 {
            return pruned;
        }

        // Fast WalkSAT over gate polarities (only internal gates can flip; inputs are fixed).
        let mut best_flip = vec![false; n_ops];
        let mut best_score = score_flip(&best_flip);
        let mut flip = vec![false; n_ops];
        let mut rng = Rng::from_seed(seed);

        let max_restarts = if best_score > 0 { 8 } else { 0 };
        for restart in 0..max_restarts {
            if best_score == 0 {
                break;
            }
            for f in &mut flip {
                *f = if restart == 0 { false } else { rng.gen_bool(0.5) };
            }
            let mut cur_score = score_flip(&flip);
            if cur_score < best_score {
                best_score = cur_score;
                best_flip.copy_from_slice(&flip);
            }
            let mut bad_gates: Vec<usize> = Vec::with_capacity(n_ops);
            for _step in 0..(n_ops * 8).clamp(64, 1024) {
                if cur_score == 0 {
                    break;
                }
                bad_gates.clear();
                let is_flipped = |sig: usize| -> bool { sig >= n_in && flip[sig - n_in] };
                for (g, op) in ops.iter().enumerate() {
                    let fg = flip[g];
                    let is_bad = match op {
                        LinearOp::Add(a, b) => (is_flipped(*a) ^ fg) && (is_flipped(*b) ^ fg),
                        LinearOp::Sub(a, b) => (is_flipped(*a) ^ fg) && ((!is_flipped(*b)) ^ fg),
                        LinearOp::Neg(a) => (!is_flipped(*a)) ^ fg,
                        LinearOp::Scale(a, c) => c.neg ^ is_flipped(*a) ^ fg,
                    };
                    if is_bad {
                        bad_gates.push(g);
                    }
                }
                if !allow_row_sign {
                    for (s, c) in outputs.iter().flatten() {
                        if *s >= n_in && (c.neg ^ is_flipped(*s)) {
                            bad_gates.push(*s - n_in);
                        }
                    }
                }
                if bad_gates.is_empty() {
                    break;
                }
                let target_g = bad_gates[rng.gen_range_usize(bad_gates.len())];
                let mut candidates = vec![target_g];
                let (a, b) = ops[target_g].inputs();
                if a >= n_in {
                    candidates.push(a - n_in);
                }
                if let Some(bv) = b
                    && bv >= n_in
                {
                    candidates.push(bv - n_in);
                }
                let pick = if rng.gen_bool(0.3) {
                    candidates[rng.gen_range_usize(candidates.len())]
                } else {
                    let mut bg = candidates[0];
                    let mut bs = usize::MAX;
                    for &cg in &candidates {
                        flip[cg] = !flip[cg];
                        let sc = score_flip(&flip);
                        flip[cg] = !flip[cg];
                        if sc < bs {
                            bs = sc;
                            bg = cg;
                        }
                    }
                    bg
                };
                flip[pick] = !flip[pick];
                cur_score = score_flip(&flip);
                if cur_score < best_score {
                    best_score = cur_score;
                    best_flip.copy_from_slice(&flip);
                }
            }
        }

        if best_score < score_flip(&vec![false; n_ops]) {
            let (nops, nouts) = apply_flips(&ops, &outputs, &best_flip);
            // If any placeholder Neg(n_in + g) appeared, keep original circuit.
            let has_placeholder = nops
                .iter()
                .enumerate()
                .any(|(g, op)| matches!(op, LinearOp::Neg(x) if *x == n_in + g));
            if !has_placeholder {
                ops = nops;
                outputs = nouts;
            }
        }

        // Also handle direct single-output subtraction flips deterministically.
        let mut out_only_neg = vec![0u8; ops.len()];
        let mut internal_use = vec![false; ops.len()];
        for op in &ops {
            let (a, b) = op.inputs();
            if a >= n_in {
                internal_use[a - n_in] = true;
            }
            if let Some(bv) = b
                && bv >= n_in
            {
                internal_use[bv - n_in] = true;
            }
        }
        for (s, c) in outputs.iter().flatten() {
            if *s >= n_in {
                out_only_neg[*s - n_in] |= if c.neg { 2 } else { 1 };
            }
        }
        let mut flipped_out = vec![false; ops.len()];
        for g in 0..ops.len() {
            if !internal_use[g] && out_only_neg[g] == 2
                && let LinearOp::Sub(a, b) = ops[g]
            {
                ops[g] = LinearOp::Sub(b, a);
                flipped_out[g] = true;
            }
        }
        for (s, c) in outputs.iter_mut().flatten() {
            if *s >= n_in && flipped_out[*s - n_in] {
                *c = c.neg();
            }
        }

        // Absorb Scale(a, 1) introduced by Neg elimination.
        let mut cand = Circuit { n_in, ring: pruned.ring, ops, outputs }.peephole_once();
        if allow_row_sign {
            for (_, c) in cand.outputs.iter_mut().flatten() {
                if c.neg {
                    *c = c.neg();
                }
            }
        }
        if cand.stats().unary_neg < init_uneg {
            cand
        } else {
            // Still strip output signs if allow_row_sign is enabled.
            if allow_row_sign {
                let mut p = pruned;
                for (_, c) in p.outputs.iter_mut().flatten() {
                    if c.neg {
                        *c = c.neg();
                    }
                }
                p
            } else {
                pruned
            }
        }
    }

    /// Emit valid PLinOpt `.slp` text with optional register/temporary compaction
    /// (minimizing the peak number of live temporary registers `t0..t{k-1}`).
    pub fn to_slp_string(&self, compact_regs: bool) -> String {
        let pruned = self.prune();
        let n_in = pruned.n_in;
        let n_ops = pruned.ops.len();
        let total = n_in + n_ops;

        // Compute last use of each internal gate for register compaction.
        let mut last_use = vec![0usize; total];
        for (g, op) in pruned.ops.iter().enumerate() {
            let (a, b) = op.inputs();
            if a >= n_in {
                last_use[a] = last_use[a].max(g);
            }
            if let Some(bv) = b
                && bv >= n_in
            {
                last_use[bv] = last_use[bv].max(g);
            }
        }
        for (s, _) in pruned.outputs.iter().flatten() {
            if *s >= n_in {
                last_use[*s] = usize::MAX;
            }
        }

        // Outputs directly named `o{k}` when unit scale and first output referencing that gate.
        let mut out_name_for_sig: HashMap<usize, usize> = HashMap::new();
        for (oi, out) in pruned.outputs.iter().enumerate() {
            if let Some((sig, sc)) = out
                && *sig >= n_in
                && sc.is_one()
                && !out_name_for_sig.contains_key(sig)
            {
                out_name_for_sig.insert(*sig, oi);
            }
        }

        let mut names: Vec<String> = (0..n_in).map(|i| format!("i{i}")).collect();
        names.resize(total, String::new());
        let mut free_regs: Vec<usize> = Vec::new();
        let mut reg_of: Vec<Option<usize>> = vec![None; total];
        let mut next_reg = 0usize;
        let mut lines: Vec<String> = Vec::with_capacity(n_ops + pruned.outputs.len());

        for (g, op) in pruned.ops.iter().enumerate() {
            let sig = n_in + g;
            let (a, b) = op.inputs();
            let lhs = if let Some(&oi) = out_name_for_sig.get(&sig) {
                format!("o{oi}")
            } else if compact_regs {
                let r = if let Some(reused) = free_regs.pop() {
                    reused
                } else {
                    let r = next_reg;
                    next_reg += 1;
                    r
                };
                reg_of[sig] = Some(r);
                format!("t{r}")
            } else {
                format!("t{g}")
            };

            let line = match op {
                LinearOp::Add(a, b) => format!("{lhs}:={}+{};", names[*a], names[*b]),
                LinearOp::Sub(a, b) => format!("{lhs}:={}-{};", names[*a], names[*b]),
                LinearOp::Neg(a) => format!("{lhs}:=-{};", names[*a]),
                LinearOp::Scale(a, c) => format_scaled_assign(&lhs, &names[*a], c),
            };
            lines.push(line);

            // Free any input temporary whose last use is this gate.
            if compact_regs {
                for src in [Some(a), b].into_iter().flatten() {
                    if src >= n_in && last_use[src] == g && !out_name_for_sig.contains_key(&src)
                        && let Some(r) = reg_of[src].take()
                    {
                        free_regs.push(r);
                    }
                }
            }
            names[sig] = lhs;
        }

        for (oi, out) in pruned.outputs.iter().enumerate() {
            let Some((sig, sc)) = out else { continue };
            if sc.is_one() && out_name_for_sig.get(sig) == Some(&oi) {
                continue;
            }
            let src = &names[*sig];
            if sc.is_one() {
                lines.push(format!("o{oi}:={src};"));
            } else {
                lines.push(format_scaled_assign(&format!("o{oi}"), src, sc));
            }
        }
        lines.join("\n") + "\n"
    }

    /// Count peak live temporary registers when emitted with `compact_regs`.
    pub fn peak_live_temps(&self, compact_regs: bool) -> usize {
        let pruned = self.prune();
        let n_in = pruned.n_in;
        if !compact_regs {
            return pruned.ops.len();
        }
        let mut last_use = vec![0usize; n_in + pruned.ops.len()];
        for (g, op) in pruned.ops.iter().enumerate() {
            let (a, b) = op.inputs();
            if a >= n_in {
                last_use[a] = last_use[a].max(g);
            }
            if let Some(bv) = b
                && bv >= n_in
            {
                last_use[bv] = last_use[bv].max(g);
            }
        }
        for (s, _) in pruned.outputs.iter().flatten() {
            if *s >= n_in {
                last_use[*s] = usize::MAX;
            }
        }
        let mut out_set: HashSet<usize> = HashSet::new();
        for (sig, sc) in pruned.outputs.iter().flatten() {
            if *sig >= n_in && sc.is_one() {
                out_set.insert(*sig);
            }
        }
        let mut live = 0usize;
        let mut peak = 0usize;
        for (g, op) in pruned.ops.iter().enumerate() {
            let sig = n_in + g;
            if !out_set.contains(&sig) {
                live += 1;
                peak = peak.max(live);
            }
            let (a, b) = op.inputs();
            for src in [Some(a), b].into_iter().flatten() {
                if src >= n_in && last_use[src] == g && !out_set.contains(&src) {
                    live = live.saturating_sub(1);
                }
            }
        }
        peak
    }
}

fn try_cancel_add(
    a: usize,
    b: usize,
    def_of: &dyn Fn(usize, &[LinearOp]) -> Option<LinearOp>,
    ops: &[LinearOp],
) -> Option<(usize, BigRat)> {
    // (x - b) + b -> x
    if let Some(LinearOp::Sub(x, y)) = def_of(a, ops) {
        if y == b {
            return Some((x, BigRat::one()));
        }
    }
    // a + (x - a) -> x
    if let Some(LinearOp::Sub(x, y)) = def_of(b, ops) {
        if y == a {
            return Some((x, BigRat::one()));
        }
    }
    None
}

fn try_cancel_sub(
    a: usize,
    b: usize,
    def_of: &dyn Fn(usize, &[LinearOp]) -> Option<LinearOp>,
    ops: &[LinearOp],
) -> Option<(usize, BigRat)> {
    // (x + b) - b -> x, (b + x) - b -> x
    if let Some(LinearOp::Add(x, y)) = def_of(a, ops) {
        if y == b {
            return Some((x, BigRat::one()));
        }
        if x == b {
            return Some((y, BigRat::one()));
        }
    }
    // a - (a + y) -> -y, a - (x + a) -> -x
    if let Some(LinearOp::Add(x, y)) = def_of(b, ops) {
        if x == a {
            return Some((y, BigRat::one().neg()));
        }
        if y == a {
            return Some((x, BigRat::one().neg()));
        }
    }
    // (a_x - y) - a_x -> -y
    if let Some(LinearOp::Sub(x, y)) = def_of(a, ops)
        && x == b
    {
        return Some((y, BigRat::one().neg()));
    }
    // a - (a - y) -> y
    if let Some(LinearOp::Sub(x, y)) = def_of(b, ops)
        && x == a
    {
        return Some((y, BigRat::one()));
    }
    None
}

fn format_scaled_assign(lhs: &str, src: &str, c: &BigRat) -> String {
    let sgn = if c.neg { "-" } else { "" };
    if c.num.is_one() && c.den.is_one() {
        format!("{lhs}:={sgn}{src};")
    } else if c.den.is_one() {
        // Variable first for strict PLinOpt SLPchecker compatibility (`src*k`).
        format!("{lhs}:={sgn}{src}*{};", c.num.to_decimal())
    } else if c.num.is_one() {
        format!("{lhs}:={sgn}{src}/{};", c.den.to_decimal())
    } else {
        format!("{lhs}:={sgn}{src}*{}/{};", c.num.to_decimal(), c.den.to_decimal())
    }
}

/// Fast specialized `F_2` linear XOR circuit.
#[derive(Clone, Debug)]
pub struct F2Circuit {
    pub n_in: usize,
    pub gates: Vec<(usize, usize)>,
    pub outputs: Vec<Option<usize>>,
}

impl F2Circuit {
    pub fn prune(&self) -> Self {
        let total = self.n_in + self.gates.len();
        let mut live = vec![false; total];
        let mut stack = Vec::new();
        for &out in &self.outputs {
            if let Some(s) = out
                && s >= self.n_in
                && !live[s]
            {
                live[s] = true;
                stack.push(s);
            }
        }
        while let Some(s) = stack.pop() {
            let (a, b) = self.gates[s - self.n_in];
            if a >= self.n_in && !live[a] {
                live[a] = true;
                stack.push(a);
            }
            if b >= self.n_in && !live[b] {
                live[b] = true;
                stack.push(b);
            }
        }
        let mut remap = vec![usize::MAX; total];
        for (i, slot) in remap.iter_mut().enumerate().take(self.n_in) {
            *slot = i;
        }
        let mut new_gates = Vec::new();
        for (g, &(a, b)) in self.gates.iter().enumerate() {
            let sig = self.n_in + g;
            if live[sig] {
                remap[sig] = self.n_in + new_gates.len();
                new_gates.push((remap[a], remap[b]));
            }
        }
        let new_outputs = self.outputs.iter().map(|o| o.map(|s| remap[s])).collect();
        Self { n_in: self.n_in, gates: new_gates, outputs: new_outputs }
    }

    #[inline]
    pub fn gate_count(&self) -> usize {
        self.gates.len()
    }

    pub fn to_circuit(&self) -> Circuit {
        let ops = self
            .gates
            .iter()
            .map(|&(a, b)| LinearOp::Add(a, b))
            .collect();
        let outputs = self
            .outputs
            .iter()
            .map(|o| o.map(|s| (s, BigRat::one())))
            .collect();
        Circuit { n_in: self.n_in, ring: RingKind::F2, ops, outputs }
    }

    pub fn to_slp_string(&self) -> String {
        self.to_slp_string_compact(false)
    }

    pub fn to_slp_string_compact(&self, compact: bool) -> String {
        if compact {
            return self.to_circuit().to_slp_string(true);
        }
        let mut sig_is_out: HashMap<usize, Vec<usize>> = HashMap::new();
        for (r, &o) in self.outputs.iter().enumerate() {
            if let Some(s) = o {
                sig_is_out.entry(s).or_default().push(r);
            }
        }
        let mut names: Vec<String> = (0..self.n_in).map(|i| format!("i{i}")).collect();
        let mut lines = Vec::with_capacity(self.gates.len() + self.outputs.len());
        let mut out_written = vec![false; self.outputs.len()];
        for (g, &(a, b)) in self.gates.iter().enumerate() {
            let sig = self.n_in + g;
            let name = if let Some(outs) = sig_is_out.get(&sig) {
                let n = format!("o{}", outs[0]);
                out_written[outs[0]] = true;
                n
            } else {
                format!("x{g}")
            };
            lines.push(format!("{name}:={}+{};", names[a], names[b]));
            names.push(name);
        }
        for (r, &o) in self.outputs.iter().enumerate() {
            if out_written[r] {
                continue;
            }
            if let Some(s) = o {
                lines.push(format!("o{r}:={};", names[s]));
            }
        }
        lines.join("\n") + "\n"
    }

    /// Exact Tellegen transposition into a PLinOpt `.slp` computing `M^T`.
    pub fn transpose_to_slp(&self) -> String {
        let n_in = self.n_in;
        let n_gates = self.gates.len();
        let total = n_in + n_gates;

        let mut terms: Vec<Vec<String>> = vec![Vec::new(); total];
        for (r, &o) in self.outputs.iter().enumerate() {
            if let Some(s) = o {
                terms[s].push(format!("i{r}"));
            }
        }
        let mut lines = Vec::new();
        for g in (0..n_gates).rev() {
            let sig = n_in + g;
            let ts = std::mem::take(&mut terms[sig]);
            if ts.is_empty() {
                continue;
            }
            let var = if ts.len() == 1 {
                ts[0].clone()
            } else {
                let name = format!("y{g}");
                lines.push(format!("{name}:={};", ts.join("+")));
                name
            };
            let (a, b) = self.gates[g];
            terms[a].push(var.clone());
            terms[b].push(var);
        }
        for (i, ts) in terms.into_iter().take(n_in).enumerate() {
            if !ts.is_empty() {
                lines.push(format!("o{i}:={};", ts.join("+")));
            }
        }
        lines.join("\n") + "\n"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{SmsMatrix, verify_slp_text};

    #[test]
    fn tellegen_transpose_exact_q_with_scales() {
        let mat = SmsMatrix::parse("2 3 Q\n1 1 1/2\n1 2 -1/2\n2 1 1/3\n2 2 1/3\n2 3 -1/3\n0 0 0\n").unwrap();
        let slp = "t0:=i0-i1;\no0:=t0/2;\nt1:=i0+i1;\nt2:=t1-i2;\no1:=t2/3;\n";
        let circ = Circuit::from_slp_text(slp, 3, 2, RingKind::Q).unwrap();
        let dual = circ.transpose();
        let dual_slp = dual.to_slp_string(true);
        let st = verify_slp_text(&dual_slp, &mat.transpose(), RingKind::Q).unwrap();
        assert_eq!(st.total(), dual.stats().total());
    }

    #[test]
    fn peephole_and_hoist_scales() {
        let mat = SmsMatrix::parse("2 3 Q\n1 1 1/2\n1 2 1/2\n2 1 1/2\n2 3 -1/2\n0 0 0\n").unwrap();
        // Unoptimized: redundant cancellation + duplicated /2 shifts
        let slp = "t0:=i0+i1;\nt1:=t0+i2;\nt2:=t1-i2;\no0:=t2/2;\nt3:=i0/2;\nt4:=i2/2;\no1:=t3-t4;\n";
        let circ = Circuit::from_slp_text(slp, 3, 2, RingKind::Q).unwrap();
        let opt = circ.optimize_peephole();
        let st = verify_slp_text(&opt.to_slp_string(true), &mat, RingKind::Q).unwrap();
        assert!(st.add_sub <= 2, "got {st:?}");
        assert!(st.shifts <= 2, "got {st:?}");
    }

    #[test]
    fn zero_uneg_elimination() {
        let mat = SmsMatrix::parse("1 2 Z\n1 1 -1\n1 2 1\n0 0 0\n").unwrap();
        let slp = "t0:=i0-i1;\no0:=-t0;\n";
        let circ = Circuit::from_slp_text(slp, 2, 1, RingKind::Z).unwrap();
        let opt = circ.eliminate_unary_negs(false, 7);
        let st = verify_slp_text(&opt.to_slp_string(true), &mat, RingKind::Z).unwrap();
        assert_eq!(st.unary_neg, 0);
        assert_eq!(st.add_sub, 1);
    }

    #[test]
    fn register_compaction_reduces_live_names() {
        let mat = SmsMatrix::parse("2 4 F2\n1 1 1\n1 2 1\n1 3 1\n2 1 1\n2 2 1\n2 4 1\n0 0 0\n").unwrap();
        let slp = "t0:=i0+i1;\nt1:=t0+i2;\no0:=t1;\nt2:=t0+i3;\no1:=t2;\n";
        let circ = Circuit::from_slp_text(slp, 4, 2, RingKind::F2).unwrap();
        let peak = circ.peak_live_temps(true);
        assert!(peak <= 2, "expected <= 2 live temps, got {peak}");
        verify_slp_text(&circ.to_slp_string(true), &mat, RingKind::F2).unwrap();
    }
}
