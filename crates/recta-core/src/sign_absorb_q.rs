//! Exact SSA sign-transfer / unary-negation absorption pass for 6-file `Q`/`Z`
//! CoB bundles (`L = ALT_L * CoB_L`, `R = ALT_R * CoB_R`, `P = CoB_P * ALT_P`).
//!
//! Exploits two exact, zero-cost bilinear tensor symmetries:
//! 1. **Basis-coordinate transfer (`CoB <-> ALT`)**:
//!    - For `L`/`R`: flipping output `i` of `CoB` and input `i` of `ALT` preserves `ALT * CoB`.
//!    - For `P` (reversed order): flipping output `i` of `ALT_P` and input `i` of `CoB_P`
//!      preserves `CoB_P * ALT_P`.
//! 2. **Product-row transfer (`ALT_L <-> ALT_P`, `ALT_R <-> ALT_P`, `ALT_L <-> ALT_R`)**:
//!    - Flipping product `r` simultaneously in any two of `(ALT_L row r, ALT_R row r, ALT_P col r)`
//!      leaves `sum_r u_r (x) v_r (x) w_r` identically invariant.
//!
//! Every SLP is first lowered into an explicit SSA DAG so reused temporary
//! register names (`t0`, `t1`, ...) are never aliased or corrupted during sign
//! propagation. Every accepted bundle is certified by exact `verify_bundle`
//! Brent `Q` verification.

use crate::algebra::RingKind;
use crate::bundle::{eval_slp_to_matrix, verify_bundle};
use crate::format::{Expr, SlpStats, SmsMatrix, parse_slp_statements, write_atomic_text};
use crate::sat_lns::{NodusBackend, SatBackend, SatResult};
use crate::synth_q::{OptQConfig, synthesize_matrix};
use crate::topology::PinMode;
use anyhow::{Context, Result, bail};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
enum SsaOp {
    Input,
    Copy(usize),
    Neg(usize),
    Bin { op: char, a: usize, b: usize },
    Scale { src: usize, op: char, rhs: String },
    /// Non-trivial nested expression kept fixed.
    Opaque(Expr),
}

#[derive(Clone, Debug)]
struct SsaNode {
    op: SsaOp,
    /// Optional explicit output index if this node is directly assigned to `o{k}`.
    out_idx: Option<usize>,
}

/// Pure SSA DAG representation of a linear `.slp`.
#[derive(Clone, Debug)]
pub struct SsaSlp {
    pub n_in: usize,
    pub n_out: usize,
    nodes: Vec<SsaNode>,
    /// Final SSA node producing each output `o{0..n_out-1}`.
    out_nodes: Vec<Option<usize>>,
    /// Whether an output index `o{k}` is used internally after assignment.
    /// Wait: because we track SSA node IDs directly, aliasing is impossible; we simply
    /// record the exact SSA node mapped to each `o{k}`!
    out_is_input_passthrough: Vec<bool>,
}

impl SsaSlp {
    pub fn parse(text: &str, expected_in: Option<usize>, expected_out: Option<usize>) -> Result<Self> {
        let stmts = parse_slp_statements(text)?;
        // Determine n_in and n_out from statements if not provided.
        let mut max_in: Option<usize> = None;
        let mut max_out: Option<usize> = None;
        fn scan(e: &Expr, max_in: &mut Option<usize>) {
            match e {
                Expr::Var(s) => {
                    if let Some(rest) = s.strip_prefix('i')
                        && let Ok(k) = rest.parse::<usize>()
                    {
                        *max_in = Some(max_in.map_or(k, |m| m.max(k)));
                    }
                }
                Expr::Const(_) => {}
                Expr::Neg(x) => scan(x, max_in),
                Expr::Bin(_, l, r) => {
                    scan(l, max_in);
                    scan(r, max_in);
                }
            }
        }
        for (lhs, expr) in &stmts {
            scan(expr, &mut max_in);
            if let Some(rest) = lhs.strip_prefix('o')
                && let Ok(k) = rest.parse::<usize>()
            {
                max_out = Some(max_out.map_or(k, |m| m.max(k)));
            }
        }
        let n_in = expected_in.unwrap_or_else(|| max_in.map_or(0, |x| x + 1));
        let n_out = expected_out.unwrap_or_else(|| max_out.map_or(0, |x| x + 1));

        let mut nodes = Vec::with_capacity(n_in + stmts.len());
        let mut env: HashMap<String, usize> = HashMap::new();
        for i in 0..n_in {
            env.insert(format!("i{i}"), i);
            nodes.push(SsaNode {
                op: SsaOp::Input,
                out_idx: None,
            });
        }

        let mut out_nodes: Vec<Option<usize>> = vec![None; n_out];
        let mut out_is_input_passthrough = vec![false; n_out];

        for (lhs, expr) in &stmts {
            let op = match expr {
                Expr::Var(name) => {
                    if let Some(&src) = env.get(name) {
                        SsaOp::Copy(src)
                    } else {
                        SsaOp::Opaque(expr.clone())
                    }
                }
                Expr::Neg(inner) => match inner.as_ref() {
                    Expr::Var(name) => {
                        if let Some(&src) = env.get(name) {
                            SsaOp::Neg(src)
                        } else {
                            SsaOp::Opaque(expr.clone())
                        }
                    }
                    _ => SsaOp::Opaque(expr.clone()),
                },
                Expr::Bin(op @ ('+' | '-'), l, r) => {
                    if let (Expr::Var(ln), Expr::Var(rn)) = (l.as_ref(), r.as_ref())
                        && let (Some(&a), Some(&b)) = (env.get(ln), env.get(rn))
                    {
                        SsaOp::Bin { op: *op, a, b }
                    } else {
                        SsaOp::Opaque(expr.clone())
                    }
                }
                Expr::Bin(op @ ('*' | '/'), l, r)
                    if let (Expr::Var(name), Expr::Const(c)) = (l.as_ref(), r.as_ref())
                        && let Some(&src) = env.get(name)
                        && !c.neg && !c.is_zero() =>
                {
                    SsaOp::Scale { src, op: *op, rhs: c.to_string() }
                }
                _ => SsaOp::Opaque(expr.clone()),
            };
            let out_idx = lhs
                .strip_prefix('o')
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&k| k < n_out);
            let id = nodes.len();
            if let Some(k) = out_idx {
                if matches!(op, SsaOp::Copy(src) if src < n_in) || matches!(op, SsaOp::Neg(src) if src < n_in) {
                    out_is_input_passthrough[k] = true;
                }
                out_nodes[k] = Some(id);
            }
            nodes.push(SsaNode {
                op,
                out_idx,
            });
            env.insert(lhs.clone(), id);
        }

        // Wait: handle any case where an earlier assignment `o{k} := ...` is later overwritten;
        // mark `out_idx = None` for overwritten assignments so only final output nodes are fixed!
        for n in &mut nodes {
            n.out_idx = None;
        }
        for (k, slot) in out_nodes.iter().enumerate() {
            if let Some(id) = *slot {
                nodes[id].out_idx = Some(k);
            }
        }

        Ok(Self {
            n_in,
            n_out,
            nodes,
            out_nodes,
            out_is_input_passthrough,
        })
    }

    #[inline]
    fn node_cost(&self, id: usize, flips: &[u8]) -> (usize, usize) {
        let fx = flips[id];
        match &self.nodes[id].op {
            SsaOp::Input => (0, 0),
            SsaOp::Scale { src, .. } => (1, usize::from(flips[*src] != fx)),
            SsaOp::Copy(src) => {
                if flips[*src] == fx { (0, 0) } else { (0, 1) }
            }
            SsaOp::Neg(src) => {
                if flips[*src] != fx { (0, 0) } else { (0, 1) }
            }
            SsaOp::Bin { op: '+', a, b } => {
                let fa = flips[*a];
                let fb = flips[*b];
                if fa == fb && fa != fx { (1, 1) } else { (1, 0) }
            }
            SsaOp::Bin { op: '-', a, b } => {
                let fa = flips[*a];
                let fb = flips[*b];
                if fa != fb && fa != fx { (1, 1) } else { (1, 0) }
            }
            SsaOp::Bin { .. } => (1, 0),
            SsaOp::Opaque(_) => (1, 0),
        }
    }

    /// Solve optimal internal SSA temp flip bits for fixed boundary `(in_flip, out_flip)`.
    /// Returns `(adds, uneg, flips_vec)`.
    pub fn solve_flips(&self, in_flip: &[u8], out_flip: &[u8]) -> (usize, usize, Vec<u8>) {
        let n = self.nodes.len();
        let mut flips = vec![0u8; n];
        let mut fixed = vec![false; n];
        for i in 0..self.n_in {
            flips[i] = in_flip[i];
            fixed[i] = true;
        }
        for (k, slot) in self.out_nodes.iter().enumerate() {
            if let Some(id) = *slot {
                flips[id] = out_flip[k];
                fixed[id] = true;
            }
        }
        // Any opaque node and its variable operands stay locked at 0 (sound fallback).
        for (id, node) in self.nodes.iter().enumerate() {
            if matches!(node.op, SsaOp::Opaque(_)) {
                fixed[id] = true;
                flips[id] = 0;
            }
        }

        // Propagate Copy/Neg edges touching free nodes into connected components of free nodes.
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (id, node) in self.nodes.iter().enumerate() {
            match node.op {
                SsaOp::Copy(s) | SsaOp::Neg(s) | SsaOp::Scale { src: s, .. } => {
                    adj[id].push(s);
                    adj[s].push(id);
                }
                SsaOp::Bin { a, b, .. } => {
                    adj[id].push(a);
                    adj[a].push(id);
                    adj[id].push(b);
                    adj[b].push(id);
                }
                SsaOp::Input | SsaOp::Opaque(_) => {}
            }
        }

        // Partition free nodes into connected components (through free nodes only).
        let mut visited = vec![false; n];
        let mut comp_id = vec![usize::MAX; n];
        let mut comps: Vec<Vec<usize>> = Vec::new();
        for start in 0..n {
            if fixed[start] || visited[start] {
                continue;
            }
            let cid = comps.len();
            let mut stack = vec![start];
            let mut comp = Vec::new();
            visited[start] = true;
            while let Some(u) = stack.pop() {
                comp_id[u] = cid;
                comp.push(u);
                for &v in &adj[u] {
                    if !fixed[v] && !visited[v] {
                        visited[v] = true;
                        stack.push(v);
                    }
                }
            }
            comps.push(comp);
        }

        // For each component, collect incident nodes (factors) whose cost depends on the component.
        for (cid, comp) in comps.iter().enumerate() {
            let mut factors: Vec<usize> = Vec::new();
            let mut seen_f = vec![false; n];
            for &u in comp {
                if !seen_f[u] && !matches!(self.nodes[u].op, SsaOp::Input | SsaOp::Opaque(_)) {
                    seen_f[u] = true;
                    factors.push(u);
                }
                for &v in &adj[u] {
                    // v is a factor depending on u if u is an operand of v.
                    let depends = match self.nodes[v].op {
                        SsaOp::Copy(s) | SsaOp::Neg(s) | SsaOp::Scale { src: s, .. } => s == u,
                        SsaOp::Bin { a, b, .. } => a == u || b == u,
                        _ => false,
                    };
                    if depends && !seen_f[v] {
                        seen_f[v] = true;
                        factors.push(v);
                    }
                }
            }

            if comp.len() <= 14 {
                // Exact branch-and-bound over all assignments to `comp`.
                let mut best_uneg = usize::MAX;
                let mut best_assign = vec![0u8; comp.len()];
                let mut cur_assign = vec![0u8; comp.len()];
                let mut is_assigned = vec![false; n];
                for i in 0..n {
                    if fixed[i] || comp_id[i] != cid {
                        is_assigned[i] = true;
                    }
                }

                // Precompute factors triggered when node `u` is assigned (all its operands+self assigned).
                let mut pos_in_comp = HashMap::with_capacity(comp.len());
                for (pi, &u) in comp.iter().enumerate() {
                    pos_in_comp.insert(u, pi);
                }
                let mut last_idx_factors: Vec<Vec<usize>> = vec![Vec::new(); comp.len()];
                for &f in &factors {
                    let mut last_p = pos_in_comp.get(&f).copied().unwrap_or(0);
                    match self.nodes[f].op {
                        SsaOp::Copy(s) | SsaOp::Neg(s) | SsaOp::Scale { src: s, .. } => {
                            if let Some(&ps) = pos_in_comp.get(&s) {
                                last_p = last_p.max(ps);
                            }
                        }
                        SsaOp::Bin { a, b, .. } => {
                            if let Some(&pa) = pos_in_comp.get(&a) {
                                last_p = last_p.max(pa);
                            }
                            if let Some(&pb) = pos_in_comp.get(&b) {
                                last_p = last_p.max(pb);
                            }
                        }
                        _ => {}
                    }
                    last_idx_factors[last_p].push(f);
                }

                fn dfs(
                    slp: &SsaSlp,
                    comp: &[usize],
                    last_idx_factors: &[Vec<usize>],
                    depth: usize,
                    cur_uneg: usize,
                    flips: &mut [u8],
                    cur_assign: &mut [u8],
                    best_uneg: &mut usize,
                    best_assign: &mut [u8],
                ) {
                    if cur_uneg >= *best_uneg {
                        return;
                    }
                    if depth == comp.len() {
                        *best_uneg = cur_uneg;
                        best_assign.copy_from_slice(cur_assign);
                        return;
                    }
                    let u = comp[depth];
                    for bit in [0u8, 1u8] {
                        flips[u] = bit;
                        cur_assign[depth] = bit;
                        let mut add_u = 0usize;
                        for &f in &last_idx_factors[depth] {
                            add_u += slp.node_cost(f, flips).1;
                        }
                        dfs(
                            slp,
                            comp,
                            last_idx_factors,
                            depth + 1,
                            cur_uneg + add_u,
                            flips,
                            cur_assign,
                            best_uneg,
                            best_assign,
                        );
                        if *best_uneg == 0 {
                            return;
                        }
                    }
                }

                dfs(
                    self,
                    comp,
                    &last_idx_factors,
                    0,
                    0,
                    &mut flips,
                    &mut cur_assign,
                    &mut best_uneg,
                    &mut best_assign,
                );
                for (pi, &u) in comp.iter().enumerate() {
                    flips[u] = best_assign[pi];
                }
            } else {
                // Greedy coordinate descent + 1-step lookahead for larger components.
                let mut best_c: usize = factors.iter().map(|&f| self.node_cost(f, &flips).1).sum();
                let mut improved = true;
                let mut iters = 0;
                while improved && iters < 8 {
                    improved = false;
                    iters += 1;
                    for &u in comp {
                        flips[u] ^= 1;
                        let nc: usize = factors.iter().map(|&f| self.node_cost(f, &flips).1).sum();
                        if nc < best_c {
                            best_c = nc;
                            improved = true;
                        } else {
                            flips[u] ^= 1;
                        }
                    }
                }
            }
        }

        let mut total_adds = 0usize;
        let mut total_uneg = 0usize;
        for id in self.n_in..n {
            let (a, u) = self.node_cost(id, &flips);
            total_adds += a;
            total_uneg += u;
        }
        (total_adds, total_uneg, flips)
    }

    /// Emit the rewritten `.slp` text for a solved `flips` vector (SSA-safe unique names).
    /// Also folds pure `Copy` nodes cleanly without changing semantics!
    pub fn emit(&self, flips: &[u8]) -> Result<String> {
        let mut names: Vec<String> = vec![String::new(); self.nodes.len()];
        for i in 0..self.n_in {
            names[i] = format!("i{i}");
        }
        let mut next_t = 0usize;
        let mut out = String::new();
        for id in self.n_in..self.nodes.len() {
            let node = &self.nodes[id];
            if let SsaOp::Opaque(ref e) = node.op {
                let lhs = if let Some(k) = node.out_idx {
                    format!("o{k}")
                } else {
                    let t = format!("t{next_t}");
                    next_t += 1;
                    t
                };
                names[id] = lhs.clone();
                writeln!(out, "{lhs}:={};", format_expr(e))?;
                continue;
            }
            let fx = flips[id];
            let lhs = if let Some(k) = node.out_idx {
                format!("o{k}")
            } else {
                // Fold non-output pure Copy when polarity matches!
                if let SsaOp::Copy(s) = node.op
                    && flips[s] == fx
                {
                    names[id] = names[s].clone();
                    continue;
                }
                if let SsaOp::Neg(s) = node.op
                    && flips[s] != fx
                {
                    names[id] = names[s].clone();
                    continue;
                }
                let t = format!("t{next_t}");
                next_t += 1;
                t
            };
            names[id] = lhs.clone();
            match node.op {
                SsaOp::Input => unreachable!(),
                SsaOp::Scale { src, op, ref rhs } => {
                    let sign = if flips[src] == fx { "" } else { "-" };
                    writeln!(out, "{lhs}:={sign}{}{op}({rhs});", names[src])?;
                }
                SsaOp::Copy(s) => {
                    if flips[s] == fx {
                        writeln!(out, "{lhs}:={};", names[s])?;
                    } else {
                        writeln!(out, "{lhs}:=-{};", names[s])?;
                    }
                }
                SsaOp::Neg(s) => {
                    if flips[s] != fx {
                        writeln!(out, "{lhs}:={};", names[s])?;
                    } else {
                        writeln!(out, "{lhs}:=-{};", names[s])?;
                    }
                }
                SsaOp::Bin { op: '+', a, b } => {
                    let fa = flips[a];
                    let fb = flips[b];
                    let an = &names[a];
                    let bn = &names[b];
                    match (fa, fb, fx) {
                        (0, 0, 0) | (1, 1, 1) => writeln!(out, "{lhs}:={an}+{bn};")?,
                        (0, 1, 0) | (1, 0, 1) => writeln!(out, "{lhs}:={an}-{bn};")?,
                        (1, 0, 0) | (0, 1, 1) => writeln!(out, "{lhs}:={bn}-{an};")?,
                        (0, 0, 1) | (1, 1, 0) => writeln!(out, "{lhs}:=-({an}+{bn});")?,
                        _ => unreachable!(),
                    }
                }
                SsaOp::Bin { op: '-', a, b } => {
                    let fa = flips[a];
                    let fb = flips[b];
                    let an = &names[a];
                    let bn = &names[b];
                    match (fa, fb, fx) {
                        (0, 0, 0) | (1, 1, 1) => writeln!(out, "{lhs}:={an}-{bn};")?,
                        (0, 0, 1) | (1, 1, 0) => writeln!(out, "{lhs}:={bn}-{an};")?,
                        (0, 1, 0) | (1, 0, 1) => writeln!(out, "{lhs}:={an}+{bn};")?,
                        (0, 1, 1) | (1, 0, 0) => writeln!(out, "{lhs}:=-({an}+{bn});")?,
                        _ => unreachable!(),
                    }
                }
                SsaOp::Bin { .. } | SsaOp::Opaque(_) => unreachable!(),
            }
        }
        let _ = self.out_is_input_passthrough.len();
        Ok(out)
    }

    /// Return the set of output indices `o{k}` that currently incur a `unary_neg`.
    pub fn uneg_outputs(&self, flips: &[u8]) -> Vec<usize> {
        let mut out = Vec::new();
        for (k, slot) in self.out_nodes.iter().enumerate() {
            if let Some(id) = *slot
                && self.node_cost(id, flips).1 > 0
            {
                out.push(k);
            }
        }
        out
    }

    /// Return all input indices referenced by a node whose output/parent currently has `unary_neg`.
    pub fn uneg_inputs(&self, flips: &[u8]) -> Vec<usize> {
        let mut out = Vec::new();
        let mut seen = vec![false; self.n_in];
        for id in self.n_in..self.nodes.len() {
            if self.node_cost(id, flips).1 == 0 {
                continue;
            }
            match self.nodes[id].op {
                SsaOp::Copy(s) | SsaOp::Neg(s) if s < self.n_in && !seen[s] => {
                    seen[s] = true;
                    out.push(s);
                }
                SsaOp::Bin { a, b, .. } => {
                    if a < self.n_in && !seen[a] {
                        seen[a] = true;
                        out.push(a);
                    }
                    if b < self.n_in && !seen[b] {
                        seen[b] = true;
                        out.push(b);
                    }
                }
                _ => {}
            }
        }
        out
    }
}

fn format_expr(e: &Expr) -> String {
    match e {
        Expr::Var(s) => s.clone(),
        Expr::Const(c) => c.to_string(),
        Expr::Neg(inner) => match inner.as_ref() {
            Expr::Var(_) | Expr::Const(_) => format!("-{}", format_expr(inner)),
            _ => format!("-({})", format_expr(inner)),
        },
        Expr::Bin(op, l, r) => format!("({}{op}{})", format_expr(l), format_expr(r)),
    }
}

#[derive(Clone, Debug)]
pub struct SignAbsorbConfig {
    pub bundle_dir: PathBuf,
    pub out_dir: PathBuf,
    pub dims: (usize, usize, usize),
    pub opt_fallback: bool,
    pub threads: usize,
    pub opt_trials: usize,
    pub seed: u64,
}

#[derive(Clone, Debug)]
pub struct SignAbsorbSummary {
    pub before_core: usize,
    pub before_core_adds: usize,
    pub before_core_uneg: usize,
    pub before_cob: usize,
    pub before_cob_uneg: usize,
    pub after_core: usize,
    pub after_core_adds: usize,
    pub after_core_uneg: usize,
    pub after_cob: usize,
    pub after_cob_uneg: usize,
    pub moves_accepted: usize,
    pub opt_fallback_hits: usize,
    pub leg_stats: [SlpStats; 6],
    pub brent_ok: usize,
    pub brent_total: usize,
}

impl SignAbsorbSummary {
    pub fn before_one_shot(&self) -> usize {
        self.before_core + self.before_cob
    }
    pub fn after_one_shot(&self) -> usize {
        self.after_core + self.after_cob
    }
}

/// Factor index ordering: `[ALT_L, ALT_R, ALT_P, CoB_L, CoB_R, CoB_P]`.
const FACTOR_NAMES: [&str; 6] = ["ALT_L", "ALT_R", "ALT_P", "CoB_L", "CoB_R", "CoB_P"];

fn find_factor_slp(dir: &Path, suffix: &str) -> Result<(PathBuf, Option<PathBuf>)> {
    let target = format!("{suffix}.slp");
    let mut matches = Vec::new();
    for entry in fs::read_dir(dir).with_context(|| format!("read_dir {}", dir.display()))? {
        let p = entry?.path();
        if let Some(name) = p.file_name().and_then(|s| s.to_str())
            && name.ends_with(&target)
        {
            matches.push(p);
        }
    }
    matches.sort();
    let slp = matches
        .into_iter()
        .next()
        .with_context(|| format!("missing *{target} in {}", dir.display()))?;
    let sms = slp.with_extension("sms");
    Ok((slp, sms.is_file().then_some(sms)))
}

#[derive(Clone)]
struct BundleState {
    ssas: [SsaSlp; 6],
    /// Boundary sign flips currently applied relative to the original input SLPs.
    in_flips: [Vec<u8>; 6],
    out_flips: [Vec<u8>; 6],
    /// Cached solved `(adds, uneg, internal_flips)` per factor.
    solved: [(usize, usize, Vec<u8>); 6],
}

impl BundleState {
    fn from_slps(ssas: [SsaSlp; 6]) -> Self {
        let in_flips = std::array::from_fn(|i| vec![0u8; ssas[i].n_in]);
        let out_flips = std::array::from_fn(|i| vec![0u8; ssas[i].n_out]);
        let solved = std::array::from_fn(|i| ssas[i].solve_flips(&in_flips[i], &out_flips[i]));
        Self { ssas, in_flips, out_flips, solved }
    }

    fn score(&self) -> (usize, usize, usize, usize) {
        let core_adds = self.solved[0].0 + self.solved[1].0 + self.solved[2].0;
        let core_uneg = self.solved[0].1 + self.solved[1].1 + self.solved[2].1;
        let cob_adds = self.solved[3].0 + self.solved[4].0 + self.solved[5].0;
        let cob_uneg = self.solved[3].1 + self.solved[4].1 + self.solved[5].1;
        let core_tot = core_adds + core_uneg;
        let cob_tot = cob_adds + cob_uneg;
        // Strictly prefer lower CORE, then lower ONE_SHOT, then lower total uneg, then lower core_uneg.
        (core_tot, core_tot + cob_tot, core_uneg + cob_uneg, core_uneg)
    }

    fn core_totals(&self) -> (usize, usize) {
        (
            self.solved[0].0 + self.solved[1].0 + self.solved[2].0,
            self.solved[0].1 + self.solved[1].1 + self.solved[2].1,
        )
    }

    fn cob_totals(&self) -> (usize, usize) {
        (
            self.solved[3].0 + self.solved[4].0 + self.solved[5].0,
            self.solved[3].1 + self.solved[4].1 + self.solved[5].1,
        )
    }

    fn eval_delta_pair(
        &self,
        f1: usize,
        in1: &[u8],
        out1: &[u8],
        f2: usize,
        in2: &[u8],
        out2: &[u8],
    ) -> ((usize, usize, usize, usize), (usize, usize, Vec<u8>), (usize, usize, Vec<u8>)) {
        let s1 = self.ssas[f1].solve_flips(in1, out1);
        let s2 = self.ssas[f2].solve_flips(in2, out2);
        let mut adds: [usize; 6] = std::array::from_fn(|i| self.solved[i].0);
        let mut uneg: [usize; 6] = std::array::from_fn(|i| self.solved[i].1);
        adds[f1] = s1.0;
        uneg[f1] = s1.1;
        adds[f2] = s2.0;
        uneg[f2] = s2.1;
        let core_tot = adds[0] + adds[1] + adds[2] + uneg[0] + uneg[1] + uneg[2];
        let cob_tot = adds[3] + adds[4] + adds[5] + uneg[3] + uneg[4] + uneg[5];
        let total_uneg = uneg.iter().sum::<usize>();
        let core_uneg = uneg[0] + uneg[1] + uneg[2];
        ((core_tot, core_tot + cob_tot, total_uneg, core_uneg), s1, s2)
    }

    fn commit_pair(
        &mut self,
        f1: usize,
        in1: Vec<u8>,
        out1: Vec<u8>,
        s1: (usize, usize, Vec<u8>),
        f2: usize,
        in2: Vec<u8>,
        out2: Vec<u8>,
        s2: (usize, usize, Vec<u8>),
    ) {
        self.in_flips[f1] = in1;
        self.out_flips[f1] = out1;
        self.solved[f1] = s1;
        self.in_flips[f2] = in2;
        self.out_flips[f2] = out2;
        self.solved[f2] = s2;
    }

    fn try_basis_move(&mut self, leg: usize) -> bool {
        // leg: 0=L (CoB_L out <-> ALT_L in), 1=R (CoB_R out <-> ALT_R in), 2=P (ALT_P out <-> CoB_P in)
        let alt_idx = leg;
        let cob_idx = 3 + leg;
        let d = if leg == 2 {
            self.ssas[alt_idx].n_out
        } else {
            self.ssas[alt_idx].n_in
        };
        let cur_score = self.score();
        let mut best: Option<(usize, (usize, usize, usize, usize), (usize, usize, Vec<u8>), (usize, usize, Vec<u8>))> = None;

        for i in 0..d {
            let mut in_a = self.in_flips[alt_idx].clone();
            let mut out_a = self.out_flips[alt_idx].clone();
            let mut in_c = self.in_flips[cob_idx].clone();
            let mut out_c = self.out_flips[cob_idx].clone();
            if leg == 2 {
                // P = CoB_P * ALT_P: flip output i of ALT_P and input i of CoB_P
                out_a[i] ^= 1;
                in_c[i] ^= 1;
            } else {
                // L/R = ALT * CoB: flip input i of ALT and output i of CoB
                in_a[i] ^= 1;
                out_c[i] ^= 1;
            }
            let (sc, sa, scob) = self.eval_delta_pair(alt_idx, &in_a, &out_a, cob_idx, &in_c, &out_c);
            if sc < cur_score && best.as_ref().is_none_or(|b| sc < b.1) {
                best = Some((i, sc, sa, scob));
            }
        }
        if let Some((i, _, sa, scob)) = best {
            let mut in_a = self.in_flips[alt_idx].clone();
            let mut out_a = self.out_flips[alt_idx].clone();
            let mut in_c = self.in_flips[cob_idx].clone();
            let mut out_c = self.out_flips[cob_idx].clone();
            if leg == 2 {
                out_a[i] ^= 1;
                in_c[i] ^= 1;
            } else {
                in_a[i] ^= 1;
                out_c[i] ^= 1;
            }
            self.commit_pair(alt_idx, in_a, out_a, sa, cob_idx, in_c, out_c, scob);
            true
        } else {
            false
        }
    }

    fn try_product_row_move(&mut self) -> bool {
        let rank = self.ssas[0].n_out;
        let cur_score = self.score();
        // Candidate product rows: any row involved in a unary_neg across ALT_L/R/P, else all rows.
        let mut cands: Vec<usize> = Vec::new();
        let mut seen = vec![false; rank];
        for r in self.ssas[0].uneg_outputs(&self.solved[0].2)
            .into_iter()
            .chain(self.ssas[1].uneg_outputs(&self.solved[1].2))
            .chain(self.ssas[2].uneg_inputs(&self.solved[2].2))
        {
            if r < rank && !seen[r] {
                seen[r] = true;
                cands.push(r);
            }
        }
        if cands.is_empty() {
            return false;
        }

        // Pairs: (L, P), (R, P), (L, R)
        let pairs = [(0usize, 2usize), (1usize, 2usize), (0usize, 1usize)];
        let mut best: Option<((usize, usize), usize, (usize, usize, usize, usize), (usize, usize, Vec<u8>), (usize, usize, Vec<u8>))> = None;

        for &r in &cands {
            for &(f1, f2) in &pairs {
                let mut in1 = self.in_flips[f1].clone();
                let mut out1 = self.out_flips[f1].clone();
                let mut in2 = self.in_flips[f2].clone();
                let mut out2 = self.out_flips[f2].clone();
                if f1 == 2 { in1[r] ^= 1; } else { out1[r] ^= 1; }
                if f2 == 2 { in2[r] ^= 1; } else { out2[r] ^= 1; }
                let (sc, s1, s2) = self.eval_delta_pair(f1, &in1, &out1, f2, &in2, &out2);
                if sc < cur_score && best.as_ref().is_none_or(|b| sc < b.2) {
                    best = Some(((f1, f2), r, sc, s1, s2));
                }
            }
        }
        if let Some(((f1, f2), r, _, s1, s2)) = best {
            let mut in1 = self.in_flips[f1].clone();
            let mut out1 = self.out_flips[f1].clone();
            let mut in2 = self.in_flips[f2].clone();
            let mut out2 = self.out_flips[f2].clone();
            if f1 == 2 { in1[r] ^= 1; } else { out1[r] ^= 1; }
            if f2 == 2 { in2[r] ^= 1; } else { out2[r] ^= 1; }
            self.commit_pair(f1, in1, out1, s1, f2, in2, out2, s2);
            return true;
        }

        // Try simultaneous 2-row and 3-row product flips (when multiple unegs interact inside ALT_P).
        let cap = cands.len().min(10);
        for &(f1, f2) in &pairs {
            // Pairs of rows
            for i in 0..cap {
                for j in (i + 1)..cap {
                    let rs = [cands[i], cands[j]];
                    let mut in1 = self.in_flips[f1].clone();
                    let mut out1 = self.out_flips[f1].clone();
                    let mut in2 = self.in_flips[f2].clone();
                    let mut out2 = self.out_flips[f2].clone();
                    for &r in &rs {
                        if f1 == 2 { in1[r] ^= 1; } else { out1[r] ^= 1; }
                        if f2 == 2 { in2[r] ^= 1; } else { out2[r] ^= 1; }
                    }
                    let (sc, s1, s2) = self.eval_delta_pair(f1, &in1, &out1, f2, &in2, &out2);
                    if sc < cur_score {
                        self.commit_pair(f1, in1, out1, s1, f2, in2, out2, s2);
                        return true;
                    }
                }
            }
            // Triples of rows
            if cap >= 3 {
                let tcap = cap.min(7);
                for i in 0..tcap {
                    for j in (i + 1)..tcap {
                        for k in (j + 1)..tcap {
                            let rs = [cands[i], cands[j], cands[k]];
                            let mut in1 = self.in_flips[f1].clone();
                            let mut out1 = self.out_flips[f1].clone();
                            let mut in2 = self.in_flips[f2].clone();
                            let mut out2 = self.out_flips[f2].clone();
                            for &r in &rs {
                                if f1 == 2 { in1[r] ^= 1; } else { out1[r] ^= 1; }
                                if f2 == 2 { in2[r] ^= 1; } else { out2[r] ^= 1; }
                            }
                            let (sc, s1, s2) = self.eval_delta_pair(f1, &in1, &out1, f2, &in2, &out2);
                            if sc < cur_score {
                                self.commit_pair(f1, in1, out1, s1, f2, in2, out2, s2);
                                return true;
                            }
                        }
                    }
                }
            }
        }
        false
    }

    /// Coupled move: flip a `CoB_leg <-> ALT_leg` basis coordinate `i` TOGETHER with
    /// a product-row transfer on `r` (catches exact cancellations like `s202_R`:
    /// `CoB_R o1:=-i9` + `ALT_R o33:=-i1` -> 0 uneg on both!).
    fn try_coupled_basis_and_row_move(&mut self) -> bool {
        let cur_score = self.score();
        for leg in [0usize, 1usize, 2usize] {
            let alt_idx = leg;
            let cob_idx = 3 + leg;
            let cob_uneg_coords = if leg == 2 {
                self.ssas[cob_idx].uneg_inputs(&self.solved[cob_idx].2)
            } else {
                self.ssas[cob_idx].uneg_outputs(&self.solved[cob_idx].2)
            };
            if cob_uneg_coords.is_empty() {
                continue;
            }
            for i in cob_uneg_coords {
                let mut in_a = self.in_flips[alt_idx].clone();
                let mut out_a = self.out_flips[alt_idx].clone();
                let mut in_c = self.in_flips[cob_idx].clone();
                let mut out_c = self.out_flips[cob_idx].clone();
                if leg == 2 {
                    out_a[i] ^= 1;
                    in_c[i] ^= 1;
                } else {
                    in_a[i] ^= 1;
                    out_c[i] ^= 1;
                }
                let s_a = self.ssas[alt_idx].solve_flips(&in_a, &out_a);
                let s_c = self.ssas[cob_idx].solve_flips(&in_c, &out_c);
                // If CoB improved or flattened and ALT has uneg, try absorbing ALT's uneg into P (or R/L)!
                let target_rows = if leg == 2 {
                    self.ssas[2].uneg_inputs(&s_a.2)
                } else {
                    self.ssas[leg].uneg_outputs(&s_a.2)
                };
                if target_rows.is_empty() {
                    let mut adds: [usize; 6] = std::array::from_fn(|k| self.solved[k].0);
                    let mut uneg: [usize; 6] = std::array::from_fn(|k| self.solved[k].1);
                    adds[alt_idx] = s_a.0; uneg[alt_idx] = s_a.1;
                    adds[cob_idx] = s_c.0; uneg[cob_idx] = s_c.1;
                    let core_tot = adds[0] + adds[1] + adds[2] + uneg[0] + uneg[1] + uneg[2];
                    let cob_tot = adds[3] + adds[4] + adds[5] + uneg[3] + uneg[4] + uneg[5];
                    let sc = (core_tot, core_tot + cob_tot, uneg.iter().sum(), uneg[0] + uneg[1] + uneg[2]);
                    if sc < cur_score {
                        self.commit_pair(alt_idx, in_a, out_a, s_a, cob_idx, in_c, out_c, s_c);
                        return true;
                    }
                    continue;
                }
                let partner_candidates = if leg == 2 { [0usize, 1usize] } else { [2usize, 1 - leg] };
                for partner in partner_candidates {
                    for &r in target_rows.iter().take(6) {
                        let mut in_a2 = in_a.clone();
                        let mut out_a2 = out_a.clone();
                        let mut in_p2 = self.in_flips[partner].clone();
                        let mut out_p2 = self.out_flips[partner].clone();
                        if alt_idx == 2 { in_a2[r] ^= 1; } else { out_a2[r] ^= 1; }
                        if partner == 2 { in_p2[r] ^= 1; } else { out_p2[r] ^= 1; }
                        let s_a2 = self.ssas[alt_idx].solve_flips(&in_a2, &out_a2);
                        let s_p2 = self.ssas[partner].solve_flips(&in_p2, &out_p2);
                        let mut adds: [usize; 6] = std::array::from_fn(|k| self.solved[k].0);
                        let mut uneg: [usize; 6] = std::array::from_fn(|k| self.solved[k].1);
                        adds[alt_idx] = s_a2.0; uneg[alt_idx] = s_a2.1;
                        adds[cob_idx] = s_c.0; uneg[cob_idx] = s_c.1;
                        adds[partner] = s_p2.0; uneg[partner] = s_p2.1;
                        let core_tot = adds[0] + adds[1] + adds[2] + uneg[0] + uneg[1] + uneg[2];
                        let cob_tot = adds[3] + adds[4] + adds[5] + uneg[3] + uneg[4] + uneg[5];
                        let sc = (core_tot, core_tot + cob_tot, uneg.iter().sum(), uneg[0] + uneg[1] + uneg[2]);
                        if sc < cur_score {
                            self.in_flips[alt_idx] = in_a2;
                            self.out_flips[alt_idx] = out_a2;
                            self.solved[alt_idx] = s_a2;
                            self.in_flips[cob_idx] = in_c;
                            self.out_flips[cob_idx] = out_c;
                            self.solved[cob_idx] = s_c;
                            self.in_flips[partner] = in_p2;
                            self.out_flips[partner] = out_p2;
                            self.solved[partner] = s_p2;
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// Simultaneously orient all wires, basis coordinates and products. A
    /// timeout or unsupported expression leaves the local incumbent intact.
    fn try_zero_negations(&mut self) -> bool {
        if self.score().2 == 0 {
            return false;
        }
        let mut sat = NodusBackend::default();
        let vars = self.ssas.each_ref().map(|s| {
            (0..s.nodes.len()).map(|_| sat.new_var()).collect::<Vec<_>>()
        });
        let equal = |sat: &mut NodusBackend, x: i32, y: i32| {
            sat.add_clause(&[-x, y]);
            sat.add_clause(&[x, -y]);
        };
        for (s, v) in self.ssas.iter().zip(&vars) {
            if s.out_nodes.contains(&None) {
                return false;
            }
            for (node, &z) in s.nodes.iter().zip(v) {
                match node.op {
                    SsaOp::Input => (),
                    SsaOp::Copy(a) | SsaOp::Scale { src: a, .. } => equal(&mut sat, z, v[a]),
                    SsaOp::Neg(a) => equal(&mut sat, z, -v[a]),
                    SsaOp::Bin { op, a, b } => {
                        // At least one operand must have the result's sign
                        // after incorporating the original subtraction.
                        let x = v[a];
                        let y = if op == '-' { -v[b] } else { v[b] };
                        sat.add_clause(&[x, y, -z]);
                        sat.add_clause(&[-x, -y, z]);
                    }
                    SsaOp::Opaque(_) => return false,
                }
            }
        }
        let out = |f: usize, k: usize| vars[f][self.ssas[f].out_nodes[k].unwrap()];
        for (src, dst) in [(3, 0), (4, 1), (2, 5)] {
            for i in 0..self.ssas[src].n_out {
                equal(&mut sat, out(src, i), vars[dst][i]);
            }
        }
        for r in 0..self.ssas[0].n_out {
            sat.add_xor(out(0, r), out(1, r), vars[2][r]);
        }
        for f in [3, 4] {
            for &x in &vars[f][..self.ssas[f].n_in] {
                sat.add_clause(&[-x]);
            }
        }
        for k in 0..self.ssas[5].n_out {
            sat.add_clause(&[-out(5, k)]);
        }
        let SatResult::Sat(model) = sat.solve(500) else { return false };
        for (f, v) in vars.iter().enumerate() {
            let bits: Vec<u8> = v.iter().map(|&x| model[x as usize] as u8).collect();
            let s = &self.ssas[f];
            self.in_flips[f].copy_from_slice(&bits[..s.n_in]);
            for (k, id) in s.out_nodes.iter().enumerate() {
                self.out_flips[f][k] = bits[id.unwrap()];
            }
            debug_assert!((0..bits.len()).all(|i| s.node_cost(i, &bits).1 == 0));
            self.solved[f] = (self.solved[f].0, 0, bits);
        }
        true
    }

    fn emit_all(&self) -> Result<[String; 6]> {
        let mut out = Vec::with_capacity(6);
        for i in 0..6 {
            out.push(self.ssas[i].emit(&self.solved[i].2)?);
        }
        Ok(out.try_into().unwrap())
    }
}

/// Optional `.sms` re-synthesis fallback for stubborn `ALT` unary negations.
fn try_opt_fallback(
    slps: &mut [String; 6],
    cfg: &SignAbsorbConfig,
    ring: RingKind,
) -> Result<usize> {
    let mut hits = 0usize;
    let opt_cfg = OptQConfig {
        trials: cfg.opt_trials.max(64),
        phase_rotate: 0,
        threads: cfg.threads.max(1),
        seed: cfg.seed,
        allow_row_sign: false,
        hoist_scales: true,
        pin: PinMode::Off,
    };

    loop {
        let mut mats: Vec<SmsMatrix> = Vec::with_capacity(6);
        let mut stats: Vec<SlpStats> = Vec::with_capacity(6);
        for s in slps.iter() {
            let (m, st) = eval_slp_to_matrix(s, ring, None)?;
            mats.push(m);
            stats.push(st);
        }
        let mut improved = false;
        // Check each ALT leg with unary_neg > 0: flip row r on (leg, partner) and re-synth both!
        for leg in [0usize, 1usize] {
            if stats[leg].unary_neg == 0 {
                continue;
            }
            let ssa = SsaSlp::parse(&slps[leg], Some(mats[leg].cols), Some(mats[leg].rows))?;
            let (_, _, fl) = ssa.solve_flips(&vec![0; ssa.n_in], &vec![0; ssa.n_out]);
            let bad_rows = ssa.uneg_outputs(&fl);
            if bad_rows.is_empty() {
                continue;
            }
            // Flip ALL bad rows on ALT_leg AND ALT_P (simultaneously) and test strict-sign opt.
            let mut m_leg = mats[leg].clone();
            let mut m_p = mats[2].clone();
            for &r in &bad_rows {
                for c in 0..m_leg.cols {
                    let idx = r * m_leg.cols + c;
                    m_leg.data[idx] = m_leg.data[idx].neg();
                }
                for c in 0..m_p.rows {
                    let idx = c * m_p.cols + r;
                    m_p.data[idx] = m_p.data[idx].neg();
                }
            }
            let circ_leg_new = synthesize_matrix(&m_leg, ring, &opt_cfg)?;
            let slp_leg_new = circ_leg_new.to_slp_string(true);
            let (_, st_leg_new) = eval_slp_to_matrix(&slp_leg_new, ring, Some((m_leg.rows, m_leg.cols)))?;
            let m_pt = m_p.transpose();
            let circ_pt_new = synthesize_matrix(&m_pt, ring, &opt_cfg)?;
            let slp_p_new = circ_pt_new.transpose().to_slp_string(true);
            let (_, st_p_new) = eval_slp_to_matrix(&slp_p_new, ring, Some((m_p.rows, m_p.cols)))?;
            let old_tot = stats[leg].total() + stats[2].total();
            let new_tot = st_leg_new.total() + st_p_new.total();
            let old_uneg = stats[leg].unary_neg + stats[2].unary_neg;
            let new_uneg = st_leg_new.unary_neg + st_p_new.unary_neg;
            if (new_tot, new_uneg) < (old_tot, old_uneg) {
                slps[leg] = slp_leg_new;
                slps[2] = slp_p_new;
                hits += 1;
                improved = true;
                break;
            }
        }
        if !improved {
            break;
        }
    }
    Ok(hits)
}

/// Run exact SSA sign-transfer absorption on a 6-file `Q`/`Z` CoB bundle directory.
pub fn run_sign_absorb_q(cfg: &SignAbsorbConfig) -> Result<SignAbsorbSummary> {
    let before = verify_bundle(&cfg.bundle_dir, RingKind::Q, Some(cfg.dims))?;
    if !before.is_cob_bundle {
        bail!("sign-absorb requires a 6-file CoB bundle (ALT_{{L,R,P}}, CoB_{{L,R,P}})");
    }

    let mut slp_paths = Vec::with_capacity(6);
    let mut had_sms = Vec::with_capacity(6);
    let mut slp_texts = Vec::with_capacity(6);
    let mut ssas = Vec::with_capacity(6);
    for (i, name) in FACTOR_NAMES.iter().enumerate() {
        let (slp_p, sms_p) = find_factor_slp(&cfg.bundle_dir, name)?;
        let txt = fs::read_to_string(&slp_p)
            .with_context(|| format!("failed to read {}", slp_p.display()))?;
        let leg_rep = &before.legs[i];
        let ssa = SsaSlp::parse(&txt, Some(leg_rep.cols), Some(leg_rep.rows))?;
        slp_paths.push(slp_p);
        had_sms.push(sms_p.is_some());
        slp_texts.push(txt);
        ssas.push(ssa);
    }

    let before_core = before.core_ops();
    let before_core_adds = before.core_stats.add_sub;
    let before_core_uneg = before.core_stats.unary_neg;
    let before_cob = before.cob_ops();
    let before_cob_uneg = before.cob_stats.unary_neg;

    let mut state = BundleState::from_slps(ssas.try_into().unwrap());
    let mut moves_accepted = usize::from(state.try_zero_negations());
    while state.score().2 != 0 {
        let mut changed = false;
        if state.try_product_row_move() {
            moves_accepted += 1;
            changed = true;
        }
        for leg in 0..3 {
            if state.try_basis_move(leg) {
                moves_accepted += 1;
                changed = true;
            }
        }
        if !changed && state.try_coupled_basis_and_row_move() {
            moves_accepted += 1;
            changed = true;
        }
        if !changed {
            break;
        }
    }

    let mut emitted = state.emit_all()?;
    let mut opt_fallback_hits = 0usize;
    if cfg.opt_fallback && (state.core_totals().1 > 0 || state.cob_totals().1 > 0) {
        opt_fallback_hits = try_opt_fallback(&mut emitted, cfg, RingKind::Q)?;
        if opt_fallback_hits > 0 {
            // Re-run exact SSA sign transfer after opt fallback.
            let mut new_ssas = Vec::with_capacity(6);
            for (i, txt) in emitted.iter().enumerate() {
                let leg_rep = &before.legs[i];
                new_ssas.push(SsaSlp::parse(txt, Some(leg_rep.cols), Some(leg_rep.rows))?);
            }
            let mut state2 = BundleState::from_slps(new_ssas.try_into().unwrap());
            moves_accepted += usize::from(state2.try_zero_negations());
            while state2.score().2 != 0 {
                let mut changed = false;
                if state2.try_product_row_move() {
                    moves_accepted += 1;
                    changed = true;
                }
                for leg in 0..3 {
                    if state2.try_basis_move(leg) {
                        moves_accepted += 1;
                        changed = true;
                    }
                }
                if !changed && state2.try_coupled_basis_and_row_move() {
                    moves_accepted += 1;
                    changed = true;
                }
                if !changed {
                    break;
                }
            }
            emitted = state2.emit_all()?;
        }
    }

    // Write output bundle preserving input filenames, synchronizing .sms if present.
    fs::create_dir_all(&cfg.out_dir)?;
    for i in 0..6 {
        let fname = slp_paths[i].file_name().unwrap();
        let out_slp = cfg.out_dir.join(fname);
        write_atomic_text(&out_slp, &emitted[i])?;
        if had_sms[i] {
            let (mat, _) = eval_slp_to_matrix(&emitted[i], RingKind::Q, Some((before.legs[i].rows, before.legs[i].cols)))?;
            mat.write_sms(&out_slp.with_extension("sms"))?;
        }
    }

    // Hard safety net: verify exact Brent Q over all (m*k)*(k*n)*(m*n) entries!
    let after = verify_bundle(&cfg.out_dir, RingKind::Q, Some(cfg.dims))
        .context("sign-absorb output failed mandatory verify_bundle Brent Q check")?;
    let leg_stats: [SlpStats; 6] = std::array::from_fn(|i| after.legs[i].stats);

    Ok(SignAbsorbSummary {
        before_core,
        before_core_adds,
        before_core_uneg,
        before_cob,
        before_cob_uneg,
        after_core: after.core_ops(),
        after_core_adds: after.core_stats.add_sub,
        after_core_uneg: after.core_stats.unary_neg,
        after_cob: after.cob_ops(),
        after_cob_uneg: after.cob_stats.unary_neg,
        moves_accepted,
        opt_fallback_hits,
        leg_stats,
        brent_ok: after.brent_ok,
        brent_total: after.brent_total,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shifts_follow_ssa_versions_and_selected_polarities() {
        let text = "t0:=i0-i1;\no0:=t0/2;\nt0:=i0+i1;\no1:=t0*3;\n";
        let ssa = SsaSlp::parse(text, Some(2), Some(2)).unwrap();
        let (original, _) = eval_slp_to_matrix(text, RingKind::Q, Some((2, 2))).unwrap();
        let (_, neg, flips) = ssa.solve_flips(&[0, 0], &[1, 0]);
        assert_eq!(neg, 0);
        let emitted = ssa.emit(&flips).unwrap();
        let (result, stats) = eval_slp_to_matrix(&emitted, RingKind::Q, Some((2, 2))).unwrap();
        assert_eq!((stats.shifts, stats.scalings, stats.unary_neg), (1, 1, 0));
        for i in 0..2 {
            assert_eq!(result.at(0, i), &original.at(0, i).neg());
            assert_eq!(result.at(1, i), original.at(1, i));
        }
    }

    #[test]
    fn simultaneous_signs_cross_all_three_basis_boundaries() {
        let id = SsaSlp::parse("o0:=i0;\n", Some(1), Some(1)).unwrap();
        let neg = SsaSlp::parse("o0:=-i0;\n", Some(1), Some(1)).unwrap();
        // Two minus signs cancel in the tensor. Neither can be removed by
        // moving it to a single core factor without increasing core cost.
        let mut st = BundleState::from_slps([
            id.clone(), id.clone(), id.clone(), neg.clone(), id.clone(), neg.clone(),
        ]);
        assert_eq!(st.score(), (0, 2, 2, 0));
        assert!(st.try_zero_negations());
        assert_eq!(st.score(), (0, 0, 0, 0));
        assert!(st.emit_all().unwrap().iter().all(|s| s == "o0:=i0;\n"));
        // An odd number of sign inversions cannot disappear in a chain
        // consisting entirely of copies and negations.
        st = BundleState::from_slps([
            id.clone(), id.clone(), id.clone(), id.clone(), id, neg,
        ]);
        assert!(!st.try_zero_negations());
        assert_eq!(st.score(), (0, 1, 1, 0));
    }

    #[test]
    fn ssa_temp_overwrite_is_not_corrupted() {
        // t0 is defined twice: first feeds o0, second feeds o1.
        // Flipping o0 must NOT affect o1!
        let slp = "\
t0:=i0-i1;
o0:=t0+i2;
t0:=i0+i3;
o1:=t0-i2;
";
        let ssa = SsaSlp::parse(slp, Some(4), Some(2)).unwrap();
        let (adds, uneg, flips) = ssa.solve_flips(&[0, 0, 0, 0], &[1, 0]);
        assert_eq!((adds, uneg), (4, 0));
        let emitted = ssa.emit(&flips).unwrap();
        let (m_orig, _) = eval_slp_to_matrix(slp, RingKind::Q, Some((2, 4))).unwrap();
        let (m_new, _) = eval_slp_to_matrix(&emitted, RingKind::Q, Some((2, 4))).unwrap();
        // Row 0 must be negated; row 1 must be unchanged!
        for c in 0..4 {
            assert_eq!(m_new.at(0, c), &m_orig.at(0, c).neg());
            assert_eq!(m_new.at(1, c), m_orig.at(1, c));
        }
    }

    #[test]
    fn basis_transfer_lr_and_p_reversed_orientation() {
        // Synthetic L (2x2): ALT_L has o0:=-i0, o1:=i0+i1; CoB_L has o0:=i0+i1, o1:=i1.
        // Flipping CoB_L out 0 <-> ALT_L in 0 must eliminate o0:=-i0 with 0 extra ops.
        let alt_l = SsaSlp::parse("o0:=-i0;\no1:=i0+i1;\n", Some(2), Some(2)).unwrap();
        let cob_l = SsaSlp::parse("o0:=i0-i1;\no1:=i1;\n", Some(2), Some(2)).unwrap();
        let id2 = SsaSlp::parse("o0:=i0;\no1:=i1;\n", Some(2), Some(2)).unwrap();
        let mut st = BundleState::from_slps([
            alt_l, id2.clone(), id2.clone(), cob_l, id2.clone(), id2.clone(),
        ]);
        assert_eq!(st.core_totals().1, 1);
        assert!(st.try_basis_move(0));
        assert_eq!(st.core_totals().1, 0);
        assert_eq!(st.cob_totals().1, 0);

        // Reversed P orientation: ALT_P has o0:=-i0, o1:=i0+i1; CoB_P has o0:=i0+i1, o1:=i1.
        // Flipping ALT_P out 0 <-> CoB_P in 0 turns CoB_P o0:=i0+i1 into o0:=i1-i0 (0 uneg!).
        let alt_p = SsaSlp::parse("o0:=-i0;\no1:=i0+i1;\n", Some(2), Some(2)).unwrap();
        let cob_p = SsaSlp::parse("o0:=i0+i1;\no1:=i1;\n", Some(2), Some(2)).unwrap();
        let mut st_p = BundleState::from_slps([
            id2.clone(), id2.clone(), alt_p, id2.clone(), id2.clone(), cob_p,
        ]);
        assert_eq!(st_p.core_totals().1, 1);
        assert!(st_p.try_basis_move(2));
        assert_eq!(st_p.core_totals().1, 0);
        assert_eq!(st_p.cob_totals().1, 0);
    }

    #[test]
    fn product_row_transfer_absorbs_alt_l_uneg_into_alt_p() {
        // Mirrors the exact 4x4x4_49_156 pattern: ALT_L has o0:=-t0, o1:=-i1, o2:=-i0.
        let alt_l = SsaSlp::parse(
            "t0:=i0+i1;\no0:=-t0;\no1:=-i1;\no2:=-i0;\n",
            Some(2),
            Some(3),
        )
        .unwrap();
        let alt_r = SsaSlp::parse("o0:=i0;\no1:=i1;\no2:=i0+i1;\n", Some(2), Some(3)).unwrap();
        let alt_p = SsaSlp::parse(
            "t0:=i0+i1;\no0:=i2-t0;\no1:=i1-i0;\n",
            Some(3),
            Some(2),
        )
        .unwrap();
        let id2 = SsaSlp::parse("o0:=i0;\no1:=i1;\n", Some(2), Some(2)).unwrap();
        let mut st = BundleState::from_slps([alt_l, alt_r, alt_p, id2.clone(), id2.clone(), id2]);
        assert_eq!(st.core_totals().1, 3);
        while st.try_product_row_move() {}
        assert_eq!(st.core_totals().1, 0);
        assert_eq!(st.core_totals().0, 5); // ALT_L(1) + ALT_R(1) + ALT_P(3) = 5 adds, 0 uneg!
    }

    #[test]
    fn end_to_end_sign_absorb_on_strassen_2x2_bundle() {
        let dir = std::env::temp_dir().join(format!(
            "recta-sign-absorb-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let in_dir = dir.join("in");
        let out_dir = dir.join("out");
        fs::create_dir_all(&in_dir).unwrap();

        // Standard Strassen 2x2x2 with deliberate sign flips:
        // L row 2 negated (-i0) and P col 2 negated (-i2 in o2/o3).
        fs::write(
            in_dir.join("s-2ALT_L.slp"),
            "o0:=i0+i3;\no1:=i2+i3;\no2:=-i0;\no3:=i3;\no4:=i0+i1;\no5:=i2-i0;\no6:=i1-i3;\n",
        ).unwrap();
        fs::write(
            in_dir.join("s-2ALT_R.slp"),
            "o0:=i0+i3;\no1:=i0;\no2:=i1-i3;\no3:=i2-i0;\no4:=i3;\no5:=i0+i1;\no6:=i2+i3;\n",
        ).unwrap();
        fs::write(
            in_dir.join("s-2ALT_P.slp"),
            "t0:=i0+i3;\nt1:=t0-i4;\no0:=t1+i6;\no1:=i4-i2;\no2:=i1+i3;\nt2:=i0-i1;\nt3:=t2-i2;\no3:=t3+i5;\n",
        ).unwrap();
        let id4 = "o0:=i0;\no1:=i1;\no2:=i2;\no3:=i3;\n";
        fs::write(in_dir.join("s-2CoB_L.slp"), id4).unwrap();
        fs::write(in_dir.join("s-2CoB_R.slp"), id4).unwrap();
        fs::write(in_dir.join("s-2CoB_P.slp"), id4).unwrap();

        let sum = run_sign_absorb_q(&SignAbsorbConfig {
            bundle_dir: in_dir,
            out_dir,
            dims: (2, 2, 2),
            opt_fallback: false,
            threads: 1,
            opt_trials: 64,
            seed: 42,
        })
        .unwrap();
        assert_eq!(sum.before_core_uneg, 1);
        assert_eq!(sum.after_core_uneg, 0);
        assert_eq!(sum.after_cob_uneg, 0);
        assert_eq!(sum.after_core, 18);
        assert_eq!((sum.brent_ok, sum.brent_total), (64, 64));

        let _ = fs::remove_dir_all(&dir);
    }
}
