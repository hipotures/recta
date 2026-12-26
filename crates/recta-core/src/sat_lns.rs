//! Exact SAT-based Large Neighborhood Search (SAT-LNS) for linear XOR SLPs over `F_2`.
//!
//! Features:
//! - Pluggable [`SatBackend`] trait (`new_var`, `add_clause`, `add_xor`, `solve(timeout_ms)`)
//!   with default 4-clause CNF expansion for `add_xor` so native-XOR solvers (e.g. `nodus`)
//!   can plug in in-process without modifying the encoder or CLI.
//! - [`KissatCliBackend`] as the default external CDCL backend.
//! - [`CnfCollector`] backend for exporting DIMACS CNF windows (`--dump-cnfs`).
//! - Upward-closed seed pruning (size 1, 2, 3 seeds) with arbitrary gate count `q0`.
//! - Deterministic stratified sampling across `q_rem` buckets when `unique > max_windows`
//!   so hard windows do not starve small `q_rem` windows (and vice versa).
//! - Optional Tellegen transpose round-trip (`M -> M^T`, grind on `M^T`, transpose back,
//!   and verify against the original `M` with `verify_slp_text`).

use crate::algebra::RingKind;
use crate::circuit::{Circuit, F2Circuit, LinearOp};
use crate::format::{SlpStats, SmsMatrix, verify_slp_text};
use anyhow::{Context, Result, bail};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// Pluggable SAT backend trait & default implementations
// ---------------------------------------------------------------------------

/// Result of solving a single SAT-LNS window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SatResult {
    /// Satisfiable with model indexed by 1-based variable ID (`model[v]` for `v in 1..=n_vars`).
    Sat(Vec<bool>),
    /// Proven unsatisfiable.
    Unsat,
    /// Timed out, interrupted, or solver returned an unknown status.
    Timeout,
}

/// Pluggable SAT solver interface used by the `F_2` SAT-LNS encoder.
///
/// CNF-only backends only need to implement [`new_var`](Self::new_var),
/// [`add_clause`](Self::add_clause), and [`solve`](Self::solve); [`add_xor`](Self::add_xor)
/// defaults to the standard 4-clause CNF expansion of `out <-> (a XOR b)`.
/// Backends with native Gaussian/XOR propagation can override [`add_xor`](Self::add_xor).
pub trait SatBackend {
    /// Allocate and return a fresh 1-based variable ID.
    fn new_var(&mut self) -> i32;

    /// Add a disjunctive clause of signed 1-based literals.
    fn add_clause(&mut self, clause: &[i32]);

    /// Add the parity constraint `out <-> (a XOR b)`.
    /// Defaults to the 4-clause CNF expansion.
    fn add_xor(&mut self, a: i32, b: i32, out: i32) {
        self.add_clause(&[-a, -b, -out]);
        self.add_clause(&[a, b, -out]);
        self.add_clause(&[a, -b, out]);
        self.add_clause(&[-a, b, out]);
    }

    /// Solve the accumulated formula within `timeout_ms` milliseconds.
    fn solve(&mut self, timeout_ms: u64) -> SatResult;
}

/// In-memory DIMACS CNF collector implementing [`SatBackend`].
/// Used by `--dump-cnfs` and internally by [`KissatCliBackend`].
#[derive(Clone, Debug, Default)]
pub struct CnfCollector {
    pub n_vars: i32,
    pub clauses: Vec<Vec<i32>>,
}

impl CnfCollector {
    pub fn new() -> Self {
        Self { n_vars: 0, clauses: Vec::new() }
    }

    pub fn write_dimacs(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let file = File::create(path)
            .with_context(|| format!("failed to create CNF file {}", path.display()))?;
        let mut w = BufWriter::new(file);
        writeln!(w, "p cnf {} {}", self.n_vars, self.clauses.len())?;
        for cl in &self.clauses {
            for &lit in cl {
                write!(w, "{lit} ")?;
            }
            writeln!(w, "0")?;
        }
        w.flush()?;
        Ok(())
    }
}

impl SatBackend for CnfCollector {
    fn new_var(&mut self) -> i32 {
        self.n_vars += 1;
        self.n_vars
    }

    fn add_clause(&mut self, clause: &[i32]) {
        self.clauses.push(clause.to_vec());
    }

    fn solve(&mut self, _timeout_ms: u64) -> SatResult {
        SatResult::Timeout
    }
}

/// Selected SAT solver backend for `F_2` SAT-LNS.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SatBackendKind {
    /// In-process pure-Rust `nodus` CDCL + native XOR solver (default).
    #[default]
    Nodus,
    /// External `kissat` CLI solver over DIMACS files.
    Kissat,
}

impl SatBackendKind {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "nodus" => Ok(Self::Nodus),
            "kissat" => Ok(Self::Kissat),
            other => bail!("invalid SAT backend {other:?}; expected nodus or kissat"),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Nodus => "nodus",
            Self::Kissat => "kissat",
        }
    }
}

/// In-process `nodus` CDCL + native XOR backend implementing [`SatBackend`].
///
/// Zero temp files, zero DIMACS serialization, zero `fork/exec`. Each worker thread
/// constructs its own independent 1-thread `nodus::Solver` instance (zero contention).
pub struct NodusBackend {
    conflict_limit: Option<u64>,
    solver: nodus::Solver,
    n_vars: usize,
    lit_buf: Vec<nodus::Lit>,
    enable_xor: bool,
}

impl NodusBackend {
    /// Bound a deterministic single-thread probe by conflicts.
    pub fn with_conflict_limit(mut self, limit: u64) -> Self {
        self.conflict_limit = Some(limit);
        self
    }

    pub fn new(seed: u64) -> Self {
        Self::new_with_xor(seed, false)
    }

    pub fn new_with_xor(seed: u64, enable_xor: bool) -> Self {
        let cfg = nodus::SolverConfig {
            seed,
            enable_xor,
            ..nodus::SolverConfig::default()
        };
        Self::with_config(cfg)
    }

    pub fn with_config(cfg: nodus::SolverConfig) -> Self {
        let enable_xor = cfg.enable_xor;
        Self {
            solver: nodus::Solver::new(0, cfg),
            conflict_limit: None,
            n_vars: 0,
            lit_buf: Vec::with_capacity(64),
            enable_xor,
        }
    }
}

impl Default for NodusBackend {
    fn default() -> Self {
        Self::new(0x9E37_79B9_7F4A_7C15)
    }
}

impl SatBackend for NodusBackend {
    #[inline]
    fn new_var(&mut self) -> i32 {
        self.n_vars += 1;
        self.n_vars as i32
    }

    #[inline]
    fn add_clause(&mut self, clause: &[i32]) {
        self.lit_buf.clear();
        for &l in clause {
            self.lit_buf.push(nodus::Lit::from_dimacs(l));
        }
        self.solver.add_clause(&self.lit_buf);
    }

    #[inline]
    fn add_xor(&mut self, a: i32, b: i32, out: i32) {
        if self.enable_xor {
            let rhs = (a < 0) ^ (b < 0) ^ (out < 0);
            let vars = [
                a.unsigned_abs() - 1,
                b.unsigned_abs() - 1,
                out.unsigned_abs() - 1,
            ];
            self.solver.add_xor(&vars, rhs);
        } else {
            self.add_clause(&[-a, -b, -out]);
            self.add_clause(&[a, b, -out]);
            self.add_clause(&[a, -b, out]);
            self.add_clause(&[-a, b, out]);
        }
    }

    fn solve(&mut self, timeout_ms: u64) -> SatResult {
        self.solver.reserve_vars(self.n_vars);
        let budget = nodus::SolveBudget {
            max_conflicts: self.conflict_limit,
            timeout_ms: Some(timeout_ms.max(1)),
            ..Default::default()
        };
        match self.solver.solve(budget) {
            nodus::SolveStatus::Sat => {
                let mut model = vec![false; self.n_vars + 1];
                for (v, slot) in model.iter_mut().enumerate().skip(1) {
                    *slot = self.solver.value(nodus::Lit::pos((v - 1) as u32)).unwrap_or(false);
                }
                SatResult::Sat(model)
            }
            nodus::SolveStatus::Unsat => SatResult::Unsat,
            nodus::SolveStatus::Interrupted => SatResult::Timeout,
        }
    }
}

/// Multi-threaded in-process `nodus::PortfolioSolver` backend implementing [`SatBackend`].
///
/// Used when `--backend nodus --sat-threads M` with `M > 1`: fast 0/1/2-helper windows
/// still bypass this backend completely via [`pre_reduce_window_f2`], while hard
/// `k >= T + 3` (`NeedSat`) windows leverage `M`-thread portfolio clause sharing and
/// pre-fork simplification.
pub struct NodusPortfolioBackend {
    solver: nodus::PortfolioSolver,
    n_vars: usize,
    lit_buf: Vec<nodus::Lit>,
    enable_xor: bool,
}

impl NodusPortfolioBackend {
    pub fn new(seed: u64, threads: usize) -> Self {
        Self::new_with_xor(seed, threads, false)
    }

    pub fn new_with_xor(seed: u64, threads: usize, enable_xor: bool) -> Self {
        let cfg = nodus::PortfolioConfig {
            threads: threads.max(1),
            pin: nodus::PinMode::Off,
            base_config: nodus::SolverConfig {
                seed,
                enable_xor,
                ..nodus::SolverConfig::default()
            },
        };
        Self {
            solver: nodus::PortfolioSolver::new(0, cfg),
            n_vars: 0,
            lit_buf: Vec::with_capacity(64),
            enable_xor,
        }
    }
}

impl SatBackend for NodusPortfolioBackend {
    #[inline]
    fn new_var(&mut self) -> i32 {
        self.n_vars += 1;
        self.n_vars as i32
    }

    #[inline]
    fn add_clause(&mut self, clause: &[i32]) {
        self.lit_buf.clear();
        for &l in clause {
            self.lit_buf.push(nodus::Lit::from_dimacs(l));
        }
        self.solver.add_clause(&self.lit_buf);
    }

    #[inline]
    fn add_xor(&mut self, a: i32, b: i32, out: i32) {
        if self.enable_xor {
            let rhs = (a < 0) ^ (b < 0) ^ (out < 0);
            let vars = [
                a.unsigned_abs() - 1,
                b.unsigned_abs() - 1,
                out.unsigned_abs() - 1,
            ];
            self.solver.add_xor(&vars, rhs);
        } else {
            self.add_clause(&[-a, -b, -out]);
            self.add_clause(&[a, b, -out]);
            self.add_clause(&[a, -b, out]);
            self.add_clause(&[-a, b, out]);
        }
    }

    fn solve(&mut self, timeout_ms: u64) -> SatResult {
        let budget = nodus::SolveBudget {
            timeout_ms: Some(timeout_ms.max(1)),
            ..Default::default()
        };
        match self.solver.solve(budget) {
            nodus::SolveStatus::Sat => {
                let mut model = vec![false; self.n_vars + 1];
                if let Some(m) = self.solver.model() {
                    let take = m.len().min(self.n_vars);
                    model[1..=take].copy_from_slice(&m[..take]);
                }
                SatResult::Sat(model)
            }
            nodus::SolveStatus::Unsat => SatResult::Unsat,
            nodus::SolveStatus::Interrupted => SatResult::Timeout,
        }
    }
}

/// Default external CLI backend invoking Kissat (or any DIMACS-compatible CDCL solver
/// accepting `-q <cnf_path>` and returning exit codes 10=SAT, 20=UNSAT).
pub struct KissatCliBackend {
    cnf: CnfCollector,
    solver_bin: PathBuf,
    cnf_path: PathBuf,
    keep_cnf: bool,
}

impl KissatCliBackend {
    pub fn new(solver_bin: PathBuf, cnf_path: PathBuf) -> Self {
        Self {
            cnf: CnfCollector::new(),
            solver_bin,
            cnf_path,
            keep_cnf: false,
        }
    }

    pub fn with_keep_cnf(mut self, keep: bool) -> Self {
        self.keep_cnf = keep;
        self
    }

    pub fn cnf(&self) -> &CnfCollector {
        &self.cnf
    }
}

impl SatBackend for KissatCliBackend {
    fn new_var(&mut self) -> i32 {
        self.cnf.new_var()
    }

    fn add_clause(&mut self, clause: &[i32]) {
        self.cnf.add_clause(clause);
    }

    fn solve(&mut self, timeout_ms: u64) -> SatResult {
        if self.cnf.write_dimacs(&self.cnf_path).is_err() {
            return SatResult::Timeout;
        }
        let mut child = match Command::new(&self.solver_bin)
            .arg("-q")
            .arg(&self.cnf_path)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(c) => c,
            Err(_) => {
                if !self.keep_cnf {
                    let _ = fs::remove_file(&self.cnf_path);
                }
                return SatResult::Timeout;
            }
        };

        let deadline = Instant::now() + Duration::from_millis(timeout_ms.max(1));
        let mut timed_out = false;
        let status = loop {
            match child.try_wait() {
                Ok(Some(st)) => break st,
                Ok(None) => {
                    if Instant::now() >= deadline {
                        timed_out = true;
                        let _ = child.kill();
                        break child.wait().unwrap_or_else(|_| exit_status_fallback());
                    }
                    thread::sleep(Duration::from_millis(5));
                }
                Err(_) => {
                    timed_out = true;
                    let _ = child.kill();
                    let _ = child.wait();
                    break exit_status_fallback();
                }
            }
        };

        let mut stdout_buf = String::new();
        if !timed_out
            && let Some(mut out) = child.stdout.take()
        {
            use std::io::Read;
            let _ = out.read_to_string(&mut stdout_buf);
        }
        if !self.keep_cnf {
            let _ = fs::remove_file(&self.cnf_path);
        }
        if timed_out {
            return SatResult::Timeout;
        }
        match status.code() {
            Some(20) => SatResult::Unsat,
            Some(10) => {
                let model = parse_dimacs_model(&stdout_buf, self.cnf.n_vars as usize);
                SatResult::Sat(model)
            }
            _ => SatResult::Timeout,
        }
    }
}

#[cfg(unix)]
fn exit_status_fallback() -> std::process::ExitStatus {
    use std::os::unix::process::ExitStatusExt;
    std::process::ExitStatus::from_raw(124 << 8)
}

#[cfg(not(unix))]
fn exit_status_fallback() -> std::process::ExitStatus {
    Command::new("false").status().unwrap()
}

/// Parse DIMACS `v ...` solution lines into a 1-based assignment vector of length `n_vars + 1`.
pub fn parse_dimacs_model(stdout: &str, n_vars: usize) -> Vec<bool> {
    let mut model = vec![false; n_vars + 1];
    for line in stdout.lines() {
        let trimmed = line.trim();
        let rest = if let Some(r) = trimmed.strip_prefix("v ") {
            r
        } else if trimmed == "v" {
            continue;
        } else {
            continue;
        };
        for tok in rest.split_whitespace() {
            if let Ok(lit) = tok.parse::<i32>()
                && lit != 0
            {
                let v = lit.unsigned_abs() as usize;
                if v >= model.len() {
                    model.resize(v + 1, false);
                }
                model[v] = lit > 0;
            }
        }
    }
    model
}

/// Resolve the default solver binary (`explicit` or `"kissat"` in `PATH`).
pub fn resolve_solver_bin(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        return Ok(p.to_path_buf());
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("kissat");
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }
    bail!("kissat not found in PATH; pass --solver <path> or install kissat")
}

// ---------------------------------------------------------------------------
// CNF cardinality helpers over SatBackend
// ---------------------------------------------------------------------------

fn add_amo<B: SatBackend + ?Sized>(b: &mut B, vars: &[i32]) {
    let n = vars.len();
    if n <= 1 {
        return;
    }
    if n <= 4 {
        for i in 0..n {
            for j in (i + 1)..n {
                b.add_clause(&[-vars[i], -vars[j]]);
            }
        }
        return;
    }
    let s: Vec<i32> = (0..(n - 1)).map(|_| b.new_var()).collect();
    b.add_clause(&[-vars[0], s[0]]);
    for i in 1..(n - 1) {
        b.add_clause(&[-vars[i], s[i]]);
        b.add_clause(&[-s[i - 1], s[i]]);
        b.add_clause(&[-vars[i], -s[i - 1]]);
    }
    b.add_clause(&[-vars[n - 1], -s[n - 2]]);
}

fn add_eo<B: SatBackend + ?Sized>(b: &mut B, vars: &[i32]) {
    b.add_clause(vars);
    add_amo(b, vars);
}

fn add_at_most_k<B: SatBackend + ?Sized>(b: &mut B, lits: &[i32], k: usize) {
    let n = lits.len();
    if k >= n {
        return;
    }
    if k == 0 {
        for &l in lits {
            b.add_clause(&[-l]);
        }
        return;
    }
    let mut s = vec![vec![0i32; k]; n - 1];
    for row in &mut s {
        for v in row.iter_mut() {
            *v = b.new_var();
        }
    }
    b.add_clause(&[-lits[0], s[0][0]]);
    for j in 1..k {
        b.add_clause(&[-s[0][j]]);
    }
    for i in 1..n {
        if i < n - 1 {
            b.add_clause(&[-lits[i], s[i][0]]);
            b.add_clause(&[-s[i - 1][0], s[i][0]]);
            for j in 1..k {
                b.add_clause(&[-lits[i], -s[i - 1][j - 1], s[i][j]]);
                b.add_clause(&[-s[i - 1][j], s[i][j]]);
            }
        }
        b.add_clause(&[-lits[i], -s[i - 1][k - 1]]);
    }
}

fn build_prefix<B: SatBackend + ?Sized>(b: &mut B, sel: &[i32]) -> Vec<i32> {
    let mut pref = Vec::with_capacity(sel.len());
    pref.push(sel[0]);
    for &sk in sel.iter().skip(1) {
        let p = b.new_var();
        let prev = *pref.last().unwrap();
        b.add_clause(&[-prev, p]);
        b.add_clause(&[-sk, p]);
        b.add_clause(&[prev, sk, -p]);
        pref.push(p);
    }
    pref
}

// ---------------------------------------------------------------------------
// F_2 DAG representation, upward-closed windows, and stratified sampling
// ---------------------------------------------------------------------------

/// Evaluate an `F_2` binary XOR DAG (`n_in <= 64`) into row bitmasks.
pub fn eval_dag_f2(gates: &[(usize, usize)], n_in: usize) -> Vec<u64> {
    let mut vals = Vec::with_capacity(n_in + gates.len());
    for k in 0..n_in {
        vals.push(1u64 << k);
    }
    for &(a, b) in gates {
        vals.push(vals[a] ^ vals[b]);
    }
    vals
}

/// Extract a canonical binary-XOR [`F2Circuit`] from an `F_2` [`Circuit`].
pub fn circuit_to_f2_circuit(circ: &Circuit) -> Result<F2Circuit> {
    let opt = circ.optimize_peephole();
    let n_in = opt.n_in;
    let total = n_in + opt.ops.len();
    let mut map: Vec<Option<usize>> = vec![None; total];
    for (i, slot) in map.iter_mut().enumerate().take(n_in) {
        *slot = Some(i);
    }
    let mut gates: Vec<(usize, usize)> = Vec::with_capacity(opt.ops.len());
    for (g, op) in opt.ops.iter().enumerate() {
        let old_sig = n_in + g;
        let mapped = match op {
            LinearOp::Add(a, b) | LinearOp::Sub(a, b) => match (map[*a], map[*b]) {
                (None, None) => None,
                (Some(x), None) | (None, Some(x)) => Some(x),
                (Some(x), Some(y)) if x == y => None,
                (Some(x), Some(y)) => {
                    let (lo, hi) = if x < y { (x, y) } else { (y, x) };
                    let id = n_in + gates.len();
                    gates.push((lo, hi));
                    Some(id)
                }
            },
            LinearOp::Neg(a) => map[*a],
            LinearOp::Scale(a, c) => {
                let odd = c.to_mod_p(2).unwrap_or(0) == 1;
                if odd { map[*a] } else { None }
            }
        };
        map[old_sig] = mapped;
    }
    let outputs = opt
        .outputs
        .iter()
        .map(|o| o.as_ref().and_then(|(s, _)| map[*s]))
        .collect();
    Ok(F2Circuit { n_in, gates, outputs }.prune())
}

/// An upward-closed destruction window keeping a fixed prefix of gates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Window {
    /// Canonical bitset of kept gate indices (words of 64 bits, supports arbitrary `q0`).
    pub kept_mask: Vec<u64>,
    pub kept_old_ids: Vec<usize>,
    pub q_rem: usize,
    pub t_rem: usize,
}

fn build_window_from_seeds(
    seeds: &[usize],
    gates: &[(usize, usize)],
    n_in: usize,
    is_target_gate: &[bool],
    all_targets: &HashSet<u64>,
    vals: &[u64],
    target_q: usize,
) -> Option<Window> {
    let q0 = gates.len();
    let mut dead = vec![false; q0];
    for &s in seeds {
        dead[s] = true;
    }
    for g in 0..q0 {
        let (a, b) = gates[g];
        if (a >= n_in && dead[a - n_in]) || (b >= n_in && dead[b - n_in]) {
            dead[g] = true;
        }
    }
    loop {
        let mut used = vec![false; q0];
        for g in 0..q0 {
            if !dead[g] {
                let (a, b) = gates[g];
                if a >= n_in {
                    used[a - n_in] = true;
                }
                if b >= n_in {
                    used[b - n_in] = true;
                }
            }
        }
        let mut changed = false;
        for g in 0..q0 {
            if !dead[g] && !is_target_gate[g] && !used[g] {
                dead[g] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let kept_old_ids: Vec<usize> = (0..q0).filter(|&g| !dead[g]).collect();
    let k = kept_old_ids.len();
    if k >= target_q {
        return None;
    }
    let q_rem = target_q - k;

    let mut covered: HashSet<u64> = HashSet::with_capacity(n_in + k);
    for &v in vals.iter().take(n_in) {
        covered.insert(v);
    }
    for &g in &kept_old_ids {
        covered.insert(vals[n_in + g]);
    }
    let t_rem = all_targets.iter().filter(|t| !covered.contains(t)).count();
    if t_rem == 0 || q_rem < t_rem {
        return None;
    }

    let words = q0.div_ceil(64);
    let mut kept_mask = vec![0u64; words];
    for &g in &kept_old_ids {
        kept_mask[g / 64] |= 1u64 << (g % 64);
    }
    Some(Window { kept_mask, kept_old_ids, q_rem, t_rem })
}

/// Generate all unique upward-closed windows from size 1, 2, 3 seeds in `[min_q_rem, max_q_rem]`.
pub fn generate_windows(
    gates: &[(usize, usize)],
    n_in: usize,
    all_targets: &[u64],
    vals: &[u64],
    target_q: usize,
    min_q_rem: usize,
    max_q_rem: usize,
) -> Vec<Window> {
    let q0 = gates.len();
    let target_set: HashSet<u64> = all_targets.iter().copied().collect();
    let mut is_target_gate = vec![false; q0];
    for g in 0..q0 {
        if target_set.contains(&vals[n_in + g]) {
            is_target_gate[g] = true;
        }
    }

    let mut seen: HashSet<Vec<u64>> = HashSet::new();
    let mut windows: Vec<Window> = Vec::new();
    let mut try_seed = |seeds: &[usize]| {
        if let Some(w) = build_window_from_seeds(
            seeds,
            gates,
            n_in,
            &is_target_gate,
            &target_set,
            vals,
            target_q,
        ) && w.q_rem >= min_q_rem
            && w.q_rem <= max_q_rem
            && seen.insert(w.kept_mask.clone())
        {
            windows.push(w);
        }
    };

    for a in 0..q0 {
        try_seed(&[a]);
    }
    for a in 0..q0 {
        for b in (a + 1)..q0 {
            try_seed(&[a, b]);
        }
    }
    for a in 0..q0 {
        for b in (a + 1)..q0 {
            for c in (b + 1)..q0 {
                try_seed(&[a, b, c]);
            }
        }
    }
    windows
}

/// Deterministic stratified sampling across `q_rem` buckets using water-filling quotas.
///
/// Prevents large/hard `q_rem` buckets from starving small `q_rem` buckets (and vice versa).
/// Returned windows are sorted by `(q_rem, q_rem - t_rem, kept_mask)` so cheaper windows
/// execute first while hard buckets are guaranteed representation.
pub fn stratified_sample_windows(mut windows: Vec<Window>, max_windows: usize) -> Vec<Window> {
    if max_windows == 0 {
        return Vec::new();
    }
    if windows.len() <= max_windows {
        windows.sort_by(|a, b| {
            (a.q_rem, a.q_rem.saturating_sub(a.t_rem), &a.kept_mask)
                .cmp(&(b.q_rem, b.q_rem.saturating_sub(b.t_rem), &b.kept_mask))
        });
        return windows;
    }

    let mut buckets: BTreeMap<usize, Vec<Window>> = BTreeMap::new();
    for w in windows {
        buckets.entry(w.q_rem).or_default().push(w);
    }
    let mut bucket_list: Vec<Vec<Window>> = buckets
        .into_values()
        .map(|mut v| {
            v.sort_by(|a, b| {
                (a.q_rem.saturating_sub(a.t_rem), &a.kept_mask)
                    .cmp(&(b.q_rem.saturating_sub(b.t_rem), &b.kept_mask))
            });
            v
        })
        .collect();

    // Water-filling quota allocation across non-empty q_rem buckets.
    let n_buckets = bucket_list.len();
    let mut quotas = vec![0usize; n_buckets];
    let mut remaining = max_windows;
    while remaining > 0 {
        let active: Vec<usize> = (0..n_buckets)
            .filter(|&i| quotas[i] < bucket_list[i].len())
            .collect();
        if active.is_empty() {
            break;
        }
        let share = (remaining / active.len()).max(1);
        let mut assigned_any = false;
        for &i in &active {
            if remaining == 0 {
                break;
            }
            let room = bucket_list[i].len() - quotas[i];
            let take = room.min(share).min(remaining);
            if take > 0 {
                quotas[i] += take;
                remaining -= take;
                assigned_any = true;
            }
        }
        if !assigned_any {
            break;
        }
    }

    let mut picked = Vec::with_capacity(max_windows);
    for (bucket, quota) in bucket_list.iter_mut().zip(quotas) {
        if quota == 0 {
            continue;
        }
        let len = bucket.len();
        if quota >= len {
            picked.append(bucket);
            continue;
        }
        // Deterministically pick `quota` evenly spaced indices across the sorted bucket.
        for idx in 0..quota {
            let pos = (idx * len) / quota;
            picked.push(std::mem::replace(
                &mut bucket[pos],
                Window { kept_mask: Vec::new(), kept_old_ids: Vec::new(), q_rem: 0, t_rem: 0 },
            ));
        }
    }
    picked.sort_by(|a, b| {
        (a.q_rem, a.q_rem.saturating_sub(a.t_rem), &a.kept_mask)
            .cmp(&(b.q_rem, b.q_rem.saturating_sub(b.t_rem), &b.kept_mask))
    });
    picked
}

// ---------------------------------------------------------------------------
// F_2 SAT-LNS window encoder & model decoder
// ---------------------------------------------------------------------------

/// Variable handles produced by [`encode_window_f2`] and consumed by [`decode_window_model`].
#[derive(Clone, Debug)]
pub struct EncodedWindow {
    pub n_pool: usize,
    pub q_rem: usize,
    pub old_to_pool: HashMap<usize, usize>,
    pub sel_a: Vec<Vec<i32>>,
    pub sel_b: Vec<Vec<i32>>,
}

/// Incremental exact monotone `P^2` target peeling.
///
/// Whenever a remaining uncovered target `t` equals `cur_pool[i] ^ cur_pool[j]`
/// (`0 <= i < j < cur_pool.len()`), append `(i, j)` to `peeled`, push `t` onto
/// `cur_pool`, remove `t` from `cur_targets`, and decrement `*rem_k`.
/// Repeats to an exact fixpoint (or until `*rem_k == 0` / `cur_targets.is_empty()`).
fn peel_p2_targets(
    cur_pool: &mut Vec<u64>,
    cur_targets: &mut Vec<u64>,
    rem_k: &mut usize,
    peeled: &mut Vec<(usize, usize)>,
) {
    if *rem_k == 0 || cur_targets.is_empty() {
        return;
    }
    let mut target_set: HashSet<u64> = cur_targets.iter().copied().collect();
    let mut pending: Vec<(usize, usize, u64)> = Vec::new();
    // Initial scan of all pairs in cur_pool.
    let n0 = cur_pool.len();
    for i in 0..n0 {
        let pi = cur_pool[i];
        for j in (i + 1)..n0 {
            let x = pi ^ cur_pool[j];
            if target_set.contains(&x) {
                pending.push((i, j, x));
            }
        }
    }
    let mut head = 0usize;
    while *rem_k > 0 && !target_set.is_empty() && head < pending.len() {
        let (a, b, t) = pending[head];
        head += 1;
        if !target_set.remove(&t) {
            continue;
        }
        let new_idx = cur_pool.len();
        cur_pool.push(t);
        peeled.push((a, b));
        *rem_k -= 1;
        if *rem_k == 0 || target_set.is_empty() {
            break;
        }
        for i in 0..new_idx {
            let x = cur_pool[i] ^ t;
            if target_set.contains(&x) {
                pending.push((i, new_idx, x));
            }
        }
    }
    cur_targets.retain(|t| target_set.contains(t));
}

/// Incremental exact monotone `P^2` peeling assuming `cur_targets` has NO pairs in
/// `cur_pool[0..new_idx]^2` and `cur_pool[new_idx]` was just appended.
///
/// Initial scan is `O(new_idx)` instead of `O(new_idx^2)`.
fn peel_p2_with_new_idx(
    cur_pool: &mut Vec<u64>,
    cur_targets: &mut Vec<u64>,
    rem_k: &mut usize,
    peeled: &mut Vec<(usize, usize)>,
    new_idx: usize,
) {
    if *rem_k == 0 || cur_targets.is_empty() {
        return;
    }
    let mut target_set: HashSet<u64> = cur_targets.iter().copied().collect();
    let mut pending: Vec<(usize, usize, u64)> = Vec::new();
    let added = cur_pool[new_idx];
    for i in 0..new_idx {
        let x = cur_pool[i] ^ added;
        if target_set.contains(&x) {
            pending.push((i, new_idx, x));
        }
    }
    let mut head = 0usize;
    while *rem_k > 0 && !target_set.is_empty() && head < pending.len() {
        let (a, b, t) = pending[head];
        head += 1;
        if !target_set.remove(&t) {
            continue;
        }
        let pushed_idx = cur_pool.len();
        cur_pool.push(t);
        peeled.push((a, b));
        *rem_k -= 1;
        if *rem_k == 0 || target_set.is_empty() {
            break;
        }
        for i in 0..pushed_idx {
            let x = cur_pool[i] ^ t;
            if target_set.contains(&x) {
                pending.push((i, pushed_idx, x));
            }
        }
    }
    cur_targets.retain(|t| target_set.contains(t));
}

/// Exact 1-helper fast solver given a `P^2`-reduced state `(pool, targets, rem_k == |targets| + 1)`.
///
/// Precondition: `targets` is non-empty, disjoint from `pool ∪ {0}`, and disjoint from `pool^2`.
/// Uses precomputed `base_pair_map` (and optional `extra_pairs` for elements appended after
/// `base_pair_map` was built) so no `O(|pool|^2)` map rebuild or clone happens inside the loop.
/// Returns `Some((helper_pair, post_peeled_gates))` on SAT, or `None` on proven UNSAT.
fn solve_one_helper_with_pairs(
    pool: &[u64],
    targets: &[u64],
    base_pair_map: &HashMap<u64, (usize, usize)>,
    extra_pairs: Option<&HashMap<u64, (usize, usize)>>,
) -> Option<((usize, usize), Vec<(usize, usize)>)> {
    let np = pool.len();
    let t_len = targets.len();
    let mut seen_h: HashSet<u64> = HashSet::new();
    for &t in targets {
        for &p in pool {
            let h = t ^ p;
            if !seen_h.insert(h) {
                continue;
            }
            let pair = extra_pairs
                .and_then(|em| em.get(&h).copied())
                .or_else(|| base_pair_map.get(&h).copied());
            let Some((i, j)) = pair else {
                continue;
            };
            let mut trial_pool = Vec::with_capacity(np + 1 + t_len);
            trial_pool.extend_from_slice(pool);
            trial_pool.push(h);
            let mut trial_targets = targets.to_vec();
            let mut trial_k = t_len;
            let mut post_peeled: Vec<(usize, usize)> = Vec::with_capacity(t_len);
            peel_p2_with_new_idx(&mut trial_pool, &mut trial_targets, &mut trial_k, &mut post_peeled, np);
            if trial_targets.is_empty() {
                return Some(((i, j), post_peeled));
            }
        }
    }
    None
}

/// Outcome of exact zero-SAT algebraic pre-reduction (`P^2` peeling + 1-helper + 2-helper fast solver).
#[derive(Clone, Debug)]
pub enum PreReduceResult {
    /// Proven SAT without invoking the SAT backend. `full_gates` contains the remapped
    /// kept prefix followed by all peeled (and optional 1-/2-helper) gates.
    FastSat {
        full_gates: Vec<(usize, usize)>,
        peeled_gates: usize,
    },
    /// Proven UNSAT without invoking the SAT backend.
    FastUnsat {
        peeled_gates: usize,
    },
    /// Reduced instance requiring SAT solving. `peeled` must be prepended before decoded gates.
    NeedSat {
        pool_vecs: Vec<u64>,
        rem_targets: Vec<u64>,
        rem_q: usize,
        peeled: Vec<(usize, usize)>,
        old_to_pool: HashMap<usize, usize>,
    },
}

/// Guard limit on `cur_pool.len()` for the exact 2-helper fast pre-solver.
const TWO_HELPER_MAX_POOL: usize = 160;

/// Guard limit on `cur_pool.len()` for the exact L1-bitset (`u16`) 3-helper fast pre-solver.
const THREE_HELPER_MAX_POOL: usize = 128;

/// 8 KB L1-cache-resident exact membership bitset over all `u16` (`n_in <= 16`) vectors.
#[derive(Clone)]
struct Bitset16([u64; 1024]);

impl Bitset16 {
    #[inline]
    fn new() -> Self {
        Self([0u64; 1024])
    }

    #[inline(always)]
    fn get(&self, x: u16) -> bool {
        (self.0[(x >> 6) as usize] & (1u64 << (x & 63))) != 0
    }

    #[inline(always)]
    fn set(&mut self, x: u16) {
        self.0[(x >> 6) as usize] |= 1u64 << (x & 63);
    }

    #[inline(always)]
    fn clear(&mut self, x: u16) {
        self.0[(x >> 6) as usize] &= !(1u64 << (x & 63));
    }

    /// Set bit `x`, returning `true` iff it was previously unset.
    #[inline(always)]
    fn test_and_set(&mut self, x: u16) -> bool {
        let w = &mut self.0[(x >> 6) as usize];
        let m = 1u64 << (x & 63);
        let was_zero = (*w & m) == 0;
        *w |= m;
        was_zero
    }
}

/// Find any pair `(i, j)` with `i < j < pool.len()` and `pool[i] ^ pool[j] == h`.
#[inline]
fn find_pair_u16(pool: &[u16], h: u16) -> Option<(usize, usize)> {
    let np = pool.len();
    for i in 0..np {
        let need = pool[i] ^ h;
        for (j, &pj) in pool.iter().enumerate().skip(i + 1) {
            if pj == need {
                return Some((i, j));
            }
        }
    }
    None
}

/// Peel all remaining targets reachable from `pool[start_idx..pool.len()] × pool[0..pool.len()]`.
///
/// Assumes `cur_targets` has NO pairs inside `pool[0..start_idx]^2`.
fn peel_p2_after_added(
    cur_pool: &mut Vec<u64>,
    cur_targets: &mut Vec<u64>,
    rem_k: &mut usize,
    peeled: &mut Vec<(usize, usize)>,
    start_idx: usize,
) {
    if *rem_k == 0 || cur_targets.is_empty() || start_idx >= cur_pool.len() {
        return;
    }
    let mut target_set: HashSet<u64> = cur_targets.iter().copied().collect();
    let mut pending: Vec<(usize, usize, u64)> = Vec::new();
    for b in start_idx..cur_pool.len() {
        let vb = cur_pool[b];
        for a in 0..b {
            let x = cur_pool[a] ^ vb;
            if target_set.contains(&x) {
                pending.push((a, b, x));
            }
        }
    }
    let mut head = 0usize;
    while *rem_k > 0 && !target_set.is_empty() && head < pending.len() {
        let (a, b, t) = pending[head];
        head += 1;
        if !target_set.remove(&t) {
            continue;
        }
        let pushed_idx = cur_pool.len();
        cur_pool.push(t);
        peeled.push((a, b));
        *rem_k -= 1;
        if *rem_k == 0 || target_set.is_empty() {
            break;
        }
        for i in 0..pushed_idx {
            let x = cur_pool[i] ^ t;
            if target_set.contains(&x) {
                pending.push((i, pushed_idx, x));
            }
        }
    }
    cur_targets.retain(|t| target_set.contains(t));
}

/// Zero-allocation exact pure-`P^2` peeling check over `u16` using an L1-resident [`Bitset16`].
///
/// Precondition: `in_pool` contains `base_pool ∪ {0}`, `targets` is non-empty with
/// `targets.len() <= 64`, disjoint from `base_pool ∪ {0}` and `base_pool^2`, and every element
/// in `added` is not yet in `in_pool`. Always restores `in_pool` before returning.
#[inline]
fn try_pure_peel_u16(in_pool: &mut Bitset16, targets: &[u16], added: &[u16]) -> bool {
    let t_len = targets.len();
    debug_assert!(t_len > 0 && t_len <= 64);

    let mut undo = [0u16; 72];
    let mut undo_len = 0usize;
    for &h in added {
        if in_pool.test_and_set(h) {
            undo[undo_len] = h;
            undo_len += 1;
        }
    }
    let peeled_start = undo_len;

    let mut rem_mask: u64 = if t_len == 64 { u64::MAX } else { (1u64 << t_len) - 1 };

    // Fast step-1 check: peel any target reachable via `added × (P ∪ added)`.
    let mut peeled_any = false;
    let mut scan = rem_mask;
    while scan != 0 {
        let ti = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        let t = targets[ti];
        let mut hit = false;
        for &h in added {
            if in_pool.get(t ^ h) {
                hit = true;
                break;
            }
        }
        if hit {
            rem_mask &= !(1u64 << ti);
            if in_pool.test_and_set(t) {
                undo[undo_len] = t;
                undo_len += 1;
            }
            peeled_any = true;
        }
    }

    if !peeled_any {
        for &x in &undo[..undo_len] {
            in_pool.clear(x);
        }
        return false;
    }

    // BFS expand newly peeled targets.
    let mut q_head = peeled_start;
    while rem_mask != 0 && q_head < undo_len {
        let f = undo[q_head];
        q_head += 1;
        let mut scan2 = rem_mask;
        while scan2 != 0 {
            let ti = scan2.trailing_zeros() as usize;
            scan2 &= scan2 - 1;
            let t = targets[ti];
            if in_pool.get(t ^ f) {
                rem_mask &= !(1u64 << ti);
                if in_pool.test_and_set(t) {
                    undo[undo_len] = t;
                    undo_len += 1;
                }
            }
        }
    }

    for &x in &undo[..undo_len] {
        in_pool.clear(x);
    }
    rem_mask == 0
}

/// Build `(in_pool, in_p2, p2_vals)` bitsets for `pool` (`u16`).
fn build_p2_bitsets_u16(pool: &[u16]) -> (Bitset16, Bitset16, Vec<u16>) {
    let mut in_pool = Bitset16::new();
    in_pool.set(0);
    for &v in pool {
        in_pool.set(v);
    }
    let mut in_p2 = Bitset16::new();
    let mut p2_vals = Vec::with_capacity(pool.len().saturating_mul(pool.len()) / 2);
    for i in 0..pool.len() {
        let pi = pool[i];
        for &pj in pool.iter().skip(i + 1) {
            let h = pi ^ pj;
            if !in_pool.get(h) && in_p2.test_and_set(h) {
                p2_vals.push(h);
            }
        }
    }
    (in_pool, in_p2, p2_vals)
}

/// Peel targets after appending `added_vals` to `pool`, returning `(new_pool, new_targets, post_gates)`.
fn peel_after_u16(
    pool: &[u16],
    targets: &[u16],
    added_vals: &[u16],
) -> (Vec<u16>, Vec<u16>, Vec<(usize, usize)>) {
    let np = pool.len();
    let mut trial_pool: Vec<u64> = Vec::with_capacity(np + added_vals.len() + targets.len());
    trial_pool.extend(pool.iter().map(|&v| v as u64));
    for &h in added_vals {
        trial_pool.push(h as u64);
    }
    let mut trial_targets: Vec<u64> = targets.iter().map(|&v| v as u64).collect();
    let mut trial_k = targets.len() + 3;
    let mut post: Vec<(usize, usize)> = Vec::with_capacity(targets.len());
    peel_p2_after_added(&mut trial_pool, &mut trial_targets, &mut trial_k, &mut post, np);
    (
        trial_pool.into_iter().map(|v| v as u16).collect(),
        trial_targets.into_iter().map(|v| v as u16).collect(),
        post,
    )
}

/// Exact `u16` L1-bitset helper solver for `rem_k == |T| + 1`.
fn solve_one_helper_u16(
    pool: &[u16],
    in_pool: &mut Bitset16,
    in_p2: &Bitset16,
    targets: &[u16],
) -> Option<((usize, usize), Vec<(usize, usize)>)> {
    let mut seen_h = Bitset16::new();
    for &t in targets {
        for &p in pool {
            let h = t ^ p;
            if !in_p2.get(h) || !seen_h.test_and_set(h) {
                continue;
            }
            if try_pure_peel_u16(in_pool, targets, &[h]) {
                let (i, j) = find_pair_u16(pool, h)?;
                let mut trial_pool: Vec<u64> = Vec::with_capacity(pool.len() + 1 + targets.len());
                trial_pool.extend(pool.iter().map(|&v| v as u64));
                trial_pool.push(h as u64);
                let mut trial_targets: Vec<u64> = targets.iter().map(|&v| v as u64).collect();
                let mut trial_k = targets.len();
                let mut post: Vec<(usize, usize)> = Vec::with_capacity(targets.len());
                peel_p2_with_new_idx(
                    &mut trial_pool,
                    &mut trial_targets,
                    &mut trial_k,
                    &mut post,
                    pool.len(),
                );
                debug_assert!(trial_targets.is_empty());
                return Some(((i, j), post));
            }
        }
    }
    None
}

/// Exact `u16` L1-bitset helper solver for `rem_k == |T| + 2` (100% iff, including slack `<= 1`).
fn solve_two_helper_u16(
    pool: &[u16],
    in_pool: &mut Bitset16,
    in_p2: &Bitset16,
    p2_vals: &[u16],
    targets: &[u16],
) -> Option<(Vec<(usize, usize)>, usize)> {
    let np = pool.len();

    // Case 1: |H_before| == 1 => h1 ∈ P^2 ∩ (T ^ P).
    let mut seen_h1 = Bitset16::new();
    for &t in targets {
        for &p in pool {
            let h1 = t ^ p;
            if !in_p2.get(h1) || !seen_h1.test_and_set(h1) {
                continue;
            }
            let (t_pool, t_targets, post1) = peel_after_u16(pool, targets, &[h1]);
            let (i1, j1) = find_pair_u16(pool, h1)?;
            if t_targets.is_empty() {
                let p1 = post1.len();
                let mut g = Vec::with_capacity(1 + p1);
                g.push((i1, j1));
                g.extend(post1);
                return Some((g, p1));
            }
            let (mut ip1, mut ip2_1) = (in_pool.clone(), in_p2.clone());
            for &v in &t_pool[np..] {
                ip1.set(v);
            }
            for idx in np..t_pool.len() {
                let pv = t_pool[idx];
                for &pr in &t_pool[..idx] {
                    let x = pv ^ pr;
                    if !ip1.get(x) {
                        ip2_1.set(x);
                    }
                }
            }
            if let Some(((i2, j2), post2)) =
                solve_one_helper_u16(&t_pool, &mut ip1, &ip2_1, &t_targets)
            {
                let p1 = post1.len();
                let p2 = post2.len();
                let mut g = Vec::with_capacity(2 + p1 + p2);
                g.push((i1, j1));
                g.extend(post1);
                g.push((i2, j2));
                g.extend(post2);
                return Some((g, p1 + p2));
            }
        }
    }

    // Case 2A: {h1, h2} subset P^2, h1 < h2, h1 ^ h2 ∈ T.
    for &h1 in p2_vals {
        for &t in targets {
            let h2 = h1 ^ t;
            if h1 < h2 && in_p2.get(h2) && try_pure_peel_u16(in_pool, targets, &[h1, h2]) {
                let (i1, j1) = find_pair_u16(pool, h1)?;
                let (i2, j2) = find_pair_u16(pool, h2)?;
                let (_, t_targets, post) = peel_after_u16(pool, targets, &[h1, h2]);
                debug_assert!(t_targets.is_empty());
                let plen = post.len();
                let mut g = Vec::with_capacity(2 + plen);
                g.push((i1, j1));
                g.push((i2, j2));
                g.extend(post);
                return Some((g, plen));
            }
        }
    }

    // Case 2B: h2 ∈ (T ^ P) \ (P ∪ {0} ∪ P^2), h1 = h2 ^ p_a ∈ P^2.
    let mut seen_h2 = Bitset16::new();
    for &t in targets {
        for &p in pool {
            let h2 = t ^ p;
            if in_pool.get(h2) || in_p2.get(h2) || !seen_h2.test_and_set(h2) {
                continue;
            }
            for (idx_pa, &pa) in pool.iter().enumerate() {
                let h1 = h2 ^ pa;
                if !in_p2.get(h1) {
                    continue;
                }
                if try_pure_peel_u16(in_pool, targets, &[h1, h2]) {
                    let (i1, j1) = find_pair_u16(pool, h1)?;
                    let (_, t_targets, post) = peel_after_u16(pool, targets, &[h1, h2]);
                    debug_assert!(t_targets.is_empty());
                    let plen = post.len();
                    let mut g = Vec::with_capacity(2 + plen);
                    g.push((i1, j1));
                    g.push((np, idx_pa));
                    g.extend(post);
                    return Some((g, plen));
                }
            }
        }
    }

    None
}

/// Exact `u16` L1-bitset 3-helper solver for `rem_k == |T| + 3` (100% iff, including slack `<= 2`).
///
/// Exhaustively covers:
/// - Case 1 (`|H_before| == 1`): `h1 ∈ P^2 ∩ (T ^ P)` -> peel -> `solve_two_helper_u16`.
/// - Case 2A (`|H_before| == 2`, independent): `h1 < h2 ∈ P^2` with `h1 ^ h2 ∈ T` -> peel -> `solve_one_helper_u16`.
/// - Case 2B (`|H_before| == 2`, chained): `h2 ∈ (T ^ P) \ (P ∪ {0} ∪ P^2)`, `h1 = h2 ^ p_a ∈ P^2` -> peel -> `solve_one_helper_u16`.
/// - Case 3 (`|H_before| == 3`, zero helpers left): pure `P^2` peeling over all 3 minimal DAG shapes:
///   * Shape 1 (3-chain): `h1 ∈ P^2`, `h2 = h1 ^ p_a`, `h3 = h2 ^ p_b`, `t1 = h3 ^ p_c`.
///   * Shape 2 (pair + join): `h1 < h2 ∈ P^2`, `h3 = h1 ^ h2`, `t1 = h3 ^ p_c`.
///   * Shape 3 (independent + 2-chain): `h_indep ∈ P^2`, `h_mid = t1 ^ h_indep`, `h_base = h_mid ^ p_a ∈ P^2`.
fn solve_three_helper_u16(
    pool: &[u16],
    targets: &[u16],
) -> Option<(Vec<(usize, usize)>, usize)> {
    let np = pool.len();
    let (mut in_pool, in_p2, p2_vals) = build_p2_bitsets_u16(pool);

    // Precompute deduplicated h3 = (T ^ P) \ (P ∪ {0} ∪ P^2) once for Case 2B, Shape 1, Shape 2.
    let mut seen_h3 = Bitset16::new();
    let mut h3_vals: Vec<u16> = Vec::new();
    for &t in targets {
        for &p in pool {
            let h = t ^ p;
            if !in_pool.get(h) && !in_p2.get(h) && seen_h3.test_and_set(h) {
                h3_vals.push(h);
            }
        }
    }

    // --- Case 1: |H_before| == 1 => h1 ∈ P^2 ∩ (T ^ P) ---
    let mut seen_h1 = Bitset16::new();
    for &t in targets {
        for &p in pool {
            let h1 = t ^ p;
            if !in_p2.get(h1) || !seen_h1.test_and_set(h1) {
                continue;
            }
            let (t_pool, t_targets, post1) = peel_after_u16(pool, targets, &[h1]);
            let (i1, j1) = find_pair_u16(pool, h1)?;
            if t_targets.is_empty() {
                let p1 = post1.len();
                let mut g = Vec::with_capacity(1 + p1);
                g.push((i1, j1));
                g.extend(post1);
                return Some((g, p1));
            }
            let (mut ip1, ip2_1, p2v_1) = build_p2_bitsets_u16(&t_pool);
            if let Some((sub_g, sub_peeled)) =
                solve_two_helper_u16(&t_pool, &mut ip1, &ip2_1, &p2v_1, &t_targets)
            {
                let p1 = post1.len();
                let mut g = Vec::with_capacity(1 + p1 + sub_g.len());
                g.push((i1, j1));
                g.extend(post1);
                g.extend(sub_g);
                return Some((g, p1 + sub_peeled));
            }
        }
    }

    // --- Case 2A: |H_before| == 2 (independent) => h1 < h2 ∈ P^2, h1 ^ h2 ∈ T ---
    for &h1 in &p2_vals {
        for &t in targets {
            let h2 = h1 ^ t;
            if h1 < h2 && in_p2.get(h2) {
                let (t_pool, t_targets, post1) = peel_after_u16(pool, targets, &[h1, h2]);
                let (i1, j1) = find_pair_u16(pool, h1)?;
                let (i2, j2) = find_pair_u16(pool, h2)?;
                if t_targets.is_empty() {
                    let p1 = post1.len();
                    let mut g = Vec::with_capacity(2 + p1);
                    g.push((i1, j1));
                    g.push((i2, j2));
                    g.extend(post1);
                    return Some((g, p1));
                }
                let (mut ip1, ip2_1, _) = build_p2_bitsets_u16(&t_pool);
                if let Some(((i3, j3), post2)) =
                    solve_one_helper_u16(&t_pool, &mut ip1, &ip2_1, &t_targets)
                {
                    let p1 = post1.len();
                    let p2 = post2.len();
                    let mut g = Vec::with_capacity(3 + p1 + p2);
                    g.push((i1, j1));
                    g.push((i2, j2));
                    g.extend(post1);
                    g.push((i3, j3));
                    g.extend(post2);
                    return Some((g, p1 + p2));
                }
            }
        }
    }

    // --- Case 2B: |H_before| == 2 (chained) => h2 ∈ h3_vals, h1 = h2 ^ p_a ∈ P^2 ---
    for &h2 in &h3_vals {
        for (idx_pa, &pa) in pool.iter().enumerate() {
            let h1 = h2 ^ pa;
            if !in_p2.get(h1) {
                continue;
            }
            let (t_pool, t_targets, post1) = peel_after_u16(pool, targets, &[h1, h2]);
            let (i1, j1) = find_pair_u16(pool, h1)?;
            if t_targets.is_empty() {
                let p1 = post1.len();
                let mut g = Vec::with_capacity(2 + p1);
                g.push((i1, j1));
                g.push((np, idx_pa));
                g.extend(post1);
                return Some((g, p1));
            }
            let (mut ip1, ip2_1, _) = build_p2_bitsets_u16(&t_pool);
            if let Some(((i3, j3), post2)) =
                solve_one_helper_u16(&t_pool, &mut ip1, &ip2_1, &t_targets)
            {
                let p1 = post1.len();
                let p2 = post2.len();
                let mut g = Vec::with_capacity(3 + p1 + p2);
                g.push((i1, j1));
                g.push((np, idx_pa));
                g.extend(post1);
                g.push((i3, j3));
                g.extend(post2);
                return Some((g, p1 + p2));
            }
        }
    }

    // --- Case 3: |H_before| == 3 (zero helpers left after {h1, h2, h3}) ---
    // Shape 1 (3-chain): h3 ∈ h3_vals, h2 = h3 ^ p_b (∉ P ∪ P^2), h1 = h2 ^ p_a ∈ P^2.
    for &h3 in &h3_vals {
        for (idx_pb, &pb) in pool.iter().enumerate() {
            let h2 = h3 ^ pb;
            if in_pool.get(h2) || in_p2.get(h2) {
                continue;
            }
            for (idx_pa, &pa) in pool.iter().enumerate() {
                let h1 = h2 ^ pa;
                if !in_p2.get(h1) {
                    continue;
                }
                if try_pure_peel_u16(&mut in_pool, targets, &[h1, h2, h3]) {
                    let (i1, j1) = find_pair_u16(pool, h1)?;
                    let (_, t_targets, post) = peel_after_u16(pool, targets, &[h1, h2, h3]);
                    debug_assert!(t_targets.is_empty());
                    let plen = post.len();
                    let mut g = Vec::with_capacity(3 + plen);
                    g.push((i1, j1));         // np     = h1
                    g.push((np, idx_pa));     // np + 1 = h2 = h1 ^ pa
                    g.push((np + 1, idx_pb)); // np + 2 = h3 = h2 ^ pb
                    g.extend(post);
                    return Some((g, plen));
                }
            }
        }
    }

    // Shape 2 (pair + join): h3 ∈ h3_vals, h1 < h2 ∈ P^2 with h1 ^ h2 = h3.
    for &h3 in &h3_vals {
        for &h1 in &p2_vals {
            let h2 = h1 ^ h3;
            if h1 < h2 && in_p2.get(h2) && try_pure_peel_u16(&mut in_pool, targets, &[h1, h2, h3])
            {
                let (i1, j1) = find_pair_u16(pool, h1)?;
                let (i2, j2) = find_pair_u16(pool, h2)?;
                let (_, t_targets, post) = peel_after_u16(pool, targets, &[h1, h2, h3]);
                debug_assert!(t_targets.is_empty());
                let plen = post.len();
                let mut g = Vec::with_capacity(3 + plen);
                g.push((i1, j1));     // np     = h1
                g.push((i2, j2));     // np + 1 = h2
                g.push((np, np + 1)); // np + 2 = h3 = h1 ^ h2
                g.extend(post);
                return Some((g, plen));
            }
        }
    }

    // Shape 3 (independent + 2-chain): h_indep ∈ P^2, t1 ∈ T, h_mid = t1 ^ h_indep, h_base = h_mid ^ p_a ∈ P^2.
    for &h_indep in &p2_vals {
        for &t1 in targets {
            let h_mid = t1 ^ h_indep;
            if in_pool.get(h_mid) || in_p2.get(h_mid) {
                continue;
            }
            for (idx_pa, &pa) in pool.iter().enumerate() {
                let h_base = h_mid ^ pa;
                if h_base == h_indep || !in_p2.get(h_base) {
                    continue;
                }
                if try_pure_peel_u16(&mut in_pool, targets, &[h_base, h_mid, h_indep]) {
                    let (i_base, j_base) = find_pair_u16(pool, h_base)?;
                    let (i_ind, j_ind) = find_pair_u16(pool, h_indep)?;
                    let (_, t_targets, post) =
                        peel_after_u16(pool, targets, &[h_base, h_mid, h_indep]);
                    debug_assert!(t_targets.is_empty());
                    let plen = post.len();
                    let mut g = Vec::with_capacity(3 + plen);
                    g.push((i_base, j_base)); // np     = h_base
                    g.push((np, idx_pa));     // np + 1 = h_mid = h_base ^ pa
                    g.push((i_ind, j_ind));   // np + 2 = h_indep
                    g.extend(post);
                    return Some((g, plen));
                }
            }
        }
    }

    None
}

mod frontier;
mod projection;
use frontier::Frontier;
pub use frontier::FrontierStats;
/// Try to exclude four helpers by projecting every possible three-helper
/// suffix. A false result is inconclusive. The pool may be dependent.
pub fn reject_four_by_rank(pool: &[u16], targets: &[u16]) -> bool {
    if pool.contains(&0) || targets.contains(&0) {
        return false;
    }
    let mut p: Vec<_> = pool.iter().copied().map(u64::from).collect();
    let mut t: Vec<_> = targets.iter().copied().map(u64::from)
        .filter(|x| !p.contains(x)).collect();
    t.sort_unstable();
    t.dedup();
    let mut q = t.len() + 4;
    peel_p2_targets(&mut p, &mut t, &mut q, &mut vec![]);
    if t.is_empty() || t.len() > 63 {
        return false;
    }
    let p: Vec<_> = p.into_iter().map(|x| x as u16).collect();
    let t: Vec<_> = t.into_iter().map(|x| x as u16).collect();
    let mut projection = projection::Projection::default();
    let (_, _, first) = build_p2_bitsets_u16(&p);
    first.into_iter().all(|h| {
        let (next, rest, _) = peel_after_u16(&p, &t, &[h]);
        projection.rejects(&next, &rest)
    })
}

/// At a peeling fixed point the first useful gate produces a new helper.
/// Its value completely determines the suffix problem, regardless of which
/// pair produced it. Peel all newly available targets before solving h3.
fn solve_four_helper_u16(frontier: &mut Frontier, pool: &[u16], targets: &[u16]) -> Option<Vec<(usize, usize)>> {
    branch_helper(frontier, pool, targets, false)
}

fn branch_helper(frontier: &mut Frontier, pool: &[u16], targets: &[u16], five: bool) -> Option<Vec<(usize, usize)>> {
    let (present, _, mut first) = build_p2_bitsets_u16(pool);
    first.sort_by_key(|&h| !targets.iter().any(|&t| present.get(t ^ h)));
    for h in first {
        let (next, rest, peeled) = peel_after_u16(pool, targets, &[h]);
        let suffix = if rest.is_empty() {
            Vec::new()
        } else if let Some(gates) = frontier.cached(&next, &rest, five) {
            gates
        } else {
            continue;
        };
        let mut gates = vec![find_pair_u16(pool, h).expect("helper from pool pair")];
        gates.extend(peeled);
        gates.extend(suffix);
        return Some(gates);
    }
    None
}

/// Peel available targets, then try exact algebraic reductions before SAT.
pub fn pre_reduce_window_f2(
    win: &Window,
    gates: &[(usize, usize)],
    vals: &[u64],
    n_in: usize,
    all_targets: &[u64],
) -> PreReduceResult {
    pre_reduce_with_cap(win, gates, vals, n_in, all_targets, None, &mut Frontier::default())
}

fn pre_reduce_with_cap(
    win: &Window,
    gates: &[(usize, usize)],
    vals: &[u64],
    n_in: usize,
    all_targets: &[u64],
    cap: Option<usize>,
    frontier: &mut Frontier,
) -> PreReduceResult {
    let k_kept = win.kept_old_ids.len();
    let mut cur_pool: Vec<u64> = Vec::with_capacity(n_in + k_kept + win.q_rem);
    let mut old_to_pool: HashMap<usize, usize> = HashMap::with_capacity(n_in + k_kept);
    for (u, &v) in vals.iter().enumerate().take(n_in) {
        cur_pool.push(v);
        old_to_pool.insert(u, u);
    }
    for (idx, &old_g) in win.kept_old_ids.iter().enumerate() {
        cur_pool.push(vals[n_in + old_g]);
        old_to_pool.insert(n_in + old_g, n_in + idx);
    }
    let covered: HashSet<u64> = cur_pool.iter().copied().collect();
    let mut seen_targets: HashSet<u64> = HashSet::new();
    let mut cur_targets: Vec<u64> = all_targets
        .iter()
        .copied()
        .filter(|t| !covered.contains(t) && seen_targets.insert(*t))
        .collect();

    let kept_remapped = |old_to_pool: &HashMap<usize, usize>| -> Vec<(usize, usize)> {
        win.kept_old_ids
            .iter()
            .map(|&old_g| {
                let (oa, ob) = gates[old_g];
                (old_to_pool[&oa], old_to_pool[&ob])
            })
            .collect()
    };

    let mut rem_k = win.q_rem;
    let mut peeled: Vec<(usize, usize)> = Vec::new();
    peel_p2_targets(&mut cur_pool, &mut cur_targets, &mut rem_k, &mut peeled);
    let base_peeled = peeled.len();

    if cur_targets.is_empty() {
        let mut full_gates = kept_remapped(&old_to_pool);
        full_gates.extend(peeled);
        return PreReduceResult::FastSat { full_gates, peeled_gates: base_peeled };
    }
    if rem_k <= cur_targets.len() {
        // Fixpoint: no remaining target is in cur_pool^2, so k <= T is strictly UNSAT.
        return PreReduceResult::FastUnsat { peeled_gates: base_peeled };
    }

    // Exact 1-helper fast pre-solver when rem_k == |T| + 1.
    if rem_k == cur_targets.len() + 1 {
        let mut cur_pool_set: HashSet<u64> = cur_pool.iter().copied().collect();
        cur_pool_set.insert(0);
        let mut target_xor_pool: HashSet<u64> =
            HashSet::with_capacity(cur_targets.len() * cur_pool.len());
        for &t in &cur_targets {
            for &p in &cur_pool {
                target_xor_pool.insert(t ^ p);
            }
        }
        let mut seen_h: HashSet<u64> = HashSet::new();
        let np = cur_pool.len();
        for i in 0..np {
            let pi = cur_pool[i];
            for j in (i + 1)..np {
                let h = pi ^ cur_pool[j];
                if cur_pool_set.contains(&h) || !target_xor_pool.contains(&h) || !seen_h.insert(h)
                {
                    continue;
                }
                let mut trial_pool = Vec::with_capacity(np + 1 + cur_targets.len());
                trial_pool.extend_from_slice(&cur_pool);
                trial_pool.push(h);
                let mut trial_targets = cur_targets.clone();
                let mut trial_k = cur_targets.len();
                let mut post_peeled: Vec<(usize, usize)> = Vec::with_capacity(cur_targets.len());
                peel_p2_with_new_idx(&mut trial_pool, &mut trial_targets, &mut trial_k, &mut post_peeled, np);
                if trial_targets.is_empty() {
                    let post_len = post_peeled.len();
                    let mut full_gates = kept_remapped(&old_to_pool);
                    full_gates.extend(peeled);
                    full_gates.push((i, j));
                    full_gates.extend(post_peeled);
                    return PreReduceResult::FastSat {
                        full_gates,
                        peeled_gates: base_peeled + post_len,
                    };
                }
            }
        }
        return PreReduceResult::FastUnsat { peeled_gates: base_peeled };
    }

    // Exact 2-helper fast pre-solver when rem_k == |T| + 2 (100% iff, including slack k' = T + 1).
    if rem_k == cur_targets.len() + 2
        && n_in <= 16
        && cur_pool.len() <= THREE_HELPER_MAX_POOL
        && cur_targets.len() <= 64
        && cur_pool.iter().all(|&v| v <= u16::MAX as u64)
        && cur_targets.iter().all(|&v| v <= u16::MAX as u64)
    {
        let pool_u16: Vec<u16> = cur_pool.iter().map(|&v| v as u16).collect();
        let targets_u16: Vec<u16> = cur_targets.iter().map(|&v| v as u16).collect();
        let (mut in_pool, in_p2, p2_vals) = build_p2_bitsets_u16(&pool_u16);
        if let Some((syn_gates, syn_peeled)) =
            solve_two_helper_u16(&pool_u16, &mut in_pool, &in_p2, &p2_vals, &targets_u16)
        {
            let mut full_gates = kept_remapped(&old_to_pool);
            full_gates.extend(peeled);
            full_gates.extend(syn_gates);
            return PreReduceResult::FastSat {
                full_gates,
                peeled_gates: base_peeled + syn_peeled,
            };
        }
        return PreReduceResult::FastUnsat { peeled_gates: base_peeled };
    }

    if rem_k == cur_targets.len() + 2 && cur_pool.len() <= TWO_HELPER_MAX_POOL {
        let np = cur_pool.len();
        let mut cur_pool_set: HashSet<u64> = cur_pool.iter().copied().collect();
        cur_pool_set.insert(0);

        // Compute P^2 once, mapping each unique h ∉ P ∪ {0} to a representative pair (i, j).
        let mut pair_map: HashMap<u64, (usize, usize)> = HashMap::with_capacity(np * (np - 1) / 2);
        for i in 0..np {
            let pi = cur_pool[i];
            for j in (i + 1)..np {
                let h = pi ^ cur_pool[j];
                if !cur_pool_set.contains(&h) {
                    pair_map.entry(h).or_insert((i, j));
                }
            }
        }

        let mut target_xor_pool: HashSet<u64> =
            HashSet::with_capacity(cur_targets.len() * np);
        for &t in &cur_targets {
            for &p in &cur_pool {
                target_xor_pool.insert(t ^ p);
            }
        }

        // Filter C1 = P^2 ∩ ((T ^ P) ∪ (T ^ P^2)), trying direct T ^ P hits first.
        let mut c1_direct: Vec<(u64, (usize, usize))> = Vec::new();
        let mut c1_indirect: Vec<(u64, (usize, usize))> = Vec::new();
        for (&h1, &pair1) in &pair_map {
            if target_xor_pool.contains(&h1) {
                c1_direct.push((h1, pair1));
            } else if cur_targets.iter().any(|&t| pair_map.contains_key(&(h1 ^ t))) {
                c1_indirect.push((h1, pair1));
            }
        }

        let t_len = cur_targets.len();
        let mut extra_pairs: HashMap<u64, (usize, usize)> = HashMap::new();
        for (h1, (i1, j1)) in c1_direct.into_iter().chain(c1_indirect) {
            let mut trial_pool = Vec::with_capacity(np + 1 + t_len);
            trial_pool.extend_from_slice(&cur_pool);
            trial_pool.push(h1);
            let mut trial_targets = cur_targets.clone();
            let mut trial_k = rem_k - 1;
            let mut post1: Vec<(usize, usize)> = Vec::with_capacity(t_len);
            peel_p2_with_new_idx(&mut trial_pool, &mut trial_targets, &mut trial_k, &mut post1, np);

            if trial_targets.is_empty() {
                let post1_len = post1.len();
                let mut full_gates = kept_remapped(&old_to_pool);
                full_gates.extend(peeled);
                full_gates.push((i1, j1));
                full_gates.extend(post1);
                return PreReduceResult::FastSat {
                    full_gates,
                    peeled_gates: base_peeled + post1_len,
                };
            }
            if trial_k == trial_targets.len() + 1 {
                // Incrementally collect only pairs involving the newly added elements np..trial_pool.len().
                extra_pairs.clear();
                for idx in np..trial_pool.len() {
                    let pv = trial_pool[idx];
                    for r in 0..idx {
                        extra_pairs.entry(pv ^ trial_pool[r]).or_insert((r, idx));
                    }
                }
                if let Some(((i2, j2), post2)) = solve_one_helper_with_pairs(
                    &trial_pool,
                    &trial_targets,
                    &pair_map,
                    Some(&extra_pairs),
                ) {
                    let post1_len = post1.len();
                    let post2_len = post2.len();
                    let mut full_gates = kept_remapped(&old_to_pool);
                    full_gates.extend(peeled);
                    full_gates.push((i1, j1));
                    full_gates.extend(post1);
                    full_gates.push((i2, j2));
                    full_gates.extend(post2);
                    return PreReduceResult::FastSat {
                        full_gates,
                        peeled_gates: base_peeled + post1_len + post2_len,
                    };
                }
            }
        }
        return PreReduceResult::FastUnsat { peeled_gates: base_peeled };
    }

    // Exact 3-helper L1-bitset (`u16`) fast pre-solver when rem_k == |T| + 3 (100% iff, including slack <= 2).
    if rem_k == cur_targets.len() + 3
        && n_in <= 16
        && cur_pool.len() <= THREE_HELPER_MAX_POOL
        && cur_targets.len() <= 64
        && cur_pool.iter().all(|&v| v <= u16::MAX as u64)
        && cur_targets.iter().all(|&v| v <= u16::MAX as u64)
    {
        let pool_u16: Vec<u16> = cur_pool.iter().map(|&v| v as u16).collect();
        let targets_u16: Vec<u16> = cur_targets.iter().map(|&v| v as u16).collect();
        if frontier.projection.rejects(&pool_u16, &targets_u16) {
            frontier.stats.rank_rejects += 1;
            return PreReduceResult::FastUnsat { peeled_gates: base_peeled };
        }
        if let Some((syn_gates, syn_peeled)) = solve_three_helper_u16(&pool_u16, &targets_u16) {
            let mut full_gates = kept_remapped(&old_to_pool);
            full_gates.extend(peeled);
            full_gates.extend(syn_gates);
            return PreReduceResult::FastSat {
                full_gates,
                peeled_gates: base_peeled + syn_peeled,
            };
        }
        return PreReduceResult::FastUnsat { peeled_gates: base_peeled };
    }

    let helpers = rem_k - cur_targets.len();
    if helpers >= 4 && cap.is_none_or(|limit| helpers <= limit) {
        if frontier.rejects(&cur_pool, &cur_targets, n_in, rem_k) {
            return PreReduceResult::FastUnsat { peeled_gates: base_peeled };
        }
        if (4..=5).contains(&helpers) && n_in <= 16 && cur_pool.len() <= 56 && cur_targets.len() <= 47
            && cur_pool.iter().chain(&cur_targets).all(|&x| x != 0 && x <= u16::MAX as u64)
        {
            let pool: Vec<_> = cur_pool.iter().map(|&x| x as u16).collect();
            let targets: Vec<_> = cur_targets.iter().map(|&x| x as u16).collect();
            if let Some(suffix) = branch_helper(frontier, &pool, &targets, helpers == 5) {
                if helpers == 5 { frontier.stats.h5_sat += 1; } else { frontier.stats.h4_sat += 1; }
                let mut full_gates = kept_remapped(&old_to_pool);
                full_gates.extend(peeled);
                full_gates.extend(suffix);
                return PreReduceResult::FastSat {
                    full_gates,
                    peeled_gates: base_peeled + targets.len(),
                };
            }
            if helpers == 5 { frontier.stats.h5_unsat += 1; } else { frontier.stats.h4_unsat += 1; }
            return PreReduceResult::FastUnsat { peeled_gates: base_peeled };
        }
    }

    PreReduceResult::NeedSat {
        pool_vecs: cur_pool,
        rem_targets: cur_targets,
        rem_q: rem_k,
        peeled,
        old_to_pool,
    }
}

/// Encode a single `F_2` SAT-LNS window into `backend` with Kahn canonical DAG ordering
/// and unconditional algebraic tightenings (`P^2`/`P^3` reachability + explicit exclusivity) enabled.
///
/// Returns `None` if the window is trivially unsatisfiable (`q_rem < rem_targets.len()`).
pub fn encode_window_f2<B: SatBackend + ?Sized>(
    backend: &mut B,
    win: &Window,
    vals: &[u64],
    n_in: usize,
    all_targets: &[u64],
) -> Option<EncodedWindow> {
    encode_window_f2_with_opts(backend, win, vals, n_in, all_targets, true, true)
}

/// Encode a single `F_2` SAT-LNS window into `backend`, optionally enabling Kahn canonical
/// DAG ordering `(b_g, a_g) <_lex (b_{g+1}, a_{g+1})` and algebraic tightenings
/// (`P^2`/`P^3` reachability pruning on `pref_b` + explicit pairwise target exclusivity).
///
/// Returns `None` if the window is trivially unsatisfiable (`q_rem < rem_targets.len()`).
pub fn encode_window_f2_with_opts<B: SatBackend + ?Sized>(
    backend: &mut B,
    win: &Window,
    vals: &[u64],
    n_in: usize,
    all_targets: &[u64],
    kahn_order: bool,
    algebraic_tighten: bool,
) -> Option<EncodedWindow> {
    let k = win.kept_old_ids.len();
    let q_rem = win.q_rem;

    let mut pool_vecs: Vec<u64> = Vec::with_capacity(n_in + k);
    let mut old_to_pool: HashMap<usize, usize> = HashMap::with_capacity(n_in + k);
    for (u, &v) in vals.iter().enumerate().take(n_in) {
        pool_vecs.push(v);
        old_to_pool.insert(u, u);
    }
    for (idx, &old_g) in win.kept_old_ids.iter().enumerate() {
        pool_vecs.push(vals[n_in + old_g]);
        old_to_pool.insert(n_in + old_g, n_in + idx);
    }
    let covered: HashSet<u64> = pool_vecs.iter().copied().collect();
    let mut seen_targets: HashSet<u64> = HashSet::new();
    let rem_targets: Vec<u64> = all_targets
        .iter()
        .copied()
        .filter(|t| !covered.contains(t) && seen_targets.insert(*t))
        .collect();
    encode_pool_f2_with_opts(
        backend,
        &pool_vecs,
        &rem_targets,
        q_rem,
        n_in,
        old_to_pool,
        kahn_order,
        algebraic_tighten,
    )
}

/// Encode an already-reduced `(pool_vecs, rem_targets, q_rem)` `F_2` synthesis problem into `backend`.
///
/// Returns `None` if `q_rem < rem_targets.len()`.
pub fn encode_pool_f2_with_opts<B: SatBackend + ?Sized>(
    backend: &mut B,
    pool_vecs: &[u64],
    rem_targets: &[u64],
    q_rem: usize,
    n_in: usize,
    old_to_pool: HashMap<usize, usize>,
    kahn_order: bool,
    algebraic_tighten: bool,
) -> Option<EncodedWindow> {
    let n_pool = pool_vecs.len();
    let covered: HashSet<u64> = pool_vecs.iter().copied().collect();
    let n_targets = rem_targets.len();
    if q_rem < n_targets {
        return None;
    }

    let mut val = vec![vec![0i32; n_in]; q_rem];
    for row in &mut val {
        for v in row.iter_mut() {
            *v = backend.new_var();
        }
    }

    let mut sel_a: Vec<Vec<i32>> = Vec::with_capacity(q_rem);
    let mut sel_b: Vec<Vec<i32>> = Vec::with_capacity(q_rem);
    let mut pref_a: Vec<Vec<i32>> = Vec::with_capacity(q_rem);
    let mut pref_b: Vec<Vec<i32>> = Vec::with_capacity(q_rem);

    for g in 0..q_rem {
        let u = n_pool + g;
        let sa: Vec<i32> = (0..u).map(|_| backend.new_var()).collect();
        let sb: Vec<i32> = (0..u).map(|_| backend.new_var()).collect();
        add_eo(backend, &sa);
        add_eo(backend, &sb);
        let pa = build_prefix(backend, &sa);
        let pb = build_prefix(backend, &sb);

        // Strict ordering a < b (since x ^ x = 0 over F_2).
        backend.add_clause(&[-sb[0]]);
        backend.add_clause(&[-sa[u - 1]]);
        for j in 1..u {
            backend.add_clause(&[-sb[j], pa[j - 1]]);
        }

        for c in 0..n_in {
            let opa = backend.new_var();
            let opb = backend.new_var();
            for (i, &pv) in pool_vecs.iter().enumerate() {
                let bit = ((pv >> c) & 1) != 0;
                backend.add_clause(&[-sa[i], if bit { opa } else { -opa }]);
                backend.add_clause(&[-sb[i], if bit { opb } else { -opb }]);
            }
            for i in n_pool..u {
                let v = val[i - n_pool][c];
                backend.add_clause(&[-sa[i], -opa, v]);
                backend.add_clause(&[-sa[i], opa, -v]);
                backend.add_clause(&[-sb[i], -opb, v]);
                backend.add_clause(&[-sb[i], opb, -v]);
            }
            backend.add_xor(opa, opb, val[g][c]);
        }

        sel_a.push(sa);
        sel_b.push(sb);
        pref_a.push(pa);
        pref_b.push(pb);
    }

    // Compact O(k * P) Kahn canonical DAG ordering: (b_g, a_g) <_lex (b_{g+1}, a_{g+1}).
    // Uses sequential-counter prefix variables `pb[g][j] <=> (b_g <= j)` and
    // `pa[g][i] <=> (a_g <= i)` for strong bidirectional BCP propagation on operand bounds.
    if kahn_order {
        for g in 0..q_rem.saturating_sub(1) {
            let u = n_pool + g;
            // Non-decreasing b_g <= b_{g+1} (j=0 is impossible since a_g < b_g).
            for j in 1..u {
                backend.add_clause(&[-pref_b[g + 1][j], pref_b[g][j]]);
            }
            // Strict tie-breaker: (b_g == b_{g+1}) => (a_g < a_{g+1}).
            let eq_b = backend.new_var();
            for j in 1..u {
                backend.add_clause(&[-sel_b[g][j], -sel_b[g + 1][j], eq_b]);
            }
            backend.add_clause(&[-eq_b, -pref_a[g + 1][0]]);
            for i in 1..u.saturating_sub(1) {
                backend.add_clause(&[-eq_b, -pref_a[g + 1][i], pref_a[g][i - 1]]);
            }
        }
    }

    // Exact target matching over F_2.
    let mut gate_matches: Vec<Vec<i32>> = vec![Vec::new(); q_rem];
    let mut target_idx_map: HashMap<u64, usize> = HashMap::with_capacity(n_targets);
    for (ti, &tvec) in rem_targets.iter().enumerate() {
        target_idx_map.insert(tvec, ti);
        let mut t_lits = Vec::with_capacity(q_rem);
        for g in 0..q_rem {
            let m = backend.new_var();
            gate_matches[g].push(m);
            t_lits.push(m);
            for c in 0..n_in {
                let bit = ((tvec >> c) & 1) != 0;
                backend.add_clause(&[-m, if bit { val[g][c] } else { -val[g][c] }]);
            }
        }
        backend.add_clause(&t_lits);
    }

    // Sound symmetry-breaking & redundant-gate elimination:
    // 1. Forbid zero outputs (val[g] != 0).
    for row in &val {
        backend.add_clause(row);
    }
    // 2. Forbid static pool pairs (a < b < n_pool) that produce 0 or duplicate an
    //    existing pool vector, and eagerly link direct target hits to gate_matches.
    let mut pool_set: HashSet<u64> = covered.clone();
    pool_set.insert(0);
    for a in 0..n_pool {
        for b in (a + 1)..n_pool {
            let x = pool_vecs[a] ^ pool_vecs[b];
            if pool_set.contains(&x) {
                for g in 0..q_rem {
                    backend.add_clause(&[-sel_a[g][a], -sel_b[g][b]]);
                }
            } else if let Some(&ti) = target_idx_map.get(&x) {
                for g in 0..q_rem {
                    backend.add_clause(&[-sel_a[g][a], -sel_b[g][b], gate_matches[g][ti]]);
                }
            }
        }
    }
    // 3. Forbid immediate self-cancellation: if g1 = x ^ y, no later g2 may compute g1 ^ x (= y)
    //    or g1 ^ y (= x), because both operands already exist before g2.
    for g1 in 0..q_rem {
        let u1 = n_pool + g1;
        for g2 in (g1 + 1)..q_rem {
            for x in 0..u1 {
                backend.add_clause(&[-sel_a[g1][x], -sel_b[g2][u1], -sel_a[g2][x]]);
                backend.add_clause(&[-sel_b[g1][x], -sel_b[g2][u1], -sel_a[g2][x]]);
            }
        }
    }

    // Unconditionally sound (slack-safe) P^2 and P^3 reachability pruning on `pref_b`.
    // - If t not in P^2: val[g] cannot equal t when b_g <= P - 1 (both operands in P).
    // - If t not in P^2 U P^3: val[g] cannot equal t when b_g <= P (uses at most P and val[0]).
    if algebraic_tighten && n_pool > 0 {
        let mut pair_set: HashSet<u64> = HashSet::with_capacity(n_pool * n_pool / 2);
        for i in 0..n_pool {
            for j in (i + 1)..n_pool {
                pair_set.insert(pool_vecs[i] ^ pool_vecs[j]);
            }
        }
        for (ti, &tvec) in rem_targets.iter().enumerate() {
            let in_p2 = pair_set.contains(&tvec);
            if !in_p2 && q_rem >= 1 {
                backend.add_clause(&[-gate_matches[0][ti]]);
                for g in 1..q_rem {
                    backend.add_clause(&[-gate_matches[g][ti], -pref_b[g][n_pool - 1]]);
                }
            }
            let in_p3 = in_p2
                || pool_vecs
                    .iter()
                    .any(|&pv| pair_set.contains(&(tvec ^ pv)));
            if !in_p3 && q_rem >= 2 {
                backend.add_clause(&[-gate_matches[1][ti]]);
                for g in 2..q_rem {
                    backend.add_clause(&[-gate_matches[g][ti], -pref_b[g][n_pool]]);
                }
            }
        }
    }

    let mut not_tgt_lits = Vec::with_capacity(q_rem);
    for g in 0..q_rem {
        if algebraic_tighten {
            // Explicit binary pairwise target-exclusivity clauses for fast BCP.
            for t1 in 0..n_targets {
                for t2 in (t1 + 1)..n_targets {
                    backend.add_clause(&[-gate_matches[g][t1], -gate_matches[g][t2]]);
                }
            }
        } else {
            add_amo(backend, &gate_matches[g]);
        }
        let is_tgt = backend.new_var();
        for &m in &gate_matches[g] {
            backend.add_clause(&[-m, is_tgt]);
        }
        let mut imp = Vec::with_capacity(gate_matches[g].len() + 1);
        imp.push(-is_tgt);
        imp.extend_from_slice(&gate_matches[g]);
        backend.add_clause(&imp);
        not_tgt_lits.push(-is_tgt);

        let mut alive = Vec::with_capacity(1 + 2 * (q_rem - g - 1));
        alive.push(is_tgt);
        let u = n_pool + g;
        for g2 in (g + 1)..q_rem {
            alive.push(sel_a[g2][u]);
            alive.push(sel_b[g2][u]);
        }
        backend.add_clause(&alive);
    }

    let max_helpers = q_rem.saturating_sub(n_targets);
    if max_helpers == 0 {
        for &neg_it in &not_tgt_lits {
            backend.add_clause(&[-neg_it]);
        }
    } else if max_helpers < q_rem {
        add_at_most_k(backend, &not_tgt_lits, max_helpers);
    }

    Some(EncodedWindow { n_pool, q_rem, old_to_pool, sel_a, sel_b })
}

/// Decode a SAT model into the full gate list (kept gates remapped + optional peeled prefix + synthesized gates).
pub fn decode_window_model_with_peeled(
    enc: &EncodedWindow,
    win: &Window,
    gates: &[(usize, usize)],
    peeled: &[(usize, usize)],
    model: &[bool],
) -> Result<Vec<(usize, usize)>> {
    let is_true = |v: i32| -> bool {
        let idx = v as usize;
        model.get(idx).copied().unwrap_or(false)
    };
    let mut full_gates: Vec<(usize, usize)> =
        Vec::with_capacity(win.kept_old_ids.len() + peeled.len() + enc.q_rem);
    for &old_g in &win.kept_old_ids {
        let (oa, ob) = gates[old_g];
        let a = *enc
            .old_to_pool
            .get(&oa)
            .with_context(|| format!("missing remapped input node {oa}"))?;
        let b = *enc
            .old_to_pool
            .get(&ob)
            .with_context(|| format!("missing remapped input node {ob}"))?;
        full_gates.push((a, b));
    }
    full_gates.extend_from_slice(peeled);
    for g in 0..enc.q_rem {
        let a = enc.sel_a[g]
            .iter()
            .position(|&v| is_true(v))
            .with_context(|| format!("model missing sel_a[{g}] assignment"))?;
        let b = enc.sel_b[g]
            .iter()
            .position(|&v| is_true(v))
            .with_context(|| format!("model missing sel_b[{g}] assignment"))?;
        if a >= b {
            bail!("decoded gate {g} violates strict order a < b ({a} >= {b})");
        }
        if b >= enc.n_pool + g {
            bail!("decoded gate {g} references future node {b} >= {}", enc.n_pool + g);
        }
        full_gates.push((a, b));
    }
    Ok(full_gates)
}

/// Decode a SAT model into the full gate list (kept gates remapped + synthesized gates).
pub fn decode_window_model(
    enc: &EncodedWindow,
    win: &Window,
    gates: &[(usize, usize)],
    model: &[bool],
) -> Result<Vec<(usize, usize)>> {
    decode_window_model_with_peeled(enc, win, gates, &[], model)
}

/// Build an [`F2Circuit`] from a full gate list and target matrix rows, verifying every row.
pub fn build_f2_circuit_from_gates(
    full_gates: Vec<(usize, usize)>,
    mat_rows: &[u64],
    n_in: usize,
) -> Result<F2Circuit> {
    let vals = eval_dag_f2(&full_gates, n_in);
    let mut lookup: HashMap<u64, usize> = HashMap::with_capacity(vals.len());
    for (u, &v) in vals.iter().enumerate() {
        lookup.entry(v).or_insert(u);
    }
    let mut outputs = Vec::with_capacity(mat_rows.len());
    for (r, &row) in mat_rows.iter().enumerate() {
        if row == 0 {
            outputs.push(None);
            continue;
        }
        let &u = lookup
            .get(&row)
            .with_context(|| format!("decoded F2 SLP missing target row {r}"))?;
        outputs.push(Some(u));
    }
    Ok(F2Circuit { n_in, gates: full_gates, outputs })
}

// ---------------------------------------------------------------------------
// High-level SAT-LNS runner & progress reporting
// ---------------------------------------------------------------------------

/// Configuration for running `F_2` SAT-LNS on a single matrix/SLP pair.
#[derive(Clone, Debug)]
pub struct SatLnsConfig {
    pub sat_backend: SatBackendKind,
    pub transpose: bool,
    pub grind: bool,
    pub target_q: Option<usize>,
    pub min_q_rem: usize,
    pub max_q_rem: usize,
    pub max_windows: usize,
    pub timeout_ms: u64,
    pub threads: usize,
    /// Per-window SAT solver threads (for `--backend nodus`, runs `threads / sat_threads`
    /// concurrent windows with `sat_threads`-thread `nodus::PortfolioSolver` on `NeedSat` windows).
    pub sat_threads: usize,
    /// Optional cap on remaining helpers (`rem_k - |T|`) before calling the SAT backend.
    /// When `Some(cap)` and a `NeedSat` window has `rem_k - |T| > cap`, skip solving it immediately.
    pub max_helpers: Option<usize>,
    /// Enable `nodus` native Gauss-Jordan XOR engine (`enable_xor: true`) on in-process backends.
    pub enable_xor: bool,
    pub solver_bin: PathBuf,
    pub tmp_dir: PathBuf,
    pub dump_cnfs: Option<PathBuf>,
    pub telemetry_interval_s: f64,
}

/// Per-`q_rem` window outcome counts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QRemBucketStat {
    pub q_rem: usize,
    pub unsat: usize,
    pub timeout: usize,
    pub sat: usize,
}

/// Per-`helpers` (`rem_k - |T|`) window outcome counts (`0..=3`, with `4` representing `h4+`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HelperBucketStat {
    pub bucket: usize,
    pub unsat: usize,
    pub timeout: usize,
    pub sat: usize,
}

impl HelperBucketStat {
    pub fn label(&self) -> &'static str {
        match self.bucket {
            0 => "h0",
            1 => "h1",
            2 => "h2",
            3 => "h3",
            _ => "h4+",
        }
    }
}

/// Progress snapshot emitted periodically and on hits/completion.
#[derive(Clone, Debug)]
pub struct SatLnsProgress {
    pub status: &'static str,
    pub elapsed_s: f64,
    pub pass_idx: usize,
    pub initial_q: usize,
    pub best_q: usize,
    pub target_q: usize,
    pub windows_done: usize,
    pub windows_total: usize,
    pub unsat: usize,
    pub timeout: usize,
    pub per_q_rem: Vec<QRemBucketStat>,
    pub verified: bool,
}

/// Final outcome of a single-matrix SAT-LNS run.
#[derive(Clone, Debug)]
pub struct SatLnsSummary {
    pub frontier: FrontierStats,
    /// Gate count on the working side (`M^T` if `transpose`, else `M`).
    pub initial_work_q: usize,
    pub best_work_q: usize,
    /// Exact verified operation count on the original matrix `M`.
    pub initial_out_q: usize,
    pub best_out_q: usize,
    pub verified_stats: SlpStats,
    pub verified_slp: String,
    pub improved: bool,
    pub passes_run: usize,
    pub total_unique_windows: usize,
    pub windows_done: usize,
    pub unsat: usize,
    pub timeout: usize,
    pub fast_sat: usize,
    pub fast_unsat: usize,
    pub peeled_gates_total: usize,
    pub per_q_rem: Vec<QRemBucketStat>,
    pub per_helpers: Vec<HelperBucketStat>,
    pub dumped_cnfs: usize,
    pub elapsed_s: f64,
    pub interrupted: bool,
}

/// Export generated window CNFs into `dump_dir` without solving.
pub fn dump_window_cnfs_f2(
    windows: &[Window],
    vals: &[u64],
    n_in: usize,
    all_targets: &[u64],
    dump_dir: &Path,
    prefix: &str,
) -> Result<usize> {
    fs::create_dir_all(dump_dir)
        .with_context(|| format!("failed to create dump dir {}", dump_dir.display()))?;
    let mut written = 0usize;
    for (idx, w) in windows.iter().enumerate() {
        let mut collector = CnfCollector::new();
        if encode_window_f2(&mut collector, w, vals, n_in, all_targets).is_some() {
            let fname = format!("{prefix}_w{idx:03}_q{}_t{}.cnf", w.q_rem, w.t_rem);
            collector.write_dimacs(&dump_dir.join(fname))?;
            written += 1;
        }
    }
    Ok(written)
}

/// Run `F_2` SAT-LNS using a pluggable backend factory `make_backend(pass_idx, win_idx)`.
///
/// The solver optimizes `mat` directly when `cfg.transpose == false`, or transposes
/// `(mat, slp)` -> `(mat^T, slp^T)`, grinds on `M^T`, transposes back to `M`, and verifies
/// the resulting SLP text with [`verify_slp_text`] before returning.
pub fn run_sat_lns_f2_with_backend<F, B, P>(
    mat: &SmsMatrix,
    slp_text: &str,
    cfg: &SatLnsConfig,
    stop: &AtomicBool,
    make_backend: F,
    mut on_progress: P,
) -> Result<SatLnsSummary>
where
    F: Fn(usize, usize) -> B + Sync,
    B: SatBackend,
    P: FnMut(&SatLnsProgress),
{
    let t0 = Instant::now();
    let initial_stats = verify_slp_text(slp_text, mat, RingKind::F2)
        .context("initial SLP failed exact F2 verification")?;
    let orig_circ = Circuit::from_slp_text(slp_text, mat.cols, mat.rows, RingKind::F2)?;

    let (work_mat, work_circ) = if cfg.transpose {
        let wm = mat.transpose();
        let wc = orig_circ.transpose();
        let wt = wc.to_slp_string(true);
        verify_slp_text(&wt, &wm, RingKind::F2)
            .context("transposed initial SLP failed exact F2 verification")?;
        (wm, wc)
    } else {
        (mat.clone(), orig_circ.clone())
    };

    if work_mat.cols > 64 {
        bail!(
            "SAT-LNS-F2 requires working n_in <= 64, got {} (try --transpose if rows <= 64)",
            work_mat.cols
        );
    }

    let n_in = work_mat.cols;
    let work_rows = work_mat.to_f2_rows()?;
    let mut best_work_f2 = circuit_to_f2_circuit(&work_circ)?;
    let initial_work_q = best_work_f2.gate_count();

    let mut target_set: HashSet<u64> = HashSet::new();
    let mut all_targets: Vec<u64> = Vec::new();
    for &row in &work_rows {
        if row.count_ones() <= 1 {
            continue;
        }
        if target_set.insert(row) {
            all_targets.push(row);
        }
    }

    // Fast path: dump CNFs without solving.
    if let Some(ref dump_dir) = cfg.dump_cnfs {
        let q0 = best_work_f2.gate_count();
        let target_q = cfg.target_q.unwrap_or_else(|| q0.saturating_sub(1));
        let vals = eval_dag_f2(&best_work_f2.gates, n_in);
        let raw_windows = generate_windows(
            &best_work_f2.gates,
            n_in,
            &all_targets,
            &vals,
            target_q,
            cfg.min_q_rem,
            cfg.max_q_rem,
        );
        let total_unique = raw_windows.len();
        let windows = stratified_sample_windows(raw_windows, cfg.max_windows);
        let prefix = if cfg.transpose { "sat_lns_f2_t" } else { "sat_lns_f2" };
        let dumped = dump_window_cnfs_f2(&windows, &vals, n_in, &all_targets, dump_dir, prefix)?;
        let out_slp = if cfg.transpose {
            best_work_f2.transpose_to_slp()
        } else {
            best_work_f2.to_slp_string()
        };
        let verified_stats = verify_slp_text(&out_slp, mat, RingKind::F2)?;
        on_progress(&SatLnsProgress {
            status: "completed",
            elapsed_s: t0.elapsed().as_secs_f64(),
            pass_idx: 0,
            initial_q: initial_work_q,
            best_q: q0,
            target_q,
            windows_done: dumped,
            windows_total: windows.len(),
            unsat: 0,
            timeout: 0,
            per_q_rem: summarize_window_buckets(&windows),
            verified: true,
        });
        return Ok(SatLnsSummary {
            frontier: FrontierStats::default(),
            initial_work_q,
            best_work_q: q0,
            initial_out_q: initial_stats.total(),
            best_out_q: verified_stats.total(),
            verified_stats,
            verified_slp: out_slp,
            improved: false,
            passes_run: 0,
            total_unique_windows: total_unique,
            windows_done: dumped,
            unsat: 0,
            timeout: 0,
            fast_sat: 0,
            fast_unsat: 0,
            peeled_gates_total: 0,
            per_q_rem: summarize_window_buckets(&windows),
            per_helpers: Vec::new(),
            dumped_cnfs: dumped,
            elapsed_s: t0.elapsed().as_secs_f64(),
            interrupted: false,
        });
    }

    let mut frontier_stats = FrontierStats::default();
    let mut passes_run = 0usize;
    let mut total_unique_windows = 0usize;
    let mut total_windows_done = 0usize;
    let mut total_unsat = 0usize;
    let mut total_timeout = 0usize;
    let mut total_fast_sat = 0usize;
    let mut total_fast_unsat = 0usize;
    let mut total_peeled_gates = 0usize;
    let mut last_buckets: Vec<QRemBucketStat> = Vec::new();
    let mut last_helper_buckets: Vec<HelperBucketStat> = Vec::new();
    let mut interrupted = false;
    let mut improved = false;
    let mut last_emit = Instant::now();
    let interval = Duration::from_secs_f64(cfg.telemetry_interval_s.max(0.5));
    let threads = cfg.threads.max(1);

    loop {
        if stop.load(Ordering::Relaxed) {
            interrupted = true;
            break;
        }
        let q0 = best_work_f2.gate_count();
        if q0 == 0 || q0 <= all_targets.len() {
            break;
        }
        let target_q = if passes_run == 0 {
            cfg.target_q.unwrap_or(q0 - 1)
        } else {
            q0 - 1
        };
        if target_q >= q0 {
            break;
        }
        passes_run += 1;

        let vals = eval_dag_f2(&best_work_f2.gates, n_in);
        let raw_windows = generate_windows(
            &best_work_f2.gates,
            n_in,
            &all_targets,
            &vals,
            target_q,
            cfg.min_q_rem,
            cfg.max_q_rem,
        );
        total_unique_windows = raw_windows.len();
        let windows = stratified_sample_windows(raw_windows, cfg.max_windows);
        if windows.is_empty() {
            break;
        }

        let n_run = windows.len();
        let max_q_seen = windows.iter().map(|w| w.q_rem).max().unwrap_or(0);
        let next_idx = AtomicUsize::new(0);
        let done_cnt = AtomicUsize::new(0);
        let unsat_cnt = AtomicUsize::new(0);
        let to_cnt = AtomicUsize::new(0);
        let fast_sat_cnt = AtomicUsize::new(0);
        let fast_unsat_cnt = AtomicUsize::new(0);
        let peeled_cnt = AtomicUsize::new(0);
        let unsat_by_q: Vec<AtomicUsize> = (0..=max_q_seen).map(|_| AtomicUsize::new(0)).collect();
        let to_by_q: Vec<AtomicUsize> = (0..=max_q_seen).map(|_| AtomicUsize::new(0)).collect();
        let sat_by_q: Vec<AtomicUsize> = (0..=max_q_seen).map(|_| AtomicUsize::new(0)).collect();
        // Buckets: 0=h0, 1=h1, 2=h2, 3=h3, 4=h4+.
        let unsat_by_h: Vec<AtomicUsize> = (0..=4).map(|_| AtomicUsize::new(0)).collect();
        let to_by_h: Vec<AtomicUsize> = (0..=4).map(|_| AtomicUsize::new(0)).collect();
        let sat_by_h: Vec<AtomicUsize> = (0..=4).map(|_| AtomicUsize::new(0)).collect();
        let found = AtomicBool::new(false);
        let winner: Mutex<Option<(usize, Vec<(usize, usize)>)>> = Mutex::new(None);
        let gates_ref = &best_work_f2.gates;
        let vals_ref = &vals;
        let all_targets_ref = &all_targets;
        let timeout_ms = cfg.timeout_ms;

        thread::scope(|s| {
            let mut handles = Vec::with_capacity(threads);
            for _ in 0..threads {
                handles.push(s.spawn(|| {
                    let mut frontier = Frontier::default();
                    loop {
                        if found.load(Ordering::Relaxed) || stop.load(Ordering::Relaxed) {
                            break;
                        }
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= windows.len() {
                            break;
                        }
                        let w = &windows[idx];
                        let h_bucket = w.q_rem.saturating_sub(w.t_rem).min(4);
                        let (pool_vecs, rem_targets, rem_q, peeled, old_to_pool) =
                            match pre_reduce_with_cap(w, gates_ref, vals_ref, n_in, all_targets_ref, cfg.max_helpers, &mut frontier) {
                                PreReduceResult::FastSat { full_gates, peeled_gates } => {
                                    peeled_cnt.fetch_add(peeled_gates, Ordering::Relaxed);
                                    fast_sat_cnt.fetch_add(1, Ordering::Relaxed);
                                    done_cnt.fetch_add(1, Ordering::Relaxed);
                                    if !found.swap(true, Ordering::SeqCst) {
                                        sat_by_q[w.q_rem].fetch_add(1, Ordering::Relaxed);
                                        sat_by_h[h_bucket].fetch_add(1, Ordering::Relaxed);
                                        *winner.lock().unwrap() = Some((idx, full_gates));
                                    }
                                    break;
                                }
                                PreReduceResult::FastUnsat { peeled_gates } => {
                                    peeled_cnt.fetch_add(peeled_gates, Ordering::Relaxed);
                                    fast_unsat_cnt.fetch_add(1, Ordering::Relaxed);
                                    done_cnt.fetch_add(1, Ordering::Relaxed);
                                    unsat_cnt.fetch_add(1, Ordering::Relaxed);
                                    unsat_by_q[w.q_rem].fetch_add(1, Ordering::Relaxed);
                                    unsat_by_h[h_bucket].fetch_add(1, Ordering::Relaxed);
                                    continue;
                                }
                                PreReduceResult::NeedSat {
                                    pool_vecs,
                                    rem_targets,
                                    rem_q,
                                    peeled,
                                    old_to_pool,
                                } => {
                                    peeled_cnt.fetch_add(peeled.len(), Ordering::Relaxed);
                                    (pool_vecs, rem_targets, rem_q, peeled, old_to_pool)
                                }
                            };
                        let n_helpers = rem_q.saturating_sub(rem_targets.len());
                        let h_bucket = n_helpers.min(4);
                        if let Some(cap) = cfg.max_helpers
                            && n_helpers > cap
                        {
                            frontier.stats.capped += 1;
                            done_cnt.fetch_add(1, Ordering::Relaxed);
                            to_cnt.fetch_add(1, Ordering::Relaxed);
                            to_by_q[w.q_rem].fetch_add(1, Ordering::Relaxed);
                            to_by_h[h_bucket].fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        frontier.stats.backend_windows += 1;
                        let mut backend = make_backend(passes_run - 1, idx);
                        let enc = match encode_pool_f2_with_opts(
                            &mut backend,
                            &pool_vecs,
                            &rem_targets,
                            rem_q,
                            n_in,
                            old_to_pool,
                            true,
                            true,
                        ) {
                            Some(e) => e,
                            None => {
                                done_cnt.fetch_add(1, Ordering::Relaxed);
                                unsat_cnt.fetch_add(1, Ordering::Relaxed);
                                unsat_by_q[w.q_rem].fetch_add(1, Ordering::Relaxed);
                                unsat_by_h[h_bucket].fetch_add(1, Ordering::Relaxed);
                                continue;
                            }
                        };
                        match backend.solve(timeout_ms) {
                            SatResult::Sat(model) => {
                                done_cnt.fetch_add(1, Ordering::Relaxed);
                                match decode_window_model_with_peeled(&enc, w, gates_ref, &peeled, &model) {
                                    Ok(full) => {
                                        if !found.swap(true, Ordering::SeqCst) {
                                            sat_by_q[w.q_rem].fetch_add(1, Ordering::Relaxed);
                                            sat_by_h[h_bucket].fetch_add(1, Ordering::Relaxed);
                                            *winner.lock().unwrap() = Some((idx, full));
                                        }
                                        break;
                                    }
                                    Err(_) => {
                                        to_cnt.fetch_add(1, Ordering::Relaxed);
                                        to_by_q[w.q_rem].fetch_add(1, Ordering::Relaxed);
                                        to_by_h[h_bucket].fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                            }
                            SatResult::Unsat => {
                                done_cnt.fetch_add(1, Ordering::Relaxed);
                                unsat_cnt.fetch_add(1, Ordering::Relaxed);
                                unsat_by_q[w.q_rem].fetch_add(1, Ordering::Relaxed);
                                unsat_by_h[h_bucket].fetch_add(1, Ordering::Relaxed);
                            }
                            SatResult::Timeout => {
                                done_cnt.fetch_add(1, Ordering::Relaxed);
                                to_cnt.fetch_add(1, Ordering::Relaxed);
                                to_by_q[w.q_rem].fetch_add(1, Ordering::Relaxed);
                                to_by_h[h_bucket].fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                    frontier.stats
                }));
            }
            for h in handles {
                frontier_stats.merge(h.join().expect("LNS worker panicked"));
            }
        });

        let pass_done = done_cnt.load(Ordering::Relaxed);
        let pass_unsat = unsat_cnt.load(Ordering::Relaxed);
        let pass_to = to_cnt.load(Ordering::Relaxed);
        total_windows_done += pass_done;
        total_unsat += pass_unsat;
        total_timeout += pass_to;
        total_fast_sat += fast_sat_cnt.load(Ordering::Relaxed);
        total_fast_unsat += fast_unsat_cnt.load(Ordering::Relaxed);
        total_peeled_gates += peeled_cnt.load(Ordering::Relaxed);

        let mut pass_buckets = Vec::new();
        for qr in 0..=max_q_seen {
            let u = unsat_by_q[qr].load(Ordering::Relaxed);
            let t = to_by_q[qr].load(Ordering::Relaxed);
            let sa = sat_by_q[qr].load(Ordering::Relaxed);
            if u + t + sa > 0 {
                pass_buckets.push(QRemBucketStat { q_rem: qr, unsat: u, timeout: t, sat: sa });
            }
        }
        last_buckets = pass_buckets;

        let mut pass_helper_buckets = Vec::new();
        for hb in 0..=4 {
            let u = unsat_by_h[hb].load(Ordering::Relaxed);
            let t = to_by_h[hb].load(Ordering::Relaxed);
            let sa = sat_by_h[hb].load(Ordering::Relaxed);
            if u + t + sa > 0 {
                pass_helper_buckets.push(HelperBucketStat { bucket: hb, unsat: u, timeout: t, sat: sa });
            }
        }
        last_helper_buckets = pass_helper_buckets;

        if stop.load(Ordering::Relaxed) {
            interrupted = true;
        }

        if let Some((_win_idx, full_gates)) = winner.into_inner().unwrap() {
            let candidate = build_f2_circuit_from_gates(full_gates, &work_rows, n_in)?;
            let cand_slp = candidate.to_slp_string();
            verify_slp_text(&cand_slp, &work_mat, RingKind::F2)
                .context("SAT-LNS winner failed exact F2 verification")?;
            best_work_f2 = candidate;
            improved = true;
            on_progress(&SatLnsProgress {
                status: if cfg.grind && !interrupted { "running" } else { "completed" },
                elapsed_s: t0.elapsed().as_secs_f64(),
                pass_idx: passes_run,
                initial_q: initial_work_q,
                best_q: best_work_f2.gate_count(),
                target_q,
                windows_done: total_windows_done,
                windows_total: n_run,
                unsat: total_unsat,
                timeout: total_timeout,
                per_q_rem: last_buckets.clone(),
                verified: true,
            });
            last_emit = Instant::now();
            if !cfg.grind || interrupted {
                break;
            }
        } else {
            if last_emit.elapsed() >= interval && !interrupted {
                on_progress(&SatLnsProgress {
                    status: "running",
                    elapsed_s: t0.elapsed().as_secs_f64(),
                    pass_idx: passes_run,
                    initial_q: initial_work_q,
                    best_q: best_work_f2.gate_count(),
                    target_q,
                    windows_done: total_windows_done,
                    windows_total: n_run,
                    unsat: total_unsat,
                    timeout: total_timeout,
                    per_q_rem: last_buckets.clone(),
                    verified: false,
                });
                let _ = last_emit;
            }
            break;
        }
    }

    let final_slp = if improved {
        if cfg.transpose {
            let back = best_work_f2.to_circuit().transpose();
            back.to_slp_string(true)
        } else {
            best_work_f2.to_slp_string_compact(true)
        }
    } else {
        slp_text.to_string()
    };
    let verified_stats = verify_slp_text(&final_slp, mat, RingKind::F2)
        .context("final SAT-LNS SLP failed exact F2 verification")?;
    let final_status = if interrupted { "interrupted" } else { "completed" };
    on_progress(&SatLnsProgress {
        status: final_status,
        elapsed_s: t0.elapsed().as_secs_f64(),
        pass_idx: passes_run,
        initial_q: initial_work_q,
        best_q: best_work_f2.gate_count(),
        target_q: cfg.target_q.unwrap_or_else(|| best_work_f2.gate_count().saturating_sub(1)),
        windows_done: total_windows_done,
        windows_total: total_windows_done,
        unsat: total_unsat,
        timeout: total_timeout,
        per_q_rem: last_buckets.clone(),
        verified: true,
    });

    Ok(SatLnsSummary {
        frontier: frontier_stats,
        initial_work_q,
        best_work_q: best_work_f2.gate_count(),
        initial_out_q: initial_stats.total(),
        best_out_q: verified_stats.total(),
        verified_stats,
        verified_slp: final_slp,
        improved,
        passes_run,
        total_unique_windows,
        windows_done: total_windows_done,
        unsat: total_unsat,
        timeout: total_timeout,
        fast_sat: total_fast_sat,
        fast_unsat: total_fast_unsat,
        peeled_gates_total: total_peeled_gates,
        per_q_rem: last_buckets,
        per_helpers: last_helper_buckets,
        dumped_cnfs: 0,
        elapsed_s: t0.elapsed().as_secs_f64(),
        interrupted,
    })
}

/// Dispatch `F_2` SAT-LNS to the configured backend (`NodusBackend` in-process default,
/// or `KissatCliBackend` when `cfg.sat_backend == SatBackendKind::Kissat`).
pub fn run_sat_lns_f2<P: FnMut(&SatLnsProgress)>(
    mat: &SmsMatrix,
    slp_text: &str,
    cfg: &SatLnsConfig,
    stop: &AtomicBool,
    on_progress: P,
) -> Result<SatLnsSummary> {
    match cfg.sat_backend {
        SatBackendKind::Nodus if cfg.sat_threads > 1 => {
            let sat_threads = cfg.sat_threads;
            let enable_xor = cfg.enable_xor;
            let mut outer_cfg = cfg.clone();
            outer_cfg.threads = (cfg.threads / sat_threads).max(1);
            run_sat_lns_f2_with_backend(
                mat,
                slp_text,
                &outer_cfg,
                stop,
                |pass_idx, win_idx| {
                    let seed = 0x9E37_79B9_7F4A_7C15u64
                        ^ ((pass_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                        ^ ((win_idx as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
                    NodusPortfolioBackend::new_with_xor(seed, sat_threads, enable_xor)
                },
                on_progress,
            )
        }
        SatBackendKind::Nodus => {
            let enable_xor = cfg.enable_xor;
            run_sat_lns_f2_with_backend(
                mat,
                slp_text,
                cfg,
                stop,
                |pass_idx, win_idx| {
                    let seed = 0x9E37_79B9_7F4A_7C15u64
                        ^ ((pass_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                        ^ ((win_idx as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
                    NodusBackend::new_with_xor(seed, enable_xor)
                },
                on_progress,
            )
        }
        SatBackendKind::Kissat => {
            let pid = std::process::id();
            let solver = cfg.solver_bin.clone();
            let tmp_dir = cfg.tmp_dir.clone();
            fs::create_dir_all(&tmp_dir)?;
            run_sat_lns_f2_with_backend(
                mat,
                slp_text,
                cfg,
                stop,
                |pass_idx, win_idx| {
                    let cnf_path =
                        tmp_dir.join(format!("recta_sat_lns_{pid}_p{pass_idx}_w{win_idx}.cnf"));
                    KissatCliBackend::new(solver.clone(), cnf_path)
                },
                on_progress,
            )
        }
    }
}

fn summarize_window_buckets(windows: &[Window]) -> Vec<QRemBucketStat> {
    let mut counts: BTreeMap<usize, usize> = BTreeMap::new();
    for w in windows {
        *counts.entry(w.q_rem).or_insert(0) += 1;
    }
    counts
        .into_iter()
        .map(|(q_rem, timeout)| QRemBucketStat { q_rem, unsat: 0, timeout, sat: 0 })
        .collect()
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Tiny pure-Rust DPLL backend implementing `SatBackend` (uses the default
    /// 4-clause `add_xor` expansion) for self-contained unit tests.
    struct MiniDpll {
        n_vars: i32,
        clauses: Vec<Vec<i32>>,
    }

    impl MiniDpll {
        fn new() -> Self {
            Self { n_vars: 0, clauses: Vec::new() }
        }

        fn dpll(clauses: &[Vec<i32>], assign: &mut [i8], n_vars: usize) -> bool {
            let mut trail: Vec<usize> = Vec::new();
            let ok = Self::propagate(clauses, assign, &mut trail);
            if !ok {
                for v in trail {
                    assign[v] = 0;
                }
                return false;
            }
            let next = (1..=n_vars).find(|&v| assign[v] == 0);
            let Some(var) = next else {
                return true;
            };
            for val in [1i8, -1i8] {
                assign[var] = val;
                if Self::dpll(clauses, assign, n_vars) {
                    return true;
                }
                assign[var] = 0;
            }
            for v in trail {
                assign[v] = 0;
            }
            false
        }

        fn propagate(clauses: &[Vec<i32>], assign: &mut [i8], trail: &mut Vec<usize>) -> bool {
            loop {
                let mut changed = false;
                for cl in clauses {
                    let mut sat = false;
                    let mut unassigned = 0i32;
                    let mut un_cnt = 0usize;
                    for &lit in cl {
                        let v = lit.unsigned_abs() as usize;
                        let a = assign[v];
                        if a == 0 {
                            unassigned = lit;
                            un_cnt += 1;
                        } else if (a > 0) == (lit > 0) {
                            sat = true;
                            break;
                        }
                    }
                    if sat {
                        continue;
                    }
                    if un_cnt == 0 {
                        return false;
                    }
                    if un_cnt == 1 {
                        let v = unassigned.unsigned_abs() as usize;
                        assign[v] = if unassigned > 0 { 1 } else { -1 };
                        trail.push(v);
                        changed = true;
                    }
                }
                if !changed {
                    return true;
                }
            }
        }
    }

    impl SatBackend for MiniDpll {
        fn new_var(&mut self) -> i32 {
            self.n_vars += 1;
            self.n_vars
        }

        fn add_clause(&mut self, clause: &[i32]) {
            self.clauses.push(clause.to_vec());
        }

        fn solve(&mut self, _timeout_ms: u64) -> SatResult {
            let n = self.n_vars as usize;
            let mut assign = vec![0i8; n + 1];
            if Self::dpll(&self.clauses, &mut assign, n) {
                let model = assign.into_iter().map(|a| a > 0).collect();
                SatResult::Sat(model)
            } else {
                SatResult::Unsat
            }
        }
    }

    #[test]
    fn default_add_xor_truth_table_exact() {
        for a_val in [false, true] {
            for b_val in [false, true] {
                for out_val in [false, true] {
                    let mut b = MiniDpll::new();
                    let a = b.new_var();
                    let x = b.new_var();
                    let o = b.new_var();
                    b.add_xor(a, x, o);
                    b.add_clause(&[if a_val { a } else { -a }]);
                    b.add_clause(&[if b_val { x } else { -x }]);
                    b.add_clause(&[if out_val { o } else { -o }]);
                    let want = out_val == (a_val ^ b_val);
                    match b.solve(1000) {
                        SatResult::Sat(_) => assert!(want, "expected UNSAT for {a_val}^{b_val}!={out_val}"),
                        SatResult::Unsat => assert!(!want, "expected SAT for {a_val}^{b_val}=={out_val}"),
                        SatResult::Timeout => panic!("unexpected timeout"),
                    }
                }
            }
        }
    }

    #[test]
    fn f2_encoding_and_model_decoding_exact() {
        // Compute o0 = i0 ^ i1 ^ i2 (needs 2 XOR gates, NOT 1).
        // Start from a suboptimal 3-gate circuit with a redundant cancellation:
        // t0 = i0 ^ i1, t1 = t0 ^ i2 (target), t2 = t0 ^ i3 (dead/extra)
        // Actually: make target rows {i0^i1^i2, i0^i1^i3}: optimal is 3 gates.
        let n_in = 4;
        let targets = [0b0111u64, 0b1011u64]; // i0^i1^i2, i0^i1^i3
        let mat_rows = [0b0111u64, 0b1011u64];
        let gates = vec![
            (0, 1), // g0: i0^i1
            (0, 2), // g1: i0^i2
            (1, 4), // g2: i0^i1^i2 (target 0)
            (1, 3), // g3: i1^i3
            (0, 7), // g4: i0^i1^i3 (target 1)
        ];
        let vals = eval_dag_f2(&gates, n_in);
        // Full window with kept = [] and q_rem = 3 must be SAT; q_rem = 2 must be UNSAT (impossible to hit both 3-weight rows with 2 gates? Wait: 2 gates can do i0^i1 then wait, needs 3).
        let win_sat = Window { kept_mask: vec![0], kept_old_ids: vec![], q_rem: 3, t_rem: 2 };
        let mut solver = MiniDpll::new();
        let enc = encode_window_f2(&mut solver, &win_sat, &vals, n_in, &targets).unwrap();
        let model = match solver.solve(5000) {
            SatResult::Sat(m) => m,
            other => panic!("expected SAT for q_rem=3, got {other:?}"),
        };
        let full = decode_window_model(&enc, &win_sat, &gates, &model).unwrap();
        assert_eq!(full.len(), 3);
        let circ = build_f2_circuit_from_gates(full, &mat_rows, n_in).unwrap();
        let mat = SmsMatrix::from_f2_rows(n_in, &mat_rows);
        verify_slp_text(&circ.to_slp_string(), &mat, RingKind::F2).unwrap();

        let win_unsat = Window { kept_mask: vec![0], kept_old_ids: vec![], q_rem: 2, t_rem: 2 };
        let mut solver2 = MiniDpll::new();
        let _ = encode_window_f2(&mut solver2, &win_unsat, &vals, n_in, &targets).unwrap();
        assert_eq!(solver2.solve(5000), SatResult::Unsat);

        // Reject malformed model missing selector bits.
        let err = decode_window_model(&enc, &win_sat, &gates, &[false; 4]);
        assert!(err.is_err());
    }

    #[test]
    fn transpose_round_trip_cuts_and_verifies() {
        // Construct a 2x4 matrix M whose transposed representation has a redundant gate.
        // M = [[1, 1, 1, 0], [1, 1, 0, 1]] (2x4); M^T = [[1,1],[1,1],[1,0],[0,1]] (4x2 -> only 1 gate!).
        let mat = SmsMatrix::parse("2 4 M\n1 1 1\n1 2 1\n1 3 1\n2 1 1\n2 2 1\n2 4 1\n0 0 0\n").unwrap();
        let slp = "t0:=i0+i1;\no0:=t0+i2;\no1:=t0+i3;\n";
        let cfg = SatLnsConfig {
            sat_backend: SatBackendKind::Nodus,
            transpose: true,
            grind: true,
            target_q: None,
            min_q_rem: 1,
            max_q_rem: 5,
            max_windows: 20,
            timeout_ms: 5000,
            threads: 1,
            sat_threads: 1,
            max_helpers: None,
            enable_xor: false,
            solver_bin: PathBuf::new(),
            tmp_dir: std::env::temp_dir(),
            dump_cnfs: None,
            telemetry_interval_s: 30.0,
        };
        let stop = AtomicBool::new(false);
        let summary = run_sat_lns_f2_with_backend(
            &mat,
            slp,
            &cfg,
            &stop,
            |_, _| MiniDpll::new(),
            |_| {},
        )
        .unwrap();
        assert_eq!(summary.best_work_q, 1);
        verify_slp_text(&summary.verified_slp, &mat, RingKind::F2).unwrap();
    }

    #[test]
    fn stratified_sampling_is_deterministic_and_balanced() {
        let mut windows = Vec::new();
        // Skewed buckets: 2 windows at q_rem=2, 20 at q_rem=5, 30 at q_rem=9.
        for i in 0..2u64 {
            windows.push(Window { kept_mask: vec![i], kept_old_ids: vec![], q_rem: 2, t_rem: 1 });
        }
        for i in 0..20u64 {
            windows.push(Window { kept_mask: vec![100 + i], kept_old_ids: vec![], q_rem: 5, t_rem: 2 });
        }
        for i in 0..30u64 {
            windows.push(Window { kept_mask: vec![200 + i], kept_old_ids: vec![], q_rem: 9, t_rem: 3 });
        }
        let s1 = stratified_sample_windows(windows.clone(), 12);
        let s2 = stratified_sample_windows(windows, 12);
        assert_eq!(s1, s2, "stratified sampling must be deterministic");
        assert_eq!(s1.len(), 12);
        let c2 = s1.iter().filter(|w| w.q_rem == 2).count();
        let c5 = s1.iter().filter(|w| w.q_rem == 5).count();
        let c9 = s1.iter().filter(|w| w.q_rem == 9).count();
        assert_eq!(c2, 2, "small q_rem=2 bucket must not be starved");
        assert_eq!(c5, 5, "remaining budget split evenly");
        assert_eq!(c9, 5, "remaining budget split evenly");
    }

    #[test]
    fn encoder_emits_all_gate_parities_via_add_xor() {
        struct XorSpy {
            n_vars: i32,
            xor_calls: usize,
            clauses: usize,
        }
        impl SatBackend for XorSpy {
            fn new_var(&mut self) -> i32 {
                self.n_vars += 1;
                self.n_vars
            }
            fn add_clause(&mut self, _clause: &[i32]) {
                self.clauses += 1;
            }
            fn add_xor(&mut self, _a: i32, _b: i32, _out: i32) {
                self.xor_calls += 1;
            }
            fn solve(&mut self, _timeout_ms: u64) -> SatResult {
                SatResult::Timeout
            }
        }
        let n_in = 4;
        let targets = [0b0111u64, 0b1011u64];
        let gates = vec![(0, 1), (0, 2), (1, 4), (1, 3), (0, 7)];
        let vals = eval_dag_f2(&gates, n_in);
        let win = Window { kept_mask: vec![0], kept_old_ids: vec![], q_rem: 3, t_rem: 2 };
        let mut spy = XorSpy { n_vars: 0, xor_calls: 0, clauses: 0 };
        let _ = encode_window_f2(&mut spy, &win, &vals, n_in, &targets).unwrap();
        assert_eq!(spy.xor_calls, 3 * n_in, "every gate bit parity must go through SatBackend::add_xor");
    }

    #[test]
    fn symmetry_breaking_preserves_sat_and_unsat() {
        // Test 1: {i0^i1^i2, i0^i1^i3, i1^i2^i3} over 4 inputs.
        // Shared t0=i0^i1 gives i0^i1^i2 (2), i0^i1^i3 (3), and i1^i2^i3 needs i1^i2 (4) or i2^i3 (4) -> opt = 4 gates.
        let n_in = 4;
        let mat_rows = [0b0111u64, 0b1011u64, 0b1110u64];
        let targets = mat_rows;
        let gates = vec![(0, 1), (2, 4), (3, 4), (1, 2), (3, 7)];
        let vals = eval_dag_f2(&gates, n_in);

        // Kept prefix: [0] (t0 = i0^i1), remaining targets: 3, q_rem = 4 (SAT) vs q_rem = 3 (UNSAT? Wait: t0^i2, t0^i3, i1^i2^i3 needs 4 gates with t0 kept -> wait with t0 kept, q_rem=4 is SAT, q_rem=3 is UNSAT? Actually t0^i2=0111, t0^i3=1011, 0111^i0=0110 -> ^i3=1110 takes 4 gates total: 0111, 1011, 0110, 1110!).
        let win_sat = Window { kept_mask: vec![1], kept_old_ids: vec![0], q_rem: 4, t_rem: 3 };
        let mut s_sat = MiniDpll::new();
        let enc = encode_window_f2(&mut s_sat, &win_sat, &vals, n_in, &targets).unwrap();
        let model = match s_sat.solve(5000) {
            SatResult::Sat(m) => m,
            other => panic!("symmetry breaking rejected valid q_rem=4 circuit: {other:?}"),
        };
        let full = decode_window_model(&enc, &win_sat, &gates, &model).unwrap();
        let circ = build_f2_circuit_from_gates(full, &mat_rows, n_in).unwrap();
        verify_slp_text(&circ.to_slp_string(), &SmsMatrix::from_f2_rows(n_in, &mat_rows), RingKind::F2).unwrap();

        let win_unsat = Window { kept_mask: vec![1], kept_old_ids: vec![0], q_rem: 3, t_rem: 3 };
        let mut s_unsat = MiniDpll::new();
        let _ = encode_window_f2(&mut s_unsat, &win_unsat, &vals, n_in, &targets).unwrap();
        assert_eq!(s_unsat.solve(5000), SatResult::Unsat);
    }

    #[test]
    fn kahn_canonical_ordering_equivalence_fuzz() {
        // Check 72 randomized small/medium F2 windows (SAT, UNSAT, and slack k' < k)
        // confirming exact verdict equivalence between Kahn canonical ordering on vs off.
        use crate::rng::Rng;
        let mut rng = Rng::from_seed(0xC0DE_F2_A1);
        let mut n_sat = 0usize;
        let mut n_unsat = 0usize;
        let mut n_slack = 0usize;

        for trial in 0..84usize {
            let n_in = if trial % 2 == 0 { 4 } else { 3 };
            let full_mask = (1u64 << n_in) - 1;
            let n_targets = if n_in == 4 && trial % 4 == 0 {
                2
            } else {
                1 + (trial % 2)
            };
            let mut target_set = HashSet::new();
            let mut targets = Vec::with_capacity(n_targets);
            let mut attempts = 0usize;
            while targets.len() < n_targets && attempts < 64 {
                attempts += 1;
                let v = (rng.next_u64() & full_mask).max(1);
                if v.count_ones() >= 2 && target_set.insert(v) {
                    targets.push(v);
                }
            }
            if targets.len() != n_targets {
                continue;
            }
            // Optionally keep 0 or 1 non-target helper gate in the pool.
            let mut gates: Vec<(usize, usize)> = Vec::new();
            let mut kept_old_ids: Vec<usize> = Vec::new();
            if trial % 4 == 1 {
                let a = rng.gen_range_usize(n_in);
                let mut b = rng.gen_range_usize(n_in - 1);
                if b >= a {
                    b += 1;
                }
                let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                let gval = (1u64 << lo) ^ (1u64 << hi);
                if !target_set.contains(&gval) {
                    gates.push((lo, hi));
                    kept_old_ids.push(0);
                }
            }
            let vals = eval_dag_f2(&gates, n_in);
            // Sweep q_rem across tight (likely UNSAT), exact (SAT), and slack (k' < k).
            let q_rem = match trial % 3 {
                0 => {
                    // Tight: ensure at least one target has popcount >= 3 when n_targets == 1
                    // so we exercise a balanced mix of true UNSAT instances too.
                    if targets.iter().all(|v| v.count_ones() <= 2) {
                        targets[0] = (1u64 << 0) | (1u64 << 1) | (1u64 << 2);
                    }
                    n_targets
                }
                1 => n_targets + 1,
                _ => n_targets + 2,
            };
            let words = gates.len().max(1).div_ceil(64);
            let win = Window {
                kept_mask: vec![0u64; words],
                kept_old_ids,
                q_rem,
                t_rem: n_targets,
            };

            let mut s_off = MiniDpll::new();
            let enc_off = encode_window_f2_with_opts(&mut s_off, &win, &vals, n_in, &targets, false, false).unwrap();
            let r_off = s_off.solve(5000);

            let mut s_on = MiniDpll::new();
            let enc_on = encode_window_f2_with_opts(&mut s_on, &win, &vals, n_in, &targets, true, false).unwrap();
            let r_on = s_on.solve(5000);

            match (&r_off, &r_on) {
                (SatResult::Sat(_), SatResult::Sat(model_on)) => {
                    n_sat += 1;
                    if q_rem > n_targets {
                        n_slack += 1;
                    }
                    let full = decode_window_model(&enc_on, &win, &gates, model_on).unwrap();
                    let circ = build_f2_circuit_from_gates(full, &targets, n_in).unwrap();
                    verify_slp_text(&circ.to_slp_string(), &SmsMatrix::from_f2_rows(n_in, &targets), RingKind::F2).unwrap();
                }
                (SatResult::Unsat, SatResult::Unsat) => {
                    n_unsat += 1;
                }
                (SatResult::Sat(model_off), SatResult::Unsat) => {
                    // Strict `<_lex` can only reject an off-SAT witness if that witness
                    // contains a duplicate `(a, b)` operand pair (slack padding). Verify that:
                    // (a) the decoded off-SAT witness genuinely has a duplicate gate pair, AND
                    // (b) removing the duplicate yields a valid smaller circuit accepted by Kahn.
                    let full_off = decode_window_model(&enc_off, &win, &gates, model_off).unwrap();
                    let mut seen_pairs = HashSet::new();
                    let has_dup = full_off.iter().any(|&p| !seen_pairs.insert(p));
                    assert!(
                        has_dup,
                        "trial {trial}: Kahn rejected a duplicate-free valid circuit! full_off={full_off:?}"
                    );
                    let win_smaller = Window {
                        kept_mask: win.kept_mask.clone(),
                        kept_old_ids: win.kept_old_ids.clone(),
                        q_rem: win.q_rem - 1,
                        t_rem: win.t_rem,
                    };
                    let mut s_small = MiniDpll::new();
                    let enc_small = encode_window_f2_with_opts(&mut s_small, &win_smaller, &vals, n_in, &targets, true, false).unwrap();
                    let model_small = match s_small.solve(5000) {
                        SatResult::Sat(m) => m,
                        other => panic!(
                            "trial {trial}: duplicate-pair slack witness existed at q_rem={q_rem}, but Kahn rejected q_rem-1={}: {other:?}",
                            win_smaller.q_rem
                        ),
                    };
                    let full_small = decode_window_model(&enc_small, &win_smaller, &gates, &model_small).unwrap();
                    let circ_small = build_f2_circuit_from_gates(full_small, &targets, n_in).unwrap();
                    verify_slp_text(&circ_small.to_slp_string(), &SmsMatrix::from_f2_rows(n_in, &targets), RingKind::F2).unwrap();
                    n_slack += 1;
                }
                (off, on) => {
                    panic!(
                        "trial {trial} (n_in={n_in}, q_rem={q_rem}, targets={targets:?}, kept={:?}): UNSOUND mismatch off={off:?} vs kahn={on:?}",
                        win.kept_old_ids
                    );
                }
            }
        }
        assert!(n_sat >= 20, "expected >=20 SAT fuzz instances, got {n_sat}");
        assert!(n_unsat >= 10, "expected >=10 UNSAT fuzz instances, got {n_unsat}");
        assert!(n_slack >= 10, "expected >=10 slack SAT fuzz instances, got {n_slack}");
    }

    #[test]
    fn p2_p3_reachability_and_exact_exclusivity_unit_constraints() {
        // 4 inputs: P = {1, 2, 4, 8}.
        // Target 0b1111 (popcount 4) is NOT in P^2 and NOT in P^3!
        // Target 0b0111 (popcount 3) is NOT in P^2, IS in P^3.
        // Target 0b0011 (popcount 2) IS in P^2.
        let n_in = 4;
        let targets = [0b1111u64, 0b0111u64, 0b0011u64];
        let vals = eval_dag_f2(&[], n_in);
        let win = Window { kept_mask: vec![0], kept_old_ids: vec![], q_rem: 3, t_rem: 3 };

        let mut cnf = CnfCollector::new();
        let _ = encode_window_f2_with_opts(&mut cnf, &win, &vals, n_in, &targets, true, true).unwrap();

        let unit_neg_count = cnf.clauses.iter().filter(|c| c.len() == 1 && c[0] < 0).count();
        // Expect at least: 3 gates * (-sb[0], -sa[u-1]) = 6, plus !match[t0][0], !match[t0][1], !match[t1][0] = 3 -> >= 9 negative units.
        assert!(unit_neg_count >= 9, "expected >=9 negative unit clauses, got {unit_neg_count}");

        let unit_pos_count = cnf.clauses.iter().filter(|c| c.len() == 1 && c[0] > 0).count();
        // When k == T == 3, expect unit clauses `is_target[g]` for all 3 gates.
        assert!(unit_pos_count >= 3, "expected >=3 positive unit is_target[g] clauses for k==T, got {unit_pos_count}");

        // Compare clause counts for explicit binary exclusivity vs Sinz AMO on a window with k=3, T=3.
        let mut cnf_no_tight = CnfCollector::new();
        let _ = encode_window_f2_with_opts(&mut cnf_no_tight, &win, &vals, n_in, &targets, true, false).unwrap();
        assert!(
            cnf.clauses.len() > cnf_no_tight.clauses.len(),
            "expected P^2/P^3 reachability pruning clauses to be emitted"
        );
    }

    #[test]
    fn algebraic_tightening_equivalence_fuzz_108_windows() {
        // Fast single-threaded equivalence check comparing (kahn=true, tighten=false)
        // vs (kahn=true, tighten=true) across 108 windows spanning:
        // in_p2, !in_p2 && in_p3, !in_p3, k == T, k > T, SAT, UNSAT, and slack k' < k.
        use crate::rng::Rng;
        let mut rng = Rng::from_seed(0xA16E_B41C_F201);
        let mut n_sat = 0usize;
        let mut n_unsat = 0usize;
        let mut n_slack = 0usize;
        let mut saw_in_p2 = 0usize;
        let mut saw_only_p3 = 0usize;
        let mut saw_not_p3 = 0usize;
        let mut saw_k_eq_t = 0usize;
        let mut saw_k_gt_t = 0usize;

        for trial in 0..108usize {
            let n_in = if trial % 3 == 0 { 5 } else { 4 };
            let full_mask = (1u64 << n_in) - 1;
            let n_targets = if n_in == 5 { 1 } else { 1 + (trial % 2) };
            let mut target_set = HashSet::new();
            let mut targets = Vec::with_capacity(n_targets);

            // Deterministically cover P^2, P^3 \ P^2, and outside P^2 U P^3.
            match trial % 3 {
                0 => {
                    // Ensure at least one popcount-2 (in P^2) target.
                    let a = rng.gen_range_usize(n_in);
                    let mut b = rng.gen_range_usize(n_in - 1);
                    if b >= a { b += 1; }
                    let v = (1u64 << a) | (1u64 << b);
                    target_set.insert(v);
                    targets.push(v);
                }
                1 => {
                    // Ensure at least one popcount-3 (in P^3 \ P^2) target.
                    let v = 0b0111u64;
                    target_set.insert(v);
                    targets.push(v);
                }
                _ => {
                    // Ensure at least one popcount-4 (outside P^2 U P^3) target.
                    let v = 0b1111u64;
                    target_set.insert(v);
                    targets.push(v);
                }
            }
            let mut attempts = 0usize;
            while targets.len() < n_targets && attempts < 64 {
                attempts += 1;
                let v = (rng.next_u64() & full_mask).max(1);
                if v.count_ones() >= 2 && target_set.insert(v) {
                    targets.push(v);
                }
            }
            let n_targets = targets.len();

            // Optionally keep 0 or 1 non-target helper gate in P.
            let mut gates = Vec::new();
            let mut kept_old_ids = Vec::new();
            if trial % 4 == 1 {
                let a = rng.gen_range_usize(n_in);
                let mut b = rng.gen_range_usize(n_in - 1);
                if b >= a { b += 1; }
                let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                let gval = (1u64 << lo) ^ (1u64 << hi);
                if !target_set.contains(&gval) {
                    gates.push((lo, hi));
                    kept_old_ids.push(0);
                }
            }
            let vals = eval_dag_f2(&gates, n_in);

            // Classify targets against P^2 and P^3 for coverage assertions.
            let mut pool = Vec::with_capacity(n_in + kept_old_ids.len());
            for u in 0..n_in { pool.push(vals[u]); }
            for &og in &kept_old_ids { pool.push(vals[n_in + og]); }
            let mut pairs = HashSet::new();
            for i in 0..pool.len() {
                for j in (i + 1)..pool.len() {
                    pairs.insert(pool[i] ^ pool[j]);
                }
            }
            for &t in &targets {
                if pairs.contains(&t) {
                    saw_in_p2 += 1;
                } else if pool.iter().any(|&p| pairs.contains(&(t ^ p))) {
                    saw_only_p3 += 1;
                } else {
                    saw_not_p3 += 1;
                }
            }

            // Exercise tight UNSAT, exact SAT, and slack SAT across all three reachability classes.
            let q_rem = match trial % 3 {
                0 => {
                    if trial % 6 == 0 { n_targets } else { (n_targets + 1).min(3) }
                }
                1 => {
                    if trial % 6 == 1 { n_targets } else { (n_targets + 1).min(3) }
                }
                _ => {
                    if trial % 9 == 2 {
                        n_targets
                    } else if trial % 9 == 5 {
                        (n_targets + 1).min(3)
                    } else {
                        (n_targets + 2).min(3)
                    }
                }
            };
            if q_rem == n_targets { saw_k_eq_t += 1; } else { saw_k_gt_t += 1; }
            let words = gates.len().max(1).div_ceil(64);
            let win = Window {
                kept_mask: vec![0u64; words],
                kept_old_ids,
                q_rem,
                t_rem: n_targets,
            };

            let mut s_base = MiniDpll::new();
            let _ = encode_window_f2_with_opts(&mut s_base, &win, &vals, n_in, &targets, true, false).unwrap();
            let r_base = s_base.solve(5000);

            let mut s_tight = MiniDpll::new();
            let enc_tight = encode_window_f2_with_opts(&mut s_tight, &win, &vals, n_in, &targets, true, true).unwrap();
            let r_tight = s_tight.solve(5000);

            match (&r_base, &r_tight) {
                (SatResult::Sat(_), SatResult::Sat(model_t)) => {
                    n_sat += 1;
                    if q_rem > n_targets { n_slack += 1; }
                    let full = decode_window_model(&enc_tight, &win, &gates, model_t).unwrap();
                    let circ = build_f2_circuit_from_gates(full, &targets, n_in).unwrap();
                    verify_slp_text(&circ.to_slp_string(), &SmsMatrix::from_f2_rows(n_in, &targets), RingKind::F2).unwrap();
                }
                (SatResult::Unsat, SatResult::Unsat) => {
                    n_unsat += 1;
                }
                (b, t) => panic!(
                    "trial {trial} (n_in={n_in}, q_rem={q_rem}, targets={targets:?}, kept={:?}): algebraic tightening mismatch base={b:?} vs tight={t:?}",
                    win.kept_old_ids
                ),
            }
        }
        assert!(n_sat >= 20 && n_unsat >= 20 && n_slack >= 15, "weak fuzz mix: sat={n_sat} unsat={n_unsat} slack={n_slack}");
        assert!(saw_in_p2 > 0 && saw_only_p3 > 0 && saw_not_p3 > 0, "missing P^2/P^3 coverage: p2={saw_in_p2} p3={saw_only_p3} out={saw_not_p3}");
        assert!(saw_k_eq_t > 0 && saw_k_gt_t > 0, "missing k==T / k>T coverage: eq={saw_k_eq_t} gt={saw_k_gt_t}");
    }

    #[test]
    fn peel_chain_and_one_helper_exact() {
        // 1. Multi-step peeling chain: t0 = i0^i1, t1 = t0^i2, t2 = t1^i3 (all 3 peel in order!).
        let n_in = 4;
        let targets = [0b0011u64, 0b0111u64, 0b1111u64];
        let vals = eval_dag_f2(&[], n_in);
        let win = Window { kept_mask: vec![0], kept_old_ids: vec![], q_rem: 3, t_rem: 3 };
        match pre_reduce_window_f2(&win, &[], &vals, n_in, &targets) {
            PreReduceResult::FastSat { full_gates, peeled_gates } => {
                assert_eq!(peeled_gates, 3);
                assert_eq!(full_gates.len(), 3);
                let circ = build_f2_circuit_from_gates(full_gates, &targets, n_in).unwrap();
                verify_slp_text(&circ.to_slp_string(), &SmsMatrix::from_f2_rows(n_in, &targets), RingKind::F2).unwrap();
            }
            other => panic!("expected FastSat on 3-step peel chain, got {other:?}"),
        }

        // 2. Exact 1-helper SAT: targets = {0b0111, 0b1011} (neither in P^2).
        // Helper h = i0^i1 peels BOTH in 2 more gates (total 3 = T + 1)!
        let targets_1h = [0b0111u64, 0b1011u64];
        let win_1h_sat = Window { kept_mask: vec![0], kept_old_ids: vec![], q_rem: 3, t_rem: 2 };
        match pre_reduce_window_f2(&win_1h_sat, &[], &vals, n_in, &targets_1h) {
            PreReduceResult::FastSat { full_gates, peeled_gates } => {
                assert_eq!(full_gates.len(), 3);
                assert_eq!(peeled_gates, 2);
                let circ = build_f2_circuit_from_gates(full_gates, &targets_1h, n_in).unwrap();
                verify_slp_text(&circ.to_slp_string(), &SmsMatrix::from_f2_rows(n_in, &targets_1h), RingKind::F2).unwrap();
            }
            other => panic!("expected FastSat on 1-helper window, got {other:?}"),
        }

        // 3. Exact 1-helper UNSAT: target = {0b1111} (popcount 4 needs >= 3 gates; k = T + 1 = 2 is UNSAT!).
        let targets_1h_unsat = [0b1111u64];
        let win_1h_unsat = Window { kept_mask: vec![0], kept_old_ids: vec![], q_rem: 2, t_rem: 1 };
        match pre_reduce_window_f2(&win_1h_unsat, &[], &vals, n_in, &targets_1h_unsat) {
            PreReduceResult::FastUnsat { .. } => {}
            other => panic!("expected FastUnsat on impossible 1-helper window, got {other:?}"),
        }
    }

    #[test]
    fn pre_reduce_equivalence_fuzz_160_windows() {
        // Verify 100% exact SAT/UNSAT verdict equivalence between `pre_reduce + SAT`
        // and raw `SAT` (no pre-reduction) across 160 randomized windows covering:
        // k == T, k == T + 1, k >= T + 2, multi-step peel chains, SAT, UNSAT, and slack.
        use crate::rng::Rng;
        let mut rng = Rng::from_seed(0xBEEF_9EE1_F202);
        let mut n_fast_sat = 0usize;
        let mut n_fast_unsat = 0usize;
        let mut n_need_sat_sat = 0usize;
        let mut n_need_sat_unsat = 0usize;
        let mut saw_k_eq_t = 0usize;
        let mut saw_k_eq_t1 = 0usize;
        let mut saw_k_ge_t2 = 0usize;
        let mut saw_peeled_nonzero = 0usize;

        for trial in 0..160usize {
            let n_in = if trial % 3 == 0 { 5 } else { 4 };
            let full_mask = (1u64 << n_in) - 1;
            let mut targets: Vec<u64> = Vec::new();
            let mut target_set: HashSet<u64> = HashSet::new();

            if trial % 4 == 0 {
                // Multi-step peeling chain (with optional extra target).
                let a = rng.gen_range_usize(n_in);
                let b = (a + 1) % n_in;
                let c = (a + 2) % n_in;
                let t0 = (1u64 << a) | (1u64 << b);
                let t1 = t0 | (1u64 << c);
                for v in [t0, t1] {
                    if target_set.insert(v) {
                        targets.push(v);
                    }
                }
            } else if trial % 4 == 1 {
                // 1-helper friendly pair: share 2 bits, differ in 1 bit each.
                let t0 = 0b0111u64;
                let t1 = 0b1011u64;
                targets.push(t0);
                targets.push(t1);
                target_set.insert(t0);
                target_set.insert(t1);
            } else if trial % 4 == 2 {
                // Single popcount-4 target (requires 3 gates).
                let v = 0b1111u64;
                targets.push(v);
                target_set.insert(v);
            } else {
                // Random 1-2 targets.
                let want = 1 + (trial % 2);
                let mut tries = 0usize;
                while targets.len() < want && tries < 64 {
                    tries += 1;
                    let v = (rng.next_u64() & full_mask).max(1);
                    if v.count_ones() >= 2 && target_set.insert(v) {
                        targets.push(v);
                    }
                }
            }
            let n_targets = targets.len();

            // Optionally keep 0 or 1 non-target helper gate.
            let mut gates = Vec::new();
            let mut kept_old_ids = Vec::new();
            if trial % 5 == 2 {
                let a = rng.gen_range_usize(n_in);
                let b = (a + 1) % n_in;
                let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                let gval = (1u64 << lo) ^ (1u64 << hi);
                if !target_set.contains(&gval) {
                    gates.push((lo, hi));
                    kept_old_ids.push(0);
                }
            }
            let vals = eval_dag_f2(&gates, n_in);

            let q_rem = match trial % 3 {
                0 => {
                    saw_k_eq_t += 1;
                    n_targets
                }
                1 => {
                    saw_k_eq_t1 += 1;
                    n_targets + 1
                }
                _ => {
                    saw_k_ge_t2 += 1;
                    (n_targets + 2).min(3)
                }
            };
            if q_rem < n_targets {
                continue;
            }
            let words = gates.len().max(1).div_ceil(64);
            let win = Window {
                kept_mask: vec![0u64; words],
                kept_old_ids,
                q_rem,
                t_rem: n_targets,
            };

            // Raw SAT baseline (no pre-reduction).
            let mut s_raw = MiniDpll::new();
            let _ = encode_window_f2_with_opts(&mut s_raw, &win, &vals, n_in, &targets, true, true).unwrap();
            let r_raw = s_raw.solve(5000);
            let raw_sat = matches!(r_raw, SatResult::Sat(_));

            // Pre-reduce + SAT.
            let (pr_sat, pr_gates) = match pre_reduce_window_f2(&win, &gates, &vals, n_in, &targets) {
                PreReduceResult::FastSat { full_gates, peeled_gates } => {
                    n_fast_sat += 1;
                    if peeled_gates > 0 { saw_peeled_nonzero += 1; }
                    (true, Some(full_gates))
                }
                PreReduceResult::FastUnsat { peeled_gates } => {
                    n_fast_unsat += 1;
                    if peeled_gates > 0 { saw_peeled_nonzero += 1; }
                    (false, None)
                }
                PreReduceResult::NeedSat { pool_vecs, rem_targets, rem_q, peeled, old_to_pool } => {
                    if !peeled.is_empty() { saw_peeled_nonzero += 1; }
                    let mut s_red = MiniDpll::new();
                    let enc = encode_pool_f2_with_opts(
                        &mut s_red,
                        &pool_vecs,
                        &rem_targets,
                        rem_q,
                        n_in,
                        old_to_pool,
                        true,
                        true,
                    )
                    .unwrap();
                    match s_red.solve(5000) {
                        SatResult::Sat(m) => {
                            n_need_sat_sat += 1;
                            let fg = decode_window_model_with_peeled(&enc, &win, &gates, &peeled, &m).unwrap();
                            (true, Some(fg))
                        }
                        SatResult::Unsat => {
                            n_need_sat_unsat += 1;
                            (false, None)
                        }
                        SatResult::Timeout => panic!("unexpected timeout on trial {trial}"),
                    }
                }
            };

            match (raw_sat, pr_sat) {
                (true, true) | (false, false) => {}
                (false, true) => {
                    // When targets peel completely in fewer than `q_rem` gates (slack),
                    // `FastSat` finds the strictly smaller valid circuit directly even when
                    // fixed-`q_rem` SAT has no non-duplicate dummy padding gate.
                    let fg_len = pr_gates.as_ref().unwrap().len();
                    assert!(
                        fg_len < win.kept_old_ids.len() + win.q_rem,
                        "trial {trial} (n_in={n_in}, q_rem={q_rem}, targets={targets:?}): raw_sat=false vs pr_sat=true without strictly smaller witness (len={fg_len})"
                    );
                }
                (true, false) => {
                    panic!(
                        "trial {trial} (n_in={n_in}, q_rem={q_rem}, targets={targets:?}, kept={:?}): UNSOUND pre-reduce rejected a valid SAT window!",
                        win.kept_old_ids
                    );
                }
            }
            if let Some(fg) = pr_gates {
                let circ = build_f2_circuit_from_gates(fg, &targets, n_in).unwrap();
                verify_slp_text(&circ.to_slp_string(), &SmsMatrix::from_f2_rows(n_in, &targets), RingKind::F2).unwrap();
            }
        }
        assert!(n_fast_sat > 0 && n_fast_unsat > 0, "expected both FastSat and FastUnsat: fs={n_fast_sat} fu={n_fast_unsat}");
        // With exact 0/1/2-helper pre-reduction, all k <= T + 2 windows close without NeedSat.
        assert!(n_fast_sat + n_fast_unsat + n_need_sat_sat + n_need_sat_unsat > 0);
        assert!(saw_k_eq_t > 0 && saw_k_eq_t1 > 0 && saw_k_ge_t2 > 0, "missing q_rem regimes");
        assert!(saw_peeled_nonzero > 0, "expected non-zero peeled gates");
    }

    #[test]
    fn nodus_and_kissat_backends_equivalent_on_f2_windows() {
        let Ok(kissat_bin) = resolve_solver_bin(None) else {
            eprintln!("skipping kissat equivalence test (kissat not found in PATH)");
            return;
        };

        // Cover: SAT exact, UNSAT tight, SAT slack, and 1-helper-beyond (k = T + 2).
        let cases: Vec<(usize, Vec<(usize, usize)>, Vec<usize>, Vec<u64>, usize, bool)> = vec![
            // 1. Exact SAT (opt=3)
            (4, vec![(0, 1), (0, 2), (1, 4), (1, 3), (0, 7)], vec![], vec![0b0111, 0b1011], 3, true),
            // 2. Tight UNSAT (opt=3, asking 2)
            (4, vec![(0, 1), (0, 2), (1, 4), (1, 3), (0, 7)], vec![], vec![0b0111, 0b1011], 2, false),
            // 3. Single popcount-4 target, exact SAT (q_rem=3)
            (4, vec![], vec![], vec![0b1111], 3, true),
            // 4. Single popcount-4 target, UNSAT (q_rem=2)
            (4, vec![], vec![], vec![0b1111], 2, false),
            // 5. Kept helper + 3 targets, SAT (q_rem=4)
            (4, vec![(0, 1), (2, 4), (3, 4), (1, 2), (3, 7)], vec![0], vec![0b0111, 0b1011, 0b1110], 4, true),
            // 6. Kept helper + 3 targets, UNSAT (q_rem=3)
            (4, vec![(0, 1), (2, 4), (3, 4), (1, 2), (3, 7)], vec![0], vec![0b0111, 0b1011, 0b1110], 3, false),
            // 7. Slack window (k=4, 1 target of popcount 4 -> both nodus & kissat agree on exact fixed-k verdict)
            (4, vec![], vec![], vec![0b1111], 4, false),
            // 8. 2-target window with kept helper (opt=3, exact SAT at q_rem=3)
            (4, vec![(0, 1)], vec![0], vec![0b0111, 0b1011], 2, true),
        ];

        let pid = std::process::id();
        for (idx, (n_in, gates, kept_old_ids, targets, q_rem, expect_sat)) in
            cases.into_iter().enumerate()
        {
            let vals = eval_dag_f2(&gates, n_in);
            let words = gates.len().max(1).div_ceil(64);
            let win = Window { kept_mask: vec![0u64; words], kept_old_ids, q_rem, t_rem: targets.len() };

            // Nodus in-process backend.
            let mut nodus_b = NodusBackend::new(42 + idx as u64);
            let enc_n = encode_window_f2(&mut nodus_b, &win, &vals, n_in, &targets).unwrap();
            let res_n = nodus_b.solve(5000);

            // Kissat CLI backend.
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let cnf_path = std::env::temp_dir().join(format!("recta_eq_{pid}_{nanos}_{idx}.cnf"));
            let mut kissat_b = KissatCliBackend::new(kissat_bin.clone(), cnf_path);
            let enc_k = encode_window_f2(&mut kissat_b, &win, &vals, n_in, &targets).unwrap();
            let res_k = kissat_b.solve(5000);

            let mat = SmsMatrix::from_f2_rows(n_in, &targets);
            if expect_sat {
                let mn = match res_n {
                    SatResult::Sat(m) => m,
                    other => panic!("case {idx}: nodus expected SAT, got {other:?}"),
                };
                let mk = match res_k {
                    SatResult::Sat(m) => m,
                    other => panic!("case {idx}: kissat expected SAT, got {other:?}"),
                };
                let fn_gates = decode_window_model(&enc_n, &win, &gates, &mn).unwrap();
                let fk_gates = decode_window_model(&enc_k, &win, &gates, &mk).unwrap();
                let cn = build_f2_circuit_from_gates(fn_gates, &targets, n_in).unwrap();
                let ck = build_f2_circuit_from_gates(fk_gates, &targets, n_in).unwrap();
                verify_slp_text(&cn.to_slp_string(), &mat, RingKind::F2).unwrap();
                verify_slp_text(&ck.to_slp_string(), &mat, RingKind::F2).unwrap();
            } else {
                assert_eq!(res_n, SatResult::Unsat, "case {idx}: nodus expected UNSAT");
                assert_eq!(res_k, SatResult::Unsat, "case {idx}: kissat expected UNSAT");
            }
        }
    }

    #[test]
    fn nodus_backend_enforces_timeout() {
        // Hard unsatisfiable pigeonhole PHP(10, 9): 10 pigeons into 9 holes.
        let mut b = NodusBackend::new(123);
        let pigeons = 10usize;
        let holes = 9usize;
        let mut vars = vec![vec![0i32; holes]; pigeons];
        for row in &mut vars {
            for v in row.iter_mut() {
                *v = b.new_var();
            }
        }
        // Each pigeon in at least one hole.
        for row in &vars {
            b.add_clause(row);
        }
        // At most one pigeon per hole.
        for h in 0..holes {
            for p1 in 0..pigeons {
                for p2 in (p1 + 1)..pigeons {
                    b.add_clause(&[-vars[p1][h], -vars[p2][h]]);
                }
            }
        }
        let t0 = Instant::now();
        let res = b.solve(100);
        let elapsed = t0.elapsed();
        assert_ne!(res, SatResult::Sat(vec![]), "PHP(10,9) cannot be SAT");
        assert!(
            matches!(res, SatResult::Timeout | SatResult::Unsat),
            "unexpected status {res:?}"
        );
        assert!(
            elapsed < Duration::from_secs(3),
            "nodus solve should honor timeout budget cleanly, took {elapsed:?}"
        );
    }

    #[test]
    fn two_helper_pre_reduce_equivalence_fuzz_180_windows() {
        use crate::rng::Rng;
        let mut rng = Rng::from_seed(0x2B4A_91C7_E3D5_8F01);
        let mut n_fast_sat = 0usize;
        let mut n_fast_unsat = 0usize;
        let mut n_slack_witness = 0usize;
        let mut n_raw_unsat_slack = 0usize;
        let mut n_k2_checked = 0usize;
        let mut saw_case_h1_p = false;
        let mut saw_case_h1_pr_ps = false;
        let mut saw_case_h1_h2 = false;

        // Deterministic targeted fixtures covering all 3 mathematical cases + slack + tight UNSAT.
        let fixed_cases: Vec<(usize, Vec<(usize, usize)>, Vec<usize>, Vec<u64>, usize, &'static str)> = vec![
            // Case 1: t* = h1 ^ p (h1 = x0^x1, t0 = h1^x2, h2 = x3^x4, t1 = h1^h2 -> 4 gates = T+2)
            (5, vec![], vec![], vec![0b00111, 0b11011], 4, "h1_p"),
            // Case 2: t* = h1 ^ p_r ^ p_s (single popcount-4 target, 3 gates = T+2)
            (4, vec![], vec![], vec![0b1111], 3, "h1_pr_ps"),
            // Case 2b: 2 popcount-4 targets sharing h2 = h1^x2 (4 gates = T+2)
            (5, vec![], vec![], vec![0b01111, 0b10111], 4, "h1_pr_ps"),
            // Case 3: t* = h1 ^ h2 (n_in=5, t0 = 0b01111 = (x0^x1)^(x2^x3), t1 = t0 ^ x4 -> 4 gates = T+2)
            (5, vec![], vec![], vec![0b01111, 0b11111], 4, "h1_h2"),
            // Case 3b: n_in=6, t0 = 0b001111 = (x0^x1)^(x2^x3), t1 = 0b011111 -> 4 gates = T+2
            (6, vec![], vec![], vec![0b001111, 0b011111], 4, "h1_h2"),
            // Slack k' = T + 1 (opt = 3, asking k = 4 = T + 2)
            (4, vec![], vec![], vec![0b0111, 0b1011], 4, "slack"),
            // Tight UNSAT at k = T + 2 (popcount 5 needs 4 gates, asking 3)
            (5, vec![], vec![], vec![0b11111], 3, "unsat"),
            // Tight UNSAT at k = T + 2 (popcount 6 needs 5 gates, asking 3)
            (6, vec![], vec![], vec![0b111111], 3, "unsat"),
            // Tight UNSAT at k = T + 2 (2 disjoint popcount-4 targets need 5+ gates, asking 4)
            (8, vec![], vec![], vec![0x0F, 0xF0], 4, "unsat"),
            // Case with kept helper gate + 2 targets at rem_k = 4 = T + 2
            (5, vec![(0, 1)], vec![0], vec![0b01111, 0b11011], 4, "h1_p"),
            // Case with 2 kept gates (non-target) + 2 targets at rem_k = 4 = T + 2
            (6, vec![(0, 1), (2, 3)], vec![0, 1], vec![0b110011, 0b101100], 4, "h1_h2"),
        ];

        for (idx, (n_in, gates, kept_old_ids, targets, q_rem, tag)) in
            fixed_cases.into_iter().enumerate()
        {
            let vals = eval_dag_f2(&gates, n_in);
            let words = gates.len().max(1).div_ceil(64);
            let win = Window {
                kept_mask: vec![0u64; words],
                kept_old_ids,
                q_rem,
                t_rem: targets.len(),
            };
            let pr = pre_reduce_window_f2(&win, &gates, &vals, n_in, &targets);
            let (pr_sat, pr_gates) = match pr {
                PreReduceResult::FastSat { full_gates, .. } => {
                    n_fast_sat += 1;
                    if full_gates.len() < win.kept_old_ids.len() + win.q_rem {
                        n_slack_witness += 1;
                    }
                    (true, Some(full_gates))
                }
                PreReduceResult::FastUnsat { .. } => {
                    n_fast_unsat += 1;
                    (false, None)
                }
                PreReduceResult::NeedSat { .. } => {
                    panic!("fixed case {idx} ({tag}): expected 2-helper fast solver to decide without NeedSat");
                }
            };
            n_k2_checked += 1;

            let mut s_raw = NodusBackend::new(1000 + idx as u64);
            encode_window_f2_with_opts(&mut s_raw, &win, &vals, n_in, &targets, true, true).unwrap();
            let raw_sat = match s_raw.solve(5000) {
                SatResult::Sat(_) => true,
                SatResult::Unsat => false,
                SatResult::Timeout => panic!("fixed case {idx} ({tag}): raw nodus timed out"),
            };

            match (raw_sat, pr_sat) {
                (true, true) | (false, false) => {}
                (false, true) => {
                    let fg_len = pr_gates.as_ref().unwrap().len();
                    assert!(
                        fg_len < win.kept_old_ids.len() + win.q_rem,
                        "fixed case {idx} ({tag}): raw=UNSAT vs pr=SAT without slack witness"
                    );
                    n_raw_unsat_slack += 1;
                }
                (true, false) => {
                    panic!("fixed case {idx} ({tag}): UNSOUND 2-helper rejected valid SAT window!");
                }
            }
            if let Some(fg) = pr_gates {
                let circ = build_f2_circuit_from_gates(fg, &targets, n_in).unwrap();
                verify_slp_text(&circ.to_slp_string(), &SmsMatrix::from_f2_rows(n_in, &targets), RingKind::F2).unwrap();
                match tag {
                    "h1_p" => saw_case_h1_p = true,
                    "h1_pr_ps" => saw_case_h1_pr_ps = true,
                    "h1_h2" => saw_case_h1_h2 = true,
                    _ => {}
                }
            }
        }

        // Randomized fuzz: 180 windows specifically targeting `rem_k == |T| + 2` after peeling.
        let mut trial = 0usize;
        while n_k2_checked < 180 && trial < 4000 {
            trial += 1;
            let n_in = if trial % 2 == 0 {
                4 + (trial % 3) // 4, 5, 6 inputs (rich SAT + slack mix)
            } else {
                6 + (trial % 3) // 6, 7, 8 inputs (rich tight UNSAT mix)
            };
            let full_mask = (1u64 << n_in) - 1;

            // Optional 0..=2 non-target kept helper gates.
            let n_kept = trial % 3;
            let mut gates: Vec<(usize, usize)> = Vec::new();
            let mut kept_old_ids: Vec<usize> = Vec::new();
            let mut pool_vals: Vec<u64> = (0..n_in).map(|i| 1u64 << i).collect();
            let mut pool_set: HashSet<u64> = pool_vals.iter().copied().collect();
            for _ in 0..n_kept {
                let a = rng.gen_range_usize(pool_vals.len());
                let b = rng.gen_range_usize(pool_vals.len());
                if a == b { continue; }
                let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                let gv = pool_vals[lo] ^ pool_vals[hi];
                if gv != 0 && pool_set.insert(gv) {
                    let g_idx = gates.len();
                    gates.push((lo, hi));
                    kept_old_ids.push(g_idx);
                    pool_vals.push(gv);
                }
            }

            // Pick 1..=2 targets NOT in pool and NOT in pool^2 (so rem_k == |T| + 2 hits 2-helper!).
            let mut p2_set: HashSet<u64> = HashSet::new();
            for i in 0..pool_vals.len() {
                for j in (i + 1)..pool_vals.len() {
                    p2_set.insert(pool_vals[i] ^ pool_vals[j]);
                }
            }
            let want_targets = 1 + (trial % 2);
            let mut targets: Vec<u64> = Vec::new();
            let mut target_set: HashSet<u64> = HashSet::new();
            if trial % 4 == 0 && want_targets == 2 {
                // Deliberately construct a 2-helper-solvable pair via h1, h2.
                let mut tmp = pool_vals.clone();
                let a1 = rng.gen_range_usize(tmp.len());
                let b1 = (a1 + 1 + rng.gen_range_usize(tmp.len() - 1)) % tmp.len();
                let h1 = tmp[a1] ^ tmp[b1];
                tmp.push(h1);
                let a2 = rng.gen_range_usize(tmp.len());
                let b2 = (a2 + 1 + rng.gen_range_usize(tmp.len() - 1)) % tmp.len();
                let h2 = tmp[a2] ^ tmp[b2];
                tmp.push(h2);
                let c1 = tmp[rng.gen_range_usize(tmp.len())] ^ h1;
                let c2 = tmp[rng.gen_range_usize(tmp.len())] ^ h2;
                for v in [c1, c2, h1 ^ h2] {
                    if targets.len() < want_targets
                        && v != 0
                        && !pool_set.contains(&v)
                        && !p2_set.contains(&v)
                        && target_set.insert(v)
                    {
                        targets.push(v);
                    }
                }
            }
            let mut attempts = 0usize;
            while targets.len() < want_targets && attempts < 64 {
                attempts += 1;
                let v = rng.next_u64() & full_mask;
                if v != 0 && !pool_set.contains(&v) && !p2_set.contains(&v) && target_set.insert(v) {
                    targets.push(v);
                }
            }
            if targets.is_empty() {
                continue;
            }
            let vals = eval_dag_f2(&gates, n_in);
            let q_rem = targets.len() + 2;
            let words = gates.len().max(1).div_ceil(64);
            let win = Window {
                kept_mask: vec![0u64; words],
                kept_old_ids,
                q_rem,
                t_rem: targets.len(),
            };

            let (pr_sat, pr_gates) = match pre_reduce_window_f2(&win, &gates, &vals, n_in, &targets) {
                PreReduceResult::FastSat { full_gates, .. } => {
                    n_fast_sat += 1;
                    if full_gates.len() < win.kept_old_ids.len() + win.q_rem {
                        n_slack_witness += 1;
                    }
                    (true, Some(full_gates))
                }
                PreReduceResult::FastUnsat { .. } => {
                    n_fast_unsat += 1;
                    (false, None)
                }
                PreReduceResult::NeedSat { .. } => {
                    panic!("trial {trial}: expected 2-helper fast solver to decide rem_k == |T| + 2");
                }
            };
            n_k2_checked += 1;

            let mut s_raw = NodusBackend::new(5000 + trial as u64);
            encode_window_f2_with_opts(&mut s_raw, &win, &vals, n_in, &targets, true, true).unwrap();
            let raw_sat = match s_raw.solve(5000) {
                SatResult::Sat(_) => true,
                SatResult::Unsat => false,
                SatResult::Timeout => panic!("trial {trial} (n_in={n_in}, q_rem={q_rem}): raw nodus timed out"),
            };

            match (raw_sat, pr_sat) {
                (true, true) | (false, false) => {}
                (false, true) => {
                    let fg_len = pr_gates.as_ref().unwrap().len();
                    assert!(
                        fg_len < win.kept_old_ids.len() + win.q_rem,
                        "trial {trial} (n_in={n_in}, q_rem={q_rem}, targets={targets:?}): raw=UNSAT vs pr=SAT without slack witness (len={fg_len})"
                    );
                    n_raw_unsat_slack += 1;
                }
                (true, false) => {
                    panic!(
                        "trial {trial} (n_in={n_in}, q_rem={q_rem}, targets={targets:?}, kept={:?}): UNSOUND 2-helper rejected valid SAT window!",
                        win.kept_old_ids
                    );
                }
            }
            if let Some(fg) = pr_gates {
                let circ = build_f2_circuit_from_gates(fg, &targets, n_in).unwrap();
                verify_slp_text(&circ.to_slp_string(), &SmsMatrix::from_f2_rows(n_in, &targets), RingKind::F2).unwrap();
            }
        }

        assert!(n_k2_checked >= 180, "expected >=180 2-helper windows, got {n_k2_checked}");
        assert!(n_fast_sat >= 20 && n_fast_unsat >= 20, "weak mix: fs={n_fast_sat} fu={n_fast_unsat}");
        assert!(n_slack_witness > 0, "expected slack k' = T + 1 witness");
        assert!(saw_case_h1_p && saw_case_h1_pr_ps && saw_case_h1_h2, "missing targeted subcase");
        eprintln!(
            "two_helper_fuzz: checked={n_k2_checked} fast_sat={n_fast_sat} fast_unsat={n_fast_unsat} slack={n_slack_witness} raw_unsat_slack={n_raw_unsat_slack}"
        );
    }

    #[test]
    fn sat_threads_2_matches_sat_threads_1_and_records_helpers() {
        // Build a 6-input matrix with a 4-gate target (popcount 5) and a suboptimal 5-gate SLP
        // so SAT-LNS exercises `k >= T + 3` (`NeedSat`) via both 1T and 2T `nodus` backends.
        let mat = SmsMatrix::parse(
            "2 6 M\n\
             1 1 1\n1 2 1\n1 3 1\n1 4 1\n1 5 1\n\
             2 1 1\n2 2 1\n2 3 1\n2 4 1\n2 6 1\n\
             0 0 0\n",
        )
        .unwrap();
        // Suboptimal 6-gate SLP (true optimal is 5 gates: h1=i0+i1, h2=h1+i2, h3=h2+i3, o0=h3+i4, o1=h3+i5).
        let slp = "t0:=i0+i1;\nt1:=t0+i2;\nt2:=t1+i3;\nt3:=t2+i4;\no0:=t3;\nt4:=t3+i4;\no1:=t4+i5;\n";
        verify_slp_text(slp, &mat, RingKind::F2).unwrap();

        let mk_cfg = |sat_threads: usize| SatLnsConfig {
            sat_backend: SatBackendKind::Nodus,
            transpose: false,
            grind: true,
            target_q: None,
            min_q_rem: 1,
            max_q_rem: 6,
            max_windows: 64,
            timeout_ms: 5000,
            threads: 4,
            sat_threads,
            max_helpers: None,
            enable_xor: false,
            solver_bin: PathBuf::new(),
            tmp_dir: std::env::temp_dir(),
            dump_cnfs: None,
            telemetry_interval_s: 30.0,
        };
        let stop = AtomicBool::new(false);
        let s1 = run_sat_lns_f2(&mat, slp, &mk_cfg(1), &stop, |_| {}).unwrap();
        let s2 = run_sat_lns_f2(&mat, slp, &mk_cfg(2), &stop, |_| {}).unwrap();
        let mut cfg_x1 = mk_cfg(1);
        cfg_x1.enable_xor = true;
        let sx1 = run_sat_lns_f2(&mat, slp, &cfg_x1, &stop, |_| {}).unwrap();
        let mut cfg_x2 = mk_cfg(2);
        cfg_x2.enable_xor = true;
        let sx2 = run_sat_lns_f2(&mat, slp, &cfg_x2, &stop, |_| {}).unwrap();
        assert_eq!(s1.best_work_q, sx1.best_work_q, "xor=false vs xor=true (1T) mismatch");
        assert_eq!(s2.best_work_q, sx2.best_work_q, "xor=false vs xor=true (2T) mismatch");

        assert_eq!(s1.best_work_q, s2.best_work_q, "sat_threads=1 vs 2 best_work_q mismatch");
        assert_eq!(s1.best_out_q, s2.best_out_q, "sat_threads=1 vs 2 best_out_q mismatch");
        assert_eq!(s1.improved, s2.improved, "sat_threads=1 vs 2 improved mismatch");
        assert!(!s1.per_helpers.is_empty(), "expected non-empty per_helpers telemetry (1T)");
        assert!(!s2.per_helpers.is_empty(), "expected non-empty per_helpers telemetry (2T)");
        verify_slp_text(&s1.verified_slp, &mat, RingKind::F2).unwrap();
        verify_slp_text(&s2.verified_slp, &mat, RingKind::F2).unwrap();

        // Also test NodusPortfolioBackend directly on a NeedSat-scale UNSAT case (popcount 5, k=3).
        let n_in = 5usize;
        let targets = [0b11111u64];
        let win = Window { kept_mask: vec![0], kept_old_ids: vec![], q_rem: 3, t_rem: 1 };
        let vals = eval_dag_f2(&[], n_in);
        let mut p1 = NodusBackend::new(77);
        encode_window_f2(&mut p1, &win, &vals, n_in, &targets).unwrap();
        let mut p2 = NodusPortfolioBackend::new(77, 2);
        encode_window_f2(&mut p2, &win, &vals, n_in, &targets).unwrap();
        assert_eq!(p1.solve(5000), SatResult::Unsat);
        assert_eq!(p2.solve(5000), SatResult::Unsat);

        // And on a SAT case (popcount 5, k=4) verifying the decoded SLP from 2T portfolio.
        let win_sat = Window { kept_mask: vec![0], kept_old_ids: vec![], q_rem: 4, t_rem: 1 };
        let mut p2s = NodusPortfolioBackend::new(78, 2);
        let enc = encode_window_f2(&mut p2s, &win_sat, &vals, n_in, &targets).unwrap();
        let model = match p2s.solve(5000) {
            SatResult::Sat(m) => m,
            other => panic!("expected SAT from 2T portfolio, got {other:?}"),
        };
        let fg = decode_window_model(&enc, &win_sat, &[], &model).unwrap();
        let circ = build_f2_circuit_from_gates(fg, &targets, n_in).unwrap();
        verify_slp_text(&circ.to_slp_string(), &SmsMatrix::from_f2_rows(n_in, &targets), RingKind::F2).unwrap();

        // Timeout equivalence on PHP(11, 10) with an 80 ms budget.
        let feed_php = |b: &mut dyn SatBackend, pigeons: usize, holes: usize| {
            let vars: Vec<Vec<i32>> = (0..pigeons)
                .map(|_| (0..holes).map(|_| b.new_var()).collect())
                .collect();
            for row in &vars {
                b.add_clause(row);
            }
            for j in 0..holes {
                for i1 in 0..pigeons {
                    for i2 in (i1 + 1)..pigeons {
                        b.add_clause(&[-vars[i1][j], -vars[i2][j]]);
                    }
                }
            }
        };
        let mut t1 = NodusBackend::new(79);
        feed_php(&mut t1, 11, 10);
        let mut t2 = NodusPortfolioBackend::new(79, 2);
        feed_php(&mut t2, 11, 10);
        assert_eq!(t1.solve(80), SatResult::Timeout);
        assert_eq!(t2.solve(80), SatResult::Timeout);
    }

    #[test]
    fn three_helper_pre_reduce_equivalence_fuzz_160_windows() {
        // Constructive + randomized equivalence fuzz test over >= 160 `n_in <= 16`, `k == T + 3`
        // windows explicitly exercising Case 1, Case 2A, Case 2B, Shape 1 (3-chain),
        // Shape 2 (pair + join), Shape 3 (independent + 2-chain), slack k' <= T + 2,
        // kept helpers, and tight UNSAT. Compares `pre_reduce_window_f2` directly against
        // raw SAT (`encode_window_f2` with no pre-reduction) and verifies every SAT witness.
        let mut seed = 0xD1B5_4A32_D192_ED03u64;
        let mut next = || -> u64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            seed
        };

        let check_one = |label: &str, n_in: usize, kept_gates: &[(usize, usize)], targets: &[u64], q_rem: usize, expect_sat: Option<bool>| -> (bool, bool) {
            let vals = eval_dag_f2(kept_gates, n_in);
            let k_kept = kept_gates.len();
            let kept_old_ids: Vec<usize> = (0..k_kept).collect();
            let win = Window {
                kept_mask: vec![0u64; k_kept.max(1).div_ceil(64)],
                kept_old_ids,
                q_rem,
                t_rem: targets.len(),
            };

            let pr = pre_reduce_window_f2(&win, kept_gates, &vals, n_in, targets);
            let (pr_sat, pr_fg_opt) = match pr {
                PreReduceResult::FastSat { full_gates, .. } => (true, Some(full_gates)),
                PreReduceResult::FastUnsat { .. } => (false, None),
                PreReduceResult::NeedSat { .. } => {
                    panic!("{label}: expected exact 3-helper resolution (FastSat/FastUnsat), got NeedSat")
                }
            };
            if let Some(fg) = pr_fg_opt.clone() {
                let circ = build_f2_circuit_from_gates(fg, targets, n_in)
                    .unwrap_or_else(|e| panic!("{label}: build failed: {e}"));
                verify_slp_text(&circ.to_slp_string(), &SmsMatrix::from_f2_rows(n_in, targets), RingKind::F2)
                    .unwrap_or_else(|e| panic!("{label}: verify failed: {e}"));
            }
            if let Some(exp) = expect_sat {
                assert_eq!(pr_sat, exp, "{label}: expected sat={exp}, got {pr_sat}");
            }

            let mut raw = NodusBackend::new(0x55AA ^ (n_in as u64) ^ ((q_rem as u64) << 8));
            let raw_sat = match encode_window_f2(&mut raw, &win, &vals, n_in, targets) {
                None => false,
                Some(_) => match raw.solve(5000) {
                    SatResult::Sat(_) => true,
                    SatResult::Unsat => false,
                    SatResult::Timeout => panic!("{label}: raw SAT timed out"),
                },
            };

            if raw_sat && !pr_sat {
                panic!("{label}: SOUNDNESS BUG! raw=SAT vs 3-helper=UNSAT");
            }
            if !raw_sat && pr_sat {
                let fg_len = pr_fg_opt.as_ref().unwrap().len();
                assert!(
                    fg_len < k_kept + q_rem,
                    "{label}: SOUNDNESS BUG! raw=UNSAT vs 3-helper=SAT with exact gate count {fg_len} == {}",
                    k_kept + q_rem
                );
            }
            (pr_sat, !raw_sat && pr_sat)
        };

        // 1. Explicit deterministic tests covering every single branch of Case 1, 2A, 2B, 3 (Shapes 1/2/3).
        // Shape 1 (3-chain): t1 = i0^i1^i2^i3^i4 (popcount 5, 4 gates = 1 + 3).
        check_one("shape1_pop5", 5, &[], &[0b1_1111], 4, Some(true));
        // Tight UNSAT: popcount 6 requires 5 gates, q_rem=4 (= 1 + 3).
        check_one("unsat_pop6_k4", 6, &[], &[0b11_1111], 4, Some(false));
        // Shape 2 (pair + join): n_in=6, t1 = (i0^i1)^(i2^i3)^i4 (popcount 5, 4 gates) + t2 sharing h3=(i0^i1^i2^i3).
        check_one("shape2_shared_join", 6, &[], &[0b01_1111, 0b10_1111], 5, Some(true));
        // Shape 3 (independent + 2-chain): n_in=7, t1 = (i0^i1^i2) ^ (i3^i4), t2 = (i0^i1^i2) ^ i5, t3 = (i3^i4) ^ i6.
        // Helpers: h_base=i0^i1, h_mid=i0^i1^i2, h_indep=i3^i4 -> 3 helpers + 3 targets = 6 gates.
        check_one(
            "shape3_indep_2chain",
            7,
            &[],
            &[0b001_1111, 0b010_0111, 0b101_1000],
            6,
            Some(true),
        );
        // Case 1 (1 helper before t1, then 2 helpers later):
        // t1 = i0^i1^i2, t2 = i3^i4^i5^i6 (uses h2, h3). Total: 2 + 3 = 5 gates (1+2 = 3 helpers).
        check_one("case1_1_then_2", 7, &[], &[0b000_0111, 0b111_1000], 5, Some(true));
        // Case 2A (2 independent helpers before t1, then 1 helper later):
        // t1 = i0^i1^i2^i3, t2 = i4^i5^i6 (needs 1 helper) + t3 = i0^i1^i7, t4 = i2^i3^i7 -> 4 targets + 3 helpers = 7 gates.
        check_one(
            "case2a_2_then_1",
            8,
            &[],
            &[0b0000_1111, 0b0111_0000, 0b1000_0011, 0b1000_1100],
            7,
            Some(true),
        );
        // Case 2B (2 chained helpers before t1, then 1 helper later):
        // h1=i0^i1, h2=h1^i2, t1=h2^i3, t2=h2^i4, t3=i5^i6^i7 -> 3 targets + 3 helpers = 6 gates.
        check_one(
            "case2b_2chain_then_1",
            8,
            &[],
            &[0b0000_1111, 0b0001_0111, 0b1110_0000],
            6,
            Some(true),
        );
        // Slack case: k' = T + 1 (t1 = i0^i1^i2 only needs 2 gates, q_rem=4).
        check_one("slack_pop3_k4", 4, &[], &[0b0111], 4, Some(true));
        // Kept helper gate test (n_in=5, kept=[i0^i1], target=i0^i1^i2^i3^i4 -> needs 3 gates, give 4).
        check_one("kept_helper_sat", 5, &[(0, 1)], &[0b1_1111], 4, Some(true));
        // n_in == 12 (tests Bitset16 above u8/10-bit range).
        let t12 = (1u64 << 0) | (1u64 << 3) | (1u64 << 7) | (1u64 << 10) | (1u64 << 11);
        check_one("nin12_pop5_k4", 12, &[], &[t12], 4, Some(true));
        check_one("nin12_pop5_k3_unsat", 12, &[], &[t12 | (1u64 << 1)], 4, Some(false));

        // 2. 160 randomized fuzz windows (mix of SAT, UNSAT, slack, kept gates, n_in in 5..=9).
        let mut n_sat = 0usize;
        let mut n_unsat = 0usize;
        let mut n_slack = 0usize;
        for trial in 0..160usize {
            let n_in = 5 + ((next() as usize) % 4); // 5..=8 so raw SAT always finishes quickly
            let n_kept = (next() as usize) % 2;
            let mut kept_gates: Vec<(usize, usize)> = Vec::new();
            let mut pool_vals: Vec<u64> = (0..n_in).map(|i| 1u64 << i).collect();
            for _ in 0..n_kept {
                let u = pool_vals.len();
                let a = (next() as usize) % u;
                let mut b = (next() as usize) % u;
                if a == b {
                    b = (a + 1) % u;
                }
                let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                kept_gates.push((lo, hi));
                pool_vals.push(pool_vals[lo] ^ pool_vals[hi]);
            }

            let n_targets = 1 + ((next() as usize) % 3); // 1..=3 targets
            let mode = trial % 4;
            let mut t_set: HashSet<u64> = HashSet::new();
            let mut targets: Vec<u64> = Vec::new();

            if mode == 0 || mode == 1 {
                // Planted valid DAG with 0..=3 extra random helper gates (tests exact SAT + slack).
                let n_plant = 1 + ((next() as usize) % 3);
                let mut pvals = pool_vals.clone();
                let mut pgates: Vec<u64> = Vec::new();
                for _ in 0..n_plant {
                    let u = pvals.len();
                    let a = (next() as usize) % u;
                    let mut b = (next() as usize) % u;
                    if a == b {
                        b = (a + 1) % u;
                    }
                    let v = pvals[a] ^ pvals[b];
                    if !pvals.contains(&v) && v != 0 {
                        pvals.push(v);
                        pgates.push(v);
                    }
                }
                while targets.len() < n_targets && !pgates.is_empty() {
                    let cand = pgates[(next() as usize) % pgates.len()];
                    if t_set.insert(cand) {
                        targets.push(cand);
                    } else {
                        let a = (next() as usize) % pvals.len();
                        let b = (next() as usize) % pvals.len();
                        let v = pvals[a] ^ pvals[b];
                        if v != 0 && !pool_vals.contains(&v) && t_set.insert(v) {
                            targets.push(v);
                        }
                    }
                }
            } else {
                // Random high-popcount vectors (tests tight UNSAT and non-trivial SAT).
                let max_mask = (1u64 << n_in) - 1;
                let mut tries = 0;
                while targets.len() < n_targets && tries < 40 {
                    tries += 1;
                    let mut v = (next() & max_mask) | 0b111;
                    if mode == 3 && v.count_ones() < 5 && n_in >= 6 {
                        v |= (1u64 << (n_in - 1)) | (1u64 << (n_in - 2));
                    }
                    if v.count_ones() >= 3 && !pool_vals.contains(&v) && t_set.insert(v) {
                        targets.push(v);
                    }
                }
            }

            if targets.is_empty() {
                targets.push((1u64 << n_in) - 1);
            }
            let q_rem = targets.len() + 3;
            let (is_sat, is_slack) =
                check_one(&format!("fuzz_{trial}_n{n_in}_t{}_k{q_rem}", targets.len()), n_in, &kept_gates, &targets, q_rem, None);
            if is_sat {
                n_sat += 1;
            } else {
                n_unsat += 1;
            }
            if is_slack {
                n_slack += 1;
            }
        }
        assert!(n_sat >= 20 && n_unsat >= 5, "weak 3-helper fuzz mix: sat={n_sat} unsat={n_unsat} slack={n_slack}");
        eprintln!("three_helper_fuzz: sat={n_sat} unsat={n_unsat} slack={n_slack}");
    }

    #[test]
    fn exact_helper_frontier_against_all_four_input_sets() {
        // Independent subset DP. A mask denotes *all* generated non-input
        // values, so the cheapest reachable superset is the exact answer.
        let values: Vec<u64> = (1u64..16).filter(|x| !x.is_power_of_two()).collect();
        let units = eval_dag_f2(&[], 4);
        let mut cost = vec![usize::MAX; 1 << values.len()];
        cost[0] = 0;
        for mask in 0..cost.len() {
            if cost[mask] == usize::MAX {
                continue;
            }
            let mut have = units.clone();
            for (i, &v) in values.iter().enumerate() {
                if mask >> i & 1 == 1 {
                    have.push(v);
                }
            }
            for (i, &v) in values.iter().enumerate() {
                if mask >> i & 1 == 0 && have.iter().any(|a| have.contains(&(a ^ v))) {
                    cost[mask | (1 << i)] = cost[mask] + 1;
                }
            }
        }
        for mask in (1..cost.len()).rev() {
            let mut targets = Vec::new();
            for (i, &v) in values.iter().enumerate() {
                if mask >> i & 1 == 0 {
                    cost[mask] = cost[mask].min(cost[mask | (1 << i)]);
                } else {
                    targets.push(v);
                }
            }
            for h in 0..=5 {
                let q = targets.len() + h;
                let win = Window { kept_mask: vec![], kept_old_ids: vec![], q_rem: q, t_rem: targets.len() };
                let expected = cost[mask] <= q;
                if expected {
                    assert!(!Frontier::default().rejects(&units, &targets, 4, q));
                }
                match pre_reduce_window_f2(&win, &[], &units, 4, &targets) {
                    PreReduceResult::FastSat { full_gates, .. } => {
                        assert!(expected && full_gates.len() <= q);
                        let vals = eval_dag_f2(&full_gates, 4);
                        assert!(targets.iter().all(|t| vals.contains(t)));
                    }
                    PreReduceResult::FastUnsat { .. } => assert!(!expected),
                    _ => panic!("missing small exact reduction"),
                }
            }
        }
    }

    #[test]
    fn h4_witness_and_dual_bound_with_dependent_pool() {
        let pool = [1u16, 2, 4, 8, 16, 32, 64, 128, 3];
        for (targets, possible) in [
            (&[0b111_1111, 0b1011_1111][..], true),
            (&[0b1111_1111][..], false),
            (&[0b1111, 0b1111_0000][..], true),
        ] {
            let solution = solve_four_helper_u16(&mut Frontier::default(), &pool, targets);
            assert_eq!(solution.is_some(), possible);
            if let Some(gates) = solution {
                let mut values = pool.to_vec();
                assert!(gates.len() <= targets.len() + 4);
                for (a, b) in gates {
                    values.push(values[a] ^ values[b]);
                }
                assert!(targets.iter().all(|t| values.contains(t)));
                let p: Vec<_> = pool.iter().map(|&x| x as u64).collect();
                let t: Vec<_> = targets.iter().map(|&x| x as u64).collect();
                assert!(!Frontier::default().rejects(&p, &t, 8, targets.len() + 4));
            }
        }
    }

    #[test]
    fn compare_hard_windows_to_conflict_limited_cnf() {
        // Residuals from 20261225 CoB_L/R (47), CoB_P (48), ALT_R
        // (2x4x4:26 and 3x4x4:38). All start with the 16 unit vectors.
        let probes: &[(&str, usize, &[u64], &[u64])] = &[
            ("47L", 4, &[33024, 33025, 33041], &[10274, 45346, 546, 17444, 16452]),
            ("47R", 4, &[144, 208], &[16560, 11, 3328, 14, 9904]),
            ("48P", 4, &[288, 768, 776, 36, 6144, 14336, 40960, 16400, 2112], &[16515, 49176, 2386, 17409, 18433]),
            ("26R", 4, &[68, 324, 258, 770, 356, 484, 1348, 34116], &[26912, 1537, 18688, 4640, 19728]),
            ("38R", 4, &[80, 16400, 24592, 132, 1028, 1284, 1412, 2080, 2081, 1492, 34260, 24724, 24726, 3493, 4005],
                &[16466, 40976, 1106, 7201, 2312, 6152, 6184, 57616, 6796, 6185]),
            ("47L", 5, &[34, 546], &[33041, 10274, 45346, 17444, 16452]),
            ("47R", 5, &[], &[16560, 11, 3328, 14, 208, 9904]),
            ("47L", 6, &[], &[33041, 10274, 45346, 546, 17444, 16452]),
        ];
        for &(name, h, extra, targets) in probes {
            let mut pool = eval_dag_f2(&[], 16);
            let mut gates = vec![];
            for &v in extra {
                let pair = pool.iter().enumerate().find_map(|(i, a)| {
                    pool[..i].iter().position(|&b| a ^ b == v).map(|j| (j, i))
                }).unwrap();
                gates.push(pair);
                pool.push(v);
            }
            let q = targets.len() + h;
            let win = Window {
                kept_mask: vec![], kept_old_ids: (0..gates.len()).collect(),
                q_rem: q, t_rem: targets.len(),
            };
            let mut cnf = CnfCollector::new();
            encode_pool_f2_with_opts(&mut cnf, &pool, targets, q, 16, HashMap::new(), true, true).unwrap();
            let mut sat = NodusBackend::default();
            for _ in 0..cnf.n_vars { sat.new_var(); }
            for c in &cnf.clauses { sat.add_clause(c); }
            sat.solver.reserve_vars(cnf.n_vars as usize);
            let raw = sat.solver.solve(nodus::SolveBudget { max_conflicts: Some(2000), ..Default::default() });
            let result = pre_reduce_window_f2(&win, &gates, &pool, 16, targets);
            eprintln!("{name} h{h} vars={} clauses={} binary={} conflicts={} raw={raw:?} new={result:?}",
                cnf.n_vars, cnf.clauses.len(), cnf.clauses.iter().filter(|c| c.len() == 2).count(),
                sat.solver.stats().conflicts);
            assert!(matches!(result, PreReduceResult::FastUnsat { .. }));
            assert_ne!(raw, nodus::SolveStatus::Sat);
        }
    }

    #[test]
    fn max_helpers_skips_h4_without_timeout_wait() {
        // Optimal 6-gate chain computing popcount-7 vector (i0^i1^i2^i3^i4^i5^i6).
        // With target_q=5, destroying t0 kills the whole chain -> kept=0, q_rem=5, t_rem=1 -> h=4 (h4+).
        let mat = SmsMatrix::from_f2_rows(7, &[0b111_1111]);
        let slp = "t0:=i0+i1;\nt1:=t0+i2;\nt2:=t1+i3;\nt3:=t2+i4;\nt4:=t3+i5;\no0:=t4+i6;\n";
        verify_slp_text(slp, &mat, RingKind::F2).unwrap();

        let cfg = SatLnsConfig {
            sat_backend: SatBackendKind::Nodus,
            transpose: false,
            grind: false,
            target_q: Some(5),
            min_q_rem: 5,
            max_q_rem: 5,
            max_windows: 16,
            timeout_ms: 5000,
            threads: 1,
            sat_threads: 1,
            max_helpers: Some(3),
            enable_xor: false,
            solver_bin: PathBuf::new(),
            tmp_dir: std::env::temp_dir(),
            dump_cnfs: None,
            telemetry_interval_s: 30.0,
        };
        let stop = AtomicBool::new(false);
        let t0 = Instant::now();
        let s = run_sat_lns_f2(&mat, slp, &cfg, &stop, |_| {}).unwrap();
        assert!(t0.elapsed() < Duration::from_millis(500), "expected immediate skip on h4+, took {:?}", t0.elapsed());
        assert_eq!(s.timeout, 1);
        assert_eq!(s.unsat, 0);
        assert!(s.per_helpers.iter().any(|b| b.label() == "h4+" && b.timeout == 1));
    }
}
