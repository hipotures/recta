//! Exact SAT-based Large Neighborhood Search (SAT-LNS) for linear +/- SLPs over Z.
//!
//! Given a verified Q-gate witness SLP for an integer matrix M, generates upward-closed
//! destruction sets D (pruning newly dead temporaries from the kept prefix K), treats
//! the kept prefix K as fixed input vectors, and uses an external CDCL SAT solver in
//! parallel across worker threads to search for an exact rebuild of all missing targets
//! in `target_q - |K|` gates (strict two's-complement no-overflow arithmetic).

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

struct Cnf {
    n_vars: i32,
    clauses: Vec<Vec<i32>>,
}

impl Cnf {
    fn new() -> Self {
        Self {
            n_vars: 0,
            clauses: Vec::new(),
        }
    }

    fn new_var(&mut self) -> i32 {
        self.n_vars += 1;
        self.n_vars
    }

    fn add(&mut self, cl: &[i32]) {
        self.clauses.push(cl.to_vec());
    }

    fn add_xor(&mut self, a: i32, b: i32, out: i32) {
        self.add(&[-a, -b, -out]);
        self.add(&[a, b, -out]);
        self.add(&[a, -b, out]);
        self.add(&[-a, b, out]);
    }

    fn add_full_adder(&mut self, a: i32, b: i32, cin: i32, sum: i32, cout: i32) {
        let t = self.new_var();
        self.add_xor(a, b, t);
        self.add_xor(t, cin, sum);
        self.add(&[-a, -b, cout]);
        self.add(&[-a, -cin, cout]);
        self.add(&[-b, -cin, cout]);
        self.add(&[a, b, -cout]);
        self.add(&[a, cin, -cout]);
        self.add(&[b, cin, -cout]);
    }

    fn add_amo(&mut self, vars: &[i32]) {
        let n = vars.len();
        if n <= 1 {
            return;
        }
        if n <= 4 {
            for i in 0..n {
                for j in (i + 1)..n {
                    self.add(&[-vars[i], -vars[j]]);
                }
            }
            return;
        }
        let s: Vec<i32> = (0..(n - 1)).map(|_| self.new_var()).collect();
        self.add(&[-vars[0], s[0]]);
        for i in 1..(n - 1) {
            self.add(&[-vars[i], s[i]]);
            self.add(&[-s[i - 1], s[i]]);
            self.add(&[-vars[i], -s[i - 1]]);
        }
        self.add(&[-vars[n - 1], -s[n - 2]]);
    }

    fn add_eo(&mut self, vars: &[i32]) {
        self.add(vars);
        self.add_amo(vars);
    }

    fn add_at_most_k(&mut self, lits: &[i32], k: usize) {
        let n = lits.len();
        if k >= n {
            return;
        }
        if k == 0 {
            for &l in lits {
                self.add(&[-l]);
            }
            return;
        }
        let mut s = vec![vec![0i32; k]; n - 1];
        for row in &mut s {
            for v in row.iter_mut() {
                *v = self.new_var();
            }
        }
        self.add(&[-lits[0], s[0][0]]);
        for j in 1..k {
            self.add(&[-s[0][j]]);
        }
        for i in 1..n {
            if i < n - 1 {
                self.add(&[-lits[i], s[i][0]]);
                self.add(&[-s[i - 1][0], s[i][0]]);
                for j in 1..k {
                    self.add(&[-lits[i], -s[i - 1][j - 1], s[i][j]]);
                    self.add(&[-s[i - 1][j], s[i][j]]);
                }
            }
            self.add(&[-lits[i], -s[i - 1][k - 1]]);
        }
    }

    fn write_dimacs(&self, path: &str) {
        let file = File::create(path).expect("failed to create CNF file");
        let mut w = BufWriter::new(file);
        writeln!(w, "p cnf {} {}", self.n_vars, self.clauses.len()).unwrap();
        for cl in &self.clauses {
            for &lit in cl {
                write!(w, "{} ", lit).unwrap();
            }
            writeln!(w, "0").unwrap();
        }
    }
}

fn bit_of(v: i64, k: usize) -> bool {
    ((v >> k) & 1) != 0
}

fn build_prefix(cnf: &mut Cnf, sel: &[i32]) -> Vec<i32> {
    let mut pref = Vec::with_capacity(sel.len());
    pref.push(sel[0]);
    for k in 1..sel.len() {
        let p = cnf.new_var();
        cnf.add(&[-pref[k - 1], p]);
        cnf.add(&[-sel[k], p]);
        cnf.add(&[pref[k - 1], sel[k], -p]);
        pref.push(p);
    }
    pref
}

fn canon_sign(v: &[i64]) -> (Vec<i64>, i64) {
    for &x in v {
        if x != 0 {
            if x < 0 {
                return (v.iter().map(|&y| -y).collect(), -1);
            }
            break;
        }
    }
    (v.to_vec(), 1)
}

fn read_sms(path: &str) -> (usize, usize, Vec<Vec<i64>>) {
    let text = fs::read_to_string(path).expect("failed to read SMS");
    let mut lines = text
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty() && !l.starts_with('#'));
    let header = lines.next().expect("empty SMS");
    let parts: Vec<&str> = header.split_whitespace().collect();
    let rows: usize = parts[0].parse().unwrap();
    let cols: usize = parts[1].parse().unwrap();
    let mut mat = vec![vec![0i64; cols]; rows];
    for ln in lines {
        let p: Vec<&str> = ln.split_whitespace().collect();
        if p.len() < 3 {
            continue;
        }
        let r: usize = p[0].parse().unwrap();
        let c: usize = p[1].parse().unwrap();
        if r == 0 && c == 0 {
            break;
        }
        mat[r - 1][c - 1] = p[2].parse().unwrap();
    }
    (rows, cols, mat)
}

fn parse_terms(rhs: &str) -> Vec<(i64, String)> {
    let bytes = rhs.as_bytes();
    let mut i = 0usize;
    let mut terms = Vec::new();
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let mut sgn = 1i64;
        if bytes[i] == b'+' {
            i += 1;
        } else if bytes[i] == b'-' {
            sgn = -1;
            i += 1;
        }
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        let name = &rhs[start..i];
        if !name.is_empty() && name != "0" {
            terms.push((sgn, name.to_string()));
        }
    }
    terms
}

fn parse_slp_gates(path: &str, n_in: usize) -> Vec<(usize, usize, bool)> {
    let text = fs::read_to_string(path).expect("failed to read SLP");
    let mut env_map: HashMap<String, (usize, i64)> = HashMap::new();
    for k in 0..n_in {
        env_map.insert(format!("i{}", k), (k, 1));
    }
    let mut gates: Vec<(usize, usize, bool)> = Vec::new();
    for raw in text.lines() {
        let line = raw.split('#').next().unwrap_or("").trim().trim_end_matches(';');
        let Some((lhs_raw, rhs_raw)) = line.split_once(":=") else {
            continue;
        };
        let lhs = lhs_raw.trim().to_string();
        let terms = parse_terms(rhs_raw);
        if terms.is_empty() {
            continue;
        }
        let first = env_map
            .get(&terms[0].1)
            .unwrap_or_else(|| panic!("unknown variable '{}'", terms[0].1));
        let mut acc = (first.0, terms[0].0 * first.1);
        for &(sgn, ref var) in &terms[1..] {
            let &(u2, s2) = env_map
                .get(var)
                .unwrap_or_else(|| panic!("unknown variable '{}'", var));
            let (u1, e1) = acc;
            let e2 = sgn * s2;
            let (a, sa, b, sb) = if u1 <= u2 {
                (u1, e1, u2, e2)
            } else {
                (u2, e2, u1, e1)
            };
            let is_sub = sa != sb;
            let out_s = sa;
            let new_u = n_in + gates.len();
            gates.push((a, b, is_sub));
            acc = (new_u, out_s);
        }
        env_map.insert(lhs, acc);
    }
    gates
}

fn eval_dag(gates: &[(usize, usize, bool)], n_in: usize) -> Vec<Vec<i64>> {
    let mut vals = Vec::with_capacity(n_in + gates.len());
    for k in 0..n_in {
        let mut e = vec![0i64; n_in];
        e[k] = 1;
        vals.push(e);
    }
    for &(a, b, sub) in gates {
        let mut v = vec![0i64; n_in];
        for c in 0..n_in {
            v[c] = if sub {
                vals[a][c] - vals[b][c]
            } else {
                vals[a][c] + vals[b][c]
            };
        }
        vals.push(v);
    }
    vals
}

struct Window {
    kept_mask: u128,
    kept_old_ids: Vec<usize>,
    q_rem: usize,
    t_rem: usize,
}

fn build_window_from_seeds(
    seeds: &[usize],
    gates: &[(usize, usize, bool)],
    n_in: usize,
    is_target_gate: &[bool],
    all_targets: &HashSet<Vec<i64>>,
    vals: &[Vec<i64>],
    target_q: usize,
) -> Option<Window> {
    let q0 = gates.len();
    let mut dead = vec![false; q0];
    for &s in seeds {
        dead[s] = true;
    }
    for g in 0..q0 {
        let (a, b, _) = gates[g];
        if (a >= n_in && dead[a - n_in]) || (b >= n_in && dead[b - n_in]) {
            dead[g] = true;
        }
    }
    loop {
        let mut used = vec![false; q0];
        for g in 0..q0 {
            if !dead[g] {
                let (a, b, _) = gates[g];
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

    let mut covered: HashSet<Vec<i64>> = HashSet::new();
    for u in 0..n_in {
        covered.insert(canon_sign(&vals[u]).0);
    }
    for &g in &kept_old_ids {
        covered.insert(canon_sign(&vals[n_in + g]).0);
    }
    let t_rem = all_targets.iter().filter(|t| !covered.contains(*t)).count();
    if t_rem == 0 || q_rem < t_rem {
        return None;
    }

    let mut mask = 0u128;
    for &g in &kept_old_ids {
        mask |= 1u128 << g;
    }
    Some(Window {
        kept_mask: mask,
        kept_old_ids,
        q_rem,
        t_rem,
    })
}

enum SolveRes {
    Sat(Vec<(usize, usize, bool)>),
    Unsat,
    Timeout,
}

fn solve_window(
    win: &Window,
    gates: &[(usize, usize, bool)],
    vals: &[Vec<i64>],
    n_in: usize,
    all_targets: &[Vec<i64>],
    bits: usize,
    solver_bin: &str,
    timeout_s: usize,
    tmp_prefix: &str,
) -> SolveRes {
    let max_val = (1i64 << (bits - 1)) - 1;
    let k = win.kept_old_ids.len();
    let q_rem = win.q_rem;

    let mut pool_vecs: Vec<Vec<i64>> = Vec::with_capacity(n_in + k);
    for u in 0..n_in {
        pool_vecs.push(vals[u].clone());
    }
    let mut old_to_pool: HashMap<usize, usize> = HashMap::new();
    for u in 0..n_in {
        old_to_pool.insert(u, u);
    }
    for (idx, &old_g) in win.kept_old_ids.iter().enumerate() {
        let v = &vals[n_in + old_g];
        if v.iter().any(|&x| x.abs() > max_val) {
            return SolveRes::Unsat;
        }
        pool_vecs.push(v.clone());
        old_to_pool.insert(n_in + old_g, n_in + idx);
    }
    let n_pool = pool_vecs.len();

    let mut covered: HashSet<Vec<i64>> = HashSet::new();
    for v in &pool_vecs {
        covered.insert(canon_sign(v).0);
    }
    let rem_targets: Vec<Vec<i64>> = all_targets
        .iter()
        .filter(|t| !covered.contains(*t))
        .cloned()
        .collect();
    let n_targets = rem_targets.len();
    if q_rem < n_targets {
        return SolveRes::Unsat;
    }

    let mut cnf = Cnf::new();
    let n_nodes = n_pool + q_rem;

    let mut val = vec![vec![vec![0i32; bits]; n_in]; n_nodes];
    for u in 0..n_nodes {
        for c in 0..n_in {
            for b in 0..bits {
                val[u][c][b] = cnf.new_var();
            }
        }
    }

    for u in 0..n_pool {
        for c in 0..n_in {
            let entry = pool_vecs[u][c];
            for b in 0..bits {
                let lit = val[u][c][b];
                cnf.add(&[if bit_of(entry, b) { lit } else { -lit }]);
            }
        }
    }

    let mut sel_a: Vec<Vec<i32>> = Vec::with_capacity(q_rem);
    let mut sel_b: Vec<Vec<i32>> = Vec::with_capacity(q_rem);
    let mut pref_a: Vec<Vec<i32>> = Vec::with_capacity(q_rem);
    let mut pref_b: Vec<Vec<i32>> = Vec::with_capacity(q_rem);
    let mut is_sub: Vec<i32> = Vec::with_capacity(q_rem);

    for g in 0..q_rem {
        let u = n_pool + g;
        let sa: Vec<i32> = (0..u).map(|_| cnf.new_var()).collect();
        let sb: Vec<i32> = (0..u).map(|_| cnf.new_var()).collect();
        cnf.add_eo(&sa);
        cnf.add_eo(&sb);
        let pa = build_prefix(&mut cnf, &sa);
        let pb = build_prefix(&mut cnf, &sb);
        let sub_var = cnf.new_var();

        for j in 0..u {
            cnf.add(&[-sb[j], pa[j]]);
            cnf.add(&[-sb[j], -sa[j], -sub_var]);
        }

        for c in 0..n_in {
            let opa: Vec<i32> = (0..bits).map(|_| cnf.new_var()).collect();
            let opb: Vec<i32> = (0..bits).map(|_| cnf.new_var()).collect();
            for i in 0..u {
                for b in 0..bits {
                    cnf.add(&[-sa[i], -opa[b], val[i][c][b]]);
                    cnf.add(&[-sa[i], opa[b], -val[i][c][b]]);
                    cnf.add(&[-sb[i], -opb[b], val[i][c][b]]);
                    cnf.add(&[-sb[i], opb[b], -val[i][c][b]]);
                }
            }
            let mut yb = Vec::with_capacity(bits);
            for b in 0..bits {
                let y = cnf.new_var();
                cnf.add_xor(opb[b], sub_var, y);
                yb.push(y);
            }
            let mut carry = sub_var;
            for b in 0..(bits - 1) {
                let next_c = cnf.new_var();
                cnf.add_full_adder(opa[b], yb[b], carry, val[u][c][b], next_c);
                carry = next_c;
            }
            let msb = bits - 1;
            let t_msb = cnf.new_var();
            cnf.add_xor(opa[msb], yb[msb], t_msb);
            cnf.add_xor(t_msb, carry, val[u][c][msb]);
            cnf.add(&[-opa[msb], -yb[msb], carry]);
            cnf.add(&[opa[msb], yb[msb], -carry]);

            let mut forbid_min = Vec::with_capacity(bits);
            for b in 0..msb {
                forbid_min.push(val[u][c][b]);
            }
            forbid_min.push(-val[u][c][msb]);
            cnf.add(&forbid_min);
        }

        sel_a.push(sa);
        sel_b.push(sb);
        pref_a.push(pa);
        pref_b.push(pb);
        is_sub.push(sub_var);
    }

    for g in 0..q_rem.saturating_sub(1) {
        let u = n_pool + g;
        let eq_b = cnf.new_var();
        for j in 0..u {
            cnf.add(&[-sel_b[g + 1][j], pref_b[g][j]]);
            cnf.add(&[-sel_b[g][j], -sel_b[g + 1][j], eq_b]);
        }
        let eq_ab = cnf.new_var();
        for i in 0..u {
            cnf.add(&[-eq_b, -sel_a[g + 1][i], pref_a[g][i]]);
            cnf.add(&[-eq_b, -sel_a[g][i], -sel_a[g + 1][i], eq_ab]);
        }
        cnf.add(&[-eq_ab, -is_sub[g]]);
        cnf.add(&[-eq_ab, is_sub[g + 1]]);
    }

    let mut gate_matches: Vec<Vec<i32>> = vec![Vec::new(); q_rem];
    for vec in &rem_targets {
        let neg_v = cnf.new_var();
        let mut t_lits = Vec::with_capacity(q_rem);
        for g in 0..q_rem {
            let m = cnf.new_var();
            gate_matches[g].push(m);
            t_lits.push(m);
            let u = n_pool + g;
            for c in 0..n_in {
                let pos_v = vec[c];
                let neg_val = -pos_v;
                for b in 0..bits {
                    let vlit = val[u][c][b];
                    let pbit = bit_of(pos_v, b);
                    let nbit = bit_of(neg_val, b);
                    if pbit == nbit {
                        cnf.add(&[-m, if pbit { vlit } else { -vlit }]);
                    } else {
                        cnf.add(&[-m, neg_v, if pbit { vlit } else { -vlit }]);
                        cnf.add(&[-m, -neg_v, if nbit { vlit } else { -vlit }]);
                    }
                }
            }
        }
        cnf.add(&t_lits);
    }

    let mut not_tgt_lits = Vec::with_capacity(q_rem);
    for g in 0..q_rem {
        cnf.add_amo(&gate_matches[g]);
        let is_tgt = cnf.new_var();
        for &m in &gate_matches[g] {
            cnf.add(&[-m, is_tgt]);
        }
        let mut imp = Vec::with_capacity(gate_matches[g].len() + 1);
        imp.push(-is_tgt);
        imp.extend_from_slice(&gate_matches[g]);
        cnf.add(&imp);
        not_tgt_lits.push(-is_tgt);

        let mut alive = Vec::new();
        alive.push(is_tgt);
        let u = n_pool + g;
        for g2 in (g + 1)..q_rem {
            alive.push(sel_a[g2][u]);
            alive.push(sel_b[g2][u]);
        }
        cnf.add(&alive);
    }

    cnf.add_at_most_k(&not_tgt_lits, q_rem - n_targets);

    let cnf_path = format!("{}.cnf", tmp_prefix);
    cnf.write_dimacs(&cnf_path);

    let output = Command::new("timeout")
        .arg(format!("{}s", timeout_s))
        .arg(solver_bin)
        .arg("-q")
        .arg(&cnf_path)
        .output()
        .expect("failed to execute solver");
    let _ = fs::remove_file(&cnf_path);

    let code = output.status.code().unwrap_or(124);
    if code == 20 {
        return SolveRes::Unsat;
    }
    if code != 10 {
        return SolveRes::Timeout;
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut assign: HashMap<i32, bool> = HashMap::new();
    for line in stdout.lines() {
        if let Some(rest) = line.trim().strip_prefix("v ") {
            for tok in rest.split_whitespace() {
                if let Ok(lit) = tok.parse::<i32>() {
                    if lit != 0 {
                        assign.insert(lit.abs(), lit > 0);
                    }
                }
            }
        }
    }
    let is_true = |v: i32| *assign.get(&v).unwrap_or(&false);

    let mut full_gates: Vec<(usize, usize, bool)> = Vec::with_capacity(k + q_rem);
    for &old_g in &win.kept_old_ids {
        let (oa, ob, osub) = gates[old_g];
        full_gates.push((old_to_pool[&oa], old_to_pool[&ob], osub));
    }
    for g in 0..q_rem {
        let a = sel_a[g].iter().position(|&v| is_true(v)).unwrap();
        let b = sel_b[g].iter().position(|&v| is_true(v)).unwrap();
        let sub = is_true(is_sub[g]);
        full_gates.push((a, b, sub));
    }
    SolveRes::Sat(full_gates)
}

fn write_verified_slp(
    path: &str,
    full_gates: &[(usize, usize, bool)],
    mat: &[Vec<i64>],
    n_in: usize,
) {
    let vals = eval_dag(full_gates, n_in);
    let mut lookup: HashMap<Vec<i64>, (usize, i64)> = HashMap::new();
    for (u, v) in vals.iter().enumerate() {
        let (cv, sgn) = canon_sign(v);
        lookup.entry(cv).or_insert((u, sgn));
    }
    let node_name = |u: usize| {
        if u < n_in {
            format!("i{}", u)
        } else {
            format!("t{}", u - n_in)
        }
    };

    let mut out = BufWriter::new(File::create(path).expect("failed to create output SLP"));
    for (g, &(a, b, sub)) in full_gates.iter().enumerate() {
        let op = if sub { "-" } else { "+" };
        writeln!(out, "t{} := {} {} {};", g, node_name(a), op, node_name(b)).unwrap();
    }
    for (r, row) in mat.iter().enumerate() {
        if row.iter().all(|&x| x == 0) {
            writeln!(out, "o{} := 0;", r).unwrap();
            continue;
        }
        let (cv, rsgn) = canon_sign(row);
        let &(u, usgn) = lookup
            .get(&cv)
            .unwrap_or_else(|| panic!("decoded SLP missing target row {}", r));
        if rsgn * usgn > 0 {
            writeln!(out, "o{} := {};", r, node_name(u)).unwrap();
        } else {
            writeln!(out, "o{} := -{};", r, node_name(u)).unwrap();
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut sms_path = String::new();
    let mut slp_path = String::new();
    let mut out_path = String::new();
    let mut solver_bin = String::new();
    let mut target_q = 24usize;
    let mut bits = 4usize;
    let mut min_q_rem = 1usize;
    let mut max_q_rem = 15usize;
    let mut max_windows = 320usize;
    let mut timeout_s = 5usize;
    let mut threads = 16usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--sms" => { i += 1; sms_path = args[i].clone(); }
            "--slp" => { i += 1; slp_path = args[i].clone(); }
            "--out" => { i += 1; out_path = args[i].clone(); }
            "--solver" => { i += 1; solver_bin = args[i].clone(); }
            "--target-q" => { i += 1; target_q = args[i].parse().unwrap(); }
            "--bits" => { i += 1; bits = args[i].parse().unwrap(); }
            "--min-q-rem" => { i += 1; min_q_rem = args[i].parse().unwrap(); }
            "--max-q-rem" => { i += 1; max_q_rem = args[i].parse().unwrap(); }
            "--max-windows" => { i += 1; max_windows = args[i].parse().unwrap(); }
            "--timeout-s" => { i += 1; timeout_s = args[i].parse().unwrap(); }
            "--threads" => { i += 1; threads = args[i].parse().unwrap(); }
            other => panic!("unknown arg: {}", other),
        }
        i += 1;
    }

    let t0 = Instant::now();
    let (_n_out, n_in, mat) = read_sms(&sms_path);
    let gates = parse_slp_gates(&slp_path, n_in);
    let q0 = gates.len();
    assert!(q0 <= 128, "q0={} exceeds u128 mask capacity", q0);
    let vals = eval_dag(&gates, n_in);

    let max_val = (1i64 << (bits - 1)) - 1;
    let init_max_abs = vals
        .iter()
        .flatten()
        .map(|x| x.abs())
        .max()
        .unwrap_or(1);
    assert!(
        init_max_abs <= max_val,
        "initial SLP has max|v|={} > {}-bit limit {}",
        init_max_abs,
        bits,
        max_val
    );

    let mut target_set: HashSet<Vec<i64>> = HashSet::new();
    let mut all_targets: Vec<Vec<i64>> = Vec::new();
    for row in &mat {
        let nnz: Vec<i64> = row.iter().copied().filter(|&x| x != 0).collect();
        if nnz.is_empty() || (nnz.len() == 1 && nnz[0].abs() == 1) {
            continue;
        }
        let (cv, _) = canon_sign(row);
        if target_set.insert(cv.clone()) {
            all_targets.push(cv);
        }
    }

    let mut is_target_gate = vec![false; q0];
    let mut covered0: HashSet<Vec<i64>> = HashSet::new();
    for g in 0..q0 {
        let (cv, _) = canon_sign(&vals[n_in + g]);
        if target_set.contains(&cv) {
            is_target_gate[g] = true;
            covered0.insert(cv);
        }
    }
    assert_eq!(
        covered0.len(),
        all_targets.len(),
        "initial SLP does not cover all targets ({}/{})",
        covered0.len(),
        all_targets.len()
    );

    let mut seen: HashSet<u128> = HashSet::new();
    let mut windows: Vec<Window> = Vec::new();
    let mut try_seed = |seeds: &[usize]| {
        if let Some(w) = build_window_from_seeds(
            seeds,
            &gates,
            n_in,
            &is_target_gate,
            &target_set,
            &vals,
            target_q,
        ) {
            if w.q_rem >= min_q_rem && w.q_rem <= max_q_rem && seen.insert(w.kept_mask) {
                windows.push(w);
            }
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

    windows.sort_by_key(|w| (w.q_rem, w.q_rem - w.t_rem, w.kept_mask));
    let total_gen = windows.len();
    if windows.len() > max_windows {
        let mut picked = Vec::with_capacity(max_windows);
        let step = windows.len() as f64 / max_windows as f64;
        for idx in 0..max_windows {
            let pos = (idx as f64 * step) as usize;
            picked.push(std::mem::replace(
                &mut windows[pos],
                Window {
                    kept_mask: 0,
                    kept_old_ids: Vec::new(),
                    q_rem: 0,
                    t_rem: 0,
                },
            ));
        }
        windows = picked;
    }

    let n_run = windows.len();
    let max_q_seen = windows.iter().map(|w| w.q_rem).max().unwrap_or(0);
    let min_q_seen = windows.iter().map(|w| w.q_rem).min().unwrap_or(0);
    eprintln!(
        "SAT-LNS start: q0={} -> target_q={} bits={} (init_max|v|={}) | unique={} (running {}, q_rem={}..={}) threads={} to={}s",
        q0, target_q, bits, init_max_abs, total_gen, n_run, min_q_seen, max_q_seen, threads, timeout_s
    );

    let next_idx = AtomicUsize::new(0);
    let unsat_cnt = AtomicUsize::new(0);
    let to_cnt = AtomicUsize::new(0);
    let unsat_by_q: Vec<AtomicUsize> = (0..=max_q_rem).map(|_| AtomicUsize::new(0)).collect();
    let to_by_q: Vec<AtomicUsize> = (0..=max_q_rem).map(|_| AtomicUsize::new(0)).collect();
    let found = AtomicBool::new(false);
    let winner: Mutex<Option<Vec<(usize, usize, bool)>>> = Mutex::new(None);
    let pid = std::process::id();

    thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    if found.load(Ordering::Relaxed) {
                        break;
                    }
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= windows.len() {
                        break;
                    }
                    let w = &windows[idx];
                    let tmp = format!("/tmp/sat_lns_{}_{}", pid, idx);
                    match solve_window(
                        w,
                        &gates,
                        &vals,
                        n_in,
                        &all_targets,
                        bits,
                        &solver_bin,
                        timeout_s,
                        &tmp,
                    ) {
                        SolveRes::Sat(full) => {
                            if !found.swap(true, Ordering::SeqCst) {
                                *winner.lock().unwrap() = Some(full);
                                eprintln!(
                                    "  *** SAT HIT on window #{} (q_rem={}, t_rem={}, temps={}) at {:.2}s! ***",
                                    idx,
                                    w.q_rem,
                                    w.t_rem,
                                    w.q_rem - w.t_rem,
                                    t0.elapsed().as_secs_f64()
                                );
                            }
                            break;
                        }
                        SolveRes::Unsat => {
                            unsat_cnt.fetch_add(1, Ordering::Relaxed);
                            unsat_by_q[w.q_rem].fetch_add(1, Ordering::Relaxed);
                        }
                        SolveRes::Timeout => {
                            to_cnt.fetch_add(1, Ordering::Relaxed);
                            to_by_q[w.q_rem].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            });
        }
    });

    let elapsed = t0.elapsed().as_secs_f64();
    let mut breakdown = String::new();
    for qr in min_q_seen..=max_q_seen {
        let u = unsat_by_q[qr].load(Ordering::Relaxed);
        let t = to_by_q[qr].load(Ordering::Relaxed);
        if u + t > 0 {
            breakdown.push_str(&format!(" q{}:{}/{}", qr, u, t));
        }
    }

    if let Some(full) = winner.into_inner().unwrap() {
        write_verified_slp(&out_path, &full, &mat, n_in);
        println!(
            "SAT_LNS_HIT {} -> q={} in {:.2}s (unsat={} timeout={}) [unsat/to:{}]",
            out_path,
            full.len(),
            elapsed,
            unsat_cnt.load(Ordering::Relaxed),
            to_cnt.load(Ordering::Relaxed),
            breakdown
        );
    } else {
        println!(
            "SAT_LNS_NONE in {:.2}s (ran={}, unsat={}, timeout={}) [unsat/to:{}]",
            elapsed,
            n_run,
            unsat_cnt.load(Ordering::Relaxed),
            to_cnt.load(Ordering::Relaxed),
            breakdown
        );
    }
}
