//! Search a verified square-basis bundle by exchanging one basis row per step.
//! Work in the original input coordinates on L, R and P^T. A triangle
//! ±x ±y ±z = 0 lets us reconstruct any one of its forms from the other
//! two in one addition, up to sign. Count gates by closing the dictionary
//! from the proposed inputs, then deleting optional forms one at a time.
//! This gives a feasible cost up to signs. The Q pass solves
//! signs jointly after transposing P back. Only verified winners are saved.

use crate::{
    algebra::{BigRat, RingKind},
    bundle::{BundleVerifyReport, verify_bundle},
    circuit::{Circuit, LinearOp::*},
    sign_absorb_q::{SignAbsorbConfig, run_sign_absorb_q},
};
use anyhow::{Context, Result, ensure};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

type Form = [i32; 16];
type Mask = u128;

fn negative(v: Form) -> Form {
    v.map(|x| -x)
}

fn canonical(v: Form) -> Form {
    v.max(negative(v))
}

// Keep ample headroom for forming pairs and taking either sign.
fn combine(a: Form, b: Form, sign: i32, ring: RingKind) -> Form {
    std::array::from_fn(|i| {
        if ring == RingKind::F2 {
            a[i] ^ b[i]
        } else {
            a[i] + sign * b[i]
        }
    })
}

// Coordinates are in half units over Q, so the two dyadic input transforms
// of the rank-48 scheme can be traced exactly. Reject finer denominators.
fn scale(v: Form, c: &BigRat) -> Result<Form> {
    if c.is_one() {
        return Ok(v);
    }
    if c.is_neg_one() {
        return Ok(negative(v));
    }
    if c == &BigRat::from_i64(2) {
        return Ok(v.map(|x| x * 2));
    }
    ensure!(
        c == &BigRat::from_frac_i64(1, 2)? && v.iter().all(|x| x % 2 == 0),
        "unsupported scaling {c}"
    );
    Ok(v.map(|x| x / 2))
}
fn trace(c: Circuit, mut wires: Vec<Form>, forms: &mut Vec<Form>) -> Result<Vec<Form>> {
    ensure!(c.n_in == wires.len(), "incompatible basis");
    for gate in c.ops {
        let v = match gate {
            Add(a, b) => combine(wires[a], wires[b], 1, c.ring),
            Sub(a, b) => combine(wires[a], wires[b], -1, c.ring),
            Neg(a) if c.ring == RingKind::F2 => wires[a],
            Neg(a) => negative(wires[a]),
            Scale(i, c) => scale(wires[i], &c)?,
        };
        ensure!(
            v.iter().all(|x| x.unsigned_abs() <= 1 << 26),
            "form exceeds compact coefficient range"
        );
        wires.push(v);
        let key = canonical(v);
        if key != [0; 16] && !forms.contains(&key) {
            forms.push(key);
        }
    }
    c.outputs
        .into_iter()
        .map(|o| {
            let (i, s) = o.context("unsupported zero output")?;
            let v = if c.ring == RingKind::F2 {
                wires[i]
            } else {
                scale(wires[i], &s)?
            };
            ensure!(v != [0; 16], "zero output");
            if !forms.contains(&canonical(v)) {
                forms.push(canonical(v))
            }
            Ok(v)
        })
        .collect()
}

fn bits(mut x: Mask) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if x == 0 {
            return None;
        }
        let i = x.trailing_zeros() as usize;
        x &= x - 1;
        Some(i)
    })
}

#[derive(Clone)]
struct Dictionary {
    forms: Vec<Form>,
    ring: RingKind,
    relations: Vec<Mask>,
}

impl Dictionary {
    // Branch by the first omitted optional member of a feasible witness.
    // Every cheaper solution must omit at least one such member. Earlier
    // members are forced in later branches so the subtrees are disjoint.
    fn minimum(&self, inputs: Mask, targets: Mask, extra: Mask, nodes: &mut usize) -> Option<Mask> {
        fn visit(
            d: &Dictionary,
            inputs: Mask,
            forced: Mask,
            allowed: Mask,
            best: &mut Mask,
            nodes: &mut usize,
        ) {
            *nodes += 1;
            if forced.count_ones() >= best.count_ones() {
                return;
            }
            let Some(w) = d.shrink(inputs, forced, allowed) else {
                return;
            };
            if w.count_ones() < best.count_ones() {
                *best = w;
            }
            let mut required = forced;
            for i in bits(w & !forced) {
                if required.count_ones() >= best.count_ones() {
                    break;
                }
                visit(d, inputs, required, allowed & !(1 << i), best, nodes);
                required |= 1 << i;
            }
        }
        let mut best = Mask::MAX;
        visit(
            self,
            inputs,
            targets & !inputs,
            (targets | extra) & !inputs,
            &mut best,
            nodes,
        );
        (best != Mask::MAX).then_some(best)
    }
    fn new(mut forms: Vec<Form>, ring: RingKind, extra: usize) -> Result<Self> {
        ensure!(forms.len() <= 127, "at most 127 distinct forms");
        let signs: &[i32] = if ring == RingKind::F2 { &[1] } else { &[1, -1] };
        if extra != 0 {
            // Forms with several decompositions can connect multiple chains.
            let mut freq = HashMap::<Form, usize>::new();
            for (i, &x) in forms.iter().enumerate() {
                for &y in &forms[..i] {
                    for &sign in signs {
                        let key = canonical(combine(x, y, sign, ring));
                        if !forms.contains(&key) {
                            *freq.entry(key).or_default() += 1;
                        }
                    }
                }
            }
            let mut ranked: Vec<_> = freq
                .into_iter()
                .filter(|x| x.1 >= 2)
                .map(|(x, c)| (c, x))
                .collect();
            ranked.sort_unstable();
            forms.extend(
                ranked
                    .into_iter()
                    .rev()
                    .take(extra.min(127 - forms.len()))
                    .map(|(_, x)| x),
            );
        }
        let mut triangles = vec![];
        if ring == RingKind::F2 {
            let packed: Vec<u16> = forms
                .iter()
                .map(|f| f.iter().rev().fold(0, |a, &b| (a << 1) | b as u16))
                .collect();
            let mut index = [0u8; 65536];
            for (i, &x) in packed.iter().enumerate() {
                for (j, &y) in packed[..i].iter().enumerate() {
                    let k = index[(x ^ y) as usize] as usize;
                    if k != 0 && k <= j {
                        triangles.push((1u128 << i) | (1 << j) | (1 << (k - 1)));
                    }
                }
                index[x as usize] = (i + 1) as u8;
            }
            return Ok(Self {
                forms,
                ring,
                relations: triangles,
            });
        }
        for (i, &x) in forms.iter().enumerate() {
            for (j, &y) in forms[..i].iter().enumerate() {
                for &sign in signs {
                    let z = canonical(combine(x, y, sign, ring));
                    if let Some(h) = forms[..j].iter().position(|&u| u == z) {
                        triangles.push((1u128 << i) | (1 << j) | (1 << h));
                    }
                }
            }
        }
        Ok(Self {
            forms,
            ring,
            relations: triangles,
        })
    }

    fn index(&self, x: Form) -> usize {
        self.forms
            .iter()
            .position(|&y| y == canonical(x))
            .expect("registered form")
    }

    fn mask(&self, v: &[Form]) -> Mask {
        v.iter().fold(0, |m, &x| m | 1 << self.index(x))
    }

    // The same closure order is used for scoring and witness emission.
    fn close(
        &self,
        mut known: Mask,
        allowed: Mask,
        mut emit: impl FnMut(usize, Option<usize>, usize),
    ) -> Mask {
        loop {
            let old = known;
            for &tri in &self.relations {
                let d = tri & !known;
                if d & allowed != 0 && d.is_power_of_two() {
                    let mut parents = bits(tri & known);
                    emit(
                        parents.next().unwrap(),
                        parents.next(),
                        d.trailing_zeros() as usize,
                    );
                    known |= d;
                }
            }
            if known == old {
                return known;
            }
        }
    }

    fn shrink(&self, inputs: Mask, targets: Mask, extra: Mask) -> Option<Mask> {
        let reachable = |a| targets & !self.close(inputs, a, |_, _, _| {}) == 0;
        let mut allowed = targets | extra;
        if !reachable(allowed) {
            return None;
        }
        let mut optional = extra & !targets & !inputs;
        while optional != 0 {
            let bit = 1u128 << (127 - optional.leading_zeros());
            optional ^= bit;
            if reachable(allowed ^ bit) {
                allowed ^= bit;
            }
        }
        Some(allowed & !inputs)
    }

    fn emit(&self, inputs: &[Form], targets: &[Form], allowed: Mask, transpose: bool) -> String {
        // Map each canonical vector to its actual wire and polarity.
        let mut wires = [(0usize, 1i32); 128];
        for (i, &v) in inputs.iter().enumerate() {
            wires[self.index(v)] = (i, if v == canonical(v) { 1 } else { -1 });
        }
        let mut ops = vec![];
        let known = self.close(self.mask(inputs), allowed, |i, j, k| {
            let (u, si) = wires[i];
            let Some(j) = j else {
                let c = if self.forms[i].map(|x| x * 2) == self.forms[k] {
                    BigRat::from_i64(2)
                } else {
                    BigRat::from_frac_i64(1, 2).unwrap()
                };
                wires[k] = (inputs.len() + ops.len(), si);
                ops.push(Scale(u, c));
                return;
            };
            let (v, sj) = wires[j];
            let x = self.forms[i].map(|x| x * si);
            let y = self.forms[j].map(|x| x * sj);
            let sum = combine(x, y, 1, self.ring);
            let (op, z) = if canonical(sum) == self.forms[k] {
                (Add(u, v), sum)
            } else {
                (Sub(u, v), combine(x, y, -1, self.ring))
            };
            assert_eq!(canonical(z), self.forms[k]);
            wires[k] = (
                inputs.len() + ops.len(),
                if z == canonical(z) { 1 } else { -1 },
            );
            ops.push(op);
        });
        assert_eq!(self.mask(targets) & !known, 0);
        let outputs = targets
            .iter()
            .map(|&v| {
                let (i, sg) = wires[self.index(v)];
                let sign = if v == canonical(v) { sg } else { -sg };
                Some((i, BigRat::from_i64(sign.into())))
            })
            .collect();
        let c = Circuit::new(inputs.len(), self.ring, ops, outputs);
        let c = if transpose { c.transpose() } else { c };
        c.to_slp_string(false)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Objective {
    Core,
    Total,
}

impl Objective {
    fn key(self, (core, boundary): (usize, usize)) -> (usize, usize) {
        match self {
            Self::Core => (core, boundary),
            Self::Total => (core + boundary, core),
        }
    }
}

#[derive(Clone, Copy)]
pub struct Search {
    pub width: usize,
    pub depth: usize,
    pub extra: usize,
    pub objective: Objective,
    /// Minimize the helper subset exactly for each surviving basis.
    pub exact: bool,
}
struct Leg {
    ring: RingKind,
    transposed: bool,
    dims: [usize; 3],
    units: Vec<Form>,
    basis: Vec<Form>,
    targets: Vec<Form>,
    forms: Vec<Form>,
    cob_forms: Mask,
    core_forms: Vec<Form>,
}

fn load_leg(b: &BundleVerifyReport, leg: usize) -> Result<Leg> {
    let transpose = leg == 2;
    let parse = |i: usize| -> Result<Circuit> {
        let l = &b.legs[i];
        let c = Circuit::from_slp_text(&fs::read_to_string(&l.slp_path)?, l.cols, l.rows, b.ring)?;
        Ok(if transpose { c.transpose() } else { c })
    };
    let cob = parse(leg + 3)?;
    let core = parse(leg)?;
    let n = cob.n_in;
    ensure!(n <= 16 && b.rank >= n, "expected input size <=16");
    let units: Vec<Form> = (0..n)
        .map(|i| {
            let mut a = [0; 16];
            a[i] = if b.ring == RingKind::Q { 2 } else { 1 };
            a
        })
        .collect();
    let mut forms = units.clone();
    let basis = trace(cob, units.clone(), &mut forms)?;
    ensure!(forms.len() <= 127, "at most 127 distinct forms");
    let cob_forms = (1u128 << forms.len()) - 1;
    let mut core_forms = vec![];
    let targets = trace(core, basis.clone(), &mut core_forms)?;
    for &v in &core_forms {
        if !forms.contains(&v) {
            forms.push(v);
        }
    }
    Ok(Leg {
        ring: b.ring,
        transposed: transpose && b.c_order == crate::format::COrder::RowMajor,
        dims: [b.m, b.k, b.n],
        units,
        basis,
        targets,
        forms,
        cob_forms,
        core_forms,
    })
}
fn exchange(b: &BundleVerifyReport, leg: usize, opt: &Search) -> Result<Option<(String, String)>> {
    let transpose = leg == 2;
    let Leg {
        units,
        basis,
        targets,
        forms,
        cob_forms,
        core_forms,
        ..
    } = load_leg(b, leg)?;
    let n = units.len();
    let original = forms.len();
    let dict = Dictionary::new(forms, b.ring, opt.extra)?;
    // A two-element relation is a reversible one-shift edge. Allow
    // these only on the boundary, keeping the core purely additive.
    let mut basis_dict = dict.clone();
    if b.ring == RingKind::Q {
        for (i, &v) in dict.forms.iter().enumerate() {
            if let Some(j) = dict.forms.iter().position(|&w| w == v.map(|x| x * 2)) {
                basis_dict.relations.push((1u128 << i) | (1 << j));
            }
        }
    }
    let all = (1u128 << dict.forms.len()) - 1;
    let added = all ^ ((1u128 << original) - 1);
    let inputs = dict.mask(&units);
    let required = dict.mask(&targets);
    let initial = dict.mask(&basis);
    ensure!(
        initial.count_ones() as usize == n,
        "duplicate basis coordinates"
    );
    let core_allowed = dict.mask(&core_forms) | initial | added;
    let cob_allowed = cob_forms | initial | added;
    // The rank - n output accumulation is constant for P^T.
    ensure!(
        b.legs[leg].stats.shifts == 0 && b.legs[leg].stats.scalings == 0,
        "requires an additive core"
    );
    let offset = if transpose { b.rank - n } else { 0 };
    let start = (
        b.legs[leg]
            .stats
            .add_sub
            .checked_sub(offset)
            .context("unused products")?,
        b.legs[leg + 3].stats.add_sub + b.legs[leg + 3].stats.shifts,
    );
    let mut best = start;
    let mut nodes = 0;
    let mut witness = None;
    let mut beam = vec![initial];
    if opt.objective == Objective::Total {
        beam.push(inputs);
    }
    let mut seen = HashSet::new();
    for _ in 0..opt.depth {
        let mut next = vec![];
        for basis in beam {
            for i in bits(basis) {
                let retained = basis ^ (1 << i);
                for j in bits(all & !retained) {
                    let candidate = retained | (1 << j);
                    if !seen.insert(candidate) {
                        continue;
                    }
                    let pool = if opt.exact { all } else { core_allowed };
                    let Some(h) = (if opt.exact {
                        dict.minimum(candidate, required, pool, &mut nodes)
                    } else {
                        dict.shrink(candidate, required, pool)
                    }) else {
                        continue;
                    };
                    if h.count_ones() as usize > opt.objective.key(start).0 + 1 {
                        continue;
                    }
                    let Some(c) = (if opt.exact {
                        basis_dict.minimum(inputs, candidate, all, &mut nodes)
                    } else {
                        basis_dict.shrink(inputs, candidate, cob_allowed)
                    }) else {
                        continue;
                    };
                    let score = (h.count_ones() as usize, c.count_ones() as usize);
                    if opt.objective.key(score) < opt.objective.key(best) {
                        best = score;
                        witness = Some((candidate, h, c));
                    }
                    next.push((opt.objective.key(score), candidate));
                }
            }
        }
        next.sort_unstable();
        beam = next.into_iter().take(opt.width).map(|x| x.1).collect();
        if beam.is_empty() {
            break;
        }
    }
    eprintln!(
        "{} bases={} subset_nodes={nodes} projected operations {:?} -> {:?}",
        b.legs[leg].name,
        seen.len(),
        start,
        best
    );
    Ok(witness.map(|(candidate, h, c)| {
        let rows: Vec<_> = bits(candidate).map(|i| dict.forms[i]).collect();
        (
            dict.emit(&rows, &targets, h, transpose),
            basis_dict.emit(&units, &rows, c, transpose),
        )
    }))
}

/// Rebuild a six-factor bundle and retain only a verified strict improvement.
pub fn run_exchange(b: &BundleVerifyReport, out: &Path, opt: &Search) -> Result<()> {
    ensure!(
        opt.width > 0 && opt.depth > 0,
        "width and depth must be positive"
    );
    ensure!(
        b.is_cob_bundle && b.d == [b.m * b.k, b.k * b.n, b.m * b.n],
        "exchange requires square boundaries"
    );
    ensure!(!out.exists(), "choose a new output directory");
    let mut texts = b
        .legs
        .iter()
        .map(|l| fs::read_to_string(&l.slp_path))
        .collect::<std::io::Result<Vec<_>>>()?;
    for leg in 0..3 {
        if let Some((core, cob)) = exchange(b, leg, opt)? {
            texts[leg] = core;
            texts[leg + 3] = cob;
        }
    }

    publish(b, out, opt.objective, &texts)
}

fn publish(
    b: &BundleVerifyReport,
    out: &Path,
    objective: Objective,
    texts: &[String],
) -> Result<()> {
    let ring = b.ring;
    let dims = (b.m, b.k, b.n);
    ensure!(!out.exists(), "choose a new output directory");
    // Only publish after exact AST and Brent checks on the final orientation.
    let tmp = out.with_extension(format!("stage-{}", std::process::id()));
    fs::create_dir(&tmp)?;
    let result = (|| -> Result<()> {
        let raw = tmp.join("raw");
        fs::create_dir(&raw)?;
        for (l, text) in b.legs.iter().zip(texts) {
            fs::write(raw.join(format!("{}.slp", l.name)), text)?;
        }
        let candidate = if ring == RingKind::Q {
            let signed = tmp.join("signed");
            run_sign_absorb_q(&SignAbsorbConfig {
                bundle_dir: raw,
                out_dir: signed.clone(),
                dims,
                opt_fallback: false,
                threads: 1,
                opt_trials: 1,
                seed: 42,
            })?;
            signed
        } else {
            raw
        };
        let after = verify_bundle(&candidate, ring, Some(dims))?;
        let score = |r: &BundleVerifyReport| (r.core_ops(), r.one_shot());
        if objective.key((after.core_ops(), after.cob_ops()))
            < objective.key((b.core_ops(), b.cob_ops()))
        {
            fs::rename(candidate, out)?;
            println!(
                "core/total {:?} -> {:?}, Brent {}/{}",
                score(b),
                score(&after),
                after.brent_ok,
                after.brent_total
            );
        } else {
            println!("No strict improvement");
        }
        Ok(())
    })();
    fs::remove_dir_all(&tmp)?;
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::eval_slp_to_matrix;
    // Each shared axis has 12 moves, each affecting two legs. The two
    // unchanged 166 costs are tight by tests/rank47.rs. Here even changing
    // either leg in isolation cannot save a gate at distance one.
    #[test]
    fn one_transvection_cannot_beat_either_166_frame() {
        use crate::sat_lns::{PreReduceResult, Window, eval_dag_f2, pre_reduce_window_f2};
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../results");
        let units = eval_dag_f2(&[], 16);
        let mut checked = 0;
        for name in ["4x4x4_47_f2_158_166", "4x4x4_47_f2_157_166"] {
            let b = verify_bundle(&root.join(name), RingKind::F2, Some((4, 4, 4))).unwrap();
            for l in 0..3 {
                let leg = load_leg(&b, l).unwrap();
                let cost = b.legs[l].stats.add_sub + b.legs[l + 3].stats.add_sub
                    - if l == 2 { 31 } else { 0 };
                for axis in [l, (l + 1) % 3] {
                    for i in 0..4 {
                        for j in 0..4 {
                            if i == j {
                                continue;
                            }
                            let step = Step {
                                axis,
                                i,
                                j,
                                sign: 1,
                            };
                            let (_, _, tt) = leg.transformed(l, &[step]).unwrap();
                            let rows: Vec<u64> = tt
                                .iter()
                                .map(|x| x.iter().rev().fold(0, |v, &z| v * 2 + z as u64))
                                .collect();
                            let w = Window {
                                kept_mask: vec![],
                                kept_old_ids: vec![],
                                q_rem: cost - 1,
                                t_rem: rows.iter().filter(|x| !x.is_power_of_two()).count(),
                            };
                            assert!(
                                matches!(
                                    pre_reduce_window_f2(&w, &[], &units, 16, &rows),
                                    PreReduceResult::FastUnsat { .. }
                                ),
                                "{name} leg {l} {step:?}"
                            );
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(checked, 144);
    }

    #[test]
    fn exact_subsets_match_brute_force() {
        let v = |x: usize| std::array::from_fn(|i| ((x >> i) & 1) as i32);
        let d = Dictionary::new((1..=11).map(v).collect(), RingKind::F2, 0).unwrap();
        let inputs = d.mask(&[v(1), v(2), v(4), v(8)]);
        let all = (1u128 << 11) - 1;
        let mut nodes = 0;
        for t in 1..=all {
            if t & inputs != 0 {
                continue;
            }
            let mut s = all & !inputs & !t;
            let mut best = u32::MAX;
            loop {
                if t & !d.close(inputs, t | s, |_, _, _| {}) == 0 {
                    best = best.min((s | t).count_ones());
                }
                if s == 0 {
                    break;
                }
                s = (s - 1) & all & !inputs & !t;
            }
            assert_eq!(
                d.minimum(inputs, t, all, &mut nodes).unwrap().count_ones(),
                best
            );
        }
    }

    #[test]
    fn transvections_preserve_rectangular_bundles() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../results");
        for (ring, name) in [
            (RingKind::Q, "2x4x4_26_q_72_93"),
            (RingKind::F2, "2x4x4_26_f2_68_91"),
        ] {
            let b = verify_bundle(&root.join(name), ring, Some((2, 4, 4))).unwrap();
            let dir = std::env::temp_dir().join(format!(
                "recta-transvections-{ring:?}-{}",
                std::process::id()
            ));
            fs::create_dir(&dir).unwrap();
            let path = [
                Step {
                    axis: 0,
                    i: 0,
                    j: 1,
                    sign: 1,
                },
                Step {
                    axis: 2,
                    i: 3,
                    j: 0,
                    sign: -1,
                },
                Step {
                    axis: 1,
                    i: 2,
                    j: 1,
                    sign: 1,
                },
            ];
            for i in 0..3 {
                let leg = load_leg(&b, i).unwrap();
                let (_, Some((core, cob))) =
                    sandwich_leg(&leg, i, &path, Objective::Total, true, &mut 0).unwrap()
                else {
                    panic!("missing witness")
                };
                for (j, text) in [(i, core), (i + 3, cob)] {
                    fs::write(dir.join(format!("{}.slp", b.legs[j].name)), text).unwrap();
                }
            }
            let result = verify_bundle(&dir, ring, Some((2, 4, 4)));
            fs::remove_dir_all(&dir).unwrap();
            assert_eq!(result.unwrap().brent_ok, 1024);
        }
    }
    #[test]
    fn reversible_half_edge() {
        let mut unit = [0; 16];
        unit[0] = 2;
        let half = unit.map(|x| x / 2);
        let mut d = Dictionary::new(vec![unit, half], RingKind::Q, 0).unwrap();
        d.relations.push(3);
        for (x, y) in [(unit, half), (half, unit)] {
            let slp = d.emit(&[x], &[y], d.mask(&[y]), false);
            let c = Circuit::from_slp_text(&slp, 1, 1, RingKind::Q).unwrap();
            assert_eq!(trace(c, vec![x], &mut vec![]).unwrap(), vec![y]);
        }
    }

    #[test]
    fn signed_triangle_closes_in_every_direction() {
        for ring in [RingKind::F2, RingKind::Q] {
            let mut x = [0; 16];
            x[0] = 1;
            let mut y = [0; 16];
            y[1] = 1;
            let z = combine(x, y, -1, ring);
            let d = Dictionary::new(vec![x, y, z], ring, 0).unwrap();
            for (a, b, c) in [(x, y, z), (x, z, y), (z, y, x)] {
                let allowed = d.shrink(d.mask(&[a, b]), d.mask(&[c]), 0).unwrap();
                assert_eq!(allowed.count_ones(), 1);
                let text = d.emit(&[a, b], &[c], allowed, false);
                let (_, stats) = eval_slp_to_matrix(&text, ring, Some((1, 2))).unwrap();
                assert_eq!(stats.add_sub, 1);
                let circuit = Circuit::from_slp_text(&text, 2, 1, ring).unwrap();
                assert_eq!(trace(circuit, vec![a, b], &mut vec![]).unwrap(), vec![c]);
            }
        }
    }
}
/// A transvection I + sign E_ij on the shared index axis. On row-major
/// coefficient matrices U,V,W^T the action is P U Q^-1, Q V R^-1,
/// R W^T P^-1. The inverse negates the off-diagonal entry.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Ord, PartialOrd)]
struct Step {
    sign: i32,
    axis: usize,
    i: usize,
    j: usize,
}
impl Step {
    fn acts(self, leg: usize) -> bool {
        self.axis == leg || self.axis == (leg + 1) % 3
    }
    fn apply(self, leg: usize, data: &Leg, x: &mut Form) {
        if !self.acts(leg) {
            return;
        }
        let Self { i, j, .. } = self;
        let left = self.axis == leg;
        let (dst, src) = if left { (i, j) } else { (j, i) };
        let (rows, cols) = (data.dims[leg], data.dims[(leg + 1) % 3]);
        for k in 0..(if left { cols } else { rows }) {
            let at = |r| {
                let (a, b) = if left { (r, k) } else { (k, r) };
                if data.transposed {
                    b * rows + a
                } else {
                    a * cols + b
                }
            };
            if data.ring == RingKind::F2 {
                x[at(dst)] ^= x[at(src)];
            } else {
                x[at(dst)] += self.sign * if left { x[at(src)] } else { -x[at(src)] };
            }
        }
    }
}

impl Leg {
    fn transformed(&self, leg: usize, path: &[Step]) -> Result<(Vec<Form>, Vec<Form>, Vec<Form>)> {
        let (mut forms, mut basis, mut targets) =
            (self.forms.clone(), self.basis.clone(), self.targets.clone());
        for s in path {
            for x in forms.iter_mut().chain(&mut basis).chain(&mut targets) {
                s.apply(leg, self, x);
                ensure!(
                    x.iter().all(|v| v.unsigned_abs() <= 1 << 26),
                    "transvection overflow"
                );
            }
            for x in &mut forms {
                *x = canonical(*x);
            }
            // Include the intermediate unit frames, making the full original
            // circuit reachable even if the new boundary is denser.
            for &x in &self.units {
                if !forms.contains(&x) {
                    forms.push(x);
                }
            }
        }
        Ok((forms, basis, targets))
    }
}

type Pair = (usize, usize);

fn sandwich_leg(
    data: &Leg,
    leg: usize,
    path: &[Step],
    obj: Objective,
    exact: bool,
    nodes: &mut usize,
) -> Result<(Pair, Option<(String, String)>)> {
    let (forms, basis, targets) = data.transformed(leg, path)?;
    let d = Dictionary::new(forms, data.ring, 0)?;
    if data.ring == RingKind::F2 {
        return binary_cut(&d, data, leg, &basis, &targets, obj, exact, nodes);
    }
    let inputs = d.mask(&data.units);
    let required = d.mask(&targets);
    let all = (1u128 << d.forms.len()) - 1;
    let mut best = None;
    for rows in [&basis, &data.units] {
        let start = d.mask(rows);
        let mut solve = |a, t| {
            if exact {
                d.minimum(a, t, all, nodes)
            } else {
                d.shrink(a, t, all)
            }
        };
        let h = solve(start, required).context("unreachable transformed core")?;
        let c = solve(inputs, start).context("unreachable transformed basis")?;
        let cost = (h.count_ones() as usize, c.count_ones() as usize);
        if best
            .as_ref()
            .is_none_or(|&(old, _, _, _)| obj.key(cost) < obj.key(old))
        {
            best = Some((cost, rows, h, c));
        }
    }
    let (score, rows, h, c) = best.unwrap();
    if !exact {
        return Ok((score, None));
    }
    Ok((
        score,
        Some((
            d.emit(rows, &targets, h, leg == 2),
            d.emit(&data.units, rows, c, leg == 2),
        )),
    ))
}

/// Score elementary moves by closed circuits on both the transported and
/// standard bases. Keep all one-step neighbors to cover every two-step path.
/// Apply exact helper selection to the best paths before Brent verification.
pub fn run_sandwich(b: &BundleVerifyReport, out: &Path, opt: &Search) -> Result<()> {
    ensure!(
        opt.extra == 0 && opt.exact,
        "sandwich uses the transported dictionary with exact finalist scoring"
    );
    ensure!(
        b.is_cob_bundle
            && (b.d == [b.m * b.k, b.k * b.n, b.m * b.n]
                || (b.ring == RingKind::F2 && opt.objective == Objective::Total))
            && b.legs
                .iter()
                .all(|l| l.stats.shifts + l.stats.scalings == 0),
        "requires additive square bases or a binary total-cost search"
    );
    ensure!(
        opt.width > 0 && opt.depth > 0,
        "positive width and depth required"
    );
    ensure!(!out.exists(), "choose a new output directory");
    let legs = [load_leg(b, 0)?, load_leg(b, 1)?, load_leg(b, 2)?];
    let mut steps = vec![];
    for axis in 0..3 {
        for i in 0..legs[0].dims[axis] {
            for j in 0..legs[0].dims[axis] {
                if i != j {
                    steps.push(Step {
                        axis,
                        i,
                        j,
                        sign: 1,
                    });
                    if b.ring == RingKind::Q {
                        steps.push(Step {
                            axis,
                            i,
                            j,
                            sign: -1,
                        });
                    }
                }
            }
        }
    }
    let mut cache = HashMap::new();
    let mut nodes = 0;
    let mut best = opt.objective.key((b.core_ops(), b.cob_ops()));
    let mut texts = vec![];
    let mut winner = vec![];
    let mut paths = vec![vec![]];
    let mut examined = 0;
    for depth in 0..=opt.depth {
        let mut ranked = Vec::new();
        for path in paths {
            let mut score = (b.rank - b.m * b.n, 0);
            for (leg, data) in legs.iter().enumerate() {
                let local: Vec<_> = path
                    .iter()
                    .copied()
                    .filter(|s: &Step| s.acts(leg))
                    .collect();
                let cost = match cache.entry((leg, local)) {
                    std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        let cost =
                            sandwich_leg(data, leg, &e.key().1, opt.objective, false, &mut nodes)?
                                .0;
                        *e.insert(cost)
                    }
                };
                score.0 += cost.0;
                score.1 += cost.1;
            }
            ranked.push((opt.objective.key(score), path));
        }
        examined += ranked.len();
        ranked.sort_unstable();
        for (_, path) in ranked.iter().take(opt.width) {
            let mut score = (b.rank - b.m * b.n, 0);
            let mut candidate = vec![String::new(); 6];
            for (leg, data) in legs.iter().enumerate() {
                let (cost, witness) =
                    sandwich_leg(data, leg, path, opt.objective, true, &mut nodes)?;
                let (h, c) = witness.context("missing exact witness")?;
                score.0 += cost.0;
                score.1 += cost.1;
                candidate[leg] = h;
                candidate[leg + 3] = c;
            }
            if opt.objective.key(score) < best {
                best = opt.objective.key(score);
                texts = candidate;
                winner = path.clone();
            }
        }
        paths = vec![];
        if depth == opt.depth {
            break;
        }
        for (_, path) in ranked
            .into_iter()
            .take(if depth == 1 { steps.len() } else { opt.width })
        {
            for &s in &steps {
                if path.last().is_some_and(|p| {
                    p.axis == s.axis
                        && p.i == s.i
                        && p.j == s.j
                        && (b.ring == RingKind::F2 || p.sign != s.sign)
                }) {
                    continue;
                }
                let mut p = path.clone();
                p.push(s);
                paths.push(p);
            }
        }
    }
    eprintln!(
        "paths={examined} leg_scores={} subset_nodes={nodes} best={best:?} path={winner:?}",
        cache.len()
    );
    if !texts.is_empty() {
        publish(b, out, opt.objective, &texts)?;
    }
    Ok(())
}

// Slide the boundary through reversible XOR triangles before ranking a
// transvection path. Each step replaces one live input by a reachable sum.
// Dropping that input is free only if we can still close on all targets.
fn binary_cut(
    d: &Dictionary,
    data: &Leg,
    leg: usize,
    basis: &[Form],
    targets: &[Form],
    obj: Objective,
    exact: bool,
    nodes: &mut usize,
) -> Result<(Pair, Option<(String, String)>)> {
    let inputs = d.mask(&data.units);
    let required = d.mask(targets);
    let (cost, rows, mut h, mut c) =
        cut_masks(d, inputs, d.mask(basis), required, obj, exact, nodes)?;
    if !exact {
        return Ok((cost, None));
    }
    h = d.minimum(rows, required, h, nodes).context("lost core")?;
    c = d.minimum(inputs, rows, c, nodes).context("lost basis")?;
    let cost = (h.count_ones() as usize, c.count_ones() as usize);
    let frame: Vec<_> = bits(rows).map(|i| d.forms[i]).collect();
    Ok((
        cost,
        Some((
            d.emit(&frame, targets, h, leg == 2),
            d.emit(&data.units, &frame, c, leg == 2),
        )),
    ))
}

fn cut_masks(
    d: &Dictionary,
    inputs: Mask,
    basis: Mask,
    required: Mask,
    obj: Objective,
    exact: bool,
    nodes: &mut usize,
) -> Result<(Pair, Mask, Mask, Mask)> {
    let all = (1u128 << d.forms.len()) - 1;
    let mut best = None;
    for start in [inputs, basis] {
        if start.count_ones() != inputs.count_ones() {
            continue;
        }
        let solve = |a, t, nodes: &mut usize| -> Option<Mask> {
            let h = d.shrink(a, t, all)?;
            if !exact {
                return Some(h);
            }
            // Bound the extra subset search on dense imported dictionaries.
            let mut allowed = h;
            for i in bits(all & !(a | h)).take(6) {
                allowed |= 1 << i;
            }
            d.minimum(a, t, allowed, nodes)
        };
        let mut rows = start;
        let mut h = solve(rows, required, nodes).context("unreachable targets")?;
        let mut c = solve(inputs, rows, nodes).context("unreachable basis")?;
        loop {
            let cost = (h.count_ones() as usize, c.count_ones() as usize);
            if best.is_none_or(|(old, _, _, _)| obj.key(cost) < obj.key(old)) {
                best = Some((cost, rows, h, c));
            }
            let mut next = None;
            for &tri in &d.relations {
                let new = tri & !rows;
                if !new.is_power_of_two() || new & h == 0 {
                    continue;
                }
                for drop in bits(tri & rows & !required) {
                    let cand = (rows ^ (1 << drop)) | new;
                    if required & !d.close(cand, h, |_, _, _| {}) == 0 {
                        next = Some((cand, new));
                        break;
                    }
                }
                if next.is_some() {
                    break;
                }
            }
            let Some((cand, new)) = next else {
                break;
            };
            rows = cand;
            h ^= new;
            c |= new & !inputs;
        }
    }
    best.context("missing square cut")
}

/// Exchange rows in a transported binary dictionary and flatten the two
/// stages into a single XOR program for subsequent window optimization.
/// Values are expressed in the original 16-dimensional coordinates.
pub fn exchange_binary_frame(
    inputs: &[u16; 16],
    basis: &[u16; 16],
    targets: &[u16],
    signals: &[u16],
) -> Result<Vec<(usize, usize)>> {
    let mut values = signals.to_vec();
    values.extend(inputs);
    values.extend(basis);
    values.extend(targets);
    values.sort_unstable();
    values.dedup();
    ensure!(values[0] != 0, "zero signal");
    let forms = values
        .iter()
        .map(|&x| std::array::from_fn(|i| i32::from(x >> i & 1)))
        .collect();
    let d = Dictionary::new(forms, RingKind::F2, 0)?;
    let id = |x: &u16| values.binary_search(x).unwrap();
    let mask = |xs: &[u16]| xs.iter().fold(0u128, |m, x| m | (1 << id(x)));
    let u = mask(inputs);
    let t = mask(targets);
    let (_, _, h, c) = cut_masks(&d, u, mask(basis), t, Objective::Total, false, &mut 0)?;
    let allowed = d
        .shrink(u, t, h | c)
        .context("unreachable combined program")?;
    let mut wires = [0; 128];
    for (i, x) in inputs.iter().enumerate() {
        wires[id(x)] = i;
    }
    let mut gates = Vec::new();
    d.close(u, allowed, |i, j, k| {
        wires[k] = gates.len() + 16;
        gates.push((wires[i], wires[j.unwrap()]));
    });
    Ok(gates)
}
