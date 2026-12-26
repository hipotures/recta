//! Search a verified square-basis bundle by exchanging one basis row per step.
//! Usage: cargo run --release -p recta-core --example basis_exchange --
//! INPUT MxKxN q|f2 NEW_OUTPUT_DIR WIDTH DEPTH EXTRA_FORMS
//!
//! Work in the original input coordinates on L, R and P^T. A triangle
//! ±x ±y ±z = 0 lets us reconstruct any one of its forms from the other
//! two in one addition, up to sign. Count gates by closing the dictionary
//! from the proposed inputs, then deleting optional forms one at a time.
//! This gives a feasible cost up to signs. The Q pass solves
//! signs jointly after transposing P back. Only verified winners are saved.

use anyhow::{Context, Result, bail, ensure};
use recta_core::{
    algebra::{BigRat, RingKind},
    bundle::{BundleVerifyReport, parse_dims_triple, verify_bundle},
    circuit::{Circuit, LinearOp::*},
    sign_absorb_q::{SignAbsorbConfig, run_sign_absorb_q},
};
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

struct Search {
    width: usize,
    depth: usize,
    extra: usize,
}

fn exchange(b: &BundleVerifyReport, leg: usize, opt: &Search) -> Result<Option<(String, String)>> {
    let transpose = leg == 2;
    let parse = |i: usize| -> Result<Circuit> {
        let l = &b.legs[i];
        let c = Circuit::from_slp_text(&fs::read_to_string(&l.slp_path)?, l.cols, l.rows, b.ring)?;
        Ok(if transpose { c.transpose() } else { c })
    };
    let cob = parse(leg + 3)?;
    let core = parse(leg)?;
    let n = cob.n_in;
    ensure!(
        n <= 16 && cob.outputs.len() == n && b.rank >= n,
        "expected square bases of size <=16"
    );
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
    let mut witness = None;
    let mut beam = vec![initial];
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
                    let Some(h) = dict.shrink(candidate, required, core_allowed) else {
                        continue;
                    };
                    if h.count_ones() as usize > start.0 + 1 {
                        continue;
                    }
                    let Some(c) = basis_dict.shrink(inputs, candidate, cob_allowed) else {
                        continue;
                    };
                    let score = (h.count_ones() as usize, c.count_ones() as usize);
                    if score < best {
                        best = score;
                        witness = Some((candidate, h, c));
                    }
                    next.push((score, candidate));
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
        "{} bases={} projected operations {:?} -> {:?}",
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

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        args.len() == 7,
        "expected INPUT MxKxN q|f2 NEW_OUTPUT_DIR WIDTH DEPTH EXTRA_FORMS"
    );
    let dims = parse_dims_triple(&args[1])?;
    let ring = match args[2].as_str() {
        "q" => RingKind::Q,
        "f2" => RingKind::F2,
        _ => bail!("use q or f2"),
    };
    let opt = Search {
        width: args[4].parse()?,
        depth: args[5].parse()?,
        extra: args[6].parse()?,
    };
    ensure!(
        opt.width > 0 && opt.depth > 0,
        "width and depth must be positive"
    );
    let b = verify_bundle(Path::new(&args[0]), ring, Some(dims))?;
    ensure!(b.is_cob_bundle, "requires six factors");
    let out = Path::new(&args[3]);
    ensure!(!out.exists(), "choose a new output directory");
    let mut texts = b
        .legs
        .iter()
        .map(|l| fs::read_to_string(&l.slp_path))
        .collect::<std::io::Result<Vec<_>>>()?;
    for leg in 0..3 {
        if let Some((core, cob)) = exchange(&b, leg, &opt)? {
            texts[leg] = core;
            texts[leg + 3] = cob;
        }
    }

    // Only publish after exact AST and Brent checks on the final orientation.
    let tmp = out.with_extension(format!("stage-{}", std::process::id()));
    fs::create_dir(&tmp)?;
    let result = (|| -> Result<()> {
        let raw = tmp.join("raw");
        fs::create_dir(&raw)?;
        for (l, text) in b.legs.iter().zip(&texts) {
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
        if score(&after) < score(&b) {
            fs::rename(candidate, out)?;
            println!(
                "core/total {:?} -> {:?}, Brent {}/{}",
                score(&b),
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
    use recta_core::bundle::eval_slp_to_matrix;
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
