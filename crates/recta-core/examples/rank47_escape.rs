//! Compare rank-47 bundles or hexadecimal scheme files in trace coordinates.
//! Pass --hop NODE_LIMIT before the inputs to explore rank-48 neighbors.
//! Pass --pairs to report every unordered pair (first input maps to second).
//! Use --mirror INPUT OUTPUT to transport the left core to the right by a stabilizer.
//! Use --mix path DIR SEED FIRST TRIALS STEPS PATIENCE with two public JSON paths.
//! Use --mix trace DIR SEED FIRST 1 STEPS PATIENCE for reproducible checkpoints.
//! Use --mix branch|novel|rewire TRACE SEED FIRST TRIALS STEPS PATIENCE to branch from them.
//! Use --planes SEED COUNT RANK INPUT... for RANK 50 or 52 checkpoints per rank-47 source.
//! Use --tangent SEED TRIES INPUT... to audit Brent kernels and generate --mix starts.
//! Use --quadratic SEED TRIES INPUT.jsonl for exact two-factor replacements.
//! Use --mix plain|guided|twist|partial|elite|hybrid SEED FIRST TRIALS STEPS PATIENCE.
//! Use --descend START SEED FIRST TRIALS STEPS PATIENCE for high-rank starts.
//! Set RECTA_THREADS=6 for six independent workers in --descend or --mix.
//! The default is one. Trial order, class IDs and JSON output are preserved.
//! Use --walk INPUT SEED FIRST TRIALS STEPS PLUS for JSON Lines trials.
//! INPUT is strassen, a bundle or a scheme. PLUS is 0, 1 or 2. Resume
//! with FIRST equal to the previous summary’s next field.
use std::path::Path;
#[path = "support/escape.rs"]
mod escape;
#[path = "support/gl.rs"]
mod gl;
use escape::*;
#[path = "support/walk.rs"]
mod walk;
fn main() {
    let mut reps: Vec<(String, Scheme)> = vec![];
    let mut args = std::env::args().skip(1).peekable();
    if args.next_if(|x| x == "--quadratic").is_some() {
        return walk::descent::tangent::quadratic::run(args.collect());
    }
    if args.next_if(|x| x == "--tangent").is_some() {
        return walk::descent::tangent::run(args.collect());
    }
    if args.next_if(|x| x == "--planes").is_some() {
        return walk::descent::planes(args.collect());
    }
    if args.next_if(|x| x == "--mix").is_some() {
        return walk::descent::mix(args.collect());
    }
    if args.next_if(|x| x == "--descend").is_some() {
        return walk::descent::run(args.collect());
    }
    if args.next_if(|x| x == "--walk").is_some() {
        return walk::run(args.collect());
    }
    let group = group();
    if args.next_if(|x| x == "--mirror").is_some() {
        let [src, dst]: [String; 2] = args.collect::<Vec<_>>().try_into().unwrap();
        return mirror(Path::new(&src), Path::new(&dst), &group);
    }
    if args.next_if(|x| x == "--pairs").is_some() {
        let mut classes = 0;
        for arg in args {
            let s = read(Path::new(&arg));
            assert_eq!(s.len(), 47);
            verify(&s);
            let i = reps.len();
            println!("{i} {arg} Brent=4096 triangles={:?}", triangles(&s));
            let mut fresh = true;
            for (j, (_, t)) in reps.iter().enumerate() {
                if let Some((r, c, g)) = equivalent(t, &s, &group) {
                    println!("{j}->{i} reverse={r} cycle={c} matrices={g:04x?}");
                    fresh = false;
                } else {
                    println!("{j}->{i} distinct");
                }
            }
            classes += usize::from(fresh);
            reps.push((arg, s));
        }
        println!("classes={classes}");
        return;
    }
    let limit = if args.next_if(|x| x == "--hop").is_some() {
        args.next().unwrap().parse().unwrap()
    } else {
        0
    };
    for arg in args {
        let s = read(Path::new(&arg));
        assert_eq!(s.len(), 47);
        verify(&s);
        print!("{arg} Brent=4096 triangles={:?}", triangles(&s));
        if let Some((name, (r, c, g))) = reps
            .iter()
            .find_map(|(name, t)| equivalent(&s, t, &group).map(|hit| (name, hit)))
        {
            println!(" matches={name} reverse={r} cycle={c} matrices={g:04x?}");
        } else {
            println!(" representative");
            reps.push((arg, s.clone()));
        }
        if limit > 0 {
            hop(&s, &group, limit);
        }
    }
}

// A reflection followed by one left rotation sends L to R. Transport
// only its 16 basis rows. The permutation of products supplies all 47
// outputs of the new core without any further gates.
fn mirror(src: &Path, dst: &Path, group: &[(u16, u16)]) {
    use recta_core::{
        algebra::RingKind::F2, bundle::verify_bundle, circuit::Circuit, synth_f2::greedy_xor_f2,
    };
    use std::fs;
    let s = read(src);
    let b = verify_bundle(src, F2, Some((4, 4, 4))).unwrap();
    assert_eq!((b.rank, b.d), (47, [16; 3]));
    let basis = gl::leg(&b, 0).1;
    let left = Circuit::from_slp_text(
        &fs::read_to_string(&b.legs[0].slp_path).unwrap(),
        16,
        47,
        F2,
    )
    .unwrap();
    let mut best = None;
    transforms(&s, &s, group, |r, c, g, moved| {
        if r && c == 1 {
            let inv = group.iter().find(|x| x.0 == g[2]).unwrap().1;
            let targets: Vec<_> = basis[..16]
                .iter()
                .map(|&x| u64::from(mul(mul(g[1], transpose(x)), inv)))
                .collect();
            let boundary = greedy_xor_f2(16, &targets, 128, 606);
            let mut right = left.clone();
            for (i, t) in moved.iter().enumerate() {
                right.outputs[s.iter().position(|u| u == t).unwrap()] = left.outputs[i].clone();
            }
            let candidate = (
                boundary.gate_count(),
                g,
                boundary.to_slp_string(),
                right.to_slp_string(false),
            );
            if best.as_ref().is_none_or(|old| &candidate < old) {
                best = Some(candidate);
            }
        }
        false
    });
    let (_, g, c, h) = best.expect("no L/R reflection");
    fs::create_dir(dst).unwrap();
    for (i, l) in b.legs.iter().enumerate() {
        let path = dst.join(format!("{}.slp", l.name));
        match i {
            1 => fs::write(path, &h).unwrap(),
            4 => fs::write(path, &c).unwrap(),
            _ => {
                fs::copy(&l.slp_path, path).unwrap();
            }
        }
    }
    let out = verify_bundle(dst, F2, Some((4, 4, 4))).unwrap();
    assert_eq!(
        (
            out.rank,
            out.brent_ok,
            out.core_stats.unary_neg + out.cob_stats.unary_neg
        ),
        (47, 4096, 0)
    );
    println!(
        "reverse=true cycle=1 matrices={g:04x?} core={:?} basis={:?} total={} Brent=4096/4096 negations=0",
        out.core_split,
        out.cob_split,
        out.one_shot()
    );
}
