//! Compare rank-47 bundles or hexadecimal scheme files in trace coordinates.
//! Pass --hop NODE_LIMIT before the inputs to explore rank-48 neighbors.
//! Pass --pairs to report every unordered pair (first input maps to second).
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
    if args.next_if(|x| x == "--walk").is_some() {
        return walk::run(args.collect());
    }
    let group = group();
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
