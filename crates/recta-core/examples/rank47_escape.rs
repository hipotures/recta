//! Compare rank-47 bundles or hexadecimal scheme files in trace coordinates.
//! Pass --hop NODE_LIMIT before the inputs to explore rank-48 neighbors.
use std::path::Path;
#[path = "support/escape.rs"]
mod escape;
#[path = "support/gl.rs"]
mod gl;
use escape::*;
fn main() {
    let group = group();
    let mut reps: Vec<(String, Scheme)> = vec![];
    let mut args = std::env::args().skip(1).peekable();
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
