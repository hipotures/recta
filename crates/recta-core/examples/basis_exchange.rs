//! Run a verified exchange on a square-basis bundle.
use anyhow::{Result, bail, ensure};
use recta_core::{
    algebra::RingKind,
    basis_exchange::{Objective, Search, run_exchange, run_sandwich},
    bundle::{parse_dims_triple, verify_bundle},
};
use std::path::Path;
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        (7..=9).contains(&args.len()),
        "expected INPUT MxKxN q|f2 NEW_OUTPUT_DIR WIDTH DEPTH EXTRA_FORMS [core|total] [sandwich]"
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
        objective: match args.get(7).map(String::as_str) {
            None | Some("core") => Objective::Core,
            Some("total") => Objective::Total,
            _ => bail!("expected core or total"),
        },
        exact: args.len() >= 8,
    };
    let b = verify_bundle(Path::new(&args[0]), ring, Some(dims))?;
    if args.len() == 9 {
        ensure!(
            args[8] == "sandwich" && opt.extra == 0,
            "sandwich requires EXTRA_FORMS=0"
        );
        return run_sandwich(&b, Path::new(&args[3]), &opt);
    }
    run_exchange(&b, Path::new(&args[3]), &opt)
}
