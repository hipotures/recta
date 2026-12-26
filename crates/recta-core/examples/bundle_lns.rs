//! Single-worker, conflict-bounded core scans. A rational bundle is screened
//! modulo two. Any binary hit there would still require an exact signed lift.
use anyhow::{Result, ensure};
use recta_core::{
    algebra::RingKind::{F2, Q},
    bundle::{eval_slp_to_matrix, parse_dims_triple, verify_bundle},
    sat_lns::{NodusBackend, SatBackendKind, SatLnsConfig, run_sat_lns_f2_with_backend},
};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        a.len() == 6,
        "expected BUNDLE DIMS f2|q MIN_Q MAX_Q WINDOWS"
    );
    ensure!(matches!(a[2].as_str(), "q" | "f2"), "unknown field");
    let ring = if a[2] == "q" { Q } else { F2 };
    let b = verify_bundle(Path::new(&a[0]), ring, Some(parse_dims_triple(&a[1])?))?;
    for (i, l) in b.legs[..3].iter().enumerate() {
        let text = fs::read_to_string(&l.slp_path)?;
        let (mat, _) = eval_slp_to_matrix(&text, ring, Some((l.rows, l.cols)))?;
        let cfg = SatLnsConfig {
            sat_backend: SatBackendKind::Nodus,
            transpose: i == 2,
            grind: false,
            target_q: None,
            min_q_rem: a[3].parse()?,
            max_q_rem: a[4].parse()?,
            max_windows: a[5].parse()?,
            timeout_ms: 30000,
            threads: 1,
            sat_threads: 1,
            max_helpers: Some(5),
            enable_xor: false,
            solver_bin: PathBuf::new(),
            tmp_dir: std::env::temp_dir(),
            dump_cnfs: None,
            telemetry_interval_s: 60.,
        };
        let r = run_sat_lns_f2_with_backend(
            &mat,
            &text,
            &cfg,
            &AtomicBool::new(false),
            |_, _| NodusBackend::default().with_conflict_limit(100),
            |_| {},
        )?;
        println!(
            "{} {} work={}->{} windows={} fast_sat={} fast_unsat={} unknown={} {:?} h4+={:?}",
            a[0],
            l.name,
            r.initial_work_q,
            r.best_work_q,
            r.windows_done,
            r.fast_sat,
            r.fast_unsat,
            r.timeout,
            r.frontier,
            r.per_helpers.iter().find(|h| h.bucket == 4)
        );
        if r.improved {
            println!("{}", r.verified_slp);
        }
    }
    Ok(())
}
