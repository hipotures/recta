//! Rebuild the six factor matrices from the committed SLPs and verify Brent
//! over the indicated field, including the transposed output orientation.
use recta_core::algebra::RingKind::{F2, Q};
use recta_core::bundle::verify_bundle;
use std::path::Path;

#[test]
fn square_basis_witnesses() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../results");
    for (name, dims, ring, rank, core, total, shifts) in [
        ("3x3x3_23_f2_51_57", (3, 3, 3), F2, 23, 51, 57, 0),
        ("3x3x3_23_q_51_57", (3, 3, 3), Q, 23, 51, 57, 0),
        ("2x4x4_26_f2_68_91", (2, 4, 4), F2, 26, 68, 91, 0),
        ("2x4x4_26_q_72_93", (2, 4, 4), Q, 26, 72, 93, 0),
        ("3x4x4_38_f2_109_126", (3, 4, 4), F2, 38, 109, 126, 0),
        ("3x4x4_38_q_111_127", (3, 4, 4), Q, 38, 111, 127, 0),
        ("3x4x4_38_q_123_135", (3, 4, 4), Q, 38, 123, 135, 0),
        ("3x4x4_38_q_122_134", (3, 4, 4), Q, 38, 122, 134, 0),
        ("4x4x4_47_f2_153_174", (4, 4, 4), F2, 47, 153, 174, 0),
        ("4x4x4_47_f2_158_166", (4, 4, 4), F2, 47, 158, 166, 0),
        ("4x4x4_47_f2_154_174", (4, 4, 4), F2, 47, 154, 174, 0),
        ("4x4x4_47_f2_154_172", (4, 4, 4), F2, 47, 154, 172, 0),
        ("4x4x4_47_f2_154_173", (4, 4, 4), F2, 47, 154, 173, 0),
        ("4x4x4_47_f2_154_174_r4", (4, 4, 4), F2, 47, 154, 174, 0),
        ("4x4x4_47_f2_154_175", (4, 4, 4), F2, 47, 154, 175, 0),
        ("4x4x4_47_f2_157_166", (4, 4, 4), F2, 47, 157, 166, 0),
        ("4x4x4_47_f2_156_167", (4, 4, 4), F2, 47, 156, 167, 0),
        ("4x4x4_47_f2_163_168", (4, 4, 4), F2, 47, 163, 168, 0),
        ("2x4x4_26_f2_72_82", (2, 4, 4), F2, 26, 72, 82, 0),
        ("2x4x4_26_f2_68_84", (2, 4, 4), F2, 26, 68, 84, 0),
        ("3x4x4_38_f2_111_120", (3, 4, 4), F2, 38, 111, 120, 0),
        ("3x4x4_38_f2_109_122", (3, 4, 4), F2, 38, 109, 122, 0),
        ("2x4x4_26_q_72_91", (2, 4, 4), Q, 26, 72, 91, 0),
        ("2x4x4_26_q_73_90", (2, 4, 4), Q, 26, 73, 90, 0),
        ("3x4x4_38_q_111_125", (3, 4, 4), Q, 38, 111, 125, 0),
        ("3x4x4_38_q_113_124", (3, 4, 4), Q, 38, 113, 124, 0),
        ("4x4x4_48_f2_154_175", (4, 4, 4), F2, 48, 154, 175, 0),
        ("4x4x4_49_f2_132_156", (4, 4, 4), F2, 49, 132, 156, 0),
        ("4x4x4_49_q_132_156", (4, 4, 4), Q, 49, 132, 156, 0),
        ("4x4x4_48_q_169_212", (4, 4, 4), Q, 48, 169, 212, 4),
        ("3x4x4_38_q_111_151", (3, 4, 4), Q, 38, 111, 151, 0),
        ("3x4x4_38_q_124_160", (3, 4, 4), Q, 38, 124, 160, 0),
        ("3x4x4_38_q_127_150", (3, 4, 4), Q, 38, 127, 150, 0),
    ] {
        let r = verify_bundle(&root.join(name), ring, Some(dims))
            .unwrap_or_else(|e| panic!("{name}: {e:#}"));
        let (m, k, n) = dims;
        assert!(r.is_cob_bundle);
        assert_eq!(r.d, [m * k, k * n, m * n], "{name}");
        assert_eq!(
            (r.rank, r.core_ops(), r.one_shot()),
            (rank, core, total),
            "{name}"
        );
        assert_eq!(r.core_stats.add_sub, core, "{name}");
        assert_eq!(r.cob_stats.shifts, shifts, "{name}");
        assert_eq!(r.cob_stats.add_sub, total - core - shifts, "{name}");
        assert_eq!(r.core_stats.unary_neg + r.cob_stats.unary_neg, 0, "{name}");
        assert_eq!(r.brent_ok, (m * k * n).pow(2), "{name}");
    }
}

#[test]
fn h4_replaces_a_greedy_core_and_preserves_brent() {
    use recta_core::{
        bundle::eval_slp_to_matrix,
        sat_lns::{SatBackendKind, SatLnsConfig, run_sat_lns_f2},
    };
    use std::{fs, sync::atomic::AtomicBool};
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../results/3x4x4_38_f2_109_126");
    let b = verify_bundle(&root, F2, Some((3, 4, 4))).unwrap();
    let l = &b.legs[1];
    let (mat, _) = eval_slp_to_matrix(
        &fs::read_to_string(&l.slp_path).unwrap(),
        F2,
        Some((l.rows, l.cols)),
    )
    .unwrap();
    // Freeze a one-pass greedy result. Hash iteration breaks ties differently across runs.
    let greedy = include_str!("fixtures/greedy_38_alt_r.slp").to_owned();
    let cfg = SatLnsConfig {
        sat_backend: SatBackendKind::Nodus,
        transpose: false,
        grind: false,
        target_q: None,
        min_q_rem: 12,
        max_q_rem: 12,
        max_windows: 4,
        timeout_ms: 1000,
        threads: 1,
        sat_threads: 1,
        max_helpers: Some(4),
        enable_xor: false,
        solver_bin: Default::default(),
        tmp_dir: std::env::temp_dir(),
        dump_cnfs: None,
        telemetry_interval_s: 60.,
    };
    let r = run_sat_lns_f2(&mat, &greedy, &cfg, &AtomicBool::new(false), |_| {}).unwrap();
    assert_eq!((r.initial_out_q, r.best_out_q), (33, 32));
    assert_eq!(
        (r.windows_done, r.fast_unsat, r.frontier.suffix_solves),
        (2, 1, 3)
    );
    assert_eq!((r.frontier.h4_sat, r.frontier.backend_windows), (1, 0));
    eprintln!("windows={} {:?}", r.windows_done, r.frontier);
    let dir = std::env::temp_dir().join(format!("recta-greedy-check-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    for leg in &b.legs {
        fs::copy(&leg.slp_path, dir.join(format!("{}.slp", leg.name))).unwrap();
    }
    for (text, core) in [(greedy, 112), (r.verified_slp, 111)] {
        fs::write(dir.join("ALT_R.slp"), text).unwrap();
        let checked = verify_bundle(&dir, F2, Some((3, 4, 4))).unwrap();
        assert_eq!((checked.brent_ok, checked.core_ops()), (2304, core));
    }
    fs::remove_dir_all(&dir).unwrap();
}
