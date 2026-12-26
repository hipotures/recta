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
