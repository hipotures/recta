//! Single-binary CLI frontend for `recta`.

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use recta_core::algebra::{RingKind, exact_leading_constant};
use recta_core::backend::{BackendKind, CpuBackend, KernelBounds, SearchBackend};
use recta_core::bundle::{parse_dims_triple, verify_bundle};
use recta_core::catalog_f2::{CatalogScanConfig, scan_catalog_files};
use recta_core::export_npy::{extract_raw_triples_from_npy, orient_and_verify_triple, write_verified_export};
use recta_core::sign_absorb_q::{SignAbsorbConfig, run_sign_absorb_q};
use recta_core::circuit::Circuit;
use recta_core::flip_f2::{F2Scheme4x4, FlipHuntConfig, run_flip_hunt_with_progress};
use recta_core::rank_lns_f2::{
    PinLeg, RankLnsConfig, mine_kruskal_subsets, mine_pinned_subsets, pinned_subset_spectrum,
    run_rank_lns_f2, subset_spectrum,
};
use recta_core::cob_f2::{
    CobF2Config, CobF2Leg, dims_from_cols, load_triple, run_cob_exact_f2, run_cob_f2,
    run_cob_iso_f2, verify_cob_factorization_f2,
};
use recta_core::cob_q::{CobQConfig, run_cob_exact_zt, run_cob_q};
use recta_core::import_json::{import_json_path, scan_f2_scheme_txt_dirs_opts};
use recta_core::format::{
    SmsMatrix, verify_brent_f2, verify_brent_fp, verify_brent_q, verify_slp_text,
    verify_slp_text_opts, write_atomic_text,
};
use recta_core::sat_lns::{
    HelperBucketStat, QRemBucketStat, SatBackendKind, SatLnsConfig, resolve_solver_bin, run_sat_lns_f2,
};
use recta_core::synth_f2::{BpConfig, synthesize_f2_matrix, synthesize_f2_matrix_with_progress};
use recta_core::synth_q::{OptQConfig, synthesize_matrix, synthesize_matrix_with_progress};
use recta_core::topology::{CpuTopology, PinMode};
use recta_telemetry::{
    CobF2Sample, CobQSample, FlipHuntRow, FlipHuntSample, NoopSink, OptSample, RankLnsRow,
    RankLnsSample, SatLnsQRemBucket, SatLnsSample, SubcommandSample, TelemetrySink, VisualisSink,
    a2_stop_requested, apply_session, cob_f2_definition, cob_q_definition, configured_spool,
    flip_hunt_definition, fresh_uuid_hex, opt_definition, rank_lns_definition,
    register_a2_experiment, sat_lns_definition, subcommand_definition,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "recta",
    version,
    about = "Pure-Rust linear straight-line program (SLP) synthesis, alternative-basis (CoB) optimization, Tellegen transposition, and exact verification"
)]
struct Cli {
    /// Compute backend: auto, avx512, or portable (also accepts nodus or kissat for `sat-lns`).
    #[arg(long, global = true, default_value = "auto")]
    backend: String,

    /// Thread affinity pinning: physical, ccd0, ccd1, or off.
    #[arg(long, global = true, default_value = "off")]
    pin: String,

    /// Number of worker threads.
    #[arg(long, global = true, default_value_t = 1)]
    threads: usize,

    /// Disable Visualis telemetry emission.
    #[arg(long, global = true)]
    no_telemetry: bool,

    /// Override Visualis spool directory (defaults to VISUALIS_SPOOL env var).
    #[arg(long, global = true)]
    visualis_spool: Option<PathBuf>,

    /// Explicit Visualis experiment ID.
    #[arg(long, global = true)]
    experiment_id: Option<String>,

    /// Explicit Visualis session ID (env fallback: RECTA_VISUALIS_SESSION, VISUALIS_SESSION, A2_SESSION).
    #[arg(long, global = true)]
    visualis_session: Option<String>,

    /// Optional Visualis session title (env fallback: VISUALIS_SESSION_TITLE).
    #[arg(long, global = true)]
    visualis_session_title: Option<String>,

    /// Telemetry emission cadence in seconds.
    #[arg(long, global = true, default_value_t = 30.0)]
    telemetry_interval_s: f64,

    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Show CPU features, L3 cache topology, resolved backend, and fast-path bounds.
    Info,

    /// Optimize a single `.sms` matrix (or triple with `--triple`) into a verified `.slp`.
    Opt {
        /// Input `.sms` matrix path (or scheme prefix when `--triple` is set).
        input: PathBuf,

        /// Algebraic domain: f2, f<p>, z, z[1/2], or q.
        #[arg(long, default_value = "q")]
        ring: String,

        /// Optimize M^T and emit transposed SLP (or treat input as triple prefix).
        #[arg(long)]
        transpose: bool,

        /// Treat `input` as `<prefix>` for `<prefix>_{L,R,P}.sms`.
        #[arg(long)]
        triple: bool,

        /// Randomized trials / BP runs.
        #[arg(long, default_value_t = 128)]
        trials: usize,

        /// Rotate synthesis phases after N trials (0 runs each phase to completion).
        #[arg(long, default_value_t = 0)]
        phase_rotate: usize,

        /// Deterministic PRNG seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,

        /// Allow per-row sign flips (`o_r = +/- M[r]`).
        #[arg(long)]
        allow_row_sign: bool,

        /// Disable internal DAG shift/scalar hoisting.
        #[arg(long)]
        no_hoist: bool,

        /// Disable live-variable temporary compaction.
        #[arg(long)]
        no_compact: bool,

        /// Optional output `.slp` file path (or prefix when `--triple` is set).
        #[arg(short, long)]
        out: Option<PathBuf>,
    },

    /// Alternative-basis (CoB) search over `F_2` (`--prefix`) or `Z`/`Z[1/2]` (`--matrix`).
    Cob {
        /// Scheme prefix `<prefix>_{L,R,P}.sms` for `F_2` CoB search.
        #[arg(long)]
        prefix: Option<PathBuf>,

        /// Matrix `.sms` path for `Z`/`Z[1/2]` CoB search.
        #[arg(long)]
        matrix: Option<PathBuf>,

        /// Algebraic domain: f2, z, z[1/2], or q.
        #[arg(long, default_value = "f2")]
        ring: String,

        /// Alternative-basis dimension `d`.
        #[arg(long)]
        d: usize,

        /// Optional tensor dimensions `MxKxN` (required for rectangular `F_2` single-leg CoB).
        #[arg(long)]
        dims: Option<String>,

        /// Restrict `F_2` CoB search to a single leg (`all`, `l`, `r`, or `p`).
        #[arg(long, default_value = "all")]
        leg: String,

        /// Keep the N best distinct `(ALT, CoB)` factorizations (single-leg `--out-prefix`).
        #[arg(long, default_value_t = 1)]
        top_k: usize,

        /// Transpose input matrix before `Z`/`Z[1/2]` CoB search.
        #[arg(long)]
        transpose: bool,

        /// Initial CoB matrix `.sms` path (`Z`/`Z[1/2]`).
        #[arg(long)]
        cob_init: Option<PathBuf>,

        /// Keep `--cob-init` fixed and only optimize ALT circuit.
        #[arg(long)]
        fixed_cob: bool,

        /// Evaluate `--cob-init` once with Ambient BP and exit.
        #[arg(long)]
        eval_only: bool,

        /// Use Ambient BP (never freezes `ker(CoB^T)`) for `Z`/`Z[1/2]`.
        #[arg(long)]
        ambient: bool,

        /// Enable signed BP inside `cob-q`.
        #[arg(long)]
        bp_mode: bool,

        /// Restarts (when time budget is 0).
        #[arg(long, default_value_t = 64)]
        restarts: usize,

        /// Basis swaps per restart (`F_2`).
        #[arg(long, default_value_t = 200)]
        swaps: usize,

        /// BP polish runs (`F_2`) or ambient trials (`--eval-only`).
        #[arg(long, default_value_t = 64)]
        bp_runs: usize,

        /// Time budget in seconds (0 = single batch of `--restarts`).
        #[arg(long, default_value_t = 0.0)]
        time_budget_s: f64,

        /// Deterministic PRNG seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,

        /// Output prefix for verified `.sms`/`.slp` checkpoints.
        #[arg(long)]
        out_prefix: Option<PathBuf>,
    },

    /// Exact reverse-peeling triangle-DAG alternative-basis builder (`F_2` or `Z`).
    CobExact {
        /// Scheme prefix (`F_2`) or `.scheme.txt` file (`Z`).
        input: PathBuf,

        /// Algebraic domain: f2 or z.
        #[arg(long, default_value = "f2")]
        ring: String,

        /// Peeling trials.
        #[arg(long, default_value_t = 2000)]
        trials: usize,

        /// CoB SLP optimization runs.
        #[arg(long, default_value_t = 128)]
        bp_runs: usize,

        /// Leg index for P in `Z` mode: auto, 0, 1, or 2.
        #[arg(long, default_value = "auto")]
        p_mode: String,

        /// Peel the output leg P in `Z` mode.
        #[arg(long)]
        peel_p: bool,

        /// Deterministic PRNG seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,

        /// Output prefix for verified `.sms`/`.slp` witnesses.
        #[arg(long)]
        out_prefix: Option<PathBuf>,
    },

    /// Sweep `GL_4(F_2)^3` isotropies on an exact `F_2` triangle-DAG factorization.
    CobIso {
        /// Scheme prefix `<prefix>_{L,R,P}.sms`.
        prefix: PathBuf,

        /// Time budget in seconds.
        #[arg(long, default_value_t = 30)]
        time_budget_s: u64,

        /// BP polish runs.
        #[arg(long, default_value_t = 64)]
        bp_runs: usize,

        /// Top-k candidates per coordinate-descent axis sweep.
        #[arg(long, default_value_t = 64)]
        top_k: usize,

        /// Deterministic PRNG seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,

        /// Output prefix for verified `.sms`/`.slp` witnesses.
        #[arg(long)]
        out_prefix: Option<PathBuf>,
    },

    /// Exact Tellegen transposition of a linear `.slp` across any supported ring.
    Transpose {
        /// Input `.slp` file.
        slp: PathBuf,

        /// Optional reference `.sms` matrix to verify `M^T` after transposition.
        #[arg(long)]
        matrix: Option<PathBuf>,

        /// Number of inputs (required if `--matrix` is omitted).
        #[arg(long)]
        n_in: Option<usize>,

        /// Number of outputs (required if `--matrix` is omitted).
        #[arg(long)]
        n_out: Option<usize>,

        /// Algebraic domain: f2, f<p>, z, z[1/2], or q.
        #[arg(long, default_value = "q")]
        ring: String,

        /// Output `.slp` file (prints to stdout if omitted).
        #[arg(short, long)]
        out: Option<PathBuf>,
    },

    /// Run peephole/CSE/cancellation optimization, optional sign elimination, and register compaction on an `.slp`.
    Compact {
        /// Input `.slp` file.
        slp: PathBuf,

        /// Reference `.sms` matrix for exact verification.
        #[arg(long)]
        matrix: PathBuf,

        /// Algebraic domain: f2, f<p>, z, z[1/2], or q.
        #[arg(long, default_value = "q")]
        ring: String,

        /// Allow per-row sign flips during unary negation elimination.
        #[arg(long)]
        allow_row_sign: bool,

        /// Number of primal/Tellegen-dual Ping-Pong LNS iterations (0 disables LNS).
        #[arg(long, default_value_t = 0)]
        lns: usize,

        /// Worker threads for Ping-Pong LNS.
        #[arg(long, default_value_t = 1)]
        threads: usize,

        /// Deterministic PRNG seed for Ping-Pong LNS.
        #[arg(long, default_value_t = 42)]
        seed: u64,

        /// Output `.slp` file (prints to stdout if omitted).
        #[arg(short, long)]
        out: Option<PathBuf>,
    },

    /// Exactly verify an `.slp` against an `.sms` matrix or audit a `<prefix>_{L,R,P}` triple.
    Verify {
        /// `.sms` matrix path (or `<prefix>` when `--triple` is set).
        target: PathBuf,

        /// `.slp` file path (omit when `--triple` is set).
        slp: Option<PathBuf>,

        /// Treat `target` as `<prefix>` for `<prefix>_{L,R,P}.sms` (+ optional `.slp`).
        #[arg(long)]
        triple: bool,

        /// Algebraic domain: f2, f<p>, z, z[1/2], or q.
        #[arg(long, default_value = "q")]
        ring: String,

        /// Allow per-row sign flips (`o_r = +/- M[r]`).
        #[arg(long)]
        allow_row_sign: bool,
    },

    /// Run built-in deterministic micro/macro benchmarks on an input directory of PLinOpt `.sms` matrices.
    Bench {
        /// Directory containing standard `.sms` benchmark matrices.
        data_dir: PathBuf,

        /// Number of repeats per benchmark (median reported).
        #[arg(long, default_value_t = 3)]
        repeats: usize,

        /// Trials per synthesis run.
        #[arg(long, default_value_t = 100)]
        trials: usize,

        /// Emit JSON summary to stdout.
        #[arg(long)]
        json: bool,
    },

    /// Exact SAT-based Large Neighborhood Search (SAT-LNS) for linear XOR SLPs over `F_2`.
    SatLns {
        /// Input `.sms` matrix path (single-matrix mode).
        #[arg(long)]
        sms: Option<PathBuf>,

        /// Input `.slp` file path (single-matrix mode).
        #[arg(long)]
        slp: Option<PathBuf>,

        /// Bundle directory containing all 6 factors (`ALT_{L,R,P}`, `CoB_{L,R,P}`).
        #[arg(long)]
        bundle_dir: Option<PathBuf>,

        /// Algebraic domain (currently `f2`).
        #[arg(long, default_value = "f2")]
        ring: String,

        /// Output `.slp` file (single-matrix mode) or output directory (bundle mode).
        #[arg(short, long)]
        out: Option<PathBuf>,

        /// Candidate prefix from `recta cob --leg <l|r|p> --top-k K` (`<prefix>_top{i}_{ALT,CoB}_{L|R|P}.{sms,slp}`).
        #[arg(long)]
        candidates_prefix: Option<PathBuf>,

        /// Leg selector (`l`, `r`, or `p`) used with `--candidates-prefix`.
        #[arg(long)]
        leg: Option<String>,

        /// Output prefix for the winning verified `(ALT, CoB)` pair in `--candidates-prefix` mode.
        #[arg(long)]
        out_prefix: Option<PathBuf>,

        /// Transpose `M -> M^T`, grind on `M^T`, transpose back to `M`, and verify.
        #[arg(long)]
        transpose: bool,

        /// Repeatedly cut `q0 -> q0-1 -> ...` until a pass finds no improvement.
        #[arg(long)]
        grind: bool,

        /// Optional explicit target gate count for the first pass.
        #[arg(long)]
        target_q: Option<usize>,

        /// Minimum `q_rem` window size.
        #[arg(long, default_value_t = 2)]
        min_q_rem: usize,

        /// Maximum `q_rem` window size.
        #[arg(long, default_value_t = 15)]
        max_q_rem: usize,

        /// Maximum unique windows to solve (deterministic stratified sampling across `q_rem`).
        #[arg(long, default_value_t = 500)]
        max_windows: usize,

        /// Per-window SAT solver timeout in seconds.
        #[arg(long, default_value_t = 2)]
        timeout_s: u64,

        /// Threads per `nodus` portfolio on hard `NeedSat` (`k >= T + 3`) windows (runs `threads / sat_threads` concurrent windows).
        #[arg(long, default_value_t = 1)]
        sat_threads: usize,

        /// Skip calling the SAT solver on `NeedSat` windows with more than N helpers (`rem_k - |T| > N`).
        #[arg(long)]
        max_helpers: Option<usize>,

        /// Enable `nodus` native Gauss-Jordan XOR engine (`enable_xor: true`) for in-process solving.
        #[arg(long, default_value_t = false)]
        enable_xor: bool,

        /// Path to external DIMACS solver binary (defaults to `kissat` in `PATH`).
        #[arg(long)]
        solver: Option<PathBuf>,

        /// Export generated window CNFs to `<dir>` without solving.
        #[arg(long)]
        dump_cnfs: Option<PathBuf>,

        /// Temporary directory for ephemeral solver CNF files.
        #[arg(long)]
        tmp_dir: Option<PathBuf>,
    },

    /// Exact Brent tensor verification for 3-file (`{L,R,P}`) or 6-file CoB bundles over `F_2` or `Q`/`Z`.
    VerifyBundle {
        /// Directory containing the bundle files.
        #[arg(long)]
        dir: PathBuf,

        /// Algebraic domain: f2, z, z[1/2], or q.
        #[arg(long, default_value = "f2")]
        ring: String,

        /// Optional explicit matrix multiplication dimensions `MxKxN` (e.g. `4x4x4`).
        #[arg(long)]
        dims: Option<String>,

        /// Emit a JSON entry matching `additive-catalog.json` schema.
        #[arg(long)]
        emit_catalog_json: bool,
    },

    /// Explore the `F_2` flip graph on `4x4x4` rank-47 schemes with plus-transitions and BP scoring.
    FlipHunt {
        /// Comma-separated seed paths (`.scheme.txt` files or `<prefix>` for `<prefix>_{L,R,P}.sms`).
        #[arg(long)]
        seeds: String,

        /// Wall-clock search budget in seconds (0 = verify & export seeds only).
        #[arg(long, default_value_t = 60.0)]
        time_budget_s: f64,

        /// Number of structurally diverse top-K schemes to retain and export.
        #[arg(long, default_value_t = 24)]
        top_k: usize,

        /// Fast BP runs per leg for candidate scoring.
        #[arg(long, default_value_t = 4)]
        bp_runs: usize,

        /// Deterministic PRNG seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,

        /// Optional output directory (`cand{00..K-1}_{L,R,P}.sms`, `.scheme.txt`, `manifest.txt`).
        #[arg(long)]
        out_dir: Option<PathBuf>,

        /// Apply K consecutive `plus` moves (`47 -> 47+K`) when restarting from rigid `r47` seeds (0 = naive 64 descent).
        #[arg(long, default_value_t = 0)]
        kick_plus: usize,

        /// Mixing flips applied after `--kick-plus`.
        #[arg(long, default_value_t = 16)]
        kick_flips: usize,

        /// Emit N Brent-verified kicked `.scheme.txt`/`.sms` starts to `--out-dir` and exit.
        #[arg(long, default_value_t = 0)]
        emit_kicked: usize,
    },

    /// Exact subspace-compressed `F_2` Subset-SAT (`Rank-LNS`) over Kruskal-violation subsets.
    RankLns {
        /// Seed scheme path (`.scheme.txt` or `<prefix>` for `<prefix>_{L,R,P}.sms`). Repeatable.
        #[arg(long = "input", required = true)]
        inputs: Vec<String>,

        /// Minimum subset size `m`.
        #[arg(long, default_value_t = 4)]
        min_m: usize,

        /// Maximum subset size `m`.
        #[arg(long, default_value_t = 7)]
        max_m: usize,

        /// Maximum mined subsets to solve (sorted by tightest Kruskal slack, then volume).
        #[arg(long, default_value_t = 200)]
        max_subsets: usize,

        /// Pin a leg with basis-aligned quadratic encoding (`none`, `u`, `v`, `w`, `all`).
        #[arg(long, default_value = "none")]
        pin_leg: String,

        /// Force `a[0] == a[1]` in unconstrained (`--pin-leg none`) mode to collide two U vectors.
        #[arg(long)]
        force_pair: bool,

        /// Number of portfolio SAT threads per subset (`nodus::PortfolioSolver` when > 1).
        #[arg(long, default_value_t = 1)]
        sat_threads: usize,

        /// Maximum unpinned factor dimension product `d_1 * d_2` for `--pin-leg` mode.
        #[arg(long, default_value_t = 128)]
        max_unpinned_prod: usize,

        /// Maximum projected tensor volume `d_U * d_V * d_W`.
        #[arg(long, default_value_t = 256)]
        max_vol: usize,

        /// Augment smallest-dim leg with external vectors (`0` or `1`).
        #[arg(long, default_value_t = 0)]
        augment_ext: usize,

        /// Maximum distinct alternative decompositions to harvest per subset.
        #[arg(long, default_value_t = 4)]
        max_alts_per_subset: usize,

        /// Per-subset SAT timeout in seconds.
        #[arg(long, default_value_t = 2)]
        timeout_s: u64,

        /// Enable `nodus` native XOR engine (`enable_xor: true`).
        #[arg(long)]
        enable_xor: bool,

        /// Fast BP evaluation runs per leg on each new unique `r47` scheme.
        #[arg(long, default_value_t = 4)]
        bp_runs: usize,

        /// Deterministic PRNG seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,

        /// Print the `(m, d_U, d_V, d_W)` Kruskal-violation spectrum and exit without solving.
        #[arg(long)]
        spectrum_only: bool,

        /// Optional output directory for unique new `.scheme.txt` and `.sms` triples.
        #[arg(long)]
        out_dir: Option<PathBuf>,
    },

    /// Scan NumPy `.npy` or JSON bitmask catalogs of `4x4x4` `F_2` factorizations by `GL(16, F_2)` invariants.
    CatalogScan {
        /// Path(s) to `.npy` or `.json` catalog files. Repeatable.
        #[arg(long = "input", required = true)]
        inputs: Vec<PathBuf>,

        /// Optional exact-rank filter (e.g. `--only-rank 47`).
        #[arg(long)]
        only_rank: Option<usize>,

        /// Optional `.scheme.txt` or `.sms` prefix to exclude from selected output. Repeatable.
        #[arg(long = "exclude")]
        excludes: Vec<String>,

        /// Total number of diverse top-K schemes to export.
        #[arg(long, default_value_t = 60)]
        top_k: usize,

        /// Bucket cap: highest `sum(deps3)`.
        #[arg(long, default_value_t = 25)]
        bucket_deps3: usize,

        /// Bucket cap: highest `min(deps3)`, then `sum(deps3)`.
        #[arg(long, default_value_t = 15)]
        bucket_balanced: usize,

        /// Bucket cap: lowest `sum(unique_rows)` (highest duplicate pairs).
        #[arg(long, default_value_t = 10)]
        bucket_low_uniq: usize,

        /// Bucket cap: lowest quick RREF-normalized BP gate sum.
        #[arg(long, default_value_t = 10)]
        bucket_rref_bp: usize,

        /// Compute quick RREF-normalized BP across the entire catalog (not just selected).
        #[arg(long)]
        rref_bp_all: bool,

        /// Export `.scheme.txt` with `w` transposed (`ColMajor` convention for `rad`/`fmm gpu`).
        #[arg(long)]
        export_colmajor_txt: bool,

        /// Optional output directory for exported `.sms` triples, `.scheme.txt`, and `manifest.txt`.
        #[arg(long)]
        out_dir: Option<PathBuf>,
    },

    /// Export exact signed-integer (`Q`) or `F_2` `.sms` triples from NumPy `.npy` (including pickled `|O` 3-arrays).
    ExportNpy {
        /// Path to the `.npy` file.
        #[arg(long)]
        input: PathBuf,

        /// Tensor dimensions `MxKxN` (e.g. `4x4x4`, `3x3x3`, `3x4x4`, `2x4x4`).
        #[arg(long)]
        dims: String,

        /// Algebraic domain to verify and export: `q` (exact signed integers) or `f2`.
        #[arg(long, default_value = "q")]
        ring: String,

        /// Comma-separated factorization indices for `(N, R, 3, D)` catalogs (empty = all).
        #[arg(long)]
        indices: Option<String>,

        /// Stem prefix for written `<out_dir>/<stem>[_<idx>]_{L,R,P}.sms` files.
        #[arg(long, default_value = "scheme")]
        name: String,

        /// Output directory for verified `.sms` triples.
        #[arg(long)]
        out_dir: PathBuf,
    },

    /// Import `dronperminov` dense or sparse `_reduced.json` scheme(s) into verified `.sms` triples.
    ImportJson {
        /// Path to a `.json` file or directory of `.json` files.
        #[arg(long)]
        input: PathBuf,

        /// Algebraic domain to verify and export: `q` or `f2`.
        #[arg(long, default_value = "q")]
        ring: String,

        /// Output directory for verified `<stem>_{L,R,P}.sms` triples.
        #[arg(long)]
        out_dir: PathBuf,

        /// Also emit `fmm`-compatible `<stem>.scheme.txt` (`F2` only).
        #[arg(long)]
        emit_scheme_txt: bool,
    },

    /// Scan `.scheme.txt` directories for any `<m>x<k>x<n>` `F_2` shape, dedup by `GL(d, F_2)` orbits, and export top-K `.sms` triples.
    ScanF2Dir {
        /// One or more input directories/files containing `.scheme.txt` schemes.
        #[arg(long, required = true)]
        dir: Vec<PathBuf>,

        /// Tensor dimensions `MxKxN` (e.g. `3x3x3`, `3x4x4`, `2x4x4`, `4x4x4`).
        #[arg(long)]
        dims: String,

        /// Optional maximum rank filter.
        #[arg(long)]
        max_rank: Option<usize>,

        /// Maximum number of top distinct orbits to export.
        #[arg(long, default_value_t = 12)]
        top_k: usize,

        /// Optional output directory for exported `orbXXX_{L,R,P}.sms` triples.
        #[arg(long)]
        out_dir: Option<PathBuf>,

        /// When `k == n`, swap `L <-> P^T` so the leg with more duplicate rows sits on `P` (minimizes `floor_core`).
        #[arg(long)]
        orient_max_p: bool,
    },

    /// Exact SSA sign-transfer / unary-negation absorption pass on a 6-file `Q`/`Z` CoB bundle.
    SignAbsorb {
        /// Input 6-file CoB bundle directory.
        #[arg(long)]
        bundle_dir: PathBuf,

        /// Output directory for the verified rewritten bundle.
        #[arg(long)]
        out_dir: PathBuf,

        /// Tensor dimensions `MxKxN` (e.g. `4x4x4`, `3x4x4`, `2x4x4`, `3x3x3`).
        #[arg(long)]
        dims: String,

        /// Allow optional strict-sign `recta opt` re-synthesis fallback for stubborn `ALT` negations.
        #[arg(long)]
        opt_fallback: bool,

        /// Trials per matrix when `--opt-fallback` is set.
        #[arg(long, default_value_t = 256)]
        opt_trials: usize,

        /// Deterministic PRNG seed for `--opt-fallback`.
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
}

static CLI_SESSION_OPTS: OnceLock<(Option<String>, Option<String>)> = OnceLock::new();

fn open_sink(
    no_telemetry: bool,
    explicit_spool: Option<&Path>,
    exp_id: Option<&str>,
    def_fn: impl FnOnce(&str) -> serde_json::Value,
) -> Result<Box<dyn TelemetrySink>> {
    if no_telemetry {
        return Ok(Box::new(NoopSink));
    }
    let spool = explicit_spool.map(PathBuf::from).or_else(configured_spool);
    let Some(spool) = spool else {
        return Ok(Box::new(NoopSink));
    };
    let eid = exp_id
        .map(str::to_string)
        .unwrap_or_else(|| format!("recta-{}", &fresh_uuid_hex()[..12]));
    let mut def = def_fn(&eid);
    let (sess_id, sess_title) = CLI_SESSION_OPTS
        .get()
        .map(|(id, title)| (id.as_deref(), title.as_deref()))
        .unwrap_or((None, None));
    let active_session = apply_session(&mut def, sess_id, sess_title, "recta", "recta")?;
    let sink = VisualisSink::open(&spool, def)?;
    let _ = register_a2_experiment(&eid);
    if let Some(sid) = active_session {
        println!(
            "[VISUALIS] spool={} experiment_id={eid} session={sid}",
            spool.display()
        );
    } else {
        println!("[VISUALIS] spool={} experiment_id={eid}", spool.display());
    }
    Ok(Box::new(sink))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let _ = CLI_SESSION_OPTS.set((
        cli.visualis_session.clone(),
        cli.visualis_session_title.clone(),
    ));
    let backend_lower = cli.backend.trim().to_ascii_lowercase();
    let (req_backend, sat_backend_override) =
        if matches!(cli.cmd, Command::SatLns { .. }) && matches!(backend_lower.as_str(), "nodus" | "kissat") {
            (BackendKind::Auto, Some(SatBackendKind::parse(&backend_lower)?))
        } else {
            (BackendKind::parse(&cli.backend).map_err(anyhow::Error::msg)?, None)
        };
    let (backend, note) = CpuBackend::select(req_backend);
    recta_core::simd::set_force_portable(backend.resolved_kind() == recta_core::backend::ResolvedBackend::Portable);
    if let Some(msg) = note {
        eprintln!("[recta] {msg}");
    }
    let pin = PinMode::parse(&cli.pin).map_err(anyhow::Error::msg)?;

    match cli.cmd {
        Command::Info => {
            let topo = CpuTopology::detect();
            println!("recta {} backend={} (requested={})", env!("CARGO_PKG_VERSION"), backend.name(), req_backend);
            println!(
                "features: avx2={} avx512f={} avx512bw={} avx512vl={} avx512vbmi={} avx512bitalg={} avx512vpopcntdq={}",
                backend.features.avx2,
                backend.features.avx512f,
                backend.features.avx512bw,
                backend.features.avx512vl,
                backend.features.avx512vbmi,
                backend.features.avx512bitalg,
                backend.features.avx512vpopcntdq,
            );
            println!("topology: logical={} physical={} complexes={}", topo.cpus.len(), topo.physical_cpus().len(), topo.complexes.len());
            for (idx, (l3_kib, cpus)) in topo.complexes.iter().enumerate() {
                println!("  complex {idx}: l3={} MiB phys_cpus={cpus:?}", l3_kib / 1024);
            }
            println!(
                "bounds: bp_f2_exact_max_in={} cob_f2_max_rows={} cob_f2_sq_d={} cob_f2_rect_max_d={} ambient_compact_max_d={} dense_max_entries={}",
                KernelBounds::BP_F2_EXACT_MAX_INPUTS,
                KernelBounds::COB_F2_MAX_RANK_ROWS,
                KernelBounds::COB_F2_SQUARE_DIM,
                KernelBounds::COB_F2_RECT_MAX_DIM,
                KernelBounds::AMBIENT_COMPACT_32_DIM,
                KernelBounds::DENSE_MATRIX_MAX_ENTRIES,
            );
        }

        Command::Opt {
            input,
            ring,
            transpose,
            triple,
            trials,
            phase_rotate,
            seed,
            allow_row_sign,
            no_hoist,
            no_compact,
            out,
        } => {
            let ring_kind = RingKind::parse(&ring)?;
            let ring_label = ring_kind.to_string();
            let src = input
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| input.display().to_string());
            if triple {
                let (l, r, p) = load_triple(&input)?;
                let (m, k, pp) = dims_from_cols(l.cols)?;
                let rank = l.rows;
                let m_out = m * pp;
                let shape_label = format!("<{m},{k},{pp}:{rank}>");
                let mut sink = open_sink(
                    cli.no_telemetry,
                    cli.visualis_spool.as_deref(),
                    cli.experiment_id.as_deref(),
                    |eid| {
                        opt_definition(
                            eid,
                            &format!("{shape_label} {ring_label} opt triple · {src}"),
                            &ring_label,
                            &shape_label,
                            trials,
                            &src,
                        )
                    },
                )?;
                let t0 = Instant::now();
                let mut last_trials_done = 0usize;
                let run_res = (|| -> Result<_> {
                    if ring_kind == RingKind::F2 {
                        let lf = l.to_f2_rows()?;
                        let rf = r.to_f2_rows()?;
                        let pf = p.to_f2_rows()?;
                        verify_brent_f2(&lf, &rf, &pf, m, k, pp)?;
                        let bp_cfg = BpConfig { runs: trials, slack: 1, prob: 0.4, seed, threads: cli.threads, pin };
                        let mut emit_leg = |phase: &'static str, offset: usize, pr: &recta_core::synth_q::OptProgress| {
                            last_trials_done = offset + pr.trials_done;
                            sink.emit_opt(&OptSample {
                                status: "running",
                                phase,
                                elapsed_s: t0.elapsed().as_secs_f64(),
                                trials_done: last_trials_done,
                                trials_per_phase: trials,
                                best_total: pr.best_total,
                                best_adds: pr.best_adds,
                                best_shifts: pr.best_shifts,
                                best_scalings: pr.best_scalings,
                                best_unary_neg: pr.best_unary_neg,
                                ring_label: ring_label.clone(),
                                shape_label: shape_label.clone(),
                                verified: false,
                            });
                        };
                        let (cl, n1) = synthesize_f2_matrix_with_progress(&l, &bp_cfg, "leg-L", t0, |pr| emit_leg("leg-L", 0, pr));
                        let (cr, n2) = synthesize_f2_matrix_with_progress(&r, &bp_cfg, "leg-R", t0, |pr| emit_leg("leg-R", trials, pr));
                        let (cpt, n3) = synthesize_f2_matrix_with_progress(&p.transpose(), &bp_cfg, "leg-P", t0, |pr| emit_leg("leg-P", 2 * trials, pr));
                        for n in [n1, n2, n3].into_iter().flatten() {
                            eprintln!("[recta] {n}");
                        }
                        let slp_l = cl.to_slp_string_compact(!no_compact);
                        let slp_r = cr.to_slp_string_compact(!no_compact);
                        let slp_p = cpt.transpose_to_slp();
                        let st_l = verify_slp_text(&slp_l, &l, RingKind::F2)?;
                        let st_r = verify_slp_text(&slp_r, &r, RingKind::F2)?;
                        let st_p = verify_slp_text(&slp_p, &p, RingKind::F2)?;
                        let tot = st_l.total() + st_r.total() + st_p.total();
                        let adds = st_l.add_sub + st_r.add_sub + st_p.add_sub;
                        let shifts = st_l.shifts + st_r.shifts + st_p.shifts;
                        let scalings = st_l.scalings + st_r.scalings + st_p.scalings;
                        let uneg = st_l.unary_neg + st_r.unary_neg + st_p.unary_neg;
                        sink.emit_opt(&OptSample {
                            status: "completed",
                            phase: "verified",
                            elapsed_s: t0.elapsed().as_secs_f64(),
                            trials_done: last_trials_done,
                            trials_per_phase: trials,
                            best_total: tot,
                            best_adds: adds,
                            best_shifts: shifts,
                            best_scalings: scalings,
                            best_unary_neg: uneg,
                            ring_label: ring_label.clone(),
                            shape_label: shape_label.clone(),
                            verified: true,
                        });
                        let (cn, cd, cf) = exact_leading_constant(&[(tot, rank - m_out)]);
                        println!(
                            "OPT-F2 <{m},{k},{pp}:{rank}> L={} R={} P={} (Pt={}) TOTAL={tot} C={cn}/{cd} ({cf:.6}) VERIFIED",
                            st_l.total(), st_r.total(), st_p.total(), cpt.gate_count()
                        );
                        if let Some(op) = out {
                            let base = op.to_string_lossy();
                            write_atomic_text(Path::new(&format!("{base}_L.slp")), &slp_l)?;
                            write_atomic_text(Path::new(&format!("{base}_R.slp")), &slp_r)?;
                            write_atomic_text(Path::new(&format!("{base}_P.slp")), &slp_p)?;
                        }
                    } else {
                        let q_cfg = OptQConfig { trials, phase_rotate, threads: cli.threads, seed, allow_row_sign, hoist_scales: !no_hoist, pin };
                        let mut emit_leg = |leg: &'static str, offset: usize, pr: &recta_core::synth_q::OptProgress| {
                            last_trials_done = offset + pr.trials_done;
                            sink.emit_opt(&OptSample {
                                status: "running",
                                phase: leg,
                                elapsed_s: t0.elapsed().as_secs_f64(),
                                trials_done: last_trials_done,
                                trials_per_phase: trials,
                                best_total: pr.best_total,
                                best_adds: pr.best_adds,
                                best_shifts: pr.best_shifts,
                                best_scalings: pr.best_scalings,
                                best_unary_neg: pr.best_unary_neg,
                                ring_label: ring_label.clone(),
                                shape_label: shape_label.clone(),
                                verified: false,
                            });
                            last_trials_done
                        };
                        let mut next_offset = 0;
                        let cl = synthesize_matrix_with_progress(&l, ring_kind, &q_cfg, |pr| {
                            next_offset = emit_leg("leg-L", 0, pr);
                        })?;
                        let r_offset = next_offset;
                        let cr = synthesize_matrix_with_progress(&r, ring_kind, &q_cfg, |pr| {
                            next_offset = emit_leg("leg-R", r_offset, pr);
                        })?;
                        let p_offset = next_offset;
                        let cpt = synthesize_matrix_with_progress(&p.transpose(), ring_kind, &q_cfg, |pr| {
                            emit_leg("leg-P", p_offset, pr);
                        })?;
                        let slp_l = cl.to_slp_string(!no_compact);
                        let slp_r = cr.to_slp_string(!no_compact);
                        let slp_p = cpt.transpose().to_slp_string(!no_compact);
                        let st_l = verify_slp_text_opts(&slp_l, &l, ring_kind, allow_row_sign)?;
                        let st_r = verify_slp_text_opts(&slp_r, &r, ring_kind, allow_row_sign)?;
                        let st_p = verify_slp_text_opts(&slp_p, &p, ring_kind, allow_row_sign)?;
                        let tot = st_l.total() + st_r.total() + st_p.total();
                        let adds = st_l.add_sub + st_r.add_sub + st_p.add_sub;
                        let shifts = st_l.shifts + st_r.shifts + st_p.shifts;
                        let scalings = st_l.scalings + st_r.scalings + st_p.scalings;
                        let uneg = st_l.unary_neg + st_r.unary_neg + st_p.unary_neg;
                        sink.emit_opt(&OptSample {
                            status: "completed",
                            phase: "verified",
                            elapsed_s: t0.elapsed().as_secs_f64(),
                            trials_done: last_trials_done,
                            trials_per_phase: trials,
                            best_total: tot,
                            best_adds: adds,
                            best_shifts: shifts,
                            best_scalings: scalings,
                            best_unary_neg: uneg,
                            ring_label: ring_label.clone(),
                            shape_label: shape_label.clone(),
                            verified: true,
                        });
                        println!(
                            "OPT-{ring_kind} <{m},{k},{pp}:{rank}> L={} (sh={} u={}) R={} (sh={} u={}) P={} (sh={} u={}) TOTAL={tot} VERIFIED",
                            st_l.total(), st_l.mult_like(), st_l.unary_neg,
                            st_r.total(), st_r.mult_like(), st_r.unary_neg,
                            st_p.total(), st_p.mult_like(), st_p.unary_neg,
                        );
                        if let Some(op) = out {
                            let base = op.to_string_lossy();
                            write_atomic_text(Path::new(&format!("{base}_L.slp")), &slp_l)?;
                            write_atomic_text(Path::new(&format!("{base}_R.slp")), &slp_r)?;
                            write_atomic_text(Path::new(&format!("{base}_P.slp")), &slp_p)?;
                        }
                    }
                    Ok(())
                })();
                if let Err(e) = run_res {
                    sink.finish("failed");
                    return Err(e);
                }
            } else {
                let raw = SmsMatrix::from_file(&input)?;
                let mat = if transpose { raw.transpose() } else { raw };
                let shape_label = format!("{}x{}", mat.rows, mat.cols);
                if mat.rows.max(mat.cols) >= KernelBounds::HUGE_MATRIX_WARN_DIM {
                    eprintln!(
                        "[recta] matrix {}x{} exceeds fast specialized threshold ({}); using portable solver",
                        mat.rows, mat.cols, KernelBounds::HUGE_MATRIX_WARN_DIM
                    );
                }
                let mut sink = open_sink(
                    cli.no_telemetry,
                    cli.visualis_spool.as_deref(),
                    cli.experiment_id.as_deref(),
                    |eid| {
                        opt_definition(
                            eid,
                            &format!("{shape_label} {ring_label} opt · {src}"),
                            &ring_label,
                            &shape_label,
                            trials,
                            &src,
                        )
                    },
                )?;
                let t0 = Instant::now();
                let mut last_trials_done = 0usize;
                let run_res = (|| -> Result<(String, recta_core::format::SlpStats)> {
                    if ring_kind == RingKind::F2 {
                        let bp_cfg = BpConfig { runs: trials, slack: 1, prob: 0.4, seed, threads: cli.threads, pin };
                        let (circ, notice) = synthesize_f2_matrix_with_progress(&mat, &bp_cfg, "f2-bp", t0, |pr| {
                            last_trials_done = pr.trials_done;
                            sink.emit_opt(&OptSample {
                                status: pr.status,
                                phase: pr.phase,
                                elapsed_s: pr.elapsed_s,
                                trials_done: pr.trials_done,
                                trials_per_phase: pr.trials_per_phase,
                                best_total: pr.best_total,
                                best_adds: pr.best_adds,
                                best_shifts: pr.best_shifts,
                                best_scalings: pr.best_scalings,
                                best_unary_neg: pr.best_unary_neg,
                                ring_label: ring_label.clone(),
                                shape_label: shape_label.clone(),
                                verified: false,
                            });
                        });
                        if let Some(n) = notice {
                            eprintln!("[recta] {n}");
                        }
                        let txt = circ.to_slp_string_compact(!no_compact);
                        let st = verify_slp_text(&txt, &mat, RingKind::F2)?;
                        Ok((txt, st))
                    } else {
                        let q_cfg = OptQConfig { trials, phase_rotate, threads: cli.threads, seed, allow_row_sign, hoist_scales: !no_hoist, pin };
                        let circ = synthesize_matrix_with_progress(&mat, ring_kind, &q_cfg, |pr| {
                            last_trials_done = pr.trials_done;
                            sink.emit_opt(&OptSample {
                                status: pr.status,
                                phase: pr.phase,
                                elapsed_s: pr.elapsed_s,
                                trials_done: pr.trials_done,
                                trials_per_phase: pr.trials_per_phase,
                                best_total: pr.best_total,
                                best_adds: pr.best_adds,
                                best_shifts: pr.best_shifts,
                                best_scalings: pr.best_scalings,
                                best_unary_neg: pr.best_unary_neg,
                                ring_label: ring_label.clone(),
                                shape_label: shape_label.clone(),
                                verified: false,
                            });
                        })?;
                        let txt = circ.to_slp_string(!no_compact);
                        let st = verify_slp_text_opts(&txt, &mat, ring_kind, allow_row_sign)?;
                        Ok((txt, st))
                    }
                })();
                let (slp_text, st) = match run_res {
                    Ok(v) => v,
                    Err(e) => {
                        sink.finish("failed");
                        return Err(e);
                    }
                };
                let elapsed = t0.elapsed();
                let ms = elapsed.as_secs_f64() * 1000.0;
                sink.emit_opt(&OptSample {
                    status: "completed",
                    phase: "verified",
                    elapsed_s: elapsed.as_secs_f64(),
                    trials_done: last_trials_done,
                    trials_per_phase: trials,
                    best_total: st.total(),
                    best_adds: st.add_sub,
                    best_shifts: st.shifts,
                    best_scalings: st.scalings,
                    best_unary_neg: st.unary_neg,
                    ring_label: ring_label.clone(),
                    shape_label: shape_label.clone(),
                    verified: true,
                });
                println!(
                    "OPT {ring_kind} {} ({}x{}) adds={} shifts={} scalings={} unary_neg={} total={} ({ms:.1}ms) VERIFIED",
                    input.display(), mat.rows, mat.cols, st.add_sub, st.shifts, st.scalings, st.unary_neg, st.total()
                );
                if let Some(op) = out {
                    write_atomic_text(&op, &slp_text)?;
                    println!("wrote {}", op.display());
                }
            }
        }

        Command::Cob {
            prefix,
            matrix,
            ring,
            d,
            dims,
            leg,
            top_k,
            transpose,
            cob_init,
            fixed_cob,
            eval_only,
            ambient,
            bp_mode,
            restarts,
            swaps,
            bp_runs,
            time_budget_s,
            seed,
            out_prefix,
        } => {
            let ring_kind = RingKind::parse(&ring)?;
            let telemetry_interval_s = cli.telemetry_interval_s;
            let stop = AtomicBool::new(false);
            if ring_kind == RingKind::F2 {
                let pfx = prefix.context("F2 cob requires --prefix")?;
                let leg_kind = CobF2Leg::parse(&leg)?;
                let dims_opt = dims.as_deref().map(parse_dims_triple).transpose()?;
                let (l, _, _) = load_triple(&pfx)?;
                let rank = l.rows;
                let floor_core = match leg_kind {
                    CobF2Leg::All => 4 * rank.saturating_sub(d),
                    CobF2Leg::P => 2 * rank.saturating_sub(d),
                    CobF2Leg::L | CobF2Leg::R => rank.saturating_sub(d),
                };
                let src = pfx.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "scheme".into());
                let dims_lbl = dims_opt
                    .map(|(m, k, n)| format!("{m}x{k}x{n}"))
                    .unwrap_or_else(|| "auto".into());
                let vis_title = if leg_kind == CobF2Leg::All {
                    format!("{dims_lbl}:{rank} F2 CoB d={d} · {src}")
                } else {
                    format!("{dims_lbl}:{rank} F2 CoB d={d} leg={} · {src}", leg_kind.label())
                };
                let mut sink = open_sink(
                    cli.no_telemetry,
                    cli.visualis_spool.as_deref(),
                    cli.experiment_id.as_deref(),
                    |eid| cob_f2_definition(eid, &vis_title, d, rank, floor_core, &src),
                )?;
                let cfg = CobF2Config {
                    prefix: pfx,
                    dims: dims_opt,
                    d,
                    leg: leg_kind,
                    top_k: top_k.max(1),
                    restarts,
                    swaps,
                    bp_runs,
                    threads: cli.threads,
                    seed,
                    time_budget_s,
                    telemetry_interval_s,
                    out_prefix,
                    pin,
                };
                let summary = run_cob_f2(&cfg, &stop, |p| {
                    if a2_stop_requested() {
                        stop.store(true, Ordering::Relaxed);
                    }
                    sink.emit_cob_f2(&CobF2Sample {
                        status: p.status,
                        elapsed_s: p.elapsed_s,
                        d: p.d,
                        rank: p.rank,
                        core_l: p.core_l,
                        core_r: p.core_r,
                        core_p: p.core_p,
                        cob_l: p.cob_l,
                        cob_r: p.cob_r,
                        cob_p: p.cob_p,
                        c_num: p.c_num,
                        c_den: p.c_den,
                        c_val: p.c_val,
                        bases_evaluated: p.bases_evaluated,
                    });
                })?;
                if leg_kind == CobF2Leg::All {
                    println!(
                        "COB-F2 d={d} CORE={} (L={} R={} P={}) C={}/{} ({:.6}) COB={} (L={} R={} P={}) ONE_SHOT={} evals={} t={:.2}s VERIFIED",
                        summary.core_total(), summary.core_l, summary.core_r, summary.core_p,
                        summary.c_num, summary.c_den, summary.c_val,
                        summary.cob_total(), summary.cob_l, summary.cob_r, summary.cob_p,
                        summary.one_shot(), summary.bases_evaluated, summary.elapsed_s
                    );
                } else {
                    println!(
                        "COB-F2-LEG {} d={d} ALT={} CoB={} ONE_SHOT={} top_k={} evals={} t={:.2}s VERIFIED",
                        leg_kind.label(),
                        summary.core_total(),
                        summary.cob_total(),
                        summary.one_shot(),
                        top_k.max(1),
                        summary.bases_evaluated,
                        summary.elapsed_s
                    );
                }
                if summary.interrupted {
                    std::process::exit(75);
                }
            } else {
                let mat_path = matrix.context("Q/Z[1/2] cob requires --matrix")?;
                let raw = SmsMatrix::from_file(&mat_path)?;
                let (rows, cols) = if transpose { (raw.cols, raw.rows) } else { (raw.rows, raw.cols) };
                let rem_dim = rows.saturating_sub(d);
                let src = mat_path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "M".into());
                let mut sink = open_sink(
                    cli.no_telemetry,
                    cli.visualis_spool.as_deref(),
                    cli.experiment_id.as_deref(),
                    |eid| cob_q_definition(eid, &format!("{rows}x{cols} {ring_kind} CoB d={d} · {src}"), d, rows, cols, rem_dim, &src),
                )?;
                let cfg = CobQConfig {
                    matrix_path: mat_path,
                    transpose,
                    cob_init_path: cob_init,
                    fixed_cob,
                    d,
                    eval_only,
                    trials: bp_runs,
                    time_budget_s: time_budget_s.max(1.0) as u64,
                    threads: cli.threads,
                    seed,
                    bp_mode,
                    ambient,
                    out_prefix,
                    pin,
                };
                let summary = run_cob_q(&cfg, &stop, |p| {
                    if a2_stop_requested() {
                        stop.store(true, Ordering::Relaxed);
                    }
                    sink.emit_cob_q(&CobQSample {
                        status: p.status,
                        elapsed_s: p.elapsed_s,
                        d: p.d,
                        rem_dim: p.rem_dim,
                        best_q: p.best_q,
                        best_canon: p.best_canon,
                        evals: p.evals,
                        ring_label: p.ring_label.clone(),
                    });
                })?;
                println!(
                    "COB-{} d={d} q={} (adds={} shifts={} uneg={} canon={}) C_leg={}/{} ({:.6}) evals={} t={:.2}s VERIFIED",
                    ring_kind, summary.best_q, summary.adds, summary.shifts, summary.unary_neg,
                    summary.best_canon, summary.best_q, summary.rem_dim,
                    summary.best_q as f64 / summary.rem_dim.max(1) as f64,
                    summary.evals, summary.elapsed_s
                );
                if summary.interrupted {
                    std::process::exit(75);
                }
            }
        }

        Command::CobExact {
            input,
            ring,
            trials,
            bp_runs,
            p_mode,
            peel_p,
            seed,
            out_prefix,
        } => {
            let rk = RingKind::parse(&ring)?;
            let src = input
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| input.display().to_string());
            let t0 = Instant::now();
            match rk {
                RingKind::F2 => {
                    let mut sink = open_sink(
                        cli.no_telemetry,
                        cli.visualis_spool.as_deref(),
                        cli.experiment_id.as_deref(),
                        |eid| cob_f2_definition(eid, &format!("4x4 F2 cob-exact · {src}"), 16, 47, 0, &src),
                    )?;
                    let s = match run_cob_exact_f2(&input, trials, bp_runs, cli.threads, seed, out_prefix.as_deref()) {
                        Ok(v) => v,
                        Err(e) => {
                            sink.finish("failed");
                            return Err(e);
                        }
                    };
                    sink.emit_cob_f2(&CobF2Sample {
                        status: "completed",
                        elapsed_s: s.elapsed_s,
                        d: s.d.iter().sum::<usize>() / s.d.len().max(1),
                        rank: s.rank,
                        core_l: s.core_l,
                        core_r: s.core_r,
                        core_p: s.core_p,
                        cob_l: s.cob_l,
                        cob_r: s.cob_r,
                        cob_p: s.cob_p,
                        c_num: s.c_num,
                        c_den: s.c_den,
                        c_val: s.c_val,
                        bases_evaluated: s.bases_evaluated,
                    });
                    println!(
                        "COB-EXACT-F2 d={:?} CORE={} (L={} R={} P={}) C={}/{} ({:.6}) COB={} ONE_SHOT={} t={:.2}s VERIFIED",
                        s.d, s.core_total(), s.core_l, s.core_r, s.core_p,
                        s.c_num, s.c_den, s.c_val, s.cob_total(), s.one_shot(), s.elapsed_s
                    );
                }
                RingKind::Z => {
                    let mut sink = open_sink(
                        cli.no_telemetry,
                        cli.visualis_spool.as_deref(),
                        cli.experiment_id.as_deref(),
                        |eid| subcommand_definition(eid, &format!("cob-exact Z · {src}"), "cob-exact", "Core ops", "CoB ops", &src),
                    )?;
                    let s = match run_cob_exact_zt(&input, &p_mode, peel_p, trials, bp_runs, cli.threads, seed, out_prefix.as_deref()) {
                        Ok(v) => v,
                        Err(e) => {
                            sink.finish("failed");
                            return Err(e);
                        }
                    };
                    let core: usize = s.core_split.iter().sum();
                    let cob: usize = s.cob_split.iter().sum();
                    sink.emit_subcommand(&SubcommandSample {
                        status: "completed",
                        elapsed_s: t0.elapsed().as_secs_f64(),
                        subcommand: "cob-exact",
                        phase: "verified".into(),
                        step_idx: 1,
                        steps_total: 1,
                        primary_label: "Core ops",
                        primary_metric: core,
                        secondary_label: "CoB ops",
                        secondary_metric: cob,
                        metrics: vec![
                            ("core_l".into(), s.core_split[0]),
                            ("core_r".into(), s.core_split[1]),
                            ("core_p".into(), s.core_split[2]),
                            ("cob_l".into(), s.cob_split[0]),
                            ("cob_r".into(), s.cob_split[1]),
                            ("cob_p".into(), s.cob_split[2]),
                            ("one_shot".into(), core + cob),
                        ],
                        verified: true,
                    });
                    println!(
                        "COB-EXACT-Z rank={} d={:?} CORE={core} ({}+{}+{}) C={} ({:.6}) COB={cob} ({}+{}+{}) ONE_SHOT={} t={:.2}s VERIFIED",
                        s.rank, s.d, s.core_split[0], s.core_split[1], s.core_split[2],
                        s.c_exact, s.c_val, s.cob_split[0], s.cob_split[1], s.cob_split[2],
                        core + cob, s.elapsed_s
                    );
                }
                other => bail!("cob-exact supports f2 or z, got {other}"),
            }
        }

        Command::CobIso { prefix, time_budget_s, bp_runs, top_k, seed, out_prefix } => {
            let stop = AtomicBool::new(false);
            let src = prefix
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| prefix.display().to_string());
            let mut sink = open_sink(
                cli.no_telemetry,
                cli.visualis_spool.as_deref(),
                cli.experiment_id.as_deref(),
                |eid| cob_f2_definition(eid, &format!("4x4 F2 cob-iso · {src}"), 16, 47, 0, &src),
            )?;
            let s = match run_cob_iso_f2(&prefix, time_budget_s, cli.threads, bp_runs, seed, top_k, out_prefix.as_deref(), pin, &stop) {
                Ok(v) => v,
                Err(e) => {
                    sink.finish("failed");
                    return Err(e);
                }
            };
            sink.emit_cob_f2(&CobF2Sample {
                status: if s.interrupted { "interrupted" } else { "completed" },
                elapsed_s: s.elapsed_s,
                d: s.d.iter().sum::<usize>() / s.d.len().max(1),
                rank: s.rank,
                core_l: s.core_l,
                core_r: s.core_r,
                core_p: s.core_p,
                cob_l: s.cob_l,
                cob_r: s.cob_r,
                cob_p: s.cob_p,
                c_num: s.c_num,
                c_den: s.c_den,
                c_val: s.c_val,
                bases_evaluated: s.bases_evaluated,
            });
            println!(
                "COB-ISO-F2 d={:?} CORE={} C={}/{} ({:.6}) COB={} (L={} R={} P={}) ONE_SHOT={} evals={} t={:.2}s VERIFIED",
                s.d, s.core_total(), s.c_num, s.c_den, s.c_val,
                s.cob_total(), s.cob_l, s.cob_r, s.cob_p, s.one_shot(), s.bases_evaluated, s.elapsed_s
            );
            if s.interrupted {
                std::process::exit(75);
            }
        }

        Command::Transpose { slp, matrix, n_in, n_out, ring, out } => {
            let t0 = Instant::now();
            let rk = RingKind::parse(&ring)?;
            let src = slp
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| slp.display().to_string());
            let mut sink = open_sink(
                cli.no_telemetry,
                cli.visualis_spool.as_deref(),
                cli.experiment_id.as_deref(),
                |eid| subcommand_definition(eid, &format!("transpose {rk} · {src}"), "transpose", "Total ops", "Add/Sub", &src),
            )?;
            let res = (|| -> Result<_> {
                let text = fs::read_to_string(&slp)?;
                let mat_opt = match matrix {
                    Some(ref p) => Some(SmsMatrix::from_file(p)?),
                    None => None,
                };
                let (nin, nout) = if let Some(ref m) = mat_opt {
                    (m.cols, m.rows)
                } else {
                    (n_in.context("provide --matrix or --n-in")?, n_out.context("provide --matrix or --n-out")?)
                };
                let circ = Circuit::from_slp_text(&text, nin, nout, rk)?;
                let dual = circ.transpose();
                let dual_text = dual.to_slp_string(true);
                let verified = mat_opt.is_some();
                let st = if let Some(ref m) = mat_opt {
                    verify_slp_text(&dual_text, &m.transpose(), rk)?
                } else {
                    dual.stats()
                };
                Ok((nin, nout, st, dual_text, verified))
            })();
            let (nin, nout, st, dual_text, verified) = match res {
                Ok(v) => v,
                Err(e) => {
                    sink.finish("failed");
                    return Err(e);
                }
            };
            sink.emit_subcommand(&SubcommandSample {
                status: "completed",
                elapsed_s: t0.elapsed().as_secs_f64(),
                subcommand: "transpose",
                phase: if verified { "verified".into() } else { "done".into() },
                step_idx: 1,
                steps_total: 1,
                primary_label: "Total ops",
                primary_metric: st.total(),
                secondary_label: "Add/Sub",
                secondary_metric: st.add_sub,
                metrics: vec![
                    ("add_sub".into(), st.add_sub),
                    ("shifts".into(), st.shifts),
                    ("scalings".into(), st.scalings),
                    ("unary_neg".into(), st.unary_neg),
                ],
                verified,
            });
            eprintln!(
                "TRANSPOSE {rk} {nin}x{nout} -> {nout}x{nin}: adds={} shifts={} scalings={} unary_neg={} total={}{}",
                st.add_sub, st.shifts, st.scalings, st.unary_neg, st.total(),
                if verified { " VERIFIED" } else { "" }
            );
            if let Some(op) = out {
                write_atomic_text(&op, &dual_text)?;
            } else {
                print!("{dual_text}");
            }
        }

        Command::Compact { slp, matrix, ring, allow_row_sign, lns, threads, seed, out } => {
            let t0 = Instant::now();
            let rk = RingKind::parse(&ring)?;
            let src = slp
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| slp.display().to_string());
            let mut sink = open_sink(
                cli.no_telemetry,
                cli.visualis_spool.as_deref(),
                cli.experiment_id.as_deref(),
                |eid| subcommand_definition(eid, &format!("compact {rk} · {src}"), "compact", "After ops", "Peak live temps", &src),
            )?;
            let res = (|| -> Result<_> {
                let mat = SmsMatrix::from_file(&matrix)?;
                let text = fs::read_to_string(&slp)?;
                let before = verify_slp_text_opts(&text, &mat, rk, allow_row_sign)?;
                let circ = Circuit::from_slp_text(&text, mat.cols, mat.rows, rk)?;
                let opt = if lns > 0 {
                    recta_core::synth_q::ping_pong_lns_circuit(&circ, rk, allow_row_sign, lns, threads, seed)
                } else {
                    circ.optimize_peephole().eliminate_unary_negs(allow_row_sign, seed)
                };
                let peak = opt.peak_live_temps(true);
                let out_text = opt.to_slp_string(true);
                let after = verify_slp_text_opts(&out_text, &mat, rk, allow_row_sign)?;
                Ok((before, after, peak, out_text))
            })();
            let (before, after, peak, out_text) = match res {
                Ok(v) => v,
                Err(e) => {
                    sink.finish("failed");
                    return Err(e);
                }
            };
            sink.emit_subcommand(&SubcommandSample {
                status: "completed",
                elapsed_s: t0.elapsed().as_secs_f64(),
                subcommand: "compact",
                phase: "verified".into(),
                step_idx: 1,
                steps_total: 1,
                primary_label: "After ops",
                primary_metric: after.total(),
                secondary_label: "Peak live temps",
                secondary_metric: peak,
                metrics: vec![
                    ("before_total".into(), before.total()),
                    ("after_total".into(), after.total()),
                    ("add_sub".into(), after.add_sub),
                    ("shifts".into(), after.shifts),
                    ("scalings".into(), after.scalings),
                    ("unary_neg".into(), after.unary_neg),
                    ("peak_live_temps".into(), peak),
                ],
                verified: true,
            });
            eprintln!(
                "COMPACT {rk}: before={} (add={} sh={} sc={} u={}) -> after={} (add={} sh={} sc={} u={}) peak_live_temps={peak} VERIFIED",
                before.total(), before.add_sub, before.shifts, before.scalings, before.unary_neg,
                after.total(), after.add_sub, after.shifts, after.scalings, after.unary_neg,
            );
            if let Some(op) = out {
                write_atomic_text(&op, &out_text)?;
            } else {
                print!("{out_text}");
            }
        }

        Command::Verify { target, slp, triple, ring, allow_row_sign } => {
            let t0 = Instant::now();
            let rk = RingKind::parse(&ring)?;
            let src = target
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| target.display().to_string());
            let mut sink = open_sink(
                cli.no_telemetry,
                cli.visualis_spool.as_deref(),
                cli.experiment_id.as_deref(),
                |eid| subcommand_definition(eid, &format!("verify {rk} · {src}"), "verify", "Total ops", "Add/Sub", &src),
            )?;
            if triple {
                let base = target.to_string_lossy();
                let res = (|| -> Result<_> {
                    let (l, r, p) = load_triple(&target)?;
                    let (m, k, pp) = dims_from_cols(l.cols)?;
                    let rank = l.rows;
                    let order = match rk {
                        RingKind::F2 => verify_brent_f2(&l.to_f2_rows()?, &r.to_f2_rows()?, &p.to_f2_rows()?, m, k, pp)?,
                        RingKind::Fp(modulus) => verify_brent_fp(&l, &r, &p, m, k, pp, modulus)?,
                        _ => verify_brent_q(&l, &r, &p, m, k, pp)?,
                    };
                    println!("VERIFY {base} ring={rk} dims=<{m},{k},{pp}:{rank}> c_order={order:?} BRENT=OK");
                    let mut total = 0usize;
                    let mut metrics = Vec::new();
                    for (leg, mat) in [("L", &l), ("R", &r), ("P", &p)] {
                        let sp = PathBuf::from(format!("{base}_{leg}.slp"));
                        if sp.exists() {
                            let txt = fs::read_to_string(&sp)?;
                            let st = verify_slp_text_opts(&txt, mat, rk, allow_row_sign)?;
                            println!(
                                "  SLP {leg}: total={} (add_sub={} shifts={} scalings={} unary_neg={}) VERIFIED",
                                st.total(), st.add_sub, st.shifts, st.scalings, st.unary_neg
                            );
                            total += st.total();
                            metrics.push((format!("leg_{leg}"), st.total()));
                        }
                    }
                    if total > 0 {
                        let (cn, cd, cf) = exact_leading_constant(&[(total, rank - m * pp)]);
                        println!("  TOTAL={total} C={cn}/{cd} ({cf:.6})");
                    }
                    Ok((total, rank, metrics))
                })();
                let (total, rank, metrics) = match res {
                    Ok(v) => v,
                    Err(e) => {
                        sink.finish("failed");
                        return Err(e);
                    }
                };
                sink.emit_subcommand(&SubcommandSample {
                    status: "completed",
                    elapsed_s: t0.elapsed().as_secs_f64(),
                    subcommand: "verify",
                    phase: "verified".into(),
                    step_idx: 1,
                    steps_total: 1,
                    primary_label: "Total ops",
                    primary_metric: total,
                    secondary_label: "Rank",
                    secondary_metric: rank,
                    metrics,
                    verified: true,
                });
            } else {
                let res = (|| -> Result<_> {
                    let mat = SmsMatrix::from_file(&target)?;
                    let sp = slp.context("provide SLP path or pass --triple")?;
                    let txt = fs::read_to_string(&sp)?;
                    let st = verify_slp_text_opts(&txt, &mat, rk, allow_row_sign)?;
                    Ok((sp, st))
                })();
                let (sp, st) = match res {
                    Ok(v) => v,
                    Err(e) => {
                        sink.finish("failed");
                        return Err(e);
                    }
                };
                sink.emit_subcommand(&SubcommandSample {
                    status: "completed",
                    elapsed_s: t0.elapsed().as_secs_f64(),
                    subcommand: "verify",
                    phase: "verified".into(),
                    step_idx: 1,
                    steps_total: 1,
                    primary_label: "Total ops",
                    primary_metric: st.total(),
                    secondary_label: "Add/Sub",
                    secondary_metric: st.add_sub,
                    metrics: vec![
                        ("add_sub".into(), st.add_sub),
                        ("shifts".into(), st.shifts),
                        ("scalings".into(), st.scalings),
                        ("unary_neg".into(), st.unary_neg),
                    ],
                    verified: true,
                });
                println!(
                    "VERIFY {} vs {} ring={rk}: add_sub={} shifts={} scalings={} unary_neg={} total={} VERIFIED",
                    sp.display(), target.display(), st.add_sub, st.shifts, st.scalings, st.unary_neg, st.total()
                );
            }
        }

        Command::Bench { data_dir, repeats, trials, json } => {
            let src = data_dir
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| data_dir.display().to_string());
            let mut sink = open_sink(
                cli.no_telemetry,
                cli.visualis_spool.as_deref(),
                cli.experiment_id.as_deref(),
                |eid| subcommand_definition(eid, &format!("bench · {src}"), "bench", "Cases done", "Total ops", &src),
            )?;
            let t0 = Instant::now();
            match run_bench(&data_dir, repeats.max(1), trials.max(1), cli.threads, pin, backend.name(), json, sink.as_mut(), t0) {
                Ok(()) => {}
                Err(e) => {
                    sink.finish("failed");
                    return Err(e);
                }
            }
        }

        Command::SatLns {
            sms,
            slp,
            bundle_dir,
            ring,
            out,
            candidates_prefix,
            leg,
            out_prefix,
            transpose,
            grind,
            target_q,
            min_q_rem,
            max_q_rem,
            max_windows,
            timeout_s,
            sat_threads,
            max_helpers,
            enable_xor,
            solver,
            dump_cnfs,
            tmp_dir,
        } => {
            let rk = RingKind::parse(&ring)?;
            if rk != RingKind::F2 {
                bail!("sat-lns currently supports --ring f2, got {rk}");
            }
            let dump_only = dump_cnfs.is_some() && bundle_dir.is_none() && candidates_prefix.is_none();
            let sat_backend = match sat_backend_override {
                Some(kind) => kind,
                None if solver.is_some() => SatBackendKind::Kissat,
                None => SatBackendKind::Nodus,
            };
            let solver_bin = if sat_backend == SatBackendKind::Kissat && !dump_only {
                resolve_solver_bin(solver.as_deref())?
            } else {
                solver.unwrap_or_else(|| PathBuf::from("kissat"))
            };
            let tmp_dir = tmp_dir.unwrap_or_else(std::env::temp_dir);
            let stop = AtomicBool::new(false);

            if let Some(cpfx) = candidates_prefix {
                let leg_str = leg.context("--candidates-prefix requires --leg <l|r|p>")?;
                let leg_kind = CobF2Leg::parse(&leg_str)?;
                if leg_kind == CobF2Leg::All {
                    bail!("--candidates-prefix requires --leg l, r, or p (not all)");
                }
                let src = cpfx
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| cpfx.display().to_string());
                let mut sink = open_sink(
                    cli.no_telemetry,
                    cli.visualis_spool.as_deref(),
                    cli.experiment_id.as_deref(),
                    |eid| {
                        sat_lns_definition(
                            eid,
                            &format!("F2 SAT-LNS top-K leg={} · {src}", leg_kind.label()),
                            0,
                            leg_kind.label(),
                            leg_kind == CobF2Leg::P,
                            &src,
                        )
                    },
                )?;
                let res = run_sat_lns_candidates(
                    &cpfx,
                    leg_kind,
                    out_prefix.as_deref(),
                    sat_backend,
                    transpose,
                    grind,
                    min_q_rem,
                    max_q_rem,
                    max_windows,
                    timeout_s.saturating_mul(1000).max(1),
                    cli.threads,
                    sat_threads,
                    max_helpers,
                    enable_xor,
                    &solver_bin,
                    &tmp_dir,
                    cli.telemetry_interval_s,
                    pin,
                    &stop,
                    sink.as_mut(),
                );
                match res {
                    Ok(interrupted) => {
                        if interrupted {
                            std::process::exit(75);
                        }
                    }
                    Err(e) => {
                        sink.finish("failed");
                        return Err(e);
                    }
                }
            } else if let Some(bdir) = bundle_dir {
                let src = bdir
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| bdir.display().to_string());
                let mut sink = open_sink(
                    cli.no_telemetry,
                    cli.visualis_spool.as_deref(),
                    cli.experiment_id.as_deref(),
                    |eid| sat_lns_definition(eid, &format!("F2 SAT-LNS bundle · {src}"), 0, "bundle", transpose, &src),
                )?;
                let res = run_sat_lns_bundle(
                    &bdir,
                    out.as_deref(),
                    sat_backend,
                    transpose,
                    grind,
                    min_q_rem,
                    max_q_rem,
                    max_windows,
                    timeout_s.saturating_mul(1000).max(1),
                    cli.threads,
                    sat_threads,
                    max_helpers,
                    enable_xor,
                    &solver_bin,
                    &tmp_dir,
                    cli.telemetry_interval_s,
                    &stop,
                    sink.as_mut(),
                );
                match res {
                    Ok(interrupted) => {
                        if interrupted {
                            std::process::exit(75);
                        }
                    }
                    Err(e) => {
                        sink.finish("failed");
                        return Err(e);
                    }
                }
            } else {
                let sms_path = sms.context("provide --sms <file> (or --bundle-dir <dir>)")?;
                let slp_path = slp.context("provide --slp <file> (or --bundle-dir <dir>)")?;
                let mat = SmsMatrix::from_file(&sms_path)?;
                let slp_text = fs::read_to_string(&slp_path)
                    .with_context(|| format!("failed to read {}", slp_path.display()))?;
                let factor = sms_path
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| "matrix".into());
                let src = sms_path
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| sms_path.display().to_string());
                let init_q = verify_slp_text(&slp_text, &mat, RingKind::F2)?.total();
                let mut sink = open_sink(
                    cli.no_telemetry,
                    cli.visualis_spool.as_deref(),
                    cli.experiment_id.as_deref(),
                    |eid| sat_lns_definition(eid, &format!("F2 SAT-LNS · {factor}"), init_q, &factor, transpose, &src),
                )?;
                let cfg = SatLnsConfig {
                    sat_backend,
                    transpose,
                    grind,
                    target_q,
                    min_q_rem,
                    max_q_rem,
                    max_windows,
                    timeout_ms: timeout_s.saturating_mul(1000).max(1),
                    threads: cli.threads,
                    sat_threads,
                    max_helpers,
                    enable_xor,
                    solver_bin,
                    tmp_dir,
                    dump_cnfs: dump_cnfs.clone(),
                    telemetry_interval_s: cli.telemetry_interval_s,
                };
                let summary = match run_sat_lns_f2(&mat, &slp_text, &cfg, &stop, |p| {
                    if a2_stop_requested() {
                        stop.store(true, Ordering::Relaxed);
                    }
                    sink.emit_sat_lns(&SatLnsSample {
                        status: p.status,
                        elapsed_s: p.elapsed_s,
                        pass_idx: p.pass_idx,
                        initial_q: p.initial_q,
                        best_q: p.best_q,
                        target_q: p.target_q,
                        windows_done: p.windows_done,
                        windows_total: p.windows_total,
                        unsat: p.unsat,
                        timeout: p.timeout,
                        per_q_rem: to_telemetry_buckets(&p.per_q_rem),
                        factor: factor.clone(),
                        transposed: transpose,
                        verified: p.verified,
                    });
                }) {
                    Ok(v) => v,
                    Err(e) => {
                        sink.finish("failed");
                        return Err(e);
                    }
                };
                let bd = format_qrem_breakdown(&summary.per_q_rem);
                let hb = format_helpers_breakdown(&summary.per_helpers);
                if let Some(dir) = dump_cnfs {
                    println!(
                        "SAT_LNS_F2_DUMP dir={} dumped={} unique={} q0={} target_q={} [q_rem:{bd}]",
                        dir.display(),
                        summary.dumped_cnfs,
                        summary.total_unique_windows,
                        summary.initial_work_q,
                        target_q.unwrap_or_else(|| summary.initial_work_q.saturating_sub(1)),
                    );
                } else {
                    if let Some(ref op) = out {
                        write_atomic_text(op, &summary.verified_slp)?;
                    }
                    if summary.improved {
                        println!(
                            "SAT_LNS_F2_HIT work_q={}->{} out_q={}->{} in {:.2}s (passes={} done={} unsat={} timeout={} fast_sat={} fast_unsat={} peeled={}) [q_rem:{bd}] [helpers:{hb}] VERIFIED",
                            summary.initial_work_q,
                            summary.best_work_q,
                            summary.initial_out_q,
                            summary.best_out_q,
                            summary.elapsed_s,
                            summary.passes_run,
                            summary.windows_done,
                            summary.unsat,
                            summary.timeout,
                            summary.fast_sat,
                            summary.fast_unsat,
                            summary.peeled_gates_total,
                        );
                    } else {
                        println!(
                            "SAT_LNS_F2_NONE work_q={} out_q={} in {:.2}s (passes={} done={} unsat={} timeout={} fast_sat={} fast_unsat={} peeled={}) [q_rem:{bd}] [helpers:{hb}] VERIFIED",
                            summary.best_work_q,
                            summary.best_out_q,
                            summary.elapsed_s,
                            summary.passes_run,
                            summary.windows_done,
                            summary.unsat,
                            summary.timeout,
                            summary.fast_sat,
                            summary.fast_unsat,
                            summary.peeled_gates_total,
                        );
                    }
                }
                if summary.interrupted {
                    std::process::exit(75);
                }
            }
        }

        Command::VerifyBundle {
            dir,
            ring,
            dims,
            emit_catalog_json,
        } => {
            let t0 = Instant::now();
            let rk = RingKind::parse(&ring)?;
            let dims_opt = dims.as_deref().map(parse_dims_triple).transpose()?;
            let src = dir
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| dir.display().to_string());
            let mut sink = open_sink(
                cli.no_telemetry,
                cli.visualis_spool.as_deref(),
                cli.experiment_id.as_deref(),
                |eid| {
                    subcommand_definition(
                        eid,
                        &format!("verify-bundle {rk} · {src}"),
                        "verify-bundle",
                        "Core ops",
                        "CoB ops",
                        &src,
                    )
                },
            )?;
            let rep = match verify_bundle(&dir, rk, dims_opt) {
                Ok(v) => v,
                Err(e) => {
                    sink.finish("failed");
                    return Err(e);
                }
            };
            for leg in &rep.legs {
                let src_tag = if leg.sms_path.is_none() {
                    "AST-only"
                } else if leg.sms_matched_exact {
                    "SMS=exact"
                } else {
                    "SMS=row-sign"
                };
                println!(
                    "  LEG {:<5} {:>2}x{:<2} add_sub={} shifts={} scalings={} unary_neg={} total={} [{}]",
                    leg.name,
                    leg.rows,
                    leg.cols,
                    leg.stats.add_sub,
                    leg.stats.shifts,
                    leg.stats.scalings,
                    leg.stats.unary_neg,
                    leg.stats.total(),
                    src_tag
                );
            }
            let order_str = match rep.c_order {
                recta_core::format::COrder::RowMajor => "RowMajor",
                recta_core::format::COrder::ColMajor => "ColMajor",
            };
            println!(
                "VERIFY-BUNDLE dir={} ring={rk} dims=<{},{},{}:{}> d={:?} CORE={} (L={} R={} P={}) CoB={} (L={} R={} P={}) ONE_SHOT={} C={}/{} ({:.6}) BRENT {rk} {}/{} OK ({order_str})",
                rep.dir.display(),
                rep.m,
                rep.k,
                rep.n,
                rep.rank,
                rep.d,
                rep.core_ops(),
                rep.core_split[0],
                rep.core_split[1],
                rep.core_split[2],
                rep.cob_ops(),
                rep.cob_split[0],
                rep.cob_split[1],
                rep.cob_split[2],
                rep.one_shot(),
                rep.c_num,
                rep.c_den,
                rep.c_val,
                rep.brent_ok,
                rep.brent_total,
            );
            if emit_catalog_json {
                let basis = if !rep.is_cob_bundle {
                    "standard"
                } else if rep.d[0] == rep.d[1] && rep.d[1] == rep.d[2] {
                    if rep.d[0] == rep.m * rep.n {
                        "alt-square"
                    } else {
                        "alt-rect-uniform"
                    }
                } else {
                    "alt-rect-mixed"
                };
                let entry = serde_json::json!({
                    "id": format!("recta-{}-{}", rep.rank, src),
                    "source": "recta",
                    "date_utc": recta_telemetry::now_utc_rfc3339(),
                    "dims": format!("{}x{}x{}", rep.m, rep.k, rep.n),
                    "rank": rep.rank,
                    "ring": rk.label(),
                    "basis": basis,
                    "d": rep.d,
                    "core_ops": rep.core_ops(),
                    "core_split": rep.core_split,
                    "add_sub": rep.core_stats.add_sub,
                    "shifts": rep.core_stats.shifts,
                    "scalings": rep.core_stats.scalings,
                    "unary_neg": rep.core_stats.unary_neg,
                    "cob_ops": rep.cob_ops(),
                    "cob_split": rep.cob_split,
                    "one_shot_n4": rep.one_shot(),
                    "c_exact": format!("{}/{}", rep.c_num, rep.c_den),
                    "c": rep.c_val,
                    "floor_core": rep.floor_core,
                    "verified": format!(
                        "recta verify-bundle --ring {rk} (Brent {}/{} OK, {order_str})",
                        rep.brent_ok, rep.brent_total
                    ),
                });
                println!("{}", serde_json::to_string_pretty(&entry)?);
            }
            let mut metrics = vec![
                ("core_ops".into(), rep.core_ops()),
                ("cob_ops".into(), rep.cob_ops()),
                ("one_shot".into(), rep.one_shot()),
                ("brent_ok".into(), rep.brent_ok),
            ];
            for leg in &rep.legs {
                metrics.push((format!("leg_{}", leg.name), leg.stats.total()));
            }
            sink.emit_subcommand(&SubcommandSample {
                status: "completed",
                elapsed_s: t0.elapsed().as_secs_f64(),
                subcommand: "verify-bundle",
                phase: "verified".into(),
                step_idx: 1,
                steps_total: 1,
                primary_label: "Core ops",
                primary_metric: rep.core_ops(),
                secondary_label: "CoB ops",
                secondary_metric: rep.cob_ops(),
                metrics,
                verified: true,
            });
        }

        Command::FlipHunt {
            seeds,
            time_budget_s,
            top_k,
            bp_runs,
            seed,
            out_dir,
            kick_plus,
            kick_flips,
            emit_kicked,
        } => {
            let mut loaded = Vec::new();
            for raw in seeds.split(',') {
                let s = raw.trim();
                if s.is_empty() {
                    continue;
                }
                let p = Path::new(s);
                let sch = F2Scheme4x4::load_auto(p)
                    .with_context(|| format!("failed to load flip-hunt seed {s}"))?;
                loaded.push(sch);
            }
            if loaded.is_empty() {
                bail!("--seeds must specify at least one valid scheme");
            }
            let src = if kick_plus > 0 {
                format!("r47-escape(k={kick_plus},f={kick_flips})")
            } else {
                "naive64-descent".to_string()
            };
            let mut sink = open_sink(
                cli.no_telemetry,
                cli.visualis_spool.as_deref(),
                cli.experiment_id.as_deref(),
                |eid| flip_hunt_definition(eid, &format!("F2 flip-hunt · {src}"), &src),
            )?;
            let stop = AtomicBool::new(false);
            let cfg = FlipHuntConfig {
                seeds: loaded,
                time_budget_s,
                top_k,
                bp_runs,
                threads: cli.threads,
                seed,
                out_dir: out_dir.clone(),
                kick_plus,
                kick_flips,
                emit_kicked,
                telemetry_interval_s: cli.telemetry_interval_s,
            };
            let sum = match run_flip_hunt_with_progress(&cfg, &stop, |p| {
                if a2_stop_requested() {
                    stop.store(true, Ordering::Relaxed);
                }
                let fps = if p.elapsed_s > 0.0 {
                    p.flips as f64 / p.elapsed_s
                } else {
                    0.0
                };
                let rows: Vec<FlipHuntRow> = p
                    .top
                    .iter()
                    .enumerate()
                    .map(|(i, c)| FlipHuntRow {
                        cand: format!("cand{i:02}"),
                        rank: c.rank,
                        est_core: c.est_core,
                        bp_split: format!("{:?}", c.bp_split),
                        uniq_counts: format!("{:?}", c.unique_counts),
                        uniq_sum: c.uniq_sum,
                        nnz: c.nnz,
                    })
                    .collect();
                sink.emit_flip_hunt(&FlipHuntSample {
                    status: p.status,
                    elapsed_s: p.elapsed_s,
                    flips: p.flips,
                    flips_per_s: fps,
                    plus_moves: p.plus_moves,
                    best_rank: p.best_rank,
                    r47_hits: p.r47_hits,
                    unique_r47: p.unique_r47,
                    best_est_core: p.best_est_core,
                    best_uniq: p.best_uniq,
                    top_rows: rows,
                });
            }) {
                Ok(v) => v,
                Err(e) => {
                    sink.finish("failed");
                    return Err(e);
                }
            };
            let best_core = sum.candidates.first().map(|c| c.est_core).unwrap_or(0);
            let best_uniq = sum.candidates.iter().map(|c| c.uniq_sum).min().unwrap_or(0);
            println!(
                "FLIP-HUNT candidates={} min_rank={} flips={} plus={}/{} unique={} bp_evals={} best_est_core={} best_uniq={} t={:.2}s ({:.0} flips/s) VERIFIED",
                sum.candidates.len(),
                sum.min_rank_seen,
                sum.total_flips,
                sum.plus_success,
                sum.plus_attempts,
                sum.unique_seen,
                sum.bp_evals,
                best_core,
                best_uniq,
                sum.elapsed_s,
                sum.total_flips as f64 / sum.elapsed_s.max(1e-6),
            );
            for (i, c) in sum.candidates.iter().take(12).enumerate() {
                println!(
                    "  cand{i:02} rank={} est_core={} bp={:?} uniq={:?} (sum={}) nnz={}",
                    c.rank, c.est_core, c.bp_split, c.unique_counts, c.uniq_sum, c.nnz
                );
            }
            if let Some(od) = out_dir {
                println!("  wrote {} candidates to {}", sum.candidates.len(), od.display());
            }
        }

        Command::RankLns {
            inputs,
            min_m,
            max_m,
            max_subsets,
            pin_leg,
            force_pair,
            sat_threads,
            max_unpinned_prod,
            max_vol,
            augment_ext,
            max_alts_per_subset,
            timeout_s,
            enable_xor,
            bp_runs,
            seed,
            spectrum_only,
            out_dir,
        } => {
            let pin_leg_enum = PinLeg::parse(&pin_leg)?;
            let mut seeds = Vec::with_capacity(inputs.len());
            for raw in &inputs {
                let p = Path::new(raw);
                let name = p
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| raw.clone());
                let sch = F2Scheme4x4::load_auto(p)
                    .with_context(|| format!("failed to load rank-lns seed {raw}"))?;
                seeds.push((name, sch));
            }
            let aug = augment_ext > 0;
            if spectrum_only {
                for (si, (name, sch)) in seeds.iter().enumerate() {
                    if pin_leg_enum == PinLeg::None {
                        let insts = mine_kruskal_subsets(
                            sch,
                            si,
                            min_m,
                            max_m,
                            max_subsets,
                            max_vol,
                            aug,
                            seed ^ ((si as u64 + 1) * 0xBF58_476D_1CE4_E5B9),
                        );
                        let spec = subset_spectrum(&insts);
                        let tight = insts.iter().filter(|i| i.kruskal_slack() <= 0).count();
                        let s1 = insts.iter().filter(|i| i.kruskal_slack() == 1).count();
                        println!(
                            "SPECTRUM {name}: total={} (slack<=0: {tight}, slack==1: {s1}) aug={aug} max_vol={max_vol}",
                            insts.len()
                        );
                        for ((m, d0, d1, d2), cnt) in spec {
                            let slack = (d0 + d1 + d2) as isize - (2 * m) as isize;
                            println!("  m={m} dims=({d0},{d1},{d2}) vol={} slack={slack:+} count={cnt}", d0 * d1 * d2);
                        }
                    } else {
                        let insts = mine_pinned_subsets(
                            sch,
                            si,
                            pin_leg_enum,
                            min_m,
                            max_m,
                            max_subsets,
                            max_unpinned_prod,
                            aug,
                            seed ^ ((si as u64 + 1) * 0xBF58_476D_1CE4_E5B9),
                        );
                        let spec = pinned_subset_spectrum(&insts);
                        let kr = insts.iter().filter(|i| i.is_kruskal).count();
                        println!(
                            "PIN-SPECTRUM {name} (pin={}): total={} (kruskal: {kr}) aug={aug} max_prod={max_unpinned_prod}",
                            pin_leg_enum.as_str(),
                            insts.len()
                        );
                        for ((leg, m, dp, d1, d2), cnt) in spec {
                            let lc = ['u', 'v', 'w'][leg];
                            let r = m - dp;
                            println!("  leg={lc} m={m} d_pin={dp} r={r} unpinned=({d1},{d2}) prod={} count={cnt}", d1 * d2);
                        }
                    }
                }
                return Ok(());
            }
            let src = format!(
                "pin={} m={min_m}..{max_m} aug={} fp={force_pair} st={sat_threads} xor={enable_xor}",
                pin_leg_enum.as_str(),
                usize::from(aug)
            );
            let mut sink = open_sink(
                cli.no_telemetry,
                cli.visualis_spool.as_deref(),
                cli.experiment_id.as_deref(),
                |eid| rank_lns_definition(eid, &format!("F2 Rank-LNS · {src}"), &src),
            )?;
            let stop = AtomicBool::new(false);
            let cfg = RankLnsConfig {
                seeds,
                pin_leg: pin_leg_enum,
                min_m,
                max_m,
                max_subsets,
                max_vol,
                max_unpinned_prod,
                augment_ext: aug,
                force_pair,
                max_alts_per_subset,
                timeout_ms: timeout_s.saturating_mul(1000).max(1),
                threads: cli.threads,
                sat_threads: sat_threads.max(1),
                enable_xor,
                bp_runs,
                seed,
                out_dir: out_dir.clone(),
                telemetry_interval_s: cli.telemetry_interval_s,
            };
            let sum = match run_rank_lns_f2(&cfg, &stop, |p| {
                if a2_stop_requested() {
                    stop.store(true, Ordering::Relaxed);
                }
                let rows: Vec<RankLnsRow> = p
                    .top
                    .iter()
                    .enumerate()
                    .map(|(i, c)| RankLnsRow {
                        cand: format!("new{i:03}"),
                        rank: c.rank,
                        est_core: c.est_core,
                        bp_split: format!("{:?}", c.bp_split),
                        uniq_counts: format!("{:?}", c.unique_counts),
                        uniq_sum: c.uniq_sum,
                        nnz: c.nnz,
                        pairs: c.pairs,
                        from_m: c.from_m,
                    })
                    .collect();
                sink.emit_rank_lns(&RankLnsSample {
                    status: p.status,
                    elapsed_s: p.elapsed_s,
                    subsets_tried: p.subsets_tried,
                    subsets_total: p.subsets_total,
                    sat_hits: p.sat_hits,
                    unsat: p.unsat,
                    timeouts: p.timeouts,
                    unique_r47: p.unique_r47,
                    pairs_unlocked: p.pairs_unlocked,
                    best_est_core: p.best_est_core,
                    top_rows: rows,
                });
            }) {
                Ok(v) => v,
                Err(e) => {
                    sink.finish("failed");
                    return Err(e);
                }
            };
            println!(
                "RANK-LNS pin={} tried={}/{} sat_hits={} unsat={} timeout={} unique_new={} pairs_unlocked={} min_rank={} t={:.2}s VERIFIED",
                pin_leg_enum.as_str(),
                sum.subsets_tried,
                sum.subsets_total,
                sum.sat_hits,
                sum.unsat,
                sum.timeouts,
                sum.unique_new_r47,
                sum.pairs_unlocked,
                sum.min_rank_seen,
                sum.elapsed_s,
            );
            if !sum.buckets.is_empty() {
                println!("  BREAKDOWN (seed, leg, m, r) -> sat/unsat/to avg_ms max_ms:");
                for b in &sum.buckets {
                    let n = (b.sat + b.unsat + b.timeout).max(1) as f64;
                    println!(
                        "    {:24} leg={} m={:2} r={} -> {}/{}/{} avg={:.2}ms max={:.2}ms",
                        b.seed_name,
                        b.leg,
                        b.m,
                        b.r,
                        b.sat,
                        b.unsat,
                        b.timeout,
                        b.total_ms / n,
                        b.max_ms,
                    );
                }
            }
            for (i, c) in sum.candidates.iter().take(15).enumerate() {
                println!(
                    "  new{i:03} rank={} est_core={} bp={:?} uniq={:?} (sum={}) deps3={:?} same_multiset={} nnz={} pairs={} from_m={} src={}",
                    c.rank, c.est_core, c.bp_split, c.unique_counts, c.uniq_sum, c.deps3, c.same_multiset_as_seed, c.nnz, c.pairs, c.from_m, c.label
                );
            }
            if let Some(od) = out_dir {
                println!("  wrote {} new schemes to {}", sum.candidates.len(), od.display());
            }
        }

        Command::CatalogScan {
            inputs,
            only_rank,
            excludes,
            top_k,
            bucket_deps3,
            bucket_balanced,
            bucket_low_uniq,
            bucket_rref_bp,
            rref_bp_all,
            export_colmajor_txt,
            out_dir,
        } => {
            let mut exclude_schemes = Vec::with_capacity(excludes.len());
            for raw in &excludes {
                let sch = F2Scheme4x4::load_auto(Path::new(raw))
                    .with_context(|| format!("failed to load exclude scheme {raw}"))?;
                exclude_schemes.push(sch);
            }
            let src = format!("{} file(s)", inputs.len());
            let mut sink = open_sink(
                cli.no_telemetry,
                cli.visualis_spool.as_deref(),
                cli.experiment_id.as_deref(),
                |eid| {
                    subcommand_definition(
                        eid,
                        &format!("catalog-scan F2 · {src}"),
                        "catalog-scan",
                        "Max sum(deps3)",
                        "Verified",
                        &src,
                    )
                },
            )?;
            let cfg = CatalogScanConfig {
                top_k,
                bucket_deps3,
                bucket_balanced,
                bucket_low_uniq,
                bucket_rref_bp,
                threads: cli.threads,
                out_dir: out_dir.clone(),
                compute_rref_bp_all: rref_bp_all,
                export_colmajor_txt,
            };
            let sum = match scan_catalog_files(&inputs, only_rank, &exclude_schemes, &cfg) {
                Ok(v) => v,
                Err(e) => {
                    sink.finish("failed");
                    return Err(e);
                }
            };
            let ori = sum.orientation.unwrap();
            println!(
                "CATALOG-SCAN shape={:?} raw_rank={} verified={}/{} failed={} ori=perm{:?}/tr{:?} t={:.2}s",
                sum.input_shape,
                sum.raw_rank,
                sum.verified_schemes,
                sum.total_schemes,
                sum.failed_schemes,
                ori.perm,
                ori.tr,
                sum.elapsed_s,
            );
            println!(
                "  RANKS {:?}  deps3_sum=[{}..{}]  max_leg_deps3={}  min_uniq_sum={}  max_pairs_sum={}  schemes_with_pairs={}",
                sum.rank_hist,
                sum.min_sum_deps3,
                sum.max_sum_deps3,
                sum.max_leg_deps3,
                sum.min_sum_uniq,
                sum.max_sum_pairs,
                sum.schemes_with_pairs,
            );
            for (i, e) in sum.selected.iter().take(20).enumerate() {
                println!(
                    "  cat{i:03} idx={:<5} r={} deps3={:?} (sum={} min={}) uniq={:?} (sum={}) pairs={:?} rref_bp={:?} ({}) nnz={} [{}]",
                    e.orig_idx,
                    e.rank,
                    e.deps3,
                    e.sum_deps3,
                    e.min_deps3,
                    e.uniq,
                    e.sum_uniq,
                    e.pairs,
                    e.rref_bp,
                    e.rref_bp_sum,
                    e.nnz,
                    e.reason,
                );
            }
            if let Some(od) = out_dir {
                println!("  wrote {} selected schemes to {}", sum.selected.len(), od.display());
            }
            sink.emit_subcommand(&SubcommandSample {
                status: "completed",
                elapsed_s: sum.elapsed_s,
                subcommand: "catalog-scan",
                phase: "verified".into(),
                step_idx: 1,
                steps_total: 1,
                primary_label: "Max sum(deps3)",
                primary_metric: sum.max_sum_deps3,
                secondary_label: "Verified",
                secondary_metric: sum.verified_schemes,
                verified: sum.failed_schemes == 0,
                metrics: vec![
                    ("total".into(), sum.total_schemes),
                    ("failed".into(), sum.failed_schemes),
                    ("max_leg_deps3".into(), sum.max_leg_deps3),
                    ("min_uniq_sum".into(), sum.min_sum_uniq),
                    ("pairs_schemes".into(), sum.schemes_with_pairs),
                ],
            });
        }

        Command::ExportNpy {
            input,
            dims,
            ring,
            indices,
            name,
            out_dir,
        } => {
            let (m, k, n) = parse_dims_triple(&dims)?;
            let rk = RingKind::parse(&ring)?;
            let idxs: Vec<usize> = match indices {
                Some(s) if !s.trim().is_empty() => s
                    .split(',')
                    .map(|tok| tok.trim().parse::<usize>().context("invalid index in --indices"))
                    .collect::<Result<Vec<_>>>()?,
                _ => Vec::new(),
            };
            let raws = extract_raw_triples_from_npy(&input, &idxs)?;
            for raw in &raws {
                let exp = orient_and_verify_triple(raw, m, k, n, rk)?;
                let stem = if raws.len() == 1 && idxs.is_empty() {
                    name.clone()
                } else {
                    format!("{name}_{}", raw.label)
                };
                write_verified_export(&exp, &out_dir, &stem)?;
                if rk == RingKind::F2 {
                    println!(
                        "EXPORT-NPY {stem} <{m},{k},{n}:{}> ring=F2 order={:?} nnz={} pairs={:?} deps3={:?} (sum={}) BRENT=OK",
                        exp.rank,
                        exp.c_order,
                        exp.nnz,
                        exp.pairs,
                        exp.deps3,
                        exp.deps3.iter().sum::<usize>()
                    );
                } else {
                    println!(
                        "EXPORT-NPY {stem} <{m},{k},{n}:{}> ring={rk} order={:?} nnz={} BRENT=OK",
                        exp.rank, exp.c_order, exp.nnz
                    );
                }
            }
        }

        Command::ImportJson {
            input,
            ring,
            out_dir,
            emit_scheme_txt,
        } => {
            let rk = RingKind::parse(&ring)?;
            let exps = import_json_path(&input, rk, &out_dir, emit_scheme_txt)?;
            for exp in &exps {
                println!(
                    "IMPORT-JSON {} <{},{},{}:{}> ring={rk} order={:?} nnz={} pairs={:?} (sum={}) deps3={:?} (sum={}) BRENT=OK",
                    exp.label,
                    exp.m,
                    exp.k,
                    exp.n,
                    exp.rank,
                    exp.c_order,
                    exp.nnz,
                    exp.pairs,
                    exp.pairs.iter().sum::<usize>(),
                    exp.deps3,
                    exp.deps3.iter().sum::<usize>()
                );
            }
            println!("IMPORT-JSON-TOTAL {} verified", exps.len());
        }

        Command::ScanF2Dir {
            dir,
            dims,
            max_rank,
            top_k,
            out_dir,
            orient_max_p,
        } => {
            let (m, k, n) = parse_dims_triple(&dims)?;
            let sum = scan_f2_scheme_txt_dirs_opts(&dir, m, k, n, max_rank, top_k, out_dir.as_deref(), orient_max_p)?;
            println!(
                "SCAN-F2-DIR <{m},{k},{n}> files={} verified={} invalid={} unique_schemes={} unique_orbits={} min_rank={}",
                sum.files_seen,
                sum.verified,
                sum.invalid,
                sum.unique_schemes,
                sum.unique_orbits,
                sum.min_rank
            );
            for (i, s) in sum.exported.iter().enumerate() {
                println!(
                    "  orb{:03} rank={} nnz={} pairs={:?} (sum={}) deps3={:?} (sum={}) order={:?} label={}",
                    i,
                    s.rank,
                    s.nnz,
                    s.pairs,
                    s.pairs.iter().sum::<usize>(),
                    s.deps3,
                    s.deps3.iter().sum::<usize>(),
                    s.c_order,
                    s.label
                );
            }
        }

        Command::SignAbsorb {
            bundle_dir,
            out_dir,
            dims,
            opt_fallback,
            opt_trials,
            seed,
        } => {
            let dims_t = parse_dims_triple(&dims)?;
            let sum = run_sign_absorb_q(&SignAbsorbConfig {
                bundle_dir,
                out_dir: out_dir.clone(),
                dims: dims_t,
                opt_fallback,
                threads: cli.threads,
                opt_trials,
                seed,
            })?;
            println!(
                "SIGN-ABSORB CORE {} -> {} (add={}->{}, uneg={}->{}) CoB {} -> {} (uneg={}->{}) ONE_SHOT {} -> {} moves={} opt_hits={} BRENT Q {}/{} OK",
                sum.before_core,
                sum.after_core,
                sum.before_core_adds,
                sum.after_core_adds,
                sum.before_core_uneg,
                sum.after_core_uneg,
                sum.before_cob,
                sum.after_cob,
                sum.before_cob_uneg,
                sum.after_cob_uneg,
                sum.before_one_shot(),
                sum.after_one_shot(),
                sum.moves_accepted,
                sum.opt_fallback_hits,
                sum.brent_ok,
                sum.brent_total,
            );
        }
    }
    Ok(())
}

fn to_telemetry_buckets(v: &[QRemBucketStat]) -> Vec<SatLnsQRemBucket> {
    v.iter()
        .map(|b| SatLnsQRemBucket {
            q_rem: b.q_rem,
            unsat: b.unsat,
            timeout: b.timeout,
            sat: b.sat,
        })
        .collect()
}

fn format_qrem_breakdown(v: &[QRemBucketStat]) -> String {
    let mut s = String::new();
    for b in v {
        s.push_str(&format!(" q{}:{}/{}/{}", b.q_rem, b.sat, b.unsat, b.timeout));
    }
    s
}

fn format_helpers_breakdown(v: &[HelperBucketStat]) -> String {
    let mut s = String::new();
    for b in v {
        s.push_str(&format!(" {}:{}/{}/{}", b.label(), b.sat, b.unsat, b.timeout));
    }
    s
}

fn find_bundle_factor(dir: &Path, suffix: &str) -> Result<(PathBuf, PathBuf)> {
    let target_sms = format!("{suffix}.sms");
    let mut matches = Vec::new();
    for entry in fs::read_dir(dir).with_context(|| format!("failed to read {}", dir.display()))? {
        let p = entry?.path();
        if let Some(name) = p.file_name().and_then(|s| s.to_str())
            && name.ends_with(&target_sms)
        {
            let slp = p.with_extension("slp");
            if slp.is_file() {
                matches.push((p, slp));
            }
        }
    }
    matches.sort();
    matches
        .into_iter()
        .next()
        .with_context(|| format!("missing factor pair *{suffix}.{{sms,slp}} in {}", dir.display()))
}

#[allow(clippy::too_many_arguments)]
fn run_sat_lns_candidates(
    candidates_prefix: &Path,
    leg: CobF2Leg,
    out_prefix: Option<&Path>,
    sat_backend: SatBackendKind,
    force_transpose: bool,
    grind: bool,
    min_q_rem: usize,
    max_q_rem: usize,
    max_windows: usize,
    timeout_ms: u64,
    threads: usize,
    sat_threads: usize,
    max_helpers: Option<usize>,
    enable_xor: bool,
    solver_bin: &Path,
    tmp_dir: &Path,
    telemetry_interval_s: f64,
    pin: PinMode,
    stop: &AtomicBool,
    sink: &mut dyn TelemetrySink,
) -> Result<bool> {
    let t0 = Instant::now();
    let leg_lbl = leg.label();
    let is_p = leg == CobF2Leg::P;
    let base = candidates_prefix.to_string_lossy();
    let mut cands: Vec<(usize, PathBuf, PathBuf, PathBuf, PathBuf)> = Vec::new();
    for idx in 0..1024usize {
        let alt_sms = PathBuf::from(format!("{base}_top{idx}_ALT_{leg_lbl}.sms"));
        let alt_slp = PathBuf::from(format!("{base}_top{idx}_ALT_{leg_lbl}.slp"));
        let cob_sms = PathBuf::from(format!("{base}_top{idx}_CoB_{leg_lbl}.sms"));
        let cob_slp = PathBuf::from(format!("{base}_top{idx}_CoB_{leg_lbl}.slp"));
        if alt_sms.is_file() && alt_slp.is_file() && cob_sms.is_file() && cob_slp.is_file() {
            cands.push((idx, alt_sms, alt_slp, cob_sms, cob_slp));
        } else {
            break;
        }
    }
    if cands.is_empty() {
        bail!("no candidate sets found matching {base}_top{{i}}_{{ALT,CoB}}_{leg_lbl}.{{sms,slp}}");
    }

    let mut best: Option<(usize, usize, usize, SmsMatrix, String, SmsMatrix, String)> = None;
    let mut interrupted = false;
    let n_cands = cands.len();

    for (ci, (idx, alt_sms, alt_slp, cob_sms, cob_slp)) in cands.into_iter().enumerate() {
        let alt_mat = SmsMatrix::from_file(&alt_sms)?;
        let alt_text = fs::read_to_string(&alt_slp)?;
        let cob_mat = SmsMatrix::from_file(&cob_sms)?;
        let cob_text = fs::read_to_string(&cob_slp)?;
        let cob_st = verify_slp_text(&cob_text, &cob_mat, RingKind::F2)?;
        let use_t = is_p || (force_transpose && alt_mat.rows < alt_mat.cols);

        let cfg = SatLnsConfig {
            sat_backend,
            transpose: use_t,
            grind,
            target_q: None,
            min_q_rem,
            max_q_rem,
            max_windows,
            timeout_ms,
            threads,
            sat_threads,
            max_helpers,
            enable_xor,
            solver_bin: solver_bin.to_path_buf(),
            tmp_dir: tmp_dir.to_path_buf(),
            dump_cnfs: None,
            telemetry_interval_s,
        };
        let summary = run_sat_lns_f2(&alt_mat, &alt_text, &cfg, stop, |p| {
            if a2_stop_requested() {
                stop.store(true, Ordering::Relaxed);
            }
            let st = if ci + 1 < n_cands && p.status == "completed" {
                "running"
            } else {
                p.status
            };
            sink.emit_sat_lns(&SatLnsSample {
                status: st,
                elapsed_s: t0.elapsed().as_secs_f64(),
                pass_idx: ci + 1,
                initial_q: p.initial_q,
                best_q: p.best_q,
                target_q: p.target_q,
                windows_done: p.windows_done,
                windows_total: p.windows_total,
                unsat: p.unsat,
                timeout: p.timeout,
                per_q_rem: to_telemetry_buckets(&p.per_q_rem),
                factor: format!("top{idx}_{leg_lbl}"),
                transposed: use_t,
                verified: p.verified,
            });
        })?;
        println!(
            "  CAND top{idx} {leg_lbl}: ALT {} -> {} (work {}->{}) CoB={} (done={}, unsat={}, to={}, t={:.2}s) [helpers:{}] VERIFIED",
            summary.initial_out_q,
            summary.best_out_q,
            summary.initial_work_q,
            summary.best_work_q,
            cob_st.total(),
            summary.windows_done,
            summary.unsat,
            summary.timeout,
            summary.elapsed_s,
            format_helpers_breakdown(&summary.per_helpers),
        );
        let key = (summary.best_out_q, cob_st.total());
        if best.as_ref().is_none_or(|b| key < (b.1, b.2)) {
            best = Some((idx, summary.best_out_q, cob_st.total(), alt_mat, summary.verified_slp, cob_mat, cob_text));
        }
        if summary.interrupted {
            interrupted = true;
            break;
        }
    }

    let (best_idx, best_alt_q, orig_cob_q, alt_mat, best_alt_slp, cob_mat, mut best_cob_slp) =
        best.context("no valid candidate processed")?;
    // Polish the winning candidate's CoB with BP (keep strictly if shorter and verified).
    let mut best_cob_q = orig_cob_q;
    let bp_cfg = BpConfig { runs: 64, slack: 1, prob: 0.4, seed: 42, threads, pin };
    let (pol_circ, _) = synthesize_f2_matrix(&cob_mat, &bp_cfg);
    let pol_slp = pol_circ.to_slp_string_compact(true);
    if let Ok(pol_st) = verify_slp_text(&pol_slp, &cob_mat, RingKind::F2)
        && pol_st.total() < best_cob_q
    {
        best_cob_q = pol_st.total();
        best_cob_slp = pol_slp;
    }

    // Re-verify factorization and SLPs strictly before writing.
    verify_slp_text(&best_alt_slp, &alt_mat, RingKind::F2)?;
    verify_slp_text(&best_cob_slp, &cob_mat, RingKind::F2)?;
    let target = if is_p {
        recta_core::cob_f2::matmul_f2_u64(
            &cob_mat.to_f2_rows()?,
            &alt_mat.to_f2_rows()?,
            cob_mat.cols,
        )
    } else {
        recta_core::cob_f2::matmul_f2_u64(
            &alt_mat.to_f2_rows()?,
            &cob_mat.to_f2_rows()?,
            alt_mat.cols,
        )
    };
    verify_cob_factorization_f2(
        &alt_mat.to_f2_rows()?,
        alt_mat.cols,
        &cob_mat.to_f2_rows()?,
        cob_mat.cols,
        &target,
        is_p,
    )?;

    if let Some(op) = out_prefix {
        let obase = op.to_string_lossy();
        alt_mat.write_sms(Path::new(&format!("{obase}_ALT_{leg_lbl}.sms")))?;
        cob_mat.write_sms(Path::new(&format!("{obase}_CoB_{leg_lbl}.sms")))?;
        write_atomic_text(Path::new(&format!("{obase}_ALT_{leg_lbl}.slp")), &best_alt_slp)?;
        write_atomic_text(Path::new(&format!("{obase}_CoB_{leg_lbl}.slp")), &best_cob_slp)?;
    }
    println!(
        "SAT-LNS-CANDIDATES {leg_lbl} winner=top{best_idx} ALT={best_alt_q} CoB={best_cob_q} (orig_cob={orig_cob_q}) ONE_SHOT={} t={:.2}s VERIFIED",
        best_alt_q + best_cob_q,
        t0.elapsed().as_secs_f64()
    );
    Ok(interrupted)
}

#[allow(clippy::too_many_arguments)]
fn run_sat_lns_bundle(
    bundle_dir: &Path,
    out_dir: Option<&Path>,
    sat_backend: SatBackendKind,
    force_transpose: bool,
    grind: bool,
    min_q_rem: usize,
    max_q_rem: usize,
    max_windows: usize,
    timeout_ms: u64,
    threads: usize,
    sat_threads: usize,
    max_helpers: Option<usize>,
    enable_xor: bool,
    solver_bin: &Path,
    tmp_dir: &Path,
    telemetry_interval_s: f64,
    stop: &AtomicBool,
    sink: &mut dyn TelemetrySink,
) -> Result<bool> {
    let t0 = Instant::now();
    let factors = ["ALT_L", "ALT_R", "ALT_P", "CoB_L", "CoB_R", "CoB_P"];
    let mut counts: [usize; 6] = [0; 6];
    let mut rank = 0usize;
    let mut m_out = 0usize;
    let mut interrupted = false;
    if let Some(od) = out_dir {
        fs::create_dir_all(od)?;
    }

    for (idx, suffix) in factors.iter().enumerate() {
        let (sms_path, slp_path) = find_bundle_factor(bundle_dir, suffix)?;
        let mat = SmsMatrix::from_file(&sms_path)?;
        let slp_text = fs::read_to_string(&slp_path)?;
        if *suffix == "ALT_L" {
            rank = mat.rows;
        }
        if *suffix == "CoB_P" {
            m_out = mat.rows;
        }
        let use_t = (*suffix == "ALT_P" && mat.rows < mat.cols)
            || (force_transpose && mat.rows < mat.cols);
        let cfg = SatLnsConfig {
            sat_backend,
            transpose: use_t,
            grind,
            target_q: None,
            min_q_rem,
            max_q_rem,
            max_windows,
            timeout_ms,
            threads,
            sat_threads,
            max_helpers,
            enable_xor,
            solver_bin: solver_bin.to_path_buf(),
            tmp_dir: tmp_dir.to_path_buf(),
            dump_cnfs: None,
            telemetry_interval_s,
        };
        let summary = run_sat_lns_f2(&mat, &slp_text, &cfg, stop, |p| {
            if a2_stop_requested() {
                stop.store(true, Ordering::Relaxed);
            }
            let st = if idx + 1 < factors.len() && p.status == "completed" {
                "running"
            } else {
                p.status
            };
            sink.emit_sat_lns(&SatLnsSample {
                status: st,
                elapsed_s: t0.elapsed().as_secs_f64(),
                pass_idx: idx + 1,
                initial_q: p.initial_q,
                best_q: p.best_q,
                target_q: p.target_q,
                windows_done: p.windows_done,
                windows_total: p.windows_total,
                unsat: p.unsat,
                timeout: p.timeout,
                per_q_rem: to_telemetry_buckets(&p.per_q_rem),
                factor: (*suffix).to_string(),
                transposed: use_t,
                verified: p.verified,
            });
        })?;
        counts[idx] = summary.best_out_q;
        if let Some(od) = out_dir {
            let dest = od.join(slp_path.file_name().unwrap());
            write_atomic_text(&dest, &summary.verified_slp)?;
        }
        println!(
            "  {suffix}: {} -> {} (work {}->{}, t={:.2}s, done={}, unsat={}, to={}) VERIFIED",
            summary.initial_out_q,
            summary.best_out_q,
            summary.initial_work_q,
            summary.best_work_q,
            summary.elapsed_s,
            summary.windows_done,
            summary.unsat,
            summary.timeout,
        );
        if summary.interrupted {
            interrupted = true;
            break;
        }
    }

    let core = counts[0] + counts[1] + counts[2];
    let cob = counts[3] + counts[4] + counts[5];
    let one_shot = core + cob;
    let (cn, cd, cf) = exact_leading_constant(&[(core, rank.saturating_sub(m_out))]);
    println!(
        "SAT-LNS-BUNDLE CORE={core} (L={} R={} P={}) CoB={cob} (L={} R={} P={}) ONE_SHOT={one_shot} C={cn}/{cd} ({cf:.6}) t={:.2}s VERIFIED",
        counts[0], counts[1], counts[2], counts[3], counts[4], counts[5], t0.elapsed().as_secs_f64()
    );
    Ok(interrupted)
}

fn median_f64(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn run_bench(
    data_dir: &Path,
    repeats: usize,
    trials: usize,
    threads: usize,
    pin: PinMode,
    backend_name: &str,
    as_json: bool,
    sink: &mut dyn TelemetrySink,
    t0: Instant,
) -> Result<()> {
    let cases: &[(&str, &[&str], RingKind)] = &[
        ("47_166_L", &["4x4x4_47_mod_2_166_L.sms"], RingKind::F2),
        ("47_166_R", &["4x4x4_47_mod_2_166_R.sms"], RingKind::F2),
        ("48_201_L", &["4x4x4_48_201_L.sms"], RingKind::ZHalf),
        ("48_203_16CoB_L", &["4x4x4_48_203-16CoB_L.sms"], RingKind::ZHalf),
        ("48_203_16CoB_R", &["4x4x4_48_203-16CoB_R.sms"], RingKind::ZHalf),
        ("48_203_d18_CoB_L", &["48_203-d18-CoB_L.sms", "4x4x4_48_203-d18-CoB_L.sms"], RingKind::ZHalf),
        ("49_156_L", &["4x4x4_49_156_L.sms"], RingKind::Z),
        ("Toom4_P", &["3o3o6_Toom4_P.sms"], RingKind::Q),
    ];
    let mut rows = Vec::new();
    for &(name, fnames, rk) in cases {
        let Some(p) = fnames.iter().map(|f| data_dir.join(f)).find(|p| p.exists()) else {
            continue;
        };
        let mat = SmsMatrix::from_file(&p)?;
        let mut times = Vec::with_capacity(repeats);
        let mut last_st = recta_core::format::SlpStats::default();
        for _ in 0..repeats {
            let t0 = Instant::now();
            let (slp, st) = if rk == RingKind::F2 {
                let cfg = BpConfig { runs: trials, slack: 1, prob: 0.4, seed: 42, threads, pin };
                let (c, _) = synthesize_f2_matrix(&mat, &cfg);
                let txt = c.to_slp_string_compact(true);
                let st = verify_slp_text(&txt, &mat, rk)?;
                (txt, st)
            } else {
                let cfg = OptQConfig { trials, phase_rotate: 0, threads, seed: 42, allow_row_sign: false, hoist_scales: true, pin };
                let c = synthesize_matrix(&mat, rk, &cfg)?;
                let txt = c.to_slp_string(true);
                let st = verify_slp_text(&txt, &mat, rk)?;
                (txt, st)
            };
            let _ = slp;
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
            last_st = st;
        }
        let med_ms = median_f64(times);
        rows.push(serde_json::json!({
            "case": name, "ring": rk.label(), "shape": format!("{}x{}", mat.rows, mat.cols),
            "median_ms": med_ms, "add_sub": last_st.add_sub, "shifts": last_st.shifts,
            "scalings": last_st.scalings, "unary_neg": last_st.unary_neg, "total": last_st.total(),
        }));
        sink.emit_subcommand(&SubcommandSample {
            status: "running",
            elapsed_s: t0.elapsed().as_secs_f64(),
            subcommand: "bench",
            phase: name.to_string(),
            step_idx: rows.len(),
            steps_total: cases.len(),
            primary_label: "Cases done",
            primary_metric: rows.len(),
            secondary_label: "Total ops",
            secondary_metric: last_st.total(),
            metrics: rows
                .iter()
                .filter_map(|r| {
                    Some((
                        r["case"].as_str()?.to_string(),
                        r["total"].as_u64().or_else(|| r["core"].as_u64()).or_else(|| r["q"].as_u64()).unwrap_or(0) as usize,
                    ))
                })
                .collect(),
            verified: true,
        });
        if !as_json {
            println!(
                "{name:<16} {rk:<6} {:>6} | {med_ms:>7.2}ms | add={:<3} sh={:<2} sc={:<2} uneg={:<2} tot={}",
                format!("{}x{}", mat.rows, mat.cols),
                last_st.add_sub, last_st.shifts, last_st.scalings, last_st.unary_neg, last_st.total()
            );
        }
    }
    // Also benchmark F2 CoB d=16 throughput if 47_166 triple is present.
    let pfx = data_dir.join("4x4x4_47_mod_2_166");
    if data_dir.join("4x4x4_47_mod_2_166_L.sms").exists() {
        let mut times = Vec::with_capacity(repeats);
        let mut last_core = 0usize;
        let mut last_cob = 0usize;
        let mut last_evals = 0usize;
        let stop = AtomicBool::new(false);
        for _ in 0..repeats {
            let cfg = CobF2Config {
                prefix: pfx.clone(), dims: None, d: 16, leg: CobF2Leg::All, top_k: 1,
                restarts: 64, swaps: 200, bp_runs: 16,
                threads, seed: 42, time_budget_s: 0.0, telemetry_interval_s: 30.0,
                out_prefix: None, pin,
            };
            let s = run_cob_f2(&cfg, &stop, |_| {})?;
            times.push(s.elapsed_s * 1000.0);
            last_core = s.core_total();
            last_cob = s.cob_total();
            last_evals = s.bases_evaluated;
        }
        let med_ms = median_f64(times);
        rows.push(serde_json::json!({
            "case": "cob_f2_47_d16", "ring": "F2", "shape": "4x4:47",
            "median_ms": med_ms, "core": last_core, "cob": last_cob,
            "bases_evaluated": last_evals,
            "bases_per_s": last_evals as f64 / (med_ms / 1000.0).max(1e-6),
        }));
        if !as_json {
            println!(
                "{:<16} {:<6} {:>6} | {med_ms:>7.2}ms | core={last_core} cob={last_cob} evals={last_evals} ({:.0} bases/s)",
                "cob_f2_47_d16", "F2", "4x4:47",
                last_evals as f64 / (med_ms / 1000.0).max(1e-6),
            );
        }
    }
    // Also benchmark Ambient-BP Z[1/2] throughput if 48_203_L and 48_203-16CoB_L are present.
    let m48 = data_dir.join("4x4x4_48_203_L.sms");
    let c48 = data_dir.join("4x4x4_48_203-16CoB_L.sms");
    if m48.exists() && c48.exists() {
        let mut times = Vec::with_capacity(repeats);
        let mut last_q = 0usize;
        let stop = AtomicBool::new(false);
        let amb_trials = 200usize;
        for _ in 0..repeats {
            let cfg = CobQConfig {
                matrix_path: m48.clone(),
                transpose: false,
                cob_init_path: Some(c48.clone()),
                fixed_cob: true,
                d: 16,
                eval_only: true,
                trials: amb_trials,
                time_budget_s: 30,
                threads,
                seed: 42,
                bp_mode: false,
                ambient: true,
                out_prefix: None,
                pin,
            };
            let s = run_cob_q(&cfg, &stop, |_| {})?;
            times.push(s.elapsed_s * 1000.0);
            last_q = s.best_q;
        }
        let med_ms = median_f64(times);
        let eps = amb_trials as f64 / (med_ms / 1000.0).max(1e-6);
        rows.push(serde_json::json!({
            "case": "ambient_48_d16", "ring": "Z[1/2]", "shape": "48x16",
            "median_ms": med_ms, "q": last_q, "evals": amb_trials, "evals_per_s": eps,
        }));
        if !as_json {
            println!(
                "{:<16} {:<6} {:>6} | {med_ms:>7.2}ms | q={last_q} evals={amb_trials} ({eps:.0} evals/s)",
                "ambient_48_d16", "Z[1/2]", "48x16",
            );
        }
    }
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "backend": backend_name, "threads": threads, "pin": pin.to_string(),
                "trials": trials, "repeats": repeats, "results": rows
            }))?
        );
    }
    sink.emit_subcommand(&SubcommandSample {
        status: "completed",
        elapsed_s: t0.elapsed().as_secs_f64(),
        subcommand: "bench",
        phase: "completed".into(),
        step_idx: rows.len(),
        steps_total: rows.len(),
        primary_label: "Cases done",
        primary_metric: rows.len(),
        secondary_label: "Total ops",
        secondary_metric: rows
            .last()
            .and_then(|r| r["total"].as_u64().or_else(|| r["core"].as_u64()).or_else(|| r["q"].as_u64()))
            .unwrap_or(0) as usize,
        metrics: rows
            .iter()
            .filter_map(|r| {
                Some((
                    r["case"].as_str()?.to_string(),
                    r["total"].as_u64().or_else(|| r["core"].as_u64()).or_else(|| r["q"].as_u64()).unwrap_or(0) as usize,
                ))
            })
            .collect(),
        verified: true,
    });
    Ok(())
}
