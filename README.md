# recta

A standalone, single-binary, pure-Rust successor to **PLinOpt** for exact linear straight-line program (SLP) synthesis, alternative-basis (`CoB`) optimization, Tellegen transposition, register compaction, and deterministic verification.

- **Zero C++ algebra stacks** (no Givaro / FFLAS-FFPACK / LinBox) and **zero Python runtime dependencies**.
- **Exact deterministic arithmetic** over `F_2`, `F_p`, `Z`, `Z[1/2]`, and general `Q` (including non-dyadic denominators such as `1/3`, `1/6` from Toom-Cook / Winograd schemes).
- **Runtime-dispatched AMD Zen 4 AVX-512 kernels** (`avx512f`, `avx512bw`, `avx512vl`, `avx512vbmi`, `avx512bitalg`, `avx512vpopcntdq`) with exact portable fallbacks and Linux CCD/physical-core affinity pinning.
- **PLinOpt-compatible `.sms` and `.slp` formats** (variable-first scaling syntax `src*k`, verified directly against PLinOpt `SLPchecker`).
- **Modular Visualis v1 telemetry** (`--no-telemetry` or operator-configured `VISUALIS_SPOOL`, atomic non-clobbering publication, zero networking).

## Workspace Layout

| Crate | Responsibility |
| :--- | :--- |
| `crates/recta-core` | Pure-Rust exact algebra (`BigUint`/`BigRat`/`SmallRat`), `.sms`/`.slp` parser & verifier, generalized `Circuit` IR, Tellegen transposition, peephole/cancellation & internal shift hoisting, zero-`uneg` sign elimination, register compaction, `F_2` BP, signed GI + signed BP, Ambient BP, `CoB` search, exact reverse-peeling builders, Zen 4 AVX-512 kernels, topology pinning, and `SearchBackend` trait seam. |
| `crates/recta-telemetry` | Decoupled `TelemetrySink` trait + native Visualis protocol v1 sink (`definitions/00000001.json`, ECharts 6.1.0, `fsync` + `renameat2(RENAME_NOREPLACE)`, `.a2/stop` support). |
| `crates/recta-cli` | Single user-facing binary `recta` (`info`, `opt`, `cob`, `cob-exact`, `cob-iso`, `transpose`, `compact`, `verify`, `bench`). |

## Build

```bash
cargo build --release
```

The workspace configures explicit profiles (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`, `strip = "symbols"`), producing a **`2.3 MB`** standalone binary.

## CLI Usage

```bash
# Inspect detected CPU features, AVX-512 flags, and L3 cache complexes
recta info

# Synthesize and exactly verify an SLP over F_2, F_p, Z, Z[1/2], or Q
recta opt matrix.sms --ring zhalf --trials 200 --threads 8 --pin ccd1 --out matrix.slp
recta opt matrix_f2.sms --ring f2 --trials 100 --out matrix_f2.slp

# Interleave rational synthesis phases in 1000-trial batches (0 = sequential)
recta opt matrix.sms --trials 100000 --phase-rotate 1000 --threads 8 --out matrix.slp

# Alternative-basis (CoB) search over F_2 (square d=16 or rectangular d=17..=32) or Q/Z[1/2]
recta cob --prefix path/to/4x4x4_47 --ring f2 --d 16 --restarts 512 --threads 8 --pin ccd1
recta cob --matrix M.sms --ring zhalf --d 16 --ambient --cob-init CoB.sms --eval-only --bp-runs 200

# Exact reverse-peeling triangle-DAG builder (F_2 or Z)
recta cob-exact path/to/4x4x4_47 --ring f2 --trials 64 --bp-runs 32
recta cob-exact path/to/4x4x4_48.scheme --ring z --peel-p --trials 64 --bp-runs 32

# Exact Tellegen transposition across all supported rings
recta transpose matrix.slp --matrix matrix.sms --ring zhalf --out matrix_T.slp

# Peephole rewriting, zero-uneg sign elimination, and live-variable register compaction
recta compact matrix.slp --matrix matrix.sms --ring zhalf --out matrix_compact.slp

# Exact verification (single SLP or full Brent triple)
recta verify matrix.sms matrix.slp --ring zhalf
recta verify path/to/4x4x4_47 --triple --ring f2

# Reproducible release benchmark suite
recta bench /path/to/data --repeats 5 --trials 100
```

### Hardware & Backend Flags

- `--backend auto|avx512|portable` — defaults to `auto` (selects Zen 4 AVX-512 at runtime when all required flags are present, otherwise portable Rust).
- `--pin off|physical|ccd0|ccd1` — Linux sysfs L3 cache affinity pinning. On dual-CCD Ryzen 9 7950X3D systems, L2-resident workloads (`< 1 MiB/thread`) run ~12% faster on high-clock `ccd1` (up to 8 threads) or `physical` cores without SMT contention; larger working sets can target `ccd0` (96 MiB 3D V-Cache).
- `--threads N` — worker thread count.

## Supported Rings & Fast-Path Bounds

| Mode / Kernel | Bounds | Automatic Fallback |
| :--- | :--- | :--- |
| `F_2` exact BP distance table (`BpScratch`) | `cols <= 16` (`64 KiB` exact `dist` table + `[u64; 1024]` bitmap) | `cols > 16` uses portable wide greedy-XOR synthesis (`greedy_xor_f2_wide`). |
| `F_2` CoB search (`cob_f2`) | Square `d = 16`, rectangular `d = 17..=32` (`basis_mask: u64`) | Reports explicit bounds error if exceeded. |
| Signed BP (`synth_q`) compact kernel | `cols <= 16` (`[i16; 16]`, 32 B) or `cols <= 32` (`[i16; 32]`, 64 B), `|v| <= 4096` | Seamlessly falls back to general `Vec<i64>` solver on overflow or `cols > 32`. |
| Ambient BP (`synth_ambient`) compact kernel | `cols <= 16` (`[i16; 16]`) or `cols <= 32` (`[i16; 32]`), `|v| <= 4096` | Seamlessly falls back to `[i64; 32]` path on overflow; rejects `cols > 32` explicitly. |
| `F_p`, `Z`, `Z[1/2]`, `Q` exact verification | Arbitrary dimensions & precision (`BigUint` / `BigRat`) | Exact AST evaluation of emitted `.slp` text; zero rounding. |

## Visualis Telemetry

Telemetry is disabled with `--no-telemetry` or when no spool directory is configured. To enable local atomic Visualis v1 telemetry:

```bash
export VISUALIS_SPOOL=/path/to/spool
recta cob --prefix path/to/4x4x4_47 --ring f2 --d 16 --experiment-id my-run
```

Or pass `--visualis-spool /path/to/spool --experiment-id my-run`. Publications write immutable `definitions/00000001.json` (ECharts 6.1.0 with `datasetIndex`/`encode`) and per-sample JSON files via non-JSON temp file + `fsync` (file and directory) + `renameat2(RENAME_NOREPLACE)`, with normalized statuses (`running`, `completed`, `failed`, `interrupted`).

## Benchmarks

See [square-basis search results](results/RESEARCH.md) for verified bundles, the `basis_exchange` Rust example, joint sign elimination and exact h4–h6 window probes.

See [BENCHMARKS.md](BENCHMARKS.md) for full Phase 0–3 results comparing `recta` (Zen 4 AVX-512), `recta` (portable), original ATS Rust, and native C++ PLinOpt on an AMD Ryzen 9 7950X3D.

## License

See [LICENSE](LICENSE).
