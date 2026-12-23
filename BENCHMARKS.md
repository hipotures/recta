# Benchmarks (`recta`)

All benchmarks are executed strictly on `--release` builds (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`, `strip = "symbols"`), reporting multi-run medians.

Reference host: **AMD Ryzen 9 7950X3D** (16 physical cores / 32 threads; CCD0: 96 MiB 3D V-Cache L3, CPUs `0-7`; CCD1: 32 MiB L3, CPUs `8-15`; full Zen 4 AVX-512: `avx512f/bw/vl/vbmi/bitalg/vpopcntdq`).

## Reference Baselines (Phase 0)

Reference comparison tools (read-only, never committed to this repo):
- **PLinOpt C++** (`optimizer -O 100 -s 42`, built locally against host Givaro/FFLAS-FFPACK/LinBox).
- **Original ATS Rust** (`--release`, single-threaded where noted).

| Matrix | Ring | Shape | PLinOpt (`-O 100`) | ATS Rust (`1T`) |
| :--- | :---: | :---: | :--- | :--- |
| `4x4x4_47_mod_2_166_L` | `F_2` | `47x16` | `56` XORs (`38 ms`) | `49` XORs (`L+R+P`: `179`, `652 ms` for 100r triple) |
| `4x4x4_47_mod_2_166_R` | `F_2` | `47x16` | `56` XORs (`23 ms`) | `51` XORs (in triple above) |
| `4x4x4_48_201_L` | `Z[1/2]` | `48x16` | `73` add + `4` sh = `77` (`11 ms`) | `79` add + `16` sh + `10` uneg = `105` (`4654 ms`, 200t) |
| `4x4x4_48_203-16CoB_L` | `Z[1/2]` | `16x16` | `14` add + `2` sh = `16` (`22 ms`) | — |
| `4x4x4_48_203-16CoB_R` | `Z[1/2]` | `16x16` | `14` add + `2` sh = `16` (`6 ms`) | — |
| `4x4x4_48_203-d18-CoB_L` | `Z[1/2]` | `18x16` | aborted (`rc=134`) | `35` add + `4` sh = `39` (`637 ms`, 200t) |
| `4x4x4_49_156_L` | `Z` | `49x16` | `44` add (`28 ms`) | `42` add + `5` uneg = `47` (`313 ms`, 200t) |
| `3o3o6_Toom4_P` | `Q` | `7x7` | `21` add + `17` mult = `38` (`24 ms`) | unsupported |
| `cob_f2_47_d16` (`64r, 1T`) | `F_2` | `4x4:47` | — | `116 ms` (`core=162`, `cob=77`, `192` evals) |

## Phase 1 — Portable Pure-Rust Baseline (`--backend portable`, 1T)

`recta bench <plinopt-data> --repeats 3 --trials 100` (binary size: `1.9 MB`, `target/` size: `269 MB`):

| Case | Ring | Shape | Median Time | Exact Verified Ops | vs PLinOpt Ops |
| :--- | :---: | :---: | ---: | :--- | :--- |
| `47_166_L` | `F_2` | `47x16` | `218.28 ms` | `48` add (`0` sh, `0` uneg) | **`-8` XORs** |
| `47_166_R` | `F_2` | `47x16` | `211.43 ms` | `51` add (`0` sh, `0` uneg) | **`-5` XORs** |
| `48_201_L` | `Z[1/2]` | `48x16` | `7054.37 ms` | `71` add + `4` sh + `2` uneg = `77` | **`-2` adds**, equal `4` shifts (vs `16` in ATS) |
| `48_203_16CoB_L` | `Z[1/2]` | `16x16` | `232.11 ms` | `14` add + `2` sh + `0` uneg = `16` | tie (`14+2`) |
| `48_203_16CoB_R` | `Z[1/2]` | `16x16` | `237.58 ms` | `14` add + `2` sh + `0` uneg = `16` | tie (`14+2`) |
| `49_156_L` | `Z` | `49x16` | `178.65 ms` | `48` add + `1` uneg = `49` | `+4` adds (target for Phase 2) |
| `Toom4_P` | `Q` | `7x7` | `1302.48 ms` | `39` add + `3` sh + `5` sc + `0` uneg = `47` | **`-9` mults** (`+18` adds) |
| `cob_f2_47_d16` | `F_2` | `4x4:47` | `115.14 ms` | `core=165`, `cob=74`, `192` evals (`1668 bases/s`) | — |

## Phase 2 — Iterative Zen 4 (Ryzen 9 7950X3D) Optimization Log

### Step 2.2a — Zero-Alloc `BpScratch` + `[u64; 1024]` Bitmap + `FlatPairTable` + AVX-512 `F_2` Kernels

- Replaced per-trial `HashMap`/`HashSet`/64 KiB `Vec<u8>` allocations in `bp_once_f2` with reusable per-thread `BpScratch` (`[u64; 1024]` bitmap dedup, direct `u16[65536]` lookup table, `init_dist` copy).
- Added runtime-dispatched Zen 4 AVX-512 kernels (`crates/recta-core/src/simd.rs`):
  - `update_dist_inplace_avx512` (`_mm512_permutexvar_epi8` VBMI + `_mm512_adds_epu8` + `_mm512_min_epu8`).
  - `basis_swap_weight_avx512`, `apply_basis_swap_avx512`, and `cob_metrics_f2_avx512` (`_mm512_popcnt_epi16` `vpopcntw`).
- Replaced `basis_rows.contains(&cand)` with `basis_mask: u64` in `cob_f2`.
- Replaced per-gate SipHash `HashMap` in `solve_once_signed_gi` with O(1)-clear epoch-stamped `FlatPairTable`.

| Case | Phase 1 Portable | Step 2.2a Portable | Step 2.2a AVX-512 | Speedup vs Phase 1 |
| :--- | ---: | ---: | ---: | :---: |
| `47_166_L` (`F_2`, 100r, 1T) | `218.28 ms` | `158.01 ms` | **`17.24 ms`** (`48` XORs) | **`12.66x`** (`2.20x` faster than PLinOpt `38 ms`, `-8` XORs) |
| `47_166_R` (`F_2`, 100r, 1T) | `211.43 ms` | `167.79 ms` | **`15.33 ms`** (`51` XORs) | **`13.79x`** (`1.50x` faster than PLinOpt `23 ms`, `-5` XORs) |
| `cob_f2_47_d16` (64r, 1T) | `115.14 ms` | `95.31 ms` | **`14.52 ms`** (`13,220 bases/s`) | **`7.93x`** (`7.99x` faster than ATS `116 ms`) |
| `49_156_L` (`Z`, 100t, 1T) | `178.65 ms` | `166.52 ms` | `177.31 ms` (`46` add, `0` uneg) | improved `-3` ops |
| `Toom4_P` (`Q`, 100t, 1T) | `1302.48 ms` | `1407.59 ms` | `1408.37 ms` (`38` add, `8` mult, `0` uneg) | improved `-1` op |

### Step 2.2b — Compact `[i16; 16]`/`[i16; 32]` + `EpochMap` + Incremental `d1_queue` + AVX-512 Signed-BP Scoring

- Replaced `HashMap<Vec<i64>, _>` and per-trial heap allocations in `solve_once_signed_bp` with reusable per-thread `SignedBpScratch<[i16; 16]>` (32 B) / `SignedBpScratch<[i16; 32]>` (64 B) backed by O(1)-clear `EpochMap`, fast `hash_i16_16` / `hash_i16_32`, and contiguous `swap_remove` unsolved target arrays (with automatic overflow fallback to `Vec<i64>` for `|v| > 4096` or `n_in > 32`).
- Replaced the per-gate `O(nb^2)` `d1_cands` scan with an incremental `d1_queue` updated only for pairs involving the newly added wire.
- Added runtime-dispatched Zen 4 AVX-512 VL (`_mm256_abs_epi16`, `_mm256_madd_epi16`, `_mm_hadd_epi32`) and AVX-512 BW (`_mm512_abs_epi16`, `_mm512_madd_epi16`, `_mm512_reduce_add_epi32`) L1-drop candidate scoring kernels (`score_signed_bp_i16_16_avx512`, `score_signed_bp_i16_32_avx512`).
- Fixed `local_best` pruning in `synthesize_q_matrix_direct` so low-`uneg` winners are preserved and `eliminate_unary_negs` runs on competitive candidates.

| Case | Step 2.2a AVX-512 | Step 2.2b Portable | Step 2.2b AVX-512 | Speedup vs 2.2a | Exact Verified Ops |
| :--- | ---: | ---: | ---: | :---: | :--- |
| `48_201_L` (`Z[1/2]`, 100t, 1T) | `6737.58 ms` | `1089.82 ms` | **`569.76 ms`** | **`11.83x`** (`12.38x` vs P1) | `71+4sh+2u=77` (`-2` adds vs PLinOpt) |
| `48_203_16CoB_L` (`Z[1/2]`, 100t, 1T) | `227.39 ms` | `56.05 ms` | **`32.39 ms`** | **`7.02x`** (`7.17x` vs P1) | `14+2sh=16` (tie PLinOpt) |
| `48_203_16CoB_R` (`Z[1/2]`, 100t, 1T) | `221.69 ms` | `58.06 ms` | **`32.20 ms`** | **`6.88x`** (`7.38x` vs P1) | `14+2sh=16` (tie PLinOpt) |
| `49_156_L` (`Z`, 100t, 1T) | `177.31 ms` | `72.43 ms` | **`70.44 ms`** | **`2.52x`** (`2.54x` vs P1) | **`42+0u=42`** (beats PLinOpt `44` & ATS `47`) |
| `Toom4_P` (`Q`, 100t, 1T) | `1408.37 ms` | `337.14 ms` | **`159.30 ms`** | **`8.84x`** (`8.18x` vs P1) | `37+3sh+5sc=45` (`-9` mults vs PLinOpt) |

### Step 2.2c — Compact Ambient-BP Scratchpad, Parallel WyHash-Style Vector Hashing & Cache-Line-Padded Atomics

- Replaced `[i64; 32]` (256 B) and per-trial `HashMap` allocations in `synth_ambient.rs` with compact `[i16; 16]` (32 B) / `[i16; 32]` (64 B) backed by O(1)-clear `EpochMap` and reusable per-thread `AmbientScratchPool` (with automatic fallback to `[i64; 32]` on overflow).
- Removed per-vector `#[target_feature]` call boundaries from `AmbientVec` ops (avoiding call-overhead regression vs. outer-loop SIMD dispatch).
- Replaced sequential 4x/8x `mix64` chains in `hash_i16_16` / `hash_i16_32` with ILP-friendly parallel multiply-xor mixing.
- Converted hot shared atomics in `cob_f2.rs` and `cob_q.rs` to `#[repr(align(64))] CachePaddedAtomicUsize` to eliminate cross-CCD false sharing.

| Case | Before 2.2c | Step 2.2c Portable | Step 2.2c AVX-512 | Speedup |
| :--- | ---: | ---: | ---: | :---: |
| `ambient_48_d16` (200 evals, 1T) | `320.00 ms` (`625 evals/s`) | `64.31 ms` (`3,110 evals/s`) | **`62.92 ms`** (`3,178 evals/s`) | **`5.09x`** |
| `48_203_16CoB_L` (`Z[1/2]`, 100t, 1T) | `33.73 ms` | `53.28 ms` | **`30.49 ms`** | **`1.11x`** (`7.61x` vs P1) |
| `48_203_16CoB_R` (`Z[1/2]`, 100t, 1T) | `33.55 ms` | `53.72 ms` | **`31.02 ms`** | **`1.08x`** (`7.66x` vs P1) |
| `Toom4_P` (`Q`, 100t, 1T) | `173.97 ms` | `311.26 ms` | **`153.58 ms`** | **`1.13x`** (`8.48x` vs P1) |
| `48_201_L` (`Z[1/2]`, 100t, 1T) | `576.37 ms` | `1083.79 ms` | **`568.19 ms`** | **`12.42x`** vs P1 |
| `49_156_L` (`Z`, 100t, 1T) | `70.40 ms` | `79.40 ms` | **`69.26 ms`** | **`2.58x`** vs P1 |

### Step 2.3 — Dual-Target 512-bit ZMM Signed-BP Scoring & Zen 4 Pinning Validation

- Upgraded `score_signed_bp_i16_16_avx512` to process two `[i16; 16]` target vectors (64 B) per 512-bit ZMM load using `_mm512_broadcast_i64x4` and shuffle+add lane reductions (replacing multi-uop `_mm_hadd_epi32` on Zen 4), and hoisted `use_avx512()` out of the inner candidate loop.
- Result (5-repeat median, 1T): `48_201_L` `568.19 ms` -> **`548.82 ms`** (**`3.4%` faster**, `12.85x` vs Phase 1), `49_156_L` `69.26 ms` -> **`68.32 ms`** (`1.4%` faster).
- Phase 2 optimization loop stops here as remaining single-thread micro-tuning candidates fall below the `3%` threshold.

#### Zen 4 Thread Scaling & CCD Pinning (Ryzen 9 7950X3D)

Dynamic chunked work-stealing via a cache-line-padded `next_trial` atomic (separate cache line from `best_score`), lazy `SignedBpScratch` allocation, and deterministic per-trial RNG seeding (`Rng::stream(seed, 0, trial_id)`):

`48_201_L` (`Z[1/2]`, `48x16`, 3-run median, exact verified **`71 add + 4 sh + 2 uneg = 77`** on every configuration):

| Trials | `1T (ccd1)` | `8T (ccd1)` | `8T (ccd0)` | `16T (physical)` | `16T (off)` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `400` | `1712.5 ms` (`1.00x`) | `348.2 ms` (`4.92x`) | `364.0 ms` (`4.70x`) | **`289.4 ms` (`5.92x`)** | **`287.6 ms` (`5.95x`)** |
| `1600` | `6542.0 ms` (`1.00x`) | `1073.1 ms` (`6.10x`) | `1174.8 ms` (`5.57x`) | **`640.5 ms` (`10.21x`)** | **`639.9 ms` (`10.22x`)** |

*Before the dynamic work-stealing & per-trial-seed fix (static `trials / nt`, thread-ID RNG seeding): `400` trials stalled at `8T (ccd1) = 347.2 ms`, `16T (off) = 349.9 ms`, `16T (physical) = 377.2 ms` (`78` ops).*

*Remaining `2` unary negations on `48_201_L`:* row 43 (`-i2 - i3/2 - i7/2`) is strictly all-negative on primary inputs (eliminating it requires cancelling against an extra positive sub-expression, e.g. `(i3+i7)/2 - (i2+i3+i7)` as PLinOpt does), and row 31 (`-(t11 + o21)`) shares `t11` (used by `o10`/`o19`) and direct output `o21`, so sign-flipping either gate in-place forces a negation elsewhere without rewriting the DAG topology. With `--allow-row-sign`, both rows absorb their sign into the tensor factorization (`0` unary negations).

`cob_f2_47_d16` (`F_2`, `4x4:47`, `512` restarts, `1536` bases evaluated):

| Threads | `--pin off` | `--pin physical` | `--pin ccd0` | `--pin ccd1` |
| :---: | ---: | ---: | ---: | ---: |
| `1` | `0.04 s` (`CORE=164`) | `0.04 s` (`CORE=164`) | `0.04 s` (`CORE=164`) | `0.04 s` (`CORE=164`) |
| `8` | `0.01 s` (`CORE=161`) | `0.02 s` (`CORE=160`) | `0.02 s` (`CORE=160`) | `0.02 s` (`CORE=159`) |
| `16` | `0.01 s` (`CORE=159`) | `0.02 s` (`CORE=160`) | — | — |
| `32` | `0.02 s` (`CORE=157`) | — | — | — |

For L2-resident workloads (`< 1 MiB/thread`), pinning to high-clock CCD1 gives a consistent `~12%` speedup over CCD0 and avoids SMT contention (32T is slower than 8T/16T on `48_201_L`).

## Phase 3 — Final Summary & Verification Matrix

Final `--release` single-thread results (Zen 4 AVX-512 vs. portable vs. ATS Rust vs. native C++ PLinOpt):

| Case | Ring | PLinOpt (`-O 100`) | ATS Rust (`1T`) | `recta` Portable (`1T`) | `recta` Zen 4 AVX-512 (`1T`) | Quality / Speed Summary |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| `47_166_L` | `F_2` | `56` (`38 ms`) | `49` (in `652 ms` triple) | `48` (`157.6 ms`) | **`48` (`17.4 ms`)** | **`2.18x` faster** than PLinOpt, **`-8` XORs** (`12.6x` vs P1) |
| `47_166_R` | `F_2` | `56` (`23 ms`) | `51` (in `652 ms` triple) | `51` (`166.3 ms`) | **`51` (`19.5 ms`)** | **`1.18x` faster** than PLinOpt, **`-5` XORs** (`10.8x` vs P1) |
| `48_201_L` | `Z[1/2]` | `73+4=77` (`11 ms`) | `79+16+10u=105` (`4654 ms`) | `71+4+2u=77` (`1083.8 ms`) | **`71+4+2u=77` (`548.8 ms`)** | **`-2` adds** vs PLinOpt, **`-28` ops / `8.5x` faster** than ATS |
| `48_203_16CoB_L` | `Z[1/2]` | `14+2=16` (`22 ms`) | — | `14+2=16` (`53.3 ms`) | **`14+2=16` (`30.6 ms`)** | exact tie (`7.6x` vs P1) |
| `48_203_16CoB_R` | `Z[1/2]` | `14+2=16` (`6 ms`) | — | `14+2=16` (`53.7 ms`) | **`14+2=16` (`31.2 ms`)** | exact tie (`7.6x` vs P1) |
| `49_156_L` | `Z` | `44` (`28 ms`) | `42+5u=47` (`313 ms`) | `42+0u=42` (`79.4 ms`) | **`42+0u=42` (`68.3 ms`)** | **beats PLinOpt (`-2`) and ATS (`-5` ops, `4.6x` faster)** |
| `Toom4_P` | `Q` | `21+17=38` (`24 ms`) | unsupported | `37+8=45` (`311.3 ms`) | **`37+8=45` (`153.7 ms`)** | **`-9` mults** vs PLinOpt (`8.5x` vs P1) |
| `cob_f2_47_d16` | `F_2` | — | `116 ms` (`162`/`77`) | `95.7 ms` (`2,006 b/s`) | **`14.8 ms` (`13,013 b/s`)** | **`7.8x` faster** than ATS (`7.8x` vs P1) |
| `ambient_48_d16` | `Z[1/2]` | — | — | `64.3 ms` (`3,110 e/s`) | **`62.9 ms` (`3,178 e/s`)** | **`5.1x` faster** than Phase 2 baseline (`320 ms`) |

### Cross-Verification & Telemetry Overhead

- **PLinOpt `SLPchecker` cross-check:** `rc=0` on `47_166_L` (`48` add, `0` mult), `48_201_L` (`71` add, `4` mult), `49_156_L` (`42` add, `0` mult), and `Toom4_P` (`37` add, `8` mult).
- **Additional witness checks:** `recta transpose` (`16x48 -> 48x16`, `Z[1/2]`), `recta compact` (`peak_live_temps=16`, `Z[1/2]`), and sparse `32x32` `Z` (`148` add, `0` uneg, `77.4 ms`) all passed exact AST verification.
- **Visualis v1 telemetry overhead (`4T cob_f2_47_d16`, 3-run median):** `--no-telemetry` **`13.63 ms`** vs. `--visualis-spool` **`13.71 ms`** (`+0.08 ms`, `< 0.6%`), validated cleanly with `visualis validate --check-layout` (`definitions/00000001.json` + 7 pending measurement files).
- **Build footprint:** standalone binary **`2.1 MB`**, `target/` **`355 MB`**.
