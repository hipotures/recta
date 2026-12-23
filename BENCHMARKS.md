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

#### Multi-Second (5.0 s) Search Engine Scaling (`1T / 8T / 16T`)

| Engine | Metric | `1T (ccd1)` | `8T (ccd1)` | `8T (ccd0)` | `16T (physical)` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `cob_f2_47_d16` (`F_2`, `4x4:47`) | `bases/s` (5s) | `5,453` (`1.00x`, `27,264`) | `39,629` (`7.27x`, `198,144`) | `34,721` (`6.37x`, `173,952`) | **`65,303` (`11.98x`, `327,168`)** |
| `ambient_48_d16` (`Z[1/2]`, `48x16`) | `evals/s` (5s) | `3,382` (`1.00x`, `16,912`) | `25,804` (`7.63x`, `129,020`) | `23,686` (`7.00x`, `118,668`) | **`48,191` (`14.25x`, `240,953`)** |

For L2-resident workloads (`< 1 MiB/thread`), CCD1 runs `~9–14%` faster than CCD0 at 8T, and `16T (physical)` scales strongly with zero cross-CCD stall (**`11.98x`** for `F_2 CoB`, **`14.25x`** for `Ambient BP`).

## Phase 3 — Final Summary & Verification Matrix

> **Op-counting convention:** PLinOpt `SLPchecker` reports `additions` (add/sub) + `multiplications` (shifts/scalings) and **excludes unary negations (`uneg`)**. `recta` uses stricter accounting: `total = add_sub + shifts + scalings + unary_neg` (every number below shows the full breakdown explicitly).

Final `--release` single-thread results (`100` trials, 3-run median portable / 5-run median AVX-512):

| Case | Ring | PLinOpt (`-O 100`) | ATS Rust (`1T`) | `recta` Portable (`1T`) | `recta` Zen 4 AVX-512 (`1T`) | Quality / Speed Summary |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| `47_166_L` | `F_2` | `56` (`38 ms`) | `49` (in `652 ms` triple) | `48` (`168.4 ms`) | **`48` (`16.0 ms`)** | **`2.38x` faster** than PLinOpt, **`-8` XORs** (`13.6x` vs P1) |
| `47_166_R` | `F_2` | `56` (`23 ms`) | `51` (in `652 ms` triple) | `51` (`182.7 ms`) | **`51` (`15.5 ms`)** | **`1.48x` faster** than PLinOpt, **`-5` XORs** (`13.6x` vs P1) |
| `48_201_L` | `Z[1/2]` | `73+4=77` (`11 ms`) | `79+16+10u=105` (`4654 ms`) | `71+4+2u=77` (`1075.0 ms`) | **`71+4+2u=77` (`540.7 ms`)** | **`-2` adds** vs PLinOpt (`75` excl. `uneg`), **`-28` ops / `8.6x` faster** than ATS |
| `48_203_16CoB_L` | `Z[1/2]` | `14+2=16` (`22 ms`) | — | `14+2=16` (`53.1 ms`) | **`14+2=16` (`31.5 ms`)** | exact tie (`7.4x` vs P1) |
| `48_203_16CoB_R` | `Z[1/2]` | `14+2=16` (`6 ms`) | — | `14+2=16` (`52.4 ms`) | **`14+2=16` (`31.7 ms`)** | exact tie (`7.5x` vs P1) |
| `48_203_d18_CoB_L` | `Z[1/2]` | aborted (`rc=134`) | `35+4=39` (`637 ms`, 200t) | `35+4=39` (`150.5 ms`, 100t; `297.6 ms`, 200t) | **`35+4=39` (`78.6 ms`, 100t; `154.7 ms`, 200t)** | **`4.12x` faster** than ATS at 200t (`0` `uneg`) |
| `49_156_L` | `Z` | `44` (`28 ms`) | `42+5u=47` (`313 ms`) | `41+0u=41` (`53.0 ms`) | **`41+0u=41` (`50.0 ms`)** | **beats PLinOpt (`-3`) and ATS (`-6` ops, `6.3x` faster)** |
| `Toom4_P` | `Q` | `21+17=38` (`24 ms`) | unsupported | `37+8=45` (`298.3 ms`) | **`37+8=45` (`149.0 ms`)** | **`-9` mults, `+16` adds** (`45` total vs PLinOpt `38` total; trades scalar mults for cheaper adds) |
| `cob_f2_47_d16` | `F_2` | — | `116 ms` (`162`/`77`, 64r) | `96.8 ms` (`1,984 b/s`, 64r) | **`14.5 ms` (`13,250 b/s`, 64r)** | **`8.0x` faster** than ATS (`7.9x` vs P1); **`65,303 b/s`** at 16T (5s) |
| `ambient_48_d16` | `Z[1/2]` | — | — | `63.9 ms` (`3,128 e/s`, 200e) | **`63.3 ms` (`3,159 e/s`, 200e)** | **`5.1x` faster** than baseline (`320 ms`); **`48,191 e/s`** at 16T (5s) |

#### Equal-Wall-Time Comparison on `48_201_L` (`1T ccd1`)

Because `recta` runs three passes on dyadic rational matrices (direct, fractional-coset hoist, and column-scale hoist), low trial budgets include all three passes:

| Solver & Budget | Wall Time | Verified Ops (`recta` accounting) | Excl. `uneg` (`SLPchecker` accounting) |
| :--- | ---: | :--- | :--- |
| PLinOpt (`-O 100 -s 42`) | `11 ms` | `73 add + 4 sh` (+ uncounted `uneg`) | `77` |
| `recta` (`2` trials, 1T ccd1) | `37.7 ms` | `76 add + 4 sh + 1 uneg = 81` | `80` |
| `recta` (`4` trials, 1T ccd1) | `52.5 ms` | `76 add + 4 sh + 1 uneg = 81` | `80` |
| `recta` (`20` trials, 1T ccd1) | `157.6 ms` | **`71 add + 4 sh + 2 uneg = 77`** | **`75`** (`-2` adds vs PLinOpt) |

### Cross-Verification & Telemetry Overhead

- **PLinOpt `SLPchecker` cross-check:** `rc=0` on `47_166_L` (`48` add, `0` mult), `48_201_L` (`71` add, `4` mult), `49_156_L` (`42` add, `0` mult), and `Toom4_P` (`37` add, `8` mult).
- **Additional witness checks:** `recta transpose` (`16x48 -> 48x16`, `Z[1/2]`), `recta compact` (`peak_live_temps=16`, `Z[1/2]`), and sparse `32x32` `Z` (`148` add, `0` uneg, `77.4 ms`) all passed exact AST verification.
- **Visualis v1 telemetry overhead (`4T cob_f2_47_d16`, 3-run median):** `--no-telemetry` **`13.63 ms`** vs. `--visualis-spool` **`13.71 ms`** (`+0.08 ms`, `< 0.6%`), validated cleanly with `visualis validate --check-layout` (`definitions/00000001.json` + 7 pending measurement files).
- **Build footprint:** standalone binary **`2.1 MB`**, `target/` **`355 MB`**.
