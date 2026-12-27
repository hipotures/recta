# Exact changes from the Brent Jacobian

All five rank-47 representatives have Jacobian rank **2,117** over the binary field. The [kernel audit](catalog.jsonl) gives dimension 139 out of 2,256 variables. The two formal scalings per term contribute 94 dimensions. Infinitesimal changes of the three trace coordinates supply the remaining 45. The [code](../../../crates/recta-core/examples/support/tangent.rs) computes both spans by elimination. The regression test also contracts the derivative directly and checks containment. This is a first-order statement only. It cannot rule out disconnected solutions or finite changes of variables.

For a higher-rank decomposition, compute the kernel of

    (a',b',c') ↦ Σ (a' ⊗ b ⊗ c + a ⊗ b' ⊗ c + a ⊗ b ⊗ c').

Include in the reference span both directed flips for each shared factor, in addition to the scaling and trace directions. Choose one free leg per term and intersect the kernel with the constraints that the other two changes vanish. This makes every quadratic and cubic term vanish individually. A surviving direction therefore gives an exact finite change over F₂. Keep directions independent modulo the reference span and previously chosen directions for that input. This does not imply that a sequence of ordinary flips could never reach the same endpoint.

Each trial uses up to 16 slot assignments per input. The counts of dimensions and directions are sums over separate inputs. Check all 4,096 Brent equations on every changed decomposition. Sort and deduplicate terms as multisets across each input file. Keep nonrigid ranks 49–54 with no immediate reduction for the walker. Four rank-48 outputs from the plane starts were excluded from the walk pool.

| Input | States | Extra dimensions | Independent changes | Distinct results | Eligible starts |
|---|---:|---:|---:|---:|---:|
| [Trace](trace-kernels.jsonl) | 114 | 1,586 | 396 | 393 | 391 |
| [Planes](planes-kernels.jsonl) | 192 | 3,454 | 1,032 | 1,032 | 776 |

## Pilot

Each row contains 512 walks. The first two use trial IDs 0–511. In the first row, eligible start 162 reached both C4 and KM47. The last two rows compare this [rank-53 change](cross.jsonl) with its unmodified source 29 from the trace, using IDs 512–1023. Indices start at zero and count only eligible records. One rare return does not establish a higher success probability.

| Input | Flips | Rank 47 | C3 | C4 | C5 | KM47 | AT47 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Changed trace](trace-walk.jsonl) | 21,561,819 | 403 | 0 | 199 | 0 | 1 | 203 |
| [Changed planes](planes-walk.jsonl) | 86,444 | 512 | 162 | 0 | 179 | 171 | 0 |
| [Changed 53](cross-walk.jsonl) | 26,186,153 | 399 | 0 | 292 | 0 | 1 | 106 |
| [Original 53](base-walk.jsonl) | 26,714,208 | 389 | 0 | 275 | 0 | 0 | 114 |

All 1,703 hits matched the catalog. No sixth class or new witness was found. The two pool runs reproduced byte for byte with one and four workers. The two matched runs reproduced with three and four workers. The generated start streams also replayed byte for byte. All counts exclude replays and the independent Round 10 campaign.

## Replay

Run from the repository root with the release example built.

```bash
set -euo pipefail
x=target/release/examples/rank47_escape
r=results/round10/tangent
d=$(mktemp -d /tmp/recta-research/tangent.XXXXXX)
export RECTA_THREADS=4
"$x" --tangent 1111 0 results/{4x4x4_47_f2_157_166,round6/C4,4x4x4_47_f2_163_168,round6/KM47,round6/AT47} | cmp - "$r/catalog.jsonl"
"$x" --tangent 1111 16 results/round9/trace.jsonl > "$d/trace.jsonl"
"$x" --tangent 1111 16 results/round10/planes.jsonl > "$d/planes.jsonl"
for i in trace planes; do
  grep '"kernel"' "$d/$i.jsonl" | cmp - "$r/$i-kernels.jsonl"
  "$x" --mix novel "$d/$i.jsonl" 1111 0 512 100000 512 | cmp - "$r/$i-walk.jsonl"
done
grep '"eligible":true' "$d/trace.jsonl" | sed -n '163p' > "$d/cross.jsonl"
grep '"eligible":true' results/round9/trace.jsonl | sed -n '30p' > "$d/base.jsonl"
cmp "$d/cross.jsonl" "$r/cross.jsonl"
for i in cross base; do
  "$x" --mix novel "$d/$i.jsonl" 1111 512 512 100000 512 | cmp - "$r/$i-walk.jsonl"
done
```

The walker now hands out trials dynamically within windows of 64 trials per worker and publishes results in trial order. The running campaign used the earlier fixed assignment. For a single four-worker replay of the plane-replacement pilot the elapsed time fell from 0.941 s to 0.738 s with matching output. This short measurement under shared load does not predict sixteen-worker throughput.

## Paired 16-worker benchmark

Run `1399952e-4a4a-4f85-9612-97c7089732bb` compared the actual Round 10 and Round 11 walker binaries at `eded211` and `7fce29d`. The [eight paired measurements](benchmark.tsv) alternate execution order. Each invocation used 16 workers, the Round 9 trace and `--mix MODE results/round9/trace.jsonl 1010 START 1000 100000 512`. The table records MODE and START. Both programs produced byte-identical stdout in every pair. These trials count only towards validation.

| Assignment | Elapsed seconds | CPU seconds | Mean occupied logical CPUs | Share of 16 | Walks/s |
|---|---:|---:|---:|---:|---:|
| Fixed | 5.383 | 44.02 | 8.18 | 51.1% | 1,486 |
| Dynamic | 3.836 | 59.23 | 15.44 | 96.5% | 2,086 |

The parent measured elapsed time around each complete child invocation and took differences of the waited-for child user and system ticks in Linux `/proc/self/stat`. Divide ticks by 100 for CPU seconds on this host. Mean occupancy is aggregate CPU seconds divided by aggregate elapsed seconds. Dynamic assignment finished sooner in all eight pairs. It reduced elapsed time by 28.7% and increased throughput by 40.3%, using 34.6% more CPU time for the same work. These are short trace batches and do not measure an entire campaign.

The locked offline release check at `7fce29d` passed 136 tests with zero failures, zero ignored and zero warnings. One test, `rank_48_flip_components`, was filtered to avoid the prohibited single-split experiment. Cargo.lock matched the baseline.
