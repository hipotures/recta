# Round 9 — branching from C4 and the C5 identity

**The last C5 frame has a lower bound of 165.** The [identity check](round9/identity.txt) confirms that the two inputs cost exactly 44 XORs each. The output transpose needs at least 46. The [verified C5 bundle](4x4x4_47_f2_163_168/) still gives the upper bound of 168 total. The pilot and the million-walk campaign found no new class or improved witness. The h=12 screen left 32 cases open.

## Why the remaining work concerns the output

The proposed input h=7 exclusion is impossible. Flatten each basis circuit into its core and replay every fresh signal from the input units. Each input has 37 nonunit targets and seven actual helpers. Round 8 excluded six, proving optimality on these inputs. The transpose has 34 nonunit targets and a known implementation with 15 helpers. Increasing the existing Round 8 rank budget to ten million nodes excludes 11 helpers. This gives 44 + 44 + (34 + 12) + 31 = 165. The bound concerns total cost. The other 459,574 indexed frames were already closed.

For h=12 the [partitioned search](../crates/recta-core/examples/support/project.rs) takes the closure of the available inputs inside the current set D of inputs, targets and selected helpers. The earliest remaining helper must be an XOR of two members of this closure. Sort such outside values by descending projected gain and mask. Assign a solution to the first value present in it and block its earlier siblings throughout that subtree. The order partitions helper sets even when it differs from their scheduled order. Apply the same argument again inside the first five root branches. This gives 157 single cases and 216 + 215 + 214 + 213 + 212 subcases. A branch limit cannot certify exclusion.

At the six-selection cutoff, let h denote the remaining slots. If positive gain is required, consider a possible maximum-gain pivot x with gain g. Each other value has current gain at most g and gains at most one new pair representation after adjoining x, necessarily at x+D. Count eligible values with actual projected gain g+1 after this hypothetical change, denoting that count by c. An upper bound for the remaining rank is

    h g + min(c, h−1) + floor((h−1)²/4).

The last term follows from the independent mixed-row bound in [Round 7](ROUND7.md). Test all possible maxima without enumerating further tuples. If even one pivot leaves enough capacity, this test is inconclusive. The tests include 63 planted complete bipartite cases with achievable rank, small subset DP, 400 planted chains and 63 legs of 21 verified bundles. No feasible budget was rejected.

## Discovery pilot

[Trace 12452](round9/trace.jsonl) samples the seeded Round 8 walk every 256 steps when visited, after new minima and after restarts. It records the terminal C4 tensor after 37,235 flips. Of these checkpoints 114 have ranks 49–54, a legal flip and no immediate reduction. Verify every checkpoint against all 4,096 binary Brent equations. Choose a starting checkpoint uniformly by trial seed.

Each pilot uses seed 909, trials 0–1023, 100,000 steps and patience 512. The two strategies use paired seeds. Their paths can coincide until their restart policies diverge.

| Restart policy | Flips | Rank 47 | C4 | KM47 | AT47 | New |
|---|---:|---:|---:|---:|---:|---:|
| [Round 8 elites](round9/branch.jsonl) | 46,547,449 | 774 | 423 | 0 | 351 | 0 |
| [Novelty](round9/novel.jsonl) | 43,445,090 | 830 | 482 | 1 | 347 | 0 |

The novelty archive holds up to twelve distinct sorted per-leg matrix rank spectra per walk. Every 512 steps at an eligible state, compare its spectrum to the archive by Manhattan distance. Once full, replace the higher-rank member of a closest pair only if the new spectrum has a larger minimum distance. Sample restarts uniformly from this archive. Save the largest positive novelty score and its verified state per rank for reuse in subsequent batches. Spectra guide restarts only. Classification uses exact coordinate equivalence on distinct rank-47 multisets.

In the novelty pilot 67 checkpoints yielded both C4 and AT47. Checkpoint 64 (zero-based, step 25,856, rank 52) produced four C4, three AT47 and one KM47 hit in nine trials. Trial 370 reproduced KM47 with 43,692 flips and nine restarts. There is no evidence for a unique irreversible switch point. The pilot logs and identity certificate replayed byte for byte.

## Reproduction and monitoring

Use the two public JSON paths in the directory d from [Round 8](ROUND8.md). The committed trace suffices for downstream runs. The direct commands below cover the pilot.

```bash
set -eo pipefail
cargo build --release --locked --example rank47_escape --example gl_bounds --example round9
x=target/release/examples
r=results/round9
export RECTA_THREADS=6
"$x/rank47_escape" --mix trace "$d" 808 12452 1 100000 512 | cmp - "$r/trace.jsonl"
for m in branch novel; do
  "$x/rank47_escape" --mix "$m" "$r/trace.jsonl" 909 0 1024 100000 512 | cmp - "$r/$m.jsonl"
done
"$x/gl_bounds" --identity results/4x4x4_47_f2_163_168 11 10000000 | cmp - "$r/identity.txt"
```

For a fresh campaign stage the three executables, trace.jsonl and the results directory in the same working directory. Use `./round9 --full` as the Agent Angel payload. Use a separate directory and private spool for `./round9 --fixture`. The [runner](../crates/recta-cli/examples/round9.rs) interleaves up to six single-threaded proof tasks with six-worker walk batches. Caps are 12 million nodes per single case and 1.5 million per subcase. Each proof result must match its replay before checkpoint publication. The 1,000 walk batches contain 1,000 trials each. Each group of five uses one control, three novelty batches from the original trace and one novelty batch from the preceding archive. Only the first two share trial IDs. Trial offsets start at 1024. The first uncatalogued hit triggers a replay of its entire batch and stops the campaign for independent verification. Reuse the same directory with the same inputs to resume.

[Visualis](../crates/recta-cli/examples/support/dashboard.rs) uses A2_RUN_ID as experiment ID and A2_SESSION as session ID. At batch boundaries after at least 25 seconds, emit cumulative counters, interval rates, estimated walk time left and snapshots of minimum ranks and class counts. The source supplies machine telemetry. Cost records belong to separate verified C5 bundles. The local fixture produced one definition and four measurements (10,510 bytes total) accepted by the layout validator. One paired timing was 1.365 seconds with telemetry and 1.381 without. This short comparison cannot resolve overhead. Both runs and a resume produced identical experiment files. The fixture and replays are excluded from research counts.

## Completed campaign

Run `ae3c7101-6ec2-4520-b046-f697b29dccb9` completed in 1,276 seconds on six workers. The [campaign summary](round9/campaign.json) covers all 1,000 batches. Counts exclude the pilot, fixture and replays.

| Strategy | Walks | Flips | Rank 47 | C4 | KM47 | AT47 |
|---|---:|---:|---:|---:|---:|---:|
| Paired control | 200,000 | 9,012,095,914 | 150,850 | 85,225 | 134 | 65,491 |
| Paired novelty | 200,000 | 8,203,784,656 | 163,196 | 96,412 | 94 | 66,690 |
| Additional novelty | 400,000 | 16,379,330,246 | 326,941 | 192,376 | 153 | 134,412 |
| Archive starts | 200,000 | 3,240,544,090 | 180,774 | 4,653 | 1 | 176,120 |
| Total | 1,000,000 | 36,835,754,906 | 821,761 | 378,666 | 382 | 442,713 |

C3, C5 and uncatalogued classes had zero hits. The walker checked every rank-47 hit against 4,096 binary Brent equations and classified distinct multisets within each batch. No new class required bundle optimization. Each pair of control and novelty batches had the same trial IDs and checkpoint visit counts. The hit rate rose from 75.425% to 81.598%, a gain of 6.173 percentage points. KM47 hits fell from 134 to 94. Archive starts yielded the highest return rate, but AT47 accounted for 176,120 of their 180,774 hits.

Across the 800,000 walks from the original trace, 83 of 114 checkpoints reached both C4 and AT47, and 77 reached all three observed classes. Of the 381 KM47 hits in these walks, 316 began at rank 52, 31 at 53 and 34 at 54. Reusing the most distant spectra favored a narrow set of endpoints. A follow-up should score archives by the diversity of classes reached from them.

### C5 case coverage

All 426 proof logs matched byte for byte on replay. The 1,227 cases cover the complete first-helper partition with the first five roots replaced by their children. They are subproblems of a single frame.

| Root indices | Tested | Excluded | Open indices within group |
|---|---:|---:|---|
| 5–161 | 157 | 156 | 5 |
| Children of 0 | 216 | 210 | 0–4, 7 |
| Children of 1 | 215 | 205 | 0–4, 9–12, 14 |
| Children of 2 | 214 | 204 | 0–2, 4, 6, 9, 10, 12, 13, 15 |
| Children of 3 | 213 | 210 | 0–2 |
| Children of 4 | 212 | 210 | 0, 1 |
| Total | 1,227 | 1,195 | 32 open |

The first pass expanded 205,445,900 nodes. Root 5 (mask 3) hit its 12-million-node budget. The other 31 cases reached the six-selection cutoff. More nodes alone cannot resolve those cases under the current relaxation. The C5 identity remains in the interval **165–168**, leaving 459,574 of 459,575 indexed triples closed for totals below 166. The separate verified core record remains 153 at total 174. Next steps are to partition root 5 by second helper and strengthen the terminal bound for the 31 deeper cases.

### Verification

The [Rust summarizer](round9/summarize.rs) checks the expected offsets, paired checkpoint frequencies, class and rank totals, Brent flags on distinct-hit records, branch lists, indices and limits. Two independent passes over the logs produced identical summaries. Only the proof tasks had mandatory full replay in this campaign. The walker logged no uncatalogued candidate. Visualis registered the run ID above and reported zero pending and zero rejected measurements after completion.

The locked release test on source `10bb2ac` passed **128 tests**, with zero failures, zero ignored, one filtered and zero warnings. Filtering `rank_48_flip_components` avoids a prohibited single-split experiment. The sandbox source matched the repository apart from runtime metadata. Cargo.lock matched the baseline.

To check a completed run from the repository root, set `run` to the campaign working directory. Use the same release profile as the compiled serde_json dependency.

```bash
cargo test --release --locked --offline -- --skip rank_48_flip_components
rustc --edition 2024 -O -C panic=abort -L dependency=target/release/deps \
  --extern serde_json="$serde_rlib" results/round9/summarize.rs -o "$run/summarize"
(cd "$run" && ./summarize) | cmp - results/round9/campaign.json
```

Here `serde_rlib` is the release serde_json rlib path. The recorded run used `target/release/deps/libserde_json-f409634d8697189f.rlib`.
