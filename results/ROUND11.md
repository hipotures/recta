# Round 11 — searching for a sixth binary class

The [Jacobian pilot](round10/tangent/README.md) supplies 391 changed trace starts and 776 plane-derived starts. Applying the same kernel restriction to the 391 with seed 1123 and eight assignments produced another 936 eligible records. Deduplication is per pool. Start 162 from the first pool previously reached C4, KM47 and AT47.

The discovery-only mode of the [runner](../crates/recta-cli/examples/round10.rs) generates the three pools and replays each byte for byte. It checks start 162 against the committed copy. The schedule uses 16 workers and seed 1127. Each group of ten batches uses trial IDs 1000g through 1000g+999, starting with g = 0. Each walk has up to 100,000 steps.

| Slots | Starts | Strategies in order | Planned walks |
|---|---|---|---:|
| 0–2 | Changed trace | Novel 512, rewire 512, rewire 128 | 300,000 |
| 3–5 | Second generation | Novel 512, rewire 512, rewire 128 | 300,000 |
| 6–8 | Changed rank 53, index 162 | Novel 512, rewire 512, rewire 128 | 300,000 |
| 9 | Changed planes | Rewire 32 | 100,000 |

The strategy number is the patience interval. The same trial IDs and seed pair strategies on a given pool. The first uncatalogued batch stops the run after byte replay. All rank-47 hits are checked against 4,096 Brent equations. A new class requires independent verification and bundle synthesis.

Build with `cargo build --release --locked --example rank47_escape --example round10`. Copy the two executables and the results tree into a fresh campaign directory and submit `./round10 --tangent` through Agent Angel. Resume with unchanged inputs and the same outputs directory. Use `--tangent-fixture` in a separate directory. The isolated Visualis layout check accepted a definition and three files totaling 8,466 bytes. The two fixture batches matched a telemetry-disabled replay and a resume. Replaying completed checkpoints took 20 ms with instrumentation and 18 ms without in a single comparison. Fixture and replay work is excluded from discovery counts.

## Results

**No sixth class or new witness was found.** Run `fc514bc2-ef6a-4290-975e-bd9ad828a579` completed all 1,000 batches at `d764884`. Each of the 743,135 rank-47 hits passed the binary Brent check. All matched catalog classes. The [machine-readable report](round11/campaign.json) includes the ten individual slots, input ranks, minimum ranks, move totals and source diversity.

| Starts | Walks | Flips | Rank 47 | C3 | C4 | C5 | KM47 | AT47 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Changed trace | 300,000 | 13,867,106,393 | 223,172 | 0 | 112,588 | 0 | 138 | 110,446 |
| Second generation | 300,000 | 13,502,676,407 | 225,918 | 0 | 74,996 | 0 | 107 | 150,815 |
| Rank 53, index 162 | 300,000 | 17,657,129,062 | 194,229 | 0 | 148,378 | 0 | 166 | 45,685 |
| Changed planes | 100,000 | 157,117,151 | 99,816 | 33,834 | 0 | 34,019 | 31,963 | 0 |
| **Total** | **1,000,000** | **45,184,029,013** | **743,135** | **33,834** | **335,962** | **34,019** | **32,374** | **306,946** |

The 2,103 pool entries represent 2,097 distinct sorted multisets across pools. This count does not quotient by changes of coordinates. The targeted input is already in the first pool. All entries were sampled. Among the 391 changed trace starts, 143 reached one class, 147 reached two and 101 reached three. Among the 936 second-generation starts the counts were 470, 373 and 93. The two pools received different numbers of trials per start, so the fractions are not directly comparable. Both pools and the targeted input reached only C4, KM47 and AT47.

**All 99,816 returns from the plane-derived pool matched their parent class.** Each of the 776 starts reached exactly one class. The high success rate on this pool therefore contributed no observed transitions between classes. These results concern sampled walks and do not prove disconnection.

### Matched strategies

Each row aggregates the same trial IDs and checkpoint visit counts across the first three groups. The plane-derived pool has a separate patience setting and is excluded here.

| Strategy | Walks | Rank 47 | Hit rate | KM47 | Flips |
|---|---:|---:|---:|---:|---:|
| Novel 512 | 300,000 | 241,101 | 80.37% | 139 | 12,890,122,006 |
| Rewire 512 | 300,000 | 257,221 | 85.74% | 253 | 11,250,538,719 |
| Rewire 128 | 300,000 | 144,997 | 48.33% | 19 | 20,886,251,137 |

Rewire 512 produced the most hits, the most KM47 returns and the fewest flips in this comparison. The first two pools together reached KM47 on 163 of 237,861 rank-52 starts and 50 of 293,988 rank-54 starts. Rank 53 contributed another 32 of 38,799, excluding the targeted arm. A follow-up could trace successful transitions from ranks 52–53, branch at the first state where different continuations reach different classes, and score distinct destination classes per fixed trial budget. A separate experiment could allow two changed legs per term and solve the resulting quadratic constraints before verifying Brent. The one-leg restriction used here cancels all quadratic terms by construction.

### Runtime and verification

Agent Angel reported 653 s of elapsed time and 9,522.27 CPU seconds for the whole run, averaging 14.58 occupied logical CPUs or 91.14% of the 16-worker budget. Visualis reported zero pending, rejected or stale files at completion. The previous benchmark used shorter batches and a different mix of starts.

All three generated files matched their isolated fixture copies byte for byte. The [Rust reconciler](round10/summarize.rs) checked all batch boundaries, seeds, matched source counts, rank and class histograms, Brent markers and the absence of uncatalogued records. Two passes reproduced the report byte for byte. The same reconciler reproduced the Round 10 report unchanged. To check a completed run, use the release serde_json library compiled with the workspace profile and set `run` to the run directory.

```bash
rustc --edition 2024 -O -C panic=abort -L dependency=target/release/deps \
  --extern serde_json="$serde_rlib" results/round10/summarize.rs -o "$run/summary"
(cd "$run" && ./summary) | cmp - results/round11/campaign.json
```
