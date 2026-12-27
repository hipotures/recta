# Round 10 — six remaining helpers and plane replacements

The [Round 9 campaign](ROUND9.md) left the C5 identity between 165 and 168 XORs. The transpose has 34 nontrivial targets. Excluding 12 helpers would raise its cost from at least 46 to at least 47 and the total lower bound to 44 + 44 + 47 + 31 = 166. This concerns the five catalog distance-four neighborhoods only.

## Terminal bound

[Implementation](../crates/recta-core/examples/support/stars.rs). In the projected search let D contain the inputs, targets and selected helpers. Work modulo the current span S of projected relations. The direct gain of a remaining value z is the rank of the differences between labels of pairs in D with XOR z. A pair label is the XOR of its two element labels. With six helpers left, use this test only for a remaining rank deficit of at least 15.

* If all six direct gains are at most one, the mixed-row bound of floor(6²/4) allows at most 15 dimensions in total. Equality requires six individual gains of one and nine independent mixed rows. A mixed triple permits at most three crossing edges and at most two edges on the complementary three vertices. Thus E ≤ 5, and the pair budget E + 3T ≤ 15 implies E + T ≤ 8. Without triples the triangle-free nine-edge graph must be K₃,₃. Build a graph on gain-one candidates x,y with x+y in D. Require two independent direct gains and an additional dimension from the edge relation. Iteratively remove vertices of degree below three. Fewer than nine remaining edges rules out equality.
* Otherwise let r be the number of selected values of gain at least two. Charge the r largest gains among all such candidates. Bound their mixed rows by the smaller of floor(r²/4) and the rank of the union of possible high-gain mixed relations modulo S. A relation dependent on the direct spans of its own endpoints can be discarded because all those endpoints would be present.
* For each other z, allow every new pair supplied by any high-gain candidate. Use its old pair anchor if available. Otherwise take differences from any one new pair, which span differences within every subset. With an old anchor we again discard only differences already spanned by the direct relations of the involved values. For fixed z the pairs are disjoint, so at most r new pairs occur in an actual choice. Cap the enlarged gain by the original gain plus r. Allow six spare unit gains and take the largest 6−r bounds, then add floor((6−r)²/4) for the remaining mixed rows. This grouping uses relation spans and permits chains in either direction. Reject only if every possible r fails.

The targeted suite passed 12 tests including planted six-helper DAGs, structural checks, subset DP, catalog witness checks and descent regressions. The small DP cases exercise the underlying search. The terminal-specific tests include feasible equality cases and a negative instance. These tests complement the rank argument.

## Campaign and replay

The runner checks the C5 map and prior partition. It retains 31 depth cutoffs and divides root 5 into 211 second-helper cases. All 242 cases must be excluded without cutoffs for closure. Each has a ten-million-node budget. Each new proof file is replayed byte for byte before publication.

The [discovery pilot](round10/discovery-pilot.md) found no sixth class. All four artifacts reproduced on 16 workers. The full schedule uses seed 1010 and up to one million walks of 100,000 steps. Each ten-batch group contains three matched sets of 1,000 walks per strategy on the Round 9 trace (novelty at patience 512, plane replacements at 512 and 128) and 1,000 walks from the new rank-50 and rank-52 checkpoints at patience 32. The first uncatalogued batch triggers replay and a stop for verification.

Build from the repository root and stage an empty campaign directory with the results tree and three executables.

```bash
cargo build --release --locked --example gl_bounds --example rank47_escape --example round10
run=$(mktemp -d /tmp/recta-research/round10.XXXXXX)
cp -r results target/release/examples/{gl_bounds,rank47_escape,round10} "$run/"
```

The headless command in that directory is `./round10 --full`. Use `./round10 --proof` for the C5 stage alone. Submit through Agent Angel with the CPU profile and a session memo. Resume in the same directory with unchanged binaries and inputs. Completed files in `outputs/` are checkpoints. Use a separate directory for `--fixture`. The isolated Visualis layout check accepted one definition and four measurements. The fixture, telemetry-disabled run and resume agreed on all experiment outputs.

## Result — all five distance-four balls closed

The minimum total cost **over the union of the five catalog balls is 166 XORs**. Round 10 excluded all 242 residual cases. The C5 identity requires at least 13 helpers on the transpose, hence at least 34 + 13 = 47 gates. The [two input bounds](ROUND9.md) give 44 + 44 + 47 + 31 = 166. The other 459,574 indexed triples were closed by [Round 8](ROUND8.md). Across all 5 × 91,915 indexed triples, [C3](4x4x4_47_f2_157_166/) attains the lower bound. This result leaves the C5 identity itself in **166–168** and gives no bound on other classes, frames outside the balls or the minimum core cost. The separate C5 core record remains 153 at total 174. The 47 products are excluded from these XOR counts.

The [case log](round10/c5.jsonl) is ordered by parent and child index. For parents 0 through 4 the indices and masks match the depth cutoffs in the [previous partition](round9/campaign.json). The ordered child lists matched the original logs. Parent 5 (mask 3) replaces the single earlier budget cutoff with its full child list. The resulting partition contains 156 unsplit roots and 1,281 second-helper cases. Round 9 closed 1,195 cases and Round 10 closed the other 242. The number of open C5 frames went from 1,136 after Round 6 to 19, then 1, then 0.

| Parent | Cases excluded | Nodes | Largest case |
|---|---:|---:|---:|
| 0 | 6 | 10,575,390 | 2,221,291 |
| 1 | 10 | 10,523,263 | 2,052,903 |
| 2 | 10 | 8,649,242 | 1,976,181 |
| 3 | 3 | 5,152,095 | 1,903,404 |
| 4 | 2 | 3,083,677 | 1,757,122 |
| 5 | 211 | 14,756,522 | 1,170,134 |
| **Total** | **242** | **52,740,189** | **2,221,291** |

Every case replayed byte for byte and had zero depth cutoffs. Node counts exclude replays. The case log records the results of a computational proof. Checking the exclusions requires replaying the search. In a fresh staged directory, run the proof-only mode and compare `outputs/c5.jsonl` with `results/round10/c5.jsonl`.

## Discovery results

Run `6e782197-cce6-43a8-96fd-6c80cc912f72` completed in 714 seconds with 6,396 CPU seconds across the entire job, averaging 8.96 occupied logical CPUs. This was the fixed-assignment runner at `eded211`. Visualis reported zero pending, rejected or stale files. The [campaign totals](round10/campaign.json) exclude the pilot, fixture, replays and [independent Jacobian experiment](round10/tangent/README.md).

| Starts and strategy | Walks | Flips | Rank 47 | C3 | C4 | C5 | KM47 | AT47 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Trace, novelty 512 | 300,000 | 12,319,592,300 | 244,685 | 0 | 144,668 | 0 | 137 | 99,880 |
| Trace, plane shifts 512 | 300,000 | 9,673,685,079 | 267,945 | 0 | 176,855 | 0 | 308 | 90,782 |
| Trace, plane shifts 128 | 300,000 | 18,999,180,313 | 162,428 | 0 | 112,042 | 0 | 32 | 50,354 |
| Planes, plane shifts 32 | 100,000 | 131,623,826 | 99,873 | 33,041 | 0 | 33,422 | 33,410 | 0 |
| **Total** | **1,000,000** | **41,124,081,518** | **774,931** | **33,041** | **433,565** | **33,422** | **33,887** | **241,016** |

All hits passed 4,096 Brent equations and matched catalog classes. There was no new class or witness. On matched starts, plane shifts at patience 512 increased returns from 81.56% to 89.32% and KM47 hits from 137 to 308. Patience 128 gave 54.14% returns. Every successful walk from the plane-derived starts returned to its source class. A high return rate alone does not establish diversity.

The locked release check at `eded211` passed **133 tests**, zero failed, zero ignored, one filtered and zero warnings. The command was `cargo test --release --locked --offline -- --skip rank_48_flip_components`. The filtered test would repeat the prohibited single-split experiment. Cargo.lock matched the baseline.

The [Rust reconciler](round10/summarize.rs) checks case coverage, individual logs, trial ranges, paired source counts, rank histograms and class counts for all 1,000 batches. Two passes reproduced the report byte for byte. To check a completed run, set `run` to its directory and `serde_rlib` to the release serde_json library. The recorded build used `target/release/deps/libserde_json-f409634d8697189f.rlib`.

```bash
rustc --edition 2024 -O -C panic=abort -L dependency=target/release/deps \
  --extern serde_json="$serde_rlib" results/round10/summarize.rs -o "$run/summary"
(cd "$run" && ./summary) | cmp - results/round10/campaign.json
```
