# Round 12 — finite changes on two factors

The pilot reached C3 from a rank-52 checkpoint on the Round 9 C4 trajectory. This is a transition to a known class. The corresponding unmodified checkpoint reached C4, KM47 and AT47 on the comparison trials. No new class appeared in the pilot.

## Conditional quadratic solve

For each term choose one fixed factor and one factor X to perturb. Use the same remaining axis Y for all terms. Let M have one 256-bit column per term, formed by the outer product of the two factors opposite Y in cyclic order. Stack the Y factors as rows of a matrix. The tensor in this flattening is MY. With the new columns M′ and Y corrections D the exact condition over the binary field is

    M′ D = (M + M′) Y.

The term (M + M′) D is quadratic in the changes. The [solver](../crates/recta-core/examples/support/quadratic.rs) samples changes of X using the [Brent kernel](round10/tangent/README.md) with the fixed factors pinned and one set bit pinned in each X. For each assignment it starts from directions independent modulo the scaling, trace and local flip directions, mixing in up to four more restricted kernel vectors. Only their X components are retained. The solver recomputes D by Gaussian elimination on 256 rows carrying 16 right-hand sides together. It sets free corrections to zero. Consistency is decided exactly for the chosen X. The sampling and choice of one correction per consistent system leave other solutions unexplored.

Reject zero factors and require a nonzero quadratic term. In particular the linearized equation alone fails for this aligned change. Require at least one new term sharing fewer than two factors with every old term, ruling out a one-factor change even after reordering. Verify all 4,096 Brent equations. For m modified terms, take the binary rank of the m individual tensor differences in 4,096 coordinates. Rank m−1 guarantees that no proper nonempty subset of those changes preserves the tensor in this alignment. This does not rule out paths through other intermediate decompositions.

Keep up to four distinct nonrigid starts without an immediate reduction per input, prioritizing the number of modified terms and then the number with changes on both axes. The output is sorted. For each output position, parent_index identifies its original term. Source indices count eligible inputs from zero. The same seed and source index give the same stream regardless of worker assignment.

## C3 transition

With seed 1212 and 48 slot assignments per input, 114 trace starts gave 154,368 proposals, including repeated samples. Of these, 39,581 conditional systems were consistent, 5,471 had a nonzero quadratic term, 4,213 passed the nonzero and new-term checks and 2,005 passed the subset test. Filtering and deduplication gave 404 eligible checkpoints. One and sixteen workers reproduced this stream byte for byte.

[Output 188](round12/bridge.jsonl) comes from eligible source 48 at rank 52. Eleven terms stayed fixed, 37 changed on one factor and four on two. The 41 differences have rank 40. [Pilot](round12/pilot.jsonl) trial 392 reached C3 in 23,943 flips. The regression test reconstructs the mapping and the sampled walk. In trace order the endpoint maps to the 157/166 C3 representative by matrices (2619, f62c, b895) in hexadecimal with no rotation or reversal. The small exhaustive test compares consistency against all two-bit output assignments for 1,536 systems across all three axis choices.

| Input | Trials | Flips | Rank 47 | C3 | C4 | C5 | KM47 | AT47 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [404 starts](round12/pilot.jsonl) | 512 | 17,762,906 | 452 | 1 | 290 | 0 | 0 | 161 |
| [Original 48](round12/parent.jsonl) | 1,024 | 32,928,083 | 945 | 0 | 795 | 0 | 1 | 149 |
| [Sorted original 48](round12/sorted.jsonl) | 1,024 | 32,833,687 | 956 | 0 | 791 | 0 | 0 | 165 |
| [Changed 188](round12/child.jsonl) | 1,024 | 12,356,046 | 1,021 | 1,021 | 0 | 0 | 0 | 0 |

The last three rows use the same trial IDs. Sorting the input alone changes individual walks. The counts do not establish that other endpoints are impossible. The table excludes replays, exploratory checks and the telemetry fixture.

## Full campaign design

The [runner](../crates/recta-cli/examples/round12.rs) regenerates and byte-replays every generated pool. It uses 16 workers and up to 200 groups of five 1,000-walk batches with seed 1221, rewire patience 512 and a 100,000-step limit. Each group uses the same range of trial IDs in all five arms. Each starts at 1000 times the zero-based group number. Only the first two arms match parent indices. The first uncatalogued batch triggers byte replay and a stop for independent review.

| Slot | Pool | Records |
|---|---|---:|
| 0 | Round 11 one-factor controls, repeated to match each child | 1,540 |
| 1 | Two-factor changes on those one-factor starts | 1,540 |
| 2 | Two successive two-factor changes from the trace | 1,555 |
| 3 | Deduplicated changes affecting at least 16 terms from the extended trace search and slots 1 and 2 | 129 |
| 4 | An additional two-factor change from slot 3 | 515 |

The isolated five-batch fixture reproduced with telemetry disabled and after resume. Visualis validated one definition and four files totaling 9,482 bytes. Replaying completed checkpoints took 85 ms with telemetry and 78 ms without in a single short comparison.

## Reproduction

Build the examples with `cargo build --release --locked --example rank47_escape --example round12`. From the repository root, replay the pilot with the following commands. For the full run copy the two binaries and results tree into a fresh directory, then submit `./round12 --full` through Agent Angel. Resume with the same inputs and outputs directory. Keep `--fixture` separate.

```bash
set -euo pipefail
x=target/release/examples/rank47_escape
r=results/round12
d=$(mktemp -d /tmp/recta-research/two-factor.XXXXXX)
export RECTA_THREADS=16
"$x" --quadratic 1212 48 results/round9/trace.jsonl > "$d/one.jsonl"
grep '"eligible":true' "$d/one.jsonl" | sed -n '189p' | cmp - "$r/bridge.jsonl"
"$x" --mix rewire "$d/one.jsonl" 1212 0 512 100000 512 | cmp - "$r/pilot.jsonl"
grep '"eligible":true' results/round9/trace.jsonl | sed -n '49p' > "$d/parent.jsonl"
jq -c '.state|=sort' "$d/parent.jsonl" > "$d/sorted.jsonl"
cp "$r/bridge.jsonl" "$d/child.jsonl"
for i in parent sorted child; do
  "$x" --mix rewire "$d/$i.jsonl" 1212 512 1024 100000 512 | cmp - "$r/$i.jsonl"
done
```

## Completed campaign

**No sixth class or new witness was found.** Run `d857a699-d763-4f93-bf85-48a63e5c38ad` at `8d5a71a` completed all 1,000 batches. The walker checked 4,096 binary Brent equations per hit and matched all 690,975 hits to the catalog. No walk reached C5. The [full counts](round12/campaign.json) exclude the pilot, exploratory trials, fixture and replays.

| Arm | Walks | Flips | Rank 47 | C3 | C4 | C5 | KM47 | AT47 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Linear control | 200,000 | 6,915,669,852 | 174,310 | 0 | 91,262 | 0 | 169 | 82,879 |
| Quadratic after linear | 200,000 | 8,238,613,289 | 159,192 | 0 | 88,304 | 0 | 161 | 70,727 |
| Two quadratic changes | 200,000 | 7,482,421,084 | 168,167 | 520 | 106,755 | 0 | 211 | 60,681 |
| Large changes | 200,000 | 13,807,859,324 | 88,335 | 1,505 | 14,576 | 0 | 37 | 72,217 |
| Descendants of large changes | 200,000 | 12,664,278,680 | 100,971 | 1,566 | 17,459 | 0 | 6,051 | 75,895 |
| **Total** | **1,000,000** | **49,108,842,229** | **690,975** | **3,591** | **318,356** | **0** | **6,629** | **362,399** |

### Matched comparison

The extra quadratic change lowered the rank-47 hit rate from 87.155% to 79.596%, a drop of 7.559 percentage points. Neither paired arm reached C3 or C5. Of 1,540 matched indices, 311 had different observed destination sets. The child gained a class at 145 indices and lost one at 166. Controls can repeat across indices.

At least **23,634 paired trials** reached two different catalog classes. For each batch and start index let n be the number of paired visits, a and b the two class histograms, A and B their hit totals. At least A + B − n pairs hit on both sides. At most Σ min(aᵢ,bᵢ) agree on a class. Sum the positive parts of the difference over batch and index. The logs do not identify the exact outcome of every pair.

### Trace checkpoint 48

All C3 hits and 6,021 of 6,629 KM47 hits descend from the same **rank-52 checkpoint at trace index 48**. Its 19,569 sampled descendants across all arms gave 3,591 C3, 2,404 C4, 6,021 KM47 and 398 AT47 hits. This is the only original trace index with four observed classes across its family. No individual start in any arm reached four classes. The sampling weights differ substantially across families.

* The [pilot change](round12/bridge.jsonl) is first[188] and large[10]. It and its children account for all C3 hits. Every successful return from these nine records reached C3.
* A different route from trace[48] goes through linear[220]. Its four control entries gave 378 C4 and 59 AT47 hits in 470 walks. Applying a quadratic change to 41–44 terms produced after_linear[873–876], also stored as large[65–68]. They gave zero hits in the paired 470 walks and zero in the large arm's 6,206 walks.
* A further quadratic change of 41–43 terms produced deep[260–275]. Their 6,284 walks yielded **6,017 KM47 hits** and zero other rank-47 classes. These 16 descendants account for 99.44% of the final arm's KM47 returns. The other 31 records that reached KM47 contributed only 34 returns.

The data motivate testing additional changes from intermediate states that had no immediate return. A follow-up should compare those states with equally sampled successful parents at the same rank, count distinct destinations by original trace index, and hold out checkpoint 48 when evaluating whether the effect generalizes. The observed paths do not establish that the components are disjoint under ordinary flips or that a sixth class exists.

### Verification and replay

The [independent Rust check](round12/summarize.rs) recomputed all 4,096 tensor entries on 4,456 retained quadratic records across five generated files. It checked the term mappings, nonzero linear residual, new-term requirement and rank of the aligned differences. It reconstructed the large pool and checked matched source counts, trial boundaries, class totals and rank histograms. Two passes reproduced the report byte for byte. All eight pool files matched the isolated fixture. With `run` set to the completed directory and `serde_rlib` to the release serde_json library, run the following from the repository root.

```bash
rustc --edition 2024 -O -C panic=abort -L dependency=target/release/deps \
  --extern serde_json="$serde_rlib" results/round12/summarize.rs -o "$run/summary"
(cd "$run" && ./summary) | cmp - results/round12/campaign.json
```

Agent Angel recorded 703 seconds elapsed and 10,460.41 CPU seconds, an average of 14.88 logical CPUs or 93.0% of the 16-worker budget. Visualis reported zero pending, rejected or stale files. The locked offline release check passed **139 tests**, with zero failures, zero ignored, one filtered and zero warnings. The command was `cargo test --release --locked --offline -- --skip rank_48_flip_components`. The filtered test would repeat the prohibited single-split experiment. Cargo.lock matched the baseline.
