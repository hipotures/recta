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
