# Round 8 — binary 4×4 rank 47

**Only the C5 identity remains open at total cost below 166.** The [residual screen](round8/c5.txt) closes 18 of the 19 frames left by [Round 7](ROUND7.md). This covers 459,574 of 459,575 indexed triples across the five distance-four balls. The search for new decompositions has yielded no new class or witness in the pilot. C5 still has separate verified records of [163 core / 168 total](4x4x4_47_f2_163_168/) and [153 core / 174 total](4x4x4_47_f2_153_174/).

## Residual certificate

Recompute only distance zero and one of C5 using the Round 7 focus budgets. For the 19 survivors, [match input wires](../crates/recta-core/examples/support/residual.rs) by backtracking, checking equality of the projected row multisets after each assignment. A full permutation and a target reordering preserve XOR gate cost in both directions. The 39 indexed maps give five orbits. Share the strongest lower and cheapest upper bound in each orbit.

The [search](../crates/recta-core/examples/support/project.rs) retains the Round 7 positive-gain branching rule. At a zero cutoff, close the known values D from the inputs under reachable XORs inside D. Any successful completion that still needs helpers has an earliest helper outside D. Both its predecessors belong to this closure, even if some previously chosen helpers remain unreachable. Thus only outside XORs of reachable pairs need be tried here. Branches exclude earlier siblings. Through six helpers, require actual reachability of all targets for success.

At the root with h ≥ 6, take an independent family of mixed equations modulo all equations with at most one outside helper. Let E count edges, T count triples, eᵢ denote edge degrees and M be the largest individual projected gain. For two helpers x,y with r common edge-neighbors w, each path gives the representation x+y = (x+w)+(w+y) in D. Subtract the first path from every other one. The r−1 four-cycles are independent modulo the old equations because each has a private edge in the independent family. Their labels therefore require r−1 ≤ M. If x+y belongs to D, the differences already vanish and r ≤ 1.

An edge or a triple occupies each of its pairs exclusively and precludes common neighbors on them by the Round 7 argument. Counting ordered paths of length two gives

    Σ eᵢ(eᵢ−1) ≤ (1+M) [h(h−1) − 2E − 6T].

For each E minimize the left side by balancing degrees with sum 2E. [Maximize E+T](../crates/recta-core/examples/support/cycles.rs) subject to this necessary inequality and the old floor(h²/4) bound. At identity this reduces the mixed capacity from 9 to 8 for h=6 and from 30 to 27 for h=11. Above six helpers the rank search stops after at most six selections. At this cutoff it also partitions profiles by gain ≥2 versus ≤1, overestimating the span of high-only mixed relations and allowing all high profiles as predecessors for low ones. A limit never proves exclusion.

The refined test matched subset DP on 40,488 mask, pool and budget cases. Additional checks covered all 2,047 four-input target sets of nonunit forms, 4,701 and 23,236 sets attainable within four gates on five and six inputs, 400 planted cases with 7–16 helpers, and 63 legs of 21 verified bundles. No feasible cost was excluded.

| Multiplicity | Orbits of L, R, P transpose | Bound before | Bound after |
|---:|---|---:|---:|
| 6 | 1, 1, 3 | 164 | 45 + 45 + 45 + 31 = 166 |
| 12 | 0, 2, 4 or 2, 0, 4 | 165 | 43 + 45 + 47 + 31 = 166 |
| 1 | 0, 0, 3 | 162 | 43 + 43 + 45 + 31 = 162 |

Orbits 1 and 2 both exclude five helpers. The identity input h=6 and output h=11 hit the pilot caps. The bound concerns total cost only.

## Descent pilot

The [walker](../crates/recta-core/examples/support/mix.rs) calls a term mixed if it cannot be confined to one coherent triple of 2×2 blocks. Guided trials sample four moves one quarter of the time and favor an increase in mixed terms. Rigidity or long stalls can trigger interacting lifts of 2–5 ranks, capped at five above the best rank. Plain trials use single lifts and a cap of three. Full twists change all eight inner Strassen bases independently. Partial twists apply one transvection on one axis of one random block. Elite restarts retain up to twelve nonrigid states at ranks 49–53 distinguished by rank, mixed count and active masks' sizes. Hybrid combines partial twists with restarts. Path mode samples intermediate ranks 50–55 from two verified public paths and uses restarts.

Each mode used 64 trials with the same seed and budgets. The [block](round8/mix.jsonl) and [branch](round8/branches.jsonl) logs give 448 walks and 38,343,675 flips excluding probes and replays. Counts at 49 describe the first visit per walk. Profiles use independent triangle counts and matrix ranks. Profile counts do not classify isomorphism.

| Mode | First visits to 49 | Nonrigid among them | Profiles at minimum 49 | Hits at 47 |
|---|---:|---:|---:|---:|
| Plain | 64 | 0 | 30 | 0 |
| Guided | 63 | 0 | 28 | 0 |
| Full twist | 0 | 0 | 0 | 0 |
| Partial twist | 58 | 10 | 41 | 0 |
| Elite | 63 | 0 | 29 | 0 |
| Hybrid | 58 | 8 | 40 | 0 |
| Path | 52 | 52 | 0 | 52 |

Every hit passed 4,096 Brent equations. Both distinct sorted multisets matched AT47 by exact equivalence. The other four classes had zero hits. The full twist never improved on 56. Partial twists and path restarts are the two candidates for the larger batch.

## External data and replay

[Exact comparisons](round8/public.txt) on 22 public inputs gave 14 KM47, seven AT47 and one C3. The 19 [Linz files](http://www.algebra.uni-linz.ac.at/people/mkauers/matrix-mult/solutions/444/47/) account for 13, five and one respectively, consistent with [Appendix B.1](https://hexagonmath.org/pdf/2611.00375v2#page=22). We did not independently process the larger archive discussed there. The additional inputs are a [binary scheme](https://github.com/jakobmoosbauer/flips/blob/e31a0a0f0d2577cee5da047ca7dcae0c61992e40/solutions/444-47-mod2.exp) and [two paths](https://github.com/dronperminov/flip-graph-paths/tree/140cf188984b2302c0766b4f6f7516fbbd3503cc/data/paths/4x4x4). The parser checks Brent after every path operation. All four pilot logs matched byte for byte on replay.

Run from the repository root in Bash. The Linz directory is unversioned and served over HTTP. Treat expressions as data and check the resulting equivalences.

```bash
set -eo pipefail
export LC_ALL=C
cargo build --locked --release --example gl_bounds --example rank47_escape
x=target/release/examples
r=results/round8
d=$(mktemp -d /tmp/recta-research/round8.XXXXXXXX)
mkdir "$d/kauers"
base=http://www.algebra.uni-linz.ac.at/people/mkauers/matrix-mult/solutions/444/47
for f in $(awk -F'[/ ]' '/^kauers\// {print $2}' "$r/public.txt"); do
  src=$(echo "$f" | sed -E 's/-(s1|s2|w1|w2)\.exp$/.exp-\1/')
  curl -fsS "$base/${f:1:2}/$src" -o "$d/kauers/$f"
done
gh api 'repos/jakobmoosbauer/flips/contents/solutions/444-47-mod2.exp?ref=e31a0a0f0d2577cee5da047ca7dcae0c61992e40' \
  -H 'Accept: application/vnd.github.raw+json' > "$d/km.exp"
for suffix in nearest AlphaTensor; do
  gh api "repos/dronperminov/flip-graph-paths/contents/data/paths/4x4x4/4x4x4_m47_Z2_$suffix.json?ref=140cf188984b2302c0766b4f6f7516fbbd3503cc" \
    -H 'Accept: application/vnd.github.raw+json' > "$d/$suffix.json"
done
c=results/4x4x4_47_f2_163_168
"$x/rank47_escape" results/4x4x4_47_f2_157_166 results/round6/C4 "$c" \
  results/round6/{KM47,AT47} "$d"/km.exp "$d"/kauers/*.exp "$d"/{nearest,AlphaTensor}.json |
  sed "s|$d/||g" | cmp - "$r/public.txt"
"$x/gl_bounds" --residual "$c" 2000000 10000 | cmp - "$r/c5.txt"
for m in plain guided twist partial elite; do
  "$x/rank47_escape" --mix "$m" 808 0 64 100000 512
done | cmp - "$r/mix.jsonl"
{
  "$x/rank47_escape" --mix hybrid 808 0 64 100000 512
  "$x/rank47_escape" --mix path "$d" 808 0 64 100000 512
} | cmp - "$r/branches.jsonl"
```
