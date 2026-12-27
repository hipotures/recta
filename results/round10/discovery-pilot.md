# Round 10 discovery pilot

## Binary plane replacements

Choose three terms whose factors in one leg are x, y and x+y. Require the three factors on each remaining leg to be independent. In those two local bases the slices are E00, E11 and E22. Add the same 3 by 3 matrix Q to each. The tensor change is zero since x+y+(x+y)=0. Factor each changed slice into one or two outer products and expand them in the original bases.

The [catalog generator](../../crates/recta-core/examples/support/rewire.rs) enumerates nonzero binary shifts. It rejects unchanged terms and duplicate outer products and retains patterns with the most distinct factors across the two varying legs. The resulting 12, 6 and 14 patterns replace three terms by four, five and six respectively. Tests verify the common shift for each pattern and all 4,096 Brent equations on 342 sampled replacements across 114 checkpoints.

Mode `rewire` adds these replacements to the Round 9 novelty strategy. At entry, at rigidity and after a plateau, choose a rank increment uniformly among one through three within the remaining budget. Sample up to eight planes and four patterns per plane. A match with an outside term is preferred, especially when the factor combines multiple original vectors. Each added term costs one step and one unit in the lifts counter. Ordinary flips use their existing counter. The metrics include the histogram of plane moves by cost and how many such moves made at least one match with a new factor.

The separate `--planes` generator starts from C3, C5 and KM47. Each rank-50 checkpoint uses a single three-to-six replacement. Rank 52 uses a second three-to-five replacement touching the altered region. After each replacement, attempt 64 flips from the altered terms, favoring previously untouched partners. Reject reducing states. The final sorted checkpoint must be nonrigid, pass Brent, differ from its source by at least four missing original terms at rank 50 or six at rank 52, and be distinct within the generator invocation.

## Pilot results

| Input | Strategy | Walks | Flips | Rank 47 | C3 | C4 | C5 | KM47 | AT47 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Round 9 trace | [Novelty](discovery-pilot-control.jsonl) | 512 | 20,290,791 | 434 | 0 | 254 | 0 | 0 | 180 |
| Round 9 trace | [Plane shifts](discovery-pilot-rewire.jsonl) | 512 | 16,353,978 | 454 | 0 | 298 | 0 | 0 | 156 |
| Rank 50 and 52 | [Plane shifts](discovery-pilot-planes.jsonl) | 512 | 124,150 | 512 | 170 | 0 | 156 | 186 | 0 |

All hits matched catalog classes. Each of the 512 hits from generated checkpoints returned to its source. For the trace, 22,295 of 22,301 replacements produced at least one fresh outside match. The paired strategies use the same starting checkpoints and trial IDs. Counts cover only the recorded pilot, excluding development checks and replays.

## Replay

Run from the repository root with the release example built. Each file below matched byte for byte on replay. The 192 generated checkpoints occupy successive 32-row groups in rank order, then source order C3, C5, KM47.

```bash
set -eo pipefail
export RECTA_THREADS=1
x=target/release/examples/rank47_escape
r=results/round10
for rank in 50 52; do
  "$x" --planes 1010 32 "$rank" results/4x4x4_47_f2_157_166 results/4x4x4_47_f2_163_168 results/round6/KM47
done | cmp - "$r/planes.jsonl"
"$x" --mix novel results/round9/trace.jsonl 1010 0 512 100000 512 | cmp - "$r/discovery-pilot-control.jsonl"
"$x" --mix rewire results/round9/trace.jsonl 1010 0 512 100000 512 | cmp - "$r/discovery-pilot-rewire.jsonl"
"$x" --mix rewire "$r/planes.jsonl" 1010 0 512 100000 512 | cmp - "$r/discovery-pilot-planes.jsonl"
```
