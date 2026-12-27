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
