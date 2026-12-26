# Square-basis additive search from b6e12b0

Each final comparison holds the rank, field, core dimensions and source decomposition fixed up to basis and sign choices. Counts exclude the fixed rank products. A one-shot operation is a binary addition or subtraction, a unary negation or a scalar operation, including a shift. Core cost excludes all three boundary transforms. The floor is the distinct-form bound for the given decomposition from `verify-bundle`. Other tensor decompositions can have different floors.

## Verified changes

Each pair of triples gives one-shot operations / binary additions or subtractions / unary negations. Only the last row has shifts, 14 before and 4 after. The last column gives the search arguments for each pass. The three 3×4×4 rational sign-only intermediate bundles at 151, 160 and 150 each save exactly three negations without changing any addition count. Run `cargo test --release -p recta-core --test square_basis` to check all 16 bundles.

| Witness | Core | Before | After | Saved | Brent | Passes |
|---|---:|---:|---:|---:|---:|---|
| [3x3x3_23_f2_51_57](3x3x3_23_f2_51_57/) | 51 → 51 | 58/58/0 | 57/57/0 | 1 | 729/729 | `10 8 0` |
| [3x3x3_23_q_51_57](3x3x3_23_q_51_57/) | 51 → 51 | 59/59/0 | 57/57/0 | 2 | 729/729 | `10 8 0` |
| [2x4x4_26_f2_68_91](2x4x4_26_f2_68_91/) | 68 → 68 | 94/94/0 | 91/91/0 | 3 | 1024/1024 | `10 8 0` |
| [2x4x4_26_q_72_93](2x4x4_26_q_72_93/) | 74 → 72 | 108/108/0 | 93/93/0 | 15 | 1024/1024 | `10 8 0` |
| [3x4x4_38_f2_109_126](3x4x4_38_f2_109_126/) | 109 → 109 | 133/133/0 | 126/126/0 | 7 | 2304/2304 | `10 8 0` |
| [3x4x4_38_q_111_127](3x4x4_38_q_111_127/) | 111 → 111 | 154/151/3 | 127/127/0 | 27 | 2304/2304 | `10 8 0` then `8 5 10` |
| [3x4x4_38_q_123_135](3x4x4_38_q_123_135/) | 124 → 123 | 163/160/3 | 135/135/0 | 28 | 2304/2304 | `10 8 0` then `8 5 10` then `10 5 8` |
| [3x4x4_38_q_122_134](3x4x4_38_q_122_134/) | 127 → 122 | 153/150/3 | 134/134/0 | 19 | 2304/2304 | `12 7 6` then `8 5 10` then `10 5 8` |
| [4x4x4_47_f2_153_174](4x4x4_47_f2_153_174/) | 153 → 153 | 191/191/0 | 174/174/0 | 17 | 4096/4096 | `14 8 20` then `8 5 10` |
| [4x4x4_48_f2_154_175](4x4x4_48_f2_154_175/) | 154 → 154 | 205/205/0 | 175/175/0 | 30 | 4096/4096 | `14 8 20` |
| [4x4x4_49_f2_132_156](4x4x4_49_f2_132_156/) | 132 → 132 | 184/184/0 | 156/156/0 | 28 | 4096/4096 | `10 8 0` |
| [4x4x4_49_q_132_156](4x4x4_49_q_132_156/) | 132 → 132 | 170/170/0 | 156/156/0 | 14 | 4096/4096 | `10 8 0` |
| [4x4x4_48_q_169_212](4x4x4_48_q_169_212/) | 216 → 169 | 325/264/47 | 212/208/0 | 113 | 4096/4096 | `18 13 4` |

The two rank-49 cores reach the per-decomposition floor of 132. The rank-47 core remains 153 against a floor of 124. Its two passes examined 347,642 candidate masks, deduplicated within each leg and pass. The second pass reduced the output transform from four XORs to three. The 174 total still exceeds the catalog's 166 standard-basis reference. The rational rank-49 total ties the catalog's 156 standard-basis reference. Comparisons here concern square alternative bases and do not establish global records.

### Recovering the rank-48 rational input

The original `4x4x4_48_201_d16_169` has ALT_P in 48×16 orientation and a CoB_P SLP that disagrees with its companion SMS. Leave those originals unchanged. Copy only the six SLPs to a fresh directory, transpose ALT_P against its SMS and verify the resulting six SLPs over Q. That yields the baseline in the table. Apply `sign-absorb` first to obtain 169 core and 109 boundary operations with zero negations. The exchange run then yields 169 and 43. The distinct `48_203` catalog bundle verifies at 169 and 39 and remains better.

```sh
src=results/4x4x4_48_201_d16_169
raw=/tmp/recta-research/recovered
mkdir -p "$raw"
cp "$src"/*.slp "$raw"/
target/release/recta transpose "$src/48_201_d16ALT_P.slp" --matrix "$src/48_201_d16ALT_P.sms" --ring q --out "$raw/48_201_d16ALT_P.slp" --no-telemetry
target/release/recta verify-bundle --dir "$raw" --ring q --dims 4x4x4 --no-telemetry
target/release/recta sign-absorb --bundle-dir "$raw" --out-dir "$raw-signed" --dims 4x4x4 --no-telemetry
target/release/examples/basis_exchange "$raw-signed" 4x4x4 q "$raw-result" 18 13 4
```

## Reproduction

Except for the recovered rank-48 rational input, use the read-only `20261225-*` directories under `../adaptive-tensor-search/runs`. Match dimensions, ring, rank and initial core/total in the table. The rank-47 and rank-48 binary names start with `4x4-`. The output folders contain six standalone SLPs. Recompute every matrix directly from its SLP so that no stale SMS file supplies a factor.

```sh
cargo build --release -p recta-cli
cargo build --release --example basis_exchange -p recta-core
target/release/examples/basis_exchange \
  ../adaptive-tensor-search/runs/20261225-4x4-47-f2-recta-153-191 \
  4x4x4 f2 /tmp/recta-research/pass1 14 8 20
target/release/examples/basis_exchange \
  /tmp/recta-research/pass1 4x4x4 f2 /tmp/recta-research/pass2 8 5 10
target/release/recta verify-bundle --dir /tmp/recta-research/pass2 --dims 4x4x4 --ring f2 --no-telemetry
```

The last three arguments are beam width, maximum exchange depth and number of optional pair sums. Use a fresh output directory for each pass. Each subsequent pass starts from the preceding winner and rebuilds the dictionary. One thread is sufficient.

## Mechanics and limits

* Trace both SLPs of each leg into the original input coordinates. Use the transposed pair for P, restoring the rank-minus-output-dimension accumulation on emission. Intern equal vectors up to sign. For the dyadic boundary use half units, with two-element relations for doubling and halving. Cores are additive. The example handles at most 16 coordinates and 127 distinct forms per leg.
* For every relation ±x ±y ±z = 0, any two known forms give the third in one signed operation. For each trial basis B, close the unit inputs onto B and B onto the required rows separately. Delete optional helpers in reverse dictionary order whenever closure still succeeds. The witness stores one legal parent pair for every retained form. All target rows lie in the span of B, and these rows span the whole leg by the matrix product tensor equations. Consequently a successful square B is invertible. In the integral case where the original rows generate the full integer lattice, signed reconstruction also certifies unimodularity.
* Explore one-coordinate exchanges, retaining a beam ordered by core gates then boundary gates. Discard paths more than one core gate above the starting cost. A fixed dictionary, deletion order and beam can miss better circuits. This search gives upper bounds. The binary square search in `cob_f2.rs` screens on transformed row weight before Boyar–Peralta synthesis. Here the beam ranks whole circuits, including shared intermediates.
* Assign a Boolean polarity to each SSA wire. A copy or positive scale preserves polarity and negation reverses it. For a binary gate let x and y be the operand polarities after complementing y for subtraction. The result z must equal at least one of x,y. The clauses are (x ∨ y ∨ ¬z) and (¬x ∨ ¬y ∨ z). Equate matched basis polarities, enforce Lᵣ ⊕ Rᵣ = Pᵣ for each product and fix the external wires. Thus basis signs cancel and every rank-one term keeps its sign. This is a feasibility test for zero negations on the fixed SSA graphs. Unsupported expressions or timeouts retain the local fallback. Every published orientation passes exact Brent verification.

## Exact window reductions

Once no pending target is an XOR of two pool values, an irredundant completion must start with a new helper. Equal helper values give exactly the same residual problem. For h4, enumerate each distinct first value in P² outside P and zero, peel all now reachable targets and pass the rest to the existing h3 solver. Peeling a required value early merely moves its computation forward and can only increase the available pool. Slack is permitted. The implemented h4 branch caps the input dimension at 16, pool size at 32 and remaining targets at 16. The solver still honors `--max-helpers 3`.

For the dual lower bound, write T = XP over 𝔽₂, where P has the n unit inputs first, all remaining pool values are free and T has m pending rows. Enumerate the m(|P|−n) coefficient bits on the additional columns of X, up to 16 bits. The identity block uniquely fixes the other columns. For a particular X let u count its nonzero columns and d count distinct columns of weight greater than one. In a pruned circuit using s pool wires and q gates, reverse the edges and sum the adjoints. There are 2q + m incoming contributions across s + q live nodes, so the transpose costs at most q + m − s. Since s ≥ u and the d distinct non-unit transposed outputs require d gates, q ≥ u + d − m. Reject only when every assignment violates the budget. This applies at arbitrary helper depth. Larger unresolved instances fall back to the original SAT path.

Run `cargo test --release -p recta-core --lib compare_hard_windows -- --nocapture`. The test embeds the residual pools and targets. Baseline is the Kahn-ordered, algebraically tightened CNF with single-thread Nodus, native XOR disabled, budget 2,000 conflicts per probe. Each baseline stopped at its cap. All eight reductions proved UNSAT before encoding, so each used zero SAT variables, clauses and conflicts. The figures below are avoided CNF work. Algebraic enumeration still consumes work.

| Source leg | Helpers | Variables | Clauses | Binary |
|---|---:|---:|---:|---:|
| 47 CoB L | 4 | 1,732 | 14,101 | 8,853 |
| 47 CoB R | 4 | 1,678 | 13,557 | 8,417 |
| 48 CoB P | 4 | 2,056 | 17,261 | 11,378 |
| 26 ALT R | 4 | 2,002 | 16,733 | 10,956 |
| 38 ALT R | 4 | 3,985 | 39,011 | 23,818 |
| 47 CoB L | 5 | 1,904 | 15,738 | 9,440 |
| 47 CoB R | 5 | 2,007 | 16,930 | 9,665 |
| 47 CoB L | 6 | 2,237 | 19,269 | 10,649 |
| **Total** | | **17,601** | **152,600** | **93,176** |

An independent subset DP enumerates all reachable sets of the 11 nontrivial four-input vectors and minimizes over supersets. All 2,047 nonempty target sets agree at each budget h0 through h4. Separate cases exercise a dependent pool and a tight h4 witness. The UNSAT results concern only the specified windows with their frozen prefixes.


## Limits and rejected variants

* The old paired sign moves accepted zero steps on all three rational 3×4×4 inputs. The same signs have to agree across several product and basis boundaries. Joint feasibility removed all nine negations.
* Increasing width and adding 20 frequent pair forms at depth 8 left 3×3×3 and 2×4×4 unchanged relative to the width-10 run without extras. Frequency does not measure whether a helper can be removed after closure.
* Simply allowing every original input as a core helper sometimes crowded out good paths. The greedy reverse deletion order can retain a larger inclusion-minimal helper set. On the 174 rank-47 winner the unrestricted trial at width 10, depth 6 and six new forms exhausted both input beams after only 849 candidates each.
* For the 208-operation rational rank-48 catalog entry neither the 10/8/0 nor the 12/8/10 trial found a strict improvement. The 212-operation recovery concerns a different source.
* Next try exact helper-subset selection on small dictionaries, cache equivalent h3 suffixes across related windows, and enumerate dual coefficients with incremental lower bounds when more than 16 bits are free.

## Reading

[Alternative Bases for New Fast Matrix Multiplication Algorithms](https://epubs.siam.org/doi/abs/10.1137/1.9781611979084.24) treats decomposition and recursion ordering. [eSLIM](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.SAT.2024.23) uses exact local circuit resynthesis. [Anders et al.](https://arxiv.org/abs/2511.16637) study certifying symmetry orders with auxiliary variables. The value branching and dual bound here operate before CNF construction.
