# Round 5 — binary 4×4 rank 47

**166 is optimal through coupled GL distance four around each of the two seeds.** All 91,915 triples per seed have lower bound at least 166, and the identity attains it. This covers the balls defined in [Round 4](ROUND4.md), with free permutations of the four wires on each axis. Larger distances and other decompositions remain open. No new witness beat 166 total or 153 core.

The baseline was `684b3a7`. Seed 0 is [C3, 157/166](4x4x4_47_f2_157_166/) and seed 1 is [166b, 158/166](4x4x4_47_f2_158_166/). The counts are per seed and need not be disjoint. Costs exclude the 47 products. Each leg includes the basis and the core. Transposing the output back adds 47 − 16 = 31 XORs because all 47 products occur.

## Distance two

Frame 49 has primal columns (1,3,4,12) and paired dual columns (3,2,12,8) in the breadth-first order of [gl.rs](../crates/recta-core/examples/support/gl.rs). Frame 0 is the identity. At (49,0,0) both seeds have **L ≥ 44, R = 48, Pᵀ ≥ 44**, giving **at least 167**. Each outer leg has 37 nonunit targets and quotient dimension 8. Five helpers fail on each leg, raising 163 to 165. Six helpers also fail on each leg. R stays in its [certified identity coordinates](ROUND3.md). The outer bounds need not be attained.

| C3 triple | Initial | Final L,R,Pᵀ | 166b triple | Initial | Final L,R,Pᵀ | Both totals ≥ |
|---|---:|---|---|---:|---|---:|
| (49,0,0) | 163 | 44,48,44 | (49,0,0) | 163 | 44,48,44 | 167 |
| (4,5,0) | 164 | 42,49,44 | (4,0,11) | 164 | 44,49,42 | 166 |
| (12,8,0) | 164 | 42,49,44 | (12,0,6) | 164 | 44,49,42 | 166 |
| (4,8,0) | 165 | 43,49,44 | (4,0,6) | 165 | 44,49,43 | 167 |
| (12,5,0) | 165 | 43,49,44 | (12,0,11) | 165 | 44,49,43 | 167 |
| (0,44,0) | 165 | 45,48,43 | (0,0,16) | 165 | 43,48,45 | 167 |

The default `distance_two_optimality` test starts from nonunit counts alone, reconstructs all leg queries independently of the Round 4 cache and excludes strict savings on 1/1, 36/36 and **684/684** triples for each seed.

## Projection and exact extension

The [helper search](../crates/recta-core/examples/support/project.rs) assigns formal symbols to distinct noninput targets. Set input labels to zero and quotient by every triangle in D, initially the union of inputs and targets. Every gate defining a fresh value gives an independent equation in topological order, so a feasible helper set must eliminate the whole quotient.

For each x outside D with a pair representation, use the first pair to eliminate its symbol. Its individual gain is the rank of the other pair labels XOR the first, modulo the current span. The other equations are edges x+y=d in D and triples x+y=z of helpers. Three edges around a triangle sum to an old relation. A triple occupies three pairs, excluding any edge or second triple on those pairs. Enumerating all triangle-free graphs and compatible triple packings gives the following safe capacities.

| Remaining slots h | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Further rows C(h) | 0 | 0 | 1 | 2 | 4 | 7 | 11 |

In particular the four-helper formula cannot simply be extrapolated. Helpers without an anchor must spend equations eliminating their symbols. With k dimensions left, some anchored helper in any feasible completion must gain at least ceil(max(0,k−C(h))/h). Even when this is zero, the earliest remaining helper gate supplies an anchor. Enumerate qualifying helpers by descending gain. Add each selected value to D, extend the span and update pair profiles using the new value. Exclude earlier siblings only inside that branch. Every feasible set has a first qualifying member in this order.

Projection stops inconclusively at full rank. Exact mode checks closure of all selected values and targets from the inputs, continuing the search if closure fails. This implements the exact helper check in a different elimination order from the original peeled h5 solver. A node limit or an unsupported dimension never raises a bound. Validation includes the combinatorial enumeration, 40,488 comparisons to exact four-bit subset DP across three pools and budgets 0–6, and 300 planted DAGs with dependent and repeated inputs.

## Distance-four waterfall

The [replay](round5/gl_bounds.txt) rebuilds 56,247 leg entries per seed using the original screen. It joins 1, 36, 684, 8,772 and 82,422 triples at distances zero through four. The full frontier extends below the distance-two minimum of 163.

| Initial lower bound | 159 | 160 | 161 | 162 | 163 | 164 | 165 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C3 | 6 | 3 | 14 | 10 | 37 | 93 | 150 | 313 |
| 166b | 6 | 3 | 14 | 10 | 37 | 97 | 143 | 310 |

Sort both frontiers together by initial lower bound, then by the smallest unresolved helper budget above mandatory gates. Cache by seed, leg and ordered pair of permutation-quotiented frames. A direct closure requires a new exclusion on that triple. A cached closure needs only bounds already raised on other triples. Columns count frames, with each charged once.

| Pass | C3 direct | C3 cached | C3 open | 166b direct | 166b cached | 166b open |
|---|---:|---:|---:|---:|---:|---:|
| Projection through h4 | 91 | 112 | 110 | 90 | 110 | 110 |
| Projection through h5 | 35 | 57 | 18 | 35 | 57 | 18 |
| Exact through h4 | 0 | 0 | 18 | 0 | 0 | 18 |
| Exact through h5 | 0 | 0 | 18 | 0 | 0 | 18 |
| Projection through h6 | 8 | 10 | **0** | 8 | 10 | **0** |
| SAT fallback | 0 | 0 | 0 | 0 | 0 | 0 |

For each seed the h5 projection excluded 67 of 81 leg queries. Three hit the cap. The exact passes made four queries each, with three capped in the h5 pass. Of 15 final projection queries per seed, 13 excluded the budget and none hit the cap. The sums close even where an individual leg remains unresolved. No whole-frame gap survived to require SAT or basis exchange.

## Class search and rank-48 returns

The ten local rank-47 bundles match C3 (eight) or C5 (two). The read-only scan of the flip-graph catalog, fixtures, scheme files and run paths in `../rad` yielded one explicit 4×4×4 rank-47 scheme. The [comparison](round5/escape.txt) maps it to the [KM47 reference](../crates/recta-core/tests/fixtures/km47.scheme.txt) extracted from the Round 3 staged bundle. Transpose the row-major output into trace coordinates, rotate the legs left twice, then apply Gᵢ Aᵢ Gᵢ₊₁⁻¹ with matrices (0x4129,0x97b8,0x3f86), rows packed low nibble first. All 47 terms agree after sorting.

The comparator tries cycles and reversal with transposition. It filters the 20,160 matrices on each axis by the paired image and preceding kernel subspaces, then checks the complete transformed term multiset. Both 166 seeds are in C3. Triangle counts alone would be insufficient to establish this.

For each ordered pair of terms and leg, split one factor a into b and a+b using the other term's factor b. Use breadth-first traversal on sorted rank-48 multisets. For a common factor, the two ordered flips use the identity bc + de = (b+d)c + d(c+e) in tensor notation. Two common factors give an immediate reduction. No factor occurred more than twice in any visited state. A split borrowing neither part from an existing factor would allow only the immediate undo since the original factors are distinct on each leg. Every visited state and every distinct return passed all 4,096 Brent equations.

| Seed | Distinct splits | Rank-48 states | Max depth | Directed flips | Reductions | Distinct returns |
|---|---:|---:|---:|---:|---:|---:|
| 166b | 6,327 | 16,123 | 11 | 59,748 | 6,327 | 1 |
| C3 157/166 | 6,327 | 16,123 | 11 | 59,748 | 6,327 | 1 |
| C5 153/174 | 6,333 | 14,595 | 4 | 49,716 | 6,333 | 1 |
| KM47 | 6,336 | 15,351 | 6 | 54,804 | 6,336 | 1 |

All queues emptied before the 100,000-state limit. The only return was the starting multiset in each case. This excludes escape by the specified single split, pair flips and reduction. No new class required scoring. The best known 153 core and 166 total still belong to separate bundles.

## Verification and replay

From the repository root, the last command additionally needs the read-only sibling scheme. Both recorded outputs replayed byte for byte.

```sh
cargo test --release
cargo run --release --example gl_bounds -- --round5 4 \
  results/4x4x4_47_f2_157_166 results/4x4x4_47_f2_158_166 | cmp - results/round5/gl_bounds.txt
cargo run --release --example rank47_escape -- --hop 100000 \
  crates/recta-core/tests/fixtures/km47.scheme.txt \
  ../rad/matrix-multiplication-flip-graph/runs/20261128T0010Z-gpu-baseline-rust-core/results/4x4x4_r47_74cbbf40ebe01b5e.scheme.txt \
  results/4x4x4_47_f2_158_166 results/4x4x4_47_f2_157_166 results/4x4x4_47_f2_153_174 | cmp - results/round5/escape.txt
```

Implementation commits are `cbc2068` (projection and distance two), `f5ef9fe` (frontier replay) and `7af58e5` (class and flip checks). The release suite passed 112/112 with zero warnings. The pre-existing Cargo.lock change remains unstaged.

Next, screen distance five using the shared leg cache, try two interacting splits through rank 49 with symmetry reduction, and test the same whole-leg bounds around the strongest KM47 and AT47 coordinates.
