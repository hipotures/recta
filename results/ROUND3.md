# Round 3 — binary 4×4 rank 47

Starting at cc45678. All costs exclude the 47 products. Every row uses square 16-wire bases, binary XORs, zero unary negations and six SLPs. Core and total minima can belong to different circuits.

| Bundle | Core L,R,P | Basis L,R,P | Core / total | Brent |
|---|---|---|---|---|
| [C5 core](4x4x4_47_f2_153_174/) | 38,38,77 | 9,9,3 | 153 / 174 | 4096/4096 |
| [C5 total](4x4x4_47_f2_163_168/) | 43,43,77 | 1,1,3 | 163 / 168 | 4096/4096 |
| [PLinOpt 166b](4x4x4_47_f2_158_166/) | 39,47,72 | 4,1,3 | 158 / 166 | 4096/4096 |
| [C3 from 166](4x4x4_47_f2_157_166/) | 40,47,70 | 4,1,4 | **157 / 166** | 4096/4096 |
| [From 166b](4x4x4_47_f2_156_167/) | 39,47,70 | 4,3,4 | **156 / 167** | 4096/4096 |
| [C3 from d16](4x4x4_47_f2_154_174/) | 39,45,70 | 9,7,4 | **154 / 174** | 4096/4096 |

The 166 tie saves one core gate. The 167 result saves two at a cost of one total gate versus 166b. The last row improves the sibling catalog's C3 d16 seed from 155/222 by 1/48 and is dominated across classes by C5. Neither strict threshold was broken. R reached 45 on C3 and P reached 70. L held at 39 or more on these C3 searches. In the 166b frame, a smaller L boundary must increase the L core if their sum is already 43.

## Fixed-coordinate lower bounds

For 166b the 47 distinct forms in each leg give the square core floor 31+31+62=124. The excesses 8,16,10 count non-target signals including basis inputs. The target triangle ranks are 23,7,23. The two outer dictionaries each have 86 double and 16 triple representations. R has 95 double, 20 triple and 7 quadruple. All 16 R helpers have multiple representations. Five P helpers have only one. R needs 24 more independent relations after target triangles, versus 8 on L and P. The asymmetry persists after moving boundary gates.

The two 166 frames have **exact** separate-leg XOR optima of (43,48,44) and (44,48,43) in L,R,P-transpose order. Compose each pair of SLPs for the upper bound. With 6,4,6 unit targets respectively, ask for one fewer gate with an empty prefix. All six queries are UNSAT. In particular R has 43 non-unit targets, leaving four helpers for a 47-gate attempt. After peeling, 28 targets remain. All 380 first helpers fail by projection in each frame. Transposing a pruned output circuit subtracts 31 by fan-in counting since all products occur. Thus even arbitrary square recuts of these fixed maps require 166. The tests also check 144 changed legs (two frames × 36 elementary moves × two affected legs). None admits a gate saving, even in isolation. This excludes every single coupled transvection, including all orientations under trace symmetry. Longer paths remain open.

The audit example checks all six trace orientations algebraically. Cycles permute the three synthesis tasks and reversal also permutes their input coordinates by transposition. The cost offset stays 31. The transvection generators are closed under this relabeling, so search uses one representative. No pair agrees in any leg, and no triple is dependent on two legs in any screened class. Thus no two-term flip starts. For a triple, flatten along an independent leg. The three opposite outer products are independent and the only nonzero rank-one matrices in their span are the original three. Indeed each pair sum has rank two and the triple sum has rank at least two because at least one opposite factor has column rank three and the other has rank at least two. This excludes local replacements by at most three terms.

## Exact h5

Branch twice on distinct new pool XORs with target peeling after each branch. Every first useful non-target gate is covered, including with dependent frozen signals. Sort full coordinate-permuted vectors as in [Round 2](ROUND2.md), caching the h4 and h3 suffixes separately (4,096 and 131,072 entries per worker). Remap input wire indices on both returns. The incremental dual test still runs before branching. The new h4/h5 limits are 16 coordinates, 56 peeled pool wires and 47 residual targets. Large low-rank h5 instances can still be expensive.

For h3, let D be the pool and remaining targets. Give targets formal symbols, pool wires label zero, and quotient by every triangle inside D. Write k for the remaining dimension. A circuit must eliminate all k dimensions because each gate defines a fresh symbol from earlier ones. For each possible outside helper x, every pair in D summing to x assigns it a label. Let r(x) be the rank of the differences from its first such label, zero if absent. Put M=max r. At most three helpers contribute at most 3M+2 dimensions. Indeed the only further equations are edges x+y=d in D or one three-helper triangle. The latter excludes edges, and three edges sum to an old triangle. A helper with no label needs an equation to eliminate itself, so counting all edge dimensions remains safe.

Reject if k>3M+2. If k>M+2, at least two helpers must have positive gain. Enumerate these pairs, adding their difference rows and any joint edge. When k>3M+1 all three must have positive gain and two edges are necessary, so start with an adjacent pair. If the remaining deficit exceeds M, a third helper must use a new representation involving one or both chosen helpers. Enumerate x+D, y+D and x+y, including all old and new representations. Reject only if every possible completion lacks rank. Otherwise run the exhaustive h3 solver. A test caught an early indexing error on a two-edge path. For z=x+v the other endpoint is z+y=v+x+y. All reported counts use this correction.

Tests cover 12,282 subset-DP comparisons, tight dependent h5 witnesses and failures at dimensions 9–16, cached wire rebinding, 256 dependent-pool comparisons against exhaustive h3 and 8,192 planted DAGs. For the LNS scans use the release example `bundle_lns DIR 4x4x4 f2 5 12 32` and repeat with `20 20 1`. One worker, 100 conflicts allowed per backend call.

| Input | Windows | Fast UNSAT | h4 | h5 | SAT / backend |
|---|---:|---:|---:|---:|---:|
| C5 153/174 | 99 | 99 | 2 | 1 | 0 / 0 |
| 166b 158/166 | 68 | 68 | 0 | 0 | 0 / 0 |

The open C5 L window (17 kept gates, 33 pool wires, 15 residual targets, budget 20) is **UNSAT**. There were 424 h4 misses and zero hits, 83,460 h3 hits and 107,469 misses. Projection rejected 107,451, leaving 18 exhaustive calls. R and P had 507 and 826 misses with 506 and 819 rank rejections respectively. No dual rejection or SAT clauses. The sampled 166b core windows never reached h4. The full standard R queries above are separate.

## C5 with two outsiders

Extend the [one-outsider certificate](ROUND2.md) in `tests/rank47.rs`. Its dictionary D includes targets and sums with at least two target-pair representations. Count every non-target signal including basis inputs. To improve a leg with two outsiders x,y, at most 4,4,12 dictionary helpers remain. Their projected rank including target triangles is at most 28. For W this follows by maximizing min(3+3a,7)+2b+c+floor(c/2) for a+b+c=12 high, medium and low helpers. Thus at least three new dimensions must come from the two outsiders.

For each outsider retain one anchor pair in D and an independent set of differences modulo the forced dictionary rows. Dropping redundant pairs relaxes the forced set and preserves independence. All actual dictionary helpers are still available in the remaining budget. If an outsider has no pair it occurs at most in the single joint equation and can be eliminated without benefit. Otherwise combine two profiles, charge the union of their forced helpers and include the optional joint row when x+y is present in D, charging that signal too. Apply the previous rank bound and exceptional-triangle refinement. In the table, tested pairs pass the cost and potential three-dimension filters.

| Leg | Profiles | Tested pairs | Further rank checks |
|---|---:|---:|---:|
| L | 9,877 | 855 | 0 |
| R | 9,877 | 855 | 0 |
| P transpose | 16,744 | 995,332 | 648,790 |

The input pairs never supply three independent dimensions. All W bounds fall short of 31. This proves **153 = 124+7+7+15** optimal on C5 with up to two arbitrary outsiders per leg. Any improvement needs at least three on one leg.

## Search and replay

At every binary sandwich node, close both transported and standard frames. Replace a live non-target row a by a+b for another live row b when the sum is in the core and all targets remain reachable after dropping a. This is invertible. Transfer the gate to the boundary, updating both costs before beam truncation. Try exact helper deletion on finalists within the greedy support plus up to six additional signals per closure, then minimize the retained cut. A separate exchange with an explicit objective uses the full dictionary. The basis walk and transvection beam are heuristic. Binary total searches also accept rectangular seeds by starting at the standard frame.

Use release example `basis_exchange INPUT 4x4x4 f2 FRESH_OUTPUT WIDTH DEPTH EXTRA [OBJECTIVE] [sandwich]`. With no objective use greedy core exchange. Stage only the six SLPs from `../adaptive-tensor-search/runs/20261222-4x4-47-f2-cob/d16/`, removing the prefix `47_166-16`. These are ATS's square C3 realization of PLinOpt 166. The 166b seed is in [Round 2](ROUND2.md).

* From d16 use `10 12 0` then `14 9 18` for 154/174. Apply `24 6 0 total sandwich` for 157/166 (4,657 paths, 19,316 subset nodes).
* From 158/166 use `8 5 0 core sandwich`, `24 7 0 core sandwich`, then `28 7 0 total sandwich` for 156/167. These stages evaluated 2,137, 5,497 and 6,197 paths. Direct full-dictionary exchange at `5 5 4 core` tried 873,313 subset nodes without lowering 158.
* The sibling catalog's `20261222-4x4-47-f2-c5/{C3,C4,KM47,AT47,C5}` supplies five distinct triangle-count multisets, respectively (23,23,7), (21,21,7), (23,22,5), (21,21,13), (24,24,3). Stage SLPs without class prefixes. Run `rank47_audit DIR...` and `5 3 0 total sandwich` (1,472 paths per seed). None beat 166. C5 from the committed square seed held at 168. Matching signatures alone do not prove isomorphism.
* Quick spillover held at 82 and 120 for binary 26 and 38 (`12 5 0 total sandwich`). Rational 26, 38 and 49 held at 90, 124 and 156 on one-step searches (`2 1 0 total sandwich`). The dyadic 48_203 seed at 208 held on `1 1 0 total`. No signed extension of binary projection was assumed.

Next, cache whole-leg lower bounds by unordered GL frames and combine them across shared axes at distance two and beyond. Test three-outsider components on C5, especially triangles made entirely of outsiders. For C3, minimize the R boundary while preserving the 45-gate core.

## Verification

A separate h5 positive control starts with the PLinOpt standard 166b bundle staged as in Round 2. In ALT_R replace `o38:=o19+o24;` by `t900:=o19+o29;` then `o38:=t900+i1;`. Since o29 is i1+o24 this adds one gate. Run `bundle_lns DIR 4x4x4 f2 48 48 1`. The full loop recovers 49→48 on R in one h5 SAT window, two h4 misses, 420 h3 misses, 419 rank rejections, no backend. Two runs agree byte for byte. The input and recovered bundle verify 4096/4096 each. This is a control only.

Commits 5f211ff (solver), 8332f4d (search, three witnesses and local bounds) and 217c0a8 (two-exception and standard-frame certificates) pass `cargo test --release` with 105/105 tests and zero warnings. Replaying all three winners with release examples reproduced 18/18 SLPs byte for byte. The three new bundles pass 12,288/12,288 Brent equations in aggregate. Cargo.lock remains unstaged.
