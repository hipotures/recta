# Round 2 — square bases and exact XOR windows

The starting tree is the merge 9bd9346 following a0daadf. Counts exclude the fixed rank products. Every row below has six SLPs, square invertible boundaries, binary additions or subtractions only and zero unary negations. The regression test reconstructs every matrix from its SLP and checks the full tensor. Counts compare against this repository or the named reference. No global optimum is asserted.

## Results

| Witness | Source core / total | Core L,R,P | Basis L,R,P | Core / total | Brent |
|---|---:|---|---|---:|---:|
| [47 C5 baseline](4x4x4_47_f2_153_174/) | 153 / 174 | 38,38,77 | 9,9,3 | 153 / 174 | 4096/4096 |
| [47 C5 total](4x4x4_47_f2_163_168/) | 153 / 174 | 43,43,77 | 1,1,3 | 163 / 168 | 4096/4096 |
| [47 PLinOpt 166b](4x4x4_47_f2_158_166/) | 166 / 166 | 39,47,72 | 4,1,3 | 158 / 166 | 4096/4096 |
| [26 F2 core](2x4x4_26_f2_68_84/) | 68 / 91 | 16,18,34 | 2,12,2 | 68 / 84 | 1024/1024 |
| [26 F2 total](2x4x4_26_f2_72_82/) | 68 / 91 | 16,22,34 | 2,6,2 | 72 / 82 | 1024/1024 |
| [26 Q core](2x4x4_26_q_72_91/) | 72 / 93 | 18,18,36 | 2,15,2 | 72 / 91 | 1024/1024 |
| [26 Q total](2x4x4_26_q_73_90/) | 72 / 93 | 18,19,36 | 2,13,2 | 73 / 90 | 1024/1024 |
| [38 F2 core](3x4x4_38_f2_109_122/) | 109 / 126 | 27,30,52 | 2,8,3 | 109 / 122 | 2304/2304 |
| [38 F2 total](3x4x4_38_f2_111_120/) | 109 / 126 | 27,31,53 | 2,6,1 | 111 / 120 | 2304/2304 |
| [38 Q core](3x4x4_38_q_111_125/) | 111 / 127 | 29,30,52 | 6,4,4 | 111 / 125 | 2304/2304 |
| [38 Q total](3x4x4_38_q_113_124/) | 111 / 127 | 31,30,52 | 3,4,4 | 113 / 124 | 2304/2304 |

For the 47 C5 row the original 153 remains the smallest core found. The distinct-form bound is 124. The other decomposition ties the one-shot reference of 166. Neither strict target was met.

## Why the C5 core resists local changes

The test in `crates/recta-core/tests/rank47.rs` certifies the following restricted optimum. Work separately on U, V and the transposed output W. On each leg let T be its 47 nonzero distinct target forms. Define D as T plus every nonzero XOR of two targets admitting at least two different unordered target-pair representations. Count **all** non-target signals, including any of the 16 starting basis vectors outside T. If each leg uses at most one signal outside D, the minimum square-basis core is **153**. The baseline attains this with all signals inside D. Any improvement for this tensor decomposition needs at least two outsiders on one leg. This statement concerns additive XOR circuits over F2.

* Eliminate zeros, copies and duplicates. With h distinct non-target signals a leg needs at least 47+h−16 gates. Transposing a pruned output circuit subtracts 47−16 gates, by counting incoming adjoint contributions. All 47 products are used. Thus the original core costs at least 124 plus the sum of the three h values.
* On formal symbols for the signals every XOR gate gives a triangle relation. The gate relations are independent by their fresh output symbols. Their span has codimension 16 because the inputs are a basis. Consequently eliminating the h non-target symbols must leave rank 31 on the 47 target symbols. Any extra valid triangle may be included in this necessary condition.
* Replace each dictionary helper by one target-pair representation. The other representations give rows on the target symbols. For every remaining triangle inside D, project it too. Check whether it belongs to the span of the target-only triangles and rows of its own incident helpers. Dimensions of the target-only spans are 24,24,3. There are 102,102,130 dictionary helpers. On each input leg every helper adds at most one dimension and every other triangle is redundant.
* On W there are 99 low, 24 medium and 7 high helpers with two, three and four pair representations. Combined with the target triangles, all medium helpers span rank 26, all high helpers rank 7 and both groups together rank 30. The 21 exceptional triangles each consume at least two low helpers. No two share a low helper. None requires a medium helper.
* For an outside value x enumerate subsets of its possible equations x=a+b with a,b in D. These pairs are disjoint. With zero or one equation there is no projected constraint. Otherwise force the incident helpers and eliminate x by subtracting one equation from all the others. The test visits 75,533 / 75,533 / 46,029 subsets respectively, including over-budget subsets. It rejects budgets of 6,6,14 helpers, charging one for x if used.
* For W let S contain the target triangles, forced representation rows and projected outside equations. Let r, H, M and B denote ranks of S alone, with all high rows, with all medium rows, and with both. For a further a high, b medium and c low helpers, with f forced low helpers, the rank is at most `min(min(r+3a,H)+2b, M+3a, B) + c + floor((c+f)/2)`. Pad unused slots with medium helpers. Whenever this reaches 31, the test checks that a=1 and at most one exceptional triangle fits. It enumerates that high helper and every admissible exceptional triangle, charges all new incident low helpers, and recalculates the bound with the actual rows. Every case falls short of 31. This proves h ≥ 7,7,15 and the claimed 153.

Invertible coordinate maps preserve equality, all XOR dependencies and the dictionary restriction. In particular sandwiching cannot change the distinct-form floor. Trace cycles and reversal permute the three problems, leaving the sum and the 31-gate output offset invariant. No two rank terms agree on any leg, so an ordinary rank-preserving two-term flip has no starting pair. Other decompositions and more general helper sets remain open.

## SAT-LNS audit

For a frozen pool, move any available required XOR to the front. It already costs a gate, and moving it earlier preserves every later use. At the resulting fixed point the first useful gate must be a nonzero new helper. Equal helper values leave identical continuations, regardless of how many representations the dependent pool admits. Enumerate these values, peel again and solve the h3 suffix. The worker cache sorts coordinates by incidence and then sorts complete permuted pool and target vectors. Only identical full keys share answers. The normalization can miss symmetries. On a hit, rebind each pool operand through the stored ordering of the current pool, keeping suffix gate indices unchanged. This works because coordinate permutation commutes with XOR. Each worker retains up to 16,384 entries per pass.

The dual inequality from [round 1](RESEARCH.md) is q ≥ u+d−m for XP=T. For each target row enumerate its coefficient bits on the extra signals by Gray code. The identity block uniquely determines the remaining coefficients. A nonzero column stays nonzero and distinct weight-two-or-higher column prefixes remain distinct and non-unit as rows are appended. Reject a branch if u+d exceeds q+m. Enumerate up to 16 extra signals, 64 targets and 131,072 nodes, returning inconclusive on budget exhaustion. This still covers every case with at most 16 free bits. A regression with 18 bits rejects after 64 nodes instead of scanning 262,144 leaves. The main scans had **zero** dual rejections. Enlarging the h4 pool cap from 32 to 56 accounts for the two newly closed rank-47 windows. The h4 dimension and remaining-target limits are both 16.

The existing 10,235 four-input DP comparisons cover h0 through h4. Another 115 rotations at dimensions 7 through 16 use a frozen two-input XOR in a seven-bit target. Six pool leaves are necessary, giving h3 UNSAT and h4 SAT. Every reconstructed SLP is checked exactly. The full loop replaces a seven-gate cancellation example by five. On the actual 38 F2 right matrix, a frozen greedy alternative in `tests/fixtures/greedy_38_alt_r.slp` falls from 33 to 32. Two windows, one fast rejection, one h4 hit, three suffix solves, no backend calls. Both six-factor variants verify 2304/2304. The incumbent right leg has 30 gates, so this is a positive control.

Run `cargo test --release` and use `target/release/examples/bundle_lns INPUT DIMS FIELD 5 12 32` on each round-1 winner, then `20 20 1` on the original rank 47. The last three arguments are min/max remaining gates and windows per leg. Use one worker and 100 conflicts per backend query. The output leg is transposed. The Q runs are binary necessary-condition screens of the integral additive cores. A signed completion would reduce modulo two, with possible redundant gates elided. There were no binary hits to lift. These are local results only.

| Source | Windows | Fast UNSAT | h4 UNSAT included | Backend unknown | h3 hits / misses |
|---|---:|---:|---:|---:|---:|
| 47 F2 small | 96 | 96 | 0 | 0 | 0 / 0 |
| 47 F2 q=20 | 3 | 2 | 2 | 1 | 0 / 1333 |
| 23 F2 | 60 | 60 | 0 | 0 | 0 / 0 |
| 23 Q | 73 | 73 | 0 | 0 | 0 / 0 |
| 26 F2 | 32 | 32 | 6 | 0 | 534 / 798 |
| 26 Q | 32 | 32 | 5 | 0 | 1157 / 168 |
| 38 F2 | 96 | 96 | 0 | 0 | 0 / 0 |
| 38 Q | 64 | 64 | 0 | 0 | 0 / 0 |
| Total | 456 | 455 | 13 | 1 | 1691 / 2299 |

No incumbent improvements from these windows. The q=20 left window remained unresolved after fallback. The other two had more than 32 pool elements even before peeling. Separately, the 168 C5 winner had 36/36 fast rejections with `10 14 12`. The alternate 26 F2 input at 77/103 gave 12 fast rejections including six h4, and eight unresolved fallbacks at `7 11 20`. A broader debug attempt at rank 47 triggered an assertion inside Nodus at sat_core.rs:2999. No evidence is taken from that run. Worker panics now propagate rather than silently losing windows.

## Reproduction and search limits

Use `target/release/examples/basis_exchange INPUT DIMS FIELD FRESH_OUTPUT WIDTH DEPTH EXTRA [core|total] [sandwich]`. Omitting the objective retains the round-1 heuristic. Explicit objectives use lexicographic (core, basis) or (total, core). Each fixed pair of bases on a leg has two independent closures. Start with a feasible mask by greedy deletion. Every cheaper solution omits a discretionary member of that mask. Branch on the first omitted member, forcing all earlier members and pruning on infeasibility or forced count. This partitions the cheaper subsets and gives exact costs for the fixed dictionary, up to sign orientation on Q. Only strictly improved results after joint sign solving and full verification are published. Basis enumeration remains a beam search.

Sandwiching sends the coefficient matrices (U,V,Wᵀ) to (PUQ⁻¹,QVR⁻¹,RWᵀP⁻¹). The three adjacent inverse pairs cancel in the matrix product tensor. A step uses I+sEᵢⱼ on one shared index with s=1 over F2 or ±1 over Q. Its inverse uses −s. Carry the intermediate unit frames into the dictionary, try the transported and identity bases, rank paths by greedy circuit closures, then minimize helper subsets exactly for the width-best candidates at each depth. All one-step neighbors expand at depth two except immediate inverse moves. The path count includes the empty path and can include equivalent transformations.

* C5 input `4x4x4_47_f2_153_174`. Use `1 1 0 total` for 163/168. The three legs examined 4,582 candidate bases and 211,417 subset nodes. The `3 3 0 core` search visited 12,465 masks and 993,019 subset nodes without lowering 153. Sandwich trials at `8 4 0 core sandwich` and `16 6 0 total sandwich` examined 1,857 and 3,537 paths. Neither improved the corresponding best. Identities and elementary transvections preserve the structural obstruction above.
* For 158/166 use the L,R,P source SLPs named [4x4x4_47_mod_2_166b](https://github.com/jgdumas/plinopt/tree/71b73568df83a52956e5050e9cc8a4f69c2da9d1/data) from PLinOpt, available under `../adaptive-tensor-search/work/inputs/4x4-ref/plinopt`. Copy into a scratch directory as ALT_L, ALT_R, ALT_P with .slp suffixes and add three identity CoB SLPs on 16 inputs. Verify 166/166 first. Use `8 7 0 total`. All six result programs are emitted from the dictionary. The 166 and 166b standard inputs each held at 166 over 1,717 sandwich paths.
* For 26 and 38 F2 start from 68/91 and 109/126 respectively. Run `12 6 0 total sandwich` then `8 7 0 total` for the one-shot winners. Apply `8 7 3 core` to those winners to restore the baseline cores. The sandwich beams visited 1,877 and 2,293 paths. Increasing the 38 search to 4,961 paths gave the same 120 total.
* For 26 and 38 Q start from 72/93 and 111/127. Use `8 4 0 core sandwich` for the core-preserving rows and follow with `8 7 0 total` for the other rows.
* The 23 cores held at 51 under both binary screening and a single exchange from both bases. For 48_203 Q at 169/208, `4 5 4 total` found no improvement. The 49 Q core already meets its floor. Its `3 2 0 total sandwich` trial scored 5,185 paths without reducing the 24 boundary gates. No completeness claim extends to those beams.

## Verification and follow-up

The frontier changes are in ac39c2b. All ten new bundles are in 7070d00 and pass 21,504/21,504 Brent checks in aggregate. A fresh replay of the commands above reproduced all 60 SLPs byte for byte. The release suite passed 100 tests without warnings. The frozen h4 control gave the same statistics in five additional runs.

The highest-value follow-ups are to search pairs of outside helpers with mutually dependent equations, extend the projection certificate to two outsiders, and target the unresolved rank-47 left window with a bounded h5 search. On the rectangular bundles, combine the transvection beam with basis exchange before truncating each level to retain promising low-core paths.
