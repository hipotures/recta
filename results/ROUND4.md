# Round 4 — binary 4×4 rank 47

Starting at c400c1a. Costs count XORs excluding the 47 products. All rows have core (39,45,70), square 16-wire interfaces, zero unary negations and 4096/4096 exact Brent equations.

| C3 bundle | Boundary L,R,P | Right leg including boundary | Core / total |
|---|---|---:|---:|
| [Seed](4x4x4_47_f2_154_174/) | 9,7,4 | 52 | 154 / 174 |
| [Lowest total in this search](4x4x4_47_f2_154_172/) | 8,6,4 | 51 | **154 / 172** |
| [Five right XORs](4x4x4_47_f2_154_173/) | 8,5,6 | 50 | 154 / 173 |
| [Four right XORs](4x4x4_47_f2_154_174_r4/) | 8,4,8 | 49 | 154 / 174 |
| [Three right XORs](4x4x4_47_f2_154_175/) | 8,3,10 | **48** | 154 / 175 |

The last row saves four right XORs but adds six output XORs and saves one left XOR. The best known totals here across all cores remain 166 one-shot and 153 core, on different bundles.

## Right boundary and replay

Work in the seed's coordinates. Change the unit frame, retain the core signal set S or exchange one non-target signal for a missing unit or a sum of two units. Reject a set if the formal triangles inside S have rank below |S|−16. Each gate defining a fresh signal supplies an independent row. Require closure from the external inputs. Search the interface starting with the units in S, adding rows constructible from inputs and earlier rows until 16 rows close all of S. Also try one boundary-only pair sum. This is a restricted construction search. Rebuild both programs, transpose the output leg back, and verify the bundle before publishing it.

Run the release example `rank47_recut INPUT P Q R NEW_OUTPUT`. Frame numbers use the deterministic breadth-first order in `examples/support/gl.rs`. From the seed use (49,7,1), (49,7,14) and (49,7,33) for totals 172, 173 and 175. From the 172 bundle use (0,0,41) for the four-XOR row. The three-XOR result replaces right signal 2058 by 512 in the original binary coordinates. Its boundary forms three independent unit-pair XORs.

**Restricted minimum of three.** The regression test in `crates/recta-core/tests/rank47.rs` permits arbitrary square recuts retaining at least 59 of the 61 original right signals (16 inputs plus 45 gates). A 45+2 program contains at most 63 signals including the 16 external inputs. Across all 840² frame pairs, two frames miss three units from S, nine miss four, and all others miss at least five. Missing five needs at least 64 signals even after two deletions. For the eleven survivors, closure from units within S plus units misses targets. Thus at least one new nonunit signal is required. Only the two frames missing three units can afford it, and both must drop two non-target, nonunit signals. Enumerate these deletions and every possible fresh XOR of two signals in the preceding closure. None closes the retained set. The test allows the boundary and core to interleave, a relaxation. More extensive changes of the right core remain open.

## C5 with up to three outsiders per leg

Extend the [two-outsider test](ROUND3.md). With three outsiders x,y,z and a strict saving, there are at most 3,3,11 dictionary helper slots. On L and R, target triangles and dictionary helpers give rank at most 24+3. On the transposed output with a,b,c high, medium and low helpers summing to 11, the bound is

    min(3+3a,7) + 2b + c + floor(c/2) ≤ 26 − ceil(c/2).

The required rank is 47−16=31. Thus the outsiders must add at least 4 input dimensions or 5+ceil(c/2) output dimensions. Use independent differences from an anchor pair for each outsider and charge the union of forced helpers. Sort profiles by gain. Prune triples by the first two profiles' joint rank, remaining gain and forced low slots.

An edge x+y=d in the dictionary contributes a row after substitution, charging d if selected. All three edges sum to a dictionary triangle, so at most two independent additional rows occur beyond the dictionary bound. An all-outsider triangle x+y=z excludes every edge and contributes at most one row. An unanchored outsider consumes an equation to eliminate its symbol. With two anchors at most one extra row survives. The one- and two-profile bounds already exclude those cases. Enumerate surviving anchored triples with every edge subset, applying the previous dictionary rank checks including exceptional triangles.

| Leg | Anchored value triangles | Pass optimistic gain | Further checks without edges / with edges / all-outsider triangle |
|---|---:|---:|---:|
| L | 1,055,395 | 106 | 0 / 105 / 0 |
| R | 1,055,395 | 106 | 0 / 105 / 0 |
| P transpose | 2,111,168 | 13,780 | 114 / 24,425 / 0 |

All bounds fall short of 31. **C5 core 153 is optimal with at most three outsiders per leg** from the dictionary of targets and values with at least two target-pair representations. Count basis inputs among the core signals. A smaller C5 core requires at least four outsiders on one leg.

## Whole-leg bounds across coupled frames

Run the release example `gl_bounds INPUT 4` on [157/166](4x4x4_47_f2_157_166/) and [158/166](4x4x4_47_f2_158_166/). In trace coordinates, leg i uses the outer products of primal columns of frame i and dual columns of the next frame as its 16 inputs. Adding column j to i adds dual column i to j. Sort columns together with their duals to quotient out free wire permutations. The 840 frames per axis come from breadth-first traversal. Distance is the sum of the three axis distances.

Cache a lower bound per (leg, first frame, second frame) within each run. Each leg includes the entire basis and core. Add 31 to the sum for output transposition. A value of at least 166 excludes a strict saving. The cache holds certified lower bounds. They need not be tight.

Give the 47 targets formal symbols. Quotient by unit targets and all triangles within the union D of units and targets. Let k be the remaining dimension. For a helper x outside D, count pair representations x=a+b from D whose projected labels differ from the first label. This overestimates the rank contributed by anchor differences. With h helpers take the h largest counts. To these add at most h(h−1)/2 for helper pairs. For h≤4 use floor(h²/4), since three edges around a triangle sum to an old relation. An all-helper triangle consumes three pair slots, and at most one exists for h≤4. Unanchored helpers can only reduce the projected gain. The first h with sufficient capacity for k gives a lower bound of h plus the number of nonunit targets.

Try the previous leg cost minus one at local distance zero or one when within five helpers. For triples still below 166, reuse the leg bounds and refine the largest useful budget through h2 and h3. At local distance at most two also try h4 by projecting every peeled first-helper branch. Only a proof of infeasibility raises a bound. Each run caches 56,247 entries and reuses 219,498 per join of 91,915 triples. There are 22 initial tightenings per seed.

| Seed | h≤2 proved / tried | Next pass h≤3 | Next pass h≤4 | Open by distance 0,1,2,3,4 |
|---|---:|---:|---:|---|
| 157/166 | 567/590 | 1102/1128 | 138/187 | 0,0,6,42,265 |
| 158/166 | 537/562 | 1071/1099 | 140/192 | 0,0,6,43,261 |
| Triples per seed | | | | 1,36,684,8772,82422 |

The counts are per seed and may overlap across seeds. At distance two, 678/684 triples are excluded on each. Both have an open (49,0,0) with lower bound 163. A low bound supplies no circuit.

## Verification and next experiments

* `767deba` adds the GL cache and solver projections. Both depth-four release runs reproduced the recorded counts.
* `656121b` checks the C5 and C3 restrictions and the frame duals.
* `93a3033` adds the recut example and four bundles. All 24 SLP files replay byte for byte. `cargo test --release` passed 107 tests with zero warnings.

Next, prioritize the two outer legs of (49,0,0) with five-helper projection, expand C3 to three or more right-signal exchanges while constraining the output boundary, and classify four-outsider C5 components by their independent edge sets.
