# Round 6 — binary 4×4 rank 47

**Five classes. Three new distance-four exclusions. No new class or strict record.** The best totals remain [166](4x4x4_47_f2_157_166/) and [153 core](4x4x4_47_f2_153_174/) on different bundles. C5 still has 1,136 open triples. Costs omit the 47 products. All reported square circuits have three 16-wire interfaces.

## Catalog

The [pair log](round6/catalog.txt) checks all 15 pairs. An equals sign means an exact match and × means inequivalent.

| From / to | C3 | 166b | C4 | C5 | KM47 | AT47 |
|---|---|---|---|---|---|---|
| C3 | = | = | × | × | × | × |
| 166b | = | = | × | × | × | × |
| C4 | × | × | = | × | × | × |
| C5 | × | × | × | = | × | × |
| KM47 | × | × | × | × | = | × |
| AT47 | × | × | × | × | × | = |

In trace order, send each C3 factor Xᵢ to Gᵢ Xᵢ Gᵢ₊₁⁻¹ (cyclic indices) with **G = (0xce3b, 0x8b7d, 0x97ab)**. Matrix rows occupy successive nibbles from the low end. This sends the 157/166 bundle to 158/166b after sorting all 47 terms, without a cycle or reversal.

The six trace orientations are the three rotations with and without reversed transposition. The latter already supplies the odd permutations. Independent plain transposition and arbitrary unsigned leg permutations would not preserve the trace tensor in general. For each compatible orientation the [checker](../crates/recta-core/examples/support/escape.rs) tests all 20,160 matrices on each axis against paired image/kernel multisets before checking the surviving triples exactly. The unordered triangle counts distinguish all other pairs. Matching counts alone would not prove equality.

## Distance four

The [first three screens](round6/gl_bounds.txt) and [C5](round6/c5.txt) use one ordered frame-pair cache per leg. Per class there are 56,247 entries and 219,498 reuses across 1, 36, 684, 8,772 and 82,422 triples at distances zero through four. The screen joins all layers before processing candidates in increasing initial lower bound. Each row partitions the full ball. The h4–h6 columns include direct and cached closures at that pass only.

| Class | Frames | Closed through h3 including initial bound | h4 | h5 | h6 | Exact after h6 | Open | Best verified total | Best verified core |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| KM47 | 91,915 | 91,506 | 321 | 78 | 10 | 0 | 0 | 167 | 156 |
| AT47 | 91,915 | 91,618 | 252 | 35 | 9 | 1 | 0 | 168 | 155 |
| C4 | 91,915 | 91,863 | 48 | 4 | 0 | 0 | 0 | 171 | 158 |
| C5 | 91,915 | 83,888 | 3,570 | 2,274 | 1,047 | 0 | 1,136 | 168 | 153 |

The target is 165 or less. All 47 products occur, so flattening the two stages and transposing P gives a total lower bound of 31 plus the three input-direction bounds. The Round 5 quotient argument applies to the distinct target rows here. Initial nonunit and pair bounds leave 2,196, 1,645, 372 and 31,840 triples respectively. Budgets through two helpers use the exact SAT-LNS pre-solver. Later passes use sparse pair profiles and the rank search, with topological closure required in exact mode. A capped search never raises the lower bound. Exact searches skip costs already ruled out or matched by construction.

The first three screens used 2,500,000 nodes per projection query with no caps reached. A single AT47 frame survived h6. Exact h4 excluded it. Thus the three balls each cost **at least 166**. This does not prove that 166 is attainable in any of them.

For C5 the budget was 1,000 per query. All 1,136 survivors received synthesis attempts, with 1,466 different legs. In both screens, the fallback transports the seed dictionary through a shortest path, runs binary basis exchange, flattens the program, then tries a one-gate improvement on the suffix beginning at the penultimate helper when available. This window uses the exact SAT-LNS pre-solver. The C5 run found 94 individual improvements. Exact whole-leg passes through h6 had 774 capped h6 queries. The best joined cost was 168. By distance the unresolved counts are **1, 36, 621, 436, 42**. The lowest remaining bound is 156 at the identity. Its transposed output has 34 mandatory nonunit targets and the known 49-gate implementation uses 15 helpers. Six-helper exclusion alone can only raise this leg to 41. No fixed-coordinate C5 core search was repeated.

### Verified bundles

Every row passed the bundle verifier, all 4,096 Brent equations, zero unary negations and byte replay of all six SLPs. [Transforms](round6/transforms.txt) link the improved programs to the screened classes. The KM47 167 circuit maps to the 169 screen by two left rotations and matrices (1428,8421,8421) in hexadecimal. These are permutation matrices, so the distance ball is identical up to wire names and axis order. C4 171 below has the same targets as the C4 screen.

| Bundle | Core L,R,P | Basis L,R,P | Core / total |
|---|---|---|---|
| [KM47 total](round6/KM47-167/) | 40,48,71 | 4,1,3 | 159 / 167 |
| [KM47 core](round6/KM47-156/) | 40,46,70 | 5,6,6 | 156 / 173 |
| [AT47 total](round6/AT47/) | 41,41,77 | 3,3,3 | 159 / 168 |
| [AT47 core](round6/AT47-155/) | 40,40,75 | 4,8,5 | 155 / 172 |
| [C4 total](round6/C4-171/) | 40,40,80 | 4,4,3 | 160 / 171 |
| [C4 core](round6/C4-158/) | 40,40,78 | 4,4,8 | 158 / 174 |

The reflection construction enumerates stabilizers with reversed transposition and one left rotation. Each sends L to R. Transport the 16 left basis rows by the corresponding matrices and permute the 47 left outputs to obtain the right core. Optimize the new boundary separately. The selected stabilizers were (e452,9248,8e92) for AT47 and (1ca8,4813,7428) for C4. Replay exposed nondeterministic hash order among tied XOR pairs. Sorting before seeded selection fixed both greedy implementations.

## Class search

[Downward walks](round6/walk.jsonl) start with a verified binary tensor. A shared factor allows two ordered flips. In a common-factor group, if a subset of second factors sums to zero, remove one term and XOR its third factor into all other members of the dependency. The walker reduces before flipping, otherwise sampling four directed moves and favoring new collisions. Each trial has a separate deterministic stream and a 256-step cap. Verify each endpoint, deduplicate sorted multisets, filter by independent triangle counts and matrix ranks, and check exact equivalence. Hamming weights are recorded only as diagnostics.

| Start and path | Trials | Reached 48 | Rank-47 hits | Distinct returns | New classes |
|---|---:|---:|---:|---:|---:|
| Strassen square, repository F2 49 and binary reduction of integer 49, pure descent | 3 | 0 | 0 | 0 | 0 |
| Repository F2 48 → 47 | 16,384 | 16,384 | 16,383 | 1 AT47 | 0 |
| F2 48 → 49 by a plus move, then descent | 16,384 | 16,369 | 16,307 | 1 AT47 | 0 |
| [C3 → 49 with two interacting plus moves](round6/two.jsonl) | 65,536 | 65,338 | 65,418 | 1 C3 | 0 |
| [Strassen → 51 with two plus moves](round6/strassen.jsonl) | 65,536 | 0 | 0 | 0 | 0 |

All three pure rank-49 starts have no shared factor on any leg. The 16,307 hits come from the lifted 48 seed. The rational 48 bundles use dyadic scaling and cannot be read as binary circuits. The extra Strassen probe bottomed out at 49.

The [single-split BFS](round6/escape.txt) exhausted every queue below the 100,000-state limit. KM47 was already in Round 5 and was checked here in the requested square coordinates. Each row returned only its own starting multiset.

| Class | Splits | Rank-48 states | Directed flips | Reductions to 47 | Max depth |
|---|---:|---:|---:|---:|---:|
| KM47 | 6,336 | 15,351 | 54,804 | 6,336 | 6 |
| AT47 | 6,321 | 19,050 | 84,852 | 6,321 | 8 |
| C4 | 6,339 | 17,988 | 77,832 | 6,339 | 8 |

Only after these negative results, the two-split probe reduced C3's 6,486 ordered first choices to 1,662 representatives using four exact automorphisms. A plus move is a split followed by a flip against the donor. The second move must touch one of the three changed terms. A reduction can remove two terms at once, allowing at least 80 direct returns that missed 48. This is a sample. No new class needed a core floor or GL screen.

## Distance five

The exact C3 shell has **590,424** triples. Its 1,771,272 leg lookups involve 249,399 distinct keys and 1,521,873 cache hits (85.9%) with a cold cache and no eviction. A separate layer convolution checks both counts. Only the indicated half-open intervals in lexicographic frame order received bounds.

| Slice | Frames | Cache hits / requests | Initial below 166 | Final open |
|---|---:|---:|---:|---:|
| [0 to 8,192](round6/shell5.txt) | 8,192 | 15,617 / 24,576 | 5 | 0 |
| [245,760 to 262,144](round6/shell5-mid.txt) | 16,384 | 35,245 / 49,152 | 684 | 0 |

The first slice closed at h2 and the second at h5. **565,848 triples remain untested.** The samples are deterministic and do not estimate a survival probability.

## Reproduction and headless runs

The checkout already contained `2098bd9` on top of the requested `5a60d8d`. Round 6 left Cargo.lock untouched. Implementation commits are `8415a91` (audit and screening), `d0837aa` (walks), `2b3d182` (distance five) and `4737db3` (reflections, replay and bundles).

This host lacked the configured sccache, clang and mold. Local release checks used cc, no LTO and 16 codegen units. The two filters honor the do-not-repeat ledger. Both tests remain enabled in the repository. **118 passed, zero failed, two filtered, zero warnings.** No unattended campaign was launched. Agent Angel lacked both a registered pane and a working user bus.

```bash
export RUSTC_WRAPPER= RUSTFLAGS= CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=cc
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
cargo test --release -- --skip rank_48_flip_components \
  --skip repeated_pair_dictionary_plus_three_arbitrary_helpers
cargo build --release --example gl_bounds --example rank47_escape --example basis_exchange
x=target/release/examples
r=results/round6
c3=results/4x4x4_47_f2_157_166
c5=results/4x4x4_47_f2_163_168
"$x/rank47_escape" --pairs "$c3" results/4x4x4_47_f2_158_166 "$r/C4" "$c5" \
  "$r/KM47" "$r/AT47" | cmp - "$r/catalog.txt"
"$x/gl_bounds" --catalog 4 2500000 "$r"/{KM47,AT47,C4} | cmp - "$r/gl_bounds.txt"
"$x/gl_bounds" --catalog 4 1000 "$c5" | cmp - "$r/c5.txt"
"$x/rank47_escape" --hop 100000 "$r"/{KM47,AT47,C4} | cmp - "$r/escape.txt"
"$x/rank47_escape" "$r"/{KM47,KM47-167,KM47-156,AT47,AT47-155,C4,C4-158,C4-171} \
  | cmp - "$r/transforms.txt"
{
  for src in strassen results/4x4x4_{49_f2_132_156,49_q_132_156}; do
    "$x/rank47_escape" --walk "$src" 606 0 1 256 0
  done
  for p in 0 1; do
    "$x/rank47_escape" --walk results/4x4x4_48_f2_154_175 606 0 16384 256 "$p"
  done
} | cmp - "$r/walk.jsonl"
"$x/rank47_escape" --walk "$c3" 606 0 65536 256 2 | cmp - "$r/two.jsonl"
"$x/rank47_escape" --walk strassen 606 0 65536 256 2 | cmp - "$r/strassen.jsonl"
"$x/gl_bounds" --shell5 0 8192 2500000 "$c3" | cmp - "$r/shell5.txt"
"$x/gl_bounds" --shell5 245760 16384 2500000 "$c3" | cmp - "$r/shell5-mid.txt"
```

For future headless batches, `--walk INPUT SEED FIRST TRIALS STEPS PLUS` emits JSON Lines. PLUS is the number of preparatory plus moves. Class indices follow catalog order, starting at zero. Novel hits include trace triples. The GL command takes `--shell5 FIRST COUNT NODES INPUT` and ends with a JSON summary. Both commands resume at the previous summary's `next` offset. Caches and hit sets are local to each invocation. The next untested shell intervals are [8192,245760) and [262144,590424).

```bash
target/release/examples/gl_bounds --shell5 8192 16384 2500000 results/4x4x4_47_f2_157_166
target/release/examples/rank47_escape --walk results/4x4x4_48_f2_154_175 606 16384 65536 256 1
```

### Bundle replay

The six initial programs are included so all certificates above run from the checkout. To regenerate them, stage the six SLPs per class from the Round 3 ATS catalog with prefixes removed. The following commands use Bash and fresh directories. Each exchange runs the Rust verifier. Run from the repository root.

```bash
set -eo pipefail
mkdir -p /tmp/recta-research
z=$(mktemp -d /tmp/recta-research/replay6.XXXXXXXX)
x=target/release/examples
r=results/round6
exchange() { "$x/basis_exchange" "$1" 4x4x4 f2 "$z/$2" "${@:3}"; }
for name in KM47 AT47 C4; do
  mkdir "$z/$name"
  for f in ../adaptive-tensor-search/runs/20261222-4x4-47-f2-c5/"$name"/*.slp; do
    cp "$f" "$z/$name/${f##*-}"
  done
  exchange "$z/$name" "$name-start" 12 7 0 total sandwich
  src="$z/$name-start"
  if [[ $name != KM47 ]]; then
    exchange "$src" "$name-second" 28 10 0 total sandwich
    src="$z/$name-second"
  fi
  exchange "$src" "$name-core" 12 10 0 core sandwich
  exchange "$z/$name-core" "$name-total" 24 8 0 total sandwich
  diff -qr "$r/$name-core" "$z/$name-core"
  diff -qr "$r/$name" "$z/$name-total"
done
```

The reflection replays use only the committed seeds.

```bash
z=$(mktemp -d /tmp/recta-research/replay6.XXXXXXXX)
x=target/release/examples
r=results/round6
exchange() { "$x/basis_exchange" "$1" 4x4x4 f2 "$z/$2" "${@:3}"; }
for name in AT47 C4; do
  exchange "$r/$name-core" "$name-a" 12 6 16
  exchange "$z/$name-a" "$name-b" 24 8 0 core sandwich
  exchange "$z/$name-b" "$name-c" 20 8 25
  exchange "$z/$name-c" "$name-d" 24 8 0 core sandwich
  "$x/rank47_escape" --mirror "$z/$name-d" "$z/$name-e"
done
exchange "$z/AT47-e" AT47-155 14 7 12
exchange "$z/C4-e" C4-158 14 7 12
exchange "$z/C4-158" C4-171 16 6 0 total sandwich
for name in AT47-155 C4-158 C4-171; do diff -qr "$r/$name" "$z/$name"; done
```

The KM47 recuts use [PLinOpt's standard 167 program](https://github.com/jgdumas/plinopt/tree/4cd693e3d90673d9d60bf43555f9c2777833eee3/data) with identity boundaries. Continue in the same shell.

```bash
ref=4cd693e3d90673d9d60bf43555f9c2777833eee3
mkdir "$z/pl167"
for l in L R P; do
  gh api "repos/jgdumas/plinopt/contents/data/4x4x4_47_mod_2_167_$l.slp?ref=$ref" \
    -H 'Accept: application/vnd.github.raw+json' > "$z/pl167/ALT_$l.slp"
  for i in {0..15}; do printf 'o%s:=i%s;\n' "$i" "$i"; done > "$z/pl167/CoB_$l.slp"
done
exchange "$z/pl167" KM47-167 12 7 0 total sandwich
exchange "$z/pl167" km-a 12 10 0 core sandwich
exchange "$z/km-a" km-b 20 8 25
exchange "$z/km-b" KM47-156 24 8 0 core sandwich
for name in KM47-167 KM47-156; do diff -qr "$r/$name" "$z/$name"; done
```

## Next experiments

1. Finish the two missing C3 shell intervals with independent restart offsets.
2. Raise the C5 output bound beyond h6 using constraints on the number of independent helper relations. Start at the identity and the six frames with lower bound 158.
3. In the two-split search, quotient second donors under each first move's stabilizer and prioritize paths whose two reductions involve different terms from the original split.
