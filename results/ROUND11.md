# Round 11 — searching for a sixth binary class

The [Jacobian pilot](round10/tangent/README.md) supplies 391 changed trace starts and 776 plane-derived starts. Applying the same kernel restriction to the 391 with seed 1123 and eight assignments produced another 936 eligible records. Deduplication is per pool. Start 162 from the first pool previously reached C4, KM47 and AT47.

The discovery-only mode of the [runner](../crates/recta-cli/examples/round10.rs) generates the three pools and replays each byte for byte. It checks start 162 against the committed copy. The schedule uses 16 workers and seed 1127. Each group of ten batches uses trial IDs 1000g through 1000g+999, starting with g = 0. Each walk has up to 100,000 steps.

| Slots | Starts | Strategies in order | Planned walks |
|---|---|---|---:|
| 0–2 | Changed trace | Novel 512, rewire 512, rewire 128 | 300,000 |
| 3–5 | Second generation | Novel 512, rewire 512, rewire 128 | 300,000 |
| 6–8 | Changed rank 53, index 162 | Novel 512, rewire 512, rewire 128 | 300,000 |
| 9 | Changed planes | Rewire 32 | 100,000 |

The strategy number is the patience interval. The same trial IDs and seed pair strategies on a given pool. The first uncatalogued batch stops the run after byte replay. All rank-47 hits are checked against 4,096 Brent equations. A new class requires independent verification and bundle synthesis.

Build with `cargo build --release --locked --example rank47_escape --example round10`. Copy the two executables and the results tree into a fresh campaign directory and submit `./round10 --tangent` through Agent Angel. Resume with unchanged inputs and the same outputs directory. Use `--tangent-fixture` in a separate directory. The isolated Visualis layout check accepted a definition and three files totaling 8,466 bytes. The two fixture batches matched a telemetry-disabled replay and a resume. Replaying completed checkpoints took 20 ms with instrumentation and 18 ms without in a single comparison. Fixture and replay work is excluded from discovery counts.
