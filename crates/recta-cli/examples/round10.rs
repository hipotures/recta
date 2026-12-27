//! Check the Round 9 frontier and compare independent flip-graph restart policies.
//! Use --proof for the 242 proof cases alone, --full for both stages, and
//! --fixture in a separate directory for an isolated telemetry check.
//! --tangent and --tangent-fixture run the independent Round 11 search.
use anyhow::{Context, Result, bail, ensure};
use recta_telemetry::a2_stop_requested as stopped;
use serde_json::{Value, json};
use std::{fs, path::Path, thread};
#[path = "support/batch.rs"]
mod batch;
#[path = "support/dashboard.rs"]
mod dashboard;
use batch::*;
use dashboard::{Monitor, Stats};
const WORKERS: &str = "16";
const PREVIOUS: &str = include_str!("../../../results/round9/campaign.json");
const IDENTITY: &str = include_str!("../../../results/round9/identity.txt");
const TRACE: &str = "results/round9/trace.jsonl";
const PLANES: &str = "results/round10/planes.jsonl";
const CROSS: &str = "results/round10/tangent/cross.jsonl";

#[derive(Copy, Clone)]
struct Case {
    parent: usize,
    index: usize,
    mask: u64,
}

fn cases() -> Result<Vec<Case>> {
    // Certify only the residual of this particular map and partition.
    let identity = invoke("./gl_bounds", &["--identity", C5])?;
    ensure!(
        IDENTITY.starts_with(&identity) && identity.lines().count() == 3,
        "wrong C5 map"
    );
    let previous: Value = serde_json::from_str(PREVIOUS)?;
    let proof = previous["proof"].as_array().context("missing proof")?;
    ensure!(
        proof.len() == 6
            && proof[0]["limits"].as_array().unwrap().len() == 1
            && proof[0]["limits"][0]["index"] == 5
            && proof[0]["limits"][0]["root"] == 3
    );
    let mut tasks = Vec::new();
    for parent in 0..6 {
        let text = invoke(
            "./gl_bounds",
            &["--terminal", C5, "12", "2", "0", "0", &parent.to_string()],
        )?;
        let header: Value = serde_json::from_str(&text)?;
        let roots = header["roots"].as_array().context("roots")?;
        ensure!(roots.len() == 216 - parent);
        if parent == 5 {
            for (index, mask) in roots.iter().enumerate() {
                tasks.push(Case {
                    parent,
                    index,
                    mask: mask.as_u64().unwrap(),
                });
            }
        } else {
            let group = &proof[parent + 1];
            ensure!(group["parent"] == parent && group["tested"] == roots.len());
            for limit in group["limits"].as_array().context("limits")? {
                let index = integer(limit, "index")? as usize;
                let mask = integer(limit, "root")?;
                ensure!(roots.get(index) == Some(&json!(mask)), "changed partition");
                tasks.push(Case {
                    parent,
                    index,
                    mask,
                });
            }
        }
    }
    ensure!(
        tasks.len() == 242
            && tasks
                .windows(2)
                .all(|p| (p[0].parent, p[0].index) < (p[1].parent, p[1].index))
    );
    Ok(tasks)
}

impl Case {
    fn solve(self, budget: usize) -> Result<Value> {
        let name = format!("case-{}-{:03}", self.parent, self.index);
        let mut rows = checkpoint(
            &name,
            "./gl_bounds",
            &[
                "--terminal",
                C5,
                "12",
                &budget.to_string(),
                &self.index.to_string(),
                "1",
                &self.parent.to_string(),
            ],
            true,
        )?;
        ensure!(
            rows.len() == 2
                && rows[0]["h"] == 12
                && rows[0]["budget"] == budget
                && rows[0]["parent"] == self.parent
        );
        let mut row = rows.pop().unwrap();
        ensure!(row["index"] == self.index && row["root"] == self.mask);
        if row["outcome"] == "Excluded" {
            ensure!(row["depth_limits"] == 0);
        }
        row["parent"] = json!(self.parent);
        Ok(row)
    }
}

fn proof(stats: &mut Stats, monitor: &mut Monitor, fixture: bool) -> Result<()> {
    let mut tasks = cases()?;
    if fixture {
        tasks = vec![tasks[0], tasks[31]];
    }
    let budget = if fixture { 1000 } else { 10_000_000 };
    let mut evidence = String::new();
    for wave in tasks.chunks(WORKERS.parse()?) {
        let results = thread::scope(|scope| {
            let jobs: Vec<_> = wave
                .iter()
                .map(|&task| scope.spawn(move || task.solve(budget)))
                .collect();
            jobs.into_iter()
                .map(|j| j.join().unwrap())
                .collect::<Result<Vec<_>>>()
        })?;
        for r in results {
            stats.nodes += integer(&r, "nodes")?;
            stats.cuts += integer(&r, "cuts")?;
            stats.branches += 1;
            if r["outcome"] == "Excluded" {
                stats.closed += 1;
            } else {
                stats.limits += 1;
            }
            evidence.push_str(&format!("{r}\n"));
        }
        println!(
            "C5 tested={} excluded={} nodes={}",
            stats.branches, stats.closed, stats.nodes
        );
        monitor.publish(stats, "running", false);
    }
    if stats.closed == 242 && stats.limits == 0 {
        stats.bound = 166;
    }
    fs::write("outputs/c5.tmp", evidence)?;
    fs::rename("outputs/c5.tmp", "outputs/c5.jsonl")?;
    monitor.publish(stats, "running", true);
    Ok(())
}

fn tangent_starts() -> Result<()> {
    for (name, path, seed, tries, count) in [
        ("trace", TRACE, "1111", "16", 391),
        ("planes", PLANES, "1111", "16", 776),
        ("second", "outputs/trace.jsonl", "1123", "8", 936),
    ] {
        let rows = checkpoint(
            name,
            "./rank47_escape",
            &["--tangent", seed, tries, path],
            true,
        )?;
        ensure!(
            rows.iter().all(|r| r.get("trace_terms").is_none()),
            "inspect direct return in {name}"
        );
        let starts: Vec<_> = rows.iter().filter(|r| r["eligible"] == true).collect();
        ensure!(starts.len() == count, "changed {name} pool");
        if name == "trace" {
            let cross: Value = serde_json::from_str(&fs::read_to_string(CROSS)?)?;
            ensure!(*starts[162] == cross, "changed rank-53 input");
        }
    }
    Ok(())
}

fn walk(batch: usize, stats: &mut Stats, tangent: bool) -> Result<()> {
    // Three paired comparisons per ten batches, plus a separate test of
    // rank-breaking starts from C3, C5 and KM47.
    let slot = batch % 10;
    let (mode, path, patience, seed, start) = if tangent {
        // Three matched strategies on each of three pools, followed
        // by a smaller sample from the plane-derived starts.
        let path = match slot / 3 {
            0 => "outputs/trace.jsonl",
            1 => "outputs/second.jsonl",
            2 => CROSS,
            _ => "outputs/planes.jsonl",
        };
        let (mode, patience) = match slot {
            9 => ("rewire", 32),
            0 | 3 | 6 => ("novel", 512),
            1 | 4 | 7 => ("rewire", 512),
            _ => ("rewire", 128),
        };
        (mode, path, patience, 1127, 1000 * (batch / 10))
    } else {
        let (mode, path, patience) = match slot {
            9 => ("rewire", PLANES, 32),
            _ if slot % 3 == 0 => ("novel", TRACE, 512),
            _ if slot % 3 == 1 => ("rewire", TRACE, 512),
            _ => ("rewire", TRACE, 128),
        };
        let start = 1024 + 1000 * (4 * (batch / 10) + slot / 3);
        (mode, path, patience, 1010, start)
    };
    let name = format!("walk-{batch:04}");
    let rows = checkpoint(
        &name,
        "./rank47_escape",
        &[
            "--mix",
            mode,
            path,
            &seed.to_string(),
            &start.to_string(),
            "1000",
            "100000",
            &patience.to_string(),
        ],
        false,
    )?;
    record_walk(&rows, mode, start, seed, patience, stats)?;
    if mode == "rewire" {
        let m = &rows[rows.len() - 2];
        for count in m["plane_moves_by_cost"].as_array().context("plane moves")? {
            stats.planes += count.as_u64().context("invalid plane count")?;
        }
        stats.bridges += integer(m, "plane_moves_with_fresh_match")?;
    }
    println!(
        "{name} walks={} hits={:?} planes={} bridges={}",
        stats.walks, stats.hits, stats.planes, stats.bridges
    );
    Ok(())
}

fn run(stats: &mut Stats, monitor: &mut Monitor, fixture: bool, tangent: bool) -> Result<()> {
    fs::create_dir_all("outputs")?;
    let round = if tangent { 11 } else { 10 };
    let manifest = format!("round{round}-v1 fixture={fixture}\n");
    let file = "outputs/plan.txt";
    if Path::new(file).exists() {
        ensure!(
            fs::read_to_string(file)? == manifest,
            "wrong resume directory"
        );
    } else {
        ensure!(
            fs::read_dir("outputs")?.next().is_none(),
            "unexpected files in outputs"
        );
        fs::write(file, manifest)?;
    }
    if tangent {
        tangent_starts()?;
    } else {
        proof(stats, monitor, fixture)?;
        if stats.target == 0 {
            return Ok(());
        }
        for (path, name) in [(TRACE, "trace"), (PLANES, "planes")] {
            let copy = format!("outputs/{name}.jsonl");
            if !Path::new(&copy).exists() {
                fs::copy(path, &copy)?;
            }
            ensure!(fs::read(path)? == fs::read(copy)?, "changed seed file");
        }
    }
    for i in 0..(stats.target / 1000) as usize {
        ensure!(!stopped(), "stop requested");
        walk(i, stats, tangent)?;
        monitor.publish(stats, "running", false);
        if stats.hits[5] > 0 {
            println!("Review candidate in walk-{i:04}");
            break;
        }
    }
    Ok(())
}
fn execute() -> Result<()> {
    let (target, tangent) = match std::env::args().nth(1).as_deref() {
        Some("--proof") => (0, false),
        Some("--full") => (1_000_000, false),
        Some("--fixture") => (2000, false),
        Some("--tangent") => (1_000_000, true),
        Some("--tangent-fixture") => (2000, true),
        _ => bail!("expected --proof, --full, --fixture, --tangent or --tangent-fixture"),
    };
    let mut stats = Stats {
        target,
        bound: 165,
        ..Stats::default()
    };
    let mut m = Monitor::open(if tangent { 11 } else { 10 }, WORKERS)?;
    m.publish(&stats, "running", true);
    let result = run(&mut stats, &mut m, target == 2000, tangent);
    m.publish(
        &stats,
        if stopped() {
            "interrupted"
        } else if result.is_err() {
            "failed"
        } else {
            "completed"
        },
        true,
    );
    result
}
fn main() {
    let result = execute();
    let code = if stopped() {
        75
    } else if result.is_err() {
        1
    } else {
        0
    };
    let msg = format!(
        "exit={code} output={}/outputs result={result:?}",
        std::env::current_dir().unwrap().display()
    );
    fs::write("exit.txt", &msg).expect("record outcome");
    println!("{msg}");
    std::process::exit(code)
}
