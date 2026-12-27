//! Binary two-factor search. Run in a staged directory with the results
//! tree and rank47_escape. Keep --fixture apart from the --full run.
use anyhow::{Result, bail, ensure};
use recta_telemetry::a2_stop_requested as stopped;
use serde_json::Value;
use std::{collections::BTreeSet, fs, path::Path};
#[path = "support/batch.rs"]
mod batch;
#[path = "support/dashboard.rs"]
mod dashboard;
use batch::*;
use dashboard::{Monitor, Stats};
const WORKERS: &str = "16";
const TRACE: &str = "results/round9/trace.jsonl";
const ARMS: [&str; 5] = ["control", "after_linear", "second", "large", "deep"];

fn generate(name: &str, mode: &str, seed: &str, tries: &str, path: &str) -> Result<Vec<Value>> {
    let rows = checkpoint(name, "./rank47_escape", &[mode, seed, tries, path], true)?;
    ensure!(
        rows.iter().all(|r| r.get("trace_terms").is_none()),
        "inspect {name} direct hit"
    );
    let starts: Vec<_> = rows.into_iter().filter(|r| r["eligible"] == true).collect();
    ensure!(!starts.is_empty() && starts.iter().all(|r| r["brent"] == 4096));
    println!("{name} starts={}", starts.len());
    Ok(starts)
}

fn save(name: &str, rows: &[Value]) -> Result<()> {
    let path = format!("outputs/{name}.jsonl");
    let tmp = format!("{path}.tmp");
    let text = rows.iter().map(|r| format!("{r}\n")).collect::<String>();
    if Path::new(&path).exists() {
        ensure!(fs::read_to_string(path)? == text, "changed {name}");
    } else {
        fs::write(&tmp, text)?;
        fs::rename(tmp, path)?;
    }
    Ok(())
}

fn prepare() -> Result<()> {
    ensure!(Path::new(C5).is_dir(), "missing results tree");
    let linear = generate("linear", "--tangent", "1111", "16", TRACE)?;
    let first = generate("first", "--quadratic", "1212", "48", TRACE)?;
    ensure!(linear.len() == 391 && first.len() == 404);
    let reference: Value =
        serde_json::from_str(include_str!("../../../results/round12/bridge.jsonl"))?;
    ensure!(first[188] == reference, "changed C3 transition");
    let wide = generate("wide", "--quadratic", "1212", "384", TRACE)?;
    let after = generate(
        "after_linear",
        "--quadratic",
        "1214",
        "384",
        "outputs/linear.jsonl",
    )?;
    let second = generate(
        "second",
        "--quadratic",
        "1215",
        "384",
        "outputs/first.jsonl",
    )?;

    // Keep parent duplicates. Trial i in the two arms must sample the
    // same family with the same RNG state before the walk starts.
    let mut control = vec![];
    for child in &after {
        let parent = &linear[integer(child, "source")? as usize];
        ensure!(parent["rank"] == child["rank"]);
        control.push(parent.clone());
    }
    save("control", &control)?;
    let mut large = vec![];
    let mut seen = BTreeSet::new();
    for (pool, rows) in [("wide", wide), ("after_linear", after), ("second", second)] {
        for (i, mut row) in rows.into_iter().enumerate() {
            if integer(&row, "changed")? >= 16 && seen.insert(row["state"].to_string()) {
                row["pool"] = pool.into();
                row["index"] = i.into();
                large.push(row);
            }
        }
    }
    println!("large starts={}", large.len());
    ensure!(large.iter().any(|r| r["state"] == reference["state"]));
    save("large", &large)?;
    generate("deep", "--quadratic", "1216", "384", "outputs/large.jsonl")?;
    Ok(())
}
fn run(stats: &mut Stats, monitor: &mut Monitor) -> Result<()> {
    fs::create_dir_all("outputs")?;
    let manifest = format!("round12-v1 walks={}\n", stats.target);
    let path = "outputs/plan.txt";
    if Path::new(path).exists() {
        ensure!(
            fs::read_to_string(path)? == manifest,
            "wrong resume directory"
        );
    } else {
        ensure!(fs::read_dir("outputs")?.next().is_none());
        fs::write(path, manifest)?;
    }
    prepare()?;
    monitor.publish(stats, "running", true);
    let mut control = None;
    for batch in 0..stats.target as usize / 1000 {
        ensure!(!stopped(), "stop requested");
        let slot = batch % ARMS.len();
        let start = 1000 * (batch / ARMS.len());
        let pool = ARMS[slot];
        let name = format!("walk-{batch:04}");
        let rows = checkpoint(
            &name,
            "./rank47_escape",
            &[
                "--mix",
                "rewire",
                &format!("outputs/{pool}.jsonl"),
                "1221",
                &start.to_string(),
                "1000",
                "100000",
                "512",
            ],
            false,
        )?;
        record_walk(&rows, "rewire", start, 1221, 512, stats)?;
        let m = &rows[rows.len() - 2];
        for n in m["plane_moves_by_cost"].as_array().unwrap() {
            stats.planes += n.as_u64().unwrap();
        }
        stats.bridges += integer(m, "plane_moves_with_fresh_match")?;
        println!("{name} {pool} walks={} hits={:?}", stats.walks, stats.hits);
        monitor.publish(stats, "running", false);
        if stats.hits[5] > 0 {
            println!("Review candidate in {name}");
            break;
        }
        if slot < 2 {
            let origins = rows
                .iter()
                .find_map(|r| r.get("origins"))
                .unwrap()
                .as_object()
                .unwrap();
            let visits: Vec<_> = origins
                .iter()
                .map(|(i, a)| (i.clone(), a[0].as_u64().unwrap()))
                .collect();
            if slot == 0 {
                control = Some(visits)
            } else {
                ensure!(control.take() == Some(visits), "unpaired sources");
            }
        }
    }
    Ok(())
}
fn execute() -> Result<()> {
    let target = match std::env::args().nth(1).as_deref() {
        Some("--fixture") => 5000,
        Some("--full") => 1_000_000,
        _ => bail!("expected --fixture or --full"),
    };
    let mut stats = Stats {
        target,
        bound: 166,
        ..Stats::default()
    };
    let mut monitor = Monitor::open(12, WORKERS)?;
    monitor.publish(&stats, "running", true);
    let result = run(&mut stats, &mut monitor);
    monitor.publish(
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
