//! Run from a directory containing rank47_escape, gl_bounds, trace.jsonl and results/.
//! Pass --full for the research workload or --fixture for a short isolated check.
use anyhow::{Context, Result, bail, ensure};
use recta_telemetry::a2_stop_requested as stopped;
use serde_json::Value;
use std::{fs, path::Path, process::Command, thread};
#[path = "support/dashboard.rs"]
mod dashboard;
use dashboard::{Monitor, Stats};

const C5: &str = "results/4x4x4_47_f2_163_168";
fn invoke(program: &str, args: &[&str]) -> Result<String> {
    ensure!(!stopped(), "stop requested");
    let out = Command::new(program)
        .args(args)
        .env("RECTA_THREADS", "6")
        .env("RECTA_RESULTS", "results")
        .output()?;
    ensure!(
        out.status.success() && !stopped(),
        "{program} {args:?} {} {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout)?;
    ensure!(!text.is_empty(), "empty output from {program}");
    Ok(text)
}

// Only complete, validated batches are restart points. The run directory
// belongs to a single campaign and cannot mix fixtures with real checkpoints.
fn checkpoint(name: &str, program: &str, args: &[&str], replay: bool) -> Result<Vec<Value>> {
    let path = format!("outputs/{name}.jsonl");
    let existing = Path::new(&path).exists();
    let data = if existing {
        fs::read_to_string(&path)?
    } else {
        invoke(program, args)?
    };
    let rows = data
        .lines()
        .map(serde_json::from_str)
        .collect::<serde_json::Result<Vec<Value>>>()?;
    if !existing {
        let tmp = format!("{path}.tmp");
        fs::write(&tmp, &data)?;
        if replay || rows.iter().any(|r| r.get("trace_terms").is_some()) {
            ensure!(data == invoke(program, args)?, "nonidentical replay {name}");
        }
        fs::rename(tmp, path)?;
    }
    Ok(rows)
}

fn integer(v: &Value, key: &str) -> Result<u64> {
    v[key]
        .as_u64()
        .with_context(|| format!("missing integer {key}"))
}

fn walk(batch: usize, stats: &mut Stats) -> Result<()> {
    // Each group compares two restart strategies at identical seeds, adds
    // two independent novelty batches, then branches from the last archive.
    let lane = batch % 5;
    let mode = if lane == 0 { "branch" } else { "novel" };
    let start = 1024 + 1000 * (4 * (batch / 5) + lane.saturating_sub(1));
    let archive = format!("outputs/walk-{:04}.jsonl", batch.saturating_sub(1));
    let source = if lane == 4 { &archive } else { "trace.jsonl" };
    let name = format!("walk-{batch:04}");
    let rows = checkpoint(
        &name,
        "./rank47_escape",
        &[
            "--mix",
            mode,
            source,
            "909",
            &start.to_string(),
            "1000",
            "100000",
            "512",
        ],
        false,
    )?;
    let t = rows.last().context("missing trial summary")?;
    let m = &rows[rows.len() - 2];
    ensure!(
        t["first"] == start
            && t["next"] == start + 1000
            && t["start"] == mode
            && t["seed"] == 909
            && t["steps"] == 100000
            && t["patience"] == 512,
        "incompatible checkpoint"
    );
    stats.walks += integer(t, "trials")?;
    stats.flips += integer(t, "flips")?;
    stats.restarts += integer(m, "elite_restarts")?;
    stats.rigid += integer(m, "rigid_first49")?;
    for n in m["profiles_at_min"]
        .as_object()
        .context("profiles")?
        .values()
    {
        stats.profiles += n.as_u64().context("profile count")?;
    }
    for (i, n) in t["by_class"]
        .as_array()
        .context("classes")?
        .iter()
        .enumerate()
    {
        stats.hits[i.min(5)] += n.as_u64().context("hit count")?;
    }
    for (r, n) in t["minima"].as_object().context("minima")? {
        stats.ranks[r.parse::<usize>()? - 47] += n.as_u64().context("walk count")?;
    }
    ensure!(
        stats.ranks.iter().sum::<u64>() == stats.walks
            && stats.hits.iter().sum::<u64>() == stats.ranks[0],
        "inconsistent results"
    );
    println!("{name} walks={} hits={:?}", stats.walks, stats.hits);
    Ok(())
}

#[derive(Clone, Copy)]
struct Part {
    parent: Option<usize>,
    first: usize,
    len: usize,
    budget: usize,
}
impl Part {
    fn args(&self) -> Vec<String> {
        let mut v = vec![
            "--branches".into(),
            C5.into(),
            "12".into(),
            self.budget.to_string(),
            self.first.to_string(),
            self.len.to_string(),
        ];
        if let Some(p) = self.parent {
            v.push(p.to_string());
        }
        v
    }
    fn label(&self) -> String {
        self.parent
            .map_or("root".to_string(), |n| format!("parent-{n}"))
    }
    fn solve(self) -> Result<Vec<Value>> {
        let args = self.args();
        let name = format!("{}-{:03}", self.label(), self.first);
        let rows = checkpoint(
            &name,
            "./gl_bounds",
            &args.iter().map(String::as_str).collect::<Vec<_>>(),
            true,
        )?;
        ensure!(
            rows.len() == 1 + self.len
                && rows[0]["budget"] == self.budget
                && rows[0]["parent"] == serde_json::json!(self.parent),
            "incompatible branch checkpoint"
        );
        for (i, r) in rows.iter().skip(1).enumerate() {
            ensure!(
                r["index"] == self.first + i && r["root"] == rows[0]["roots"][self.first + i],
                "wrong partition"
            );
        }
        Ok(rows)
    }
}
fn partitions(fixture: bool) -> Result<Vec<Part>> {
    let mut tasks = vec![];
    // The first five root branches reach the depth limit immediately.
    // Replace each by all of its disjoint second-helper cases.
    for parent in [None, Some(0), Some(1), Some(2), Some(3), Some(4)] {
        let mut p = Part {
            parent,
            first: 0,
            len: 0,
            budget: if parent.is_some() {
                1_500_000
            } else {
                12_000_000
            },
        };
        let args = p.args();
        let rows: Value = serde_json::from_str(&invoke(
            "./gl_bounds",
            &args.iter().map(String::as_str).collect::<Vec<_>>(),
        )?)?;
        let n = rows["roots"].as_array().context("roots")?.len();
        ensure!(n > 5, "unexpected empty partition");
        if fixture {
            p.first = n - 1;
            p.len = 1;
            p.budget = 1000;
            tasks.push(p);
            continue;
        }
        let size = if parent.is_none() { 1 } else { 4 };
        for i in (if parent.is_none() { 5 } else { 0 }..n).step_by(size) {
            tasks.push(Part {
                first: i,
                len: size.min(n - i),
                ..p
            });
        }
    }
    Ok(tasks)
}
fn run(stats: &mut Stats, monitor: &mut Monitor, fixture: bool) -> Result<()> {
    fs::create_dir_all("outputs")?;
    let manifest = format!(
        "round9-v1 fixture={fixture} trace-bytes={}\n",
        fs::metadata("trace.jsonl")?.len()
    );
    let file = "outputs/plan.txt";
    if Path::new(file).exists() {
        ensure!(
            fs::read_to_string(file)? == manifest
                && fs::read("trace.jsonl")? == fs::read("outputs/trace.jsonl")?,
            "wrong resume inputs"
        );
    } else {
        fs::copy("trace.jsonl", "outputs/trace.jsonl")?;
        fs::write(file, manifest)?;
    }
    let tasks = partitions(fixture)?;
    let batches = if fixture { 1 } else { 1000 };
    for slot in 0..=batches {
        if stopped() {
            bail!("stop requested")
        }
        // Interleave proof and walk checkpoints. A proof wave runs at most
        // six single-threaded jobs. No walker overlaps a proof wave.
        if slot % 10 == 0 {
            let wave = slot / 10;
            let waves = if fixture { 1 } else { batches / 10 + 1 };
            let chunk = &tasks[tasks.len() * wave / waves..tasks.len() * (wave + 1) / waves];
            for group in chunk.chunks(6) {
                let completed = thread::scope(|scope| {
                    let jobs: Vec<_> = group
                        .iter()
                        .map(|&p| scope.spawn(move || p.solve()))
                        .collect();
                    jobs.into_iter()
                        .map(|j| j.join().unwrap())
                        .collect::<Result<Vec<_>>>()
                })?;
                for rows in completed {
                    for row in &rows[1..] {
                        stats.nodes += integer(row, "nodes")?;
                        stats.cuts += integer(row, "cuts")?;
                        stats.branches += 1;
                        if row["outcome"] == "Excluded" {
                            stats.closed += 1;
                        } else {
                            stats.limits += 1;
                        }
                    }
                }
                println!(
                    "C5 tested={} excluded={} nodes={}",
                    stats.branches, stats.closed, stats.nodes
                );
                monitor.publish(stats, "running", fixture);
            }
        }
        if slot == batches {
            break;
        }
        walk(slot, stats)?;
        monitor.publish(stats, "running", false);
        if stats.hits[5] > 0 {
            println!("Review candidate in walk-{slot:04}");
            return Ok(());
        }
    }
    if !fixture
        && stats.branches == tasks.iter().map(|p| p.len as u64).sum::<u64>()
        && stats.limits == 0
    {
        stats.bound = 166;
    }
    Ok(())
}
fn execute() -> Result<()> {
    let fixture = match std::env::args().nth(1).as_deref() {
        Some("--full") => false,
        Some("--fixture") => true,
        _ => bail!("expected --full or --fixture"),
    };
    let mut stats = Stats {
        target: if fixture { 1000 } else { 1_000_000 },
        bound: 165,
        ..Stats::default()
    };
    let mut m = Monitor::open()?;
    m.publish(&stats, "running", true);
    let result = run(&mut stats, &mut m, fixture);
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
    let status = if stopped() {
        75
    } else if result.is_err() {
        1
    } else {
        0
    };
    let msg = format!(
        "exit={status} output={}/outputs result={result:?}",
        std::env::current_dir().unwrap().display()
    );
    println!("{msg}");
    fs::write("exit.txt", msg).expect("exit record");
    std::process::exit(status)
}
