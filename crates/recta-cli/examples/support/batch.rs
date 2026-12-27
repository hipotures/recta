//! Shared deterministic batch I/O and walk accounting.
use super::{Stats, WORKERS};
use anyhow::{Context, Result, ensure};
use recta_telemetry::a2_stop_requested as stopped;
use serde_json::Value;
use std::{fs, path::Path, process::Command};
pub(super) const C5: &str = "results/4x4x4_47_f2_163_168";
pub(super) fn invoke(program: &str, args: &[&str]) -> Result<String> {
    ensure!(!stopped(), "stop requested");
    let out = Command::new(program)
        .args(args)
        .env("RECTA_THREADS", WORKERS)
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
pub(super) fn checkpoint(
    name: &str,
    program: &str,
    args: &[&str],
    replay: bool,
) -> Result<Vec<Value>> {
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

pub(super) fn integer(v: &Value, key: &str) -> Result<u64> {
    v[key]
        .as_u64()
        .with_context(|| format!("missing integer {key}"))
}

pub(super) fn record_walk(
    rows: &[Value],
    mode: &str,
    start: usize,
    seed: usize,
    patience: usize,
    stats: &mut Stats,
) -> Result<()> {
    let t = rows.last().context("missing trial summary")?;
    let m = &rows[rows.len() - 2];
    ensure!(
        t["first"] == start
            && t["next"] == start + 1000
            && t["start"] == mode
            && t["seed"] == seed
            && t["steps"] == 100000
            && t["patience"] == patience,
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
    Ok(())
}
