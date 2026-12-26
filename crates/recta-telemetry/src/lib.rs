//! Pluggable telemetry sinks for `recta`, including a native **Visualis protocol v1** sink.
//!
//! Strict compliance with Visualis v1:
//! - Immutable versioned `definitions/00000001.json` (standard ECharts 6.1.0 options)
//! - Immutable per-measurement `pending/<uuid>.json` (at most 1 MiB)
//! - Non-JSON temp file + file `fsync` + `renameat2(RENAME_NOREPLACE)` + dir `fsync`
//! - Status enum strictly limited to `running`, `completed`, `failed`, `interrupted`
//! - Zero networking, zero hardcoded paths, zero hot-path allocations

use anyhow::{Context, Result, bail};
use serde_json::{Map, Value, json};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, SyncSender};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

pub const MAX_FILE_BYTES: usize = 1_048_576;

/// Validate a Visualis v1 identifier (`^[A-Za-z0-9_-]{1,80}$`, excluding reserved JS keys).
pub fn valid_id(s: &str) -> bool {
    if s.is_empty() || s.len() > 80 {
        return false;
    }
    if matches!(s, "__proto__" | "prototype" | "constructor") {
        return false;
    }
    s.bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// RFC 3339 UTC timestamp (`YYYY-MM-DDTHH:MM:SS.mmmZ`) with zero external dependencies.
pub fn now_utc_rfc3339() -> String {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let total_secs = dur.as_secs() as i64;
    let millis = dur.subsec_millis();
    let days = total_secs.div_euclid(86_400);
    let secs_of_day = total_secs.rem_euclid(86_400);
    let hour = secs_of_day / 3600;
    let min = (secs_of_day % 3600) / 60;
    let sec = secs_of_day % 60;

    // Howard Hinnant's civil-from-days algorithm.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let mut y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    if m <= 2 {
        y += 1;
    }
    format!("{y:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}.{millis:03}Z")
}

/// Generate a fresh RFC 4122 UUIDv4 hex string (32 lowercase hex chars, valid Visualis ID).
pub fn fresh_uuid_hex() -> String {
    let mut b = [0u8; 16];
    let mut filled = false;
    if let Ok(mut f) = File::open("/dev/urandom")
        && f.read_exact(&mut b).is_ok()
    {
        filled = true;
    }
    if !filled {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let mut x = (nanos as u64) ^ ((std::process::id() as u64).rotate_left(17));
        for chunk in b.as_chunks_mut::<8>().0 {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            chunk.copy_from_slice(&(z ^ (z >> 31)).to_le_bytes());
        }
    }
    b[6] = (b[6] & 0x0F) | 0x40;
    b[8] = (b[8] & 0x3F) | 0x80;
    let mut out = String::with_capacity(32);
    for byte in b {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// Normalize arbitrary status strings to the strict Visualis v1 status enum.
pub fn normalize_status(status: &str) -> &'static str {
    match status {
        "running" => "running",
        "completed" => "completed",
        "failed" => "failed",
        "interrupted" | "stopped" => "interrupted",
        _ => "running",
    }
}

fn env_nonempty(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

fn env_session_id() -> Option<String> {
    env_nonempty("RECTA_VISUALIS_SESSION")
        .or_else(|| env_nonempty("VISUALIS_SESSION"))
        .or_else(|| env_nonempty("A2_SESSION"))
}

fn resolve_title(default_title: &str) -> String {
    env_nonempty("VISUALIS_TITLE").unwrap_or_else(|| default_title.to_owned())
}

fn attach_session(
    def: &mut Value,
    default_title: &str,
    default_group_id: &str,
    default_group_title: &str,
) {
    if let Some(sess) = env_session_id()
        && valid_id(&sess)
    {
        def["session"] = json!({
            "id": sess,
            "title": env_nonempty("VISUALIS_SESSION_TITLE").unwrap_or_else(|| default_title.to_owned()),
            "group_id": env_nonempty("VISUALIS_GROUP_ID").unwrap_or_else(|| default_group_id.to_owned()),
            "group_title": env_nonempty("VISUALIS_GROUP_TITLE").unwrap_or_else(|| default_group_title.to_owned())
        });
    }
}

/// Apply an explicit Visualis v1 session (or env fallback) onto a definition JSON.
///
/// Precedence for session ID: explicit `session_id` -> `RECTA_VISUALIS_SESSION`
/// -> `VISUALIS_SESSION` -> `A2_SESSION`. Returns the resolved session ID if attached.
pub fn apply_session(
    def: &mut Value,
    session_id: Option<&str>,
    session_title: Option<&str>,
    fallback_group_id: &str,
    fallback_group_title: &str,
) -> Result<Option<String>> {
    let resolved_id = match session_id.map(str::trim).filter(|s| !s.is_empty()) {
        Some(s) => {
            if !valid_id(s) {
                bail!("invalid Visualis session ID '{s}' (must match ^[A-Za-z0-9_-]{{1,80}}$)");
            }
            Some(s.to_owned())
        }
        None => env_session_id().filter(|s| valid_id(s)),
    };
    let Some(sid) = resolved_id else {
        return Ok(None);
    };
    let existing = def.get("session").and_then(|v| v.as_object());
    let title = session_title
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| env_nonempty("VISUALIS_SESSION_TITLE"))
        .or_else(|| existing.and_then(|m| m.get("title")).and_then(|v| v.as_str()).map(str::to_owned))
        .or_else(|| def.get("title").and_then(|v| v.as_str()).map(str::to_owned))
        .unwrap_or_else(|| sid.clone());
    let group_id = env_nonempty("VISUALIS_GROUP_ID")
        .or_else(|| existing.and_then(|m| m.get("group_id")).and_then(|v| v.as_str()).map(str::to_owned))
        .filter(|s| valid_id(s))
        .unwrap_or_else(|| fallback_group_id.to_owned());
    let group_title = env_nonempty("VISUALIS_GROUP_TITLE")
        .or_else(|| existing.and_then(|m| m.get("group_title")).and_then(|v| v.as_str()).map(str::to_owned))
        .unwrap_or_else(|| fallback_group_title.to_owned());
    let mut obj = json!({
        "id": sid,
        "title": title.chars().take(256).collect::<String>(),
        "group_id": group_id,
        "group_title": group_title.chars().take(256).collect::<String>(),
    });
    if let Some(pt) = existing.and_then(|m| m.get("planned_trials")) {
        obj["planned_trials"] = pt.clone();
    }
    def["session"] = obj;
    Ok(Some(sid))
}

fn summary_dataset_defs() -> (Value, Value) {
    let trial_identity = json!({
        "id": "trial-identity",
        "mode": "snapshot",
        "dimensions": [
            {"id": "ring", "label": "Ring", "type": "string"},
            {"id": "tensor", "label": "Tensor", "type": "string"},
            {"domain": "discrete", "id": "start_rank", "label": "Start ops q", "min": 0, "quantization": 1, "type": "integer"},
            {"domain": "discrete", "id": "target_rank", "label": "Target ops q", "min": 0, "quantization": 1, "type": "integer"},
            {"id": "policies", "label": "Policy", "type": "string"},
            {"id": "a2_run_id", "label": "A2 run", "type": "string"}
        ]
    });
    let summary = json!({
        "id": "summary",
        "mode": "snapshot",
        "dimensions": [
            {"id": "policy", "label": "Policy", "type": "string"},
            {"domain": "discrete", "id": "start_rank", "label": "Start ops q", "min": 0, "quantization": 1, "type": "integer"},
            {"domain": "discrete", "id": "best_rank", "label": "Best ops q", "min": 0, "quantization": 1, "type": "integer"},
            {"domain": "discrete", "id": "target", "label": "Target ops q", "min": 0, "quantization": 1, "type": "integer"},
            {"id": "wall_s", "label": "Wall time", "nullable": false, "precision": 1, "type": "number", "unit": "s"}
        ]
    });
    (trial_identity, summary)
}

/// Read operator-configured Visualis spool root from `VISUALIS_SPOOL` (never hardcoded).
pub fn configured_spool() -> Option<PathBuf> {
    std::env::var_os("VISUALIS_SPOOL")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

/// Optional A2 run registration helper (writes `.a2/mv-experiment` when `A2_RUN_ID` is set).
pub fn register_a2_experiment(experiment_id: &str) -> Result<()> {
    if let Ok(run_id) = std::env::var("A2_RUN_ID") {
        let rid = run_id.trim();
        if !rid.is_empty() {
            let p = Path::new(".a2/mv-experiment");
            if let Some(parent) = p.parent() {
                fs::create_dir_all(parent)?;
            }
            let tmp = p.with_extension(format!("tmp.{}", fresh_uuid_hex()));
            let mut f = OpenOptions::new().create_new(true).write(true).open(&tmp)?;
            f.write_all(format!("{rid} {experiment_id}\n").as_bytes())?;
            f.sync_all()?;
            fs::rename(&tmp, p)?;
        }
    }
    Ok(())
}

/// Check if `.a2/stop` has been created to request graceful termination.
pub fn a2_stop_requested() -> bool {
    Path::new(".a2/stop").exists()
}

/// Write an immutable JSON document using:
/// non-JSON temp file -> `write_all` -> file `fsync` -> `renameat2(RENAME_NOREPLACE)` -> dir `fsync`.
fn publish_immutable_json(path: &Path, value: &Value) -> Result<()> {
    let bytes = serde_json::to_vec(value)?;
    if bytes.len() > MAX_FILE_BYTES {
        bail!(
            "Visualis document exceeds 1 MiB limit ({} bytes > {MAX_FILE_BYTES})",
            bytes.len()
        );
    }
    let dir = path.parent().context("missing spool directory")?;
    let tmp = dir.join(format!(".{}.tmp", fresh_uuid_hex()));
    let mut f = OpenOptions::new().create_new(true).write(true).open(&tmp)?;
    let res = (|| -> Result<()> {
        f.write_all(&bytes)?;
        f.sync_all()?;
        #[cfg(target_os = "linux")]
        {
            use std::ffi::CString;
            use std::os::unix::ffi::OsStrExt;
            let from = CString::new(tmp.as_os_str().as_bytes())?;
            let to = CString::new(path.as_os_str().as_bytes())?;
            let rc = unsafe {
                libc::renameat2(
                    libc::AT_FDCWD,
                    from.as_ptr(),
                    libc::AT_FDCWD,
                    to.as_ptr(),
                    libc::RENAME_NOREPLACE,
                )
            };
            if rc != 0 {
                return Err(std::io::Error::last_os_error().into());
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            fs::hard_link(&tmp, path)?;
            fs::remove_file(&tmp)?;
        }
        File::open(dir)?.sync_all()?;
        Ok(())
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res
}

/// Coarse-grained checkpoint snapshot reported to a `TelemetrySink`.
#[derive(Clone, Debug)]
pub struct CobF2Sample {
    pub status: &'static str,
    pub elapsed_s: f64,
    pub d: usize,
    pub rank: usize,
    pub core_l: usize,
    pub core_r: usize,
    pub core_p: usize,
    pub cob_l: usize,
    pub cob_r: usize,
    pub cob_p: usize,
    pub c_num: u64,
    pub c_den: u64,
    pub c_val: f64,
    pub bases_evaluated: usize,
}

#[derive(Clone, Debug)]
pub struct CobQSample {
    pub status: &'static str,
    pub elapsed_s: f64,
    pub d: usize,
    pub rem_dim: usize,
    pub best_q: usize,
    pub best_canon: usize,
    pub evals: usize,
    pub ring_label: String,
}

#[derive(Clone, Debug)]
pub struct OptSample {
    pub status: &'static str,
    pub phase: &'static str,
    pub elapsed_s: f64,
    pub trials_done: usize,
    pub trials_per_phase: usize,
    pub best_total: usize,
    pub best_adds: usize,
    pub best_shifts: usize,
    pub best_scalings: usize,
    pub best_unary_neg: usize,
    pub ring_label: String,
    pub shape_label: String,
    pub verified: bool,
}

#[derive(Clone, Debug)]
pub struct SatLnsQRemBucket {
    pub q_rem: usize,
    pub unsat: usize,
    pub timeout: usize,
    pub sat: usize,
}

#[derive(Clone, Debug)]
pub struct SatLnsSample {
    pub status: &'static str,
    pub elapsed_s: f64,
    pub pass_idx: usize,
    pub initial_q: usize,
    pub best_q: usize,
    pub target_q: usize,
    pub windows_done: usize,
    pub windows_total: usize,
    pub unsat: usize,
    pub timeout: usize,
    pub per_q_rem: Vec<SatLnsQRemBucket>,
    pub factor: String,
    pub transposed: bool,
    pub verified: bool,
}

/// Shared telemetry sample for subcommands without a bespoke multi-chart definition
/// (`cob-exact` Z, `transpose`, `compact`, `verify`, `bench`).
#[derive(Clone, Debug)]
pub struct SubcommandSample {
    pub status: &'static str,
    pub elapsed_s: f64,
    pub subcommand: &'static str,
    pub phase: String,
    pub step_idx: usize,
    pub steps_total: usize,
    pub primary_label: &'static str,
    pub primary_metric: usize,
    pub secondary_label: &'static str,
    pub secondary_metric: usize,
    pub metrics: Vec<(String, usize)>,
    pub verified: bool,
}

#[derive(Clone, Debug)]
pub struct FlipHuntRow {
    pub cand: String,
    pub rank: usize,
    pub est_core: usize,
    pub bp_split: String,
    pub uniq_counts: String,
    pub uniq_sum: usize,
    pub nnz: usize,
}

#[derive(Clone, Debug)]
pub struct FlipHuntSample {
    pub status: &'static str,
    pub elapsed_s: f64,
    pub flips: u64,
    pub flips_per_s: f64,
    pub plus_moves: u64,
    pub best_rank: usize,
    pub r47_hits: u64,
    pub unique_r47: u64,
    pub best_est_core: usize,
    pub best_uniq: usize,
    pub top_rows: Vec<FlipHuntRow>,
}

#[derive(Clone, Debug)]
pub struct RankLnsRow {
    pub cand: String,
    pub rank: usize,
    pub est_core: usize,
    pub bp_split: String,
    pub uniq_counts: String,
    pub uniq_sum: usize,
    pub nnz: usize,
    pub pairs: usize,
    pub from_m: usize,
}

#[derive(Clone, Debug)]
pub struct RankLnsSample {
    pub status: &'static str,
    pub elapsed_s: f64,
    pub subsets_tried: usize,
    pub subsets_total: usize,
    pub sat_hits: usize,
    pub unsat: usize,
    pub timeouts: usize,
    pub unique_r47: usize,
    pub pairs_unlocked: usize,
    pub best_est_core: usize,
    pub top_rows: Vec<RankLnsRow>,
}

/// Modular telemetry sink boundary. Zero allocations when disabled (`NoopSink`).
pub trait TelemetrySink: Send {
    fn experiment_id(&self) -> Option<&str> {
        None
    }
    fn emit_cob_f2(&mut self, _sample: &CobF2Sample) {}
    fn emit_cob_q(&mut self, _sample: &CobQSample) {}
    fn emit_opt(&mut self, _sample: &OptSample) {}
    fn emit_sat_lns(&mut self, _sample: &SatLnsSample) {}
    fn emit_subcommand(&mut self, _sample: &SubcommandSample) {}
    fn emit_flip_hunt(&mut self, _sample: &FlipHuntSample) {}
    fn emit_rank_lns(&mut self, _sample: &RankLnsSample) {}
    fn finish(&mut self, _status: &str) {}
}

/// Zero-overhead no-op sink used when `--no-telemetry` is set or no spool is configured.
#[derive(Default)]
pub struct NoopSink;

impl TelemetrySink for NoopSink {}

/// Build a canonical Visualis v1 definition for `recta cob` over `F_2`.
pub fn cob_f2_definition(
    experiment_id: &str,
    title: &str,
    d: usize,
    rank: usize,
    floor_core: usize,
    source: &str,
) -> Value {
    let num = |id: &str, label: &str, unit: &str, nullable: bool, precision: u64| {
        json!({"id": id, "type": "number", "label": label, "unit": unit, "nullable": nullable, "precision": precision})
    };
    let int_dim = |id: &str, label: &str, min: u64| {
        json!({"id": id, "type": "integer", "domain": "discrete", "min": min, "quantization": 1, "label": label})
    };
    let mut def = json!({
        "protocol_version": 1,
        "experiment_id": experiment_id,
        "version": 1,
        "title": title,
        "description": format!("recta F2 alternative-basis CoB search (d={d}, rank={rank}, distinct-row floor={floor_core}) on {source}. Verified exact Brent and all 6 SLPs at checkpoints."),
        "datasets": [
            {
                "id": "cob-progress-v1",
                "mode": "append",
                "dimensions": [
                    {"id": "time", "type": "time", "domain": "temporal"},
                    num("elapsed_s", "Elapsed", "s", false, 1),
                    int_dim("best_core", "Best core XORs", 0),
                    num("best_c", "Leading constant C", "", false, 6),
                    int_dim("best_l", "L core XORs", 0),
                    int_dim("best_r", "R core XORs", 0),
                    int_dim("best_p", "P core XORs", 0),
                    int_dim("best_cob", "CoB XORs", 0),
                    int_dim("best_one_shot", "One-shot n=4 XORs", 0),
                    int_dim("bases_evaluated", "Bases evaluated", 0),
                    num("bases_per_s", "Bases/s", "bases/s", true, 1)
                ]
            },
            {
                "id": "cob-kpis-v1",
                "mode": "snapshot",
                "dimensions": [
                    int_dim("best_core", "Best core XORs", 0),
                    int_dim("floor_core", "Exact distinct-row floor", 0),
                    int_dim("gap_to_floor", "Gap to floor", 0),
                    num("best_c", "Leading constant C", "", false, 6),
                    {"id": "best_c_exact", "type": "string", "label": "Exact C"},
                    int_dim("best_l", "L core XORs", 0),
                    int_dim("best_r", "R core XORs", 0),
                    int_dim("best_p", "P core XORs", 0),
                    int_dim("best_cob", "CoB XORs", 0),
                    int_dim("best_one_shot", "One-shot n=4 XORs", 0),
                    int_dim("bases_evaluated", "Bases evaluated", 0),
                    num("bases_per_s", "Bases/s", "bases/s", true, 1),
                    {"id": "a2_run_id", "type": "string", "label": "A2 run"}
                ]
            },
            {
                "id": "cob-legs-v1",
                "mode": "snapshot",
                "dimensions": [
                    {"id": "leg", "type": "string", "domain": "categorical", "label": "Leg"},
                    int_dim("core_ops", "Core XORs", 0),
                    int_dim("floor_ops", "Floor XORs", 0),
                    int_dim("gap_ops", "Slack vs floor", 0),
                    int_dim("cob_ops", "CoB XORs", 0)
                ]
            }
        ],
        "widgets": [
            {"id": "kpi-best-core", "title": "Best core XORs", "kind": "kpi", "datasets": ["cob-kpis-v1"], "field": "best_core", "reduce": "min"},
            {"id": "kpi-best-cob", "title": "Best CoB XORs", "kind": "kpi", "datasets": ["cob-kpis-v1"], "field": "best_cob", "reduce": "last"},
            {"id": "kpi-rate", "title": "Bases/s", "kind": "kpi", "datasets": ["cob-kpis-v1"], "field": "bases_per_s", "reduce": "last"},
            {"id": "kpi-summary", "title": "Current verified best", "kind": "table", "datasets": ["cob-kpis-v1"]},
            {"id": "leg-breakdown", "title": "Per-leg core vs floor & CoB", "kind": "table", "datasets": ["cob-legs-v1"]},
            {
                "id": "core-progress",
                "title": "Best verified core XORs",
                "kind": "chart",
                "datasets": ["cob-progress-v1"],
                "option": {
                    "xAxis": {"type": "value", "name": "Elapsed (s)"},
                    "yAxis": {"type": "value", "scale": true, "minInterval": 1, "name": "XORs"},
                    "series": [{
                        "name": "Best core XORs",
                        "type": "line",
                        "step": "end",
                        "showSymbol": true,
                        "datasetIndex": 0,
                        "encode": {"x": "elapsed_s", "y": "best_core"},
                        "markLine": {"silent": true, "symbol": "none", "data": [{"yAxis": floor_core, "name": "Floor"}]}
                    }]
                }
            },
            {
                "id": "c-progress",
                "title": "Leading constant C and throughput",
                "kind": "chart",
                "datasets": ["cob-progress-v1"],
                "option": {
                    "xAxis": {"type": "value", "name": "Elapsed (s)"},
                    "yAxis": [
                        {"type": "value", "scale": true, "name": "C", "position": "left"},
                        {"type": "value", "position": "right", "min": 0, "name": "bases/s"}
                    ],
                    "series": [
                        {"name": "Leading constant C", "type": "line", "step": "end", "showSymbol": true, "datasetIndex": 0, "yAxisIndex": 0, "encode": {"x": "elapsed_s", "y": "best_c"}},
                        {"name": "Bases/s", "type": "line", "showSymbol": false, "datasetIndex": 0, "yAxisIndex": 1, "encode": {"x": "elapsed_s", "y": "bases_per_s"}}
                    ]
                }
            }
        ],
        "layout": [
            {
                "title": format!("4x4:{rank} F2 CoB (d={d})"),
                "panels": [
                    {"title": "Key metrics", "columns": 3, "widgets": ["kpi-best-core", "kpi-best-cob", "kpi-rate"]},
                    {"title": "Current verified best", "columns": 1, "widgets": ["kpi-summary"]},
                    {"title": "Per-leg breakdown", "columns": 1, "widgets": ["leg-breakdown"]},
                    {"title": "Convergence", "columns": 2, "widgets": ["core-progress", "c-progress"]}
                ]
            }
        ]
    });
    attach_session(&mut def, title, "cob-f2", "4x4 F2 CoB");
    def
}

/// Build a canonical Visualis v1 definition for `recta cob` over `Z`/`Z[1/2]`/`Q`.
pub fn cob_q_definition(
    experiment_id: &str,
    title: &str,
    d: usize,
    rows: usize,
    cols: usize,
    rem_dim: usize,
    source: &str,
) -> Value {
    let num = |id: &str, label: &str, unit: &str, nullable: bool, precision: u64| {
        json!({"id": id, "type": "number", "label": label, "unit": unit, "nullable": nullable, "precision": precision})
    };
    let int_dim = |id: &str, label: &str, min: u64| {
        json!({"id": id, "type": "integer", "domain": "discrete", "min": min, "quantization": 1, "label": label})
    };
    let eff_title = resolve_title(title);
    let (ds_identity, ds_summary) = summary_dataset_defs();
    let mut def = json!({
        "protocol_version": 1,
        "experiment_id": experiment_id,
        "version": 1,
        "title": eff_title,
        "description": format!("recta exact Q/Z[1/2] CoB search (d={d}, shape={rows}x{cols}, R-d={rem_dim}) on {source}."),
        "datasets": [
            {
                "id": "cobq-progress-v1",
                "mode": "append",
                "dimensions": [
                    {"id": "time", "type": "time", "domain": "temporal"},
                    num("elapsed_s", "Elapsed", "s", false, 1),
                    int_dim("best_q", "Best leg ops q", 0),
                    num("best_c_leg", "Best C_leg", "", false, 6),
                    int_dim("best_canon", "Canonical rows", 0),
                    int_dim("evals", "Evaluations", 0),
                    num("evals_per_s", "Eval/s", "eval/s", true, 1)
                ]
            },
            {
                "id": "cobq-kpis-v1",
                "mode": "snapshot",
                "dimensions": [
                    int_dim("best_q", "Best leg ops q", 0),
                    int_dim("floor_q", "Distinct-row floor (R-d)", 0),
                    int_dim("gap_to_floor", "Slack vs floor", 0),
                    num("best_c_leg", "Best C_leg", "", false, 6),
                    {"id": "best_c_exact", "type": "string", "label": "Exact C_leg"},
                    int_dim("best_canon", "Canonical rows", 0),
                    int_dim("evals", "Evaluations", 0),
                    num("evals_per_s", "Eval/s", "eval/s", true, 1),
                    {"id": "ring", "type": "string", "label": "Ring"},
                    {"id": "a2_run_id", "type": "string", "label": "A2 run"}
                ]
            },
            ds_identity,
            ds_summary
        ],
        "widgets": [
            {"id": "kpi-best-q", "title": "Best leg ops q", "kind": "kpi", "datasets": ["cobq-kpis-v1"], "field": "best_q", "reduce": "min"},
            {"id": "kpi-eval-rate", "title": "Eval/s", "kind": "kpi", "datasets": ["cobq-kpis-v1"], "field": "evals_per_s", "reduce": "last"},
            {"id": "kpi-summary", "title": "Current verified best", "kind": "table", "datasets": ["cobq-kpis-v1"]},
            {
                "id": "q-progress",
                "title": "Best verified leg operations q",
                "kind": "chart",
                "datasets": ["cobq-progress-v1"],
                "option": {
                    "xAxis": {"type": "value", "name": "Elapsed (s)"},
                    "yAxis": [
                        {"type": "value", "scale": true, "minInterval": 1, "name": "Ops q", "position": "left"},
                        {"type": "value", "position": "right", "min": 0, "name": "eval/s"}
                    ],
                    "series": [
                        {
                            "name": "Best q",
                            "type": "line",
                            "step": "end",
                            "showSymbol": true,
                            "datasetIndex": 0,
                            "yAxisIndex": 0,
                            "encode": {"x": "elapsed_s", "y": "best_q"},
                            "markLine": {"silent": true, "symbol": "none", "data": [{"yAxis": rem_dim, "name": "Floor R-d"}]}
                        },
                        {
                            "name": "Eval/s",
                            "type": "line",
                            "showSymbol": false,
                            "datasetIndex": 0,
                            "yAxisIndex": 1,
                            "encode": {"x": "elapsed_s", "y": "evals_per_s"}
                        }
                    ]
                }
            }
        ],
        "layout": [
            {
                "title": format!("{eff_title} (d={d})"),
                "panels": [
                    {"title": "Key metrics", "columns": 2, "widgets": ["kpi-best-q", "kpi-eval-rate"]},
                    {"title": "Current verified best", "columns": 1, "widgets": ["kpi-summary"]},
                    {"title": "Convergence", "columns": 1, "widgets": ["q-progress"]}
                ]
            }
        ]
    });
    attach_session(&mut def, &eff_title, "cob-q", "Z/Z[1/2] CoB");
    def
}

/// Build a canonical Visualis v1 definition for `recta opt`.
pub fn opt_definition(
    experiment_id: &str,
    title: &str,
    ring: &str,
    shape: &str,
    trials_per_phase: usize,
    source: &str,
) -> Value {
    let num = |id: &str, label: &str, unit: &str, nullable: bool, precision: u64| {
        json!({"id": id, "type": "number", "label": label, "unit": unit, "nullable": nullable, "precision": precision})
    };
    let int_dim = |id: &str, label: &str, min: u64| {
        json!({"id": id, "type": "integer", "domain": "discrete", "min": min, "quantization": 1, "label": label})
    };
    let eff_title = resolve_title(title);
    let (ds_identity, ds_summary) = summary_dataset_defs();
    let mut def = json!({
        "protocol_version": 1,
        "experiment_id": experiment_id,
        "version": 1,
        "title": eff_title,
        "description": format!("recta SLP optimization ({ring}, shape={shape}, trials/phase={trials_per_phase}) on {source}. Final counts verified exactly against the input matrix."),
        "datasets": [
            {
                "id": "opt-progress-v1",
                "mode": "append",
                "dimensions": [
                    {"id": "time", "type": "time", "domain": "temporal"},
                    num("elapsed_s", "Elapsed", "s", false, 3),
                    {"id": "phase", "type": "string", "domain": "categorical", "label": "Phase"},
                    int_dim("trials_done", "Trials done", 0),
                    int_dim("best_total", "Best total ops", 0),
                    int_dim("best_adds", "Add/Sub", 0),
                    int_dim("best_shifts", "Shifts", 0),
                    int_dim("best_scalings", "Scalings", 0),
                    int_dim("best_unary_neg", "Unary neg", 0),
                    num("trials_per_s", "Trials/s", "trials/s", true, 1)
                ]
            },
            {
                "id": "opt-kpis-v1",
                "mode": "snapshot",
                "dimensions": [
                    int_dim("best_total", "Best total ops", 0),
                    int_dim("best_adds", "Add/Sub", 0),
                    int_dim("best_shifts", "Shifts", 0),
                    int_dim("best_scalings", "Scalings", 0),
                    int_dim("best_unary_neg", "Unary neg", 0),
                    int_dim("trials_done", "Trials done", 0),
                    int_dim("trials_per_phase", "Trials / phase", 0),
                    num("trials_per_s", "Trials/s", "trials/s", true, 1),
                    {"id": "phase", "type": "string", "label": "Phase"},
                    {"id": "ring", "type": "string", "label": "Ring"},
                    {"id": "shape", "type": "string", "label": "Shape"},
                    {"id": "verified", "type": "boolean", "label": "Verified"},
                    {"id": "a2_run_id", "type": "string", "label": "A2 run"}
                ]
            },
            {
                "id": "opt-breakdown-v1",
                "mode": "snapshot",
                "dimensions": [
                    {"id": "op_kind", "type": "string", "domain": "categorical", "label": "Operation"},
                    int_dim("count", "Count", 0)
                ]
            },
            ds_identity,
            ds_summary
        ],
        "widgets": [
            {"id": "kpi-best-total", "title": "Best total ops", "kind": "kpi", "datasets": ["opt-kpis-v1"], "field": "best_total", "reduce": "min"},
            {"id": "kpi-adds", "title": "Add/Sub", "kind": "kpi", "datasets": ["opt-kpis-v1"], "field": "best_adds", "reduce": "last"},
            {"id": "kpi-rate", "title": "Trials/s", "kind": "kpi", "datasets": ["opt-kpis-v1"], "field": "trials_per_s", "reduce": "last"},
            {"id": "kpi-summary", "title": "Current best", "kind": "table", "datasets": ["opt-kpis-v1"]},
            {
                "id": "total-progress",
                "title": "Best total ops and throughput",
                "kind": "chart",
                "datasets": ["opt-progress-v1"],
                "option": {
                    "xAxis": {"type": "value", "name": "Elapsed (s)"},
                    "yAxis": [
                        {"type": "value", "scale": true, "minInterval": 1, "name": "Ops", "position": "left"},
                        {"type": "value", "position": "right", "min": 0, "name": "trials/s"}
                    ],
                    "series": [
                        {
                            "name": "Best total ops",
                            "type": "line",
                            "step": "end",
                            "showSymbol": true,
                            "datasetIndex": 0,
                            "yAxisIndex": 0,
                            "encode": {
                                "x": "elapsed_s",
                                "y": "best_total",
                                "tooltip": ["phase", "trials_done", "best_adds", "best_shifts", "best_scalings", "best_unary_neg"]
                            }
                        },
                        {
                            "name": "Trials/s",
                            "type": "line",
                            "showSymbol": false,
                            "datasetIndex": 0,
                            "yAxisIndex": 1,
                            "encode": {"x": "elapsed_s", "y": "trials_per_s"}
                        }
                    ]
                }
            },
            {
                "id": "ops-composition",
                "title": "Operation breakdown over time",
                "kind": "chart",
                "datasets": ["opt-progress-v1"],
                "option": {
                    "xAxis": {"type": "value", "name": "Elapsed (s)"},
                    "yAxis": {"type": "value", "min": 0, "minInterval": 1, "name": "Ops"},
                    "series": [
                        {"name": "Add/Sub", "type": "line", "step": "end", "showSymbol": true, "datasetIndex": 0, "encode": {"x": "elapsed_s", "y": "best_adds"}},
                        {"name": "Shifts", "type": "line", "step": "end", "showSymbol": true, "datasetIndex": 0, "encode": {"x": "elapsed_s", "y": "best_shifts"}},
                        {"name": "Scalings", "type": "line", "step": "end", "showSymbol": true, "datasetIndex": 0, "encode": {"x": "elapsed_s", "y": "best_scalings"}},
                        {"name": "Unary neg", "type": "line", "step": "end", "showSymbol": true, "datasetIndex": 0, "encode": {"x": "elapsed_s", "y": "best_unary_neg"}}
                    ]
                }
            },
            {
                "id": "phase-progress",
                "title": "Active phase and best total ops",
                "kind": "chart",
                "datasets": ["opt-progress-v1"],
                "option": {
                    "xAxis": {"type": "value", "name": "Elapsed (s)"},
                    "yAxis": [
                        {"type": "value", "scale": true, "minInterval": 1, "name": "Ops", "position": "left"},
                        {"type": "category", "name": "Phase", "position": "right"}
                    ],
                    "series": [
                        {"name": "Best total ops", "type": "line", "step": "end", "showSymbol": false, "datasetIndex": 0, "yAxisIndex": 0, "encode": {"x": "elapsed_s", "y": "best_total", "tooltip": ["phase", "trials_done"]}},
                        {"name": "Phase", "type": "line", "step": "end", "showSymbol": false, "datasetIndex": 0, "yAxisIndex": 1, "encode": {"x": "elapsed_s", "y": "phase", "tooltip": ["best_total", "trials_done"]}}
                    ]
                }
            },
            {
                "id": "op-breakdown",
                "title": "Current operation counts",
                "kind": "chart",
                "datasets": ["opt-breakdown-v1"],
                "option": {
                    "xAxis": {"type": "category", "name": "Operation"},
                    "yAxis": {"type": "value", "min": 0, "minInterval": 1, "name": "Count"},
                    "series": [
                        {"name": "Ops", "type": "bar", "datasetIndex": 0, "encode": {"x": "op_kind", "y": "count"}}
                    ]
                }
            }
        ],
        "layout": [
            {
                "title": format!("OPT {ring} ({shape})"),
                "panels": [
                    {"title": "Key metrics", "columns": 3, "widgets": ["kpi-best-total", "kpi-adds", "kpi-rate"]},
                    {"title": "Current best", "columns": 1, "widgets": ["kpi-summary"]},
                    {"title": "Convergence", "columns": 2, "widgets": ["total-progress", "ops-composition"]},
                    {"title": "Operation breakdown", "columns": 2, "widgets": ["op-breakdown", "phase-progress"]}
                ]
            }
        ]
    });
    attach_session(&mut def, &eff_title, "opt", "SLP Optimization");
    def
}

/// Build a canonical Visualis v1 definition for `recta sat-lns`.
pub fn sat_lns_definition(
    experiment_id: &str,
    title: &str,
    initial_q: usize,
    factor: &str,
    transposed: bool,
    source: &str,
) -> Value {
    let num = |id: &str, label: &str, unit: &str, nullable: bool, precision: u64| {
        json!({"id": id, "type": "number", "label": label, "unit": unit, "nullable": nullable, "precision": precision})
    };
    let int_dim = |id: &str, label: &str, min: u64| {
        json!({"id": id, "type": "integer", "domain": "discrete", "min": min, "quantization": 1, "label": label})
    };
    let eff_title = resolve_title(title);
    let mut def = json!({
        "protocol_version": 1,
        "experiment_id": experiment_id,
        "version": 1,
        "title": eff_title,
        "description": format!("recta F2 SAT-LNS (factor={factor}, transposed={transposed}, initial_q={initial_q}) on {source}. Verified exact F2 SLP on every improvement and completion."),
        "datasets": [
            {
                "id": "satlns-progress-v1",
                "mode": "append",
                "dimensions": [
                    {"id": "time", "type": "time", "domain": "temporal"},
                    num("elapsed_s", "Elapsed", "s", false, 2),
                    int_dim("pass_idx", "Pass", 0),
                    int_dim("best_q", "Best XOR gates", 0),
                    int_dim("target_q", "Target XOR gates", 0),
                    int_dim("windows_done", "Windows done", 0),
                    int_dim("windows_total", "Windows total", 0),
                    int_dim("unsat", "UNSAT", 0),
                    int_dim("timeout", "Timeout", 0),
                    num("windows_per_s", "Windows/s", "win/s", true, 2)
                ]
            },
            {
                "id": "satlns-kpis-v1",
                "mode": "snapshot",
                "dimensions": [
                    int_dim("best_q", "Best XOR gates", 0),
                    int_dim("initial_q", "Initial XOR gates", 0),
                    int_dim("target_q", "Target XOR gates", 0),
                    int_dim("windows_done", "Windows done", 0),
                    int_dim("windows_total", "Windows total", 0),
                    int_dim("unsat", "UNSAT", 0),
                    int_dim("timeout", "Timeout", 0),
                    num("windows_per_s", "Windows/s", "win/s", true, 2),
                    int_dim("pass_idx", "Pass", 0),
                    {"id": "factor", "type": "string", "label": "Factor"},
                    {"id": "transposed", "type": "boolean", "label": "Transposed"},
                    {"id": "verified", "type": "boolean", "label": "Verified"},
                    {"id": "a2_run_id", "type": "string", "label": "A2 run"}
                ]
            },
            {
                "id": "satlns-qrem-v1",
                "mode": "snapshot",
                "dimensions": [
                    {"id": "q_rem", "type": "string", "domain": "categorical", "label": "q_rem"},
                    int_dim("unsat", "UNSAT", 0),
                    int_dim("timeout", "Timeout", 0),
                    int_dim("sat", "SAT", 0),
                    int_dim("total", "Total", 0)
                ]
            }
        ],
        "widgets": [
            {"id": "kpi-best-q", "title": "Best XOR gates", "kind": "kpi", "datasets": ["satlns-kpis-v1"], "field": "best_q", "reduce": "min"},
            {"id": "kpi-windows", "title": "Windows done", "kind": "kpi", "datasets": ["satlns-kpis-v1"], "field": "windows_done", "reduce": "last"},
            {"id": "kpi-unsat", "title": "UNSAT", "kind": "kpi", "datasets": ["satlns-kpis-v1"], "field": "unsat", "reduce": "last"},
            {"id": "kpi-timeout", "title": "Timeout", "kind": "kpi", "datasets": ["satlns-kpis-v1"], "field": "timeout", "reduce": "last"},
            {"id": "kpi-summary", "title": "Current SAT-LNS state", "kind": "table", "datasets": ["satlns-kpis-v1"]},
            {
                "id": "q-progress",
                "title": "Best verified XOR gates and window throughput",
                "kind": "chart",
                "datasets": ["satlns-progress-v1"],
                "option": {
                    "xAxis": {"type": "value", "name": "Elapsed (s)"},
                    "yAxis": [
                        {"type": "value", "scale": true, "minInterval": 1, "name": "XOR gates", "position": "left"},
                        {"type": "value", "position": "right", "min": 0, "name": "win/s"}
                    ],
                    "series": [
                        {"name": "Best q", "type": "line", "step": "end", "showSymbol": true, "datasetIndex": 0, "yAxisIndex": 0, "encode": {"x": "elapsed_s", "y": "best_q", "tooltip": ["pass_idx", "target_q", "windows_done", "unsat", "timeout"]}},
                        {"name": "Windows/s", "type": "line", "showSymbol": false, "datasetIndex": 0, "yAxisIndex": 1, "encode": {"x": "elapsed_s", "y": "windows_per_s"}}
                    ]
                }
            },
            {
                "id": "qrem-breakdown",
                "title": "Per-q_rem window outcomes",
                "kind": "chart",
                "datasets": ["satlns-qrem-v1"],
                "option": {
                    "xAxis": {"type": "category", "name": "q_rem"},
                    "yAxis": {"type": "value", "min": 0, "minInterval": 1, "name": "Windows"},
                    "series": [
                        {"name": "SAT", "type": "bar", "stack": "w", "datasetIndex": 0, "encode": {"x": "q_rem", "y": "sat"}},
                        {"name": "UNSAT", "type": "bar", "stack": "w", "datasetIndex": 0, "encode": {"x": "q_rem", "y": "unsat"}},
                        {"name": "Timeout", "type": "bar", "stack": "w", "datasetIndex": 0, "encode": {"x": "q_rem", "y": "timeout"}}
                    ]
                }
            },
            {"id": "qrem-table", "title": "Per-q_rem counts", "kind": "table", "datasets": ["satlns-qrem-v1"]}
        ],
        "layout": [
            {
                "title": format!("SAT-LNS F2 ({factor})"),
                "panels": [
                    {"title": "Key metrics", "columns": 4, "widgets": ["kpi-best-q", "kpi-windows", "kpi-unsat", "kpi-timeout"]},
                    {"title": "Summary", "columns": 1, "widgets": ["kpi-summary"]},
                    {"title": "Progress", "columns": 2, "widgets": ["q-progress", "qrem-breakdown"]},
                    {"title": "Per-q_rem breakdown", "columns": 1, "widgets": ["qrem-table"]}
                ]
            }
        ]
    });
    attach_session(&mut def, &eff_title, "sat-lns", "F2 SAT-LNS");
    def
}

/// Build a shared canonical Visualis v1 definition for general `recta` subcommands
/// (`cob-exact` Z, `transpose`, `compact`, `verify`, `bench`).
pub fn subcommand_definition(
    experiment_id: &str,
    title: &str,
    subcommand: &str,
    primary_label: &str,
    secondary_label: &str,
    source: &str,
) -> Value {
    let num = |id: &str, label: &str, unit: &str, nullable: bool, precision: u64| {
        json!({"id": id, "type": "number", "label": label, "unit": unit, "nullable": nullable, "precision": precision})
    };
    let int_dim = |id: &str, label: &str, min: u64| {
        json!({"id": id, "type": "integer", "domain": "discrete", "min": min, "quantization": 1, "label": label})
    };
    let eff_title = resolve_title(title);
    let mut def = json!({
        "protocol_version": 1,
        "experiment_id": experiment_id,
        "version": 1,
        "title": eff_title,
        "description": format!("recta {subcommand} execution on {source}."),
        "datasets": [
            {
                "id": "task-progress-v1",
                "mode": "append",
                "dimensions": [
                    {"id": "time", "type": "time", "domain": "temporal"},
                    num("elapsed_s", "Elapsed", "s", false, 3),
                    int_dim("step_idx", "Step", 0),
                    int_dim("steps_total", "Steps total", 0),
                    int_dim("primary_metric", primary_label, 0),
                    int_dim("secondary_metric", secondary_label, 0),
                    {"id": "phase", "type": "string", "domain": "categorical", "label": "Phase"}
                ]
            },
            {
                "id": "task-kpis-v1",
                "mode": "snapshot",
                "dimensions": [
                    {"id": "subcommand", "type": "string", "label": "Subcommand"},
                    {"id": "phase", "type": "string", "label": "Phase"},
                    {"id": "primary_label", "type": "string", "label": "Primary metric"},
                    int_dim("primary_metric", primary_label, 0),
                    {"id": "secondary_label", "type": "string", "label": "Secondary metric"},
                    int_dim("secondary_metric", secondary_label, 0),
                    num("elapsed_s", "Elapsed", "s", false, 3),
                    {"id": "verified", "type": "boolean", "label": "Verified"},
                    {"id": "a2_run_id", "type": "string", "label": "A2 run"}
                ]
            },
            {
                "id": "task-metrics-v1",
                "mode": "snapshot",
                "dimensions": [
                    {"id": "metric", "type": "string", "domain": "categorical", "label": "Metric"},
                    int_dim("value", "Value", 0)
                ]
            }
        ],
        "widgets": [
            {"id": "kpi-primary", "title": primary_label, "kind": "kpi", "datasets": ["task-kpis-v1"], "field": "primary_metric", "reduce": "last"},
            {"id": "kpi-secondary", "title": secondary_label, "kind": "kpi", "datasets": ["task-kpis-v1"], "field": "secondary_metric", "reduce": "last"},
            {"id": "kpi-summary", "title": "Summary", "kind": "table", "datasets": ["task-kpis-v1"]},
            {
                "id": "task-progress",
                "title": "Progress",
                "kind": "chart",
                "datasets": ["task-progress-v1"],
                "option": {
                    "xAxis": {"type": "value", "name": "Elapsed (s)"},
                    "yAxis": [
                        {"type": "value", "scale": true, "minInterval": 1, "name": primary_label, "position": "left"},
                        {"type": "value", "scale": true, "minInterval": 1, "name": secondary_label, "position": "right"}
                    ],
                    "series": [
                        {"name": primary_label, "type": "line", "showSymbol": true, "datasetIndex": 0, "yAxisIndex": 0, "encode": {"x": "elapsed_s", "y": "primary_metric", "tooltip": ["phase", "step_idx", "steps_total"]}},
                        {"name": secondary_label, "type": "line", "showSymbol": true, "datasetIndex": 0, "yAxisIndex": 1, "encode": {"x": "elapsed_s", "y": "secondary_metric"}}
                    ]
                }
            },
            {
                "id": "task-metrics",
                "title": "Metric breakdown",
                "kind": "chart",
                "datasets": ["task-metrics-v1"],
                "option": {
                    "xAxis": {"type": "category", "name": "Metric"},
                    "yAxis": {"type": "value", "min": 0, "minInterval": 1, "name": "Value"},
                    "series": [
                        {"name": "Value", "type": "bar", "datasetIndex": 0, "encode": {"x": "metric", "y": "value"}}
                    ]
                }
            }
        ],
        "layout": [
            {
                "title": eff_title,
                "panels": [
                    {"title": "Key metrics", "columns": 2, "widgets": ["kpi-primary", "kpi-secondary"]},
                    {"title": "Summary", "columns": 1, "widgets": ["kpi-summary"]},
                    {"title": "Details", "columns": 2, "widgets": ["task-progress", "task-metrics"]}
                ]
            }
        ]
    });
    attach_session(&mut def, &eff_title, subcommand, subcommand);
    def
}

/// Build a canonical Visualis v1 definition for `recta flip-hunt`.
pub fn flip_hunt_definition(
    experiment_id: &str,
    title: &str,
    source: &str,
) -> Value {
    let num = |id: &str, label: &str, unit: &str, nullable: bool, precision: u64| {
        json!({"id": id, "type": "number", "label": label, "unit": unit, "nullable": nullable, "precision": precision})
    };
    let int_dim = |id: &str, label: &str, min: u64| {
        json!({"id": id, "type": "integer", "domain": "discrete", "min": min, "quantization": 1, "label": label})
    };
    let eff_title = resolve_title(title);
    let mut def = json!({
        "protocol_version": 1,
        "experiment_id": experiment_id,
        "version": 1,
        "title": eff_title,
        "description": format!("recta F2 4x4x4 flip-graph explorer on {source}. Every retained scheme verified 4096/4096 Brent F2."),
        "datasets": [
            {
                "id": "fliphunt-progress-v1",
                "mode": "append",
                "dimensions": [
                    {"id": "time", "type": "time", "domain": "temporal"},
                    num("elapsed_s", "Elapsed", "s", false, 2),
                    int_dim("flips", "Flips", 0),
                    num("flips_per_s", "Flips/s", "flips/s", true, 0),
                    int_dim("plus_moves", "Plus moves", 0),
                    int_dim("best_rank", "Best rank", 0),
                    int_dim("r47_hits", "r47 hits", 0),
                    int_dim("unique_r47", "Unique r47", 0),
                    int_dim("best_est_core", "Best est CORE", 0)
                ]
            },
            {
                "id": "fliphunt-kpis-v1",
                "mode": "snapshot",
                "dimensions": [
                    int_dim("flips", "Flips", 0),
                    num("flips_per_s", "Flips/s", "flips/s", true, 0),
                    int_dim("plus_moves", "Plus moves", 0),
                    int_dim("best_rank", "Best rank", 0),
                    int_dim("r47_hits", "r47 hits", 0),
                    int_dim("unique_r47", "Unique r47", 0),
                    int_dim("best_est_core", "Best est CORE", 0),
                    int_dim("best_uniq", "Min unique rows", 0),
                    {"id": "a2_run_id", "type": "string", "label": "A2 run"}
                ]
            },
            {
                "id": "fliphunt-top-v1",
                "mode": "snapshot",
                "dimensions": [
                    {"id": "cand", "type": "string", "domain": "categorical", "label": "Candidate"},
                    int_dim("rank", "Rank", 0),
                    int_dim("est_core", "Est CORE", 0),
                    {"id": "bp_split", "type": "string", "label": "BP split"},
                    {"id": "uniq_counts", "type": "string", "label": "Unique rows"},
                    int_dim("uniq_sum", "Unique sum", 0),
                    int_dim("nnz", "NNZ", 0)
                ]
            }
        ],
        "widgets": [
            {"id": "kpi-flips", "title": "Flips", "kind": "kpi", "datasets": ["fliphunt-kpis-v1"], "field": "flips", "reduce": "last"},
            {"id": "kpi-rate", "title": "Flips/s", "kind": "kpi", "datasets": ["fliphunt-kpis-v1"], "field": "flips_per_s", "reduce": "last"},
            {"id": "kpi-plus", "title": "Plus moves", "kind": "kpi", "datasets": ["fliphunt-kpis-v1"], "field": "plus_moves", "reduce": "last"},
            {"id": "kpi-rank", "title": "Best rank", "kind": "kpi", "datasets": ["fliphunt-kpis-v1"], "field": "best_rank", "reduce": "min"},
            {"id": "kpi-hits", "title": "r47 hits", "kind": "kpi", "datasets": ["fliphunt-kpis-v1"], "field": "r47_hits", "reduce": "last"},
            {"id": "kpi-uniq", "title": "Unique r47", "kind": "kpi", "datasets": ["fliphunt-kpis-v1"], "field": "unique_r47", "reduce": "last"},
            {"id": "kpi-core", "title": "Best est CORE", "kind": "kpi", "datasets": ["fliphunt-kpis-v1"], "field": "best_est_core", "reduce": "min"},
            {
                "id": "rate-progress",
                "title": "Flip throughput and plus moves",
                "kind": "chart",
                "datasets": ["fliphunt-progress-v1"],
                "option": {
                    "xAxis": {"type": "value", "name": "Elapsed (s)"},
                    "yAxis": [
                        {"type": "value", "min": 0, "name": "flips/s", "position": "left"},
                        {"type": "value", "min": 0, "minInterval": 1, "name": "Plus moves", "position": "right"}
                    ],
                    "series": [
                        {"name": "Flips/s", "type": "line", "showSymbol": false, "datasetIndex": 0, "yAxisIndex": 0, "encode": {"x": "elapsed_s", "y": "flips_per_s", "tooltip": ["flips", "best_rank"]}},
                        {"name": "Plus moves", "type": "line", "showSymbol": false, "datasetIndex": 0, "yAxisIndex": 1, "encode": {"x": "elapsed_s", "y": "plus_moves"}}
                    ]
                }
            },
            {
                "id": "core-uniq-progress",
                "title": "Best est CORE and unique r47 discoveries",
                "kind": "chart",
                "datasets": ["fliphunt-progress-v1"],
                "option": {
                    "xAxis": {"type": "value", "name": "Elapsed (s)"},
                    "yAxis": [
                        {"type": "value", "scale": true, "minInterval": 1, "name": "Est CORE", "position": "left"},
                        {"type": "value", "min": 0, "minInterval": 1, "name": "Unique r47", "position": "right"}
                    ],
                    "series": [
                        {"name": "Best est CORE", "type": "line", "step": "end", "showSymbol": true, "datasetIndex": 0, "yAxisIndex": 0, "encode": {"x": "elapsed_s", "y": "best_est_core", "tooltip": ["r47_hits", "best_rank"]}},
                        {"name": "Unique r47", "type": "line", "step": "end", "showSymbol": true, "datasetIndex": 0, "yAxisIndex": 1, "encode": {"x": "elapsed_s", "y": "unique_r47"}}
                    ]
                }
            },
            {"id": "top-table", "title": "Top discovered schemes", "kind": "table", "datasets": ["fliphunt-top-v1"]}
        ],
        "layout": [
            {
                "title": eff_title,
                "panels": [
                    {"title": "Throughput & rank", "columns": 4, "widgets": ["kpi-flips", "kpi-rate", "kpi-plus", "kpi-rank"]},
                    {"title": "Discoveries", "columns": 3, "widgets": ["kpi-hits", "kpi-uniq", "kpi-core"]},
                    {"title": "Progress", "columns": 2, "widgets": ["rate-progress", "core-uniq-progress"]},
                    {"title": "Top schemes", "columns": 1, "widgets": ["top-table"]}
                ]
            }
        ]
    });
    attach_session(&mut def, &eff_title, "flip-hunt", "F2 Flip Hunt");
    def
}

/// Build a canonical Visualis v1 definition for `recta rank-lns`.
pub fn rank_lns_definition(
    experiment_id: &str,
    title: &str,
    source: &str,
) -> Value {
    let num = |id: &str, label: &str, unit: &str, nullable: bool, precision: u64| {
        json!({"id": id, "type": "number", "label": label, "unit": unit, "nullable": nullable, "precision": precision})
    };
    let int_dim = |id: &str, label: &str, min: u64| {
        json!({"id": id, "type": "integer", "domain": "discrete", "min": min, "quantization": 1, "label": label})
    };
    let eff_title = resolve_title(title);
    let mut def = json!({
        "protocol_version": 1,
        "experiment_id": experiment_id,
        "version": 1,
        "title": eff_title,
        "description": format!("recta subspace-compressed F2 Subset-SAT (Rank-LNS) on {source}. Every retained replacement verified 4096/4096 Brent F2."),
        "datasets": [
            {
                "id": "ranklns-progress-v1",
                "mode": "append",
                "dimensions": [
                    {"id": "time", "type": "time", "domain": "temporal"},
                    num("elapsed_s", "Elapsed", "s", false, 2),
                    int_dim("subsets_tried", "Subsets tried", 0),
                    int_dim("subsets_total", "Subsets total", 0),
                    num("subsets_per_s", "Subsets/s", "sub/s", true, 2),
                    int_dim("sat_hits", "SAT hits", 0),
                    int_dim("unsat", "UNSAT", 0),
                    int_dim("timeouts", "Timeouts", 0),
                    int_dim("unique_r47", "Unique r47", 0),
                    int_dim("pairs_unlocked", "Pairs unlocked", 0),
                    int_dim("best_est_core", "Best est CORE", 0)
                ]
            },
            {
                "id": "ranklns-kpis-v1",
                "mode": "snapshot",
                "dimensions": [
                    int_dim("subsets_tried", "Subsets tried", 0),
                    int_dim("subsets_total", "Subsets total", 0),
                    int_dim("sat_hits", "SAT hits", 0),
                    int_dim("unsat", "UNSAT", 0),
                    int_dim("timeouts", "Timeouts", 0),
                    int_dim("unique_r47", "Unique r47", 0),
                    int_dim("pairs_unlocked", "Pairs unlocked", 0),
                    int_dim("best_est_core", "Best est CORE", 0),
                    {"id": "a2_run_id", "type": "string", "label": "A2 run"}
                ]
            },
            {
                "id": "ranklns-top-v1",
                "mode": "snapshot",
                "dimensions": [
                    {"id": "cand", "type": "string", "domain": "categorical", "label": "Candidate"},
                    int_dim("rank", "Rank", 0),
                    int_dim("est_core", "Est CORE", 0),
                    {"id": "bp_split", "type": "string", "label": "BP split"},
                    {"id": "uniq_counts", "type": "string", "label": "Unique rows"},
                    int_dim("uniq_sum", "Unique sum", 0),
                    int_dim("nnz", "NNZ", 0),
                    int_dim("pairs", "Flip pairs", 0),
                    int_dim("from_m", "Subset m", 0)
                ]
            }
        ],
        "widgets": [
            {"id": "kpi-tried", "title": "Subsets tried", "kind": "kpi", "datasets": ["ranklns-kpis-v1"], "field": "subsets_tried", "reduce": "last"},
            {"id": "kpi-sat", "title": "SAT hits", "kind": "kpi", "datasets": ["ranklns-kpis-v1"], "field": "sat_hits", "reduce": "last"},
            {"id": "kpi-unsat", "title": "UNSAT", "kind": "kpi", "datasets": ["ranklns-kpis-v1"], "field": "unsat", "reduce": "last"},
            {"id": "kpi-to", "title": "Timeouts", "kind": "kpi", "datasets": ["ranklns-kpis-v1"], "field": "timeouts", "reduce": "last"},
            {"id": "kpi-uniq", "title": "Unique r47", "kind": "kpi", "datasets": ["ranklns-kpis-v1"], "field": "unique_r47", "reduce": "last"},
            {"id": "kpi-pairs", "title": "Pairs unlocked", "kind": "kpi", "datasets": ["ranklns-kpis-v1"], "field": "pairs_unlocked", "reduce": "last"},
            {"id": "kpi-core", "title": "Best est CORE", "kind": "kpi", "datasets": ["ranklns-kpis-v1"], "field": "best_est_core", "reduce": "min"},
            {
                "id": "throughput-progress",
                "title": "Subsets solved and throughput",
                "kind": "chart",
                "datasets": ["ranklns-progress-v1"],
                "option": {
                    "xAxis": {"type": "value", "name": "Elapsed (s)"},
                    "yAxis": [
                        {"type": "value", "min": 0, "minInterval": 1, "name": "Subsets", "position": "left"},
                        {"type": "value", "min": 0, "name": "sub/s", "position": "right"}
                    ],
                    "series": [
                        {"name": "SAT hits", "type": "line", "step": "end", "showSymbol": false, "datasetIndex": 0, "yAxisIndex": 0, "encode": {"x": "elapsed_s", "y": "sat_hits"}},
                        {"name": "UNSAT", "type": "line", "step": "end", "showSymbol": false, "datasetIndex": 0, "yAxisIndex": 0, "encode": {"x": "elapsed_s", "y": "unsat"}},
                        {"name": "Subsets/s", "type": "line", "showSymbol": false, "datasetIndex": 0, "yAxisIndex": 1, "encode": {"x": "elapsed_s", "y": "subsets_per_s"}}
                    ]
                }
            },
            {
                "id": "discovery-progress",
                "title": "Unique r47 orbits and flip-pairs unlocked",
                "kind": "chart",
                "datasets": ["ranklns-progress-v1"],
                "option": {
                    "xAxis": {"type": "value", "name": "Elapsed (s)"},
                    "yAxis": [
                        {"type": "value", "min": 0, "minInterval": 1, "name": "Count", "position": "left"},
                        {"type": "value", "scale": true, "minInterval": 1, "name": "Est CORE", "position": "right"}
                    ],
                    "series": [
                        {"name": "Unique r47", "type": "line", "step": "end", "showSymbol": true, "datasetIndex": 0, "yAxisIndex": 0, "encode": {"x": "elapsed_s", "y": "unique_r47"}},
                        {"name": "Pairs unlocked", "type": "line", "step": "end", "showSymbol": true, "datasetIndex": 0, "yAxisIndex": 0, "encode": {"x": "elapsed_s", "y": "pairs_unlocked"}},
                        {"name": "Best est CORE", "type": "line", "step": "end", "showSymbol": true, "datasetIndex": 0, "yAxisIndex": 1, "encode": {"x": "elapsed_s", "y": "best_est_core"}}
                    ]
                }
            },
            {"id": "top-table", "title": "Top discovered schemes", "kind": "table", "datasets": ["ranklns-top-v1"]}
        ],
        "layout": [
            {
                "title": eff_title,
                "panels": [
                    {"title": "Solver outcomes", "columns": 4, "widgets": ["kpi-tried", "kpi-sat", "kpi-unsat", "kpi-to"]},
                    {"title": "Discoveries", "columns": 3, "widgets": ["kpi-uniq", "kpi-pairs", "kpi-core"]},
                    {"title": "Progress", "columns": 2, "widgets": ["throughput-progress", "discovery-progress"]},
                    {"title": "Top discovered schemes", "columns": 1, "widgets": ["top-table"]}
                ]
            }
        ]
    });
    attach_session(&mut def, &eff_title, "rank-lns", "F2 Rank-LNS");
    def
}

/// Asynchronous bounded Visualis v1 publisher (never blocks the solver hot path).
pub struct VisualisSink {
    experiment_id: String,
    tx: Option<SyncSender<Value>>,
    worker: Option<thread::JoinHandle<()>>,
    finished: bool,
    tensor: Option<String>,
    target_metric: Option<usize>,
    start_metric: Option<usize>,
    policy: String,
}

impl VisualisSink {
    pub fn open(spool_root: &Path, definition: Value) -> Result<Self> {
        if !spool_root.is_absolute() || !spool_root.is_dir() {
            bail!(
                "VISUALIS_SPOOL must be an existing absolute directory, got {}",
                spool_root.display()
            );
        }
        let experiment_id = definition["experiment_id"]
            .as_str()
            .context("definition missing experiment_id")?
            .to_owned();
        if !valid_id(&experiment_id) {
            bail!("invalid Visualis experiment_id {experiment_id:?}");
        }
        let dir = spool_root.join(&experiment_id);
        let def_dir = dir.join("definitions");
        let pending_dir = dir.join("pending");
        fs::create_dir_all(&def_dir)?;
        fs::create_dir_all(&pending_dir)?;
        let def_path = def_dir.join("00000001.json");
        if def_path.exists() {
            let existing: Value = serde_json::from_slice(&fs::read(&def_path)?)?;
            if existing != definition {
                bail!("immutable definition 00000001.json differs on resume for {experiment_id}");
            }
        } else {
            publish_immutable_json(&def_path, &definition)?;
            let mid = fresh_uuid_hex();
            let initial = json!({
                "protocol_version": 1,
                "experiment_id": experiment_id,
                "measurement_id": mid,
                "definition_version": 1,
                "observed_at": now_utc_rfc3339(),
                "status": "running",
                "datasets": {}
            });
            publish_immutable_json(&pending_dir.join(format!("{mid}.json")), &initial)?;
        }
        let (tx, rx) = mpsc::sync_channel::<Value>(8);
        let eid = experiment_id.clone();
        let worker = thread::Builder::new()
            .name("recta-visualis".into())
            .spawn(move || {
                for m in rx {
                    let mid = m["measurement_id"].as_str().unwrap_or("unknown");
                    if let Err(e) = publish_immutable_json(&pending_dir.join(format!("{mid}.json")), &m) {
                        eprintln!("[VISUALIS] publication failed ({eid}): {e:#}");
                    }
                }
            })?;
        let tensor = env_nonempty("VISUALIS_TENSOR");
        let target_metric = env_nonempty("VISUALIS_TARGET").and_then(|v| v.parse::<usize>().ok());
        let start_metric = env_nonempty("VISUALIS_START_Q").and_then(|v| v.parse::<usize>().ok());
        let policy = env_nonempty("VISUALIS_POLICY").unwrap_or_else(|| "recta".to_owned());
        Ok(Self {
            experiment_id,
            tx: Some(tx),
            worker: Some(worker),
            finished: false,
            tensor,
            target_metric,
            start_metric,
            policy,
        })
    }

    fn append_summary_datasets(
        &mut self,
        ds: &mut Map<String, Value>,
        ring: &str,
        best: usize,
        default_target: usize,
        elapsed_s: f64,
    ) {
        if self.tensor.is_none() && self.target_metric.is_none() {
            return;
        }
        let start = *self.start_metric.get_or_insert(best);
        let target = self.target_metric.unwrap_or(default_target);
        let tensor = self.tensor.as_deref().unwrap_or("");
        let a2_run_id = std::env::var("A2_RUN_ID").unwrap_or_default();
        ds.insert(
            "trial-identity".into(),
            json!([{
                "ring": ring,
                "tensor": tensor,
                "start_rank": start,
                "target_rank": target,
                "policies": self.policy,
                "a2_run_id": a2_run_id
            }]),
        );
        ds.insert(
            "summary".into(),
            json!([{
                "policy": self.policy,
                "start_rank": start,
                "best_rank": best,
                "target": target,
                "wall_s": elapsed_s
            }]),
        );
    }

    /// Publish rows for a caller-supplied Visualis definition.
    pub fn send_datasets(&mut self, datasets: Map<String, Value>, status: &str) {
        let norm_status = normalize_status(status);
        let m = json!({
            "protocol_version": 1,
            "experiment_id": self.experiment_id,
            "measurement_id": fresh_uuid_hex(),
            "definition_version": 1,
            "observed_at": now_utc_rfc3339(),
            "status": norm_status,
            "datasets": datasets
        });
        if let Some(tx) = self.tx.as_ref() {
            if norm_status == "running" {
                if let Err(e) = tx.try_send(m) {
                    eprintln!("[VISUALIS] checkpoint dropped due to backpressure: {e}");
                }
            } else {
                let _ = tx.send(m);
                self.finished = true;
            }
        }
    }
}

impl TelemetrySink for VisualisSink {
    fn experiment_id(&self) -> Option<&str> {
        Some(&self.experiment_id)
    }

    fn emit_cob_f2(&mut self, s: &CobF2Sample) {
        let core_tot = s.core_l + s.core_r + s.core_p;
        let cob_tot = s.cob_l + s.cob_r + s.cob_p;
        let one_shot = core_tot + cob_tot;
        let floor_leg = s.rank.saturating_sub(s.d);
        let floor_p = 2 * floor_leg;
        let floor_core = 4 * floor_leg;
        let bps = if s.elapsed_s > 0.0 {
            Some(s.bases_evaluated as f64 / s.elapsed_s)
        } else {
            None
        };
        let a2_run_id = std::env::var("A2_RUN_ID").unwrap_or_default();
        let mut ds = Map::new();
        ds.insert(
            "cob-progress-v1".into(),
            json!([{
                "time": now_utc_rfc3339(),
                "elapsed_s": s.elapsed_s,
                "best_core": core_tot,
                "best_c": s.c_val,
                "best_l": s.core_l,
                "best_r": s.core_r,
                "best_p": s.core_p,
                "best_cob": cob_tot,
                "best_one_shot": one_shot,
                "bases_evaluated": s.bases_evaluated,
                "bases_per_s": bps
            }]),
        );
        ds.insert(
            "cob-kpis-v1".into(),
            json!([{
                "best_core": core_tot,
                "floor_core": floor_core,
                "gap_to_floor": core_tot.saturating_sub(floor_core),
                "best_c": s.c_val,
                "best_c_exact": format!("{}/{}", s.c_num, s.c_den),
                "best_l": s.core_l,
                "best_r": s.core_r,
                "best_p": s.core_p,
                "best_cob": cob_tot,
                "best_one_shot": one_shot,
                "bases_evaluated": s.bases_evaluated,
                "bases_per_s": bps,
                "a2_run_id": a2_run_id
            }]),
        );
        ds.insert(
            "cob-legs-v1".into(),
            json!([
                {"leg": "L", "core_ops": s.core_l, "floor_ops": floor_leg, "gap_ops": s.core_l.saturating_sub(floor_leg), "cob_ops": s.cob_l},
                {"leg": "R", "core_ops": s.core_r, "floor_ops": floor_leg, "gap_ops": s.core_r.saturating_sub(floor_leg), "cob_ops": s.cob_r},
                {"leg": "P", "core_ops": s.core_p, "floor_ops": floor_p, "gap_ops": s.core_p.saturating_sub(floor_p), "cob_ops": s.cob_p}
            ]),
        );
        self.send_datasets(ds, s.status);
    }

    fn emit_cob_q(&mut self, s: &CobQSample) {
        if s.best_q == usize::MAX {
            return;
        }
        let eps = if s.elapsed_s > 0.0 {
            Some(s.evals as f64 / s.elapsed_s)
        } else {
            None
        };
        let c_val = s.best_q as f64 / s.rem_dim.max(1) as f64;
        let a2_run_id = std::env::var("A2_RUN_ID").unwrap_or_default();
        let mut ds = Map::new();
        ds.insert(
            "cobq-progress-v1".into(),
            json!([{
                "time": now_utc_rfc3339(),
                "elapsed_s": s.elapsed_s,
                "best_q": s.best_q,
                "best_c_leg": c_val,
                "best_canon": s.best_canon,
                "evals": s.evals,
                "evals_per_s": eps
            }]),
        );
        ds.insert(
            "cobq-kpis-v1".into(),
            json!([{
                "best_q": s.best_q,
                "floor_q": s.rem_dim,
                "gap_to_floor": s.best_q.saturating_sub(s.rem_dim),
                "best_c_leg": c_val,
                "best_c_exact": format!("{}/{}", s.best_q, s.rem_dim),
                "best_canon": s.best_canon,
                "evals": s.evals,
                "evals_per_s": eps,
                "ring": s.ring_label,
                "a2_run_id": a2_run_id
            }]),
        );
        if s.best_q > 0 {
            self.append_summary_datasets(&mut ds, &s.ring_label, s.best_q, s.rem_dim, s.elapsed_s);
        }
        self.send_datasets(ds, s.status);
    }

    fn emit_opt(&mut self, s: &OptSample) {
        let tps = if s.elapsed_s > 0.0 {
            Some(s.trials_done as f64 / s.elapsed_s)
        } else {
            None
        };
        let a2_run_id = std::env::var("A2_RUN_ID").unwrap_or_default();
        let mut ds = Map::new();
        ds.insert(
            "opt-progress-v1".into(),
            json!([{
                "time": now_utc_rfc3339(),
                "elapsed_s": s.elapsed_s,
                "phase": s.phase,
                "trials_done": s.trials_done,
                "best_total": s.best_total,
                "best_adds": s.best_adds,
                "best_shifts": s.best_shifts,
                "best_scalings": s.best_scalings,
                "best_unary_neg": s.best_unary_neg,
                "trials_per_s": tps
            }]),
        );
        ds.insert(
            "opt-kpis-v1".into(),
            json!([{
                "best_total": s.best_total,
                "best_adds": s.best_adds,
                "best_shifts": s.best_shifts,
                "best_scalings": s.best_scalings,
                "best_unary_neg": s.best_unary_neg,
                "trials_done": s.trials_done,
                "trials_per_phase": s.trials_per_phase,
                "trials_per_s": tps,
                "phase": s.phase,
                "ring": s.ring_label,
                "shape": s.shape_label,
                "verified": s.verified,
                "a2_run_id": a2_run_id
            }]),
        );
        ds.insert(
            "opt-breakdown-v1".into(),
            json!([
                {"op_kind": "Add/Sub", "count": s.best_adds},
                {"op_kind": "Shifts", "count": s.best_shifts},
                {"op_kind": "Scalings", "count": s.best_scalings},
                {"op_kind": "Unary neg", "count": s.best_unary_neg}
            ]),
        );
        if s.best_total > 0 {
            self.append_summary_datasets(&mut ds, &s.ring_label, s.best_total, s.best_total, s.elapsed_s);
        }
        self.send_datasets(ds, s.status);
    }

    fn emit_sat_lns(&mut self, s: &SatLnsSample) {
        let wps = if s.elapsed_s > 0.0 {
            Some(s.windows_done as f64 / s.elapsed_s)
        } else {
            None
        };
        let a2_run_id = std::env::var("A2_RUN_ID").unwrap_or_default();
        let mut ds = Map::new();
        ds.insert(
            "satlns-progress-v1".into(),
            json!([{
                "time": now_utc_rfc3339(),
                "elapsed_s": s.elapsed_s,
                "pass_idx": s.pass_idx,
                "best_q": s.best_q,
                "target_q": s.target_q,
                "windows_done": s.windows_done,
                "windows_total": s.windows_total,
                "unsat": s.unsat,
                "timeout": s.timeout,
                "windows_per_s": wps
            }]),
        );
        ds.insert(
            "satlns-kpis-v1".into(),
            json!([{
                "best_q": s.best_q,
                "initial_q": s.initial_q,
                "target_q": s.target_q,
                "windows_done": s.windows_done,
                "windows_total": s.windows_total,
                "unsat": s.unsat,
                "timeout": s.timeout,
                "windows_per_s": wps,
                "pass_idx": s.pass_idx,
                "factor": s.factor,
                "transposed": s.transposed,
                "verified": s.verified,
                "a2_run_id": a2_run_id
            }]),
        );
        let rows: Vec<Value> = s
            .per_q_rem
            .iter()
            .map(|b| {
                json!({
                    "q_rem": format!("q{}", b.q_rem),
                    "unsat": b.unsat,
                    "timeout": b.timeout,
                    "sat": b.sat,
                    "total": b.unsat + b.timeout + b.sat
                })
            })
            .collect();
        ds.insert("satlns-qrem-v1".into(), Value::Array(rows));
        self.send_datasets(ds, s.status);
    }

    fn emit_subcommand(&mut self, s: &SubcommandSample) {
        let a2_run_id = std::env::var("A2_RUN_ID").unwrap_or_default();
        let mut ds = Map::new();
        ds.insert(
            "task-progress-v1".into(),
            json!([{
                "time": now_utc_rfc3339(),
                "elapsed_s": s.elapsed_s,
                "step_idx": s.step_idx,
                "steps_total": s.steps_total,
                "primary_metric": s.primary_metric,
                "secondary_metric": s.secondary_metric,
                "phase": s.phase
            }]),
        );
        ds.insert(
            "task-kpis-v1".into(),
            json!([{
                "subcommand": s.subcommand,
                "phase": s.phase,
                "primary_label": s.primary_label,
                "primary_metric": s.primary_metric,
                "secondary_label": s.secondary_label,
                "secondary_metric": s.secondary_metric,
                "elapsed_s": s.elapsed_s,
                "verified": s.verified,
                "a2_run_id": a2_run_id
            }]),
        );
        let metric_rows: Vec<Value> = s
            .metrics
            .iter()
            .map(|(k, v)| json!({"metric": k, "value": v}))
            .collect();
        ds.insert("task-metrics-v1".into(), Value::Array(metric_rows));
        self.send_datasets(ds, s.status);
    }

    fn emit_flip_hunt(&mut self, s: &FlipHuntSample) {
        let a2_run_id = std::env::var("A2_RUN_ID").unwrap_or_default();
        let fps = if s.elapsed_s > 0.0 {
            Some(s.flips_per_s)
        } else {
            None
        };
        let mut ds = Map::new();
        ds.insert(
            "fliphunt-progress-v1".into(),
            json!([{
                "time": now_utc_rfc3339(),
                "elapsed_s": s.elapsed_s,
                "flips": s.flips,
                "flips_per_s": fps,
                "plus_moves": s.plus_moves,
                "best_rank": s.best_rank,
                "r47_hits": s.r47_hits,
                "unique_r47": s.unique_r47,
                "best_est_core": s.best_est_core
            }]),
        );
        ds.insert(
            "fliphunt-kpis-v1".into(),
            json!([{
                "flips": s.flips,
                "flips_per_s": fps,
                "plus_moves": s.plus_moves,
                "best_rank": s.best_rank,
                "r47_hits": s.r47_hits,
                "unique_r47": s.unique_r47,
                "best_est_core": s.best_est_core,
                "best_uniq": s.best_uniq,
                "a2_run_id": a2_run_id
            }]),
        );
        let rows: Vec<Value> = s
            .top_rows
            .iter()
            .map(|r| {
                json!({
                    "cand": r.cand,
                    "rank": r.rank,
                    "est_core": r.est_core,
                    "bp_split": r.bp_split,
                    "uniq_counts": r.uniq_counts,
                    "uniq_sum": r.uniq_sum,
                    "nnz": r.nnz
                })
            })
            .collect();
        ds.insert("fliphunt-top-v1".into(), Value::Array(rows));
        self.send_datasets(ds, s.status);
    }

    fn emit_rank_lns(&mut self, s: &RankLnsSample) {
        let a2_run_id = std::env::var("A2_RUN_ID").unwrap_or_default();
        let sps = if s.elapsed_s > 0.0 {
            Some(s.subsets_tried as f64 / s.elapsed_s)
        } else {
            None
        };
        let mut ds = Map::new();
        ds.insert(
            "ranklns-progress-v1".into(),
            json!([{
                "time": now_utc_rfc3339(),
                "elapsed_s": s.elapsed_s,
                "subsets_tried": s.subsets_tried,
                "subsets_total": s.subsets_total,
                "subsets_per_s": sps,
                "sat_hits": s.sat_hits,
                "unsat": s.unsat,
                "timeouts": s.timeouts,
                "unique_r47": s.unique_r47,
                "pairs_unlocked": s.pairs_unlocked,
                "best_est_core": s.best_est_core
            }]),
        );
        ds.insert(
            "ranklns-kpis-v1".into(),
            json!([{
                "subsets_tried": s.subsets_tried,
                "subsets_total": s.subsets_total,
                "sat_hits": s.sat_hits,
                "unsat": s.unsat,
                "timeouts": s.timeouts,
                "unique_r47": s.unique_r47,
                "pairs_unlocked": s.pairs_unlocked,
                "best_est_core": s.best_est_core,
                "a2_run_id": a2_run_id
            }]),
        );
        let rows: Vec<Value> = s
            .top_rows
            .iter()
            .map(|r| {
                json!({
                    "cand": r.cand,
                    "rank": r.rank,
                    "est_core": r.est_core,
                    "bp_split": r.bp_split,
                    "uniq_counts": r.uniq_counts,
                    "uniq_sum": r.uniq_sum,
                    "nnz": r.nnz,
                    "pairs": r.pairs,
                    "from_m": r.from_m
                })
            })
            .collect();
        ds.insert("ranklns-top-v1".into(), Value::Array(rows));
        self.send_datasets(ds, s.status);
    }

    fn finish(&mut self, status: &str) {
        if !self.finished {
            self.send_datasets(Map::new(), status);
        }
    }
}

impl Drop for VisualisSink {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_and_timestamps_valid() {
        let id = fresh_uuid_hex();
        assert_eq!(id.len(), 32);
        assert!(valid_id(&id));
        assert!(!valid_id("__proto__"));
        assert!(!valid_id(""));
        assert!(!valid_id("bad space"));
        let ts = now_utc_rfc3339();
        assert!(ts.ends_with('Z'));
        assert_eq!(ts.len(), 24);
    }

    #[test]
    fn spool_atomic_roundtrip() {
        let root = std::env::temp_dir().join(format!("recta-vis-test-{}", fresh_uuid_hex()));
        fs::create_dir_all(&root).unwrap();
        let def = cob_f2_definition("recta-test-1", "Test F2 CoB", 16, 47, 124, "test");
        {
            let mut sink = VisualisSink::open(&root, def).unwrap();
            sink.emit_cob_f2(&CobF2Sample {
                status: "completed",
                elapsed_s: 1.5,
                d: 16,
                rank: 47,
                core_l: 38,
                core_r: 38,
                core_p: 78,
                cob_l: 13,
                cob_r: 14,
                cob_p: 22,
                c_num: 185,
                c_den: 31,
                c_val: 185.0 / 31.0,
                bases_evaluated: 1000,
            });
        }
        let exp_dir = root.join("recta-test-1");
        assert!(exp_dir.join("definitions/00000001.json").exists());
        let pending_count = fs::read_dir(exp_dir.join("pending")).unwrap().count();
        assert_eq!(pending_count, 2); // initial running + completed
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn opt_spool_atomic_roundtrip() {
        let root = std::env::temp_dir().join(format!("recta-vis-opt-test-{}", fresh_uuid_hex()));
        fs::create_dir_all(&root).unwrap();
        let def = opt_definition("recta-opt-test-1", "Test OPT", "Q", "48x16", 1000, "test.sms");
        {
            let mut sink = VisualisSink::open(&root, def).unwrap();
            sink.emit_opt(&OptSample {
                status: "running",
                phase: "direct",
                elapsed_s: 0.25,
                trials_done: 500,
                trials_per_phase: 1000,
                best_total: 105,
                best_adds: 90,
                best_shifts: 12,
                best_scalings: 0,
                best_unary_neg: 3,
                ring_label: "Q".into(),
                shape_label: "48x16".into(),
                verified: false,
            });
            sink.emit_opt(&OptSample {
                status: "completed",
                phase: "verified",
                elapsed_s: 0.80,
                trials_done: 1000,
                trials_per_phase: 1000,
                best_total: 98,
                best_adds: 88,
                best_shifts: 10,
                best_scalings: 0,
                best_unary_neg: 0,
                ring_label: "Q".into(),
                shape_label: "48x16".into(),
                verified: true,
            });
        }
        let exp_dir = root.join("recta-opt-test-1");
        assert!(exp_dir.join("definitions/00000001.json").exists());
        let pending_count = fs::read_dir(exp_dir.join("pending")).unwrap().count();
        assert_eq!(pending_count, 3); // initial running + progress + completed
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn sat_lns_and_subcommand_spool_roundtrip() {
        let root = std::env::temp_dir().join(format!("recta-vis-satlns-test-{}", fresh_uuid_hex()));
        fs::create_dir_all(&root).unwrap();

        let sat_def = sat_lns_definition("recta-satlns-test-1", "Test SAT-LNS", 47, "ALT_P", true, "P.sms");
        {
            let mut sink = VisualisSink::open(&root, sat_def).unwrap();
            sink.emit_sat_lns(&SatLnsSample {
                status: "completed",
                elapsed_s: 1.2,
                pass_idx: 1,
                initial_q: 47,
                best_q: 46,
                target_q: 46,
                windows_done: 120,
                windows_total: 400,
                unsat: 110,
                timeout: 9,
                per_q_rem: vec![
                    SatLnsQRemBucket { q_rem: 4, unsat: 50, timeout: 0, sat: 0 },
                    SatLnsQRemBucket { q_rem: 8, unsat: 60, timeout: 9, sat: 1 },
                ],
                factor: "ALT_P".into(),
                transposed: true,
                verified: true,
            });
        }
        let sat_dir = root.join("recta-satlns-test-1");
        assert!(sat_dir.join("definitions/00000001.json").exists());
        assert_eq!(fs::read_dir(sat_dir.join("pending")).unwrap().count(), 2);

        let sub_def = subcommand_definition("recta-sub-test-1", "Test Verify", "verify", "Total ops", "Add/Sub", "m.sms");
        {
            let mut sink = VisualisSink::open(&root, sub_def).unwrap();
            sink.emit_subcommand(&SubcommandSample {
                status: "completed",
                elapsed_s: 0.05,
                subcommand: "verify",
                phase: "verified".into(),
                step_idx: 1,
                steps_total: 1,
                primary_label: "Total ops",
                primary_metric: 77,
                secondary_label: "Add/Sub",
                secondary_metric: 77,
                metrics: vec![("add_sub".into(), 77), ("shifts".into(), 0)],
                verified: true,
            });
        }
        let sub_dir = root.join("recta-sub-test-1");
        assert!(sub_dir.join("definitions/00000001.json").exists());
        assert_eq!(fs::read_dir(sub_dir.join("pending")).unwrap().count(), 2);

        let fh_def = flip_hunt_definition("recta-fh-test-1", "Test Flip Hunt", "seeds");
        {
            let mut sink = VisualisSink::open(&root, fh_def).unwrap();
            sink.emit_flip_hunt(&FlipHuntSample {
                status: "completed",
                elapsed_s: 2.5,
                flips: 1_000_000,
                flips_per_s: 400_000.0,
                plus_moves: 120,
                best_rank: 47,
                r47_hits: 5,
                unique_r47: 4,
                best_est_core: 174,
                best_uniq: 108,
                top_rows: vec![FlipHuntRow {
                    cand: "cand00".into(),
                    rank: 47,
                    est_core: 174,
                    bp_split: "[44,44,55]".into(),
                    uniq_counts: "[37,37,34]".into(),
                    uniq_sum: 108,
                    nnz: 522,
                }],
            });
        }
        let fh_dir = root.join("recta-fh-test-1");
        assert!(fh_dir.join("definitions/00000001.json").exists());
        assert_eq!(fs::read_dir(fh_dir.join("pending")).unwrap().count(), 2);

        let _ = fs::remove_dir_all(&root);
    }
}
