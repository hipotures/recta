//! Integration tests asserting consistent Visualis v1 spool emission across
//! `recta` subcommands (and zero writes when `--no-telemetry` is passed).

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn recta_bin() -> &'static str {
    env!("CARGO_BIN_EXE_recta")
}

fn fresh_temp_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "recta-cli-tel-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&p).unwrap();
    p
}

fn assert_valid_spool(spool: &Path, exp_id: &str) {
    let exp_dir = spool.join(exp_id);
    let def_path = exp_dir.join("definitions/00000001.json");
    assert!(def_path.is_file(), "missing definition at {}", def_path.display());
    let def: Value = serde_json::from_slice(&fs::read(&def_path).unwrap()).unwrap();
    assert_eq!(def["protocol_version"].as_u64(), Some(1));
    assert_eq!(def["experiment_id"].as_str(), Some(exp_id));
    assert_eq!(def["version"].as_u64(), Some(1));

    let pending_dir = exp_dir.join("pending");
    let entries: Vec<PathBuf> = fs::read_dir(&pending_dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    assert!(
        entries.len() >= 2,
        "expected >=2 measurements (initial + completion) for {exp_id}, got {}",
        entries.len()
    );
    let mut saw_terminal = false;
    for path in entries {
        assert_eq!(path.extension().and_then(|s| s.to_str()), Some("json"));
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap();
        let m: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(m["protocol_version"].as_u64(), Some(1));
        assert_eq!(m["experiment_id"].as_str(), Some(exp_id));
        assert_eq!(m["measurement_id"].as_str(), Some(stem));
        assert_eq!(m["definition_version"].as_u64(), Some(1));
        assert!(m["observed_at"].as_str().is_some_and(|s| s.ends_with('Z')));
        let st = m["status"].as_str().unwrap();
        assert!(matches!(st, "running" | "completed" | "failed" | "interrupted"));
        if st != "running" {
            saw_terminal = true;
        }
    }
    assert!(saw_terminal, "expected at least one terminal measurement for {exp_id}");
}

fn assert_spool_empty(spool: &Path) {
    let count = fs::read_dir(spool).unwrap().count();
    assert_eq!(count, 0, "expected empty spool with --no-telemetry, got {count} entries in {}", spool.display());
}

fn run_ok(args: &[&str]) {
    let out = Command::new(recta_bin()).args(args).output().unwrap();
    assert!(
        out.status.success(),
        "recta {:?} failed (code {:?}):\nstdout:\n{}\nstderr:\n{}",
        args,
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

#[test]
fn all_instrumented_subcommands_emit_valid_visualis_and_respect_no_telemetry() {
    let work = fresh_temp_dir("work");
    let sms = work.join("m.sms");
    let cob_sms = work.join("cob.sms");
    let slp = work.join("m.slp");
    let bench_dir = work.join("bench_empty");
    let bundle_dir = work.join("strassen_bundle");
    fs::create_dir_all(&bench_dir).unwrap();
    fs::create_dir_all(&bundle_dir).unwrap();
    fs::write(
        &bundle_dir.join("s_L.slp"),
        "o0:=i0+i3;\no1:=i2+i3;\no2:=i0;\no3:=i3;\no4:=i0+i1;\no5:=i2-i0;\no6:=i1-i3;\n",
    )
    .unwrap();
    fs::write(
        &bundle_dir.join("s_R.slp"),
        "o0:=i0+i3;\no1:=i0;\no2:=i1-i3;\no3:=i2-i0;\no4:=i3;\no5:=i0+i1;\no6:=i2+i3;\n",
    )
    .unwrap();
    fs::write(
        &bundle_dir.join("s_P.slp"),
        "t0:=i0+i3;\nt1:=t0-i4;\no0:=t1+i6;\no1:=i2+i4;\no2:=i1+i3;\nt2:=i0-i1;\nt3:=t2+i2;\no3:=t3+i5;\n",
    )
    .unwrap();
    fs::write(
        &sms,
        "2 4 M\n1 1 1\n1 2 1\n1 3 1\n2 1 1\n2 2 1\n2 4 1\n0 0 0\n",
    )
    .unwrap();
    fs::write(
        &cob_sms,
        "6 4 Z\n1 1 1\n1 2 1\n2 2 1\n2 3 1\n3 3 1\n3 4 1\n4 1 1\n4 4 1\n5 1 1\n5 3 1\n6 2 1\n6 4 1\n0 0 0\n",
    )
    .unwrap();
    fs::write(&slp, "t0:=i0+i1;\no0:=t0+i2;\no1:=t0+i3;\n").unwrap();

    let cnf_dir = work.join("cnfs");
    let sms_s = sms.to_str().unwrap();
    let cob_sms_s = cob_sms.to_str().unwrap();
    let slp_s = slp.to_str().unwrap();
    let bench_s = bench_dir.to_str().unwrap();
    let bundle_s = bundle_dir.to_str().unwrap();
    let cnf_s = cnf_dir.to_str().unwrap();

    let cases: Vec<(&str, Vec<&str>)> = vec![
        ("opt", vec!["opt", sms_s, "--ring", "f2", "--trials", "4"]),
        ("cob", vec!["cob", "--matrix", cob_sms_s, "--ring", "z", "--d", "4", "--restarts", "1", "--bp-runs", "2", "--time-budget-s", "1"]),
        ("transpose", vec!["transpose", slp_s, "--matrix", sms_s, "--ring", "f2"]),
        ("compact", vec!["compact", slp_s, "--matrix", sms_s, "--ring", "f2"]),
        ("verify", vec!["verify", sms_s, slp_s, "--ring", "f2"]),
        ("verify_bundle", vec!["verify-bundle", "--dir", bundle_s, "--ring", "q", "--dims", "2x2x2"]),
        ("bench", vec!["bench", bench_s, "--repeats", "1", "--trials", "1"]),
        ("sat_lns", vec!["sat-lns", "--sms", sms_s, "--slp", slp_s, "--ring", "f2", "--min-q-rem", "1", "--max-q-rem", "3", "--max-windows", "4", "--dump-cnfs", cnf_s]),
    ];

    for (name, base_args) in cases {
        // 1. Enabled: must produce valid Visualis definition + pending measurements.
        let spool_on = fresh_temp_dir(&format!("{name}-on"));
        let exp_id = format!("test-{name}-on");
        let mut args = base_args.clone();
        args.extend(["--visualis-spool", spool_on.to_str().unwrap(), "--experiment-id", &exp_id, "--telemetry-interval-s", "1"]);
        run_ok(&args);
        assert_valid_spool(&spool_on, &exp_id);
        let _ = fs::remove_dir_all(&spool_on);

        // 2. Disabled: must write NOTHING to the spool directory.
        let spool_off = fresh_temp_dir(&format!("{name}-off"));
        let exp_off = format!("test-{name}-off");
        let mut args_off = base_args;
        args_off.extend(["--visualis-spool", spool_off.to_str().unwrap(), "--experiment-id", &exp_off, "--no-telemetry"]);
        run_ok(&args_off);
        assert_spool_empty(&spool_off);
        let _ = fs::remove_dir_all(&spool_off);
    }

    let _ = fs::remove_dir_all(&work);
}
