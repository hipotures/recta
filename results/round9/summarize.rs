//! Check a complete run and emit the deterministic campaign report to stdout.
//! Run in the directory containing the outputs folder, using the workspace serde_json.
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

fn rows(name: &str) -> Vec<Value> {
    std::fs::read_to_string(format!("outputs/{name}.jsonl"))
        .unwrap()
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect()
}
fn num(x: &Value) -> u64 {
    x.as_u64().unwrap()
}

fn proof() -> Vec<Value> {
    let mut groups = Vec::new();
    for (parent, n) in [
        (None, 162),
        (Some(0), 216),
        (Some(1), 215),
        (Some(2), 214),
        (Some(3), 213),
        (Some(4), 212),
    ] {
        let (start, width, budget) = if parent.is_none() {
            (5, 1, 12_000_000)
        } else {
            (0, 4, 1_500_000)
        };
        let name = parent.map_or("root".into(), |p| format!("parent-{p}"));
        let mut roots = Vec::new();
        let mut survivors = Vec::new();
        let (mut nodes, mut cuts, mut excluded) = (0, 0, 0);
        for i in (start..n).step_by(width) {
            let r = rows(&format!("{name}-{i:03}"));
            let hdr = &r[0];
            assert_eq!(hdr["h"], 12);
            assert_eq!(hdr["budget"], budget);
            assert_eq!(hdr["parent"], json!(parent));
            let list: Vec<_> = hdr["roots"].as_array().unwrap().iter().map(num).collect();
            if roots.is_empty() {
                assert_eq!(list.len(), n);
                assert_eq!(list.iter().collect::<BTreeSet<_>>().len(), n);
                roots = list;
            } else {
                assert_eq!(list, roots);
            }
            assert_eq!(r.len(), 1 + width.min(n - i));
            for (j, a) in r[1..].iter().enumerate() {
                assert_eq!(a["index"], i + j);
                assert_eq!(a["root"], roots[i + j]);
                nodes += num(&a["nodes"]);
                cuts += num(&a["cuts"]);
                assert!(num(&a["nodes"]) <= budget);
                if a["outcome"] == "Excluded" {
                    assert_eq!(a["depth_limits"], 0);
                    excluded += 1;
                } else {
                    assert_eq!(a["outcome"], "Limit");
                    assert!(a["depth_limits"] == 1 || a["nodes"] == budget);
                    survivors.push(a.clone());
                }
            }
        }
        assert_eq!(excluded + survivors.len(), n - start);
        groups.push(json!({"parent":parent,"first":start,"tested":n-start,"excluded":excluded,"nodes":nodes,"cuts":cuts,"cap":budget,"limits":survivors}));
    }
    groups
}

fn main() {
    let trace: Vec<_> = rows("trace")
        .into_iter()
        .filter(|v| v["eligible"] == true)
        .collect();
    assert_eq!(trace.len(), 114);
    let mut totals = BTreeMap::new();
    let mut origins = vec![[[0u64; 7]; 3]; trace.len()];
    let mut paired = None;
    let mut archive = 0;
    for batch in 0usize..1000 {
        let lane = batch % 5;
        let g = lane.min(2) + usize::from(lane == 4);
        let mode = ["control", "paired_novel", "extra_novel", "archive"][g];
        let counts = totals
            .entry(mode)
            .or_insert_with(BTreeMap::<String, u64>::new);
        let r = rows(&format!("walk-{batch:04}"));
        let t = r.last().unwrap();
        let m = &r[r.len() - 2];
        let first = 1024 + 1000 * (4 * (batch / 5) + lane.saturating_sub(1));
        assert_eq!(t["first"], first);
        assert_eq!(t["next"], first + 1000);
        assert_eq!(t["start"], if lane == 0 { "branch" } else { "novel" });
        assert_eq!(t["start"], m["mode"]);
        for (k, v) in [
            ("trials", 1000),
            ("seed", 909),
            ("steps", 100000),
            ("patience", 512),
            ("new_classes", 0),
        ] {
            assert_eq!(t[k], v);
        }
        let mut per_class = [0; 5];
        let mut visits = BTreeMap::<String, u64>::new();
        let mut sum = 0;
        let by_origin: Vec<_> = r.iter().filter_map(|v| v.get("origins")).collect();
        assert_eq!(by_origin.len(), 1);
        for (key, v) in by_origin[0].as_object().unwrap() {
            let i = key.parse::<usize>().unwrap();
            let a: [u64; 7] = serde_json::from_value(v.clone()).unwrap();
            assert!(a[1..].iter().sum::<u64>() <= a[0]);
            assert_eq!(a[6], 0);
            visits.insert(key.clone(), a[0]);
            sum += a[0];
            for j in 0..5 {
                per_class[j] += a[j + 1];
            }
            if lane == 4 {
                assert!(i < archive);
            } else {
                for (dest, n) in origins[i][g].iter_mut().zip(a) {
                    *dest += n;
                }
            }
        }
        if lane == 0 {
            paired = Some(visits);
        } else if lane == 1 {
            assert_eq!(paired.take().unwrap(), visits);
        }
        archive = r.iter().filter(|v| v["eligible"] == true).count();
        assert_eq!(sum, 1000);
        assert_eq!(json!(per_class), t["by_class"]);
        assert_eq!(per_class.iter().sum::<u64>(), num(&t["hits47"]));
        assert_eq!(num(&t["hits47"]), t["minima"]["47"].as_u64().unwrap_or(0));
        assert_eq!(
            t["minima"]
                .as_object()
                .unwrap()
                .values()
                .map(num)
                .sum::<u64>(),
            1000
        );
        let mut distinct = 0;
        for v in &r {
            assert!(v.get("trace_terms").is_none());
            if let Some(c) = v.get("class") {
                assert_eq!(v["brent"], 4096);
                assert!(per_class[num(c) as usize] > 0);
                assert!((first..first + 1000).contains(&(num(&v["trial"]) as usize)));
                distinct += 1;
            }
        }
        assert_eq!(t["distinct47"], distinct);
        for (k, c) in ["C3", "C4", "C5", "KM47", "AT47"]
            .into_iter()
            .zip(per_class)
        {
            *counts.entry(k.into()).or_default() += c;
        }
        for k in ["trials", "hits47", "flips", "lifts", "reductions", "stalls"] {
            *counts.entry(k.into()).or_default() += num(&t[k]);
        }
        for k in ["rigid_first49", "elite_restarts"] {
            *counts.entry(k.into()).or_default() += num(&m[k]);
        }
        for (k, v) in t["minima"].as_object().unwrap() {
            *counts.entry(format!("rank_{k}")).or_default() += num(v);
        }
    }
    let starts: Vec<_> = origins
        .into_iter()
        .enumerate()
        .map(|(i, a)| json!([i, trace[i]["step"], trace[i]["rank"], a]))
        .collect();
    let result = json!({"walks":totals,"proof":proof(),"start_columns":["index","step","rank","counts by control, paired novelty, extra novelty"],
        "count_columns":["walks","C3","C4","C5","KM47","AT47","uncatalogued"],"starts":starts});
    println!("{result}");
}
