//! Reconcile the Round 10 and 11 logs from a completed run directory.
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
fn rows(name: &str) -> Vec<Value> {
    std::fs::read_to_string(format!("outputs/{name}.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}
fn num(x: &Value) -> u64 {
    x.as_u64().unwrap()
}

fn proof() -> Value {
    let previous: Value = serde_json::from_str(include_str!("../round9/campaign.json")).unwrap();
    let groups = previous["proof"].as_array().unwrap();
    assert_eq!(groups.len(), 6);
    assert_eq!(groups[0]["first"], 5);
    assert_eq!(groups[0]["tested"], 157);
    assert_eq!(groups[0]["limits"][0]["index"], 5);
    assert_eq!(groups[0]["limits"][0]["root"], 3);
    assert_eq!(groups[0]["excluded"], 156);
    assert_eq!(groups[0]["limits"].as_array().unwrap().len(), 1);
    let mut cases = rows("c5").into_iter();
    let mut totals = vec![];
    let mut total = 0;
    for p in 0..6 {
        let n = 216 - p;
        let mut expected = BTreeMap::new();
        if p == 5 {
            expected.extend((0..n).map(|i| (i, None)));
        } else {
            let prev = &groups[p + 1];
            assert_eq!(prev["parent"], p);
            assert_eq!(prev["tested"], n);
            for row in prev["limits"].as_array().unwrap() {
                assert_eq!(row["depth_limits"], 1);
                let i = num(&row["index"]) as usize;
                assert!(i < n && expected.insert(i, Some(num(&row["root"]))).is_none());
            }
            assert_eq!(num(&prev["excluded"]) as usize + expected.len(), n);
        }
        let (mut nodes, mut max) = (0, 0);
        let mut roots = vec![];
        for (&i, &mask) in &expected {
            let mut r = rows(&format!("case-{p}-{i:03}"));
            assert_eq!(r.len(), 2);
            let hdr = &r[0];
            assert_eq!(hdr["h"], 12);
            assert_eq!(hdr["budget"], 10_000_000);
            assert_eq!(hdr["parent"], p);
            let list: Vec<_> = hdr["roots"].as_array().unwrap().iter().map(num).collect();
            assert_eq!(list.len(), n);
            if roots.is_empty() {
                assert_eq!(list.iter().collect::<BTreeSet<_>>().len(), n);
                roots = list;
            } else {
                assert_eq!(roots, list);
            }
            if let Some(x) = mask {
                assert_eq!(x, roots[i]);
            }
            let row = &mut r[1];
            assert_eq!(row["index"], i);
            assert_eq!(row["root"], roots[i]);
            assert_eq!(row["outcome"], "Excluded");
            assert_eq!(row["depth_limits"], 0);
            let count = num(&row["nodes"]);
            assert!((1..=10_000_000).contains(&count));
            assert_eq!(row["cuts"], count);
            row["parent"] = json!(p);
            assert_eq!(*row, cases.next().unwrap());
            nodes += count;
            max = max.max(count);
        }
        total += expected.len();
        totals.push(json!({"parent":p,"excluded":expected.len(),"nodes":nodes,"max_nodes":max}));
    }
    assert!(cases.next().is_none() && total == 242);
    json!(totals)
}
fn main() {
    let plan = std::fs::read_to_string("outputs/plan.txt").unwrap();
    let tangent = match plan.as_str() {
        "round10-v1 fixture=false\n" => false,
        "round11-v1 fixture=false\n" => true,
        _ => panic!("expected a full campaign"),
    };
    let mut pools = vec![];
    for (name, n) in if tangent {
        vec![("trace", 391), ("second", 936), ("planes", 776)]
    } else {
        vec![("trace", 114), ("planes", 192)]
    } {
        let states = rows(name);
        assert!(
            states
                .iter()
                .all(|v| v.get("trace_terms").is_none() || !tangent)
        );
        let starts: Vec<_> = states
            .into_iter()
            .filter(|v| v["eligible"] == true)
            .collect();
        assert_eq!(starts.len(), n);
        pools.push(starts);
    }
    if tangent {
        let cross: Value = serde_json::from_str(include_str!("tangent/cross.jsonl")).unwrap();
        assert_eq!(pools[0][162], cross);
        pools.insert(2, vec![cross]);
    }
    let mut totals = BTreeMap::<String, BTreeMap<String, u64>>::new();
    let mut outcomes: Vec<_> = pools.iter().map(|p| vec![[0u64; 7]; p.len()]).collect();
    let mut paired = vec![];
    for batch in 0..1000 {
        let slot = batch % 10;
        let pool = if tangent {
            slot / 3
        } else {
            usize::from(slot == 9)
        };
        let name = if tangent {
            ["trace", "second", "cross", "planes"][pool]
        } else {
            ["trace", "planes"][pool]
        };
        let first = if tangent {
            1000 * (batch / 10)
        } else {
            1024 + 1000 * (4 * (batch / 10) + slot / 3)
        };
        let (mode, patience) = match slot {
            9 => ("rewire", 32),
            0 | 3 | 6 => ("novel", 512),
            1 | 4 | 7 => ("rewire", 512),
            _ => ("rewire", 128),
        };
        let counts = totals
            .entry(format!("{name}_{mode}_{patience}"))
            .or_default();
        let r = rows(&format!("walk-{batch:04}"));
        let t = r.last().unwrap();
        let m = &r[r.len() - 2];
        assert_eq!(t["first"], first);
        assert_eq!(t["next"], first + 1000);
        assert_eq!(t["start"], mode);
        assert_eq!(m["mode"], mode);
        for (k, v) in [
            ("trials", 1000),
            ("seed", if tangent { 1127 } else { 1010 }),
            ("steps", 100000),
            ("patience", patience),
            ("new_classes", 0),
        ] {
            assert_eq!(t[k], v);
        }
        let mut visits = vec![0; pools[pool].len()];
        let mut ranks = BTreeMap::new();
        let mut per_class = [0; 5];
        let origins: Vec<_> = r.iter().filter_map(|v| v.get("origins")).collect();
        assert_eq!(origins.len(), 1);
        for (key, v) in origins[0].as_object().unwrap() {
            let i = key.parse::<usize>().unwrap();
            let a: [u64; 7] = serde_json::from_value(v.clone()).unwrap();
            assert!(a[1..].iter().sum::<u64>() <= a[0] && a[6] == 0);
            for (dest, count) in outcomes[pool][i].iter_mut().zip(a) {
                *dest += count;
            }
            visits[i] = a[0];
            let rank = pools[pool][i]["state"].as_array().unwrap().len();
            *ranks.entry(rank).or_insert(0u64) += a[0];
            for j in 0..5 {
                per_class[j] += a[j + 1];
            }
            if name == "planes" {
                let origin = if tangent {
                    num(&pools[pool][i]["source"]) as usize
                } else {
                    i
                };
                let id = [0, 2, 3][(origin / 32) % 3];
                *counts.entry("other_class".into()).or_default() +=
                    a[1..].iter().sum::<u64>() - a[id + 1];
            }
        }
        assert_eq!(json!(ranks), t["rank"]);
        assert_eq!(visits.iter().sum::<u64>(), 1000);
        if slot % 3 == 0 {
            paired = visits
        } else {
            assert_eq!(paired, visits);
        }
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
        if mode == "rewire" {
            let costs = m["plane_moves_by_cost"].as_array().unwrap();
            assert_eq!(costs.len(), 3);
            let moves = costs.iter().map(num).sum::<u64>();
            let fresh = num(&m["plane_moves_with_fresh_match"]);
            assert!(fresh <= moves);
            *counts.entry("moves".into()).or_default() += moves;
            *counts.entry("fresh".into()).or_default() += fresh;
        }
    }
    let mut all = BTreeMap::<String, u64>::new();
    for group in totals.values() {
        for (k, v) in group {
            *all.entry(k.clone()).or_default() += v;
        }
    }
    let mut report = json!({"walks":totals,"total":all});
    if !tangent {
        report["proof"] = proof();
    } else {
        let mut states = BTreeSet::new();
        for (p, name) in ["trace", "second", "cross", "planes"]
            .into_iter()
            .enumerate()
        {
            let mut diversity = [0u64; 6];
            let mut ranks = BTreeMap::new();
            for (start, hits) in pools[p].iter().zip(&outcomes[p]) {
                assert!(hits[0] > 0);
                let mut terms: Vec<[u16; 3]> =
                    serde_json::from_value(start["state"].clone()).unwrap();
                terms.sort_unstable();
                let count = ranks.entry(terms.len()).or_insert([0u64; 3]);
                count[0] += 1;
                count[1] += hits[0];
                count[2] += hits[4];
                states.insert(terms);
                diversity[hits[1..6].iter().filter(|&&c| c > 0).count()] += 1;
            }
            report["sources"][name] =
                json!({"by_number_of_classes_reached":diversity,"starts_walks_KM47_by_rank":ranks});
        }
        report["distinct_start_multisets"] = json!(states.len());
    }
    println!("{report}");
}
