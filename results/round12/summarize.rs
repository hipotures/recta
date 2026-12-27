//! Run from a completed Round 12 directory. Check the quadratic changes
//! independently from the generator and reconcile all five arms.
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
type Term = [u16; 3];
type Tensor = [u16; 256];
type Counts = [u64; 7];
const NAMES: [&str; 5] = ["control", "after_linear", "second", "large", "deep"];
fn rows(name: &str) -> Vec<Value> {
    std::fs::read_to_string(format!("outputs/{name}.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}
fn num(x: &Value) -> usize {
    x.as_u64().unwrap() as usize
}
fn starts(name: &str, n: usize) -> Vec<Value> {
    let mut r = rows(name);
    assert!(r.iter().all(|v| v.get("trace_terms").is_none()));
    r.retain(|v| v["eligible"] == true);
    assert_eq!(r.len(), n);
    assert!(
        r.iter()
            .all(|v| v["brent"] == 4096 && num(&v["rank"]) == v["state"].as_array().unwrap().len())
    );
    r
}
fn toggle(t: &mut Tensor, [a, b, c]: Term) {
    for i in 0..16 {
        if (a >> i) & 1 == 0 {
            continue;
        }
        for j in 0..16 {
            if (b >> j) & 1 != 0 {
                t[i * 16 + j] ^= c
            }
        }
    }
}
fn check(parent: &Value, child: &Value) {
    let before: Vec<Term> = serde_json::from_value(parent["state"].clone()).unwrap();
    let after: Vec<Term> = serde_json::from_value(child["state"].clone()).unwrap();
    let indices: Vec<usize> = serde_json::from_value(child["parent_index"].clone()).unwrap();
    assert_eq!(before.len(), after.len());
    assert_eq!(indices.len(), before.len());
    assert!(
        indices
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .eq(0..before.len())
    );
    let mut tensor = [0u16; 256];
    let mut derivative = [0u16; 256];
    let mut basis = BTreeMap::<usize, Tensor>::new();
    let mut edits = [0; 4];
    let mut fresh = false;
    for (&i, &b) in indices.iter().zip(&after) {
        let a = before[i];
        assert!(!b.contains(&0));
        toggle(&mut tensor, b);
        if a == b {
            continue;
        }
        let mut n = 0;
        for l in 0..3 {
            if a[l] != b[l] {
                n += 1;
                let mut d = a;
                d[l] ^= b[l];
                toggle(&mut derivative, d);
            }
        }
        edits[n] += 1;
        if n == 2 {
            assert_ne!(a[num(&child["axis"])], b[num(&child["axis"])]);
            fresh |= before
                .iter()
                .all(|t| (0..3).filter(|&j| t[j] == b[j]).count() < 2);
        }
        let mut delta = [0; 256];
        toggle(&mut delta, a);
        toggle(&mut delta, b);
        while let Some(k) = delta.iter().position(|&x| x != 0) {
            let bit = 16 * k + delta[k].trailing_zeros() as usize;
            if let Some(row) = basis.get(&bit) {
                for (u, p) in delta.iter_mut().zip(row) {
                    *u ^= p;
                }
            } else {
                basis.insert(bit, delta);
                break;
            }
        }
    }
    for (k, x) in tensor.into_iter().enumerate() {
        let (i, j) = (k / 16, k % 16);
        assert_eq!(
            x,
            if i % 4 == j / 4 {
                1 << (4 * (j % 4) + i / 4)
            } else {
                0
            }
        );
    }
    assert!(fresh && derivative != [0; 256]);
    assert_eq!(edits[3], 0);
    assert_eq!(edits[2], num(&child["both"]));
    assert_eq!(edits[1] + edits[2], num(&child["changed"]));
    assert_eq!(basis.len() + 1, num(&child["changed"]));
}

fn main() {
    assert_eq!(
        std::fs::read_to_string("outputs/plan.txt").unwrap(),
        "round12-v1 walks=1000000\n"
    );
    let trace: Vec<Value> = include_str!("../round9/trace.jsonl")
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .filter(|v| v["eligible"] == true)
        .collect();
    let linear = starts("linear", 391);
    let first = starts("first", 404);
    let wide = starts("wide", 442);
    let pools = [
        starts("control", 1540),
        starts("after_linear", 1540),
        starts("second", 1555),
        starts("large", 129),
        starts("deep", 515),
    ];
    assert_eq!(
        first[188],
        serde_json::from_str::<Value>(include_str!("bridge.jsonl")).unwrap()
    );
    let mut checked = 0;
    for (parents, children) in [
        (&trace, &first),
        (&trace, &wide),
        (&linear, &pools[1]),
        (&first, &pools[2]),
        (&pools[3], &pools[4]),
    ] {
        for v in children {
            check(&parents[num(&v["source"])], v);
            checked += 1;
        }
    }
    for (i, c) in pools[1].iter().enumerate() {
        assert_eq!(pools[0][i], linear[num(&c["source"])]);
    }
    let mut seen = BTreeSet::new();
    let mut large = pools[3].iter();
    for (name, pool) in [
        ("wide", &wide),
        ("after_linear", &pools[1]),
        ("second", &pools[2]),
    ] {
        for (i, c) in pool.iter().enumerate() {
            if num(&c["changed"]) >= 16 && seen.insert(c["state"].to_string()) {
                let mut expected = c.clone();
                expected["pool"] = json!(name);
                expected["index"] = json!(i);
                assert_eq!(&expected, large.next().unwrap());
            }
        }
    }
    assert!(large.next().is_none());
    let mut outcomes = pools.each_ref().map(|p| vec![[0u64; 7]; p.len()]);
    let mut totals = BTreeMap::<&str, BTreeMap<String, u64>>::new();
    let mut paired = BTreeMap::new();
    let mut switched = 0u64;
    for batch in 0..1000 {
        let slot = batch % 5;
        let counts = totals.entry(NAMES[slot]).or_default();
        let r = rows(&format!("walk-{batch:04}"));
        let t = r.last().unwrap();
        let m = &r[r.len() - 2];
        let first = batch / 5 * 1000;
        for (k, v) in [
            ("first", first),
            ("next", first + 1000),
            ("seed", 1221),
            ("steps", 100000),
            ("trials", 1000),
            ("patience", 512),
            ("new_classes", 0),
        ] {
            assert_eq!(t[k], v);
        }
        assert_eq!(t["start"], "rewire");
        assert_eq!(m["mode"], "rewire");
        let origins: Vec<_> = r.iter().filter_map(|v| v.get("origins")).collect();
        assert_eq!(origins.len(), 1);
        let mut ranks = BTreeMap::new();
        let mut classes = [0u64; 5];
        let mut visits = 0;
        for (key, v) in origins[0].as_object().unwrap() {
            let i = key.parse::<usize>().unwrap();
            let a: Counts = serde_json::from_value(v.clone()).unwrap();
            let hits = a[1..6].iter().sum::<u64>();
            assert!(hits <= a[0] && a[6] == 0);
            visits += a[0];
            *ranks.entry(num(&pools[slot][i]["rank"])).or_insert(0u64) += a[0];
            for (dest, n) in outcomes[slot][i].iter_mut().zip(a) {
                *dest += n;
            }
            for (dest, n) in classes.iter_mut().zip(&a[1..6]) {
                *dest += n;
            }
            if slot == 0 {
                assert!(paired.insert(i, a).is_none());
            }
            if slot == 1 {
                let b = paired.remove(&i).unwrap();
                assert_eq!(a[0], b[0]);
                // Among paired walks at least hits(A)+hits(B)-visits hit
                // on both sides. At most the sum of minima agree in class.
                let same = a[1..6]
                    .iter()
                    .zip(&b[1..6])
                    .map(|(x, y)| x.min(y))
                    .sum::<u64>();
                switched += (hits + b[1..6].iter().sum::<u64>()).saturating_sub(a[0] + same);
            }
        }
        assert!(slot == 0 || paired.is_empty());
        assert_eq!(visits, 1000);
        assert_eq!(t["rank"], json!(ranks));
        assert_eq!(t["by_class"], json!(classes));
        assert_eq!(t["hits47"], classes.iter().sum::<u64>());
        assert_eq!(t["minima"]["47"], t["hits47"]);
        assert_eq!(
            t["minima"]
                .as_object()
                .unwrap()
                .values()
                .map(num)
                .sum::<usize>(),
            1000
        );
        let mut distinct = 0;
        for row in &r {
            assert!(row.get("trace_terms").is_none());
            if let Some(c) = row.get("class") {
                assert!(classes[num(c)] > 0 && row["brent"] == 4096);
                assert!((first..first + 1000).contains(&num(&row["trial"])));
                distinct += 1;
            }
        }
        assert_eq!(t["distinct47"], distinct);
        for (k, n) in ["C3", "C4", "C5", "KM47", "AT47"].into_iter().zip(classes) {
            *counts.entry(k.into()).or_default() += n;
        }
        for k in ["trials", "hits47", "flips", "lifts", "reductions", "stalls"] {
            *counts.entry(k.into()).or_default() += t[k].as_u64().unwrap();
        }
    }
    let mut total = BTreeMap::<String, u64>::new();
    for group in totals.values() {
        for (k, v) in group {
            *total.entry(k.clone()).or_default() += v;
        }
    }
    let mut report = json!({"checked_changes":checked,"walks":totals,"total":total,"paired_different_class_lower_bound":switched});
    report["count_columns"] = json!(["trials", "C3", "C4", "C5", "KM47", "AT47", "uncatalogued"]);
    // Trace large and deep records back through their respective parent
    // arrays. The control array deliberately repeats linear records.
    let ancestor = |v: &Value| {
        let p = num(&v["source"]);
        match v["pool"].as_str().unwrap() {
            "wide" => p,
            "after_linear" => num(&linear[p]["source"]),
            "second" => num(&first[p]["source"]),
            _ => unreachable!(),
        }
    };
    let mut trace_totals = BTreeMap::<usize, Counts>::new();
    for (arm, records) in pools.iter().enumerate() {
        for (i, v) in records.iter().enumerate() {
            let p = num(&v["source"]);
            let root = match arm {
                0 => p,
                1 => num(&linear[p]["source"]),
                2 => num(&first[p]["source"]),
                3 => ancestor(v),
                4 => ancestor(&pools[3][p]),
                _ => unreachable!(),
            };
            assert_eq!(trace[root]["rank"], v["rank"]);
            for (dst, n) in trace_totals
                .entry(root)
                .or_default()
                .iter_mut()
                .zip(outcomes[arm][i])
            {
                *dst += n;
            }
        }
    }
    report["by_original_trace_index"] = json!(trace_totals);
    report["linear_220"] = json!({"source":linear[220]["source"],"paired_indices":
        (0..pools[1].len()).filter(|&i|pools[1][i]["source"]==220).map(|i|json!([i,outcomes[0][i],outcomes[1][i]])).collect::<Vec<_>>()});
    let mut families = BTreeMap::<usize, Counts>::new();
    let mut km = Vec::new();
    for (i, a) in outcomes[4].iter().enumerate() {
        let parent = num(&pools[4][i]["source"]);
        for (sum, n) in families.entry(parent).or_default().iter_mut().zip(a) {
            *sum += n;
        }
        if a[4] > 0 {
            km.push(json!([i, parent, a]));
        }
    }
    report["deep_KM47_sources"] = json!(km);
    report["deep_families"] = Value::Array(
        families
            .iter()
            .filter(|(_, a)| a[4] > 0)
            .map(|(&p, a)| json!({"index":p,"large":outcomes[3][p],"descendants":a}))
            .collect(),
    );
    let mask = |a: &Counts| (1..6).fold(0u32, |m, i| m | (u32::from(a[i] > 0) << (i - 1)));
    for (arm, results) in outcomes.iter().enumerate() {
        let mut histogram = [0; 6];
        let mut c3 = vec![];
        for (i, a) in results.iter().enumerate() {
            assert!(a[0] > 0);
            histogram[mask(a).count_ones() as usize] += 1;
            if a[1] > 0 {
                let source = num(&pools[arm][i]["source"]);
                let root = match arm {
                    2 => &first[source],
                    3 => &pools[arm][i],
                    4 => &pools[3][source],
                    _ => panic!("unexpected C3 lineage"),
                };
                assert_eq!(root["state"], first[188]["state"]);
                assert_eq!(mask(a), 1);
                c3.push(json!([i, a]));
            }
        }
        report["sources"][NAMES[arm]] =
            json!({"by_number_of_classes_reached":histogram,"C3_sources":c3});
    }
    let (mut gain, mut loss, mut change) = (0, 0, 0);
    for (a, b) in outcomes[0].iter().zip(&outcomes[1]) {
        assert_eq!(a[0], b[0]);
        gain += usize::from(mask(b) & !mask(a) != 0);
        loss += usize::from(mask(a) & !mask(b) != 0);
        change += usize::from(mask(a) != mask(b));
    }
    report["paired_source_sets"] = json!({"gained":gain,"lost":loss,"different":change});
    println!("{report}");
}
