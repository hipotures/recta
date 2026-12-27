//! Visualis samples are produced at completed batch boundaries only.
use anyhow::Result;
use recta_telemetry::{self as tel, VisualisSink};
use serde_json::{Value, json};
use std::time::Instant;

#[derive(Default)]
pub struct Stats {
    pub planes: u64,
    pub bridges: u64,
    pub walks: u64,
    pub flips: u64,
    pub hits: [u64; 6],
    pub ranks: [u64; 10],
    pub restarts: u64,
    pub rigid: u64,
    pub profiles: u64,
    pub nodes: u64,
    pub cuts: u64,
    pub branches: u64,
    pub closed: u64,
    pub limits: u64,
    pub bound: u64,
    pub target: u64,
}

fn definition(id: &str, round: usize, workers: &str) -> Result<Value> {
    let mut dims = vec![json!({"id":"time","type":"time","domain":"temporal"})];
    for key in [
        "walks", "goal", "flips", "hits", "unknown", "restarts", "rigid", "nodes", "cuts",
        "branches", "closed", "limits", "bound", "total", "core",
    ] {
        dims.push(json!({"id":key,"type":"integer","domain":"discrete","min":0,"max":null,"quantization":1}));
    }
    for (key, unit) in [
        ("speed", "walks/s"),
        ("rate", "flips/s"),
        ("eta", "s"),
        ("profiles", "profiles/batch"),
    ] {
        dims.push(json!({"id":key,"type":"number","domain":"continuous","unit":unit,"min":0,"max":null,"precision":2,"nullable":true}));
    }
    let mut datasets = vec![json!({"id":"progress","mode":"append","dimensions":dims})];
    let mut widgets = vec![];
    for (field, title) in [
        ("walks", "Completed walks"),
        ("goal", "Planned walks"),
        ("hits", "Verified rank 47 hits"),
        ("unknown", "Uncatalogued hits for review"),
        ("bound", "C5 identity lower bound"),
        ("total", "Verified C5 total record"),
        ("core", "Verified C5 core record"),
        ("eta", "Walk ETA at interval rate, seconds"),
        ("branches", "C5 branches tested"),
        ("closed", "C5 branches excluded"),
        ("limits", "C5 inconclusive branches"),
    ] {
        widgets.push(json!({"id":field,"title":title,"kind":"kpi","datasets":["progress"],"field":field,"reduce":"last"}));
    }
    for (key, title, unit) in [
        ("speed", "Walk throughput", "walks/s"),
        ("rate", "Flip throughput", "flips/s"),
        ("nodes", "C5 expanded nodes", "nodes"),
        ("cuts", "C5 excluded subtrees", "subtrees"),
        ("restarts", "Elite restarts", "restarts"),
        (
            "profiles",
            "Mean distinct minimum profiles per batch",
            "profiles",
        ),
        ("rigid", "Rigid first arrivals at rank 49", "walks"),
    ] {
        widgets.push(json!({"id":key,"title":title,"kind":"chart","datasets":["progress"],
            "option":{"xAxis":{"type":"time"},"yAxis":{"type":"value","name":unit,"min":0},
            "series":[{"type":"line","name":title,"datasetIndex":0,"showSymbol":false,"encode":{"x":"time","y":key}}]}}));
    }
    for (id, title) in [
        ("classes", "Verified rank 47 hits by class"),
        ("minima", "Minimum rank per walk"),
    ] {
        datasets.push(json!({"id":id,"mode":"snapshot","dimensions":[{"id":"category","type":"string","domain":"categorical"},
            {"id":"count","type":"integer","domain":"discrete","min":0,"max":null,"quantization":1}]}));
        widgets.push(json!({"id":id,"kind":"chart","title":title,"datasets":[id],
            "option":{"xAxis":{"type":"category"},"yAxis":{"type":"value","name":"walks","min":0,"minInterval":1},
                "series":[{"type":"bar","datasetIndex":0,"name":"Walks","encode":{"x":"category","y":"count"}}]}}));
    }
    let mut def = json!({"protocol_version":1,"experiment_id":id,"version":1,"title":format!("Recta · Round {round}"),
        "description":format!("{workers} workers. Rates use newly completed batches per wall second including replay and C5 time. ETA covers remaining walks only. Records come from separate C5 bundles. CPU and memory are sampled by the host."),
        "datasets":datasets,"widgets":widgets,"layout":[
            {"title":"Discovery","panels":[
                {"title":"Cumulative","columns":4,"widgets":["walks","goal","hits","unknown"]},
                {"title":"Outcomes","columns":2,"widgets":["classes","minima"]},
                {"title":"Throughput","columns":2,"widgets":["speed","rate"]},
                {"title":"Remaining work","columns":1,"widgets":["eta"]},
                {"title":"Diversity","columns":3,"widgets":["restarts","profiles","rigid"]}]},
            {"title":"C5","panels":[
                {"title":"Verified costs","columns":3,"widgets":["bound","total","core"]},
                {"title":"First and second helper cases","columns":3,"widgets":["branches","closed","limits"]},
                {"title":"Rank projection","columns":2,"widgets":["nodes","cuts"]}]}]});
    if matches!(round, 11 | 12) {
        def["description"] = json!(format!(
            "{workers} workers searching for a sixth rank-47 class from exact changes of the Brent system. Rates include start preparation. Uncatalogued hits require review."
        ));
        def["layout"].as_array_mut().unwrap().truncate(1);
        def["widgets"].as_array_mut().unwrap().retain(|w| {
            !matches!(
                w["id"].as_str(),
                Some(
                    "bound"
                        | "total"
                        | "core"
                        | "branches"
                        | "closed"
                        | "limits"
                        | "nodes"
                        | "cuts"
                )
            )
        });
    }
    if matches!(round, 10 | 11 | 12) {
        for (field, title) in [
            ("planes", "Plane rewrites"),
            ("bridges", "Rewrites with a fresh external match"),
        ] {
            def["datasets"][0]["dimensions"].as_array_mut().unwrap().push(json!({"id":field,"type":"integer","domain":"discrete","min":0,"max":null,"quantization":1}));
            def["widgets"].as_array_mut().unwrap().push(json!({"id":field,"title":title,"kind":"kpi","datasets":["progress"],"field":field,"reduce":"last"}));
        }
        def["layout"][0]["panels"]
            .as_array_mut()
            .unwrap()
            .push(json!({"title":"Three-term moves","columns":2,"widgets":["planes","bridges"]}));
    }
    let session = std::env::var("A2_SESSION").ok();
    tel::apply_session(
        &mut def,
        session.as_deref(),
        Some(&format!("Recta Round {round}")),
        "recta",
        "Recta",
    )?;
    Ok(def)
}

pub struct Monitor {
    round: usize,
    sink: Option<VisualisSink>,
    last: Instant,
    prev: [u64; 3],
}
impl Monitor {
    pub fn open(round: usize, workers: &str) -> Result<Self> {
        let sink = if let Some(spool) = tel::configured_spool() {
            let id = std::env::var("A2_RUN_ID").unwrap_or_else(|_| tel::fresh_uuid_hex());
            let def = definition(&id, round, workers)?;
            tel::register_a2_experiment(&id)?;
            println!("Visualis experiment {id}");
            Some(VisualisSink::open(&spool, def)?)
        } else {
            None
        };
        Ok(Self {
            round,
            sink,
            last: Instant::now(),
            prev: [0; 3],
        })
    }
    pub fn publish(&mut self, s: &Stats, status: &str, force: bool) {
        let Some(sink) = &mut self.sink else { return };
        let dt = self.last.elapsed().as_secs_f64();
        if !force && dt < 25.0 {
            return;
        }
        let delta = s.walks - self.prev[0];
        let rate = |d: u64| (delta > 0 && dt > 0.0).then(|| d as f64 / dt);
        let speed = rate(delta);
        let eta = speed.map(|r| (s.target - s.walks) as f64 / r);
        let profiles =
            (delta > 0).then(|| (s.profiles - self.prev[2]) as f64 * 1000.0 / delta as f64);
        let histogram = |labels: &[&str], values: &[u64]| {
            labels
                .iter()
                .zip(values)
                .map(|(name, n)| json!({"category":name,"count":n}))
                .collect::<Vec<_>>()
        };
        let mut data = json!({"progress":[{"time":tel::now_utc_rfc3339(),"walks":s.walks,"goal":s.target,"flips":s.flips,"hits":s.hits.iter().sum::<u64>(),
            "unknown":s.hits[5],"restarts":s.restarts,"rigid":s.rigid,"profiles":profiles,
            "nodes":s.nodes,"cuts":s.cuts,"branches":s.branches,"closed":s.closed,"limits":s.limits,
            "bound":s.bound,"total":168,"core":153,"rate":rate(s.flips-self.prev[1]),"speed":speed,"eta":eta}],
            "classes":histogram(&["C3","C4","C5","KM47","AT47","Review"],&s.hits),
            "minima":histogram(&["47","48","49","50","51","52","53","54","55","56"],&s.ranks)});
        if matches!(self.round, 10 | 11 | 12) {
            data["progress"][0]["planes"] = json!(s.planes);
            data["progress"][0]["bridges"] = json!(s.bridges);
        }
        sink.send_datasets(std::mem::take(data.as_object_mut().unwrap()), status);
        self.prev = [s.walks, s.flips, s.profiles];
        self.last = Instant::now();
    }
}
