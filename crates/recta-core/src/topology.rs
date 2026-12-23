//! Linux CPU cache topology discovery and thread affinity pinning (`physical`, `ccd0`, `ccd1`, `off`).
//!
//! On dual-CCD AMD Ryzen 9 7950X3D processors, CCD0 exposes a 96 MiB 3D V-Cache L3
//! and CCD1 exposes a 32 MiB higher-clock L3. This module discovers L3 sizes dynamically
//! from sysfs so it works cleanly on any Linux host without hardcoded CPU IDs.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::Path;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PinMode {
    #[default]
    Off,
    Physical,
    Ccd0,
    Ccd1,
}

impl PinMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Ok(Self::Off),
            "physical" | "phys" => Ok(Self::Physical),
            "ccd0" | "vcache" => Ok(Self::Ccd0),
            "ccd1" | "freq" => Ok(Self::Ccd1),
            other => Err(format!("invalid pin mode {other:?}; expected physical, ccd0, ccd1, or off")),
        }
    }
}

impl fmt::Display for PinMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Off => f.write_str("off"),
            Self::Physical => f.write_str("physical"),
            Self::Ccd0 => f.write_str("ccd0"),
            Self::Ccd1 => f.write_str("ccd1"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct CpuInfo {
    pub cpu_id: usize,
    pub package_id: usize,
    pub core_id: usize,
    pub l3_kib: usize,
    pub l3_shared_id: String,
}

#[derive(Clone, Debug, Default)]
pub struct CpuTopology {
    pub cpus: Vec<CpuInfo>,
    /// Physical CPUs grouped by L3 complex, sorted largest L3 first (CCD0 96MB before CCD1 32MB).
    pub complexes: Vec<(usize, Vec<usize>)>,
}

impl CpuTopology {
    pub fn detect() -> Self {
        let base = Path::new("/sys/devices/system/cpu");
        let Ok(rd) = fs::read_dir(base) else {
            return Self::default();
        };
        let mut cpus = Vec::new();
        for entry in rd.flatten() {
            let name = entry.file_name();
            let s = name.to_string_lossy();
            let Some(id_str) = s.strip_prefix("cpu") else { continue };
            if id_str.is_empty() || !id_str.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            let Ok(cpu_id) = id_str.parse::<usize>() else { continue };
            let p = entry.path();
            let package_id = read_usize(&p.join("topology/physical_package_id")).unwrap_or(0);
            let core_id = read_usize(&p.join("topology/core_id")).unwrap_or(cpu_id);
            let l3_kib = read_size_kib(&p.join("cache/index3/size")).unwrap_or(0);
            let l3_shared_id = fs::read_to_string(p.join("cache/index3/shared_cpu_list"))
                .map(|v| v.trim().to_string())
                .unwrap_or_else(|_| format!("pkg{package_id}"));
            cpus.push(CpuInfo { cpu_id, package_id, core_id, l3_kib, l3_shared_id });
        }
        cpus.sort_by_key(|c| c.cpu_id);

        // Pick one logical CPU (lowest cpu_id) per physical (package_id, core_id).
        let mut seen_cores: BTreeMap<(usize, usize), &CpuInfo> = BTreeMap::new();
        for c in &cpus {
            seen_cores.entry((c.package_id, c.core_id)).or_insert(c);
        }
        let mut by_complex: BTreeMap<String, (usize, Vec<usize>)> = BTreeMap::new();
        for c in seen_cores.values() {
            let ent = by_complex
                .entry(c.l3_shared_id.clone())
                .or_insert_with(|| (c.l3_kib, Vec::new()));
            ent.1.push(c.cpu_id);
        }
        let mut complexes: Vec<(usize, Vec<usize>)> = by_complex.into_values().collect();
        // Sort largest L3 first (e.g., 96 MiB 3D V-Cache CCD0 before 32 MiB CCD1), then by lowest cpu_id.
        complexes.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.first().cmp(&b.1.first())));
        Self { cpus, complexes }
    }

    pub fn physical_cpus(&self) -> Vec<usize> {
        let mut seen = BTreeMap::new();
        for c in &self.cpus {
            seen.entry((c.package_id, c.core_id)).or_insert(c.cpu_id);
        }
        seen.into_values().collect()
    }

    /// Return candidate logical CPU IDs for `mode`, ordered for optimal cache locality.
    pub fn cpus_for_mode(&self, mode: PinMode, working_set_per_thread_bytes: usize) -> Vec<usize> {
        match mode {
            PinMode::Off => Vec::new(),
            PinMode::Ccd0 => self
                .complexes
                .first()
                .map(|(_, v)| v.clone())
                .unwrap_or_default(),
            PinMode::Ccd1 => self
                .complexes
                .get(1)
                .or_else(|| self.complexes.first())
                .map(|(_, v)| v.clone())
                .unwrap_or_default(),
            PinMode::Physical => {
                if self.complexes.len() >= 2 && working_set_per_thread_bytes > 1_048_576 {
                    // Prefer large L3 (3D V-Cache CCD0) first when working set exceeds L2 (1 MiB).
                    let mut out = self.complexes[0].1.clone();
                    for (_, extra) in &self.complexes[1..] {
                        out.extend(extra.iter().copied());
                    }
                    out
                } else if self.complexes.len() >= 2 {
                    // Prefer higher-boost CCD1 first for L2-resident workloads, then CCD0.
                    let mut out = self.complexes[1].1.clone();
                    out.extend(self.complexes[0].1.iter().copied());
                    for (_, extra) in &self.complexes[2..] {
                        out.extend(extra.iter().copied());
                    }
                    out
                } else {
                    self.physical_cpus()
                }
            }
        }
    }
}

/// Pin the current thread to a single logical CPU on Linux.
#[cfg(target_os = "linux")]
pub fn pin_current_thread(cpu_id: usize) -> bool {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        if cpu_id >= libc::CPU_SETSIZE as usize {
            return false;
        }
        libc::CPU_SET(cpu_id, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
    }
}

#[cfg(not(target_os = "linux"))]
pub fn pin_current_thread(_cpu_id: usize) -> bool {
    false
}

/// Helper to build a per-worker CPU assignment list (or empty when pinning is off).
pub fn worker_pin_list(
    mode: PinMode,
    threads: usize,
    working_set_per_thread_bytes: usize,
) -> Vec<Option<usize>> {
    if mode == PinMode::Off || threads == 0 {
        return vec![None; threads];
    }
    let topo = CpuTopology::detect();
    let pool = topo.cpus_for_mode(mode, working_set_per_thread_bytes);
    if pool.is_empty() {
        return vec![None; threads];
    }
    (0..threads).map(|tid| Some(pool[tid % pool.len()])).collect()
}

fn read_usize(path: &Path) -> Option<usize> {
    fs::read_to_string(path).ok()?.trim().parse().ok()
}

fn read_size_kib(path: &Path) -> Option<usize> {
    let raw = fs::read_to_string(path).ok()?;
    let s = raw.trim();
    if let Some(k) = s.strip_suffix('K') {
        k.parse().ok()
    } else if let Some(m) = s.strip_suffix('M') {
        m.parse::<usize>().ok().map(|v| v * 1024)
    } else {
        s.parse::<usize>().ok().map(|v| v / 1024)
    }
}
