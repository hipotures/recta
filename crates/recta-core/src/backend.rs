//! Compute backend selection, CPU feature detection, explicit fast-path bounds,
//! and a clean internal `SearchBackend` trait seam for future GPU/CUDA extensions.

use std::fmt;

/// Requested execution backend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BackendKind {
    #[default]
    Auto,
    Avx512,
    Portable,
}

impl BackendKind {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "avx512" | "zen4" => Ok(Self::Avx512),
            "portable" | "scalar" => Ok(Self::Portable),
            other => Err(format!("invalid backend {other:?}; expected auto, avx512, or portable")),
        }
    }

    pub fn resolve(self, features: CpuFeatures) -> ResolvedBackend {
        match self {
            Self::Portable => ResolvedBackend::Portable,
            Self::Avx512 => {
                if features.has_zen4_avx512() {
                    ResolvedBackend::Avx512
                } else {
                    ResolvedBackend::Portable
                }
            }
            Self::Auto => {
                if features.has_zen4_avx512() {
                    ResolvedBackend::Avx512
                } else {
                    ResolvedBackend::Portable
                }
            }
        }
    }
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Avx512 => f.write_str("avx512"),
            Self::Portable => f.write_str("portable"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolvedBackend {
    Avx512,
    Portable,
}

impl fmt::Display for ResolvedBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Avx512 => f.write_str("avx512"),
            Self::Portable => f.write_str("portable"),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuFeatures {
    pub avx2: bool,
    pub avx512f: bool,
    pub avx512bw: bool,
    pub avx512vl: bool,
    pub avx512vbmi: bool,
    pub avx512bitalg: bool,
    pub avx512vpopcntdq: bool,
}

impl CpuFeatures {
    pub fn detect() -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            Self {
                avx2: std::is_x86_feature_detected!("avx2"),
                avx512f: std::is_x86_feature_detected!("avx512f"),
                avx512bw: std::is_x86_feature_detected!("avx512bw"),
                avx512vl: std::is_x86_feature_detected!("avx512vl"),
                avx512vbmi: std::is_x86_feature_detected!("avx512vbmi"),
                avx512bitalg: std::is_x86_feature_detected!("avx512bitalg"),
                avx512vpopcntdq: std::is_x86_feature_detected!("avx512vpopcntdq"),
            }
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            Self::default()
        }
    }

    #[inline]
    pub fn has_zen4_avx512(self) -> bool {
        self.avx512f
            && self.avx512bw
            && self.avx512vl
            && self.avx512vbmi
            && self.avx512bitalg
            && self.avx512vpopcntdq
    }
}

/// Explicit dimension and memory bounds for specialized fast CPU kernels.
pub struct KernelBounds;

impl KernelBounds {
    /// Exact Boyar-Peralta distance table (`2^n_in` bytes, fits in L1d/L2 up to `n_in = 16`).
    pub const BP_F2_EXACT_MAX_INPUTS: usize = 16;
    /// Exact F2 square/rectangular bitmask CoB kernels (`u16` basis columns, `u64` rect rows).
    pub const COB_F2_MAX_RANK_ROWS: usize = 64;
    pub const COB_F2_SQUARE_DIM: usize = 16;
    pub const COB_F2_RECT_MAX_DIM: usize = 32;
    /// Compact ambient SIMD vectors: `[i16; 16]` (32 B) and `[i16; 32]` (64 B).
    pub const AMBIENT_COMPACT_16_DIM: usize = 16;
    pub const AMBIENT_COMPACT_32_DIM: usize = 32;
    /// General portable dense matrix limit (1M entries = ~8-40 MB).
    pub const DENSE_MATRIX_MAX_ENTRIES: usize = 1_000_000;
    /// Soft warning threshold for specialized matrix-multiplication search problems.
    pub const HUGE_MATRIX_WARN_DIM: usize = 64;
}

/// Explicit diagnostic error when an input exceeds a specialized kernel's memory/cache bounds.
#[derive(Clone, Debug)]
pub struct ResourceLimitNotice {
    pub kernel: &'static str,
    pub reason: String,
    pub fallback: &'static str,
}

impl fmt::Display for ResourceLimitNotice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "specialized fast path '{}' cannot run ({}); {}",
            self.kernel, self.reason, self.fallback
        )
    }
}

/// Clean internal seam for pluggable search execution backends.
///
/// The CPU implementation lives in `recta-core`. A future optional `--features cuda`
/// crate can implement this trait without modifying solvers or the CLI contract.
pub trait SearchBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn resolved_kind(&self) -> ResolvedBackend;
    fn supports_f2_exact_bp(&self, n_in: usize) -> bool {
        n_in <= KernelBounds::BP_F2_EXACT_MAX_INPUTS
    }
    fn supports_ambient_compact(&self, dim: usize) -> bool {
        dim <= KernelBounds::AMBIENT_COMPACT_32_DIM
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CpuBackend {
    pub kind: ResolvedBackend,
    pub features: CpuFeatures,
}

impl CpuBackend {
    pub fn select(requested: BackendKind) -> (Self, Option<String>) {
        let features = CpuFeatures::detect();
        let kind = requested.resolve(features);
        let note = if requested == BackendKind::Avx512 && kind == ResolvedBackend::Portable {
            Some(
                "requested --backend avx512, but host CPU lacks full Zen 4 AVX-512 \
                 (avx512f/bw/vl/vbmi/bitalg/vpopcntdq); falling back to portable backend"
                    .to_string(),
            )
        } else {
            None
        };
        (Self { kind, features }, note)
    }
}

impl SearchBackend for CpuBackend {
    fn name(&self) -> &'static str {
        match self.kind {
            ResolvedBackend::Avx512 => "cpu-zen4-avx512",
            ResolvedBackend::Portable => "cpu-portable",
        }
    }

    fn resolved_kind(&self) -> ResolvedBackend {
        self.kind
    }
}
