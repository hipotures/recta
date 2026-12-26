//! `recta-core`: pure-Rust exact linear straight-line program (SLP) synthesis,
//! alternative-basis (`CoB`) optimization, Tellegen transposition, and verification.
//!
//! Zero telemetry or CLI coupling. Supports `F_2`, `F_p`, `Z`, `Z[1/2]`, and general `Q`.

#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::unnecessary_unwrap
)]

pub mod algebra;
pub mod backend;
pub mod basis_exchange;
pub mod bundle;
pub mod catalog_f2;
pub mod circuit;
pub mod cob_f2;
pub mod cob_q;
pub mod export_npy;
pub mod fast_hash;
pub mod flip_f2;
pub mod format;
pub mod import_json;
pub mod rank_lns_f2;
pub mod rng;
pub mod sat_lns;
pub mod sign_absorb_q;
pub mod simd;
pub mod synth_ambient;
pub mod synth_f2;
pub mod synth_q;
pub mod topology;
