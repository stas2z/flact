//! Cold-RAM MoE engine for `Qwen4-35B-A3B` (`H = 2048, I = 512, E = 256, Top-8`).
//!
//! Backends are selected once at the top of each public call:
//! - `Scalar`: portable fallback (always available; non-x86_64 uses this path).
//! - `Vex256`: 256-bit VEX AVX-VNNI (`AVX2 + FMA + AVX-VNNI`, forced VEX encoding).
//! - `Evex256`: 256-bit EVEX AVX512-VNNI (`AVX2 + FMA + AVX512F + AVX512VL + AVX512-VNNI`,
//!   independent of VEX AVX-VNNI, so Zen 4 works without `avxvnni`).
//! - `Evex512`: explicit opt-in 512-bit path (`AVX2 + FMA + AVX512F + AVX512BW +
//!   AVX512-VNNI`; no VL needed). Selected only via `FLACT_CPU_BACKEND=evex512` or the Rust API;
//!   `auto` always prefers `Evex256 -> Vex256 -> Scalar` even on full AVX-512 CPUs.
//!
//! Widths per backend:
//! - `Evex512`: gate/up dot = ZMM `vpdpbusd` (64 B/instr), down = 16 × f32 ZMM FMA,
//!   Stage 3 = 16 × f32 ZMM reduction and full-crossbar canonical unpermute.
//! - `Vex256`/`Evex256`: YMM dot/down and AVX2 Stage 3.
//! - Canonical input preparation (`permute_canon_to_p23_and_sum_avx2` /
//!   `permute_canon_to_q4_avx2`) remains AVX2 (with scalar fallback); weights stay zero-copy.
//!
//! Other properties:
//! - Zero-copy `.fqe` slice views (`Q2`: `794,624 B`, `Q3`: `794,624 + 401,408 B`, `Q4`: `1,581,056 B`)
//! - 64B-aligned `Qwen4QuantInputBatch` with compile-time `[u16; 2048]` permutation LUTs
//! - Exact IEEE-754 `f32` down-projection FMA (zero `i16` quantization error, `< 1e-4` vs scalar ref)
//! - Exact `silu(x)` by default (no hard ±10 clamp unless explicitly configured)
//! - Reusable zero-allocation `Qwen4CpuScratch` (plus thread-local scratch for the simple entry point)

use flact_core::q23::{cpu_slot_to_canon, LLOYD_Q3_I8, PROG_BASE2_I8};
#[cfg(target_arch = "x86_64")]
use flact_core::q23::{LLOYD_Q3_U8, PROG_BASE2_U8};
use flact_core::q4::{cpu_q4_slot_to_canon, LLOYD_Q4_I8};
#[cfg(target_arch = "x86_64")]
use flact_core::q4::LLOYD_Q4_U8;
use flact_engine::tier_dispatcher::CpuSpinPool;
use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(target_arch = "x86_64")]
use std::sync::OnceLock;

// =========================================================================
// Exact Qwen4-35B-A3B (`qwen4exp`) Architecture & `.fqe` Layout Constants
// =========================================================================

pub const Q4_HIDDEN: usize = 2048;
pub const Q4_MOE_INTER: usize = 512;
pub const Q4_NUM_EXPERTS: usize = 256;
pub const Q4_TOP_K: usize = 8;
pub const Q4_NUM_LAYERS: usize = 40;
pub const Q4_MTP_LAYER: usize = 40;
pub const Q4_VOCAB: usize = 248_320;
pub const Q4_SHORTLIST_K: usize = 16_384;
pub const Q4_MAX_BATCH: usize = 4;
/// Default 2D-35% active neuron budget (`512 * 0.3516 = 180`).
pub const Q4_DEFAULT_KEEP_K: usize = 180;

/// Exact `.fqe` expert header size (`4 × 512 × 4 B = 8,192 B` = 2 × 4 KiB pages).
pub const FQE_HDR_BYTES: usize = 8_192;
pub const FQE_BASE2_ROW_BYTES: usize = Q4_HIDDEN / 4; // 512 B (16 × 32B AVX2 loads)
pub const FQE_LSB1_ROW_BYTES: usize = Q4_HIDDEN / 8; // 256 B (16 × 16B SSE loads)
pub const FQE_Q4_ROW_BYTES: usize = Q4_HIDDEN / 2; // 1,024 B (32 × 32B AVX2 loads)

/// `Base-2b` record layout (`794,624 B` exact, 194 × 4 KiB pages).
pub const FQE_BASE2_GATE_OFF: usize = FQE_HDR_BYTES; // 8,192
pub const FQE_BASE2_NEURONS_OFF: usize = FQE_HDR_BYTES + Q4_MOE_INTER * FQE_BASE2_ROW_BYTES; // 270,336
pub const FQE_BASE2_NEURON_STRIDE: usize = 2 * FQE_BASE2_ROW_BYTES; // 1,024 (j << 10)
pub const FQE_BASE2_EXPERT_BYTES: usize =
    FQE_BASE2_NEURONS_OFF + Q4_MOE_INTER * FQE_BASE2_NEURON_STRIDE; // 794,624

/// `LSB-1b` refinement record layout (`401,408 B` exact, 98 × 4 KiB pages).
pub const FQE_LSB1_GATE_OFF: usize = FQE_HDR_BYTES; // 8,192
pub const FQE_LSB1_NEURONS_OFF: usize = FQE_HDR_BYTES + Q4_MOE_INTER * FQE_LSB1_ROW_BYTES; // 139,264
pub const FQE_LSB1_NEURON_STRIDE: usize = 2 * FQE_LSB1_ROW_BYTES; // 512 (j << 9)
pub const FQE_LSB1_EXPERT_BYTES: usize =
    FQE_LSB1_NEURONS_OFF + Q4_MOE_INTER * FQE_LSB1_NEURON_STRIDE; // 401,408

/// Combined `Q3` (`Base-2b + LSB-1b`) byte footprint per expert (`1,196,032 B` = `1.140625 MiB`).
pub const FQE_Q3_EXPERT_BYTES: usize = FQE_BASE2_EXPERT_BYTES + FQE_LSB1_EXPERT_BYTES; // 1,196,032

/// `Q4` record layout (`1,581,056 B` exact, 386 × 4 KiB pages).
pub const FQE_Q4_GATE_OFF: usize = FQE_HDR_BYTES; // 8,192
pub const FQE_Q4_NEURONS_OFF: usize = FQE_HDR_BYTES + Q4_MOE_INTER * FQE_Q4_ROW_BYTES; // 532,480
pub const FQE_Q4_NEURON_STRIDE: usize = 2 * FQE_Q4_ROW_BYTES; // 2,048 (j << 11)
pub const FQE_Q4_EXPERT_BYTES: usize = FQE_Q4_NEURONS_OFF + Q4_MOE_INTER * FQE_Q4_NEURON_STRIDE; // 1,581,056

const FQE_NUM_P23_G128: usize = Q4_HIDDEN / 128; // 16
const FQE_NUM_Q4_G64: usize = Q4_HIDDEN / 64; // 32

// =========================================================================
// CPU Cold-Path Backend Selection (Scalar / VEX-256 / EVEX-256)
// =========================================================================

/// CPU ISA features relevant for the Qwen4 cold-path backend selection.
///
/// `Vex256` requires `AVX2 + FMA + AVX-VNNI` (VEX-encoded `vpdpbusd`).
/// `Evex256` requires `AVX2 + FMA + AVX512F + AVX512VL + AVX512-VNNI` (EVEX-encoded
/// 256-bit `vpdpbusd`). EVEX-256 does NOT depend on VEX AVX-VNNI, so Zen 4 selects
/// it even when `avxvnni` is absent.
/// `Evex512` requires `AVX2 + FMA + AVX512F + AVX512BW + AVX512-VNNI` (no VL; explicit opt-in).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuIsaFeatures {
    pub avx2: bool,
    pub fma: bool,
    pub avx_vnni: bool,
    pub avx512f: bool,
    pub avx512bw: bool,
    pub avx512vl: bool,
    pub avx512_vnni: bool,
}

impl CpuIsaFeatures {
    /// Query the actual CPU once (cached for the process lifetime). All flags are false on non-x86_64.
    pub fn detect() -> Self {
        static CACHE: std::sync::OnceLock<CpuIsaFeatures> = std::sync::OnceLock::new();
        *CACHE.get_or_init(Self::detect_uncached)
    }

    fn detect_uncached() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                avx2: std::arch::is_x86_feature_detected!("avx2"),
                fma: std::arch::is_x86_feature_detected!("fma"),
                avx_vnni: std::arch::is_x86_feature_detected!("avxvnni"),
                avx512f: std::arch::is_x86_feature_detected!("avx512f"),
                avx512bw: std::arch::is_x86_feature_detected!("avx512bw"),
                avx512vl: std::arch::is_x86_feature_detected!("avx512vl"),
                avx512_vnni: std::arch::is_x86_feature_detected!("avx512vnni"),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self::default()
        }
    }
}

/// Selected SIMD backend for the Qwen4 cold path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuColdBackend {
    /// Portable scalar fallback (always supported).
    Scalar,
    /// 256-bit VEX AVX-VNNI (`vpdpbusd`, AVX2+FMA+AVX-VNNI).
    Vex256,
    /// 256-bit EVEX AVX512-VNNI+VL (`vpdpbusd`, AVX2+FMA+AVX512F+AVX512VL+AVX512-VNNI).
    Evex256,
    /// 512-bit EVEX AVX512-VNNI (`vpdpbusd zmm`, AVX2+FMA+AVX512F+AVX512BW+AVX512-VNNI; no VL required).
    /// Explicit opt-in only; auto policy never selects it.
    Evex512,
}

impl CpuColdBackend {
    /// Environment variable for forced backend selection (`scalar`, `vex256`, `evex256`, `evex512`, or `auto`).
    pub const ENV_VAR: &'static str = "FLACT_CPU_BACKEND";
    pub const ALL: [CpuColdBackend; 4] = [Self::Scalar, Self::Vex256, Self::Evex256, Self::Evex512];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Vex256 => "vex256",
            Self::Evex256 => "evex256",
            Self::Evex512 => "evex512",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "scalar" | "scalar-fallback" => Some(Self::Scalar),
            "vex256" | "vex" | "avx-vnni" | "avxvnni" => Some(Self::Vex256),
            "evex256" | "evex" | "avx512-vnni" | "avx512vnni" => Some(Self::Evex256),
            "evex512" | "evex-512" => Some(Self::Evex512),
            _ => None,
        }
    }

    /// Features missing for this backend under a synthetic/real feature snapshot.
    pub fn missing_features(self, features: CpuIsaFeatures) -> Vec<&'static str> {
        let mut missing = Vec::new();
        match self {
            Self::Scalar => {}
            Self::Vex256 => {
                if !features.avx2 { missing.push("avx2"); }
                if !features.fma { missing.push("fma"); }
                if !features.avx_vnni { missing.push("avxvnni"); }
            }
            Self::Evex256 => {
                if !features.avx2 { missing.push("avx2"); }
                if !features.fma { missing.push("fma"); }
                if !features.avx512f { missing.push("avx512f"); }
                if !features.avx512vl { missing.push("avx512vl"); }
                if !features.avx512_vnni { missing.push("avx512vnni"); }
            }
            Self::Evex512 => {
                if !features.avx2 { missing.push("avx2"); }
                if !features.fma { missing.push("fma"); }
                if !features.avx512f { missing.push("avx512f"); }
                if !features.avx512bw { missing.push("avx512bw"); }
                if !features.avx512_vnni { missing.push("avx512vnni"); }
            }
        }
        missing
    }

    pub fn supports(self, features: CpuIsaFeatures) -> bool {
        self.missing_features(features).is_empty()
    }

    /// Validate a forced backend against the actual/synthetic ISA flags.
    pub fn validate(self, features: CpuIsaFeatures) -> Result<(), String> {
        let missing = self.missing_features(features);
        if missing.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "backend {} requires missing CPU features: {}",
                self.name(),
                missing.join(", ")
            ))
        }
    }

    /// Select the best available backend independently for VEX-256 and EVEX-256.
    /// EVEX-256 is preferred when supported and does not depend on VEX AVX-VNNI.
    pub fn select(features: CpuIsaFeatures) -> Self {
        if Self::Evex256.supports(features) {
            Self::Evex256
        } else if Self::Vex256.supports(features) {
            Self::Vex256
        } else {
            Self::Scalar
        }
    }

    pub fn detect() -> Self {
        Self::select(CpuIsaFeatures::detect())
    }
}

/// Resolve the backend for a top-level call.
///
/// `FLACT_CPU_BACKEND=scalar|vex256|evex256|evex512` forces a backend (validated against the real CPU;
/// unsupported forced backends panic with the missing feature list). `auto`/unset selects
/// Evex256 > Vex256 > Scalar automatically; Evex512 is explicit opt-in only.
pub fn resolve_cpu_cold_backend() -> CpuColdBackend {
    let features = CpuIsaFeatures::detect();
    match std::env::var(CpuColdBackend::ENV_VAR) {
        Ok(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
                CpuColdBackend::select(features)
            } else {
                let backend = CpuColdBackend::from_name(trimmed).unwrap_or_else(|| {
                    panic!(
                        "invalid {}={:?} (expected scalar|vex256|evex256|evex512|auto)",
                        CpuColdBackend::ENV_VAR, trimmed
                    )
                });
                if let Err(e) = backend.validate(features) {
                    panic!("{}={} is not supported on this CPU: {}", CpuColdBackend::ENV_VAR, backend.name(), e);
                }
                backend
            }
        }
        Err(_) => CpuColdBackend::select(features),
    }
}

/// Precomputed `[u16; 2048]` LUT mapping CPU AVX2 `Prog2+1` (`Q2`/`Q3`) stream slot `pos`
/// to canonical WHT-rotated hidden index `0..2048`.
pub const P23_SLOT_TO_CANON: [u16; Q4_HIDDEN] = {
    let mut lut = [0u16; Q4_HIDDEN];
    let mut pos = 0;
    while pos < Q4_HIDDEN {
        lut[pos] = cpu_slot_to_canon(pos) as u16;
        pos += 1;
    }
    lut
};

/// Precomputed `[u16; 2048]` LUT mapping CPU AVX2 `Q4` even/odd nibble stream slot `pos`
/// to canonical WHT-rotated hidden index `0..2048`.
pub const Q4_SLOT_TO_CANON: [u16; Q4_HIDDEN] = {
    let mut lut = [0u16; Q4_HIDDEN];
    let mut pos = 0;
    while pos < Q4_HIDDEN {
        lut[pos] = cpu_q4_slot_to_canon(pos) as u16;
        pos += 1;
    }
    lut
};

/// Exact SiLU activation: `x / (1 + exp(-x))` (Qwen4 default — no hard clamp).
#[inline(always)]
pub fn silu_exact(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Exact SiLU with optional symmetric clamp `[-limit, +limit]`.
#[inline(always)]
pub fn silu_maybe_clamped(x: f32, limit: Option<f32>) -> f32 {
    let y = silu_exact(x);
    match limit {
        Some(lim) => y.clamp(-lim, lim),
        None => y,
    }
}

/// Execution configuration for the Qwen4 cold-RAM MoE engine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen4ColdConfig {
    /// Number of active neurons kept per expert (default `180` = 2D-35% of `512`).
    pub keep_k: usize,
    /// Optional symmetric clamp on `silu(gate)` (`None` = exact unclamped Qwen4 SiLU).
    pub swiglu_limit: Option<f32>,
}

impl Default for Qwen4ColdConfig {
    fn default() -> Self {
        Self {
            keep_k: Q4_DEFAULT_KEEP_K,
            swiglu_limit: None,
        }
    }
}

// =========================================================================
// 64B-Aligned Quantized Input Batch (`H = 2048, B = 1..=4`)
// =========================================================================

/// 64-byte aligned quantized input batch (`B = 1..=4`, `H = 2048`) pre-permuted via
/// `P23_SLOT_TO_CANON` and `Q4_SLOT_TO_CANON` for zero-shuffle AVX-VNNI / scalar dots.
#[repr(C, align(64))]
pub struct Qwen4QuantInputBatch {
    pub x_p23: [[i8; Q4_HIDDEN]; Q4_MAX_BATCH],
    pub x_q4: [[i8; Q4_HIDDEN]; Q4_MAX_BATCH],
    pub sum_x: [i32; Q4_MAX_BATCH],
    pub inv_sc: [f32; Q4_MAX_BATCH],
    pub batch: usize,
}

impl Default for Qwen4QuantInputBatch {
    fn default() -> Self {
        Self {
            x_p23: [[0; Q4_HIDDEN]; Q4_MAX_BATCH],
            x_q4: [[0; Q4_HIDDEN]; Q4_MAX_BATCH],
            sum_x: [0; Q4_MAX_BATCH],
            inv_sc: [0.0; Q4_MAX_BATCH],
            batch: 0,
        }
    }
}

impl Qwen4QuantInputBatch {
    /// Build from canonical symmetric-`i8` rotated activations `x_i8[batch][2048]` and `x_inv_sc[batch]`.
    pub fn from_canonical_i8(x_i8: &[[i8; Q4_HIDDEN]], x_inv_sc: &[f32]) -> Self {
        let mut out = Self::default();
        out.update_from_canonical_i8(x_i8, x_inv_sc);
        out
    }

    /// Zero-allocation in-place update from canonical `i8` activations (both P23 and Q4 streams).
    pub fn update_from_canonical_i8(&mut self, x_i8: &[[i8; Q4_HIDDEN]], x_inv_sc: &[f32]) {
        let batch = x_i8.len().min(x_inv_sc.len()).min(Q4_MAX_BATCH);
        self.batch = batch;
        #[cfg(target_arch = "x86_64")]
        if CpuIsaFeatures::detect().avx2 {
            for t in 0..batch {
                self.inv_sc[t] = x_inv_sc[t];
                unsafe {
                    self.sum_x[t] = permute_canon_to_p23_and_sum_avx2(
                        x_i8[t].as_ptr(),
                        self.x_p23[t].as_mut_ptr(),
                    );
                    permute_canon_to_q4_avx2(x_i8[t].as_ptr(), self.x_q4[t].as_mut_ptr());
                }
            }
            return;
        }
        for t in 0..batch {
            let canon = &x_i8[t];
            self.inv_sc[t] = x_inv_sc[t];
            let mut s = 0i32;
            for &q in canon.iter() {
                s += q as i32;
            }
            self.sum_x[t] = s;
            let dst_p23 = &mut self.x_p23[t];
            let dst_q4 = &mut self.x_q4[t];
            for pos in 0..Q4_HIDDEN {
                dst_p23[pos] = canon[P23_SLOT_TO_CANON[pos] as usize];
                dst_q4[pos] = canon[Q4_SLOT_TO_CANON[pos] as usize];
            }
        }
    }

    /// Faster Q2/Q3-only in-place update (skips `x_q4` permutation when all cold experts are Q3/Q2).
    pub fn update_p23_only_from_canonical_i8(&mut self, x_i8: &[[i8; Q4_HIDDEN]], x_inv_sc: &[f32]) {
        let batch = x_i8.len().min(x_inv_sc.len()).min(Q4_MAX_BATCH);
        self.batch = batch;
        #[cfg(target_arch = "x86_64")]
        if CpuIsaFeatures::detect().avx2 {
            for t in 0..batch {
                self.inv_sc[t] = x_inv_sc[t];
                unsafe {
                    self.sum_x[t] = permute_canon_to_p23_and_sum_avx2(
                        x_i8[t].as_ptr(),
                        self.x_p23[t].as_mut_ptr(),
                    );
                }
            }
            return;
        }
        for t in 0..batch {
            let canon = &x_i8[t];
            self.inv_sc[t] = x_inv_sc[t];
            let mut s = 0i32;
            for &q in canon.iter() {
                s += q as i32;
            }
            self.sum_x[t] = s;
            let dst_p23 = &mut self.x_p23[t];
            for pos in 0..Q4_HIDDEN {
                dst_p23[pos] = canon[P23_SLOT_TO_CANON[pos] as usize];
            }
        }
    }

    /// Quantize flat rotated `f32` activations `[batch * 2048]` into symmetric `i8` + pre-permuted streams.
    pub fn from_f32_batch(x_rot: &[f32], batch: usize) -> Self {
        let mut out = Self::default();
        out.update_from_f32_batch(x_rot, batch);
        out
    }

    /// Zero-allocation in-place quantization of flat rotated `f32` activations `[batch * 2048]`.
    pub fn update_from_f32_batch(&mut self, x_rot: &[f32], batch: usize) {
        let b = batch.min(Q4_MAX_BATCH);
        assert!(
            x_rot.len() >= b * Q4_HIDDEN,
            "x_rot too short for batch={b}: {} < {}",
            x_rot.len(),
            b * Q4_HIDDEN
        );
        let mut x_i8 = [[0i8; Q4_HIDDEN]; Q4_MAX_BATCH];
        let mut inv_sc = [0.0f32; Q4_MAX_BATCH];
        for t in 0..b {
            let row = &x_rot[t * Q4_HIDDEN..(t + 1) * Q4_HIDDEN];
            let mut max_abs = 0.0f32;
            for &v in row {
                max_abs = max_abs.max(v.abs());
            }
            let sc = if max_abs > 1e-12 {
                127.0 / max_abs
            } else {
                0.0
            };
            inv_sc[t] = if sc > 0.0 { 1.0 / sc } else { 0.0 };
            for i in 0..Q4_HIDDEN {
                x_i8[t][i] = (row[i] * sc).round().clamp(-127.0, 127.0) as i8;
            }
        }
        self.update_from_canonical_i8(&x_i8[..b], &inv_sc[..b]);
    }

    /// Convenience builder from slice of per-token `&[f32]` rows (`1..=4` rows of length `2048`).
    pub fn from_f32_rows(rows: &[&[f32]]) -> Self {
        let b = rows.len().min(Q4_MAX_BATCH);
        let mut flat = [0.0f32; Q4_MAX_BATCH * Q4_HIDDEN];
        for t in 0..b {
            assert_eq!(rows[t].len(), Q4_HIDDEN, "row {t} length must be {Q4_HIDDEN}");
            flat[t * Q4_HIDDEN..(t + 1) * Q4_HIDDEN].copy_from_slice(rows[t]);
        }
        Self::from_f32_batch(&flat[..b * Q4_HIDDEN], b)
    }

    #[inline(always)]
    pub fn batch(&self) -> usize {
        self.batch
    }
}

// =========================================================================
// Zero-Copy `.fqe` Cold Expert Slice Views (`Q2` / `Q3` / `Q4`)
// =========================================================================

#[inline(always)]
fn read_f32_le(bytes: &[u8], f32_idx: usize) -> f32 {
    let off = f32_idx * 4;
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

/// Zero-copy slice view over one `Qwen4-35B-A3B` `.fqe` cold RAM expert record.
#[derive(Clone, Copy, Debug)]
pub enum Qwen4ColdExpertView<'a> {
    /// Base-2b only (`>= 794,624 B`).
    Q2(&'a [u8]),
    /// Progressive 3-bit: `(Base-2b [>= 794,624 B], LSB-1b [>= 401,408 B])`.
    Q3(&'a [u8], &'a [u8]),
    /// Zero-LUT 4-bit Lloyd-Max (`>= 1,581,056 B`).
    Q4(&'a [u8]),
}

impl<'a> Qwen4ColdExpertView<'a> {
    /// Validate record byte lengths upfront before entering tight unsafe inner loops.
    #[inline]
    pub fn validate(&self) {
        match *self {
            Self::Q2(b2) => {
                assert!(
                    b2.len() >= FQE_BASE2_EXPERT_BYTES,
                    "Q2 .fqe slice too small: {} < {FQE_BASE2_EXPERT_BYTES}",
                    b2.len()
                );
            }
            Self::Q3(b2, l1) => {
                assert!(
                    b2.len() >= FQE_BASE2_EXPERT_BYTES,
                    "Q3 Base-2b .fqe slice too small: {} < {FQE_BASE2_EXPERT_BYTES}",
                    b2.len()
                );
                assert!(
                    l1.len() >= FQE_LSB1_EXPERT_BYTES,
                    "Q3 LSB-1b .fqe slice too small: {} < {FQE_LSB1_EXPERT_BYTES}",
                    l1.len()
                );
            }
            Self::Q4(q4) => {
                assert!(
                    q4.len() >= FQE_Q4_EXPERT_BYTES,
                    "Q4 .fqe slice too small: {} < {FQE_Q4_EXPERT_BYTES}",
                    q4.len()
                );
            }
        }
    }

    #[inline(always)]
    pub fn is_q4(&self) -> bool {
        matches!(self, Self::Q4(_))
    }

    #[inline(always)]
    pub fn imp_at(&self, j: usize) -> f32 {
        debug_assert!(j < Q4_MOE_INTER);
        match *self {
            Self::Q2(b2) | Self::Q3(b2, _) => read_f32_le(b2, j),
            Self::Q4(q4) => read_f32_le(q4, j),
        }
    }

    #[inline(always)]
    pub fn gate_scale_at(&self, j: usize) -> f32 {
        debug_assert!(j < Q4_MOE_INTER);
        match *self {
            Self::Q2(b2) => read_f32_le(b2, Q4_MOE_INTER + j),
            Self::Q3(_, l1) => read_f32_le(l1, j),
            Self::Q4(q4) => read_f32_le(q4, Q4_MOE_INTER + j),
        }
    }

    #[inline(always)]
    pub fn up_scale_at(&self, j: usize) -> f32 {
        debug_assert!(j < Q4_MOE_INTER);
        match *self {
            Self::Q2(b2) => read_f32_le(b2, 2 * Q4_MOE_INTER + j),
            Self::Q3(_, l1) => read_f32_le(l1, Q4_MOE_INTER + j),
            Self::Q4(q4) => read_f32_le(q4, 2 * Q4_MOE_INTER + j),
        }
    }

    #[inline(always)]
    pub fn dn_scale_at(&self, j: usize) -> f32 {
        debug_assert!(j < Q4_MOE_INTER);
        match *self {
            Self::Q2(b2) => read_f32_le(b2, 3 * Q4_MOE_INTER + j),
            Self::Q3(_, l1) => read_f32_le(l1, 2 * Q4_MOE_INTER + j),
            Self::Q4(q4) => read_f32_le(q4, 3 * Q4_MOE_INTER + j),
        }
    }

    #[inline(always)]
    pub fn base2_gate_row(b2: &'a [u8], j: usize) -> &'a [u8] {
        let off = FQE_BASE2_GATE_OFF + j * FQE_BASE2_ROW_BYTES;
        &b2[off..off + FQE_BASE2_ROW_BYTES]
    }

    #[inline(always)]
    pub fn base2_neuron(b2: &'a [u8], j: usize) -> (&'a [u8], &'a [u8]) {
        let off = FQE_BASE2_NEURONS_OFF + (j << 10);
        (
            &b2[off..off + FQE_BASE2_ROW_BYTES],
            &b2[off + FQE_BASE2_ROW_BYTES..off + FQE_BASE2_NEURON_STRIDE],
        )
    }

    #[inline(always)]
    pub fn lsb1_gate_row(l1: &'a [u8], j: usize) -> &'a [u8] {
        let off = FQE_LSB1_GATE_OFF + j * FQE_LSB1_ROW_BYTES;
        &l1[off..off + FQE_LSB1_ROW_BYTES]
    }

    #[inline(always)]
    pub fn lsb1_neuron(l1: &'a [u8], j: usize) -> (&'a [u8], &'a [u8]) {
        let off = FQE_LSB1_NEURONS_OFF + (j << 9);
        (
            &l1[off..off + FQE_LSB1_ROW_BYTES],
            &l1[off + FQE_LSB1_ROW_BYTES..off + FQE_LSB1_NEURON_STRIDE],
        )
    }

    #[inline(always)]
    pub fn q4_gate_row(q4: &'a [u8], j: usize) -> &'a [u8] {
        let off = FQE_Q4_GATE_OFF + j * FQE_Q4_ROW_BYTES;
        &q4[off..off + FQE_Q4_ROW_BYTES]
    }

    #[inline(always)]
    pub fn q4_neuron(q4: &'a [u8], j: usize) -> (&'a [u8], &'a [u8]) {
        let off = FQE_Q4_NEURONS_OFF + (j << 11);
        (
            &q4[off..off + FQE_Q4_ROW_BYTES],
            &q4[off + FQE_Q4_ROW_BYTES..off + FQE_Q4_NEURON_STRIDE],
        )
    }
}

// =========================================================================
// Exact `.fqe` Record Packers (`Base-2b`, `LSB-1b`, `Q4`)
// =========================================================================

fn write_f32_le_slice(dst: &mut [u8], src: &[f32]) {
    assert_eq!(dst.len(), src.len() * 4);
    for (i, &v) in src.iter().enumerate() {
        dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
}

/// Pack a `Qwen4-35B-A3B` `Base-2b` expert record (`794,624 B` exact `.fqe` layout).
pub fn pack_fqe_base2(
    imp: &[f32],
    gate_sc2: &[f32],
    up_sc2: &[f32],
    dn_sc2: &[f32],
    gate_base2: &[u8],
    up_base2: &[u8],
    dn_base2: &[u8],
) -> Vec<u8> {
    assert_eq!(imp.len(), Q4_MOE_INTER);
    assert_eq!(gate_sc2.len(), Q4_MOE_INTER);
    assert_eq!(up_sc2.len(), Q4_MOE_INTER);
    assert_eq!(dn_sc2.len(), Q4_MOE_INTER);
    assert_eq!(gate_base2.len(), Q4_MOE_INTER * FQE_BASE2_ROW_BYTES);
    assert_eq!(up_base2.len(), Q4_MOE_INTER * FQE_BASE2_ROW_BYTES);
    assert_eq!(dn_base2.len(), Q4_MOE_INTER * FQE_BASE2_ROW_BYTES);

    let mut buf = vec![0u8; FQE_BASE2_EXPERT_BYTES];
    write_f32_le_slice(&mut buf[0..2048], imp);
    write_f32_le_slice(&mut buf[2048..4096], gate_sc2);
    write_f32_le_slice(&mut buf[4096..6144], up_sc2);
    write_f32_le_slice(&mut buf[6144..8192], dn_sc2);
    buf[FQE_BASE2_GATE_OFF..FQE_BASE2_NEURONS_OFF].copy_from_slice(gate_base2);
    for j in 0..Q4_MOE_INTER {
        let dst_off = FQE_BASE2_NEURONS_OFF + (j << 10);
        let src_off = j * FQE_BASE2_ROW_BYTES;
        buf[dst_off..dst_off + FQE_BASE2_ROW_BYTES]
            .copy_from_slice(&up_base2[src_off..src_off + FQE_BASE2_ROW_BYTES]);
        buf[dst_off + FQE_BASE2_ROW_BYTES..dst_off + FQE_BASE2_NEURON_STRIDE]
            .copy_from_slice(&dn_base2[src_off..src_off + FQE_BASE2_ROW_BYTES]);
    }
    buf
}

/// Pack a `Qwen4-35B-A3B` `LSB-1b` refinement expert record (`401,408 B` exact `.fqe` layout).
pub fn pack_fqe_lsb1(
    gate_sc3: &[f32],
    up_sc3: &[f32],
    dn_sc3: &[f32],
    gate_lsb1: &[u8],
    up_lsb1: &[u8],
    dn_lsb1: &[u8],
) -> Vec<u8> {
    assert_eq!(gate_sc3.len(), Q4_MOE_INTER);
    assert_eq!(up_sc3.len(), Q4_MOE_INTER);
    assert_eq!(dn_sc3.len(), Q4_MOE_INTER);
    assert_eq!(gate_lsb1.len(), Q4_MOE_INTER * FQE_LSB1_ROW_BYTES);
    assert_eq!(up_lsb1.len(), Q4_MOE_INTER * FQE_LSB1_ROW_BYTES);
    assert_eq!(dn_lsb1.len(), Q4_MOE_INTER * FQE_LSB1_ROW_BYTES);

    let mut buf = vec![0u8; FQE_LSB1_EXPERT_BYTES];
    write_f32_le_slice(&mut buf[0..2048], gate_sc3);
    write_f32_le_slice(&mut buf[2048..4096], up_sc3);
    write_f32_le_slice(&mut buf[4096..6144], dn_sc3);
    // [6144..8192) is zero pad[512]
    buf[FQE_LSB1_GATE_OFF..FQE_LSB1_NEURONS_OFF].copy_from_slice(gate_lsb1);
    for j in 0..Q4_MOE_INTER {
        let dst_off = FQE_LSB1_NEURONS_OFF + (j << 9);
        let src_off = j * FQE_LSB1_ROW_BYTES;
        buf[dst_off..dst_off + FQE_LSB1_ROW_BYTES]
            .copy_from_slice(&up_lsb1[src_off..src_off + FQE_LSB1_ROW_BYTES]);
        buf[dst_off + FQE_LSB1_ROW_BYTES..dst_off + FQE_LSB1_NEURON_STRIDE]
            .copy_from_slice(&dn_lsb1[src_off..src_off + FQE_LSB1_ROW_BYTES]);
    }
    buf
}

/// Pack a `Qwen4-35B-A3B` `Q4` expert record (`1,581,056 B` exact `.fqe` layout).
pub fn pack_fqe_q4(
    imp: &[f32],
    gate_sc4: &[f32],
    up_sc4: &[f32],
    dn_sc4: &[f32],
    gate_q4: &[u8],
    up_q4: &[u8],
    dn_q4: &[u8],
) -> Vec<u8> {
    assert_eq!(imp.len(), Q4_MOE_INTER);
    assert_eq!(gate_sc4.len(), Q4_MOE_INTER);
    assert_eq!(up_sc4.len(), Q4_MOE_INTER);
    assert_eq!(dn_sc4.len(), Q4_MOE_INTER);
    assert_eq!(gate_q4.len(), Q4_MOE_INTER * FQE_Q4_ROW_BYTES);
    assert_eq!(up_q4.len(), Q4_MOE_INTER * FQE_Q4_ROW_BYTES);
    assert_eq!(dn_q4.len(), Q4_MOE_INTER * FQE_Q4_ROW_BYTES);

    let mut buf = vec![0u8; FQE_Q4_EXPERT_BYTES];
    write_f32_le_slice(&mut buf[0..2048], imp);
    write_f32_le_slice(&mut buf[2048..4096], gate_sc4);
    write_f32_le_slice(&mut buf[4096..6144], up_sc4);
    write_f32_le_slice(&mut buf[6144..8192], dn_sc4);
    buf[FQE_Q4_GATE_OFF..FQE_Q4_NEURONS_OFF].copy_from_slice(gate_q4);
    for j in 0..Q4_MOE_INTER {
        let dst_off = FQE_Q4_NEURONS_OFF + (j << 11);
        let src_off = j * FQE_Q4_ROW_BYTES;
        buf[dst_off..dst_off + FQE_Q4_ROW_BYTES]
            .copy_from_slice(&up_q4[src_off..src_off + FQE_Q4_ROW_BYTES]);
        buf[dst_off + FQE_Q4_ROW_BYTES..dst_off + FQE_Q4_NEURON_STRIDE]
            .copy_from_slice(&dn_q4[src_off..src_off + FQE_Q4_ROW_BYTES]);
    }
    buf
}

// =========================================================================
// Reusable Zero-Allocation CPU Scratchpad (`Qwen4CpuScratch`)
// =========================================================================

/// Reusable dynamically-sized scratchpad for zero-allocation Qwen4 cold-RAM MoE execution.
pub struct Qwen4CpuScratch {
    active_idx: Vec<usize>,
    tok_lists: Vec<[usize; Q4_MAX_BATCH]>,
    tok_lens: Vec<usize>,
    gate_silu: Vec<f32>,
    scores: Vec<(f32, u16)>,
    tasks: Vec<(u16, u16)>,
    partials_p23: Vec<f32>,
    partials_q4: Vec<f32>,
}

impl Qwen4CpuScratch {
    pub fn new() -> Self {
        Self {
            active_idx: Vec::with_capacity(16),
            tok_lists: Vec::with_capacity(16),
            tok_lens: Vec::with_capacity(16),
            gate_silu: vec![0.0; 8 * Q4_MAX_BATCH * Q4_MOE_INTER],
            scores: vec![(0.0, 0); 8 * Q4_MOE_INTER],
            tasks: vec![(0, 0); 8 * Q4_MOE_INTER],
            partials_p23: vec![0.0; 16 * Q4_MAX_BATCH * Q4_HIDDEN],
            partials_q4: vec![0.0; 16 * Q4_MAX_BATCH * Q4_HIDDEN],
        }
    }

    fn ensure_capacity(
        &mut self,
        n_exp: usize,
        batch: usize,
        nt: usize,
        need_p23: bool,
        need_q4: bool,
    ) {
        let need_g = n_exp * batch * Q4_MOE_INTER;
        if self.gate_silu.len() < need_g {
            self.gate_silu.resize(need_g, 0.0);
        }
        let need_s = n_exp * Q4_MOE_INTER;
        if self.scores.len() < need_s {
            self.scores.resize(need_s, (0.0, 0));
        }
        if self.tasks.len() < need_s {
            self.tasks.resize(need_s, (0, 0));
        }
        self.ensure_capacity_dense(batch, nt, need_p23, need_q4);
    }

    fn ensure_capacity_dense(
        &mut self,
        batch: usize,
        nt: usize,
        need_p23: bool,
        need_q4: bool,
    ) {
        let need_p = nt * batch * Q4_HIDDEN;
        if need_p23 && self.partials_p23.len() < need_p {
            self.partials_p23.resize(need_p, 0.0);
        }
        if need_q4 && self.partials_q4.len() < need_p {
            self.partials_q4.resize(need_p, 0.0);
        }
    }
}

impl Default for Qwen4CpuScratch {
    fn default() -> Self {
        Self::new()
    }
}

thread_local! {
    static QWEN4_TLS_SCRATCH: RefCell<Qwen4CpuScratch> = RefCell::new(Qwen4CpuScratch::new());
}

// =========================================================================
// x86_64 VEX AVX-VNNI (`{vex} vpdpbusd`) + Exact F32 FMA Kernels (`H = 2048`)
// =========================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn permute_canon_to_p23_and_sum_avx2(src: *const i8, dst: *mut i8) -> i32 {
    use std::arch::x86_64::*;

    // Within each 16B canonical block, cpu_slot_to_canon selects:
    //   plane 0: [0, 2, 8, 10], plane 1: [4, 6, 12, 14],
    //   plane 2: [1, 3, 9, 11], plane 3: [5, 7, 13, 15].
    let shuf = _mm256_setr_epi8(
        0, 2, 8, 10, 4, 6, 12, 14, 1, 3, 9, 11, 5, 7, 13, 15,
        0, 2, 8, 10, 4, 6, 12, 14, 1, 3, 9, 11, 5, 7, 13, 15,
    );
    let sign_flip = _mm256_set1_epi8(-128i8);
    let zero = _mm256_setzero_si256();
    let mut sum_acc = _mm256_setzero_si256();

    let mut off = 0usize;
    while off < Q4_HIDDEN {
        let base = src.add(off);
        // Pair sub-blocks (k=0,4), (k=1,5), (k=2,6), (k=3,7) across the two 128-bit lanes
        // so a single in-lane 4x4 u32 transpose produces contiguous 32B planes!
        let v0 = _mm256_set_m128i(
            _mm_loadu_si128(base.add(64) as *const __m128i),
            _mm_loadu_si128(base as *const __m128i),
        );
        let v1 = _mm256_set_m128i(
            _mm_loadu_si128(base.add(80) as *const __m128i),
            _mm_loadu_si128(base.add(16) as *const __m128i),
        );
        let v2 = _mm256_set_m128i(
            _mm_loadu_si128(base.add(96) as *const __m128i),
            _mm_loadu_si128(base.add(32) as *const __m128i),
        );
        let v3 = _mm256_set_m128i(
            _mm_loadu_si128(base.add(112) as *const __m128i),
            _mm_loadu_si128(base.add(48) as *const __m128i),
        );

        sum_acc = _mm256_add_epi64(
            sum_acc,
            _mm256_sad_epu8(_mm256_xor_si256(v0, sign_flip), zero),
        );
        sum_acc = _mm256_add_epi64(
            sum_acc,
            _mm256_sad_epu8(_mm256_xor_si256(v1, sign_flip), zero),
        );
        sum_acc = _mm256_add_epi64(
            sum_acc,
            _mm256_sad_epu8(_mm256_xor_si256(v2, sign_flip), zero),
        );
        sum_acc = _mm256_add_epi64(
            sum_acc,
            _mm256_sad_epu8(_mm256_xor_si256(v3, sign_flip), zero),
        );

        let s0 = _mm256_shuffle_epi8(v0, shuf);
        let s1 = _mm256_shuffle_epi8(v1, shuf);
        let s2 = _mm256_shuffle_epi8(v2, shuf);
        let s3 = _mm256_shuffle_epi8(v3, shuf);

        let t0 = _mm256_unpacklo_epi32(s0, s1);
        let t1 = _mm256_unpackhi_epi32(s0, s1);
        let t2 = _mm256_unpacklo_epi32(s2, s3);
        let t3 = _mm256_unpackhi_epi32(s2, s3);

        let p0 = _mm256_unpacklo_epi64(t0, t2);
        let p1 = _mm256_unpackhi_epi64(t0, t2);
        let p2 = _mm256_unpacklo_epi64(t1, t3);
        let p3 = _mm256_unpackhi_epi64(t1, t3);

        let out = dst.add(off);
        _mm256_store_si256(out as *mut __m256i, p0);
        _mm256_store_si256(out.add(32) as *mut __m256i, p1);
        _mm256_store_si256(out.add(64) as *mut __m256i, p2);
        _mm256_store_si256(out.add(96) as *mut __m256i, p3);
        off += 128;
    }

    let lo128 = _mm256_castsi256_si128(sum_acc);
    let hi128 = _mm256_extracti128_si256(sum_acc, 1);
    let s2 = _mm_add_epi64(lo128, hi128);
    let s1 = _mm_add_epi64(s2, _mm_srli_si128(s2, 8));
    let total_u64 = _mm_cvtsi128_si64(s1);
    (total_u64 - (128i64 * Q4_HIDDEN as i64)) as i32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn permute_canon_to_q4_avx2(src: *const i8, dst: *mut i8) {
    use std::arch::x86_64::*;

    // Within each 64B group, plane 0 = even bytes, plane 1 = odd bytes.
    let shuf_eo = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
    );
    let mut off = 0usize;
    while off < Q4_HIDDEN {
        let base = src.add(off);
        let s0 = _mm256_shuffle_epi8(_mm256_loadu_si256(base as *const __m256i), shuf_eo);
        let s1 = _mm256_shuffle_epi8(_mm256_loadu_si256(base.add(32) as *const __m256i), shuf_eo);
        let a = _mm256_permute2x128_si256(s0, s1, 0x20);
        let b = _mm256_permute2x128_si256(s0, s1, 0x31);
        let even = _mm256_unpacklo_epi64(a, b);
        let odd = _mm256_unpackhi_epi64(a, b);
        let out = dst.add(off);
        _mm256_store_si256(out as *mut __m256i, even);
        _mm256_store_si256(out.add(32) as *mut __m256i, odd);
        off += 64;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn stage3_reduce_unpermute_p23_avx2(
    partials: &[f32],
    nt: usize,
    batch: usize,
    y_rot_out: &mut [f32],
) {
    use std::arch::x86_64::*;

    let stride_y = batch * Q4_HIDDEN;
    let p_base = partials.as_ptr();
    let y_base = y_rot_out.as_mut_ptr();

    for t in 0..batch {
        let tok_off = t * Q4_HIDDEN;
        let dst_tok = y_base.add(tok_off);
        for g in 0..FQE_NUM_P23_G128 {
            let g_off = tok_off + g * 128;
            let dst_g = dst_tok.add(g * 128);
            // Process 2 sub-blocks (32 canonical floats = 8 floats × 4 planes) per iteration.
            for pair in 0..4usize {
                let off0 = g_off + pair * 8;
                let mut p0 = _mm256_loadu_ps(p_base.add(off0));
                let mut p1 = _mm256_loadu_ps(p_base.add(off0 + 32));
                let mut p2 = _mm256_loadu_ps(p_base.add(off0 + 64));
                let mut p3 = _mm256_loadu_ps(p_base.add(off0 + 96));
                for tid in 1..nt {
                    let tb = p_base.add(tid * stride_y + off0);
                    p0 = _mm256_add_ps(p0, _mm256_loadu_ps(tb));
                    p1 = _mm256_add_ps(p1, _mm256_loadu_ps(tb.add(32)));
                    p2 = _mm256_add_ps(p2, _mm256_loadu_ps(tb.add(64)));
                    p3 = _mm256_add_ps(p3, _mm256_loadu_ps(tb.add(96)));
                }
                let u0 = _mm256_unpacklo_ps(p0, p2);
                let u1 = _mm256_unpacklo_ps(p1, p3);
                let u2 = _mm256_unpackhi_ps(p0, p2);
                let u3 = _mm256_unpackhi_ps(p1, p3);

                let c0 = _mm256_permute2f128_ps(u0, u1, 0x20);
                let c1 = _mm256_permute2f128_ps(u2, u3, 0x20);
                let c2 = _mm256_permute2f128_ps(u0, u1, 0x31);
                let c3 = _mm256_permute2f128_ps(u2, u3, 0x31);

                let d = dst_g.add(pair * 32);
                _mm256_storeu_ps(d, _mm256_add_ps(_mm256_loadu_ps(d), c0));
                _mm256_storeu_ps(d.add(8), _mm256_add_ps(_mm256_loadu_ps(d.add(8)), c1));
                _mm256_storeu_ps(d.add(16), _mm256_add_ps(_mm256_loadu_ps(d.add(16)), c2));
                _mm256_storeu_ps(d.add(24), _mm256_add_ps(_mm256_loadu_ps(d.add(24)), c3));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn stage3_reduce_unpermute_q4_avx2(
    partials: &[f32],
    nt: usize,
    batch: usize,
    y_rot_out: &mut [f32],
) {
    use std::arch::x86_64::*;

    let stride_y = batch * Q4_HIDDEN;
    let p_base = partials.as_ptr();
    let y_base = y_rot_out.as_mut_ptr();

    for t in 0..batch {
        let tok_off = t * Q4_HIDDEN;
        let dst_tok = y_base.add(tok_off);
        for g in 0..FQE_NUM_Q4_G64 {
            let g_off = tok_off + g * 64;
            let dst_g = dst_tok.add(g * 64);
            for sub in 0..4usize {
                let off0 = g_off + sub * 8;
                let mut even = _mm256_loadu_ps(p_base.add(off0));
                let mut odd = _mm256_loadu_ps(p_base.add(off0 + 32));
                for tid in 1..nt {
                    let tb = p_base.add(tid * stride_y + off0);
                    even = _mm256_add_ps(even, _mm256_loadu_ps(tb));
                    odd = _mm256_add_ps(odd, _mm256_loadu_ps(tb.add(32)));
                }
                let u0 = _mm256_unpacklo_ps(even, odd);
                let u1 = _mm256_unpackhi_ps(even, odd);
                let c0 = _mm256_permute2f128_ps(u0, u1, 0x20);
                let c1 = _mm256_permute2f128_ps(u0, u1, 0x31);
                let d = dst_g.add(sub * 16);
                _mm256_storeu_ps(d, _mm256_add_ps(_mm256_loadu_ps(d), c0));
                _mm256_storeu_ps(d.add(8), _mm256_add_ps(_mm256_loadu_ps(d.add(8)), c1));
            }
        }
    }
}

/// ZMM (AVX512F) Stage 3: sum per-thread P23 partials in `tid = 0,1,...` order and unpermute
/// CPU slot layout to canonical WHT-rotated output. Loads/stores are unaligned because partials
/// and the caller's output slice are `Vec<f32>`/user slices.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn stage3_reduce_unpermute_p23_evex512(
    partials: &[f32],
    nt: usize,
    batch: usize,
    y_rot_out: &mut [f32],
) {
    use std::arch::x86_64::*;

    let stride_y = batch * Q4_HIDDEN;
    let p_base = partials.as_ptr();
    let y_base = y_rot_out.as_mut_ptr();

    // vpermt2ps indices for 16-slot (4-k) blocks within a 32-slot plane pair.
    let idx_xy = _mm512_setr_epi32(
        0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23,
    );
    macro_rules! idx_ac {
        ($base:expr) => {
            _mm512_setr_epi32(
                $base, 16 + $base, $base + 1, 17 + $base,
                $base + 2, 18 + $base, $base + 3, 19 + $base,
                0, 0, 0, 0, 0, 0, 0, 0,
            )
        };
    }
    let idx_ac0 = idx_ac!(0);
    let idx_ac1 = idx_ac!(4);
    let idx_ac2 = idx_ac!(8);
    let idx_ac3 = idx_ac!(12);

    macro_rules! reduce16 {
        ($off:expr) => {{
            let mut v = _mm512_loadu_ps(p_base.add($off));
            for tid in 1..nt {
                v = _mm512_add_ps(v, _mm512_loadu_ps(p_base.add(tid * stride_y + $off)));
            }
            v
        }};
    }

    for t in 0..batch {
        let tok_off = t * Q4_HIDDEN;
        let dst_tok = y_base.add(tok_off);
        for g in 0..FQE_NUM_P23_G128 {
            let g_off = tok_off + g * 128;
            let dst_g = dst_tok.add(g * 128);
            for sub in 0..2usize {
                let slot_base = g_off + sub * 16;
                let p0 = reduce16!(slot_base);
                let p1 = reduce16!(slot_base + 32);
                let p2 = reduce16!(slot_base + 64);
                let p3 = reduce16!(slot_base + 96);

                macro_rules! emit_k {
                    ($kk:expr, $idx_ac:expr) => {{
                        let x = _mm512_permutex2var_ps(p0, $idx_ac, p2);
                        let yv = _mm512_permutex2var_ps(p1, $idx_ac, p3);
                        let c = _mm512_permutex2var_ps(x, idx_xy, yv);
                        let d = dst_g.add((sub * 4 + $kk) * 16);
                        _mm512_storeu_ps(d, _mm512_add_ps(_mm512_loadu_ps(d), c));
                    }};
                }
                emit_k!(0, idx_ac0);
                emit_k!(1, idx_ac1);
                emit_k!(2, idx_ac2);
                emit_k!(3, idx_ac3);
            }
        }
    }
}

/// ZMM (AVX512F) Stage 3 for Q4: sum per-thread partials in `tid` order, interleave even/odd
/// nibble planes (crossing 3->4, 7->8 and 15->16 boundaries via full 512-bit permutes), and add
/// into the caller's unaligned output.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn stage3_reduce_unpermute_q4_evex512(
    partials: &[f32],
    nt: usize,
    batch: usize,
    y_rot_out: &mut [f32],
) {
    use std::arch::x86_64::*;

    let stride_y = batch * Q4_HIDDEN;
    let p_base = partials.as_ptr();
    let y_base = y_rot_out.as_mut_ptr();

    let idx_lo = _mm512_setr_epi32(
        0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23,
    );
    let idx_hi = _mm512_setr_epi32(
        8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31,
    );

    for t in 0..batch {
        let tok_off = t * Q4_HIDDEN;
        let dst_tok = y_base.add(tok_off);
        for g in 0..FQE_NUM_Q4_G64 {
            let g_off = tok_off + g * 64;
            let dst_g = dst_tok.add(g * 64);
            for sub in 0..2usize {
                let off = g_off + sub * 16;
                let mut even = _mm512_loadu_ps(p_base.add(off));
                let mut odd = _mm512_loadu_ps(p_base.add(off + 32));
                for tid in 1..nt {
                    let tb = p_base.add(tid * stride_y + off);
                    even = _mm512_add_ps(even, _mm512_loadu_ps(tb));
                    odd = _mm512_add_ps(odd, _mm512_loadu_ps(tb.add(32)));
                }
                let c0 = _mm512_permutex2var_ps(even, idx_lo, odd);
                let c1 = _mm512_permutex2var_ps(even, idx_hi, odd);
                let d = dst_g.add(sub * 32);
                _mm512_storeu_ps(d, _mm512_add_ps(_mm512_loadu_ps(d), c0));
                _mm512_storeu_ps(d.add(16), _mm512_add_ps(_mm512_loadu_ps(d.add(16)), c1));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
#[inline]
unsafe fn dpbusd_vex(
    mut acc: std::arch::x86_64::__m256i,
    a_u8: std::arch::x86_64::__m256i,
    b_i8: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    // Force VEX-encoded AVX-VNNI (`c4 ...`) so generic x86-64 builds NEVER emit EVEX AVX-512VNNI (`62 ...`)
    // on Raptor Lake `i7-13620H` (which lacks AVX-512!).
    core::arch::asm!(
        "{{vex}} vpdpbusd {acc}, {a}, {b}",
        acc = inout(ymm_reg) acc,
        a = in(ymm_reg) a_u8,
        b = in(ymm_reg) b_i8,
        options(pure, nomem, nostack),
    );
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512vnni")]
#[inline]
unsafe fn dpbusd_evex256(
    mut acc: std::arch::x86_64::__m256i,
    a_u8: std::arch::x86_64::__m256i,
    b_i8: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    // EVEX-encoded 256-bit AVX512-VNNI `vpdpbusd ymm` (VPDPBUSD with VL), requires AVX512F+VL+VNNI.
    acc = core::arch::x86_64::_mm256_dpbusd_epi32(acc, a_u8, b_i8);
    acc
}


#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum32(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let s4 = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    let s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
    let s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
    _mm_cvtsi128_si32(s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn expand_lsb16_to_32(l_ptr: *const u8) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    // Single port-5 vpmovzxwd + two port-0/1 shifts (down from 3 port-5 ops!).
    let r_lo = _mm256_cvtepu16_epi32(_mm_loadu_si128(l_ptr as *const __m128i));
    let r_hi = _mm256_slli_epi32(_mm256_srli_epi16(r_lo, 2), 16);
    _mm256_or_si256(r_lo, r_hi)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn prefetch_dist() -> usize {
    static DIST: OnceLock<usize> = OnceLock::new();
    *DIST.get_or_init(|| {
        std::env::var("FLACT_PREFETCH")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            // Default 0: Golden Cove's hardware L2 streamer prefetcher outperforms software prefetch
            // by ~6-8% across 6T-12T on sequential dense/sparse streams without polluting fill buffers.
            .unwrap_or(0)
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn prefetch_range_128(ptr: *const u8, bytes: usize) {
    use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T1};
    // Prefetch into L2 (_MM_HINT_T1) so streaming weights never evict hot x_p23/local_p23 from 48 KiB L1d!
    let mut off = 0usize;
    while off < bytes {
        _mm_prefetch(ptr.add(off) as *const i8, _MM_HINT_T1);
        off += 128;
    }
}

/// Const-specialized VEX AVX-VNNI dot product for `Q2` / `Q3` (`H = 2048`, 16 iterations).
/// Eliminates inner-loop token branches, reduces shift count by 3x (`lut` + `lut_even`), and uses
/// multiple independent VNNI accumulators for `NT = 1..=2` to hide 5-cycle `vpdpbusd` latency!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_p23_vnni_nt<const Q3: bool, const NT: usize>(
    b_ptr: *const u8,
    l_ptr: *const u8,
    sc: f32,
    xq: &Qwen4QuantInputBatch,
    toks: &[usize],
) -> [f32; Q4_MAX_BATCH] {
    use flact_core::q23::{LLOYD_Q3_U8_BIAS, PROG_BASE2_U8_BIAS};
    use std::arch::x86_64::*;

    let lut = if Q3 {
        _mm256_setr_epi8(
            0, 7, 12, 16, 20, 24, 29, 36, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 7, 12, 16, 20, 24, 29, 36, 0, 0, 0, 0, 0, 0, 0, 0,
        )
    } else {
        _mm256_setr_epi8(
            0, 9, 17, 26, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 9, 17, 26, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        )
    };
    let lut_alt = if Q3 {
        // Even-indexed 3-bit LUT for zero-shift planes 1 & 3: idx = (b & 0x0C) | (r & 0x02)
        _mm256_setr_epi8(
            0, 0, 7, 0, 12, 0, 16, 0, 20, 0, 24, 0, 29, 0, 36, 0,
            0, 0, 7, 0, 12, 0, 16, 0, 20, 0, 24, 0, 29, 0, 36, 0,
        )
    } else {
        // Shifted-by-2 2-bit LUT for zero-shift planes 1 & 3: idx = b & 0x0C
        _mm256_setr_epi8(
            0, 0, 0, 0, 9, 0, 0, 0, 17, 0, 0, 0, 26, 0, 0, 0,
            0, 0, 0, 0, 9, 0, 0, 0, 17, 0, 0, 0, 26, 0, 0, 0,
        )
    };
    let mask3 = _mm256_set1_epi8(0x03);
    let mask6 = _mm256_set1_epi8(0x06);
    let mask1 = _mm256_set1_epi8(0x01);
    let maskc = _mm256_set1_epi8(0x0C);
    let mask2 = _mm256_set1_epi8(0x02);

    let t0 = toks[0];
    let t1 = if NT >= 2 { toks[1] } else { 0 };
    let t2 = if NT >= 3 { toks[2] } else { 0 };
    let t3 = if NT >= 4 { toks[3] } else { 0 };

    let xp0 = xq.x_p23[t0].as_ptr();
    let xp1 = xq.x_p23[t1].as_ptr();
    let xp2 = xq.x_p23[t2].as_ptr();
    let xp3 = xq.x_p23[t3].as_ptr();

    let mut a0 = _mm256_setzero_si256();
    let mut a1 = _mm256_setzero_si256();
    let mut a2 = _mm256_setzero_si256();
    let mut a3 = _mm256_setzero_si256();

    let mut off = 0usize;
    while off < FQE_BASE2_ROW_BYTES {
        let b = _mm256_loadu_si256(b_ptr.add(off) as *const __m256i);
        let (w0, w1, w2, w3) = if Q3 {
            let r = expand_lsb16_to_32(l_ptr.add(off >> 1));
            let c0 = _mm256_or_si256(
                _mm256_and_si256(_mm256_add_epi8(b, b), mask6),
                _mm256_and_si256(r, mask1),
            );
            let c1 = _mm256_or_si256(_mm256_and_si256(b, maskc), _mm256_and_si256(r, mask2));
            let b_hi = _mm256_srli_epi16(b, 4);
            let r_hi = _mm256_srli_epi16(r, 4);
            let c2 = _mm256_or_si256(
                _mm256_and_si256(_mm256_add_epi8(b_hi, b_hi), mask6),
                _mm256_and_si256(r_hi, mask1),
            );
            let c3 = _mm256_or_si256(
                _mm256_and_si256(b_hi, maskc),
                _mm256_and_si256(r_hi, mask2),
            );
            (
                _mm256_shuffle_epi8(lut, c0),
                _mm256_shuffle_epi8(lut_alt, c1),
                _mm256_shuffle_epi8(lut, c2),
                _mm256_shuffle_epi8(lut_alt, c3),
            )
        } else {
            let b_hi = _mm256_srli_epi16(b, 4);
            (
                _mm256_shuffle_epi8(lut, _mm256_and_si256(b, mask3)),
                _mm256_shuffle_epi8(lut_alt, _mm256_and_si256(b, maskc)),
                _mm256_shuffle_epi8(lut, _mm256_and_si256(b_hi, mask3)),
                _mm256_shuffle_epi8(lut_alt, _mm256_and_si256(b_hi, maskc)),
            )
        };

        let xbase = off * 4;
        if NT == 1 {
            // 4 independent VNNI chains completely break 5-cycle vpdpbusd latency!
            a0 = dpbusd_vex(a0, w0, _mm256_load_si256(xp0.add(xbase) as *const __m256i));
            a1 = dpbusd_vex(a1, w1, _mm256_load_si256(xp0.add(xbase + 32) as *const __m256i));
            a2 = dpbusd_vex(a2, w2, _mm256_load_si256(xp0.add(xbase + 64) as *const __m256i));
            a3 = dpbusd_vex(a3, w3, _mm256_load_si256(xp0.add(xbase + 96) as *const __m256i));
        } else if NT == 2 {
            // 2 accumulators per token (a0+a2 for tok0, a1+a3 for tok1)!
            a0 = dpbusd_vex(a0, w0, _mm256_load_si256(xp0.add(xbase) as *const __m256i));
            a1 = dpbusd_vex(a1, w0, _mm256_load_si256(xp1.add(xbase) as *const __m256i));
            a2 = dpbusd_vex(a2, w1, _mm256_load_si256(xp0.add(xbase + 32) as *const __m256i));
            a3 = dpbusd_vex(a3, w1, _mm256_load_si256(xp1.add(xbase + 32) as *const __m256i));
            a0 = dpbusd_vex(a0, w2, _mm256_load_si256(xp0.add(xbase + 64) as *const __m256i));
            a1 = dpbusd_vex(a1, w2, _mm256_load_si256(xp1.add(xbase + 64) as *const __m256i));
            a2 = dpbusd_vex(a2, w3, _mm256_load_si256(xp0.add(xbase + 96) as *const __m256i));
            a3 = dpbusd_vex(a3, w3, _mm256_load_si256(xp1.add(xbase + 96) as *const __m256i));
        } else {
            macro_rules! mac_plane {
                ($w:expr, $xoff:expr) => {
                    a0 = dpbusd_vex(a0, $w, _mm256_load_si256(xp0.add($xoff) as *const __m256i));
                    a1 = dpbusd_vex(a1, $w, _mm256_load_si256(xp1.add($xoff) as *const __m256i));
                    a2 = dpbusd_vex(a2, $w, _mm256_load_si256(xp2.add($xoff) as *const __m256i));
                    if NT >= 4 {
                        a3 = dpbusd_vex(a3, $w, _mm256_load_si256(xp3.add($xoff) as *const __m256i));
                    }
                };
            }
            mac_plane!(w0, xbase);
            mac_plane!(w1, xbase + 32);
            mac_plane!(w2, xbase + 64);
            mac_plane!(w3, xbase + 96);
        }
        off += 32;
    }

    let bias = if Q3 {
        LLOYD_Q3_U8_BIAS
    } else {
        PROG_BASE2_U8_BIAS
    };
    let mut res = [0.0f32; Q4_MAX_BATCH];
    if NT == 1 {
        let sum = _mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3));
        res[t0] = ((hsum32(sum) - bias * xq.sum_x[t0]) as f32) * (sc * xq.inv_sc[t0]);
    } else if NT == 2 {
        res[t0] = ((hsum32(_mm256_add_epi32(a0, a2)) - bias * xq.sum_x[t0]) as f32)
            * (sc * xq.inv_sc[t0]);
        res[t1] = ((hsum32(_mm256_add_epi32(a1, a3)) - bias * xq.sum_x[t1]) as f32)
            * (sc * xq.inv_sc[t1]);
    } else {
        res[t0] = ((hsum32(a0) - bias * xq.sum_x[t0]) as f32) * (sc * xq.inv_sc[t0]);
        res[t1] = ((hsum32(a1) - bias * xq.sum_x[t1]) as f32) * (sc * xq.inv_sc[t1]);
        res[t2] = ((hsum32(a2) - bias * xq.sum_x[t2]) as f32) * (sc * xq.inv_sc[t2]);
        if NT >= 4 {
            res[t3] = ((hsum32(a3) - bias * xq.sum_x[t3]) as f32) * (sc * xq.inv_sc[t3]);
        }
    }
    res
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
#[inline]
unsafe fn dot_p23_vnni_masked<const Q3: bool>(
    b_ptr: *const u8,
    l_ptr: *const u8,
    sc: f32,
    xq: &Qwen4QuantInputBatch,
    toks: &[usize],
) -> [f32; Q4_MAX_BATCH] {
    match toks.len() {
        1 => dot_p23_vnni_nt::<Q3, 1>(b_ptr, l_ptr, sc, xq, toks),
        2 => dot_p23_vnni_nt::<Q3, 2>(b_ptr, l_ptr, sc, xq, toks),
        3 => dot_p23_vnni_nt::<Q3, 3>(b_ptr, l_ptr, sc, xq, toks),
        _ => dot_p23_vnni_nt::<Q3, 4>(b_ptr, l_ptr, sc, xq, toks),
    }
}

/// Fused Gate + Up VEX AVX-VNNI dot product for the dense `keep_k = 512` fast path (`Q2` / `Q3`).
/// Shares `x_p23` loads in registers for `NT == 1`, keeps all 4 DDR5 streams (`gate_b2/l1`,
/// `up_b2/l1`) moving in lockstep, and fits in `<= 15` YMM registers with zero stack spills!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_pair_p23_vnni_nt<const Q3: bool, const NT: usize>(
    gb_ptr: *const u8,
    gl_ptr: *const u8,
    g_sc: f32,
    ub_ptr: *const u8,
    ul_ptr: *const u8,
    u_sc: f32,
    xq: &Qwen4QuantInputBatch,
    toks: &[usize],
) -> ([f32; Q4_MAX_BATCH], [f32; Q4_MAX_BATCH]) {
    use flact_core::q23::{LLOYD_Q3_U8_BIAS, PROG_BASE2_U8_BIAS};
    use std::arch::x86_64::*;

    let lut = if Q3 {
        _mm256_setr_epi8(
            0, 7, 12, 16, 20, 24, 29, 36, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 7, 12, 16, 20, 24, 29, 36, 0, 0, 0, 0, 0, 0, 0, 0,
        )
    } else {
        _mm256_setr_epi8(
            0, 9, 17, 26, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 9, 17, 26, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        )
    };
    let lut_alt = if Q3 {
        _mm256_setr_epi8(
            0, 0, 7, 0, 12, 0, 16, 0, 20, 0, 24, 0, 29, 0, 36, 0,
            0, 0, 7, 0, 12, 0, 16, 0, 20, 0, 24, 0, 29, 0, 36, 0,
        )
    } else {
        _mm256_setr_epi8(
            0, 0, 0, 0, 9, 0, 0, 0, 17, 0, 0, 0, 26, 0, 0, 0,
            0, 0, 0, 0, 9, 0, 0, 0, 17, 0, 0, 0, 26, 0, 0, 0,
        )
    };
    let mask3 = _mm256_set1_epi8(0x03);
    let mask6 = _mm256_set1_epi8(0x06);
    let mask1 = _mm256_set1_epi8(0x01);
    let maskc = _mm256_set1_epi8(0x0C);
    let mask2 = _mm256_set1_epi8(0x02);

    let t0 = toks[0];
    let t1 = if NT >= 2 { toks[1] } else { 0 };
    let t2 = if NT >= 3 { toks[2] } else { 0 };
    let t3 = if NT >= 4 { toks[3] } else { 0 };

    let xp0 = xq.x_p23[t0].as_ptr();
    let xp1 = xq.x_p23[t1].as_ptr();
    let xp2 = xq.x_p23[t2].as_ptr();
    let xp3 = xq.x_p23[t3].as_ptr();

    let mut ga0 = _mm256_setzero_si256();
    let mut ga1 = _mm256_setzero_si256();
    let mut ga2 = _mm256_setzero_si256();
    let mut ga3 = _mm256_setzero_si256();
    let mut ua0 = _mm256_setzero_si256();
    let mut ua1 = _mm256_setzero_si256();
    let mut ua2 = _mm256_setzero_si256();
    let mut ua3 = _mm256_setzero_si256();

    let mut off = 0usize;
    if NT == 1 {
        while off < FQE_BASE2_ROW_BYTES {
            let xbase = off * 4;
            let x0 = _mm256_load_si256(xp0.add(xbase) as *const __m256i);
            let x1 = _mm256_load_si256(xp0.add(xbase + 32) as *const __m256i);
            let x2 = _mm256_load_si256(xp0.add(xbase + 64) as *const __m256i);
            let x3 = _mm256_load_si256(xp0.add(xbase + 96) as *const __m256i);

            macro_rules! feed_row_nt1 {
                ($bp:expr, $lp:expr, $acc0:expr, $acc1:expr) => {{
                    let b = _mm256_loadu_si256($bp.add(off) as *const __m256i);
                    if Q3 {
                        let r = expand_lsb16_to_32($lp.add(off >> 1));
                        let w0 = _mm256_shuffle_epi8(
                            lut,
                            _mm256_or_si256(
                                _mm256_and_si256(_mm256_add_epi8(b, b), mask6),
                                _mm256_and_si256(r, mask1),
                            ),
                        );
                        $acc0 = dpbusd_vex($acc0, w0, x0);
                        let w1 = _mm256_shuffle_epi8(
                            lut_alt,
                            _mm256_or_si256(_mm256_and_si256(b, maskc), _mm256_and_si256(r, mask2)),
                        );
                        $acc1 = dpbusd_vex($acc1, w1, x1);
                        let b_hi = _mm256_srli_epi16(b, 4);
                        let r_hi = _mm256_srli_epi16(r, 4);
                        let w2 = _mm256_shuffle_epi8(
                            lut,
                            _mm256_or_si256(
                                _mm256_and_si256(_mm256_add_epi8(b_hi, b_hi), mask6),
                                _mm256_and_si256(r_hi, mask1),
                            ),
                        );
                        $acc0 = dpbusd_vex($acc0, w2, x2);
                        let w3 = _mm256_shuffle_epi8(
                            lut_alt,
                            _mm256_or_si256(
                                _mm256_and_si256(b_hi, maskc),
                                _mm256_and_si256(r_hi, mask2),
                            ),
                        );
                        $acc1 = dpbusd_vex($acc1, w3, x3);
                    } else {
                        let w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(b, mask3));
                        $acc0 = dpbusd_vex($acc0, w0, x0);
                        let w1 = _mm256_shuffle_epi8(lut_alt, _mm256_and_si256(b, maskc));
                        $acc1 = dpbusd_vex($acc1, w1, x1);
                        let b_hi = _mm256_srli_epi16(b, 4);
                        let w2 = _mm256_shuffle_epi8(lut, _mm256_and_si256(b_hi, mask3));
                        $acc0 = dpbusd_vex($acc0, w2, x2);
                        let w3 = _mm256_shuffle_epi8(lut_alt, _mm256_and_si256(b_hi, maskc));
                        $acc1 = dpbusd_vex($acc1, w3, x3);
                    }
                }};
            }

            feed_row_nt1!(gb_ptr, gl_ptr, ga0, ga1);
            feed_row_nt1!(ub_ptr, ul_ptr, ua0, ua1);
            off += 32;
        }
    } else {
        while off < FQE_BASE2_ROW_BYTES {
            let xbase = off * 4;
            macro_rules! feed_row_multi {
                ($bp:expr, $lp:expr, $a0:expr, $a1:expr, $a2:expr, $a3:expr) => {{
                    macro_rules! mac_toks {
                        ($w:expr, $xo:expr) => {
                            $a0 = dpbusd_vex($a0, $w, _mm256_load_si256(xp0.add($xo) as *const __m256i));
                            $a1 = dpbusd_vex($a1, $w, _mm256_load_si256(xp1.add($xo) as *const __m256i));
                            if NT >= 3 {
                                $a2 = dpbusd_vex($a2, $w, _mm256_load_si256(xp2.add($xo) as *const __m256i));
                            }
                            if NT >= 4 {
                                $a3 = dpbusd_vex($a3, $w, _mm256_load_si256(xp3.add($xo) as *const __m256i));
                            }
                        };
                    }
                    let b = _mm256_loadu_si256($bp.add(off) as *const __m256i);
                    if Q3 {
                        let r = expand_lsb16_to_32($lp.add(off >> 1));
                        let w0 = _mm256_shuffle_epi8(
                            lut,
                            _mm256_or_si256(
                                _mm256_and_si256(_mm256_add_epi8(b, b), mask6),
                                _mm256_and_si256(r, mask1),
                            ),
                        );
                        mac_toks!(w0, xbase);
                        let w1 = _mm256_shuffle_epi8(
                            lut_alt,
                            _mm256_or_si256(_mm256_and_si256(b, maskc), _mm256_and_si256(r, mask2)),
                        );
                        mac_toks!(w1, xbase + 32);
                        let b_hi = _mm256_srli_epi16(b, 4);
                        let r_hi = _mm256_srli_epi16(r, 4);
                        let w2 = _mm256_shuffle_epi8(
                            lut,
                            _mm256_or_si256(
                                _mm256_and_si256(_mm256_add_epi8(b_hi, b_hi), mask6),
                                _mm256_and_si256(r_hi, mask1),
                            ),
                        );
                        mac_toks!(w2, xbase + 64);
                        let w3 = _mm256_shuffle_epi8(
                            lut_alt,
                            _mm256_or_si256(
                                _mm256_and_si256(b_hi, maskc),
                                _mm256_and_si256(r_hi, mask2),
                            ),
                        );
                        mac_toks!(w3, xbase + 96);
                    } else {
                        let w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(b, mask3));
                        mac_toks!(w0, xbase);
                        let w1 = _mm256_shuffle_epi8(lut_alt, _mm256_and_si256(b, maskc));
                        mac_toks!(w1, xbase + 32);
                        let b_hi = _mm256_srli_epi16(b, 4);
                        let w2 = _mm256_shuffle_epi8(lut, _mm256_and_si256(b_hi, mask3));
                        mac_toks!(w2, xbase + 64);
                        let w3 = _mm256_shuffle_epi8(lut_alt, _mm256_and_si256(b_hi, maskc));
                        mac_toks!(w3, xbase + 96);
                    }
                }};
            }

            feed_row_multi!(gb_ptr, gl_ptr, ga0, ga1, ga2, ga3);
            feed_row_multi!(ub_ptr, ul_ptr, ua0, ua1, ua2, ua3);
            off += 32;
        }
    }

    let bias = if Q3 {
        LLOYD_Q3_U8_BIAS
    } else {
        PROG_BASE2_U8_BIAS
    };
    let mut gres = [0.0f32; Q4_MAX_BATCH];
    let mut ures = [0.0f32; Q4_MAX_BATCH];
    if NT == 1 {
        let bx = bias * xq.sum_x[t0];
        let gs = _mm256_add_epi32(ga0, ga1);
        let us = _mm256_add_epi32(ua0, ua1);
        gres[t0] = ((hsum32(gs) - bx) as f32) * (g_sc * xq.inv_sc[t0]);
        ures[t0] = ((hsum32(us) - bx) as f32) * (u_sc * xq.inv_sc[t0]);
    } else {
        let bx0 = bias * xq.sum_x[t0];
        let bx1 = bias * xq.sum_x[t1];
        gres[t0] = ((hsum32(ga0) - bx0) as f32) * (g_sc * xq.inv_sc[t0]);
        ures[t0] = ((hsum32(ua0) - bx0) as f32) * (u_sc * xq.inv_sc[t0]);
        gres[t1] = ((hsum32(ga1) - bx1) as f32) * (g_sc * xq.inv_sc[t1]);
        ures[t1] = ((hsum32(ua1) - bx1) as f32) * (u_sc * xq.inv_sc[t1]);
        if NT >= 3 {
            let bx2 = bias * xq.sum_x[t2];
            gres[t2] = ((hsum32(ga2) - bx2) as f32) * (g_sc * xq.inv_sc[t2]);
            ures[t2] = ((hsum32(ua2) - bx2) as f32) * (u_sc * xq.inv_sc[t2]);
        }
        if NT >= 4 {
            let bx3 = bias * xq.sum_x[t3];
            gres[t3] = ((hsum32(ga3) - bx3) as f32) * (g_sc * xq.inv_sc[t3]);
            ures[t3] = ((hsum32(ua3) - bx3) as f32) * (u_sc * xq.inv_sc[t3]);
        }
    }
    (gres, ures)
}

/// Zero-spill single-neuron exact-`f32` AVX2+FMA down-projection for `Q2` / `Q3` (`H = 2048`).
/// Streams `b_ptr` & `l_ptr` 100% sequentially (no 16-YMM `ws[4][4]` stack spills!), converts each
/// weight vector once and reuses across all `NT` active tokens, matching scalar `f32` to `< 1e-6`!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn axpy_p23_f32_one_nt<const Q3: bool, const NT: usize>(
    b_ptr: *const u8,
    l_ptr: *const u8,
    coeffs: [f32; Q4_MAX_BATCH],
    toks: &[usize],
    y_perm: *mut f32,
) {
    use std::arch::x86_64::*;

    let t0 = toks[0];
    let t1 = if NT >= 2 { toks[1] } else { 0 };
    let t2 = if NT >= 3 { toks[2] } else { 0 };
    let t3 = if NT >= 4 { toks[3] } else { 0 };

    let c0 = coeffs[t0];
    let c1 = if NT >= 2 { coeffs[t1] } else { 0.0 };
    let c2 = if NT >= 3 { coeffs[t2] } else { 0.0 };
    let c3 = if NT >= 4 { coeffs[t3] } else { 0.0 };
    if c0 == 0.0 && c1 == 0.0 && c2 == 0.0 && c3 == 0.0 {
        return;
    }

    let vc0 = _mm256_set1_ps(c0);
    let vc1 = _mm256_set1_ps(c1);
    let vc2 = _mm256_set1_ps(c2);
    let vc3 = _mm256_set1_ps(c3);

    let y0_ptr = y_perm.add(t0 * Q4_HIDDEN);
    let y1_ptr = y_perm.add(t1 * Q4_HIDDEN);
    let y2_ptr = y_perm.add(t2 * Q4_HIDDEN);
    let y3_ptr = y_perm.add(t3 * Q4_HIDDEN);

    let lut = if Q3 {
        _mm256_setr_epi8(
            -18, -11, -6, -2, 2, 6, 11, 18, 0, 0, 0, 0, 0, 0, 0, 0,
            -18, -11, -6, -2, 2, 6, 11, 18, 0, 0, 0, 0, 0, 0, 0, 0,
        )
    } else {
        _mm256_setr_epi8(
            -13, -4, 4, 13, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            -13, -4, 4, 13, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        )
    };
    let lut_alt = if Q3 {
        _mm256_setr_epi8(
            -18, 0, -11, 0, -6, 0, -2, 0, 2, 0, 6, 0, 11, 0, 18, 0,
            -18, 0, -11, 0, -6, 0, -2, 0, 2, 0, 6, 0, 11, 0, 18, 0,
        )
    } else {
        _mm256_setr_epi8(
            -13, 0, 0, 0, -4, 0, 0, 0, 4, 0, 0, 0, 13, 0, 0, 0,
            -13, 0, 0, 0, -4, 0, 0, 0, 4, 0, 0, 0, 13, 0, 0, 0,
        )
    };
    let mask3 = _mm256_set1_epi8(0x03);
    let mask6 = _mm256_set1_epi8(0x06);
    let mask1 = _mm256_set1_epi8(0x01);
    let maskc = _mm256_set1_epi8(0x0C);
    let mask2 = _mm256_set1_epi8(0x02);

    macro_rules! axpy_plane {
        ($w32:expr, $yoff:expr) => {{
            let lo128 = _mm256_castsi256_si128($w32);
            let hi128 = _mm256_extracti128_si256($w32, 1);
            let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo128));
            let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo128, 8)));
            let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi128));
            let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi128, 8)));
            {
                let d = y0_ptr.add($yoff);
                _mm256_storeu_ps(d, _mm256_fmadd_ps(f0, vc0, _mm256_loadu_ps(d)));
                _mm256_storeu_ps(d.add(8), _mm256_fmadd_ps(f1, vc0, _mm256_loadu_ps(d.add(8))));
                _mm256_storeu_ps(d.add(16), _mm256_fmadd_ps(f2, vc0, _mm256_loadu_ps(d.add(16))));
                _mm256_storeu_ps(d.add(24), _mm256_fmadd_ps(f3, vc0, _mm256_loadu_ps(d.add(24))));
            }
            if NT >= 2 {
                let d = y1_ptr.add($yoff);
                _mm256_storeu_ps(d, _mm256_fmadd_ps(f0, vc1, _mm256_loadu_ps(d)));
                _mm256_storeu_ps(d.add(8), _mm256_fmadd_ps(f1, vc1, _mm256_loadu_ps(d.add(8))));
                _mm256_storeu_ps(d.add(16), _mm256_fmadd_ps(f2, vc1, _mm256_loadu_ps(d.add(16))));
                _mm256_storeu_ps(d.add(24), _mm256_fmadd_ps(f3, vc1, _mm256_loadu_ps(d.add(24))));
            }
            if NT >= 3 {
                let d = y2_ptr.add($yoff);
                _mm256_storeu_ps(d, _mm256_fmadd_ps(f0, vc2, _mm256_loadu_ps(d)));
                _mm256_storeu_ps(d.add(8), _mm256_fmadd_ps(f1, vc2, _mm256_loadu_ps(d.add(8))));
                _mm256_storeu_ps(d.add(16), _mm256_fmadd_ps(f2, vc2, _mm256_loadu_ps(d.add(16))));
                _mm256_storeu_ps(d.add(24), _mm256_fmadd_ps(f3, vc2, _mm256_loadu_ps(d.add(24))));
            }
            if NT >= 4 {
                let d = y3_ptr.add($yoff);
                _mm256_storeu_ps(d, _mm256_fmadd_ps(f0, vc3, _mm256_loadu_ps(d)));
                _mm256_storeu_ps(d.add(8), _mm256_fmadd_ps(f1, vc3, _mm256_loadu_ps(d.add(8))));
                _mm256_storeu_ps(d.add(16), _mm256_fmadd_ps(f2, vc3, _mm256_loadu_ps(d.add(16))));
                _mm256_storeu_ps(d.add(24), _mm256_fmadd_ps(f3, vc3, _mm256_loadu_ps(d.add(24))));
            }
        }};
    }

    let mut off = 0usize;
    while off < FQE_BASE2_ROW_BYTES {
        let b = _mm256_loadu_si256(b_ptr.add(off) as *const __m256i);
        let ybase = off * 4;
        if Q3 {
            let r = expand_lsb16_to_32(l_ptr.add(off >> 1));
            let w0 = _mm256_shuffle_epi8(
                lut,
                _mm256_or_si256(
                    _mm256_and_si256(_mm256_add_epi8(b, b), mask6),
                    _mm256_and_si256(r, mask1),
                ),
            );
            axpy_plane!(w0, ybase);
            let w1 = _mm256_shuffle_epi8(
                lut_alt,
                _mm256_or_si256(_mm256_and_si256(b, maskc), _mm256_and_si256(r, mask2)),
            );
            axpy_plane!(w1, ybase + 32);
            let b_hi = _mm256_srli_epi16(b, 4);
            let r_hi = _mm256_srli_epi16(r, 4);
            let w2 = _mm256_shuffle_epi8(
                lut,
                _mm256_or_si256(
                    _mm256_and_si256(_mm256_add_epi8(b_hi, b_hi), mask6),
                    _mm256_and_si256(r_hi, mask1),
                ),
            );
            axpy_plane!(w2, ybase + 64);
            let w3 = _mm256_shuffle_epi8(
                lut_alt,
                _mm256_or_si256(_mm256_and_si256(b_hi, maskc), _mm256_and_si256(r_hi, mask2)),
            );
            axpy_plane!(w3, ybase + 96);
        } else {
            let w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(b, mask3));
            axpy_plane!(w0, ybase);
            let w1 = _mm256_shuffle_epi8(lut_alt, _mm256_and_si256(b, maskc));
            axpy_plane!(w1, ybase + 32);
            let b_hi = _mm256_srli_epi16(b, 4);
            let w2 = _mm256_shuffle_epi8(lut, _mm256_and_si256(b_hi, mask3));
            axpy_plane!(w2, ybase + 64);
            let w3 = _mm256_shuffle_epi8(lut_alt, _mm256_and_si256(b_hi, maskc));
            axpy_plane!(w3, ybase + 96);
        }
        off += 32;
    }
}

/// Zero-spill 2-neuron fused exact-`f32` AVX2+FMA down-projection for the 70%-common `NT == 1`
/// case (`Q2` / `Q3`, `H = 2048`): halves `local_p23` L1d load/store traffic while keeping `<= 15`
/// live YMM registers (zero stack spills) and exact `< 1e-6` IEEE-754 `f32` fidelity!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn axpy_p23_f32_two_nt1<const Q3: bool>(
    b0_ptr: *const u8,
    l0_ptr: *const u8,
    c0: f32,
    b1_ptr: *const u8,
    l1_ptr: *const u8,
    c1: f32,
    y_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    if c0 == 0.0 && c1 == 0.0 {
        return;
    }
    let vc0 = _mm256_set1_ps(c0);
    let vc1 = _mm256_set1_ps(c1);

    let lut = if Q3 {
        _mm256_setr_epi8(
            -18, -11, -6, -2, 2, 6, 11, 18, 0, 0, 0, 0, 0, 0, 0, 0,
            -18, -11, -6, -2, 2, 6, 11, 18, 0, 0, 0, 0, 0, 0, 0, 0,
        )
    } else {
        _mm256_setr_epi8(
            -13, -4, 4, 13, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            -13, -4, 4, 13, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        )
    };
    let lut_alt = if Q3 {
        _mm256_setr_epi8(
            -18, 0, -11, 0, -6, 0, -2, 0, 2, 0, 6, 0, 11, 0, 18, 0,
            -18, 0, -11, 0, -6, 0, -2, 0, 2, 0, 6, 0, 11, 0, 18, 0,
        )
    } else {
        _mm256_setr_epi8(
            -13, 0, 0, 0, -4, 0, 0, 0, 4, 0, 0, 0, 13, 0, 0, 0,
            -13, 0, 0, 0, -4, 0, 0, 0, 4, 0, 0, 0, 13, 0, 0, 0,
        )
    };
    let mask3 = _mm256_set1_epi8(0x03);
    let mask6 = _mm256_set1_epi8(0x06);
    let mask1 = _mm256_set1_epi8(0x01);
    let maskc = _mm256_set1_epi8(0x0C);
    let mask2 = _mm256_set1_epi8(0x02);

    macro_rules! axpy2_plane {
        ($wa:expr, $wb:expr, $yoff:expr) => {{
            let d = y_ptr.add($yoff);
            let loa = _mm256_castsi256_si128($wa);
            let lob = _mm256_castsi256_si128($wb);
            let mut y0 = _mm256_loadu_ps(d);
            let mut y1 = _mm256_loadu_ps(d.add(8));
            y0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(loa)), vc0, y0);
            y1 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(loa, 8))),
                vc0,
                y1,
            );
            y0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lob)), vc1, y0);
            y1 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lob, 8))),
                vc1,
                y1,
            );
            _mm256_storeu_ps(d, y0);
            _mm256_storeu_ps(d.add(8), y1);

            let hia = _mm256_extracti128_si256($wa, 1);
            let hib = _mm256_extracti128_si256($wb, 1);
            let mut y2 = _mm256_loadu_ps(d.add(16));
            let mut y3 = _mm256_loadu_ps(d.add(24));
            y2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hia)), vc0, y2);
            y3 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hia, 8))),
                vc0,
                y3,
            );
            y2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hib)), vc1, y2);
            y3 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hib, 8))),
                vc1,
                y3,
            );
            _mm256_storeu_ps(d.add(16), y2);
            _mm256_storeu_ps(d.add(24), y3);
        }};
    }

    let mut off = 0usize;
    while off < FQE_BASE2_ROW_BYTES {
        let ba = _mm256_loadu_si256(b0_ptr.add(off) as *const __m256i);
        let bb = _mm256_loadu_si256(b1_ptr.add(off) as *const __m256i);
        let ybase = off * 4;
        if Q3 {
            let ra = expand_lsb16_to_32(l0_ptr.add(off >> 1));
            let rb = expand_lsb16_to_32(l1_ptr.add(off >> 1));
            let wa0 = _mm256_shuffle_epi8(
                lut,
                _mm256_or_si256(
                    _mm256_and_si256(_mm256_add_epi8(ba, ba), mask6),
                    _mm256_and_si256(ra, mask1),
                ),
            );
            let wb0 = _mm256_shuffle_epi8(
                lut,
                _mm256_or_si256(
                    _mm256_and_si256(_mm256_add_epi8(bb, bb), mask6),
                    _mm256_and_si256(rb, mask1),
                ),
            );
            axpy2_plane!(wa0, wb0, ybase);

            let wa1 = _mm256_shuffle_epi8(
                lut_alt,
                _mm256_or_si256(_mm256_and_si256(ba, maskc), _mm256_and_si256(ra, mask2)),
            );
            let wb1 = _mm256_shuffle_epi8(
                lut_alt,
                _mm256_or_si256(_mm256_and_si256(bb, maskc), _mm256_and_si256(rb, mask2)),
            );
            axpy2_plane!(wa1, wb1, ybase + 32);

            let ba_hi = _mm256_srli_epi16(ba, 4);
            let ra_hi = _mm256_srli_epi16(ra, 4);
            let bb_hi = _mm256_srli_epi16(bb, 4);
            let rb_hi = _mm256_srli_epi16(rb, 4);

            let wa2 = _mm256_shuffle_epi8(
                lut,
                _mm256_or_si256(
                    _mm256_and_si256(_mm256_add_epi8(ba_hi, ba_hi), mask6),
                    _mm256_and_si256(ra_hi, mask1),
                ),
            );
            let wb2 = _mm256_shuffle_epi8(
                lut,
                _mm256_or_si256(
                    _mm256_and_si256(_mm256_add_epi8(bb_hi, bb_hi), mask6),
                    _mm256_and_si256(rb_hi, mask1),
                ),
            );
            axpy2_plane!(wa2, wb2, ybase + 64);

            let wa3 = _mm256_shuffle_epi8(
                lut_alt,
                _mm256_or_si256(
                    _mm256_and_si256(ba_hi, maskc),
                    _mm256_and_si256(ra_hi, mask2),
                ),
            );
            let wb3 = _mm256_shuffle_epi8(
                lut_alt,
                _mm256_or_si256(
                    _mm256_and_si256(bb_hi, maskc),
                    _mm256_and_si256(rb_hi, mask2),
                ),
            );
            axpy2_plane!(wa3, wb3, ybase + 96);
        } else {
            let wa0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(ba, mask3));
            let wb0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(bb, mask3));
            axpy2_plane!(wa0, wb0, ybase);

            let wa1 = _mm256_shuffle_epi8(lut_alt, _mm256_and_si256(ba, maskc));
            let wb1 = _mm256_shuffle_epi8(lut_alt, _mm256_and_si256(bb, maskc));
            axpy2_plane!(wa1, wb1, ybase + 32);

            let ba_hi = _mm256_srli_epi16(ba, 4);
            let bb_hi = _mm256_srli_epi16(bb, 4);
            let wa2 = _mm256_shuffle_epi8(lut, _mm256_and_si256(ba_hi, mask3));
            let wb2 = _mm256_shuffle_epi8(lut, _mm256_and_si256(bb_hi, mask3));
            axpy2_plane!(wa2, wb2, ybase + 64);

            let wa3 = _mm256_shuffle_epi8(lut_alt, _mm256_and_si256(ba_hi, maskc));
            let wb3 = _mm256_shuffle_epi8(lut_alt, _mm256_and_si256(bb_hi, maskc));
            axpy2_plane!(wa3, wb3, ybase + 96);
        }
        off += 32;
    }
}

/// Const-specialized VEX AVX-VNNI dot product for `Q4` (`H = 2048`, 32 iterations).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q4_vnni_nt<const NT: usize>(
    p: *const u8,
    sc: f32,
    xq: &Qwen4QuantInputBatch,
    toks: &[usize],
) -> [f32; Q4_MAX_BATCH] {
    use flact_core::q4::LLOYD_Q4_U8_BIAS;
    use std::arch::x86_64::*;

    let lut16 = _mm256_setr_epi8(
        0, 6, 10, 13, 16, 19, 22, 25, 29, 32, 35, 38, 41, 44, 48, 54,
        0, 6, 10, 13, 16, 19, 22, 25, 29, 32, 35, 38, 41, 44, 48, 54,
    );
    let maskf = _mm256_set1_epi8(0x0F);

    let t0 = toks[0];
    let t1 = if NT >= 2 { toks[1] } else { 0 };
    let t2 = if NT >= 3 { toks[2] } else { 0 };
    let t3 = if NT >= 4 { toks[3] } else { 0 };

    let xp0 = xq.x_q4[t0].as_ptr();
    let xp1 = xq.x_q4[t1].as_ptr();
    let xp2 = xq.x_q4[t2].as_ptr();
    let xp3 = xq.x_q4[t3].as_ptr();

    let mut a0 = _mm256_setzero_si256();
    let mut a1 = _mm256_setzero_si256();
    let mut a2 = _mm256_setzero_si256();
    let mut a3 = _mm256_setzero_si256();

    let mut off = 0usize;
    while off < FQE_Q4_ROW_BYTES {
        let raw = _mm256_loadu_si256(p.add(off) as *const __m256i);
        let w0 = _mm256_shuffle_epi8(lut16, _mm256_and_si256(raw, maskf));
        let w1 = _mm256_shuffle_epi8(lut16, _mm256_and_si256(_mm256_srli_epi16(raw, 4), maskf));
        let xbase = off * 2;
        if NT == 1 {
            a0 = dpbusd_vex(a0, w0, _mm256_load_si256(xp0.add(xbase) as *const __m256i));
            a1 = dpbusd_vex(a1, w1, _mm256_load_si256(xp0.add(xbase + 32) as *const __m256i));
        } else if NT == 2 {
            a0 = dpbusd_vex(a0, w0, _mm256_load_si256(xp0.add(xbase) as *const __m256i));
            a1 = dpbusd_vex(a1, w0, _mm256_load_si256(xp1.add(xbase) as *const __m256i));
            a2 = dpbusd_vex(a2, w1, _mm256_load_si256(xp0.add(xbase + 32) as *const __m256i));
            a3 = dpbusd_vex(a3, w1, _mm256_load_si256(xp1.add(xbase + 32) as *const __m256i));
        } else {
            a0 = dpbusd_vex(a0, w0, _mm256_load_si256(xp0.add(xbase) as *const __m256i));
            a1 = dpbusd_vex(a1, w0, _mm256_load_si256(xp1.add(xbase) as *const __m256i));
            a2 = dpbusd_vex(a2, w0, _mm256_load_si256(xp2.add(xbase) as *const __m256i));
            if NT >= 4 {
                a3 = dpbusd_vex(a3, w0, _mm256_load_si256(xp3.add(xbase) as *const __m256i));
            }
            a0 = dpbusd_vex(a0, w1, _mm256_load_si256(xp0.add(xbase + 32) as *const __m256i));
            a1 = dpbusd_vex(a1, w1, _mm256_load_si256(xp1.add(xbase + 32) as *const __m256i));
            a2 = dpbusd_vex(a2, w1, _mm256_load_si256(xp2.add(xbase + 32) as *const __m256i));
            if NT >= 4 {
                a3 = dpbusd_vex(a3, w1, _mm256_load_si256(xp3.add(xbase + 32) as *const __m256i));
            }
        }
        off += 32;
    }

    let mut res = [0.0f32; Q4_MAX_BATCH];
    if NT == 1 {
        res[t0] = ((hsum32(_mm256_add_epi32(a0, a1)) - LLOYD_Q4_U8_BIAS * xq.sum_x[t0]) as f32)
            * (sc * xq.inv_sc[t0]);
    } else if NT == 2 {
        res[t0] = ((hsum32(_mm256_add_epi32(a0, a2)) - LLOYD_Q4_U8_BIAS * xq.sum_x[t0]) as f32)
            * (sc * xq.inv_sc[t0]);
        res[t1] = ((hsum32(_mm256_add_epi32(a1, a3)) - LLOYD_Q4_U8_BIAS * xq.sum_x[t1]) as f32)
            * (sc * xq.inv_sc[t1]);
    } else {
        res[t0] = ((hsum32(a0) - LLOYD_Q4_U8_BIAS * xq.sum_x[t0]) as f32) * (sc * xq.inv_sc[t0]);
        res[t1] = ((hsum32(a1) - LLOYD_Q4_U8_BIAS * xq.sum_x[t1]) as f32) * (sc * xq.inv_sc[t1]);
        res[t2] = ((hsum32(a2) - LLOYD_Q4_U8_BIAS * xq.sum_x[t2]) as f32) * (sc * xq.inv_sc[t2]);
        if NT >= 4 {
            res[t3] =
                ((hsum32(a3) - LLOYD_Q4_U8_BIAS * xq.sum_x[t3]) as f32) * (sc * xq.inv_sc[t3]);
        }
    }
    res
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
#[inline]
unsafe fn dot_q4_vnni_masked(
    p: *const u8,
    sc: f32,
    xq: &Qwen4QuantInputBatch,
    toks: &[usize],
) -> [f32; Q4_MAX_BATCH] {
    match toks.len() {
        1 => dot_q4_vnni_nt::<1>(p, sc, xq, toks),
        2 => dot_q4_vnni_nt::<2>(p, sc, xq, toks),
        3 => dot_q4_vnni_nt::<3>(p, sc, xq, toks),
        _ => dot_q4_vnni_nt::<4>(p, sc, xq, toks),
    }
}

/// Fused Gate + Up VEX AVX-VNNI dot product for `Q4` (`H = 2048`, 32 iterations).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_pair_q4_vnni_nt<const NT: usize>(
    gp: *const u8,
    g_sc: f32,
    up: *const u8,
    u_sc: f32,
    xq: &Qwen4QuantInputBatch,
    toks: &[usize],
) -> ([f32; Q4_MAX_BATCH], [f32; Q4_MAX_BATCH]) {
    use flact_core::q4::LLOYD_Q4_U8_BIAS;
    use std::arch::x86_64::*;

    let lut16 = _mm256_setr_epi8(
        0, 6, 10, 13, 16, 19, 22, 25, 29, 32, 35, 38, 41, 44, 48, 54,
        0, 6, 10, 13, 16, 19, 22, 25, 29, 32, 35, 38, 41, 44, 48, 54,
    );
    let maskf = _mm256_set1_epi8(0x0F);

    let t0 = toks[0];
    let t1 = if NT >= 2 { toks[1] } else { 0 };
    let t2 = if NT >= 3 { toks[2] } else { 0 };
    let t3 = if NT >= 4 { toks[3] } else { 0 };

    let xp0 = xq.x_q4[t0].as_ptr();
    let xp1 = xq.x_q4[t1].as_ptr();
    let xp2 = xq.x_q4[t2].as_ptr();
    let xp3 = xq.x_q4[t3].as_ptr();

    let mut ga0 = _mm256_setzero_si256();
    let mut ga1 = _mm256_setzero_si256();
    let mut ga2 = _mm256_setzero_si256();
    let mut ga3 = _mm256_setzero_si256();
    let mut ua0 = _mm256_setzero_si256();
    let mut ua1 = _mm256_setzero_si256();
    let mut ua2 = _mm256_setzero_si256();
    let mut ua3 = _mm256_setzero_si256();

    let mut off = 0usize;
    if NT == 1 {
        while off < FQE_Q4_ROW_BYTES {
            let xbase = off * 2;
            let x0 = _mm256_load_si256(xp0.add(xbase) as *const __m256i);
            let x1 = _mm256_load_si256(xp0.add(xbase + 32) as *const __m256i);

            let rg = _mm256_loadu_si256(gp.add(off) as *const __m256i);
            ga0 = dpbusd_vex(ga0, _mm256_shuffle_epi8(lut16, _mm256_and_si256(rg, maskf)), x0);
            ga1 = dpbusd_vex(
                ga1,
                _mm256_shuffle_epi8(lut16, _mm256_and_si256(_mm256_srli_epi16(rg, 4), maskf)),
                x1,
            );

            let ru = _mm256_loadu_si256(up.add(off) as *const __m256i);
            ua0 = dpbusd_vex(ua0, _mm256_shuffle_epi8(lut16, _mm256_and_si256(ru, maskf)), x0);
            ua1 = dpbusd_vex(
                ua1,
                _mm256_shuffle_epi8(lut16, _mm256_and_si256(_mm256_srli_epi16(ru, 4), maskf)),
                x1,
            );
            off += 32;
        }
    } else {
        while off < FQE_Q4_ROW_BYTES {
            let xbase = off * 2;
            macro_rules! feed_q4 {
                ($ptr:expr, $a0:expr, $a1:expr, $a2:expr, $a3:expr) => {{
                    let raw = _mm256_loadu_si256($ptr.add(off) as *const __m256i);
                    let w0 = _mm256_shuffle_epi8(lut16, _mm256_and_si256(raw, maskf));
                    let w1 = _mm256_shuffle_epi8(
                        lut16,
                        _mm256_and_si256(_mm256_srli_epi16(raw, 4), maskf),
                    );
                    $a0 = dpbusd_vex($a0, w0, _mm256_load_si256(xp0.add(xbase) as *const __m256i));
                    $a1 = dpbusd_vex($a1, w0, _mm256_load_si256(xp1.add(xbase) as *const __m256i));
                    if NT >= 3 {
                        $a2 = dpbusd_vex($a2, w0, _mm256_load_si256(xp2.add(xbase) as *const __m256i));
                    }
                    if NT >= 4 {
                        $a3 = dpbusd_vex($a3, w0, _mm256_load_si256(xp3.add(xbase) as *const __m256i));
                    }
                    $a0 = dpbusd_vex($a0, w1, _mm256_load_si256(xp0.add(xbase + 32) as *const __m256i));
                    $a1 = dpbusd_vex($a1, w1, _mm256_load_si256(xp1.add(xbase + 32) as *const __m256i));
                    if NT >= 3 {
                        $a2 = dpbusd_vex($a2, w1, _mm256_load_si256(xp2.add(xbase + 32) as *const __m256i));
                    }
                    if NT >= 4 {
                        $a3 = dpbusd_vex($a3, w1, _mm256_load_si256(xp3.add(xbase + 32) as *const __m256i));
                    }
                }};
            }
            feed_q4!(gp, ga0, ga1, ga2, ga3);
            feed_q4!(up, ua0, ua1, ua2, ua3);
            off += 32;
        }
    }

    let mut gres = [0.0f32; Q4_MAX_BATCH];
    let mut ures = [0.0f32; Q4_MAX_BATCH];
    if NT == 1 {
        let bx = LLOYD_Q4_U8_BIAS * xq.sum_x[t0];
        gres[t0] = ((hsum32(_mm256_add_epi32(ga0, ga1)) - bx) as f32) * (g_sc * xq.inv_sc[t0]);
        ures[t0] = ((hsum32(_mm256_add_epi32(ua0, ua1)) - bx) as f32) * (u_sc * xq.inv_sc[t0]);
    } else {
        let bx0 = LLOYD_Q4_U8_BIAS * xq.sum_x[t0];
        let bx1 = LLOYD_Q4_U8_BIAS * xq.sum_x[t1];
        gres[t0] = ((hsum32(ga0) - bx0) as f32) * (g_sc * xq.inv_sc[t0]);
        ures[t0] = ((hsum32(ua0) - bx0) as f32) * (u_sc * xq.inv_sc[t0]);
        gres[t1] = ((hsum32(ga1) - bx1) as f32) * (g_sc * xq.inv_sc[t1]);
        ures[t1] = ((hsum32(ua1) - bx1) as f32) * (u_sc * xq.inv_sc[t1]);
        if NT >= 3 {
            let bx2 = LLOYD_Q4_U8_BIAS * xq.sum_x[t2];
            gres[t2] = ((hsum32(ga2) - bx2) as f32) * (g_sc * xq.inv_sc[t2]);
            ures[t2] = ((hsum32(ua2) - bx2) as f32) * (u_sc * xq.inv_sc[t2]);
        }
        if NT >= 4 {
            let bx3 = LLOYD_Q4_U8_BIAS * xq.sum_x[t3];
            gres[t3] = ((hsum32(ga3) - bx3) as f32) * (g_sc * xq.inv_sc[t3]);
            ures[t3] = ((hsum32(ua3) - bx3) as f32) * (u_sc * xq.inv_sc[t3]);
        }
    }
    (gres, ures)
}

/// Zero-spill single-neuron exact-`f32` AVX2+FMA down-projection for `Q4` (`H = 2048`, 32 iterations).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn axpy_q4_f32_one_nt<const NT: usize>(
    p: *const u8,
    coeffs: [f32; Q4_MAX_BATCH],
    toks: &[usize],
    y_perm: *mut f32,
) {
    use std::arch::x86_64::*;

    let t0 = toks[0];
    let t1 = if NT >= 2 { toks[1] } else { 0 };
    let t2 = if NT >= 3 { toks[2] } else { 0 };
    let t3 = if NT >= 4 { toks[3] } else { 0 };

    let c0 = coeffs[t0];
    let c1 = if NT >= 2 { coeffs[t1] } else { 0.0 };
    let c2 = if NT >= 3 { coeffs[t2] } else { 0.0 };
    let c3 = if NT >= 4 { coeffs[t3] } else { 0.0 };
    if c0 == 0.0 && c1 == 0.0 && c2 == 0.0 && c3 == 0.0 {
        return;
    }

    let vc0 = _mm256_set1_ps(c0);
    let vc1 = _mm256_set1_ps(c1);
    let vc2 = _mm256_set1_ps(c2);
    let vc3 = _mm256_set1_ps(c3);

    let y0_ptr = y_perm.add(t0 * Q4_HIDDEN);
    let y1_ptr = y_perm.add(t1 * Q4_HIDDEN);
    let y2_ptr = y_perm.add(t2 * Q4_HIDDEN);
    let y3_ptr = y_perm.add(t3 * Q4_HIDDEN);

    let lut16 = _mm256_setr_epi8(
        -27, -21, -17, -14, -11, -8, -5, -2, 2, 5, 8, 11, 14, 17, 21, 27,
        -27, -21, -17, -14, -11, -8, -5, -2, 2, 5, 8, 11, 14, 17, 21, 27,
    );
    let maskf = _mm256_set1_epi8(0x0F);

    macro_rules! axpy_plane_q4 {
        ($w32:expr, $yoff:expr) => {{
            let lo128 = _mm256_castsi256_si128($w32);
            let hi128 = _mm256_extracti128_si256($w32, 1);
            let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo128));
            let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo128, 8)));
            let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi128));
            let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi128, 8)));
            {
                let d = y0_ptr.add($yoff);
                _mm256_storeu_ps(d, _mm256_fmadd_ps(f0, vc0, _mm256_loadu_ps(d)));
                _mm256_storeu_ps(d.add(8), _mm256_fmadd_ps(f1, vc0, _mm256_loadu_ps(d.add(8))));
                _mm256_storeu_ps(d.add(16), _mm256_fmadd_ps(f2, vc0, _mm256_loadu_ps(d.add(16))));
                _mm256_storeu_ps(d.add(24), _mm256_fmadd_ps(f3, vc0, _mm256_loadu_ps(d.add(24))));
            }
            if NT >= 2 {
                let d = y1_ptr.add($yoff);
                _mm256_storeu_ps(d, _mm256_fmadd_ps(f0, vc1, _mm256_loadu_ps(d)));
                _mm256_storeu_ps(d.add(8), _mm256_fmadd_ps(f1, vc1, _mm256_loadu_ps(d.add(8))));
                _mm256_storeu_ps(d.add(16), _mm256_fmadd_ps(f2, vc1, _mm256_loadu_ps(d.add(16))));
                _mm256_storeu_ps(d.add(24), _mm256_fmadd_ps(f3, vc1, _mm256_loadu_ps(d.add(24))));
            }
            if NT >= 3 {
                let d = y2_ptr.add($yoff);
                _mm256_storeu_ps(d, _mm256_fmadd_ps(f0, vc2, _mm256_loadu_ps(d)));
                _mm256_storeu_ps(d.add(8), _mm256_fmadd_ps(f1, vc2, _mm256_loadu_ps(d.add(8))));
                _mm256_storeu_ps(d.add(16), _mm256_fmadd_ps(f2, vc2, _mm256_loadu_ps(d.add(16))));
                _mm256_storeu_ps(d.add(24), _mm256_fmadd_ps(f3, vc2, _mm256_loadu_ps(d.add(24))));
            }
            if NT >= 4 {
                let d = y3_ptr.add($yoff);
                _mm256_storeu_ps(d, _mm256_fmadd_ps(f0, vc3, _mm256_loadu_ps(d)));
                _mm256_storeu_ps(d.add(8), _mm256_fmadd_ps(f1, vc3, _mm256_loadu_ps(d.add(8))));
                _mm256_storeu_ps(d.add(16), _mm256_fmadd_ps(f2, vc3, _mm256_loadu_ps(d.add(16))));
                _mm256_storeu_ps(d.add(24), _mm256_fmadd_ps(f3, vc3, _mm256_loadu_ps(d.add(24))));
            }
        }};
    }

    let mut off = 0usize;
    while off < FQE_Q4_ROW_BYTES {
        let raw = _mm256_loadu_si256(p.add(off) as *const __m256i);
        let w0 = _mm256_shuffle_epi8(lut16, _mm256_and_si256(raw, maskf));
        let w1 = _mm256_shuffle_epi8(lut16, _mm256_and_si256(_mm256_srli_epi16(raw, 4), maskf));
        let ybase = off * 2;
        axpy_plane_q4!(w0, ybase);
        axpy_plane_q4!(w1, ybase + 32);
        off += 32;
    }
}

/// ZMM (AVX512F+FMA) single-neuron exact-`f32` down-projection for `Q2` / `Q3` (`H = 2048`).
/// Decodes 32 signed LUT weights per plane with the same AVX2 byte shuffles as the 256-bit
/// path, then widens 16 signed i8 -> i32 -> f32 and applies `_mm512_fmadd_ps` to 16 outputs
/// per FMA. The token order is `toks[0]..toks[NT-1]`; inactive token rows are never touched.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
#[inline]
unsafe fn axpy_p23_f32_one_evex512<const Q3: bool, const NT: usize>(
    b_ptr: *const u8,
    l_ptr: *const u8,
    coeffs: [f32; Q4_MAX_BATCH],
    toks: &[usize],
    y_perm: *mut f32,
) {
    use std::arch::x86_64::*;

    let t0 = toks[0];
    let t1 = if NT >= 2 { toks[1] } else { 0 };
    let t2 = if NT >= 3 { toks[2] } else { 0 };
    let t3 = if NT >= 4 { toks[3] } else { 0 };

    let c0 = coeffs[t0];
    let c1 = if NT >= 2 { coeffs[t1] } else { 0.0 };
    let c2 = if NT >= 3 { coeffs[t2] } else { 0.0 };
    let c3 = if NT >= 4 { coeffs[t3] } else { 0.0 };
    if c0 == 0.0 && c1 == 0.0 && c2 == 0.0 && c3 == 0.0 {
        return;
    }

    let vc0 = _mm512_set1_ps(c0);
    let vc1 = _mm512_set1_ps(c1);
    let vc2 = _mm512_set1_ps(c2);
    let vc3 = _mm512_set1_ps(c3);

    let y0_ptr = y_perm.add(t0 * Q4_HIDDEN);
    let y1_ptr = y_perm.add(t1 * Q4_HIDDEN);
    let y2_ptr = y_perm.add(t2 * Q4_HIDDEN);
    let y3_ptr = y_perm.add(t3 * Q4_HIDDEN);

    let lut = if Q3 {
        _mm256_setr_epi8(
            -18, -11, -6, -2, 2, 6, 11, 18, 0, 0, 0, 0, 0, 0, 0, 0,
            -18, -11, -6, -2, 2, 6, 11, 18, 0, 0, 0, 0, 0, 0, 0, 0,
        )
    } else {
        _mm256_setr_epi8(
            -13, -4, 4, 13, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            -13, -4, 4, 13, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        )
    };
    let lut_alt = if Q3 {
        _mm256_setr_epi8(
            -18, 0, -11, 0, -6, 0, -2, 0, 2, 0, 6, 0, 11, 0, 18, 0,
            -18, 0, -11, 0, -6, 0, -2, 0, 2, 0, 6, 0, 11, 0, 18, 0,
        )
    } else {
        _mm256_setr_epi8(
            -13, 0, 0, 0, -4, 0, 0, 0, 4, 0, 0, 0, 13, 0, 0, 0,
            -13, 0, 0, 0, -4, 0, 0, 0, 4, 0, 0, 0, 13, 0, 0, 0,
        )
    };
    let mask3 = _mm256_set1_epi8(0x03);
    let mask6 = _mm256_set1_epi8(0x06);
    let mask1 = _mm256_set1_epi8(0x01);
    let maskc = _mm256_set1_epi8(0x0C);
    let mask2 = _mm256_set1_epi8(0x02);

    macro_rules! axpy_plane_zmm {
        ($w32:expr, $yoff:expr) => {{
            let lo = _mm256_castsi256_si128($w32);
            let hi = _mm256_extracti128_si256($w32, 1);
            let fl = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo));
            let fh = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi));
            {
                let d = y0_ptr.add($yoff);
                _mm512_storeu_ps(d, _mm512_fmadd_ps(fl, vc0, _mm512_loadu_ps(d)));
                _mm512_storeu_ps(d.add(16), _mm512_fmadd_ps(fh, vc0, _mm512_loadu_ps(d.add(16))));
            }
            if NT >= 2 {
                let d = y1_ptr.add($yoff);
                _mm512_storeu_ps(d, _mm512_fmadd_ps(fl, vc1, _mm512_loadu_ps(d)));
                _mm512_storeu_ps(d.add(16), _mm512_fmadd_ps(fh, vc1, _mm512_loadu_ps(d.add(16))));
            }
            if NT >= 3 {
                let d = y2_ptr.add($yoff);
                _mm512_storeu_ps(d, _mm512_fmadd_ps(fl, vc2, _mm512_loadu_ps(d)));
                _mm512_storeu_ps(d.add(16), _mm512_fmadd_ps(fh, vc2, _mm512_loadu_ps(d.add(16))));
            }
            if NT >= 4 {
                let d = y3_ptr.add($yoff);
                _mm512_storeu_ps(d, _mm512_fmadd_ps(fl, vc3, _mm512_loadu_ps(d)));
                _mm512_storeu_ps(d.add(16), _mm512_fmadd_ps(fh, vc3, _mm512_loadu_ps(d.add(16))));
            }
        }};
    }

    let mut off = 0usize;
    while off < FQE_BASE2_ROW_BYTES {
        let b = _mm256_loadu_si256(b_ptr.add(off) as *const __m256i);
        let ybase = off * 4;
        if Q3 {
            let r = expand_lsb16_to_32(l_ptr.add(off >> 1));
            let w0 = _mm256_shuffle_epi8(
                lut,
                _mm256_or_si256(
                    _mm256_and_si256(_mm256_add_epi8(b, b), mask6),
                    _mm256_and_si256(r, mask1),
                ),
            );
            axpy_plane_zmm!(w0, ybase);
            let w1 = _mm256_shuffle_epi8(
                lut_alt,
                _mm256_or_si256(_mm256_and_si256(b, maskc), _mm256_and_si256(r, mask2)),
            );
            axpy_plane_zmm!(w1, ybase + 32);
            let b_hi = _mm256_srli_epi16(b, 4);
            let r_hi = _mm256_srli_epi16(r, 4);
            let w2 = _mm256_shuffle_epi8(
                lut,
                _mm256_or_si256(
                    _mm256_and_si256(_mm256_add_epi8(b_hi, b_hi), mask6),
                    _mm256_and_si256(r_hi, mask1),
                ),
            );
            axpy_plane_zmm!(w2, ybase + 64);
            let w3 = _mm256_shuffle_epi8(
                lut_alt,
                _mm256_or_si256(_mm256_and_si256(b_hi, maskc), _mm256_and_si256(r_hi, mask2)),
            );
            axpy_plane_zmm!(w3, ybase + 96);
        } else {
            let w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(b, mask3));
            axpy_plane_zmm!(w0, ybase);
            let w1 = _mm256_shuffle_epi8(lut_alt, _mm256_and_si256(b, maskc));
            axpy_plane_zmm!(w1, ybase + 32);
            let b_hi = _mm256_srli_epi16(b, 4);
            let w2 = _mm256_shuffle_epi8(lut, _mm256_and_si256(b_hi, mask3));
            axpy_plane_zmm!(w2, ybase + 64);
            let w3 = _mm256_shuffle_epi8(lut_alt, _mm256_and_si256(b_hi, maskc));
            axpy_plane_zmm!(w3, ybase + 96);
        }
        off += 32;
    }
}

/// ZMM two-neuron fused down-projection for `NT == 1` (`Q2` / `Q3`).
/// Each 16-output block is loaded once, FMA'd with neuron A then neuron B, and stored once.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
#[inline]
unsafe fn axpy_p23_f32_two_evex512<const Q3: bool>(
    b0_ptr: *const u8,
    l0_ptr: *const u8,
    c0: f32,
    b1_ptr: *const u8,
    l1_ptr: *const u8,
    c1: f32,
    y_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    if c0 == 0.0 && c1 == 0.0 {
        return;
    }
    let vc0 = _mm512_set1_ps(c0);
    let vc1 = _mm512_set1_ps(c1);

    let lut = if Q3 {
        _mm256_setr_epi8(
            -18, -11, -6, -2, 2, 6, 11, 18, 0, 0, 0, 0, 0, 0, 0, 0,
            -18, -11, -6, -2, 2, 6, 11, 18, 0, 0, 0, 0, 0, 0, 0, 0,
        )
    } else {
        _mm256_setr_epi8(
            -13, -4, 4, 13, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            -13, -4, 4, 13, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        )
    };
    let lut_alt = if Q3 {
        _mm256_setr_epi8(
            -18, 0, -11, 0, -6, 0, -2, 0, 2, 0, 6, 0, 11, 0, 18, 0,
            -18, 0, -11, 0, -6, 0, -2, 0, 2, 0, 6, 0, 11, 0, 18, 0,
        )
    } else {
        _mm256_setr_epi8(
            -13, 0, 0, 0, -4, 0, 0, 0, 4, 0, 0, 0, 13, 0, 0, 0,
            -13, 0, 0, 0, -4, 0, 0, 0, 4, 0, 0, 0, 13, 0, 0, 0,
        )
    };
    let mask3 = _mm256_set1_epi8(0x03);
    let mask6 = _mm256_set1_epi8(0x06);
    let mask1 = _mm256_set1_epi8(0x01);
    let maskc = _mm256_set1_epi8(0x0C);
    let mask2 = _mm256_set1_epi8(0x02);

    macro_rules! axpy2_plane_zmm {
        ($wa:expr, $wb:expr, $yoff:expr) => {{
            let d = y_ptr.add($yoff);
            let loa = _mm256_castsi256_si128($wa);
            let lob = _mm256_castsi256_si128($wb);
            let mut yl = _mm512_loadu_ps(d);
            yl = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(loa)), vc0, yl);
            yl = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lob)), vc1, yl);
            _mm512_storeu_ps(d, yl);

            let hia = _mm256_extracti128_si256($wa, 1);
            let hib = _mm256_extracti128_si256($wb, 1);
            let mut yh = _mm512_loadu_ps(d.add(16));
            yh = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hia)), vc0, yh);
            yh = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hib)), vc1, yh);
            _mm512_storeu_ps(d.add(16), yh);
        }};
    }

    let mut off = 0usize;
    while off < FQE_BASE2_ROW_BYTES {
        let ba = _mm256_loadu_si256(b0_ptr.add(off) as *const __m256i);
        let bb = _mm256_loadu_si256(b1_ptr.add(off) as *const __m256i);
        let ybase = off * 4;
        if Q3 {
            let ra = expand_lsb16_to_32(l0_ptr.add(off >> 1));
            let rb = expand_lsb16_to_32(l1_ptr.add(off >> 1));
            let wa0 = _mm256_shuffle_epi8(
                lut,
                _mm256_or_si256(
                    _mm256_and_si256(_mm256_add_epi8(ba, ba), mask6),
                    _mm256_and_si256(ra, mask1),
                ),
            );
            let wb0 = _mm256_shuffle_epi8(
                lut,
                _mm256_or_si256(
                    _mm256_and_si256(_mm256_add_epi8(bb, bb), mask6),
                    _mm256_and_si256(rb, mask1),
                ),
            );
            axpy2_plane_zmm!(wa0, wb0, ybase);

            let wa1 = _mm256_shuffle_epi8(
                lut_alt,
                _mm256_or_si256(_mm256_and_si256(ba, maskc), _mm256_and_si256(ra, mask2)),
            );
            let wb1 = _mm256_shuffle_epi8(
                lut_alt,
                _mm256_or_si256(_mm256_and_si256(bb, maskc), _mm256_and_si256(rb, mask2)),
            );
            axpy2_plane_zmm!(wa1, wb1, ybase + 32);

            let ba_hi = _mm256_srli_epi16(ba, 4);
            let ra_hi = _mm256_srli_epi16(ra, 4);
            let bb_hi = _mm256_srli_epi16(bb, 4);
            let rb_hi = _mm256_srli_epi16(rb, 4);

            let wa2 = _mm256_shuffle_epi8(
                lut,
                _mm256_or_si256(
                    _mm256_and_si256(_mm256_add_epi8(ba_hi, ba_hi), mask6),
                    _mm256_and_si256(ra_hi, mask1),
                ),
            );
            let wb2 = _mm256_shuffle_epi8(
                lut,
                _mm256_or_si256(
                    _mm256_and_si256(_mm256_add_epi8(bb_hi, bb_hi), mask6),
                    _mm256_and_si256(rb_hi, mask1),
                ),
            );
            axpy2_plane_zmm!(wa2, wb2, ybase + 64);

            let wa3 = _mm256_shuffle_epi8(
                lut_alt,
                _mm256_or_si256(
                    _mm256_and_si256(ba_hi, maskc),
                    _mm256_and_si256(ra_hi, mask2),
                ),
            );
            let wb3 = _mm256_shuffle_epi8(
                lut_alt,
                _mm256_or_si256(
                    _mm256_and_si256(bb_hi, maskc),
                    _mm256_and_si256(rb_hi, mask2),
                ),
            );
            axpy2_plane_zmm!(wa3, wb3, ybase + 96);
        } else {
            let wa0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(ba, mask3));
            let wb0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(bb, mask3));
            axpy2_plane_zmm!(wa0, wb0, ybase);

            let wa1 = _mm256_shuffle_epi8(lut_alt, _mm256_and_si256(ba, maskc));
            let wb1 = _mm256_shuffle_epi8(lut_alt, _mm256_and_si256(bb, maskc));
            axpy2_plane_zmm!(wa1, wb1, ybase + 32);

            let ba_hi = _mm256_srli_epi16(ba, 4);
            let bb_hi = _mm256_srli_epi16(bb, 4);
            let wa2 = _mm256_shuffle_epi8(lut, _mm256_and_si256(ba_hi, mask3));
            let wb2 = _mm256_shuffle_epi8(lut, _mm256_and_si256(bb_hi, mask3));
            axpy2_plane_zmm!(wa2, wb2, ybase + 64);

            let wa3 = _mm256_shuffle_epi8(lut_alt, _mm256_and_si256(ba_hi, maskc));
            let wb3 = _mm256_shuffle_epi8(lut_alt, _mm256_and_si256(bb_hi, maskc));
            axpy2_plane_zmm!(wa3, wb3, ybase + 96);
        }
        off += 32;
    }
}

/// ZMM single-neuron exact-`f32` down-projection for `Q4` (`H = 2048`, 32 iterations).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
#[inline]
unsafe fn axpy_q4_f32_one_evex512<const NT: usize>(
    p: *const u8,
    coeffs: [f32; Q4_MAX_BATCH],
    toks: &[usize],
    y_perm: *mut f32,
) {
    use std::arch::x86_64::*;

    let t0 = toks[0];
    let t1 = if NT >= 2 { toks[1] } else { 0 };
    let t2 = if NT >= 3 { toks[2] } else { 0 };
    let t3 = if NT >= 4 { toks[3] } else { 0 };

    let c0 = coeffs[t0];
    let c1 = if NT >= 2 { coeffs[t1] } else { 0.0 };
    let c2 = if NT >= 3 { coeffs[t2] } else { 0.0 };
    let c3 = if NT >= 4 { coeffs[t3] } else { 0.0 };
    if c0 == 0.0 && c1 == 0.0 && c2 == 0.0 && c3 == 0.0 {
        return;
    }

    let vc0 = _mm512_set1_ps(c0);
    let vc1 = _mm512_set1_ps(c1);
    let vc2 = _mm512_set1_ps(c2);
    let vc3 = _mm512_set1_ps(c3);

    let y0_ptr = y_perm.add(t0 * Q4_HIDDEN);
    let y1_ptr = y_perm.add(t1 * Q4_HIDDEN);
    let y2_ptr = y_perm.add(t2 * Q4_HIDDEN);
    let y3_ptr = y_perm.add(t3 * Q4_HIDDEN);

    let lut16 = _mm256_setr_epi8(
        -27, -21, -17, -14, -11, -8, -5, -2, 2, 5, 8, 11, 14, 17, 21, 27,
        -27, -21, -17, -14, -11, -8, -5, -2, 2, 5, 8, 11, 14, 17, 21, 27,
    );
    let maskf = _mm256_set1_epi8(0x0F);

    macro_rules! axpy_plane_q4_zmm {
        ($w32:expr, $yoff:expr) => {{
            let lo = _mm256_castsi256_si128($w32);
            let hi = _mm256_extracti128_si256($w32, 1);
            let fl = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo));
            let fh = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi));
            {
                let d = y0_ptr.add($yoff);
                _mm512_storeu_ps(d, _mm512_fmadd_ps(fl, vc0, _mm512_loadu_ps(d)));
                _mm512_storeu_ps(d.add(16), _mm512_fmadd_ps(fh, vc0, _mm512_loadu_ps(d.add(16))));
            }
            if NT >= 2 {
                let d = y1_ptr.add($yoff);
                _mm512_storeu_ps(d, _mm512_fmadd_ps(fl, vc1, _mm512_loadu_ps(d)));
                _mm512_storeu_ps(d.add(16), _mm512_fmadd_ps(fh, vc1, _mm512_loadu_ps(d.add(16))));
            }
            if NT >= 3 {
                let d = y2_ptr.add($yoff);
                _mm512_storeu_ps(d, _mm512_fmadd_ps(fl, vc2, _mm512_loadu_ps(d)));
                _mm512_storeu_ps(d.add(16), _mm512_fmadd_ps(fh, vc2, _mm512_loadu_ps(d.add(16))));
            }
            if NT >= 4 {
                let d = y3_ptr.add($yoff);
                _mm512_storeu_ps(d, _mm512_fmadd_ps(fl, vc3, _mm512_loadu_ps(d)));
                _mm512_storeu_ps(d.add(16), _mm512_fmadd_ps(fh, vc3, _mm512_loadu_ps(d.add(16))));
            }
        }};
    }

    let mut off = 0usize;
    while off < FQE_Q4_ROW_BYTES {
        let raw = _mm256_loadu_si256(p.add(off) as *const __m256i);
        let w0 = _mm256_shuffle_epi8(lut16, _mm256_and_si256(raw, maskf));
        let w1 = _mm256_shuffle_epi8(lut16, _mm256_and_si256(_mm256_srli_epi16(raw, 4), maskf));
        let ybase = off * 2;
        axpy_plane_q4_zmm!(w0, ybase);
        axpy_plane_q4_zmm!(w1, ybase + 32);
        off += 32;
    }
}

/// Mask-length dispatcher for the ZMM `Q2`/`Q3` single-neuron down kernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
#[inline]
unsafe fn axpy_p23_f32_one_evex512_masked<const Q3: bool>(
    b_ptr: *const u8,
    l_ptr: *const u8,
    coeffs: [f32; Q4_MAX_BATCH],
    toks: &[usize],
    y_perm: *mut f32,
) {
    match toks.len() {
        1 => axpy_p23_f32_one_evex512::<Q3, 1>(b_ptr, l_ptr, coeffs, toks, y_perm),
        2 => axpy_p23_f32_one_evex512::<Q3, 2>(b_ptr, l_ptr, coeffs, toks, y_perm),
        3 => axpy_p23_f32_one_evex512::<Q3, 3>(b_ptr, l_ptr, coeffs, toks, y_perm),
        _ => axpy_p23_f32_one_evex512::<Q3, 4>(b_ptr, l_ptr, coeffs, toks, y_perm),
    }
}

/// Mask-length dispatcher for the ZMM `Q4` single-neuron down kernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
#[inline]
unsafe fn axpy_q4_f32_one_evex512_masked(
    p: *const u8,
    coeffs: [f32; Q4_MAX_BATCH],
    toks: &[usize],
    y_perm: *mut f32,
) {
    match toks.len() {
        1 => axpy_q4_f32_one_evex512::<1>(p, coeffs, toks, y_perm),
        2 => axpy_q4_f32_one_evex512::<2>(p, coeffs, toks, y_perm),
        3 => axpy_q4_f32_one_evex512::<3>(p, coeffs, toks, y_perm),
        _ => axpy_q4_f32_one_evex512::<4>(p, coeffs, toks, y_perm),
    }
}

macro_rules! define_dense_chunk_simd {
    (
        $(#[$attrs:meta])*
        fn $name:ident,
        $pair_p23:ident, $pair_q4:ident,
        $axpy_p23_two:ident, $axpy_p23_one:ident, $axpy_q4_one:ident
    ) => {
        $(#[$attrs])*
        unsafe fn $name<const NT: usize>(
    view: Qwen4ColdExpertView<'_>,
    weights: [f32; Q4_MAX_BATCH],
    xq: &Qwen4QuantInputBatch,
    toks: &[usize],
    j0: usize,
    j1: usize,
    swiglu_limit: Option<f32>,
    local_p23: *mut f32,
    local_q4: *mut f32,
) {
    let pf = prefetch_dist();
    match view {
        Qwen4ColdExpertView::Q3(b2, l1) => {
            if NT == 1 {
                let t0 = toks[0];
                let w0 = weights[t0];
                let y0_ptr = local_p23.add(t0 * Q4_HIDDEN);
                let mut j = j0;
                while j + 1 < j1 {
                    if pf > 0 && j + 1 + pf < j1 {
                        let jp = j + 1 + pf;
                        prefetch_range_128(
                            Qwen4ColdExpertView::base2_gate_row(b2, jp).as_ptr(),
                            FQE_BASE2_ROW_BYTES,
                        );
                        prefetch_range_128(
                            Qwen4ColdExpertView::lsb1_gate_row(l1, jp).as_ptr(),
                            FQE_LSB1_ROW_BYTES,
                        );
                        let (ub_p, _) = Qwen4ColdExpertView::base2_neuron(b2, jp);
                        let (ul_p, _) = Qwen4ColdExpertView::lsb1_neuron(l1, jp);
                        prefetch_range_128(ub_p.as_ptr(), FQE_BASE2_NEURON_STRIDE);
                        prefetch_range_128(ul_p.as_ptr(), FQE_LSB1_NEURON_STRIDE);
                    }
                    let gb0 = Qwen4ColdExpertView::base2_gate_row(b2, j);
                    let gl0 = Qwen4ColdExpertView::lsb1_gate_row(l1, j);
                    let (ub0, db0) = Qwen4ColdExpertView::base2_neuron(b2, j);
                    let (ul0, dl0) = Qwen4ColdExpertView::lsb1_neuron(l1, j);
                    let (gv0, uv0) = $pair_p23::<true, 1>(
                        gb0.as_ptr(),
                        gl0.as_ptr(),
                        view.gate_scale_at(j),
                        ub0.as_ptr(),
                        ul0.as_ptr(),
                        view.up_scale_at(j),
                        xq,
                        toks,
                    );
                    let c0 = silu_maybe_clamped(gv0[t0], swiglu_limit)
                        * uv0[t0]
                        * view.dn_scale_at(j)
                        * w0;

                    let j2 = j + 1;
                    let gb1 = Qwen4ColdExpertView::base2_gate_row(b2, j2);
                    let gl1 = Qwen4ColdExpertView::lsb1_gate_row(l1, j2);
                    let (ub1, db1) = Qwen4ColdExpertView::base2_neuron(b2, j2);
                    let (ul1, dl1) = Qwen4ColdExpertView::lsb1_neuron(l1, j2);
                    let (gv1, uv1) = $pair_p23::<true, 1>(
                        gb1.as_ptr(),
                        gl1.as_ptr(),
                        view.gate_scale_at(j2),
                        ub1.as_ptr(),
                        ul1.as_ptr(),
                        view.up_scale_at(j2),
                        xq,
                        toks,
                    );
                    let c1 = silu_maybe_clamped(gv1[t0], swiglu_limit)
                        * uv1[t0]
                        * view.dn_scale_at(j2)
                        * w0;

                    $axpy_p23_two::<true>(
                        db0.as_ptr(),
                        dl0.as_ptr(),
                        c0,
                        db1.as_ptr(),
                        dl1.as_ptr(),
                        c1,
                        y0_ptr,
                    );
                    j += 2;
                }
                if j < j1 {
                    let gb = Qwen4ColdExpertView::base2_gate_row(b2, j);
                    let gl = Qwen4ColdExpertView::lsb1_gate_row(l1, j);
                    let (ub, db) = Qwen4ColdExpertView::base2_neuron(b2, j);
                    let (ul, dl) = Qwen4ColdExpertView::lsb1_neuron(l1, j);
                    let (gvals, uvals) = $pair_p23::<true, 1>(
                        gb.as_ptr(),
                        gl.as_ptr(),
                        view.gate_scale_at(j),
                        ub.as_ptr(),
                        ul.as_ptr(),
                        view.up_scale_at(j),
                        xq,
                        toks,
                    );
                    let mut coeffs = [0.0f32; Q4_MAX_BATCH];
                    coeffs[t0] = silu_maybe_clamped(gvals[t0], swiglu_limit)
                        * uvals[t0]
                        * view.dn_scale_at(j)
                        * w0;
                    $axpy_p23_one::<true, 1>(db.as_ptr(), dl.as_ptr(), coeffs, toks, local_p23);
                }
            } else {
                for j in j0..j1 {
                    if pf > 0 && j + pf < j1 {
                        let jp = j + pf;
                        prefetch_range_128(
                            Qwen4ColdExpertView::base2_gate_row(b2, jp).as_ptr(),
                            FQE_BASE2_ROW_BYTES,
                        );
                        prefetch_range_128(
                            Qwen4ColdExpertView::lsb1_gate_row(l1, jp).as_ptr(),
                            FQE_LSB1_ROW_BYTES,
                        );
                        let (ub_p, _) = Qwen4ColdExpertView::base2_neuron(b2, jp);
                        let (ul_p, _) = Qwen4ColdExpertView::lsb1_neuron(l1, jp);
                        prefetch_range_128(ub_p.as_ptr(), FQE_BASE2_NEURON_STRIDE);
                        prefetch_range_128(ul_p.as_ptr(), FQE_LSB1_NEURON_STRIDE);
                    }
                    let gb = Qwen4ColdExpertView::base2_gate_row(b2, j);
                    let gl = Qwen4ColdExpertView::lsb1_gate_row(l1, j);
                    let (ub, db) = Qwen4ColdExpertView::base2_neuron(b2, j);
                    let (ul, dl) = Qwen4ColdExpertView::lsb1_neuron(l1, j);
                    let g_sc = view.gate_scale_at(j);
                    let u_sc = view.up_scale_at(j);
                    let dn_sc = view.dn_scale_at(j);
                    let (gvals, uvals) = $pair_p23::<true, NT>(
                        gb.as_ptr(),
                        gl.as_ptr(),
                        g_sc,
                        ub.as_ptr(),
                        ul.as_ptr(),
                        u_sc,
                        xq,
                        toks,
                    );
                    let mut coeffs = [0.0f32; Q4_MAX_BATCH];
                    for &t in toks {
                        let gs = silu_maybe_clamped(gvals[t], swiglu_limit);
                        coeffs[t] = gs * uvals[t] * dn_sc * weights[t];
                    }
                    $axpy_p23_one::<true, NT>(
                        db.as_ptr(),
                        dl.as_ptr(),
                        coeffs,
                        toks,
                        local_p23,
                    );
                }
            }
        }
        Qwen4ColdExpertView::Q2(b2) => {
            if NT == 1 {
                let t0 = toks[0];
                let w0 = weights[t0];
                let y0_ptr = local_p23.add(t0 * Q4_HIDDEN);
                let mut j = j0;
                while j + 1 < j1 {
                    if pf > 0 && j + 1 + pf < j1 {
                        let jp = j + 1 + pf;
                        prefetch_range_128(
                            Qwen4ColdExpertView::base2_gate_row(b2, jp).as_ptr(),
                            FQE_BASE2_ROW_BYTES,
                        );
                        let (ub_p, _) = Qwen4ColdExpertView::base2_neuron(b2, jp);
                        prefetch_range_128(ub_p.as_ptr(), FQE_BASE2_NEURON_STRIDE);
                    }
                    let gb0 = Qwen4ColdExpertView::base2_gate_row(b2, j);
                    let (ub0, db0) = Qwen4ColdExpertView::base2_neuron(b2, j);
                    let (gv0, uv0) = $pair_p23::<false, 1>(
                        gb0.as_ptr(),
                        std::ptr::null(),
                        view.gate_scale_at(j),
                        ub0.as_ptr(),
                        std::ptr::null(),
                        view.up_scale_at(j),
                        xq,
                        toks,
                    );
                    let c0 = silu_maybe_clamped(gv0[t0], swiglu_limit)
                        * uv0[t0]
                        * view.dn_scale_at(j)
                        * w0;

                    let j2 = j + 1;
                    let gb1 = Qwen4ColdExpertView::base2_gate_row(b2, j2);
                    let (ub1, db1) = Qwen4ColdExpertView::base2_neuron(b2, j2);
                    let (gv1, uv1) = $pair_p23::<false, 1>(
                        gb1.as_ptr(),
                        std::ptr::null(),
                        view.gate_scale_at(j2),
                        ub1.as_ptr(),
                        std::ptr::null(),
                        view.up_scale_at(j2),
                        xq,
                        toks,
                    );
                    let c1 = silu_maybe_clamped(gv1[t0], swiglu_limit)
                        * uv1[t0]
                        * view.dn_scale_at(j2)
                        * w0;

                    $axpy_p23_two::<false>(
                        db0.as_ptr(),
                        std::ptr::null(),
                        c0,
                        db1.as_ptr(),
                        std::ptr::null(),
                        c1,
                        y0_ptr,
                    );
                    j += 2;
                }
                if j < j1 {
                    let gb = Qwen4ColdExpertView::base2_gate_row(b2, j);
                    let (ub, db) = Qwen4ColdExpertView::base2_neuron(b2, j);
                    let (gvals, uvals) = $pair_p23::<false, 1>(
                        gb.as_ptr(),
                        std::ptr::null(),
                        view.gate_scale_at(j),
                        ub.as_ptr(),
                        std::ptr::null(),
                        view.up_scale_at(j),
                        xq,
                        toks,
                    );
                    let mut coeffs = [0.0f32; Q4_MAX_BATCH];
                    coeffs[t0] = silu_maybe_clamped(gvals[t0], swiglu_limit)
                        * uvals[t0]
                        * view.dn_scale_at(j)
                        * w0;
                    $axpy_p23_one::<false, 1>(
                        db.as_ptr(),
                        std::ptr::null(),
                        coeffs,
                        toks,
                        local_p23,
                    );
                }
            } else {
                for j in j0..j1 {
                    if pf > 0 && j + pf < j1 {
                        let jp = j + pf;
                        prefetch_range_128(
                            Qwen4ColdExpertView::base2_gate_row(b2, jp).as_ptr(),
                            FQE_BASE2_ROW_BYTES,
                        );
                        let (ub_p, _) = Qwen4ColdExpertView::base2_neuron(b2, jp);
                        prefetch_range_128(ub_p.as_ptr(), FQE_BASE2_NEURON_STRIDE);
                    }
                    let gb = Qwen4ColdExpertView::base2_gate_row(b2, j);
                    let (ub, db) = Qwen4ColdExpertView::base2_neuron(b2, j);
                    let g_sc = view.gate_scale_at(j);
                    let u_sc = view.up_scale_at(j);
                    let dn_sc = view.dn_scale_at(j);
                    let (gvals, uvals) = $pair_p23::<false, NT>(
                        gb.as_ptr(),
                        std::ptr::null(),
                        g_sc,
                        ub.as_ptr(),
                        std::ptr::null(),
                        u_sc,
                        xq,
                        toks,
                    );
                    let mut coeffs = [0.0f32; Q4_MAX_BATCH];
                    for &t in toks {
                        let gs = silu_maybe_clamped(gvals[t], swiglu_limit);
                        coeffs[t] = gs * uvals[t] * dn_sc * weights[t];
                    }
                    $axpy_p23_one::<false, NT>(
                        db.as_ptr(),
                        std::ptr::null(),
                        coeffs,
                        toks,
                        local_p23,
                    );
                }
            }
        }
        Qwen4ColdExpertView::Q4(q4) => {
            for j in j0..j1 {
                if pf > 0 && j + pf < j1 {
                    let jp = j + pf;
                    prefetch_range_128(
                        Qwen4ColdExpertView::q4_gate_row(q4, jp).as_ptr(),
                        FQE_Q4_ROW_BYTES,
                    );
                    let (uq_p, _) = Qwen4ColdExpertView::q4_neuron(q4, jp);
                    prefetch_range_128(uq_p.as_ptr(), FQE_Q4_NEURON_STRIDE);
                }
                let gq = Qwen4ColdExpertView::q4_gate_row(q4, j);
                let (uq, dq) = Qwen4ColdExpertView::q4_neuron(q4, j);
                let g_sc = view.gate_scale_at(j);
                let u_sc = view.up_scale_at(j);
                let dn_sc = view.dn_scale_at(j);
                let (gvals, uvals) = $pair_q4::<NT>(
                    gq.as_ptr(),
                    g_sc,
                    uq.as_ptr(),
                    u_sc,
                    xq,
                    toks,
                );
                let mut coeffs = [0.0f32; Q4_MAX_BATCH];
                for &t in toks {
                    let gs = silu_maybe_clamped(gvals[t], swiglu_limit);
                    coeffs[t] = gs * uvals[t] * dn_sc * weights[t];
                }
                $axpy_q4_one::<NT>(dq.as_ptr(), coeffs, toks, local_q4);
            }
        }
    }
}

    };
}

// VEX-256 backend (forced VEX encoding in dpbusd_vex).
define_dense_chunk_simd!(
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,avxvnni")]
    fn run_dense_chunk_vex_nt,
    dot_pair_p23_vnni_nt, dot_pair_q4_vnni_nt,
    axpy_p23_f32_two_nt1, axpy_p23_f32_one_nt, axpy_q4_f32_one_nt
);

// EVEX-256 backend (AVX512F + AVX512VL + AVX512-VNNI; does not require VEX AVX-VNNI).
define_dense_chunk_simd!(
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512vnni")]
    fn run_dense_chunk_evex_nt,
    dot_pair_p23_evex_nt, dot_pair_q4_evex_nt,
    axpy_p23_f32_two_nt1, axpy_p23_f32_one_nt, axpy_q4_f32_one_nt
);

// EVEX-512 backend: ZMM gate/up dot with shared AVX2/FMA down in Milestone I.
define_dense_chunk_simd!(
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
    fn run_dense_chunk_evex512_nt,
    dot_pair_p23_evex512_nt, dot_pair_q4_evex512_nt,
    axpy_p23_f32_two_evex512, axpy_p23_f32_one_evex512, axpy_q4_f32_one_evex512
);

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn axpy_p23_f32_one_masked<const Q3: bool>(
    b_ptr: *const u8,
    l_ptr: *const u8,
    coeffs: [f32; Q4_MAX_BATCH],
    toks: &[usize],
    y_perm: *mut f32,
) {
    match toks.len() {
        1 => axpy_p23_f32_one_nt::<Q3, 1>(b_ptr, l_ptr, coeffs, toks, y_perm),
        2 => axpy_p23_f32_one_nt::<Q3, 2>(b_ptr, l_ptr, coeffs, toks, y_perm),
        3 => axpy_p23_f32_one_nt::<Q3, 3>(b_ptr, l_ptr, coeffs, toks, y_perm),
        _ => axpy_p23_f32_one_nt::<Q3, 4>(b_ptr, l_ptr, coeffs, toks, y_perm),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn axpy_q4_f32_one_masked(
    p: *const u8,
    coeffs: [f32; Q4_MAX_BATCH],
    toks: &[usize],
    y_perm: *mut f32,
) {
    match toks.len() {
        1 => axpy_q4_f32_one_nt::<1>(p, coeffs, toks, y_perm),
        2 => axpy_q4_f32_one_nt::<2>(p, coeffs, toks, y_perm),
        3 => axpy_q4_f32_one_nt::<3>(p, coeffs, toks, y_perm),
        _ => axpy_q4_f32_one_nt::<4>(p, coeffs, toks, y_perm),
    }
}

// =========================================================================
// Portable Bit-Compatible Scalar Fallback Kernels (`H = 2048`, ARM64 / Non-VNNI)
// =========================================================================

#[inline]
fn dot_p23_scalar_masked<const Q3: bool>(
    b: &[u8],
    l: Option<&[u8]>,
    sc: f32,
    xq: &Qwen4QuantInputBatch,
    toks: &[usize],
) -> [f32; Q4_MAX_BATCH] {
    let nt = toks.len();
    let mut acc = [0i32; Q4_MAX_BATCH];
    if Q3 {
        let l_sl = l.expect("LSB-1b row required for Q3");
        for g in 0..FQE_NUM_P23_G128 {
            let b32 = &b[g * 32..(g + 1) * 32];
            let r16 = &l_sl[g * 16..(g + 1) * 16];
            let mut r32 = [0u8; 32];
            for k in 0..8 {
                r32[4 * k] = r16[2 * k];
                r32[4 * k + 1] = r16[2 * k + 1];
                r32[4 * k + 2] = r16[2 * k] >> 2;
                r32[4 * k + 3] = r16[2 * k + 1] >> 2;
            }
            let xbase = g * 128;
            for st in 0..nt {
                let t = toks[st];
                let xp = &xq.x_p23[t][xbase..xbase + 128];
                let mut s = 0i32;
                for j in 0..32 {
                    let bv = b32[j];
                    let rv = r32[j];
                    let c0 = (((bv & 3) << 1) | (rv & 1)) as usize;
                    let c1 = ((((bv >> 2) & 3) << 1) | ((rv >> 1) & 1)) as usize;
                    let c2 = ((((bv >> 4) & 3) << 1) | ((rv >> 4) & 1)) as usize;
                    let c3 = ((((bv >> 6) & 3) << 1) | ((rv >> 5) & 1)) as usize;
                    s += (LLOYD_Q3_I8[c0] as i32) * (xp[j] as i32);
                    s += (LLOYD_Q3_I8[c1] as i32) * (xp[32 + j] as i32);
                    s += (LLOYD_Q3_I8[c2] as i32) * (xp[64 + j] as i32);
                    s += (LLOYD_Q3_I8[c3] as i32) * (xp[96 + j] as i32);
                }
                acc[st] += s;
            }
        }
    } else {
        for g in 0..FQE_NUM_P23_G128 {
            let b32 = &b[g * 32..(g + 1) * 32];
            let xbase = g * 128;
            for st in 0..nt {
                let t = toks[st];
                let xp = &xq.x_p23[t][xbase..xbase + 128];
                let mut s = 0i32;
                for j in 0..32 {
                    let bv = b32[j];
                    s += (PROG_BASE2_I8[(bv & 3) as usize] as i32) * (xp[j] as i32);
                    s += (PROG_BASE2_I8[((bv >> 2) & 3) as usize] as i32) * (xp[32 + j] as i32);
                    s += (PROG_BASE2_I8[((bv >> 4) & 3) as usize] as i32) * (xp[64 + j] as i32);
                    s += (PROG_BASE2_I8[((bv >> 6) & 3) as usize] as i32) * (xp[96 + j] as i32);
                }
                acc[st] += s;
            }
        }
    }
    let mut res = [0.0f32; Q4_MAX_BATCH];
    for st in 0..nt {
        let t = toks[st];
        res[t] = (acc[st] as f32) * (sc * xq.inv_sc[t]);
    }
    res
}

#[inline]
fn axpy_p23_scalar_masked<const Q3: bool>(
    b: &[u8],
    l: Option<&[u8]>,
    coeffs: [f32; Q4_MAX_BATCH],
    toks: &[usize],
    y_perm: &mut [f32],
) {
    if Q3 {
        let l_sl = l.expect("LSB-1b row required for Q3");
        for g in 0..FQE_NUM_P23_G128 {
            let b32 = &b[g * 32..(g + 1) * 32];
            let r16 = &l_sl[g * 16..(g + 1) * 16];
            let mut r32 = [0u8; 32];
            for k in 0..8 {
                r32[4 * k] = r16[2 * k];
                r32[4 * k + 1] = r16[2 * k + 1];
                r32[4 * k + 2] = r16[2 * k] >> 2;
                r32[4 * k + 3] = r16[2 * k + 1] >> 2;
            }
            let ybase = g * 128;
            for &t in toks {
                let c = coeffs[t];
                if c == 0.0 {
                    continue;
                }
                let y = &mut y_perm[t * Q4_HIDDEN + ybase..t * Q4_HIDDEN + ybase + 128];
                for j in 0..32 {
                    let bv = b32[j];
                    let rv = r32[j];
                    let c0 = (((bv & 3) << 1) | (rv & 1)) as usize;
                    let c1 = ((((bv >> 2) & 3) << 1) | ((rv >> 1) & 1)) as usize;
                    let c2 = ((((bv >> 4) & 3) << 1) | ((rv >> 4) & 1)) as usize;
                    let c3 = ((((bv >> 6) & 3) << 1) | ((rv >> 5) & 1)) as usize;
                    y[j] += c * (LLOYD_Q3_I8[c0] as f32);
                    y[32 + j] += c * (LLOYD_Q3_I8[c1] as f32);
                    y[64 + j] += c * (LLOYD_Q3_I8[c2] as f32);
                    y[96 + j] += c * (LLOYD_Q3_I8[c3] as f32);
                }
            }
        }
    } else {
        for g in 0..FQE_NUM_P23_G128 {
            let b32 = &b[g * 32..(g + 1) * 32];
            let ybase = g * 128;
            for &t in toks {
                let c = coeffs[t];
                if c == 0.0 {
                    continue;
                }
                let y = &mut y_perm[t * Q4_HIDDEN + ybase..t * Q4_HIDDEN + ybase + 128];
                for j in 0..32 {
                    let bv = b32[j];
                    y[j] += c * (PROG_BASE2_I8[(bv & 3) as usize] as f32);
                    y[32 + j] += c * (PROG_BASE2_I8[((bv >> 2) & 3) as usize] as f32);
                    y[64 + j] += c * (PROG_BASE2_I8[((bv >> 4) & 3) as usize] as f32);
                    y[96 + j] += c * (PROG_BASE2_I8[((bv >> 6) & 3) as usize] as f32);
                }
            }
        }
    }
}

#[inline]
fn dot_q4_scalar_masked(
    p: &[u8],
    sc: f32,
    xq: &Qwen4QuantInputBatch,
    toks: &[usize],
) -> [f32; Q4_MAX_BATCH] {
    let nt = toks.len();
    let mut acc = [0i32; Q4_MAX_BATCH];
    for g in 0..FQE_NUM_Q4_G64 {
        let chunk = &p[g * 32..(g + 1) * 32];
        let xbase = g * 64;
        for st in 0..nt {
            let t = toks[st];
            let xp = &xq.x_q4[t][xbase..xbase + 64];
            let mut s = 0i32;
            for j in 0..32 {
                let byte = chunk[j];
                let lo = (byte & 0x0F) as usize;
                let hi = ((byte >> 4) & 0x0F) as usize;
                s += (LLOYD_Q4_I8[lo] as i32) * (xp[j] as i32);
                s += (LLOYD_Q4_I8[hi] as i32) * (xp[32 + j] as i32);
            }
            acc[st] += s;
        }
    }
    let mut res = [0.0f32; Q4_MAX_BATCH];
    for st in 0..nt {
        let t = toks[st];
        res[t] = (acc[st] as f32) * (sc * xq.inv_sc[t]);
    }
    res
}

#[inline]
fn axpy_q4_scalar_masked(
    p: &[u8],
    coeffs: [f32; Q4_MAX_BATCH],
    toks: &[usize],
    y_perm: &mut [f32],
) {
    for g in 0..FQE_NUM_Q4_G64 {
        let chunk = &p[g * 32..(g + 1) * 32];
        let ybase = g * 64;
        for &t in toks {
            let c = coeffs[t];
            if c == 0.0 {
                continue;
            }
            let y = &mut y_perm[t * Q4_HIDDEN + ybase..t * Q4_HIDDEN + ybase + 64];
            for j in 0..32 {
                let byte = chunk[j];
                let lo = (byte & 0x0F) as usize;
                let hi = ((byte >> 4) & 0x0F) as usize;
                y[j] += c * (LLOYD_Q4_I8[lo] as f32);
                y[32 + j] += c * (LLOYD_Q4_I8[hi] as f32);
            }
        }
    }
}

#[inline(always)]
fn decode_tok_mask(tok_mask: u8, batch: usize) -> ([usize; Q4_MAX_BATCH], usize) {
    let mut list = [0usize; Q4_MAX_BATCH];
    let mut cnt = 0usize;
    for t in 0..batch.min(Q4_MAX_BATCH) {
        if (tok_mask & (1u8 << t)) != 0 {
            list[cnt] = t;
            cnt += 1;
        }
    }
    (list, cnt)
}

// =========================================================================
// Backend-Specific Hot-Loop Helpers (chosen once at the top level)
// =========================================================================

#[inline]
fn stage1_dot_scalar(
    view: Qwen4ColdExpertView<'_>,
    j: usize,
    sc: f32,
    xq: &Qwen4QuantInputBatch,
    toks: &[usize],
) -> [f32; Q4_MAX_BATCH] {
    match view {
        Qwen4ColdExpertView::Q2(b2) => {
            let row = Qwen4ColdExpertView::base2_gate_row(b2, j);
            dot_p23_scalar_masked::<false>(row, None, sc, xq, toks)
        }
        Qwen4ColdExpertView::Q3(b2, l1) => {
            let rb = Qwen4ColdExpertView::base2_gate_row(b2, j);
            let rl = Qwen4ColdExpertView::lsb1_gate_row(l1, j);
            dot_p23_scalar_masked::<true>(rb, Some(rl), sc, xq, toks)
        }
        Qwen4ColdExpertView::Q4(q4) => {
            let row = Qwen4ColdExpertView::q4_gate_row(q4, j);
            dot_q4_scalar_masked(row, sc, xq, toks)
        }
    }
}

fn stage1_range_scalar(
    r0: usize,
    r1: usize,
    experts: &[(Qwen4ColdExpertView<'_>, u8, [f32; Q4_MAX_BATCH])],
    active_idx: &[usize],
    tok_lists: &[[usize; Q4_MAX_BATCH]],
    tok_lens: &[usize],
    xq: &Qwen4QuantInputBatch,
    g_base: *mut f32,
    s_base: *mut (f32, u16),
    swiglu_limit: Option<f32>,
    batch: usize,
) {
    for global in r0..r1 {
        let ei = global / Q4_MOE_INTER;
        let j = global % Q4_MOE_INTER;
        let view = experts[active_idx[ei]].0;
        let toks = &tok_lists[ei][..tok_lens[ei]];
        let imp = view.imp_at(j);
        let sc = view.gate_scale_at(j);
        let vals = stage1_dot_scalar(view, j, sc, xq, toks);
        let mut max_sc = 0.0f32;
        for &t in toks {
            let gs = silu_maybe_clamped(vals[t], swiglu_limit);
            unsafe {
                *g_base.add((ei * batch + t) * Q4_MOE_INTER + j) = gs;
            }
            max_sc = max_sc.max(gs.abs() * imp);
        }
        unsafe {
            *s_base.add(global) = (max_sc, j as u16);
        }
    }
}

#[cfg(target_arch = "x86_64")]
macro_rules! define_stage1_range_simd {
    ($(#[$attrs:meta])* fn $name:ident, $p23:ident, $q4:ident) => {
        $(#[$attrs])*
        unsafe fn $name(
            r0: usize,
            r1: usize,
            experts: &[(Qwen4ColdExpertView<'_>, u8, [f32; Q4_MAX_BATCH])],
            active_idx: &[usize],
            tok_lists: &[[usize; Q4_MAX_BATCH]],
            tok_lens: &[usize],
            xq: &Qwen4QuantInputBatch,
            g_base: *mut f32,
            s_base: *mut (f32, u16),
            swiglu_limit: Option<f32>,
            batch: usize,
        ) {
            for global in r0..r1 {
                let ei = global / Q4_MOE_INTER;
                let j = global % Q4_MOE_INTER;
                let view = experts[active_idx[ei]].0;
                let toks = &tok_lists[ei][..tok_lens[ei]];
                let imp = view.imp_at(j);
                let sc = view.gate_scale_at(j);
                let vals = match view {
                    Qwen4ColdExpertView::Q2(b2) => {
                        let row = Qwen4ColdExpertView::base2_gate_row(b2, j);
                        $p23::<false>(row.as_ptr(), std::ptr::null(), sc, xq, toks)
                    }
                    Qwen4ColdExpertView::Q3(b2, l1) => {
                        let rb = Qwen4ColdExpertView::base2_gate_row(b2, j);
                        let rl = Qwen4ColdExpertView::lsb1_gate_row(l1, j);
                        $p23::<true>(rb.as_ptr(), rl.as_ptr(), sc, xq, toks)
                    }
                    Qwen4ColdExpertView::Q4(q4) => {
                        let row = Qwen4ColdExpertView::q4_gate_row(q4, j);
                        $q4(row.as_ptr(), sc, xq, toks)
                    }
                };
                let mut max_sc = 0.0f32;
                for &t in toks {
                    let gs = silu_maybe_clamped(vals[t], swiglu_limit);
                    *g_base.add((ei * batch + t) * Q4_MOE_INTER + j) = gs;
                    max_sc = max_sc.max(gs.abs() * imp);
                }
                *s_base.add(global) = (max_sc, j as u16);
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
define_stage1_range_simd!(
    #[target_feature(enable = "avx2,fma,avxvnni")]
    fn stage1_range_vex, dot_p23_vnni_masked, dot_q4_vnni_masked
);

#[cfg(target_arch = "x86_64")]
define_stage1_range_simd!(
    #[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512vnni")]
    fn stage1_range_evex, dot_p23_evex_masked, dot_q4_evex_masked
);

#[cfg(target_arch = "x86_64")]
define_stage1_range_simd!(
    #[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
    fn stage1_range_evex512, dot_p23_evex512_masked, dot_q4_evex512_masked
);

fn stage2_range_scalar(
    i0: usize,
    i1: usize,
    experts: &[(Qwen4ColdExpertView<'_>, u8, [f32; Q4_MAX_BATCH])],
    active_idx: &[usize],
    tok_lists: &[[usize; Q4_MAX_BATCH]],
    tok_lens: &[usize],
    tasks: &[(u16, u16)],
    xq: &Qwen4QuantInputBatch,
    g_base: *const f32,
    batch: usize,
    local_p23: *mut f32,
    local_q4: *mut f32,
) {
    let mut idx = i0;
    while idx < i1 {
        let ei = tasks[idx].0 as usize;
        let j = tasks[idx].1 as usize;
        let src = &experts[active_idx[ei]];
        let view = src.0;
        let weights = src.2;
        let toks = &tok_lists[ei][..tok_lens[ei]];
        let dn_sc = view.dn_scale_at(j);
        let mut coeffs = [0.0f32; Q4_MAX_BATCH];
        match view {
            Qwen4ColdExpertView::Q2(b2) => {
                let (ub, db) = Qwen4ColdExpertView::base2_neuron(b2, j);
                let uvals = dot_p23_scalar_masked::<false>(ub, None, view.up_scale_at(j), xq, toks);
                for &t in toks {
                    let gs = unsafe { *g_base.add((ei * batch + t) * Q4_MOE_INTER + j) };
                    coeffs[t] = gs * uvals[t] * dn_sc * weights[t];
                }
                let y = unsafe { std::slice::from_raw_parts_mut(local_p23, batch * Q4_HIDDEN) };
                axpy_p23_scalar_masked::<false>(db, None, coeffs, toks, y);
            }
            Qwen4ColdExpertView::Q3(b2, l1) => {
                let (ub, db) = Qwen4ColdExpertView::base2_neuron(b2, j);
                let (ul, dl) = Qwen4ColdExpertView::lsb1_neuron(l1, j);
                let uvals = dot_p23_scalar_masked::<true>(ub, Some(ul), view.up_scale_at(j), xq, toks);
                for &t in toks {
                    let gs = unsafe { *g_base.add((ei * batch + t) * Q4_MOE_INTER + j) };
                    coeffs[t] = gs * uvals[t] * dn_sc * weights[t];
                }
                let y = unsafe { std::slice::from_raw_parts_mut(local_p23, batch * Q4_HIDDEN) };
                axpy_p23_scalar_masked::<true>(db, Some(dl), coeffs, toks, y);
            }
            Qwen4ColdExpertView::Q4(q4) => {
                let (uq, dq) = Qwen4ColdExpertView::q4_neuron(q4, j);
                let uvals = dot_q4_scalar_masked(uq, view.up_scale_at(j), xq, toks);
                for &t in toks {
                    let gs = unsafe { *g_base.add((ei * batch + t) * Q4_MOE_INTER + j) };
                    coeffs[t] = gs * uvals[t] * dn_sc * weights[t];
                }
                let y = unsafe { std::slice::from_raw_parts_mut(local_q4, batch * Q4_HIDDEN) };
                axpy_q4_scalar_masked(dq, coeffs, toks, y);
            }
        }
        idx += 1;
    }
}

#[cfg(target_arch = "x86_64")]
macro_rules! define_stage2_range_simd {
    (
        $(#[$attrs:meta])*
        fn $name:ident, $p23_masked:ident, $q4_masked:ident,
        $axpy_p23_two:ident, $axpy_p23_one_masked:ident, $axpy_q4_one_masked:ident
    ) => {
        $(#[$attrs])*
        unsafe fn $name(
            i0: usize,
            i1: usize,
            experts: &[(Qwen4ColdExpertView<'_>, u8, [f32; Q4_MAX_BATCH])],
            active_idx: &[usize],
            tok_lists: &[[usize; Q4_MAX_BATCH]],
            tok_lens: &[usize],
            tasks: &[(u16, u16)],
            xq: &Qwen4QuantInputBatch,
            g_base: *const f32,
            batch: usize,
            local_p23: *mut f32,
            local_q4: *mut f32,
        ) {
            let mut idx = i0;
            while idx < i1 {
                let ei = tasks[idx].0 as usize;
                let j = tasks[idx].1 as usize;
                let src = &experts[active_idx[ei]];
                let view = src.0;
                let weights = src.2;
                let toks = &tok_lists[ei][..tok_lens[ei]];
                let dn_sc = view.dn_scale_at(j);
                let mut coeffs = [0.0f32; Q4_MAX_BATCH];

                // Fast 2-neuron fused axpy for the 70%-common NT == 1 Q3/Q2 case
                if toks.len() == 1
                    && idx + 1 < i1
                    && tasks[idx + 1].0 as usize == ei
                {
                    let t0 = toks[0];
                    let w0 = weights[t0];
                    let j2 = tasks[idx + 1].1 as usize;
                    match view {
                        Qwen4ColdExpertView::Q3(b2, l1) => {
                            let (ub0, db0) = Qwen4ColdExpertView::base2_neuron(b2, j);
                            let (ul0, dl0) = Qwen4ColdExpertView::lsb1_neuron(l1, j);
                            let uv0 = $p23_masked::<true>(
                                ub0.as_ptr(), ul0.as_ptr(), view.up_scale_at(j), xq, toks,
                            );
                            let gs0 = *g_base.add((ei * batch + t0) * Q4_MOE_INTER + j);
                            let c0 = gs0 * uv0[t0] * dn_sc * w0;

                            let (ub1, db1) = Qwen4ColdExpertView::base2_neuron(b2, j2);
                            let (ul1, dl1) = Qwen4ColdExpertView::lsb1_neuron(l1, j2);
                            let uv1 = $p23_masked::<true>(
                                ub1.as_ptr(), ul1.as_ptr(), view.up_scale_at(j2), xq, toks,
                            );
                            let gs1 = *g_base.add((ei * batch + t0) * Q4_MOE_INTER + j2);
                            let c1 = gs1 * uv1[t0] * view.dn_scale_at(j2) * w0;

                            $axpy_p23_two::<true>(
                                db0.as_ptr(), dl0.as_ptr(), c0,
                                db1.as_ptr(), dl1.as_ptr(), c1,
                                local_p23.add(t0 * Q4_HIDDEN),
                            );
                            idx += 2;
                            continue;
                        }
                        Qwen4ColdExpertView::Q2(b2) => {
                            let (ub0, db0) = Qwen4ColdExpertView::base2_neuron(b2, j);
                            let uv0 = $p23_masked::<false>(
                                ub0.as_ptr(), std::ptr::null(), view.up_scale_at(j), xq, toks,
                            );
                            let gs0 = *g_base.add((ei * batch + t0) * Q4_MOE_INTER + j);
                            let c0 = gs0 * uv0[t0] * dn_sc * w0;

                            let (ub1, db1) = Qwen4ColdExpertView::base2_neuron(b2, j2);
                            let uv1 = $p23_masked::<false>(
                                ub1.as_ptr(), std::ptr::null(), view.up_scale_at(j2), xq, toks,
                            );
                            let gs1 = *g_base.add((ei * batch + t0) * Q4_MOE_INTER + j2);
                            let c1 = gs1 * uv1[t0] * view.dn_scale_at(j2) * w0;

                            $axpy_p23_two::<false>(
                                db0.as_ptr(), std::ptr::null(), c0,
                                db1.as_ptr(), std::ptr::null(), c1,
                                local_p23.add(t0 * Q4_HIDDEN),
                            );
                            idx += 2;
                            continue;
                        }
                        Qwen4ColdExpertView::Q4(_) => {}
                    }
                }

                match view {
                    Qwen4ColdExpertView::Q2(b2) => {
                        let (ub, db) = Qwen4ColdExpertView::base2_neuron(b2, j);
                        let uvals = $p23_masked::<false>(
                            ub.as_ptr(), std::ptr::null(), view.up_scale_at(j), xq, toks,
                        );
                        for &t in toks {
                            let gs = *g_base.add((ei * batch + t) * Q4_MOE_INTER + j);
                            coeffs[t] = gs * uvals[t] * dn_sc * weights[t];
                        }
                        $axpy_p23_one_masked::<false>(
                            db.as_ptr(), std::ptr::null(), coeffs, toks, local_p23,
                        );
                    }
                    Qwen4ColdExpertView::Q3(b2, l1) => {
                        let (ub, db) = Qwen4ColdExpertView::base2_neuron(b2, j);
                        let (ul, dl) = Qwen4ColdExpertView::lsb1_neuron(l1, j);
                        let uvals = $p23_masked::<true>(
                            ub.as_ptr(), ul.as_ptr(), view.up_scale_at(j), xq, toks,
                        );
                        for &t in toks {
                            let gs = *g_base.add((ei * batch + t) * Q4_MOE_INTER + j);
                            coeffs[t] = gs * uvals[t] * dn_sc * weights[t];
                        }
                        $axpy_p23_one_masked::<true>(
                            db.as_ptr(), dl.as_ptr(), coeffs, toks, local_p23,
                        );
                    }
                    Qwen4ColdExpertView::Q4(q4) => {
                        let (uq, dq) = Qwen4ColdExpertView::q4_neuron(q4, j);
                        let uvals = $q4_masked(uq.as_ptr(), view.up_scale_at(j), xq, toks);
                        for &t in toks {
                            let gs = *g_base.add((ei * batch + t) * Q4_MOE_INTER + j);
                            coeffs[t] = gs * uvals[t] * dn_sc * weights[t];
                        }
                        $axpy_q4_one_masked(dq.as_ptr(), coeffs, toks, local_q4);
                    }
                }
                idx += 1;
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
define_stage2_range_simd!(
    #[target_feature(enable = "avx2,fma,avxvnni")]
    fn stage2_range_vex, dot_p23_vnni_masked, dot_q4_vnni_masked,
    axpy_p23_f32_two_nt1, axpy_p23_f32_one_masked, axpy_q4_f32_one_masked
);

#[cfg(target_arch = "x86_64")]
define_stage2_range_simd!(
    #[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512vnni")]
    fn stage2_range_evex, dot_p23_evex_masked, dot_q4_evex_masked,
    axpy_p23_f32_two_nt1, axpy_p23_f32_one_masked, axpy_q4_f32_one_masked
);

#[cfg(target_arch = "x86_64")]
define_stage2_range_simd!(
    #[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
    fn stage2_range_evex512, dot_p23_evex512_masked, dot_q4_evex512_masked,
    axpy_p23_f32_two_evex512, axpy_p23_f32_one_evex512_masked, axpy_q4_f32_one_evex512_masked
);

// Public Cold-RAM MoE Execution Entry Points
// =========================================================================

/// Execute a batch of cold-RAM `Qwen4-35B-A3B` experts (`Q2`, `Q3`, and/or `Q4` in any mix)
/// across `pool`, honoring per-expert `tok_mask` and per-token router weights, and accumulating
/// (`+=`) into `y_rot_out[0..batch * 2048]` (canonical WHT-rotated output space).
///
/// Uses a zero-allocation thread-local `Qwen4CpuScratch` and exact unclamped `silu(x)`.
/// Default 2D-35% sparsity is `keep_k = Q4_DEFAULT_KEEP_K` (`180`).
pub fn run_qwen4_cold_experts_masked_add(
    pool: &CpuSpinPool,
    experts: &[(Qwen4ColdExpertView<'_>, u8, [f32; Q4_MAX_BATCH])],
    xq: &Qwen4QuantInputBatch,
    keep_k: usize,
    n_threads: usize,
    y_rot_out: &mut [f32],
) {
    QWEN4_TLS_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        run_qwen4_cold_experts_masked_add_with_scratch(
            pool,
            &mut scratch,
            experts,
            xq,
            keep_k,
            n_threads,
            None,
            y_rot_out,
        );
    });
}

/// Simple entry point with an explicitly forced backend (validated against the real CPU).
/// Intended for tests and benchmarks; unsupported forced backends panic with the missing ISA list.
#[allow(clippy::too_many_arguments)]
pub fn run_qwen4_cold_experts_masked_add_with_backend(
    pool: &CpuSpinPool,
    experts: &[(Qwen4ColdExpertView<'_>, u8, [f32; Q4_MAX_BATCH])],
    xq: &Qwen4QuantInputBatch,
    keep_k: usize,
    n_threads: usize,
    backend: CpuColdBackend,
    y_rot_out: &mut [f32],
) {
    QWEN4_TLS_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        run_qwen4_cold_experts_masked_add_with_scratch_and_backend(
            pool,
            &mut scratch,
            experts,
            xq,
            keep_k,
            n_threads,
            None,
            backend,
            y_rot_out,
        );
    });
}

/// Configured zero-allocation entry point with explicit `Qwen4CpuScratch` and optional `swiglu_limit`.
/// Backend is resolved once here: `FLACT_CPU_BACKEND=scalar|vex256|evex256|evex512|auto` or auto-selection.
#[allow(clippy::too_many_arguments)]
pub fn run_qwen4_cold_experts_masked_add_with_scratch(
    pool: &CpuSpinPool,
    scratch: &mut Qwen4CpuScratch,
    experts: &[(Qwen4ColdExpertView<'_>, u8, [f32; Q4_MAX_BATCH])],
    xq: &Qwen4QuantInputBatch,
    keep_k: usize,
    n_threads: usize,
    swiglu_limit: Option<f32>,
    y_rot_out: &mut [f32],
) {
    let backend = resolve_cpu_cold_backend();
    run_qwen4_cold_experts_masked_add_impl(
        pool,
        scratch,
        experts,
        xq,
        keep_k,
        n_threads,
        swiglu_limit,
        backend,
        y_rot_out,
    );
}

/// Configured zero-allocation entry point with an explicitly forced backend.
/// The backend is validated against the real CPU once at the top level; the hot loops
/// then use that backend without any per-row ISA detection.
#[allow(clippy::too_many_arguments)]
pub fn run_qwen4_cold_experts_masked_add_with_scratch_and_backend(
    pool: &CpuSpinPool,
    scratch: &mut Qwen4CpuScratch,
    experts: &[(Qwen4ColdExpertView<'_>, u8, [f32; Q4_MAX_BATCH])],
    xq: &Qwen4QuantInputBatch,
    keep_k: usize,
    n_threads: usize,
    swiglu_limit: Option<f32>,
    backend: CpuColdBackend,
    y_rot_out: &mut [f32],
) {
    if let Err(e) = backend.validate(CpuIsaFeatures::detect()) {
        panic!("forced CPU cold backend is not supported on this CPU: {e}");
    }
    run_qwen4_cold_experts_masked_add_impl(
        pool,
        scratch,
        experts,
        xq,
        keep_k,
        n_threads,
        swiglu_limit,
        backend,
        y_rot_out,
    );
}

#[allow(clippy::too_many_arguments)]
fn run_qwen4_cold_experts_masked_add_impl(
    pool: &CpuSpinPool,
    scratch: &mut Qwen4CpuScratch,
    experts: &[(Qwen4ColdExpertView<'_>, u8, [f32; Q4_MAX_BATCH])],
    xq: &Qwen4QuantInputBatch,
    keep_k: usize,
    n_threads: usize,
    swiglu_limit: Option<f32>,
    backend: CpuColdBackend,
    y_rot_out: &mut [f32],
) {
    let batch = xq.batch;
    if experts.is_empty() || batch == 0 || keep_k == 0 {
        return;
    }
    assert!(
        y_rot_out.len() >= batch * Q4_HIDDEN,
        "y_rot_out too short: {} < {}",
        y_rot_out.len(),
        batch * Q4_HIDDEN
    );

    scratch.active_idx.clear();
    scratch.tok_lists.clear();
    scratch.tok_lens.clear();
    let mut has_p23 = false;
    let mut has_q4 = false;

    for (i, &(view, tok_mask, _)) in experts.iter().enumerate() {
        let (list, cnt) = decode_tok_mask(tok_mask, batch);
        if cnt > 0 {
            view.validate();
            if view.is_q4() {
                has_q4 = true;
            } else {
                has_p23 = true;
            }
            scratch.active_idx.push(i);
            scratch.tok_lists.push(list);
            scratch.tok_lens.push(cnt);
        }
    }

    let n_exp = scratch.active_idx.len();
    if n_exp == 0 {
        return;
    }

    let nt = n_threads.min(pool.max_threads()).max(1);
    let k = keep_k.min(Q4_MOE_INTER);
    let total_rows = n_exp * Q4_MOE_INTER;
    let stride_y = batch * Q4_HIDDEN;

    // =================================================================
    // Fast Path: Fused Single-Pass Dense (`keep_k == 512`)
    // ZERO Stage 1/1.5 buffers, ONE SINGLE `pool.run()` barrier!
    // =================================================================
    if k == Q4_MOE_INTER {
        scratch.ensure_capacity_dense(batch, nt, has_p23, has_q4);
        let active_idx_ref = scratch.active_idx.as_slice();
        let tok_lists_ref = scratch.tok_lists.as_slice();
        let tok_lens_ref = scratch.tok_lens.as_slice();
        let p23_base = scratch.partials_p23.as_mut_ptr() as usize;
        let q4_base = scratch.partials_q4.as_mut_ptr() as usize;
        // Chunk size always divides Q4_MOE_INTER (512), so every chunk belongs to a single expert.
        let chunk = if n_exp <= 2 { 8usize } else { 16usize };
        let next_n = AtomicUsize::new(0);

        pool.run(nt, &|tid, _| {
            let local_p23 = if has_p23 {
                let sl = unsafe {
                    std::slice::from_raw_parts_mut(
                        (p23_base as *mut f32).add(tid * stride_y),
                        stride_y,
                    )
                };
                sl.fill(0.0);
                sl
            } else {
                &mut []
            };
            let local_q4 = if has_q4 {
                let sl = unsafe {
                    std::slice::from_raw_parts_mut(
                        (q4_base as *mut f32).add(tid * stride_y),
                        stride_y,
                    )
                };
                sl.fill(0.0);
                sl
            } else {
                &mut []
            };

            // Backend is matched once per worker, outside the chunk loop.
            macro_rules! dense_chunk_fetch {
                () => {{
                    let g0 = next_n.fetch_add(chunk, Ordering::Relaxed);
                    if g0 >= total_rows {
                        break;
                    }
                    let ei = g0 / Q4_MOE_INTER;
                    let j0 = g0 % Q4_MOE_INTER;
                    let j1 = (j0 + chunk).min(Q4_MOE_INTER);
                    let src = &experts[active_idx_ref[ei]];
                    let view = src.0;
                    let weights = src.2;
                    let toks = &tok_lists_ref[ei][..tok_lens_ref[ei]];
                    (view, weights, toks, j0, j1)
                }};
            }

            match backend {
                #[cfg(target_arch = "x86_64")]
                CpuColdBackend::Evex256 => unsafe {
                    loop {
                        let (view, weights, toks, j0, j1) = dense_chunk_fetch!();
                        match toks.len() {
                            1 => run_dense_chunk_evex_nt::<1>(
                                view, weights, xq, toks, j0, j1, swiglu_limit,
                                local_p23.as_mut_ptr(), local_q4.as_mut_ptr(),
                            ),
                            2 => run_dense_chunk_evex_nt::<2>(
                                view, weights, xq, toks, j0, j1, swiglu_limit,
                                local_p23.as_mut_ptr(), local_q4.as_mut_ptr(),
                            ),
                            3 => run_dense_chunk_evex_nt::<3>(
                                view, weights, xq, toks, j0, j1, swiglu_limit,
                                local_p23.as_mut_ptr(), local_q4.as_mut_ptr(),
                            ),
                            _ => run_dense_chunk_evex_nt::<4>(
                                view, weights, xq, toks, j0, j1, swiglu_limit,
                                local_p23.as_mut_ptr(), local_q4.as_mut_ptr(),
                            ),
                        }
                    }
                },
                #[cfg(target_arch = "x86_64")]
                CpuColdBackend::Evex512 => unsafe {
                    loop {
                        let (view, weights, toks, j0, j1) = dense_chunk_fetch!();
                        match toks.len() {
                            1 => run_dense_chunk_evex512_nt::<1>(
                                view, weights, xq, toks, j0, j1, swiglu_limit,
                                local_p23.as_mut_ptr(), local_q4.as_mut_ptr(),
                            ),
                            2 => run_dense_chunk_evex512_nt::<2>(
                                view, weights, xq, toks, j0, j1, swiglu_limit,
                                local_p23.as_mut_ptr(), local_q4.as_mut_ptr(),
                            ),
                            3 => run_dense_chunk_evex512_nt::<3>(
                                view, weights, xq, toks, j0, j1, swiglu_limit,
                                local_p23.as_mut_ptr(), local_q4.as_mut_ptr(),
                            ),
                            _ => run_dense_chunk_evex512_nt::<4>(
                                view, weights, xq, toks, j0, j1, swiglu_limit,
                                local_p23.as_mut_ptr(), local_q4.as_mut_ptr(),
                            ),
                        }
                    }
                },
                #[cfg(target_arch = "x86_64")]
                CpuColdBackend::Vex256 => unsafe {
                    loop {
                        let (view, weights, toks, j0, j1) = dense_chunk_fetch!();
                        match toks.len() {
                            1 => run_dense_chunk_vex_nt::<1>(
                                view, weights, xq, toks, j0, j1, swiglu_limit,
                                local_p23.as_mut_ptr(), local_q4.as_mut_ptr(),
                            ),
                            2 => run_dense_chunk_vex_nt::<2>(
                                view, weights, xq, toks, j0, j1, swiglu_limit,
                                local_p23.as_mut_ptr(), local_q4.as_mut_ptr(),
                            ),
                            3 => run_dense_chunk_vex_nt::<3>(
                                view, weights, xq, toks, j0, j1, swiglu_limit,
                                local_p23.as_mut_ptr(), local_q4.as_mut_ptr(),
                            ),
                            _ => run_dense_chunk_vex_nt::<4>(
                                view, weights, xq, toks, j0, j1, swiglu_limit,
                                local_p23.as_mut_ptr(), local_q4.as_mut_ptr(),
                            ),
                        }
                    }
                },
                #[cfg(not(target_arch = "x86_64"))]
                CpuColdBackend::Vex256 | CpuColdBackend::Evex256 | CpuColdBackend::Evex512 => {
                    unreachable!("SIMD backend selected on non-x86_64")
                }
                CpuColdBackend::Scalar => {
                    loop {
                        let (view, weights, toks, j0, j1) = dense_chunk_fetch!();
                        for j in j0..j1 {
                            let g_sc = view.gate_scale_at(j);
                            let u_sc = view.up_scale_at(j);
                            let dn_sc = view.dn_scale_at(j);
                            let mut coeffs = [0.0f32; Q4_MAX_BATCH];
                            match view {
                                Qwen4ColdExpertView::Q2(b2) => {
                                    let gb = Qwen4ColdExpertView::base2_gate_row(b2, j);
                                    let (ub, db) = Qwen4ColdExpertView::base2_neuron(b2, j);
                                    let gvals = dot_p23_scalar_masked::<false>(gb, None, g_sc, xq, toks);
                                    let uvals = dot_p23_scalar_masked::<false>(ub, None, u_sc, xq, toks);
                                    for &t in toks {
                                        let gs = silu_maybe_clamped(gvals[t], swiglu_limit);
                                        coeffs[t] = gs * uvals[t] * dn_sc * weights[t];
                                    }
                                    axpy_p23_scalar_masked::<false>(db, None, coeffs, toks, local_p23);
                                }
                                Qwen4ColdExpertView::Q3(b2, l1) => {
                                    let gb = Qwen4ColdExpertView::base2_gate_row(b2, j);
                                    let gl = Qwen4ColdExpertView::lsb1_gate_row(l1, j);
                                    let (ub, db) = Qwen4ColdExpertView::base2_neuron(b2, j);
                                    let (ul, dl) = Qwen4ColdExpertView::lsb1_neuron(l1, j);
                                    let gvals = dot_p23_scalar_masked::<true>(gb, Some(gl), g_sc, xq, toks);
                                    let uvals = dot_p23_scalar_masked::<true>(ub, Some(ul), u_sc, xq, toks);
                                    for &t in toks {
                                        let gs = silu_maybe_clamped(gvals[t], swiglu_limit);
                                        coeffs[t] = gs * uvals[t] * dn_sc * weights[t];
                                    }
                                    axpy_p23_scalar_masked::<true>(db, Some(dl), coeffs, toks, local_p23);
                                }
                                Qwen4ColdExpertView::Q4(q4) => {
                                    let gq = Qwen4ColdExpertView::q4_gate_row(q4, j);
                                    let (uq, dq) = Qwen4ColdExpertView::q4_neuron(q4, j);
                                    let gvals = dot_q4_scalar_masked(gq, g_sc, xq, toks);
                                    let uvals = dot_q4_scalar_masked(uq, u_sc, xq, toks);
                                    for &t in toks {
                                        let gs = silu_maybe_clamped(gvals[t], swiglu_limit);
                                        coeffs[t] = gs * uvals[t] * dn_sc * weights[t];
                                    }
                                    axpy_q4_scalar_masked(dq, coeffs, toks, local_q4);
                                }
                            }
                        }
                    }
                }
            }
        });
    } else {
        // =================================================================
        // 2D-Sparse Path (`keep_k < 512`): Stage 1 -> Inline Top-K -> Stage 2
        // =================================================================
        scratch.ensure_capacity(n_exp, batch, nt, has_p23, has_q4);
        let active_idx_ref = scratch.active_idx.as_slice();
        let tok_lists_ref = scratch.tok_lists.as_slice();
        let tok_lens_ref = scratch.tok_lens.as_slice();
        let tasks_len = n_exp * k;
        let g_base = scratch.gate_silu.as_mut_ptr() as usize;
        let s_base = scratch.scores.as_mut_ptr() as usize;
        let t_base = scratch.tasks.as_mut_ptr() as usize;

        // Stage 1: Unified Gate Projection + Exact SiLU + Importance Score.
        // Backend is matched once per worker/chunk; range helpers contain the hot row loops.
        if n_exp <= 2 {
            pool.run(nt, &|tid, n_act| {
                let r0 = (tid * total_rows) / n_act;
                let r1 = ((tid + 1) * total_rows) / n_act;
                match backend {
                    #[cfg(target_arch = "x86_64")]
                    CpuColdBackend::Evex256 => unsafe {
                        stage1_range_evex(
                            r0, r1, experts, active_idx_ref, tok_lists_ref, tok_lens_ref,
                            xq, g_base as *mut f32, s_base as *mut (f32, u16), swiglu_limit, batch,
                        );
                    },
                    #[cfg(target_arch = "x86_64")]
                    CpuColdBackend::Vex256 => unsafe {
                        stage1_range_vex(
                            r0, r1, experts, active_idx_ref, tok_lists_ref, tok_lens_ref,
                            xq, g_base as *mut f32, s_base as *mut (f32, u16), swiglu_limit, batch,
                        );
                    },
                    #[cfg(target_arch = "x86_64")]
                    CpuColdBackend::Evex512 => unsafe {
                        stage1_range_evex512(
                            r0, r1, experts, active_idx_ref, tok_lists_ref, tok_lens_ref,
                            xq, g_base as *mut f32, s_base as *mut (f32, u16), swiglu_limit, batch,
                        );
                    },
                    #[cfg(not(target_arch = "x86_64"))]
                    CpuColdBackend::Vex256 | CpuColdBackend::Evex256 | CpuColdBackend::Evex512 => {
                        unreachable!("SIMD backend selected on non-x86_64")
                    }
                    CpuColdBackend::Scalar => {
                        stage1_range_scalar(
                            r0, r1, experts, active_idx_ref, tok_lists_ref, tok_lens_ref,
                            xq, g_base as *mut f32, s_base as *mut (f32, u16), swiglu_limit, batch,
                        );
                    }
                }
            });
        } else {
            let next_r = AtomicUsize::new(0);
            pool.run(nt, &|_tid, _| {
                match backend {
                    #[cfg(target_arch = "x86_64")]
                    CpuColdBackend::Evex256 => unsafe {
                        loop {
                            let r0 = next_r.fetch_add(16, Ordering::Relaxed);
                            if r0 >= total_rows { break; }
                            let r1 = (r0 + 16).min(total_rows);
                            stage1_range_evex(
                                r0, r1, experts, active_idx_ref, tok_lists_ref, tok_lens_ref,
                                xq, g_base as *mut f32, s_base as *mut (f32, u16), swiglu_limit, batch,
                            );
                        }
                    },
                    #[cfg(target_arch = "x86_64")]
                    CpuColdBackend::Vex256 => unsafe {
                        loop {
                            let r0 = next_r.fetch_add(16, Ordering::Relaxed);
                            if r0 >= total_rows { break; }
                            let r1 = (r0 + 16).min(total_rows);
                            stage1_range_vex(
                                r0, r1, experts, active_idx_ref, tok_lists_ref, tok_lens_ref,
                                xq, g_base as *mut f32, s_base as *mut (f32, u16), swiglu_limit, batch,
                            );
                        }
                    },
                    #[cfg(target_arch = "x86_64")]
                    CpuColdBackend::Evex512 => unsafe {
                        loop {
                            let r0 = next_r.fetch_add(16, Ordering::Relaxed);
                            if r0 >= total_rows { break; }
                            let r1 = (r0 + 16).min(total_rows);
                            stage1_range_evex512(
                                r0, r1, experts, active_idx_ref, tok_lists_ref, tok_lens_ref,
                                xq, g_base as *mut f32, s_base as *mut (f32, u16), swiglu_limit, batch,
                            );
                        }
                    },
                    #[cfg(not(target_arch = "x86_64"))]
                    CpuColdBackend::Vex256 | CpuColdBackend::Evex256 | CpuColdBackend::Evex512 => {
                        unreachable!("SIMD backend selected on non-x86_64")
                    }
                    CpuColdBackend::Scalar => {
                        loop {
                            let r0 = next_r.fetch_add(16, Ordering::Relaxed);
                            if r0 >= total_rows { break; }
                            let r1 = (r0 + 16).min(total_rows);
                            stage1_range_scalar(
                                r0, r1, experts, active_idx_ref, tok_lists_ref, tok_lens_ref,
                                xq, g_base as *mut f32, s_base as *mut (f32, u16), swiglu_limit, batch,
                            );
                        }
                    }
                }
            });
        }

        // Stage 1.5: Per-Expert 2D-Sparse Top-K Selection (512 -> keep_k)
        // Run inline on caller thread when n_exp <= 8 (avoids a full pool barrier; < 12 us!).
        if n_exp <= 8 {
            for ei in 0..n_exp {
                let sl = &mut scratch.scores[ei * Q4_MOE_INTER..(ei + 1) * Q4_MOE_INTER];
                sl.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
                sl[..k].sort_unstable_by_key(|&(_, j)| j);
                for (dst, &(_, j)) in scratch.tasks[ei * k..(ei + 1) * k]
                    .iter_mut()
                    .zip(sl[..k].iter())
                {
                    *dst = (ei as u16, j);
                }
            }
        } else {
            pool.run(nt.min(n_exp), &|tid, n_act| {
                let s_ptr = s_base as *mut (f32, u16);
                let t_ptr = t_base as *mut (u16, u16);
                let mut ei = tid;
                while ei < n_exp {
                    let sl = unsafe {
                        std::slice::from_raw_parts_mut(s_ptr.add(ei * Q4_MOE_INTER), Q4_MOE_INTER)
                    };
                    sl.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
                    sl[..k].sort_unstable_by_key(|&(_, j)| j);
                    let dst = unsafe { std::slice::from_raw_parts_mut(t_ptr.add(ei * k), k) };
                    for i in 0..k {
                        dst[i] = (ei as u16, sl[i].1);
                    }
                    ei += n_act;
                }
            });
        }

        // Stage 2: Masked Up-Proj + Zero-Spill Exact-F32 Down-Proj Accumulation
        let p23_base = scratch.partials_p23.as_mut_ptr() as usize;
        let q4_base = scratch.partials_q4.as_mut_ptr() as usize;
        let tasks_ref = &scratch.tasks[..tasks_len];
        let task_chunk = if tasks_len <= nt * 16 { 4 } else { 16 };
        let next_t = AtomicUsize::new(0);

        pool.run(nt, &|tid, _| {
            let local_p23 = if has_p23 {
                let sl = unsafe {
                    std::slice::from_raw_parts_mut(
                        (p23_base as *mut f32).add(tid * stride_y),
                        stride_y,
                    )
                };
                sl.fill(0.0);
                sl
            } else {
                &mut []
            };
            let local_q4 = if has_q4 {
                let sl = unsafe {
                    std::slice::from_raw_parts_mut(
                        (q4_base as *mut f32).add(tid * stride_y),
                        stride_y,
                    )
                };
                sl.fill(0.0);
                sl
            } else {
                &mut []
            };
            let g_ptr = g_base as *const f32;

            // Backend is matched once per worker; range helpers process one task chunk.
            macro_rules! stage2_fetch_chunk {
                () => {{
                    let i0 = next_t.fetch_add(task_chunk, Ordering::Relaxed);
                    if i0 >= tasks_len {
                        break;
                    }
                    (i0, (i0 + task_chunk).min(tasks_len))
                }};
            }

            match backend {
                #[cfg(target_arch = "x86_64")]
                CpuColdBackend::Evex256 => unsafe {
                    loop {
                        let (i0, i1) = stage2_fetch_chunk!();
                        if i0 >= i1 { continue; }
                        stage2_range_evex(
                            i0, i1, experts, active_idx_ref, tok_lists_ref, tok_lens_ref,
                            tasks_ref, xq, g_ptr, batch,
                            local_p23.as_mut_ptr(), local_q4.as_mut_ptr(),
                        );
                    }
                },
                #[cfg(target_arch = "x86_64")]
                CpuColdBackend::Evex512 => unsafe {
                    loop {
                        let (i0, i1) = stage2_fetch_chunk!();
                        if i0 >= i1 { continue; }
                        stage2_range_evex512(
                            i0, i1, experts, active_idx_ref, tok_lists_ref, tok_lens_ref,
                            tasks_ref, xq, g_ptr, batch,
                            local_p23.as_mut_ptr(), local_q4.as_mut_ptr(),
                        );
                    }
                },
                #[cfg(target_arch = "x86_64")]
                CpuColdBackend::Vex256 => unsafe {
                    loop {
                        let (i0, i1) = stage2_fetch_chunk!();
                        if i0 >= i1 { continue; }
                        stage2_range_vex(
                            i0, i1, experts, active_idx_ref, tok_lists_ref, tok_lens_ref,
                            tasks_ref, xq, g_ptr, batch,
                            local_p23.as_mut_ptr(), local_q4.as_mut_ptr(),
                        );
                    }
                },
                #[cfg(not(target_arch = "x86_64"))]
                CpuColdBackend::Vex256 | CpuColdBackend::Evex256 | CpuColdBackend::Evex512 => {
                    unreachable!("SIMD backend selected on non-x86_64")
                }
                CpuColdBackend::Scalar => {
                    loop {
                        let (i0, i1) = stage2_fetch_chunk!();
                        if i0 >= i1 { continue; }
                        stage2_range_scalar(
                            i0, i1, experts, active_idx_ref, tok_lists_ref, tok_lens_ref,
                            tasks_ref, xq, g_ptr, batch,
                            local_p23.as_mut_ptr(), local_q4.as_mut_ptr(),
                        );
                    }
                }
            }
        });
    }

    // -----------------------------------------------------------------
    // Stage 3: Thread Partial Reduction + Canonical Unpermute
    // Explicit Evex512 uses ZMM; older backends retain the AVX2 reduction.
    // -----------------------------------------------------------------
    #[cfg(target_arch = "x86_64")]
    if backend == CpuColdBackend::Evex512 {
        if has_p23 {
            unsafe {
                stage3_reduce_unpermute_p23_evex512(&scratch.partials_p23, nt, batch, y_rot_out);
            }
        }
        if has_q4 {
            unsafe {
                stage3_reduce_unpermute_q4_evex512(&scratch.partials_q4, nt, batch, y_rot_out);
            }
        }
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if CpuIsaFeatures::detect().avx2 {
        if has_p23 {
            unsafe {
                stage3_reduce_unpermute_p23_avx2(&scratch.partials_p23, nt, batch, y_rot_out);
            }
        }
        if has_q4 {
            unsafe {
                stage3_reduce_unpermute_q4_avx2(&scratch.partials_q4, nt, batch, y_rot_out);
            }
        }
        return;
    }

    if has_p23 {
        for tid in 1..nt {
            let src_off = tid * stride_y;
            for i in 0..stride_y {
                scratch.partials_p23[i] += scratch.partials_p23[src_off + i];
            }
        }
        for t in 0..batch {
            let base = t * Q4_HIDDEN;
            let dst = &mut y_rot_out[base..base + Q4_HIDDEN];
            let src = &scratch.partials_p23[base..base + Q4_HIDDEN];
            for pos in 0..Q4_HIDDEN {
                dst[P23_SLOT_TO_CANON[pos] as usize] += src[pos];
            }
        }
    }

    if has_q4 {
        for tid in 1..nt {
            let src_off = tid * stride_y;
            for i in 0..stride_y {
                scratch.partials_q4[i] += scratch.partials_q4[src_off + i];
            }
        }
        for t in 0..batch {
            let base = t * Q4_HIDDEN;
            let dst = &mut y_rot_out[base..base + Q4_HIDDEN];
            let src = &scratch.partials_q4[base..base + Q4_HIDDEN];
            for pos in 0..Q4_HIDDEN {
                dst[Q4_SLOT_TO_CANON[pos] as usize] += src[pos];
            }
        }
    }
}


// ==== AVX512-VNNI + AVX512VL EVEX-256 mirror (runtime-dispatched on Zen 4) ====
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512vnni")]
unsafe fn dot_p23_evex_nt<const Q3: bool, const NT: usize>(
    b_ptr: *const u8,
    l_ptr: *const u8,
    sc: f32,
    xq: &Qwen4QuantInputBatch,
    toks: &[usize],
) -> [f32; Q4_MAX_BATCH] {
    use flact_core::q23::{LLOYD_Q3_U8_BIAS, PROG_BASE2_U8_BIAS};
    use std::arch::x86_64::*;

    let lut = if Q3 {
        _mm256_setr_epi8(
            0, 7, 12, 16, 20, 24, 29, 36, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 7, 12, 16, 20, 24, 29, 36, 0, 0, 0, 0, 0, 0, 0, 0,
        )
    } else {
        _mm256_setr_epi8(
            0, 9, 17, 26, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 9, 17, 26, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        )
    };
    let lut_alt = if Q3 {
        // Even-indexed 3-bit LUT for zero-shift planes 1 & 3: idx = (b & 0x0C) | (r & 0x02)
        _mm256_setr_epi8(
            0, 0, 7, 0, 12, 0, 16, 0, 20, 0, 24, 0, 29, 0, 36, 0,
            0, 0, 7, 0, 12, 0, 16, 0, 20, 0, 24, 0, 29, 0, 36, 0,
        )
    } else {
        // Shifted-by-2 2-bit LUT for zero-shift planes 1 & 3: idx = b & 0x0C
        _mm256_setr_epi8(
            0, 0, 0, 0, 9, 0, 0, 0, 17, 0, 0, 0, 26, 0, 0, 0,
            0, 0, 0, 0, 9, 0, 0, 0, 17, 0, 0, 0, 26, 0, 0, 0,
        )
    };
    let mask3 = _mm256_set1_epi8(0x03);
    let mask6 = _mm256_set1_epi8(0x06);
    let mask1 = _mm256_set1_epi8(0x01);
    let maskc = _mm256_set1_epi8(0x0C);
    let mask2 = _mm256_set1_epi8(0x02);

    let t0 = toks[0];
    let t1 = if NT >= 2 { toks[1] } else { 0 };
    let t2 = if NT >= 3 { toks[2] } else { 0 };
    let t3 = if NT >= 4 { toks[3] } else { 0 };

    let xp0 = xq.x_p23[t0].as_ptr();
    let xp1 = xq.x_p23[t1].as_ptr();
    let xp2 = xq.x_p23[t2].as_ptr();
    let xp3 = xq.x_p23[t3].as_ptr();

    let mut a0 = _mm256_setzero_si256();
    let mut a1 = _mm256_setzero_si256();
    let mut a2 = _mm256_setzero_si256();
    let mut a3 = _mm256_setzero_si256();

    let mut off = 0usize;
    while off < FQE_BASE2_ROW_BYTES {
        let b = _mm256_loadu_si256(b_ptr.add(off) as *const __m256i);
        let (w0, w1, w2, w3) = if Q3 {
            let r = expand_lsb16_to_32(l_ptr.add(off >> 1));
            let c0 = _mm256_or_si256(
                _mm256_and_si256(_mm256_add_epi8(b, b), mask6),
                _mm256_and_si256(r, mask1),
            );
            let c1 = _mm256_or_si256(_mm256_and_si256(b, maskc), _mm256_and_si256(r, mask2));
            let b_hi = _mm256_srli_epi16(b, 4);
            let r_hi = _mm256_srli_epi16(r, 4);
            let c2 = _mm256_or_si256(
                _mm256_and_si256(_mm256_add_epi8(b_hi, b_hi), mask6),
                _mm256_and_si256(r_hi, mask1),
            );
            let c3 = _mm256_or_si256(
                _mm256_and_si256(b_hi, maskc),
                _mm256_and_si256(r_hi, mask2),
            );
            (
                _mm256_shuffle_epi8(lut, c0),
                _mm256_shuffle_epi8(lut_alt, c1),
                _mm256_shuffle_epi8(lut, c2),
                _mm256_shuffle_epi8(lut_alt, c3),
            )
        } else {
            let b_hi = _mm256_srli_epi16(b, 4);
            (
                _mm256_shuffle_epi8(lut, _mm256_and_si256(b, mask3)),
                _mm256_shuffle_epi8(lut_alt, _mm256_and_si256(b, maskc)),
                _mm256_shuffle_epi8(lut, _mm256_and_si256(b_hi, mask3)),
                _mm256_shuffle_epi8(lut_alt, _mm256_and_si256(b_hi, maskc)),
            )
        };

        let xbase = off * 4;
        if NT == 1 {
            // 4 independent VNNI chains completely break 5-cycle vpdpbusd latency!
            a0 = dpbusd_evex256(a0, w0, _mm256_load_si256(xp0.add(xbase) as *const __m256i));
            a1 = dpbusd_evex256(a1, w1, _mm256_load_si256(xp0.add(xbase + 32) as *const __m256i));
            a2 = dpbusd_evex256(a2, w2, _mm256_load_si256(xp0.add(xbase + 64) as *const __m256i));
            a3 = dpbusd_evex256(a3, w3, _mm256_load_si256(xp0.add(xbase + 96) as *const __m256i));
        } else if NT == 2 {
            // 2 accumulators per token (a0+a2 for tok0, a1+a3 for tok1)!
            a0 = dpbusd_evex256(a0, w0, _mm256_load_si256(xp0.add(xbase) as *const __m256i));
            a1 = dpbusd_evex256(a1, w0, _mm256_load_si256(xp1.add(xbase) as *const __m256i));
            a2 = dpbusd_evex256(a2, w1, _mm256_load_si256(xp0.add(xbase + 32) as *const __m256i));
            a3 = dpbusd_evex256(a3, w1, _mm256_load_si256(xp1.add(xbase + 32) as *const __m256i));
            a0 = dpbusd_evex256(a0, w2, _mm256_load_si256(xp0.add(xbase + 64) as *const __m256i));
            a1 = dpbusd_evex256(a1, w2, _mm256_load_si256(xp1.add(xbase + 64) as *const __m256i));
            a2 = dpbusd_evex256(a2, w3, _mm256_load_si256(xp0.add(xbase + 96) as *const __m256i));
            a3 = dpbusd_evex256(a3, w3, _mm256_load_si256(xp1.add(xbase + 96) as *const __m256i));
        } else {
            macro_rules! mac_plane {
                ($w:expr, $xoff:expr) => {
                    a0 = dpbusd_evex256(a0, $w, _mm256_load_si256(xp0.add($xoff) as *const __m256i));
                    a1 = dpbusd_evex256(a1, $w, _mm256_load_si256(xp1.add($xoff) as *const __m256i));
                    a2 = dpbusd_evex256(a2, $w, _mm256_load_si256(xp2.add($xoff) as *const __m256i));
                    if NT >= 4 {
                        a3 = dpbusd_evex256(a3, $w, _mm256_load_si256(xp3.add($xoff) as *const __m256i));
                    }
                };
            }
            mac_plane!(w0, xbase);
            mac_plane!(w1, xbase + 32);
            mac_plane!(w2, xbase + 64);
            mac_plane!(w3, xbase + 96);
        }
        off += 32;
    }

    let bias = if Q3 {
        LLOYD_Q3_U8_BIAS
    } else {
        PROG_BASE2_U8_BIAS
    };
    let mut res = [0.0f32; Q4_MAX_BATCH];
    if NT == 1 {
        let sum = _mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3));
        res[t0] = ((hsum32(sum) - bias * xq.sum_x[t0]) as f32) * (sc * xq.inv_sc[t0]);
    } else if NT == 2 {
        res[t0] = ((hsum32(_mm256_add_epi32(a0, a2)) - bias * xq.sum_x[t0]) as f32)
            * (sc * xq.inv_sc[t0]);
        res[t1] = ((hsum32(_mm256_add_epi32(a1, a3)) - bias * xq.sum_x[t1]) as f32)
            * (sc * xq.inv_sc[t1]);
    } else {
        res[t0] = ((hsum32(a0) - bias * xq.sum_x[t0]) as f32) * (sc * xq.inv_sc[t0]);
        res[t1] = ((hsum32(a1) - bias * xq.sum_x[t1]) as f32) * (sc * xq.inv_sc[t1]);
        res[t2] = ((hsum32(a2) - bias * xq.sum_x[t2]) as f32) * (sc * xq.inv_sc[t2]);
        if NT >= 4 {
            res[t3] = ((hsum32(a3) - bias * xq.sum_x[t3]) as f32) * (sc * xq.inv_sc[t3]);
        }
    }
    res
}

// ==== AVX512-VNNI + AVX512VL EVEX-256 mirror (runtime-dispatched on Zen 4) ====
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512vnni")]
#[inline]
unsafe fn dot_p23_evex_masked<const Q3: bool>(
    b_ptr: *const u8,
    l_ptr: *const u8,
    sc: f32,
    xq: &Qwen4QuantInputBatch,
    toks: &[usize],
) -> [f32; Q4_MAX_BATCH] {
    match toks.len() {
        1 => dot_p23_evex_nt::<Q3, 1>(b_ptr, l_ptr, sc, xq, toks),
        2 => dot_p23_evex_nt::<Q3, 2>(b_ptr, l_ptr, sc, xq, toks),
        3 => dot_p23_evex_nt::<Q3, 3>(b_ptr, l_ptr, sc, xq, toks),
        _ => dot_p23_evex_nt::<Q3, 4>(b_ptr, l_ptr, sc, xq, toks),
    }
}

// ==== AVX512-VNNI + AVX512VL EVEX-256 mirror (runtime-dispatched on Zen 4) ====
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512vnni")]
unsafe fn dot_pair_p23_evex_nt<const Q3: bool, const NT: usize>(
    gb_ptr: *const u8,
    gl_ptr: *const u8,
    g_sc: f32,
    ub_ptr: *const u8,
    ul_ptr: *const u8,
    u_sc: f32,
    xq: &Qwen4QuantInputBatch,
    toks: &[usize],
) -> ([f32; Q4_MAX_BATCH], [f32; Q4_MAX_BATCH]) {
    use flact_core::q23::{LLOYD_Q3_U8_BIAS, PROG_BASE2_U8_BIAS};
    use std::arch::x86_64::*;

    let lut = if Q3 {
        _mm256_setr_epi8(
            0, 7, 12, 16, 20, 24, 29, 36, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 7, 12, 16, 20, 24, 29, 36, 0, 0, 0, 0, 0, 0, 0, 0,
        )
    } else {
        _mm256_setr_epi8(
            0, 9, 17, 26, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 9, 17, 26, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        )
    };
    let lut_alt = if Q3 {
        _mm256_setr_epi8(
            0, 0, 7, 0, 12, 0, 16, 0, 20, 0, 24, 0, 29, 0, 36, 0,
            0, 0, 7, 0, 12, 0, 16, 0, 20, 0, 24, 0, 29, 0, 36, 0,
        )
    } else {
        _mm256_setr_epi8(
            0, 0, 0, 0, 9, 0, 0, 0, 17, 0, 0, 0, 26, 0, 0, 0,
            0, 0, 0, 0, 9, 0, 0, 0, 17, 0, 0, 0, 26, 0, 0, 0,
        )
    };
    let mask3 = _mm256_set1_epi8(0x03);
    let mask6 = _mm256_set1_epi8(0x06);
    let mask1 = _mm256_set1_epi8(0x01);
    let maskc = _mm256_set1_epi8(0x0C);
    let mask2 = _mm256_set1_epi8(0x02);

    let t0 = toks[0];
    let t1 = if NT >= 2 { toks[1] } else { 0 };
    let t2 = if NT >= 3 { toks[2] } else { 0 };
    let t3 = if NT >= 4 { toks[3] } else { 0 };

    let xp0 = xq.x_p23[t0].as_ptr();
    let xp1 = xq.x_p23[t1].as_ptr();
    let xp2 = xq.x_p23[t2].as_ptr();
    let xp3 = xq.x_p23[t3].as_ptr();

    let mut ga0 = _mm256_setzero_si256();
    let mut ga1 = _mm256_setzero_si256();
    let mut ga2 = _mm256_setzero_si256();
    let mut ga3 = _mm256_setzero_si256();
    let mut ua0 = _mm256_setzero_si256();
    let mut ua1 = _mm256_setzero_si256();
    let mut ua2 = _mm256_setzero_si256();
    let mut ua3 = _mm256_setzero_si256();

    let mut off = 0usize;
    if NT == 1 {
        while off < FQE_BASE2_ROW_BYTES {
            let xbase = off * 4;
            let x0 = _mm256_load_si256(xp0.add(xbase) as *const __m256i);
            let x1 = _mm256_load_si256(xp0.add(xbase + 32) as *const __m256i);
            let x2 = _mm256_load_si256(xp0.add(xbase + 64) as *const __m256i);
            let x3 = _mm256_load_si256(xp0.add(xbase + 96) as *const __m256i);

            macro_rules! feed_row_nt1 {
                ($bp:expr, $lp:expr, $acc0:expr, $acc1:expr) => {{
                    let b = _mm256_loadu_si256($bp.add(off) as *const __m256i);
                    if Q3 {
                        let r = expand_lsb16_to_32($lp.add(off >> 1));
                        let w0 = _mm256_shuffle_epi8(
                            lut,
                            _mm256_or_si256(
                                _mm256_and_si256(_mm256_add_epi8(b, b), mask6),
                                _mm256_and_si256(r, mask1),
                            ),
                        );
                        $acc0 = dpbusd_evex256($acc0, w0, x0);
                        let w1 = _mm256_shuffle_epi8(
                            lut_alt,
                            _mm256_or_si256(_mm256_and_si256(b, maskc), _mm256_and_si256(r, mask2)),
                        );
                        $acc1 = dpbusd_evex256($acc1, w1, x1);
                        let b_hi = _mm256_srli_epi16(b, 4);
                        let r_hi = _mm256_srli_epi16(r, 4);
                        let w2 = _mm256_shuffle_epi8(
                            lut,
                            _mm256_or_si256(
                                _mm256_and_si256(_mm256_add_epi8(b_hi, b_hi), mask6),
                                _mm256_and_si256(r_hi, mask1),
                            ),
                        );
                        $acc0 = dpbusd_evex256($acc0, w2, x2);
                        let w3 = _mm256_shuffle_epi8(
                            lut_alt,
                            _mm256_or_si256(
                                _mm256_and_si256(b_hi, maskc),
                                _mm256_and_si256(r_hi, mask2),
                            ),
                        );
                        $acc1 = dpbusd_evex256($acc1, w3, x3);
                    } else {
                        let w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(b, mask3));
                        $acc0 = dpbusd_evex256($acc0, w0, x0);
                        let w1 = _mm256_shuffle_epi8(lut_alt, _mm256_and_si256(b, maskc));
                        $acc1 = dpbusd_evex256($acc1, w1, x1);
                        let b_hi = _mm256_srli_epi16(b, 4);
                        let w2 = _mm256_shuffle_epi8(lut, _mm256_and_si256(b_hi, mask3));
                        $acc0 = dpbusd_evex256($acc0, w2, x2);
                        let w3 = _mm256_shuffle_epi8(lut_alt, _mm256_and_si256(b_hi, maskc));
                        $acc1 = dpbusd_evex256($acc1, w3, x3);
                    }
                }};
            }

            feed_row_nt1!(gb_ptr, gl_ptr, ga0, ga1);
            feed_row_nt1!(ub_ptr, ul_ptr, ua0, ua1);
            off += 32;
        }
    } else {
        while off < FQE_BASE2_ROW_BYTES {
            let xbase = off * 4;
            macro_rules! feed_row_multi {
                ($bp:expr, $lp:expr, $a0:expr, $a1:expr, $a2:expr, $a3:expr) => {{
                    macro_rules! mac_toks {
                        ($w:expr, $xo:expr) => {
                            $a0 = dpbusd_evex256($a0, $w, _mm256_load_si256(xp0.add($xo) as *const __m256i));
                            $a1 = dpbusd_evex256($a1, $w, _mm256_load_si256(xp1.add($xo) as *const __m256i));
                            if NT >= 3 {
                                $a2 = dpbusd_evex256($a2, $w, _mm256_load_si256(xp2.add($xo) as *const __m256i));
                            }
                            if NT >= 4 {
                                $a3 = dpbusd_evex256($a3, $w, _mm256_load_si256(xp3.add($xo) as *const __m256i));
                            }
                        };
                    }
                    let b = _mm256_loadu_si256($bp.add(off) as *const __m256i);
                    if Q3 {
                        let r = expand_lsb16_to_32($lp.add(off >> 1));
                        let w0 = _mm256_shuffle_epi8(
                            lut,
                            _mm256_or_si256(
                                _mm256_and_si256(_mm256_add_epi8(b, b), mask6),
                                _mm256_and_si256(r, mask1),
                            ),
                        );
                        mac_toks!(w0, xbase);
                        let w1 = _mm256_shuffle_epi8(
                            lut_alt,
                            _mm256_or_si256(_mm256_and_si256(b, maskc), _mm256_and_si256(r, mask2)),
                        );
                        mac_toks!(w1, xbase + 32);
                        let b_hi = _mm256_srli_epi16(b, 4);
                        let r_hi = _mm256_srli_epi16(r, 4);
                        let w2 = _mm256_shuffle_epi8(
                            lut,
                            _mm256_or_si256(
                                _mm256_and_si256(_mm256_add_epi8(b_hi, b_hi), mask6),
                                _mm256_and_si256(r_hi, mask1),
                            ),
                        );
                        mac_toks!(w2, xbase + 64);
                        let w3 = _mm256_shuffle_epi8(
                            lut_alt,
                            _mm256_or_si256(
                                _mm256_and_si256(b_hi, maskc),
                                _mm256_and_si256(r_hi, mask2),
                            ),
                        );
                        mac_toks!(w3, xbase + 96);
                    } else {
                        let w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(b, mask3));
                        mac_toks!(w0, xbase);
                        let w1 = _mm256_shuffle_epi8(lut_alt, _mm256_and_si256(b, maskc));
                        mac_toks!(w1, xbase + 32);
                        let b_hi = _mm256_srli_epi16(b, 4);
                        let w2 = _mm256_shuffle_epi8(lut, _mm256_and_si256(b_hi, mask3));
                        mac_toks!(w2, xbase + 64);
                        let w3 = _mm256_shuffle_epi8(lut_alt, _mm256_and_si256(b_hi, maskc));
                        mac_toks!(w3, xbase + 96);
                    }
                }};
            }

            feed_row_multi!(gb_ptr, gl_ptr, ga0, ga1, ga2, ga3);
            feed_row_multi!(ub_ptr, ul_ptr, ua0, ua1, ua2, ua3);
            off += 32;
        }
    }

    let bias = if Q3 {
        LLOYD_Q3_U8_BIAS
    } else {
        PROG_BASE2_U8_BIAS
    };
    let mut gres = [0.0f32; Q4_MAX_BATCH];
    let mut ures = [0.0f32; Q4_MAX_BATCH];
    if NT == 1 {
        let bx = bias * xq.sum_x[t0];
        let gs = _mm256_add_epi32(ga0, ga1);
        let us = _mm256_add_epi32(ua0, ua1);
        gres[t0] = ((hsum32(gs) - bx) as f32) * (g_sc * xq.inv_sc[t0]);
        ures[t0] = ((hsum32(us) - bx) as f32) * (u_sc * xq.inv_sc[t0]);
    } else {
        let bx0 = bias * xq.sum_x[t0];
        let bx1 = bias * xq.sum_x[t1];
        gres[t0] = ((hsum32(ga0) - bx0) as f32) * (g_sc * xq.inv_sc[t0]);
        ures[t0] = ((hsum32(ua0) - bx0) as f32) * (u_sc * xq.inv_sc[t0]);
        gres[t1] = ((hsum32(ga1) - bx1) as f32) * (g_sc * xq.inv_sc[t1]);
        ures[t1] = ((hsum32(ua1) - bx1) as f32) * (u_sc * xq.inv_sc[t1]);
        if NT >= 3 {
            let bx2 = bias * xq.sum_x[t2];
            gres[t2] = ((hsum32(ga2) - bx2) as f32) * (g_sc * xq.inv_sc[t2]);
            ures[t2] = ((hsum32(ua2) - bx2) as f32) * (u_sc * xq.inv_sc[t2]);
        }
        if NT >= 4 {
            let bx3 = bias * xq.sum_x[t3];
            gres[t3] = ((hsum32(ga3) - bx3) as f32) * (g_sc * xq.inv_sc[t3]);
            ures[t3] = ((hsum32(ua3) - bx3) as f32) * (u_sc * xq.inv_sc[t3]);
        }
    }
    (gres, ures)
}

// ==== AVX512-VNNI + AVX512VL EVEX-256 mirror (runtime-dispatched on Zen 4) ====
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512vnni")]
unsafe fn dot_q4_evex_nt<const NT: usize>(
    p: *const u8,
    sc: f32,
    xq: &Qwen4QuantInputBatch,
    toks: &[usize],
) -> [f32; Q4_MAX_BATCH] {
    use flact_core::q4::LLOYD_Q4_U8_BIAS;
    use std::arch::x86_64::*;

    let lut16 = _mm256_setr_epi8(
        0, 6, 10, 13, 16, 19, 22, 25, 29, 32, 35, 38, 41, 44, 48, 54,
        0, 6, 10, 13, 16, 19, 22, 25, 29, 32, 35, 38, 41, 44, 48, 54,
    );
    let maskf = _mm256_set1_epi8(0x0F);

    let t0 = toks[0];
    let t1 = if NT >= 2 { toks[1] } else { 0 };
    let t2 = if NT >= 3 { toks[2] } else { 0 };
    let t3 = if NT >= 4 { toks[3] } else { 0 };

    let xp0 = xq.x_q4[t0].as_ptr();
    let xp1 = xq.x_q4[t1].as_ptr();
    let xp2 = xq.x_q4[t2].as_ptr();
    let xp3 = xq.x_q4[t3].as_ptr();

    let mut a0 = _mm256_setzero_si256();
    let mut a1 = _mm256_setzero_si256();
    let mut a2 = _mm256_setzero_si256();
    let mut a3 = _mm256_setzero_si256();

    let mut off = 0usize;
    while off < FQE_Q4_ROW_BYTES {
        let raw = _mm256_loadu_si256(p.add(off) as *const __m256i);
        let w0 = _mm256_shuffle_epi8(lut16, _mm256_and_si256(raw, maskf));
        let w1 = _mm256_shuffle_epi8(lut16, _mm256_and_si256(_mm256_srli_epi16(raw, 4), maskf));
        let xbase = off * 2;
        if NT == 1 {
            a0 = dpbusd_evex256(a0, w0, _mm256_load_si256(xp0.add(xbase) as *const __m256i));
            a1 = dpbusd_evex256(a1, w1, _mm256_load_si256(xp0.add(xbase + 32) as *const __m256i));
        } else if NT == 2 {
            a0 = dpbusd_evex256(a0, w0, _mm256_load_si256(xp0.add(xbase) as *const __m256i));
            a1 = dpbusd_evex256(a1, w0, _mm256_load_si256(xp1.add(xbase) as *const __m256i));
            a2 = dpbusd_evex256(a2, w1, _mm256_load_si256(xp0.add(xbase + 32) as *const __m256i));
            a3 = dpbusd_evex256(a3, w1, _mm256_load_si256(xp1.add(xbase + 32) as *const __m256i));
        } else {
            a0 = dpbusd_evex256(a0, w0, _mm256_load_si256(xp0.add(xbase) as *const __m256i));
            a1 = dpbusd_evex256(a1, w0, _mm256_load_si256(xp1.add(xbase) as *const __m256i));
            a2 = dpbusd_evex256(a2, w0, _mm256_load_si256(xp2.add(xbase) as *const __m256i));
            if NT >= 4 {
                a3 = dpbusd_evex256(a3, w0, _mm256_load_si256(xp3.add(xbase) as *const __m256i));
            }
            a0 = dpbusd_evex256(a0, w1, _mm256_load_si256(xp0.add(xbase + 32) as *const __m256i));
            a1 = dpbusd_evex256(a1, w1, _mm256_load_si256(xp1.add(xbase + 32) as *const __m256i));
            a2 = dpbusd_evex256(a2, w1, _mm256_load_si256(xp2.add(xbase + 32) as *const __m256i));
            if NT >= 4 {
                a3 = dpbusd_evex256(a3, w1, _mm256_load_si256(xp3.add(xbase + 32) as *const __m256i));
            }
        }
        off += 32;
    }

    let mut res = [0.0f32; Q4_MAX_BATCH];
    if NT == 1 {
        res[t0] = ((hsum32(_mm256_add_epi32(a0, a1)) - LLOYD_Q4_U8_BIAS * xq.sum_x[t0]) as f32)
            * (sc * xq.inv_sc[t0]);
    } else if NT == 2 {
        res[t0] = ((hsum32(_mm256_add_epi32(a0, a2)) - LLOYD_Q4_U8_BIAS * xq.sum_x[t0]) as f32)
            * (sc * xq.inv_sc[t0]);
        res[t1] = ((hsum32(_mm256_add_epi32(a1, a3)) - LLOYD_Q4_U8_BIAS * xq.sum_x[t1]) as f32)
            * (sc * xq.inv_sc[t1]);
    } else {
        res[t0] = ((hsum32(a0) - LLOYD_Q4_U8_BIAS * xq.sum_x[t0]) as f32) * (sc * xq.inv_sc[t0]);
        res[t1] = ((hsum32(a1) - LLOYD_Q4_U8_BIAS * xq.sum_x[t1]) as f32) * (sc * xq.inv_sc[t1]);
        res[t2] = ((hsum32(a2) - LLOYD_Q4_U8_BIAS * xq.sum_x[t2]) as f32) * (sc * xq.inv_sc[t2]);
        if NT >= 4 {
            res[t3] =
                ((hsum32(a3) - LLOYD_Q4_U8_BIAS * xq.sum_x[t3]) as f32) * (sc * xq.inv_sc[t3]);
        }
    }
    res
}

// ==== AVX512-VNNI + AVX512VL EVEX-256 mirror (runtime-dispatched on Zen 4) ====
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512vnni")]
#[inline]
unsafe fn dot_q4_evex_masked(
    p: *const u8,
    sc: f32,
    xq: &Qwen4QuantInputBatch,
    toks: &[usize],
) -> [f32; Q4_MAX_BATCH] {
    match toks.len() {
        1 => dot_q4_evex_nt::<1>(p, sc, xq, toks),
        2 => dot_q4_evex_nt::<2>(p, sc, xq, toks),
        3 => dot_q4_evex_nt::<3>(p, sc, xq, toks),
        _ => dot_q4_evex_nt::<4>(p, sc, xq, toks),
    }
}

// ==== AVX512-VNNI + AVX512VL EVEX-256 mirror (runtime-dispatched on Zen 4) ====
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512vnni")]
unsafe fn dot_pair_q4_evex_nt<const NT: usize>(
    gp: *const u8,
    g_sc: f32,
    up: *const u8,
    u_sc: f32,
    xq: &Qwen4QuantInputBatch,
    toks: &[usize],
) -> ([f32; Q4_MAX_BATCH], [f32; Q4_MAX_BATCH]) {
    use flact_core::q4::LLOYD_Q4_U8_BIAS;
    use std::arch::x86_64::*;

    let lut16 = _mm256_setr_epi8(
        0, 6, 10, 13, 16, 19, 22, 25, 29, 32, 35, 38, 41, 44, 48, 54,
        0, 6, 10, 13, 16, 19, 22, 25, 29, 32, 35, 38, 41, 44, 48, 54,
    );
    let maskf = _mm256_set1_epi8(0x0F);

    let t0 = toks[0];
    let t1 = if NT >= 2 { toks[1] } else { 0 };
    let t2 = if NT >= 3 { toks[2] } else { 0 };
    let t3 = if NT >= 4 { toks[3] } else { 0 };

    let xp0 = xq.x_q4[t0].as_ptr();
    let xp1 = xq.x_q4[t1].as_ptr();
    let xp2 = xq.x_q4[t2].as_ptr();
    let xp3 = xq.x_q4[t3].as_ptr();

    let mut ga0 = _mm256_setzero_si256();
    let mut ga1 = _mm256_setzero_si256();
    let mut ga2 = _mm256_setzero_si256();
    let mut ga3 = _mm256_setzero_si256();
    let mut ua0 = _mm256_setzero_si256();
    let mut ua1 = _mm256_setzero_si256();
    let mut ua2 = _mm256_setzero_si256();
    let mut ua3 = _mm256_setzero_si256();

    let mut off = 0usize;
    if NT == 1 {
        while off < FQE_Q4_ROW_BYTES {
            let xbase = off * 2;
            let x0 = _mm256_load_si256(xp0.add(xbase) as *const __m256i);
            let x1 = _mm256_load_si256(xp0.add(xbase + 32) as *const __m256i);

            let rg = _mm256_loadu_si256(gp.add(off) as *const __m256i);
            ga0 = dpbusd_evex256(ga0, _mm256_shuffle_epi8(lut16, _mm256_and_si256(rg, maskf)), x0);
            ga1 = dpbusd_evex256(
                ga1,
                _mm256_shuffle_epi8(lut16, _mm256_and_si256(_mm256_srli_epi16(rg, 4), maskf)),
                x1,
            );

            let ru = _mm256_loadu_si256(up.add(off) as *const __m256i);
            ua0 = dpbusd_evex256(ua0, _mm256_shuffle_epi8(lut16, _mm256_and_si256(ru, maskf)), x0);
            ua1 = dpbusd_evex256(
                ua1,
                _mm256_shuffle_epi8(lut16, _mm256_and_si256(_mm256_srli_epi16(ru, 4), maskf)),
                x1,
            );
            off += 32;
        }
    } else {
        while off < FQE_Q4_ROW_BYTES {
            let xbase = off * 2;
            macro_rules! feed_q4 {
                ($ptr:expr, $a0:expr, $a1:expr, $a2:expr, $a3:expr) => {{
                    let raw = _mm256_loadu_si256($ptr.add(off) as *const __m256i);
                    let w0 = _mm256_shuffle_epi8(lut16, _mm256_and_si256(raw, maskf));
                    let w1 = _mm256_shuffle_epi8(
                        lut16,
                        _mm256_and_si256(_mm256_srli_epi16(raw, 4), maskf),
                    );
                    $a0 = dpbusd_evex256($a0, w0, _mm256_load_si256(xp0.add(xbase) as *const __m256i));
                    $a1 = dpbusd_evex256($a1, w0, _mm256_load_si256(xp1.add(xbase) as *const __m256i));
                    if NT >= 3 {
                        $a2 = dpbusd_evex256($a2, w0, _mm256_load_si256(xp2.add(xbase) as *const __m256i));
                    }
                    if NT >= 4 {
                        $a3 = dpbusd_evex256($a3, w0, _mm256_load_si256(xp3.add(xbase) as *const __m256i));
                    }
                    $a0 = dpbusd_evex256($a0, w1, _mm256_load_si256(xp0.add(xbase + 32) as *const __m256i));
                    $a1 = dpbusd_evex256($a1, w1, _mm256_load_si256(xp1.add(xbase + 32) as *const __m256i));
                    if NT >= 3 {
                        $a2 = dpbusd_evex256($a2, w1, _mm256_load_si256(xp2.add(xbase + 32) as *const __m256i));
                    }
                    if NT >= 4 {
                        $a3 = dpbusd_evex256($a3, w1, _mm256_load_si256(xp3.add(xbase + 32) as *const __m256i));
                    }
                }};
            }
            feed_q4!(gp, ga0, ga1, ga2, ga3);
            feed_q4!(up, ua0, ua1, ua2, ua3);
            off += 32;
        }
    }

    let mut gres = [0.0f32; Q4_MAX_BATCH];
    let mut ures = [0.0f32; Q4_MAX_BATCH];
    if NT == 1 {
        let bx = LLOYD_Q4_U8_BIAS * xq.sum_x[t0];
        gres[t0] = ((hsum32(_mm256_add_epi32(ga0, ga1)) - bx) as f32) * (g_sc * xq.inv_sc[t0]);
        ures[t0] = ((hsum32(_mm256_add_epi32(ua0, ua1)) - bx) as f32) * (u_sc * xq.inv_sc[t0]);
    } else {
        let bx0 = LLOYD_Q4_U8_BIAS * xq.sum_x[t0];
        let bx1 = LLOYD_Q4_U8_BIAS * xq.sum_x[t1];
        gres[t0] = ((hsum32(ga0) - bx0) as f32) * (g_sc * xq.inv_sc[t0]);
        ures[t0] = ((hsum32(ua0) - bx0) as f32) * (u_sc * xq.inv_sc[t0]);
        gres[t1] = ((hsum32(ga1) - bx1) as f32) * (g_sc * xq.inv_sc[t1]);
        ures[t1] = ((hsum32(ua1) - bx1) as f32) * (u_sc * xq.inv_sc[t1]);
        if NT >= 3 {
            let bx2 = LLOYD_Q4_U8_BIAS * xq.sum_x[t2];
            gres[t2] = ((hsum32(ga2) - bx2) as f32) * (g_sc * xq.inv_sc[t2]);
            ures[t2] = ((hsum32(ua2) - bx2) as f32) * (u_sc * xq.inv_sc[t2]);
        }
        if NT >= 4 {
            let bx3 = LLOYD_Q4_U8_BIAS * xq.sum_x[t3];
            gres[t3] = ((hsum32(ga3) - bx3) as f32) * (g_sc * xq.inv_sc[t3]);
            ures[t3] = ((hsum32(ua3) - bx3) as f32) * (u_sc * xq.inv_sc[t3]);
        }
    }
    (gres, ures)
}


// =========================================================================
// AVX-512 VNNI 512-bit (ZMM) private dot kernels (Milestone I)
// Requires AVX2 + FMA + AVX512F + AVX512BW + AVX512VNNI; no VL/DQ/VBMI needed.
// =========================================================================

#[cfg(target_arch = "x86_64")]
const Q23_Q2_LUT16: [u8; 16] = {
    let mut a = [0u8; 16];
    a[0] = PROG_BASE2_U8[0];
    a[1] = PROG_BASE2_U8[1];
    a[2] = PROG_BASE2_U8[2];
    a[3] = PROG_BASE2_U8[3];
    a
};
#[cfg(target_arch = "x86_64")]
const Q23_Q3_LUT16: [u8; 16] = {
    let mut a = [0u8; 16];
    let mut i = 0;
    while i < 8 {
        a[i] = LLOYD_Q3_U8[i];
        i += 1;
    }
    a
};
#[cfg(target_arch = "x86_64")]
const Q23_Q2_ALT16: [u8; 16] = {
    let mut a = [0u8; 16];
    a[4] = PROG_BASE2_U8[1];
    a[8] = PROG_BASE2_U8[2];
    a[12] = PROG_BASE2_U8[3];
    a
};
#[cfg(target_arch = "x86_64")]
const Q23_Q3_ALT16: [u8; 16] = {
    let mut a = [0u8; 16];
    let mut i = 0;
    while i < 8 {
        a[i * 2] = LLOYD_Q3_U8[i];
        i += 1;
    }
    a
};
#[cfg(target_arch = "x86_64")]
const fn make_p23_lut_512(base: [u8; 16], alt: [u8; 16]) -> [u8; 64] {
    let mut out = [0u8; 64];
    let mut lane = 0usize;
    while lane < 4 {
        let mut i = 0usize;
        while i < 16 {
            out[lane * 16 + i] = if lane < 2 { base[i] } else { alt[i] };
            i += 1;
        }
        lane += 1;
    }
    out
}
#[cfg(target_arch = "x86_64")]
const P23_Q2_LUT_512: [u8; 64] = make_p23_lut_512(Q23_Q2_LUT16, Q23_Q2_ALT16);
#[cfg(target_arch = "x86_64")]
const P23_Q3_LUT_512: [u8; 64] = make_p23_lut_512(Q23_Q3_LUT16, Q23_Q3_ALT16);
#[cfg(target_arch = "x86_64")]
const Q4_LUT_512: [u8; 64] = {
    let mut out = [0u8; 64];
    let mut lane = 0usize;
    while lane < 4 {
        let mut i = 0usize;
        while i < 16 {
            out[lane * 16 + i] = LLOYD_Q4_U8[i];
            i += 1;
        }
        lane += 1;
    }
    out
};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f")]
#[inline]
unsafe fn hsum512(v: std::arch::x86_64::__m512i) -> i32 {
    let mut lanes = [0i32; 16];
    std::arch::x86_64::_mm512_storeu_si512(lanes.as_mut_ptr() as *mut _, v);
    let mut s = 0i32;
    let mut i = 0usize;
    while i < 16 {
        s += lanes[i];
        i += 1;
    }
    s
}

#[cfg(target_arch = "x86_64")]
macro_rules! join256_512 {
    ($lo:expr, $hi:expr) => {
        std::arch::x86_64::_mm512_inserti64x4(
            std::arch::x86_64::_mm512_castsi256_si512($lo),
            $hi,
            1,
        )
    };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
unsafe fn dot_q4_evex512_nt<const NT: usize>(
    p: *const u8,
    sc: f32,
    xq: &Qwen4QuantInputBatch,
    toks: &[usize],
) -> [f32; Q4_MAX_BATCH] {
    use flact_core::q4::LLOYD_Q4_U8_BIAS;
    use std::arch::x86_64::*;

    let lut = _mm512_loadu_si512(Q4_LUT_512.as_ptr() as *const _);
    let maskf = _mm512_set1_epi8(0x0F);
    let t0 = toks[0];
    let t1 = if NT >= 2 { toks[1] } else { 0 };
    let t2 = if NT >= 3 { toks[2] } else { 0 };
    let t3 = if NT >= 4 { toks[3] } else { 0 };
    let xp0 = xq.x_q4[t0].as_ptr();
    let xp1 = xq.x_q4[t1].as_ptr();
    let xp2 = xq.x_q4[t2].as_ptr();
    let xp3 = xq.x_q4[t3].as_ptr();
    let mut a0 = _mm512_setzero_si512();
    let mut a1 = _mm512_setzero_si512();
    let mut a2 = _mm512_setzero_si512();
    let mut a3 = _mm512_setzero_si512();

    let mut off = 0usize;
    while off < FQE_Q4_ROW_BYTES {
        let raw = _mm256_loadu_si256(p.add(off) as *const __m256i);
        let raw_hi = _mm256_srli_epi16(raw, 4);
        let idx = _mm512_and_si512(join256_512!(raw, raw_hi), maskf);
        let w = _mm512_shuffle_epi8(lut, idx);
        let xbase = off * 2;
        let x0 = _mm512_loadu_si512(xp0.add(xbase) as *const _);
        a0 = _mm512_dpbusd_epi32(a0, w, x0);
        if NT >= 2 {
            let x1 = _mm512_loadu_si512(xp1.add(xbase) as *const _);
            a1 = _mm512_dpbusd_epi32(a1, w, x1);
        }
        if NT >= 3 {
            let x2 = _mm512_loadu_si512(xp2.add(xbase) as *const _);
            a2 = _mm512_dpbusd_epi32(a2, w, x2);
        }
        if NT >= 4 {
            let x3 = _mm512_loadu_si512(xp3.add(xbase) as *const _);
            a3 = _mm512_dpbusd_epi32(a3, w, x3);
        }
        off += 32;
    }

    let mut res = [0.0f32; Q4_MAX_BATCH];
    let bx0 = LLOYD_Q4_U8_BIAS * xq.sum_x[t0];
    res[t0] = ((hsum512(a0) - bx0) as f32) * (sc * xq.inv_sc[t0]);
    if NT >= 2 {
        let bx1 = LLOYD_Q4_U8_BIAS * xq.sum_x[t1];
        res[t1] = ((hsum512(a1) - bx1) as f32) * (sc * xq.inv_sc[t1]);
    }
    if NT >= 3 {
        let bx2 = LLOYD_Q4_U8_BIAS * xq.sum_x[t2];
        res[t2] = ((hsum512(a2) - bx2) as f32) * (sc * xq.inv_sc[t2]);
    }
    if NT >= 4 {
        let bx3 = LLOYD_Q4_U8_BIAS * xq.sum_x[t3];
        res[t3] = ((hsum512(a3) - bx3) as f32) * (sc * xq.inv_sc[t3]);
    }
    res
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
#[inline]
unsafe fn dot_q4_evex512_masked(
    p: *const u8,
    sc: f32,
    xq: &Qwen4QuantInputBatch,
    toks: &[usize],
) -> [f32; Q4_MAX_BATCH] {
    match toks.len() {
        1 => dot_q4_evex512_nt::<1>(p, sc, xq, toks),
        2 => dot_q4_evex512_nt::<2>(p, sc, xq, toks),
        3 => dot_q4_evex512_nt::<3>(p, sc, xq, toks),
        _ => dot_q4_evex512_nt::<4>(p, sc, xq, toks),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
unsafe fn dot_p23_evex512_nt<const Q3: bool, const NT: usize>(
    b_ptr: *const u8,
    l_ptr: *const u8,
    sc: f32,
    xq: &Qwen4QuantInputBatch,
    toks: &[usize],
) -> [f32; Q4_MAX_BATCH] {
    use flact_core::q23::{LLOYD_Q3_U8_BIAS, PROG_BASE2_U8_BIAS};
    use std::arch::x86_64::*;

    let lut_arr = if Q3 { &P23_Q3_LUT_512 } else { &P23_Q2_LUT_512 };
    let lut = _mm512_loadu_si512(lut_arr.as_ptr() as *const _);
    let mask3 = _mm256_set1_epi8(0x03);
    let mask6 = _mm256_set1_epi8(0x06);
    let mask1 = _mm256_set1_epi8(0x01);
    let maskc = _mm256_set1_epi8(0x0C);
    let mask2 = _mm256_set1_epi8(0x02);

    let t0 = toks[0];
    let t1 = if NT >= 2 { toks[1] } else { 0 };
    let t2 = if NT >= 3 { toks[2] } else { 0 };
    let t3 = if NT >= 4 { toks[3] } else { 0 };
    let xp0 = xq.x_p23[t0].as_ptr();
    let xp1 = xq.x_p23[t1].as_ptr();
    let xp2 = xq.x_p23[t2].as_ptr();
    let xp3 = xq.x_p23[t3].as_ptr();
    let mut a0 = _mm512_setzero_si512();
    let mut a1 = _mm512_setzero_si512();
    let mut a2 = _mm512_setzero_si512();
    let mut a3 = _mm512_setzero_si512();

    let mut off = 0usize;
    while off < FQE_BASE2_ROW_BYTES {
        let b = _mm256_loadu_si256(b_ptr.add(off) as *const __m256i);
        let (c0, c1, c2, c3) = if Q3 {
            let r = expand_lsb16_to_32(l_ptr.add(off >> 1));
            let c0 = _mm256_or_si256(
                _mm256_and_si256(_mm256_add_epi8(b, b), mask6),
                _mm256_and_si256(r, mask1),
            );
            let c1 = _mm256_or_si256(_mm256_and_si256(b, maskc), _mm256_and_si256(r, mask2));
            let b_hi = _mm256_srli_epi16(b, 4);
            let r_hi = _mm256_srli_epi16(r, 4);
            let c2 = _mm256_or_si256(
                _mm256_and_si256(_mm256_add_epi8(b_hi, b_hi), mask6),
                _mm256_and_si256(r_hi, mask1),
            );
            let c3 = _mm256_or_si256(
                _mm256_and_si256(b_hi, maskc),
                _mm256_and_si256(r_hi, mask2),
            );
            (c0, c1, c2, c3)
        } else {
            let b_hi = _mm256_srli_epi16(b, 4);
            (
                _mm256_and_si256(b, mask3),
                _mm256_and_si256(b, maskc),
                _mm256_and_si256(b_hi, mask3),
                _mm256_and_si256(b_hi, maskc),
            )
        };
        let wa = _mm512_shuffle_epi8(lut, join256_512!(c0, c1));
        let wb = _mm512_shuffle_epi8(lut, join256_512!(c2, c3));
        let xbase = off * 4;
        let xa0 = _mm512_loadu_si512(xp0.add(xbase) as *const _);
        let xb0 = _mm512_loadu_si512(xp0.add(xbase + 64) as *const _);
        a0 = _mm512_dpbusd_epi32(a0, wa, xa0);
        a0 = _mm512_dpbusd_epi32(a0, wb, xb0);
        if NT >= 2 {
            let xa1 = _mm512_loadu_si512(xp1.add(xbase) as *const _);
            let xb1 = _mm512_loadu_si512(xp1.add(xbase + 64) as *const _);
            a1 = _mm512_dpbusd_epi32(a1, wa, xa1);
            a1 = _mm512_dpbusd_epi32(a1, wb, xb1);
        }
        if NT >= 3 {
            let xa2 = _mm512_loadu_si512(xp2.add(xbase) as *const _);
            let xb2 = _mm512_loadu_si512(xp2.add(xbase + 64) as *const _);
            a2 = _mm512_dpbusd_epi32(a2, wa, xa2);
            a2 = _mm512_dpbusd_epi32(a2, wb, xb2);
        }
        if NT >= 4 {
            let xa3 = _mm512_loadu_si512(xp3.add(xbase) as *const _);
            let xb3 = _mm512_loadu_si512(xp3.add(xbase + 64) as *const _);
            a3 = _mm512_dpbusd_epi32(a3, wa, xa3);
            a3 = _mm512_dpbusd_epi32(a3, wb, xb3);
        }
        off += 32;
    }

    let bias = if Q3 { LLOYD_Q3_U8_BIAS } else { PROG_BASE2_U8_BIAS };
    let mut res = [0.0f32; Q4_MAX_BATCH];
    res[t0] = ((hsum512(a0) - bias * xq.sum_x[t0]) as f32) * (sc * xq.inv_sc[t0]);
    if NT >= 2 {
        res[t1] = ((hsum512(a1) - bias * xq.sum_x[t1]) as f32) * (sc * xq.inv_sc[t1]);
    }
    if NT >= 3 {
        res[t2] = ((hsum512(a2) - bias * xq.sum_x[t2]) as f32) * (sc * xq.inv_sc[t2]);
    }
    if NT >= 4 {
        res[t3] = ((hsum512(a3) - bias * xq.sum_x[t3]) as f32) * (sc * xq.inv_sc[t3]);
    }
    res
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
#[inline]
unsafe fn dot_p23_evex512_masked<const Q3: bool>(
    b_ptr: *const u8,
    l_ptr: *const u8,
    sc: f32,
    xq: &Qwen4QuantInputBatch,
    toks: &[usize],
) -> [f32; Q4_MAX_BATCH] {
    match toks.len() {
        1 => dot_p23_evex512_nt::<Q3, 1>(b_ptr, l_ptr, sc, xq, toks),
        2 => dot_p23_evex512_nt::<Q3, 2>(b_ptr, l_ptr, sc, xq, toks),
        3 => dot_p23_evex512_nt::<Q3, 3>(b_ptr, l_ptr, sc, xq, toks),
        _ => dot_p23_evex512_nt::<Q3, 4>(b_ptr, l_ptr, sc, xq, toks),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
unsafe fn dot_pair_q4_evex512_nt<const NT: usize>(
    gp: *const u8,
    g_sc: f32,
    up: *const u8,
    u_sc: f32,
    xq: &Qwen4QuantInputBatch,
    toks: &[usize],
) -> ([f32; Q4_MAX_BATCH], [f32; Q4_MAX_BATCH]) {
    use flact_core::q4::LLOYD_Q4_U8_BIAS;
    use std::arch::x86_64::*;
    let lut = _mm512_loadu_si512(Q4_LUT_512.as_ptr() as *const _);
    let maskf = _mm512_set1_epi8(0x0F);
    let t0 = toks[0];
    let t1 = if NT >= 2 { toks[1] } else { 0 };
    let t2 = if NT >= 3 { toks[2] } else { 0 };
    let t3 = if NT >= 4 { toks[3] } else { 0 };
    let xp0 = xq.x_q4[t0].as_ptr();
    let xp1 = xq.x_q4[t1].as_ptr();
    let xp2 = xq.x_q4[t2].as_ptr();
    let xp3 = xq.x_q4[t3].as_ptr();
    let mut ga0 = _mm512_setzero_si512();
    let mut ga1 = _mm512_setzero_si512();
    let mut ga2 = _mm512_setzero_si512();
    let mut ga3 = _mm512_setzero_si512();
    let mut ua0 = _mm512_setzero_si512();
    let mut ua1 = _mm512_setzero_si512();
    let mut ua2 = _mm512_setzero_si512();
    let mut ua3 = _mm512_setzero_si512();

    let mut off = 0usize;
    while off < FQE_Q4_ROW_BYTES {
        let rg = _mm256_loadu_si256(gp.add(off) as *const __m256i);
        let rg_hi = _mm256_srli_epi16(rg, 4);
        let wg = _mm512_shuffle_epi8(
            lut,
            _mm512_and_si512(join256_512!(rg, rg_hi), maskf),
        );
        let ru = _mm256_loadu_si256(up.add(off) as *const __m256i);
        let ru_hi = _mm256_srli_epi16(ru, 4);
        let wu = _mm512_shuffle_epi8(
            lut,
            _mm512_and_si512(join256_512!(ru, ru_hi), maskf),
        );
        let xbase = off * 2;
        macro_rules! mac_tok_q4_512 {
            ($xp:expr, $ga:expr, $ua:expr) => {{
                let x = _mm512_loadu_si512($xp.add(xbase) as *const _);
                $ga = _mm512_dpbusd_epi32($ga, wg, x);
                $ua = _mm512_dpbusd_epi32($ua, wu, x);
            }};
        }
        mac_tok_q4_512!(xp0, ga0, ua0);
        if NT >= 2 { mac_tok_q4_512!(xp1, ga1, ua1); }
        if NT >= 3 { mac_tok_q4_512!(xp2, ga2, ua2); }
        if NT >= 4 { mac_tok_q4_512!(xp3, ga3, ua3); }
        off += 32;
    }

    let mut gres = [0.0f32; Q4_MAX_BATCH];
    let mut ures = [0.0f32; Q4_MAX_BATCH];
    let bx0 = LLOYD_Q4_U8_BIAS * xq.sum_x[t0];
    gres[t0] = ((hsum512(ga0) - bx0) as f32) * (g_sc * xq.inv_sc[t0]);
    ures[t0] = ((hsum512(ua0) - bx0) as f32) * (u_sc * xq.inv_sc[t0]);
    if NT >= 2 {
        let bx1 = LLOYD_Q4_U8_BIAS * xq.sum_x[t1];
        gres[t1] = ((hsum512(ga1) - bx1) as f32) * (g_sc * xq.inv_sc[t1]);
        ures[t1] = ((hsum512(ua1) - bx1) as f32) * (u_sc * xq.inv_sc[t1]);
    }
    if NT >= 3 {
        let bx2 = LLOYD_Q4_U8_BIAS * xq.sum_x[t2];
        gres[t2] = ((hsum512(ga2) - bx2) as f32) * (g_sc * xq.inv_sc[t2]);
        ures[t2] = ((hsum512(ua2) - bx2) as f32) * (u_sc * xq.inv_sc[t2]);
    }
    if NT >= 4 {
        let bx3 = LLOYD_Q4_U8_BIAS * xq.sum_x[t3];
        gres[t3] = ((hsum512(ga3) - bx3) as f32) * (g_sc * xq.inv_sc[t3]);
        ures[t3] = ((hsum512(ua3) - bx3) as f32) * (u_sc * xq.inv_sc[t3]);
    }
    (gres, ures)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
unsafe fn dot_pair_p23_evex512_nt<const Q3: bool, const NT: usize>(
    gb_ptr: *const u8,
    gl_ptr: *const u8,
    g_sc: f32,
    ub_ptr: *const u8,
    ul_ptr: *const u8,
    u_sc: f32,
    xq: &Qwen4QuantInputBatch,
    toks: &[usize],
) -> ([f32; Q4_MAX_BATCH], [f32; Q4_MAX_BATCH]) {
    use flact_core::q23::{LLOYD_Q3_U8_BIAS, PROG_BASE2_U8_BIAS};
    use std::arch::x86_64::*;
    let lut_arr = if Q3 { &P23_Q3_LUT_512 } else { &P23_Q2_LUT_512 };
    let lut = _mm512_loadu_si512(lut_arr.as_ptr() as *const _);
    let mask3 = _mm256_set1_epi8(0x03);
    let mask6 = _mm256_set1_epi8(0x06);
    let mask1 = _mm256_set1_epi8(0x01);
    let maskc = _mm256_set1_epi8(0x0C);
    let mask2 = _mm256_set1_epi8(0x02);
    let t0 = toks[0];
    let t1 = if NT >= 2 { toks[1] } else { 0 };
    let t2 = if NT >= 3 { toks[2] } else { 0 };
    let t3 = if NT >= 4 { toks[3] } else { 0 };
    let xp0 = xq.x_p23[t0].as_ptr();
    let xp1 = xq.x_p23[t1].as_ptr();
    let xp2 = xq.x_p23[t2].as_ptr();
    let xp3 = xq.x_p23[t3].as_ptr();
    let mut ga0 = _mm512_setzero_si512();
    let mut ga1 = _mm512_setzero_si512();
    let mut ga2 = _mm512_setzero_si512();
    let mut ga3 = _mm512_setzero_si512();
    let mut ua0 = _mm512_setzero_si512();
    let mut ua1 = _mm512_setzero_si512();
    let mut ua2 = _mm512_setzero_si512();
    let mut ua3 = _mm512_setzero_si512();

    macro_rules! decode_p23_512 {
        ($bp:expr, $lp:expr, $off:expr) => {{
            let off = $off;
            let b = _mm256_loadu_si256($bp.add(off) as *const __m256i);
            let (c0, c1, c2, c3) = if Q3 {
                let r = expand_lsb16_to_32($lp.add(off >> 1));
                let c0 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_add_epi8(b, b), mask6),
                    _mm256_and_si256(r, mask1),
                );
                let c1 = _mm256_or_si256(_mm256_and_si256(b, maskc), _mm256_and_si256(r, mask2));
                let b_hi = _mm256_srli_epi16(b, 4);
                let r_hi = _mm256_srli_epi16(r, 4);
                let c2 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_add_epi8(b_hi, b_hi), mask6),
                    _mm256_and_si256(r_hi, mask1),
                );
                let c3 = _mm256_or_si256(
                    _mm256_and_si256(b_hi, maskc),
                    _mm256_and_si256(r_hi, mask2),
                );
                (c0, c1, c2, c3)
            } else {
                let b_hi = _mm256_srli_epi16(b, 4);
                (
                    _mm256_and_si256(b, mask3),
                    _mm256_and_si256(b, maskc),
                    _mm256_and_si256(b_hi, mask3),
                    _mm256_and_si256(b_hi, maskc),
                )
            };
            (
                _mm512_shuffle_epi8(lut, join256_512!(c0, c1)),
                _mm512_shuffle_epi8(lut, join256_512!(c2, c3)),
            )
        }};
    }

    let mut off = 0usize;
    while off < FQE_BASE2_ROW_BYTES {
        let (wga, wgb) = decode_p23_512!(gb_ptr, gl_ptr, off);
        let (wua, wub) = decode_p23_512!(ub_ptr, ul_ptr, off);
        let xbase = off * 4;
        macro_rules! mac_tok_p23_512 {
            ($xp:expr, $ga:expr, $ua:expr) => {{
                let xa = _mm512_loadu_si512($xp.add(xbase) as *const _);
                let xb = _mm512_loadu_si512($xp.add(xbase + 64) as *const _);
                $ga = _mm512_dpbusd_epi32($ga, wga, xa);
                $ga = _mm512_dpbusd_epi32($ga, wgb, xb);
                $ua = _mm512_dpbusd_epi32($ua, wua, xa);
                $ua = _mm512_dpbusd_epi32($ua, wub, xb);
            }};
        }
        mac_tok_p23_512!(xp0, ga0, ua0);
        if NT >= 2 { mac_tok_p23_512!(xp1, ga1, ua1); }
        if NT >= 3 { mac_tok_p23_512!(xp2, ga2, ua2); }
        if NT >= 4 { mac_tok_p23_512!(xp3, ga3, ua3); }
        off += 32;
    }

    let bias = if Q3 { LLOYD_Q3_U8_BIAS } else { PROG_BASE2_U8_BIAS };
    let mut gres = [0.0f32; Q4_MAX_BATCH];
    let mut ures = [0.0f32; Q4_MAX_BATCH];
    let bx0 = bias * xq.sum_x[t0];
    gres[t0] = ((hsum512(ga0) - bx0) as f32) * (g_sc * xq.inv_sc[t0]);
    ures[t0] = ((hsum512(ua0) - bx0) as f32) * (u_sc * xq.inv_sc[t0]);
    if NT >= 2 {
        let bx1 = bias * xq.sum_x[t1];
        gres[t1] = ((hsum512(ga1) - bx1) as f32) * (g_sc * xq.inv_sc[t1]);
        ures[t1] = ((hsum512(ua1) - bx1) as f32) * (u_sc * xq.inv_sc[t1]);
    }
    if NT >= 3 {
        let bx2 = bias * xq.sum_x[t2];
        gres[t2] = ((hsum512(ga2) - bx2) as f32) * (g_sc * xq.inv_sc[t2]);
        ures[t2] = ((hsum512(ua2) - bx2) as f32) * (u_sc * xq.inv_sc[t2]);
    }
    if NT >= 4 {
        let bx3 = bias * xq.sum_x[t3];
        gres[t3] = ((hsum512(ga3) - bx3) as f32) * (g_sc * xq.inv_sc[t3]);
        ures[t3] = ((hsum512(ua3) - bx3) as f32) * (u_sc * xq.inv_sc[t3]);
    }
    (gres, ures)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flact_core::q23::{decode_row_q2_ref, decode_row_q3_ref, encode_row_prog23};
    use flact_core::q4::{decode_row_q4_ref, encode_row_q4};
    #[cfg(target_arch = "x86_64")]
    use flact_core::q23::{LLOYD_Q3_U8, PROG_BASE2_U8};
    #[cfg(target_arch = "x86_64")]
    use flact_core::q4::LLOYD_Q4_U8;
    use flact_core::wht::Rng;

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..a.len() {
            let x = a[i] as f64;
            let y = b[i] as f64;
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        if na == 0.0 || nb == 0.0 {
            return 1.0;
        }
        dot / (na.sqrt() * nb.sqrt())
    }

    fn build_synthetic_fqe_expert(seed: u64) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut rng = Rng::new(seed);
        let mut imp = vec![0.0f32; Q4_MOE_INTER];
        let mut gate_sc2 = vec![0.0f32; Q4_MOE_INTER];
        let mut up_sc2 = vec![0.0f32; Q4_MOE_INTER];
        let mut dn_sc2 = vec![0.0f32; Q4_MOE_INTER];
        let mut gate_sc3 = vec![0.0f32; Q4_MOE_INTER];
        let mut up_sc3 = vec![0.0f32; Q4_MOE_INTER];
        let mut dn_sc3 = vec![0.0f32; Q4_MOE_INTER];
        let mut gate_sc4 = vec![0.0f32; Q4_MOE_INTER];
        let mut up_sc4 = vec![0.0f32; Q4_MOE_INTER];
        let mut dn_sc4 = vec![0.0f32; Q4_MOE_INTER];

        let mut gate_b2 = vec![0u8; Q4_MOE_INTER * FQE_BASE2_ROW_BYTES];
        let mut up_b2 = vec![0u8; Q4_MOE_INTER * FQE_BASE2_ROW_BYTES];
        let mut dn_b2 = vec![0u8; Q4_MOE_INTER * FQE_BASE2_ROW_BYTES];
        let mut gate_l1 = vec![0u8; Q4_MOE_INTER * FQE_LSB1_ROW_BYTES];
        let mut up_l1 = vec![0u8; Q4_MOE_INTER * FQE_LSB1_ROW_BYTES];
        let mut dn_l1 = vec![0u8; Q4_MOE_INTER * FQE_LSB1_ROW_BYTES];
        let mut gate_q4 = vec![0u8; Q4_MOE_INTER * FQE_Q4_ROW_BYTES];
        let mut up_q4 = vec![0u8; Q4_MOE_INTER * FQE_Q4_ROW_BYTES];
        let mut dn_q4 = vec![0u8; Q4_MOE_INTER * FQE_Q4_ROW_BYTES];

        let mut row = vec![0.0f32; Q4_HIDDEN];
        for j in 0..Q4_MOE_INTER {
            imp[j] = 0.5 + rng.next_f32();
            // Gate
            for v in &mut row {
                *v = rng.next_normal() * 0.05;
            }
            let (s2, s3) = encode_row_prog23(
                &row,
                &mut gate_b2[j * FQE_BASE2_ROW_BYTES..(j + 1) * FQE_BASE2_ROW_BYTES],
                &mut gate_l1[j * FQE_LSB1_ROW_BYTES..(j + 1) * FQE_LSB1_ROW_BYTES],
            );
            gate_sc2[j] = s2;
            gate_sc3[j] = s3;
            gate_sc4[j] = encode_row_q4(
                &row,
                &mut gate_q4[j * FQE_Q4_ROW_BYTES..(j + 1) * FQE_Q4_ROW_BYTES],
            );

            // Up
            for v in &mut row {
                *v = rng.next_normal() * 0.05;
            }
            let (s2, s3) = encode_row_prog23(
                &row,
                &mut up_b2[j * FQE_BASE2_ROW_BYTES..(j + 1) * FQE_BASE2_ROW_BYTES],
                &mut up_l1[j * FQE_LSB1_ROW_BYTES..(j + 1) * FQE_LSB1_ROW_BYTES],
            );
            up_sc2[j] = s2;
            up_sc3[j] = s3;
            up_sc4[j] = encode_row_q4(
                &row,
                &mut up_q4[j * FQE_Q4_ROW_BYTES..(j + 1) * FQE_Q4_ROW_BYTES],
            );

            // Down
            for v in &mut row {
                *v = rng.next_normal() * 0.05;
            }
            let (s2, s3) = encode_row_prog23(
                &row,
                &mut dn_b2[j * FQE_BASE2_ROW_BYTES..(j + 1) * FQE_BASE2_ROW_BYTES],
                &mut dn_l1[j * FQE_LSB1_ROW_BYTES..(j + 1) * FQE_LSB1_ROW_BYTES],
            );
            dn_sc2[j] = s2;
            dn_sc3[j] = s3;
            dn_sc4[j] = encode_row_q4(
                &row,
                &mut dn_q4[j * FQE_Q4_ROW_BYTES..(j + 1) * FQE_Q4_ROW_BYTES],
            );
        }

        let b2 = pack_fqe_base2(
            &imp, &gate_sc2, &up_sc2, &dn_sc2, &gate_b2, &up_b2, &dn_b2,
        );
        let l1 = pack_fqe_lsb1(&gate_sc3, &up_sc3, &dn_sc3, &gate_l1, &up_l1, &dn_l1);
        let q4 = pack_fqe_q4(
            &imp, &gate_sc4, &up_sc4, &dn_sc4, &gate_q4, &up_q4, &dn_q4,
        );
        (b2, l1, q4)
    }

    /// Reference scalar evaluator decoding every weight row via `flact_core`'s `decode_row_*_ref`.
    #[allow(clippy::too_many_arguments)]
    fn eval_expert_reference(
        view: Qwen4ColdExpertView<'_>,
        tok_mask: u8,
        weights: [f32; Q4_MAX_BATCH],
        x_canonical: &[f32],
        batch: usize,
        keep_k: usize,
        swiglu_limit: Option<f32>,
        y_out: &mut [f32],
    ) {
        let (tok_list, tok_len) = decode_tok_mask(tok_mask, batch);
        let toks = &tok_list[..tok_len];
        if toks.is_empty() {
            return;
        }
        let mut w_row = vec![0.0f32; Q4_HIDDEN];
        let mut gate_silu = vec![0.0f32; batch * Q4_MOE_INTER];
        let mut scores = Vec::with_capacity(Q4_MOE_INTER);

        for j in 0..Q4_MOE_INTER {
            let sc = view.gate_scale_at(j);
            match view {
                Qwen4ColdExpertView::Q2(b2) => {
                    decode_row_q2_ref(Qwen4ColdExpertView::base2_gate_row(b2, j), sc, &mut w_row);
                }
                Qwen4ColdExpertView::Q3(b2, l1) => {
                    decode_row_q3_ref(
                        Qwen4ColdExpertView::base2_gate_row(b2, j),
                        Qwen4ColdExpertView::lsb1_gate_row(l1, j),
                        sc,
                        &mut w_row,
                    );
                }
                Qwen4ColdExpertView::Q4(q4) => {
                    decode_row_q4_ref(Qwen4ColdExpertView::q4_gate_row(q4, j), sc, &mut w_row);
                }
            }
            let imp = view.imp_at(j);
            let mut max_sc = 0.0f32;
            for &t in toks {
                let x = &x_canonical[t * Q4_HIDDEN..(t + 1) * Q4_HIDDEN];
                let mut dot = 0.0f64;
                for c in 0..Q4_HIDDEN {
                    dot += (w_row[c] as f64) * (x[c] as f64);
                }
                let gs = silu_maybe_clamped(dot as f32, swiglu_limit);
                gate_silu[t * Q4_MOE_INTER + j] = gs;
                max_sc = max_sc.max(gs.abs() * imp);
            }
            scores.push((max_sc, j));
        }

        let k = keep_k.min(Q4_MOE_INTER);
        if k < Q4_MOE_INTER {
            scores.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
            scores[..k].sort_unstable_by_key(|&(_, j)| j);
        }

        let mut dn_row = vec![0.0f32; Q4_HIDDEN];
        for &(_, j) in &scores[..k] {
            let up_sc = view.up_scale_at(j);
            let dn_sc = view.dn_scale_at(j);
            match view {
                Qwen4ColdExpertView::Q2(b2) => {
                    let (ub, db) = Qwen4ColdExpertView::base2_neuron(b2, j);
                    decode_row_q2_ref(ub, up_sc, &mut w_row);
                    decode_row_q2_ref(db, dn_sc, &mut dn_row);
                }
                Qwen4ColdExpertView::Q3(b2, l1) => {
                    let (ub, db) = Qwen4ColdExpertView::base2_neuron(b2, j);
                    let (ul, dl) = Qwen4ColdExpertView::lsb1_neuron(l1, j);
                    decode_row_q3_ref(ub, ul, up_sc, &mut w_row);
                    decode_row_q3_ref(db, dl, dn_sc, &mut dn_row);
                }
                Qwen4ColdExpertView::Q4(q4) => {
                    let (uq, dq) = Qwen4ColdExpertView::q4_neuron(q4, j);
                    decode_row_q4_ref(uq, up_sc, &mut w_row);
                    decode_row_q4_ref(dq, dn_sc, &mut dn_row);
                }
            }
            for &t in toks {
                let x = &x_canonical[t * Q4_HIDDEN..(t + 1) * Q4_HIDDEN];
                let mut udot = 0.0f64;
                for c in 0..Q4_HIDDEN {
                    udot += (w_row[c] as f64) * (x[c] as f64);
                }
                let coeff = gate_silu[t * Q4_MOE_INTER + j] * (udot as f32) * weights[t];
                let dst = &mut y_out[t * Q4_HIDDEN..(t + 1) * Q4_HIDDEN];
                for c in 0..Q4_HIDDEN {
                    dst[c] += coeff * dn_row[c];
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn required_test_backend() -> Option<CpuColdBackend> {
        match std::env::var("FLACT_TEST_REQUIRE_BACKEND") {
            Ok(raw) if !raw.trim().is_empty() => {
                let name = raw.trim();
                Some(CpuColdBackend::from_name(name).unwrap_or_else(|| {
                    panic!("invalid FLACT_TEST_REQUIRE_BACKEND={name:?}")
                }))
            }
            _ => None,
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn simd_backends_for_test() -> (Vec<CpuColdBackend>, Vec<&'static str>, Vec<&'static str>) {
        let features = CpuIsaFeatures::detect();
        let required = required_test_backend();
        let mut backends = vec![CpuColdBackend::Scalar];
        let mut executed = vec!["scalar"];
        let mut skipped = Vec::new();
        for b in [CpuColdBackend::Vex256, CpuColdBackend::Evex256, CpuColdBackend::Evex512] {
            if b.supports(features) {
                backends.push(b);
                executed.push(b.name());
            } else {
                if required == Some(b) {
                    panic!(
                        "required backend {} unavailable on this CPU: missing {:?}",
                        b.name(),
                        b.missing_features(features)
                    );
                }
                skipped.push(b.name());
            }
        }
        if let Some(req) = required {
            if !backends.contains(&req) {
                panic!("required backend {} was not selected for execution", req.name());
            }
        }
        (backends, executed, skipped)
    }

    #[cfg(target_arch = "x86_64")]
    fn eval_p23_masked(
        backend: CpuColdBackend,
        q3: bool,
        b: &[u8],
        l: Option<&[u8]>,
        sc: f32,
        xq: &Qwen4QuantInputBatch,
        toks: &[usize],
    ) -> [f32; Q4_MAX_BATCH] {
        match backend {
            CpuColdBackend::Scalar => {
                if q3 {
                    dot_p23_scalar_masked::<true>(b, l, sc, xq, toks)
                } else {
                    dot_p23_scalar_masked::<false>(b, None, sc, xq, toks)
                }
            }
            CpuColdBackend::Vex256 => unsafe {
                if q3 {
                    dot_p23_vnni_masked::<true>(b.as_ptr(), l.unwrap().as_ptr(), sc, xq, toks)
                } else {
                    dot_p23_vnni_masked::<false>(b.as_ptr(), std::ptr::null(), sc, xq, toks)
                }
            },
            CpuColdBackend::Evex256 => unsafe {
                if q3 {
                    dot_p23_evex_masked::<true>(b.as_ptr(), l.unwrap().as_ptr(), sc, xq, toks)
                } else {
                    dot_p23_evex_masked::<false>(b.as_ptr(), std::ptr::null(), sc, xq, toks)
                }
            },
            CpuColdBackend::Evex512 => unsafe {
                if q3 {
                    dot_p23_evex512_masked::<true>(b.as_ptr(), l.unwrap().as_ptr(), sc, xq, toks)
                } else {
                    dot_p23_evex512_masked::<false>(b.as_ptr(), std::ptr::null(), sc, xq, toks)
                }
            },
        }
    }

    #[cfg(target_arch = "x86_64")]
    unsafe fn pair_p23_scalar_nt1(
        gb_ptr: *const u8,
        gl_ptr: *const u8,
        g_sc: f32,
        ub_ptr: *const u8,
        ul_ptr: *const u8,
        u_sc: f32,
        xq: &Qwen4QuantInputBatch,
        toks: &[usize],
    ) -> ([f32; Q4_MAX_BATCH], [f32; Q4_MAX_BATCH]) {
        let gb = std::slice::from_raw_parts(gb_ptr, FQE_BASE2_ROW_BYTES);
        let gl = std::slice::from_raw_parts(gl_ptr, FQE_LSB1_ROW_BYTES);
        let ub = std::slice::from_raw_parts(ub_ptr, FQE_BASE2_ROW_BYTES);
        let ul = std::slice::from_raw_parts(ul_ptr, FQE_LSB1_ROW_BYTES);
        (
            dot_p23_scalar_masked::<true>(gb, Some(gl), g_sc, xq, toks),
            dot_p23_scalar_masked::<true>(ub, Some(ul), u_sc, xq, toks),
        )
    }

    #[cfg(target_arch = "x86_64")]
    fn eval_q4_masked(
        backend: CpuColdBackend,
        p: &[u8],
        sc: f32,
        xq: &Qwen4QuantInputBatch,
        toks: &[usize],
    ) -> [f32; Q4_MAX_BATCH] {
        match backend {
            CpuColdBackend::Scalar => dot_q4_scalar_masked(p, sc, xq, toks),
            CpuColdBackend::Vex256 => unsafe { dot_q4_vnni_masked(p.as_ptr(), sc, xq, toks) },
            CpuColdBackend::Evex256 => unsafe { dot_q4_evex_masked(p.as_ptr(), sc, xq, toks) },
            CpuColdBackend::Evex512 => unsafe { dot_q4_evex512_masked(p.as_ptr(), sc, xq, toks) },
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn exact_int_dot_ref(w: &[f32; Q4_HIDDEN], x: &[i8; Q4_HIDDEN]) -> i32 {
        let mut s = 0i32;
        for i in 0..Q4_HIDDEN {
            debug_assert_eq!(w[i], w[i].trunc(), "reference decode must be integer at {i}");
            s += (w[i] as i32) * (x[i] as i32);
        }
        s
    }

    #[test]
    fn canonical_permutation_and_exact_integer_dot_reference() {
        #[cfg(target_arch = "x86_64")]
        {
            let (backends, executed, skipped) = simd_backends_for_test();
            eprintln!(
                "[canonical-exact-dot] executed={executed:?} skipped={skipped:?}"
            );

            // Two distinct byte rows per format: random and structured (planes/halves/adjacent groups differ).
            let mut seed: u64 = 0xA5A5_1234_DEAD_BEEF;
            let mut next = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            for row_idx in 0..2usize {
                let mut b2 = vec![0u8; FQE_BASE2_ROW_BYTES];
                let mut l1 = vec![0u8; FQE_LSB1_ROW_BYTES];
                let mut q4 = vec![0u8; FQE_Q4_ROW_BYTES];
                for i in 0..b2.len() {
                    b2[i] = if row_idx == 0 { (next() >> 32) as u8 } else { ((i * 37 + 11) & 0xFF) as u8 };
                }
                for i in 0..l1.len() {
                    l1[i] = if row_idx == 0 { (next() >> 40) as u8 } else { ((i * 53 + 7) & 0xFF) as u8 };
                }
                for i in 0..q4.len() {
                    q4[i] = if row_idx == 0 { (next() >> 17) as u8 } else { ((i * 71 + 3) & 0xFF) as u8 };
                }
                let mut w2 = [0.0f32; Q4_HIDDEN];
                let mut w3 = [0.0f32; Q4_HIDDEN];
                let mut w4 = [0.0f32; Q4_HIDDEN];
                decode_row_q2_ref(&b2, 1.0, &mut w2);
                decode_row_q3_ref(&b2, &l1, 1.0, &mut w3);
                decode_row_q4_ref(&q4, 1.0, &mut w4);

                // One canonical coordinate at a time; values include -128,-127,1,127,-1.
                let mut x = [0i8; Q4_HIDDEN];
                for coord in 0..Q4_HIDDEN {
                    x.fill(0);
                    x[coord] = [-128i8, -127, 1, 127, -1][coord % 5];
                    let xq = Qwen4QuantInputBatch::from_canonical_i8(&[x], &[1.0]);
                    let e2 = exact_int_dot_ref(&w2, &x) as f32;
                    let e3 = exact_int_dot_ref(&w3, &x) as f32;
                    let e4 = exact_int_dot_ref(&w4, &x) as f32;
                    for &backend in &backends {
                        let g2 = eval_p23_masked(backend, false, &b2, None, 1.0, &xq, &[0]);
                        let g3 = eval_p23_masked(backend, true, &b2, Some(&l1), 1.0, &xq, &[0]);
                        let g4 = eval_q4_masked(backend, &q4, 1.0, &xq, &[0]);
                        assert_eq!(g2[0], e2, "Q2 row={row_idx} coord={coord} backend={}", backend.name());
                        assert_eq!(g3[0], e3, "Q3 row={row_idx} coord={coord} backend={}", backend.name());
                        assert_eq!(g4[0], e4, "Q4 row={row_idx} coord={coord} backend={}", backend.name());
                        for t in 1..Q4_MAX_BATCH {
                            assert_eq!(g2[t], 0.0, "Q2 inactive token {t} nonzero");
                            assert_eq!(g3[t], 0.0, "Q3 inactive token {t} nonzero");
                            assert_eq!(g4[t], 0.0, "Q4 inactive token {t} nonzero");
                        }
                    }
                }

                // Special dense activations: zeros, extremes, alternating, random, nonzero and zero sums.
                let mut specials: Vec<[i8; Q4_HIDDEN]> = Vec::new();
                specials.push([0i8; Q4_HIDDEN]);
                specials.push([-128i8; Q4_HIDDEN]);
                specials.push([127i8; Q4_HIDDEN]);
                specials.push([-127i8; Q4_HIDDEN]);
                let mut alt = [0i8; Q4_HIDDEN];
                for i in 0..Q4_HIDDEN { alt[i] = if i & 1 == 0 { -127 } else { 127 }; }
                specials.push(alt);
                let mut one = [0i8; Q4_HIDDEN];
                one[0] = 127;
                specials.push(one);
                let mut rnd = [0i8; Q4_HIDDEN];
                for i in 0..Q4_HIDDEN { rnd[i] = (next() >> 24) as i8; }
                specials.push(rnd);
                for x in specials {
                    let xq = Qwen4QuantInputBatch::from_canonical_i8(&[x], &[1.0]);
                    let e2 = exact_int_dot_ref(&w2, &x) as f32;
                    let e3 = exact_int_dot_ref(&w3, &x) as f32;
                    let e4 = exact_int_dot_ref(&w4, &x) as f32;
                    for &backend in &backends {
                        assert_eq!(eval_p23_masked(backend, false, &b2, None, 1.0, &xq, &[0])[0], e2, "special Q2 {}", backend.name());
                        assert_eq!(eval_p23_masked(backend, true, &b2, Some(&l1), 1.0, &xq, &[0])[0], e3, "special Q3 {}", backend.name());
                        assert_eq!(eval_q4_masked(backend, &q4, 1.0, &xq, &[0])[0], e4, "special Q4 {}", backend.name());
                    }
                }
            }

            // Normal scales with a non-unit inv_sc: check against integer reference * scale.
            let mut b2 = vec![0u8; FQE_BASE2_ROW_BYTES];
            let mut l1 = vec![0u8; FQE_LSB1_ROW_BYTES];
            let mut q4 = vec![0u8; FQE_Q4_ROW_BYTES];
            for i in 0..b2.len() { b2[i] = (next() >> 32) as u8; }
            for i in 0..l1.len() { l1[i] = (next() >> 40) as u8; }
            for i in 0..q4.len() { q4[i] = (next() >> 17) as u8; }
            let mut w2 = [0.0f32; Q4_HIDDEN];
            let mut w3 = [0.0f32; Q4_HIDDEN];
            let mut w4 = [0.0f32; Q4_HIDDEN];
            decode_row_q2_ref(&b2, 1.0, &mut w2);
            decode_row_q3_ref(&b2, &l1, 1.0, &mut w3);
            decode_row_q4_ref(&q4, 1.0, &mut w4);
            let mut x = [0i8; Q4_HIDDEN];
            for i in 0..Q4_HIDDEN { x[i] = (next() >> 24) as i8; }
            let inv_sc = 0.0137f32;
            let row_sc = 0.371f32;
            let xq = Qwen4QuantInputBatch::from_canonical_i8(&[x], &[inv_sc]);
            let scale = row_sc * inv_sc;
            let exp2 = exact_int_dot_ref(&w2, &x) as f32 * scale;
            let exp3 = exact_int_dot_ref(&w3, &x) as f32 * scale;
            let exp4 = exact_int_dot_ref(&w4, &x) as f32 * scale;
            for &backend in &backends {
                for (name, got, exp) in [
                    ("Q2", eval_p23_masked(backend, false, &b2, None, row_sc, &xq, &[0])[0], exp2),
                    ("Q3", eval_p23_masked(backend, true, &b2, Some(&l1), row_sc, &xq, &[0])[0], exp3),
                    ("Q4", eval_q4_masked(backend, &q4, row_sc, &xq, &[0])[0], exp4),
                ] {
                    let tol = 2e-5 * (1.0 + exp.abs());
                    assert!((got - exp).abs() <= tol, "{name} scaled backend={} got={got} exp={exp}", backend.name());
                }
            }
        }
    }

    #[test]
    fn test_qwen4_fqe_layout_constants_and_permutation_luts() {
        assert_eq!(FQE_HDR_BYTES, 8_192);
        assert_eq!(FQE_BASE2_NEURONS_OFF, 270_336);
        assert_eq!(FQE_BASE2_EXPERT_BYTES, 794_624);
        assert_eq!(FQE_LSB1_NEURONS_OFF, 139_264);
        assert_eq!(FQE_LSB1_EXPERT_BYTES, 401_408);
        assert_eq!(FQE_Q4_NEURONS_OFF, 532_480);
        assert_eq!(FQE_Q4_EXPERT_BYTES, 1_581_056);
        assert_eq!(FQE_Q3_EXPERT_BYTES, 1_196_032);
        assert_eq!(FQE_BASE2_EXPERT_BYTES % 4096, 0);
        assert_eq!(FQE_LSB1_EXPERT_BYTES % 4096, 0);
        assert_eq!(FQE_Q4_EXPERT_BYTES % 4096, 0);

        // Verify both [u16; 2048] LUTs are exact bijections on 0..2048
        let mut seen_p23 = vec![false; Q4_HIDDEN];
        let mut seen_q4 = vec![false; Q4_HIDDEN];
        for pos in 0..Q4_HIDDEN {
            let c1 = P23_SLOT_TO_CANON[pos] as usize;
            let c2 = Q4_SLOT_TO_CANON[pos] as usize;
            assert!(c1 < Q4_HIDDEN && !seen_p23[c1]);
            assert!(c2 < Q4_HIDDEN && !seen_q4[c2]);
            seen_p23[c1] = true;
            seen_q4[c2] = true;
        }
    }

    #[test]
    fn test_qwen4_cold_q2_q3_q4_b1_b4_matches_reference() {
        let (b2, l1, q4) = build_synthetic_fqe_expert(0x4040_0001);
        let pool = CpuSpinPool::new(4);
        let mut rng = Rng::new(0xBEEF_4096);

        for &batch in &[1usize, 4usize] {
            let mut x_f32 = vec![0.0f32; batch * Q4_HIDDEN];
            for v in &mut x_f32 {
                *v = rng.next_normal();
            }
            let xq = Qwen4QuantInputBatch::from_f32_batch(&x_f32, batch);

            // Reconstruct exact dequantized canonical x_q_f32 so we can check BOTH:
            // (a) bit-level kernel exactness (< 1e-4 max abs diff & cos > 0.999999)
            // (b) end-to-end vs unquantized f32 input (cos > 0.9999)
            let mut x_q_f32 = vec![0.0f32; batch * Q4_HIDDEN];
            for t in 0..batch {
                for (pos, &canon) in P23_SLOT_TO_CANON.iter().enumerate() {
                    x_q_f32[t * Q4_HIDDEN + canon as usize] =
                        (xq.x_p23[t][pos] as f32) * xq.inv_sc[t];
                }
            }

            let mask = if batch == 1 { 0b0001u8 } else { 0b1101u8 };
            let weights = [0.42f32, 0.19, 0.31, 0.27];

            let variants: [(&str, Qwen4ColdExpertView<'_>); 3] = [
                ("Q2", Qwen4ColdExpertView::Q2(&b2)),
                ("Q3", Qwen4ColdExpertView::Q3(&b2, &l1)),
                ("Q4", Qwen4ColdExpertView::Q4(&q4)),
            ];

            for (name, view) in variants {
                let mut y_got = vec![0.0f32; batch * Q4_HIDDEN];
                run_qwen4_cold_experts_masked_add(
                    &pool,
                    &[(view, mask, weights)],
                    &xq,
                    Q4_DEFAULT_KEEP_K,
                    4,
                    &mut y_got,
                );

                // (a) Exact match vs scalar decode_row_*_ref on quantized x_q_f32
                let mut y_ref_q = vec![0.0f32; batch * Q4_HIDDEN];
                eval_expert_reference(
                    view,
                    mask,
                    weights,
                    &x_q_f32,
                    batch,
                    Q4_DEFAULT_KEEP_K,
                    None,
                    &mut y_ref_q,
                );

                // (b) Dense (keep_k = 512) end-to-end match vs scalar decode_row_*_ref on raw unquantized f32 x_f32
                let mut y_got_dense = vec![0.0f32; batch * Q4_HIDDEN];
                run_qwen4_cold_experts_masked_add(
                    &pool,
                    &[(view, mask, weights)],
                    &xq,
                    Q4_MOE_INTER,
                    4,
                    &mut y_got_dense,
                );
                let mut y_ref_f32 = vec![0.0f32; batch * Q4_HIDDEN];
                eval_expert_reference(
                    view,
                    mask,
                    weights,
                    &x_f32,
                    batch,
                    Q4_MOE_INTER,
                    None,
                    &mut y_ref_f32,
                );

                for t in 0..batch {
                    let sl_got = &y_got[t * Q4_HIDDEN..(t + 1) * Q4_HIDDEN];
                    let sl_rq = &y_ref_q[t * Q4_HIDDEN..(t + 1) * Q4_HIDDEN];
                    let sl_got_d = &y_got_dense[t * Q4_HIDDEN..(t + 1) * Q4_HIDDEN];
                    let sl_rf = &y_ref_f32[t * Q4_HIDDEN..(t + 1) * Q4_HIDDEN];

                    if (mask & (1u8 << t)) == 0 {
                        // Masked-out token MUST remain strictly 0.0!
                        for &v in sl_got {
                            assert_eq!(v, 0.0, "{name} B={batch} tok={t} should be masked out");
                        }
                        continue;
                    }

                    let max_diff_q = sl_got
                        .iter()
                        .zip(sl_rq.iter())
                        .map(|(&a, &b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    let cos_q = cosine_sim(sl_got, sl_rq);
                    let cos_f = cosine_sim(sl_got_d, sl_rf);

                    assert!(
                        max_diff_q < 1e-4,
                        "{name} B={batch} tok={t} max_diff vs ref(x_q) too large: {max_diff_q}"
                    );
                    assert!(
                        cos_q > 0.999999,
                        "{name} B={batch} tok={t} cos vs ref(x_q) too low: {cos_q}"
                    );
                    assert!(
                        cos_f > 0.9995,
                        "{name} B={batch} tok={t} end-to-end dense cos vs ref(raw f32) too low: {cos_f}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_qwen4_cold_mixed_experts_and_unclamped_silu() {
        let (b2_a, l1_a, _) = build_synthetic_fqe_expert(0x1111_2222);
        let (b2_b, _, q4_b) = build_synthetic_fqe_expert(0x3333_4444);
        let pool = CpuSpinPool::new(4);
        let mut scratch = Qwen4CpuScratch::new();

        // Large activations so silu(gate) exceeds 10.0, verifying default is unclamped exact silu!
        let mut rng = Rng::new(0x9999_8888);
        let mut x = vec![0.0f32; 4 * Q4_HIDDEN];
        for v in &mut x {
            *v = rng.next_normal() * 8.0;
        }
        let xq = Qwen4QuantInputBatch::from_f32_batch(&x, 4);
        let mut x_q_f32 = vec![0.0f32; 4 * Q4_HIDDEN];
        for t in 0..4 {
            for (pos, &canon) in P23_SLOT_TO_CANON.iter().enumerate() {
                x_q_f32[t * Q4_HIDDEN + canon as usize] = (xq.x_p23[t][pos] as f32) * xq.inv_sc[t];
            }
        }

        let batch_experts = [
            (Qwen4ColdExpertView::Q2(&b2_b), 0b0011u8, [0.3, 0.2, 0.0, 0.0]),
            (
                Qwen4ColdExpertView::Q3(&b2_a, &l1_a),
                0b1111u8,
                [0.2, 0.3, 0.4, 0.5],
            ),
            (Qwen4ColdExpertView::Q4(&q4_b), 0b1010u8, [0.0, 0.5, 0.0, 0.5]),
        ];

        let mut y_unclamped = vec![0.0f32; 4 * Q4_HIDDEN];
        run_qwen4_cold_experts_masked_add_with_scratch(
            &pool,
            &mut scratch,
            &batch_experts,
            &xq,
            Q4_DEFAULT_KEEP_K,
            4,
            None,
            &mut y_unclamped,
        );

        let mut y_ref = vec![0.0f32; 4 * Q4_HIDDEN];
        for &(view, mask, w) in &batch_experts {
            eval_expert_reference(
                view,
                mask,
                w,
                &x_q_f32,
                4,
                Q4_DEFAULT_KEEP_K,
                None,
                &mut y_ref,
            );
        }

        let cos_mixed = cosine_sim(&y_unclamped, &y_ref);
        assert!(
            cos_mixed > 0.999999,
            "mixed Q2+Q3+Q4 batch cos mismatch: {cos_mixed}"
        );

        // Also verify optional clamping alters output when activations are large and matches clamped ref.
        let mut y_clamped = vec![0.0f32; 4 * Q4_HIDDEN];
        run_qwen4_cold_experts_masked_add_with_scratch(
            &pool,
            &mut scratch,
            &batch_experts,
            &xq,
            Q4_DEFAULT_KEEP_K,
            4,
            Some(10.0),
            &mut y_clamped,
        );
        let mut y_clamped_ref = vec![0.0f32; 4 * Q4_HIDDEN];
        for &(view, mask, w) in &batch_experts {
            eval_expert_reference(
                view,
                mask,
                w,
                &x_q_f32,
                4,
                Q4_DEFAULT_KEEP_K,
                Some(10.0),
                &mut y_clamped_ref,
            );
        }
        let cos_clamped = cosine_sim(&y_clamped, &y_clamped_ref);
        assert!(
            cos_clamped > 0.999999,
            "clamped mixed batch cos mismatch: {cos_clamped}"
        );
    }

    #[test]
    fn test_qwen4_quant_input_permute_bit_exact() {
        let mut rng = Rng::new(0xA7C2_5190);
        let mut canon = [[0i8; Q4_HIDDEN]; Q4_MAX_BATCH];
        let inv_sc = [0.01f32, 0.02, 0.03, 0.04];
        for t in 0..Q4_MAX_BATCH {
            for i in 0..Q4_HIDDEN {
                let v = ((rng.next_f32() * 254.0).round() as i32 - 127).clamp(-127, 127);
                canon[t][i] = v as i8;
            }
        }

        let mut xq_full = Qwen4QuantInputBatch::default();
        xq_full.update_from_canonical_i8(&canon, &inv_sc);

        let mut xq_p23 = Qwen4QuantInputBatch::default();
        xq_p23.update_p23_only_from_canonical_i8(&canon, &inv_sc);

        for t in 0..Q4_MAX_BATCH {
            let expected_sum: i32 = canon[t].iter().map(|&q| q as i32).sum();
            assert_eq!(xq_full.sum_x[t], expected_sum, "full sum_x mismatch tok {t}");
            assert_eq!(xq_p23.sum_x[t], expected_sum, "p23 sum_x mismatch tok {t}");
            for pos in 0..Q4_HIDDEN {
                let ep = canon[t][P23_SLOT_TO_CANON[pos] as usize];
                let eq = canon[t][Q4_SLOT_TO_CANON[pos] as usize];
                assert_eq!(xq_full.x_p23[t][pos], ep, "full p23 mismatch tok {t} pos {pos}");
                assert_eq!(xq_p23.x_p23[t][pos], ep, "p23-only mismatch tok {t} pos {pos}");
                assert_eq!(xq_full.x_q4[t][pos], eq, "full q4 mismatch tok {t} pos {pos}");
            }
        }
    }

    #[test]
    fn test_qwen4_cold_fused_dense_matches_reference_all_variants() {
        // Build 6 distinct synthetic experts covering Q2, Q3, Q4 across B=1..=4 and n_exp=1,3,6.
        let built: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = (0..6u64)
            .map(|i| build_synthetic_fqe_expert(0x5555_0000 + i * 17))
            .collect();
        let pool = CpuSpinPool::new(8);
        let mut scratch = Qwen4CpuScratch::new();
        let mut rng = Rng::new(0xD35E_0512);

        for batch in 1..=Q4_MAX_BATCH {
            let mut x_f32 = vec![0.0f32; batch * Q4_HIDDEN];
            for v in &mut x_f32 {
                *v = rng.next_normal();
            }
            let xq = Qwen4QuantInputBatch::from_f32_batch(&x_f32, batch);
            let mut x_q_f32 = vec![0.0f32; batch * Q4_HIDDEN];
            for t in 0..batch {
                for (pos, &canon) in P23_SLOT_TO_CANON.iter().enumerate() {
                    x_q_f32[t * Q4_HIDDEN + canon as usize] =
                        (xq.x_p23[t][pos] as f32) * xq.inv_sc[t];
                }
            }

            let full_mask = ((1u16 << batch) - 1) as u8;
            for &n_exp in &[1usize, 3, 6] {
                for kind in 0..3usize {
                    let mut list = Vec::with_capacity(n_exp);
                    for ei in 0..n_exp {
                        let (ref b2, ref l1, ref q4) = built[ei];
                        let view = match kind {
                            0 => Qwen4ColdExpertView::Q2(b2),
                            1 => Qwen4ColdExpertView::Q3(b2, l1),
                            _ => Qwen4ColdExpertView::Q4(q4),
                        };
                        // Exercise varying popcount masks (1..=batch) across experts
                        let raw_mask = match ei % 4 {
                            0 => full_mask,
                            1 => 1u8,
                            2 => (0b0101u8 & full_mask).max(1),
                            _ => (0b1110u8 & full_mask).max(1),
                        };
                        let wts = [
                            0.15 + 0.03 * ei as f32,
                            0.20 + 0.02 * ei as f32,
                            0.12 + 0.04 * ei as f32,
                            0.18 + 0.01 * ei as f32,
                        ];
                        list.push((view, raw_mask, wts));
                    }

                    // Pre-seed y_got and y_ref with non-zero bias to verify += accumulation!
                    let mut y_got = vec![0.125f32; batch * Q4_HIDDEN];
                    let mut y_ref = vec![0.125f32; batch * Q4_HIDDEN];
                    run_qwen4_cold_experts_masked_add_with_scratch(
                        &pool,
                        &mut scratch,
                        &list,
                        &xq,
                        Q4_MOE_INTER,
                        8,
                        None,
                        &mut y_got,
                    );
                    for &(view, mask, wts) in &list {
                        eval_expert_reference(
                            view,
                            mask,
                            wts,
                            &x_q_f32,
                            batch,
                            Q4_MOE_INTER,
                            None,
                            &mut y_ref,
                        );
                    }

                    let max_diff = y_got
                        .iter()
                        .zip(y_ref.iter())
                        .map(|(&a, &b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    let cos = cosine_sim(&y_got, &y_ref);
                    assert!(
                        max_diff < 1e-4,
                        "dense kind={kind} B={batch} n_exp={n_exp} max_diff={max_diff} >= 1e-4"
                    );
                    assert!(
                        cos > 0.999999,
                        "dense kind={kind} B={batch} n_exp={n_exp} cos={cos}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_qwen4_cold_sparse_nexp_6_inline_topk_matches_reference() {
        let built: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = (0..6u64)
            .map(|i| build_synthetic_fqe_expert(0x7777_0000 + i * 31))
            .collect();
        let pool = CpuSpinPool::new(8);
        let mut scratch = Qwen4CpuScratch::new();
        let mut rng = Rng::new(0x5A5A_1234);

        let batch = 4usize;
        let mut x_f32 = vec![0.0f32; batch * Q4_HIDDEN];
        for v in &mut x_f32 {
            *v = rng.next_normal();
        }
        let xq = Qwen4QuantInputBatch::from_f32_batch(&x_f32, batch);
        let mut x_q_f32 = vec![0.0f32; batch * Q4_HIDDEN];
        for t in 0..batch {
            for (pos, &canon) in P23_SLOT_TO_CANON.iter().enumerate() {
                x_q_f32[t * Q4_HIDDEN + canon as usize] = (xq.x_p23[t][pos] as f32) * xq.inv_sc[t];
            }
        }

        let list = [
            (Qwen4ColdExpertView::Q3(&built[0].0, &built[0].1), 0b0001u8, [0.3, 0.0, 0.0, 0.0]),
            (Qwen4ColdExpertView::Q3(&built[1].0, &built[1].1), 0b0011u8, [0.2, 0.25, 0.0, 0.0]),
            (Qwen4ColdExpertView::Q3(&built[2].0, &built[2].1), 0b0111u8, [0.1, 0.2, 0.3, 0.0]),
            (Qwen4ColdExpertView::Q3(&built[3].0, &built[3].1), 0b1111u8, [0.15, 0.15, 0.15, 0.15]),
            (Qwen4ColdExpertView::Q2(&built[4].0), 0b1010u8, [0.0, 0.2, 0.0, 0.25]),
            (Qwen4ColdExpertView::Q4(&built[5].2), 0b1100u8, [0.0, 0.0, 0.35, 0.4]),
        ];

        let mut y_got = vec![0.0f32; batch * Q4_HIDDEN];
        let mut y_ref = vec![0.0f32; batch * Q4_HIDDEN];
        run_qwen4_cold_experts_masked_add_with_scratch(
            &pool,
            &mut scratch,
            &list,
            &xq,
            256,
            8,
            None,
            &mut y_got,
        );
        for &(view, mask, wts) in &list {
            eval_expert_reference(view, mask, wts, &x_q_f32, batch, 256, None, &mut y_ref);
        }

        let max_diff = y_got
            .iter()
            .zip(y_ref.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let cos = cosine_sim(&y_got, &y_ref);
        assert!(max_diff < 1e-4, "sparse n_exp=6 max_diff={max_diff}");
        assert!(cos > 0.999999, "sparse n_exp=6 cos={cos}");
    }

    #[test]
    #[ignore]
    fn bench_cpu_cold_ddr5_breakdown() {
        use std::time::Instant;
        #[cfg(target_arch = "x86_64")]
        fn scalar_stage3_p23_unpermute(
            partials: &mut [f32],
            nt: usize,
            batch: usize,
            y_rot_out: &mut [f32],
        ) {
            let stride_y = batch * Q4_HIDDEN;
            for tid in 1..nt {
                let src_off = tid * stride_y;
                for i in 0..stride_y {
                    partials[i] += partials[src_off + i];
                }
            }
            for t in 0..batch {
                let base = t * Q4_HIDDEN;
                let dst = &mut y_rot_out[base..base + Q4_HIDDEN];
                for pos in 0..Q4_HIDDEN {
                    dst[P23_SLOT_TO_CANON[pos] as usize] += partials[base + pos];
                }
            }
        }
        let requested = std::env::var(CpuColdBackend::ENV_VAR).unwrap_or_else(|_| "auto".into());
        let features = CpuIsaFeatures::detect();
        let backend = resolve_cpu_cold_backend();
        println!(
            "[BENCH CONFIG] requested={} resolved={} threads_env={:?} features={:?}",
            requested, backend.name(), std::env::var("FLACT_CPU_BACKEND").ok(), features
        );

        // Allocate 160 distinct Q3 experts (~191 MB >> 24 MB L3) to force 100% cold DDR5 reads!
        let n_pool_exps = 160usize;
        let (b2_0, l1_0, _) = build_synthetic_fqe_expert(0x1234_5678);
        let mut b2_pool = Vec::with_capacity(n_pool_exps);
        let mut l1_pool = Vec::with_capacity(n_pool_exps);
        for i in 0..n_pool_exps {
            let mut b = b2_0.clone();
            let mut l = l1_0.clone();
            b[0] = (i & 0xFF) as u8;
            l[0] = (i & 0xFF) as u8;
            b2_pool.push(b);
            l1_pool.push(l);
        }

        let mut rng = Rng::new(0xBEEF_CAFE);
        let batch = 4usize;
        let mut x_f32 = vec![0.0f32; batch * Q4_HIDDEN];
        for v in &mut x_f32 {
            *v = rng.next_normal();
        }
        let xq = Qwen4QuantInputBatch::from_f32_batch(&x_f32, batch);

        // Build 32 layers × 5 experts = 160 experts/step with realistic B=4 mask distribution
        // (70% 1-tok, 20% 2-tok, 10% 3..4-tok -> avg 1.4 toks/expert)
        let masks = [0b0001u8, 0b0010, 0b0100, 0b1000, 0b0011, 0b0101, 0b0001, 0b0010, 0b0111, 0b1000];
        let wts = [0.25f32, 0.25, 0.25, 0.25];
        let mut scratch = Qwen4CpuScratch::new();
        let mut y = vec![0.0f32; batch * Q4_HIDDEN];

        for &nt in &[6usize, 8, 10, 12] {
            let pool = CpuSpinPool::new(nt);
            // Warm up pool (backend already resolved and validated once).
            for l in 0..32 {
                let mut exps = Vec::with_capacity(5);
                for k in 0..5 {
                    let idx = l * 5 + k;
                    exps.push((
                        Qwen4ColdExpertView::Q3(&b2_pool[idx], &l1_pool[idx]),
                        masks[idx % masks.len()],
                        wts,
                    ));
                }
                y.fill(0.0);
                run_qwen4_cold_experts_masked_add_impl(
                    &pool, &mut scratch, &exps, &xq, 512, nt, None, backend, &mut y,
                );
            }

            // Measure 3 passes over all 160 experts (5 per layer, 32 layers) — back-to-back (hot pool)
            let reps = 3usize;
            let t0 = Instant::now();
            for _ in 0..reps {
                for l in 0..32 {
                    let mut exps = Vec::with_capacity(5);
                    for k in 0..5 {
                        let idx = l * 5 + k;
                        exps.push((
                            Qwen4ColdExpertView::Q3(&b2_pool[idx], &l1_pool[idx]),
                            masks[idx % masks.len()],
                            wts,
                        ));
                    }
                    y.fill(0.0);
                    run_qwen4_cold_experts_masked_add_impl(
                        &pool, &mut scratch, &exps, &xq, 512, nt, None, backend, &mut y,
                    );
                }
            }
            let us_total = t0.elapsed().as_secs_f64() * 1e6;
            let total_exps = (reps * n_pool_exps) as f64;
            let us_per_exp = us_total / total_exps;
            let gb_s = (FQE_Q3_EXPERT_BYTES as f64) / (us_per_exp * 1e3);
            println!(
                "[BENCH backend={} stage=dense k=512 format=Q3 NT=4 threads={} kernel={} ] {:.2} ms/160exp | {:5.1} us/exp | {:5.2} GB/s",
                backend.name(), nt, backend.name(), us_per_exp * 160.0 / 1000.0, us_per_exp, gb_s
            );

            // Also measure with 200us inter-layer gap (simulating GPU wait -> futex sleep/wake!)
            let mut cold_sum_us = 0.0f64;
            for l in 0..32 {
                std::thread::sleep(std::time::Duration::from_micros(200));
                let mut exps = Vec::with_capacity(5);
                for k in 0..5 {
                    let idx = l * 5 + k;
                    exps.push((
                        Qwen4ColdExpertView::Q3(&b2_pool[idx], &l1_pool[idx]),
                        masks[idx % masks.len()],
                        wts,
                    ));
                }
                y.fill(0.0);
                let tl = Instant::now();
                run_qwen4_cold_experts_masked_add_impl(
                    &pool, &mut scratch, &exps, &xq, 512, nt, None, backend, &mut y,
                );
                cold_sum_us += tl.elapsed().as_secs_f64() * 1e6;
            }
            let us_gap = cold_sum_us / (n_pool_exps as f64);
            let gb_gap = (FQE_Q3_EXPERT_BYTES as f64) / (us_gap * 1e3);
            println!(
                "[BENCH backend={} stage=dense-gap k=512 format=Q3 NT=4 threads={} kernel={} ] {:.2} ms/160exp | {:5.1} us/exp | {:5.2} GB/s",
                backend.name(), nt, backend.name(), us_gap * 160.0 / 1000.0, us_gap, gb_gap
            );
        }

        // Isolated stages: dispatch dot by actual backend outside the row loop; report kernel/config.
        #[cfg(target_arch = "x86_64")]
        {
            type PairP23Fn = unsafe fn(
                *const u8, *const u8, f32, *const u8, *const u8, f32,
                &Qwen4QuantInputBatch, &[usize],
            ) -> ([f32; Q4_MAX_BATCH], [f32; Q4_MAX_BATCH]);
            let (pair_fn, dot_kernel): (PairP23Fn, &str) = match backend {
                CpuColdBackend::Scalar => (pair_p23_scalar_nt1, "scalar"),
                CpuColdBackend::Vex256 => (dot_pair_p23_vnni_nt::<true, 1>, "vex256"),
                CpuColdBackend::Evex256 => (dot_pair_p23_evex_nt::<true, 1>, "evex256"),
                CpuColdBackend::Evex512 => (dot_pair_p23_evex512_nt::<true, 1>, "evex512"),
            };
            let pool12 = CpuSpinPool::new(12);
            let t_dot = Instant::now();
            for l in 0..32 {
                let b_ref = &b2_pool[l * 5..l * 5 + 5];
                let l_ref = &l1_pool[l * 5..l * 5 + 5];
                let next = AtomicUsize::new(0);
                pool12.run(12, &|_tid, _| {
                    let mut sink = 0.0f32;
                    loop {
                        let g0 = next.fetch_add(16, Ordering::Relaxed);
                        if g0 >= 5 * 512 {
                            break;
                        }
                        let ei = g0 / 512;
                        let j0 = g0 % 512;
                        let toks = &[0usize];
                        for j in j0..j0 + 16 {
                            let gb = Qwen4ColdExpertView::base2_gate_row(&b_ref[ei], j);
                            let gl = Qwen4ColdExpertView::lsb1_gate_row(&l_ref[ei], j);
                            let (ub, _) = Qwen4ColdExpertView::base2_neuron(&b_ref[ei], j);
                            let (ul, _) = Qwen4ColdExpertView::lsb1_neuron(&l_ref[ei], j);
                            let (g, u) = unsafe {
                                pair_fn(
                                    gb.as_ptr(), gl.as_ptr(), 1.0,
                                    ub.as_ptr(), ul.as_ptr(), 1.0,
                                    &xq, toks,
                                )
                            };
                            sink += g[0] + u[0];
                        }
                    }
                    std::hint::black_box(sink);
                });
            }
            let us_dot = t_dot.elapsed().as_secs_f64() * 1e6 / 160.0;
            println!(
                "[ISOLATED backend={} stage=gate_up_dot kernel={} format=Q3 NT=1 threads=12] {:5.1} us/exp ({:5.2} GB/s)",
                backend.name(), dot_kernel, us_dot, (512.0 * 1536.0) / (us_dot * 1e3)
            );

            // Down and Stage 3 are dispatched by the actual selected backend.
            type AxpyP23OneFn = unsafe fn(
                *const u8, *const u8, [f32; Q4_MAX_BATCH], &[usize], *mut f32,
            );
            unsafe fn scalar_axpy_p23_q3_nt1(
                b_ptr: *const u8,
                l_ptr: *const u8,
                coeffs: [f32; Q4_MAX_BATCH],
                toks: &[usize],
                y_perm: *mut f32,
            ) {
                let b = std::slice::from_raw_parts(b_ptr, FQE_BASE2_ROW_BYTES);
                let l = std::slice::from_raw_parts(l_ptr, FQE_LSB1_ROW_BYTES);
                let y = std::slice::from_raw_parts_mut(y_perm, Q4_MAX_BATCH * Q4_HIDDEN);
                axpy_p23_scalar_masked::<true>(b, Some(l), coeffs, toks, y);
            }
            let (axpy_fn, down_kernel): (AxpyP23OneFn, &str) = match backend {
                CpuColdBackend::Scalar => (scalar_axpy_p23_q3_nt1, "scalar"),
                CpuColdBackend::Vex256 | CpuColdBackend::Evex256 => {
                    (axpy_p23_f32_one_nt::<true, 1>, "avx2_fma")
                }
                CpuColdBackend::Evex512 => {
                    (axpy_p23_f32_one_evex512::<true, 1>, "evex512_zmm_fma")
                }
            };
            let down_ok = match backend {
                CpuColdBackend::Scalar => true,
                CpuColdBackend::Vex256 | CpuColdBackend::Evex256 => features.avx2 && features.fma,
                CpuColdBackend::Evex512 => CpuColdBackend::Evex512.supports(features),
            };
            if down_ok {
                let t_axpy = Instant::now();
                let mut partials = vec![0.0f32; 12 * batch * Q4_HIDDEN];
                let p_base = partials.as_mut_ptr() as usize;
                for l in 0..32 {
                    let b_ref = &b2_pool[l * 5..l * 5 + 5];
                    let l_ref = &l1_pool[l * 5..l * 5 + 5];
                    let next = AtomicUsize::new(0);
                    pool12.run(12, &|tid, _| {
                        let lp = unsafe { (p_base as *mut f32).add(tid * batch * Q4_HIDDEN) };
                        let toks = &[0usize];
                        let coeffs = [0.5f32, 0.0, 0.0, 0.0];
                        loop {
                            let g0 = next.fetch_add(16, Ordering::Relaxed);
                            if g0 >= 5 * 512 {
                                break;
                            }
                            let ei = g0 / 512;
                            let j0 = g0 % 512;
                            for j in j0..j0 + 16 {
                                let (_, db) = Qwen4ColdExpertView::base2_neuron(&b_ref[ei], j);
                                let (_, dl) = Qwen4ColdExpertView::lsb1_neuron(&l_ref[ei], j);
                                unsafe {
                                    axpy_fn(
                                        db.as_ptr(), dl.as_ptr(), coeffs, toks, lp,
                                    );
                                }
                            }
                        }
                    });
                }
                let us_axpy = t_axpy.elapsed().as_secs_f64() * 1e6 / 160.0;
                println!(
                    "[ISOLATED backend={} stage=down kernel={} format=Q3 NT=1 threads=12] {:5.1} us/exp ({:5.2} GB/s)",
                    backend.name(), down_kernel, us_axpy, (512.0 * 768.0) / (us_axpy * 1e3)
                );
            } else {
                println!(
                    "[ISOLATED backend={} stage=down SKIP missing={}]",
                    backend.name(),
                    match backend {
                        CpuColdBackend::Vex256 | CpuColdBackend::Evex256 => "avx2/fma",
                        CpuColdBackend::Evex512 => "avx512f/bw/vnni",
                        CpuColdBackend::Scalar => "none",
                    }
                );
            }

            let (stage3_kernel, stage3_ok) = match backend {
                CpuColdBackend::Scalar => ("scalar", true),
                CpuColdBackend::Vex256 | CpuColdBackend::Evex256 => ("avx2", features.avx2),
                CpuColdBackend::Evex512 => (
                    "evex512_zmm",
                    CpuColdBackend::Evex512.supports(features),
                ),
            };
            if stage3_ok {
                let mut partials = vec![0.0f32; 12 * batch * Q4_HIDDEN];
                let t_s3 = Instant::now();
                for _ in 0..320 {
                    match backend {
                        CpuColdBackend::Scalar => {
                            scalar_stage3_p23_unpermute(&mut partials, 12, batch, &mut y);
                        }
                        CpuColdBackend::Vex256 | CpuColdBackend::Evex256 => unsafe {
                            stage3_reduce_unpermute_p23_avx2(&partials, 12, batch, &mut y);
                        },
                        CpuColdBackend::Evex512 => unsafe {
                            stage3_reduce_unpermute_p23_evex512(&partials, 12, batch, &mut y);
                        },
                    }
                }
                let us_s3 = t_s3.elapsed().as_secs_f64() * 1e6 / 320.0;
                println!(
                    "[ISOLATED backend={} stage=stage3 kernel={} format=Q3 NT=4 threads=12 B=4] {:5.2} us/layer",
                    backend.name(), stage3_kernel, us_s3
                );
            } else {
                println!(
                    "[ISOLATED backend={} stage=stage3 SKIP missing={}]",
                    backend.name(),
                    match backend {
                        CpuColdBackend::Vex256 | CpuColdBackend::Evex256 => "avx2",
                        CpuColdBackend::Evex512 => "avx512f",
                        CpuColdBackend::Scalar => "none",
                    }
                );
            }
        }
    }

    #[test]
    fn cold_backend_compact_workload_control() {
        #[cfg(target_arch = "x86_64")]
        let backends = {
            let (b, executed, skipped) = simd_backends_for_test();
            eprintln!("[compact-workload] executed={executed:?} skipped={skipped:?}");
            b
        };
        #[cfg(not(target_arch = "x86_64"))]
        let backends = vec![CpuColdBackend::Scalar];

        let (b2, l1, q4) = build_synthetic_fqe_expert(0xC0DE_5120);
        let pool = CpuSpinPool::new(2);
        let mut scratch = Qwen4CpuScratch::new();
        let batch = 2usize;
        let mut x_i8 = [[0i8; Q4_HIDDEN]; Q4_MAX_BATCH];
        let mut inv_sc = [0.0f32; Q4_MAX_BATCH];
        let mut rng = Rng::new(0x5151_2026);
        for t in 0..batch {
            inv_sc[t] = 0.01 * (t as f32 + 1.0);
            for i in 0..Q4_HIDDEN {
                x_i8[t][i] = ((rng.next_f32() * 254.0).round() as i32 - 127).clamp(-127, 127) as i8;
            }
        }
        let xq = Qwen4QuantInputBatch::from_canonical_i8(&x_i8[..batch], &inv_sc[..batch]);
        let views = [
            (Qwen4ColdExpertView::Q2(&b2), 0b10u8, [0.21f32, 0.0, 0.0, 0.0]),
            (Qwen4ColdExpertView::Q3(&b2, &l1), 0b01u8, [0.0, 0.33, 0.0, 0.0]),
            (Qwen4ColdExpertView::Q4(&q4), 0b11u8, [0.17f32, 0.23, 0.0, 0.0]),
        ];
        let mut refs = Vec::new();
        for keep_k in [Q4_MOE_INTER, Q4_DEFAULT_KEEP_K] {
            let mut y_ref = vec![0.125f32; batch * Q4_HIDDEN];
            run_qwen4_cold_experts_masked_add_with_scratch_and_backend(
                &pool, &mut scratch, &views, &xq, keep_k, 2, None,
                CpuColdBackend::Scalar, &mut y_ref,
            );
            refs.push((keep_k, y_ref));
        }
        for &backend in &backends {
            for (keep_k, y_ref) in &refs {
                let mut y = vec![0.125f32; batch * Q4_HIDDEN];
                run_qwen4_cold_experts_masked_add_with_scratch_and_backend(
                    &pool, &mut scratch, &views, &xq, *keep_k, 2, None, backend, &mut y,
                );
                let max_diff = y.iter().zip(y_ref.iter())
                    .map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
                eprintln!(
                    "[compact-workload] backend={} stage={} kernel={} format=Q2+Q3+Q4 NT=2 threads=2 keep_k={} max_diff={:e}",
                    backend.name(),
                    if *keep_k == Q4_MOE_INTER { "dense" } else { "sparse" },
                    backend.name(),
                    keep_k, max_diff
                );
                assert!(max_diff < 1e-4,
                    "compact workload backend={} keep_k={} max_diff={max_diff}",
                    backend.name(), keep_k);
            }
        }
        // Also exercise the environment-resolved public entry point exactly once.
        let mut y_env = vec![0.125f32; batch * Q4_HIDDEN];
        run_qwen4_cold_experts_masked_add_with_scratch(
            &pool, &mut scratch, &views, &xq, Q4_DEFAULT_KEEP_K, 2, None, &mut y_env,
        );
        let resolved = resolve_cpu_cold_backend();
        let y_ref_sparse = &refs[1].1;
        let max_diff = y_env.iter().zip(y_ref_sparse.iter())
            .map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!(
            "[compact-workload] env-resolved backend={} stage=sparse kernel={} max_diff={:e}",
            resolved.name(), resolved.name(), max_diff
        );
        assert!(max_diff < 1e-4, "env-resolved backend max_diff={max_diff}");
    }

    #[test]
    fn cold_backend_scheduler_keep_k_scratch_matrix() {
        // Address the acceptance matrix branches beyond the main equivalence test:
        // n_active = 2/3/8/9 (Stage 1 static/dynamic split and top-k 8/9 threshold),
        // keep_k = 0/1/180/511/512/>512 (dense/sparse/clamp), and scratch reuse across
        // Q3 -> Q4 -> mixed and B=4 -> 1 -> 4 transitions.
        let (b2, l1, q4) = build_synthetic_fqe_expert(0x5C4E_D01E);
        let pool = CpuSpinPool::new(4);
        let mut scratch = Qwen4CpuScratch::new();
        let mut scratch_ref = Qwen4CpuScratch::new();

        #[cfg(target_arch = "x86_64")]
        let (backends, executed, skipped) = {
            let (b, e, sk) = simd_backends_for_test();
            eprintln!("[scheduler-matrix] executed={e:?} skipped={sk:?}");
            (b, e, sk)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let (backends, executed, skipped) = (
            vec![CpuColdBackend::Scalar], vec!["scalar"], Vec::<&str>::new(),
        );
        let _ = (&executed, &skipped);

        let make_xq = |batch: usize, seed: u64| -> Qwen4QuantInputBatch {
            let mut rng = Rng::new(seed);
            let mut x_i8 = [[0i8; Q4_HIDDEN]; Q4_MAX_BATCH];
            let mut inv_sc = [0.0f32; Q4_MAX_BATCH];
            for t in 0..batch {
                inv_sc[t] = 0.013 * (t as f32 + 1.0);
                for i in 0..Q4_HIDDEN {
                    x_i8[t][i] = ((rng.next_f32() * 254.0).round() as i32 - 127)
                        .clamp(-127, 127) as i8;
                }
            }
            Qwen4QuantInputBatch::from_canonical_i8(&x_i8[..batch], &inv_sc[..batch])
        };

        let compare_y = |got: &[f32], exp: &[f32], label: &str| {
            let max_diff = got.iter().zip(exp.iter())
                .map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 2e-4, "{label} max_diff={max_diff}");
            if exp.iter().any(|&v| v != 0.0) {
                let cos = cosine_sim(got, exp);
                assert!(cos > 0.999999, "{label} cos={cos}");
            }
        };

        // Dense/sparse counts n_active=2,3,8,9, B=1 and B=4, one and four threads.
        for &(n_exp, batch, threads) in &[
            (2usize, 1usize, 1usize),
            (3, 4, 2),
            (8, 1, 4),
            (9, 4, 4),
        ] {
            let xq = make_xq(batch, 0x9E00 + n_exp as u64);
            let full = ((1usize << batch) - 1) as u8;
            let mut views = Vec::with_capacity(n_exp);
            for ei in 0..n_exp {
                let view = match ei % 3 {
                    0 => Qwen4ColdExpertView::Q2(&b2),
                    1 => Qwen4ColdExpertView::Q3(&b2, &l1),
                    _ => Qwen4ColdExpertView::Q4(&q4),
                };
                views.push((view, full, [0.19f32, 0.23, 0.11, 0.17]));
            }
            for keep_k in [Q4_DEFAULT_KEEP_K, Q4_MOE_INTER] {
                let mut y_ref = vec![0.125f32; batch * Q4_HIDDEN];
                run_qwen4_cold_experts_masked_add_with_scratch_and_backend(
                    &pool, &mut scratch_ref, &views, &xq, keep_k, threads, None,
                    CpuColdBackend::Scalar, &mut y_ref,
                );
                for &backend in &backends {
                    let mut y = vec![0.125f32; batch * Q4_HIDDEN];
                    run_qwen4_cold_experts_masked_add_with_scratch_and_backend(
                        &pool, &mut scratch, &views, &xq, keep_k, threads, None,
                        backend, &mut y,
                    );
                    compare_y(&y, &y_ref, &format!(
                        "counts n_exp={n_exp} B={batch} T={threads} keep_k={keep_k} backend={}",
                        backend.name()));
                }
            }
        }

        // keep_k matrix (including clamp >512 and empty/zero invariants).
        let xq1 = make_xq(1, 0x7E00_0001);
        let views2 = [
            (Qwen4ColdExpertView::Q2(&b2), 1u8, [0.17f32, 0.0, 0.0, 0.0]),
            (Qwen4ColdExpertView::Q3(&b2, &l1), 1u8, [0.29f32, 0.0, 0.0, 0.0]),
        ];
        for keep_k in [0usize, 1, Q4_DEFAULT_KEEP_K, 511, Q4_MOE_INTER, 513, 1000] {
            let mut y_ref = vec![0.375f32; Q4_HIDDEN];
            run_qwen4_cold_experts_masked_add_with_scratch_and_backend(
                &pool, &mut scratch_ref, &views2, &xq1, keep_k, 1, None,
                CpuColdBackend::Scalar, &mut y_ref,
            );
            for &backend in &backends {
                let mut y = vec![0.375f32; Q4_HIDDEN];
                run_qwen4_cold_experts_masked_add_with_scratch_and_backend(
                    &pool, &mut scratch, &views2, &xq1, keep_k, 1, None,
                    backend, &mut y,
                );
                compare_y(&y, &y_ref, &format!(
                    "keep_k={keep_k} backend={}", backend.name()));
            }
            if keep_k == 0 {
                assert!(y_ref.iter().all(|&v| v == 0.375), "keep_k=0 changed y");
            }
        }

        // Scratch reuse across format and batch transitions (B=4 Q3 -> B=1 Q4 -> B=4 mixed).
        let xq_b4 = make_xq(4, 0x7E00_0004);
        let seq: Vec<(Vec<(Qwen4ColdExpertView<'_>, u8, [f32; 4])>, &Qwen4QuantInputBatch, usize, usize)> = vec![
            (vec![
                (Qwen4ColdExpertView::Q3(&b2, &l1), 0b1111u8, [0.11f32, 0.13, 0.17, 0.19]),
                (Qwen4ColdExpertView::Q3(&b2, &l1), 0b0011u8, [0.23f32, 0.29, 0.0, 0.0]),
            ], &xq_b4, Q4_DEFAULT_KEEP_K, 4),
            (vec![
                (Qwen4ColdExpertView::Q4(&q4), 0b0001u8, [0.31f32, 0.0, 0.0, 0.0]),
            ], &xq1, Q4_DEFAULT_KEEP_K, 2),
            (vec![
                (Qwen4ColdExpertView::Q2(&b2), 0b1010u8, [0.0f32, 0.17, 0.0, 0.23]),
                (Qwen4ColdExpertView::Q3(&b2, &l1), 0b0101u8, [0.19f32, 0.0, 0.27, 0.0]),
                (Qwen4ColdExpertView::Q4(&q4), 0b1111u8, [0.13f32, 0.11, 0.07, 0.05]),
            ], &xq_b4, Q4_MOE_INTER, 4),
            (vec![
                (Qwen4ColdExpertView::Q3(&b2, &l1), 0b1000u8, [0.0f32, 0.0, 0.0, 0.37]),
            ], &xq_b4, 1, 1),
        ];
        for &backend in &backends {
            for (call_idx, (views, xq, keep_k, threads)) in seq.iter().enumerate() {
                let batch = xq.batch;
                let mut y_ref = vec![0.25f32; batch * Q4_HIDDEN];
                run_qwen4_cold_experts_masked_add_with_scratch_and_backend(
                    &pool, &mut scratch_ref, views, xq, *keep_k, 1, None,
                    CpuColdBackend::Scalar, &mut y_ref,
                );
                let mut y = vec![0.25f32; batch * Q4_HIDDEN];
                run_qwen4_cold_experts_masked_add_with_scratch_and_backend(
                    &pool, &mut scratch, views, xq, *keep_k, *threads, None,
                    backend, &mut y,
                );
                compare_y(&y, &y_ref, &format!(
                    "scratch-seq call={call_idx} backend={}", backend.name()));
            }
        }
    }

    #[test]
    fn p23_only_public_entry_matches_full_input_q2_q3() {
        // Mirrors live_engine.rs: update_p23_only_from_canonical_i8 is used when the cold
        // list contains only Q2/Q3 views; verify it yields identical results to the full
        // canonical update on the same packed FQE bytes and synthetic canonical activations.
        let (b2, l1, _q4) = build_synthetic_fqe_expert(0x2300_2300);
        let pool = CpuSpinPool::new(2);
        let mut scratch = Qwen4CpuScratch::new();
        let batch = 3usize;
        let mut canon = [[0i8; Q4_HIDDEN]; Q4_MAX_BATCH];
        let mut inv_sc = [0.0f32; Q4_MAX_BATCH];
        let mut rng = Rng::new(0x2300_2026);
        for t in 0..batch {
            inv_sc[t] = 0.013 * (t as f32 + 1.0);
            for i in 0..Q4_HIDDEN {
                canon[t][i] = ((rng.next_f32() * 254.0).round() as i32 - 127).clamp(-127, 127) as i8;
            }
        }
        let mut xq_full = Qwen4QuantInputBatch::default();
        xq_full.update_from_canonical_i8(&canon[..batch], &inv_sc[..batch]);
        let mut xq_p23 = Qwen4QuantInputBatch::default();
        xq_p23.update_p23_only_from_canonical_i8(&canon[..batch], &inv_sc[..batch]);
        let views = [
            (Qwen4ColdExpertView::Q2(&b2), 0b101u8, [0.19f32, 0.0, 0.31, 0.0]),
            (Qwen4ColdExpertView::Q3(&b2, &l1), 0b110u8, [0.0, 0.23, 0.29, 0.0]),
        ];
        for keep_k in [Q4_MOE_INTER, Q4_DEFAULT_KEEP_K] {
            let mut y_ref = vec![0.25f32; batch * Q4_HIDDEN];
            run_qwen4_cold_experts_masked_add_with_scratch_and_backend(
                &pool, &mut scratch, &views, &xq_full, keep_k, 1, None,
                CpuColdBackend::Scalar, &mut y_ref,
            );
            let mut y_p23 = vec![0.25f32; batch * Q4_HIDDEN];
            run_qwen4_cold_experts_masked_add_with_scratch_and_backend(
                &pool, &mut scratch, &views, &xq_p23, keep_k, 1, None,
                CpuColdBackend::Scalar, &mut y_p23,
            );
            let max_diff = y_p23.iter().zip(y_ref.iter())
                .map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-6,
                "p23-only input diverged from full input keep_k={keep_k} max_diff={max_diff}");
        }
    }

    #[test]
    fn backend_selection_synthetic_features() {
        let all = CpuIsaFeatures {
            avx2: true, fma: true, avx_vnni: true,
            avx512f: true, avx512bw: true, avx512vl: true, avx512_vnni: true,
        };
        let no_vex_vnni = CpuIsaFeatures { avx_vnni: false, ..all };
        let zen4 = CpuIsaFeatures { avx512bw: false, ..no_vex_vnni };
        let no_vl = CpuIsaFeatures { avx512vl: false, ..all };
        let bw_no_vl_no_avxvnni = CpuIsaFeatures { avx512vl: false, avx_vnni: false, ..all };
        let intel_avx_vnni = CpuIsaFeatures {
            avx_vnni: true, avx512f: false, avx512bw: false, avx512vl: false, avx512_vnni: false,
            ..all
        };
        let avx2_only = CpuIsaFeatures {
            avx_vnni: false, avx512f: false, avx512bw: false, avx512vl: false, avx512_vnni: false,
            ..all
        };

        // Row 1: AVX2/FMA, no VNNI of either flavor.
        assert_eq!(CpuColdBackend::select(avx2_only), CpuColdBackend::Scalar);
        assert!(!CpuColdBackend::Vex256.supports(avx2_only));
        assert!(!CpuColdBackend::Evex256.supports(avx2_only));
        assert!(!CpuColdBackend::Evex512.supports(avx2_only));

        // Row 2: VEX AVX-VNNI only.
        assert_eq!(CpuColdBackend::select(intel_avx_vnni), CpuColdBackend::Vex256);
        assert!(CpuColdBackend::Vex256.supports(intel_avx_vnni));
        assert!(!CpuColdBackend::Evex256.supports(intel_avx_vnni));
        assert!(!CpuColdBackend::Evex512.supports(intel_avx_vnni));

        // Row 3: Zen 4 — AVX512F/VL/VNNI, no BW, no VEX-VNNI.
        assert_eq!(CpuColdBackend::select(zen4), CpuColdBackend::Evex256);
        assert!(CpuColdBackend::Evex256.supports(zen4));
        assert!(CpuColdBackend::Evex256.validate(zen4).is_ok());
        assert!(!CpuColdBackend::Evex512.supports(zen4));
        let zen4_512_err = CpuColdBackend::Evex512.validate(zen4).unwrap_err();
        assert!(zen4_512_err.contains("avx512bw"), "unexpected: {zen4_512_err}");

        // Row 4: AVX512F/BW/VNNI, no VL, no VEX-VNNI.
        assert_eq!(CpuColdBackend::select(bw_no_vl_no_avxvnni), CpuColdBackend::Scalar);
        let no_vl_256_err = CpuColdBackend::Evex256.validate(bw_no_vl_no_avxvnni).unwrap_err();
        assert!(no_vl_256_err.contains("avx512vl"), "unexpected: {no_vl_256_err}");
        assert!(CpuColdBackend::Evex512.supports(bw_no_vl_no_avxvnni));
        assert!(CpuColdBackend::Evex512.validate(bw_no_vl_no_avxvnni).is_ok());

        // Row 5: AVX512F/BW/VNNI without VL, with VEX-VNNI.
        assert_eq!(CpuColdBackend::select(no_vl), CpuColdBackend::Vex256);
        assert!(CpuColdBackend::Vex256.supports(no_vl));
        assert!(!CpuColdBackend::Evex256.supports(no_vl));
        assert!(CpuColdBackend::Evex256.validate(no_vl).unwrap_err().contains("avx512vl"));
        assert!(CpuColdBackend::Evex512.supports(no_vl));

        // Row 6: AVX512F/BW/VL/VNNI, no VEX-VNNI.
        assert_eq!(CpuColdBackend::select(no_vex_vnni), CpuColdBackend::Evex256);
        assert!(CpuColdBackend::Evex256.supports(no_vex_vnni));
        assert!(CpuColdBackend::Evex512.supports(no_vex_vnni));

        // Row 7: both VNNI families and all flags — auto MUST still choose Evex256.
        assert_eq!(CpuColdBackend::select(all), CpuColdBackend::Evex256);
        assert!(CpuColdBackend::Vex256.supports(all));
        assert!(CpuColdBackend::Evex256.supports(all));
        assert!(CpuColdBackend::Evex512.supports(all));

        // Row 8: no AVX2/FMA (or non-x86 with all false).
        let no_fma = CpuIsaFeatures { fma: false, ..all };
        assert_eq!(CpuColdBackend::select(no_fma), CpuColdBackend::Scalar);
        assert!(CpuColdBackend::Evex256.validate(no_fma).unwrap_err().contains("fma"));
        assert!(CpuColdBackend::Evex512.validate(no_fma).unwrap_err().contains("fma"));
        let no_avx2 = CpuIsaFeatures { avx2: false, ..all };
        assert_eq!(CpuColdBackend::select(no_avx2), CpuColdBackend::Scalar);
        assert!(CpuColdBackend::Evex256.validate(no_avx2).unwrap_err().contains("avx2"));
        assert!(CpuColdBackend::Evex512.validate(no_avx2).unwrap_err().contains("avx2"));
        let non_x86 = CpuIsaFeatures {
            avx2: false, fma: false, avx_vnni: false,
            avx512f: false, avx512bw: false, avx512vl: false, avx512_vnni: false,
        };
        assert_eq!(CpuColdBackend::select(non_x86), CpuColdBackend::Scalar);
        assert!(!CpuColdBackend::Vex256.supports(non_x86));
        assert!(!CpuColdBackend::Evex256.supports(non_x86));
        assert!(!CpuColdBackend::Evex512.supports(non_x86));

        for b in CpuColdBackend::ALL {
            assert_eq!(CpuColdBackend::from_name(b.name()), Some(b));
            assert_eq!(CpuColdBackend::from_name(&b.name().to_uppercase()), Some(b));
        }
        assert_eq!(CpuColdBackend::from_name("vex"), Some(CpuColdBackend::Vex256));
        assert_eq!(CpuColdBackend::from_name("evex"), Some(CpuColdBackend::Evex256));
        assert_eq!(CpuColdBackend::from_name("evex-512"), Some(CpuColdBackend::Evex512));
        assert!(CpuColdBackend::from_name("bogus").is_none());
        assert_eq!(CpuColdBackend::detect(), CpuColdBackend::select(CpuIsaFeatures::detect()));
    }

    #[test]
    fn forced_backend_validation_matches_cpu_features() {
        let f = CpuIsaFeatures::detect();
        for b in CpuColdBackend::ALL {
            let res = b.validate(f);
            assert_eq!(res.is_ok(), b.supports(f), "backend {} validation mismatch", b.name());
            if let Err(e) = res {
                assert!(e.contains("requires missing CPU features"), "unexpected error: {e}");
            }
        }
    }

    #[test]
    fn evex256_matches_scalar_reference_and_vex() {
        #[cfg(target_arch = "x86_64")]
        {
            let (backends, executed, skipped) = simd_backends_for_test();
            eprintln!("[simd-dot-equivalence] executed={executed:?} skipped={skipped:?}");
            let run_vex = backends.contains(&CpuColdBackend::Vex256);
            let run_evex = backends.contains(&CpuColdBackend::Evex256);

            // Distinct gate/up rows, independent Q3 LSB planes, and distinct scales.
            let mut seed: u64 = 0x1234_5678_9abc_def0;
            let mut next = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
            let mut x_i8 = [[0i8; Q4_HIDDEN]; Q4_MAX_BATCH];
            let mut inv_sc = [0.0f32; Q4_MAX_BATCH];
            for t in 0..Q4_MAX_BATCH {
                inv_sc[t] = 0.0123 * (t as f32 + 1.0);
                for i in 0..Q4_HIDDEN {
                    x_i8[t][i] = (next() >> 24) as i8;
                }
            }
            let xq = Qwen4QuantInputBatch::from_canonical_i8(&x_i8, &inv_sc);

            let mut gb2 = vec![0u8; FQE_BASE2_ROW_BYTES];
            let mut ub2 = vec![0u8; FQE_BASE2_ROW_BYTES];
            let mut gl1 = vec![0u8; FQE_LSB1_ROW_BYTES];
            let mut ul1 = vec![0u8; FQE_LSB1_ROW_BYTES];
            let mut gq4 = vec![0u8; FQE_Q4_ROW_BYTES];
            let mut uq4 = vec![0u8; FQE_Q4_ROW_BYTES];
            for i in 0..gb2.len() {
                gb2[i] = (next() >> 32) as u8;
                ub2[i] = (next() >> 16) as u8;
            }
            for i in 0..gl1.len() {
                gl1[i] = (next() >> 40) as u8;
                ul1[i] = (next() >> 8) as u8;
            }
            for i in 0..gq4.len() {
                gq4[i] = (next() >> 17) as u8;
                uq4[i] = (next() >> 33) as u8;
            }
            let g_sc = 0.0031f32;
            let u_sc = 0.0042f32;
            let gu_sc = 0.0057f32;

            let check = |label: &str, got: [f32; Q4_MAX_BATCH], exp: [f32; Q4_MAX_BATCH], toks: &[usize]| {
                for t in 0..Q4_MAX_BATCH {
                    let active = toks.contains(&t);
                    if !active {
                        assert_eq!(got[t], 0.0, "{label} inactive token={t} got={}", got[t]);
                        continue;
                    }
                    let tol = 2e-4 * (1.0 + exp[t].abs());
                    assert!((got[t] - exp[t]).abs() <= tol,
                        "{label} token={t} got={} exp={}", got[t], exp[t]);
                }
            };

            // Non-sequential token masks (including [3], [3,1], [2,0,3], [2,0,3,1]).
            let masks: [&[usize]; 7] = [
                &[0], &[2], &[3], &[3, 1], &[2, 0], &[2, 0, 3], &[2, 0, 3, 1],
            ];
            for &q3 in &[false, true] {
                for toks in masks {
                    let (gb, ub, gl, ul) = if q3 {
                        (&gb2, &ub2, Some(gl1.as_slice()), Some(ul1.as_slice()))
                    } else {
                        (&gb2, &ub2, None, None)
                    };
                    let r_g_scalar = if q3 {
                        dot_p23_scalar_masked::<true>(gb, gl, g_sc, &xq, toks)
                    } else {
                        dot_p23_scalar_masked::<false>(gb, None, g_sc, &xq, toks)
                    };
                    let r_u_scalar = if q3 {
                        dot_p23_scalar_masked::<true>(ub, ul, u_sc, &xq, toks)
                    } else {
                        dot_p23_scalar_masked::<false>(ub, None, u_sc, &xq, toks)
                    };
                    let mut g_vex = None;
                    if run_vex {
                        let rv = unsafe {
                            if q3 {
                                (dot_p23_vnni_masked::<true>(gb.as_ptr(), gl.unwrap().as_ptr(), g_sc, &xq, toks),
                                 dot_p23_vnni_masked::<true>(ub.as_ptr(), ul.unwrap().as_ptr(), u_sc, &xq, toks))
                            } else {
                                (dot_p23_vnni_masked::<false>(gb.as_ptr(), std::ptr::null(), g_sc, &xq, toks),
                                 dot_p23_vnni_masked::<false>(ub.as_ptr(), std::ptr::null(), u_sc, &xq, toks))
                            }
                        };
                        check("p23 masked vex gate", rv.0, r_g_scalar, toks);
                        check("p23 masked vex up", rv.1, r_u_scalar, toks);
                        g_vex = Some(rv);
                    }
                    if run_evex {
                        let r_evex = unsafe {
                            if q3 {
                                (dot_p23_evex_masked::<true>(gb.as_ptr(), gl.unwrap().as_ptr(), g_sc, &xq, toks),
                                 dot_p23_evex_masked::<true>(ub.as_ptr(), ul.unwrap().as_ptr(), u_sc, &xq, toks))
                            } else {
                                (dot_p23_evex_masked::<false>(gb.as_ptr(), std::ptr::null(), g_sc, &xq, toks),
                                 dot_p23_evex_masked::<false>(ub.as_ptr(), std::ptr::null(), u_sc, &xq, toks))
                            }
                        };
                        check("p23 masked evex gate", r_evex.0, r_g_scalar, toks);
                        check("p23 masked evex up", r_evex.1, r_u_scalar, toks);
                        if let Some((vg, vu)) = g_vex {
                            for &t in toks {
                                assert!((vg[t] - r_evex.0[t]).abs() <= 1e-6 && (vu[t] - r_evex.1[t]).abs() <= 1e-6,
                                    "p23 masked EVEX!=VEX q3={q3} t={t}");
                            }
                        }
                    }
                }
            }

            // Q4 masked dot with gate/up buffers tested separately.
            for toks in masks {
                let r_g_scalar = dot_q4_scalar_masked(&gq4, g_sc, &xq, toks);
                let r_u_scalar = dot_q4_scalar_masked(&uq4, u_sc, &xq, toks);
                let mut g_vex = None;
                if run_vex {
                    let rv = unsafe {
                        (dot_q4_vnni_masked(gq4.as_ptr(), g_sc, &xq, toks),
                         dot_q4_vnni_masked(uq4.as_ptr(), u_sc, &xq, toks))
                    };
                    check("Q4 masked vex gate", rv.0, r_g_scalar, toks);
                    check("Q4 masked vex up", rv.1, r_u_scalar, toks);
                    g_vex = Some(rv);
                }
                if run_evex {
                    let r_evex = unsafe {
                        (dot_q4_evex_masked(gq4.as_ptr(), g_sc, &xq, toks),
                         dot_q4_evex_masked(uq4.as_ptr(), u_sc, &xq, toks))
                    };
                    check("Q4 masked evex gate", r_evex.0, r_g_scalar, toks);
                    check("Q4 masked evex up", r_evex.1, r_u_scalar, toks);
                    if let Some((vg, vu)) = g_vex {
                        for &t in toks {
                            assert!((vg[t] - r_evex.0[t]).abs() <= 1e-6 && (vu[t] - r_evex.1[t]).abs() <= 1e-6,
                                "Q4 masked EVEX!=VEX t={t}");
                        }
                    }
                }
            }

            // LSB-only change: identical base2 row, different last LSB block must change Q3 result
            // in exactly the expected places and still match scalar reference.
            let mut gl1_last = gl1.clone();
            let n = gl1_last.len();
            gl1_last[n - 1] ^= 0x5A;
            let toks = &[2usize, 0];
            let base_ref = dot_p23_scalar_masked::<true>(&gb2, Some(&gl1), g_sc, &xq, toks);
            let last_ref = dot_p23_scalar_masked::<true>(&gb2, Some(&gl1_last), g_sc, &xq, toks);
            assert!(base_ref != last_ref || gb2.iter().all(|&x| x == 0), "LSB-only change must be visible");
            for &backend in &backends {
                let got = eval_p23_masked(backend, true, &gb2, Some(&gl1_last), g_sc, &xq, toks);
                for &t in toks {
                    let tol = 2e-4 * (1.0 + last_ref[t].abs());
                    assert!((got[t] - last_ref[t]).abs() <= tol,
                        "LSB-last-block backend={} t={t} got={} exp={}", backend.name(), got[t], last_ref[t]);
                }
            }

            // Fused gate+up (pair) dots, NT=1..4, non-sequential token masks, distinct gate/up rows and scales.
            macro_rules! check_pair_p23 {
                ($q3:literal, $nt:literal, $toks:expr) => {{
                    let (sg, su) = (
                        dot_p23_scalar_masked::<$q3>(&gb2, if $q3 { Some(&gl1) } else { None }, g_sc, &xq, $toks),
                        dot_p23_scalar_masked::<$q3>(&ub2, if $q3 { Some(&ul1) } else { None }, u_sc, &xq, $toks),
                    );
                    let mut vg = None;
                    if run_vex {
                        let (g, u) = unsafe {
                            dot_pair_p23_vnni_nt::<$q3, $nt>(
                                gb2.as_ptr(), if $q3 { gl1.as_ptr() } else { std::ptr::null() }, g_sc,
                                ub2.as_ptr(), if $q3 { ul1.as_ptr() } else { std::ptr::null() }, u_sc,
                                &xq, $toks,
                            )
                        };
                        check("pair p23 vex gate", g, sg, $toks);
                        check("pair p23 vex up", u, su, $toks);
                        vg = Some((g, u));
                    }
                    if run_evex {
                        let (g, u) = unsafe {
                            dot_pair_p23_evex_nt::<$q3, $nt>(
                                gb2.as_ptr(), if $q3 { gl1.as_ptr() } else { std::ptr::null() }, g_sc,
                                ub2.as_ptr(), if $q3 { ul1.as_ptr() } else { std::ptr::null() }, u_sc,
                                &xq, $toks,
                            )
                        };
                        check("pair p23 evex gate", g, sg, $toks);
                        check("pair p23 evex up", u, su, $toks);
                        if let Some((vg, vu)) = vg {
                            for &t in $toks {
                                assert!((vg[t] - g[t]).abs() <= 1e-6 && (vu[t] - u[t]).abs() <= 1e-6,
                                    "pair p23 EVEX!=VEX t={t}");
                            }
                        }
                    }
                }};
            }
            macro_rules! check_pair_q4 {
                ($nt:literal, $toks:expr) => {{
                    let (sg, su) = (
                        dot_q4_scalar_masked(&gq4, gu_sc, &xq, $toks),
                        dot_q4_scalar_masked(&uq4, u_sc, &xq, $toks),
                    );
                    let mut vg = None;
                    if run_vex {
                        let (g, u) = unsafe {
                            dot_pair_q4_vnni_nt::<$nt>(gq4.as_ptr(), gu_sc, uq4.as_ptr(), u_sc, &xq, $toks)
                        };
                        check("pair q4 vex gate", g, sg, $toks);
                        check("pair q4 vex up", u, su, $toks);
                        vg = Some((g, u));
                    }
                    if run_evex {
                        let (g, u) = unsafe {
                            dot_pair_q4_evex_nt::<$nt>(gq4.as_ptr(), gu_sc, uq4.as_ptr(), u_sc, &xq, $toks)
                        };
                        check("pair q4 evex gate", g, sg, $toks);
                        check("pair q4 evex up", u, su, $toks);
                        if let Some((vg, vu)) = vg {
                            for &t in $toks {
                                assert!((vg[t] - g[t]).abs() <= 1e-6 && (vu[t] - u[t]).abs() <= 1e-6,
                                    "pair q4 EVEX!=VEX t={t}");
                            }
                        }
                    }
                }};
            }
            let nt_toks: [&[usize]; 5] = [&[3], &[3, 1], &[2, 0], &[2, 0, 3], &[2, 0, 3, 1]];
            for toks in nt_toks {
                match toks.len() {
                    1 => {
                        check_pair_p23!(false, 1, toks);
                        check_pair_p23!(true, 1, toks);
                        check_pair_q4!(1, toks);
                    }
                    2 => {
                        check_pair_p23!(false, 2, toks);
                        check_pair_p23!(true, 2, toks);
                        check_pair_q4!(2, toks);
                    }
                    3 => {
                        check_pair_p23!(false, 3, toks);
                        check_pair_p23!(true, 3, toks);
                        check_pair_q4!(3, toks);
                    }
                    _ => {
                        check_pair_p23!(false, 4, toks);
                        check_pair_p23!(true, 4, toks);
                        check_pair_q4!(4, toks);
                    }
                }
            }
        }
    }

    #[test]
    fn cold_backend_equivalence_dense_and_sparse_all_nt_masks() {
        let (b2, l1, q4) = build_synthetic_fqe_expert(0xC0FF_EE01);
        let pool = CpuSpinPool::new(4);
        let mut scratch = Qwen4CpuScratch::new();
        #[cfg(target_arch = "x86_64")]
        let (backends, executed, skipped) = {
            let (b, e, sk) = simd_backends_for_test();
            eprintln!("[experts-equivalence] executed={e:?} skipped={sk:?}");
            (b, e, sk)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let (backends, executed, skipped) = (vec![CpuColdBackend::Scalar], vec!["scalar"], Vec::<&str>::new());
        let _ = (&executed, &skipped);

        let mut rng = Rng::new(0x1357_9BDF);
        for batch in 1..=Q4_MAX_BATCH {
            let mut x_i8 = [[0i8; Q4_HIDDEN]; Q4_MAX_BATCH];
            let mut inv_sc = [0.0f32; Q4_MAX_BATCH];
            for t in 0..batch {
                inv_sc[t] = 0.015 * (t as f32 + 1.0);
                for i in 0..Q4_HIDDEN {
                    x_i8[t][i] = ((rng.next_f32() * 254.0).round() as i32 - 127).clamp(-127, 127) as i8;
                }
            }
            let xq = Qwen4QuantInputBatch::from_canonical_i8(&x_i8[..batch], &inv_sc[..batch]);
            let full = ((1u16 << batch) - 1) as u8;

            // All 16 masks at B=4 (public entry must ignore mask 0 safely before any toks[0] access).
            let mask_cases: Vec<u8> = if batch == 4 {
                (0..=15u8).collect()
            } else {
                vec![(0b1010u8 & full).max(1), (0b0101u8 & full).max(1), (0b1001u8 & full).max(1)]
            };
            for mask in mask_cases {
                // For B=4 cover each mask with all three formats; for smaller B keep the original mixed pattern.
                let list_masks = if batch == 4 {
                    [mask, mask, mask]
                } else {
                    let m = mask;
                    [m, m, m]
                };
                let list = [
                    (Qwen4ColdExpertView::Q2(&b2), list_masks[0], [0.15, 0.05, 0.02, 0.01]),
                    (Qwen4ColdExpertView::Q3(&b2, &l1), list_masks[1], [0.07, 0.21, 0.03, 0.04]),
                    (Qwen4ColdExpertView::Q4(&q4), list_masks[2], [0.02, 0.03, 0.19, 0.11]),
                ];
                for keep_k in [Q4_MOE_INTER, Q4_DEFAULT_KEEP_K] {
                    let sentinel = 0.125f32;
                    let mut y_scalar = vec![sentinel; batch * Q4_HIDDEN];
                    run_qwen4_cold_experts_masked_add_with_scratch_and_backend(
                        &pool, &mut scratch, &list, &xq, keep_k, 4, None,
                        CpuColdBackend::Scalar, &mut y_scalar,
                    );
                    if mask == 0 {
                        assert!(y_scalar.iter().all(|&v| v == sentinel), "empty mask must leave y unchanged");
                    }
                    for &backend in &backends {
                        let mut y_be = vec![sentinel; batch * Q4_HIDDEN];
                        run_qwen4_cold_experts_masked_add_with_scratch_and_backend(
                            &pool, &mut scratch, &list, &xq, keep_k, 4, None,
                            backend, &mut y_be,
                        );
                        if mask == 0 {
                            assert!(y_be.iter().all(|&v| v == sentinel),
                                "empty mask backend={} must leave y unchanged", backend.name());
                            continue;
                        }
                        let max_diff = y_be.iter().zip(y_scalar.iter())
                            .map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
                        let cos = cosine_sim(&y_be, &y_scalar);
                        assert!(max_diff < 2e-4,
                            "backend={} batch={batch} mask={mask:#06b} keep_k={keep_k} max_diff={max_diff}",
                            backend.name());
                        assert!(cos > 0.999999,
                            "backend={} batch={batch} mask={mask:#06b} keep_k={keep_k} cos={cos}",
                            backend.name());
                    }
                }
            }
        }

        // Public empty-input / keep_k=0 checks.
        let mut y = vec![0.75f32; 4 * Q4_HIDDEN];
        let before = y.clone();
        let empty: [(Qwen4ColdExpertView<'_>, u8, [f32; 4]); 0] = [];
        let xq = Qwen4QuantInputBatch::from_canonical_i8(&[[0i8; Q4_HIDDEN]; 4], &[1.0; 4]);
        run_qwen4_cold_experts_masked_add_with_scratch_and_backend(
            &pool, &mut scratch, &empty, &xq, 180, 4, None, CpuColdBackend::Scalar, &mut y,
        );
        assert_eq!(y, before);
        let list = [(Qwen4ColdExpertView::Q3(&b2, &l1), 0b1111u8, [0.25f32; 4])];
        run_qwen4_cold_experts_masked_add_with_scratch_and_backend(
            &pool, &mut scratch, &list, &xq, 0, 4, None, CpuColdBackend::Scalar, &mut y,
        );
        assert_eq!(y, before, "keep_k=0 must leave y unchanged");
    }

    #[cfg(target_arch = "x86_64")]
    fn zmm512_available_for_test() -> bool {
        CpuColdBackend::Evex512.supports(CpuIsaFeatures::detect())
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn simd_lut_constants_match_flact_core_tables() {
        assert_eq!(Q23_Q2_LUT16[0..4], PROG_BASE2_U8);
        for i in 0..8 { assert_eq!(Q23_Q3_LUT16[i], LLOYD_Q3_U8[i]); }
        assert_eq!(Q23_Q2_ALT16[0], 0);
        assert_eq!(Q23_Q2_ALT16[4], PROG_BASE2_U8[1]);
        assert_eq!(Q23_Q2_ALT16[8], PROG_BASE2_U8[2]);
        assert_eq!(Q23_Q2_ALT16[12], PROG_BASE2_U8[3]);
        for i in 0..8 { assert_eq!(Q23_Q3_ALT16[i * 2], LLOYD_Q3_U8[i]); }
        let q4_expected = [0u8, 6, 10, 13, 16, 19, 22, 25, 29, 32, 35, 38, 41, 44, 48, 54];
        assert_eq!(LLOYD_Q4_U8, q4_expected);
        for lane in 0..4 {
            for i in 0..16 {
                assert_eq!(Q4_LUT_512[lane * 16 + i], q4_expected[i]);
            }
        }
        assert_eq!(flact_core::q23::PROG_BASE2_U8_BIAS, 13);
        assert_eq!(flact_core::q23::LLOYD_Q3_U8_BIAS, 18);
        assert_eq!(flact_core::q4::LLOYD_Q4_U8_BIAS, 27);
    }

    #[test]
    fn evex512_weight_rows_end_at_guard_page() {
        #[cfg(target_arch = "x86_64")]
        {
            let required_evex512 = std::env::var("FLACT_TEST_REQUIRE_BACKEND")
                .map(|s| s.trim().eq_ignore_ascii_case("evex512"))
                .unwrap_or(false);
            if !zmm512_available_for_test() {
                if required_evex512 {
                    panic!("required backend evex512 unavailable for guard-page test");
                }
                eprintln!("[evex512-guard-page] executed=[] skipped=[\"evex512\"] (missing AVX512F/BW/VNNI)");
                return;
            }
            use std::ffi::c_void;
            extern "C" {
                fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
                fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
                fn munmap(addr: *mut c_void, len: usize) -> i32;
            }
            const PROT_READ: i32 = 1;
            const PROT_WRITE: i32 = 2;
            const PROT_NONE: i32 = 0;
            const MAP_PRIVATE: i32 = 2;
            const MAP_ANONYMOUS: i32 = 0x20;
            const PAGE: usize = 4096usize;

            struct GuardedBytes {
                base: *mut c_void,
                len: usize,
                ptr: *const u8,
            }
            impl GuardedBytes {
                fn new(src: &[u8], page: usize) -> Option<Self> {
                    assert!(src.len() <= page);
                    let total = 2 * page;
                    let base = unsafe {
                        mmap(std::ptr::null_mut(), total, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0)
                    };
                    if base == usize::MAX as *mut c_void || base.is_null() {
                        return None;
                    }
                    if unsafe { mprotect((base as *mut u8).add(page) as *mut c_void, page, PROT_NONE) } != 0 {
                        unsafe { munmap(base, total); }
                        return None;
                    }
                    let ptr = unsafe { (base as *mut u8).add(page - src.len()) };
                    unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), ptr, src.len()); }
                    Some(Self { base, len: total, ptr })
                }
                fn as_ptr(&self) -> *const u8 { self.ptr }
            }
            impl Drop for GuardedBytes {
                fn drop(&mut self) {
                    unsafe { munmap(self.base, self.len); }
                }
            }

            let mut seed: u64 = 0x6A4D_5A6E_0001u64;
            let mut next = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
            let mut make = |len: usize| -> Vec<u8> {
                (0..len).map(|_| (next() >> 32) as u8).collect()
            };
            let q4 = make(FQE_Q4_ROW_BYTES);
            let b2a = make(FQE_BASE2_ROW_BYTES);
            let b2b = make(FQE_BASE2_ROW_BYTES);
            let l1a = make(FQE_LSB1_ROW_BYTES);
            let l1b = make(FQE_LSB1_ROW_BYTES);
            let (q4g, b2ag, b2bg, l1ag, l1bg) = match (
                GuardedBytes::new(&q4, PAGE), GuardedBytes::new(&b2a, PAGE), GuardedBytes::new(&b2b, PAGE),
                GuardedBytes::new(&l1a, PAGE), GuardedBytes::new(&l1b, PAGE),
            ) {
                (Some(q), Some(a), Some(b), Some(la), Some(lb)) => (q, a, b, la, lb),
                _ => {
                    if required_evex512 { panic!("mmap guard pages unavailable"); }
                    eprintln!("[evex512-guard-page] mmap PROT_NONE unavailable; skipped");
                    return;
                }
            };
            let mut x_i8 = [[0i8; Q4_HIDDEN]; Q4_MAX_BATCH];
            for t in 0..Q4_MAX_BATCH {
                for i in 0..Q4_HIDDEN { x_i8[t][i] = (next() >> 24) as i8; }
            }
            let xq = Qwen4QuantInputBatch::from_canonical_i8(&x_i8, &[0.01, 0.02, 0.03, 0.04]);
            let mut y = vec![0.0f32; Q4_MAX_BATCH * Q4_HIDDEN];
            let yp = y.as_mut_ptr();
            unsafe {
                // Dot single and pair, all formats, NT=1 and NT=4.
                let _ = dot_q4_evex512_nt::<1>(q4g.as_ptr(), 0.13, &xq, &[3]);
                let _ = dot_q4_evex512_nt::<4>(q4g.as_ptr(), 0.13, &xq, &[2, 0, 3, 1]);
                let _ = dot_p23_evex512_nt::<false, 1>(b2ag.as_ptr(), std::ptr::null(), 0.17, &xq, &[0]);
                let _ = dot_p23_evex512_nt::<false, 4>(b2ag.as_ptr(), std::ptr::null(), 0.17, &xq, &[2, 0, 3, 1]);
                let _ = dot_p23_evex512_nt::<true, 1>(b2ag.as_ptr(), l1ag.as_ptr(), 0.19, &xq, &[1]);
                let _ = dot_p23_evex512_nt::<true, 4>(b2ag.as_ptr(), l1ag.as_ptr(), 0.19, &xq, &[2, 0, 3, 1]);
                let _ = dot_pair_q4_evex512_nt::<1>(q4g.as_ptr(), 0.11, q4g.as_ptr(), 0.23, &xq, &[3]);
                let _ = dot_pair_q4_evex512_nt::<4>(q4g.as_ptr(), 0.11, q4g.as_ptr(), 0.23, &xq, &[2, 0, 3, 1]);
                let _ = dot_pair_p23_evex512_nt::<false, 1>(
                    b2ag.as_ptr(), std::ptr::null(), 0.11, b2bg.as_ptr(), std::ptr::null(), 0.23, &xq, &[3]);
                let _ = dot_pair_p23_evex512_nt::<false, 4>(
                    b2ag.as_ptr(), std::ptr::null(), 0.11, b2bg.as_ptr(), std::ptr::null(), 0.23, &xq, &[2, 0, 3, 1]);
                let _ = dot_pair_p23_evex512_nt::<true, 1>(
                    b2ag.as_ptr(), l1ag.as_ptr(), 0.11, b2bg.as_ptr(), l1bg.as_ptr(), 0.23, &xq, &[3]);
                let _ = dot_pair_p23_evex512_nt::<true, 4>(
                    b2ag.as_ptr(), l1ag.as_ptr(), 0.11, b2bg.as_ptr(), l1bg.as_ptr(), 0.23, &xq, &[2, 0, 3, 1]);
                // Down kernels.
                axpy_p23_f32_one_evex512_masked::<false>(b2ag.as_ptr(), std::ptr::null(), [0.1; 4], &[2, 0, 3, 1], yp);
                axpy_p23_f32_one_evex512_masked::<true>(b2ag.as_ptr(), l1ag.as_ptr(), [0.1; 4], &[2, 0, 3, 1], yp);
                axpy_p23_f32_two_evex512::<false>(
                    b2ag.as_ptr(), std::ptr::null(), 0.11, b2bg.as_ptr(), std::ptr::null(), 0.23, yp);
                axpy_p23_f32_two_evex512::<true>(
                    b2ag.as_ptr(), l1ag.as_ptr(), 0.11, b2bg.as_ptr(), l1bg.as_ptr(), 0.23, yp);
                axpy_q4_f32_one_evex512_masked(q4g.as_ptr(), [0.1; 4], &[2, 0, 3, 1], yp);
            }
            eprintln!("[evex512-guard-page] executed=[\"evex512\"] skipped=[]");
        }
    }

    #[test]
    fn evex512_stage3_reduction_and_unpermute() {
        #[cfg(target_arch = "x86_64")]
        {
            let required_evex512 = std::env::var("FLACT_TEST_REQUIRE_BACKEND")
                .map(|s| s.trim().eq_ignore_ascii_case("evex512"))
                .unwrap_or(false);
            if !zmm512_available_for_test() {
                if required_evex512 {
                    panic!("required backend evex512 unavailable for Stage 3 test (need avx512f+bw+vnni+avx2+fma)");
                }
                eprintln!("[evex512-stage3] executed=[] skipped=[\"evex512\"] (missing AVX512F/BW/VNNI)");
                return;
            }
            eprintln!("[evex512-stage3] executed=[\"evex512\"] skipped=[]");

            fn next_u64(seed: &mut u64) -> u64 {
                *seed ^= *seed << 13;
                *seed ^= *seed >> 7;
                *seed ^= *seed << 17;
                *seed
            }
            let mut seed = 0x57A6_E351_2026_0001u64;
            let guard = -9876.25f32;

            let build_partials = |seed: &mut u64, nt: usize, batch: usize, pre: usize, post: usize|
                -> Vec<f32>
            {
                let stride = batch * Q4_HIDDEN;
                let mut buf = vec![guard; pre + nt * stride + post];
                for tid in 0..nt {
                    for t in 0..batch {
                        for pos in 0..Q4_HIDDEN {
                            let uid = ((tid * 11 + t * 5) * Q4_HIDDEN + pos) as f32
                                * 0.001_953_125_f32;
                            let rnd = ((next_u64(seed) >> 36) as i32 - 8_000_000) as f32
                                * 0.000_017_f32;
                            buf[pre + tid * stride + t * Q4_HIDDEN + pos] = uid + rnd;
                        }
                    }
                }
                buf
            };

            for &(nt, batch) in &[(1usize, 1usize), (2, 3), (3, 2), (4, 1)] {
                let stride = batch * Q4_HIDDEN;
                let pre = 1usize;
                let post = 9usize;

                // ---- P23 ----
                {
                    let pbuf = build_partials(&mut seed, nt, batch, pre, post);
                    let partials = &pbuf[pre..pre + nt * stride];
                    let mut ybuf = vec![guard; 1 + stride + 7];
                    for i in 0..stride {
                        let r = ((next_u64(&mut seed) >> 40) as i32 - 7_000_000) as f32
                            * 0.000_091_f32;
                        ybuf[1 + i] = r;
                    }
                    let mut expected = ybuf.clone();
                    for t in 0..batch {
                        for pos in 0..Q4_HIDDEN {
                            let mut sum = partials[t * Q4_HIDDEN + pos];
                            for tid in 1..nt {
                                sum += partials[tid * stride + t * Q4_HIDDEN + pos];
                            }
                            let canon = P23_SLOT_TO_CANON[pos] as usize;
                            expected[1 + t * Q4_HIDDEN + canon] += sum;
                        }
                    }
                    let mut y = ybuf.clone();
                    unsafe {
                        stage3_reduce_unpermute_p23_evex512(
                            partials, nt, batch, &mut y[1..1 + stride]);
                    }
                    for i in 0..y.len() {
                        assert_eq!(y[i].to_bits(), expected[i].to_bits(),
                            "p23 stage3 mismatch nt={nt} batch={batch} idx={i}");
                    }
                }

                // ---- Q4 ----
                {
                    let pbuf = build_partials(&mut seed, nt, batch, pre, post);
                    let partials = &pbuf[pre..pre + nt * stride];
                    let mut ybuf = vec![guard; 3 + stride + 5];
                    for i in 0..stride {
                        let r = ((next_u64(&mut seed) >> 40) as i32 - 6_500_000) as f32
                            * 0.000_057_f32;
                        ybuf[3 + i] = r;
                    }
                    let mut expected = ybuf.clone();
                    for t in 0..batch {
                        for pos in 0..Q4_HIDDEN {
                            let mut sum = partials[t * Q4_HIDDEN + pos];
                            for tid in 1..nt {
                                sum += partials[tid * stride + t * Q4_HIDDEN + pos];
                            }
                            let canon = Q4_SLOT_TO_CANON[pos] as usize;
                            expected[3 + t * Q4_HIDDEN + canon] += sum;
                        }
                    }
                    let mut y = ybuf.clone();
                    unsafe {
                        stage3_reduce_unpermute_q4_evex512(
                            partials, nt, batch, &mut y[3..3 + stride]);
                    }
                    for i in 0..y.len() {
                        assert_eq!(y[i].to_bits(), expected[i].to_bits(),
                            "q4 stage3 mismatch nt={nt} batch={batch} idx={i}");
                    }
                }
            }

            // Mixed-format accumulation into the same y: P23 must be added before Q4.
            {
                let nt = 3usize;
                let batch = 2usize;
                let stride = batch * Q4_HIDDEN;
                let p23_buf = build_partials(&mut seed, nt, batch, 1, 4);
                let q4_buf = build_partials(&mut seed, nt, batch, 2, 6);
                let p23 = &p23_buf[1..1 + nt * stride];
                let q4 = &q4_buf[2..2 + nt * stride];
                let mut y0 = vec![guard; 1 + stride + 3];
                for i in 0..stride {
                    let r = ((next_u64(&mut seed) >> 40) as i32 - 4_000_000) as f32
                        * 0.000_033_f32;
                    y0[1 + i] = r;
                }
                let mut expected = y0.clone();
                for t in 0..batch {
                    for pos in 0..Q4_HIDDEN {
                        let mut sum = p23[t * Q4_HIDDEN + pos];
                        for tid in 1..nt { sum += p23[tid * stride + t * Q4_HIDDEN + pos]; }
                        let c = P23_SLOT_TO_CANON[pos] as usize;
                        expected[1 + t * Q4_HIDDEN + c] += sum;
                    }
                }
                for t in 0..batch {
                    for pos in 0..Q4_HIDDEN {
                        let mut sum = q4[t * Q4_HIDDEN + pos];
                        for tid in 1..nt { sum += q4[tid * stride + t * Q4_HIDDEN + pos]; }
                        let c = Q4_SLOT_TO_CANON[pos] as usize;
                        expected[1 + t * Q4_HIDDEN + c] += sum;
                    }
                }
                let mut y = y0.clone();
                unsafe {
                    stage3_reduce_unpermute_p23_evex512(p23, nt, batch, &mut y[1..1 + stride]);
                    stage3_reduce_unpermute_q4_evex512(q4, nt, batch, &mut y[1..1 + stride]);
                }
                for i in 0..y.len() {
                    assert_eq!(y[i].to_bits(), expected[i].to_bits(),
                        "mixed stage3 mismatch idx={i}");
                }
            }
        }
    }

    #[test]
    fn evex512_down_kernels_match_scalar_fma_reference() {
        #[cfg(target_arch = "x86_64")]
        {
            let required_evex512 = std::env::var("FLACT_TEST_REQUIRE_BACKEND")
                .map(|s| s.trim().eq_ignore_ascii_case("evex512"))
                .unwrap_or(false);
            if !zmm512_available_for_test() {
                if required_evex512 {
                    panic!("required backend evex512 unavailable for down test (need avx512f+bw+vnni+avx2+fma)");
                }
                eprintln!("[evex512-down] executed=[] skipped=[\"evex512\"] (missing AVX512F/BW/VNNI)");
                return;
            }
            eprintln!("[evex512-down] executed=[\"evex512\"] skipped=[]");

            fn p23_slot_weights(b2: &[u8], l1: Option<&[u8]>) -> Vec<f32> {
                let mut canon = [0.0f32; Q4_HIDDEN];
                match l1 {
                    Some(l) => decode_row_q3_ref(b2, l, 1.0, &mut canon),
                    None => decode_row_q2_ref(b2, 1.0, &mut canon),
                }
                let mut slot = vec![0.0f32; Q4_HIDDEN];
                for pos in 0..Q4_HIDDEN {
                    slot[pos] = canon[P23_SLOT_TO_CANON[pos] as usize];
                }
                slot
            }
            fn q4_slot_weights(q4: &[u8]) -> Vec<f32> {
                let mut canon = [0.0f32; Q4_HIDDEN];
                decode_row_q4_ref(q4, 1.0, &mut canon);
                let mut slot = vec![0.0f32; Q4_HIDDEN];
                for pos in 0..Q4_HIDDEN {
                    slot[pos] = canon[Q4_SLOT_TO_CANON[pos] as usize];
                }
                slot
            }
            fn next_u64(seed: &mut u64) -> u64 {
                *seed ^= *seed << 13;
                *seed ^= *seed >> 7;
                *seed ^= *seed << 17;
                *seed
            }
            fn make_row(seed: &mut u64, len: usize, pattern: u32) -> Vec<u8> {
                let mut v = vec![0u8; len];
                for (i, b) in v.iter_mut().enumerate() {
                    *b = match pattern {
                        0 => (next_u64(seed) >> 32) as u8,
                        1 => [0x00u8, 0xFF, 0xAA, 0x55][i & 3],
                        2 => (i * 37 + 11) as u8,
                        _ => 0xFF,
                    };
                }
                v
            }
            let padding = 17usize;
            let guard_val = -1234.5f32;
            fn make_y(seed: &mut u64, padding: usize, guard_val: f32) -> Vec<f32> {
                let mut y = vec![guard_val; padding + Q4_MAX_BATCH * Q4_HIDDEN + padding];
                for i in 0..Q4_MAX_BATCH * Q4_HIDDEN {
                    let r = (next_u64(seed) >> 40) as i32 - 8_000_000;
                    y[padding + i] = (r as f32) * 0.000_137_f32;
                }
                y
            }
            let assert_bits = |got: &[f32], exp: &[f32], label: &str| {
                assert_eq!(got.len(), exp.len(), "{label} length");
                for (i, (&a, &b)) in got.iter().zip(exp.iter()).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(),
                        "{label} index={i} got={a} ({:08x}) exp={b} ({:08x})",
                        a.to_bits(), b.to_bits());
                }
            };

            let mut seed = 0xD0F7_5120_DEAD_BEEFu64;
            let nt_toks: [&[usize]; 4] = [&[3], &[3, 1], &[2, 0, 3], &[2, 0, 3, 1]];
            let coeff_sets: [[f32; Q4_MAX_BATCH]; 5] = [
                [0.31415927, -0.27182818, 0.0, 0.14142136],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.37, 0.0, -0.23],
                [0.0, 0.0, 0.41, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ];

            // Single-neuron Q2 / Q3 down: unaligned y pointer, guards, inactive rows,
            // nonzero initial sums, mixed/zero coefficients and extreme byte codes.
            for &q3 in &[false, true] {
                for pattern in 0..3u32 {
                    let b2 = make_row(&mut seed, FQE_BASE2_ROW_BYTES, pattern);
                    let l1 = make_row(&mut seed, FQE_LSB1_ROW_BYTES, pattern ^ 1);
                    let w = p23_slot_weights(&b2, if q3 { Some(&l1) } else { None });
                    for toks in nt_toks {
                        for coeffs in coeff_sets {
                            let y0 = make_y(&mut seed, padding, guard_val);
                            let mut expected = y0.clone();
                            for &t in toks {
                                let c = coeffs[t];
                                if c == 0.0 { continue; }
                                for pos in 0..Q4_HIDDEN {
                                    let idx = padding + t * Q4_HIDDEN + pos;
                                    expected[idx] = w[pos].mul_add(c, expected[idx]);
                                }
                            }
                            let mut y = y0.clone();
                            let yptr = unsafe { y.as_mut_ptr().add(padding) };
                            unsafe {
                                if q3 {
                                    axpy_p23_f32_one_evex512_masked::<true>(
                                        b2.as_ptr(), l1.as_ptr(), coeffs, toks, yptr);
                                } else {
                                    axpy_p23_f32_one_evex512_masked::<false>(
                                        b2.as_ptr(), std::ptr::null(), coeffs, toks, yptr);
                                }
                            }
                            assert_bits(&y, &expected,
                                &format!("p23 one q3={q3} pattern={pattern} toks={toks:?}"));
                        }
                    }
                }
            }

            // Two-neuron fused NT=1 down, including (0,c), (c,0), (0,0) and mixed signs.
            let pair_coeffs: [(f32, f32); 6] = [
                (0.31415927, -0.27182818),
                (0.0, -0.23),
                (0.19, 0.0),
                (0.0, 0.0),
                (-0.37, 0.41),
                (0.23, 0.23),
            ];
            for &q3 in &[false, true] {
                for pattern in 0..3u32 {
                    let ba = make_row(&mut seed, FQE_BASE2_ROW_BYTES, pattern);
                    let la = make_row(&mut seed, FQE_LSB1_ROW_BYTES, pattern);
                    let bb = make_row(&mut seed, FQE_BASE2_ROW_BYTES, pattern ^ 2);
                    let lb = make_row(&mut seed, FQE_LSB1_ROW_BYTES, pattern ^ 2);
                    let wa = p23_slot_weights(&ba, if q3 { Some(&la) } else { None });
                    let wb = p23_slot_weights(&bb, if q3 { Some(&lb) } else { None });
                    for (c0, c1) in pair_coeffs {
                        let y0 = make_y(&mut seed, padding, guard_val);
                        let mut expected = y0.clone();
                        for pos in 0..Q4_HIDDEN {
                            let idx = padding + pos;
                            if c0 != 0.0 {
                                expected[idx] = wa[pos].mul_add(c0, expected[idx]);
                            }
                            if c1 != 0.0 {
                                expected[idx] = wb[pos].mul_add(c1, expected[idx]);
                            }
                        }
                        let mut y = y0.clone();
                        let yptr = unsafe { y.as_mut_ptr().add(padding) };
                        unsafe {
                            if q3 {
                                axpy_p23_f32_two_evex512::<true>(
                                    ba.as_ptr(), la.as_ptr(), c0,
                                    bb.as_ptr(), lb.as_ptr(), c1, yptr);
                            } else {
                                axpy_p23_f32_two_evex512::<false>(
                                    ba.as_ptr(), std::ptr::null(), c0,
                                    bb.as_ptr(), std::ptr::null(), c1, yptr);
                            }
                        }
                        assert_bits(&y, &expected,
                            &format!("p23 pair q3={q3} pattern={pattern} c0={c0} c1={c1}"));
                    }
                }
            }

            // Q4 single-neuron down, same matrix.
            for pattern in 0..3u32 {
                let q4 = make_row(&mut seed, FQE_Q4_ROW_BYTES, pattern);
                let w = q4_slot_weights(&q4);
                for toks in nt_toks {
                    for coeffs in coeff_sets {
                        let y0 = make_y(&mut seed, padding, guard_val);
                        let mut expected = y0.clone();
                        for &t in toks {
                            let c = coeffs[t];
                            if c == 0.0 { continue; }
                            for pos in 0..Q4_HIDDEN {
                                let idx = padding + t * Q4_HIDDEN + pos;
                                expected[idx] = w[pos].mul_add(c, expected[idx]);
                            }
                        }
                        let mut y = y0.clone();
                        let yptr = unsafe { y.as_mut_ptr().add(padding) };
                        unsafe {
                            axpy_q4_f32_one_evex512_masked(
                                q4.as_ptr(), coeffs, toks, yptr);
                        }
                        assert_bits(&y, &expected,
                            &format!("q4 one pattern={pattern} toks={toks:?}"));
                    }
                }
            }
        }
    }

    #[test]
    fn evex512_dot_kernels_match_scalar_reference() {
        #[cfg(target_arch = "x86_64")]
        {
            let required_evex512 = std::env::var("FLACT_TEST_REQUIRE_BACKEND")
                .map(|s| s.trim().eq_ignore_ascii_case("evex512"))
                .unwrap_or(false);
            if !zmm512_available_for_test() {
                if required_evex512 {
                    panic!("required backend evex512 unavailable on this CPU (need avx512f+bw+vnni+avx2+fma)");
                }
                eprintln!("[evex512-dot] executed=[] skipped=[\"evex512\"] (missing AVX512F/BW/VNNI)");
                return;
            }
            eprintln!("[evex512-dot] executed=[\"evex512\"] skipped=[]");

            let mut seed: u64 = 0x5120_5120_ABCD_1234;
            let mut next = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
            let mut x_i8 = [[0i8; Q4_HIDDEN]; Q4_MAX_BATCH];
            let mut inv_sc = [0.0f32; Q4_MAX_BATCH];
            for t in 0..Q4_MAX_BATCH {
                inv_sc[t] = 0.011 * (t as f32 + 1.0);
                for i in 0..Q4_HIDDEN { x_i8[t][i] = (next() >> 24) as i8; }
            }
            let xq = Qwen4QuantInputBatch::from_canonical_i8(&x_i8, &inv_sc);
            let mut gb2 = vec![0u8; FQE_BASE2_ROW_BYTES];
            let mut ub2 = vec![0u8; FQE_BASE2_ROW_BYTES];
            let mut gl1 = vec![0u8; FQE_LSB1_ROW_BYTES];
            let mut ul1 = vec![0u8; FQE_LSB1_ROW_BYTES];
            let mut gq4 = vec![0u8; FQE_Q4_ROW_BYTES];
            let mut uq4 = vec![0u8; FQE_Q4_ROW_BYTES];
            for i in 0..gb2.len() { gb2[i] = (next() >> 32) as u8; ub2[i] = (next() >> 16) as u8; }
            for i in 0..gl1.len() { gl1[i] = (next() >> 40) as u8; ul1[i] = (next() >> 8) as u8; }
            for i in 0..gq4.len() { gq4[i] = (next() >> 17) as u8; uq4[i] = (next() >> 33) as u8; }
            let g_sc = 0.0031f32;
            let u_sc = 0.0042f32;
            let gu_sc = 0.0057f32;
            let check = |label: &str, got: [f32; Q4_MAX_BATCH], exp: [f32; Q4_MAX_BATCH], toks: &[usize]| {
                for t in 0..Q4_MAX_BATCH {
                    if !toks.contains(&t) {
                        assert_eq!(got[t], 0.0, "{label} inactive token={t}");
                        continue;
                    }
                    let tol = 2e-4 * (1.0 + exp[t].abs());
                    assert!((got[t] - exp[t]).abs() <= tol,
                        "{label} token={t} got={} exp={}", got[t], exp[t]);
                }
            };
            let masks: [&[usize]; 6] = [&[0], &[2], &[3], &[3, 1], &[2, 0, 3], &[2, 0, 3, 1]];
            for &q3 in &[false, true] {
                for toks in masks {
                    let (sg, su) = if q3 {
                        (dot_p23_scalar_masked::<true>(&gb2, Some(&gl1), g_sc, &xq, toks),
                         dot_p23_scalar_masked::<true>(&ub2, Some(&ul1), u_sc, &xq, toks))
                    } else {
                        (dot_p23_scalar_masked::<false>(&gb2, None, g_sc, &xq, toks),
                         dot_p23_scalar_masked::<false>(&ub2, None, u_sc, &xq, toks))
                    };
                    let (gg, gu) = unsafe {
                        if q3 {
                            (dot_p23_evex512_masked::<true>(gb2.as_ptr(), gl1.as_ptr(), g_sc, &xq, toks),
                             dot_p23_evex512_masked::<true>(ub2.as_ptr(), ul1.as_ptr(), u_sc, &xq, toks))
                        } else {
                            (dot_p23_evex512_masked::<false>(gb2.as_ptr(), std::ptr::null(), g_sc, &xq, toks),
                             dot_p23_evex512_masked::<false>(ub2.as_ptr(), std::ptr::null(), u_sc, &xq, toks))
                        }
                    };
                    check("evex512 p23 gate", gg, sg, toks);
                    check("evex512 p23 up", gu, su, toks);
                }
            }
            for toks in masks {
                let sg = dot_q4_scalar_masked(&gq4, g_sc, &xq, toks);
                let su = dot_q4_scalar_masked(&uq4, u_sc, &xq, toks);
                let gg = unsafe { dot_q4_evex512_masked(gq4.as_ptr(), g_sc, &xq, toks) };
                let gu = unsafe { dot_q4_evex512_masked(uq4.as_ptr(), u_sc, &xq, toks) };
                check("evex512 q4 gate", gg, sg, toks);
                check("evex512 q4 up", gu, su, toks);
            }
            macro_rules! check_pair512_p23 {
                ($q3:literal, $nt:literal, $toks:expr) => {{
                    let (sg, su) = (
                        dot_p23_scalar_masked::<$q3>(&gb2, if $q3 { Some(&gl1) } else { None }, g_sc, &xq, $toks),
                        dot_p23_scalar_masked::<$q3>(&ub2, if $q3 { Some(&ul1) } else { None }, u_sc, &xq, $toks),
                    );
                    let (g, u) = unsafe {
                        dot_pair_p23_evex512_nt::<$q3, $nt>(
                            gb2.as_ptr(), if $q3 { gl1.as_ptr() } else { std::ptr::null() }, g_sc,
                            ub2.as_ptr(), if $q3 { ul1.as_ptr() } else { std::ptr::null() }, u_sc,
                            &xq, $toks,
                        )
                    };
                    check("evex512 pair p23 gate", g, sg, $toks);
                    check("evex512 pair p23 up", u, su, $toks);
                }};
            }
            macro_rules! check_pair512_q4 {
                ($nt:literal, $toks:expr) => {{
                    let (sg, su) = (
                        dot_q4_scalar_masked(&gq4, gu_sc, &xq, $toks),
                        dot_q4_scalar_masked(&uq4, u_sc, &xq, $toks),
                    );
                    let (g, u) = unsafe {
                        dot_pair_q4_evex512_nt::<$nt>(gq4.as_ptr(), gu_sc, uq4.as_ptr(), u_sc, &xq, $toks)
                    };
                    check("evex512 pair q4 gate", g, sg, $toks);
                    check("evex512 pair q4 up", u, su, $toks);
                }};
            }
            let nt_toks: [&[usize]; 4] = [&[3], &[3, 1], &[2, 0, 3], &[2, 0, 3, 1]];
            for toks in nt_toks {
                match toks.len() {
                    1 => { check_pair512_p23!(false, 1, toks); check_pair512_p23!(true, 1, toks); check_pair512_q4!(1, toks); }
                    2 => { check_pair512_p23!(false, 2, toks); check_pair512_p23!(true, 2, toks); check_pair512_q4!(2, toks); }
                    3 => { check_pair512_p23!(false, 3, toks); check_pair512_p23!(true, 3, toks); check_pair512_q4!(3, toks); }
                    _ => { check_pair512_p23!(false, 4, toks); check_pair512_p23!(true, 4, toks); check_pair512_q4!(4, toks); }
                }
            }
        }
    }


    /// Child half of `backend_env_process_matrix`: runs in a separate process so
    /// environment changes cannot race with parallel tests in the parent.
    #[test]
    fn env_backend_probe_child() {
        let Some(label) = std::env::var_os("FLACT_ENV_PROBE_NAME") else {
            eprintln!("[env-probe-child] not invoked by parent; skipping");
            return;
        };
        let label = label.to_string_lossy().into_owned();
        match std::panic::catch_unwind(resolve_cpu_cold_backend) {
            Ok(b) => println!("ENV_PROBE label={} status=ok backend={}", label, b.name()),
            Err(payload) => {
                let msg = if let Some(s) = payload.downcast_ref::<String>() {
                    s.clone()
                } else if let Some(s) = payload.downcast_ref::<&str>() {
                    (*s).to_string()
                } else {
                    "panic without string payload".to_string()
                };
                println!("ENV_PROBE label={} status=err message={}", label, msg.replace('\n', " "));
            }
        }
    }

    #[test]
    fn backend_env_process_matrix() {
        use std::process::Command;
        let exe = std::env::current_exe().expect("current test executable");
        let features = CpuIsaFeatures::detect();
        let auto_expected = CpuColdBackend::select(features);

        struct Case {
            label: &'static str,
            value: Option<&'static str>,
            expected: Result<CpuColdBackend, &'static str>,
        }
        let cases = [
            Case { label: "unset", value: None, expected: Ok(auto_expected) },
            Case { label: "empty", value: Some(""), expected: Ok(auto_expected) },
            Case { label: "auto-whitespace-case", value: Some("  AuTo  "), expected: Ok(auto_expected) },
            Case {
                label: "explicit-evex512",
                value: Some("EVEX512"),
                expected: if CpuColdBackend::Evex512.supports(features) {
                    Ok(CpuColdBackend::Evex512)
                } else {
                    Err("not supported")
                },
            },
            Case {
                label: "alias-evex",
                value: Some("evex"),
                expected: if CpuColdBackend::Evex256.supports(features) {
                    Ok(CpuColdBackend::Evex256)
                } else {
                    Err("not supported")
                },
            },
            Case {
                label: "alias-avx512-vnni",
                value: Some("avx512-vnni"),
                expected: if CpuColdBackend::Evex256.supports(features) {
                    Ok(CpuColdBackend::Evex256)
                } else {
                    Err("not supported")
                },
            },
            Case {
                label: "alias-vex",
                value: Some("vex"),
                expected: if CpuColdBackend::Vex256.supports(features) {
                    Ok(CpuColdBackend::Vex256)
                } else {
                    Err("not supported")
                },
            },
            Case { label: "invalid-value", value: Some("bogus-backend"), expected: Err("invalid") },
        ];

        for c in cases {
            let mut cmd = Command::new(&exe);
            cmd.args(["--exact", "cpu_cold::tests::env_backend_probe_child", "--nocapture", "--test-threads=1"]);
            cmd.env_remove(CpuColdBackend::ENV_VAR);
            if let Some(v) = c.value {
                cmd.env(CpuColdBackend::ENV_VAR, v);
            }
            cmd.env("FLACT_ENV_PROBE_NAME", c.label);
            let out = cmd.output().expect("spawn env probe child");
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            let line = stdout.lines().chain(stderr.lines())
                .find(|l| l.contains("ENV_PROBE label="))
                .unwrap_or_else(|| panic!("[{}] missing ENV_PROBE marker; stdout={stdout} stderr={stderr}", c.label));
            eprintln!("[env-matrix] {line}");
            match c.expected {
                Ok(b) => {
                    assert!(out.status.success(), "[{}] child failed: {line}\n{stderr}", c.label);
                    assert!(line.contains("status=ok"), "[{}] expected ok: {line}", c.label);
                    assert!(line.contains(&format!("backend={}", b.name())),
                        "[{}] expected backend {}: {line}", c.label, b.name());
                }
                Err(needle) => {
                    assert!(line.contains("status=err"), "[{}] expected error: {line}", c.label);
                    if needle == "invalid" {
                        assert!(line.contains("invalid"), "[{}] expected invalid diagnostic: {line}", c.label);
                    } else {
                        assert!(line.contains("not supported"), "[{}] expected unsupported diagnostic: {line}", c.label);
                    }
                }
            }
        }
    }

}
