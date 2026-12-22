//! 3-Tier (`VRAM || RAM || NVMe O_DIRECT`) MoE Runtime Dispatcher for `GLM-5.3-Flash`.
//!
//! Architecture (`42` MoE layers × `288` experts, `HIDDEN = 4096`, `MOE_INTER = 2048`):
//!   1. **Residency & Cache-Aware Telemetry** (`ResidencyEntry`, `LayerResidency`, `ModelResidency`):
//!      - O(1) `is_fast_resident(layer, exp_id)` query for Layer 45 MTP cache-aware speculation.
//!      - Lock-free atomic LFU/LRU activation counters (`AtomicU64`) + coding hotmap export.
//!      - Initializes directly from `coding_profile::CodingAllocationSummary` + optional ranked hotmap.
//!   2. **Aligned `O_DIRECT` NVMe Cold-Expert Reader** (`AlignedBouncePool`, `NvmeColdReader`):
//!      - 4096-byte page-aligned DMA bounce buffers (`posix_memalign`) + persistent worker pool (`QD = 4..8`).
//!      - Linux `O_DIRECT` (`0x4000`) + `pread` reading exact `Base-2b` records (`6,324,224` B) directly
//!        from `.flact2` files, with portable `FileExt::read_exact_at` fallback on non-Linux.
//!      - Async prefetch (`submit_cold_reads`) and streaming per-expert completion (`wait_next_ready`
//!        / `wait_and_get_buf`) for 100% overlap with GPU + CPU RAM compute.
//!   3. **Production CPU AVX-VNNI Masked `B = 1..=4` MoE Engine** (`CpuSpinPool`, `CpuRamExpertStore`, `CpuQ4Expert`):
//!      - Race-free cache-line-aligned `CpuSpinPool` waking only active workers `1..nt`.
//!      - Exact `B = 1..=4` per-expert `tok_mask` + per-token router weights for `Q2`, `Q3`, and `Q4`
//!        with 2D-sparse top-`k` neuron pruning and GLM-5.3-Flash `silu_clamped` (`[-10, 10]`).
//!      - Runtime-dispatched x86_64 `AVX2 + FMA + AVX-VNNI` fast path + bit-compatible scalar fallback.
//!   4. **3-Way Overlapped `TierDispatcher`**:
//!      - Batch deduplication (`(expert_id, tok_mask, per_tok_weight[4])`), 3-tier partitioning,
//!        optional `--fast` cold-miss cap with exact per-token weight renormalization, and full
//!        `GPU VRAM || CPU RAM || NVMe O_DIRECT` overlapped execution + per-layer telemetry.

use crate::coding_profile::{CodingAllocationSummary, ExpertTier};
use flact_core::format_v2::{ExpertBase2View, ExpertLsb1View, FlactLayerV2, LayerHeaderV2, HEADER_V2_SIZE};
use flact_core::q23::{cpu_slot_to_canon, LLOYD_Q3_I8, PROG_BASE2_I8};
use flact_core::q4::{cpu_q4_slot_to_canon, LLOYD_Q4_I8};
use std::cell::UnsafeCell;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::thread::{self, JoinHandle};
use std::time::Instant;

// =========================================================================
// Constants & Core Math
// =========================================================================

pub const NUM_MOE_LAYERS: usize = 42;
pub const NUM_EXPERTS: usize = 288;
pub const HIDDEN: usize = 4096;
pub const MOE_INTER: usize = 2048;
pub const MAX_BATCH: usize = 8;
pub const DEFAULT_KEEP_K: usize = 717; // 2D-35% of 2048
pub const PAGE_ALIGN: usize = 4096;
pub const EXPERT_HDR_BYTES: usize = 32_768;
pub const BASE2_EXPERT_BYTES: usize = 6_324_224; // 32 KiB + 2 MiB + 4 MiB (exact 4096B multiple)
pub const LSB1_EXPERT_BYTES: usize = 3_178_496; // 32 KiB + 1 MiB + 2 MiB (exact 4096B multiple)
pub const SIGN1_EXPERT_BYTES: usize = 3_178_496; // 32 KiB + 1 MiB + 2 MiB (exact 4096B multiple, 3.03125 MiB)
pub const SIGN1_ROW_BYTES: usize = HIDDEN / 8; // 512 B (16 x 32B AVX2 loads)
pub const Q4_EXPERT_BYTES: usize = 12_615_680; // 32 KiB + 4 MiB + 8 MiB (exact 4096B multiple)
pub const MAGIC_V1: [u8; 8] = *b"FLCT0001";
pub const HEADER_V1_SIZE: usize = 4096;
pub const SWIGLU_LIMIT: f32 = 10.0;
pub const MAX_SPIN_THREADS: usize = 32;
pub const DEFAULT_SIGN1_AGING_INTERVAL: u64 = 256;

const INVALID_SLOT: u32 = u32::MAX;
const NUM_P23_G128: usize = HIDDEN / 128; // 32
const NUM_Q4_G64: usize = HIDDEN / 64; // 64
/// +16 f32 (+64 B = 1 cache line) per-thread stride padding for `partials_p23` to eliminate
/// exact 4 KiB / 32 KiB Golden Cove L1d set-aliasing across threads `0..nt`.
const PARTIALS_P23_PAD: usize = 16;

#[inline(always)]
const fn p23_partials_stride(batch: usize) -> usize {
    batch * HIDDEN + PARTIALS_P23_PAD
}

#[inline(always)]
const fn align4096(x: usize) -> usize {
    (x + PAGE_ALIGN - 1) & !(PAGE_ALIGN - 1)
}

/// Branchless inline range-reduced degree-5 minimax polynomial `exp(x)` for `f32`.
///
/// Uses `exp(x) = 2^n * exp(r)` with `n = round_ties_even(x / ln(2))`, Cody-Waite 2-part
/// reduction `r = (x - n * LN2_HI) - n * LN2_LO`, and `|r| <= ln(2) / 2`:
/// - Max relative error `< 2e-7` across `[-20.0, 20.0]` and exact `fast_expf(0.0) == 1.0`.
/// - Clamps `x` to `[-88.0, 88.5]` so underflow yields `0.0` and overflow yields `+inf`,
///   matching `silu_clamped`'s full domain cleanly with zero external `libm` calls or YMM clobbers.
#[inline(always)]
fn fast_expf(x: f32) -> f32 {
    const LOG2_E: f32 = 1.442_695_040_888_963_4;
    const LN2_HI: f32 = 0.693_145_751_953_125; // exact 16-bit prefix of ln(2)
    const LN2_LO: f32 = 1.428_606_765_330_187e-6;
    const ROUND_MAGIC: f32 = 12_582_912.0; // 1.5 * 2^23 (`0x4b40_0000`)
    const ROUND_MAGIC_BITS: i32 = 0x4b40_0000_u32 as i32;
    const C1: f32 = 9.999_997e-1;
    const C2: f32 = 4.999_899_6e-1;
    const C3: f32 = 1.666_757_5e-1;
    const C4: f32 = 4.191_538_3e-2;
    const C5: f32 = 8.297_655e-3;

    let xc = x.clamp(-88.0, 88.5);
    let z = xc * LOG2_E + ROUND_MAGIC;
    let n = z - ROUND_MAGIC;
    let ni = (z.to_bits() as i32).wrapping_sub(ROUND_MAGIC_BITS);
    let r = (xc - n * LN2_HI) - n * LN2_LO;
    let q = ((C5 * r + C4) * r + C3) * r + C2;
    let p = 1.0 + (r * C1 + (r * r) * q);
    let pow2n = f32::from_bits(((ni + 127) as u32) << 23);
    p * pow2n
}

/// Official GLM-5.3-Flash clamped SiLU activation (`gate = min(x, 10.0); silu(gate)`).
#[inline(always)]
pub fn silu_clamped(x: f32) -> f32 {
    let g = x.min(SWIGLU_LIMIT);
    g / (1.0 + fast_expf(-g))
}

/// Official GLM-5.3-Flash SwiGLU `up` projection clamp (`[-10.0, 10.0]`).
#[inline(always)]
pub fn clamp_up(u: f32) -> f32 {
    u.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
}

/// Returns `true` when running on an x86_64 CPU supporting `AVX2 + FMA + AVX512F + AVX512VL + AVX512-VNNI`.
#[inline(always)]
pub fn has_avx512_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Returns `true` when running on an x86_64 CPU supporting `AVX2 + FMA + AVX-VNNI`.
#[inline(always)]
pub fn has_avx_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("avxvnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

// =========================================================================
// 1. Residency & Cache-Aware Telemetry
// =========================================================================

#[inline(always)]
const fn pack_tier_slot(tier: ExpertTier, slot: u32) -> u64 {
    ((tier.to_u8() as u64) << 32) | (slot as u64)
}

#[inline(always)]
const fn unpack_tier_slot(v: u64) -> (ExpertTier, u32) {
    (ExpertTier::from_u8((v >> 32) as u8), v as u32)
}

/// Exact breakdown of expert residency counts across all 8 tiers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TierCounts {
    pub vram_q4: usize,
    pub vram_q2: usize,
    pub ram_q4: usize,
    pub ram_q3: usize,
    pub ram_q2: usize,
    pub ram_q2_half: usize,
    pub ram_sign1: usize,
    pub ssd_q2: usize,
}

/// Per-expert residency descriptor with atomic `(tier, slot)` and lock-free LFU/LRU telemetry counters.
pub struct ResidencyEntry {
    /// Packed `((tier.to_u8() as u64) << 32) | (slot as u64)` for tear-free dynamic promotion/eviction.
    tier_slot: AtomicU64,
    hits: AtomicU64,
    last_step: AtomicU64,
}

impl ResidencyEntry {
    #[inline]
    pub fn new(tier: ExpertTier, slot: u32) -> Self {
        Self {
            tier_slot: AtomicU64::new(pack_tier_slot(tier, slot)),
            hits: AtomicU64::new(0),
            last_step: AtomicU64::new(0),
        }
    }

    #[inline(always)]
    pub fn tier_and_slot(&self) -> (ExpertTier, u32) {
        unpack_tier_slot(self.tier_slot.load(Ordering::Acquire))
    }

    #[inline(always)]
    pub fn tier(&self) -> ExpertTier {
        self.tier_and_slot().0
    }

    #[inline(always)]
    pub fn slot(&self) -> u32 {
        self.tier_and_slot().1
    }

    #[inline(always)]
    pub fn set_tier_atomic(&self, tier: ExpertTier, slot: u32) {
        self.tier_slot
            .store(pack_tier_slot(tier, slot), Ordering::Release);
    }

    #[inline(always)]
    pub fn is_fast_resident(&self) -> bool {
        self.tier().is_fast_resident()
    }

    #[inline(always)]
    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    #[inline(always)]
    pub fn last_step(&self) -> u64 {
        self.last_step.load(Ordering::Relaxed)
    }

    #[inline(always)]
    pub fn record_hit(&self, step: u64) -> u64 {
        self.last_step.store(step, Ordering::Relaxed);
        self.hits.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Halve the hit counter (`>>= 1`) for periodic LFU aging so topic shifts adapt smoothly.
    #[inline(always)]
    pub fn halve_hits(&self) {
        let cur = self.hits.load(Ordering::Relaxed);
        if cur > 0 {
            self.hits.store(cur >> 1, Ordering::Relaxed);
        }
    }

    /// Gently decay the hit counter (`if h > 0 { (h >> 1).max(1) } else { 0 }`) so
    /// between-turn `reset_kv_cache` preserves shared-domain experts above 0 while adapting
    /// between independent prompts in ~8–10 calls.
    #[inline(always)]
    pub fn gentle_age_hits(&self) {
        let cur = self.hits.load(Ordering::Relaxed);
        if cur > 1 {
            self.hits.store((cur >> 1).max(1), Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn seed_hits(&self, hits: u64) {
        self.hits.store(hits, Ordering::Relaxed);
    }

    #[inline]
    pub fn reset_counters(&self) {
        self.hits.store(0, Ordering::Relaxed);
        self.last_step.store(0, Ordering::Relaxed);
    }
}

/// Residency table for a single MoE layer (`num_experts`, typically 288).
pub struct LayerResidency {
    entries: Vec<ResidencyEntry>,
}

impl LayerResidency {
    pub fn new_uniform(num_experts: usize, tier: ExpertTier) -> Self {
        let entries = (0..num_experts)
            .map(|i| {
                let slot = if tier == ExpertTier::SsdQ2 {
                    INVALID_SLOT
                } else {
                    i as u32
                };
                ResidencyEntry::new(tier, slot)
            })
            .collect();
        Self { entries }
    }

    /// Build a layer residency layout from `CodingAllocationSummary` and an optional expert ranking
    /// (ordered from hottest coding expert to coldest).
    pub fn from_allocation(
        num_experts: usize,
        summary: &CodingAllocationSummary,
        ranked_order: Option<&[usize]>,
    ) -> Self {
        let mut order = Vec::with_capacity(num_experts);
        let mut seen = vec![false; num_experts];
        if let Some(ranked) = ranked_order {
            for &eid in ranked {
                if eid < num_experts && !seen[eid] {
                    seen[eid] = true;
                    order.push(eid);
                }
            }
        }
        for (eid, &was_seen) in seen.iter().enumerate() {
            if !was_seen {
                order.push(eid);
            }
        }

        let entries: Vec<ResidencyEntry> = (0..num_experts)
            .map(|_| ResidencyEntry::new(ExpertTier::SsdQ2, INVALID_SLOT))
            .collect();

        let n_vq4 = summary.vram_q4_per_layer.min(num_experts);
        let n_rq4 = summary.ram_q4_per_layer.min(num_experts.saturating_sub(n_vq4));
        let n_rq3 = summary
            .ram_q3_per_layer
            .min(num_experts.saturating_sub(n_vq4 + n_rq4));
        let n_rq2 = summary
            .ram_q2_per_layer
            .min(num_experts.saturating_sub(n_vq4 + n_rq4 + n_rq3));

        let mut cursor = 0usize;
        for slot in 0..n_vq4 {
            let eid = order[cursor];
            entries[eid].set_tier_atomic(ExpertTier::VramQ4, slot as u32);
            cursor += 1;
        }
        for slot in 0..n_rq4 {
            let eid = order[cursor];
            entries[eid].set_tier_atomic(ExpertTier::RamQ4, slot as u32);
            cursor += 1;
        }
        for slot in 0..n_rq3 {
            let eid = order[cursor];
            entries[eid].set_tier_atomic(ExpertTier::RamQ3, slot as u32);
            cursor += 1;
        }
        for slot in 0..n_rq2 {
            let eid = order[cursor];
            entries[eid].set_tier_atomic(ExpertTier::RamQ2, slot as u32);
            cursor += 1;
        }

        Self { entries }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline(always)]
    pub fn entry(&self, exp_id: usize) -> Option<&ResidencyEntry> {
        self.entries.get(exp_id)
    }

    #[inline(always)]
    pub fn tier(&self, exp_id: usize) -> ExpertTier {
        self.entries
            .get(exp_id)
            .map_or(ExpertTier::SsdQ2, ResidencyEntry::tier)
    }

    #[inline(always)]
    pub fn slot(&self, exp_id: usize) -> u32 {
        self.entries
            .get(exp_id)
            .map_or(INVALID_SLOT, ResidencyEntry::slot)
    }

    #[inline(always)]
    pub fn tier_and_slot(&self, exp_id: usize) -> (ExpertTier, u32) {
        self.entries
            .get(exp_id)
            .map_or((ExpertTier::SsdQ2, INVALID_SLOT), ResidencyEntry::tier_and_slot)
    }

    #[inline(always)]
    pub fn is_fast_resident(&self, exp_id: usize) -> bool {
        self.entries
            .get(exp_id)
            .is_some_and(ResidencyEntry::is_fast_resident)
    }

    pub fn set_tier(&mut self, exp_id: usize, tier: ExpertTier, slot: u32) {
        self.set_tier_atomic(exp_id, tier, slot);
    }

    #[inline(always)]
    pub fn set_tier_atomic(&self, exp_id: usize, tier: ExpertTier, slot: u32) {
        if let Some(entry) = self.entries.get(exp_id) {
            entry.set_tier_atomic(tier, slot);
        }
    }

    /// Halve all hit counters in this layer (LFU aging for topic shifts).
    pub fn age_hits_half(&self) {
        for e in &self.entries {
            e.halve_hits();
        }
    }

    /// Gently decay all hit counters in this layer (`h > 0 => (h >> 1).max(1)`).
    pub fn age_hits_gentle(&self) {
        for e in &self.entries {
            e.gentle_age_hits();
        }
    }

    /// Returns expert IDs sorted descending by LFU hit count, breaking ties by LRU `last_step`
    /// descending, then `exp_id` ascending.
    pub fn ranked_experts(&self) -> Vec<usize> {
        let mut ids: Vec<usize> = (0..self.entries.len()).collect();
        ids.sort_unstable_by(|&a, &b| {
            let ea = &self.entries[a];
            let eb = &self.entries[b];
            eb.hits()
                .cmp(&ea.hits())
                .then_with(|| eb.last_step().cmp(&ea.last_step()))
                .then_with(|| a.cmp(&b))
        });
        ids
    }

    pub fn export_counts(&self) -> Vec<u64> {
        self.entries.iter().map(ResidencyEntry::hits).collect()
    }

    /// Legacy 5-bucket counts `[Vram(Q4+Q2), RamQ4, RamQ3, Ram(Q2+Q2Half+Sign1), SsdQ2]`.
    pub fn tier_counts(&self) -> [usize; 5] {
        let mut counts = [0usize; 5];
        for e in &self.entries {
            let idx = match e.tier() {
                ExpertTier::VramQ4 | ExpertTier::VramQ2 => 0,
                ExpertTier::RamQ4 => 1,
                ExpertTier::RamQ3 => 2,
                ExpertTier::RamQ2 | ExpertTier::RamQ2Half | ExpertTier::RamSign1 => 3,
                ExpertTier::SsdQ2 => 4,
            };
            counts[idx] += 1;
        }
        counts
    }

    /// Exact counts across all 8 tiers (`VramQ4`, `VramQ2`, `RamQ4`, `RamQ3`, `RamQ2`, `RamQ2Half`, `RamSign1`, `SsdQ2`).
    pub fn tier_counts_all(&self) -> TierCounts {
        let mut c = TierCounts::default();
        for e in &self.entries {
            match e.tier() {
                ExpertTier::VramQ4 => c.vram_q4 += 1,
                ExpertTier::VramQ2 => c.vram_q2 += 1,
                ExpertTier::RamQ4 => c.ram_q4 += 1,
                ExpertTier::RamQ3 => c.ram_q3 += 1,
                ExpertTier::RamQ2 => c.ram_q2 += 1,
                ExpertTier::RamQ2Half => c.ram_q2_half += 1,
                ExpertTier::RamSign1 => c.ram_sign1 += 1,
                ExpertTier::SsdQ2 => c.ssd_q2 += 1,
            }
        }
        c
    }

    pub fn reset_counters(&self) {
        for e in &self.entries {
            e.reset_counters();
        }
    }
}

/// Full-model residency table (`42` MoE layers × `288` experts) with O(1) cache-aware lookups
/// and online LFU/LRU coding hotmap tracking.
pub struct ModelResidency {
    layers: Vec<LayerResidency>,
    num_experts: usize,
    step_counter: AtomicU64,
}

impl ModelResidency {
    pub fn new_uniform(num_layers: usize, num_experts: usize, tier: ExpertTier) -> Self {
        let layers = (0..num_layers)
            .map(|_| LayerResidency::new_uniform(num_experts, tier))
            .collect();
        Self {
            layers,
            num_experts,
            step_counter: AtomicU64::new(0),
        }
    }

    /// Initialize all layers from a `CodingAllocationSummary` and an optional per-layer hotmap
    /// of ranked expert IDs (hottest first).
    pub fn from_allocation(
        num_layers: usize,
        num_experts: usize,
        summary: &CodingAllocationSummary,
        ranked_hotmap: Option<&[Vec<usize>]>,
    ) -> Self {
        let layers = (0..num_layers)
            .map(|l| {
                let order = ranked_hotmap.and_then(|hm| hm.get(l).map(Vec::as_slice));
                LayerResidency::from_allocation(num_experts, summary, order)
            })
            .collect();
        Self {
            layers,
            num_experts,
            step_counter: AtomicU64::new(0),
        }
    }

    /// Initialize all layers by ranking raw activation counts (`export_hotmap()` format) and
    /// applying `CodingAllocationSummary`.
    pub fn from_hotmap_counts(
        summary: &CodingAllocationSummary,
        counts: &[Vec<u64>],
    ) -> Self {
        let num_layers = counts.len();
        let num_experts = counts.first().map_or(NUM_EXPERTS, Vec::len);
        let ranked: Vec<Vec<usize>> = counts
            .iter()
            .map(|layer_counts| {
                let mut ids: Vec<usize> = (0..layer_counts.len()).collect();
                ids.sort_unstable_by(|&a, &b| {
                    layer_counts[b]
                        .cmp(&layer_counts[a])
                        .then_with(|| a.cmp(&b))
                });
                ids
            })
            .collect();
        Self::from_allocation(num_layers, num_experts, summary, Some(&ranked))
    }

    #[inline(always)]
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    #[inline(always)]
    pub fn num_experts(&self) -> usize {
        self.num_experts
    }

    #[inline(always)]
    pub fn layer(&self, layer: usize) -> Option<&LayerResidency> {
        self.layers.get(layer)
    }

    /// O(1) fast-residency predicate for Layer 45 MTP cache-aware speculation.
    /// Returns `true` iff `(layer, exp_id)` is in VRAM or RAM (`tier != ExpertTier::SsdQ2`).
    #[inline(always)]
    pub fn is_fast_resident(&self, layer: usize, exp_id: usize) -> bool {
        self.layers
            .get(layer)
            .is_some_and(|l| l.is_fast_resident(exp_id))
    }

    #[inline(always)]
    pub fn tier(&self, layer: usize, exp_id: usize) -> ExpertTier {
        self.layers
            .get(layer)
            .map_or(ExpertTier::SsdQ2, |l| l.tier(exp_id))
    }

    #[inline(always)]
    pub fn slot(&self, layer: usize, exp_id: usize) -> u32 {
        self.layers
            .get(layer)
            .map_or(INVALID_SLOT, |l| l.slot(exp_id))
    }

    #[inline(always)]
    pub fn tier_and_slot(&self, layer: usize, exp_id: usize) -> (ExpertTier, u32) {
        self.layers
            .get(layer)
            .map_or((ExpertTier::SsdQ2, INVALID_SLOT), |l| l.tier_and_slot(exp_id))
    }

    pub fn set_tier(&mut self, layer: usize, exp_id: usize, tier: ExpertTier, slot: u32) {
        self.set_tier_atomic(layer, exp_id, tier, slot);
    }

    /// Atomically update `(tier, slot)` for `(layer, exp_id)` (tear-free, visible immediately to
    /// shared readers such as Layer 45 MTP cache-aware speculation).
    #[inline(always)]
    pub fn set_tier_atomic(&self, layer: usize, exp_id: usize, tier: ExpertTier, slot: u32) {
        if let Some(l) = self.layers.get(layer) {
            l.set_tier_atomic(exp_id, tier, slot);
        }
    }

    /// Seed initial LFU hit count for a hotmap-preloaded expert so 1-shot cold misses do not thrash it.
    #[inline(always)]
    pub fn seed_hits(&self, layer: usize, exp_id: usize, hits: u64) {
        if let Some(e) = self.layers.get(layer).and_then(|l| l.entry(exp_id)) {
            e.seed_hits(hits);
        }
    }

    #[inline(always)]
    pub fn hits(&self, layer: usize, exp_id: usize) -> u64 {
        self.layers
            .get(layer)
            .and_then(|l| l.entry(exp_id))
            .map_or(0, ResidencyEntry::hits)
    }

    /// Halve LFU hit counters for `layer` (periodic aging for smooth topic transitions).
    pub fn age_layer_hits_half(&self, layer: usize) {
        if let Some(l) = self.layers.get(layer) {
            l.age_hits_half();
        }
    }

    /// Halve LFU hit counters across all layers.
    pub fn age_hits_half(&self) {
        for l in &self.layers {
            l.age_hits_half();
        }
    }

    /// Gently decay LFU hit counters across all layers (`if h > 0 { (h >> 1).max(1) } else { 0 }`)
    /// so `reset_kv_cache` between turns preserves shared-domain experts at `>= 1` while adapting
    /// across independent prompts in ~8–10 calls.
    pub fn age_hits_gentle(&self) {
        for l in &self.layers {
            l.age_hits_gentle();
        }
    }

    #[inline(always)]
    pub fn current_step(&self) -> u64 {
        self.step_counter.load(Ordering::Relaxed)
    }

    /// Atomically record one routing activation of `(layer, exp_id)` for online LFU/LRU tracking.
    #[inline]
    pub fn record_activation(&self, layer: usize, exp_id: usize) -> u64 {
        let step = self.step_counter.fetch_add(1, Ordering::Relaxed) + 1;
        if let Some(entry) = self.layers.get(layer).and_then(|l| l.entry(exp_id)) {
            entry.record_hit(step)
        } else {
            0
        }
    }

    /// Atomically record a slice of activated expert IDs for `layer` under a single logical step.
    #[inline]
    pub fn record_activations_batch(&self, layer: usize, exp_ids: &[usize]) {
        let Some(l) = self.layers.get(layer) else {
            return;
        };
        let step = self.step_counter.fetch_add(1, Ordering::Relaxed) + 1;
        for &eid in exp_ids {
            if let Some(entry) = l.entry(eid) {
                entry.record_hit(step);
            }
        }
    }

    /// Ranked expert IDs for `layer` sorted descending by online LFU/LRU telemetry.
    pub fn ranked_experts(&self, layer: usize) -> Vec<usize> {
        self.layers
            .get(layer)
            .map_or_else(Vec::new, LayerResidency::ranked_experts)
    }

    /// Export `[num_layers][num_experts]` raw activation counters for coding hotmap persistence.
    pub fn export_hotmap(&self) -> Vec<Vec<u64>> {
        self.layers.iter().map(LayerResidency::export_counts).collect()
    }

    pub fn reset_counters(&self) {
        self.step_counter.store(0, Ordering::Relaxed);
        for l in &self.layers {
            l.reset_counters();
        }
    }
}

// =========================================================================
// 2. Aligned O_DIRECT NVMe Cold-Expert Reader
// =========================================================================

#[cfg(unix)]
extern "C" {
    fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> i32;
    fn free(ptr: *mut c_void);
}

#[cfg(target_os = "linux")]
extern "C" {
    fn open(path: *const i8, oflag: i32, ...) -> i32;
    fn pread(fd: i32, buf: *mut c_void, count: usize, offset: i64) -> isize;
    fn close(fd: i32) -> i32;
    fn madvise(addr: *mut c_void, length: usize, advice: i32) -> i32;
}

#[cfg(target_os = "linux")]
const O_RDONLY: i32 = 0;
#[cfg(target_os = "linux")]
const MADV_HUGEPAGE: i32 = 14;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const O_DIRECT: i32 = 0x10000;
#[cfg(all(target_os = "linux", not(target_arch = "aarch64")))]
const O_DIRECT: i32 = 0x4000;

/// 4096-byte page-aligned DMA buffer (`posix_memalign` on Unix, aligned `alloc_zeroed` elsewhere).
pub struct AlignedBounceBuf {
    ptr: *mut u8,
    len: usize,
    alloc_len: usize,
}

impl AlignedBounceBuf {
    pub fn alloc(len: usize) -> Result<Self, String> {
        let alloc_len = align4096(len.max(PAGE_ALIGN));
        #[cfg(unix)]
        {
            let mut p = ptr::null_mut();
            let rc = unsafe { posix_memalign(&mut p, PAGE_ALIGN, alloc_len) };
            if rc != 0 || p.is_null() {
                return Err(format!("posix_memalign(4096, {alloc_len}) failed: rc={rc}"));
            }
            #[cfg(target_os = "linux")]
            if alloc_len >= 2 * 1024 * 1024 {
                unsafe {
                    let _ = madvise(p, alloc_len, MADV_HUGEPAGE);
                }
            }
            unsafe {
                ptr::write_bytes(p as *mut u8, 0, alloc_len);
            }
            Ok(Self {
                ptr: p as *mut u8,
                len,
                alloc_len,
            })
        }
        #[cfg(not(unix))]
        {
            let layout = std::alloc::Layout::from_size_align(alloc_len, PAGE_ALIGN)
                .map_err(|e| format!("invalid aligned layout: {e}"))?;
            let p = unsafe { std::alloc::alloc_zeroed(layout) };
            if p.is_null() {
                return Err(format!("alloc_zeroed(4096, {alloc_len}) failed"));
            }
            Ok(Self {
                ptr: p,
                len,
                alloc_len,
            })
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub fn alloc_len(&self) -> usize {
        self.alloc_len
    }

    #[inline(always)]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline(always)]
    pub fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    /// Borrow this buffer as a zero-copy `ExpertBase2View`.
    #[inline]
    pub fn as_base2_view(&self, hidden: usize, inter: usize) -> ExpertBase2View<'_> {
        ExpertBase2View {
            base: self.as_slice(),
            hidden,
            inter,
            hdr_bytes: align4096(inter * 16),
        }
    }

    /// Borrow this buffer as a zero-copy `Sign1ExpertView`.
    #[inline]
    pub fn as_sign1_view(&self, hidden: usize, inter: usize) -> Sign1ExpertView<'_> {
        Sign1ExpertView {
            base: self.as_slice(),
            hidden,
            inter,
            hdr_bytes: align4096(inter * 16),
        }
    }
}

impl Drop for AlignedBounceBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            #[cfg(unix)]
            unsafe {
                free(self.ptr as *mut c_void);
            }
            #[cfg(not(unix))]
            unsafe {
                if let Ok(layout) = std::alloc::Layout::from_size_align(self.alloc_len, PAGE_ALIGN)
                {
                    std::alloc::dealloc(self.ptr, layout);
                }
            }
            self.ptr = ptr::null_mut();
        }
    }
}

unsafe impl Send for AlignedBounceBuf {}
unsafe impl Sync for AlignedBounceBuf {}

/// `.flact1` (`FLCT0001`) 1-Bit RWHT (`Sign1`) Cold-Expert File Header (`4096 B` page-aligned).
///
/// File layout (exact `4096 B` aligned for Linux `O_DIRECT` DMA):
/// - `[0 .. 4096)`: `LayerHeaderV1` (56 B metadata + zero padding)
/// - `[4096 .. 4096 + num_experts * sign1_stride)`: contiguous `Sign1` expert records
///   (`3,178,496 B = 3.03125 MiB` per `4096 × 2048` expert!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerHeaderV1 {
    pub layer_idx: u32,
    pub num_experts: u32,
    pub hidden_size: u32,
    pub moe_inter: u32,
    pub wht_seed_in: u64,
    pub wht_seed_out: u64,
    pub sign1_off: u64,
    pub sign1_stride: u64,
}

impl LayerHeaderV1 {
    pub fn compute_stride(hidden_size: u32, moe_inter: u32) -> u64 {
        let h = hidden_size as usize;
        let inter = moe_inter as usize;
        let hdr_bytes = align4096(inter * 16);
        let sign1_vec = h / 8;
        align4096(hdr_bytes + inter * sign1_vec + inter * 2 * sign1_vec) as u64
    }

    pub fn new(
        layer_idx: u32,
        num_experts: u32,
        hidden_size: u32,
        moe_inter: u32,
        wht_seed_in: u64,
        wht_seed_out: u64,
    ) -> Self {
        Self {
            layer_idx,
            num_experts,
            hidden_size,
            moe_inter,
            wht_seed_in,
            wht_seed_out,
            sign1_off: HEADER_V1_SIZE as u64,
            sign1_stride: Self::compute_stride(hidden_size, moe_inter),
        }
    }

    pub fn from_v2_header(v2: &LayerHeaderV2) -> Self {
        Self::new(
            v2.layer_idx,
            v2.num_experts,
            v2.hidden_size,
            v2.moe_inter,
            v2.wht_seed_in,
            v2.wht_seed_out,
        )
    }

    #[inline(always)]
    pub fn hdr_bytes(&self) -> usize {
        align4096((self.moe_inter as usize) * 16)
    }

    #[inline(always)]
    pub fn expected_file_len(&self) -> u64 {
        self.sign1_off
            .saturating_add((self.num_experts as u64).saturating_mul(self.sign1_stride))
    }

    pub fn to_bytes(&self) -> [u8; HEADER_V1_SIZE] {
        let mut b = [0u8; HEADER_V1_SIZE];
        b[0..8].copy_from_slice(&MAGIC_V1);
        b[8..12].copy_from_slice(&self.layer_idx.to_le_bytes());
        b[12..16].copy_from_slice(&self.num_experts.to_le_bytes());
        b[16..20].copy_from_slice(&self.hidden_size.to_le_bytes());
        b[20..24].copy_from_slice(&self.moe_inter.to_le_bytes());
        b[24..32].copy_from_slice(&self.wht_seed_in.to_le_bytes());
        b[32..40].copy_from_slice(&self.wht_seed_out.to_le_bytes());
        b[40..48].copy_from_slice(&self.sign1_off.to_le_bytes());
        b[48..56].copy_from_slice(&self.sign1_stride.to_le_bytes());
        b
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        if b.len() < 56 {
            return Err(format!("file too small for FLCT0001 header: {} < 56", b.len()));
        }
        if &b[0..8] != &MAGIC_V1 {
            return Err(format!("bad FLCT0001 magic: {:?}", &b[0..8]));
        }
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        let hdr = Self {
            layer_idx: u32_at(8),
            num_experts: u32_at(12),
            hidden_size: u32_at(16),
            moe_inter: u32_at(20),
            wht_seed_in: u64_at(24),
            wht_seed_out: u64_at(32),
            sign1_off: u64_at(40),
            sign1_stride: u64_at(48),
        };
        if (hdr.sign1_off as usize) % PAGE_ALIGN != 0
            || (hdr.sign1_stride as usize) % PAGE_ALIGN != 0
        {
            return Err(format!(
                "unaligned FLCT0001 section: off={}, stride={}",
                hdr.sign1_off, hdr.sign1_stride
            ));
        }
        if hdr.sign1_off < HEADER_V1_SIZE as u64 {
            return Err(format!(
                "invalid FLCT0001 sign1_off {} < {HEADER_V1_SIZE}",
                hdr.sign1_off
            ));
        }
        Ok(hdr)
    }
}

/// Write a contiguous `.flact1` (`FLCT0001`) layer file from pre-extracted `OwnedSign1Expert` records.
pub fn write_layer_v1(
    path: &Path,
    layer_idx: u32,
    hidden_size: u32,
    moe_inter: u32,
    wht_seed_in: u64,
    wht_seed_out: u64,
    experts: &[OwnedSign1Expert],
) -> Result<LayerHeaderV1, String> {
    let header = LayerHeaderV1::new(
        layer_idx,
        experts.len() as u32,
        hidden_size,
        moe_inter,
        wht_seed_in,
        wht_seed_out,
    );
    let stride = header.sign1_stride as usize;
    for (i, e) in experts.iter().enumerate() {
        if e.as_bytes().len() != stride {
            return Err(format!(
                "Sign1 expert {i} size mismatch: {} != {stride}",
                e.as_bytes().len()
            ));
        }
    }
    let f = File::create(path).map_err(|e| format!("create {:?}: {e}", path))?;
    let mut w = BufWriter::with_capacity(8 * 1024 * 1024, f);
    w.write_all(&header.to_bytes())
        .map_err(|e| format!("write FLCT0001 header {:?}: {e}", path))?;
    for e in experts {
        w.write_all(e.as_bytes())
            .map_err(|err| format!("write FLCT0001 record {:?}: {err}", path))?;
    }
    w.flush().map_err(|e| format!("flush {:?}: {e}", path))?;
    Ok(header)
}

/// Fixed pool of 4096-byte page-aligned bounce buffers shared across NVMe `O_DIRECT` workers.
/// Each acquired slot carries exclusive ownership until released, allowing sound zero-alloc
/// O(1) `AlignedBounceBuf` pointer swaps with the dynamic `Sign1` RAM cache.
pub struct AlignedBouncePool {
    bufs: Vec<UnsafeCell<AlignedBounceBuf>>,
    buf_bytes: usize,
    free_slots: Mutex<Vec<usize>>,
    avail_cv: Condvar,
}

unsafe impl Send for AlignedBouncePool {}
unsafe impl Sync for AlignedBouncePool {}

impl AlignedBouncePool {
    pub fn new(capacity: usize, buf_bytes: usize) -> Result<Self, String> {
        let cap = capacity.max(1);
        let aligned_bytes = align4096(buf_bytes.max(PAGE_ALIGN));
        let mut bufs = Vec::with_capacity(cap);
        for _ in 0..cap {
            bufs.push(UnsafeCell::new(AlignedBounceBuf::alloc(aligned_bytes)?));
        }
        let free_slots: Vec<usize> = (0..cap).rev().collect();
        Ok(Self {
            bufs,
            buf_bytes: aligned_bytes,
            free_slots: Mutex::new(free_slots),
            avail_cv: Condvar::new(),
        })
    }

    #[inline(always)]
    pub fn capacity(&self) -> usize {
        self.bufs.len()
    }

    #[inline(always)]
    pub fn buf_bytes(&self) -> usize {
        self.buf_bytes
    }

    pub fn available(&self) -> usize {
        self.free_slots.lock().unwrap().len()
    }

    pub fn try_acquire_slot(&self) -> Option<usize> {
        self.free_slots.lock().unwrap().pop()
    }

    /// Acquire a bounce slot without blocking ONLY if strictly more than `min_free_headroom`
    /// slots are currently free (so at least `min_free_headroom` remain available afterward).
    pub fn try_acquire_slot_with_headroom(&self, min_free_headroom: usize) -> Option<usize> {
        let mut g = self.free_slots.lock().unwrap();
        if g.len() > min_free_headroom {
            g.pop()
        } else {
            None
        }
    }

    pub fn acquire_slot(&self) -> usize {
        let mut g = self.free_slots.lock().unwrap();
        while g.is_empty() {
            g = self.avail_cv.wait(g).unwrap();
        }
        g.pop().unwrap()
    }

    pub fn release_slot(&self, slot: usize) {
        let mut g = self.free_slots.lock().unwrap();
        g.push(slot);
        self.avail_cv.notify_one();
    }

    /// Raw write pointer for an acquired slot (caller must hold exclusive slot ownership).
    #[inline(always)]
    fn slot_mut_ptr(&self, slot: usize) -> *mut u8 {
        unsafe { (*self.bufs[slot].get()).as_mut_ptr() }
    }

    /// Read-only view of an acquired slot after I/O completion has been synchronized.
    #[inline(always)]
    pub fn slot_slice(&self, slot: usize, valid_len: usize) -> &[u8] {
        let n = valid_len.min(self.buf_bytes);
        unsafe { std::slice::from_raw_parts((*self.bufs[slot].get()).as_ptr(), n) }
    }

    /// O(1) zero-allocation pointer swap of an exclusively-owned completed bounce slot with an
    /// equally-sized 4096-byte aligned buffer (`other`). Returns `true` if swapped, `false` if
    /// buffer sizes differ (in which case neither buffer is modified).
    ///
    /// # Safety
    /// Caller must hold exclusive ownership of `slot` with no active I/O writes or live slices
    /// borrowing from `slot`.
    #[inline]
    unsafe fn try_swap_slot_buf(&self, slot: usize, other: &mut AlignedBounceBuf) -> bool {
        let slot_buf = &mut *self.bufs[slot].get();
        if slot_buf.alloc_len() != other.alloc_len() || slot_buf.len() != other.len() {
            return false;
        }
        std::mem::swap(slot_buf, other);
        true
    }
}

/// On-disk record encoding served by an `NvmeColdReader` layer file handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColdRecordFormat {
    /// `.flact2` `Base-2b` (`6,324,224 B` / expert).
    Base2,
    /// `.flact1` `Sign1` (`3,178,496 B` / expert).
    Sign1,
}

struct LayerFileHandle {
    format: ColdRecordFormat,
    num_experts: usize,
    hidden: usize,
    inter: usize,
    data_off: u64,
    stride: usize,
    direct_io: bool,
    #[cfg(target_os = "linux")]
    fd: i32,
    #[cfg(all(unix, not(target_os = "linux")))]
    file: File,
    #[cfg(not(unix))]
    file: Mutex<File>,
}

impl LayerFileHandle {
    fn open_with_meta(
        path: &Path,
        strict_direct: bool,
        format: ColdRecordFormat,
        num_experts: usize,
        hidden: usize,
        inter: usize,
        data_off: u64,
        stride: usize,
    ) -> Result<Self, String> {
        #[cfg(target_os = "linux")]
        {
            use std::ffi::CString;
            use std::os::unix::ffi::OsStrExt;
            let c_path = CString::new(path.as_os_str().as_bytes())
                .map_err(|e| format!("invalid path {:?}: {e}", path))?;
            let mut fd = unsafe { open(c_path.as_ptr().cast::<i8>(), O_RDONLY | O_DIRECT) };
            let mut direct_io = true;
            if fd < 0 && !strict_direct {
                fd = unsafe { open(c_path.as_ptr().cast::<i8>(), O_RDONLY) };
                direct_io = false;
            }
            if fd < 0 {
                return Err(format!(
                    "open {:?} (O_DIRECT={}) failed: {}",
                    path,
                    strict_direct,
                    std::io::Error::last_os_error()
                ));
            }
            Ok(Self {
                format,
                num_experts,
                hidden,
                inter,
                data_off,
                stride,
                direct_io,
                fd,
            })
        }

        #[cfg(all(unix, not(target_os = "linux")))]
        {
            if strict_direct {
                return Err("O_DIRECT strict mode is only available on Linux".into());
            }
            let file = File::open(path).map_err(|e| format!("open {:?}: {e}", path))?;
            Ok(Self {
                format,
                num_experts,
                hidden,
                inter,
                data_off,
                stride,
                direct_io: false,
                file,
            })
        }

        #[cfg(not(unix))]
        {
            if strict_direct {
                return Err("O_DIRECT strict mode is only available on Linux".into());
            }
            let file = File::open(path).map_err(|e| format!("open {:?}: {e}", path))?;
            Ok(Self {
                format,
                num_experts,
                hidden,
                inter,
                data_off,
                stride,
                direct_io: false,
                file: Mutex::new(file),
            })
        }
    }

    fn open_v2(path: &Path, strict_direct: bool) -> Result<(Self, LayerHeaderV2), String> {
        let mut hdr_bytes = [0u8; HEADER_V2_SIZE];
        {
            let mut f = File::open(path).map_err(|e| format!("open {:?}: {e}", path))?;
            f.read_exact(&mut hdr_bytes)
                .map_err(|e| format!("read header {:?}: {e}", path))?;
        }
        let header = LayerHeaderV2::from_bytes(&hdr_bytes)?;
        if (header.base2_off as usize) % PAGE_ALIGN != 0
            || (header.base2_stride as usize) % PAGE_ALIGN != 0
        {
            return Err(format!(
                "unaligned .flact2 base2 section in {:?}: off={}, stride={}",
                path, header.base2_off, header.base2_stride
            ));
        }
        let handle = Self::open_with_meta(
            path,
            strict_direct,
            ColdRecordFormat::Base2,
            header.num_experts as usize,
            header.hidden_size as usize,
            header.moe_inter as usize,
            header.base2_off,
            header.base2_stride as usize,
        )?;
        Ok((handle, header))
    }

    fn open_v1(path: &Path, strict_direct: bool) -> Result<(Self, LayerHeaderV1), String> {
        let mut hdr_bytes = [0u8; 64];
        let file_len = {
            let mut f = File::open(path).map_err(|e| format!("open {:?}: {e}", path))?;
            let meta = f
                .metadata()
                .map_err(|e| format!("metadata {:?}: {e}", path))?;
            f.read_exact(&mut hdr_bytes)
                .map_err(|e| format!("read FLCT0001 header {:?}: {e}", path))?;
            meta.len()
        };
        let header = LayerHeaderV1::from_bytes(&hdr_bytes)?;
        let expected = header.expected_file_len();
        if file_len < expected {
            return Err(format!(
                "truncated .flact1 {:?}: {} < {expected}",
                path, file_len
            ));
        }
        let handle = Self::open_with_meta(
            path,
            strict_direct,
            ColdRecordFormat::Sign1,
            header.num_experts as usize,
            header.hidden_size as usize,
            header.moe_inter as usize,
            header.sign1_off,
            header.sign1_stride as usize,
        )?;
        Ok((handle, header))
    }

    /// Perform a positional exact read into a 4096-byte aligned destination pointer.
    unsafe fn pread_exact(&self, offset: u64, dst: *mut u8, count: usize) -> Result<(), String> {
        #[cfg(target_os = "linux")]
        {
            let mut done = 0usize;
            while done < count {
                let n = pread(
                    self.fd,
                    dst.add(done) as *mut c_void,
                    count - done,
                    (offset + done as u64) as i64,
                );
                if n < 0 {
                    let err = std::io::Error::last_os_error();
                    if err.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    return Err(format!(
                        "pread(fd={}, off={}, len={}) failed: {err}",
                        self.fd,
                        offset + done as u64,
                        count - done
                    ));
                }
                if n == 0 {
                    return Err(format!(
                        "unexpected EOF in pread(fd={}, off={}) at {done}/{count} bytes",
                        self.fd, offset
                    ));
                }
                done += n as usize;
            }
            Ok(())
        }

        #[cfg(all(unix, not(target_os = "linux")))]
        {
            use std::os::unix::fs::FileExt;
            let slice = std::slice::from_raw_parts_mut(dst, count);
            self.file
                .read_exact_at(slice, offset)
                .map_err(|e| format!("read_exact_at(off={offset}, len={count}) failed: {e}"))
        }

        #[cfg(not(unix))]
        {
            use std::io::{Seek, SeekFrom};
            let slice = std::slice::from_raw_parts_mut(dst, count);
            let mut f = self.file.lock().unwrap();
            f.seek(SeekFrom::Start(offset))
                .map_err(|e| format!("seek(off={offset}) failed: {e}"))?;
            f.read_exact(slice)
                .map_err(|e| format!("read_exact(off={offset}, len={count}) failed: {e}"))
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for LayerFileHandle {
    fn drop(&mut self) {
        if self.fd >= 0 {
            unsafe {
                let _ = close(self.fd);
            }
            self.fd = -1;
        }
    }
}

/// 4096-byte aligned chunk size (`2 MiB`) for cancellable / preemptible `low_prio` speculative
/// prefetch reads: restores full `~3.07 GB/s` PM9C1a NVMe prefetch bandwidth with only 3 chunks
/// per `6 MiB` `.flact2` expert (instead of 12 sequential `QD=1` syscalls) while preserving
/// cooperative mid-expert cancellation and `high_prio` preemption.
const LOW_PRIO_CHUNK_BYTES: usize = 2 * 1024 * 1024;

/// Default per-layer cross-layer prefetch byte budget (`6.5 MiB`): fits at most `1 × .flact2`
/// (`6.03 MiB`) OR `1–2 × .flact1` (`3.03–6.06 MiB`) inside the ~2.0 ms cross-layer overlap window.
pub const DEFAULT_PREFETCH_BYTE_BUDGET: usize = 6_815_744;

struct BatchState {
    done: Vec<bool>,
    errors: Vec<Option<String>>,
    ready_queue: VecDeque<usize>,
    remaining: usize,
}

struct BatchCompletion {
    state: Mutex<BatchState>,
    cv: Condvar,
    remaining_atomic: AtomicUsize,
    done_mask: AtomicU64,
    cancelled: AtomicBool,
    cancelled_mask: AtomicU64,
    promoted_high: AtomicBool,
}

struct NvmeReadJob {
    file: Arc<LayerFileHandle>,
    offset: u64,
    bytes: usize,
    done_bytes: usize,
    dst: *mut u8,
    item_idx: usize,
    completion: Arc<BatchCompletion>,
}

unsafe impl Send for NvmeReadJob {}

struct NvmeQueueState {
    high_prio: VecDeque<NvmeReadJob>,
    low_prio: VecDeque<NvmeReadJob>,
    in_flight_high: usize,
    in_flight_low: usize,
    shutdown: bool,
}

/// Handle to a batch of in-flight async NVMe cold-expert reads (`.flact2` Base-2b or `.flact1` Sign1),
/// supporting homogeneous or mixed dual-format (`.flact2` sacred + `.flact1` non-sacred) waves.
/// Guarantees all in-flight DMA/pread writes complete before bounce slots return to the pool.
pub struct ColdReadBatch {
    layer: usize,
    format: ColdRecordFormat,
    item_formats: Vec<ColdRecordFormat>,
    exp_ids: Vec<usize>,
    slots: Vec<usize>,
    item_read_bytes: Vec<usize>,
    hidden: usize,
    inter: usize,
    pool: Arc<AlignedBouncePool>,
    completion: Arc<BatchCompletion>,
}

impl ColdReadBatch {
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.exp_ids.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.exp_ids.is_empty()
    }

    #[inline(always)]
    pub fn layer(&self) -> usize {
        self.layer
    }

    #[inline(always)]
    pub fn format(&self) -> ColdRecordFormat {
        self.format
    }

    #[inline(always)]
    pub fn is_sign1(&self) -> bool {
        self.format == ColdRecordFormat::Sign1
    }

    #[inline(always)]
    pub fn item_format(&self, item_idx: usize) -> ColdRecordFormat {
        self.item_formats[item_idx]
    }

    #[inline(always)]
    pub fn item_is_sign1(&self, item_idx: usize) -> bool {
        self.item_formats[item_idx] == ColdRecordFormat::Sign1
    }

    #[inline(always)]
    pub fn exp_id(&self, idx: usize) -> usize {
        self.exp_ids[idx]
    }

    #[inline(always)]
    pub fn hidden(&self) -> usize {
        self.hidden
    }

    #[inline(always)]
    pub fn inter(&self) -> usize {
        self.inter
    }

    /// Borrow a completed slot slice (`item_idx` must have already completed via wait/drain).
    #[inline(always)]
    pub fn slot_slice(&self, item_idx: usize) -> &[u8] {
        self.pool
            .slot_slice(self.slots[item_idx], self.item_read_bytes[item_idx])
    }

    /// Convert a completed buffer slice from this batch into a zero-copy `ExpertBase2View`.
    #[inline]
    pub fn base2_view<'a>(&self, buf: &'a [u8]) -> ExpertBase2View<'a> {
        ExpertBase2View {
            base: buf,
            hidden: self.hidden,
            inter: self.inter,
            hdr_bytes: align4096(self.inter * 16),
        }
    }

    /// Convert a completed buffer slice from this batch into a zero-copy `Sign1ExpertView`.
    #[inline]
    pub fn sign1_view<'a>(&self, buf: &'a [u8]) -> Sign1ExpertView<'a> {
        Sign1ExpertView {
            base: buf,
            hidden: self.hidden,
            inter: self.inter,
            hdr_bytes: align4096(self.inter * 16),
        }
    }

    /// Cooperatively cancel any unstarted NVMe reads in this batch so background workers skip
    /// `pread_exact` immediately and release bounce slots without wasting NVMe bandwidth.
    #[inline]
    pub fn cancel(&self) {
        self.completion.cancelled.store(true, Ordering::Relaxed);
    }

    /// Returns `true` if whole-batch cancellation has been requested.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.completion.cancelled.load(Ordering::Relaxed)
    }

    /// Cooperatively cancel a single unstarted item inside this batch (`item_idx < 64`).
    #[inline]
    fn cancel_item(&self, item_idx: usize) {
        if item_idx < 64 {
            self.completion
                .cancelled_mask
                .fetch_or(1u64 << item_idx, Ordering::Relaxed);
        }
    }

    #[inline]
    fn is_item_cancelled(&self, item_idx: usize) -> bool {
        self.completion.cancelled.load(Ordering::Relaxed)
            || (item_idx < 64
                && (self.completion.cancelled_mask.load(Ordering::Relaxed) & (1u64 << item_idx))
                    != 0)
    }

    /// Returns `true` if every item in this batch has completed its NVMe read (lock-free).
    #[inline]
    pub fn is_complete(&self) -> bool {
        self.completion.remaining_atomic.load(Ordering::Acquire) == 0
    }

    /// Returns `true` if `item_idx` has finished its NVMe read (or was cancelled).
    /// Lock-free for `item_idx < 64` (covers all production batches).
    #[inline]
    pub fn is_item_done(&self, item_idx: usize) -> bool {
        if item_idx < 64 {
            (self.completion.done_mask.load(Ordering::Acquire) & (1u64 << item_idx)) != 0
        } else {
            let g = self.completion.state.lock().unwrap();
            g.done.get(item_idx).copied().unwrap_or(true)
        }
    }

    /// Returns `true` if this batch was submitted as (or promoted to) high priority.
    #[inline]
    pub fn is_promoted_high(&self) -> bool {
        self.completion.promoted_high.load(Ordering::Acquire)
    }

    /// Total unread bytes across all incomplete, non-cancelled items in this batch (lock-free
    /// for `len() <= 64`, exact for arbitrary lengths).
    #[inline]
    pub fn pending_bytes_all(&self) -> usize {
        if self.is_complete() {
            return 0;
        }
        let mut total = 0usize;
        for (idx, &bytes) in self.item_read_bytes.iter().enumerate() {
            if !self.is_item_done(idx) && !self.is_item_cancelled(idx) {
                total += bytes;
            }
        }
        total
    }

    /// Total unread bytes across incomplete items listed in `pending_indices`.
    #[inline]
    pub fn pending_bytes_subset(&self, pending_indices: &[usize]) -> usize {
        let mut total = 0usize;
        for &idx in pending_indices {
            if idx < self.item_read_bytes.len() && !self.is_item_done(idx) {
                total += self.item_read_bytes[idx];
            }
        }
        total
    }

    /// Non-blocking drain of all currently completed, non-cancelled items in this batch into `out`
    /// as `(item_idx, expert_id)`. Returns the number of items drained.
    pub fn try_drain_ready(&self, out: &mut Vec<(usize, usize)>) -> Result<usize, String> {
        out.clear();
        let mut g = self.completion.state.lock().unwrap();
        while let Some(idx) = g.ready_queue.pop_front() {
            if self.is_item_cancelled(idx) {
                continue;
            }
            if let Some(ref err) = g.errors[idx] {
                return Err(err.clone());
            }
            out.push((idx, self.exp_ids[idx]));
        }
        Ok(out.len())
    }

    /// O(1) zero-allocation `AlignedBounceBuf` pointer swap for a completed cold read item.
    /// Verifies `done[item_idx]` before swapping and only swaps when buffer sizes match identically.
    pub fn try_swap_completed_buf(&self, item_idx: usize, other: &mut AlignedBounceBuf) -> bool {
        if item_idx >= self.slots.len() || self.is_item_cancelled(item_idx) {
            return false;
        }
        {
            let g = self.completion.state.lock().unwrap();
            if !g.done[item_idx] || g.errors[item_idx].is_some() {
                return false;
            }
        }
        unsafe { self.pool.try_swap_slot_buf(self.slots[item_idx], other) }
    }
}

impl Drop for ColdReadBatch {
    fn drop(&mut self) {
        // Cooperatively cancel any unstarted jobs before waiting on in-flight workers.
        self.cancel();
        // Safety invariant: wait for every worker writing into our bounce slots before releasing them.
        let mut g = self.completion.state.lock().unwrap();
        while g.remaining > 0 {
            g = self.completion.cv.wait(g).unwrap();
        }
        drop(g);
        for slot in self.slots.drain(..) {
            self.pool.release_slot(slot);
        }
    }
}

/// Persistent multi-threaded NVMe `O_DIRECT` cold-expert prefetch engine (`QD = 4..8`)
/// supporting `.flact2` (`Base-2b`, `6.03 MiB`), `.flact1` (`Sign1`, `3.03 MiB`), and optional
/// dual-format per-layer handles (`.flact2` primary for sacred experts + secondary `.flact1` for
/// non-sacred tail misses).
pub struct NvmeColdReader {
    pool: Arc<AlignedBouncePool>,
    layers: Vec<Option<Arc<LayerFileHandle>>>,
    secondary_sign1_layers: Vec<Option<Arc<LayerFileHandle>>>,
    queue: Arc<(Mutex<NvmeQueueState>, Condvar)>,
    high_prio_active: Arc<AtomicUsize>,
    max_observed_in_flight_low: Arc<AtomicUsize>,
    workers: Vec<JoinHandle<()>>,
}

impl NvmeColdReader {
    #[inline]
    fn job_is_cancelled(job: &NvmeReadJob) -> bool {
        job.completion.cancelled.load(Ordering::Relaxed)
            || (job.item_idx < 64
                && (job.completion.cancelled_mask.load(Ordering::Relaxed) & (1u64 << job.item_idx))
                    != 0)
    }

    /// Create a cold reader with `n_workers` persistent threads (clamped to `1..=16`) and
    /// `pool_slots` 4096-byte aligned bounce buffers of `BASE2_EXPERT_BYTES` each
    /// (supports both `.flact2` and `.flact1` layers).
    pub fn new(n_workers: usize, pool_slots: usize) -> Result<Self, String> {
        let pool = Arc::new(AlignedBouncePool::new(pool_slots.max(4), BASE2_EXPERT_BYTES)?);
        Ok(Self::new_with_pool(n_workers, pool))
    }

    /// Create a dedicated `.flact1` (`Sign1`) cold reader whose bounce buffers are sized to exact
    /// `SIGN1_EXPERT_BYTES` (`3,178,496 B`), enabling O(1) zero-copy `AlignedBounceBuf` pointer
    /// swaps directly into the dynamic `RamSign1` cache!
    pub fn new_sign1(n_workers: usize, pool_slots: usize) -> Result<Self, String> {
        let pool = Arc::new(AlignedBouncePool::new(pool_slots.max(4), SIGN1_EXPERT_BYTES)?);
        Ok(Self::new_with_pool(n_workers, pool))
    }

    pub fn new_with_pool(n_workers: usize, pool: Arc<AlignedBouncePool>) -> Self {
        let nw = n_workers.clamp(1, 16);
        let queue = Arc::new((
            Mutex::new(NvmeQueueState {
                high_prio: VecDeque::new(),
                low_prio: VecDeque::new(),
                in_flight_high: 0,
                in_flight_low: 0,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let high_prio_active = Arc::new(AtomicUsize::new(0));
        let max_observed_in_flight_low = Arc::new(AtomicUsize::new(0));
        let mut workers = Vec::with_capacity(nw);
        for _ in 0..nw {
            let q = Arc::clone(&queue);
            let hp_active = Arc::clone(&high_prio_active);
            let max_low = Arc::clone(&max_observed_in_flight_low);
            workers.push(thread::spawn(move || {
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                pin_nvme_worker_to_ecores();

                'worker: loop {
                    let (mut job, is_high) = {
                        let (lk, cv) = &*q;
                        let mut g = lk.lock().unwrap();
                        loop {
                            if let Some(j) = g.high_prio.pop_front() {
                                g.in_flight_high += 1;
                                break (j, true);
                            }
                            // Strictly serialize speculative `low_prio` reads (`in_flight_low <= 1`)
                            // and NEVER collide with active `high_prio` reads, leaving >= `nw - 1`
                            // workers instantly ready for critical-path `high_prio` requests!
                            if g.in_flight_high == 0 && g.in_flight_low == 0 {
                                if let Some(j) = g.low_prio.pop_front() {
                                    g.in_flight_low += 1;
                                    max_low.fetch_max(g.in_flight_low, Ordering::Relaxed);
                                    break (j, false);
                                }
                            }
                            if g.shutdown && g.high_prio.is_empty() && g.low_prio.is_empty() {
                                return;
                            }
                            g = cv.wait(g).unwrap();
                        }
                    };

                    let mut res: Result<(), String> = Ok(());
                    let mut aborted_cancelled = false;

                    if is_high {
                        if Self::job_is_cancelled(&job) {
                            aborted_cancelled = true;
                        } else if job.done_bytes < job.bytes {
                            let rem = job.bytes - job.done_bytes;
                            res = unsafe {
                                job.file.pread_exact(
                                    job.offset + job.done_bytes as u64,
                                    job.dst.add(job.done_bytes),
                                    rem,
                                )
                            };
                            if res.is_ok() {
                                job.done_bytes = job.bytes;
                            }
                        }
                    } else {
                        // Chunked 4096B-aligned `2 MiB` loop for speculative `low_prio` reads:
                        // - Checks cancellation BEFORE every chunk (cuts wasted `pf_miss` NAND I/O ~75%!)
                        // - Upgrades immediately to monolithic read if promoted to `high_prio`
                        // - Preempts & re-queues remaining bytes if any critical-path `high_prio` arrives
                        while job.done_bytes < job.bytes {
                            if Self::job_is_cancelled(&job) {
                                aborted_cancelled = true;
                                break;
                            }
                            if job.completion.promoted_high.load(Ordering::Acquire) {
                                let rem = job.bytes - job.done_bytes;
                                res = unsafe {
                                    job.file.pread_exact(
                                        job.offset + job.done_bytes as u64,
                                        job.dst.add(job.done_bytes),
                                        rem,
                                    )
                                };
                                if res.is_ok() {
                                    job.done_bytes = job.bytes;
                                }
                                break;
                            }
                            if hp_active.load(Ordering::Acquire) > 0 {
                                let (lk, cv) = &*q;
                                let mut g = lk.lock().unwrap();
                                g.in_flight_low -= 1;
                                // Re-check promotion under queue lock to close the race with
                                // `promote_batch_to_high_prio`.
                                if job.completion.promoted_high.load(Ordering::Acquire)
                                    && !Self::job_is_cancelled(&job)
                                {
                                    g.high_prio.push_front(job);
                                    hp_active.fetch_add(1, Ordering::Release);
                                } else {
                                    g.low_prio.push_front(job);
                                }
                                cv.notify_all();
                                continue 'worker;
                            }
                            let chunk_len = (job.bytes - job.done_bytes).min(LOW_PRIO_CHUNK_BYTES);
                            match unsafe {
                                job.file.pread_exact(
                                    job.offset + job.done_bytes as u64,
                                    job.dst.add(job.done_bytes),
                                    chunk_len,
                                )
                            } {
                                Ok(()) => job.done_bytes += chunk_len,
                                Err(e) => {
                                    res = Err(e);
                                    break;
                                }
                            }
                        }
                    }

                    {
                        let mut bg = job.completion.state.lock().unwrap();
                        if let Err(err) = res {
                            bg.errors[job.item_idx] = Some(err);
                        }
                        bg.done[job.item_idx] = true;
                        if job.item_idx < 64 {
                            job.completion
                                .done_mask
                                .fetch_or(1u64 << job.item_idx, Ordering::Release);
                        }
                        if !aborted_cancelled && !Self::job_is_cancelled(&job) {
                            bg.ready_queue.push_back(job.item_idx);
                        }
                        bg.remaining -= 1;
                        job.completion
                            .remaining_atomic
                            .store(bg.remaining, Ordering::Release);
                        job.completion.cv.notify_all();
                    }

                    {
                        let (lk, cv) = &*q;
                        let mut g = lk.lock().unwrap();
                        if is_high {
                            g.in_flight_high -= 1;
                            hp_active.fetch_sub(1, Ordering::AcqRel);
                        } else {
                            g.in_flight_low -= 1;
                        }
                        if g.in_flight_high == 0
                            && g.in_flight_low == 0
                            && (!g.low_prio.is_empty() || g.shutdown)
                        {
                            cv.notify_all();
                        }
                    }
                }
            }));
        }
        Self {
            pool,
            layers: Vec::new(),
            secondary_sign1_layers: Vec::new(),
            queue,
            high_prio_active,
            max_observed_in_flight_low,
            workers,
        }
    }

    /// Maximum concurrent `low_prio` speculative reads ever observed in flight (invariant: `<= 1`).
    #[inline]
    pub fn max_observed_in_flight_low(&self) -> usize {
        self.max_observed_in_flight_low.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn pool(&self) -> &Arc<AlignedBouncePool> {
        &self.pool
    }

    /// Register a `.flact2` layer file for `O_DIRECT` reads (falling back to buffered `O_RDONLY`
    /// if the filesystem, such as `tmpfs`, rejects `O_DIRECT`).
    pub fn register_layer_file(&mut self, layer: usize, path: &Path) -> Result<LayerHeaderV2, String> {
        self.register_layer_file_with_options(layer, path, false)
    }

    pub fn register_layer_file_with_options(
        &mut self,
        layer: usize,
        path: &Path,
        strict_direct: bool,
    ) -> Result<LayerHeaderV2, String> {
        let (handle, header) = LayerFileHandle::open_v2(path, strict_direct)?;
        if handle.stride > self.pool.buf_bytes() {
            return Err(format!(
                "layer {layer} base2_stride ({}) exceeds bounce buffer size ({})",
                handle.stride,
                self.pool.buf_bytes()
            ));
        }
        if self.layers.len() <= layer {
            self.layers.resize_with(layer + 1, || None);
        }
        self.layers[layer] = Some(Arc::new(handle));
        Ok(header)
    }

    /// Register a `.flact1` (`FLCT0001`, `3,178,496 B`/expert) layer file for `O_DIRECT` cold reads.
    /// Replaces any previously registered `.flact2` handle for `layer`.
    pub fn register_layer_sign1_file(
        &mut self,
        layer: usize,
        path: &Path,
    ) -> Result<LayerHeaderV1, String> {
        self.register_layer_sign1_file_with_options(layer, path, false)
    }

    pub fn register_layer_sign1_file_with_options(
        &mut self,
        layer: usize,
        path: &Path,
        strict_direct: bool,
    ) -> Result<LayerHeaderV1, String> {
        let (handle, header) = LayerFileHandle::open_v1(path, strict_direct)?;
        if handle.stride > self.pool.buf_bytes() {
            return Err(format!(
                "layer {layer} sign1_stride ({}) exceeds bounce buffer size ({})",
                handle.stride,
                self.pool.buf_bytes()
            ));
        }
        if self.layers.len() <= layer {
            self.layers.resize_with(layer + 1, || None);
        }
        self.layers[layer] = Some(Arc::new(handle));
        Ok(header)
    }

    /// Register a secondary `.flact1` (`FLCT0001`, `3,178,496 B`/expert) layer file alongside an
    /// existing primary `.flact2` handle so hybrid rank-gated dispatch can stream non-sacred cold
    /// tail misses at 1-bit bandwidth while keeping sacred experts on `.flact2`.
    pub fn register_secondary_sign1_file(
        &mut self,
        layer: usize,
        path: &Path,
    ) -> Result<LayerHeaderV1, String> {
        self.register_secondary_sign1_file_with_options(layer, path, false)
    }

    pub fn register_secondary_sign1_file_with_options(
        &mut self,
        layer: usize,
        path: &Path,
        strict_direct: bool,
    ) -> Result<LayerHeaderV1, String> {
        let (handle, header) = LayerFileHandle::open_v1(path, strict_direct)?;
        if handle.stride > self.pool.buf_bytes() {
            return Err(format!(
                "layer {layer} secondary sign1_stride ({}) exceeds bounce buffer size ({})",
                handle.stride,
                self.pool.buf_bytes()
            ));
        }
        if self.secondary_sign1_layers.len() <= layer {
            self.secondary_sign1_layers.resize_with(layer + 1, || None);
        }
        self.secondary_sign1_layers[layer] = Some(Arc::new(handle));
        Ok(header)
    }

    #[inline]
    pub fn has_layer(&self, layer: usize) -> bool {
        self.layers.get(layer).is_some_and(Option::is_some)
    }

    #[inline]
    pub fn layer_num_experts(&self, layer: usize) -> Option<usize> {
        self.layers
            .get(layer)
            .and_then(|o| o.as_ref())
            .map(|h| h.num_experts)
    }

    #[inline]
    pub fn has_secondary_sign1_layer(&self, layer: usize) -> bool {
        self.secondary_sign1_layers
            .get(layer)
            .is_some_and(Option::is_some)
    }

    #[inline]
    pub fn layer_stride(&self, layer: usize) -> Option<usize> {
        self.layers
            .get(layer)
            .and_then(|o| o.as_ref())
            .map(|h| h.stride)
    }

    #[inline]
    pub fn secondary_sign1_layer_stride(&self, layer: usize) -> Option<usize> {
        self.secondary_sign1_layers
            .get(layer)
            .and_then(|o| o.as_ref())
            .map(|h| h.stride)
    }

    /// Promote an in-flight speculative `low_prio` prefetch batch to `high_prio` once it matches
    /// the current layer's critical-path `ssd_list`:
    /// - Marks `promoted_high = true` so any worker mid-chunk finishes the remaining bytes in one
    ///   monolithic read without yielding to other `high_prio` reads.
    /// - Moves any still-queued, non-cancelled jobs belonging to `batch` from `low_prio` to the
    ///   FRONT of `high_prio` (preserving relative order) and wakes idle workers immediately.
    pub fn promote_batch_to_high_prio(&self, batch: &ColdReadBatch) -> usize {
        let (lk, cv) = &*self.queue;
        let mut g = lk.lock().unwrap();
        batch.completion.promoted_high.store(true, Ordering::Release);
        let mut promoted: Vec<NvmeReadJob> = Vec::new();
        let mut kept_low: VecDeque<NvmeReadJob> = VecDeque::with_capacity(g.low_prio.len());
        while let Some(job) = g.low_prio.pop_front() {
            if Arc::ptr_eq(&job.completion, &batch.completion) && !Self::job_is_cancelled(&job) {
                promoted.push(job);
            } else {
                kept_low.push_back(job);
            }
        }
        g.low_prio = kept_low;
        let count = promoted.len();
        if count > 0 {
            for job in promoted.into_iter().rev() {
                g.high_prio.push_front(job);
            }
            self.high_prio_active.fetch_add(count, Ordering::Release);
            cv.notify_all();
        }
        count
    }

    #[inline]
    pub fn is_layer_sign1(&self, layer: usize) -> bool {
        self.layers
            .get(layer)
            .and_then(|o| o.as_ref())
            .is_some_and(|h| h.format == ColdRecordFormat::Sign1)
    }

    #[inline]
    pub fn is_layer_direct_io(&self, layer: usize) -> bool {
        self.layers
            .get(layer)
            .and_then(|o| o.as_ref())
            .is_some_and(|h| h.direct_io)
    }

    /// Submit async `O_DIRECT` reads (`3,178,496 B` for `.flact1` or `6,324,224 B` for `.flact2`)
    /// for all `exp_ids` in `layer`. Returns immediately for 100% overlap with GPU + CPU compute.
    pub fn submit_cold_reads(&self, layer: usize, exp_ids: &[usize]) -> Result<ColdReadBatch, String> {
        let handle = self
            .layers
            .get(layer)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| format!("NVMe layer {layer} is not registered"))?;

        let n = exp_ids.len();
        if n > self.pool.capacity() {
            return Err(format!(
                "cold read batch ({n}) exceeds bounce pool capacity ({})",
                self.pool.capacity()
            ));
        }

        let num_experts = handle.num_experts;
        let stride = handle.stride;
        let data_off = handle.data_off;
        for &eid in exp_ids {
            if eid >= num_experts {
                return Err(format!(
                    "expert id {eid} out of range for layer {layer} (num_experts={num_experts})"
                ));
            }
        }

        let mut slots = Vec::with_capacity(n);
        for _ in 0..n {
            slots.push(self.pool.acquire_slot());
        }

        let completion = Arc::new(BatchCompletion {
            state: Mutex::new(BatchState {
                done: vec![false; n],
                errors: vec![None; n],
                ready_queue: VecDeque::with_capacity(n),
                remaining: n,
            }),
            cv: Condvar::new(),
            remaining_atomic: AtomicUsize::new(n),
            done_mask: AtomicU64::new(0),
            cancelled: AtomicBool::new(false),
            cancelled_mask: AtomicU64::new(0),
            promoted_high: AtomicBool::new(true),
        });

        if n > 0 {
            let (lk, cv) = &*self.queue;
            let mut g = lk.lock().unwrap();
            for (i, &eid) in exp_ids.iter().enumerate() {
                let offset = data_off + (eid as u64) * (stride as u64);
                g.high_prio.push_back(NvmeReadJob {
                    file: Arc::clone(handle),
                    offset,
                    bytes: stride,
                    done_bytes: 0,
                    dst: self.pool.slot_mut_ptr(slots[i]),
                    item_idx: i,
                    completion: Arc::clone(&completion),
                });
            }
            self.high_prio_active.fetch_add(n, Ordering::Release);
            cv.notify_all();
        }

        Ok(ColdReadBatch {
            layer,
            format: handle.format,
            item_formats: vec![handle.format; n],
            exp_ids: exp_ids.to_vec(),
            slots,
            item_read_bytes: vec![stride; n],
            hidden: handle.hidden,
            inter: handle.inter,
            pool: Arc::clone(&self.pool),
            completion,
        })
    }

    /// Non-blocking variant of `submit_cold_reads` for speculative cross-layer prefetch:
    /// acquires up to `exp_ids.len()` bounce slots via `try_acquire_slot_with_headroom` so at
    /// least `min_free_headroom` slots ALWAYS remain free for critical-path reads (never blocks
    /// and never deadlocks). Returns `Ok(None)` if no slots are available above headroom.
    pub fn try_submit_cold_reads(
        &self,
        layer: usize,
        exp_ids: &[usize],
        min_free_headroom: usize,
    ) -> Result<Option<ColdReadBatch>, String> {
        let handle = self
            .layers
            .get(layer)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| format!("NVMe layer {layer} is not registered"))?;

        if exp_ids.is_empty() {
            return Ok(None);
        }

        let num_experts = handle.num_experts;
        let stride = handle.stride;
        let data_off = handle.data_off;
        for &eid in exp_ids {
            if eid >= num_experts {
                return Err(format!(
                    "expert id {eid} out of range for layer {layer} (num_experts={num_experts})"
                ));
            }
        }

        let mut slots = Vec::with_capacity(exp_ids.len());
        let mut acquired_ids = Vec::with_capacity(exp_ids.len());
        for &eid in exp_ids {
            let Some(slot) = self.pool.try_acquire_slot_with_headroom(min_free_headroom) else {
                break;
            };
            slots.push(slot);
            acquired_ids.push(eid);
        }

        let n = slots.len();
        if n == 0 {
            return Ok(None);
        }

        let completion = Arc::new(BatchCompletion {
            state: Mutex::new(BatchState {
                done: vec![false; n],
                errors: vec![None; n],
                ready_queue: VecDeque::with_capacity(n),
                remaining: n,
            }),
            cv: Condvar::new(),
            remaining_atomic: AtomicUsize::new(n),
            done_mask: AtomicU64::new(0),
            cancelled: AtomicBool::new(false),
            cancelled_mask: AtomicU64::new(0),
            promoted_high: AtomicBool::new(false),
        });

        {
            let (lk, cv) = &*self.queue;
            let mut g = lk.lock().unwrap();
            for (i, &eid) in acquired_ids.iter().enumerate() {
                let offset = data_off + (eid as u64) * (stride as u64);
                g.low_prio.push_back(NvmeReadJob {
                    file: Arc::clone(handle),
                    offset,
                    bytes: stride,
                    done_bytes: 0,
                    dst: self.pool.slot_mut_ptr(slots[i]),
                    item_idx: i,
                    completion: Arc::clone(&completion),
                });
            }
            if g.in_flight_high == 0 && g.in_flight_low == 0 {
                cv.notify_one();
            }
        }

        Ok(Some(ColdReadBatch {
            layer,
            format: handle.format,
            item_formats: vec![handle.format; n],
            exp_ids: acquired_ids,
            slots,
            item_read_bytes: vec![stride; n],
            hidden: handle.hidden,
            inter: handle.inter,
            pool: Arc::clone(&self.pool),
            completion,
        }))
    }

    /// Non-blocking dual-format variant of `submit_cold_reads_dual` for speculative cross-layer
    /// prefetch: pushes `low_prio` jobs choosing `secondary_sign1_layers[layer]` (`.flact1`,
    /// `3.03 MiB`) when `prefer_sign1 == true` and registered, otherwise `layers[layer]`.
    /// Respects `min_free_headroom` on `AlignedBouncePool` (never blocks or starves critical reads).
    pub fn try_submit_cold_reads_dual(
        &self,
        layer: usize,
        requests: &[(usize, bool)],
        min_free_headroom: usize,
    ) -> Result<Option<ColdReadBatch>, String> {
        let primary = self
            .layers
            .get(layer)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| format!("NVMe layer {layer} is not registered"))?;
        let secondary = self
            .secondary_sign1_layers
            .get(layer)
            .and_then(|o| o.as_ref());

        if requests.is_empty() {
            return Ok(None);
        }

        let mut req_handles: Vec<&Arc<LayerFileHandle>> = Vec::with_capacity(requests.len());
        for &(eid, prefer_sign1) in requests {
            let h = if prefer_sign1 {
                secondary.unwrap_or(primary)
            } else {
                primary
            };
            if h.hidden != primary.hidden || h.inter != primary.inter {
                return Err(format!(
                    "layer {layer} secondary .flact1 geometry ({}x{}) mismatches primary ({}x{})",
                    h.hidden, h.inter, primary.hidden, primary.inter
                ));
            }
            if eid >= h.num_experts {
                return Err(format!(
                    "expert id {eid} out of range for layer {layer} (num_experts={})",
                    h.num_experts
                ));
            }
            req_handles.push(h);
        }

        let mut slots = Vec::with_capacity(requests.len());
        let mut exp_ids = Vec::with_capacity(requests.len());
        let mut item_formats = Vec::with_capacity(requests.len());
        let mut item_read_bytes = Vec::with_capacity(requests.len());
        let mut acquired_handles: Vec<&Arc<LayerFileHandle>> = Vec::with_capacity(requests.len());
        let mut all_sign1 = true;

        for (i, &(eid, _)) in requests.iter().enumerate() {
            let Some(slot) = self.pool.try_acquire_slot_with_headroom(min_free_headroom) else {
                break;
            };
            let h = req_handles[i];
            if h.format != ColdRecordFormat::Sign1 {
                all_sign1 = false;
            }
            slots.push(slot);
            exp_ids.push(eid);
            item_formats.push(h.format);
            item_read_bytes.push(h.stride);
            acquired_handles.push(h);
        }

        let n = slots.len();
        if n == 0 {
            return Ok(None);
        }

        let completion = Arc::new(BatchCompletion {
            state: Mutex::new(BatchState {
                done: vec![false; n],
                errors: vec![None; n],
                ready_queue: VecDeque::with_capacity(n),
                remaining: n,
            }),
            cv: Condvar::new(),
            remaining_atomic: AtomicUsize::new(n),
            done_mask: AtomicU64::new(0),
            cancelled: AtomicBool::new(false),
            cancelled_mask: AtomicU64::new(0),
            promoted_high: AtomicBool::new(false),
        });

        {
            let (lk, cv) = &*self.queue;
            let mut g = lk.lock().unwrap();
            for i in 0..n {
                let h = acquired_handles[i];
                let eid = exp_ids[i];
                let offset = h.data_off + (eid as u64) * (h.stride as u64);
                g.low_prio.push_back(NvmeReadJob {
                    file: Arc::clone(h),
                    offset,
                    bytes: h.stride,
                    done_bytes: 0,
                    dst: self.pool.slot_mut_ptr(slots[i]),
                    item_idx: i,
                    completion: Arc::clone(&completion),
                });
            }
            if g.in_flight_high == 0 && g.in_flight_low == 0 {
                cv.notify_one();
            }
        }

        let batch_format = if all_sign1 {
            ColdRecordFormat::Sign1
        } else {
            primary.format
        };

        Ok(Some(ColdReadBatch {
            layer,
            format: batch_format,
            item_formats,
            exp_ids,
            slots,
            item_read_bytes,
            hidden: primary.hidden,
            inter: primary.inter,
            pool: Arc::clone(&self.pool),
            completion,
        }))
    }

    /// Submit a mixed/dual-format async `O_DIRECT` batch where each `(exp_id, prefer_sign1)` item
    /// reads from `layer`'s secondary `.flact1` handle when `prefer_sign1 == true` and a secondary
    /// `.flact1` file is registered, otherwise reading from the primary handle (`.flact2` or `.flact1`).
    pub fn submit_cold_reads_dual(
        &self,
        layer: usize,
        requests: &[(usize, bool)],
    ) -> Result<ColdReadBatch, String> {
        let primary = self
            .layers
            .get(layer)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| format!("NVMe layer {layer} is not registered"))?;
        let secondary = self
            .secondary_sign1_layers
            .get(layer)
            .and_then(|o| o.as_ref());

        let n = requests.len();
        if n > self.pool.capacity() {
            return Err(format!(
                "cold read batch ({n}) exceeds bounce pool capacity ({})",
                self.pool.capacity()
            ));
        }

        let mut exp_ids = Vec::with_capacity(n);
        let mut item_formats = Vec::with_capacity(n);
        let mut item_read_bytes = Vec::with_capacity(n);
        let mut handles: Vec<&Arc<LayerFileHandle>> = Vec::with_capacity(n);
        let mut all_sign1 = n > 0;

        for &(eid, prefer_sign1) in requests {
            let h = if prefer_sign1 {
                secondary.unwrap_or(primary)
            } else {
                primary
            };
            if h.hidden != primary.hidden || h.inter != primary.inter {
                return Err(format!(
                    "layer {layer} secondary .flact1 geometry ({}x{}) mismatches primary ({}x{})",
                    h.hidden, h.inter, primary.hidden, primary.inter
                ));
            }
            if eid >= h.num_experts {
                return Err(format!(
                    "expert id {eid} out of range for layer {layer} (num_experts={})",
                    h.num_experts
                ));
            }
            if h.format != ColdRecordFormat::Sign1 {
                all_sign1 = false;
            }
            exp_ids.push(eid);
            item_formats.push(h.format);
            item_read_bytes.push(h.stride);
            handles.push(h);
        }

        let mut slots = Vec::with_capacity(n);
        for _ in 0..n {
            slots.push(self.pool.acquire_slot());
        }

        let completion = Arc::new(BatchCompletion {
            state: Mutex::new(BatchState {
                done: vec![false; n],
                errors: vec![None; n],
                ready_queue: VecDeque::with_capacity(n),
                remaining: n,
            }),
            cv: Condvar::new(),
            remaining_atomic: AtomicUsize::new(n),
            done_mask: AtomicU64::new(0),
            cancelled: AtomicBool::new(false),
            cancelled_mask: AtomicU64::new(0),
            promoted_high: AtomicBool::new(true),
        });

        if n > 0 {
            let (lk, cv) = &*self.queue;
            let mut g = lk.lock().unwrap();
            for i in 0..n {
                let h = handles[i];
                let eid = exp_ids[i];
                let offset = h.data_off + (eid as u64) * (h.stride as u64);
                g.high_prio.push_back(NvmeReadJob {
                    file: Arc::clone(h),
                    offset,
                    bytes: h.stride,
                    done_bytes: 0,
                    dst: self.pool.slot_mut_ptr(slots[i]),
                    item_idx: i,
                    completion: Arc::clone(&completion),
                });
            }
            self.high_prio_active.fetch_add(n, Ordering::Release);
            cv.notify_all();
        }

        let batch_format = if all_sign1 {
            ColdRecordFormat::Sign1
        } else {
            primary.format
        };

        Ok(ColdReadBatch {
            layer,
            format: batch_format,
            item_formats,
            exp_ids,
            slots,
            item_read_bytes,
            hidden: primary.hidden,
            inter: primary.inter,
            pool: Arc::clone(&self.pool),
            completion,
        })
    }

    /// Block until item `idx` in `batch` finishes its NVMe `pread`, then borrow its aligned buffer.
    pub fn wait_and_get_buf<'a>(
        &self,
        batch: &'a ColdReadBatch,
        idx: usize,
    ) -> Result<&'a [u8], String> {
        if idx >= batch.len() {
            return Err(format!("cold batch index {idx} out of bounds ({})", batch.len()));
        }
        let mut g = batch.completion.state.lock().unwrap();
        while !g.done[idx] {
            g = batch.completion.cv.wait(g).unwrap();
        }
        if let Some(ref err) = g.errors[idx] {
            return Err(err.clone());
        }
        if batch.is_item_cancelled(idx) {
            return Err(format!("cold batch index {idx} was cancelled"));
        }
        drop(g);
        Ok(batch
            .pool
            .slot_slice(batch.slots[idx], batch.item_read_bytes[idx]))
    }

    /// Block until the *next* completed cold expert in `batch` is ready, yielding
    /// `(item_idx, expert_id, aligned_slice)` so CPU compute begins immediately while
    /// remaining NVMe reads continue in flight. Returns `None` once all items have been yielded.
    pub fn wait_next_ready<'a>(
        &self,
        batch: &'a ColdReadBatch,
    ) -> Option<Result<(usize, usize, &'a [u8]), String>> {
        let mut g = batch.completion.state.lock().unwrap();
        loop {
            if let Some(idx) = g.ready_queue.pop_front() {
                if let Some(ref err) = g.errors[idx] {
                    return Some(Err(err.clone()));
                }
                let eid = batch.exp_ids[idx];
                let slot = batch.slots[idx];
                let bytes = batch.item_read_bytes[idx];
                drop(g);
                return Some(Ok((idx, eid, batch.pool.slot_slice(slot, bytes))));
            }
            if g.remaining == 0 {
                return None;
            }
            g = batch.completion.cv.wait(g).unwrap();
        }
    }

    /// Block until at least one cold expert in `batch` finishes, then drain **ALL** currently
    /// completed items into `out` as `(item_idx, expert_id)` in a single lock acquisition.
    ///
    /// This eliminates per-expert SpinPool barriers and per-expert `local_y` reductions while still
    /// overlapping CPU compute with remaining in-flight NVMe reads!
    /// Returns `Ok(false)` once all items in `batch` have been drained.
    pub fn drain_ready_indices(
        &self,
        batch: &ColdReadBatch,
        out: &mut Vec<(usize, usize)>,
    ) -> Result<bool, String> {
        out.clear();
        let mut g = batch.completion.state.lock().unwrap();
        loop {
            if !g.ready_queue.is_empty() {
                while let Some(idx) = g.ready_queue.pop_front() {
                    if let Some(ref err) = g.errors[idx] {
                        return Err(err.clone());
                    }
                    out.push((idx, batch.exp_ids[idx]));
                }
                return Ok(true);
            }
            if g.remaining == 0 {
                return Ok(false);
            }
            g = batch.completion.cv.wait(g).unwrap();
        }
    }

    /// Non-blocking variant of `drain_ready_indices`: immediately moves ALL currently completed,
    /// non-cancelled items in `batch` into `out` as `(item_idx, expert_id)` without blocking.
    /// Returns the number of ready items drained.
    #[inline]
    pub fn try_drain_ready_indices(
        &self,
        batch: &ColdReadBatch,
        out: &mut Vec<(usize, usize)>,
    ) -> Result<usize, String> {
        batch.try_drain_ready(out)
    }

    /// Non-blocking variant of `drain_ready_subset`: immediately moves ALL currently completed
    /// items listed in `pending_indices` into `out` as `(item_idx, expert_id)` without blocking.
    /// Returns the number of ready items drained.
    pub fn try_drain_ready_subset(
        &self,
        batch: &ColdReadBatch,
        pending_indices: &mut Vec<usize>,
        out: &mut Vec<(usize, usize)>,
    ) -> Result<usize, String> {
        out.clear();
        if pending_indices.is_empty() {
            return Ok(0);
        }
        let g = batch.completion.state.lock().unwrap();
        let mut i = 0;
        while i < pending_indices.len() {
            let idx = pending_indices[i];
            if idx >= batch.len() {
                return Err(format!(
                    "cold batch subset index {idx} out of bounds ({})",
                    batch.len()
                ));
            }
            if g.done[idx] {
                pending_indices.remove(i);
                if let Some(ref err) = g.errors[idx] {
                    return Err(err.clone());
                }
                if batch.is_item_cancelled(idx) {
                    return Err(format!("cold batch subset index {idx} was cancelled"));
                }
                out.push((idx, batch.exp_ids[idx]));
            } else {
                i += 1;
            }
        }
        Ok(out.len())
    }

    /// Block until at least one item listed in `pending_indices` finishes its NVMe `pread`, then
    /// move ALL currently completed items from `pending_indices` into `out` as `(item_idx, expert_id)`
    /// in a single lock acquisition — without waiting on any unrequested items in `batch`.
    /// Returns `Ok(false)` once `pending_indices` is empty.
    pub fn drain_ready_subset(
        &self,
        batch: &ColdReadBatch,
        pending_indices: &mut Vec<usize>,
        out: &mut Vec<(usize, usize)>,
    ) -> Result<bool, String> {
        out.clear();
        if pending_indices.is_empty() {
            return Ok(false);
        }
        let mut g = batch.completion.state.lock().unwrap();
        loop {
            let mut i = 0;
            while i < pending_indices.len() {
                let idx = pending_indices[i];
                if idx >= batch.len() {
                    return Err(format!(
                        "cold batch subset index {idx} out of bounds ({})",
                        batch.len()
                    ));
                }
                if g.done[idx] {
                    pending_indices.remove(i);
                    if let Some(ref err) = g.errors[idx] {
                        return Err(err.clone());
                    }
                    if batch.is_item_cancelled(idx) {
                        return Err(format!("cold batch subset index {idx} was cancelled"));
                    }
                    out.push((idx, batch.exp_ids[idx]));
                } else {
                    i += 1;
                }
            }
            if !out.is_empty() {
                return Ok(true);
            }
            if pending_indices.is_empty() {
                return Ok(false);
            }
            g = batch.completion.cv.wait(g).unwrap();
        }
    }
}

impl Drop for NvmeColdReader {
    fn drop(&mut self) {
        {
            let (lk, cv) = &*self.queue;
            let mut g = lk.lock().unwrap();
            g.shutdown = true;
            cv.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

// =========================================================================
// 3. Production CPU AVX-VNNI Masked B=1..=4 MoE Engine
// =========================================================================

#[repr(align(64))]
struct AlignedAtomic(AtomicUsize);

#[repr(align(64))]
struct AlignedAtomicU32(AtomicU32);

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod linux_sys {
    use std::ffi::{c_long, c_void};
    use std::ptr;
    use std::sync::atomic::AtomicU32;

    const SYS_FUTEX: c_long = 202;
    const SYS_SCHED_SETAFFINITY: c_long = 203;
    const FUTEX_WAIT_PRIVATE: i32 = 128;
    const FUTEX_WAKE_PRIVATE: i32 = 129;

    extern "C" {
        fn syscall(num: c_long, ...) -> c_long;
    }

    #[inline(always)]
    pub fn futex_wait(addr: &AtomicU32, expected: u32) {
        unsafe {
            let _ = syscall(
                SYS_FUTEX,
                addr as *const AtomicU32,
                FUTEX_WAIT_PRIVATE,
                expected,
                ptr::null::<c_void>(),
                ptr::null::<c_void>(),
                0i32,
            );
        }
    }

    #[inline(always)]
    pub fn futex_wake(addr: &AtomicU32, count: i32) {
        unsafe {
            let _ = syscall(
                SYS_FUTEX,
                addr as *const AtomicU32,
                FUTEX_WAKE_PRIVATE,
                count,
                ptr::null::<c_void>(),
                ptr::null::<c_void>(),
                0i32,
            );
        }
    }

    pub fn set_thread_affinity_mask(cpus: &[usize]) -> bool {
        if cpus.is_empty() {
            return false;
        }
        let mut mask = [0u64; 16]; // 1024-CPU cpu_set_t
        let mut any = false;
        for &cpu in cpus {
            if cpu < 1024 {
                mask[cpu / 64] |= 1u64 << (cpu % 64);
                any = true;
            }
        }
        if !any {
            return false;
        }
        let rc = unsafe {
            syscall(
                SYS_SCHED_SETAFFINITY,
                0i32,
                std::mem::size_of_val(&mask),
                mask.as_ptr(),
            )
        };
        rc == 0
    }

    #[inline]
    pub fn set_thread_affinity_cpu(cpu: usize) -> bool {
        set_thread_affinity_mask(&[cpu])
    }
}

/// Detect fast P-core logical CPUs on Linux (e.g. Intel hybrid Raptor Lake `i7-13620H` CPUs `0..11`
/// vs E-cores `12..15`), ordered physical-core-first (`[0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11]`)
/// so `6` threads hit `6` distinct physical P-cores and `12` threads use all `12` P-core hardware
/// threads. Returns an empty `Vec` on non-Linux or when sysfs cpufreq metadata is unavailable.
pub fn detect_pcore_cpus() -> Vec<usize> {
    cached_pcore_cpus().to_vec()
}

fn cached_pcore_cpus() -> &'static [usize] {
    static PCORES: OnceLock<Vec<usize>> = OnceLock::new();
    PCORES.get_or_init(detect_pcore_cpus_uncached).as_slice()
}

#[cfg(target_os = "linux")]
fn detect_pcore_cpus_uncached() -> Vec<usize> {
    let mut infos: Vec<(usize, u64, usize, usize)> = Vec::new();
    let mut global_max = 0u64;

    for cpu in 0..64usize {
        let freq_path = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq");
        let Ok(freq_str) = std::fs::read_to_string(&freq_path) else {
            continue;
        };
        let Ok(freq) = freq_str.trim().parse::<u64>() else {
            continue;
        };
        if freq == 0 {
            continue;
        }
        global_max = global_max.max(freq);

        let core_id = std::fs::read_to_string(format!(
            "/sys/devices/system/cpu/cpu{cpu}/topology/core_id"
        ))
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(cpu);

        let pkg_id = std::fs::read_to_string(format!(
            "/sys/devices/system/cpu/cpu{cpu}/topology/physical_package_id"
        ))
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(0);

        infos.push((cpu, freq, pkg_id, core_id));
    }

    if infos.is_empty() || global_max == 0 {
        return Vec::new();
    }

    // Group all P-core CPUs (within 95% of global_max) by (pkg_id, core_id) preserving first-CPU order.
    let mut groups: Vec<((usize, usize), Vec<usize>)> = Vec::new();
    for (cpu, freq, pkg_id, core_id) in infos {
        if freq.saturating_mul(100) < global_max.saturating_mul(95) {
            continue;
        }
        let key = (pkg_id, core_id);
        if let Some((_, list)) = groups.iter_mut().find(|(k, _)| *k == key) {
            list.push(cpu);
        } else {
            groups.push((key, vec![cpu]));
        }
    }

    // Interleave SMT siblings round-robin so physical cores come first:
    // e.g. (0,1), (2,3), (4,5), (6,7), (8,9), (10,11) -> [0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11].
    let max_sibs = groups.iter().map(|(_, v)| v.len()).max().unwrap_or(0);
    let mut ordered = Vec::with_capacity(groups.iter().map(|(_, v)| v.len()).sum());
    for sib in 0..max_sibs {
        for (_, cpus) in &groups {
            if let Some(&c) = cpus.get(sib) {
                ordered.push(c);
            }
        }
    }
    ordered
}

#[cfg(not(target_os = "linux"))]
fn detect_pcore_cpus_uncached() -> Vec<usize> {
    Vec::new()
}

/// Detect slower E-core logical CPUs on hybrid Linux CPUs (CPUs whose
/// `cpuinfo_max_freq * 100 < global_max * 95`, e.g. CPUs `12..15` on Intel `i7-13620H`).
/// Returns an empty `Vec` on non-Linux, non-hybrid CPUs, or when sysfs cpufreq metadata is unavailable.
pub fn detect_ecore_cpus() -> Vec<usize> {
    cached_ecore_cpus().to_vec()
}

fn cached_ecore_cpus() -> &'static [usize] {
    static ECORES: OnceLock<Vec<usize>> = OnceLock::new();
    ECORES.get_or_init(detect_ecore_cpus_uncached).as_slice()
}

#[cfg(target_os = "linux")]
fn detect_ecore_cpus_uncached() -> Vec<usize> {
    let mut infos: Vec<(usize, u64)> = Vec::new();
    let mut global_max = 0u64;

    for cpu in 0..64usize {
        let freq_path = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq");
        let Ok(freq_str) = std::fs::read_to_string(&freq_path) else {
            continue;
        };
        let Ok(freq) = freq_str.trim().parse::<u64>() else {
            continue;
        };
        if freq == 0 {
            continue;
        }
        global_max = global_max.max(freq);
        infos.push((cpu, freq));
    }

    if infos.is_empty() || global_max == 0 {
        return Vec::new();
    }

    infos
        .into_iter()
        .filter(|&(_, freq)| freq.saturating_mul(100) < global_max.saturating_mul(95))
        .map(|(cpu, _)| cpu)
        .collect()
}

#[cfg(not(target_os = "linux"))]
fn detect_ecore_cpus_uncached() -> Vec<usize> {
    Vec::new()
}

#[inline]
fn affinity_disabled() -> bool {
    std::env::var_os("FLACT_NO_AFFINITY").is_some()
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[inline]
fn affinity_mode_is_mask() -> bool {
    std::env::var("FLACT_AFFINITY_MODE")
        .map(|v| v.eq_ignore_ascii_case("mask"))
        .unwrap_or(false)
}

/// Pin the calling thread (`tid = 0`) to detected Linux P-cores:
/// - Default (`"pin"` mode): 1-to-1 pin to `pcores[0]` so `tid = 0` owns physical core 0 while
///   workers `1..nt` own `pcores[1..nt]` with zero collision.
/// - `FLACT_AFFINITY_MODE=mask`: pin to the full P-core CPU mask.
/// Respects `FLACT_NO_AFFINITY` and gracefully no-ops on non-Linux or when sysfs is unavailable.
pub fn pin_calling_thread_to_pcores() {
    if affinity_disabled() {
        return;
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let pcores = cached_pcore_cpus();
        if !pcores.is_empty() {
            if affinity_mode_is_mask() {
                let _ = linux_sys::set_thread_affinity_mask(pcores);
            } else {
                let _ = linux_sys::set_thread_affinity_cpu(pcores[0]);
            }
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn pin_nvme_worker_to_ecores() {
    if affinity_disabled() {
        return;
    }
    let ecores = cached_ecore_cpus();
    if !ecores.is_empty() {
        let _ = linux_sys::set_thread_affinity_mask(ecores);
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn pin_worker_thread_to_pcore(wid: usize) {
    if affinity_disabled() {
        return;
    }
    let pcores = cached_pcore_cpus();
    if pcores.is_empty() {
        return;
    }
    if affinity_mode_is_mask() {
        let _ = linux_sys::set_thread_affinity_mask(pcores);
        return;
    }
    // Default ("pin"): 1-to-1 physical-core-first pinning (`pcores[wid]`) when `wid < pcores.len()`,
    // keeping `tid = 0` on `pcores[0]` and workers `1..nt` on `pcores[1..nt]` with zero collision.
    // For overflow workers `wid >= pcores.len()`, use E-cores if present (unless explicit
    // `FLACT_AFFINITY_MODE=pin` wraps onto P-cores), else fall back to the P-core mask.
    let explicit_pin = std::env::var("FLACT_AFFINITY_MODE")
        .map(|v| v.eq_ignore_ascii_case("pin"))
        .unwrap_or(false);
    if wid < pcores.len() {
        let _ = linux_sys::set_thread_affinity_cpu(pcores[wid]);
    } else if explicit_pin {
        let _ = linux_sys::set_thread_affinity_cpu(pcores[wid % pcores.len()]);
    } else {
        let ecores = cached_ecore_cpus();
        let e_idx = wid - pcores.len();
        if e_idx < ecores.len() {
            let _ = linux_sys::set_thread_affinity_cpu(ecores[e_idx]);
        } else {
            let _ = linux_sys::set_thread_affinity_mask(pcores);
        }
    }
}

#[inline(always)]
fn pool_spin_limit() -> u32 {
    static LIMIT: OnceLock<u32> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("FLACT_SPIN_ITERS")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            // Keep P-core workers spinning across inter-pass gaps (~150-250 us) to avoid futex
            // wake jitter while cutting idle power/thermal burn during longer NVMe cold waits.
            .unwrap_or(50_000)
    })
}

struct SpinJob {
    func: fn(usize, usize, *const ()),
    ctx: *const (),
    nt: usize,
}

struct SpinPoolInner {
    w_epoch: [AlignedAtomicU32; MAX_SPIN_THREADS],
    sleep_epoch: AlignedAtomicU32,
    n_sleeping: AlignedAtomicU32,
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    wait_mu: Mutex<()>,
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    wait_cv: Condvar,
    done: AlignedAtomic,
    job: AtomicPtr<SpinJob>,
    shutdown: AtomicBool,
}

/// Race-free persistent spin + Linux futex thread pool with automatic P-core affinity.
/// Uses cache-line-aligned per-worker epochs (`w_epoch[MAX_SPIN_THREADS]`) for zero-contention
/// spinning and a single shared `sleep_epoch` + `n_sleeping` futex word so all parked workers
/// wake in ONE `FUTEX_WAKE_PRIVATE(i32::MAX)` syscall (zero timer slack, zero idle CPU burn).
pub struct CpuSpinPool {
    inner: Arc<SpinPoolInner>,
    max_threads: usize,
    run_lock: Mutex<()>,
    workers: Vec<JoinHandle<()>>,
}

impl CpuSpinPool {
    pub fn new(max_threads: usize) -> Self {
        let mt = max_threads.clamp(1, MAX_SPIN_THREADS);
        // Keep the caller (tid=0) on P-cores so hybrid E-cores never stall the barrier.
        pin_calling_thread_to_pcores();

        let spin_limit = pool_spin_limit();
        let inner = Arc::new(SpinPoolInner {
            w_epoch: std::array::from_fn(|_| AlignedAtomicU32(AtomicU32::new(0))),
            sleep_epoch: AlignedAtomicU32(AtomicU32::new(0)),
            n_sleeping: AlignedAtomicU32(AtomicU32::new(0)),
            #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
            wait_mu: Mutex::new(()),
            #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
            wait_cv: Condvar::new(),
            done: AlignedAtomic(AtomicUsize::new(0)),
            job: AtomicPtr::new(ptr::null_mut()),
            shutdown: AtomicBool::new(false),
        });
        let mut workers = Vec::with_capacity(mt.saturating_sub(1));
        for wid in 1..mt {
            let st = Arc::clone(&inner);
            workers.push(thread::spawn(move || {
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                pin_worker_thread_to_pcore(wid);

                let mut seen = 0u32;
                loop {
                    let mut cur = st.w_epoch[wid].0.load(Ordering::Acquire);
                    let mut sp = 0u32;
                    while cur == seen {
                        if sp < spin_limit {
                            std::hint::spin_loop();
                            sp += 1;
                            cur = st.w_epoch[wid].0.load(Ordering::Acquire);
                            continue;
                        }
                        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                        {
                            // Dekker SeqCst protocol with shared sleep_epoch:
                            //   (W1) read sleep_epoch (Acquire)
                            //   (W2) n_sleeping += 1 (SeqCst)
                            //   (W3) re-check w_epoch[wid] (SeqCst)
                            //   (W4) if still equal, futex_wait(&sleep_epoch, se)
                            // Guarantees zero lost wakeups across all interleavings.
                            let se = st.sleep_epoch.0.load(Ordering::Acquire);
                            st.n_sleeping.0.fetch_add(1, Ordering::SeqCst);
                            cur = st.w_epoch[wid].0.load(Ordering::SeqCst);
                            if cur == seen {
                                linux_sys::futex_wait(&st.sleep_epoch.0, se);
                                cur = st.w_epoch[wid].0.load(Ordering::Acquire);
                            }
                            st.n_sleeping.0.fetch_sub(1, Ordering::Relaxed);
                        }
                        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
                        {
                            let mut g = st.wait_mu.lock().unwrap();
                            st.n_sleeping.0.fetch_add(1, Ordering::SeqCst);
                            cur = st.w_epoch[wid].0.load(Ordering::SeqCst);
                            while cur == seen {
                                g = st.wait_cv.wait(g).unwrap();
                                cur = st.w_epoch[wid].0.load(Ordering::Acquire);
                            }
                            st.n_sleeping.0.fetch_sub(1, Ordering::Relaxed);
                            drop(g);
                        }
                    }
                    seen = cur;
                    if st.shutdown.load(Ordering::Acquire) {
                        return;
                    }
                    let jp = st.job.load(Ordering::Acquire);
                    if !jp.is_null() {
                        let j = unsafe { &*jp };
                        (j.func)(wid, j.nt, j.ctx);
                    }
                    st.done.0.fetch_add(1, Ordering::Release);
                }
            }));
        }
        Self {
            inner,
            max_threads: mt,
            run_lock: Mutex::new(()),
            workers,
        }
    }

    #[inline(always)]
    pub fn max_threads(&self) -> usize {
        self.max_threads
    }

    #[inline(always)]
    fn wake_workers(&self, count: usize) {
        // First publish all epoch increments so any spinning workers start immediately.
        for wid in 1..count {
            self.inner.w_epoch[wid].0.fetch_add(1, Ordering::SeqCst);
        }
        // Issue ONE single wake syscall if any worker has parked on sleep_epoch.
        if self.inner.n_sleeping.0.load(Ordering::SeqCst) != 0 {
            self.inner.sleep_epoch.0.fetch_add(1, Ordering::SeqCst);
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            linux_sys::futex_wake(&self.inner.sleep_epoch.0, i32::MAX);
            #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
            {
                let _g = self.inner.wait_mu.lock().unwrap();
                self.inner.wait_cv.notify_all();
            }
        }
    }

    /// Execute `f(tid, nt)` across `nt = n_threads.clamp(1, self.max_threads)` threads.
    pub fn run<F: Fn(usize, usize) + Sync>(&self, n_threads: usize, f: &F) {
        let nt = n_threads.min(self.max_threads).max(1);
        if nt == 1 {
            f(0, 1);
            return;
        }
        let _guard = self.run_lock.lock().unwrap();
        fn tramp<F: Fn(usize, usize) + Sync>(tid: usize, nt: usize, ctx: *const ()) {
            unsafe { (&*(ctx as *const F))(tid, nt) };
        }
        let mut j = SpinJob {
            func: tramp::<F>,
            ctx: (f as *const F) as *const (),
            nt,
        };

        struct WaitAndClearGuard<'a> {
            inner: &'a SpinPoolInner,
            expected_done: usize,
        }
        impl Drop for WaitAndClearGuard<'_> {
            fn drop(&mut self) {
                let mut sp = 0u32;
                while self.inner.done.0.load(Ordering::Acquire) < self.expected_done {
                    if sp < 4000 {
                        std::hint::spin_loop();
                        sp += 1;
                    } else {
                        thread::yield_now();
                    }
                }
                self.inner.job.store(ptr::null_mut(), Ordering::Release);
            }
        }

        self.inner.done.0.store(0, Ordering::Relaxed);
        self.inner.job.store(&mut j as *mut SpinJob, Ordering::Release);
        self.wake_workers(nt);
        let _wait_guard = WaitAndClearGuard {
            inner: &self.inner,
            expected_done: nt - 1,
        };
        f(0, nt);
    }
}

impl Drop for CpuSpinPool {
    fn drop(&mut self) {
        let _guard = self.run_lock.lock().unwrap();
        self.inner.shutdown.store(true, Ordering::Release);
        self.wake_workers(self.max_threads);
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// 64-byte aligned quantized input batch (`B = 1..=8`) pre-permuted for Prog2+1 (`Q2`/`Q3`/`Sign1`)
/// and Zero-LUT `Q4` AVX-VNNI streams.
#[repr(C, align(64))]
pub struct QuantInputBatch {
    pub x_p23: [[i8; HIDDEN]; MAX_BATCH],
    pub x_q4: [[i8; HIDDEN]; MAX_BATCH],
    pub sum_x: [i32; MAX_BATCH],
    pub inv_sc: [f32; MAX_BATCH],
    pub batch: usize,
}

impl QuantInputBatch {
    /// Allocate a zero-initialized 64-byte aligned `QuantInputBatch` directly on the heap
    /// (avoiding placing ~64 KiB on the thread stack in debug builds).
    pub fn boxed_zeroed() -> Box<Self> {
        let layout = std::alloc::Layout::new::<Self>();
        // Safety: `QuantInputBatch` is `#[repr(C, align(64))]` containing only primitive
        // zero-valid types (`i8`, `i32`, `f32`, `usize`).
        let raw = unsafe { std::alloc::alloc_zeroed(layout) as *mut Self };
        if raw.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        unsafe { Box::from_raw(raw) }
    }

    /// Build directly on the heap from canonical symmetric-int8 rotated activations.
    pub fn from_canonical_i8_boxed(x_i8: &[[i8; HIDDEN]], x_inv_sc: &[f32]) -> Box<Self> {
        let mut out = Self::boxed_zeroed();
        out.update_from_canonical_i8(x_i8, x_inv_sc);
        out
    }

    /// Zero-allocation in-place update from canonical symmetric-int8 rotated activations
    /// `x_i8[batch][4096]` and inverse scales `x_inv_sc[batch]` (computes both `p23` and `q4`
    /// permuted streams).
    pub fn update_from_canonical_i8(&mut self, x_i8: &[[i8; HIDDEN]], x_inv_sc: &[f32]) {
        self.update_from_canonical_i8_opt(x_i8, x_inv_sc, true);
    }

    /// Zero-allocation in-place update from canonical symmetric-int8 rotated activations
    /// `x_i8[batch][4096]` and inverse scales `x_inv_sc[batch]`, skipping the `x_q4` permutation
    /// whenever `need_q4 == false` (e.g. GPU VRAM mode where `RamQ4 == 0`).
    pub fn update_from_canonical_i8_opt(
        &mut self,
        x_i8: &[[i8; HIDDEN]],
        x_inv_sc: &[f32],
        need_q4: bool,
    ) {
        let batch = x_i8.len().min(x_inv_sc.len()).min(MAX_BATCH);
        self.batch = batch;
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            for t in 0..batch {
                self.inv_sc[t] = x_inv_sc[t];
                unsafe {
                    self.sum_x[t] = permute_canon_to_p23_and_sum_avx2(
                        x_i8[t].as_ptr(),
                        self.x_p23[t].as_mut_ptr(),
                    );
                    if need_q4 {
                        permute_canon_to_q4_avx2(x_i8[t].as_ptr(), self.x_q4[t].as_mut_ptr());
                    }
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
            for pos in 0..HIDDEN {
                dst_p23[pos] = canon[cpu_slot_to_canon(pos)];
            }
            if need_q4 {
                let dst_q4 = &mut self.x_q4[t];
                for pos in 0..HIDDEN {
                    dst_q4[pos] = canon[cpu_q4_slot_to_canon(pos)];
                }
            }
        }
    }

    /// Zero-allocation in-place quantization of a flat `f32` rotated activation slice `[batch * 4096]`.
    pub fn update_from_f32_batch(&mut self, x_rot: &[f32], batch: usize) {
        let b = batch.min(MAX_BATCH);
        assert!(x_rot.len() >= b * HIDDEN, "x_rot too short for batch={b}");
        let mut x_i8 = vec![[0i8; HIDDEN]; b];
        let mut inv_sc = [0.0f32; MAX_BATCH];
        for t in 0..b {
            let row = &x_rot[t * HIDDEN..(t + 1) * HIDDEN];
            let mut max_abs = 0.0f32;
            for &v in row {
                max_abs = max_abs.max(v.abs());
            }
            let sc = if max_abs > 1e-12 { 127.0 / max_abs } else { 0.0 };
            inv_sc[t] = if sc > 0.0 { 1.0 / sc } else { 0.0 };
            for i in 0..HIDDEN {
                x_i8[t][i] = (row[i] * sc).round().clamp(-127.0, 127.0) as i8;
            }
        }
        self.update_from_canonical_i8(&x_i8[..b], &inv_sc[..b]);
    }

    /// Build from canonical symmetric-int8 quantized rotated activations `x_i8[batch][4096]`
    /// and inverse scales `x_inv_sc[batch]`.
    pub fn from_canonical_i8(x_i8: &[[i8; HIDDEN]], x_inv_sc: &[f32]) -> Self {
        *Self::from_canonical_i8_boxed(x_i8, x_inv_sc)
    }

    /// Quantize a flat `f32` rotated activation slice `[batch * 4096]` into symmetric `i8` +
    /// pre-permuted CPU streams.
    pub fn from_f32_batch(x_rot: &[f32], batch: usize) -> Self {
        let mut out = Self::boxed_zeroed();
        out.update_from_f32_batch(x_rot, batch);
        *out
    }

    #[inline(always)]
    pub fn batch(&self) -> usize {
        self.batch
    }
}

/// Reusable dynamically-sized CPU scratchpad (zero hot-loop heap allocations once warmed up).
///
/// Maintains persistent per-thread partial output buffers in BOTH `p23` space (shared across
/// `RamQ3`, `RamQ2`, `RamSign1`, and all NVMe cold experts so `local_y` is zeroed ONCE and
/// reduced ONCE per layer!) and `q4` space (`RamQ4`).
pub struct CpuScratch {
    active_idx: Vec<usize>,
    tok_lists: Vec<[usize; MAX_BATCH]>,
    tok_lens: Vec<usize>,
    order: Vec<usize>,
    expert_k: Vec<usize>,
    gate_silu: Vec<f32>,
    scores: Vec<(f32, u16)>,
    tasks: Vec<(u16, u16)>,
    partials_p23: Vec<f32>,
    partials_q4: Vec<f32>,
    y_perm: Vec<f32>,
}

impl CpuScratch {
    pub fn new() -> Self {
        Self {
            active_idx: Vec::with_capacity(32),
            tok_lists: Vec::with_capacity(32),
            tok_lens: Vec::with_capacity(32),
            order: Vec::with_capacity(32),
            expert_k: Vec::with_capacity(32),
            gate_silu: vec![0.0; 16 * MAX_BATCH * MOE_INTER],
            scores: vec![(0.0, 0); 16 * MOE_INTER],
            tasks: vec![(0, 0); 16 * MOE_INTER],
            partials_p23: vec![0.0; 16 * p23_partials_stride(MAX_BATCH)],
            partials_q4: vec![0.0; 16 * MAX_BATCH * HIDDEN],
            y_perm: vec![0.0; MAX_BATCH * HIDDEN],
        }
    }

    #[inline]
    fn ensure_p23_partials_only(&mut self, batch: usize, nt: usize) {
        let need_p = nt * p23_partials_stride(batch);
        if self.partials_p23.len() < need_p {
            self.partials_p23.resize(need_p, 0.0);
        }
    }

    fn ensure_capacity(&mut self, n_exp: usize, batch: usize, nt: usize, is_q4: bool) {
        if self.expert_k.len() < n_exp {
            self.expert_k.resize(n_exp, 0);
        }
        let need_g = n_exp * batch * MOE_INTER;
        if self.gate_silu.len() < need_g {
            self.gate_silu.resize(need_g, 0.0);
        }
        let need_s = n_exp * MOE_INTER;
        if self.scores.len() < need_s {
            self.scores.resize(need_s, (0.0, 0));
        }
        if self.tasks.len() < need_s {
            self.tasks.resize(need_s, (0, 0));
        }
        if is_q4 {
            let need_p = nt * batch * HIDDEN;
            if self.partials_q4.len() < need_p {
                self.partials_q4.resize(need_p, 0.0);
            }
        } else {
            self.ensure_p23_partials_only(batch, nt);
        }
        let need_y = batch * HIDDEN;
        if self.y_perm.len() < need_y {
            self.y_perm.resize(need_y, 0.0);
        }
    }
}

impl Default for CpuScratch {
    fn default() -> Self {
        Self::new()
    }
}

#[inline(always)]
fn cast_f32_slice(bytes: &[u8]) -> &[f32] {
    debug_assert_eq!(bytes.len() % 4, 0);
    debug_assert_eq!((bytes.as_ptr() as usize) % 4, 0);
    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, bytes.len() / 4) }
}

/// 4096-byte aligned Zero-LUT `Q4` Coding-Tier expert (`12,615,680` B for `4096 × 2048`).
/// Exact unified byte layout shared between CPU AVX-VNNI (`vpshufb`) and GPU SM 8.9 (`__byte_perm`):
///   - `[0 .. 32 KiB)`      : `imp[2048]`, `gate_sc[2048]`, `up_sc[2048]`, `dn_sc[2048]` (`f32`)
///   - `[32 KiB .. +4 MiB)` : `gate_q4[2048 * 2048 B]`
///   - `[+4 MiB .. +12 MiB)`: interleaved neuron bundles `[up_q4[j] (2048 B), dn_q4[j] (2048 B)]`
pub struct CpuQ4Expert {
    buf: AlignedBounceBuf,
    hidden: usize,
    inter: usize,
    hdr_bytes: usize,
}

impl CpuQ4Expert {
    pub fn from_raw_parts(
        imp: &[f32],
        gate_sc: &[f32],
        up_sc: &[f32],
        dn_sc: &[f32],
        gate_q4: &[u8],
        up_q4: &[u8],
        dn_q4: &[u8],
    ) -> Result<Self, String> {
        let inter = imp.len();
        if gate_sc.len() != inter || up_sc.len() != inter || dn_sc.len() != inter {
            return Err("Q4 header scale length mismatch".into());
        }
        if inter == 0 || gate_q4.len() % inter != 0 {
            return Err("invalid Q4 gate_q4 size".into());
        }
        let vec_b = gate_q4.len() / inter;
        let hidden = vec_b * 2;
        if up_q4.len() != inter * vec_b || dn_q4.len() != inter * vec_b {
            return Err("Q4 up/down byte length mismatch".into());
        }
        let hdr_bytes = align4096(inter * 16);
        let total = align4096(hdr_bytes + inter * vec_b + inter * 2 * vec_b);
        let mut buf = AlignedBounceBuf::alloc(total)?;
        let dst = buf.as_mut_slice();

        let write_f32 = |dst_slice: &mut [u8], src: &[f32]| {
            let src_b = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * 4) };
            dst_slice.copy_from_slice(src_b);
        };
        write_f32(&mut dst[0..inter * 4], imp);
        write_f32(&mut dst[inter * 4..inter * 8], gate_sc);
        write_f32(&mut dst[inter * 8..inter * 12], up_sc);
        write_f32(&mut dst[inter * 12..inter * 16], dn_sc);

        let gate_end = hdr_bytes + inter * vec_b;
        dst[hdr_bytes..gate_end].copy_from_slice(gate_q4);
        for j in 0..inter {
            let noff = gate_end + j * (2 * vec_b);
            dst[noff..noff + vec_b].copy_from_slice(&up_q4[j * vec_b..(j + 1) * vec_b]);
            dst[noff + vec_b..noff + 2 * vec_b].copy_from_slice(&dn_q4[j * vec_b..(j + 1) * vec_b]);
        }

        Ok(Self {
            buf,
            hidden,
            inter,
            hdr_bytes,
        })
    }

    pub fn from_blob(blob: &[u8]) -> Result<Self, String> {
        if blob.len() < Q4_EXPERT_BYTES {
            return Err(format!(
                "Q4 blob too small: {} < {Q4_EXPERT_BYTES}",
                blob.len()
            ));
        }
        let mut buf = AlignedBounceBuf::alloc(Q4_EXPERT_BYTES)?;
        buf.as_mut_slice().copy_from_slice(&blob[..Q4_EXPERT_BYTES]);
        Ok(Self {
            buf,
            hidden: HIDDEN,
            inter: MOE_INTER,
            hdr_bytes: EXPERT_HDR_BYTES,
        })
    }

    #[inline(always)]
    pub fn as_bytes(&self) -> &[u8] {
        self.buf.as_slice()
    }

    #[inline(always)]
    pub fn hidden(&self) -> usize {
        self.hidden
    }

    #[inline(always)]
    pub fn inter(&self) -> usize {
        self.inter
    }

    #[inline(always)]
    pub fn imp(&self) -> &[f32] {
        cast_f32_slice(&self.buf.as_slice()[0..self.inter * 4])
    }

    #[inline(always)]
    pub fn gate_sc(&self) -> &[f32] {
        cast_f32_slice(&self.buf.as_slice()[self.inter * 4..self.inter * 8])
    }

    #[inline(always)]
    pub fn up_sc(&self) -> &[f32] {
        cast_f32_slice(&self.buf.as_slice()[self.inter * 8..self.inter * 12])
    }

    #[inline(always)]
    pub fn dn_sc(&self) -> &[f32] {
        cast_f32_slice(&self.buf.as_slice()[self.inter * 12..self.inter * 16])
    }

    #[inline(always)]
    pub fn gate_q4(&self) -> &[u8] {
        let len = self.inter * (self.hidden / 2);
        &self.buf.as_slice()[self.hdr_bytes..self.hdr_bytes + len]
    }

    #[inline(always)]
    pub fn neuron_q4(&self, j: usize) -> (&[u8], &[u8]) {
        let vec_b = self.hidden / 2;
        let off = self.hdr_bytes + self.inter * vec_b + j * (2 * vec_b);
        let b = self.buf.as_slice();
        (&b[off..off + vec_b], &b[off + vec_b..off + 2 * vec_b])
    }
}

/// Owned 4096-byte aligned `Base-2b` expert record (`6,324,224` B for `4096 × 2048`).
pub struct OwnedBase2Expert {
    buf: AlignedBounceBuf,
    hidden: usize,
    inter: usize,
    hdr_bytes: usize,
}

impl OwnedBase2Expert {
    /// Allocate a zeroed 4096-byte aligned `Base-2b` slot ready for O(1) bounce-buffer swap.
    pub fn alloc_empty(hidden: usize, inter: usize) -> Result<Self, String> {
        let hdr_bytes = align4096(inter * 16);
        let vec_b = hidden / 4;
        let total = align4096(hdr_bytes + inter * vec_b + inter * 2 * vec_b);
        let buf = AlignedBounceBuf::alloc(total)?;
        Ok(Self {
            buf,
            hidden,
            inter,
            hdr_bytes,
        })
    }

    pub fn from_buf(buf: AlignedBounceBuf, hidden: usize, inter: usize) -> Result<Self, String> {
        let hdr_bytes = align4096(inter * 16);
        let vec_b = hidden / 4;
        let total = align4096(hdr_bytes + inter * vec_b + inter * 2 * vec_b);
        if buf.len() < total {
            return Err(format!("Base-2b buffer too small: {} < {total}", buf.len()));
        }
        Ok(Self {
            buf,
            hidden,
            inter,
            hdr_bytes,
        })
    }

    pub fn from_raw_parts(
        imp: &[f32],
        gate_sc2: &[f32],
        up_sc2: &[f32],
        dn_sc2: &[f32],
        gate_base2: &[u8],
        up_base2: &[u8],
        dn_base2: &[u8],
    ) -> Result<Self, String> {
        let inter = imp.len();
        if gate_sc2.len() != inter || up_sc2.len() != inter || dn_sc2.len() != inter {
            return Err("Base-2b header scale length mismatch".into());
        }
        if inter == 0 || gate_base2.len() % inter != 0 {
            return Err("invalid gate_base2 size".into());
        }
        let vec_b = gate_base2.len() / inter;
        let hidden = vec_b * 4;
        if up_base2.len() != inter * vec_b || dn_base2.len() != inter * vec_b {
            return Err("Base-2b up/down byte length mismatch".into());
        }
        let hdr_bytes = align4096(inter * 16);
        let total = align4096(hdr_bytes + inter * vec_b + inter * 2 * vec_b);
        let mut buf = AlignedBounceBuf::alloc(total)?;
        let dst = buf.as_mut_slice();

        let write_f32 = |dst_slice: &mut [u8], src: &[f32]| {
            let src_b = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * 4) };
            dst_slice.copy_from_slice(src_b);
        };
        write_f32(&mut dst[0..inter * 4], imp);
        write_f32(&mut dst[inter * 4..inter * 8], gate_sc2);
        write_f32(&mut dst[inter * 8..inter * 12], up_sc2);
        write_f32(&mut dst[inter * 12..inter * 16], dn_sc2);

        let gate_end = hdr_bytes + inter * vec_b;
        dst[hdr_bytes..gate_end].copy_from_slice(gate_base2);
        for j in 0..inter {
            let noff = gate_end + j * (2 * vec_b);
            dst[noff..noff + vec_b].copy_from_slice(&up_base2[j * vec_b..(j + 1) * vec_b]);
            dst[noff + vec_b..noff + 2 * vec_b]
                .copy_from_slice(&dn_base2[j * vec_b..(j + 1) * vec_b]);
        }

        Ok(Self {
            buf,
            hidden,
            inter,
            hdr_bytes,
        })
    }

    pub fn from_view(view: ExpertBase2View<'_>) -> Result<Self, String> {
        let mut buf = AlignedBounceBuf::alloc(view.base.len())?;
        buf.as_mut_slice()[..view.base.len()].copy_from_slice(view.base);
        Ok(Self {
            buf,
            hidden: view.hidden,
            inter: view.inter,
            hdr_bytes: view.hdr_bytes,
        })
    }

    /// Allocate and extract a Top-`keep_inter` neuron-pruned `Base-2b` (`Q2`) expert directly
    /// from a full-width `ExpertBase2View`, keeping the `keep_inter` neurons with highest
    /// importance `src.imp()[j]` sorted ascending by original neuron index (Wiener-optimal
    /// `gain = 1.0`, zero scale modification).
    pub fn extract_top_k_from_view(src: &ExpertBase2View<'_>, keep_inter: usize) -> Self {
        let eff_keep = keep_inter.min(src.inter);
        assert!(
            eff_keep > 0 && eff_keep % 8 == 0,
            "extract_top_k_from_view: keep_inter ({eff_keep}) must be non-zero and a multiple of 8"
        );
        let mut dst = Self::alloc_empty(src.hidden, eff_keep)
            .expect("OwnedBase2Expert::alloc_empty failed in extract_top_k_from_view");
        dst.extract_top_k_into(src);
        dst
    }

    /// Zero-allocation in-place Top-`self.inter` neuron extraction from `src` directly into
    /// `self`'s pre-allocated contiguous `OwnedBase2Expert` buffer (`hdr_bytes = align4096(inter * 16)`,
    /// `stride = align4096(hdr_bytes + inter * vec_b + inter * 2 * vec_b)`).
    pub fn extract_top_k_into(&mut self, src: &ExpertBase2View<'_>) {
        let keep_inter = self.inter;
        let src_inter = src.inter;
        assert_eq!(
            self.hidden, src.hidden,
            "extract_top_k_into hidden mismatch: {} != {}",
            self.hidden, src.hidden
        );
        assert!(
            keep_inter > 0 && keep_inter <= src_inter && keep_inter % 8 == 0,
            "extract_top_k_into invalid keep_inter={keep_inter} for src.inter={src_inter}"
        );
        assert!(
            src_inter <= MOE_INTER,
            "extract_top_k_into src.inter ({src_inter}) exceeds MOE_INTER ({MOE_INTER})"
        );

        let src_imp = src.imp();
        let src_gate_sc2 = src.gate_sc2();
        let src_up_sc2 = src.up_sc2();
        let src_dn_sc2 = src.dn_sc2();
        let src_gate_b2 = src.gate_base2();

        let mut indices = [0u16; MOE_INTER];
        for j in 0..src_inter {
            indices[j] = j as u16;
        }
        if keep_inter < src_inter {
            indices[..src_inter].select_nth_unstable_by(keep_inter, |&a, &b| {
                src_imp[b as usize]
                    .total_cmp(&src_imp[a as usize])
                    .then_with(|| a.cmp(&b))
            });
            indices[..keep_inter].sort_unstable();
        }
        let kept = &indices[..keep_inter];

        let vec_b = self.hidden / 4;
        let hdr_bytes = self.hdr_bytes;
        debug_assert_eq!(hdr_bytes, align4096(keep_inter * 16));
        let gate_bytes = keep_inter * vec_b;
        let neurons_bytes = keep_inter * 2 * vec_b;
        let total = align4096(hdr_bytes + gate_bytes + neurons_bytes);
        let dst = self.buf.as_mut_slice();
        debug_assert!(dst.len() >= total);

        let (hdr_part, body_part) = dst[..total].split_at_mut(hdr_bytes);
        let (dst_imp_b, rest) = hdr_part.split_at_mut(keep_inter * 4);
        let (dst_gsc_b, rest) = rest.split_at_mut(keep_inter * 4);
        let (dst_usc_b, rest) = rest.split_at_mut(keep_inter * 4);
        let (dst_dsc_b, hdr_pad) = rest.split_at_mut(keep_inter * 4);
        if !hdr_pad.is_empty() {
            hdr_pad.fill(0);
        }

        let (dst_gate_b2, rest_body) = body_part.split_at_mut(gate_bytes);
        let (dst_neurons_b2, tail_pad) = rest_body.split_at_mut(neurons_bytes);
        if !tail_pad.is_empty() {
            tail_pad.fill(0);
        }

        for (new_j, &orig_j_u16) in kept.iter().enumerate() {
            let orig_j = orig_j_u16 as usize;
            let o4 = new_j * 4;
            dst_imp_b[o4..o4 + 4].copy_from_slice(&src_imp[orig_j].to_le_bytes());
            dst_gsc_b[o4..o4 + 4].copy_from_slice(&src_gate_sc2[orig_j].to_le_bytes());
            dst_usc_b[o4..o4 + 4].copy_from_slice(&src_up_sc2[orig_j].to_le_bytes());
            dst_dsc_b[o4..o4 + 4].copy_from_slice(&src_dn_sc2[orig_j].to_le_bytes());

            let g_dst_off = new_j * vec_b;
            let g_src_off = orig_j * vec_b;
            dst_gate_b2[g_dst_off..g_dst_off + vec_b]
                .copy_from_slice(&src_gate_b2[g_src_off..g_src_off + vec_b]);

            let (u_src, d_src) = src.neuron_base2(orig_j);
            let n_dst_off = new_j * (2 * vec_b);
            dst_neurons_b2[n_dst_off..n_dst_off + vec_b].copy_from_slice(u_src);
            dst_neurons_b2[n_dst_off + vec_b..n_dst_off + 2 * vec_b].copy_from_slice(d_src);
        }
    }

    #[inline(always)]
    pub fn view(&self) -> ExpertBase2View<'_> {
        ExpertBase2View {
            base: self.buf.as_slice(),
            hidden: self.hidden,
            inter: self.inter,
            hdr_bytes: self.hdr_bytes,
        }
    }

    #[inline(always)]
    pub fn as_bytes(&self) -> &[u8] {
        self.buf.as_slice()
    }

    #[inline(always)]
    pub fn buf_mut(&mut self) -> &mut AlignedBounceBuf {
        &mut self.buf
    }

    #[inline(always)]
    pub fn hidden(&self) -> usize {
        self.hidden
    }

    #[inline(always)]
    pub fn inter(&self) -> usize {
        self.inter
    }

    #[inline(always)]
    pub fn byte_len(&self) -> usize {
        self.buf.len()
    }
}

/// Owned 4096-byte aligned `LSB-1b` refinement record (`3,178,496` B for `4096 × 2048`).
pub struct OwnedLsb1Expert {
    buf: AlignedBounceBuf,
    hidden: usize,
    inter: usize,
    hdr_bytes: usize,
}

impl OwnedLsb1Expert {
    pub fn from_raw_parts(
        gate_sc3: &[f32],
        up_sc3: &[f32],
        dn_sc3: &[f32],
        gate_lsb1: &[u8],
        up_lsb1: &[u8],
        dn_lsb1: &[u8],
    ) -> Result<Self, String> {
        let inter = gate_sc3.len();
        if up_sc3.len() != inter || dn_sc3.len() != inter {
            return Err("LSB-1b header scale length mismatch".into());
        }
        if inter == 0 || gate_lsb1.len() % inter != 0 {
            return Err("invalid gate_lsb1 size".into());
        }
        let vec_b = gate_lsb1.len() / inter;
        let hidden = vec_b * 8;
        if up_lsb1.len() != inter * vec_b || dn_lsb1.len() != inter * vec_b {
            return Err("LSB-1b up/down byte length mismatch".into());
        }
        let hdr_bytes = align4096(inter * 16);
        let total = align4096(hdr_bytes + inter * vec_b + inter * 2 * vec_b);
        let mut buf = AlignedBounceBuf::alloc(total)?;
        let dst = buf.as_mut_slice();

        let write_f32 = |dst_slice: &mut [u8], src: &[f32]| {
            let src_b = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * 4) };
            dst_slice.copy_from_slice(src_b);
        };
        write_f32(&mut dst[0..inter * 4], gate_sc3);
        write_f32(&mut dst[inter * 4..inter * 8], up_sc3);
        write_f32(&mut dst[inter * 8..inter * 12], dn_sc3);

        let gate_end = hdr_bytes + inter * vec_b;
        dst[hdr_bytes..gate_end].copy_from_slice(gate_lsb1);
        for j in 0..inter {
            let noff = gate_end + j * (2 * vec_b);
            dst[noff..noff + vec_b].copy_from_slice(&up_lsb1[j * vec_b..(j + 1) * vec_b]);
            dst[noff + vec_b..noff + 2 * vec_b]
                .copy_from_slice(&dn_lsb1[j * vec_b..(j + 1) * vec_b]);
        }

        Ok(Self {
            buf,
            hidden,
            inter,
            hdr_bytes,
        })
    }

    pub fn from_view(view: ExpertLsb1View<'_>) -> Result<Self, String> {
        let mut buf = AlignedBounceBuf::alloc(view.base.len())?;
        buf.as_mut_slice()[..view.base.len()].copy_from_slice(view.base);
        Ok(Self {
            buf,
            hidden: view.hidden,
            inter: view.inter,
            hdr_bytes: view.hdr_bytes,
        })
    }

    #[inline(always)]
    pub fn view(&self) -> ExpertLsb1View<'_> {
        ExpertLsb1View {
            base: self.buf.as_slice(),
            hidden: self.hidden,
            inter: self.inter,
            hdr_bytes: self.hdr_bytes,
        }
    }

    #[inline(always)]
    pub fn byte_len(&self) -> usize {
        self.buf.len()
    }
}

// -------------------------------------------------------------------------
// Zero-Recompile 1-Bit RWHT (`Sign1`, `3,178,496 B` = `3.03125 MiB/exp`)
// -------------------------------------------------------------------------

/// Zero-copy slice view over a `Sign1` 1-bit RWHT expert record (`3,178,496 B` for `4096 × 2048`):
///   - `[0 .. 32_768)`: `imp[2048]`, `gate_sc1[2048]`, `up_sc1[2048]`, `dn_sc1[2048]` (`f32`)
///   - `[32_768 .. 1_081_344)`: `gate_sign1[2048 * 512 B]` (`1.00 MiB`)
///   - `[1_081_344 .. 3_178_496)`: interleaved neuron bundles (`j << 10`):
///     `[up_sign1[j] (512 B), dn_sign1[j] (512 B)]` (`2.00 MiB`).
///
/// Each 32 B chunk `s[0..32]` packs 256 weights = 8 consecutive 32 B `xq.x_p23` vectors,
/// where lane `i`'s bits `[7..0]` hold the exact sign bits (`0 -> -1`, `1 -> +1`) of
/// `[b0_p0, b0_p1, b0_p2, b0_p3, b1_p0, b1_p1, b1_p2, b1_p3]`.
#[derive(Clone, Copy)]
pub struct Sign1ExpertView<'a> {
    pub base: &'a [u8],
    pub hidden: usize,
    pub inter: usize,
    pub hdr_bytes: usize,
}

impl<'a> Sign1ExpertView<'a> {
    #[inline(always)]
    pub fn imp(&self) -> &'a [f32] {
        cast_f32_slice(&self.base[0..self.inter * 4])
    }

    #[inline(always)]
    pub fn gate_sc1(&self) -> &'a [f32] {
        cast_f32_slice(&self.base[self.inter * 4..self.inter * 8])
    }

    #[inline(always)]
    pub fn up_sc1(&self) -> &'a [f32] {
        cast_f32_slice(&self.base[self.inter * 8..self.inter * 12])
    }

    #[inline(always)]
    pub fn dn_sc1(&self) -> &'a [f32] {
        cast_f32_slice(&self.base[self.inter * 12..self.inter * 16])
    }

    #[inline(always)]
    pub fn gate_sign1(&self) -> &'a [u8] {
        let len = self.inter * (self.hidden / 8);
        &self.base[self.hdr_bytes..self.hdr_bytes + len]
    }

    #[inline(always)]
    pub fn neuron_sign1(&self, j: usize) -> (&'a [u8], &'a [u8]) {
        let vec_b = self.hidden / 8; // 512 B for hidden=4096
        let off = self.hdr_bytes + self.inter * vec_b + j * (2 * vec_b);
        (
            &self.base[off..off + vec_b],
            &self.base[off + vec_b..off + 2 * vec_b],
        )
    }
}

/// Owned 4096-byte page-aligned `Sign1` 1-bit RWHT expert (`3,178,496 B` for `4096 × 2048`),
/// backed directly by `AlignedBounceBuf` for O(1) zero-allocation pointer swaps with
/// `NvmeColdReader`'s bounce pool.
pub struct OwnedSign1Expert {
    buf: AlignedBounceBuf,
    hidden: usize,
    inter: usize,
    hdr_bytes: usize,
}

impl OwnedSign1Expert {
    /// Allocate a zeroed 4096-byte aligned `Sign1` slot ready for in-place extraction or O(1) swap.
    pub fn alloc_empty(hidden: usize, inter: usize) -> Result<Self, String> {
        let hdr_bytes = align4096(inter * 16);
        let vec_b = hidden / 8;
        let total = align4096(hdr_bytes + inter * vec_b + inter * 2 * vec_b);
        let buf = AlignedBounceBuf::alloc(total)?;
        Ok(Self {
            buf,
            hidden,
            inter,
            hdr_bytes,
        })
    }

    pub fn from_buf(buf: AlignedBounceBuf, hidden: usize, inter: usize) -> Result<Self, String> {
        let hdr_bytes = align4096(inter * 16);
        let vec_b = hidden / 8;
        let total = align4096(hdr_bytes + inter * vec_b + inter * 2 * vec_b);
        if buf.len() < total {
            return Err(format!("Sign1 buffer too small: {} < {total}", buf.len()));
        }
        Ok(Self {
            buf,
            hidden,
            inter,
            hdr_bytes,
        })
    }

    pub fn from_bytes(blob: &[u8], hidden: usize, inter: usize) -> Result<Self, String> {
        let mut out = Self::alloc_empty(hidden, inter)?;
        let need = out.buf.len();
        if blob.len() < need {
            return Err(format!("Sign1 blob too small: {} < {need}", blob.len()));
        }
        out.buf.as_mut_slice().copy_from_slice(&blob[..need]);
        Ok(out)
    }

    #[inline(always)]
    pub fn view(&self) -> Sign1ExpertView<'_> {
        Sign1ExpertView {
            base: self.buf.as_slice(),
            hidden: self.hidden,
            inter: self.inter,
            hdr_bytes: self.hdr_bytes,
        }
    }

    #[inline(always)]
    pub fn as_bytes(&self) -> &[u8] {
        self.buf.as_slice()
    }

    #[inline(always)]
    pub fn buf_mut(&mut self) -> &mut AlignedBounceBuf {
        &mut self.buf
    }

    #[inline(always)]
    pub fn hidden(&self) -> usize {
        self.hidden
    }

    #[inline(always)]
    pub fn inter(&self) -> usize {
        self.inter
    }

    #[inline(always)]
    pub fn byte_len(&self) -> usize {
        self.buf.len()
    }
}

/// Extract one 1-bit `Sign1` row (`hidden / 8` bytes, e.g. `512 B`) and its exact recovered scale
/// `sc1` directly from a `Base-2b` row (`hidden / 4` bytes, e.g. `1024 B`) with zero recompile!
///
/// Pairs adjacent 32 B `base2` chunks `(b0, b1)` into one 32 B `Sign1` chunk where lane `i`'s
/// bits `[7..0]` hold `[b0_p0, b0_p1, b0_p2, b0_p3, b1_p0, b1_p1, b1_p2, b1_p3]` (bit 1 of each
/// 2-bit Base2 code: `0 -> -1`, `1 -> +1`), and computes:
/// `sc1 = 0.9964 * (4.0 + 9.0 * (count_outer as f32 / hidden as f32)) * sc2` (or `0.0` if `sc2 == 0.0`).
#[inline]
pub fn extract_sign1_row_from_base2(base2_row: &[u8], sc2: f32, dst_sign1: &mut [u8]) -> f32 {
    debug_assert_eq!(base2_row.len() % 64, 0);
    debug_assert_eq!(dst_sign1.len(), base2_row.len() / 2);

    let n_pairs = base2_row.len() / 64; // 16 pairs for hidden=4096
    let mut count_outer = 0u32;

    for p in 0..n_pairs {
        let b0 = &base2_row[p * 64..p * 64 + 32];
        let b1 = &base2_row[p * 64 + 32..p * 64 + 64];
        let s = &mut dst_sign1[p * 32..p * 32 + 32];
        for i in 0..32 {
            let x0 = b0[i];
            let x1 = b1[i];
            // Outer Base-2b codes (`00` -> -13, `11` -> +13) have equal bits: `!(x ^ (x >> 1)) & 0x55`.
            count_outer += ((!(x0 ^ (x0 >> 1))) & 0x55).count_ones()
                + ((!(x1 ^ (x1 >> 1))) & 0x55).count_ones();
            // Pack bit 7..4 = sign bits of b0_p0..b0_p3, bit 3..0 = sign bits of b1_p0..b1_p3.
            let hi_nib =
                ((x0 & 0x02) << 6) | ((x0 & 0x08) << 3) | (x0 & 0x20) | ((x0 & 0x80) >> 3);
            let lo_nib =
                ((x1 & 0x02) << 2) | ((x1 & 0x08) >> 1) | ((x1 & 0x20) >> 4) | ((x1 & 0x80) >> 7);
            s[i] = hi_nib | lo_nib;
        }
    }

    if sc2 == 0.0 || !sc2.is_finite() {
        0.0
    } else {
        let n_weights = (base2_row.len() * 4) as f32;
        0.9964 * (4.0 + 9.0 * (count_outer as f32 / n_weights)) * sc2
    }
}

/// Zero-allocation in-place extraction of an entire `Sign1` expert (`3,178,496 B` for `4096 × 2048`)
/// from an `ExpertBase2View` directly into caller-provided `dst` (e.g. a recycled cache slot!).
pub fn extract_sign1_into_buf(view: &ExpertBase2View<'_>, dst: &mut [u8]) -> Result<(), String> {
    let hidden = view.hidden;
    let inter = view.inter;
    if hidden == 0 || hidden % 256 != 0 {
        return Err(format!("Sign1 extraction requires hidden % 256 == 0, got {hidden}"));
    }
    let hdr_bytes = align4096(inter * 16);
    let vec_b2 = hidden / 4;
    let vec_s1 = hidden / 8;
    let total = align4096(hdr_bytes + inter * vec_s1 + inter * 2 * vec_s1);
    if dst.len() < total {
        return Err(format!(
            "extract_sign1_into_buf dst too small: {} < {total}",
            dst.len()
        ));
    }

    // Copy importance scores verbatim into [0..inter*4)
    let imp_bytes = inter * 4;
    dst[0..imp_bytes].copy_from_slice(&view.base[0..imp_bytes]);
    // Zero any header alignment padding (none for inter=2048 since 2048*16 == 32768)
    if hdr_bytes > inter * 16 {
        dst[inter * 16..hdr_bytes].fill(0);
    }

    let gate_b2 = view.gate_base2();
    let gate_sc2 = view.gate_sc2();
    let up_sc2 = view.up_sc2();
    let dn_sc2 = view.dn_sc2();

    let gate_off = hdr_bytes;
    let neurons_off = hdr_bytes + inter * vec_s1;
    let (hdr_part, body_part) = dst[..total].split_at_mut(hdr_bytes);
    let (_imp_part, scales_part) = hdr_part.split_at_mut(inter * 4);
    let (gate_sc1_b, rest) = scales_part.split_at_mut(inter * 4);
    let (up_sc1_b, rest) = rest.split_at_mut(inter * 4);
    let dn_sc1_b = &mut rest[..inter * 4];

    let (gate_dst_all, neurons_dst_all) = body_part.split_at_mut(neurons_off - gate_off);

    for j in 0..inter {
        let g_src = &gate_b2[j * vec_b2..(j + 1) * vec_b2];
        let g_dst = &mut gate_dst_all[j * vec_s1..(j + 1) * vec_s1];
        let g_sc1 = extract_sign1_row_from_base2(g_src, gate_sc2[j], g_dst);
        gate_sc1_b[j * 4..(j + 1) * 4].copy_from_slice(&g_sc1.to_le_bytes());

        let (u_src, d_src) = view.neuron_base2(j);
        let noff = j * (2 * vec_s1);
        let u_sc1 = extract_sign1_row_from_base2(
            u_src,
            up_sc2[j],
            &mut neurons_dst_all[noff..noff + vec_s1],
        );
        let d_sc1 = extract_sign1_row_from_base2(
            d_src,
            dn_sc2[j],
            &mut neurons_dst_all[noff + vec_s1..noff + 2 * vec_s1],
        );
        up_sc1_b[j * 4..(j + 1) * 4].copy_from_slice(&u_sc1.to_le_bytes());
        dn_sc1_b[j * 4..(j + 1) * 4].copy_from_slice(&d_sc1.to_le_bytes());
    }

    let written_body = inter * vec_s1 + inter * 2 * vec_s1;
    if total > hdr_bytes + written_body {
        dst[hdr_bytes + written_body..total].fill(0);
    }
    Ok(())
}

/// Allocate and extract a 4096-byte aligned `OwnedSign1Expert` directly from an `ExpertBase2View`.
pub fn extract_sign1_from_base2(view: &ExpertBase2View<'_>) -> Result<OwnedSign1Expert, String> {
    let mut out = OwnedSign1Expert::alloc_empty(view.hidden, view.inter)?;
    extract_sign1_into_buf(view, out.buf.as_mut_slice())?;
    Ok(out)
}

/// Scalar reference decoder of one `Sign1` row (`hidden / 8` B) into canonical WHT-rotated order.
pub fn decode_row_sign1_ref(sign1: &[u8], sc1: f32, out: &mut [f32]) {
    let n_chunks = sign1.len() / 32;
    for p in 0..n_chunks {
        let s32 = &sign1[p * 32..(p + 1) * 32];
        let slot_base = p * 256;
        for plane in 0..8usize {
            let sh = 7 - plane;
            for j in 0..32usize {
                let sgn = if ((s32[j] >> sh) & 1) != 0 { 1.0f32 } else { -1.0f32 };
                let canon = cpu_slot_to_canon(slot_base + plane * 32 + j);
                out[canon] = sc1 * sgn;
            }
        }
    }
}

/// Outcome of promoting a cold SSD `.flact2` expert into a layer's dynamic `Q2` RAM cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q2PromoteOutcome {
    pub slot: u32,
    pub evicted_eid: Option<usize>,
    pub zero_copy_swap: bool,
    pub demoted_to_q2_half: bool,
}

struct Q2LayerPool {
    slots: Vec<OwnedBase2Expert>,
    slot_to_eid: Vec<usize>, // usize::MAX when empty
    eid_to_slot: Vec<u32>,   // INVALID_SLOT when not resident
}

impl Q2LayerPool {
    fn new(num_experts: usize) -> Self {
        Self {
            slots: Vec::new(),
            slot_to_eid: Vec::new(),
            eid_to_slot: vec![INVALID_SLOT; num_experts],
        }
    }

    #[inline(always)]
    fn capacity(&self) -> usize {
        self.slots.len()
    }

    fn resident_count(&self) -> usize {
        self.slot_to_eid.iter().filter(|&&e| e != usize::MAX).count()
    }

    fn byte_len(&self) -> usize {
        self.slots.iter().map(OwnedBase2Expert::byte_len).sum()
    }

    #[inline(always)]
    fn contains(&self, exp_id: usize) -> bool {
        self.eid_to_slot
            .get(exp_id)
            .is_some_and(|&s| s != INVALID_SLOT && (s as usize) < self.slots.len())
    }

    #[inline(always)]
    fn get_view(&self, exp_id: usize) -> Option<ExpertBase2View<'_>> {
        let s = *self.eid_to_slot.get(exp_id)?;
        if s == INVALID_SLOT {
            return None;
        }
        self.slots.get(s as usize).map(OwnedBase2Expert::view)
    }

    /// Select an empty slot if available (admitted unconditionally), else apply a hard 2-hit
    /// TinyLFU admission filter (`incoming_hits >= 2`) before evicting the lowest `(hits, last_step)`
    /// victim among currently resident dynamic `Q2LayerPool` slots (never evicting VRAM, `RamQ4`,
    /// `RamQ3`, `RamSign1`, or static `layers[layer][eid]` entries).
    fn pick_target_slot(
        &self,
        layer: usize,
        incoming_hits: u64,
        static_layer: &[Option<CpuRamExpert>],
        residency: &ModelResidency,
    ) -> Option<(usize, Option<usize>)> {
        if self.slots.is_empty() {
            return None;
        }
        // 1. Prefer any free slot (admit unconditionally)
        for (s, &eid) in self.slot_to_eid.iter().enumerate() {
            if eid == usize::MAX {
                return Some((s, None));
            }
        }
        // 2. Hard 2-hit TinyLFU admission filter for occupied slots: never evict ANY resident
        //    slot for a 1-shot cold miss!
        if incoming_hits < 2 {
            return None;
        }
        // 3. Evict lowest (hits, last_step) victim among dynamic Q2LayerPool entries ONLY
        let mut best: Option<(usize, usize, u64, u64)> = None; // (slot, eid, hits, last_step)
        for (s, &cand_eid) in self.slot_to_eid.iter().enumerate() {
            if cand_eid == usize::MAX {
                return Some((s, None));
            }
            if residency.tier(layer, cand_eid) != ExpertTier::RamQ2 {
                continue;
            }
            if static_layer.get(cand_eid).is_some_and(Option::is_some) {
                continue;
            }
            let (hits, last_step) = residency
                .layer(layer)
                .and_then(|l| l.entry(cand_eid))
                .map_or((0, 0), |e| (e.hits(), e.last_step()));
            let replace = match best {
                None => true,
                Some((_, b_eid, b_hits, b_step)) => {
                    (hits, last_step, cand_eid) < (b_hits, b_step, b_eid)
                }
            };
            if replace {
                best = Some((s, cand_eid, hits, last_step));
            }
        }
        let cur_step = residency.current_step();
        best.and_then(|(s, eid, b_hits, b_step)| {
            let age = cur_step.saturating_sub(b_step);
            // Replace min-(hits, last_step) victim iff incoming strictly beats victim hits,
            // ties victim hits after >= 16,384 steps (~16 decode calls), OR victim is deeply
            // stale (>= 65,536 steps ~= 65 decode calls), still gated by
            // `incoming_hits >= 2` above!
            if incoming_hits > b_hits
                || (incoming_hits == b_hits && age >= 16_384)
                || age >= 65_536
            {
                Some((s, Some(eid)))
            } else {
                None
            }
        })
    }
}

/// Per-layer pool of Top-`half_inter` neuron-pruned 2-bit `Base-2b` (`RamQ2Half`) experts in
/// DDR5 RAM (`3.015625 MiB` at `half_inter = 1024`), forming L3 of the 4-level exclusive Pure-Q2
/// hierarchy (`VRAM_Q2 -> RamQ2Full (2048) -> RamQ2Half (K) -> SSD`).
pub struct Q2HalfLayerPool {
    slots: Vec<OwnedBase2Expert>,
    slot_to_eid: Vec<usize>, // usize::MAX when empty
    eid_to_slot: Vec<u32>,   // INVALID_SLOT when not resident
    pinned_slots: usize,
    half_inter: usize,
}

impl Q2HalfLayerPool {
    pub fn new(capacity: usize, pinned_slots: usize, half_inter: usize, num_experts: usize) -> Self {
        let eff_inter = if capacity == 0 {
            half_inter.min(MOE_INTER)
        } else {
            let k = half_inter.min(MOE_INTER);
            assert!(
                k > 0 && k % 8 == 0,
                "Q2HalfLayerPool::new: half_inter ({k}) must be non-zero and a multiple of 8"
            );
            k
        };
        let mut slots = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            slots.push(
                OwnedBase2Expert::alloc_empty(HIDDEN, eff_inter)
                    .expect("Q2HalfLayerPool: OwnedBase2Expert::alloc_empty failed"),
            );
        }
        Self {
            slots,
            slot_to_eid: vec![usize::MAX; capacity],
            eid_to_slot: vec![INVALID_SLOT; num_experts],
            pinned_slots: pinned_slots.min(capacity),
            half_inter: eff_inter,
        }
    }

    #[inline(always)]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    #[inline(always)]
    pub fn half_inter(&self) -> usize {
        self.half_inter
    }

    #[inline(always)]
    pub fn pinned_slots(&self) -> usize {
        self.pinned_slots
    }

    pub fn resident_count(&self) -> usize {
        self.slot_to_eid.iter().filter(|&&e| e != usize::MAX).count()
    }

    /// Fill the next free initial slot up to `capacity` via zero-alloc `extract_top_k_into`.
    pub fn insert_initial_from_view(
        &mut self,
        eid: usize,
        src: &ExpertBase2View<'_>,
    ) -> Result<u32, String> {
        if eid >= self.eid_to_slot.len() {
            return Err(format!(
                "Q2HalfLayerPool: exp_id {eid} out of range (num_experts={})",
                self.eid_to_slot.len()
            ));
        }
        let existing = self.eid_to_slot[eid];
        if existing != INVALID_SLOT {
            self.slots[existing as usize].extract_top_k_into(src);
            return Ok(existing);
        }
        let Some(free_s) = self.slot_to_eid.iter().position(|&e| e == usize::MAX) else {
            return Err(format!(
                "Q2HalfLayerPool is full (capacity={}) when inserting initial expert {eid}",
                self.slots.len()
            ));
        };
        self.slots[free_s].extract_top_k_into(src);
        self.slot_to_eid[free_s] = eid;
        self.eid_to_slot[eid] = free_s as u32;
        Ok(free_s as u32)
    }

    #[inline(always)]
    pub fn get(&self, eid: usize) -> Option<&OwnedBase2Expert> {
        let s = *self.eid_to_slot.get(eid)?;
        if s == INVALID_SLOT {
            return None;
        }
        self.slots.get(s as usize)
    }

    #[inline(always)]
    pub fn get_view(&self, eid: usize) -> Option<ExpertBase2View<'_>> {
        self.get(eid).map(OwnedBase2Expert::view)
    }

    #[inline(always)]
    pub fn contains(&self, eid: usize) -> bool {
        self.eid_to_slot
            .get(eid)
            .is_some_and(|&s| s != INVALID_SLOT && (s as usize) < self.slots.len())
    }

    /// Remove `eid` from this `Q2HalfLayerPool` in O(1), freeing its slot for reuse.
    /// Returns the freed slot index if `eid` was resident.
    pub fn remove_expert(&mut self, eid: usize) -> Option<usize> {
        let slot_ref = self.eid_to_slot.get_mut(eid)?;
        let s = *slot_ref;
        if s == INVALID_SLOT {
            return None;
        }
        *slot_ref = INVALID_SLOT;
        let s_usize = s as usize;
        if let Some(owner) = self.slot_to_eid.get_mut(s_usize) {
            if *owner == eid {
                *owner = usize::MAX;
            }
        }
        Some(s_usize)
    }

    /// Select an empty slot if available, else the lowest `(hits, last_step)` victim among
    /// currently resident `ExpertTier::RamQ2Half` slots in `pinned_slots..capacity` (identical
    /// LFU + staleness replacement policy to `Sign1LayerPool` / `Q2LayerPool`).
    pub fn pick_target_slot(
        &self,
        layer: usize,
        incoming_hits: u64,
        residency: &ModelResidency,
    ) -> Option<(usize, Option<usize>)> {
        let start = self.pinned_slots.min(self.slots.len());
        if start >= self.slots.len() {
            return None;
        }
        // 1. Prefer any free slot in `pinned_slots..capacity`
        for s in start..self.slots.len() {
            if self.slot_to_eid[s] == usize::MAX {
                return Some((s, None));
            }
        }
        // 2. Evict lowest `(hits, last_step)` victim among `RamQ2Half` entries in `pinned_slots..capacity` ONLY
        let mut best: Option<(usize, usize, u64, u64)> = None; // (slot, eid, hits, last_step)
        for s in start..self.slots.len() {
            let cand_eid = self.slot_to_eid[s];
            if cand_eid == usize::MAX {
                return Some((s, None));
            }
            if residency.tier(layer, cand_eid) != ExpertTier::RamQ2Half {
                continue;
            }
            let (hits, last_step) = residency
                .layer(layer)
                .and_then(|l| l.entry(cand_eid))
                .map_or((0, 0), |e| (e.hits(), e.last_step()));
            let replace = match best {
                None => true,
                Some((_, b_eid, b_hits, b_step)) => {
                    (hits, last_step, cand_eid) < (b_hits, b_step, b_eid)
                }
            };
            if replace {
                best = Some((s, cand_eid, hits, last_step));
            }
        }
        let cur_step = residency.current_step();
        best.and_then(|(s, eid, b_hits, b_step)| {
            // Admit on LFU (`incoming_hits >= b_hits`) OR if the victim is completely stale
            // (unused for >= 16,384 global expert activations ~= 12 multi-layer decode calls).
            if incoming_hits >= b_hits || cur_step.saturating_sub(b_step) >= 16_384 {
                Some((s, Some(eid)))
            } else {
                None
            }
        })
    }

    pub fn ram_bytes(&self) -> usize {
        self.slots.iter().map(|s| s.buf.len()).sum()
    }
}

/// Outcome of promoting a cold SSD expert into a layer's dynamic `Sign1` RAM cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sign1PromoteOutcome {
    pub slot: u32,
    pub evicted_eid: Option<usize>,
    pub zero_copy_swap: bool,
}

struct Sign1LayerPool {
    slots: Vec<OwnedSign1Expert>,
    slot_to_eid: Vec<usize>, // usize::MAX when empty
    eid_to_slot: Vec<u32>,   // INVALID_SLOT when not resident
}

impl Sign1LayerPool {
    fn new(num_experts: usize) -> Self {
        Self {
            slots: Vec::new(),
            slot_to_eid: Vec::new(),
            eid_to_slot: vec![INVALID_SLOT; num_experts],
        }
    }

    #[inline(always)]
    fn capacity(&self) -> usize {
        self.slots.len()
    }

    fn resident_count(&self) -> usize {
        self.slot_to_eid.iter().filter(|&&e| e != usize::MAX).count()
    }

    fn byte_len(&self) -> usize {
        self.slots.iter().map(OwnedSign1Expert::byte_len).sum()
    }

    #[inline(always)]
    fn contains(&self, exp_id: usize) -> bool {
        self.eid_to_slot
            .get(exp_id)
            .is_some_and(|&s| s != INVALID_SLOT && (s as usize) < self.slots.len())
    }

    #[inline(always)]
    fn get_view(&self, exp_id: usize) -> Option<Sign1ExpertView<'_>> {
        let s = *self.eid_to_slot.get(exp_id)?;
        if s == INVALID_SLOT {
            return None;
        }
        self.slots.get(s as usize).map(OwnedSign1Expert::view)
    }

    /// Remove `exp_id` from this `Sign1LayerPool` in O(1), freeing its slot for reuse.
    /// Returns the freed slot index if `exp_id` was resident.
    fn remove_expert(&mut self, exp_id: usize) -> Option<u32> {
        let slot_ref = self.eid_to_slot.get_mut(exp_id)?;
        let s = *slot_ref;
        if s == INVALID_SLOT {
            return None;
        }
        *slot_ref = INVALID_SLOT;
        if let Some(owner) = self.slot_to_eid.get_mut(s as usize) {
            if *owner == exp_id {
                *owner = usize::MAX;
            }
        }
        Some(s)
    }

    /// Select an empty slot if available, else the lowest `(hits, last_step)` victim among
    /// currently resident `ExpertTier::RamSign1` slots (never evicting VRAM or pinned Q4/Q3/Q2),
    /// admitting only when `incoming_hits >= victim_hits`.
    fn pick_target_slot(
        &self,
        layer: usize,
        incoming_hits: u64,
        residency: &ModelResidency,
    ) -> Option<(usize, Option<usize>)> {
        if self.slots.is_empty() {
            return None;
        }
        // 1. Prefer any free slot
        for (s, &eid) in self.slot_to_eid.iter().enumerate() {
            if eid == usize::MAX {
                return Some((s, None));
            }
        }
        // 2. Evict lowest (hits, last_step) victim among RamSign1 entries ONLY
        let mut best: Option<(usize, usize, u64, u64)> = None; // (slot, eid, hits, last_step)
        for (s, &cand_eid) in self.slot_to_eid.iter().enumerate() {
            if cand_eid == usize::MAX {
                return Some((s, None));
            }
            if residency.tier(layer, cand_eid) != ExpertTier::RamSign1 {
                continue;
            }
            let (hits, last_step) = residency
                .layer(layer)
                .and_then(|l| l.entry(cand_eid))
                .map_or((0, 0), |e| (e.hits(), e.last_step()));
            let replace = match best {
                None => true,
                Some((_, b_eid, b_hits, b_step)) => {
                    (hits, last_step, cand_eid) < (b_hits, b_step, b_eid)
                }
            };
            if replace {
                best = Some((s, cand_eid, hits, last_step));
            }
        }
        let cur_step = residency.current_step();
        best.and_then(|(s, eid, b_hits, b_step)| {
            // Admit on LFU (`incoming_hits >= b_hits`) OR if the victim is completely stale
            // (unused for >= 16,384 global expert activations ~= 12 multi-layer decode calls).
            if incoming_hits >= b_hits || cur_step.saturating_sub(b_step) >= 16_384 {
                Some((s, Some(eid)))
            } else {
                None
            }
        })
    }
}

/// Backing storage for a single static RAM-resident expert (`RamQ4`, `RamQ3`, `RamQ2`).
pub enum CpuRamExpert {
    Q4(Arc<CpuQ4Expert>),
    Q3Owned {
        base2: Arc<OwnedBase2Expert>,
        lsb1: Arc<OwnedLsb1Expert>,
    },
    Q2Owned {
        base2: Arc<OwnedBase2Expert>,
    },
    FlactV2 {
        layer: Arc<FlactLayerV2>,
        exp_id: usize,
        use_q3: bool,
    },
}

impl CpuRamExpert {
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Q4(q) => q.as_bytes().len(),
            Self::Q3Owned { base2, lsb1 } => base2.byte_len() + lsb1.byte_len(),
            Self::Q2Owned { base2 } => base2.byte_len(),
            Self::FlactV2 { layer, use_q3, .. } => {
                let b2 = layer.header.base2_stride as usize;
                let l1 = if *use_q3 && layer.header.has_lsb1() {
                    layer.header.lsb1_stride as usize
                } else {
                    0
                };
                b2 + l1
            }
        }
    }
}

/// Per-layer O(1) store for all RAM-resident experts (`RamQ4`, `RamQ3`, `RamQ2`) PLUS
/// pre-allocated per-layer mutable `Q2` (`RamQ2`), Top-K `Q2Half` (`RamQ2Half`), and `Sign1`
/// (`RamSign1`) slabs supporting zero-alloc O(1) swap dynamic promotion, free `RamQ2 -> RamQ2Half`
/// victim demotion, and LFU/LRU eviction!
pub struct CpuRamExpertStore {
    layers: Vec<Vec<Option<CpuRamExpert>>>,
    q2_pools: Vec<RwLock<Q2LayerPool>>,
    pub q2_half_pools: Vec<RwLock<Q2HalfLayerPool>>,
    sign1_pools: Vec<RwLock<Sign1LayerPool>>,
    num_experts: usize,
}

impl CpuRamExpertStore {
    pub fn new(num_layers: usize, num_experts: usize) -> Self {
        let layers = (0..num_layers)
            .map(|_| (0..num_experts).map(|_| None).collect())
            .collect();
        let q2_pools = (0..num_layers)
            .map(|_| RwLock::new(Q2LayerPool::new(num_experts)))
            .collect();
        let q2_half_pools = (0..num_layers)
            .map(|_| RwLock::new(Q2HalfLayerPool::new(0, 0, MOE_INTER / 2, num_experts)))
            .collect();
        let sign1_pools = (0..num_layers)
            .map(|_| RwLock::new(Sign1LayerPool::new(num_experts)))
            .collect();
        Self {
            layers,
            q2_pools,
            q2_half_pools,
            sign1_pools,
            num_experts,
        }
    }

    /// Initialize (or replace) `layer`'s `Q2HalfLayerPool` with `cap` pre-allocated Top-`half_inter`
    /// slots (`0..pinned` protected from dynamic eviction, `pinned..cap` dynamic LFU ring).
    pub fn init_q2_half_pool(
        &mut self,
        layer: usize,
        cap: usize,
        pinned: usize,
        half_inter: usize,
        num_experts: usize,
    ) {
        if self.q2_half_pools.len() <= layer {
            self.q2_half_pools.resize_with(layer + 1, || {
                RwLock::new(Q2HalfLayerPool::new(0, 0, half_inter, num_experts))
            });
        }
        self.q2_half_pools[layer] =
            RwLock::new(Q2HalfLayerPool::new(cap, pinned, half_inter, num_experts));
    }

    #[inline]
    pub fn q2_half_pool_capacity(&self, layer: usize) -> usize {
        self.q2_half_pools
            .get(layer)
            .map_or(0, |lk| lk.read().unwrap().capacity())
    }

    #[inline]
    pub fn q2_half_resident_count(&self, layer: usize) -> usize {
        self.q2_half_pools
            .get(layer)
            .map_or(0, |lk| lk.read().unwrap().resident_count())
    }

    /// Insert an initial `RamQ2Half` expert into `layer`'s next free slot via `extract_top_k_into`.
    pub fn insert_q2_half_initial_from_view(
        &self,
        layer: usize,
        eid: usize,
        src: &ExpertBase2View<'_>,
    ) -> Result<u32, String> {
        let Some(pool_lk) = self.q2_half_pools.get(layer) else {
            return Err(format!("layer {layer} out of range for q2_half_pools"));
        };
        pool_lk.write().unwrap().insert_initial_from_view(eid, src)
    }

    /// Dynamically promote (or demote from evicted `RamQ2`) a cold `SsdQ2` expert into `layer`'s
    /// `Q2HalfLayerPool` via zero-alloc `extract_top_k_into`, returning `Some((slot, evicted_eid))`
    /// when admitted and updating `residency` atomically.
    pub fn promote_q2_half_from_view(
        &self,
        layer: usize,
        eid: usize,
        src: &ExpertBase2View<'_>,
        residency: &ModelResidency,
    ) -> Result<Option<(u32, Option<usize>)>, String> {
        let Some(pool_lk) = self.q2_half_pools.get(layer) else {
            return Ok(None);
        };
        if eid >= self.num_experts || residency.tier(layer, eid) != ExpertTier::SsdQ2 {
            return Ok(None);
        }
        if self
            .layers
            .get(layer)
            .and_then(|l| l.get(eid))
            .is_some_and(Option::is_some)
        {
            return Ok(None);
        }
        let mut pool = pool_lk.write().unwrap();
        if pool.capacity() == 0 || eid >= pool.eid_to_slot.len() || pool.eid_to_slot[eid] != INVALID_SLOT {
            return Ok(None);
        }
        let incoming_hits = residency.hits(layer, eid);
        let Some((target_slot, victim_opt)) =
            pool.pick_target_slot(layer, incoming_hits, residency)
        else {
            return Ok(None);
        };

        pool.slots[target_slot].extract_top_k_into(src);

        if let Some(victim_eid) = victim_opt {
            residency.set_tier_atomic(layer, victim_eid, ExpertTier::SsdQ2, INVALID_SLOT);
            pool.eid_to_slot[victim_eid] = INVALID_SLOT;
        }
        pool.slot_to_eid[target_slot] = eid;
        pool.eid_to_slot[eid] = target_slot as u32;
        residency.set_tier_atomic(layer, eid, ExpertTier::RamQ2Half, target_slot as u32);

        Ok(Some((target_slot as u32, victim_opt)))
    }

    /// Pre-allocate `capacity` 4096-byte aligned `Base-2b` (`Q2`, `6.03 MiB`) cache slots for
    /// `layer`. Zero allocations happen during inference once the pool is allocated!
    pub fn allocate_q2_pool(&mut self, layer: usize, capacity: usize) -> Result<(), String> {
        let Some(pool_lk) = self.q2_pools.get(layer) else {
            return Err(format!("layer {layer} out of range for CpuRamExpertStore"));
        };
        let mut pool = pool_lk.write().unwrap();
        if capacity > pool.slots.len() {
            let add = capacity - pool.slots.len();
            pool.slots.reserve(add);
            pool.slot_to_eid.reserve(add);
            for _ in 0..add {
                pool.slots.push(OwnedBase2Expert::alloc_empty(HIDDEN, MOE_INTER)?);
                pool.slot_to_eid.push(usize::MAX);
            }
        }
        Ok(())
    }

    /// Pre-allocate `capacity_per_layer` `Q2` cache slots for every layer in the store.
    pub fn allocate_q2_pools_all(&mut self, capacity_per_layer: usize) -> Result<(), String> {
        for l in 0..self.q2_pools.len() {
            self.allocate_q2_pool(l, capacity_per_layer)?;
        }
        Ok(())
    }

    #[inline]
    pub fn q2_pool_capacity(&self, layer: usize) -> usize {
        self.q2_pools
            .get(layer)
            .map_or(0, |lk| lk.read().unwrap().capacity())
    }

    #[inline]
    pub fn q2_resident_count(&self, layer: usize) -> usize {
        self.q2_pools
            .get(layer)
            .map_or(0, |lk| lk.read().unwrap().resident_count())
    }

    /// Insert a `Base-2b` (`Q2`) expert into `layer`'s dynamic `Q2` pool, returning its assigned slot ID.
    pub fn insert_q2_pooled(
        &mut self,
        layer: usize,
        exp_id: usize,
        expert: OwnedBase2Expert,
    ) -> Result<u32, String> {
        let Some(pool_lk) = self.q2_pools.get(layer) else {
            return Err(format!("layer {layer} out of range for CpuRamExpertStore"));
        };
        if exp_id >= self.num_experts {
            return Err(format!(
                "exp_id {exp_id} out of range (num_experts={})",
                self.num_experts
            ));
        }
        let mut pool = pool_lk.write().unwrap();
        let existing = pool.eid_to_slot[exp_id];
        if existing != INVALID_SLOT {
            pool.slots[existing as usize] = expert;
            return Ok(existing);
        }
        if let Some(free_s) = pool.slot_to_eid.iter().position(|&e| e == usize::MAX) {
            pool.slots[free_s] = expert;
            pool.slot_to_eid[free_s] = exp_id;
            pool.eid_to_slot[exp_id] = free_s as u32;
            return Ok(free_s as u32);
        }
        let new_s = pool.slots.len();
        pool.slots.push(expert);
        pool.slot_to_eid.push(exp_id);
        pool.eid_to_slot[exp_id] = new_s as u32;
        Ok(new_s as u32)
    }

    /// Dynamically promote a cold SSD `.flact2` expert into `layer`'s pre-allocated `Q2` pool
    /// from a completed `ColdReadBatch` item:
    /// - Only promotes when `!cold_batch.item_is_sign1(item_idx)` and `residency.tier(layer, exp_id)`
    ///   is `ExpertTier::SsdQ2`, `ExpertTier::RamSign1`, or `ExpertTier::RamQ2Half` (sacred upgrade
    ///   `RamSign1`/`RamQ2Half -> RamQ2`).
    /// - When upgrading from `RamSign1`/`RamQ2Half -> RamQ2`, cleanly frees the expert's old pool
    ///   slot AFTER installing into `Q2LayerPool` and releasing the `q2_pools` lock (never nested).
    /// - Performs an **O(1) zero-alloc `AlignedBounceBuf` pointer swap** when buffer sizes match
    ///   (`BASE2_EXPERT_BYTES`), falling back to zero-alloc memcpy if sizes differ.
    /// - When evicting `victim_eid` with `zero_copy_swap == true` (so `cold_batch`'s swapped bounce
    ///   slot STILL holds `victim_eid`'s full `.flact2` weights!) and `q2_half_pools[layer]` has
    ///   `capacity() > 0`, **demotes `victim_eid` straight into `RamQ2Half`** via
    ///   `promote_q2_half_from_view` (ZERO SSD I/O!). Only leaves `victim_eid` at `SsdQ2` if
    ///   `q2_half_pools` is absent/empty or declines.
    pub fn promote_q2_from_cold_batch(
        &self,
        layer: usize,
        exp_id: usize,
        cold_batch: &ColdReadBatch,
        item_idx: usize,
        residency: &ModelResidency,
    ) -> Result<Option<Q2PromoteOutcome>, String> {
        if cold_batch.item_is_sign1(item_idx) {
            return Ok(None);
        }
        let Some(pool_lk) = self.q2_pools.get(layer) else {
            return Ok(None);
        };
        let Some(static_layer) = self.layers.get(layer) else {
            return Ok(None);
        };
        if exp_id >= self.num_experts {
            return Ok(None);
        }
        let cur_tier = residency.tier(layer, exp_id);
        if cur_tier != ExpertTier::SsdQ2
            && cur_tier != ExpertTier::RamSign1
            && cur_tier != ExpertTier::RamQ2Half
        {
            return Ok(None);
        }
        if static_layer.get(exp_id).is_some_and(Option::is_some) {
            return Ok(None);
        }
        let mut outcome = {
            let mut pool = pool_lk.write().unwrap();
            if pool.eid_to_slot[exp_id] != INVALID_SLOT {
                return Ok(None);
            }
            let incoming_hits = residency.hits(layer, exp_id);
            let Some((target_slot, victim_opt)) =
                pool.pick_target_slot(layer, incoming_hits, static_layer, residency)
            else {
                return Ok(None);
            };

            let zero_copy_swap = if cold_batch
                .try_swap_completed_buf(item_idx, pool.slots[target_slot].buf_mut())
            {
                true
            } else {
                let src = cold_batch.slot_slice(item_idx);
                let dst = pool.slots[target_slot].buf_mut().as_mut_slice();
                if src.len() < dst.len() {
                    return Err(format!(
                        "cold Base-2b slice too small for Q2 promotion: {} < {}",
                        src.len(),
                        dst.len()
                    ));
                }
                dst.copy_from_slice(&src[..dst.len()]);
                false
            };

            if let Some(victim_eid) = victim_opt {
                residency.set_tier_atomic(layer, victim_eid, ExpertTier::SsdQ2, INVALID_SLOT);
                pool.eid_to_slot[victim_eid] = INVALID_SLOT;
            }
            pool.slot_to_eid[target_slot] = exp_id;
            pool.eid_to_slot[exp_id] = target_slot as u32;
            residency.set_tier_atomic(layer, exp_id, ExpertTier::RamQ2, target_slot as u32);

            Q2PromoteOutcome {
                slot: target_slot as u32,
                evicted_eid: victim_opt,
                zero_copy_swap,
                demoted_to_q2_half: false,
            }
        };

        // Free the superseded `Sign1LayerPool` or `Q2HalfLayerPool` slot AFTER dropping `q2_pools`
        // lock (never nested, and done before victim demotion so any freed `RamQ2Half` slot is
        // immediately available for `victim_eid`!).
        if cur_tier == ExpertTier::RamSign1 {
            if let Some(sign1_lk) = self.sign1_pools.get(layer) {
                sign1_lk.write().unwrap().remove_expert(exp_id);
            }
        } else if cur_tier == ExpertTier::RamQ2Half {
            if let Some(q2_half_lk) = self.q2_half_pools.get(layer) {
                q2_half_lk.write().unwrap().remove_expert(exp_id);
            }
        }

        // FREE victim demotion (`RamQ2 (2048) -> RamQ2Half (K)`) with ZERO SSD I/O:
        // when `zero_copy_swap == true`, the swapped bounce buffer in `cold_batch` STILL holds
        // `victim_eid`'s full `.flact2` weights!
        if outcome.zero_copy_swap {
            if let Some(victim_eid) = outcome.evicted_eid {
                let has_q2_half = self
                    .q2_half_pools
                    .get(layer)
                    .is_some_and(|p| p.read().unwrap().capacity() > 0);
                if has_q2_half {
                    let victim_view = cold_batch.base2_view(cold_batch.slot_slice(item_idx));
                    if self
                        .promote_q2_half_from_view(layer, victim_eid, &victim_view, residency)?
                        .is_some()
                    {
                        outcome.demoted_to_q2_half = true;
                    }
                }
            }
        }

        Ok(Some(outcome))
    }

    /// Pre-allocate `capacity` 4096-byte aligned `Sign1` (`3.03125 MiB`) cache slots for `layer`.
    /// Zero allocations happen during inference once the pool is allocated!
    pub fn allocate_sign1_pool(&mut self, layer: usize, capacity: usize) -> Result<(), String> {
        let Some(pool_lk) = self.sign1_pools.get(layer) else {
            return Err(format!("layer {layer} out of range for CpuRamExpertStore"));
        };
        let mut pool = pool_lk.write().unwrap();
        if capacity > pool.slots.len() {
            let add = capacity - pool.slots.len();
            pool.slots.reserve(add);
            pool.slot_to_eid.reserve(add);
            for _ in 0..add {
                pool.slots.push(OwnedSign1Expert::alloc_empty(HIDDEN, MOE_INTER)?);
                pool.slot_to_eid.push(usize::MAX);
            }
        }
        Ok(())
    }

    /// Pre-allocate `capacity_per_layer` `Sign1` cache slots for every layer in the store.
    pub fn allocate_sign1_pools_all(&mut self, capacity_per_layer: usize) -> Result<(), String> {
        for l in 0..self.sign1_pools.len() {
            self.allocate_sign1_pool(l, capacity_per_layer)?;
        }
        Ok(())
    }

    #[inline]
    pub fn sign1_pool_capacity(&self, layer: usize) -> usize {
        self.sign1_pools
            .get(layer)
            .map_or(0, |lk| lk.read().unwrap().capacity())
    }

    #[inline]
    pub fn sign1_resident_count(&self, layer: usize) -> usize {
        self.sign1_pools
            .get(layer)
            .map_or(0, |lk| lk.read().unwrap().resident_count())
    }

    /// Remove `exp_id` from `layer`'s `Sign1` pool in O(1), freeing its slot for reuse.
    /// Does not modify `ModelResidency` (caller updates residency atomically).
    pub fn remove_sign1_expert(&self, layer: usize, exp_id: usize) -> bool {
        self.sign1_pools
            .get(layer)
            .is_some_and(|lk| lk.write().unwrap().remove_expert(exp_id).is_some())
    }

    /// Insert a static `Sign1` expert into `layer`'s `Sign1` pool, returning its assigned slot ID.
    pub fn insert_sign1(
        &mut self,
        layer: usize,
        exp_id: usize,
        expert: OwnedSign1Expert,
    ) -> Result<u32, String> {
        let Some(pool_lk) = self.sign1_pools.get(layer) else {
            return Err(format!("layer {layer} out of range for CpuRamExpertStore"));
        };
        if exp_id >= self.num_experts {
            return Err(format!(
                "exp_id {exp_id} out of range (num_experts={})",
                self.num_experts
            ));
        }
        let mut pool = pool_lk.write().unwrap();
        let existing = pool.eid_to_slot[exp_id];
        if existing != INVALID_SLOT {
            pool.slots[existing as usize] = expert;
            return Ok(existing);
        }
        if let Some(free_s) = pool.slot_to_eid.iter().position(|&e| e == usize::MAX) {
            pool.slots[free_s] = expert;
            pool.slot_to_eid[free_s] = exp_id;
            pool.eid_to_slot[exp_id] = free_s as u32;
            return Ok(free_s as u32);
        }
        let new_s = pool.slots.len();
        pool.slots.push(expert);
        pool.slot_to_eid.push(exp_id);
        pool.eid_to_slot[exp_id] = new_s as u32;
        Ok(new_s as u32)
    }

    /// Dynamically promote a cold SSD expert into `layer`'s pre-allocated `Sign1` pool from a
    /// completed `ColdReadBatch` item:
    /// - If reading `.flact1`: performs an **O(1) zero-alloc `AlignedBounceBuf` pointer swap**
    ///   when buffer sizes match (`SIGN1_EXPERT_BYTES`), or zero-alloc memcpy otherwise.
    /// - If reading `.flact2`: extracts `Sign1` directly into the victim slot (`extract_sign1_into_buf`,
    ///   ~0.1 ms, zero alloc!).
    /// - Never evicts `VramQ4`, `VramQ2`, `RamQ4`, `RamQ3`, or `RamQ2`; only uses free slots or
    ///   evicts the lowest `(hits, last_step)` `RamSign1` victim, updating `residency` atomically.
    pub fn promote_sign1_from_cold_batch(
        &self,
        layer: usize,
        exp_id: usize,
        cold_batch: &ColdReadBatch,
        item_idx: usize,
        residency: &ModelResidency,
    ) -> Result<Option<Sign1PromoteOutcome>, String> {
        let Some(pool_lk) = self.sign1_pools.get(layer) else {
            return Ok(None);
        };
        if exp_id >= self.num_experts || residency.tier(layer, exp_id) != ExpertTier::SsdQ2 {
            return Ok(None);
        }
        let mut pool = pool_lk.write().unwrap();
        if pool.eid_to_slot[exp_id] != INVALID_SLOT {
            return Ok(None);
        }
        let incoming_hits = residency.hits(layer, exp_id);
        let Some((target_slot, victim_opt)) =
            pool.pick_target_slot(layer, incoming_hits, residency)
        else {
            return Ok(None);
        };

        let zero_copy_swap = if cold_batch.item_is_sign1(item_idx) {
            if cold_batch.try_swap_completed_buf(item_idx, pool.slots[target_slot].buf_mut()) {
                true
            } else {
                let src = cold_batch.slot_slice(item_idx);
                let dst = pool.slots[target_slot].buf_mut().as_mut_slice();
                if src.len() < dst.len() {
                    return Err(format!(
                        "cold Sign1 slice too small for promotion: {} < {}",
                        src.len(),
                        dst.len()
                    ));
                }
                dst.copy_from_slice(&src[..dst.len()]);
                false
            }
        } else {
            let view = cold_batch.base2_view(cold_batch.slot_slice(item_idx));
            extract_sign1_into_buf(&view, pool.slots[target_slot].buf_mut().as_mut_slice())?;
            false
        };

        if let Some(victim_eid) = victim_opt {
            residency.set_tier_atomic(layer, victim_eid, ExpertTier::SsdQ2, INVALID_SLOT);
            pool.eid_to_slot[victim_eid] = INVALID_SLOT;
        }
        pool.slot_to_eid[target_slot] = exp_id;
        pool.eid_to_slot[exp_id] = target_slot as u32;
        residency.set_tier_atomic(layer, exp_id, ExpertTier::RamSign1, target_slot as u32);

        Ok(Some(Sign1PromoteOutcome {
            slot: target_slot as u32,
            evicted_eid: victim_opt,
            zero_copy_swap,
        }))
    }

    /// Dynamically promote a cold SSD expert directly from an `ExpertBase2View` (zero alloc).
    pub fn promote_sign1_from_base2(
        &self,
        layer: usize,
        exp_id: usize,
        view: &ExpertBase2View<'_>,
        residency: &ModelResidency,
    ) -> Result<Option<Sign1PromoteOutcome>, String> {
        let Some(pool_lk) = self.sign1_pools.get(layer) else {
            return Ok(None);
        };
        if exp_id >= self.num_experts || residency.tier(layer, exp_id) != ExpertTier::SsdQ2 {
            return Ok(None);
        }
        let mut pool = pool_lk.write().unwrap();
        if pool.eid_to_slot[exp_id] != INVALID_SLOT {
            return Ok(None);
        }
        let incoming_hits = residency.hits(layer, exp_id);
        let Some((target_slot, victim_opt)) =
            pool.pick_target_slot(layer, incoming_hits, residency)
        else {
            return Ok(None);
        };

        extract_sign1_into_buf(view, pool.slots[target_slot].buf_mut().as_mut_slice())?;

        if let Some(victim_eid) = victim_opt {
            residency.set_tier_atomic(layer, victim_eid, ExpertTier::SsdQ2, INVALID_SLOT);
            pool.eid_to_slot[victim_eid] = INVALID_SLOT;
        }
        pool.slot_to_eid[target_slot] = exp_id;
        pool.eid_to_slot[exp_id] = target_slot as u32;
        residency.set_tier_atomic(layer, exp_id, ExpertTier::RamSign1, target_slot as u32);

        Ok(Some(Sign1PromoteOutcome {
            slot: target_slot as u32,
            evicted_eid: victim_opt,
            zero_copy_swap: false,
        }))
    }

    pub fn insert_q4(&mut self, layer: usize, exp_id: usize, expert: Arc<CpuQ4Expert>) {
        if let Some(slot) = self.layers.get_mut(layer).and_then(|l| l.get_mut(exp_id)) {
            *slot = Some(CpuRamExpert::Q4(expert));
        }
    }

    pub fn insert_q3(
        &mut self,
        layer: usize,
        exp_id: usize,
        base2: Arc<OwnedBase2Expert>,
        lsb1: Arc<OwnedLsb1Expert>,
    ) {
        if let Some(slot) = self.layers.get_mut(layer).and_then(|l| l.get_mut(exp_id)) {
            *slot = Some(CpuRamExpert::Q3Owned { base2, lsb1 });
        }
    }

    pub fn insert_q2(&mut self, layer: usize, exp_id: usize, base2: Arc<OwnedBase2Expert>) {
        if let Some(slot) = self.layers.get_mut(layer).and_then(|l| l.get_mut(exp_id)) {
            *slot = Some(CpuRamExpert::Q2Owned { base2 });
        }
    }

    /// Copy one expert out of a `.flact2` mmap into pinned RAM (`Base-2b`, plus `LSB-1b` if `use_q3`).
    pub fn insert_copied_from_flact_v2(
        &mut self,
        layer: usize,
        exp_id: usize,
        flact: &FlactLayerV2,
        use_q3: bool,
    ) -> Result<(), String> {
        let base2 = Arc::new(OwnedBase2Expert::from_view(flact.expert_base2(exp_id))?);
        if use_q3 {
            let l1_view = flact
                .expert_lsb1(exp_id)
                .ok_or_else(|| format!("layer {layer} .flact2 has no LSB-1b plane"))?;
            let lsb1 = Arc::new(OwnedLsb1Expert::from_view(l1_view)?);
            self.insert_q3(layer, exp_id, base2, lsb1);
        } else {
            self.insert_q2(layer, exp_id, base2);
        }
        Ok(())
    }

    /// Bind all `RamQ2` and `RamQ3` experts in `layer` (according to `residency`) directly to a
    /// zero-copy memory-mapped `FlactLayerV2`.
    pub fn attach_flact_v2_layer(
        &mut self,
        layer: usize,
        flact: Arc<FlactLayerV2>,
        residency: &ModelResidency,
    ) {
        let Some(layer_slots) = self.layers.get_mut(layer) else {
            return;
        };
        let n = self.num_experts.min(flact.header.num_experts as usize);
        for (eid, slot) in layer_slots.iter_mut().enumerate().take(n) {
            match residency.tier(layer, eid) {
                ExpertTier::RamQ3 => {
                    *slot = Some(CpuRamExpert::FlactV2 {
                        layer: Arc::clone(&flact),
                        exp_id: eid,
                        use_q3: flact.header.has_lsb1(),
                    });
                }
                ExpertTier::RamQ2 => {
                    *slot = Some(CpuRamExpert::FlactV2 {
                        layer: Arc::clone(&flact),
                        exp_id: eid,
                        use_q3: false,
                    });
                }
                _ => {}
            }
        }
    }

    #[inline(always)]
    pub fn get(&self, layer: usize, exp_id: usize) -> Option<&CpuRamExpert> {
        self.layers
            .get(layer)
            .and_then(|l| l.get(exp_id))
            .and_then(Option::as_ref)
    }

    #[inline]
    pub fn contains_q2_pooled(&self, layer: usize, exp_id: usize) -> bool {
        self.q2_pools
            .get(layer)
            .is_some_and(|lk| lk.read().unwrap().contains(exp_id))
    }

    #[inline]
    pub fn contains_q2_half(&self, layer: usize, exp_id: usize) -> bool {
        self.q2_half_pools
            .get(layer)
            .is_some_and(|lk| lk.read().unwrap().contains(exp_id))
    }

    #[inline]
    pub fn contains_sign1(&self, layer: usize, exp_id: usize) -> bool {
        self.sign1_pools
            .get(layer)
            .is_some_and(|lk| lk.read().unwrap().contains(exp_id))
    }

    #[inline(always)]
    pub fn contains(&self, layer: usize, exp_id: usize) -> bool {
        self.get(layer, exp_id).is_some()
            || self.contains_q2_pooled(layer, exp_id)
            || self.contains_q2_half(layer, exp_id)
            || self.contains_sign1(layer, exp_id)
    }

    pub fn resident_bytes(&self) -> usize {
        let static_bytes: usize = self
            .layers
            .iter()
            .flat_map(|l| l.iter())
            .filter_map(Option::as_ref)
            .map(CpuRamExpert::byte_len)
            .sum();
        let q2_bytes: usize = self
            .q2_pools
            .iter()
            .map(|lk| lk.read().unwrap().byte_len())
            .sum();
        let q2_half_bytes: usize = self
            .q2_half_pools
            .iter()
            .map(|lk| lk.read().unwrap().ram_bytes())
            .sum();
        let sign1_bytes: usize = self
            .sign1_pools
            .iter()
            .map(|lk| lk.read().unwrap().byte_len())
            .sum();
        static_bytes + q2_bytes + q2_half_bytes + sign1_bytes
    }

    #[inline]
    pub fn ram_bytes(&self) -> usize {
        self.resident_bytes()
    }
}

// -------------------------------------------------------------------------
// x86_64 AVX2 + FMA + AVX-VNNI Kernels (B = 1..=8, Zero-Spill, 42+ GB/s)
// -------------------------------------------------------------------------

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
    while off < HIDDEN {
        let base = src.add(off);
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
    (total_u64 - (128i64 * HIDDEN as i64)) as i32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn permute_canon_to_q4_avx2(src: *const i8, dst: *mut i8) {
    use std::arch::x86_64::*;

    let shuf_eo = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
    );
    let mut off = 0usize;
    while off < HIDDEN {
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
unsafe fn stage3_reduce_unpermute_p23_avx2_range<const ADD_TO_OUT: bool>(
    p_base: *const f32,
    nt: usize,
    batch: usize,
    g0: usize,
    g1: usize,
    y_base: *mut f32,
) {
    use std::arch::x86_64::*;

    let stride_y = p23_partials_stride(batch);

    for t in 0..batch {
        let tok_off = t * HIDDEN;
        let dst_tok = y_base.add(tok_off);
        for g in g0..g1 {
            let g_off = tok_off + g * 128;
            let dst_g = dst_tok.add(g * 128);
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
                if ADD_TO_OUT {
                    _mm256_storeu_ps(d, _mm256_add_ps(_mm256_loadu_ps(d), c0));
                    _mm256_storeu_ps(d.add(8), _mm256_add_ps(_mm256_loadu_ps(d.add(8)), c1));
                    _mm256_storeu_ps(d.add(16), _mm256_add_ps(_mm256_loadu_ps(d.add(16)), c2));
                    _mm256_storeu_ps(d.add(24), _mm256_add_ps(_mm256_loadu_ps(d.add(24)), c3));
                } else {
                    _mm256_storeu_ps(d, c0);
                    _mm256_storeu_ps(d.add(8), c1);
                    _mm256_storeu_ps(d.add(16), c2);
                    _mm256_storeu_ps(d.add(24), c3);
                }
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

    let stride_y = batch * HIDDEN;
    let p_base = partials.as_ptr();
    let y_base = y_rot_out.as_mut_ptr();

    for t in 0..batch {
        let tok_off = t * HIDDEN;
        let dst_tok = y_base.add(tok_off);
        for g in 0..NUM_Q4_G64 {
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
#[inline]
unsafe fn dpbusd_vex(
    mut acc: std::arch::x86_64::__m256i,
    a_u8: std::arch::x86_64::__m256i,
    b_i8: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    // Force VEX-encoded AVX-VNNI (`c4 ...`) so generic x86-64 builds never promote to EVEX AVX-512VNNI (`62 ...`).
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
#[target_feature(enable = "avx2,fma,avxvnni")]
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
    // Single port-5 vpmovzxwd + two port-0/1 shifts (replaces 3 port-5 ops!).
    let r_lo = _mm256_cvtepu16_epi32(_mm_loadu_si128(l_ptr as *const __m128i));
    let r_hi = _mm256_slli_epi32(_mm256_srli_epi16(r_lo, 2), 16);
    _mm256_or_si256(r_lo, r_hi)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_p23_vnni_nt<const Q3: bool, const NT: usize>(
    b_ptr: *const u8,
    l_ptr: *const u8,
    sc: f32,
    xq: &QuantInputBatch,
    toks: &[usize],
    res: &mut [f32; MAX_BATCH],
) {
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

    let mut a0 = _mm256_setzero_si256();
    let mut a1 = _mm256_setzero_si256();
    let mut a2 = _mm256_setzero_si256();
    let mut a3 = _mm256_setzero_si256();
    // Dual accumulator bank for `NT == 3` (planes 1/3 -> `b0..b2`, planes 0/2 -> `a0..a2`),
    // eliminating the 3-acc VNNI latency dependency cliff at `B = 3`.
    let mut b0 = _mm256_setzero_si256();
    let mut b1 = _mm256_setzero_si256();
    let mut b2 = _mm256_setzero_si256();

    macro_rules! mac_plane {
        ($w:expr, $xo:expr, $plane:expr) => {{
            let w = $w;
            if NT == 1 {
                let xv = _mm256_load_si256(xp0.add($xo) as *const __m256i);
                match $plane {
                    0usize => a0 = dpbusd_vex(a0, w, xv),
                    1usize => a1 = dpbusd_vex(a1, w, xv),
                    2usize => a2 = dpbusd_vex(a2, w, xv),
                    _ => a3 = dpbusd_vex(a3, w, xv),
                }
            } else if NT == 2 {
                let x0 = _mm256_load_si256(xp0.add($xo) as *const __m256i);
                let x1 = _mm256_load_si256(xp1.add($xo) as *const __m256i);
                if ($plane & 1usize) == 0 {
                    a0 = dpbusd_vex(a0, w, x0);
                    a1 = dpbusd_vex(a1, w, x1);
                } else {
                    a2 = dpbusd_vex(a2, w, x0);
                    a3 = dpbusd_vex(a3, w, x1);
                }
            } else if NT == 3 {
                let x0 = _mm256_load_si256(xp0.add($xo) as *const __m256i);
                let x1 = _mm256_load_si256(xp1.add($xo) as *const __m256i);
                let x2 = _mm256_load_si256(xp2.add($xo) as *const __m256i);
                if ($plane & 1usize) == 0 {
                    a0 = dpbusd_vex(a0, w, x0);
                    a1 = dpbusd_vex(a1, w, x1);
                    a2 = dpbusd_vex(a2, w, x2);
                } else {
                    b0 = dpbusd_vex(b0, w, x0);
                    b1 = dpbusd_vex(b1, w, x1);
                    b2 = dpbusd_vex(b2, w, x2);
                }
            } else {
                a0 = dpbusd_vex(a0, w, _mm256_load_si256(xp0.add($xo) as *const __m256i));
                a1 = dpbusd_vex(a1, w, _mm256_load_si256(xp1.add($xo) as *const __m256i));
                a2 = dpbusd_vex(a2, w, _mm256_load_si256(xp2.add($xo) as *const __m256i));
                a3 = dpbusd_vex(a3, w, _mm256_load_si256(xp3.add($xo) as *const __m256i));
            }
        }};
    }

    // Unpack 1 plane at a time (`w` in 1 YMM instead of 4 live `w0..w3`) so `Q3` + 6-acc `NT = 3`
    // stays strictly inside 16 YMM registers with zero stack spills.
    let mut off = 0usize;
    while off < 1024 {
        let mut b = _mm256_loadu_si256(b_ptr.add(off) as *const __m256i);
        let mut r = if Q3 {
            expand_lsb16_to_32(l_ptr.add(off >> 1))
        } else {
            _mm256_setzero_si256()
        };
        let xbase = off * 4;

        // Plane 0
        let w = if Q3 {
            let c0 = _mm256_or_si256(
                _mm256_and_si256(_mm256_add_epi8(b, b), mask6),
                _mm256_and_si256(r, mask1),
            );
            _mm256_shuffle_epi8(lut, c0)
        } else {
            _mm256_shuffle_epi8(lut, _mm256_and_si256(b, mask3))
        };
        mac_plane!(w, xbase, 0usize);

        // Plane 1
        let w = if Q3 {
            let c1 = _mm256_or_si256(_mm256_and_si256(b, maskc), _mm256_and_si256(r, mask2));
            _mm256_shuffle_epi8(lut_alt, c1)
        } else {
            _mm256_shuffle_epi8(lut_alt, _mm256_and_si256(b, maskc))
        };
        mac_plane!(w, xbase + 32, 1usize);

        // Shift high nibbles down ONCE for Planes 2 & 3
        b = _mm256_srli_epi16(b, 4);
        if Q3 {
            r = _mm256_srli_epi16(r, 4);
        }

        // Plane 2
        let w = if Q3 {
            let c2 = _mm256_or_si256(
                _mm256_and_si256(_mm256_add_epi8(b, b), mask6),
                _mm256_and_si256(r, mask1),
            );
            _mm256_shuffle_epi8(lut, c2)
        } else {
            _mm256_shuffle_epi8(lut, _mm256_and_si256(b, mask3))
        };
        mac_plane!(w, xbase + 64, 2usize);

        // Plane 3
        let w = if Q3 {
            let c3 = _mm256_or_si256(_mm256_and_si256(b, maskc), _mm256_and_si256(r, mask2));
            _mm256_shuffle_epi8(lut_alt, c3)
        } else {
            _mm256_shuffle_epi8(lut_alt, _mm256_and_si256(b, maskc))
        };
        mac_plane!(w, xbase + 96, 3usize);

        off += 32;
    }

    let bias = if Q3 { LLOYD_Q3_U8_BIAS } else { PROG_BASE2_U8_BIAS };
    if NT == 1 {
        let sum = _mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3));
        res[t0] = ((hsum32(sum) - bias * xq.sum_x[t0]) as f32) * (sc * xq.inv_sc[t0]);
    } else if NT == 2 {
        res[t0] = ((hsum32(_mm256_add_epi32(a0, a2)) - bias * xq.sum_x[t0]) as f32)
            * (sc * xq.inv_sc[t0]);
        res[t1] = ((hsum32(_mm256_add_epi32(a1, a3)) - bias * xq.sum_x[t1]) as f32)
            * (sc * xq.inv_sc[t1]);
    } else if NT == 3 {
        res[t0] = ((hsum32(_mm256_add_epi32(a0, b0)) - bias * xq.sum_x[t0]) as f32)
            * (sc * xq.inv_sc[t0]);
        res[t1] = ((hsum32(_mm256_add_epi32(a1, b1)) - bias * xq.sum_x[t1]) as f32)
            * (sc * xq.inv_sc[t1]);
        res[t2] = ((hsum32(_mm256_add_epi32(a2, b2)) - bias * xq.sum_x[t2]) as f32)
            * (sc * xq.inv_sc[t2]);
    } else {
        res[t0] = ((hsum32(a0) - bias * xq.sum_x[t0]) as f32) * (sc * xq.inv_sc[t0]);
        res[t1] = ((hsum32(a1) - bias * xq.sum_x[t1]) as f32) * (sc * xq.inv_sc[t1]);
        res[t2] = ((hsum32(a2) - bias * xq.sum_x[t2]) as f32) * (sc * xq.inv_sc[t2]);
        res[t3] = ((hsum32(a3) - bias * xq.sum_x[t3]) as f32) * (sc * xq.inv_sc[t3]);
    }
}

/// 2-row fused VEX AVX-VNNI dot product for `Q2` (`HAS_LSB1 = false`) / `Q3` (`HAS_LSB1 = true`),
/// sharing every `xq.x_p23` L1d load across `(row_a, row_b)` and running 8 independent VNNI
/// accumulators at `NT = 1, 2, 4` (and 6 independent accumulators at `NT = 3`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot2_p23_vnni_nt<const NT: usize, const HAS_LSB1: bool>(
    ba_ptr: *const u8,
    la_ptr: *const u8,
    sc_a: f32,
    bb_ptr: *const u8,
    lb_ptr: *const u8,
    sc_b: f32,
    xq: &QuantInputBatch,
    toks: &[usize],
    res_a: &mut [f32; MAX_BATCH],
    res_b: &mut [f32; MAX_BATCH],
) {
    use flact_core::q23::{LLOYD_Q3_U8_BIAS, PROG_BASE2_U8_BIAS};
    use std::arch::x86_64::*;

    let lut = if HAS_LSB1 {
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
    let lut_alt = if HAS_LSB1 {
        _mm256_setr_epi8(
            0, 0, 7, 0, 12, 0, 16, 0, 20, 0, 24, 0, 29, 0, 36, 0,
            0, 0, 7, 0, 12, 0, 16, 0, 20, 0, 24, 0, 29, 0, 36, 0,
        )
    } else {
        _mm256_setzero_si256()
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

    let mut aa0 = _mm256_setzero_si256();
    let mut aa1 = _mm256_setzero_si256();
    let mut aa2 = _mm256_setzero_si256();
    let mut aa3 = _mm256_setzero_si256();
    let mut ab0 = _mm256_setzero_si256();
    let mut ab1 = _mm256_setzero_si256();
    let mut ab2 = _mm256_setzero_si256();
    let mut ab3 = _mm256_setzero_si256();

    macro_rules! mac2_plane {
        ($wa:expr, $wb:expr, $xo:expr, $plane:expr) => {{
            let wa = $wa;
            let wb = $wb;
            if NT == 1 {
                let xv = _mm256_load_si256(xp0.add($xo) as *const __m256i);
                match $plane {
                    0usize => {
                        aa0 = dpbusd_vex(aa0, wa, xv);
                        ab0 = dpbusd_vex(ab0, wb, xv);
                    }
                    1usize => {
                        aa1 = dpbusd_vex(aa1, wa, xv);
                        ab1 = dpbusd_vex(ab1, wb, xv);
                    }
                    2usize => {
                        aa2 = dpbusd_vex(aa2, wa, xv);
                        ab2 = dpbusd_vex(ab2, wb, xv);
                    }
                    _ => {
                        aa3 = dpbusd_vex(aa3, wa, xv);
                        ab3 = dpbusd_vex(ab3, wb, xv);
                    }
                }
            } else if NT == 2 {
                let x0 = _mm256_load_si256(xp0.add($xo) as *const __m256i);
                if ($plane & 1usize) == 0 {
                    aa0 = dpbusd_vex(aa0, wa, x0);
                    ab0 = dpbusd_vex(ab0, wb, x0);
                } else {
                    aa2 = dpbusd_vex(aa2, wa, x0);
                    ab2 = dpbusd_vex(ab2, wb, x0);
                }
                let x1 = _mm256_load_si256(xp1.add($xo) as *const __m256i);
                if ($plane & 1usize) == 0 {
                    aa1 = dpbusd_vex(aa1, wa, x1);
                    ab1 = dpbusd_vex(ab1, wb, x1);
                } else {
                    aa3 = dpbusd_vex(aa3, wa, x1);
                    ab3 = dpbusd_vex(ab3, wb, x1);
                }
            } else if NT == 3 {
                let x0 = _mm256_load_si256(xp0.add($xo) as *const __m256i);
                aa0 = dpbusd_vex(aa0, wa, x0);
                ab0 = dpbusd_vex(ab0, wb, x0);
                let x1 = _mm256_load_si256(xp1.add($xo) as *const __m256i);
                aa1 = dpbusd_vex(aa1, wa, x1);
                ab1 = dpbusd_vex(ab1, wb, x1);
                let x2 = _mm256_load_si256(xp2.add($xo) as *const __m256i);
                aa2 = dpbusd_vex(aa2, wa, x2);
                ab2 = dpbusd_vex(ab2, wb, x2);
            } else {
                let x0 = _mm256_load_si256(xp0.add($xo) as *const __m256i);
                aa0 = dpbusd_vex(aa0, wa, x0);
                ab0 = dpbusd_vex(ab0, wb, x0);
                let x1 = _mm256_load_si256(xp1.add($xo) as *const __m256i);
                aa1 = dpbusd_vex(aa1, wa, x1);
                ab1 = dpbusd_vex(ab1, wb, x1);
                let x2 = _mm256_load_si256(xp2.add($xo) as *const __m256i);
                aa2 = dpbusd_vex(aa2, wa, x2);
                ab2 = dpbusd_vex(ab2, wb, x2);
                let x3 = _mm256_load_si256(xp3.add($xo) as *const __m256i);
                aa3 = dpbusd_vex(aa3, wa, x3);
                ab3 = dpbusd_vex(ab3, wb, x3);
            }
        }};
    }

    let mut off = 0usize;
    while off < 1024 {
        let mut ba = _mm256_loadu_si256(ba_ptr.add(off) as *const __m256i);
        let mut bb = _mm256_loadu_si256(bb_ptr.add(off) as *const __m256i);
        let (mut ra, mut rb) = if HAS_LSB1 {
            (
                expand_lsb16_to_32(la_ptr.add(off >> 1)),
                expand_lsb16_to_32(lb_ptr.add(off >> 1)),
            )
        } else {
            (_mm256_setzero_si256(), _mm256_setzero_si256())
        };
        let xbase = off * 4;

        if HAS_LSB1 {
            // Plane 0
            let ca0 = _mm256_or_si256(
                _mm256_and_si256(_mm256_add_epi8(ba, ba), mask6),
                _mm256_and_si256(ra, mask1),
            );
            let cb0 = _mm256_or_si256(
                _mm256_and_si256(_mm256_add_epi8(bb, bb), mask6),
                _mm256_and_si256(rb, mask1),
            );
            mac2_plane!(
                _mm256_shuffle_epi8(lut, ca0),
                _mm256_shuffle_epi8(lut, cb0),
                xbase,
                0usize
            );

            // Plane 1
            let ca1 = _mm256_or_si256(_mm256_and_si256(ba, maskc), _mm256_and_si256(ra, mask2));
            let cb1 = _mm256_or_si256(_mm256_and_si256(bb, maskc), _mm256_and_si256(rb, mask2));
            mac2_plane!(
                _mm256_shuffle_epi8(lut_alt, ca1),
                _mm256_shuffle_epi8(lut_alt, cb1),
                xbase + 32,
                1usize
            );

            // Shift high nibbles down ONCE for Planes 2 & 3
            ba = _mm256_srli_epi16(ba, 4);
            bb = _mm256_srli_epi16(bb, 4);
            ra = _mm256_srli_epi16(ra, 4);
            rb = _mm256_srli_epi16(rb, 4);

            // Plane 2
            let ca2 = _mm256_or_si256(
                _mm256_and_si256(_mm256_add_epi8(ba, ba), mask6),
                _mm256_and_si256(ra, mask1),
            );
            let cb2 = _mm256_or_si256(
                _mm256_and_si256(_mm256_add_epi8(bb, bb), mask6),
                _mm256_and_si256(rb, mask1),
            );
            mac2_plane!(
                _mm256_shuffle_epi8(lut, ca2),
                _mm256_shuffle_epi8(lut, cb2),
                xbase + 64,
                2usize
            );

            // Plane 3
            let ca3 = _mm256_or_si256(_mm256_and_si256(ba, maskc), _mm256_and_si256(ra, mask2));
            let cb3 = _mm256_or_si256(_mm256_and_si256(bb, maskc), _mm256_and_si256(rb, mask2));
            mac2_plane!(
                _mm256_shuffle_epi8(lut_alt, ca3),
                _mm256_shuffle_epi8(lut_alt, cb3),
                xbase + 96,
                3usize
            );
        } else {
            // Q2 zero-spill path (`<= 15` live YMMs for ALL `NT = 1..=4`): uses ONLY `lut` and
            // `mask3` (2 constants instead of 4), shifting `(ba, bb)` right by 2 bits per plane
            // so `8 accs + 2 consts + 2 packed + 2 unpacked + 1 x = 15 YMMs <= 16` (zero spills!).
            let wa = _mm256_shuffle_epi8(lut, _mm256_and_si256(ba, mask3));
            let wb = _mm256_shuffle_epi8(lut, _mm256_and_si256(bb, mask3));
            mac2_plane!(wa, wb, xbase, 0usize);

            ba = _mm256_srli_epi16(ba, 2);
            bb = _mm256_srli_epi16(bb, 2);
            let wa = _mm256_shuffle_epi8(lut, _mm256_and_si256(ba, mask3));
            let wb = _mm256_shuffle_epi8(lut, _mm256_and_si256(bb, mask3));
            mac2_plane!(wa, wb, xbase + 32, 1usize);

            ba = _mm256_srli_epi16(ba, 2);
            bb = _mm256_srli_epi16(bb, 2);
            let wa = _mm256_shuffle_epi8(lut, _mm256_and_si256(ba, mask3));
            let wb = _mm256_shuffle_epi8(lut, _mm256_and_si256(bb, mask3));
            mac2_plane!(wa, wb, xbase + 64, 2usize);

            ba = _mm256_srli_epi16(ba, 2);
            bb = _mm256_srli_epi16(bb, 2);
            let wa = _mm256_shuffle_epi8(lut, _mm256_and_si256(ba, mask3));
            let wb = _mm256_shuffle_epi8(lut, _mm256_and_si256(bb, mask3));
            mac2_plane!(wa, wb, xbase + 96, 3usize);
        }

        off += 32;
    }

    let bias = if HAS_LSB1 {
        LLOYD_Q3_U8_BIAS
    } else {
        PROG_BASE2_U8_BIAS
    };
    if NT == 1 {
        let sa = _mm256_add_epi32(_mm256_add_epi32(aa0, aa1), _mm256_add_epi32(aa2, aa3));
        let sb = _mm256_add_epi32(_mm256_add_epi32(ab0, ab1), _mm256_add_epi32(ab2, ab3));
        let b0 = bias * xq.sum_x[t0];
        let is0 = xq.inv_sc[t0];
        res_a[t0] = ((hsum32(sa) - b0) as f32) * (sc_a * is0);
        res_b[t0] = ((hsum32(sb) - b0) as f32) * (sc_b * is0);
    } else if NT == 2 {
        let b0 = bias * xq.sum_x[t0];
        let is0 = xq.inv_sc[t0];
        res_a[t0] = ((hsum32(_mm256_add_epi32(aa0, aa2)) - b0) as f32) * (sc_a * is0);
        res_b[t0] = ((hsum32(_mm256_add_epi32(ab0, ab2)) - b0) as f32) * (sc_b * is0);
        let b1 = bias * xq.sum_x[t1];
        let is1 = xq.inv_sc[t1];
        res_a[t1] = ((hsum32(_mm256_add_epi32(aa1, aa3)) - b1) as f32) * (sc_a * is1);
        res_b[t1] = ((hsum32(_mm256_add_epi32(ab1, ab3)) - b1) as f32) * (sc_b * is1);
    } else {
        let b0 = bias * xq.sum_x[t0];
        let is0 = xq.inv_sc[t0];
        res_a[t0] = ((hsum32(aa0) - b0) as f32) * (sc_a * is0);
        res_b[t0] = ((hsum32(ab0) - b0) as f32) * (sc_b * is0);
        let b1 = bias * xq.sum_x[t1];
        let is1 = xq.inv_sc[t1];
        res_a[t1] = ((hsum32(aa1) - b1) as f32) * (sc_a * is1);
        res_b[t1] = ((hsum32(ab1) - b1) as f32) * (sc_b * is1);
        let b2 = bias * xq.sum_x[t2];
        let is2 = xq.inv_sc[t2];
        res_a[t2] = ((hsum32(aa2) - b2) as f32) * (sc_a * is2);
        res_b[t2] = ((hsum32(ab2) - b2) as f32) * (sc_b * is2);
        if NT >= 4 {
            let b3 = bias * xq.sum_x[t3];
            let is3 = xq.inv_sc[t3];
            res_a[t3] = ((hsum32(aa3) - b3) as f32) * (sc_a * is3);
            res_b[t3] = ((hsum32(ab3) - b3) as f32) * (sc_b * is3);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn dot2_p23_vnni_masked<const HAS_LSB1: bool>(
    ba_ptr: *const u8,
    la_ptr: *const u8,
    sc_a: f32,
    bb_ptr: *const u8,
    lb_ptr: *const u8,
    sc_b: f32,
    xq: &QuantInputBatch,
    toks: &[usize],
) -> ([f32; MAX_BATCH], [f32; MAX_BATCH]) {
    let mut res_a = [0.0f32; MAX_BATCH];
    let mut res_b = [0.0f32; MAX_BATCH];
    for chunk in toks.chunks(4) {
        match chunk.len() {
            1 => dot2_p23_vnni_nt::<1, HAS_LSB1>(
                ba_ptr, la_ptr, sc_a, bb_ptr, lb_ptr, sc_b, xq, chunk, &mut res_a, &mut res_b,
            ),
            2 => dot2_p23_vnni_nt::<2, HAS_LSB1>(
                ba_ptr, la_ptr, sc_a, bb_ptr, lb_ptr, sc_b, xq, chunk, &mut res_a, &mut res_b,
            ),
            3 => dot2_p23_vnni_nt::<3, HAS_LSB1>(
                ba_ptr, la_ptr, sc_a, bb_ptr, lb_ptr, sc_b, xq, chunk, &mut res_a, &mut res_b,
            ),
            _ => dot2_p23_vnni_nt::<4, HAS_LSB1>(
                ba_ptr, la_ptr, sc_a, bb_ptr, lb_ptr, sc_b, xq, chunk, &mut res_a, &mut res_b,
            ),
        }
    }
    (res_a, res_b)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
#[inline]
unsafe fn dot_p23_vnni_masked<const Q3: bool>(
    b_ptr: *const u8,
    l_ptr: *const u8,
    sc: f32,
    xq: &QuantInputBatch,
    toks: &[usize],
) -> [f32; MAX_BATCH] {
    let mut res = [0.0f32; MAX_BATCH];
    // Process in chunks of <= 4 tokens (1024 B row is L1d-hot on chunk 2 -> DDR5 read once, 0 spills!).
    for chunk in toks.chunks(4) {
        match chunk.len() {
            1 => dot_p23_vnni_nt::<Q3, 1>(b_ptr, l_ptr, sc, xq, chunk, &mut res),
            2 => dot_p23_vnni_nt::<Q3, 2>(b_ptr, l_ptr, sc, xq, chunk, &mut res),
            3 => dot_p23_vnni_nt::<Q3, 3>(b_ptr, l_ptr, sc, xq, chunk, &mut res),
            _ => dot_p23_vnni_nt::<Q3, 4>(b_ptr, l_ptr, sc, xq, chunk, &mut res),
        }
    }
    res
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn prefetch_range_t1(ptr: *const u8, bytes: usize) {
    use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T1};
    // 128 B stride halves prefetch instruction count and avoids flooding Golden Cove's
    // 8 LFBs/SMT thread while the adjacent-cache-line prefetcher covers the paired 64 B line.
    let mut off = 0usize;
    while off < bytes {
        _mm_prefetch(ptr.add(off) as *const i8, _MM_HINT_T1);
        off += 128;
    }
}

/// Build two 16-entry signed `i8` LUTs (`lut01` for neurons `0, 1` and `lut23` for neurons `2, 3`)
/// and shared dequantization scale `inv_sc` for zero-multiply 4-neuron `Q2` down-projection
/// (`axpy_q2_lut4_i8_masked`).
///
/// Scaling by `126.0 / max_abs` (instead of `127.0`) guarantees `|lut01[i] + lut23[j]| <= 127`
/// for all `(i, j)` even after `.round()`, making signed `i8` addition (`vpaddb`) strictly
/// overflow-free.
#[cfg(any(target_arch = "x86_64", test))]
#[inline]
fn build_q2_lut4_i8(
    coeffs: &[[f32; MAX_BATCH]],
    count: usize,
    tok: usize,
) -> ([i8; 16], [i8; 16], f32) {
    let c0 = coeffs[0][tok];
    let c1 = if count >= 2 { coeffs[1][tok] } else { 0.0 };
    let c2 = if count >= 3 { coeffs[2][tok] } else { 0.0 };
    let c3 = if count >= 4 { coeffs[3][tok] } else { 0.0 };
    let max_abs = 13.0 * (c0.abs() + c1.abs() + c2.abs() + c3.abs());
    if max_abs <= 1e-18 {
        return ([0i8; 16], [0i8; 16], 0.0);
    }
    let sc = 126.0 / max_abs;
    let inv_sc = max_abs / 126.0;
    let mut lut01 = [0i8; 16];
    let mut lut23 = [0i8; 16];
    for q1 in 0..4usize {
        let l1 = PROG_BASE2_I8[q1] as f32;
        let v1 = c1 * l1;
        let v3 = c3 * l1;
        for q0 in 0..4usize {
            let l0 = PROG_BASE2_I8[q0] as f32;
            let idx = q0 + 4 * q1;
            lut01[idx] = ((c0 * l0 + v1) * sc).round().clamp(-126.0, 126.0) as i8;
            if count > 2 {
                lut23[idx] = ((c2 * l0 + v3) * sc).round().clamp(-126.0, 126.0) as i8;
            }
        }
    }
    (lut01, lut23, inv_sc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_q2_lut4_i8_chunk_range<const TWO_PAIRS: bool, const NT_ACT: usize>(
    b_ptrs: [*const u8; 4],
    count: usize,
    act_y: &[*mut f32; 4],
    vluts01: &[std::arch::x86_64::__m256i; 4],
    vluts23: &[std::arch::x86_64::__m256i; 4],
    svs: &[std::arch::x86_64::__m256; 4],
    off_start: usize,
    off_end: usize,
) {
    use std::arch::x86_64::*;

    let mask03 = _mm256_set1_epi8(0x03);
    let mask0c = _mm256_set1_epi8(0x0C);

    // Hoist per-token LUTs, broadcast scales, and output pointers outside the `off` loop so
    // inner-loop branches and repeated broadcasts disappear completely.
    let y0 = act_y[0];
    let l01_0 = vluts01[0];
    let l23_0 = vluts23[0];
    let sv0 = svs[0];

    let y1 = if NT_ACT >= 2 { act_y[1] } else { y0 };
    let l01_1 = if NT_ACT >= 2 { vluts01[1] } else { l01_0 };
    let l23_1 = if NT_ACT >= 2 { vluts23[1] } else { l23_0 };
    let sv1 = if NT_ACT >= 2 { svs[1] } else { sv0 };

    let y2 = if NT_ACT >= 3 { act_y[2] } else { y0 };
    let l01_2 = if NT_ACT >= 3 { vluts01[2] } else { l01_0 };
    let l23_2 = if NT_ACT >= 3 { vluts23[2] } else { l23_0 };
    let sv2 = if NT_ACT >= 3 { svs[2] } else { sv0 };

    macro_rules! emit_q2_one {
        ($i01:expr, $i23:expr, $l01:expr, $l23:expr, $sv:expr, $yptr:expr, $yoff:expr) => {{
            let w32 = if TWO_PAIRS {
                _mm256_add_epi8(
                    _mm256_shuffle_epi8($l01, $i01),
                    _mm256_shuffle_epi8($l23, $i23),
                )
            } else {
                _mm256_shuffle_epi8($l01, $i01)
            };
            let lo128 = _mm256_castsi256_si128(w32);
            let hi128 = _mm256_extracti128_si256(w32, 1);
            let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo128));
            let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo128, 8)));
            let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi128));
            let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi128, 8)));
            let dst = $yptr.add($yoff);
            _mm256_storeu_ps(dst, _mm256_fmadd_ps(f0, $sv, _mm256_loadu_ps(dst)));
            _mm256_storeu_ps(
                dst.add(8),
                _mm256_fmadd_ps(f1, $sv, _mm256_loadu_ps(dst.add(8))),
            );
            _mm256_storeu_ps(
                dst.add(16),
                _mm256_fmadd_ps(f2, $sv, _mm256_loadu_ps(dst.add(16))),
            );
            _mm256_storeu_ps(
                dst.add(24),
                _mm256_fmadd_ps(f3, $sv, _mm256_loadu_ps(dst.add(24))),
            );
        }};
    }

    macro_rules! emit_q2_plane {
        ($idx01:expr, $idx23:expr, $yoff:expr) => {{
            let i01 = $idx01;
            let i23 = $idx23;
            emit_q2_one!(i01, i23, l01_0, l23_0, sv0, y0, $yoff);
            if NT_ACT >= 2 {
                emit_q2_one!(i01, i23, l01_1, l23_1, sv1, y1, $yoff);
            }
            if NT_ACT >= 3 {
                emit_q2_one!(i01, i23, l01_2, l23_2, sv2, y2, $yoff);
            }
            if NT_ACT >= 4 {
                emit_q2_one!(i01, i23, vluts01[3], vluts23[3], svs[3], act_y[3], $yoff);
            }
        }};
    }

    let mut off = off_start;
    while off < off_end {
        let mut b0 = _mm256_loadu_si256(b_ptrs[0].add(off) as *const __m256i);
        let mut b1 = if count >= 2 {
            _mm256_loadu_si256(b_ptrs[1].add(off) as *const __m256i)
        } else {
            _mm256_setzero_si256()
        };
        let mut b2 = if TWO_PAIRS {
            _mm256_loadu_si256(b_ptrs[2].add(off) as *const __m256i)
        } else {
            _mm256_setzero_si256()
        };
        let mut b3 = if TWO_PAIRS && count >= 4 {
            _mm256_loadu_si256(b_ptrs[3].add(off) as *const __m256i)
        } else {
            _mm256_setzero_si256()
        };
        let ybase = off * 4;

        // Plane 0 (ybase + 0): (b0 & 0x03) | ((b1 << 2) & 0x0C)
        let idx01_p0 = _mm256_or_si256(
            _mm256_and_si256(b0, mask03),
            _mm256_and_si256(_mm256_slli_epi16(b1, 2), mask0c),
        );
        let idx23_p0 = if TWO_PAIRS {
            _mm256_or_si256(
                _mm256_and_si256(b2, mask03),
                _mm256_and_si256(_mm256_slli_epi16(b3, 2), mask0c),
            )
        } else {
            _mm256_setzero_si256()
        };
        emit_q2_plane!(idx01_p0, idx23_p0, ybase);

        // Plane 1 (ybase + 32): ((b0 >> 2) & 0x03) | (b1 & 0x0C)
        let idx01_p1 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16(b0, 2), mask03),
            _mm256_and_si256(b1, mask0c),
        );
        let idx23_p1 = if TWO_PAIRS {
            _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(b2, 2), mask03),
                _mm256_and_si256(b3, mask0c),
            )
        } else {
            _mm256_setzero_si256()
        };
        emit_q2_plane!(idx01_p1, idx23_p1, ybase + 32);

        // Shift high nibbles down ONCE for Planes 2 & 3 (cross-byte bits masked strictly below)
        b0 = _mm256_srli_epi16(b0, 4);
        b1 = _mm256_srli_epi16(b1, 4);
        if TWO_PAIRS {
            b2 = _mm256_srli_epi16(b2, 4);
            b3 = _mm256_srli_epi16(b3, 4);
        }

        // Plane 2 (ybase + 64): (b0_hi & 0x03) | ((b1_hi << 2) & 0x0C)
        let idx01_p2 = _mm256_or_si256(
            _mm256_and_si256(b0, mask03),
            _mm256_and_si256(_mm256_slli_epi16(b1, 2), mask0c),
        );
        let idx23_p2 = if TWO_PAIRS {
            _mm256_or_si256(
                _mm256_and_si256(b2, mask03),
                _mm256_and_si256(_mm256_slli_epi16(b3, 2), mask0c),
            )
        } else {
            _mm256_setzero_si256()
        };
        emit_q2_plane!(idx01_p2, idx23_p2, ybase + 64);

        // Plane 3 (ybase + 96): ((b0_hi >> 2) & 0x03) | (b1_hi & 0x0C)
        let idx01_p3 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16(b0, 2), mask03),
            _mm256_and_si256(b1, mask0c),
        );
        let idx23_p3 = if TWO_PAIRS {
            _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(b2, 2), mask03),
                _mm256_and_si256(b3, mask0c),
            )
        } else {
            _mm256_setzero_si256()
        };
        emit_q2_plane!(idx01_p3, idx23_p3, ybase + 96);

        off += 32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn axpy_q2_lut4_i8_dispatch_range(
    b_ptrs: [*const u8; 4],
    count: usize,
    n_act: usize,
    act_y: &[*mut f32; 4],
    vluts01: &[std::arch::x86_64::__m256i; 4],
    vluts23: &[std::arch::x86_64::__m256i; 4],
    svs: &[std::arch::x86_64::__m256; 4],
    off_start: usize,
    off_end: usize,
) {
    if count <= 2 {
        match n_act {
            1 => axpy_q2_lut4_i8_chunk_range::<false, 1>(
                b_ptrs, count, act_y, vluts01, vluts23, svs, off_start, off_end,
            ),
            2 => axpy_q2_lut4_i8_chunk_range::<false, 2>(
                b_ptrs, count, act_y, vluts01, vluts23, svs, off_start, off_end,
            ),
            3 => axpy_q2_lut4_i8_chunk_range::<false, 3>(
                b_ptrs, count, act_y, vluts01, vluts23, svs, off_start, off_end,
            ),
            4 => axpy_q2_lut4_i8_chunk_range::<false, 4>(
                b_ptrs, count, act_y, vluts01, vluts23, svs, off_start, off_end,
            ),
            _ => {}
        }
    } else {
        match n_act {
            1 => axpy_q2_lut4_i8_chunk_range::<true, 1>(
                b_ptrs, count, act_y, vluts01, vluts23, svs, off_start, off_end,
            ),
            2 => axpy_q2_lut4_i8_chunk_range::<true, 2>(
                b_ptrs, count, act_y, vluts01, vluts23, svs, off_start, off_end,
            ),
            3 => axpy_q2_lut4_i8_chunk_range::<true, 3>(
                b_ptrs, count, act_y, vluts01, vluts23, svs, off_start, off_end,
            ),
            4 => axpy_q2_lut4_i8_chunk_range::<true, 4>(
                b_ptrs, count, act_y, vluts01, vluts23, svs, off_start, off_end,
            ),
            _ => {}
        }
    }
}

/// Zero-multiply 4-neuron pair-LUT `vpshufb` `i8` AVX2+FMA down-projection for `Q2` (`Base-2b`).
/// Loads `b0..b3` ONCE per 32 B chunk, computes shared 4-bit pair indices ONCE across all active
/// tokens, and evaluates 1 `vpshufb` (`count <= 2`) or 2 `vpshufb` + 1 `vpaddb` (`count == 3..=4`)
/// with ZERO integer multiplies, ZERO signed `i8` wrap-around, and ZERO inner-loop zero-checks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_q2_lut4_i8_masked(
    b_ptrs: [*const u8; 4],
    coeffs: [[f32; MAX_BATCH]; 4],
    count: usize,
    toks: &[usize],
    y_perm: *mut f32,
) {
    use std::arch::x86_64::*;

    if count == 0 {
        return;
    }

    for chunk in toks.chunks(4) {
        let mut vluts01 = [_mm256_setzero_si256(); 4];
        let mut vluts23 = [_mm256_setzero_si256(); 4];
        let mut svs = [_mm256_setzero_ps(); 4];
        let mut act_y = [ptr::null_mut::<f32>(); 4];
        let mut n_act = 0usize;
        for &tok in chunk {
            let (l01, l23, isc) = build_q2_lut4_i8(&coeffs, count, tok);
            if isc != 0.0 {
                let a = _mm_loadu_si128(l01.as_ptr() as *const __m128i);
                vluts01[n_act] = _mm256_set_m128i(a, a);
                if count > 2 {
                    let b = _mm_loadu_si128(l23.as_ptr() as *const __m128i);
                    vluts23[n_act] = _mm256_set_m128i(b, b);
                }
                svs[n_act] = _mm256_set1_ps(isc);
                act_y[n_act] = y_perm.add(tok * HIDDEN);
                n_act += 1;
            }
        }
        if n_act == 0 {
            continue;
        }
        axpy_q2_lut4_i8_dispatch_range(
            b_ptrs, count, n_act, &act_y, &vluts01, &vluts23, &svs, 0, 1024,
        );
    }
}

/// L1d-tiled `M <= 16` (up to 4 groups of 4 neurons) zero-multiply `Q2` down-projection.
/// Precomputes the per-group `i8` LUTs ONCE, then sweeps `y_perm` in L1d-resident `256`-float
/// (`64 B` weight-chunk = `1 KiB`/token) tiles across all active groups in exact neuron order
/// (`g = 0..n_groups`) — 100% bit-exact vs sequential 4-neuron calls while cutting `local_y`
/// L2 read+write traffic by 4x.
#[cfg(all(target_arch = "x86_64", test))]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_q2_lut4_i8_masked_m16(
    b_ptrs: &[*const u8; 16],
    coeffs: &[[f32; MAX_BATCH]; 16],
    count_total: usize,
    toks: &[usize],
    y_perm: *mut f32,
) {
    use std::arch::x86_64::*;

    if count_total == 0 {
        return;
    }
    if count_total <= 4 {
        let mut bp = [ptr::null::<u8>(); 4];
        let mut cc = [[0.0f32; MAX_BATCH]; 4];
        for m in 0..count_total {
            bp[m] = b_ptrs[m];
            cc[m] = coeffs[m];
        }
        axpy_q2_lut4_i8_masked(bp, cc, count_total, toks, y_perm);
        return;
    }

    let n_groups = count_total.div_ceil(4);
    debug_assert!(n_groups <= 4);

    let mut grp_b = [[ptr::null::<u8>(); 4]; 4];
    let mut grp_cnt = [0usize; 4];
    for g in 0..n_groups {
        let base = g * 4;
        let cnt = (count_total - base).min(4);
        grp_cnt[g] = cnt;
        for m in 0..cnt {
            grp_b[g][m] = b_ptrs[base + m];
        }
    }

    for chunk in toks.chunks(4) {
        let mut grp_vluts01 = [[_mm256_setzero_si256(); 4]; 4];
        let mut grp_vluts23 = [[_mm256_setzero_si256(); 4]; 4];
        let mut grp_svs = [[_mm256_setzero_ps(); 4]; 4];
        let mut grp_act_y = [[ptr::null_mut::<f32>(); 4]; 4];
        let mut grp_n_act = [0usize; 4];
        let mut any_group_active = false;

        for g in 0..n_groups {
            let base = g * 4;
            let cnt = grp_cnt[g];
            let g_coeffs = &coeffs[base..base + cnt];
            let mut n_act = 0usize;
            for &tok in chunk {
                let (l01, l23, isc) = build_q2_lut4_i8(g_coeffs, cnt, tok);
                if isc != 0.0 {
                    let a = _mm_loadu_si128(l01.as_ptr() as *const __m128i);
                    grp_vluts01[g][n_act] = _mm256_set_m128i(a, a);
                    if cnt > 2 {
                        let b = _mm_loadu_si128(l23.as_ptr() as *const __m128i);
                        grp_vluts23[g][n_act] = _mm256_set_m128i(b, b);
                    }
                    grp_svs[g][n_act] = _mm256_set1_ps(isc);
                    grp_act_y[g][n_act] = y_perm.add(tok * HIDDEN);
                    n_act += 1;
                }
            }
            grp_n_act[g] = n_act;
            if n_act > 0 {
                any_group_active = true;
            }
        }

        if !any_group_active {
            continue;
        }

        // Sweep `local_y` in L1d-resident 256-float tiles (`64 B` of weight row = `1 KiB`/token).
        let mut tile_off = 0usize;
        while tile_off < 1024 {
            let tile_end = tile_off + 64;
            for g in 0..n_groups {
                let n_act = grp_n_act[g];
                if n_act == 0 {
                    continue;
                }
                axpy_q2_lut4_i8_dispatch_range(
                    grp_b[g],
                    grp_cnt[g],
                    n_act,
                    &grp_act_y[g],
                    &grp_vluts01[g],
                    &grp_vluts23[g],
                    &grp_svs[g],
                    tile_off,
                    tile_end,
                );
            }
            tile_off = tile_end;
        }
    }
}

/// Build four 16-entry signed `i8` pair LUTs (`luts[0..4]` for neuron pairs `(0,1),(2,3),(4,5),(6,7)`)
/// and shared dequantization scale `inv_sc` for 8-neuron `Q2` down-projection (`axpy_q2_lut8_i8_masked_m16`).
///
/// Scaling by `124.0 / (13.0 * sum_{m=0..7} |c_m|)` guarantees that the signed `i8` sum of all 4
/// rounded pair lookups satisfies `|sum| <= 124 + 4 * 0.5 = 126 <= 127` (and every intermediate
/// pairwise sum satisfies `<= 125 <= 127`), making `vpaddb` strictly overflow-free.
#[cfg(any(target_arch = "x86_64", test))]
#[inline]
fn build_q2_lut8_i8(
    coeffs: &[[f32; MAX_BATCH]],
    count: usize,
    tok: usize,
) -> ([[i8; 16]; 4], f32) {
    let mut c = [0.0f32; 8];
    let mut sum_abs = 0.0f32;
    let n = count.min(8);
    for m in 0..n {
        let v = coeffs[m][tok];
        c[m] = v;
        sum_abs += v.abs();
    }
    let max_abs = 13.0 * sum_abs;
    if max_abs <= 1e-18 {
        return ([[0i8; 16]; 4], 0.0);
    }
    let sc = 124.0 / max_abs;
    let inv_sc = max_abs / 124.0;
    let mut luts = [[0i8; 16]; 4];
    for q1 in 0..4usize {
        let l1 = PROG_BASE2_I8[q1] as f32;
        let v1 = c[1] * l1;
        let v3 = c[3] * l1;
        let v5 = c[5] * l1;
        let v7 = c[7] * l1;
        for q0 in 0..4usize {
            let l0 = PROG_BASE2_I8[q0] as f32;
            let idx = q0 + 4 * q1;
            luts[0][idx] = ((c[0] * l0 + v1) * sc).round().clamp(-124.0, 124.0) as i8;
            if n > 2 {
                luts[1][idx] = ((c[2] * l0 + v3) * sc).round().clamp(-124.0, 124.0) as i8;
            }
            if n > 4 {
                luts[2][idx] = ((c[4] * l0 + v5) * sc).round().clamp(-124.0, 124.0) as i8;
            }
            if n > 6 {
                luts[3][idx] = ((c[6] * l0 + v7) * sc).round().clamp(-124.0, 124.0) as i8;
            }
        }
    }
    (luts, inv_sc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn axpy_q2_lut8_i8_chunk_range<const NT_ACT: usize>(
    b_ptrs: [*const u8; 8],
    act_y: &[*mut f32; 4],
    vluts01: &[std::arch::x86_64::__m256i; 4],
    vluts23: &[std::arch::x86_64::__m256i; 4],
    vluts45: &[std::arch::x86_64::__m256i; 4],
    vluts67: &[std::arch::x86_64::__m256i; 4],
    svs: &[std::arch::x86_64::__m256; 4],
    off_start: usize,
    off_end: usize,
) {
    use std::arch::x86_64::*;

    let mask03 = _mm256_set1_epi8(0x03);
    let mask0c = _mm256_set1_epi8(0x0C);

    // Hoist `t = 0, 1, 2` LUTs, scales, and output pointers outside the `off` loop so `B = 1..=3`
    // execute with zero redundant stack loads in the inner plane loop.
    let y0 = act_y[0];
    let l01_0 = vluts01[0];
    let l23_0 = vluts23[0];
    let l45_0 = vluts45[0];
    let l67_0 = vluts67[0];
    let sv0 = svs[0];

    let y1 = if NT_ACT >= 2 { act_y[1] } else { y0 };
    let l01_1 = if NT_ACT >= 2 { vluts01[1] } else { l01_0 };
    let l23_1 = if NT_ACT >= 2 { vluts23[1] } else { l23_0 };
    let l45_1 = if NT_ACT >= 2 { vluts45[1] } else { l45_0 };
    let l67_1 = if NT_ACT >= 2 { vluts67[1] } else { l67_0 };
    let sv1 = if NT_ACT >= 2 { svs[1] } else { sv0 };

    let y2 = if NT_ACT >= 3 { act_y[2] } else { y0 };
    let l01_2 = if NT_ACT >= 3 { vluts01[2] } else { l01_0 };
    let l23_2 = if NT_ACT >= 3 { vluts23[2] } else { l23_0 };
    let l45_2 = if NT_ACT >= 3 { vluts45[2] } else { l45_0 };
    let l67_2 = if NT_ACT >= 3 { vluts67[2] } else { l67_0 };
    let sv2 = if NT_ACT >= 3 { svs[2] } else { sv0 };

    macro_rules! emit_q2_lut8_one {
        ($i01:expr, $i23:expr, $i45:expr, $i67:expr, $l01:expr, $l23:expr, $l45:expr, $l67:expr, $sv:expr, $yptr:expr, $yoff:expr) => {{
            let w0123 = _mm256_add_epi8(
                _mm256_shuffle_epi8($l01, $i01),
                _mm256_shuffle_epi8($l23, $i23),
            );
            let w4567 = _mm256_add_epi8(
                _mm256_shuffle_epi8($l45, $i45),
                _mm256_shuffle_epi8($l67, $i67),
            );
            let w32 = _mm256_add_epi8(w0123, w4567);
            let lo128 = _mm256_castsi256_si128(w32);
            let hi128 = _mm256_extracti128_si256(w32, 1);
            let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo128));
            let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo128, 8)));
            let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi128));
            let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi128, 8)));
            let dst = $yptr.add($yoff);
            _mm256_storeu_ps(dst, _mm256_fmadd_ps(f0, $sv, _mm256_loadu_ps(dst)));
            _mm256_storeu_ps(
                dst.add(8),
                _mm256_fmadd_ps(f1, $sv, _mm256_loadu_ps(dst.add(8))),
            );
            _mm256_storeu_ps(
                dst.add(16),
                _mm256_fmadd_ps(f2, $sv, _mm256_loadu_ps(dst.add(16))),
            );
            _mm256_storeu_ps(
                dst.add(24),
                _mm256_fmadd_ps(f3, $sv, _mm256_loadu_ps(dst.add(24))),
            );
        }};
    }

    macro_rules! emit_q2_lut8_plane {
        ($i01:expr, $i23:expr, $i45:expr, $i67:expr, $yoff:expr) => {{
            let i01 = $i01;
            let i23 = $i23;
            let i45 = $i45;
            let i67 = $i67;
            emit_q2_lut8_one!(i01, i23, i45, i67, l01_0, l23_0, l45_0, l67_0, sv0, y0, $yoff);
            if NT_ACT >= 2 {
                emit_q2_lut8_one!(i01, i23, i45, i67, l01_1, l23_1, l45_1, l67_1, sv1, y1, $yoff);
            }
            if NT_ACT >= 3 {
                emit_q2_lut8_one!(i01, i23, i45, i67, l01_2, l23_2, l45_2, l67_2, sv2, y2, $yoff);
            }
            if NT_ACT >= 4 {
                emit_q2_lut8_one!(
                    i01,
                    i23,
                    i45,
                    i67,
                    vluts01[3],
                    vluts23[3],
                    vluts45[3],
                    vluts67[3],
                    svs[3],
                    act_y[3],
                    $yoff
                );
            }
        }};
    }

    let mut off = off_start;
    while off < off_end {
        let mut b0 = _mm256_loadu_si256(b_ptrs[0].add(off) as *const __m256i);
        let mut b1 = _mm256_loadu_si256(b_ptrs[1].add(off) as *const __m256i);
        let mut b2 = _mm256_loadu_si256(b_ptrs[2].add(off) as *const __m256i);
        let mut b3 = _mm256_loadu_si256(b_ptrs[3].add(off) as *const __m256i);
        let mut b4 = _mm256_loadu_si256(b_ptrs[4].add(off) as *const __m256i);
        let mut b5 = _mm256_loadu_si256(b_ptrs[5].add(off) as *const __m256i);
        let mut b6 = _mm256_loadu_si256(b_ptrs[6].add(off) as *const __m256i);
        let mut b7 = _mm256_loadu_si256(b_ptrs[7].add(off) as *const __m256i);
        let ybase = off * 4;

        // Plane 0 (ybase + 0)
        let idx01_p0 = _mm256_or_si256(
            _mm256_and_si256(b0, mask03),
            _mm256_and_si256(_mm256_slli_epi16(b1, 2), mask0c),
        );
        let idx23_p0 = _mm256_or_si256(
            _mm256_and_si256(b2, mask03),
            _mm256_and_si256(_mm256_slli_epi16(b3, 2), mask0c),
        );
        let idx45_p0 = _mm256_or_si256(
            _mm256_and_si256(b4, mask03),
            _mm256_and_si256(_mm256_slli_epi16(b5, 2), mask0c),
        );
        let idx67_p0 = _mm256_or_si256(
            _mm256_and_si256(b6, mask03),
            _mm256_and_si256(_mm256_slli_epi16(b7, 2), mask0c),
        );
        emit_q2_lut8_plane!(idx01_p0, idx23_p0, idx45_p0, idx67_p0, ybase);

        // Plane 1 (ybase + 32)
        let idx01_p1 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16(b0, 2), mask03),
            _mm256_and_si256(b1, mask0c),
        );
        let idx23_p1 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16(b2, 2), mask03),
            _mm256_and_si256(b3, mask0c),
        );
        let idx45_p1 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16(b4, 2), mask03),
            _mm256_and_si256(b5, mask0c),
        );
        let idx67_p1 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16(b6, 2), mask03),
            _mm256_and_si256(b7, mask0c),
        );
        emit_q2_lut8_plane!(idx01_p1, idx23_p1, idx45_p1, idx67_p1, ybase + 32);

        // Shift high nibbles down ONCE for Planes 2 & 3
        b0 = _mm256_srli_epi16(b0, 4);
        b1 = _mm256_srli_epi16(b1, 4);
        b2 = _mm256_srli_epi16(b2, 4);
        b3 = _mm256_srli_epi16(b3, 4);
        b4 = _mm256_srli_epi16(b4, 4);
        b5 = _mm256_srli_epi16(b5, 4);
        b6 = _mm256_srli_epi16(b6, 4);
        b7 = _mm256_srli_epi16(b7, 4);

        // Plane 2 (ybase + 64)
        let idx01_p2 = _mm256_or_si256(
            _mm256_and_si256(b0, mask03),
            _mm256_and_si256(_mm256_slli_epi16(b1, 2), mask0c),
        );
        let idx23_p2 = _mm256_or_si256(
            _mm256_and_si256(b2, mask03),
            _mm256_and_si256(_mm256_slli_epi16(b3, 2), mask0c),
        );
        let idx45_p2 = _mm256_or_si256(
            _mm256_and_si256(b4, mask03),
            _mm256_and_si256(_mm256_slli_epi16(b5, 2), mask0c),
        );
        let idx67_p2 = _mm256_or_si256(
            _mm256_and_si256(b6, mask03),
            _mm256_and_si256(_mm256_slli_epi16(b7, 2), mask0c),
        );
        emit_q2_lut8_plane!(idx01_p2, idx23_p2, idx45_p2, idx67_p2, ybase + 64);

        // Plane 3 (ybase + 96)
        let idx01_p3 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16(b0, 2), mask03),
            _mm256_and_si256(b1, mask0c),
        );
        let idx23_p3 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16(b2, 2), mask03),
            _mm256_and_si256(b3, mask0c),
        );
        let idx45_p3 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16(b4, 2), mask03),
            _mm256_and_si256(b5, mask0c),
        );
        let idx67_p3 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16(b6, 2), mask03),
            _mm256_and_si256(b7, mask0c),
        );
        emit_q2_lut8_plane!(idx01_p3, idx23_p3, idx45_p3, idx67_p3, ybase + 96);

        off += 32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn axpy_q2_lut8_i8_dispatch_range(
    b_ptrs: [*const u8; 8],
    n_act: usize,
    act_y: &[*mut f32; 4],
    vluts01: &[std::arch::x86_64::__m256i; 4],
    vluts23: &[std::arch::x86_64::__m256i; 4],
    vluts45: &[std::arch::x86_64::__m256i; 4],
    vluts67: &[std::arch::x86_64::__m256i; 4],
    svs: &[std::arch::x86_64::__m256; 4],
    off_start: usize,
    off_end: usize,
) {
    match n_act {
        1 => axpy_q2_lut8_i8_chunk_range::<1>(
            b_ptrs, act_y, vluts01, vluts23, vluts45, vluts67, svs, off_start, off_end,
        ),
        2 => axpy_q2_lut8_i8_chunk_range::<2>(
            b_ptrs, act_y, vluts01, vluts23, vluts45, vluts67, svs, off_start, off_end,
        ),
        3 => axpy_q2_lut8_i8_chunk_range::<3>(
            b_ptrs, act_y, vluts01, vluts23, vluts45, vluts67, svs, off_start, off_end,
        ),
        4 => axpy_q2_lut8_i8_chunk_range::<4>(
            b_ptrs, act_y, vluts01, vluts23, vluts45, vluts67, svs, off_start, off_end,
        ),
        _ => {}
    }
}

/// 8-neuron `LUT8` `i8` L1d-tiled `M <= 16` (`2` groups of 8) zero-multiply `Q2` down-projection.
/// Halves `i8 -> i32 -> f32` conversions and `vfmadd213ps` output RMWs compared to `LUT4` while
/// handling tails `1..=4` via `LUT4` and `5..=7` / `9..=15` cleanly with zero null loads.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_q2_lut8_i8_masked_m16(
    b_ptrs: &[*const u8; 16],
    coeffs: &[[f32; MAX_BATCH]; 16],
    count_total: usize,
    toks: &[usize],
    y_perm: *mut f32,
) {
    use std::arch::x86_64::*;

    if count_total == 0 {
        return;
    }
    debug_assert!(count_total <= 16);

    if count_total <= 4 {
        let mut bp = [ptr::null::<u8>(); 4];
        let mut cc = [[0.0f32; MAX_BATCH]; 4];
        for m in 0..count_total {
            bp[m] = b_ptrs[m];
            cc[m] = coeffs[m];
        }
        axpy_q2_lut4_i8_masked(bp, cc, count_total, toks, y_perm);
        return;
    }

    // Group 0 (`0..min(8, count_total)`): always 5..=8 neurons -> `LUT8`
    let cnt0 = count_total.min(8);
    let mut b_grp0 = [b_ptrs[0]; 8];
    for m in 0..cnt0 {
        b_grp0[m] = b_ptrs[m];
    }

    if count_total <= 8 {
        for chunk in toks.chunks(4) {
            let mut vl01 = [_mm256_setzero_si256(); 4];
            let mut vl23 = [_mm256_setzero_si256(); 4];
            let mut vl45 = [_mm256_setzero_si256(); 4];
            let mut vl67 = [_mm256_setzero_si256(); 4];
            let mut svs = [_mm256_setzero_ps(); 4];
            let mut act_y = [ptr::null_mut::<f32>(); 4];
            let mut n_act = 0usize;
            for &tok in chunk {
                let (luts, isc) = build_q2_lut8_i8(&coeffs[..cnt0], cnt0, tok);
                if isc != 0.0 {
                    let a0 = _mm_loadu_si128(luts[0].as_ptr() as *const __m128i);
                    let a1 = _mm_loadu_si128(luts[1].as_ptr() as *const __m128i);
                    let a2 = _mm_loadu_si128(luts[2].as_ptr() as *const __m128i);
                    let a3 = _mm_loadu_si128(luts[3].as_ptr() as *const __m128i);
                    vl01[n_act] = _mm256_set_m128i(a0, a0);
                    vl23[n_act] = _mm256_set_m128i(a1, a1);
                    vl45[n_act] = _mm256_set_m128i(a2, a2);
                    vl67[n_act] = _mm256_set_m128i(a3, a3);
                    svs[n_act] = _mm256_set1_ps(isc);
                    act_y[n_act] = y_perm.add(tok * HIDDEN);
                    n_act += 1;
                }
            }
            if n_act > 0 {
                axpy_q2_lut8_i8_dispatch_range(
                    b_grp0, n_act, &act_y, &vl01, &vl23, &vl45, &vl67, &svs, 0, 1024,
                );
            }
        }
        return;
    }

    // Two groups (`count_total in 9..=16`): Group 0 = `LUT8` (8 neurons),
    // Group 1 = `LUT4` (`rem in 1..=4`) or `LUT8` (`rem in 5..=8`), L1d-tiled across 64 B chunks!
    let rem = count_total - 8;
    let grp1_is_lut8 = rem > 4;
    let mut b_grp1_4 = [ptr::null::<u8>(); 4];
    let mut b_grp1_8 = [b_ptrs[8]; 8];
    if grp1_is_lut8 {
        for m in 0..rem {
            b_grp1_8[m] = b_ptrs[8 + m];
        }
    } else {
        for m in 0..rem {
            b_grp1_4[m] = b_ptrs[8 + m];
        }
    }

    for chunk in toks.chunks(4) {
        let mut g0_vl01 = [_mm256_setzero_si256(); 4];
        let mut g0_vl23 = [_mm256_setzero_si256(); 4];
        let mut g0_vl45 = [_mm256_setzero_si256(); 4];
        let mut g0_vl67 = [_mm256_setzero_si256(); 4];
        let mut g0_svs = [_mm256_setzero_ps(); 4];
        let mut g0_act_y = [ptr::null_mut::<f32>(); 4];
        let mut g0_n_act = 0usize;

        let mut g1_vl01 = [_mm256_setzero_si256(); 4];
        let mut g1_vl23 = [_mm256_setzero_si256(); 4];
        let mut g1_vl45 = [_mm256_setzero_si256(); 4];
        let mut g1_vl67 = [_mm256_setzero_si256(); 4];
        let mut g1_svs = [_mm256_setzero_ps(); 4];
        let mut g1_act_y = [ptr::null_mut::<f32>(); 4];
        let mut g1_n_act = 0usize;

        for &tok in chunk {
            let (luts0, isc0) = build_q2_lut8_i8(&coeffs[..8], 8, tok);
            if isc0 != 0.0 {
                let a0 = _mm_loadu_si128(luts0[0].as_ptr() as *const __m128i);
                let a1 = _mm_loadu_si128(luts0[1].as_ptr() as *const __m128i);
                let a2 = _mm_loadu_si128(luts0[2].as_ptr() as *const __m128i);
                let a3 = _mm_loadu_si128(luts0[3].as_ptr() as *const __m128i);
                g0_vl01[g0_n_act] = _mm256_set_m128i(a0, a0);
                g0_vl23[g0_n_act] = _mm256_set_m128i(a1, a1);
                g0_vl45[g0_n_act] = _mm256_set_m128i(a2, a2);
                g0_vl67[g0_n_act] = _mm256_set_m128i(a3, a3);
                g0_svs[g0_n_act] = _mm256_set1_ps(isc0);
                g0_act_y[g0_n_act] = y_perm.add(tok * HIDDEN);
                g0_n_act += 1;
            }
            if grp1_is_lut8 {
                let (luts1, isc1) = build_q2_lut8_i8(&coeffs[8..8 + rem], rem, tok);
                if isc1 != 0.0 {
                    let a0 = _mm_loadu_si128(luts1[0].as_ptr() as *const __m128i);
                    let a1 = _mm_loadu_si128(luts1[1].as_ptr() as *const __m128i);
                    let a2 = _mm_loadu_si128(luts1[2].as_ptr() as *const __m128i);
                    let a3 = _mm_loadu_si128(luts1[3].as_ptr() as *const __m128i);
                    g1_vl01[g1_n_act] = _mm256_set_m128i(a0, a0);
                    g1_vl23[g1_n_act] = _mm256_set_m128i(a1, a1);
                    g1_vl45[g1_n_act] = _mm256_set_m128i(a2, a2);
                    g1_vl67[g1_n_act] = _mm256_set_m128i(a3, a3);
                    g1_svs[g1_n_act] = _mm256_set1_ps(isc1);
                    g1_act_y[g1_n_act] = y_perm.add(tok * HIDDEN);
                    g1_n_act += 1;
                }
            } else {
                let (l01, l23, isc1) = build_q2_lut4_i8(&coeffs[8..8 + rem], rem, tok);
                if isc1 != 0.0 {
                    let a0 = _mm_loadu_si128(l01.as_ptr() as *const __m128i);
                    g1_vl01[g1_n_act] = _mm256_set_m128i(a0, a0);
                    if rem > 2 {
                        let a1 = _mm_loadu_si128(l23.as_ptr() as *const __m128i);
                        g1_vl23[g1_n_act] = _mm256_set_m128i(a1, a1);
                    }
                    g1_svs[g1_n_act] = _mm256_set1_ps(isc1);
                    g1_act_y[g1_n_act] = y_perm.add(tok * HIDDEN);
                    g1_n_act += 1;
                }
            }
        }

        if g0_n_act == 0 && g1_n_act == 0 {
            continue;
        }

        // Sweep `local_y` in L1d-resident 256-float tiles (`64 B` of weight row = `1 KiB`/token).
        let mut tile_off = 0usize;
        while tile_off < 1024 {
            let tile_end = tile_off + 64;
            if g0_n_act > 0 {
                axpy_q2_lut8_i8_dispatch_range(
                    b_grp0, g0_n_act, &g0_act_y, &g0_vl01, &g0_vl23, &g0_vl45, &g0_vl67, &g0_svs,
                    tile_off, tile_end,
                );
            }
            if g1_n_act > 0 {
                if grp1_is_lut8 {
                    axpy_q2_lut8_i8_dispatch_range(
                        b_grp1_8, g1_n_act, &g1_act_y, &g1_vl01, &g1_vl23, &g1_vl45, &g1_vl67,
                        &g1_svs, tile_off, tile_end,
                    );
                } else {
                    axpy_q2_lut4_i8_dispatch_range(
                        b_grp1_4, rem, g1_n_act, &g1_act_y, &g1_vl01, &g1_vl23, &g1_svs, tile_off,
                        tile_end,
                    );
                }
            }
            tile_off = tile_end;
        }
    }
}

/// Quantize up to 16 per-neuron down-projection coefficients `coeffs[0..count_total][tok]` into
/// signed `i8` (`[-127, 127]`), packed into 4 little-endian `i32` groups for AVX-VNNI `vpdpbusd`
/// against unsigned `PROG_BASE2_U8 = [0, 9, 17, 26]` (`w_m = u_m - 13`).
///
/// Returns `(c_pack, bias_i32, c_scale)` where `bias_i32 = PROG_BASE2_U8_BIAS * sum(c_i8)` and
/// `sum_{m} w_m * c[m] ≈ ((sum_{m} u_m * c_i8[m]) - bias_i32) as f32 * c_scale`.
/// Returns `([0; 4], 0, 0.0)` when `max_abs <= 1e-18`.
#[cfg(any(target_arch = "x86_64", test))]
#[inline]
fn quantize_q2_vnni16_coeffs(
    coeffs: &[[f32; MAX_BATCH]],
    count_total: usize,
    tok: usize,
) -> ([i32; 4], i32, f32) {
    use flact_core::q23::PROG_BASE2_U8_BIAS;

    let n = count_total.min(16);
    let mut max_abs = 0.0f32;
    for m in 0..n {
        let a = coeffs[m][tok].abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs <= 1e-18 {
        return ([0i32; 4], 0, 0.0);
    }
    let c_scale = max_abs / 127.0;
    let inv_scale = 127.0 / max_abs;
    let mut c_i8 = [0i8; 16];
    let mut sum_c = 0i32;
    for m in 0..n {
        let q = (coeffs[m][tok] * inv_scale).round().clamp(-127.0, 127.0) as i8;
        c_i8[m] = q;
        sum_c += q as i32;
    }
    let mut c_pack = [0i32; 4];
    for g in 0..4 {
        let base = g * 4;
        c_pack[g] = i32::from_le_bytes([
            c_i8[base] as u8,
            c_i8[base + 1] as u8,
            c_i8[base + 2] as u8,
            c_i8[base + 3] as u8,
        ]);
    }
    (c_pack, PROG_BASE2_U8_BIAS * sum_c, c_scale)
}

/// Zero-spill AVX-VNNI `VPDPBUSD` 16-neuron `i32` `Q2` down-projection over `[off_start, off_end)`.
///
/// Unpacks each 4-neuron group's 32 B chunk ONCE across all 4 planes into a 2 KiB L1d stack tile
/// (`<= 13` live YMMs, shared across all `NT_ACT` tokens), then runs `<= 2`-token `vpdpbusd` waves
/// (`<= 12` live YMMs, zero stack spills!) and writes `local_y` ONLY ONCE per `count_total <= 16`
/// neurons with full 8-bit per-neuron coefficient dynamic range (~16x more accurate than `LUT8`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn axpy_q2_vnni16_chunk_range<const NT_ACT: usize>(
    b_ptrs: &[*const u8; 16],
    n_groups: usize,
    act_y: &[*mut f32; 4],
    c_packs: &[[i32; 4]; 4],
    biases: &[i32; 4],
    scales: &[f32; 4],
    off_start: usize,
    off_end: usize,
) {
    use std::arch::x86_64::*;

    debug_assert!((1..=4).contains(&n_groups));
    debug_assert!((1..=4).contains(&NT_ACT));

    let u_lut = _mm256_setr_epi8(
        0, 9, 17, 26, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 9, 17, 26, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    );
    let u_lut_alt = _mm256_setr_epi8(
        0, 0, 0, 0, 9, 0, 0, 0, 17, 0, 0, 0, 26, 0, 0, 0,
        0, 0, 0, 0, 9, 0, 0, 0, 17, 0, 0, 0, 26, 0, 0, 0,
    );
    let mask03 = _mm256_set1_epi8(0x03);
    let mask0c = _mm256_set1_epi8(0x0C);

    // 2 KiB L1d-resident aligned transpose tile: `tile[plane * 16 + grp * 4 + k]` (`plane in 0..4`,
    // `grp in 0..n_groups`, `k in 0..4`). Every slot read in Phase 2 is initialized in Phase 1.
    let mut tile = std::mem::MaybeUninit::<[__m256i; 64]>::uninit();
    let tile_ptr = tile.as_mut_ptr() as *mut __m256i;

    macro_rules! store_transposed_plane {
        ($plane:expr, $grp:expr, $u0:expr, $u1:expr, $u2:expr, $u3:expr) => {{
            let u0 = $u0;
            let u1 = $u1;
            let u2 = $u2;
            let u3 = $u3;
            let t01_lo = _mm256_unpacklo_epi8(u0, u1);
            let t01_hi = _mm256_unpackhi_epi8(u0, u1);
            let t23_lo = _mm256_unpacklo_epi8(u2, u3);
            let t23_hi = _mm256_unpackhi_epi8(u2, u3);
            let dst = tile_ptr.add(($plane) * 16 + ($grp) * 4);
            dst.write(_mm256_unpacklo_epi16(t01_lo, t23_lo));
            dst.add(1).write(_mm256_unpackhi_epi16(t01_lo, t23_lo));
            dst.add(2).write(_mm256_unpacklo_epi16(t01_hi, t23_hi));
            dst.add(3).write(_mm256_unpackhi_epi16(t01_hi, t23_hi));
        }};
    }

    macro_rules! flush_token {
        ($a0:expr, $a1:expr, $a2:expr, $a3:expr, $tok_slot:expr, $yoff:expr) => {{
            let vbias = _mm256_set1_epi32(biases[$tok_slot]);
            let sv = _mm256_set1_ps(scales[$tok_slot]);
            let dst = act_y[$tok_slot].add($yoff);
            let f0 = _mm256_cvtepi32_ps(_mm256_sub_epi32($a0, vbias));
            let f1 = _mm256_cvtepi32_ps(_mm256_sub_epi32($a1, vbias));
            let out0 = _mm256_permute2f128_ps(f0, f1, 0x20);
            let out2 = _mm256_permute2f128_ps(f0, f1, 0x31);
            _mm256_storeu_ps(dst, _mm256_fmadd_ps(out0, sv, _mm256_loadu_ps(dst)));
            _mm256_storeu_ps(
                dst.add(16),
                _mm256_fmadd_ps(out2, sv, _mm256_loadu_ps(dst.add(16))),
            );
            let f2 = _mm256_cvtepi32_ps(_mm256_sub_epi32($a2, vbias));
            let f3 = _mm256_cvtepi32_ps(_mm256_sub_epi32($a3, vbias));
            let out1 = _mm256_permute2f128_ps(f2, f3, 0x20);
            let out3 = _mm256_permute2f128_ps(f2, f3, 0x31);
            _mm256_storeu_ps(
                dst.add(8),
                _mm256_fmadd_ps(out1, sv, _mm256_loadu_ps(dst.add(8))),
            );
            _mm256_storeu_ps(
                dst.add(24),
                _mm256_fmadd_ps(out3, sv, _mm256_loadu_ps(dst.add(24))),
            );
        }};
    }

    macro_rules! run_plane_1tok {
        ($plane:expr, $ta:expr, $yoff:expr) => {{
            let mut a0 = _mm256_setzero_si256();
            let mut a1 = _mm256_setzero_si256();
            let mut a2 = _mm256_setzero_si256();
            let mut a3 = _mm256_setzero_si256();
            let pbase = tile_ptr.add(($plane) * 16);
            for grp in 0..n_groups {
                let wbase = pbase.add(grp * 4);
                let ca = _mm256_set1_epi32(c_packs[$ta][grp]);
                a0 = dpbusd_vex(a0, *wbase, ca);
                a1 = dpbusd_vex(a1, *wbase.add(1), ca);
                a2 = dpbusd_vex(a2, *wbase.add(2), ca);
                a3 = dpbusd_vex(a3, *wbase.add(3), ca);
            }
            flush_token!(a0, a1, a2, a3, $ta, $yoff);
        }};
    }

    macro_rules! run_plane_2tok {
        ($plane:expr, $ta:expr, $tb:expr, $yoff:expr) => {{
            let mut a0 = _mm256_setzero_si256();
            let mut a1 = _mm256_setzero_si256();
            let mut a2 = _mm256_setzero_si256();
            let mut a3 = _mm256_setzero_si256();
            let mut b0 = _mm256_setzero_si256();
            let mut b1 = _mm256_setzero_si256();
            let mut b2 = _mm256_setzero_si256();
            let mut b3 = _mm256_setzero_si256();
            let pbase = tile_ptr.add(($plane) * 16);
            for grp in 0..n_groups {
                let wbase = pbase.add(grp * 4);
                let ca = _mm256_set1_epi32(c_packs[$ta][grp]);
                let cb = _mm256_set1_epi32(c_packs[$tb][grp]);
                let w0 = *wbase;
                a0 = dpbusd_vex(a0, w0, ca);
                b0 = dpbusd_vex(b0, w0, cb);
                let w1 = *wbase.add(1);
                a1 = dpbusd_vex(a1, w1, ca);
                b1 = dpbusd_vex(b1, w1, cb);
                let w2 = *wbase.add(2);
                a2 = dpbusd_vex(a2, w2, ca);
                b2 = dpbusd_vex(b2, w2, cb);
                let w3 = *wbase.add(3);
                a3 = dpbusd_vex(a3, w3, ca);
                b3 = dpbusd_vex(b3, w3, cb);
            }
            flush_token!(a0, a1, a2, a3, $ta, $yoff);
            flush_token!(b0, b1, b2, b3, $tb, $yoff);
        }};
    }

    let mut off = off_start;
    while off < off_end {
        for grp in 0..n_groups {
            let base = grp * 4;
            let mut b0 = _mm256_loadu_si256(b_ptrs[base].add(off) as *const __m256i);
            let mut b1 = _mm256_loadu_si256(b_ptrs[base + 1].add(off) as *const __m256i);
            let mut b2 = _mm256_loadu_si256(b_ptrs[base + 2].add(off) as *const __m256i);
            let mut b3 = _mm256_loadu_si256(b_ptrs[base + 3].add(off) as *const __m256i);

            store_transposed_plane!(
                0,
                grp,
                _mm256_shuffle_epi8(u_lut, _mm256_and_si256(b0, mask03)),
                _mm256_shuffle_epi8(u_lut, _mm256_and_si256(b1, mask03)),
                _mm256_shuffle_epi8(u_lut, _mm256_and_si256(b2, mask03)),
                _mm256_shuffle_epi8(u_lut, _mm256_and_si256(b3, mask03))
            );
            store_transposed_plane!(
                1,
                grp,
                _mm256_shuffle_epi8(u_lut_alt, _mm256_and_si256(b0, mask0c)),
                _mm256_shuffle_epi8(u_lut_alt, _mm256_and_si256(b1, mask0c)),
                _mm256_shuffle_epi8(u_lut_alt, _mm256_and_si256(b2, mask0c)),
                _mm256_shuffle_epi8(u_lut_alt, _mm256_and_si256(b3, mask0c))
            );

            b0 = _mm256_srli_epi16(b0, 4);
            b1 = _mm256_srli_epi16(b1, 4);
            b2 = _mm256_srli_epi16(b2, 4);
            b3 = _mm256_srli_epi16(b3, 4);

            store_transposed_plane!(
                2,
                grp,
                _mm256_shuffle_epi8(u_lut, _mm256_and_si256(b0, mask03)),
                _mm256_shuffle_epi8(u_lut, _mm256_and_si256(b1, mask03)),
                _mm256_shuffle_epi8(u_lut, _mm256_and_si256(b2, mask03)),
                _mm256_shuffle_epi8(u_lut, _mm256_and_si256(b3, mask03))
            );
            store_transposed_plane!(
                3,
                grp,
                _mm256_shuffle_epi8(u_lut_alt, _mm256_and_si256(b0, mask0c)),
                _mm256_shuffle_epi8(u_lut_alt, _mm256_and_si256(b1, mask0c)),
                _mm256_shuffle_epi8(u_lut_alt, _mm256_and_si256(b2, mask0c)),
                _mm256_shuffle_epi8(u_lut_alt, _mm256_and_si256(b3, mask0c))
            );
        }

        let ybase = off * 4;
        for plane in 0..4usize {
            let yoff = ybase + plane * 32;
            if NT_ACT == 1 {
                run_plane_1tok!(plane, 0, yoff);
            } else if NT_ACT == 2 {
                run_plane_2tok!(plane, 0, 1, yoff);
            } else if NT_ACT == 3 {
                run_plane_2tok!(plane, 0, 1, yoff);
                run_plane_1tok!(plane, 2, yoff);
            } else {
                run_plane_2tok!(plane, 0, 1, yoff);
                run_plane_2tok!(plane, 2, 3, yoff);
            }
        }

        off += 32;
    }
}

/// 16-neuron zero-spill AVX-VNNI `VPDPBUSD` `Q2` down-projection (`count_total in 1..=16`,
/// `B = 1..=8` chunked by `<= 4` tokens). Eliminates the 39-YMM register spill and Port-5
/// bottleneck of `LUT8` at `NT_ACT >= 2` while providing ~16x higher coefficient precision.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn axpy_q2_vnni16_masked_m16(
    b_ptrs: &[*const u8; 16],
    coeffs: &[[f32; MAX_BATCH]; 16],
    count_total: usize,
    toks: &[usize],
    y_perm: *mut f32,
) {
    if count_total == 0 {
        return;
    }
    debug_assert!(count_total <= 16);

    // Pad unused slots inside the final 4-neuron group with `b_ptrs[0]` (always readable,
    // multiplied by `c_i8 = 0` so padded lanes contribute strictly 0).
    let mut b_safe = [b_ptrs[0]; 16];
    b_safe[..count_total].copy_from_slice(&b_ptrs[..count_total]);
    let n_groups = count_total.div_ceil(4);

    for chunk in toks.chunks(4) {
        let mut c_packs = [[0i32; 4]; 4];
        let mut biases = [0i32; 4];
        let mut scales = [0.0f32; 4];
        let mut act_y = [ptr::null_mut::<f32>(); 4];
        let mut n_act = 0usize;
        for &tok in chunk {
            let (cp, bias, sc) = quantize_q2_vnni16_coeffs(&coeffs[..count_total], count_total, tok);
            if sc != 0.0 {
                c_packs[n_act] = cp;
                biases[n_act] = bias;
                scales[n_act] = sc;
                act_y[n_act] = y_perm.add(tok * HIDDEN);
                n_act += 1;
            }
        }
        match n_act {
            1 => axpy_q2_vnni16_chunk_range::<1>(
                &b_safe, n_groups, &act_y, &c_packs, &biases, &scales, 0, 1024,
            ),
            2 => axpy_q2_vnni16_chunk_range::<2>(
                &b_safe, n_groups, &act_y, &c_packs, &biases, &scales, 0, 1024,
            ),
            3 => axpy_q2_vnni16_chunk_range::<3>(
                &b_safe, n_groups, &act_y, &c_packs, &biases, &scales, 0, 1024,
            ),
            4 => axpy_q2_vnni16_chunk_range::<4>(
                &b_safe, n_groups, &act_y, &c_packs, &biases, &scales, 0, 1024,
            ),
            _ => {}
        }
    }
}

/// Zero-spill plane-by-plane 4-neuron blocked AVX2+FMA down-projection for `Q2`/`Q3`
/// (`B = 1..=8` cleanly chunked by `<= 4` tokens).
/// - `Q3 == false`: delegates to zero-multiply `axpy_q2_lut4_i8_masked`.
/// - `Q3 == true`: loads `b_ptrs[m]` and expands `l_ptrs[m]` ONCE per 32 B chunk (eliminating 4x reload).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_p23_i16_batch4_masked<const Q3: bool>(
    b_ptrs: [*const u8; 4],
    l_ptrs: [*const u8; 4],
    coeffs: [[f32; MAX_BATCH]; 4],
    count: usize,
    toks: &[usize],
    y_perm: *mut f32,
) {
    use std::arch::x86_64::*;

    if !Q3 {
        axpy_q2_lut4_i8_masked(b_ptrs, coeffs, count, toks, y_perm);
        return;
    }

    let cq_max = 440.0f32;
    let lut = _mm256_setr_epi8(
        -18, -11, -6, -2, 2, 6, 11, 18, 0, 0, 0, 0, 0, 0, 0, 0,
        -18, -11, -6, -2, 2, 6, 11, 18, 0, 0, 0, 0, 0, 0, 0, 0,
    );
    let lut_alt = _mm256_setr_epi8(
        -18, 0, -11, 0, -6, 0, -2, 0, 2, 0, 6, 0, 11, 0, 18, 0,
        -18, 0, -11, 0, -6, 0, -2, 0, 2, 0, 6, 0, 11, 0, 18, 0,
    );
    let mask6 = _mm256_set1_epi8(0x06);
    let mask1 = _mm256_set1_epi8(0x01);
    let maskc = _mm256_set1_epi8(0x0C);
    let mask2 = _mm256_set1_epi8(0x02);

    macro_rules! acc16 {
        ($w32:expr, $c:expr, $lo:expr, $hi:expr) => {{
            let w = $w32;
            let lo128 = _mm256_castsi256_si128(w);
            let hi128 = _mm256_extracti128_si256(w, 1);
            $lo = _mm256_add_epi16($lo, _mm256_mullo_epi16(_mm256_cvtepi8_epi16(lo128), $c));
            $hi = _mm256_add_epi16($hi, _mm256_mullo_epi16(_mm256_cvtepi8_epi16(hi128), $c));
        }};
    }
    macro_rules! flush16 {
        ($v16:expr, $sv:expr, $dst:expr) => {{
            let v = $v16;
            let dst_p: *mut f32 = $dst;
            let lo128 = _mm256_castsi256_si128(v);
            let hi128 = _mm256_extracti128_si256(v, 1);
            let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(lo128));
            let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(hi128));
            _mm256_storeu_ps(dst_p, _mm256_fmadd_ps(f0, $sv, _mm256_loadu_ps(dst_p)));
            _mm256_storeu_ps(
                dst_p.add(8),
                _mm256_fmadd_ps(f1, $sv, _mm256_loadu_ps(dst_p.add(8))),
            );
        }};
    }

    for chunk in toks.chunks(4) {
        let nt_c = chunk.len();
        let mut inv_sc = [0.0f32; 4];
        let mut cq = [[0i16; 4]; 4];
        let mut any_nz = false;
        for (st, &tok) in chunk.iter().enumerate() {
            let mut mc = 0.0f32;
            for m in 0..count {
                mc = mc.max(coeffs[m][tok].abs());
            }
            if mc > 1e-18 {
                any_nz = true;
                inv_sc[st] = mc / cq_max;
                let sc = cq_max / mc;
                for m in 0..count {
                    cq[st][m] = (coeffs[m][tok] * sc).round().clamp(-cq_max, cq_max) as i16;
                }
            }
        }
        if !any_nz {
            continue;
        }

        macro_rules! emit_plane {
            ($w:expr, $yoff:expr) => {{
                for st in 0..nt_c {
                    if inv_sc[st] == 0.0 {
                        continue;
                    }
                    let sv = _mm256_set1_ps(inv_sc[st]);
                    let dst_base = y_perm.add(chunk[st] * HIDDEN + $yoff);
                    let mut p_lo = _mm256_setzero_si256();
                    let mut p_hi = _mm256_setzero_si256();
                    for m in 0..count {
                        let cv = _mm256_set1_epi16(cq[st][m]);
                        acc16!($w[m], cv, p_lo, p_hi);
                    }
                    flush16!(p_lo, sv, dst_base);
                    flush16!(p_hi, sv, dst_base.add(16));
                }
            }};
        }

        let mut off = 0usize;
        while off < 1024 {
            let ybase = off * 4;
            let mut b_arr = [_mm256_setzero_si256(); 4];
            let mut r_arr = [_mm256_setzero_si256(); 4];
            for m in 0..count {
                b_arr[m] = _mm256_loadu_si256(b_ptrs[m].add(off) as *const __m256i);
                r_arr[m] = expand_lsb16_to_32(l_ptrs[m].add(off >> 1));
            }
            let mut w = [_mm256_setzero_si256(); 4];

            // Plane 0
            for m in 0..count {
                let c0 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_add_epi8(b_arr[m], b_arr[m]), mask6),
                    _mm256_and_si256(r_arr[m], mask1),
                );
                w[m] = _mm256_shuffle_epi8(lut, c0);
            }
            emit_plane!(w, ybase);

            // Plane 1
            for m in 0..count {
                let c1 = _mm256_or_si256(
                    _mm256_and_si256(b_arr[m], maskc),
                    _mm256_and_si256(r_arr[m], mask2),
                );
                w[m] = _mm256_shuffle_epi8(lut_alt, c1);
            }
            emit_plane!(w, ybase + 32);

            // Shift high nibbles down ONCE for Planes 2 & 3
            for m in 0..count {
                b_arr[m] = _mm256_srli_epi16(b_arr[m], 4);
                r_arr[m] = _mm256_srli_epi16(r_arr[m], 4);
            }

            // Plane 2
            for m in 0..count {
                let c2 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_add_epi8(b_arr[m], b_arr[m]), mask6),
                    _mm256_and_si256(r_arr[m], mask1),
                );
                w[m] = _mm256_shuffle_epi8(lut, c2);
            }
            emit_plane!(w, ybase + 64);

            // Plane 3
            for m in 0..count {
                let c3 = _mm256_or_si256(
                    _mm256_and_si256(b_arr[m], maskc),
                    _mm256_and_si256(r_arr[m], mask2),
                );
                w[m] = _mm256_shuffle_epi8(lut_alt, c3);
            }
            emit_plane!(w, ybase + 96);

            off += 32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q4_vnni_nt<const NT: usize>(
    p: *const u8,
    sc: f32,
    xq: &QuantInputBatch,
    toks: &[usize],
    res: &mut [f32; MAX_BATCH],
) {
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
    while off < 2048 {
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
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
#[inline]
unsafe fn dot_q4_vnni_masked(
    p: *const u8,
    sc: f32,
    xq: &QuantInputBatch,
    toks: &[usize],
) -> [f32; MAX_BATCH] {
    let mut res = [0.0f32; MAX_BATCH];
    for chunk in toks.chunks(4) {
        match chunk.len() {
            1 => dot_q4_vnni_nt::<1>(p, sc, xq, chunk, &mut res),
            2 => dot_q4_vnni_nt::<2>(p, sc, xq, chunk, &mut res),
            3 => dot_q4_vnni_nt::<3>(p, sc, xq, chunk, &mut res),
            _ => dot_q4_vnni_nt::<4>(p, sc, xq, chunk, &mut res),
        }
    }
    res
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_q4_avx2_masked(
    p: *const u8,
    coeffs: [f32; MAX_BATCH],
    toks: &[usize],
    y_perm: *mut f32,
) {
    use std::arch::x86_64::*;

    let lut16 = _mm256_setr_epi8(
        -27, -21, -17, -14, -11, -8, -5, -2, 2, 5, 8, 11, 14, 17, 21, 27,
        -27, -21, -17, -14, -11, -8, -5, -2, 2, 5, 8, 11, 14, 17, 21, 27,
    );
    let maskf = _mm256_set1_epi8(0x0F);

    for chunk in toks.chunks(4) {
        let nt_c = chunk.len();
        let mut cv = [_mm256_setzero_ps(); 4];
        let mut any_nz = false;
        for st in 0..nt_c {
            let c = coeffs[chunk[st]];
            if c != 0.0 {
                any_nz = true;
            }
            cv[st] = _mm256_set1_ps(c);
        }
        if !any_nz {
            continue;
        }

        let mut off = 0usize;
        while off < 2048 {
            let raw = _mm256_loadu_si256(p.add(off) as *const __m256i);
            let w0 = _mm256_shuffle_epi8(lut16, _mm256_and_si256(raw, maskf));
            let w1 = _mm256_shuffle_epi8(lut16, _mm256_and_si256(_mm256_srli_epi16(raw, 4), maskf));
            for (pi, w32) in [w0, w1].iter().enumerate() {
                let lo128 = _mm256_castsi256_si128(*w32);
                let hi128 = _mm256_extracti128_si256(*w32, 1);
                let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo128));
                let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo128, 8)));
                let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi128));
                let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi128, 8)));
                let yoff = off * 2 + pi * 32;
                for st in 0..nt_c {
                    let tok = chunk[st];
                    let dst = y_perm.add(tok * HIDDEN + yoff);
                    let c = cv[st];
                    _mm256_storeu_ps(dst, _mm256_fmadd_ps(f0, c, _mm256_loadu_ps(dst)));
                    _mm256_storeu_ps(dst.add(8), _mm256_fmadd_ps(f1, c, _mm256_loadu_ps(dst.add(8))));
                    _mm256_storeu_ps(dst.add(16), _mm256_fmadd_ps(f2, c, _mm256_loadu_ps(dst.add(16))));
                    _mm256_storeu_ps(dst.add(24), _mm256_fmadd_ps(f3, c, _mm256_loadu_ps(dst.add(24))));
                }
            }
            off += 32;
        }
    }
}

/// Blazing-fast VEX AVX-VNNI (`{vex} vpdpbusd`) 1-Bit `Sign1` dot product (ZERO `vpshufb` LUT!).
///
/// Uses the bit-7 `{0x00, 0x80}` trick:
/// - `s_hi = s` (`bits 7..4` = `b0_p0..b0_p3`), `s_lo = s << 4` (`bits 7..4` = `b1_p0..b1_p3`)
/// - Each plane extracts `w = v & 0x80` (`{0, 128} u8`), then advances via `vpaddb(v, v)` (`<< 1`).
/// - Exact algebraic recovery: `((hsum32(acc) >> 6) - xq.sum_x[t]) as f32 * (sc1 * xq.inv_sc[t])`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_sign1_vnni_nt<const NT: usize>(
    s_ptr: *const u8,
    sc1: f32,
    xq: &QuantInputBatch,
    toks: &[usize],
    res: &mut [f32; MAX_BATCH],
) {
    use std::arch::x86_64::*;

    let mask80 = _mm256_set1_epi8(-128i8); // 0x80u8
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
    let mut b0 = _mm256_setzero_si256();
    let mut b1 = _mm256_setzero_si256();
    let mut b2 = _mm256_setzero_si256();

    let mut off = 0usize;
    while off < SIGN1_ROW_BYTES {
        let mut s_hi = _mm256_loadu_si256(s_ptr.add(off) as *const __m256i);
        let mut s_lo = _mm256_slli_epi16(s_hi, 4);
        let xbase = off * 8;

        macro_rules! mac_sign1_plane {
            ($w:expr, $xo:expr, $slot:expr) => {{
                let w = $w;
                if NT == 1 {
                    let xv = _mm256_load_si256(xp0.add($xo) as *const __m256i);
                    match $slot {
                        0 => a0 = dpbusd_vex(a0, w, xv),
                        1 => a1 = dpbusd_vex(a1, w, xv),
                        2 => a2 = dpbusd_vex(a2, w, xv),
                        _ => a3 = dpbusd_vex(a3, w, xv),
                    }
                } else if NT == 2 {
                    let x0 = _mm256_load_si256(xp0.add($xo) as *const __m256i);
                    let x1 = _mm256_load_si256(xp1.add($xo) as *const __m256i);
                    if ($slot & 1) == 0 {
                        a0 = dpbusd_vex(a0, w, x0);
                        a1 = dpbusd_vex(a1, w, x1);
                    } else {
                        a2 = dpbusd_vex(a2, w, x0);
                        a3 = dpbusd_vex(a3, w, x1);
                    }
                } else if NT == 3 {
                    let x0 = _mm256_load_si256(xp0.add($xo) as *const __m256i);
                    let x1 = _mm256_load_si256(xp1.add($xo) as *const __m256i);
                    let x2 = _mm256_load_si256(xp2.add($xo) as *const __m256i);
                    if ($slot & 1) == 0 {
                        a0 = dpbusd_vex(a0, w, x0);
                        a1 = dpbusd_vex(a1, w, x1);
                        a2 = dpbusd_vex(a2, w, x2);
                    } else {
                        b0 = dpbusd_vex(b0, w, x0);
                        b1 = dpbusd_vex(b1, w, x1);
                        b2 = dpbusd_vex(b2, w, x2);
                    }
                } else {
                    a0 = dpbusd_vex(a0, w, _mm256_load_si256(xp0.add($xo) as *const __m256i));
                    a1 = dpbusd_vex(a1, w, _mm256_load_si256(xp1.add($xo) as *const __m256i));
                    a2 = dpbusd_vex(a2, w, _mm256_load_si256(xp2.add($xo) as *const __m256i));
                    a3 = dpbusd_vex(a3, w, _mm256_load_si256(xp3.add($xo) as *const __m256i));
                }
            }};
        }

        // Upper nibble planes: b0_p0..b0_p3 (bits 7, 6, 5, 4 of s)
        mac_sign1_plane!(_mm256_and_si256(s_hi, mask80), xbase, 0);
        s_hi = _mm256_add_epi8(s_hi, s_hi);
        mac_sign1_plane!(_mm256_and_si256(s_hi, mask80), xbase + 32, 1);
        s_hi = _mm256_add_epi8(s_hi, s_hi);
        mac_sign1_plane!(_mm256_and_si256(s_hi, mask80), xbase + 64, 2);
        s_hi = _mm256_add_epi8(s_hi, s_hi);
        mac_sign1_plane!(_mm256_and_si256(s_hi, mask80), xbase + 96, 3);

        // Lower nibble planes: b1_p0..b1_p3 (bits 3, 2, 1, 0 of s, shifted up by 4)
        mac_sign1_plane!(_mm256_and_si256(s_lo, mask80), xbase + 128, 0);
        s_lo = _mm256_add_epi8(s_lo, s_lo);
        mac_sign1_plane!(_mm256_and_si256(s_lo, mask80), xbase + 160, 1);
        s_lo = _mm256_add_epi8(s_lo, s_lo);
        mac_sign1_plane!(_mm256_and_si256(s_lo, mask80), xbase + 192, 2);
        s_lo = _mm256_add_epi8(s_lo, s_lo);
        mac_sign1_plane!(_mm256_and_si256(s_lo, mask80), xbase + 224, 3);

        off += 32;
    }

    if NT == 1 {
        let sum = _mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3));
        res[t0] = (((hsum32(sum) >> 6) - xq.sum_x[t0]) as f32) * (sc1 * xq.inv_sc[t0]);
    } else if NT == 2 {
        res[t0] = (((hsum32(_mm256_add_epi32(a0, a2)) >> 6) - xq.sum_x[t0]) as f32)
            * (sc1 * xq.inv_sc[t0]);
        res[t1] = (((hsum32(_mm256_add_epi32(a1, a3)) >> 6) - xq.sum_x[t1]) as f32)
            * (sc1 * xq.inv_sc[t1]);
    } else if NT == 3 {
        res[t0] = (((hsum32(_mm256_add_epi32(a0, b0)) >> 6) - xq.sum_x[t0]) as f32)
            * (sc1 * xq.inv_sc[t0]);
        res[t1] = (((hsum32(_mm256_add_epi32(a1, b1)) >> 6) - xq.sum_x[t1]) as f32)
            * (sc1 * xq.inv_sc[t1]);
        res[t2] = (((hsum32(_mm256_add_epi32(a2, b2)) >> 6) - xq.sum_x[t2]) as f32)
            * (sc1 * xq.inv_sc[t2]);
    } else {
        res[t0] = (((hsum32(a0) >> 6) - xq.sum_x[t0]) as f32) * (sc1 * xq.inv_sc[t0]);
        res[t1] = (((hsum32(a1) >> 6) - xq.sum_x[t1]) as f32) * (sc1 * xq.inv_sc[t1]);
        res[t2] = (((hsum32(a2) >> 6) - xq.sum_x[t2]) as f32) * (sc1 * xq.inv_sc[t2]);
        res[t3] = (((hsum32(a3) >> 6) - xq.sum_x[t3]) as f32) * (sc1 * xq.inv_sc[t3]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
#[inline]
unsafe fn dot_sign1_vnni_masked(
    s_ptr: *const u8,
    sc1: f32,
    xq: &QuantInputBatch,
    toks: &[usize],
) -> [f32; MAX_BATCH] {
    let mut res = [0.0f32; MAX_BATCH];
    for chunk in toks.chunks(4) {
        match chunk.len() {
            1 => dot_sign1_vnni_nt::<1>(s_ptr, sc1, xq, chunk, &mut res),
            2 => dot_sign1_vnni_nt::<2>(s_ptr, sc1, xq, chunk, &mut res),
            3 => dot_sign1_vnni_nt::<3>(s_ptr, sc1, xq, chunk, &mut res),
            _ => dot_sign1_vnni_nt::<4>(s_ptr, sc1, xq, chunk, &mut res),
        }
    }
    res
}

/// Build the 16-entry signed `i8` LUT and float `inv_sc` for 4-neuron `Sign1` down-projection
/// (`axpy_sign1_lut4_i8_masked`): entry `idx in 0..16` stores the quantized sum
/// `sum_{m=0..count} coeffs[m][tok] * (if (idx >> m) & 1 != 0 { +1 } else { -1 })`.
#[cfg(any(target_arch = "x86_64", test))]
#[inline]
fn build_sign1_lut4_i8(
    coeffs: &[[f32; MAX_BATCH]; 4],
    count: usize,
    tok: usize,
) -> ([i8; 16], f32) {
    let c0 = coeffs[0][tok];
    let c1 = if count >= 2 { coeffs[1][tok] } else { 0.0 };
    let c2 = if count >= 3 { coeffs[2][tok] } else { 0.0 };
    let c3 = if count >= 4 { coeffs[3][tok] } else { 0.0 };
    let max_abs = c0.abs() + c1.abs() + c2.abs() + c3.abs();
    if max_abs <= 1e-18 {
        return ([0i8; 16], 0.0);
    }
    let inv_sc = max_abs / 127.0;
    let sc = 127.0 / max_abs;
    let mut lut = [0i8; 16];
    for idx in 0..16usize {
        let s0 = if (idx & 1) != 0 { c0 } else { -c0 };
        let s1 = if (idx & 2) != 0 { c1 } else { -c1 };
        let s2 = if (idx & 4) != 0 { c2 } else { -c2 };
        let s3 = if (idx & 8) != 0 { c3 } else { -c3 };
        lut[idx] = ((s0 + s1 + s2 + s3) * sc).round().clamp(-127.0, 127.0) as i8;
    }
    (lut, inv_sc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_sign1_lut4_i8_chunk<const NT_ACT: usize>(
    s_ptrs: [*const u8; 4],
    count: usize,
    act_y: &[*mut f32; 4],
    vluts: &[std::arch::x86_64::__m256i; 4],
    svs: &[std::arch::x86_64::__m256; 4],
) {
    use std::arch::x86_64::*;

    let mask0f = _mm256_set1_epi8(0x0F);
    let m01 = _mm256_set1_epi8(0x01);
    let m02 = _mm256_set1_epi8(0x02);
    let m04 = _mm256_set1_epi8(0x04);
    let m08 = _mm256_set1_epi8(0x08);
    let m10 = _mm256_set1_epi8(0x10);
    let m20 = _mm256_set1_epi8(0x20);
    let m40 = _mm256_set1_epi8(0x40);

    // Hoist per-token LUTs, broadcast scales, and output pointers outside the 128-plane loop.
    let y0 = act_y[0];
    let vlut0 = vluts[0];
    let sv0 = svs[0];

    let y1 = if NT_ACT >= 2 { act_y[1] } else { y0 };
    let vlut1 = if NT_ACT >= 2 { vluts[1] } else { vlut0 };
    let sv1 = if NT_ACT >= 2 { svs[1] } else { sv0 };

    let y2 = if NT_ACT >= 3 { act_y[2] } else { y0 };
    let vlut2 = if NT_ACT >= 3 { vluts[2] } else { vlut0 };
    let sv2 = if NT_ACT >= 3 { svs[2] } else { sv0 };

    macro_rules! emit_sign1_one {
        ($idx_v:expr, $vlut:expr, $sv:expr, $yptr:expr, $yoff:expr) => {{
            let w32 = _mm256_shuffle_epi8($vlut, $idx_v);
            let lo128 = _mm256_castsi256_si128(w32);
            let hi128 = _mm256_extracti128_si256(w32, 1);
            let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo128));
            let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo128, 8)));
            let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi128));
            let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi128, 8)));
            let dst = $yptr.add($yoff);
            _mm256_storeu_ps(dst, _mm256_fmadd_ps(f0, $sv, _mm256_loadu_ps(dst)));
            _mm256_storeu_ps(
                dst.add(8),
                _mm256_fmadd_ps(f1, $sv, _mm256_loadu_ps(dst.add(8))),
            );
            _mm256_storeu_ps(
                dst.add(16),
                _mm256_fmadd_ps(f2, $sv, _mm256_loadu_ps(dst.add(16))),
            );
            _mm256_storeu_ps(
                dst.add(24),
                _mm256_fmadd_ps(f3, $sv, _mm256_loadu_ps(dst.add(24))),
            );
        }};
    }

    macro_rules! emit_idx_plane {
        ($idx:expr, $yoff:expr) => {{
            let idx_v = $idx;
            emit_sign1_one!(idx_v, vlut0, sv0, y0, $yoff);
            if NT_ACT >= 2 {
                emit_sign1_one!(idx_v, vlut1, sv1, y1, $yoff);
            }
            if NT_ACT >= 3 {
                emit_sign1_one!(idx_v, vlut2, sv2, y2, $yoff);
            }
            if NT_ACT >= 4 {
                emit_sign1_one!(idx_v, vluts[3], svs[3], act_y[3], $yoff);
            }
        }};
    }

    macro_rules! process_nibble_half {
        ($h0:expr, $h1:expr, $h2:expr, $h3:expr, $half_base:expr) => {{
            let t0 = $h0;
            let t1 = _mm256_add_epi8($h1, $h1);
            let t2 = _mm256_slli_epi16($h2, 2);
            let t3 = _mm256_slli_epi16($h3, 3);

            // Bit 3 (p0) -> half_base + 0
            let i3 = _mm256_srli_epi16(
                _mm256_or_si256(
                    _mm256_or_si256(_mm256_and_si256(t0, m08), _mm256_and_si256(t1, m10)),
                    _mm256_or_si256(_mm256_and_si256(t2, m20), _mm256_and_si256(t3, m40)),
                ),
                3,
            );
            emit_idx_plane!(i3, $half_base);

            // Bit 2 (p1) -> half_base + 32
            let i2 = _mm256_srli_epi16(
                _mm256_or_si256(
                    _mm256_or_si256(_mm256_and_si256(t0, m04), _mm256_and_si256(t1, m08)),
                    _mm256_or_si256(_mm256_and_si256(t2, m10), _mm256_and_si256(t3, m20)),
                ),
                2,
            );
            emit_idx_plane!(i2, $half_base + 32);

            // Bit 1 (p2) -> half_base + 64
            let i1 = _mm256_srli_epi16(
                _mm256_or_si256(
                    _mm256_or_si256(_mm256_and_si256(t0, m02), _mm256_and_si256(t1, m04)),
                    _mm256_or_si256(_mm256_and_si256(t2, m08), _mm256_and_si256(t3, m10)),
                ),
                1,
            );
            emit_idx_plane!(i1, $half_base + 64);

            // Bit 0 (p3) -> half_base + 96
            let i0 = _mm256_or_si256(
                _mm256_or_si256(_mm256_and_si256(t0, m01), _mm256_and_si256(t1, m02)),
                _mm256_or_si256(_mm256_and_si256(t2, m04), _mm256_and_si256(t3, m08)),
            );
            emit_idx_plane!(i0, $half_base + 96);
        }};
    }

    let mut off = 0usize;
    while off < SIGN1_ROW_BYTES {
        let v0 = _mm256_loadu_si256(s_ptrs[0].add(off) as *const __m256i);
        let v1 = if count >= 2 {
            _mm256_loadu_si256(s_ptrs[1].add(off) as *const __m256i)
        } else {
            _mm256_setzero_si256()
        };
        let v2 = if count >= 3 {
            _mm256_loadu_si256(s_ptrs[2].add(off) as *const __m256i)
        } else {
            _mm256_setzero_si256()
        };
        let v3 = if count >= 4 {
            _mm256_loadu_si256(s_ptrs[3].add(off) as *const __m256i)
        } else {
            _mm256_setzero_si256()
        };
        let ybase = off * 8;

        // Upper nibble: b0_p0..b0_p3 -> ybase + 0..128
        process_nibble_half!(
            _mm256_and_si256(_mm256_srli_epi16(v0, 4), mask0f),
            _mm256_and_si256(_mm256_srli_epi16(v1, 4), mask0f),
            _mm256_and_si256(_mm256_srli_epi16(v2, 4), mask0f),
            _mm256_and_si256(_mm256_srli_epi16(v3, 4), mask0f),
            ybase
        );

        // Lower nibble: b1_p0..b1_p3 -> ybase + 128..256
        process_nibble_half!(
            _mm256_and_si256(v0, mask0f),
            _mm256_and_si256(v1, mask0f),
            _mm256_and_si256(v2, mask0f),
            _mm256_and_si256(v3, mask0f),
            ybase + 128
        );

        off += 32;
    }
}

/// 4-neuron 16-entry `vpshufb` `i8` LUT down-projection for `Sign1` (ZERO multiplies, `cos > 0.99999`
/// vs FP32, hoisted `vlut`/`sv` outside the 128-plane loop across `B = 1..=8` chunked by `<= 4`!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_sign1_lut4_i8_masked(
    s_ptrs: [*const u8; 4],
    coeffs: [[f32; MAX_BATCH]; 4],
    count: usize,
    toks: &[usize],
    y_perm: *mut f32,
) {
    use std::arch::x86_64::*;

    if count == 0 {
        return;
    }

    for chunk in toks.chunks(4) {
        let mut vluts = [_mm256_setzero_si256(); 4];
        let mut svs = [_mm256_setzero_ps(); 4];
        let mut act_y = [ptr::null_mut::<f32>(); 4];
        let mut n_act = 0usize;
        for &tok in chunk {
            let (l, isc) = build_sign1_lut4_i8(&coeffs, count, tok);
            if isc != 0.0 {
                let l128 = _mm_loadu_si128(l.as_ptr() as *const __m128i);
                vluts[n_act] = _mm256_set_m128i(l128, l128);
                svs[n_act] = _mm256_set1_ps(isc);
                act_y[n_act] = y_perm.add(tok * HIDDEN);
                n_act += 1;
            }
        }
        match n_act {
            1 => axpy_sign1_lut4_i8_chunk::<1>(s_ptrs, count, &act_y, &vluts, &svs),
            2 => axpy_sign1_lut4_i8_chunk::<2>(s_ptrs, count, &act_y, &vluts, &svs),
            3 => axpy_sign1_lut4_i8_chunk::<3>(s_ptrs, count, &act_y, &vluts, &svs),
            4 => axpy_sign1_lut4_i8_chunk::<4>(s_ptrs, count, &act_y, &vluts, &svs),
            _ => {}
        }
    }
}

// -------------------------------------------------------------------------
// Bit-Compatible Scalar Fallback Kernels (ARM64 / Non-VNNI x86_64)
// -------------------------------------------------------------------------

#[inline]
fn dot_p23_scalar_masked<const Q3: bool>(
    b: &[u8],
    l: Option<&[u8]>,
    sc: f32,
    xq: &QuantInputBatch,
    toks: &[usize],
) -> [f32; MAX_BATCH] {
    let nt = toks.len();
    let mut acc = [0i32; MAX_BATCH];
    if Q3 {
        let l_sl = l.expect("LSB-1b plane required for Q3");
        for g in 0..NUM_P23_G128 {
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
        for g in 0..NUM_P23_G128 {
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
    let mut res = [0.0f32; MAX_BATCH];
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
    coeffs: [f32; MAX_BATCH],
    toks: &[usize],
    y_perm: &mut [f32],
) {
    let nt = toks.len();
    if Q3 {
        let l_sl = l.expect("LSB-1b plane required for Q3");
        for g in 0..NUM_P23_G128 {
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
            for st in 0..nt {
                let t = toks[st];
                let c = coeffs[t];
                if c == 0.0 {
                    continue;
                }
                let y = &mut y_perm[t * HIDDEN + ybase..t * HIDDEN + ybase + 128];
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
        for g in 0..NUM_P23_G128 {
            let b32 = &b[g * 32..(g + 1) * 32];
            let ybase = g * 128;
            for st in 0..nt {
                let t = toks[st];
                let c = coeffs[t];
                if c == 0.0 {
                    continue;
                }
                let y = &mut y_perm[t * HIDDEN + ybase..t * HIDDEN + ybase + 128];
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
    xq: &QuantInputBatch,
    toks: &[usize],
) -> [f32; MAX_BATCH] {
    let nt = toks.len();
    let mut acc = [0i32; MAX_BATCH];
    for g in 0..NUM_Q4_G64 {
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
    let mut res = [0.0f32; MAX_BATCH];
    for st in 0..nt {
        let t = toks[st];
        res[t] = (acc[st] as f32) * (sc * xq.inv_sc[t]);
    }
    res
}

#[inline]
fn axpy_q4_scalar_masked(
    p: &[u8],
    coeffs: [f32; MAX_BATCH],
    toks: &[usize],
    y_perm: &mut [f32],
) {
    let nt = toks.len();
    for g in 0..NUM_Q4_G64 {
        let chunk = &p[g * 32..(g + 1) * 32];
        let ybase = g * 64;
        for st in 0..nt {
            let t = toks[st];
            let c = coeffs[t];
            if c == 0.0 {
                continue;
            }
            let y = &mut y_perm[t * HIDDEN + ybase..t * HIDDEN + ybase + 64];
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

/// Exact scalar fallback for `Sign1` dot product (bit-for-bit identical to `dot_sign1_vnni_masked`).
#[inline]
fn dot_sign1_scalar_masked(
    s: &[u8],
    sc1: f32,
    xq: &QuantInputBatch,
    toks: &[usize],
) -> [f32; MAX_BATCH] {
    let nt = toks.len();
    let mut acc = [0i32; MAX_BATCH];
    for p in 0..(SIGN1_ROW_BYTES / 32) {
        let s32 = &s[p * 32..(p + 1) * 32];
        let xbase = p * 256;
        for st in 0..nt {
            let t = toks[st];
            let xp = &xq.x_p23[t][xbase..xbase + 256];
            let mut sum = 0i32;
            for j in 0..32 {
                let b = s32[j];
                sum += (if (b & 0x80) != 0 { 1 } else { -1 }) * (xp[j] as i32);
                sum += (if (b & 0x40) != 0 { 1 } else { -1 }) * (xp[32 + j] as i32);
                sum += (if (b & 0x20) != 0 { 1 } else { -1 }) * (xp[64 + j] as i32);
                sum += (if (b & 0x10) != 0 { 1 } else { -1 }) * (xp[96 + j] as i32);
                sum += (if (b & 0x08) != 0 { 1 } else { -1 }) * (xp[128 + j] as i32);
                sum += (if (b & 0x04) != 0 { 1 } else { -1 }) * (xp[160 + j] as i32);
                sum += (if (b & 0x02) != 0 { 1 } else { -1 }) * (xp[192 + j] as i32);
                sum += (if (b & 0x01) != 0 { 1 } else { -1 }) * (xp[224 + j] as i32);
            }
            acc[st] += sum;
        }
    }
    let mut res = [0.0f32; MAX_BATCH];
    for st in 0..nt {
        let t = toks[st];
        res[t] = (acc[st] as f32) * (sc1 * xq.inv_sc[t]);
    }
    res
}

/// Exact FP32 scalar fallback for `Sign1` down-projection AXPY.
#[inline]
fn axpy_sign1_scalar_masked(
    s: &[u8],
    coeffs: [f32; MAX_BATCH],
    toks: &[usize],
    y_perm: &mut [f32],
) {
    let nt = toks.len();
    for p in 0..(SIGN1_ROW_BYTES / 32) {
        let s32 = &s[p * 32..(p + 1) * 32];
        let ybase = p * 256;
        for st in 0..nt {
            let t = toks[st];
            let c = coeffs[t];
            if c == 0.0 {
                continue;
            }
            let y = &mut y_perm[t * HIDDEN + ybase..t * HIDDEN + ybase + 256];
            for j in 0..32 {
                let b = s32[j];
                y[j] += if (b & 0x80) != 0 { c } else { -c };
                y[32 + j] += if (b & 0x40) != 0 { c } else { -c };
                y[64 + j] += if (b & 0x20) != 0 { c } else { -c };
                y[96 + j] += if (b & 0x10) != 0 { c } else { -c };
                y[128 + j] += if (b & 0x08) != 0 { c } else { -c };
                y[160 + j] += if (b & 0x04) != 0 { c } else { -c };
                y[192 + j] += if (b & 0x02) != 0 { c } else { -c };
                y[224 + j] += if (b & 0x01) != 0 { c } else { -c };
            }
        }
    }
}

#[inline]
fn decode_tok_mask(tok_mask: u8, batch: usize) -> ([usize; MAX_BATCH], usize) {
    let mut list = [0usize; MAX_BATCH];
    let mut cnt = 0usize;
    for t in 0..batch.min(MAX_BATCH) {
        if (tok_mask & (1u8 << t)) != 0 {
            list[cnt] = t;
            cnt += 1;
        }
    }
    (list, cnt)
}

/// Reduce thread-local `p23`-permuted partials (`0..nt`) and unpermute (`+=` when `ADD_TO_OUT`
/// or overwrite `=` when `!ADD_TO_OUT`) into `y_out` ONCE, parallelized across `pool` over
/// disjoint `NUM_P23_G128` (`32` × `128`-float = `512 B`) chunks with 100% bit-exact reduction order.
fn reduce_unpermute_p23_mode<const ADD_TO_OUT: bool>(
    pool: &CpuSpinPool,
    scratch: &mut CpuScratch,
    nt: usize,
    batch: usize,
    y_out: &mut [f32],
) {
    if nt == 0 || batch == 0 {
        return;
    }
    let stride_y = p23_partials_stride(batch);
    debug_assert!(scratch.partials_p23.len() >= nt * stride_y);
    debug_assert!(y_out.len() >= batch * HIDDEN);

    let r_nt = nt.min(NUM_P23_G128).min(pool.max_threads()).max(1);
    let p_addr = scratch.partials_p23.as_ptr() as usize;
    let y_addr = y_out.as_mut_ptr() as usize;

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");

    pool.run(r_nt, &|rtid, n_act| {
        let g0 = (rtid * NUM_P23_G128) / n_act;
        let g1 = ((rtid + 1) * NUM_P23_G128) / n_act;
        if g0 >= g1 {
            return;
        }
        let p_ptr = p_addr as *const f32;
        let y_ptr = y_addr as *mut f32;

        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe {
                stage3_reduce_unpermute_p23_avx2_range::<ADD_TO_OUT>(
                    p_ptr, nt, batch, g0, g1, y_ptr,
                );
            }
            return;
        }

        for t in 0..batch {
            let tok_off = t * HIDDEN;
            for g in g0..g1 {
                let g_base = g * 128;
                for local in 0..128 {
                    let pos = g_base + local;
                    let mut sum = 0.0f32;
                    for tid in 0..nt {
                        sum += unsafe { *p_ptr.add(tid * stride_y + tok_off + pos) };
                    }
                    unsafe {
                        let dst = y_ptr.add(tok_off + cpu_slot_to_canon(pos));
                        if ADD_TO_OUT {
                            *dst += sum;
                        } else {
                            *dst = sum;
                        }
                    }
                }
            }
        }
    });
}

/// Reduce thread-local `p23`-permuted partials (`0..nt`) and unpermute (`+=`) into `y_out` ONCE.
#[inline]
fn reduce_unpermute_p23(
    pool: &CpuSpinPool,
    scratch: &mut CpuScratch,
    nt: usize,
    batch: usize,
    y_out: &mut [f32],
) {
    reduce_unpermute_p23_mode::<true>(pool, scratch, nt, batch, y_out);
}

/// Reduce thread-local `q4`-permuted partials (`0..nt`) and unpermute (`+=`) into `y_out` ONCE.
fn reduce_unpermute_q4(scratch: &mut CpuScratch, nt: usize, batch: usize, y_out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        unsafe {
            stage3_reduce_unpermute_q4_avx2(&scratch.partials_q4, nt, batch, y_out);
        }
        return;
    }

    let stride_y = batch * HIDDEN;
    scratch.y_perm[..stride_y].fill(0.0);
    for tid in 0..nt {
        let base = tid * stride_y;
        for i in 0..stride_y {
            scratch.y_perm[i] += scratch.partials_q4[base + i];
        }
    }
    for t in 0..batch {
        let off = t * HIDDEN;
        for pos in 0..HIDDEN {
            y_out[off + cpu_q4_slot_to_canon(pos)] += scratch.y_perm[off + pos];
        }
    }
}

/// Exact per-token Top-`keep_k` union + per-neuron masking for a shared expert (`ntok > 1`,
/// `keep_k < MOE_INTER`).
///
/// - For each active token `st in 0..ntok`, computes its OWN scores `|gate_silu[row][j]| * imp[j]`
///   in ascending `j` order and selects its exact Top-`keep_k` neurons via `select_nth_unstable_by`
///   (identical initial ordering and comparator to `ntok == 1` -> identical tie-breaking).
/// - Emits the sorted ascending union of active neuron indices into `union_out[..union_len]`.
/// - For every union neuron `j` and every active token `st` that did NOT select `j`, zeroes
///   `gate_buf[row * MOE_INTER + j] = 0.0` so Stage 2 (`up` + `down`) loads each union neuron ONCE
///   from RAM across all `ntok` tokens with ZERO cross-token leakage (exact `B=1` equivalence).
///
/// `row_indices[st]` is the row index inside `gate_buf` (`row * MOE_INTER + j`):
/// - Expert-Parallel uses dense `0..ntok` (`g_local[st * MOE_INTER + j]`),
/// - Neuron-Parallel uses batch indices `toks[..ntok]` (`gate_silu[(ei * batch + t) * MOE_INTER + j]`).
#[inline]
fn select_per_token_union_topk(
    gate_buf: &mut [f32],
    imp: &[f32],
    row_indices: &[usize],
    keep_k: usize,
    scores_scratch: &mut [(f32, u16)],
    union_out: &mut [u16; MOE_INTER],
) -> usize {
    let ntok = row_indices.len();
    debug_assert!(ntok > 1 && ntok <= MAX_BATCH);
    debug_assert!(keep_k > 0 && keep_k < MOE_INTER);
    debug_assert!(scores_scratch.len() >= MOE_INTER);
    debug_assert!(imp.len() >= MOE_INTER);

    let scores = &mut scores_scratch[..MOE_INTER];
    let mut tok_mask = [0u8; MOE_INTER];

    for (st, &row) in row_indices.iter().enumerate() {
        let g_tok = &gate_buf[row * MOE_INTER..(row + 1) * MOE_INTER];
        for j in 0..MOE_INTER {
            scores[j] = (g_tok[j].abs() * imp[j], j as u16);
        }
        scores.select_nth_unstable_by(keep_k, |a, b| b.0.total_cmp(&a.0));
        let bit = 1u8 << st;
        for &(_, j) in &scores[..keep_k] {
            tok_mask[j as usize] |= bit;
        }
    }

    let full_mask = ((1u16 << ntok) - 1) as u8;
    let mut union_len = 0usize;
    for j in 0..MOE_INTER {
        let m = tok_mask[j];
        if m == 0 {
            continue;
        }
        union_out[union_len] = j as u16;
        union_len += 1;
        if m != full_mask {
            for (st, &row) in row_indices.iter().enumerate() {
                if (m & (1u8 << st)) == 0 {
                    gate_buf[row * MOE_INTER + j] = 0.0;
                }
            }
        }
    }
    union_len
}

/// Stage 1.5 helper for Neuron-Parallel paths (`Q2`, `Q3`, `Sign1`, `Q4`):
/// - `k >= MOE_INTER`: dense `0..MOE_INTER` fast path (zero sorting/masking).
/// - `toks.len() == 1`: exact single-token `select_nth_unstable_by` fast path (zero overhead).
/// - `toks.len() > 1 && k < MOE_INTER`: exact per-token Top-`k` union + per-neuron zeroing.
#[inline]
fn finish_neuron_parallel_expert_topk(
    ei: usize,
    k: usize,
    toks: &[usize],
    imp: &[f32],
    g_exp: &mut [f32],
    s_exp: &mut [(f32, u16)],
    t_exp: &mut [(u16, u16)],
) -> usize {
    let ei16 = ei as u16;
    if k >= MOE_INTER {
        for j in 0..MOE_INTER {
            t_exp[j] = (ei16, j as u16);
        }
        return MOE_INTER;
    }
    if toks.len() == 1 {
        s_exp.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
        s_exp[..k].sort_unstable_by_key(|&(_, j)| j);
        for i in 0..k {
            t_exp[i] = (ei16, s_exp[i].1);
        }
        k
    } else {
        let mut union_idx = [0u16; MOE_INTER];
        let ulen = select_per_token_union_topk(g_exp, imp, toks, k, s_exp, &mut union_idx);
        for i in 0..ulen {
            t_exp[i] = (ei16, union_idx[i]);
        }
        ulen
    }
}

/// Per-expert gate-skip specification for the 1-barrier full-width `Q2` kernel.
///
/// - When `use_imp_norm == true` (production Cauchy-Schwarz L2-norm-aware mode):
///   each token `t` passes neuron `j` iff `eff_thr[t] == 0.0 || |silu(g)| * imp[j] >= eff_thr[t]`,
///   where `eff_thr[t] = thr[t] * mean(imp)`. Sacred Rank #1 / dominant (`frac >= 0.25`) tokens
///   receive `thr[t] = 0.0` (100% exact, NEVER skipped when `gate_skip_eps == 0.0`), while
///   non-sacred Ranks #2..#8 scale inversely with router weight (`tail_eps * factor[t]`).
/// - When `use_imp_norm == false`: raw uniform `|silu(g)| >= thr[t]` skipping.
#[derive(Clone, Copy, Debug, Default)]
struct GateSkipSpec {
    thr: [f32; MAX_BATCH],
    use_imp_norm: bool,
}

impl GateSkipSpec {
    #[inline]
    const fn none() -> Self {
        Self {
            thr: [0.0; MAX_BATCH],
            use_imp_norm: false,
        }
    }

    #[inline]
    fn from_dispatched(exp: &DispatchedExpert, prim_eps: f32, tail_eps: f32) -> Self {
        let mut thr = [0.0f32; MAX_BATCH];
        if prim_eps <= 0.0 && tail_eps <= 0.0 {
            return Self {
                thr,
                use_imp_norm: false,
            };
        }
        for t in 0..MAX_BATCH {
            if (exp.tok_mask & (1u8 << t)) == 0 {
                continue;
            }
            if exp.is_primary_for_gate_skip(t) {
                thr[t] = prim_eps;
            } else {
                thr[t] = tail_eps * exp.gate_skip_weight_factor[t];
            }
        }
        Self {
            thr,
            use_imp_norm: true,
        }
    }

    #[cfg(test)]
    #[inline]
    fn uniform_eps(eps: f32) -> Self {
        Self {
            thr: [eps.max(0.0); MAX_BATCH],
            use_imp_norm: false,
        }
    }
}

/// Compute the disjoint 8-neuron-aligned neuron range `[j0, j1)` for thread `(tid, n_act)` on
/// expert `ei` out of `inter` total neurons.
///
/// When `g8 = inter / 8` is not evenly divisible by `n_act` (e.g. `inter = 2048 -> g8 = 256` on
/// `n_act = 12` = 6P/12T where SMT siblings are `(c, c + 6)`), rotating
/// `eff_tid = (tid + ei * rem) % n_act` and assigning the `rem = g8 % n_act` extra tiles to
/// contiguous `eff_tid < rem` guarantees:
/// 1. All `rem` extra tiles land on distinct physical P-cores (never both SMT siblings of the same
///    core when `rem <= n_act / 2`, eliminating the permanent +4.8% P-Core 2 & 5 skew!).
/// 2. Rotating by `ei * rem` balances all physical cores to exact equality across `lcm(n_act, rem)/rem` experts.
/// 3. When `rem == 0` (e.g. `n_act = 1, 2, 4, 8`), `eff_tid = tid` preserves 0-ULP associativity.
#[inline(always)]
fn q2_thread_tile_range(inter: usize, tid: usize, n_act: usize, ei: usize) -> (usize, usize) {
    let g8 = inter / 8;
    let base = g8 / n_act;
    let rem = g8 % n_act;
    let eff_tid = if rem == 0 {
        tid
    } else {
        (tid + ei.wrapping_mul(rem)) % n_act
    };
    let tile0 = eff_tid * base + eff_tid.min(rem);
    let tiles = base + usize::from(eff_tid < rem);
    let j0 = tile0 * 8;
    let j1 = if eff_tid + 1 == n_act {
        inter
    } else {
        (tile0 + tiles) * 8
    };
    (j0, j1)
}

/// Per-thread full-width (`keep_k >= b2.inter`) `Q2` kernel for thread `(tid, n_act)`.
/// Supports arbitrary 8-aligned `b2.inter` (`768`, `1024`, `1280`, `2048`, ...), computing each
/// expert's 8-neuron-aligned slice `j0..j1` dynamically from `b2.inter`.
/// - On the contiguous `!all_skip` hot path: fuses `(gate_j, up_j)` via 2-row `dot2_p23_vnni_masked`
///   (halving `x_p23` L1d loads), relies on Golden Cove's hardware L2 streamer without LFB-flooding
///   `prefetch_range_t1` bursts, and flushes `M = 16` buffered neurons through zero-spill AVX-VNNI
///   `axpy_q2_vnni16_masked_m16` at `B >= 2` (and L1d-tiled `LUT8` at `B = 1`).
/// - On the sparse `all_skip` path (ONLY when ALL active tokens in `toks` have `spec.thr[t] > 0.0`):
///   probes the first 16 neurons (`j0..j0+16`) to compute scale-normalized `mean_score[t] =
///   mean(|silu(g_j)| * imp[j])` and `eff_thr[t] = spec.thr[t] * mean_score[t]` (falling back to
///   `0.0` if `slice_len < 16` or `mean_score[t] <= 1e-12`), pairs gates `(gate_j, gate_{j+1})`
///   via `dot2_p23`, prefetches `(ub_pf, ub_pf + 1024)` with 2 `_MM_HINT_T0` lines, buffers up to
///   `q_cnt == 16` active neurons, fuses matching-mask `up` pairs, and flushes through `VNNI16`
///   (`B >= 2`) / `LUT8 M=16` (`B = 1`).
#[allow(clippy::too_many_arguments)]
#[inline]
fn run_q2_full_width_thread_slice(
    experts: &[(
        ExpertBase2View<'_>,
        Option<ExpertLsb1View<'_>>,
        u8,
        [f32; MAX_BATCH],
        usize,
    )],
    per_exp_skip: Option<&[GateSkipSpec]>,
    active_idx: &[usize],
    tok_lists: &[[usize; MAX_BATCH]],
    tok_lens: &[usize],
    xq: &QuantInputBatch,
    use_vnni: bool,
    tid: usize,
    n_act: usize,
    local_y: &mut [f32],
) {
    let _ = use_vnni;
    for ei in 0..active_idx.len() {
        let src_idx = active_idx[ei];
        let src = &experts[src_idx];
        let b2 = src.0;
        let inter = b2.inter;
        let (j0, j1) = q2_thread_tile_range(inter, tid, n_act, ei);
        if j0 >= j1 {
            continue;
        }
        let weights = src.3;
        let toks = &tok_lists[ei][..tok_lens[ei]];
        let gate_b2 = b2.gate_base2();
        let gate_sc = b2.gate_sc2();
        let up_sc = b2.up_sc2();
        let dn_sc = b2.dn_sc2();

        let mut eff_thr = [0.0f32; MAX_BATCH];
        let mut raw_thr = [0.0f32; MAX_BATCH];
        let mut all_skip = false;
        let mut use_imp_norm = false;
        if let Some(spec) = per_exp_skip.map(|s| s[src_idx]) {
            use_imp_norm = spec.use_imp_norm;
            // ONLY take the sparse 2-pass gate-skip kernel when ALL active tokens in `toks` have
            // `spec.thr[t] > 0.0` (if any active token is exact `thr == 0.0`, zero neurons can be
            // skipped anyway, so stay in the faster contiguous fused `(gate, up)` kernel!).
            // For self-normalizing `use_imp_norm`, also require `j1 - j0 >= 16` for the 16-neuron
            // probe (else fall back to keeping all neurons on the contiguous kernel).
            if !toks.is_empty()
                && toks.iter().all(|&t| spec.thr[t] > 0.0)
                && (!use_imp_norm || (j1 - j0) >= 16)
            {
                all_skip = true;
                for &t in toks {
                    raw_thr[t] = spec.thr[t];
                    if !use_imp_norm {
                        eff_thr[t] = spec.thr[t];
                    }
                }
            }
        }

        if all_skip {
            let imp = b2.imp();

            // Software-pipelined 1-barrier dynamic Cauchy-Schwarz / self-normalized gate-skip path:
            // skips reading BOTH `up` (1 KB) and `down` (1 KB) whenever `|silu(gate)| * w_imp < eff_thr[t]`
            // for all active tokens, pairs gates `(gate_j, gate_{j+1})` via `dot2_p23`, issues only
            // 2 `_MM_HINT_T0` prefetches (`ub_pf` and `ub_pf + 1024`), buffers up to `q_cnt == 16`
            // active neurons, and flushes through L1d-tiled `LUT8 M=16` while keeping `B=1 == B>1`!
            #[cfg(target_arch = "x86_64")]
            if use_vnni {
                let mut q_j = [0usize; 16];
                let mut q_gs = [[0.0f32; MAX_BATCH]; 16];
                let mut q_mask = [0u8; 16];
                let mut q_cnt = 0usize;

                macro_rules! flush_active_q {
                    () => {{
                        let mut dn_b = [ptr::null::<u8>(); 16];
                        let mut dn_c = [[0.0f32; MAX_BATCH]; 16];
                        let mut m = 0usize;
                        while m < q_cnt {
                            let jj0 = q_j[m];
                            let am0 = q_mask[m];
                            let mut act_toks = [0usize; MAX_BATCH];
                            let mut act_len = 0usize;
                            for (st, &t) in toks.iter().enumerate() {
                                if (am0 & (1u8 << st)) != 0 {
                                    act_toks[act_len] = t;
                                    act_len += 1;
                                }
                            }
                            if m + 1 < q_cnt && q_mask[m + 1] == am0 {
                                let jj1 = q_j[m + 1];
                                let (ub0, db0) = b2.neuron_base2(jj0);
                                let (ub1, db1) = b2.neuron_base2(jj1);
                                let (u0, u1) = unsafe {
                                    dot2_p23_vnni_masked::<false>(
                                        ub0.as_ptr(),
                                        ptr::null(),
                                        up_sc[jj0],
                                        ub1.as_ptr(),
                                        ptr::null(),
                                        up_sc[jj1],
                                        xq,
                                        &act_toks[..act_len],
                                    )
                                };
                                let dsc0 = dn_sc[jj0];
                                let dsc1 = dn_sc[jj1];
                                dn_b[m] = db0.as_ptr();
                                dn_b[m + 1] = db1.as_ptr();
                                for &t in &act_toks[..act_len] {
                                    dn_c[m][t] = q_gs[m][t] * clamp_up(u0[t]) * dsc0 * weights[t];
                                    dn_c[m + 1][t] =
                                        q_gs[m + 1][t] * clamp_up(u1[t]) * dsc1 * weights[t];
                                }
                                m += 2;
                            } else {
                                let (ub, db) = b2.neuron_base2(jj0);
                                let uvals = unsafe {
                                    dot_p23_vnni_masked::<false>(
                                        ub.as_ptr(),
                                        ptr::null(),
                                        up_sc[jj0],
                                        xq,
                                        &act_toks[..act_len],
                                    )
                                };
                                let dsc = dn_sc[jj0];
                                dn_b[m] = db.as_ptr();
                                for &t in &act_toks[..act_len] {
                                    dn_c[m][t] =
                                        q_gs[m][t] * clamp_up(uvals[t]) * dsc * weights[t];
                                }
                                m += 1;
                            }
                        }
                        unsafe {
                            if toks.len() >= 2 {
                                axpy_q2_vnni16_masked_m16(
                                    &dn_b,
                                    &dn_c,
                                    q_cnt,
                                    toks,
                                    local_y.as_mut_ptr(),
                                );
                            } else {
                                axpy_q2_lut8_i8_masked_m16(
                                    &dn_b,
                                    &dn_c,
                                    q_cnt,
                                    toks,
                                    local_y.as_mut_ptr(),
                                );
                            }
                        }
                    }};
                }

                macro_rules! push_gate_silu {
                    ($jj:expr, $gs_vals:expr) => {{
                        let jj = $jj;
                        let gs_vals = $gs_vals;
                        let w_imp = if use_imp_norm { imp[jj] } else { 1.0f32 };
                        let mut gs_arr = [0.0f32; MAX_BATCH];
                        let mut act_mask = 0u8;
                        for (st, &t) in toks.iter().enumerate() {
                            let v = gs_vals[t];
                            let thr = eff_thr[t];
                            if thr == 0.0 || v.abs() * w_imp >= thr {
                                gs_arr[t] = v;
                                act_mask |= 1u8 << st;
                            }
                        }
                        if act_mask != 0 {
                            let (ub_pf, _) = b2.neuron_base2(jj);
                            unsafe {
                                use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                                _mm_prefetch(ub_pf.as_ptr() as *const i8, _MM_HINT_T0);
                                _mm_prefetch(ub_pf.as_ptr().add(1024) as *const i8, _MM_HINT_T0);
                            }
                            q_j[q_cnt] = jj;
                            q_gs[q_cnt] = gs_arr;
                            q_mask[q_cnt] = act_mask;
                            q_cnt += 1;
                            if q_cnt == 16 {
                                flush_active_q!();
                                q_cnt = 0;
                            }
                        }
                    }};
                }

                macro_rules! push_gate_neuron {
                    ($jj:expr, $gvals:expr) => {{
                        let gvals = $gvals;
                        let mut gs_vals = [0.0f32; MAX_BATCH];
                        for &t in toks {
                            gs_vals[t] = silu_clamped(gvals[t]);
                        }
                        push_gate_silu!($jj, gs_vals);
                    }};
                }

                let mut j = if use_imp_norm {
                    let mut probe_gs = [[0.0f32; MAX_BATCH]; 16];
                    let mut score_sum = [0.0f32; MAX_BATCH];
                    let mut p = 0usize;
                    while p < 16 {
                        let jj0 = j0 + p;
                        let jj1 = jj0 + 1;
                        let gb0 = &gate_b2[jj0 * 1024..(jj0 + 1) * 1024];
                        let gb1 = &gate_b2[jj1 * 1024..(jj1 + 1) * 1024];
                        let (g0, g1) = unsafe {
                            dot2_p23_vnni_masked::<false>(
                                gb0.as_ptr(),
                                ptr::null(),
                                gate_sc[jj0],
                                gb1.as_ptr(),
                                ptr::null(),
                                gate_sc[jj1],
                                xq,
                                toks,
                            )
                        };
                        let w0 = imp[jj0];
                        let w1 = imp[jj1];
                        for &t in toks {
                            let v0 = silu_clamped(g0[t]);
                            let v1 = silu_clamped(g1[t]);
                            probe_gs[p][t] = v0;
                            probe_gs[p + 1][t] = v1;
                            score_sum[t] += v0.abs() * w0 + v1.abs() * w1;
                        }
                        p += 2;
                    }
                    for &t in toks {
                        let mean_score = score_sum[t] * (1.0 / 16.0);
                        eff_thr[t] = if mean_score > 1e-12 {
                            raw_thr[t] * mean_score
                        } else {
                            0.0
                        };
                    }
                    for (p, gs_vals) in probe_gs.iter().enumerate() {
                        push_gate_silu!(j0 + p, *gs_vals);
                    }
                    j0 + 16
                } else {
                    j0
                };

                while j + 1 < j1 {
                    let gb0 = &gate_b2[j * 1024..(j + 1) * 1024];
                    let gb1 = &gate_b2[(j + 1) * 1024..(j + 2) * 1024];
                    let (g0, g1) = unsafe {
                        dot2_p23_vnni_masked::<false>(
                            gb0.as_ptr(),
                            ptr::null(),
                            gate_sc[j],
                            gb1.as_ptr(),
                            ptr::null(),
                            gate_sc[j + 1],
                            xq,
                            toks,
                        )
                    };
                    push_gate_neuron!(j, g0);
                    push_gate_neuron!(j + 1, g1);
                    j += 2;
                }
                if j < j1 {
                    let gb = &gate_b2[j * 1024..(j + 1) * 1024];
                    let gvals = unsafe {
                        dot_p23_vnni_masked::<false>(
                            gb.as_ptr(),
                            ptr::null(),
                            gate_sc[j],
                            xq,
                            toks,
                        )
                    };
                    push_gate_neuron!(j, gvals);
                }
                if q_cnt > 0 {
                    flush_active_q!();
                }
                continue;
            }

            // Scalar fallback with exact per-token Cauchy-Schwarz / self-normalized gate-skip
            macro_rules! finish_scalar_neuron {
                ($jj:expr, $gs_vals:expr) => {{
                    let jj = $jj;
                    let gs_vals = $gs_vals;
                    let w_imp = if use_imp_norm { imp[jj] } else { 1.0f32 };
                    let mut act_toks = [0usize; MAX_BATCH];
                    let mut act_len = 0usize;
                    let mut gs_arr = [0.0f32; MAX_BATCH];
                    for &t in toks {
                        let v = gs_vals[t];
                        let thr = eff_thr[t];
                        if thr == 0.0 || v.abs() * w_imp >= thr {
                            gs_arr[t] = v;
                            act_toks[act_len] = t;
                            act_len += 1;
                        }
                    }
                    if act_len > 0 {
                        let (ub, db) = b2.neuron_base2(jj);
                        let uvals = dot_p23_scalar_masked::<false>(
                            ub,
                            None,
                            up_sc[jj],
                            xq,
                            &act_toks[..act_len],
                        );
                        let dsc = dn_sc[jj];
                        let mut coeffs = [0.0f32; MAX_BATCH];
                        for &t in &act_toks[..act_len] {
                            coeffs[t] = gs_arr[t] * clamp_up(uvals[t]) * dsc * weights[t];
                        }
                        axpy_p23_scalar_masked::<false>(
                            db,
                            None,
                            coeffs,
                            &act_toks[..act_len],
                            local_y,
                        );
                    }
                }};
            }

            let j_start = if use_imp_norm {
                let mut probe_gs = [[0.0f32; MAX_BATCH]; 16];
                let mut score_sum = [0.0f32; MAX_BATCH];
                for p in 0..16 {
                    let jj = j0 + p;
                    let gb = &gate_b2[jj * 1024..(jj + 1) * 1024];
                    let gvals = dot_p23_scalar_masked::<false>(gb, None, gate_sc[jj], xq, toks);
                    let w_imp = imp[jj];
                    for &t in toks {
                        let v = silu_clamped(gvals[t]);
                        probe_gs[p][t] = v;
                        score_sum[t] += v.abs() * w_imp;
                    }
                }
                for &t in toks {
                    let mean_score = score_sum[t] * (1.0 / 16.0);
                    eff_thr[t] = if mean_score > 1e-12 {
                        raw_thr[t] * mean_score
                    } else {
                        0.0
                    };
                }
                for (p, gs_vals) in probe_gs.iter().enumerate() {
                    finish_scalar_neuron!(j0 + p, *gs_vals);
                }
                j0 + 16
            } else {
                j0
            };

            for j in j_start..j1 {
                let gb = &gate_b2[j * 1024..(j + 1) * 1024];
                let gvals = dot_p23_scalar_masked::<false>(gb, None, gate_sc[j], xq, toks);
                let mut gs_vals = [0.0f32; MAX_BATCH];
                for &t in toks {
                    gs_vals[t] = silu_clamped(gvals[t]);
                }
                finish_scalar_neuron!(j, gs_vals);
            }
            continue;
        }

        let mut j = j0;
        while j < j1 {
            #[cfg(target_arch = "x86_64")]
            if use_vnni {
                let mut cnt_total = 0usize;
                let mut dn_b = [ptr::null::<u8>(); 16];
                let mut dn_c = [[0.0f32; MAX_BATCH]; 16];
                while cnt_total < 16 && j + cnt_total < j1 {
                    let jj = j + cnt_total;
                    if jj + 2 < j1 {
                        let (ub_pf, _) = b2.neuron_base2(jj + 2);
                        unsafe {
                            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                            _mm_prefetch(
                                gate_b2.as_ptr().add((jj + 2) * 1024) as *const i8,
                                _MM_HINT_T0,
                            );
                            _mm_prefetch(ub_pf.as_ptr() as *const i8, _MM_HINT_T0);
                        }
                    }
                    let gb = &gate_b2[jj * 1024..(jj + 1) * 1024];
                    let (ub, db) = b2.neuron_base2(jj);
                    let (gvals, uvals) = unsafe {
                        dot2_p23_vnni_masked::<false>(
                            gb.as_ptr(),
                            ptr::null(),
                            gate_sc[jj],
                            ub.as_ptr(),
                            ptr::null(),
                            up_sc[jj],
                            xq,
                            toks,
                        )
                    };
                    let dsc = dn_sc[jj];
                    dn_b[cnt_total] = db.as_ptr();
                    for &t in toks {
                        dn_c[cnt_total][t] =
                            silu_clamped(gvals[t]) * clamp_up(uvals[t]) * dsc * weights[t];
                    }
                    cnt_total += 1;
                }
                unsafe {
                    if toks.len() >= 2 {
                        axpy_q2_vnni16_masked_m16(&dn_b, &dn_c, cnt_total, toks, local_y.as_mut_ptr());
                    } else {
                        axpy_q2_lut8_i8_masked_m16(&dn_b, &dn_c, cnt_total, toks, local_y.as_mut_ptr());
                    }
                }
                j += cnt_total;
                continue;
            }

            // Scalar fallback (ARM Mac / non-VNNI x86_64)
            let gb = &gate_b2[j * 1024..(j + 1) * 1024];
            let gvals = dot_p23_scalar_masked::<false>(gb, None, gate_sc[j], xq, toks);
            let (ub, db) = b2.neuron_base2(j);
            let uvals = dot_p23_scalar_masked::<false>(ub, None, up_sc[j], xq, toks);
            let dsc = dn_sc[j];
            let mut coeffs = [0.0f32; MAX_BATCH];
            for &t in toks {
                coeffs[t] = silu_clamped(gvals[t]) * clamp_up(uvals[t]) * dsc * weights[t];
            }
            axpy_p23_scalar_masked::<false>(db, None, coeffs, toks, local_y);
            j += 1;
        }
    }
}

/// Per-thread full-width (`keep_k >= MOE_INTER`) `Sign1` kernel for neuron slice `j0..j1`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn run_sign1_full_width_thread_slice(
    experts: &[(Sign1ExpertView<'_>, u8, [f32; MAX_BATCH])],
    active_idx: &[usize],
    tok_lists: &[[usize; MAX_BATCH]],
    tok_lens: &[usize],
    xq: &QuantInputBatch,
    use_vnni: bool,
    j0: usize,
    j1: usize,
    local_y: &mut [f32],
) {
    let _ = use_vnni;
    for ei in 0..active_idx.len() {
        let src = &experts[active_idx[ei]];
        let s1 = src.0;
        let weights = src.2;
        let toks = &tok_lists[ei][..tok_lens[ei]];
        let gate_s1 = s1.gate_sign1();
        let gate_sc = s1.gate_sc1();
        let up_sc = s1.up_sc1();
        let dn_sc = s1.dn_sc1();

        let mut j = j0;
        while j < j1 {
            #[cfg(target_arch = "x86_64")]
            if use_vnni {
                let mut cnt = 0usize;
                let mut dn_s = [ptr::null::<u8>(); 4];
                let mut dn_c = [[0.0f32; MAX_BATCH]; 4];
                while cnt < 4 && j + cnt < j1 {
                    let jj = j + cnt;
                    if jj + 4 < j1 {
                        let (us_pf, _) = s1.neuron_sign1(jj + 4);
                        unsafe {
                            prefetch_range_t1(
                                gate_s1.as_ptr().add((jj + 4) * SIGN1_ROW_BYTES),
                                SIGN1_ROW_BYTES,
                            );
                            prefetch_range_t1(us_pf.as_ptr(), 2 * SIGN1_ROW_BYTES);
                        }
                    }
                    let row = &gate_s1[jj * SIGN1_ROW_BYTES..(jj + 1) * SIGN1_ROW_BYTES];
                    let gvals =
                        unsafe { dot_sign1_vnni_masked(row.as_ptr(), gate_sc[jj], xq, toks) };
                    let (us, ds) = s1.neuron_sign1(jj);
                    let uvals =
                        unsafe { dot_sign1_vnni_masked(us.as_ptr(), up_sc[jj], xq, toks) };
                    let dsc = dn_sc[jj];
                    dn_s[cnt] = ds.as_ptr();
                    for &t in toks {
                        dn_c[cnt][t] =
                            silu_clamped(gvals[t]) * clamp_up(uvals[t]) * dsc * weights[t];
                    }
                    cnt += 1;
                }
                unsafe {
                    axpy_sign1_lut4_i8_masked(dn_s, dn_c, cnt, toks, local_y.as_mut_ptr());
                }
                j += cnt;
                continue;
            }

            // Scalar fallback (ARM Mac / non-VNNI x86_64)
            let row = &gate_s1[j * SIGN1_ROW_BYTES..(j + 1) * SIGN1_ROW_BYTES];
            let gvals = dot_sign1_scalar_masked(row, gate_sc[j], xq, toks);
            let (us, ds) = s1.neuron_sign1(j);
            let uvals = dot_sign1_scalar_masked(us, up_sc[j], xq, toks);
            let dsc = dn_sc[j];
            let mut coeffs = [0.0f32; MAX_BATCH];
            for &t in toks {
                coeffs[t] = silu_clamped(gvals[t]) * clamp_up(uvals[t]) * dsc * weights[t];
            }
            axpy_sign1_scalar_masked(ds, coeffs, toks, local_y);
            j += 1;
        }
    }
}

/// Single-barrier fused full-width (`keep_k >= MOE_INTER`) `Q2` + `Sign1` accumulation into
/// `scratch.partials_p23` in exact order (`ram_q2 -> ram_s1 -> pf_q2 -> pf_s1`).
/// Eliminates up to 3 spin barriers per layer while remaining 100% bit-exact per thread `tid`
/// and neuron slice `j0..j1`.
#[allow(clippy::too_many_arguments)]
fn accumulate_q2_and_sign1_full_width_into_partials(
    pool: &CpuSpinPool,
    scratch: &mut CpuScratch,
    ram_q2: &[(
        ExpertBase2View<'_>,
        Option<ExpertLsb1View<'_>>,
        u8,
        [f32; MAX_BATCH],
        usize,
    )],
    ram_q2_skip: Option<&[GateSkipSpec]>,
    ram_s1: &[(Sign1ExpertView<'_>, u8, [f32; MAX_BATCH])],
    pf_q2: &[(
        ExpertBase2View<'_>,
        Option<ExpertLsb1View<'_>>,
        u8,
        [f32; MAX_BATCH],
        usize,
    )],
    pf_q2_skip: Option<&[GateSkipSpec]>,
    pf_s1: &[(Sign1ExpertView<'_>, u8, [f32; MAX_BATCH])],
    xq: &QuantInputBatch,
    nt: usize,
    zero_partials: bool,
) -> bool {
    let batch = xq.batch;
    if batch == 0 {
        return false;
    }

    scratch.active_idx.clear();
    scratch.tok_lists.clear();
    scratch.tok_lens.clear();

    let rq2_s = scratch.active_idx.len();
    for (i, exp) in ram_q2.iter().enumerate() {
        if exp.4 == 0 {
            continue;
        }
        let (list, cnt) = decode_tok_mask(exp.2, batch);
        if cnt > 0 {
            scratch.active_idx.push(i);
            scratch.tok_lists.push(list);
            scratch.tok_lens.push(cnt);
        }
    }
    let rq2_e = scratch.active_idx.len();

    let rs1_s = scratch.active_idx.len();
    for (i, exp) in ram_s1.iter().enumerate() {
        let (list, cnt) = decode_tok_mask(exp.1, batch);
        if cnt > 0 {
            scratch.active_idx.push(i);
            scratch.tok_lists.push(list);
            scratch.tok_lens.push(cnt);
        }
    }
    let rs1_e = scratch.active_idx.len();

    let pq2_s = scratch.active_idx.len();
    for (i, exp) in pf_q2.iter().enumerate() {
        if exp.4 == 0 {
            continue;
        }
        let (list, cnt) = decode_tok_mask(exp.2, batch);
        if cnt > 0 {
            scratch.active_idx.push(i);
            scratch.tok_lists.push(list);
            scratch.tok_lens.push(cnt);
        }
    }
    let pq2_e = scratch.active_idx.len();

    let ps1_s = scratch.active_idx.len();
    for (i, exp) in pf_s1.iter().enumerate() {
        let (list, cnt) = decode_tok_mask(exp.1, batch);
        if cnt > 0 {
            scratch.active_idx.push(i);
            scratch.tok_lists.push(list);
            scratch.tok_lens.push(cnt);
        }
    }
    let ps1_e = scratch.active_idx.len();

    if scratch.active_idx.is_empty() {
        return false;
    }

    scratch.ensure_p23_partials_only(batch, nt);

    let use_vnni = has_avx_vnni();
    let active_idx_ref = scratch.active_idx.as_slice();
    let tok_lists_ref = scratch.tok_lists.as_slice();
    let tok_lens_ref = scratch.tok_lens.as_slice();
    let p_base = scratch.partials_p23.as_mut_ptr() as usize;
    let stride_y = p23_partials_stride(batch);
    let active_len = batch * HIDDEN;

    pool.run(nt, &|tid, n_act| {
        let local_y = unsafe {
            std::slice::from_raw_parts_mut((p_base as *mut f32).add(tid * stride_y), active_len)
        };
        if zero_partials {
            local_y.fill(0.0);
        }
        // Align full-width slices to 8-neuron tiles (exact multiple of LUT8 Q2 & M=4 Sign1 LUT4
        // groups; reduces `nt = 12` P-core load skew from +3.1% / +10% core-to-core to +0.78%!)
        let g8 = MOE_INTER / 8;
        let j0 = ((tid * g8) / n_act) * 8;
        let j1 = (((tid + 1) * g8) / n_act) * 8;

        if rq2_s < rq2_e {
            run_q2_full_width_thread_slice(
                ram_q2,
                ram_q2_skip,
                &active_idx_ref[rq2_s..rq2_e],
                &tok_lists_ref[rq2_s..rq2_e],
                &tok_lens_ref[rq2_s..rq2_e],
                xq,
                use_vnni,
                tid,
                n_act,
                local_y,
            );
        }
        if rs1_s < rs1_e {
            run_sign1_full_width_thread_slice(
                ram_s1,
                &active_idx_ref[rs1_s..rs1_e],
                &tok_lists_ref[rs1_s..rs1_e],
                &tok_lens_ref[rs1_s..rs1_e],
                xq,
                use_vnni,
                j0,
                j1,
                local_y,
            );
        }
        if pq2_s < pq2_e {
            run_q2_full_width_thread_slice(
                pf_q2,
                pf_q2_skip,
                &active_idx_ref[pq2_s..pq2_e],
                &tok_lists_ref[pq2_s..pq2_e],
                &tok_lens_ref[pq2_s..pq2_e],
                xq,
                use_vnni,
                tid,
                n_act,
                local_y,
            );
        }
        if ps1_s < ps1_e {
            run_sign1_full_width_thread_slice(
                pf_s1,
                &active_idx_ref[ps1_s..ps1_e],
                &tok_lists_ref[ps1_s..ps1_e],
                &tok_lens_ref[ps1_s..ps1_e],
                xq,
                use_vnni,
                j0,
                j1,
                local_y,
            );
        }
    });

    true
}

/// Accumulate a batch of `Q2` (`Q3=false`) or `Q3` (`Q3=true`) experts into `scratch.partials_p23`
/// using zero-contention static per-expert row/neuron partitioning, with per-expert `keep_k`
/// (`experts[i].4`).
/// Returns `true` if any active work was accumulated into `partials_p23`.
#[allow(clippy::too_many_arguments)]
fn accumulate_p23_into_partials<const Q3: bool>(
    pool: &CpuSpinPool,
    scratch: &mut CpuScratch,
    experts: &[(
        ExpertBase2View<'_>,
        Option<ExpertLsb1View<'_>>,
        u8,
        [f32; MAX_BATCH],
        usize,
    )],
    xq: &QuantInputBatch,
    nt: usize,
    zero_partials: bool,
) -> bool {
    accumulate_p23_into_partials_skip::<Q3>(pool, scratch, experts, None, xq, nt, zero_partials)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn accumulate_p23_into_partials_eps<const Q3: bool>(
    pool: &CpuSpinPool,
    scratch: &mut CpuScratch,
    experts: &[(
        ExpertBase2View<'_>,
        Option<ExpertLsb1View<'_>>,
        u8,
        [f32; MAX_BATCH],
        usize,
    )],
    per_exp_eps: Option<&[f32]>,
    xq: &QuantInputBatch,
    nt: usize,
    zero_partials: bool,
) -> bool {
    if let Some(eps) = per_exp_eps {
        let specs: Vec<GateSkipSpec> = eps.iter().map(|&e| GateSkipSpec::uniform_eps(e)).collect();
        accumulate_p23_into_partials_skip::<Q3>(
            pool,
            scratch,
            experts,
            Some(&specs),
            xq,
            nt,
            zero_partials,
        )
    } else {
        accumulate_p23_into_partials_skip::<Q3>(pool, scratch, experts, None, xq, nt, zero_partials)
    }
}

/// Accumulate a batch of `Q2` (`Q3=false`) or `Q3` (`Q3=true`) experts into `scratch.partials_p23`
/// using zero-contention static per-expert row/neuron partitioning, with per-expert `keep_k`
/// (`experts[i].4`) and optional per-expert `GateSkipSpec` (applied on the 1-barrier full-width
/// `Q2` fast path with exact `B=1 == B>1` per-token equivalence).
#[allow(clippy::too_many_arguments)]
fn accumulate_p23_into_partials_skip<const Q3: bool>(
    pool: &CpuSpinPool,
    scratch: &mut CpuScratch,
    experts: &[(
        ExpertBase2View<'_>,
        Option<ExpertLsb1View<'_>>,
        u8,
        [f32; MAX_BATCH],
        usize,
    )],
    per_exp_skip: Option<&[GateSkipSpec]>,
    xq: &QuantInputBatch,
    nt: usize,
    zero_partials: bool,
) -> bool {
    let batch = xq.batch;
    if experts.is_empty() || batch == 0 {
        return false;
    }

    scratch.active_idx.clear();
    scratch.tok_lists.clear();
    scratch.tok_lens.clear();
    for (i, exp) in experts.iter().enumerate() {
        if exp.4 == 0 {
            continue;
        }
        let (list, cnt) = decode_tok_mask(exp.2, batch);
        if cnt > 0 {
            scratch.active_idx.push(i);
            scratch.tok_lists.push(list);
            scratch.tok_lens.push(cnt);
        }
    }
    let n_exp = scratch.active_idx.len();
    if n_exp == 0 {
        return false;
    }

    scratch.ensure_capacity(n_exp, batch, nt, false);

    let use_vnni = has_avx_vnni();
    let _ = use_vnni;

    // Single-Pass Fused Full-Width (`keep_k >= b2.inter`) Q2 fast path:
    // ZERO `gate_silu` / `scores` / `tasks` buffer traffic, 1 spin barrier instead of 3, and ZERO
    // stragglers for ANY `n_exp = 1..32` and ANY 8-aligned `b2.inter` (`768`, `1024`, `1280`, `2048`).
    let all_full_width = !Q3
        && scratch
            .active_idx
            .iter()
            .all(|&idx| experts[idx].4 >= experts[idx].0.inter);
    if all_full_width {
        let active_idx_ref = scratch.active_idx.as_slice();
        let tok_lists_ref = scratch.tok_lists.as_slice();
        let tok_lens_ref = scratch.tok_lens.as_slice();
        let p_base = scratch.partials_p23.as_mut_ptr() as usize;
        let stride_y = p23_partials_stride(batch);
        let active_len = batch * HIDDEN;

        pool.run(nt, &|tid, n_act| {
            let local_y = unsafe {
                std::slice::from_raw_parts_mut(
                    (p_base as *mut f32).add(tid * stride_y),
                    active_len,
                )
            };
            if zero_partials {
                local_y.fill(0.0);
            }
            run_q2_full_width_thread_slice(
                experts,
                per_exp_skip,
                active_idx_ref,
                tok_lists_ref,
                tok_lens_ref,
                xq,
                use_vnni,
                tid,
                n_act,
                local_y,
            );
        });

        return true;
    }

    // Single-barrier Expert-Parallel fast path (`Q2` when `n_exp >= 2 * nt && n_exp >= 4`):
    // Requires >= 2 experts/thread so LPT descending-token work-stealing absorbs uneven token masks;
    // for smaller `n_exp` (typical decode), neuron-parallel splits every expert evenly across all
    // threads with zero stragglers (`~53 GB/s` on i7-13620H DDR5-5200!).
    if !Q3 && n_exp >= 2 * nt && n_exp >= 4 {
        scratch.order.clear();
        scratch.order.extend(0..n_exp);
        let active_idx_for_sort = scratch.active_idx.as_slice();
        let tok_lens_for_sort = scratch.tok_lens.as_slice();
        scratch.order.sort_unstable_by(|&a, &b| {
            tok_lens_for_sort[b]
                .cmp(&tok_lens_for_sort[a])
                .then_with(|| {
                    experts[active_idx_for_sort[b]]
                        .4
                        .cmp(&experts[active_idx_for_sort[a]].4)
                })
                .then_with(|| a.cmp(&b))
        });

        let active_idx_ref = scratch.active_idx.as_slice();
        let tok_lists_ref = scratch.tok_lists.as_slice();
        let tok_lens_ref = scratch.tok_lens.as_slice();
        let order_ref = scratch.order.as_slice();
        let g_base = scratch.gate_silu.as_mut_ptr() as usize;
        let s_base = scratch.scores.as_mut_ptr() as usize;
        let p_base = scratch.partials_p23.as_mut_ptr() as usize;
        let stride_y = p23_partials_stride(batch);
        let active_len = batch * HIDDEN;
        let next_ei = AtomicUsize::new(0);

        pool.run(nt, &|tid, _n_act| {
            let local_y = unsafe {
                std::slice::from_raw_parts_mut(
                    (p_base as *mut f32).add(tid * stride_y),
                    active_len,
                )
            };
            if zero_partials {
                local_y.fill(0.0);
            }
            let g_local = unsafe {
                std::slice::from_raw_parts_mut(
                    (g_base as *mut f32).add(tid * batch * MOE_INTER),
                    batch * MOE_INTER,
                )
            };
            let s_local = unsafe {
                std::slice::from_raw_parts_mut(
                    (s_base as *mut (f32, u16)).add(tid * MOE_INTER),
                    MOE_INTER,
                )
            };

            loop {
                let ord_idx = next_ei.fetch_add(1, Ordering::Relaxed);
                if ord_idx >= n_exp {
                    break;
                }
                let ei = order_ref[ord_idx];
                let src = &experts[active_idx_ref[ei]];
                let b2 = src.0;
                let weights = src.3;
                let k = src.4.min(MOE_INTER);
                let toks = &tok_lists_ref[ei][..tok_lens_ref[ei]];
                let ntok = toks.len();
                let imp_sl = b2.imp();
                let gate_b2 = b2.gate_base2();
                let gate_sc = b2.gate_sc2();

                // Stage 1: Full gate (2048 rows) into L1/L2-hot thread-local `g_local` & `s_local`
                for j in 0..MOE_INTER {
                    #[cfg(target_arch = "x86_64")]
                    if j + 2 < MOE_INTER {
                        unsafe {
                            prefetch_range_t1(gate_b2.as_ptr().add((j + 2) * 1024), 1024);
                        }
                    }
                    let gb = &gate_b2[j * 1024..(j + 1) * 1024];
                    let sc = gate_sc[j];
                    #[cfg(target_arch = "x86_64")]
                    let vals = if use_vnni {
                        unsafe {
                            dot_p23_vnni_masked::<false>(gb.as_ptr(), ptr::null(), sc, xq, toks)
                        }
                    } else {
                        dot_p23_scalar_masked::<false>(gb, None, sc, xq, toks)
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let vals = dot_p23_scalar_masked::<false>(gb, None, sc, xq, toks);
                    if ntok == 1 {
                        let gs = silu_clamped(vals[toks[0]]);
                        g_local[j] = gs;
                        s_local[j] = (gs.abs() * imp_sl[j], j as u16);
                    } else {
                        for (st, &t) in toks.iter().enumerate() {
                            g_local[st * MOE_INTER + j] = silu_clamped(vals[t]);
                        }
                    }
                }

                // Stage 1.5: Inline 2D-sparse top-k selection on hot L1d `s_local`
                // (`ntok == 1 || k >= MOE_INTER`: zero-overhead fast path; `ntok > 1 && k < MOE_INTER`:
                // exact per-token Top-k union + per-neuron zeroing -> exact B=1 equivalence!)
                let active_k = if k < MOE_INTER {
                    if ntok == 1 {
                        s_local.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
                        s_local[..k].sort_unstable_by_key(|&(_, j)| j);
                        k
                    } else {
                        const DENSE_ROWS: [usize; MAX_BATCH] = [0, 1, 2, 3, 4, 5, 6, 7];
                        let mut union_idx = [0u16; MOE_INTER];
                        let ulen = select_per_token_union_topk(
                            g_local,
                            imp_sl,
                            &DENSE_ROWS[..ntok],
                            k,
                            s_local,
                            &mut union_idx,
                        );
                        for i in 0..ulen {
                            s_local[i].1 = union_idx[i];
                        }
                        ulen
                    }
                } else {
                    if ntok > 1 {
                        for j in 0..MOE_INTER {
                            s_local[j].1 = j as u16;
                        }
                    }
                    MOE_INTER
                };

                // Stage 2: Immediate up + zero-multiply LUT4 down-projection into `local_y`
                let up_sc_sl = b2.up_sc2();
                let dn_sc_sl = b2.dn_sc2();
                let mut idx = 0usize;
                while idx < active_k {
                    #[cfg(target_arch = "x86_64")]
                    if use_vnni {
                        let mut cnt = 0usize;
                        let mut dn_b = [ptr::null::<u8>(); 4];
                        let mut dn_c = [[0.0f32; MAX_BATCH]; 4];
                        while cnt < 4 && idx + cnt < active_k {
                            let j = s_local[idx + cnt].1 as usize;
                            if idx + cnt + 4 < active_k {
                                let j_pf = s_local[idx + cnt + 4].1 as usize;
                                let (ub_pf, _) = b2.neuron_base2(j_pf);
                                unsafe {
                                    prefetch_range_t1(ub_pf.as_ptr(), 2048);
                                }
                            }
                            let (ub, db) = b2.neuron_base2(j);
                            let uvals = unsafe {
                                dot_p23_vnni_masked::<false>(
                                    ub.as_ptr(),
                                    ptr::null(),
                                    up_sc_sl[j],
                                    xq,
                                    toks,
                                )
                            };
                            let dn_sc = dn_sc_sl[j];
                            dn_b[cnt] = db.as_ptr();
                            for (st, &t) in toks.iter().enumerate() {
                                let gs = g_local[st * MOE_INTER + j];
                                dn_c[cnt][t] = gs * clamp_up(uvals[t]) * dn_sc * weights[t];
                            }
                            cnt += 1;
                        }
                        unsafe {
                            axpy_q2_lut4_i8_masked(dn_b, dn_c, cnt, toks, local_y.as_mut_ptr());
                        }
                        idx += cnt;
                        continue;
                    }

                    let j = s_local[idx].1 as usize;
                    let (ub, db) = b2.neuron_base2(j);
                    let uvals = dot_p23_scalar_masked::<false>(ub, None, up_sc_sl[j], xq, toks);
                    let dn_sc = dn_sc_sl[j];
                    let mut coeffs = [0.0f32; MAX_BATCH];
                    for (st, &t) in toks.iter().enumerate() {
                        let gs = g_local[st * MOE_INTER + j];
                        coeffs[t] = gs * clamp_up(uvals[t]) * dn_sc * weights[t];
                    }
                    axpy_p23_scalar_masked::<false>(db, None, coeffs, toks, local_y);
                    idx += 1;
                }
            }
        });

        return true;
    }

    let active_idx_ref = scratch.active_idx.as_slice();
    let tok_lists_ref = scratch.tok_lists.as_slice();
    let tok_lens_ref = scratch.tok_lens.as_slice();

    // Stage 1: Static per-expert range partitioning across `nt` (0 atomics, 100% balanced!)
    {
        let g_base = scratch.gate_silu.as_mut_ptr() as usize;
        let s_base = scratch.scores.as_mut_ptr() as usize;
        pool.run(nt, &|tid, n_act| {
            let g_ptr = g_base as *mut f32;
            let s_ptr = s_base as *mut (f32, u16);
            let j0 = (tid * MOE_INTER) / n_act;
            let j1 = ((tid + 1) * MOE_INTER) / n_act;
            for ei in 0..n_exp {
                let src = &experts[active_idx_ref[ei]];
                let b2 = src.0;
                let imp_sl = b2.imp();
                let gate_b2 = b2.gate_base2();
                let toks = &tok_lists_ref[ei][..tok_lens_ref[ei]];
                let ntok = toks.len();
                let s_off = ei * MOE_INTER;
                if Q3 {
                    let l1 = src.1.expect("LSB-1b view required for Q3");
                    let gate_l1 = l1.gate_lsb1();
                    let gate_sc = l1.gate_sc3();
                    for j in j0..j1 {
                        #[cfg(target_arch = "x86_64")]
                        if j + 2 < j1 {
                            unsafe {
                                prefetch_range_t1(gate_b2.as_ptr().add((j + 2) * 1024), 1024);
                                prefetch_range_t1(gate_l1.as_ptr().add((j + 2) * 512), 512);
                            }
                        }
                        let gb = &gate_b2[j * 1024..(j + 1) * 1024];
                        let gl = &gate_l1[j * 512..(j + 1) * 512];
                        let sc = gate_sc[j];
                        #[cfg(target_arch = "x86_64")]
                        let vals = if use_vnni {
                            unsafe {
                                dot_p23_vnni_masked::<true>(gb.as_ptr(), gl.as_ptr(), sc, xq, toks)
                            }
                        } else {
                            dot_p23_scalar_masked::<true>(gb, Some(gl), sc, xq, toks)
                        };
                        #[cfg(not(target_arch = "x86_64"))]
                        let vals = dot_p23_scalar_masked::<true>(gb, Some(gl), sc, xq, toks);
                        if ntok == 1 {
                            let t0 = toks[0];
                            let gs = silu_clamped(vals[t0]);
                            unsafe {
                                *g_ptr.add((ei * batch + t0) * MOE_INTER + j) = gs;
                                *s_ptr.add(s_off + j) = (gs.abs() * imp_sl[j], j as u16);
                            }
                        } else {
                            for &t in toks {
                                let gs = silu_clamped(vals[t]);
                                unsafe {
                                    *g_ptr.add((ei * batch + t) * MOE_INTER + j) = gs;
                                }
                            }
                        }
                    }
                } else {
                    let gate_sc = b2.gate_sc2();
                    for j in j0..j1 {
                        #[cfg(target_arch = "x86_64")]
                        if j + 2 < j1 {
                            unsafe {
                                prefetch_range_t1(gate_b2.as_ptr().add((j + 2) * 1024), 1024);
                            }
                        }
                        let gb = &gate_b2[j * 1024..(j + 1) * 1024];
                        let sc = gate_sc[j];
                        #[cfg(target_arch = "x86_64")]
                        let vals = if use_vnni {
                            unsafe {
                                dot_p23_vnni_masked::<false>(gb.as_ptr(), ptr::null(), sc, xq, toks)
                            }
                        } else {
                            dot_p23_scalar_masked::<false>(gb, None, sc, xq, toks)
                        };
                        #[cfg(not(target_arch = "x86_64"))]
                        let vals = dot_p23_scalar_masked::<false>(gb, None, sc, xq, toks);
                        if ntok == 1 {
                            let t0 = toks[0];
                            let gs = silu_clamped(vals[t0]);
                            unsafe {
                                *g_ptr.add((ei * batch + t0) * MOE_INTER + j) = gs;
                                *s_ptr.add(s_off + j) = (gs.abs() * imp_sl[j], j as u16);
                            }
                        } else {
                            for &t in toks {
                                let gs = silu_clamped(vals[t]);
                                unsafe {
                                    *g_ptr.add((ei * batch + t) * MOE_INTER + j) = gs;
                                }
                            }
                        }
                    }
                }
            }
        });
    }

    // Stage 1.5: Per-expert 2D-sparse top-k selection (exact per-token union + masking when ntok > 1;
    // inline on caller when n_exp == 1 to skip barrier)
    if n_exp == 1 {
        let toks = &tok_lists_ref[0][..tok_lens_ref[0]];
        let src0 = &experts[active_idx_ref[0]];
        let imp_sl = src0.0.imp();
        let k = src0.4.min(MOE_INTER);
        scratch.expert_k[0] = finish_neuron_parallel_expert_topk(
            0,
            k,
            toks,
            imp_sl,
            &mut scratch.gate_silu[..batch * MOE_INTER],
            &mut scratch.scores[..MOE_INTER],
            &mut scratch.tasks[..MOE_INTER],
        );
    } else {
        let g_base = scratch.gate_silu.as_mut_ptr() as usize;
        let s_base = scratch.scores.as_mut_ptr() as usize;
        let t_base = scratch.tasks.as_mut_ptr() as usize;
        let ek_base = scratch.expert_k.as_mut_ptr() as usize;
        pool.run(nt.min(n_exp), &|tid, n_act| {
            let g_ptr = g_base as *mut f32;
            let s_ptr = s_base as *mut (f32, u16);
            let t_ptr = t_base as *mut (u16, u16);
            let ek_ptr = ek_base as *mut usize;
            let mut ei = tid;
            while ei < n_exp {
                let toks = &tok_lists_ref[ei][..tok_lens_ref[ei]];
                let src = &experts[active_idx_ref[ei]];
                let imp_sl = src.0.imp();
                let k = src.4.min(MOE_INTER);
                let g_exp = unsafe {
                    std::slice::from_raw_parts_mut(
                        g_ptr.add(ei * batch * MOE_INTER),
                        batch * MOE_INTER,
                    )
                };
                let s_exp =
                    unsafe { std::slice::from_raw_parts_mut(s_ptr.add(ei * MOE_INTER), MOE_INTER) };
                let t_exp =
                    unsafe { std::slice::from_raw_parts_mut(t_ptr.add(ei * MOE_INTER), MOE_INTER) };
                let ulen =
                    finish_neuron_parallel_expert_topk(ei, k, toks, imp_sl, g_exp, s_exp, t_exp);
                unsafe {
                    *ek_ptr.add(ei) = ulen;
                }
                ei += n_act;
            }
        });
    }

    // Stage 2: Static per-expert range partitioning across `nt` (0 atomics, sequential streaming!)
    let g_base = scratch.gate_silu.as_ptr() as usize;
    let p_base = scratch.partials_p23.as_mut_ptr() as usize;
    let tasks_ref = &scratch.tasks[..n_exp * MOE_INTER];
    let expert_k_ref = &scratch.expert_k[..n_exp];
    let stride_y = p23_partials_stride(batch);
    let active_len = batch * HIDDEN;

    pool.run(nt, &|tid, n_act| {
        let local_y = unsafe {
            std::slice::from_raw_parts_mut((p_base as *mut f32).add(tid * stride_y), active_len)
        };
        if zero_partials {
            local_y.fill(0.0);
        }
        let g_ptr = g_base as *const f32;

        for ei in 0..n_exp {
            let src = &experts[active_idx_ref[ei]];
            let b2 = src.0;
            let weights = src.3;
            let toks = &tok_lists_ref[ei][..tok_lens_ref[ei]];
            let ek = expert_k_ref[ei];
            // Align Stage 2 boundaries to 4-neuron LUT4 groups so every thread runs full 4-neuron
            // `axpy_q2_lut4_i8_masked` tiles with thread-count-invariant `i8` LUT quantization!
            let g4 = ek / 4;
            let i0 = if tid == 0 { 0 } else { ((tid * g4) / n_act) * 4 };
            let i1 = if tid + 1 == n_act { ek } else { (((tid + 1) * g4) / n_act) * 4 };
            let t_off = ei * MOE_INTER;
            let mut idx = t_off + i0;
            let end = t_off + i1;

            while idx < end {
                #[cfg(target_arch = "x86_64")]
                if use_vnni {
                    let mut cnt = 0usize;
                    let mut dn_b = [ptr::null::<u8>(); 4];
                    let mut dn_l = [ptr::null::<u8>(); 4];
                    let mut dn_c = [[0.0f32; MAX_BATCH]; 4];
                    while cnt < 4 && idx + cnt < end {
                        let j = tasks_ref[idx + cnt].1 as usize;
                        if idx + cnt + 4 < end {
                            let j_pf = tasks_ref[idx + cnt + 4].1 as usize;
                            let (ub_pf, _) = b2.neuron_base2(j_pf);
                            unsafe {
                                prefetch_range_t1(ub_pf.as_ptr(), 2048);
                            }
                            if Q3 {
                                let l1 = src.1.expect("LSB-1b view required for Q3");
                                let (ul_pf, _) = l1.neuron_lsb1(j_pf);
                                unsafe {
                                    prefetch_range_t1(ul_pf.as_ptr(), 1024);
                                }
                            }
                        }
                        let (ub, db) = b2.neuron_base2(j);
                        let (uvals, dn_sc, dl_ptr) = if Q3 {
                            let l1 = src.1.expect("LSB-1b view required for Q3");
                            let (ul, dl) = l1.neuron_lsb1(j);
                            let uv = unsafe {
                                dot_p23_vnni_masked::<true>(
                                    ub.as_ptr(),
                                    ul.as_ptr(),
                                    l1.up_sc3()[j],
                                    xq,
                                    toks,
                                )
                            };
                            (uv, l1.dn_sc3()[j], dl.as_ptr())
                        } else {
                            let uv = unsafe {
                                dot_p23_vnni_masked::<false>(
                                    ub.as_ptr(),
                                    ptr::null(),
                                    b2.up_sc2()[j],
                                    xq,
                                    toks,
                                )
                            };
                            (uv, b2.dn_sc2()[j], ptr::null())
                        };
                        dn_b[cnt] = db.as_ptr();
                        dn_l[cnt] = dl_ptr;
                        for &t in toks {
                            let gs = unsafe { *g_ptr.add((ei * batch + t) * MOE_INTER + j) };
                            dn_c[cnt][t] = gs * clamp_up(uvals[t]) * dn_sc * weights[t];
                        }
                        cnt += 1;
                    }
                    unsafe {
                        if Q3 {
                            axpy_p23_i16_batch4_masked::<true>(
                                dn_b,
                                dn_l,
                                dn_c,
                                cnt,
                                toks,
                                local_y.as_mut_ptr(),
                            );
                        } else {
                            axpy_q2_lut4_i8_masked(
                                dn_b,
                                dn_c,
                                cnt,
                                toks,
                                local_y.as_mut_ptr(),
                            );
                        }
                    }
                    idx += cnt;
                    continue;
                }

                // Scalar path (per-neuron exact f32 accumulation)
                let j = tasks_ref[idx].1 as usize;
                let (ub, db) = b2.neuron_base2(j);
                let (uvals, dn_sc, dl_opt) = if Q3 {
                    let l1 = src.1.expect("LSB-1b view required for Q3");
                    let (ul, dl) = l1.neuron_lsb1(j);
                    let uv = dot_p23_scalar_masked::<true>(ub, Some(ul), l1.up_sc3()[j], xq, toks);
                    (uv, l1.dn_sc3()[j], Some(dl))
                } else {
                    let uv = dot_p23_scalar_masked::<false>(ub, None, b2.up_sc2()[j], xq, toks);
                    (uv, b2.dn_sc2()[j], None)
                };
                let mut coeffs = [0.0f32; MAX_BATCH];
                for &t in toks {
                    let gs = unsafe { *g_ptr.add((ei * batch + t) * MOE_INTER + j) };
                    coeffs[t] = gs * clamp_up(uvals[t]) * dn_sc * weights[t];
                }
                axpy_p23_scalar_masked::<Q3>(db, dl_opt, coeffs, toks, local_y);
                idx += 1;
            }
        }
    });

    true
}

/// Accumulate a batch of `Sign1` (1-bit RWHT) experts into `scratch.partials_p23` (exact same
/// permutation space as `Q2`/`Q3`!) using single-barrier expert-parallel work-stealing (when
/// `n_exp >= nt && n_exp >= 4`) or static per-expert partitioning, with zero-multiply 4-neuron
/// `vpshufb` `i8` LUT down-projection.
#[allow(clippy::too_many_arguments)]
fn accumulate_sign1_into_partials(
    pool: &CpuSpinPool,
    scratch: &mut CpuScratch,
    experts: &[(Sign1ExpertView<'_>, u8, [f32; MAX_BATCH])],
    xq: &QuantInputBatch,
    keep_k: usize,
    nt: usize,
    zero_partials: bool,
) -> bool {
    let batch = xq.batch;
    if experts.is_empty() || batch == 0 || keep_k == 0 {
        return false;
    }

    scratch.active_idx.clear();
    scratch.tok_lists.clear();
    scratch.tok_lens.clear();
    for (i, exp) in experts.iter().enumerate() {
        let (list, cnt) = decode_tok_mask(exp.1, batch);
        if cnt > 0 {
            scratch.active_idx.push(i);
            scratch.tok_lists.push(list);
            scratch.tok_lens.push(cnt);
        }
    }
    let n_exp = scratch.active_idx.len();
    if n_exp == 0 {
        return false;
    }

    let k = keep_k.min(MOE_INTER);
    scratch.ensure_capacity(n_exp, batch, nt, false);

    let use_vnni = has_avx_vnni();
    let _ = use_vnni;

    // Single-Pass Fused Full-Width (`keep_k >= MOE_INTER`) Sign1 fast path:
    // ZERO `gate_silu` / `scores` / `tasks` buffer traffic, 1 spin barrier instead of 3, and ZERO
    // stragglers for ANY `n_exp = 1..32` because every expert's 2048 neurons are split evenly
    // across `j0 = (tid * MOE_INTER) / n_act .. j1 = ((tid + 1) * MOE_INTER) / n_act`.
    if k >= MOE_INTER {
        let active_idx_ref = scratch.active_idx.as_slice();
        let tok_lists_ref = scratch.tok_lists.as_slice();
        let tok_lens_ref = scratch.tok_lens.as_slice();
        let p_base = scratch.partials_p23.as_mut_ptr() as usize;
        let stride_y = p23_partials_stride(batch);
        let active_len = batch * HIDDEN;

        pool.run(nt, &|tid, n_act| {
            let local_y = unsafe {
                std::slice::from_raw_parts_mut(
                    (p_base as *mut f32).add(tid * stride_y),
                    active_len,
                )
            };
            if zero_partials {
                local_y.fill(0.0);
            }
            let g8 = MOE_INTER / 8;
            let j0 = ((tid * g8) / n_act) * 8;
            let j1 = (((tid + 1) * g8) / n_act) * 8;
            run_sign1_full_width_thread_slice(
                experts,
                active_idx_ref,
                tok_lists_ref,
                tok_lens_ref,
                xq,
                use_vnni,
                j0,
                j1,
                local_y,
            );
        });

        return true;
    }

    // Single-barrier Expert-Parallel fast path (`n_exp >= 2 * nt && n_exp >= 4`)
    if n_exp >= 2 * nt && n_exp >= 4 {
        scratch.order.clear();
        scratch.order.extend(0..n_exp);
        let tok_lens_for_sort = scratch.tok_lens.as_slice();
        scratch.order.sort_unstable_by(|&a, &b| {
            tok_lens_for_sort[b]
                .cmp(&tok_lens_for_sort[a])
                .then_with(|| a.cmp(&b))
        });

        let active_idx_ref = scratch.active_idx.as_slice();
        let tok_lists_ref = scratch.tok_lists.as_slice();
        let tok_lens_ref = scratch.tok_lens.as_slice();
        let order_ref = scratch.order.as_slice();
        let g_base = scratch.gate_silu.as_mut_ptr() as usize;
        let s_base = scratch.scores.as_mut_ptr() as usize;
        let p_base = scratch.partials_p23.as_mut_ptr() as usize;
        let stride_y = p23_partials_stride(batch);
        let active_len = batch * HIDDEN;
        let next_ei = AtomicUsize::new(0);

        pool.run(nt, &|tid, _n_act| {
            let local_y = unsafe {
                std::slice::from_raw_parts_mut(
                    (p_base as *mut f32).add(tid * stride_y),
                    active_len,
                )
            };
            if zero_partials {
                local_y.fill(0.0);
            }
            let g_local = unsafe {
                std::slice::from_raw_parts_mut(
                    (g_base as *mut f32).add(tid * batch * MOE_INTER),
                    batch * MOE_INTER,
                )
            };
            let s_local = unsafe {
                std::slice::from_raw_parts_mut(
                    (s_base as *mut (f32, u16)).add(tid * MOE_INTER),
                    MOE_INTER,
                )
            };

            loop {
                let ord_idx = next_ei.fetch_add(1, Ordering::Relaxed);
                if ord_idx >= n_exp {
                    break;
                }
                let ei = order_ref[ord_idx];
                let src = &experts[active_idx_ref[ei]];
                let s1 = src.0;
                let weights = src.2;
                let toks = &tok_lists_ref[ei][..tok_lens_ref[ei]];
                let ntok = toks.len();
                let imp_sl = s1.imp();
                let gate_sc = s1.gate_sc1();
                let gate_s1 = s1.gate_sign1();

                for j in 0..MOE_INTER {
                    #[cfg(target_arch = "x86_64")]
                    if j + 2 < MOE_INTER {
                        unsafe {
                            prefetch_range_t1(
                                gate_s1.as_ptr().add((j + 2) * SIGN1_ROW_BYTES),
                                SIGN1_ROW_BYTES,
                            );
                        }
                    }
                    let row = &gate_s1[j * SIGN1_ROW_BYTES..(j + 1) * SIGN1_ROW_BYTES];
                    let sc = gate_sc[j];
                    #[cfg(target_arch = "x86_64")]
                    let vals = if use_vnni {
                        unsafe { dot_sign1_vnni_masked(row.as_ptr(), sc, xq, toks) }
                    } else {
                        dot_sign1_scalar_masked(row, sc, xq, toks)
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let vals = dot_sign1_scalar_masked(row, sc, xq, toks);
                    if ntok == 1 {
                        let gs = silu_clamped(vals[toks[0]]);
                        g_local[j] = gs;
                        s_local[j] = (gs.abs() * imp_sl[j], j as u16);
                    } else {
                        for (st, &t) in toks.iter().enumerate() {
                            g_local[st * MOE_INTER + j] = silu_clamped(vals[t]);
                        }
                    }
                }

                let active_k = if k < MOE_INTER {
                    if ntok == 1 {
                        s_local.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
                        s_local[..k].sort_unstable_by_key(|&(_, j)| j);
                        k
                    } else {
                        const DENSE_ROWS: [usize; MAX_BATCH] = [0, 1, 2, 3, 4, 5, 6, 7];
                        let mut union_idx = [0u16; MOE_INTER];
                        let ulen = select_per_token_union_topk(
                            g_local,
                            imp_sl,
                            &DENSE_ROWS[..ntok],
                            k,
                            s_local,
                            &mut union_idx,
                        );
                        for i in 0..ulen {
                            s_local[i].1 = union_idx[i];
                        }
                        ulen
                    }
                } else {
                    if ntok > 1 {
                        for j in 0..MOE_INTER {
                            s_local[j].1 = j as u16;
                        }
                    }
                    MOE_INTER
                };

                let up_sc_sl = s1.up_sc1();
                let dn_sc_sl = s1.dn_sc1();
                let mut idx = 0usize;
                while idx < active_k {
                    #[cfg(target_arch = "x86_64")]
                    if use_vnni {
                        let mut cnt = 0usize;
                        let mut dn_s = [ptr::null::<u8>(); 4];
                        let mut dn_c = [[0.0f32; MAX_BATCH]; 4];
                        while cnt < 4 && idx + cnt < active_k {
                            let j = s_local[idx + cnt].1 as usize;
                            if idx + cnt + 4 < active_k {
                                let j_pf = s_local[idx + cnt + 4].1 as usize;
                                let (us_pf, _) = s1.neuron_sign1(j_pf);
                                unsafe {
                                    prefetch_range_t1(us_pf.as_ptr(), 2 * SIGN1_ROW_BYTES);
                                }
                            }
                            let (us, ds) = s1.neuron_sign1(j);
                            let uvals = unsafe {
                                dot_sign1_vnni_masked(us.as_ptr(), up_sc_sl[j], xq, toks)
                            };
                            let dn_sc = dn_sc_sl[j];
                            dn_s[cnt] = ds.as_ptr();
                            for (st, &t) in toks.iter().enumerate() {
                                let gs = g_local[st * MOE_INTER + j];
                                dn_c[cnt][t] = gs * clamp_up(uvals[t]) * dn_sc * weights[t];
                            }
                            cnt += 1;
                        }
                        unsafe {
                            axpy_sign1_lut4_i8_masked(dn_s, dn_c, cnt, toks, local_y.as_mut_ptr());
                        }
                        idx += cnt;
                        continue;
                    }

                    let j = s_local[idx].1 as usize;
                    let (us, ds) = s1.neuron_sign1(j);
                    let uvals = dot_sign1_scalar_masked(us, up_sc_sl[j], xq, toks);
                    let dn_sc = dn_sc_sl[j];
                    let mut coeffs = [0.0f32; MAX_BATCH];
                    for (st, &t) in toks.iter().enumerate() {
                        let gs = g_local[st * MOE_INTER + j];
                        coeffs[t] = gs * clamp_up(uvals[t]) * dn_sc * weights[t];
                    }
                    axpy_sign1_scalar_masked(ds, coeffs, toks, local_y);
                    idx += 1;
                }
            }
        });

        return true;
    }

    let active_idx_ref = scratch.active_idx.as_slice();
    let tok_lists_ref = scratch.tok_lists.as_slice();
    let tok_lens_ref = scratch.tok_lens.as_slice();

    // Stage 1: Static per-expert range partitioning across `nt`
    {
        let g_base = scratch.gate_silu.as_mut_ptr() as usize;
        let s_base = scratch.scores.as_mut_ptr() as usize;
        pool.run(nt, &|tid, n_act| {
            let g_ptr = g_base as *mut f32;
            let s_ptr = s_base as *mut (f32, u16);
            let j0 = (tid * MOE_INTER) / n_act;
            let j1 = ((tid + 1) * MOE_INTER) / n_act;
            for ei in 0..n_exp {
                let s1 = experts[active_idx_ref[ei]].0;
                let imp_sl = s1.imp();
                let gate_sc = s1.gate_sc1();
                let gate_s1 = s1.gate_sign1();
                let toks = &tok_lists_ref[ei][..tok_lens_ref[ei]];
                let ntok = toks.len();
                let s_off = ei * MOE_INTER;
                for j in j0..j1 {
                    #[cfg(target_arch = "x86_64")]
                    if j + 2 < j1 {
                        unsafe {
                            prefetch_range_t1(
                                gate_s1.as_ptr().add((j + 2) * SIGN1_ROW_BYTES),
                                SIGN1_ROW_BYTES,
                            );
                        }
                    }
                    let row = &gate_s1[j * SIGN1_ROW_BYTES..(j + 1) * SIGN1_ROW_BYTES];
                    let sc = gate_sc[j];
                    #[cfg(target_arch = "x86_64")]
                    let vals = if use_vnni {
                        unsafe { dot_sign1_vnni_masked(row.as_ptr(), sc, xq, toks) }
                    } else {
                        dot_sign1_scalar_masked(row, sc, xq, toks)
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let vals = dot_sign1_scalar_masked(row, sc, xq, toks);
                    if ntok == 1 {
                        let t0 = toks[0];
                        let gs = silu_clamped(vals[t0]);
                        unsafe {
                            *g_ptr.add((ei * batch + t0) * MOE_INTER + j) = gs;
                            *s_ptr.add(s_off + j) = (gs.abs() * imp_sl[j], j as u16);
                        }
                    } else {
                        for &t in toks {
                            let gs = silu_clamped(vals[t]);
                            unsafe {
                                *g_ptr.add((ei * batch + t) * MOE_INTER + j) = gs;
                            }
                        }
                    }
                }
            }
        });
    }

    // Stage 1.5: Per-expert 2D-sparse top-k selection (exact per-token union + masking when ntok > 1)
    if n_exp == 1 {
        let toks = &tok_lists_ref[0][..tok_lens_ref[0]];
        let imp_sl = experts[active_idx_ref[0]].0.imp();
        scratch.expert_k[0] = finish_neuron_parallel_expert_topk(
            0,
            k,
            toks,
            imp_sl,
            &mut scratch.gate_silu[..batch * MOE_INTER],
            &mut scratch.scores[..MOE_INTER],
            &mut scratch.tasks[..MOE_INTER],
        );
    } else {
        let g_base = scratch.gate_silu.as_mut_ptr() as usize;
        let s_base = scratch.scores.as_mut_ptr() as usize;
        let t_base = scratch.tasks.as_mut_ptr() as usize;
        let ek_base = scratch.expert_k.as_mut_ptr() as usize;
        pool.run(nt.min(n_exp), &|tid, n_act| {
            let g_ptr = g_base as *mut f32;
            let s_ptr = s_base as *mut (f32, u16);
            let t_ptr = t_base as *mut (u16, u16);
            let ek_ptr = ek_base as *mut usize;
            let mut ei = tid;
            while ei < n_exp {
                let toks = &tok_lists_ref[ei][..tok_lens_ref[ei]];
                let imp_sl = experts[active_idx_ref[ei]].0.imp();
                let g_exp = unsafe {
                    std::slice::from_raw_parts_mut(
                        g_ptr.add(ei * batch * MOE_INTER),
                        batch * MOE_INTER,
                    )
                };
                let s_exp =
                    unsafe { std::slice::from_raw_parts_mut(s_ptr.add(ei * MOE_INTER), MOE_INTER) };
                let t_exp =
                    unsafe { std::slice::from_raw_parts_mut(t_ptr.add(ei * MOE_INTER), MOE_INTER) };
                let ulen =
                    finish_neuron_parallel_expert_topk(ei, k, toks, imp_sl, g_exp, s_exp, t_exp);
                unsafe {
                    *ek_ptr.add(ei) = ulen;
                }
                ei += n_act;
            }
        });
    }

    // Stage 2: Static per-expert range partitioning + 4-neuron zero-multiply LUT4 down-projection
    let g_base = scratch.gate_silu.as_ptr() as usize;
    let p_base = scratch.partials_p23.as_mut_ptr() as usize;
    let tasks_ref = &scratch.tasks[..n_exp * MOE_INTER];
    let expert_k_ref = &scratch.expert_k[..n_exp];
    let stride_y = p23_partials_stride(batch);
    let active_len = batch * HIDDEN;

    pool.run(nt, &|tid, n_act| {
        let local_y = unsafe {
            std::slice::from_raw_parts_mut((p_base as *mut f32).add(tid * stride_y), active_len)
        };
        if zero_partials {
            local_y.fill(0.0);
        }
        let g_ptr = g_base as *const f32;

        for ei in 0..n_exp {
            let src = &experts[active_idx_ref[ei]];
            let s1 = src.0;
            let weights = src.2;
            let toks = &tok_lists_ref[ei][..tok_lens_ref[ei]];
            let up_sc_sl = s1.up_sc1();
            let dn_sc_sl = s1.dn_sc1();
            let ek = expert_k_ref[ei];
            let g4 = ek / 4;
            let i0 = if tid == 0 { 0 } else { ((tid * g4) / n_act) * 4 };
            let i1 = if tid + 1 == n_act { ek } else { (((tid + 1) * g4) / n_act) * 4 };
            let t_off = ei * MOE_INTER;
            let mut idx = t_off + i0;
            let end = t_off + i1;

            while idx < end {
                #[cfg(target_arch = "x86_64")]
                if use_vnni {
                    let mut cnt = 0usize;
                    let mut dn_s = [ptr::null::<u8>(); 4];
                    let mut dn_c = [[0.0f32; MAX_BATCH]; 4];
                    while cnt < 4 && idx + cnt < end {
                        let j = tasks_ref[idx + cnt].1 as usize;
                        if idx + cnt + 4 < end {
                            let j_pf = tasks_ref[idx + cnt + 4].1 as usize;
                            let (us_pf, _) = s1.neuron_sign1(j_pf);
                            unsafe {
                                prefetch_range_t1(us_pf.as_ptr(), 2 * SIGN1_ROW_BYTES);
                            }
                        }
                        let (us, ds) = s1.neuron_sign1(j);
                        let uvals =
                            unsafe { dot_sign1_vnni_masked(us.as_ptr(), up_sc_sl[j], xq, toks) };
                        let dn_sc = dn_sc_sl[j];
                        dn_s[cnt] = ds.as_ptr();
                        for &t in toks {
                            let gs = unsafe { *g_ptr.add((ei * batch + t) * MOE_INTER + j) };
                            dn_c[cnt][t] = gs * clamp_up(uvals[t]) * dn_sc * weights[t];
                        }
                        cnt += 1;
                    }
                    unsafe {
                        axpy_sign1_lut4_i8_masked(dn_s, dn_c, cnt, toks, local_y.as_mut_ptr());
                    }
                    idx += cnt;
                    continue;
                }

                let j = tasks_ref[idx].1 as usize;
                let (us, ds) = s1.neuron_sign1(j);
                let uvals = dot_sign1_scalar_masked(us, up_sc_sl[j], xq, toks);
                let dn_sc = dn_sc_sl[j];
                let mut coeffs = [0.0f32; MAX_BATCH];
                for &t in toks {
                    let gs = unsafe { *g_ptr.add((ei * batch + t) * MOE_INTER + j) };
                    coeffs[t] = gs * clamp_up(uvals[t]) * dn_sc * weights[t];
                }
                axpy_sign1_scalar_masked(ds, coeffs, toks, local_y);
                idx += 1;
            }
        }
    });

    true
}

/// Accumulate a batch of `Q4` experts into `scratch.partials_q4` using static per-expert partitioning.
#[allow(clippy::too_many_arguments)]
fn accumulate_q4_into_partials(
    pool: &CpuSpinPool,
    scratch: &mut CpuScratch,
    experts: &[(&CpuQ4Expert, u8, [f32; MAX_BATCH])],
    xq: &QuantInputBatch,
    keep_k: usize,
    nt: usize,
    zero_partials: bool,
) -> bool {
    let batch = xq.batch;
    if experts.is_empty() || batch == 0 || keep_k == 0 {
        return false;
    }

    scratch.active_idx.clear();
    scratch.tok_lists.clear();
    scratch.tok_lens.clear();
    for (i, exp) in experts.iter().enumerate() {
        let (list, cnt) = decode_tok_mask(exp.1, batch);
        if cnt > 0 {
            scratch.active_idx.push(i);
            scratch.tok_lists.push(list);
            scratch.tok_lens.push(cnt);
        }
    }
    let n_exp = scratch.active_idx.len();
    if n_exp == 0 {
        return false;
    }

    let k = keep_k.min(MOE_INTER);
    scratch.ensure_capacity(n_exp, batch, nt, true);

    let use_vnni = has_avx_vnni();
    let active_idx_ref = scratch.active_idx.as_slice();
    let tok_lists_ref = scratch.tok_lists.as_slice();
    let tok_lens_ref = scratch.tok_lens.as_slice();

    // Stage 1: Static per-expert range partitioning across `nt`
    {
        let g_base = scratch.gate_silu.as_mut_ptr() as usize;
        let s_base = scratch.scores.as_mut_ptr() as usize;
        pool.run(nt, &|tid, n_act| {
            let g_ptr = g_base as *mut f32;
            let s_ptr = s_base as *mut (f32, u16);
            let j0 = (tid * MOE_INTER) / n_act;
            let j1 = ((tid + 1) * MOE_INTER) / n_act;
            for ei in 0..n_exp {
                let q4 = experts[active_idx_ref[ei]].0;
                let imp_sl = q4.imp();
                let gate_sc = q4.gate_sc();
                let gate_q4 = q4.gate_q4();
                let toks = &tok_lists_ref[ei][..tok_lens_ref[ei]];
                let ntok = toks.len();
                let s_off = ei * MOE_INTER;
                for j in j0..j1 {
                    let row_q4 = &gate_q4[j * 2048..(j + 1) * 2048];
                    let sc = gate_sc[j];
                    #[cfg(target_arch = "x86_64")]
                    let vals = if use_vnni {
                        unsafe { dot_q4_vnni_masked(row_q4.as_ptr(), sc, xq, toks) }
                    } else {
                        dot_q4_scalar_masked(row_q4, sc, xq, toks)
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let vals = {
                        let _ = use_vnni;
                        dot_q4_scalar_masked(row_q4, sc, xq, toks)
                    };
                    if ntok == 1 {
                        let t0 = toks[0];
                        let gs = silu_clamped(vals[t0]);
                        unsafe {
                            *g_ptr.add((ei * batch + t0) * MOE_INTER + j) = gs;
                            *s_ptr.add(s_off + j) = (gs.abs() * imp_sl[j], j as u16);
                        }
                    } else {
                        for &t in toks {
                            let gs = silu_clamped(vals[t]);
                            unsafe {
                                *g_ptr.add((ei * batch + t) * MOE_INTER + j) = gs;
                            }
                        }
                    }
                }
            }
        });
    }

    // Stage 1.5: Per-expert 2D-sparse top-k selection (exact per-token union + masking when ntok > 1)
    if n_exp == 1 {
        let toks = &tok_lists_ref[0][..tok_lens_ref[0]];
        let imp_sl = experts[active_idx_ref[0]].0.imp();
        scratch.expert_k[0] = finish_neuron_parallel_expert_topk(
            0,
            k,
            toks,
            imp_sl,
            &mut scratch.gate_silu[..batch * MOE_INTER],
            &mut scratch.scores[..MOE_INTER],
            &mut scratch.tasks[..MOE_INTER],
        );
    } else {
        let g_base = scratch.gate_silu.as_mut_ptr() as usize;
        let s_base = scratch.scores.as_mut_ptr() as usize;
        let t_base = scratch.tasks.as_mut_ptr() as usize;
        let ek_base = scratch.expert_k.as_mut_ptr() as usize;
        pool.run(nt.min(n_exp), &|tid, n_act| {
            let g_ptr = g_base as *mut f32;
            let s_ptr = s_base as *mut (f32, u16);
            let t_ptr = t_base as *mut (u16, u16);
            let ek_ptr = ek_base as *mut usize;
            let mut ei = tid;
            while ei < n_exp {
                let toks = &tok_lists_ref[ei][..tok_lens_ref[ei]];
                let imp_sl = experts[active_idx_ref[ei]].0.imp();
                let g_exp = unsafe {
                    std::slice::from_raw_parts_mut(
                        g_ptr.add(ei * batch * MOE_INTER),
                        batch * MOE_INTER,
                    )
                };
                let s_exp =
                    unsafe { std::slice::from_raw_parts_mut(s_ptr.add(ei * MOE_INTER), MOE_INTER) };
                let t_exp =
                    unsafe { std::slice::from_raw_parts_mut(t_ptr.add(ei * MOE_INTER), MOE_INTER) };
                let ulen =
                    finish_neuron_parallel_expert_topk(ei, k, toks, imp_sl, g_exp, s_exp, t_exp);
                unsafe {
                    *ek_ptr.add(ei) = ulen;
                }
                ei += n_act;
            }
        });
    }

    // Stage 2: Static per-expert range partitioning across `nt`
    let g_base = scratch.gate_silu.as_ptr() as usize;
    let p_base = scratch.partials_q4.as_mut_ptr() as usize;
    let tasks_ref = &scratch.tasks[..n_exp * MOE_INTER];
    let expert_k_ref = &scratch.expert_k[..n_exp];
    let stride_y = batch * HIDDEN;

    pool.run(nt, &|tid, n_act| {
        let local_y = unsafe {
            std::slice::from_raw_parts_mut((p_base as *mut f32).add(tid * stride_y), stride_y)
        };
        if zero_partials {
            local_y.fill(0.0);
        }
        let g_ptr = g_base as *const f32;

        for ei in 0..n_exp {
            let src = &experts[active_idx_ref[ei]];
            let q4 = src.0;
            let weights = src.2;
            let toks = &tok_lists_ref[ei][..tok_lens_ref[ei]];
            let up_sc_sl = q4.up_sc();
            let dn_sc_sl = q4.dn_sc();
            let ek = expert_k_ref[ei];
            let i0 = (tid * ek) / n_act;
            let i1 = ((tid + 1) * ek) / n_act;
            let t_off = ei * MOE_INTER;
            for idx in (t_off + i0)..(t_off + i1) {
                let j = tasks_ref[idx].1 as usize;
                let (up_q4, dn_q4) = q4.neuron_q4(j);

                #[cfg(target_arch = "x86_64")]
                let uvals = if use_vnni {
                    unsafe { dot_q4_vnni_masked(up_q4.as_ptr(), up_sc_sl[j], xq, toks) }
                } else {
                    dot_q4_scalar_masked(up_q4, up_sc_sl[j], xq, toks)
                };
                #[cfg(not(target_arch = "x86_64"))]
                let uvals = dot_q4_scalar_masked(up_q4, up_sc_sl[j], xq, toks);

                let dn_sc = dn_sc_sl[j];
                let mut coeffs = [0.0f32; MAX_BATCH];
                for &t in toks {
                    let gs = unsafe { *g_ptr.add((ei * batch + t) * MOE_INTER + j) };
                    coeffs[t] = gs * clamp_up(uvals[t]) * dn_sc * weights[t];
                }

                #[cfg(target_arch = "x86_64")]
                if use_vnni {
                    unsafe {
                        axpy_q4_avx2_masked(dn_q4.as_ptr(), coeffs, toks, local_y.as_mut_ptr());
                    }
                    continue;
                }
                axpy_q4_scalar_masked(dn_q4, coeffs, toks, local_y);
            }
        }
    });

    true
}

/// Execute `Q2` (`Base-2b` only) experts on CPU and add into `y_out[0..batch * HIDDEN]`.
pub fn run_q2_cpu_masked_add(
    pool: &CpuSpinPool,
    scratch: &mut CpuScratch,
    experts: &[(ExpertBase2View<'_>, u8, [f32; MAX_BATCH])],
    xq: &QuantInputBatch,
    keep_k: usize,
    n_threads: usize,
    y_out: &mut [f32],
) {
    let batch = xq.batch;
    if experts.is_empty() || batch == 0 || keep_k == 0 {
        return;
    }
    assert!(y_out.len() >= batch * HIDDEN);
    let nt = n_threads.min(pool.max_threads()).max(1);
    let wrapped: Vec<_> = experts
        .iter()
        .map(|&(b2, mask, w)| (b2, None, mask, w, keep_k))
        .collect();
    if accumulate_p23_into_partials::<false>(pool, scratch, &wrapped, xq, nt, true) {
        reduce_unpermute_p23(pool, scratch, nt, batch, y_out);
    }
}

/// Execute `Q3` (`Base-2b + LSB-1b`) experts on CPU and add into `y_out[0..batch * HIDDEN]`.
pub fn run_q3_cpu_masked_add(
    pool: &CpuSpinPool,
    scratch: &mut CpuScratch,
    experts: &[(ExpertBase2View<'_>, ExpertLsb1View<'_>, u8, [f32; MAX_BATCH])],
    xq: &QuantInputBatch,
    keep_k: usize,
    n_threads: usize,
    y_out: &mut [f32],
) {
    let batch = xq.batch;
    if experts.is_empty() || batch == 0 || keep_k == 0 {
        return;
    }
    assert!(y_out.len() >= batch * HIDDEN);
    let nt = n_threads.min(pool.max_threads()).max(1);
    let wrapped: Vec<_> = experts
        .iter()
        .map(|&(b2, l1, mask, w)| (b2, Some(l1), mask, w, keep_k))
        .collect();
    if accumulate_p23_into_partials::<true>(pool, scratch, &wrapped, xq, nt, true) {
        reduce_unpermute_p23(pool, scratch, nt, batch, y_out);
    }
}

/// Execute `Sign1` (1-bit RWHT) experts on CPU and add into `y_out[0..batch * HIDDEN]`.
pub fn run_sign1_cpu_masked_add(
    pool: &CpuSpinPool,
    scratch: &mut CpuScratch,
    experts: &[(Sign1ExpertView<'_>, u8, [f32; MAX_BATCH])],
    xq: &QuantInputBatch,
    keep_k: usize,
    n_threads: usize,
    y_out: &mut [f32],
) {
    let batch = xq.batch;
    if experts.is_empty() || batch == 0 || keep_k == 0 {
        return;
    }
    assert!(y_out.len() >= batch * HIDDEN);
    let nt = n_threads.min(pool.max_threads()).max(1);
    if accumulate_sign1_into_partials(pool, scratch, experts, xq, keep_k, nt, true) {
        reduce_unpermute_p23(pool, scratch, nt, batch, y_out);
    }
}

/// Execute `Q4` (16-level Lloyd-Max `VPSHUFB` + `AVX-VNNI`) experts on CPU and add into
/// `y_out[0..batch * HIDDEN]`.
pub fn run_q4_cpu_masked_add(
    pool: &CpuSpinPool,
    scratch: &mut CpuScratch,
    experts: &[(&CpuQ4Expert, u8, [f32; MAX_BATCH])],
    xq: &QuantInputBatch,
    keep_k: usize,
    n_threads: usize,
    y_out: &mut [f32],
) {
    let batch = xq.batch;
    if experts.is_empty() || batch == 0 || keep_k == 0 {
        return;
    }
    assert!(y_out.len() >= batch * HIDDEN);
    let nt = n_threads.min(pool.max_threads()).max(1);
    if accumulate_q4_into_partials(pool, scratch, experts, xq, keep_k, nt, true) {
        reduce_unpermute_q4(scratch, nt, batch, y_out);
    }
}

// =========================================================================
// 4. 3-Way Overlapped TierDispatcher
// =========================================================================

/// Deduplicated expert dispatch entry shared across GPU VRAM, CPU RAM, and NVMe SSD tiers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DispatchedExpert {
    pub expert_id: usize,
    pub tier: ExpertTier,
    pub slot: u32,
    pub tok_mask: u8,
    pub per_tok_weight: [f32; MAX_BATCH],
    /// `true` for high-rank / high-mass primary experts (Rank #1/#2 or `w_t / orig_sum[t] >= 0.14`
    /// on any active token, or sacred SSD experts — excluding `RamSign1`), which execute at full
    /// `keep_k`; `false` for tail experts (`RamSign1` and Ranks #3..#8 with `frac < 0.14`), which
    /// may execute at `DispatcherConfig::tail_keep_k`.
    pub is_primary: bool,
    /// Bitmask of batch tokens `t in 0..batch` for which this expert is Rank #1 (highest router weight).
    pub rank0_tok_mask: u8,
    /// Per-token KKT-optimal inverse-weight Cauchy-Schwarz gate-skip factor (`0.0` = sacred Rank #1
    /// or dominant `frac >= 0.25` expert, NEVER skipped when `gate_skip_eps == 0.0`; non-sacred
    /// Ranks #2..#8 get `orig_sum[t] / (8.0 * w[t].max(1e-6))`).
    pub gate_skip_weight_factor: [f32; MAX_BATCH],
}

impl DispatchedExpert {
    #[inline(always)]
    pub fn active_token_count(&self) -> usize {
        self.tok_mask.count_ones() as usize
    }

    #[inline(always)]
    pub fn total_weight(&self) -> f32 {
        self.per_tok_weight.iter().sum()
    }

    /// Returns `true` if token `t` is sacred/primary for Cauchy-Schwarz gate-skip protection
    /// (`gate_skip_weight_factor[t] == 0.0`, i.e., Rank #1 or dominant `frac >= 0.25`).
    #[inline(always)]
    pub fn is_primary_for_gate_skip(&self, t: usize) -> bool {
        t < MAX_BATCH && self.gate_skip_weight_factor[t] == 0.0
    }
}

/// Partitioned batch plan across the three memory tiers after deduplication, optional
/// `HybridRankPolicy` rank/position gating, and optional Adaptive-K / `--fast` cold-miss capping
/// + weight renormalization.
#[derive(Clone, Debug)]
pub struct DispatchPartition {
    pub vram_list: Vec<DispatchedExpert>,
    pub ram_list: Vec<DispatchedExpert>,
    /// Cold SSD experts to fetch, ordered with sacred Q2 experts first (`ssd_list[..ssd_sacred_count]`)
    /// followed by non-sacred misses (`ssd_list[ssd_sacred_count..]`).
    pub ssd_list: Vec<DispatchedExpert>,
    pub ssd_dropped: usize,
    /// Per-token RMS-preserving renormalization scale (`sqrt(orig_sum[t] / kept_sum[t])`, `1.0`
    /// when `ssd_dropped == 0`) so async GPU VRAM outputs already evaluated at `1.0x` weights can
    /// be scaled identically while preserving expected MoE L2 norm!
    pub vram_renorm: [f32; MAX_BATCH],
    /// Number of sacred Q2 experts placed at the front of `ssd_list` (`ssd_list[..ssd_sacred_count]`).
    pub ssd_sacred_count: usize,
    /// Number of sacred `RamSign1` / `RamQ2Half` experts upgraded to `.flact2` Q2 SSD reads in this partition.
    pub sacred_upgrades: usize,
    /// Number of non-sacred `RamSign1` experts served directly from 1-bit RAM in 0 SSD reads.
    pub sign1_hits: usize,
    /// Number of `RamQ2Half` (Top-K 2-bit Q2) experts served directly from DDR5 RAM in 0 SSD reads.
    pub q2_half_hits: usize,
    /// Bitmask of batch tokens `t in 0..batch` whose Rank #1 expert was dropped (or whose surviving
    /// weight mass dropped below `1/1.55`, i.e., `renorm[t] > 1.55`) on this layer.
    pub dropped_rank0_mask: u8,
}

/// Per-layer 3-tier execution telemetry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerDispatchStats {
    pub vram_hits: usize,
    pub ram_hits: usize,
    pub ssd_misses: usize,
    pub ssd_dropped: usize,
    pub nvme_us: u64,
    pub cpu_us: u64,
    pub total_us: u64,
    /// Per-token renormalization multiplier to apply to async GPU VRAM MoE outputs (`1.0` when no
    /// experts were dropped).
    pub vram_renorm: [f32; MAX_BATCH],
    /// Bitmask of batch tokens `t in 0..batch` whose Rank #1 expert was dropped (or `renorm[t] > 1.55`).
    pub dropped_rank0_mask: u8,
}

impl Default for LayerDispatchStats {
    fn default() -> Self {
        Self {
            vram_hits: 0,
            ram_hits: 0,
            ssd_misses: 0,
            ssd_dropped: 0,
            nvme_us: 0,
            cpu_us: 0,
            total_us: 0,
            vram_renorm: [1.0; MAX_BATCH],
            dropped_rank0_mask: 0,
        }
    }
}

/// Runtime knobs for `TierDispatcher`.
#[derive(Clone, Copy, Debug)]
pub struct DispatcherConfig {
    /// Active neurons kept for `B = 1` (default `717` = 2D-35% of `2048`).
    pub keep_k_b1: usize,
    /// Active neurons kept for `B > 1` (default `717`; can be tuned to `900`).
    pub keep_k_b4: usize,
    /// Active neurons kept for non-primary tail experts (Ranks #3..#8 with fractional weight
    /// `< 0.14`, plus `RamSign1` and secondary `.flact1` Sign1 experts). `0` disables tail
    /// pruning so all experts use `keep_k_for_batch(batch)`.
    pub tail_keep_k: usize,
    /// Dynamic `|silu(gate)|` zero-skipping threshold for full-width (`keep_k >= 2048`) primary
    /// `Q2` experts (`0.0` = disabled, exact full width). Skips reading `up` + `down` (2 KB/neuron)
    /// inside the 1-barrier fused kernel whenever `|silu(gate)| < eps` for all active tokens.
    pub gate_skip_eps: f32,
    /// Optional separate `|silu(gate)|` zero-skipping threshold for non-primary tail `Q2` experts
    /// (`0.0` = inherit `gate_skip_eps`).
    pub tail_gate_skip_eps: f32,
    /// CPU threads to engage on `CpuSpinPool`.
    pub cpu_threads: usize,
    /// Optional `--fast` cold-miss cap per layer (`None` = strict 100% Top-K, `Some(1)` = fast mode).
    pub max_ssd_misses_per_layer: Option<usize>,
    /// Update atomic LFU/LRU residency telemetry on every dispatch call.
    pub record_telemetry: bool,
}

impl Default for DispatcherConfig {
    fn default() -> Self {
        let default_threads = thread::available_parallelism()
            .map(|n| n.get().min(14))
            .unwrap_or(8);
        Self {
            keep_k_b1: DEFAULT_KEEP_K,
            keep_k_b4: DEFAULT_KEEP_K,
            tail_keep_k: 0,
            gate_skip_eps: 0.0,
            tail_gate_skip_eps: 0.0,
            cpu_threads: default_threads,
            max_ssd_misses_per_layer: None,
            record_telemetry: true,
        }
    }
}

impl DispatcherConfig {
    pub fn with_keep_k(mut self, keep_k: usize) -> Self {
        self.keep_k_b1 = keep_k;
        self.keep_k_b4 = keep_k;
        self
    }

    pub fn with_tail_keep_k(mut self, tail_keep_k: usize) -> Self {
        self.tail_keep_k = tail_keep_k;
        self
    }

    pub fn with_max_ssd_misses(mut self, cap: Option<usize>) -> Self {
        self.max_ssd_misses_per_layer = cap;
        self
    }

    pub fn with_cpu_threads(mut self, threads: usize) -> Self {
        self.cpu_threads = threads.max(1);
        self
    }

    #[inline(always)]
    pub fn keep_k_for_batch(&self, batch: usize) -> usize {
        if batch <= 1 {
            self.keep_k_b1
        } else {
            self.keep_k_b4
        }
    }

    #[inline(always)]
    pub fn effective_tail_keep_k(&self, primary_keep_k: usize) -> usize {
        if self.tail_keep_k > 0 && self.tail_keep_k < primary_keep_k {
            self.tail_keep_k
        } else {
            primary_keep_k
        }
    }

    #[inline(always)]
    pub fn effective_tail_gate_skip_eps(&self) -> f32 {
        if self.tail_gate_skip_eps > 0.0 {
            self.tail_gate_skip_eps
        } else {
            self.gate_skip_eps
        }
    }
}

/// Weight-Aware Adaptive-K cold-miss admission policy.
///
/// For each token `t`, let `M_fast(t)` be the fraction of `orig_sum[t]` already covered by fast
/// resident (`VRAM` + `RAM`, including dynamic `RamSign1`) experts. An SSD miss is admitted only
/// if some active token `t` has `w_t / orig_sum[t] >= tau_min` OR `M_fast(t) < tau_cov`, capped
/// at `max_ssd_cap` total unique SSD misses per layer (ranking eligible misses by total weight).
/// All surviving experts are renormalized per token to preserve exact `orig_sum[t]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveKConfig {
    /// Minimum per-token fractional weight `w_t / orig_sum[t]` to admit an SSD miss when fast
    /// coverage is already sufficient (e.g. `0.15`).
    pub tau_min: f32,
    /// Minimum per-token fast-resident weight coverage `M_fast(t)`; below this, SSD misses for
    /// token `t` are eligible regardless of `tau_min` (e.g. `0.65`).
    pub tau_cov: f32,
    /// Maximum number of unique cold SSD experts admitted per layer (e.g. `2`).
    pub max_ssd_cap: usize,
}

impl Default for AdaptiveKConfig {
    fn default() -> Self {
        Self {
            tau_min: 0.15,
            tau_cov: 0.65,
            max_ssd_cap: 2,
        }
    }
}

/// Rank-Aware & Token-Position-Aware Hybrid MoE policy.
///
/// Protects high-rank / high-mass experts from 1-bit (`RamSign1`) quantization loss and from
/// batch-wide `max_ssd_cap` eviction, applies stricter SSD gating to speculative tokens
/// (`t >= anchor_tokens`), and enforces a hard `max_renorm` rescue ceiling on anchor tokens.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridRankPolicy {
    /// Ranks `<= sacred_q2_rank_all` (0-based, default `0` = Rank #1) OR `frac >= sacred_q2_frac_all`
    /// (default `0.18`) on ANY active token `t in 0..B` MUST execute in Q2 (VRAM/RAM Q2, or NVMe `.flact2` upgrade if in `RamSign1`/`SsdQ2`) and are NEVER dropped by `max_ssd_cap`!
    pub sacred_q2_rank_all: u8,
    pub sacred_q2_frac_all: f32,
    /// Ranks `<= sacred_q2_rank_anchor` (default `1` = Ranks #1..#2) OR `frac >= sacred_q2_frac_anchor`
    /// (default `0.14`) on anchor tokens `t < anchor_tokens` (default `2`, i.e. `t=0` guaranteed + `t=1` first draft)
    /// MUST also execute in Q2 and are NEVER dropped!
    pub anchor_tokens: usize,
    pub sacred_q2_rank_anchor: u8,
    pub sacred_q2_frac_anchor: f32,
    /// For non-sacred `SsdQ2` misses on speculative tokens `t >= anchor_tokens`, require higher weight
    /// `spec_tau_min` (default `0.16`) or coverage `< spec_tau_cov` (default `0.78`) to fetch from SSD.
    pub spec_tau_min: f32,
    pub spec_tau_cov: f32,
    /// Hard safety cap on `renorm[t]` (default `1.30`): if dropping non-sacred SSD misses would push
    /// `orig_sum[t] / kept_sum[t] > max_renorm` for an anchor token (`t < anchor_tokens`), rescue the
    /// highest-weight dropped expert for that token back into `ssd_list`!
    pub max_renorm: f32,
    /// Allow non-sacred `SsdQ2` misses (ranks #3..#8 that still need fetching) to read 1-bit `.flact1`
    /// (3.03 MiB = 1.12 ms instead of 6.03 MiB = 2.23 ms) when `NvmeColdReader` has a secondary `.flact1` file!
    pub use_sign1_for_non_sacred_ssd: bool,
    /// Protect `SsdQ2` experts at rank `<= no_drop_rank_all` (0-based; `u8::MAX` = disabled) on ALL
    /// tokens `t in 0..B` from `max_ssd_cap` eviction WITHOUT upgrading `RamSign1` hits to NVMe!
    pub no_drop_rank_all: u8,
    /// Number of leading batch tokens (`t < upgrade_q2_half_tokens`, default `1`, i.e., `t = 0`
    /// guaranteed token only) for which a sacred `ExpertTier::RamQ2Half` expert is upgraded to a
    /// Full-2048 `.flact2` SSD read. Set `0` to keep all `RamQ2Half` hits in RAM with 0 SSD reads.
    pub upgrade_q2_half_tokens: usize,
}

impl Default for HybridRankPolicy {
    fn default() -> Self {
        Self {
            sacred_q2_rank_all: 0,
            sacred_q2_frac_all: 0.18,
            anchor_tokens: 2,
            sacred_q2_rank_anchor: 1,
            sacred_q2_frac_anchor: 0.14,
            spec_tau_min: 0.16,
            spec_tau_cov: 0.78,
            max_renorm: 1.30,
            use_sign1_for_non_sacred_ssd: false,
            no_drop_rank_all: u8::MAX,
            upgrade_q2_half_tokens: 1,
        }
    }
}

/// Telemetry counters for the dynamic LFU/LRU `RamQ2`/`RamQ2Half`/`RamSign1` caches, hybrid rank
/// policy, and P2 cross-layer async NVMe prefetch queue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DynamicCacheStats {
    pub promotions: u64,
    pub evictions: u64,
    pub zero_copy_swaps: u64,
    pub base2_extractions: u64,
    pub aging_passes: u64,
    pub sacred_upgrades: u64,
    pub sign1_hits: u64,
    pub q2_half_hits: u64,
    pub q2_half_promotions: u64,
    pub q2_half_demotions: u64,
    pub prefetch_issued: u64,
    pub prefetch_hits: u64,
    pub prefetch_misses: u64,
}

/// Structured cross-layer (`L -> L+1`) lookahead prefetch plan supporting byte-budgeted
/// `.flact2` / `.flact1` candidates plus predicted `max_renorm` `.flact1` tail rescues.
#[derive(Clone, Copy, Debug)]
pub struct SmartPrefetchRequest<'a> {
    pub next_layer: usize,
    /// Deduplicated, weight-sorted lookahead candidates `(expert_id, is_sacred, prefer_sign1)`.
    pub candidates: &'a [(usize, bool, bool)],
    /// Token-0 weight-sorted Top-K `(expert_id, weight)` predictions used to check
    /// `pred_fast_mass(t=0) < 1.0 / policy.max_renorm` for `.flact1` tail-rescue prefetching.
    pub t0_top_k: &'a [(usize, f32)],
    /// Hard maximum number of experts to prefetch.
    pub max_experts: usize,
    /// Optional byte budget cap per prefetch batch (`0` = no byte cap; e.g.
    /// `DEFAULT_PREFETCH_BYTE_BUDGET` = `6.5 MiB` fits `1 × .flact2` OR `1–2 × .flact1`).
    pub max_bytes: usize,
}

#[derive(Clone, Copy)]
enum NextPrefetchAction<'a> {
    Tagged {
        next_layer: usize,
        pred: &'a [(usize, bool)],
        max_pf: usize,
    },
    Smart {
        next: Option<SmartPrefetchRequest<'a>>,
        next2: Option<SmartPrefetchRequest<'a>>,
        /// When Layer `L` has `0` un-prefetched SSD misses (`unpref_ssd.is_empty()`),
        /// allow `max_bytes` up to `2 * DEFAULT_PREFETCH_BYTE_BUDGET` (`~13 MiB`) for `L+1`/`L+2`.
        boost_bytes: bool,
    },
}

impl<'a> NextPrefetchAction<'a> {
    #[inline]
    fn targets_layer(&self, layer: usize) -> bool {
        match *self {
            Self::Tagged { next_layer, .. } => next_layer == layer,
            Self::Smart { next, next2, .. } => {
                next.is_some_and(|r| r.next_layer == layer)
                    || next2.is_some_and(|r| r.next_layer == layer)
            }
        }
    }

    #[inline]
    fn effective_slot_budget(&self) -> usize {
        match *self {
            Self::Tagged { max_pf, .. } => max_pf,
            Self::Smart { next, next2, .. } => next.or(next2).map_or(0, |req| {
                if req.max_bytes > 0 {
                    req.max_experts.min(2)
                } else {
                    req.max_experts
                }
            }),
        }
    }
}

/// In-flight speculative cross-layer NVMe `.flact2`/`.flact1` prefetch batch targeting `layer`.
/// Dropping waits for any active worker `pread`s via `ColdReadBatch::drop` before returning
/// bounce slots to `AlignedBouncePool` (0 leaks, 100% panic-safe).
struct PendingPrefetch {
    layer: usize,
    expert_ids: Vec<usize>,
    batch: ColdReadBatch,
}

/// Subset of an in-flight `PendingPrefetch` that matched the current layer's `part.ssd_list`.
struct MatchedPrefetch {
    batch: ColdReadBatch,
    /// `slot_meta[item_idx] = Some(exp)` for matched items, `None` for unmatched false predictions.
    slot_meta: Vec<Option<DispatchedExpert>>,
    /// Unconsumed `item_idx`s inside `batch` that matched `part.ssd_list`.
    pending_indices: Vec<usize>,
}

const SMALL_READY_INLINE_CAP: usize = 16;

/// Stack-inline `(item_idx, expert_id)` accumulator for deferred cold-batch promotions:
/// zero heap allocation for all batches `<= 16` items (100% of production waves), falling back
/// cleanly to a `Vec` for larger batches.
enum SmallReadyVec {
    Inline {
        buf: [(usize, usize); SMALL_READY_INLINE_CAP],
        len: u8,
    },
    Heap(Vec<(usize, usize)>),
}

impl SmallReadyVec {
    #[inline]
    fn new() -> Self {
        Self::Inline {
            buf: [(0, 0); SMALL_READY_INLINE_CAP],
            len: 0,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len as usize,
            Self::Heap(v) => v.len(),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[(usize, usize)] {
        match self {
            Self::Inline { buf, len } => &buf[..*len as usize],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn extend_from_slice(&mut self, items: &[(usize, usize)]) {
        if items.is_empty() {
            return;
        }
        match self {
            Self::Inline { buf, len } => {
                let cur = *len as usize;
                let new_len = cur + items.len();
                if new_len <= SMALL_READY_INLINE_CAP {
                    buf[cur..new_len].copy_from_slice(items);
                    *len = new_len as u8;
                } else {
                    let mut v = Vec::with_capacity(new_len);
                    v.extend_from_slice(&buf[..cur]);
                    v.extend_from_slice(items);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.extend_from_slice(items),
        }
    }
}

/// Deferred dynamic RAM-cache promotion (`RamQ2` / `RamQ2Half` / `RamSign1`) holding an
/// already-computed `ColdReadBatch` + its `(item_idx, expert_id)` list until
/// [`TierDispatcher::flush_deferred_promotions`] runs inside the next layer's GPU window.
struct DeferredPromotion {
    layer: usize,
    batch: ColdReadBatch,
    ready_items: SmallReadyVec,
}

type Q4BatchItem<'a> = (&'a CpuQ4Expert, u8, [f32; MAX_BATCH]);
type P23BatchItem<'a> = (
    ExpertBase2View<'a>,
    Option<ExpertLsb1View<'a>>,
    u8,
    [f32; MAX_BATCH],
    usize,
);
type Sign1BatchItem<'a> = (Sign1ExpertView<'a>, u8, [f32; MAX_BATCH]);

/// Reusable heap capacity buffers for lifetime-bound per-layer view slices, eliminating
/// temporary `Vec` heap allocations inside `compute_ram_list_into_partials` and
/// `compute_and_promote_ready_cold_items`. All stored `Vec`s remain strictly empty (`len == 0`)
/// outside of [`ScopedViewVec`] guards.
struct ViewScratch {
    q4_batch: Vec<Q4BatchItem<'static>>,
    q3_batch: Vec<P23BatchItem<'static>>,
    q2_batch: Vec<P23BatchItem<'static>>,
    combined_q2: Vec<P23BatchItem<'static>>,
    ram_s1: Vec<Sign1BatchItem<'static>>,
    pf_q2: Vec<P23BatchItem<'static>>,
    pf_s1: Vec<Sign1BatchItem<'static>>,
}

impl ViewScratch {
    fn new() -> Self {
        Self {
            q4_batch: Vec::with_capacity(16),
            q3_batch: Vec::with_capacity(16),
            q2_batch: Vec::with_capacity(32),
            combined_q2: Vec::with_capacity(32),
            ram_s1: Vec::with_capacity(16),
            pf_q2: Vec::with_capacity(16),
            pf_s1: Vec::with_capacity(16),
        }
    }
}

/// Panic-safe RAII view over an empty reusable `Vec<S>` scratch buffer, lending its heap
/// capacity as a lifetime-checked `Vec<T>` (`0` heap allocations per layer once warmed up).
/// On drop (including unwind), clears `vec` (`len = 0`) and returns the allocation to `home`.
struct ScopedViewVec<'s, T: Copy, S: Copy> {
    vec: std::mem::ManuallyDrop<Vec<T>>,
    home: &'s mut Vec<S>,
}

impl<'s, T: Copy, S: Copy> ScopedViewVec<'s, T, S> {
    #[inline]
    fn borrow(home: &'s mut Vec<S>) -> Self {
        const {
            assert!(std::mem::size_of::<T>() == std::mem::size_of::<S>());
            assert!(std::mem::align_of::<T>() == std::mem::align_of::<S>());
        }
        home.clear();
        let mut old = std::mem::ManuallyDrop::new(std::mem::take(home));
        let ptr = old.as_mut_ptr() as *mut T;
        let cap = old.capacity();
        // SAFETY: `old` is empty (`len == 0`), `size_of::<T>() == size_of::<S>()`,
        // `align_of::<T>() == align_of::<S>()`, and `old` will not drop (`ManuallyDrop`).
        let vec = unsafe { Vec::from_raw_parts(ptr, 0, cap) };
        Self {
            vec: std::mem::ManuallyDrop::new(vec),
            home,
        }
    }
}

impl<T: Copy, S: Copy> std::ops::Deref for ScopedViewVec<'_, T, S> {
    type Target = Vec<T>;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.vec
    }
}

impl<T: Copy, S: Copy> std::ops::DerefMut for ScopedViewVec<'_, T, S> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.vec
    }
}

impl<T: Copy, S: Copy> Drop for ScopedViewVec<'_, T, S> {
    #[inline]
    fn drop(&mut self) {
        self.vec.clear();
        let ptr = self.vec.as_mut_ptr() as *mut S;
        let cap = self.vec.capacity();
        // SAFETY: `self.vec` is empty (`len == 0`), `T` and `S` are `Copy` with identical
        // size and alignment, and `self.vec` is wrapped in `ManuallyDrop` so ownership of
        // the backing allocation transfers cleanly back to `*self.home`.
        *self.home = unsafe { Vec::from_raw_parts(ptr, 0, cap) };
    }
}

/// Reusable pre-allocated scratch buffers for `TierDispatcher::partition_batch_with_scratch`
/// (zero hot-loop heap allocations across layers once warmed up).
#[derive(Default)]
struct PartitionScratch {
    unique: Vec<DispatchedExpert>,
    ranks: Vec<[u8; MAX_BATCH]>,
    tok_order: Vec<(usize, f32, usize)>,
    sacred_ssd: Vec<DispatchedExpert>,
    no_drop_ssd: Vec<DispatchedExpert>,
    non_sacred_ssd: Vec<DispatchedExpert>,
    eligible_non_sacred: Vec<DispatchedExpert>,
    dropped_pool: Vec<DispatchedExpert>,
    vram_list: Vec<DispatchedExpert>,
    ram_list: Vec<DispatchedExpert>,
    ssd_list: Vec<DispatchedExpert>,
}

struct PartitionMeta {
    ssd_dropped: usize,
    vram_renorm: [f32; MAX_BATCH],
    ssd_sacred_count: usize,
    sacred_upgrades: usize,
    sign1_hits: usize,
    q2_half_hits: usize,
    dropped_rank0_mask: u8,
}

/// 3-Way Overlapped (`VRAM || RAM || NVMe O_DIRECT`) MoE Runtime Dispatcher.
pub struct TierDispatcher {
    residency: Arc<ModelResidency>,
    ram_store: Arc<CpuRamExpertStore>,
    /// Declared BEFORE `nvme_reader` so drop order drains any in-flight prefetches and releases
    /// bounce slots before `NvmeColdReader` shuts down its worker threads.
    /// Holds up to 2 lookahead slots (`L+1` and `L+2`) so `L+2` prefetches issued when `L+1` is
    /// resident/already-prefetched survive across `L+1`'s dispatch.
    pending_prefetches: [Option<PendingPrefetch>; 2],
    /// Non-blocking quarantine for still-in-flight false-prediction / stale prefetch batches so
    /// `ColdReadBatch::drop` NEVER blocks the critical decode path waiting for an unused NVMe read!
    retired_batches: Vec<ColdReadBatch>,
    /// Deferred dynamic RAM-cache promotions queued when `defer_promotions == true`, drained by
    /// [`TierDispatcher::flush_deferred_promotions`] during the next layer's GPU window.
    /// Declared BEFORE `nvme_reader` so drop order always releases bounce slots before shutdown.
    deferred_promotions: Vec<DeferredPromotion>,
    nvme_reader: Option<Arc<NvmeColdReader>>,
    cpu_pool: Arc<CpuSpinPool>,
    scratch: CpuScratch,
    xq: Box<QuantInputBatch>,
    ready_idx_scratch: Vec<(usize, usize)>,
    part_scratch: PartitionScratch,
    view_scratch: ViewScratch,
    ram_q2_eps_scratch: Vec<GateSkipSpec>,
    ram_q2_pooled_meta_scratch: Vec<(usize, u8, [f32; MAX_BATCH], usize, GateSkipSpec)>,
    ram_q2_half_meta_scratch: Vec<(usize, u8, [f32; MAX_BATCH])>,
    ram_sign1_meta_scratch: Vec<(usize, u8, [f32; MAX_BATCH])>,
    cold_base2_eps_scratch: Vec<GateSkipSpec>,
    ssd_reqs_scratch: Vec<(usize, bool)>,
    ssd_ids_scratch: Vec<usize>,
    config: DispatcherConfig,
    adaptive_k: Option<AdaptiveKConfig>,
    hybrid_rank_policy: Option<HybridRankPolicy>,
    enable_dynamic_q2_cache: bool,
    enable_dynamic_q2_half_cache: bool,
    enable_dynamic_sign1_cache: bool,
    defer_promotions: bool,
    sign1_aging_interval: u64,
    layer_steps: Vec<u64>,
    dynamic_stats: DynamicCacheStats,
}

impl TierDispatcher {
    pub fn new(
        residency: Arc<ModelResidency>,
        ram_store: Arc<CpuRamExpertStore>,
        nvme_reader: Option<Arc<NvmeColdReader>>,
        cpu_pool: Arc<CpuSpinPool>,
        config: DispatcherConfig,
    ) -> Self {
        let n_layers = residency.num_layers();
        let has_q2_half_pool = ram_store
            .q2_half_pools
            .iter()
            .any(|lk| lk.read().unwrap().capacity() > 0);
        Self {
            residency,
            ram_store,
            pending_prefetches: [None, None],
            retired_batches: Vec::with_capacity(8),
            deferred_promotions: Vec::with_capacity(4),
            nvme_reader,
            cpu_pool,
            scratch: CpuScratch::new(),
            xq: QuantInputBatch::boxed_zeroed(),
            ready_idx_scratch: Vec::with_capacity(32),
            part_scratch: PartitionScratch {
                unique: Vec::with_capacity(MAX_BATCH * 8),
                ranks: Vec::with_capacity(MAX_BATCH * 8),
                tok_order: Vec::with_capacity(16),
                sacred_ssd: Vec::with_capacity(16),
                no_drop_ssd: Vec::with_capacity(16),
                non_sacred_ssd: Vec::with_capacity(32),
                eligible_non_sacred: Vec::with_capacity(32),
                dropped_pool: Vec::with_capacity(32),
                vram_list: Vec::with_capacity(32),
                ram_list: Vec::with_capacity(32),
                ssd_list: Vec::with_capacity(32),
            },
            view_scratch: ViewScratch::new(),
            ram_q2_eps_scratch: Vec::with_capacity(32),
            ram_q2_pooled_meta_scratch: Vec::with_capacity(32),
            ram_q2_half_meta_scratch: Vec::with_capacity(32),
            ram_sign1_meta_scratch: Vec::with_capacity(32),
            cold_base2_eps_scratch: Vec::with_capacity(32),
            ssd_reqs_scratch: Vec::with_capacity(16),
            ssd_ids_scratch: Vec::with_capacity(16),
            config,
            adaptive_k: None,
            hybrid_rank_policy: None,
            enable_dynamic_q2_cache: false,
            enable_dynamic_q2_half_cache: has_q2_half_pool,
            enable_dynamic_sign1_cache: false,
            defer_promotions: false,
            sign1_aging_interval: DEFAULT_SIGN1_AGING_INTERVAL,
            layer_steps: vec![0u64; n_layers],
            dynamic_stats: DynamicCacheStats::default(),
        }
    }

    /// Construct a `TierDispatcher` taking ownership of `ModelResidency` and `CpuRamExpertStore`,
    /// automatically enabling the dynamic `Q2`, `Q2Half`, and/or `Sign1` RAM caches whenever any
    /// layer has a pre-allocated pool.
    pub fn new_mutable(
        residency: ModelResidency,
        ram_store: CpuRamExpertStore,
        nvme_reader: Option<Arc<NvmeColdReader>>,
        cpu_pool: Arc<CpuSpinPool>,
        config: DispatcherConfig,
    ) -> Self {
        let has_q2_pool = (0..residency.num_layers()).any(|l| ram_store.q2_pool_capacity(l) > 0);
        let has_q2_half_pool = ram_store
            .q2_half_pools
            .iter()
            .any(|lk| lk.read().unwrap().capacity() > 0);
        let has_sign1_pool = (0..residency.num_layers()).any(|l| ram_store.sign1_pool_capacity(l) > 0);
        let mut d = Self::new(
            Arc::new(residency),
            Arc::new(ram_store),
            nvme_reader,
            cpu_pool,
            config,
        );
        d.enable_dynamic_q2_cache = has_q2_pool;
        d.enable_dynamic_q2_half_cache = has_q2_half_pool;
        d.enable_dynamic_sign1_cache = has_sign1_pool;
        d
    }

    #[inline]
    pub fn with_adaptive_k(mut self, adaptive_k: Option<AdaptiveKConfig>) -> Self {
        self.adaptive_k = adaptive_k;
        self
    }

    #[inline]
    pub fn set_adaptive_k(&mut self, adaptive_k: Option<AdaptiveKConfig>) {
        self.adaptive_k = adaptive_k;
    }

    #[inline]
    pub fn adaptive_k(&self) -> Option<AdaptiveKConfig> {
        self.adaptive_k
    }

    #[inline]
    pub fn with_hybrid_rank_policy(mut self, policy: Option<HybridRankPolicy>) -> Self {
        self.hybrid_rank_policy = policy;
        self
    }

    #[inline]
    pub fn set_hybrid_rank_policy(&mut self, policy: Option<HybridRankPolicy>) {
        self.hybrid_rank_policy = policy;
    }

    #[inline]
    pub fn hybrid_rank_policy(&self) -> Option<HybridRankPolicy> {
        self.hybrid_rank_policy
    }

    #[inline]
    pub fn with_dynamic_q2_cache(mut self, enabled: bool) -> Self {
        self.enable_dynamic_q2_cache = enabled;
        self
    }

    #[inline]
    pub fn set_dynamic_q2_cache(&mut self, enabled: bool) {
        self.enable_dynamic_q2_cache = enabled;
    }

    #[inline]
    pub fn dynamic_q2_cache_enabled(&self) -> bool {
        self.enable_dynamic_q2_cache
    }

    #[inline]
    pub fn with_dynamic_q2_half_cache(mut self, enable: bool) -> Self {
        self.enable_dynamic_q2_half_cache = enable;
        self
    }

    #[inline]
    pub fn set_dynamic_q2_half_cache(&mut self, enable: bool) {
        self.enable_dynamic_q2_half_cache = enable;
    }

    #[inline]
    pub fn dynamic_q2_half_cache_enabled(&self) -> bool {
        self.enable_dynamic_q2_half_cache
    }

    #[inline]
    pub fn with_dynamic_sign1_cache(mut self, enabled: bool) -> Self {
        self.enable_dynamic_sign1_cache = enabled;
        self
    }

    #[inline]
    pub fn set_dynamic_sign1_cache(&mut self, enabled: bool) {
        self.enable_dynamic_sign1_cache = enabled;
    }

    #[inline]
    pub fn dynamic_sign1_cache_enabled(&self) -> bool {
        self.enable_dynamic_sign1_cache
    }

    /// Opt-in deferred dynamic RAM-cache promotion mode (`default: false`).
    /// When enabled, `promote_ready_cold_items` is deferred off Layer `L`'s critical path and
    /// executed by [`Self::flush_deferred_promotions`] during Layer `L+1`'s GPU window (releasing
    /// bounce slots before Layer `L+1` dispatches).
    #[inline]
    pub fn with_defer_promotions(mut self, defer: bool) -> Self {
        self.defer_promotions = defer;
        self
    }

    #[inline]
    pub fn set_defer_promotions(&mut self, defer: bool) {
        self.defer_promotions = defer;
    }

    #[inline]
    pub fn defer_promotions_enabled(&self) -> bool {
        self.defer_promotions
    }

    #[inline]
    pub fn deferred_promotion_count(&self) -> usize {
        self.deferred_promotions.len()
    }

    #[inline]
    fn has_dynamic_cache_enabled(&self) -> bool {
        self.enable_dynamic_q2_cache
            || self.enable_dynamic_q2_half_cache
            || self.enable_dynamic_sign1_cache
    }

    /// Execute all deferred dynamic RAM-cache promotions queued during the previous layer and
    /// release their held `ColdReadBatch` bounce slots cleanly (completed batches drop in O(1);
    /// any batch with still-in-flight cancelled false-prediction items is retired non-blockingly).
    pub fn flush_deferred_promotions(&mut self) -> Result<(), String> {
        if self.deferred_promotions.is_empty() {
            return Ok(());
        }
        let mut deferred = std::mem::take(&mut self.deferred_promotions);
        let mut first_err: Option<String> = None;
        for dp in deferred.drain(..) {
            if first_err.is_none() {
                if let Err(e) = Self::promote_ready_items_inner(
                    &self.residency,
                    &self.ram_store,
                    self.enable_dynamic_q2_cache,
                    self.enable_dynamic_q2_half_cache,
                    self.enable_dynamic_sign1_cache,
                    &mut self.dynamic_stats,
                    dp.layer,
                    &dp.batch,
                    dp.ready_items.as_slice(),
                ) {
                    first_err = Some(e);
                }
            }
            self.retire_batch_nonblocking(dp.batch);
        }
        self.deferred_promotions = deferred;
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    #[inline]
    pub fn with_sign1_aging_interval(mut self, interval: u64) -> Self {
        self.sign1_aging_interval = interval;
        self
    }

    #[inline]
    pub fn set_sign1_aging_interval(&mut self, interval: u64) {
        self.sign1_aging_interval = interval;
    }

    #[inline]
    pub fn dynamic_cache_stats(&self) -> DynamicCacheStats {
        self.dynamic_stats
    }

    #[inline]
    pub fn residency(&self) -> &Arc<ModelResidency> {
        &self.residency
    }

    #[inline]
    pub fn ram_store(&self) -> &Arc<CpuRamExpertStore> {
        &self.ram_store
    }

    #[inline]
    pub fn nvme_reader(&self) -> Option<&Arc<NvmeColdReader>> {
        self.nvme_reader.as_ref()
    }

    #[inline]
    pub fn config(&self) -> DispatcherConfig {
        self.config
    }

    #[inline]
    pub fn set_config(&mut self, config: DispatcherConfig) {
        self.config = config;
    }

    /// Enable or disable online LFU/LRU telemetry recording (`config.record_telemetry`) and
    /// return the previous setting (e.g. so callers can pause telemetry during prefill chunks).
    #[inline]
    pub fn set_record_telemetry(&mut self, enabled: bool) -> bool {
        let prev = self.config.record_telemetry;
        self.config.record_telemetry = enabled;
        prev
    }

    /// Minimum free bounce slots reserved for critical-path layer reads so speculative
    /// cross-layer prefetch can never starve or deadlock `AlignedBouncePool`.
    #[inline]
    fn prefetch_min_free_headroom(cap: usize) -> usize {
        cap.saturating_sub(cap / 2).max(1)
    }

    /// Returns `true` when `(layer, eid)` is NOT resident in `VramQ4`/`VramQ2`/`RamQ4`/`RamQ3`/`RamQ2`
    /// and could trigger a cold `.flact2` (or primary NVMe) read on `layer`.
    /// When `tier == ExpertTier::RamSign1` and resident in RAM, only returns `true` when
    /// `is_sacred_pred` is true (prevents wasted 6 MiB SSD reads for non-sacred `RamSign1` experts!).
    #[inline]
    fn is_prefetch_candidate(
        &self,
        layer: usize,
        eid: usize,
        layer_is_sign1: bool,
        is_sacred_pred: bool,
    ) -> bool {
        if eid >= self.residency.num_experts() {
            return false;
        }
        match self.residency.tier(layer, eid) {
            ExpertTier::VramQ4 | ExpertTier::VramQ2 => false,
            ExpertTier::RamQ4 | ExpertTier::RamQ3 | ExpertTier::RamQ2 => {
                !self.ram_store.contains(layer, eid)
            }
            ExpertTier::RamQ2Half => {
                if !self.ram_store.contains(layer, eid) {
                    true
                } else {
                    is_sacred_pred
                        && self
                            .hybrid_rank_policy
                            .is_some_and(|p| p.upgrade_q2_half_tokens > 0)
                        && !layer_is_sign1
                }
            }
            ExpertTier::RamSign1 => {
                if !self.ram_store.contains(layer, eid) {
                    true
                } else {
                    is_sacred_pred && self.hybrid_rank_policy.is_some() && !layer_is_sign1
                }
            }
            ExpertTier::SsdQ2 => true,
        }
    }

    /// Non-blocking reap of any already-completed stale prefetch batches, immediately returning
    /// their bounce slots to `AlignedBouncePool` with zero `cv.wait` stall.
    #[inline]
    fn reap_retired_batches(&mut self) {
        self.retired_batches.retain(|b| !b.is_complete());
    }

    /// Retire an unused/partially-matched prefetch batch without blocking on still-in-flight
    /// false-prediction `pread`s. Cooperatively cancels any unstarted jobs immediately; completed
    /// batches drop immediately in O(1).
    #[inline]
    fn retire_batch_nonblocking(&mut self, batch: ColdReadBatch) {
        batch.cancel();
        self.reap_retired_batches();
        if !batch.is_complete() {
            self.retired_batches.push(batch);
        }
    }

    #[inline]
    fn pending_prefetch_slots_held(&self) -> usize {
        self.pending_prefetches
            .iter()
            .flatten()
            .map(|pf| pf.batch.len())
            .sum()
    }

    #[inline]
    fn has_pending_prefetch_for_layer(&self, layer: usize) -> bool {
        self.pending_prefetches
            .iter()
            .flatten()
            .any(|pf| pf.layer == layer)
    }

    #[inline]
    fn earliest_pending_prefetch(&self) -> Option<&PendingPrefetch> {
        self.pending_prefetches
            .iter()
            .flatten()
            .min_by_key(|pf| pf.layer)
    }

    fn retire_existing_prefetch_for_layer(&mut self, target_layer: usize) {
        for i in 0..self.pending_prefetches.len() {
            if self.pending_prefetches[i]
                .as_ref()
                .is_some_and(|pf| pf.layer == target_layer)
            {
                let old = self.pending_prefetches[i].take().unwrap();
                self.dynamic_stats.prefetch_misses += old.expert_ids.len() as u64;
                self.retire_batch_nonblocking(old.batch);
            }
        }
    }

    fn store_pending_prefetch(&mut self, pf: PendingPrefetch) {
        for i in 0..self.pending_prefetches.len() {
            if self.pending_prefetches[i]
                .as_ref()
                .is_some_and(|existing| existing.layer == pf.layer)
            {
                let old = self.pending_prefetches[i].replace(pf).unwrap();
                self.dynamic_stats.prefetch_misses += old.expert_ids.len() as u64;
                self.retire_batch_nonblocking(old.batch);
                return;
            }
        }
        for slot in &mut self.pending_prefetches {
            if slot.is_none() {
                *slot = Some(pf);
                return;
            }
        }
        let evict_idx = {
            let l0 = self.pending_prefetches[0].as_ref().unwrap().layer;
            let l1 = self.pending_prefetches[1].as_ref().unwrap().layer;
            if l0 < pf.layer && l1 < pf.layer {
                if l0 <= l1 { 0 } else { 1 }
            } else if l0 < pf.layer {
                0
            } else if l1 < pf.layer {
                1
            } else if l0 >= l1 {
                0
            } else {
                1
            }
        };
        let old = self.pending_prefetches[evict_idx].replace(pf).unwrap();
        self.dynamic_stats.prefetch_misses += old.expert_ids.len() as u64;
        self.retire_batch_nonblocking(old.batch);
    }

    /// Drop/drain any deferred promotions, unused `PendingPrefetch` slots, and retired batches
    /// cleanly so all bounce buffers return to `AlignedBouncePool` (cancels unstarted jobs and
    /// waits for any active worker `pread`s via `ColdReadBatch::drop`). Use on `reset_kv` / shutdown.
    pub fn clear_pending_prefetch(&mut self) {
        let _ = self.flush_deferred_promotions();
        for slot in &mut self.pending_prefetches {
            if let Some(pf) = slot.take() {
                pf.batch.cancel();
                drop(pf);
            }
        }
        for b in &self.retired_batches {
            b.cancel();
        }
        self.retired_batches.clear();
    }

    /// Cancel and retire any unconsumed `PendingPrefetch` slots without synchronously blocking on
    /// in-flight background NVMe reads (`retired_batches` are reaped lock-free on subsequent
    /// dispatches). Use at the end of normal decode passes to avoid end-of-pass NVMe stalls.
    pub fn retire_pending_prefetch_nonblocking(&mut self) {
        let mut any = false;
        for i in 0..self.pending_prefetches.len() {
            if let Some(pf) = self.pending_prefetches[i].take() {
                self.retire_batch_nonblocking(pf.batch);
                any = true;
            }
        }
        if !any {
            self.reap_retired_batches();
        }
    }

    /// Inspect the earliest (smallest-layer) currently in-flight cross-layer prefetch
    /// `(layer, expert_ids)`, if any.
    #[inline]
    pub fn pending_prefetch_info(&self) -> Option<(usize, &[usize])> {
        self.earliest_pending_prefetch()
            .map(|pf| (pf.layer, pf.expert_ids.as_slice()))
    }

    /// Inspect the currently in-flight cross-layer prefetch `expert_ids` targeting `layer`, if any.
    #[inline]
    pub fn pending_prefetch_info_for_layer(&self, layer: usize) -> Option<&[usize]> {
        self.pending_prefetches
            .iter()
            .flatten()
            .find(|pf| pf.layer == layer)
            .map(|pf| pf.expert_ids.as_slice())
    }

    /// Number of active lookahead `PendingPrefetch` slots (`0..=2`).
    #[inline]
    pub fn pending_prefetch_count(&self) -> usize {
        self.pending_prefetches.iter().flatten().count()
    }

    /// Inspect whether item `idx` of the earliest currently pending prefetch batch is `.flact1` (`Sign1`).
    #[inline]
    pub fn pending_prefetch_item_is_sign1(&self, idx: usize) -> Option<bool> {
        self.earliest_pending_prefetch().and_then(|pf| {
            if idx < pf.batch.len() {
                Some(pf.batch.item_is_sign1(idx))
            } else {
                None
            }
        })
    }

    #[inline]
    fn has_prefetch_headroom_for(&self, max_experts: usize) -> bool {
        self.nvme_reader.as_ref().is_some_and(|r| {
            let cap = r.pool().capacity();
            let headroom = Self::prefetch_min_free_headroom(cap);
            let held_pf = self.pending_prefetch_slots_held();
            let rem_pf_budget = cap.saturating_sub(headroom).saturating_sub(held_pf);
            let eff_max = max_experts.min(rem_pf_budget);
            eff_max > 0 && r.pool().available() >= headroom.saturating_add(eff_max)
        })
    }

    #[inline]
    fn boost_smart_req(
        mut req: SmartPrefetchRequest<'_>,
        boost_bytes: bool,
    ) -> SmartPrefetchRequest<'_> {
        if boost_bytes && req.max_bytes > 0 {
            req.max_bytes = req.max_bytes.max(2 * DEFAULT_PREFETCH_BYTE_BUDGET);
        }
        req
    }

    fn issue_next_prefetch(&mut self, action: NextPrefetchAction<'_>) -> Result<usize, String> {
        match action {
            NextPrefetchAction::Tagged {
                next_layer,
                pred,
                max_pf,
            } => self.prefetch_layer_q2_tagged(next_layer, pred, max_pf),
            NextPrefetchAction::Smart {
                next,
                next2,
                boost_bytes,
            } => self.issue_smart_prefetch_pair(next, next2, boost_bytes),
        }
    }

    fn issue_smart_prefetch_pair(
        &mut self,
        next: Option<SmartPrefetchRequest<'_>>,
        next2: Option<SmartPrefetchRequest<'_>>,
        boost_bytes: bool,
    ) -> Result<usize, String> {
        self.reap_retired_batches();
        let mut l1_issued = 0usize;

        if let Some(req1_raw) = next {
            let req1 = Self::boost_smart_req(req1_raw, boost_bytes);
            let existing_idx = self
                .pending_prefetches
                .iter()
                .position(|slot| slot.as_ref().is_some_and(|pf| pf.layer == req1.next_layer));

            if let Some(slot_idx) = existing_idx {
                let Some(reader) = self.nvme_reader.as_ref() else {
                    return Ok(0);
                };
                let (desired, desired_sacred) =
                    self.plan_smart_prefetch_items(reader, req1, req1.max_experts);
                let covers = if desired.is_empty() {
                    false
                } else {
                    let pf = self.pending_prefetches[slot_idx].as_ref().unwrap();
                    let cover_len = if desired_sacred > 0 {
                        desired_sacred.min(pf.expert_ids.len()).max(1)
                    } else {
                        1
                    };
                    desired[..cover_len].iter().all(|&(eid, want_s1)| {
                        pf.expert_ids
                            .iter()
                            .position(|&id| id == eid)
                            .is_some_and(|pos| want_s1 || !pf.batch.item_is_sign1(pos))
                    })
                };
                if !covers {
                    // Existing `L+1` prefetch is stale (or wrong format) -> cancel & replace.
                    self.retire_existing_prefetch_for_layer(req1.next_layer);
                    if !desired.is_empty() {
                        l1_issued = self.prefetch_layer_smart(req1)?;
                    }
                }
            } else {
                l1_issued = self.prefetch_layer_smart(req1)?;
            }
        }

        // If `L+1` already has a matching prefetch OR emitted `0` new items (resident in VRAM/RAM!),
        // immediately fall through to `L+2` if bounce pool headroom permits and `L+2` isn't already
        // prefetched!
        if l1_issued == 0 {
            if let Some(req2_raw) = next2 {
                let req2 = Self::boost_smart_req(req2_raw, boost_bytes);
                if !self.has_pending_prefetch_for_layer(req2.next_layer)
                    && self.pending_prefetch_count() < self.pending_prefetches.len()
                {
                    return self.prefetch_layer_smart(req2);
                }
            }
        }

        Ok(l1_issued)
    }

    fn prefetch_layer_q2_iter<I>(
        &mut self,
        next_layer: usize,
        predicted: I,
        max_experts: usize,
    ) -> Result<usize, String>
    where
        I: IntoIterator<Item = (usize, bool)>,
    {
        // Retire any existing prefetch for `next_layer` and reap completed batches first!
        self.reap_retired_batches();
        self.retire_existing_prefetch_for_layer(next_layer);

        if max_experts == 0 || next_layer >= self.residency.num_layers() {
            return Ok(0);
        }

        let Some(reader) = self.nvme_reader.as_ref() else {
            return Ok(0);
        };
        let Some(file_num_experts) = reader.layer_num_experts(next_layer) else {
            return Ok(0);
        };

        let cap = reader.pool().capacity();
        let min_headroom = Self::prefetch_min_free_headroom(cap);
        let max_by_pool = reader.pool().available().saturating_sub(min_headroom);
        let limit = max_experts.min(max_by_pool);
        if limit == 0 {
            return Ok(0);
        }

        let layer_is_sign1 = reader.is_layer_sign1(next_layer);
        let mut to_fetch = Vec::with_capacity(limit);
        for (eid, is_sacred_pred) in predicted {
            if to_fetch.len() >= limit {
                break;
            }
            if eid >= file_num_experts || to_fetch.contains(&eid) {
                continue;
            }
            if self.is_prefetch_candidate(next_layer, eid, layer_is_sign1, is_sacred_pred) {
                to_fetch.push(eid);
            }
        }

        if to_fetch.is_empty() {
            return Ok(0);
        }

        let Some(batch) = reader.try_submit_cold_reads(next_layer, &to_fetch, min_headroom)? else {
            return Ok(0);
        };
        let issued = batch.len();
        let issued_ids = batch.exp_ids.clone();
        self.store_pending_prefetch(PendingPrefetch {
            layer: next_layer,
            expert_ids: issued_ids,
            batch,
        });
        self.dynamic_stats.prefetch_issued += issued as u64;
        Ok(issued)
    }

    /// Speculatively prefetch up to `max_experts` (typically 1 or 2) predicted cold `.flact2`
    /// experts for `next_layer` asynchronously on the background NVMe `O_DIRECT` workers.
    ///
    /// Filters `predicted_ids` to those NOT currently in `VramQ4`/`VramQ2`/`RamQ4`/`RamQ3`/`RamQ2`
    /// (i.e. experts in `SsdQ2`, or `RamSign1` when `hybrid_rank_policy` upgrades sacred experts to
    /// `.flact2`), deduplicates `predicted_ids`, drains any stale pending prefetch for `next_layer`,
    /// and respects `AlignedBouncePool` headroom (never blocks or starves critical-path reads).
    pub fn prefetch_layer_q2(
        &mut self,
        next_layer: usize,
        predicted_ids: &[usize],
        max_experts: usize,
    ) -> Result<usize, String> {
        self.prefetch_layer_q2_iter(
            next_layer,
            predicted_ids.iter().map(|&eid| (eid, true)),
            max_experts,
        )
    }

    /// Speculatively prefetch up to `max_experts` predicted cold `.flact2` experts for `next_layer`,
    /// where each `(expert_id, is_sacred_pred)` pair gates `ExpertTier::RamSign1` prefetching:
    /// resident `RamSign1` experts are ONLY prefetched from `.flact2` SSD when `is_sacred_pred`
    /// is `true` (preventing wasted 6 MiB SSD reads for non-sacred `RamSign1` experts!).
    pub fn prefetch_layer_q2_tagged(
        &mut self,
        next_layer: usize,
        predicted: &[(usize, bool)],
        max_experts: usize,
    ) -> Result<usize, String> {
        self.prefetch_layer_q2_iter(next_layer, predicted.iter().copied(), max_experts)
    }

    /// Pure read-only selection pass for [`Self::prefetch_layer_smart`], returning
    /// `(to_fetch, sacred_count)` where each entry is `(expert_id, use_sign1)`.
    fn plan_smart_prefetch_items(
        &self,
        reader: &NvmeColdReader,
        req: SmartPrefetchRequest<'_>,
        limit: usize,
    ) -> (Vec<(usize, bool)>, usize) {
        if limit == 0 || req.max_experts == 0 || req.next_layer >= self.residency.num_layers() {
            return (Vec::new(), 0);
        }
        let Some(file_num_experts) = reader.layer_num_experts(req.next_layer) else {
            return (Vec::new(), 0);
        };

        let layer_is_sign1 = reader.is_layer_sign1(req.next_layer);
        let has_secondary_sign1 = reader.has_secondary_sign1_layer(req.next_layer);
        let primary_stride = reader
            .layer_stride(req.next_layer)
            .unwrap_or(BASE2_EXPERT_BYTES);
        let secondary_stride = reader
            .secondary_sign1_layer_stride(req.next_layer)
            .unwrap_or(SIGN1_EXPERT_BYTES);
        let policy = self.hybrid_rank_policy;
        let can_dual_sign1 = policy.is_some_and(|p| p.use_sign1_for_non_sacred_ssd)
            && has_secondary_sign1
            && !layer_is_sign1;

        let eff_ssd_cap: Option<usize> = match (self.adaptive_k, self.config.max_ssd_misses_per_layer)
        {
            (Some(ak), Some(c)) => Some(ak.max_ssd_cap.min(c)),
            (Some(ak), None) => Some(ak.max_ssd_cap),
            (None, Some(c)) => Some(c),
            (None, None) => None,
        };
        let allow_non_sacred_admit = eff_ssd_cap != Some(0);

        let mut to_fetch: Vec<(usize, bool)> = Vec::with_capacity(limit);
        let mut used_bytes = 0usize;
        let mut sacred_count = 0usize;

        // Pass 1: Sacred cold candidates (always exact primary `.flact2`, NEVER `.flact1`).
        let t0_sum_p1: f32 = req.t0_top_k.iter().map(|&(_, w)| w).sum();
        let t0_inv_p1 = if t0_sum_p1 > 1e-12 {
            1.0 / t0_sum_p1
        } else {
            0.0
        };
        for &(eid, is_sacred_pred, _prefer_sign1) in req.candidates {
            if !is_sacred_pred {
                continue;
            }
            if to_fetch.len() >= limit {
                break;
            }
            if eid >= file_num_experts || to_fetch.iter().any(|&(id, _)| id == eid) {
                continue;
            }
            if !self.is_prefetch_candidate(req.next_layer, eid, layer_is_sign1, true) {
                continue;
            }
            // When `upgrade_q2_half_tokens == 1` (only `t = 0` upgrades `RamQ2Half -> SsdQ2`)
            // and `req.t0_top_k` is provided, do NOT falsely upgrade-prefetch a `t >= 1` resident
            // `RamQ2Half` expert that is not sacred for `t = 0`!
            if let Some(pol) = policy {
                if pol.upgrade_q2_half_tokens == 1
                    && !req.t0_top_k.is_empty()
                    && self.residency.tier(req.next_layer, eid) == ExpertTier::RamQ2Half
                    && self.ram_store.contains(req.next_layer, eid)
                {
                    let mut sacred_for_t0 = false;
                    for (r, &(id, w)) in req.t0_top_k.iter().enumerate() {
                        if id == eid {
                            let frac = w * t0_inv_p1;
                            sacred_for_t0 = (pol.sacred_q2_rank_all != u8::MAX
                                && (r as u8) <= pol.sacred_q2_rank_all)
                                || frac >= pol.sacred_q2_frac_all
                                || (pol.anchor_tokens > 0
                                    && ((pol.sacred_q2_rank_anchor != u8::MAX
                                        && (r as u8) <= pol.sacred_q2_rank_anchor)
                                        || frac >= pol.sacred_q2_frac_anchor));
                            break;
                        }
                    }
                    if !sacred_for_t0 {
                        continue;
                    }
                }
            }
            if req.max_bytes > 0 && used_bytes.saturating_add(primary_stride) > req.max_bytes {
                continue;
            }
            to_fetch.push((eid, false));
            used_bytes += primary_stride;
            sacred_count += 1;
        }

        // Pass 2: Non-sacred candidates from `req.candidates` (only when general non-sacred SSD
        // misses are not capped to 0; when `eff_ssd_cap == Some(0)`, non-sacred misses only run
        // via `max_renorm` rescue handled in Pass 3).
        if allow_non_sacred_admit && to_fetch.len() < limit {
            for &(eid, is_sacred_pred, cand_prefer_sign1) in req.candidates {
                if is_sacred_pred {
                    continue;
                }
                if to_fetch.len() >= limit {
                    break;
                }
                if eid >= file_num_experts || to_fetch.iter().any(|&(id, _)| id == eid) {
                    continue;
                }
                if !self.is_prefetch_candidate(req.next_layer, eid, layer_is_sign1, false) {
                    continue;
                }
                let use_sign1 = can_dual_sign1 && cand_prefer_sign1;
                let item_bytes = if use_sign1 {
                    secondary_stride
                } else {
                    primary_stride
                };
                if req.max_bytes > 0 && used_bytes.saturating_add(item_bytes) > req.max_bytes {
                    continue;
                }
                to_fetch.push((eid, use_sign1));
                used_bytes += item_bytes;
            }
        }

        // Pass 3: Tail-rescue prefetch for predicted `max_renorm` rescues (dual-format `.flact1`
        // mode ONLY — in Pure-Q2 mode where `can_dual_sign1 == false`, blind `6.03 MiB` `.flact2`
        // tail speculation drops `pf_hit` and wastes NVMe bandwidth!).
        if sacred_count == 0 && can_dual_sign1 && !req.t0_top_k.is_empty() && to_fetch.len() < limit
        {
            if let Some(pol) = policy {
                if pol.max_renorm.is_finite() && pol.max_renorm >= 1.0 {
                    let t0_sum: f32 = req.t0_top_k.iter().map(|&(_, w)| w).sum();
                    if t0_sum > 1e-12 {
                        let t0_inv = 1.0 / t0_sum;
                        let mut fast_sum = 0.0f32;
                        for &(eid, w) in req.t0_top_k {
                            if eid >= self.residency.num_experts() {
                                continue;
                            }
                            let is_fast = match self.residency.tier(req.next_layer, eid) {
                                ExpertTier::VramQ4 | ExpertTier::VramQ2 => true,
                                ExpertTier::RamQ4
                                | ExpertTier::RamQ3
                                | ExpertTier::RamQ2
                                | ExpertTier::RamQ2Half
                                | ExpertTier::RamSign1 => {
                                    self.ram_store.contains(req.next_layer, eid)
                                }
                                ExpertTier::SsdQ2 => false,
                            };
                            if is_fast || to_fetch.iter().any(|&(id, _)| id == eid) {
                                fast_sum += w;
                            }
                        }
                        let mut pred_covered = fast_sum * t0_inv;
                        let target_mass = 1.0 / pol.max_renorm;
                        if pred_covered < target_mass - 0.02 {
                            let rescue_bytes = secondary_stride;
                            let rescue_cap = limit.min(1);
                            for (r, &(eid, w)) in req.t0_top_k.iter().enumerate() {
                                if pred_covered >= target_mass || to_fetch.len() >= rescue_cap {
                                    break;
                                }
                                if eid >= file_num_experts
                                    || eid >= self.residency.num_experts()
                                    || to_fetch.iter().any(|&(id, _)| id == eid)
                                {
                                    continue;
                                }
                                let frac = w * t0_inv;
                                if frac < 0.12 {
                                    continue;
                                }
                                let pred_sacred = (pol.sacred_q2_rank_all != u8::MAX
                                    && (r as u8) <= pol.sacred_q2_rank_all)
                                    || frac >= pol.sacred_q2_frac_all
                                    || (pol.anchor_tokens > 0
                                        && ((pol.sacred_q2_rank_anchor != u8::MAX
                                            && (r as u8) <= pol.sacred_q2_rank_anchor)
                                            || frac >= pol.sacred_q2_frac_anchor));
                                // Never emit `.flact1` for a predicted sacred slot (lossless guard
                                // rejects `.flact1` for sacred slots!).
                                if pred_sacred {
                                    continue;
                                }
                                // Only rescue truly cold `SsdQ2` (or missing-from-RAM) non-sacred experts.
                                let is_cold_ssd = match self.residency.tier(req.next_layer, eid) {
                                    ExpertTier::SsdQ2 => true,
                                    ExpertTier::VramQ4 | ExpertTier::VramQ2 => false,
                                    ExpertTier::RamQ4
                                    | ExpertTier::RamQ3
                                    | ExpertTier::RamQ2
                                    | ExpertTier::RamQ2Half
                                    | ExpertTier::RamSign1 => {
                                        !self.ram_store.contains(req.next_layer, eid)
                                    }
                                };
                                if !is_cold_ssd {
                                    continue;
                                }
                                if req.max_bytes > 0
                                    && used_bytes.saturating_add(rescue_bytes) > req.max_bytes
                                {
                                    break;
                                }
                                to_fetch.push((eid, true));
                                used_bytes += rescue_bytes;
                                pred_covered += frac;
                            }
                        }
                    }
                }
            }
        }

        (to_fetch, sacred_count)
    }

    /// Smart dual-format & byte-budgeted cross-layer prefetch for `req.next_layer`:
    ///
    /// 1. Considers sacred cold candidates first (always primary `.flact2` Q2, never `.flact1`),
    ///    strictly respecting `req.max_bytes` (e.g. `<= 6.5 MiB` -> at most `1 × .flact2`).
    /// 2. If non-sacred SSD misses are admitted (`eff_cap != Some(0)`), considers non-sacred
    ///    candidates from `req.candidates` (using secondary `.flact1` when `prefer_sign1` and
    ///    dual-format policy are active).
    /// 3. When `hybrid_rank_policy.use_sign1_for_non_sacred_ssd` + secondary `.flact1` are active
    ///    and NO sacred `.flact2` read was emitted (e.g. Rank #1 is resident or skipped by margin
    ///    gate), computes `pred_fast_mass(t=0)` over `req.t0_top_k`. If
    ///    `pred_fast_mass < 1.0 / policy.max_renorm - 0.02`, emits up to `1` non-sacred cold `SsdQ2`
    ///    rescue candidate (`frac >= 0.12`) as `.flact1` (`3.03 MiB`)
    ///    so real heavy `max_renorm` tail rescues hide inside the cross-layer overlap window without
    ///    causing a `pf_miss` flood!
    pub fn prefetch_layer_smart(&mut self, req: SmartPrefetchRequest<'_>) -> Result<usize, String> {
        self.reap_retired_batches();
        self.retire_existing_prefetch_for_layer(req.next_layer);

        if req.max_experts == 0 || req.next_layer >= self.residency.num_layers() {
            return Ok(0);
        }

        let Some(reader) = self.nvme_reader.as_ref() else {
            return Ok(0);
        };
        if reader.layer_num_experts(req.next_layer).is_none() {
            return Ok(0);
        }

        let cap = reader.pool().capacity();
        let min_headroom = Self::prefetch_min_free_headroom(cap);
        let max_by_pool = reader.pool().available().saturating_sub(min_headroom);
        let limit = req.max_experts.min(max_by_pool);
        if limit == 0 {
            return Ok(0);
        }

        let (to_fetch, _) = self.plan_smart_prefetch_items(reader, req, limit);
        if to_fetch.is_empty() {
            return Ok(0);
        }

        let any_sign1 = to_fetch.iter().any(|&(_, s1)| s1);
        let batch_opt = if any_sign1 {
            reader.try_submit_cold_reads_dual(req.next_layer, &to_fetch, min_headroom)?
        } else {
            let ids: Vec<usize> = to_fetch.iter().map(|&(eid, _)| eid).collect();
            reader.try_submit_cold_reads(req.next_layer, &ids, min_headroom)?
        };
        let Some(batch) = batch_opt else {
            return Ok(0);
        };
        let issued = batch.len();
        let issued_ids = batch.exp_ids.clone();
        self.store_pending_prefetch(PendingPrefetch {
            layer: req.next_layer,
            expert_ids: issued_ids,
            batch,
        });
        self.dynamic_stats.prefetch_issued += issued as u64;
        Ok(issued)
    }

    /// Consume any `PendingPrefetch` targeting `layer`, retiring stale past-layer slots
    /// (`pf.layer < layer`) while PRESERVING future-layer lookahead slots (`pf.layer > layer`,
    /// e.g. an `L+1` prefetch issued back at `L-1`), and partition `ssd_list` into:
    /// - `Option<MatchedPrefetch>`: matched items already in flight (or complete!) in `pf.batch`
    /// - `Option<ColdReadBatch>`: a 0-match `pf.batch` (now cancelled and retired immediately)
    /// - `Option<(Vec<DispatchedExpert>, usize)>`: remaining `(unprefetched_ssd, unprefetched_sacred)`
    ///   when at least one item matched (`None` means use `&part.ssd_list` directly with zero alloc!).
    fn resolve_pending_prefetch(
        &mut self,
        layer: usize,
        ssd_list: &[DispatchedExpert],
        ssd_sacred_count: usize,
    ) -> (
        Option<MatchedPrefetch>,
        Option<ColdReadBatch>,
        Option<(Vec<DispatchedExpert>, usize)>,
    ) {
        let mut matched_slot: Option<PendingPrefetch> = None;
        for i in 0..self.pending_prefetches.len() {
            let action = match self.pending_prefetches[i].as_ref() {
                Some(pf) if pf.layer == layer => 1u8,
                Some(pf) if pf.layer < layer => 2u8,
                _ => 0u8,
            };
            if action == 1 {
                let pf = self.pending_prefetches[i].take().unwrap();
                if let Some(prev) = matched_slot.replace(pf) {
                    self.dynamic_stats.prefetch_misses += prev.expert_ids.len() as u64;
                    self.retire_batch_nonblocking(prev.batch);
                }
            } else if action == 2 {
                let stale = self.pending_prefetches[i].take().unwrap();
                self.dynamic_stats.prefetch_misses += stale.expert_ids.len() as u64;
                self.retire_batch_nonblocking(stale.batch);
            }
        }
        let Some(pf) = matched_slot else {
            return (None, None, None);
        };

        let mut slot_meta: Vec<Option<DispatchedExpert>> = vec![None; pf.batch.len()];
        let mut pending_indices: Vec<usize> = Vec::with_capacity(pf.expert_ids.len());
        let mut matched_mask = 0u64;

        for (orig_idx, &exp) in ssd_list.iter().enumerate() {
            let is_sacred_slot = orig_idx < ssd_sacred_count;
            if let Some(pf_idx) = pf.expert_ids.iter().position(|&id| id == exp.expert_id) {
                // Lossless format guard: a `.flact1` (1-bit Sign1) prefetch MUST NEVER satisfy
                // a sacred exact-Q2 SSD slot (`orig_idx < ssd_sacred_count`)! Non-sacred slots
                // (`orig_idx >= ssd_sacred_count`) may safely match either `.flact1` or `.flact2`.
                if is_sacred_slot && pf.batch.item_is_sign1(pf_idx) {
                    continue;
                }
                slot_meta[pf_idx] = Some(exp);
                pending_indices.push(pf_idx);
                if pf_idx < 64 {
                    matched_mask |= 1u64 << pf_idx;
                }
            }
        }

        let n_hits = pending_indices.len();
        let n_misses = pf.expert_ids.len().saturating_sub(n_hits);
        self.dynamic_stats.prefetch_hits += n_hits as u64;
        self.dynamic_stats.prefetch_misses += n_misses as u64;

        if n_hits == 0 {
            self.retire_batch_nonblocking(pf.batch);
            return (None, None, None);
        }

        if n_misses > 0 {
            for (pf_idx, meta) in slot_meta.iter().enumerate() {
                if meta.is_none() {
                    pf.batch.cancel_item(pf_idx);
                }
            }
        }

        // Promote matched critical-path prefetch jobs from `low_prio` -> FRONT of `high_prio`
        // immediately so any still-queued or mid-chunk matched read gets full NVMe priority!
        if let Some(ref reader) = self.nvme_reader {
            reader.promote_batch_to_high_prio(&pf.batch);
        }

        let mut unprefetched_ssd = Vec::with_capacity(ssd_list.len().saturating_sub(n_hits));
        let mut unprefetched_sacred = 0usize;
        for (orig_idx, &exp) in ssd_list.iter().enumerate() {
            let is_matched = match pf.expert_ids.iter().position(|&id| id == exp.expert_id) {
                Some(idx) if idx < 64 => (matched_mask & (1u64 << idx)) != 0,
                Some(idx) => slot_meta[idx].is_some(),
                None => false,
            };
            if !is_matched {
                unprefetched_ssd.push(exp);
                if orig_idx < ssd_sacred_count {
                    unprefetched_sacred += 1;
                }
            }
        }

        (
            Some(MatchedPrefetch {
                batch: pf.batch,
                slot_meta,
                pending_indices,
            }),
            None,
            Some((unprefetched_ssd, unprefetched_sacred)),
        )
    }

    /// Deduplicate routed `(expert_id, weight)` pairs across `batch` (`1..=8`) tokens, partition
    /// unique experts into `(vram_list, ram_list, ssd_list)`, apply optional Weight-Aware
    /// Adaptive-K or `--fast` cold-miss capping, and renormalize surviving per-token weights so
    /// each token preserves its exact original total router weight.
    pub fn partition_batch<R: AsRef<[(usize, f32)]>>(
        &self,
        layer: usize,
        routed: &[R],
    ) -> DispatchPartition {
        let mut ps = PartitionScratch::default();
        let meta = self.partition_batch_with_scratch(layer, routed, &mut ps);
        DispatchPartition {
            vram_list: ps.vram_list,
            ram_list: ps.ram_list,
            ssd_list: ps.ssd_list,
            ssd_dropped: meta.ssd_dropped,
            vram_renorm: meta.vram_renorm,
            ssd_sacred_count: meta.ssd_sacred_count,
            sacred_upgrades: meta.sacred_upgrades,
            sign1_hits: meta.sign1_hits,
            q2_half_hits: meta.q2_half_hits,
            dropped_rank0_mask: meta.dropped_rank0_mask,
        }
    }

    fn partition_batch_with_scratch<R: AsRef<[(usize, f32)]>>(
        &self,
        layer: usize,
        routed: &[R],
        ps: &mut PartitionScratch,
    ) -> PartitionMeta {
        let batch = routed.len().min(MAX_BATCH);
        ps.unique.clear();
        ps.vram_list.clear();
        ps.ram_list.clear();
        ps.ssd_list.clear();
        ps.sacred_ssd.clear();
        ps.no_drop_ssd.clear();
        ps.non_sacred_ssd.clear();
        ps.eligible_non_sacred.clear();
        ps.dropped_pool.clear();

        let mut orig_sum = [0.0f32; MAX_BATCH];

        for (t, tok_routes) in routed.iter().enumerate().take(batch) {
            for &(eid, w) in tok_routes.as_ref() {
                orig_sum[t] += w;
                if let Some(existing) = ps.unique.iter_mut().find(|e| e.expert_id == eid) {
                    existing.tok_mask |= 1u8 << t;
                    existing.per_tok_weight[t] += w;
                } else {
                    let (mut tier, mut slot) = self.residency.tier_and_slot(layer, eid);
                    // Defensive fallback: if residency marks RAM but store does not hold it, route via SSD.
                    if tier.is_ram() && !self.ram_store.contains(layer, eid) {
                        tier = ExpertTier::SsdQ2;
                        slot = INVALID_SLOT;
                    }
                    let mut weights = [0.0f32; MAX_BATCH];
                    weights[t] = w;
                    ps.unique.push(DispatchedExpert {
                        expert_id: eid,
                        tier,
                        slot,
                        tok_mask: 1u8 << t,
                        per_tok_weight: weights,
                        is_primary: true,
                        rank0_tok_mask: 0,
                        gate_skip_weight_factor: [0.0; MAX_BATCH],
                    });
                }
            }
        }

        let mut ssd_dropped = 0usize;
        let mut masked_earlier_drop = false;
        let mut ssd_sacred_count = 0usize;
        let mut sacred_upgrades = 0usize;
        let mut sign1_hits = 0usize;
        let mut q2_half_hits = 0usize;
        let mut dropped_rank0_mask = 0u8;

        // Compute explicit per-token sorted ranks (0 = highest weight for token `t`)
        // without assuming `routed[t]` arrives pre-sorted (`unique.len() <= 32`, < 0.5 us).
        ps.ranks.clear();
        ps.ranks.resize(ps.unique.len(), [u8::MAX; MAX_BATCH]);
        for t in 0..batch {
            ps.tok_order.clear();
            let bit = 1u8 << t;
            for (u_idx, exp) in ps.unique.iter().enumerate() {
                if (exp.tok_mask & bit) != 0 {
                    ps.tok_order.push((u_idx, exp.per_tok_weight[t], exp.expert_id));
                }
            }
            ps.tok_order.sort_unstable_by(|a, b| {
                b.1.total_cmp(&a.1).then_with(|| a.2.cmp(&b.2))
            });
            for (r, &(u_idx, _, _)) in ps.tok_order.iter().enumerate() {
                ps.ranks[u_idx][t] = r.min(u8::MAX as usize) as u8;
                if r == 0 {
                    ps.unique[u_idx].rank0_tok_mask |= 1u8 << t;
                }
            }
        }

        // Compute per-token KKT-optimal inverse-weight Cauchy-Schwarz gate-skip factor:
        // - Sacred Rank #1 (`rank0_tok_mask` bit set) OR dominant expert (`frac >= 0.25`): `0.0` (100% EXACT!)
        // - Non-sacred Ranks #2..#8: `(orig_sum[t] / (8.0 * w[t].max(1e-6))).clamp(0.5, 1.35)`
        //   (clamped to `[0.5, 1.35]` to prevent `3.1x` Rank #8 threshold blowout!).
        for exp in &mut ps.unique {
            for t in 0..batch {
                if (exp.tok_mask & (1u8 << t)) == 0 {
                    continue;
                }
                let frac = if orig_sum[t] > 1e-12 {
                    exp.per_tok_weight[t] / orig_sum[t]
                } else {
                    0.0
                };
                if (exp.rank0_tok_mask & (1u8 << t)) != 0 || frac >= 0.25 {
                    exp.gate_skip_weight_factor[t] = 0.0;
                } else if orig_sum[t] > 1e-12 {
                    exp.gate_skip_weight_factor[t] =
                        (orig_sum[t] / (8.0 * exp.per_tok_weight[t].max(1e-6))).clamp(0.5, 1.35);
                }
            }
        }

        let ranks_ref = ps.ranks.as_slice();
        let is_rank_or_mass_primary = |u_idx: usize, exp: &DispatchedExpert| -> bool {
            for t in 0..batch {
                if (exp.tok_mask & (1u8 << t)) == 0 {
                    continue;
                }
                let frac = if orig_sum[t] > 1e-12 {
                    exp.per_tok_weight[t] / orig_sum[t]
                } else {
                    0.0
                };
                if ranks_ref[u_idx][t] <= 1 || frac >= 0.14 {
                    return true;
                }
            }
            false
        };

        if let Some(policy) = self.hybrid_rank_policy {
            // Upgrading `RamSign1` to SSD only gains Q2 accuracy when the NVMe primary layer is
            // `.flact2` (or no reader is attached yet, e.g. dry-run partitioning/unit tests).
            let can_upgrade_sign1_to_q2 = !self
                .nvme_reader
                .as_ref()
                .is_some_and(|r| r.is_layer_sign1(layer));

            // 2. Classify each unique expert as sacred Q2, no-drop SSD, or non-sacred and partition tiers.
            for (u_idx, mut exp) in ps.unique.drain(..).enumerate() {
                let mut is_sacred = false;
                let mut is_sacred_q2_half_upgrade = false;
                let mut is_no_drop = false;
                for t in 0..batch {
                    if (exp.tok_mask & (1u8 << t)) == 0 {
                        continue;
                    }
                    let r = ranks_ref[u_idx][t];
                    let frac = if orig_sum[t] > 1e-12 {
                        exp.per_tok_weight[t] / orig_sum[t]
                    } else {
                        0.0
                    };
                    if policy.no_drop_rank_all != u8::MAX && r <= policy.no_drop_rank_all {
                        is_no_drop = true;
                    }
                    let tok_sacred = (policy.sacred_q2_rank_all != u8::MAX
                        && r <= policy.sacred_q2_rank_all)
                        || frac >= policy.sacred_q2_frac_all
                        || (t < policy.anchor_tokens
                            && ((policy.sacred_q2_rank_anchor != u8::MAX
                                && r <= policy.sacred_q2_rank_anchor)
                                || frac >= policy.sacred_q2_frac_anchor));
                    if tok_sacred {
                        is_sacred = true;
                        if t < policy.upgrade_q2_half_tokens {
                            is_sacred_q2_half_upgrade = true;
                        }
                    }
                }
                let rank_or_mass_primary = is_rank_or_mass_primary(u_idx, &exp);

                match exp.tier {
                    ExpertTier::VramQ4 | ExpertTier::VramQ2 => {
                        exp.is_primary = rank_or_mass_primary;
                        ps.vram_list.push(exp);
                    }
                    ExpertTier::RamQ4 | ExpertTier::RamQ3 | ExpertTier::RamQ2 => {
                        exp.is_primary = rank_or_mass_primary;
                        ps.ram_list.push(exp);
                    }
                    ExpertTier::RamQ2Half => {
                        if is_sacred_q2_half_upgrade && can_upgrade_sign1_to_q2 {
                            exp.tier = ExpertTier::SsdQ2;
                            exp.slot = INVALID_SLOT;
                            exp.is_primary = true;
                            ps.sacred_ssd.push(exp);
                            sacred_upgrades += 1;
                        } else {
                            exp.is_primary = false;
                            ps.ram_list.push(exp);
                            q2_half_hits += 1;
                        }
                    }
                    ExpertTier::RamSign1 => {
                        if is_sacred && can_upgrade_sign1_to_q2 {
                            exp.tier = ExpertTier::SsdQ2;
                            exp.slot = INVALID_SLOT;
                            exp.is_primary = true;
                            ps.sacred_ssd.push(exp);
                            sacred_upgrades += 1;
                        } else {
                            exp.is_primary = false;
                            ps.ram_list.push(exp);
                            sign1_hits += 1;
                        }
                    }
                    ExpertTier::SsdQ2 => {
                        if is_sacred {
                            exp.is_primary = true;
                            ps.sacred_ssd.push(exp);
                        } else if is_no_drop {
                            exp.is_primary = false;
                            ps.no_drop_ssd.push(exp);
                        } else {
                            exp.is_primary = rank_or_mass_primary;
                            ps.non_sacred_ssd.push(exp);
                        }
                    }
                }
            }

            let anchor_limit = batch.min(policy.anchor_tokens);
            let anchor_weight_sum = |e: &DispatchedExpert| -> f32 {
                let mut s = 0.0f32;
                for t in 0..anchor_limit {
                    if (e.tok_mask & (1u8 << t)) != 0 {
                        s += e.per_tok_weight[t];
                    }
                }
                s
            };
            let cmp_priority = |a: &DispatchedExpert, b: &DispatchedExpert| {
                anchor_weight_sum(b)
                    .total_cmp(&anchor_weight_sum(a))
                    .then_with(|| b.total_weight().total_cmp(&a.total_weight()))
                    .then_with(|| b.active_token_count().cmp(&a.active_token_count()))
                    .then_with(|| a.expert_id.cmp(&b.expert_id))
            };

            // Sacred SSD experts are always protected in exact Q2 and scheduled first;
            // non-sacred `no_drop_ssd` experts are never dropped (so `dropped_rank0_mask` stays 0),
            // but sit after `ssd_sacred_count` so `--ssd-sign1-tail` can fetch them via 2x faster `.flact1`!
            ps.sacred_ssd.sort_unstable_by(cmp_priority);
            ps.no_drop_ssd.sort_unstable_by(cmp_priority);

            // 3. Filter & cap non-sacred SSD misses using position-aware thresholds while keeping
            //    dropped candidates in `dropped_pool` for hard `max_renorm` anchor rescue.
            if !ps.non_sacred_ssd.is_empty() {
                if let Some(ak) = self.adaptive_k {
                    // Per-token weight mass already guaranteed by VRAM + RAM + protected SSD.
                    let mut guaranteed_sum = [0.0f32; MAX_BATCH];
                    for list in [
                        &ps.vram_list,
                        &ps.ram_list,
                        &ps.sacred_ssd,
                        &ps.no_drop_ssd,
                    ] {
                        for exp in list {
                            for t in 0..batch {
                                if (exp.tok_mask & (1u8 << t)) != 0 {
                                    guaranteed_sum[t] += exp.per_tok_weight[t];
                                }
                            }
                        }
                    }
                    let mut m_guaranteed = [1.0f32; MAX_BATCH];
                    for t in 0..batch {
                        if orig_sum[t] > 1e-12 {
                            m_guaranteed[t] = guaranteed_sum[t] / orig_sum[t];
                        }
                    }

                    for exp in ps.non_sacred_ssd.drain(..) {
                        let mut keep = false;
                        for t in 0..batch {
                            if (exp.tok_mask & (1u8 << t)) != 0 && orig_sum[t] > 1e-12 {
                                let frac = exp.per_tok_weight[t] / orig_sum[t];
                                if t < policy.anchor_tokens {
                                    if frac >= ak.tau_min || m_guaranteed[t] < ak.tau_cov {
                                        keep = true;
                                        break;
                                    }
                                } else if frac >= policy.spec_tau_min
                                    || m_guaranteed[t] < policy.spec_tau_cov
                                {
                                    keep = true;
                                    break;
                                }
                            }
                        }
                        if keep {
                            ps.eligible_non_sacred.push(exp);
                        } else {
                            ps.dropped_pool.push(exp);
                        }
                    }

                    ps.eligible_non_sacred.sort_unstable_by(cmp_priority);
                    let eff_cap = match self.config.max_ssd_misses_per_layer {
                        Some(c) => ak.max_ssd_cap.min(c),
                        None => ak.max_ssd_cap,
                    };
                    let rem_cap =
                        eff_cap.saturating_sub(ps.sacred_ssd.len() + ps.no_drop_ssd.len());
                    if ps.eligible_non_sacred.len() > rem_cap {
                        ps.dropped_pool
                            .extend(ps.eligible_non_sacred.drain(rem_cap..));
                    }
                } else if let Some(cap) = self.config.max_ssd_misses_per_layer {
                    ps.non_sacred_ssd.sort_unstable_by(cmp_priority);
                    let rem_cap = cap.saturating_sub(ps.sacred_ssd.len() + ps.no_drop_ssd.len());
                    if ps.non_sacred_ssd.len() > rem_cap {
                        ps.dropped_pool.extend(ps.non_sacred_ssd.drain(rem_cap..));
                    }
                    ps.eligible_non_sacred.extend(ps.non_sacred_ssd.drain(..));
                } else {
                    ps.non_sacred_ssd.sort_unstable_by(cmp_priority);
                    ps.eligible_non_sacred.extend(ps.non_sacred_ssd.drain(..));
                }
            }

            // 4. 2-tier anchor `max_renorm` safety rescue (strictly limited to `t < anchor_limit`):
            //    - `t == 0`: strict `policy.max_renorm` (`>= 74%` mass at `1.35`).
            //    - `0 < t < anchor_limit`: relaxed `(max_renorm + 0.22).min(1.58).max(max_renorm)`
            //      so speculative anchor `t=1` stays strictly below the `1.60` `dropped_rank0_mask`
            //      integrity guard (`MTP accept >= 0.85`).
            //    - `t >= anchor_limit`: NO tail rescue (if mass ratio exceeds `1.60`, the uniform
            //      `max_spec_ratio = 1.60` guard flags bit `t` in `dropped_rank0_mask` instead of
            //      committing 52%-truncated MoE states into KDA/MLA!).
            //    - Cross-token isolation: rescuing an expert for `t > 0` masks off all earlier
            //      tokens `u < t` so `kept_sum[u]`, `vram_renorm[u]`, and `dropped_rank0_mask` bit `u`
            //      are strictly invariant to later-token rescues and never contaminated with `.flact1` noise!
            if !ps.dropped_pool.is_empty()
                && policy.max_renorm.is_finite()
                && policy.max_renorm >= 1.0
                && anchor_limit > 0
            {
                let mut kept_sum = [0.0f32; MAX_BATCH];
                for list in [
                    &ps.vram_list,
                    &ps.ram_list,
                    &ps.sacred_ssd,
                    &ps.no_drop_ssd,
                    &ps.eligible_non_sacred,
                ] {
                    for exp in list {
                        for t in 0..batch {
                            if (exp.tok_mask & (1u8 << t)) != 0 {
                                kept_sum[t] += exp.per_tok_weight[t];
                            }
                        }
                    }
                }
                for t in 0..batch {
                    if orig_sum[t] <= 1e-12 {
                        continue;
                    }
                    let eff_max_renorm = if t == 0 {
                        policy.max_renorm
                    } else if t < anchor_limit {
                        (policy.max_renorm + 0.22).min(1.58).max(policy.max_renorm)
                    } else {
                        continue;
                    };
                    let bit = 1u8 << t;
                    while kept_sum[t] <= 1e-12 || (orig_sum[t] / kept_sum[t]) > eff_max_renorm {
                        let mut best: Option<usize> = None;
                        for (idx, cand) in ps.dropped_pool.iter().enumerate() {
                            if (cand.tok_mask & bit) == 0 || cand.per_tok_weight[t] <= 0.0 {
                                continue;
                            }
                            let better = match best {
                                None => true,
                                Some(b_idx) => {
                                    let b = &ps.dropped_pool[b_idx];
                                    cand.per_tok_weight[t]
                                        .total_cmp(&b.per_tok_weight[t])
                                        .then_with(|| {
                                            anchor_weight_sum(cand)
                                                .total_cmp(&anchor_weight_sum(b))
                                        })
                                        .then_with(|| {
                                            cand.total_weight().total_cmp(&b.total_weight())
                                        })
                                        .then_with(|| b.expert_id.cmp(&cand.expert_id))
                                        .is_gt()
                                }
                            };
                            if better {
                                best = Some(idx);
                            }
                        }
                        let Some(best_idx) = best else {
                            break;
                        };
                        let mut rescued = ps.dropped_pool.swap_remove(best_idx);
                        if t > 0 {
                            let earlier_mask = (1u8 << t) - 1;
                            if (rescued.tok_mask & earlier_mask) != 0 {
                                masked_earlier_drop = true;
                                dropped_rank0_mask |= rescued.rank0_tok_mask & earlier_mask;
                                rescued.rank0_tok_mask &= !earlier_mask;
                                rescued.tok_mask &= !earlier_mask;
                                for u in 0..t {
                                    rescued.per_tok_weight[u] = 0.0;
                                }
                            }
                        }
                        for u in 0..batch {
                            if (rescued.tok_mask & (1u8 << u)) != 0 {
                                kept_sum[u] += rescued.per_tok_weight[u];
                            }
                        }
                        ps.eligible_non_sacred.push(rescued);
                    }
                }
            }

            ssd_sacred_count = ps.sacred_ssd.len();
            ssd_dropped = ps.dropped_pool.len();
            for exp in &ps.dropped_pool {
                dropped_rank0_mask |= exp.rank0_tok_mask;
            }
            ps.ssd_list.extend(ps.sacred_ssd.drain(..));
            ps.ssd_list.extend(ps.no_drop_ssd.drain(..));
            ps.ssd_list.extend(ps.eligible_non_sacred.drain(..));
        } else {
            for (u_idx, mut exp) in ps.unique.drain(..).enumerate() {
                let rank_or_mass_primary = is_rank_or_mass_primary(u_idx, &exp);
                match exp.tier {
                    ExpertTier::VramQ4 | ExpertTier::VramQ2 => {
                        exp.is_primary = rank_or_mass_primary;
                        ps.vram_list.push(exp);
                    }
                    ExpertTier::RamQ4 | ExpertTier::RamQ3 | ExpertTier::RamQ2 => {
                        exp.is_primary = rank_or_mass_primary;
                        ps.ram_list.push(exp);
                    }
                    ExpertTier::RamQ2Half => {
                        exp.is_primary = false;
                        ps.ram_list.push(exp);
                        q2_half_hits += 1;
                    }
                    ExpertTier::RamSign1 => {
                        exp.is_primary = false;
                        ps.ram_list.push(exp);
                        sign1_hits += 1;
                    }
                    ExpertTier::SsdQ2 => {
                        exp.is_primary = rank_or_mass_primary;
                        ps.ssd_list.push(exp);
                    }
                }
            }

            if let Some(ak) = self.adaptive_k {
                if !ps.ssd_list.is_empty() {
                    // Compute per-token fast-resident weight coverage `M_fast(t)`.
                    let mut fast_sum = [0.0f32; MAX_BATCH];
                    for list in [&ps.vram_list, &ps.ram_list] {
                        for exp in list {
                            for t in 0..batch {
                                if (exp.tok_mask & (1u8 << t)) != 0 {
                                    fast_sum[t] += exp.per_tok_weight[t];
                                }
                            }
                        }
                    }
                    let mut m_fast = [1.0f32; MAX_BATCH];
                    for t in 0..batch {
                        if orig_sum[t] > 1e-12 {
                            m_fast[t] = fast_sum[t] / orig_sum[t];
                        }
                    }

                    // Admit an SSD miss iff some active token has `w_t / orig_sum[t] >= tau_min` OR `M_fast(t) < tau_cov`.
                    let orig_ssd = ps.ssd_list.len();
                    ps.ssd_list.retain(|exp| {
                        for t in 0..batch {
                            if (exp.tok_mask & (1u8 << t)) != 0 && orig_sum[t] > 1e-12 {
                                let frac = exp.per_tok_weight[t] / orig_sum[t];
                                if frac >= ak.tau_min || m_fast[t] < ak.tau_cov {
                                    return true;
                                }
                            }
                        }
                        dropped_rank0_mask |= exp.rank0_tok_mask;
                        false
                    });
                    ssd_dropped += orig_ssd - ps.ssd_list.len();

                    let eff_cap = match self.config.max_ssd_misses_per_layer {
                        Some(c) => ak.max_ssd_cap.min(c),
                        None => ak.max_ssd_cap,
                    };
                    if ps.ssd_list.len() > eff_cap {
                        ps.ssd_list.sort_unstable_by(|a, b| {
                            b.total_weight()
                                .total_cmp(&a.total_weight())
                                .then_with(|| b.active_token_count().cmp(&a.active_token_count()))
                                .then_with(|| a.expert_id.cmp(&b.expert_id))
                        });
                        for exp in &ps.ssd_list[eff_cap..] {
                            dropped_rank0_mask |= exp.rank0_tok_mask;
                        }
                        ssd_dropped += ps.ssd_list.len() - eff_cap;
                        ps.ssd_list.truncate(eff_cap);
                    }
                }
            } else if let Some(cap) = self.config.max_ssd_misses_per_layer {
                if ps.ssd_list.len() > cap {
                    // Keep the highest total-weight cold experts across the batch to minimize quality impact.
                    ps.ssd_list.sort_unstable_by(|a, b| {
                        b.total_weight()
                            .total_cmp(&a.total_weight())
                            .then_with(|| b.active_token_count().cmp(&a.active_token_count()))
                            .then_with(|| a.expert_id.cmp(&b.expert_id))
                    });
                    for exp in &ps.ssd_list[cap..] {
                        dropped_rank0_mask |= exp.rank0_tok_mask;
                    }
                    ssd_dropped = ps.ssd_list.len() - cap;
                    ps.ssd_list.truncate(cap);
                }
            }
        }

        let mut renorm = [1.0f32; MAX_BATCH];
        if ssd_dropped > 0 || masked_earlier_drop {
            // RMS-preserving per-token renormalization: for uncorrelated MoE expert outputs,
            // scaling weights by `sqrt(orig_sum[t] / kept_sum[t])` preserves expected L2 norm
            // relative to unscaled `shared_expert` and `mHC` (linear `ratio` inflates L2 norm
            // by +16%..+23%). Keep `dropped_rank0_mask` checking the exact drop ratio `ratio`.
            let mut kept_sum = [0.0f32; MAX_BATCH];
            for list in [&ps.vram_list, &ps.ram_list, &ps.ssd_list] {
                for exp in list {
                    for t in 0..batch {
                        if (exp.tok_mask & (1u8 << t)) != 0 {
                            kept_sum[t] += exp.per_tok_weight[t];
                        }
                    }
                }
            }
            for t in 0..batch {
                let mut ratio = 1.0f32;
                if kept_sum[t] > 1e-12 && (orig_sum[t] - kept_sum[t]).abs() > 1e-12 {
                    ratio = orig_sum[t] / kept_sum[t];
                    renorm[t] = ratio.sqrt();
                }
                // Guard ALL speculative draft tokens (`t > 0`) uniformly against committing
                // truncated KDA/MLA states: strict `1.60` (`>= 62.5%` surviving router mass)
                // across `t = 1, 2, 3, ...`.
                let max_spec_ratio = 1.60f32;
                if t > 0 && ratio > max_spec_ratio {
                    dropped_rank0_mask |= 1u8 << t;
                }
            }
            for list in [&mut ps.vram_list, &mut ps.ram_list, &mut ps.ssd_list] {
                for exp in list.iter_mut() {
                    for t in 0..batch {
                        if (exp.tok_mask & (1u8 << t)) != 0 {
                            exp.per_tok_weight[t] *= renorm[t];
                        }
                    }
                }
            }
        }

        PartitionMeta {
            ssd_dropped,
            vram_renorm: renorm,
            ssd_sacred_count,
            sacred_upgrades,
            sign1_hits,
            q2_half_hits,
            dropped_rank0_mask,
        }
    }

    #[inline]
    fn ram_list_needs_q4(&self, layer: usize, ram_list: &[DispatchedExpert]) -> bool {
        ram_list.iter().any(|e| {
            e.tier == ExpertTier::RamQ4
                || (e.tier != ExpertTier::RamSign1
                    && e.tier != ExpertTier::RamQ2Half
                    && matches!(
                        self.ram_store.get(layer, e.expert_id),
                        Some(CpuRamExpert::Q4(_))
                    ))
        })
    }

    fn submit_ssd_chunk(
        &mut self,
        reader: &NvmeColdReader,
        layer: usize,
        chunk: &[DispatchedExpert],
        chunk_sacred_count: usize,
    ) -> Result<ColdReadBatch, String> {
        let use_secondary_sign1 = self
            .hybrid_rank_policy
            .is_some_and(|p| p.use_sign1_for_non_sacred_ssd)
            && reader.has_secondary_sign1_layer(layer);
        if use_secondary_sign1 && chunk_sacred_count < chunk.len() {
            self.ssd_reqs_scratch.clear();
            for (i, e) in chunk.iter().enumerate() {
                self.ssd_reqs_scratch
                    .push((e.expert_id, i >= chunk_sacred_count));
            }
            reader.submit_cold_reads_dual(layer, &self.ssd_reqs_scratch)
        } else {
            self.ssd_ids_scratch.clear();
            for e in chunk {
                self.ssd_ids_scratch.push(e.expert_id);
            }
            reader.submit_cold_reads(layer, &self.ssd_ids_scratch)
        }
    }

    fn submit_first_ssd_wave(
        &mut self,
        layer: usize,
        ssd_list: &[DispatchedExpert],
        ssd_sacred_count: usize,
        held_pool_slots: usize,
        nvme_us: &mut u64,
    ) -> Result<(usize, Option<ColdReadBatch>), String> {
        if ssd_list.is_empty() {
            return Ok((0, None));
        }
        let reader = self.nvme_reader.clone().ok_or_else(|| {
            format!(
                "layer {layer} has {} SSD cold misses but no NvmeColdReader is configured",
                ssd_list.len()
            )
        })?;
        let max_wave = reader.pool().capacity().saturating_sub(held_pool_slots);
        if max_wave == 0 {
            return Ok((0, None));
        }
        let split = ssd_list.len().min(max_wave);
        let first_sacred = ssd_sacred_count.min(split);
        let t0 = Instant::now();
        let batch_handle =
            self.submit_ssd_chunk(&reader, layer, &ssd_list[..split], first_sacred)?;
        *nvme_us += t0.elapsed().as_micros() as u64;
        Ok((split, Some(batch_handle)))
    }

    /// Execute one MoE layer with true 3-way overlap (`GPU VRAM || CPU RAM || NVMe O_DIRECT`),
    /// running `gpu_runner` concurrently on a scoped thread when `vram_list` is non-empty.
    pub fn dispatch_layer<R, F>(
        &mut self,
        layer: usize,
        x_i8: &[[i8; HIDDEN]],
        x_inv_sc: &[f32],
        routed: &[R],
        gpu_runner: F,
        y_rot_out: &mut [f32],
    ) -> Result<LayerDispatchStats, String>
    where
        R: AsRef<[(usize, f32)]>,
        F: FnOnce(&[DispatchedExpert]) -> Vec<f32> + Send,
    {
        let t_total = Instant::now();
        let batch = x_i8.len();
        if batch == 0 || batch > MAX_BATCH {
            return Err(format!("invalid batch size {batch} (expected 1..={MAX_BATCH})"));
        }
        if x_inv_sc.len() < batch || routed.len() < batch {
            return Err(format!(
                "batch length mismatch: x_i8={batch}, x_inv_sc={}, routed={}",
                x_inv_sc.len(),
                routed.len()
            ));
        }
        if y_rot_out.len() < batch * HIDDEN {
            return Err(format!(
                "y_rot_out too small: {} < {}",
                y_rot_out.len(),
                batch * HIDDEN
            ));
        }

        // Defensive guard: ensure any prior layer's deferred promotions are flushed and their
        // bounce slots returned BEFORE residency partitioning and NVMe submission.
        if !self.deferred_promotions.is_empty() {
            self.flush_deferred_promotions()?;
        }

        // Record online LFU/LRU telemetry for all routed experts (even if capped by --fast / Adaptive-K).
        if self.config.record_telemetry {
            for tok_routes in routed.iter().take(batch) {
                for &(eid, _) in tok_routes.as_ref() {
                    self.residency.record_activation(layer, eid);
                }
            }
        }

        let mut ps = std::mem::take(&mut self.part_scratch);
        let pmeta = self.partition_batch_with_scratch(layer, &routed[..batch], &mut ps);
        self.dynamic_stats.sacred_upgrades += pmeta.sacred_upgrades as u64;
        self.dynamic_stats.sign1_hits += pmeta.sign1_hits as u64;
        self.dynamic_stats.q2_half_hits += pmeta.q2_half_hits as u64;

        let keep_k = self.config.keep_k_for_batch(batch);
        let cpu_threads = self.config.cpu_threads;

        let mut nvme_us = 0u64;
        let mut cpu_us = 0u64;

        // Reap any completed retired batches and match pending cross-layer NVMe prefetch
        // against `ps.ssd_list` so already-prefetched experts skip duplicate O_DIRECT reads!
        self.reap_retired_batches();
        let (matched_pf, stale_pf, filtered_ssd) =
            self.resolve_pending_prefetch(layer, &ps.ssd_list, pmeta.ssd_sacred_count);
        let (unpref_ssd, unpref_sacred) = match &filtered_ssd {
            Some((v, sc)) => (v.as_slice(), *sc),
            None => (ps.ssd_list.as_slice(), pmeta.ssd_sacred_count),
        };
        let held_slots = matched_pf.as_ref().map_or(0, |m| m.batch.len())
            + stale_pf.as_ref().map_or(0, ColdReadBatch::len)
            + self.pending_prefetch_slots_held()
            + self.retired_batches.iter().map(ColdReadBatch::len).sum::<usize>();

        // Submit first wave of un-prefetched NVMe O_DIRECT reads BEFORE `xq` permutation and
        // `y_rot_out` zeroing so NVMe DMA starts ~30-50 us earlier every layer!
        let (first_split, first_batch) = self.submit_first_ssd_wave(
            layer,
            unpref_ssd,
            unpref_sacred,
            held_slots,
            &mut nvme_us,
        )?;
        let need_cpu = !ps.ram_list.is_empty() || !ps.ssd_list.is_empty();
        let need_q4 = need_cpu && self.ram_list_needs_q4(layer, &ps.ram_list);

        let gpu_y: Vec<f32> = if ps.vram_list.is_empty() {
            let gpu_res = gpu_runner(&ps.vram_list);
            if need_cpu {
                self.xq
                    .update_from_canonical_i8_opt(&x_i8[..batch], &x_inv_sc[..batch], need_q4);
                self.run_ram_and_ssd_overlapped_with_first_wave(
                    layer,
                    &ps.ram_list,
                    &unpref_ssd[..first_split],
                    &unpref_ssd[first_split..],
                    unpref_sacred,
                    first_batch,
                    matched_pf,
                    stale_pf,
                    None,
                    keep_k,
                    cpu_threads,
                    y_rot_out,
                    &mut nvme_us,
                    &mut cpu_us,
                )?;
            } else {
                self.xq.batch = batch;
                y_rot_out[..batch * HIDDEN].fill(0.0);
                if let Some(sp) = stale_pf {
                    self.retire_batch_nonblocking(sp);
                }
                if let Some(mpf) = matched_pf {
                    self.retire_batch_nonblocking(mpf.batch);
                }
            }
            gpu_res
        } else {
            let vram_ref = &ps.vram_list;
            let ram_ref = &ps.ram_list;
            let first_chunk = &unpref_ssd[..first_split];
            let rest_ssd = &unpref_ssd[first_split..];
            let sacred_count = unpref_sacred;
            let mut ram_ssd_res: Result<(), String> = Ok(());

            let gpu_res = thread::scope(|s| {
                // 1. Launch GPU VRAM experts concurrently while NVMe DMA is already in flight!
                let gpu_handle = s.spawn(move || gpu_runner(vram_ref));

                // 2, 3, 4. Permute CPU input activations (skipping Q4 permutation and redundant
                //          `y_rot_out.fill(0.0)` when `RamQ4 == 0`), run RAM on CpuSpinPool, and
                //          drain prefetched + remaining NVMe cold experts while GPU runs in parallel!
                if need_cpu {
                    self.xq
                        .update_from_canonical_i8_opt(&x_i8[..batch], &x_inv_sc[..batch], need_q4);
                    ram_ssd_res = self.run_ram_and_ssd_overlapped_with_first_wave(
                        layer,
                        ram_ref,
                        first_chunk,
                        rest_ssd,
                        sacred_count,
                        first_batch,
                        matched_pf,
                        stale_pf,
                        None,
                        keep_k,
                        cpu_threads,
                        y_rot_out,
                        &mut nvme_us,
                        &mut cpu_us,
                    );
                } else {
                    self.xq.batch = batch;
                    y_rot_out[..batch * HIDDEN].fill(0.0);
                    if let Some(sp) = stale_pf {
                        self.retire_batch_nonblocking(sp);
                    }
                    if let Some(mpf) = matched_pf {
                        self.retire_batch_nonblocking(mpf.batch);
                    }
                }

                // 5. Join GPU thread!
                gpu_handle
                    .join()
                    .map_err(|_| "gpu_runner panicked during 3-way dispatch".to_string())
            })?;

            ram_ssd_res?;
            gpu_res
        };

        // Sum GPU VRAM contribution into `y_rot_out` (`gpu_y + ram_y + ssd_y`).
        if !gpu_y.is_empty() {
            if gpu_y.len() < batch * HIDDEN {
                return Err(format!(
                    "gpu_runner returned {} floats, expected at least {}",
                    gpu_y.len(),
                    batch * HIDDEN
                ));
            }
            for i in 0..batch * HIDDEN {
                y_rot_out[i] += gpu_y[i];
            }
        }

        self.reap_retired_batches();
        self.maybe_age_layer_hits(layer);

        let vram_hits = ps.vram_list.len();
        let ram_hits = ps.ram_list.len();
        let ssd_misses = ps.ssd_list.len();
        self.part_scratch = ps;

        Ok(LayerDispatchStats {
            vram_hits,
            ram_hits,
            ssd_misses,
            ssd_dropped: pmeta.ssd_dropped,
            nvme_us,
            cpu_us,
            total_us: t_total.elapsed().as_micros() as u64,
            vram_renorm: pmeta.vram_renorm,
            dropped_rank0_mask: pmeta.dropped_rank0_mask,
        })
    }

    /// Zero-thread-spawn 2-phase variant for async CUDA-stream callers (`launch_gpu` enqueues
    /// non-blocking CUDA kernels on a stream and returns a token; `join_gpu` synchronizes & D2Hs
    /// after CPU RAM + NVMe SSD complete). Does not require `Send` on GPU handles.
    pub fn dispatch_layer_split_gpu<R, T, L, J>(
        &mut self,
        layer: usize,
        x_i8: &[[i8; HIDDEN]],
        x_inv_sc: &[f32],
        routed: &[R],
        launch_gpu: L,
        join_gpu: J,
        y_rot_out: &mut [f32],
    ) -> Result<LayerDispatchStats, String>
    where
        R: AsRef<[(usize, f32)]>,
        L: FnOnce(&[DispatchedExpert]) -> T,
        J: FnOnce(T) -> Vec<f32>,
    {
        self.dispatch_layer_split_gpu_with_prefetch(
            layer,
            x_i8,
            x_inv_sc,
            routed,
            launch_gpu,
            join_gpu,
            None,
            y_rot_out,
        )
    }

    /// Zero-thread-spawn 2-phase split-GPU dispatch with integrated **P2 Cross-Layer Async NVMe
    /// Prefetch** for `next_prefetch = Some((next_layer, predicted_ids, max_experts))`:
    ///
    /// - Consumes any in-flight `PendingPrefetch` matching `layer` without re-submitting duplicate
    ///   `O_DIRECT` reads, draining matched prefetched experts FIRST (typically `0.00 ms` stall!).
    /// - When `layer` has **0 un-prefetched SSD reads** (all SSD misses were either absent or
    ///   already prefetched) and bounce pool headroom permits, submits `next_layer`'s prefetch
    ///   **IMMEDIATELY BEFORE** `layer`'s CPU RAM compute (~1.8–2.2 ms full overlap window!).
    /// - When `layer` DOES have un-prefetched SSD reads, submits `next_layer`'s prefetch
    ///   **IMMEDIATELY AFTER** `layer`'s SSD wave finishes draining (zero contention with `layer`'s
    ///   critical-path NVMe reads, while overlapping with `reduce_unpermute + join_gpu + postmix + next_gpu_bb + next_ram`!).
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_layer_split_gpu_with_prefetch<R, T, L, J>(
        &mut self,
        layer: usize,
        x_i8: &[[i8; HIDDEN]],
        x_inv_sc: &[f32],
        routed: &[R],
        launch_gpu: L,
        join_gpu: J,
        next_prefetch: Option<(usize, &[usize], usize)>,
        y_rot_out: &mut [f32],
    ) -> Result<LayerDispatchStats, String>
    where
        R: AsRef<[(usize, f32)]>,
        L: FnOnce(&[DispatchedExpert]) -> T,
        J: FnOnce(T) -> Vec<f32>,
    {
        let mut tagged_buf = [(0usize, true); MAX_BATCH * 8];
        let mut tagged_vec: Vec<(usize, bool)> = Vec::new();
        let next_pf_tagged = next_prefetch.map(|(nl, ids, max_pf)| {
            if ids.len() <= tagged_buf.len() {
                for (dst, &eid) in tagged_buf.iter_mut().zip(ids.iter()) {
                    *dst = (eid, true);
                }
                (nl, &tagged_buf[..ids.len()], max_pf)
            } else {
                tagged_vec = ids.iter().map(|&eid| (eid, true)).collect();
                (nl, tagged_vec.as_slice(), max_pf)
            }
        });
        self.dispatch_layer_split_gpu_with_prefetch_tagged(
            layer,
            x_i8,
            x_inv_sc,
            routed,
            launch_gpu,
            join_gpu,
            next_pf_tagged,
            y_rot_out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_layer_split_gpu_with_prefetch_tagged<R, T, L, J>(
        &mut self,
        layer: usize,
        x_i8: &[[i8; HIDDEN]],
        x_inv_sc: &[f32],
        routed: &[R],
        launch_gpu: L,
        join_gpu: J,
        next_prefetch: Option<(usize, &[(usize, bool)], usize)>,
        y_rot_out: &mut [f32],
    ) -> Result<LayerDispatchStats, String>
    where
        R: AsRef<[(usize, f32)]>,
        L: FnOnce(&[DispatchedExpert]) -> T,
        J: FnOnce(T) -> Vec<f32>,
    {
        let action = next_prefetch.map(|(next_layer, pred, max_pf)| NextPrefetchAction::Tagged {
            next_layer,
            pred,
            max_pf,
        });
        self.dispatch_layer_split_gpu_inner(
            layer,
            x_i8,
            x_inv_sc,
            routed,
            launch_gpu,
            join_gpu,
            action,
            y_rot_out,
        )
    }

    /// Zero-thread-spawn 2-phase split-GPU dispatch with byte-budgeted, dual-format (`.flact2`
    /// sacred + `.flact1` predicted `max_renorm` tail rescue) cross-layer async NVMe prefetch.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_layer_split_gpu_with_smart_prefetch<R, T, L, J>(
        &mut self,
        layer: usize,
        x_i8: &[[i8; HIDDEN]],
        x_inv_sc: &[f32],
        routed: &[R],
        launch_gpu: L,
        join_gpu: J,
        next_prefetch: Option<SmartPrefetchRequest<'_>>,
        y_rot_out: &mut [f32],
    ) -> Result<LayerDispatchStats, String>
    where
        R: AsRef<[(usize, f32)]>,
        L: FnOnce(&[DispatchedExpert]) -> T,
        J: FnOnce(T) -> Vec<f32>,
    {
        self.dispatch_layer_split_gpu_with_smart_prefetch2(
            layer,
            x_i8,
            x_inv_sc,
            routed,
            launch_gpu,
            join_gpu,
            next_prefetch,
            None,
            y_rot_out,
        )
    }

    /// Zero-thread-spawn 2-phase split-GPU dispatch with 2-slot (`L+1` + `L+2`) byte-budgeted,
    /// dual-format cross-layer async NVMe prefetch:
    /// - Preserves any valid `L+1` prefetch issued back at `L-1` (replacing only if stale).
    /// - Immediately falls through to `next2_prefetch` (`L+2`) whenever `L+1` already has a
    ///   matching prefetch OR emits `0` new items (resident in VRAM/RAM), keeping `L+2` alive
    ///   across `L+1`'s dispatch.
    /// - When Layer `L` has `0` un-prefetched SSD misses, allows `max_bytes` up to
    ///   `2 * DEFAULT_PREFETCH_BYTE_BUDGET` (`~13 MiB`) for `L+1`/`L+2`.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_layer_split_gpu_with_smart_prefetch2<R, T, L, J>(
        &mut self,
        layer: usize,
        x_i8: &[[i8; HIDDEN]],
        x_inv_sc: &[f32],
        routed: &[R],
        launch_gpu: L,
        join_gpu: J,
        next_prefetch: Option<SmartPrefetchRequest<'_>>,
        next2_prefetch: Option<SmartPrefetchRequest<'_>>,
        y_rot_out: &mut [f32],
    ) -> Result<LayerDispatchStats, String>
    where
        R: AsRef<[(usize, f32)]>,
        L: FnOnce(&[DispatchedExpert]) -> T,
        J: FnOnce(T) -> Vec<f32>,
    {
        let action = if next_prefetch.is_some() || next2_prefetch.is_some() {
            Some(NextPrefetchAction::Smart {
                next: next_prefetch,
                next2: next2_prefetch,
                boost_bytes: false,
            })
        } else {
            None
        };
        self.dispatch_layer_split_gpu_inner(
            layer,
            x_i8,
            x_inv_sc,
            routed,
            launch_gpu,
            join_gpu,
            action,
            y_rot_out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_layer_split_gpu_inner<R, T, L, J>(
        &mut self,
        layer: usize,
        x_i8: &[[i8; HIDDEN]],
        x_inv_sc: &[f32],
        routed: &[R],
        launch_gpu: L,
        join_gpu: J,
        next_prefetch: Option<NextPrefetchAction<'_>>,
        y_rot_out: &mut [f32],
    ) -> Result<LayerDispatchStats, String>
    where
        R: AsRef<[(usize, f32)]>,
        L: FnOnce(&[DispatchedExpert]) -> T,
        J: FnOnce(T) -> Vec<f32>,
    {
        let t_total = Instant::now();
        let batch = x_i8.len();
        if batch == 0 || batch > MAX_BATCH {
            return Err(format!("invalid batch size {batch} (expected 1..={MAX_BATCH})"));
        }
        if x_inv_sc.len() < batch || routed.len() < batch {
            return Err("batch length mismatch between x_i8, x_inv_sc, and routed".into());
        }
        if y_rot_out.len() < batch * HIDDEN {
            return Err("y_rot_out buffer too small".into());
        }

        // Defensive guard: ensure any prior layer's deferred promotions are flushed and their
        // bounce slots returned BEFORE residency partitioning and NVMe submission (no-op in the
        // CUDA loop, which flushes earlier inside `run_on_gpu` right before `sync_d2h_ready()`).
        if !self.deferred_promotions.is_empty() {
            self.flush_deferred_promotions()?;
        }

        if self.config.record_telemetry {
            for tok_routes in routed.iter().take(batch) {
                for &(eid, _) in tok_routes.as_ref() {
                    self.residency.record_activation(layer, eid);
                }
            }
        }

        let mut ps = std::mem::take(&mut self.part_scratch);
        let pmeta = self.partition_batch_with_scratch(layer, &routed[..batch], &mut ps);
        self.dynamic_stats.sacred_upgrades += pmeta.sacred_upgrades as u64;
        self.dynamic_stats.sign1_hits += pmeta.sign1_hits as u64;
        self.dynamic_stats.q2_half_hits += pmeta.q2_half_hits as u64;

        let mut nvme_us = 0u64;
        let mut cpu_us = 0u64;

        // 0. Reap any completed retired batches (0 µs) and match pending cross-layer NVMe prefetch
        //    against `ps.ssd_list` so already-prefetched experts skip duplicate O_DIRECT reads!
        self.reap_retired_batches();
        let (mut matched_pf, mut stale_pf, filtered_ssd) =
            self.resolve_pending_prefetch(layer, &ps.ssd_list, pmeta.ssd_sacred_count);
        let (unpref_ssd, unpref_sacred) = match &filtered_ssd {
            Some((v, sc)) => (v.as_slice(), *sc),
            None => (ps.ssd_list.as_slice(), pmeta.ssd_sacred_count),
        };
        let held_slots = matched_pf.as_ref().map_or(0, |m| m.batch.len())
            + stale_pf.as_ref().map_or(0, ColdReadBatch::len)
            + self.pending_prefetch_slots_held()
            + self.retired_batches.iter().map(ColdReadBatch::len).sum::<usize>();

        // 1. Submit first wave of un-prefetched NVMe O_DIRECT reads BEFORE `xq` permutation and
        //    `y_rot_out` zeroing so NVMe DMA starts ~30-50 us earlier every layer!
        let (first_split, first_batch) = self.submit_first_ssd_wave(
            layer,
            unpref_ssd,
            unpref_sacred,
            held_slots,
            &mut nvme_us,
        )?;

        // 2. Non-blocking GPU launch (runs concurrently with NVMe DMA + CPU prep!)
        let gpu_token = launch_gpu(&ps.vram_list);

        // 2.5. Early cross-layer prefetch trigger: whenever ALL of this layer's critical-path
        //      un-prefetched SSD reads have already been submitted (`first_split == unpref_ssd.len()`,
        //      no second wave pending) AND bounce-pool headroom permits, enqueue `next_layer`'s
        //      `low_prio` prefetch IMMEDIATELY BEFORE CPU RAM compute — even when `!unpref_ssd.is_empty()`
        //      or `matched_pf` is still in flight! Because `NvmeColdReader` workers strictly refuse
        //      to pop `low_prio` while `!high_prio.is_empty() || in_flight_high > 0 || in_flight_low > 0`,
        //      critical-path reads suffer zero contention while `next_layer`'s prefetch starts the
        //      instant Layer L's last `high_prio` `pread` finishes (eliminating the NVMe idle bubble!).
        let mut deferred_next_prefetch = next_prefetch;
        if unpref_ssd.is_empty() {
            if let Some(NextPrefetchAction::Smart { boost_bytes, .. }) =
                deferred_next_prefetch.as_mut()
            {
                *boost_bytes = true;
            }
        }
        if first_split == unpref_ssd.len() {
            if let Some(pf_action) = deferred_next_prefetch {
                if !pf_action.targets_layer(layer) {
                    if let Some(sp) = stale_pf.take() {
                        self.retire_batch_nonblocking(sp);
                    }
                    if self.has_prefetch_headroom_for(pf_action.effective_slot_budget()) {
                        let _ = self.issue_next_prefetch(pf_action)?;
                        deferred_next_prefetch = None;
                    }
                }
            }
        }

        // 3. Permute CPU input activations (skipping Q4 permutation whenever `ram_list` has no Q4,
        //    and skipping redundant `y_rot_out.fill(0.0)` when `need_cpu` so `reduce_unpermute_p23`
        //    can overwrite directly when `RamQ4 == 0`!) while NVMe DMA and GPU kernels are in flight.
        let need_cpu = !ps.ram_list.is_empty() || !ps.ssd_list.is_empty();
        if need_cpu {
            let need_q4 = self.ram_list_needs_q4(layer, &ps.ram_list);
            self.xq
                .update_from_canonical_i8_opt(&x_i8[..batch], &x_inv_sc[..batch], need_q4);
        } else {
            self.xq.batch = batch;
            y_rot_out[..batch * HIDDEN].fill(0.0);
        }

        // 4. CPU RAM compute + prefetched & remaining cold NVMe compute + dynamic Q2/Sign1 promotion
        let keep_k = self.config.keep_k_for_batch(batch);
        let cpu_threads = self.config.cpu_threads;
        if need_cpu {
            self.run_ram_and_ssd_overlapped_with_first_wave(
                layer,
                &ps.ram_list,
                &unpref_ssd[..first_split],
                &unpref_ssd[first_split..],
                unpref_sacred,
                first_batch,
                matched_pf.take(),
                stale_pf.take(),
                deferred_next_prefetch.take(),
                keep_k,
                cpu_threads,
                y_rot_out,
                &mut nvme_us,
                &mut cpu_us,
            )?;
        } else {
            if let Some(sp) = stale_pf.take() {
                self.retire_batch_nonblocking(sp);
            }
            if let Some(mpf) = matched_pf.take() {
                self.retire_batch_nonblocking(mpf.batch);
            }
            if let Some(pf_action) = deferred_next_prefetch.take() {
                let _ = self.issue_next_prefetch(pf_action)?;
            }
        }

        // 5. Join GPU & sum
        let gpu_y = join_gpu(gpu_token);
        if !gpu_y.is_empty() {
            if gpu_y.len() < batch * HIDDEN {
                return Err(format!(
                    "join_gpu returned {} floats, expected at least {}",
                    gpu_y.len(),
                    batch * HIDDEN
                ));
            }
            for i in 0..batch * HIDDEN {
                y_rot_out[i] += gpu_y[i];
            }
        }

        self.reap_retired_batches();
        self.maybe_age_layer_hits(layer);

        let vram_hits = ps.vram_list.len();
        let ram_hits = ps.ram_list.len();
        let ssd_misses = ps.ssd_list.len();
        self.part_scratch = ps;

        Ok(LayerDispatchStats {
            vram_hits,
            ram_hits,
            ssd_misses,
            ssd_dropped: pmeta.ssd_dropped,
            nvme_us,
            cpu_us,
            total_us: t_total.elapsed().as_micros() as u64,
            vram_renorm: pmeta.vram_renorm,
            dropped_rank0_mask: pmeta.dropped_rank0_mask,
        })
    }

    #[inline]
    fn maybe_age_layer_hits(&mut self, layer: usize) {
        if !(self.enable_dynamic_q2_cache
            || self.enable_dynamic_q2_half_cache
            || self.enable_dynamic_sign1_cache)
            || self.sign1_aging_interval == 0
        {
            return;
        }
        if self.layer_steps.len() <= layer {
            self.layer_steps.resize(layer + 1, 0);
        }
        self.layer_steps[layer] += 1;
        if self.layer_steps[layer] % self.sign1_aging_interval == 0 {
            self.residency.age_layer_hits_half(layer);
            self.dynamic_stats.aging_passes += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_ram_and_ssd_overlapped_with_first_wave(
        &mut self,
        layer: usize,
        ram_list: &[DispatchedExpert],
        first_chunk: &[DispatchedExpert],
        rest_ssd: &[DispatchedExpert],
        ssd_sacred_count: usize,
        first_batch: Option<ColdReadBatch>,
        matched_pf: Option<MatchedPrefetch>,
        stale_pf: Option<ColdReadBatch>,
        mut deferred_next_prefetch: Option<NextPrefetchAction<'_>>,
        keep_k: usize,
        cpu_threads: usize,
        y_rot_out: &mut [f32],
        nvme_us: &mut u64,
        cpu_us: &mut u64,
    ) -> Result<(), String> {
        let mut nvme_total_us = *nvme_us;
        let mut cpu_total_us = *cpu_us;
        let batch = self.xq.batch;
        let nt = cpu_threads.min(self.cpu_pool.max_threads()).max(1);
        let nvme_arc = self.nvme_reader.clone();

        // Persistent single-zero / single-reduce accumulator flag for ALL `p23`-space work in this
        // layer (`RamQ3` + `RamQ2` + `RamSign1` + all prefetched & un-prefetched NVMe cold waves)!
        let mut p23_dirty = false;
        let mut q4_ran = false;
        let tail_keep_k = self.config.effective_tail_keep_k(keep_k);
        let full_width_mode = keep_k >= MOE_INTER && tail_keep_k >= MOE_INTER;
        let defer_active = self.defer_promotions && self.has_dynamic_cache_enabled();
        let mut mpf_deferred_ready = SmallReadyVec::new();
        let mut first_batch_deferred_ready = SmallReadyVec::new();

        // 3. Non-blockingly harvest any ALREADY-completed matched prefetch items in full-width mode
        //    so `RamQ2 + RamSign1 + ReadyPrefetch` fuse into ONE single `CpuSpinPool` barrier
        //    (preserving exact `ram_q2 -> ram_sign1 -> pf_q2 -> pf_sign1` bit-exact accumulation order!).
        let mut matched_pf = matched_pf;
        let mut first_batch = first_batch;
        let mut prefetched_ready_count = 0usize;
        if full_width_mode {
            if let Some(ref mut mpf) = matched_pf {
                let reader = nvme_arc.as_ref().unwrap();
                prefetched_ready_count = reader.try_drain_ready_subset(
                    &mpf.batch,
                    &mut mpf.pending_indices,
                    &mut self.ready_idx_scratch,
                )?;
            }
        }

        // If `matched_pf` just became completely drained before RAM compute and no further SSD
        // waves follow, issue `deferred_next_prefetch` immediately before CPU RAM compute!
        if first_batch.is_none()
            && rest_ssd.is_empty()
            && matched_pf
                .as_ref()
                .map_or(true, |m| m.pending_indices.is_empty())
        {
            if let Some(pf_action) = deferred_next_prefetch {
                if !pf_action.targets_layer(layer)
                    && self.has_prefetch_headroom_for(pf_action.effective_slot_budget())
                {
                    let _ = self.issue_next_prefetch(pf_action)?;
                    deferred_next_prefetch = None;
                }
            }
        }

        // Immediately compute RAM experts (`RamQ4`, `RamQ3`, `RamQ2`, `RamSign1`) — plus any
        // already-ready full-width prefetched experts — on `CpuSpinPool` while remaining NVMe
        // `O_DIRECT` reads stream in the background!
        if !ram_list.is_empty() || prefetched_ready_count > 0 {
            let t_cpu = Instant::now();
            self.compute_ram_list_into_partials(
                layer,
                ram_list,
                if prefetched_ready_count > 0 {
                    matched_pf.as_ref()
                } else {
                    None
                },
                keep_k,
                nt,
                &mut p23_dirty,
                &mut q4_ran,
                y_rot_out,
            )?;
            if prefetched_ready_count > 0 {
                if defer_active {
                    mpf_deferred_ready.extend_from_slice(&self.ready_idx_scratch);
                } else if let Some(ref mpf) = matched_pf {
                    self.promote_ready_cold_items(layer, &mpf.batch)?;
                }
                self.ready_idx_scratch.clear();
            }
            cpu_total_us += t_cpu.elapsed().as_micros() as u64;
        }

        // 4a. Drain & compute any still-in-flight matching cross-layer prefetched experts FIRST
        //     (non-blockingly harvesting any already-ready `first_batch` items before blocking on
        //     a slower `matched_pf` read!), accumulating deferred promotions once per batch when
        //     `defer_promotions` is enabled.
        if let Some(mut mpf) = matched_pf.take() {
            if !mpf.pending_indices.is_empty() {
                let reader = nvme_arc.as_ref().unwrap();
                self.drain_and_compute_prefetched_batch(
                    reader,
                    layer,
                    &mut mpf,
                    first_batch.as_ref(),
                    first_chunk,
                    rest_ssd.is_empty(),
                    &mut deferred_next_prefetch,
                    if defer_active {
                        Some(&mut mpf_deferred_ready)
                    } else {
                        None
                    },
                    if defer_active {
                        Some(&mut first_batch_deferred_ready)
                    } else {
                        None
                    },
                    keep_k,
                    nt,
                    &mut p23_dirty,
                    &mut nvme_total_us,
                    &mut cpu_total_us,
                )?;
            }
            if defer_active && !mpf_deferred_ready.is_empty() {
                // Keep `mpf.batch` alive until `flush_deferred_promotions()` finishes promoting
                // ALL accumulated ready items (both early-ready and drained) during Layer L+1's
                // GPU window.
                self.deferred_promotions.push(DeferredPromotion {
                    layer,
                    batch: mpf.batch,
                    ready_items: mpf_deferred_ready,
                });
            } else {
                // Retire `matched_pf` non-blockingly immediately after draining so completed slots
                // return to `AlignedBouncePool` before `first_batch` submits `deferred_next_prefetch`!
                self.retire_batch_nonblocking(mpf.batch);
            }
        }

        // Retire `stale_pf` non-blockingly before `first_batch` finishes draining so any already-
        // completed stale slots return early without blocking the critical path.
        if let Some(sp) = stale_pf {
            self.retire_batch_nonblocking(sp);
        }

        // 4b. Drain ready un-prefetched NVMe cold experts in batches (all already-completed experts
        //     run in ONE batched Stage 1/1.5/2 pass into the SAME persistent `partials_p23`).
        //     When `rest_ssd.is_empty()`, submit `deferred_next_prefetch` IMMEDIATELY once
        //     `cold_batch.is_complete()` BEFORE computing this final wave (+0.3-0.5 ms overlap!).
        if let Some(cold_batch) = first_batch.take() {
            let reader = nvme_arc.as_ref().unwrap();
            let mut no_pf: Option<NextPrefetchAction<'_>> = None;
            let pf_slot = if rest_ssd.is_empty() {
                &mut deferred_next_prefetch
            } else {
                &mut no_pf
            };
            self.drain_and_compute_cold_batch(
                reader,
                layer,
                first_chunk,
                &cold_batch,
                pf_slot,
                if defer_active {
                    Some(&mut first_batch_deferred_ready)
                } else {
                    None
                },
                keep_k,
                nt,
                &mut p23_dirty,
                &mut nvme_total_us,
                &mut cpu_total_us,
            )?;
            if defer_active && !first_batch_deferred_ready.is_empty() {
                self.deferred_promotions.push(DeferredPromotion {
                    layer,
                    batch: cold_batch,
                    ready_items: first_batch_deferred_ready,
                });
            }
        }

        // Handle any overflow cold experts if `unpref_ssd.len() > bounce_pool.capacity()`.
        if !rest_ssd.is_empty() {
            // Release any deferred promotion batches FIRST so overflow chunks can acquire up to
            // `cap` bounce slots without deadlocking `AlignedBouncePool`!
            if !self.deferred_promotions.is_empty() {
                self.flush_deferred_promotions()?;
            }
            self.retired_batches.clear();
            let reader = nvme_arc.as_ref().unwrap();
            let total_cap = reader.pool().capacity();
            let mut avail_cap = total_cap.saturating_sub(self.pending_prefetch_slots_held());
            if avail_cap == 0 {
                // Defensive: release preserved future prefetches if bounce pool is otherwise 100% full.
                for slot in &mut self.pending_prefetches {
                    if let Some(pf) = slot.take() {
                        pf.batch.cancel();
                        drop(pf);
                    }
                }
                avail_cap = total_cap;
            }
            let mut global_off = first_chunk.len();
            let total_ssd = first_chunk.len() + rest_ssd.len();
            for chunk in rest_ssd.chunks(avail_cap) {
                let chunk_sacred = ssd_sacred_count.saturating_sub(global_off).min(chunk.len());
                let t_sub = Instant::now();
                let cold_batch = self.submit_ssd_chunk(reader, layer, chunk, chunk_sacred)?;
                nvme_total_us += t_sub.elapsed().as_micros() as u64;
                let is_last_chunk = global_off + chunk.len() == total_ssd;
                let mut no_pf: Option<NextPrefetchAction<'_>> = None;
                let pf_slot = if is_last_chunk {
                    &mut deferred_next_prefetch
                } else {
                    &mut no_pf
                };
                let mut chunk_deferred_ready = SmallReadyVec::new();
                let defer_this_chunk = defer_active && is_last_chunk;
                self.drain_and_compute_cold_batch(
                    reader,
                    layer,
                    chunk,
                    &cold_batch,
                    pf_slot,
                    if defer_this_chunk {
                        Some(&mut chunk_deferred_ready)
                    } else {
                        None
                    },
                    keep_k,
                    nt,
                    &mut p23_dirty,
                    &mut nvme_total_us,
                    &mut cpu_total_us,
                )?;
                if defer_this_chunk && !chunk_deferred_ready.is_empty() {
                    self.deferred_promotions.push(DeferredPromotion {
                        layer,
                        batch: cold_batch,
                        ready_items: chunk_deferred_ready,
                    });
                }
                global_off += chunk.len();
            }
        }

        // 4.5. Fallback deferred prefetch submit (e.g. if bounce pool headroom was tight while
        //      `cold_batch` / `matched_pf` still held slots). If headroom is still tight solely
        //      because of held deferred-promotion batches, flush them to avoid starving prefetch.
        if let Some(pf_action) = deferred_next_prefetch {
            if !self.deferred_promotions.is_empty()
                && !self.has_prefetch_headroom_for(pf_action.effective_slot_budget())
            {
                self.flush_deferred_promotions()?;
            }
            let _ = self.issue_next_prefetch(pf_action)?;
        }

        // 5. Reduce & unpermute `partials_p23` ONCE per layer across ALL RAM + SSD `p23`/`Sign1` work!
        //    When `q4_ran == false`, overwrite `y_rot_out` directly (`storeu_ps` instead of
        //    `load+add+store`) and avoid an entire `y_rot_out.fill(0.0)` pass.
        if p23_dirty {
            let t_red = Instant::now();
            if q4_ran {
                reduce_unpermute_p23_mode::<true>(
                    &self.cpu_pool,
                    &mut self.scratch,
                    nt,
                    batch,
                    y_rot_out,
                );
            } else {
                reduce_unpermute_p23_mode::<false>(
                    &self.cpu_pool,
                    &mut self.scratch,
                    nt,
                    batch,
                    y_rot_out,
                );
            }
            cpu_total_us += t_red.elapsed().as_micros() as u64;
        } else if !q4_ran {
            y_rot_out[..batch * HIDDEN].fill(0.0);
        }

        *nvme_us = nvme_total_us;
        *cpu_us = cpu_total_us;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn promote_ready_items_inner(
        residency: &ModelResidency,
        ram_store: &CpuRamExpertStore,
        enable_dynamic_q2_cache: bool,
        enable_dynamic_q2_half_cache: bool,
        enable_dynamic_sign1_cache: bool,
        dynamic_stats: &mut DynamicCacheStats,
        layer: usize,
        cold_batch: &ColdReadBatch,
        ready_items: &[(usize, usize)],
    ) -> Result<(), String> {
        if !(enable_dynamic_q2_cache || enable_dynamic_q2_half_cache || enable_dynamic_sign1_cache)
        {
            return Ok(());
        }
        for &(item_idx, eid) in ready_items {
            let item_is_sign1 = cold_batch.item_is_sign1(item_idx);

            if item_is_sign1 {
                // `.flact1` cold read (primary or secondary `--ssd-sign1-tail`): O(1)
                // zero-copy `AlignedBounceBuf` swap into `Sign1LayerPool` (0 extractions!).
                if enable_dynamic_sign1_cache {
                    if let Some(outcome) = ram_store.promote_sign1_from_cold_batch(
                        layer,
                        eid,
                        cold_batch,
                        item_idx,
                        residency,
                    )? {
                        dynamic_stats.promotions += 1;
                        if outcome.evicted_eid.is_some() {
                            dynamic_stats.evictions += 1;
                        }
                        if outcome.zero_copy_swap {
                            dynamic_stats.zero_copy_swaps += 1;
                        }
                    }
                }
            } else if enable_dynamic_q2_cache {
                // `.flact2` Base-2b cold read with `Q2LayerPool` enabled (pure Q2 or hybrid):
                // O(1) zero-copy swap into `Q2LayerPool` (LFU `incoming_hits >= victim_hits`
                // prevents cold 1-shot misses from thrashing hot Q2 slots), with free victim
                // demotion `RamQ2 -> RamQ2Half` inside `promote_q2_from_cold_batch` and
                // fallthrough to `RamQ2Half` when the incoming expert didn't beat a Full-2048 slot.
                if let Some(outcome) = ram_store.promote_q2_from_cold_batch(
                    layer,
                    eid,
                    cold_batch,
                    item_idx,
                    residency,
                )? {
                    dynamic_stats.promotions += 1;
                    if outcome.evicted_eid.is_some() {
                        dynamic_stats.evictions += 1;
                    }
                    if outcome.zero_copy_swap {
                        dynamic_stats.zero_copy_swaps += 1;
                    }
                    if outcome.demoted_to_q2_half {
                        dynamic_stats.q2_half_demotions += 1;
                    }
                } else if enable_dynamic_q2_half_cache && ram_store.q2_half_pool_capacity(layer) > 0
                {
                    let view = cold_batch.base2_view(cold_batch.slot_slice(item_idx));
                    if let Some((_slot, evicted_opt)) =
                        ram_store.promote_q2_half_from_view(layer, eid, &view, residency)?
                    {
                        dynamic_stats.q2_half_promotions += 1;
                        if evicted_opt.is_some() {
                            dynamic_stats.evictions += 1;
                        }
                    }
                }
            } else if enable_dynamic_q2_half_cache && ram_store.q2_half_pool_capacity(layer) > 0 {
                // Dynamic `RamQ2Half`-only cache mode (without dynamic Full-2048 `Q2LayerPool`).
                let view = cold_batch.base2_view(cold_batch.slot_slice(item_idx));
                if let Some((_slot, evicted_opt)) =
                    ram_store.promote_q2_half_from_view(layer, eid, &view, residency)?
                {
                    dynamic_stats.q2_half_promotions += 1;
                    if evicted_opt.is_some() {
                        dynamic_stats.evictions += 1;
                    }
                }
            } else if enable_dynamic_sign1_cache {
                // Legacy Sign1-only cache mode without `.flact1`: extract Sign1 from Base-2b.
                if let Some(outcome) = ram_store.promote_sign1_from_cold_batch(
                    layer,
                    eid,
                    cold_batch,
                    item_idx,
                    residency,
                )? {
                    dynamic_stats.promotions += 1;
                    if outcome.evicted_eid.is_some() {
                        dynamic_stats.evictions += 1;
                    }
                    if outcome.zero_copy_swap {
                        dynamic_stats.zero_copy_swaps += 1;
                    } else {
                        dynamic_stats.base2_extractions += 1;
                    }
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn promote_ready_cold_items(
        &mut self,
        layer: usize,
        cold_batch: &ColdReadBatch,
    ) -> Result<(), String> {
        Self::promote_ready_items_inner(
            &self.residency,
            &self.ram_store,
            self.enable_dynamic_q2_cache,
            self.enable_dynamic_q2_half_cache,
            self.enable_dynamic_sign1_cache,
            &mut self.dynamic_stats,
            layer,
            cold_batch,
            &self.ready_idx_scratch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_and_promote_ready_cold_items<F>(
        &mut self,
        layer: usize,
        cold_batch: &ColdReadBatch,
        meta_for_item: F,
        deferred_out: Option<&mut SmallReadyVec>,
        keep_k: usize,
        nt: usize,
        p23_dirty: &mut bool,
        cpu_total_us: &mut u64,
    ) -> Result<(), String>
    where
        F: Fn(usize) -> DispatchedExpert,
    {
        let t_cpu = Instant::now();
        let tail_keep_k = self.config.effective_tail_keep_k(keep_k);
        let prim_eps = self.config.gate_skip_eps.max(0.0);
        let tail_eps = self.config.effective_tail_gate_skip_eps().max(0.0);
        let use_eps = prim_eps > 0.0 || tail_eps > 0.0;
        {
            let mut sign1_views: ScopedViewVec<'_, Sign1BatchItem<'_>, Sign1BatchItem<'static>> =
                ScopedViewVec::borrow(&mut self.view_scratch.pf_s1);
            let mut base2_views: ScopedViewVec<'_, P23BatchItem<'_>, P23BatchItem<'static>> =
                ScopedViewVec::borrow(&mut self.view_scratch.pf_q2);
            self.cold_base2_eps_scratch.clear();
            for &(item_idx, _eid) in &self.ready_idx_scratch {
                let meta = meta_for_item(item_idx);
                if cold_batch.item_is_sign1(item_idx) {
                    let view = cold_batch.sign1_view(cold_batch.slot_slice(item_idx));
                    sign1_views.push((view, meta.tok_mask, meta.per_tok_weight));
                } else {
                    let view = cold_batch.base2_view(cold_batch.slot_slice(item_idx));
                    let k_exp = if meta.is_primary { keep_k } else { tail_keep_k };
                    base2_views.push((view, None, meta.tok_mask, meta.per_tok_weight, k_exp));
                    if use_eps {
                        self.cold_base2_eps_scratch
                            .push(GateSkipSpec::from_dispatched(&meta, prim_eps, tail_eps));
                    }
                }
            }
            let can_fuse_fw = !base2_views.is_empty()
                && !sign1_views.is_empty()
                && tail_keep_k >= MOE_INTER
                && base2_views.iter().all(|e| e.4 >= e.0.inter);
            if can_fuse_fw {
                if accumulate_q2_and_sign1_full_width_into_partials(
                    &self.cpu_pool,
                    &mut self.scratch,
                    &base2_views,
                    if use_eps {
                        Some(&self.cold_base2_eps_scratch)
                    } else {
                        None
                    },
                    &sign1_views,
                    &[],
                    None,
                    &[],
                    &self.xq,
                    nt,
                    !*p23_dirty,
                ) {
                    *p23_dirty = true;
                }
            } else {
                if !base2_views.is_empty()
                    && accumulate_p23_into_partials_skip::<false>(
                        &self.cpu_pool,
                        &mut self.scratch,
                        &base2_views,
                        if use_eps {
                            Some(&self.cold_base2_eps_scratch)
                        } else {
                            None
                        },
                        &self.xq,
                        nt,
                        !*p23_dirty,
                    )
                {
                    *p23_dirty = true;
                }
                if !sign1_views.is_empty()
                    && accumulate_sign1_into_partials(
                        &self.cpu_pool,
                        &mut self.scratch,
                        &sign1_views,
                        &self.xq,
                        tail_keep_k,
                        nt,
                        !*p23_dirty,
                    )
                {
                    *p23_dirty = true;
                }
            }
        }

        // Dynamically promote completed cold misses into the layer's `RamQ2` (`.flact2`),
        // `RamQ2Half`, and/or `RamSign1` cache pools — or defer promotion to Layer `L+1`'s GPU
        // window when `deferred_out` is `Some`. (All borrows of `cold_batch.slot_slice` ended
        // above, so O(1) buffer swap is sound.)
        if let Some(deferred) = deferred_out {
            deferred.extend_from_slice(&self.ready_idx_scratch);
        } else {
            self.promote_ready_cold_items(layer, cold_batch)?;
        }
        *cpu_total_us += t_cpu.elapsed().as_micros() as u64;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn drain_and_compute_prefetched_batch(
        &mut self,
        reader: &NvmeColdReader,
        layer: usize,
        matched_pf: &mut MatchedPrefetch,
        first_batch: Option<&ColdReadBatch>,
        first_chunk: &[DispatchedExpert],
        rest_ssd_empty: bool,
        deferred_next_prefetch: &mut Option<NextPrefetchAction<'_>>,
        mut mpf_deferred_out: Option<&mut SmallReadyVec>,
        mut first_batch_deferred_out: Option<&mut SmallReadyVec>,
        keep_k: usize,
        nt: usize,
        p23_dirty: &mut bool,
        nvme_total_us: &mut u64,
        cpu_total_us: &mut u64,
    ) -> Result<(), String> {
        loop {
            if matched_pf.pending_indices.is_empty() {
                break;
            }
            // 1. Non-blocking poll on `matched_pf` first so already-finished prefetches run now.
            let n_mpf_ready = reader.try_drain_ready_subset(
                &matched_pf.batch,
                &mut matched_pf.pending_indices,
                &mut self.ready_idx_scratch,
            )?;
            if n_mpf_ready == 0 {
                // 2. `matched_pf` is still in flight — non-blockingly harvest any ready
                //    `first_batch` items so a fast `3 MiB` `first_batch` expert computes
                //    immediately instead of stalling behind a slower `6 MiB` `matched_pf` read!
                if let Some(fb) = first_batch {
                    let n_fb_ready =
                        reader.try_drain_ready_indices(fb, &mut self.ready_idx_scratch)?;
                    if n_fb_ready > 0 {
                        self.compute_and_promote_ready_cold_items(
                            layer,
                            fb,
                            |item_idx| first_chunk[item_idx],
                            first_batch_deferred_out.as_deref_mut(),
                            keep_k,
                            nt,
                            p23_dirty,
                            cpu_total_us,
                        )?;
                        self.ready_idx_scratch.clear();
                        continue;
                    }
                    // 3a. Both `matched_pf` and `first_batch` are still in flight on a concurrent
                    //     NVMe worker pool (`workers > 1`): if `first_batch` has fewer total
                    //     remaining bytes than `matched_pf` (e.g. a `3.18 MiB` `.flact1` vs a
                    //     `6.32 MiB` `.flact2`), drain `first_batch` ready items first to avoid
                    //     head-of-line blocking behind the slower `matched_pf` read!
                    if reader.workers.len() > 1 {
                        let fb_rem_bytes = fb.pending_bytes_all();
                        let mpf_rem_bytes = matched_pf
                            .batch
                            .pending_bytes_subset(&matched_pf.pending_indices);
                        if fb_rem_bytes > 0 && fb_rem_bytes < mpf_rem_bytes {
                            let t_wait = Instant::now();
                            let has_more =
                                reader.drain_ready_indices(fb, &mut self.ready_idx_scratch)?;
                            *nvme_total_us += t_wait.elapsed().as_micros() as u64;
                            if has_more {
                                self.compute_and_promote_ready_cold_items(
                                    layer,
                                    fb,
                                    |item_idx| first_chunk[item_idx],
                                    first_batch_deferred_out.as_deref_mut(),
                                    keep_k,
                                    nt,
                                    p23_dirty,
                                    cpu_total_us,
                                )?;
                                self.ready_idx_scratch.clear();
                            }
                            continue;
                        }
                    }
                }
                // 3b. Neither `matched_pf` nor `first_batch` has a ready item yet (or `matched_pf`
                //     is smaller / serialized `QD=1`) — block on `matched_pf`.
                let t_wait = Instant::now();
                let has_more = reader.drain_ready_subset(
                    &matched_pf.batch,
                    &mut matched_pf.pending_indices,
                    &mut self.ready_idx_scratch,
                )?;
                *nvme_total_us += t_wait.elapsed().as_micros() as u64;
                if !has_more {
                    break;
                }
            }
            // As soon as the final critical-path matched prefetch item completes (and no
            // uncompleted `first_batch` / `rest_ssd` wave remains), fire `next_layer` prefetch
            // BEFORE CPU compute on this final wave (+0.3-0.5 ms overlap!).
            if matched_pf.pending_indices.is_empty()
                && rest_ssd_empty
                && first_batch.is_none_or(ColdReadBatch::is_complete)
            {
                if let Some(pf_action) = *deferred_next_prefetch {
                    if !pf_action.targets_layer(layer)
                        && self.has_prefetch_headroom_for(pf_action.effective_slot_budget())
                    {
                        let _ = self.issue_next_prefetch(pf_action)?;
                        *deferred_next_prefetch = None;
                    }
                }
            }
            let slot_meta = &matched_pf.slot_meta;
            self.compute_and_promote_ready_cold_items(
                layer,
                &matched_pf.batch,
                |item_idx| slot_meta[item_idx].unwrap(),
                mpf_deferred_out.as_deref_mut(),
                keep_k,
                nt,
                p23_dirty,
                cpu_total_us,
            )?;
            self.ready_idx_scratch.clear();
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn drain_and_compute_cold_batch(
        &mut self,
        reader: &NvmeColdReader,
        layer: usize,
        chunk: &[DispatchedExpert],
        cold_batch: &ColdReadBatch,
        deferred_next_prefetch: &mut Option<NextPrefetchAction<'_>>,
        mut deferred_out: Option<&mut SmallReadyVec>,
        keep_k: usize,
        nt: usize,
        p23_dirty: &mut bool,
        nvme_total_us: &mut u64,
        cpu_total_us: &mut u64,
    ) -> Result<(), String> {
        loop {
            let t_wait = Instant::now();
            let has_more = reader.drain_ready_indices(cold_batch, &mut self.ready_idx_scratch)?;
            *nvme_total_us += t_wait.elapsed().as_micros() as u64;
            if !has_more {
                break;
            }
            // As soon as the final critical-path NVMe wave completes (`cold_batch.is_complete()`),
            // submit `next_layer` prefetch IMMEDIATELY BEFORE running CPU compute (+0.3-0.5 ms)!
            if cold_batch.is_complete() {
                if let Some(pf_action) = *deferred_next_prefetch {
                    if !pf_action.targets_layer(layer)
                        && self.has_prefetch_headroom_for(pf_action.effective_slot_budget())
                    {
                        let _ = self.issue_next_prefetch(pf_action)?;
                        *deferred_next_prefetch = None;
                    }
                }
            }
            self.compute_and_promote_ready_cold_items(
                layer,
                cold_batch,
                |item_idx| chunk[item_idx],
                deferred_out.as_deref_mut(),
                keep_k,
                nt,
                p23_dirty,
                cpu_total_us,
            )?;
            self.ready_idx_scratch.clear();
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_ram_list_into_partials(
        &mut self,
        layer: usize,
        ram_list: &[DispatchedExpert],
        ready_pf: Option<&MatchedPrefetch>,
        keep_k: usize,
        nt: usize,
        p23_dirty: &mut bool,
        q4_ran: &mut bool,
        y_rot_out: &mut [f32],
    ) -> Result<(), String> {
        let tail_keep_k = self.config.effective_tail_keep_k(keep_k);
        let prim_eps = self.config.gate_skip_eps.max(0.0);
        let tail_eps = self.config.effective_tail_gate_skip_eps().max(0.0);
        let use_eps = prim_eps > 0.0 || tail_eps > 0.0;
        let mut q4_batch: ScopedViewVec<'_, Q4BatchItem<'_>, Q4BatchItem<'static>> =
            ScopedViewVec::borrow(&mut self.view_scratch.q4_batch);
        let mut q3_batch: ScopedViewVec<'_, P23BatchItem<'_>, P23BatchItem<'static>> =
            ScopedViewVec::borrow(&mut self.view_scratch.q3_batch);
        let mut q2_batch: ScopedViewVec<'_, P23BatchItem<'_>, P23BatchItem<'static>> =
            ScopedViewVec::borrow(&mut self.view_scratch.q2_batch);
        self.ram_q2_eps_scratch.clear();
        self.ram_q2_pooled_meta_scratch.clear();
        self.ram_q2_half_meta_scratch.clear();
        self.ram_sign1_meta_scratch.clear();

        for exp in ram_list {
            if exp.tier == ExpertTier::RamSign1 {
                self.ram_sign1_meta_scratch
                    .push((exp.expert_id, exp.tok_mask, exp.per_tok_weight));
                continue;
            }
            if exp.tier == ExpertTier::RamQ2Half {
                self.ram_q2_half_meta_scratch
                    .push((exp.expert_id, exp.tok_mask, exp.per_tok_weight));
                continue;
            }
            let k_exp = if exp.is_primary { keep_k } else { tail_keep_k };
            let skip_exp = if use_eps {
                GateSkipSpec::from_dispatched(exp, prim_eps, tail_eps)
            } else {
                GateSkipSpec::default()
            };
            let Some(stored) = self.ram_store.get(layer, exp.expert_id) else {
                if exp.tier == ExpertTier::RamQ2 {
                    self.ram_q2_pooled_meta_scratch.push((
                        exp.expert_id,
                        exp.tok_mask,
                        exp.per_tok_weight,
                        k_exp,
                        skip_exp,
                    ));
                    continue;
                }
                return Err(format!(
                    "RAM expert (layer={layer}, exp={}) missing from CpuRamExpertStore",
                    exp.expert_id
                ));
            };
            match stored {
                CpuRamExpert::Q4(q4) => {
                    q4_batch.push((q4.as_ref(), exp.tok_mask, exp.per_tok_weight));
                }
                CpuRamExpert::Q3Owned { base2, lsb1 } => {
                    if exp.tier == ExpertTier::RamQ2 {
                        q2_batch.push((base2.view(), None, exp.tok_mask, exp.per_tok_weight, k_exp));
                        if use_eps {
                            self.ram_q2_eps_scratch.push(skip_exp);
                        }
                    } else {
                        q3_batch.push((
                            base2.view(),
                            Some(lsb1.view()),
                            exp.tok_mask,
                            exp.per_tok_weight,
                            k_exp,
                        ));
                    }
                }
                CpuRamExpert::Q2Owned { base2 } => {
                    q2_batch.push((base2.view(), None, exp.tok_mask, exp.per_tok_weight, k_exp));
                    if use_eps {
                        self.ram_q2_eps_scratch.push(skip_exp);
                    }
                }
                CpuRamExpert::FlactV2 {
                    layer: flact,
                    exp_id,
                    use_q3,
                } => {
                    let b2 = flact.expert_base2(*exp_id);
                    if *use_q3 && exp.tier != ExpertTier::RamQ2 {
                        if let Some(l1) = flact.expert_lsb1(*exp_id) {
                            q3_batch.push((b2, Some(l1), exp.tok_mask, exp.per_tok_weight, k_exp));
                        } else {
                            q2_batch.push((b2, None, exp.tok_mask, exp.per_tok_weight, k_exp));
                            if use_eps {
                                self.ram_q2_eps_scratch.push(skip_exp);
                            }
                        }
                    } else {
                        q2_batch.push((b2, None, exp.tok_mask, exp.per_tok_weight, k_exp));
                        if use_eps {
                            self.ram_q2_eps_scratch.push(skip_exp);
                        }
                    }
                }
            }
        }

        let batch = self.xq.batch;
        if !q4_batch.is_empty()
            && accumulate_q4_into_partials(
                &self.cpu_pool,
                &mut self.scratch,
                &q4_batch,
                &self.xq,
                keep_k,
                nt,
                true,
            )
        {
            y_rot_out[..batch * HIDDEN].fill(0.0);
            reduce_unpermute_q4(&mut self.scratch, nt, batch, y_rot_out);
            *q4_ran = true;
        }
        if !q3_batch.is_empty()
            && accumulate_p23_into_partials::<true>(
                &self.cpu_pool,
                &mut self.scratch,
                &q3_batch,
                &self.xq,
                nt,
                !*p23_dirty,
            )
        {
            *p23_dirty = true;
        }

        let has_ram_q2 = !q2_batch.is_empty() || !self.ram_q2_pooled_meta_scratch.is_empty();
        let has_ram_q2_half = !self.ram_q2_half_meta_scratch.is_empty();
        let has_ram_s1 = !self.ram_sign1_meta_scratch.is_empty();
        let has_ready_pf = ready_pf.is_some() && !self.ready_idx_scratch.is_empty();
        let all_fw = keep_k >= MOE_INTER && tail_keep_k >= MOE_INTER;

        // Single-barrier fused full-width path whenever ANY combination of
        // `RamQ2Full + RamQ2Half + RamSign1 + ReadyPrefetch` is active in full-width mode:
        // fuses all of them into ONE `CpuSpinPool` barrier (`RamQ2Half` passes `k_exp = view.inter`
        // and `GateSkipSpec::none()` so already Top-K pruned experts are NEVER double-pruned!).
        if all_fw && (has_ram_q2 || has_ram_q2_half || has_ram_s1 || has_ready_pf) {
            let q2_guard = if !self.ram_q2_pooled_meta_scratch.is_empty() {
                let pool_lk = self
                    .ram_store
                    .q2_pools
                    .get(layer)
                    .ok_or_else(|| format!("Q2 pool missing for layer {layer}"))?;
                Some(pool_lk.read().unwrap())
            } else {
                None
            };
            let q2_half_guard = if has_ram_q2_half {
                let pool_lk = self
                    .ram_store
                    .q2_half_pools
                    .get(layer)
                    .ok_or_else(|| format!("Q2Half pool missing for layer {layer}"))?;
                Some(pool_lk.read().unwrap())
            } else {
                None
            };
            let sign1_guard = if has_ram_s1 {
                let pool_lk = self
                    .ram_store
                    .sign1_pools
                    .get(layer)
                    .ok_or_else(|| format!("Sign1 pool missing for layer {layer}"))?;
                Some(pool_lk.read().unwrap())
            } else {
                None
            };

            let mut combined_q2: ScopedViewVec<'_, P23BatchItem<'_>, P23BatchItem<'static>> =
                ScopedViewVec::borrow(&mut self.view_scratch.combined_q2);
            let ram_q2_slice: &[P23BatchItem<'_>] =
                if q2_guard.is_some() || q2_half_guard.is_some() {
                    combined_q2.reserve(
                        q2_batch.len()
                            + self.ram_q2_pooled_meta_scratch.len()
                            + self.ram_q2_half_meta_scratch.len(),
                    );
                    combined_q2.extend(q2_batch.iter().copied());
                    if let Some(ref g) = q2_guard {
                        for &(eid, mask, wts, k_exp, skip_exp) in &self.ram_q2_pooled_meta_scratch
                        {
                            let view = g.get_view(eid).ok_or_else(|| {
                                format!(
                                    "RamQ2 expert (layer={layer}, exp={eid}) missing from Q2 pool"
                                )
                            })?;
                            combined_q2.push((view, None, mask, wts, k_exp));
                            if use_eps {
                                self.ram_q2_eps_scratch.push(skip_exp);
                            }
                        }
                    }
                    if let Some(ref g) = q2_half_guard {
                        for &(eid, mask, wts) in &self.ram_q2_half_meta_scratch {
                            let view = g.get_view(eid).ok_or_else(|| {
                                format!(
                                    "RamQ2Half expert (layer={layer}, exp={eid}) missing from Q2Half pool"
                                )
                            })?;
                            combined_q2.push((view, None, mask, wts, view.inter));
                            if use_eps {
                                self.ram_q2_eps_scratch.push(GateSkipSpec::none());
                            }
                        }
                    }
                    &combined_q2
                } else {
                    &q2_batch
                };

            let mut ram_s1_views: ScopedViewVec<'_, Sign1BatchItem<'_>, Sign1BatchItem<'static>> =
                ScopedViewVec::borrow(&mut self.view_scratch.ram_s1);
            if let Some(ref g) = sign1_guard {
                ram_s1_views.reserve(self.ram_sign1_meta_scratch.len());
                for &(eid, mask, wts) in &self.ram_sign1_meta_scratch {
                    let view = g.get_view(eid).ok_or_else(|| {
                        format!("RamSign1 expert (layer={layer}, exp={eid}) missing from Sign1 pool")
                    })?;
                    ram_s1_views.push((view, mask, wts));
                }
            }

            let mut pf_q2_views: ScopedViewVec<'_, P23BatchItem<'_>, P23BatchItem<'static>> =
                ScopedViewVec::borrow(&mut self.view_scratch.pf_q2);
            let mut pf_s1_views: ScopedViewVec<'_, Sign1BatchItem<'_>, Sign1BatchItem<'static>> =
                ScopedViewVec::borrow(&mut self.view_scratch.pf_s1);
            self.cold_base2_eps_scratch.clear();
            if let Some(mpf) = ready_pf {
                for &(item_idx, _eid) in &self.ready_idx_scratch {
                    let meta = mpf.slot_meta[item_idx].unwrap();
                    if mpf.batch.item_is_sign1(item_idx) {
                        let view = mpf.batch.sign1_view(mpf.batch.slot_slice(item_idx));
                        pf_s1_views.push((view, meta.tok_mask, meta.per_tok_weight));
                    } else {
                        let view = mpf.batch.base2_view(mpf.batch.slot_slice(item_idx));
                        let k_exp = if meta.is_primary { keep_k } else { tail_keep_k };
                        pf_q2_views.push((view, None, meta.tok_mask, meta.per_tok_weight, k_exp));
                        if use_eps {
                            self.cold_base2_eps_scratch
                                .push(GateSkipSpec::from_dispatched(&meta, prim_eps, tail_eps));
                        }
                    }
                }
            }

            if accumulate_q2_and_sign1_full_width_into_partials(
                &self.cpu_pool,
                &mut self.scratch,
                ram_q2_slice,
                if use_eps {
                    Some(&self.ram_q2_eps_scratch)
                } else {
                    None
                },
                &ram_s1_views,
                &pf_q2_views,
                if use_eps {
                    Some(&self.cold_base2_eps_scratch)
                } else {
                    None
                },
                &pf_s1_views,
                &self.xq,
                nt,
                !*p23_dirty,
            ) {
                *p23_dirty = true;
            }
            return Ok(());
        }

        if has_ram_q2 {
            if self.ram_q2_pooled_meta_scratch.is_empty() {
                if accumulate_p23_into_partials_skip::<false>(
                    &self.cpu_pool,
                    &mut self.scratch,
                    &q2_batch,
                    if use_eps {
                        Some(&self.ram_q2_eps_scratch)
                    } else {
                        None
                    },
                    &self.xq,
                    nt,
                    !*p23_dirty,
                ) {
                    *p23_dirty = true;
                }
            } else {
                let pool_lk = self
                    .ram_store
                    .q2_pools
                    .get(layer)
                    .ok_or_else(|| format!("Q2 pool missing for layer {layer}"))?;
                let q2_guard = pool_lk.read().unwrap();
                let mut combined_q2: ScopedViewVec<'_, P23BatchItem<'_>, P23BatchItem<'static>> =
                    ScopedViewVec::borrow(&mut self.view_scratch.combined_q2);
                combined_q2.reserve(q2_batch.len() + self.ram_q2_pooled_meta_scratch.len());
                combined_q2.extend(q2_batch.iter().copied());
                for &(eid, mask, wts, k_exp, skip_exp) in &self.ram_q2_pooled_meta_scratch {
                    let view = q2_guard.get_view(eid).ok_or_else(|| {
                        format!("RamQ2 expert (layer={layer}, exp={eid}) missing from Q2 pool")
                    })?;
                    combined_q2.push((view, None, mask, wts, k_exp));
                    if use_eps {
                        self.ram_q2_eps_scratch.push(skip_exp);
                    }
                }
                if accumulate_p23_into_partials_skip::<false>(
                    &self.cpu_pool,
                    &mut self.scratch,
                    &combined_q2,
                    if use_eps {
                        Some(&self.ram_q2_eps_scratch)
                    } else {
                        None
                    },
                    &self.xq,
                    nt,
                    !*p23_dirty,
                ) {
                    *p23_dirty = true;
                }
            }
        }
        if has_ram_q2_half {
            let pool_lk = self
                .ram_store
                .q2_half_pools
                .get(layer)
                .ok_or_else(|| format!("Q2Half pool missing for layer {layer}"))?;
            let q2_half_guard = pool_lk.read().unwrap();
            let mut q2_half_views: ScopedViewVec<'_, P23BatchItem<'_>, P23BatchItem<'static>> =
                ScopedViewVec::borrow(&mut self.view_scratch.combined_q2);
            q2_half_views.reserve(self.ram_q2_half_meta_scratch.len());
            for &(eid, mask, wts) in &self.ram_q2_half_meta_scratch {
                let view = q2_half_guard.get_view(eid).ok_or_else(|| {
                    format!("RamQ2Half expert (layer={layer}, exp={eid}) missing from Q2Half pool")
                })?;
                q2_half_views.push((view, None, mask, wts, view.inter));
            }
            // Every entry has `k_exp == view.inter`, so `all_full_width == true` (zero OOB panic,
            // zero double-pruning even when `keep_k < MOE_INTER`!).
            if accumulate_p23_into_partials_skip::<false>(
                &self.cpu_pool,
                &mut self.scratch,
                &q2_half_views,
                None,
                &self.xq,
                nt,
                !*p23_dirty,
            ) {
                *p23_dirty = true;
            }
        }
        if has_ram_s1 {
            let pool_lk = self
                .ram_store
                .sign1_pools
                .get(layer)
                .ok_or_else(|| format!("Sign1 pool missing for layer {layer}"))?;
            let sign1_guard = pool_lk.read().unwrap();
            let mut sign1_views: ScopedViewVec<'_, Sign1BatchItem<'_>, Sign1BatchItem<'static>> =
                ScopedViewVec::borrow(&mut self.view_scratch.ram_s1);
            sign1_views.reserve(self.ram_sign1_meta_scratch.len());
            for &(eid, mask, wts) in &self.ram_sign1_meta_scratch {
                let view = sign1_guard.get_view(eid).ok_or_else(|| {
                    format!("RamSign1 expert (layer={layer}, exp={eid}) missing from Sign1 pool")
                })?;
                sign1_views.push((view, mask, wts));
            }
            if accumulate_sign1_into_partials(
                &self.cpu_pool,
                &mut self.scratch,
                &sign1_views,
                &self.xq,
                tail_keep_k,
                nt,
                !*p23_dirty,
            ) {
                *p23_dirty = true;
            }
        }
        Ok(())
    }
}

// =========================================================================
// 5. Unit Tests
// =========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coding_profile::{optimize_coding_allocation, synthetic_coding_zipf_freqs};
    use flact_core::format_v2::{write_layer_v2, CompiledExpertV2};
    use flact_core::q23::{decode_row_q2_ref, decode_row_q3_ref, encode_row_prog23};
    use flact_core::q4::{decode_row_q4_ref, encode_row_q4};
    use flact_core::wht::Rng;
    use std::path::PathBuf;

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..a.len() {
            d += (a[i] as f64) * (b[i] as f64);
            na += (a[i] as f64) * (a[i] as f64);
            nb += (b[i] as f64) * (b[i] as f64);
        }
        if na == 0.0 || nb == 0.0 {
            0.0
        } else {
            d / (na.sqrt() * nb.sqrt())
        }
    }

    struct SyntheticExpertSet {
        base2: OwnedBase2Expert,
        lsb1: OwnedLsb1Expert,
        sign1: OwnedSign1Expert,
        q4: CpuQ4Expert,
        compiled: CompiledExpertV2,
    }

    /// Build a realistic 4096×2048 expert encoded in Q2, Q3, and Q4 from distinct synthetic
    /// Gaussian-rotated rows (repeating 12 distinct encoded patterns with per-neuron scale/imp
    /// jitter so all 2048 rows have unique scales and importance scores while keeping setup fast).
    fn build_synthetic_expert(seed: u64) -> SyntheticExpertSet {
        let mut rng = Rng::new(seed);
        let n_pat = 12usize;
        let mut row = vec![0.0f32; HIDDEN];
        let mut pats_p23 = Vec::with_capacity(n_pat);
        let mut pats_q4 = Vec::with_capacity(n_pat);

        for _ in 0..n_pat {
            for v in &mut row {
                *v = rng.next_normal() * 0.03;
            }
            let mut b2 = vec![0u8; HIDDEN / 4];
            let mut l1 = vec![0u8; HIDDEN / 8];
            let (sc2, sc3) = encode_row_prog23(&row, &mut b2, &mut l1);
            let mut q4 = vec![0u8; HIDDEN / 2];
            let sc4 = encode_row_q4(&row, &mut q4);
            pats_p23.push((sc2, sc3, b2, l1));
            pats_q4.push((sc4, q4));
        }

        let mut imp = vec![0.0f32; MOE_INTER];
        let mut gate_sc2 = vec![0.0f32; MOE_INTER];
        let mut up_sc2 = vec![0.0f32; MOE_INTER];
        let mut dn_sc2 = vec![0.0f32; MOE_INTER];
        let mut gate_sc3 = vec![0.0f32; MOE_INTER];
        let mut up_sc3 = vec![0.0f32; MOE_INTER];
        let mut dn_sc3 = vec![0.0f32; MOE_INTER];
        let mut gate_sc4 = vec![0.0f32; MOE_INTER];
        let mut up_sc4 = vec![0.0f32; MOE_INTER];
        let mut dn_sc4 = vec![0.0f32; MOE_INTER];

        let mut gate_b2 = vec![0u8; MOE_INTER * (HIDDEN / 4)];
        let mut up_b2 = vec![0u8; MOE_INTER * (HIDDEN / 4)];
        let mut dn_b2 = vec![0u8; MOE_INTER * (HIDDEN / 4)];
        let mut gate_l1 = vec![0u8; MOE_INTER * (HIDDEN / 8)];
        let mut up_l1 = vec![0u8; MOE_INTER * (HIDDEN / 8)];
        let mut dn_l1 = vec![0u8; MOE_INTER * (HIDDEN / 8)];
        let mut gate_q4 = vec![0u8; MOE_INTER * (HIDDEN / 2)];
        let mut up_q4 = vec![0u8; MOE_INTER * (HIDDEN / 2)];
        let mut dn_q4 = vec![0u8; MOE_INTER * (HIDDEN / 2)];

        for j in 0..MOE_INTER {
            let p_g = (j * 5 + 1) % n_pat;
            let p_u = (j * 7 + 3) % n_pat;
            let p_d = (j * 11 + 5) % n_pat;
            let jit = 0.75 + 0.5 * ((j as f32) / (MOE_INTER as f32));
            imp[j] = 0.5 + 1.5 * (((j * 37 + (seed as usize)) % 997) as f32 / 997.0);

            gate_sc2[j] = pats_p23[p_g].0 * jit;
            up_sc2[j] = pats_p23[p_u].0 * jit;
            dn_sc2[j] = pats_p23[p_d].0 * jit;
            gate_sc3[j] = pats_p23[p_g].1 * jit;
            up_sc3[j] = pats_p23[p_u].1 * jit;
            dn_sc3[j] = pats_p23[p_d].1 * jit;
            gate_sc4[j] = pats_q4[p_g].0 * jit;
            up_sc4[j] = pats_q4[p_u].0 * jit;
            dn_sc4[j] = pats_q4[p_d].0 * jit;

            gate_b2[j * 1024..(j + 1) * 1024].copy_from_slice(&pats_p23[p_g].2);
            up_b2[j * 1024..(j + 1) * 1024].copy_from_slice(&pats_p23[p_u].2);
            dn_b2[j * 1024..(j + 1) * 1024].copy_from_slice(&pats_p23[p_d].2);

            gate_l1[j * 512..(j + 1) * 512].copy_from_slice(&pats_p23[p_g].3);
            up_l1[j * 512..(j + 1) * 512].copy_from_slice(&pats_p23[p_u].3);
            dn_l1[j * 512..(j + 1) * 512].copy_from_slice(&pats_p23[p_d].3);

            gate_q4[j * 2048..(j + 1) * 2048].copy_from_slice(&pats_q4[p_g].1);
            up_q4[j * 2048..(j + 1) * 2048].copy_from_slice(&pats_q4[p_u].1);
            dn_q4[j * 2048..(j + 1) * 2048].copy_from_slice(&pats_q4[p_d].1);
        }

        let base2 = OwnedBase2Expert::from_raw_parts(
            &imp, &gate_sc2, &up_sc2, &dn_sc2, &gate_b2, &up_b2, &dn_b2,
        )
        .unwrap();
        let lsb1 = OwnedLsb1Expert::from_raw_parts(
            &gate_sc3, &up_sc3, &dn_sc3, &gate_l1, &up_l1, &dn_l1,
        )
        .unwrap();
        let q4 = CpuQ4Expert::from_raw_parts(
            &imp, &gate_sc4, &up_sc4, &dn_sc4, &gate_q4, &up_q4, &dn_q4,
        )
        .unwrap();
        let compiled = CompiledExpertV2 {
            imp,
            gate_sc2,
            up_sc2,
            dn_sc2,
            gate_base2: gate_b2,
            up_base2: up_b2,
            dn_base2: dn_b2,
            gate_sc3,
            up_sc3,
            dn_sc3,
            gate_lsb1: gate_l1,
            up_lsb1: up_l1,
            dn_lsb1: dn_l1,
        };
        let sign1 = extract_sign1_from_base2(&base2.view()).unwrap();
        SyntheticExpertSet {
            base2,
            lsb1,
            sign1,
            q4,
            compiled,
        }
    }

    fn quantize_random_inputs(seed: u64, batch: usize) -> (Vec<[i8; HIDDEN]>, Vec<f32>, Vec<[f32; HIDDEN]>) {
        let mut rng = Rng::new(seed);
        let mut x_i8 = Vec::with_capacity(batch);
        let mut inv_sc = Vec::with_capacity(batch);
        let mut x_deq = Vec::with_capacity(batch);
        for _ in 0..batch {
            let mut raw = [0.0f32; HIDDEN];
            let mut max_abs = 0.0f32;
            for v in &mut raw {
                *v = rng.next_normal();
                max_abs = max_abs.max(v.abs());
            }
            let sc = 127.0 / max_abs.max(1e-12);
            let isc = 1.0 / sc;
            let mut q = [0i8; HIDDEN];
            let mut deq = [0.0f32; HIDDEN];
            for i in 0..HIDDEN {
                q[i] = (raw[i] * sc).round().clamp(-127.0, 127.0) as i8;
                deq[i] = (q[i] as f32) * isc;
            }
            x_i8.push(q);
            inv_sc.push(isc);
            x_deq.push(deq);
        }
        (x_i8, inv_sc, x_deq)
    }

    /// Exact scalar reference using `decode_row_sign1_ref`, `flact_core::q23::decode_row_{q2,q3}_ref`,
    /// and `flact_core::q4::decode_row_q4_ref`, with official `swiglu_limit = 10.0` clamping.
    fn eval_ref_masked(
        kind: u8, // 1 = Sign1, 2 = Q2, 3 = Q3, 4 = Q4
        exp: &SyntheticExpertSet,
        x_deq: &[[f32; HIDDEN]],
        tok_mask: u8,
        weights: [f32; MAX_BATCH],
        keep_k: usize,
        y_out: &mut [f32],
    ) {
        let batch = x_deq.len();
        let (tok_list, nt) = decode_tok_mask(tok_mask, batch);
        if nt == 0 {
            return;
        }
        let toks = &tok_list[..nt];
        let b2 = exp.base2.view();
        let l1 = exp.lsb1.view();
        let s1 = exp.sign1.view();
        let mut dec = vec![0.0f32; HIDDEN];
        let mut gate_silu = vec![[0.0f32; MAX_BATCH]; MOE_INTER];

        for j in 0..MOE_INTER {
            match kind {
                1 => decode_row_sign1_ref(
                    &s1.gate_sign1()[j * SIGN1_ROW_BYTES..(j + 1) * SIGN1_ROW_BYTES],
                    s1.gate_sc1()[j],
                    &mut dec,
                ),
                2 => decode_row_q2_ref(
                    &b2.gate_base2()[j * 1024..(j + 1) * 1024],
                    b2.gate_sc2()[j],
                    &mut dec,
                ),
                3 => decode_row_q3_ref(
                    &b2.gate_base2()[j * 1024..(j + 1) * 1024],
                    &l1.gate_lsb1()[j * 512..(j + 1) * 512],
                    l1.gate_sc3()[j],
                    &mut dec,
                ),
                _ => decode_row_q4_ref(
                    &exp.q4.gate_q4()[j * 2048..(j + 1) * 2048],
                    exp.q4.gate_sc()[j],
                    &mut dec,
                ),
            }
            for &t in toks {
                let mut dot = 0.0f32;
                for i in 0..HIDDEN {
                    dot += dec[i] * x_deq[t][i];
                }
                gate_silu[j][t] = silu_clamped(dot);
            }
        }

        // Exact independent per-token Top-k selection (zero cross-token contamination!).
        let k = keep_k.min(MOE_INTER);
        let imp_sl = match kind {
            1 => s1.imp(),
            4 => exp.q4.imp(),
            _ => b2.imp(),
        };
        let mut tok_mask_per_j = vec![0u8; MOE_INTER];
        if k < MOE_INTER {
            let mut scores = vec![(0.0f32, 0usize); MOE_INTER];
            for (st, &t) in toks.iter().enumerate() {
                for j in 0..MOE_INTER {
                    scores[j] = (gate_silu[j][t].abs() * imp_sl[j], j);
                }
                scores.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
                let bit = 1u8 << st;
                for &(_, j) in &scores[..k] {
                    tok_mask_per_j[j] |= bit;
                }
            }
        } else {
            let full = ((1u16 << toks.len()) - 1) as u8;
            tok_mask_per_j.fill(full);
        }

        let mut dec_up = vec![0.0f32; HIDDEN];
        let mut dec_dn = vec![0.0f32; HIDDEN];
        for j in 0..MOE_INTER {
            let m = tok_mask_per_j[j];
            if m == 0 {
                continue;
            }
            match kind {
                1 => {
                    let (us, ds) = s1.neuron_sign1(j);
                    decode_row_sign1_ref(us, s1.up_sc1()[j], &mut dec_up);
                    decode_row_sign1_ref(ds, s1.dn_sc1()[j], &mut dec_dn);
                }
                2 => {
                    let (ub, db) = b2.neuron_base2(j);
                    decode_row_q2_ref(ub, b2.up_sc2()[j], &mut dec_up);
                    decode_row_q2_ref(db, b2.dn_sc2()[j], &mut dec_dn);
                }
                3 => {
                    let (ub, db) = b2.neuron_base2(j);
                    let (ul, dl) = l1.neuron_lsb1(j);
                    decode_row_q3_ref(ub, ul, l1.up_sc3()[j], &mut dec_up);
                    decode_row_q3_ref(db, dl, l1.dn_sc3()[j], &mut dec_dn);
                }
                _ => {
                    let (uq, dq) = exp.q4.neuron_q4(j);
                    decode_row_q4_ref(uq, exp.q4.up_sc()[j], &mut dec_up);
                    decode_row_q4_ref(dq, exp.q4.dn_sc()[j], &mut dec_dn);
                }
            }
            for (st, &t) in toks.iter().enumerate() {
                if (m & (1u8 << st)) == 0 {
                    continue;
                }
                let mut udot = 0.0f32;
                for i in 0..HIDDEN {
                    udot += dec_up[i] * x_deq[t][i];
                }
                let cf = gate_silu[j][t] * clamp_up(udot) * weights[t];
                let dst = &mut y_out[t * HIDDEN..(t + 1) * HIDDEN];
                for i in 0..HIDDEN {
                    dst[i] += cf * dec_dn[i];
                }
            }
        }
    }

    struct TempFileGuard(PathBuf);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn test_b1_and_b4_masked_q2_q3_q4_matches_reference() {
        // Verify official GLM-5.3-Flash `swiglu_limit = 10.0`:
        // `gate = min(g, 10.0); silu(gate) * clamp(up, -10.0, 10.0)`
        let expected_10 = 10.0f32 / (1.0 + (-10.0f32).exp());
        assert!((silu_clamped(50.0) - expected_10).abs() < 1e-6);
        assert_eq!(silu_clamped(50.0), silu_clamped(10.0));
        assert!(silu_clamped(-50.0).abs() < 1e-6);
        assert!((silu_clamped(0.0) - 0.0).abs() < 1e-6);
        assert_eq!(clamp_up(50.0), SWIGLU_LIMIT);
        assert_eq!(clamp_up(-50.0), -SWIGLU_LIMIT);
        assert_eq!(clamp_up(3.25), 3.25);

        let exp = build_synthetic_expert(0x1337_C0DE);
        let pool = CpuSpinPool::new(4);
        let mut scratch = CpuScratch::new();
        let keep_k = DEFAULT_KEEP_K; // 717 (2D-35%)

        // 1. B = 1 verification across Q2, Q3, Q4
        let (x1_i8, x1_sc, x1_deq) = quantize_random_inputs(0xB100_0001, 1);
        let xq1 = QuantInputBatch::from_canonical_i8_boxed(&x1_i8, &x1_sc);
        let mut w1 = [0.0f32; MAX_BATCH];
        w1[0] = 0.65;

        for kind in [2u8, 3, 4] {
            let mut y_got = vec![0.0f32; HIDDEN];
            let mut y_ref = vec![0.0f32; HIDDEN];
            match kind {
                2 => run_q2_cpu_masked_add(
                    &pool,
                    &mut scratch,
                    &[(exp.base2.view(), 0b0001, w1)],
                    &xq1,
                    keep_k,
                    4,
                    &mut y_got,
                ),
                3 => run_q3_cpu_masked_add(
                    &pool,
                    &mut scratch,
                    &[(exp.base2.view(), exp.lsb1.view(), 0b0001, w1)],
                    &xq1,
                    keep_k,
                    4,
                    &mut y_got,
                ),
                _ => run_q4_cpu_masked_add(
                    &pool,
                    &mut scratch,
                    &[(&exp.q4, 0b0001, w1)],
                    &xq1,
                    keep_k,
                    4,
                    &mut y_got,
                ),
            }
            eval_ref_masked(kind, &exp, &x1_deq, 0b0001, w1, keep_k, &mut y_ref);
            let cos = cosine(&y_got, &y_ref);
            assert!(
                cos > 0.9999,
                "B=1 Q{kind} cosine too low: {cos:.7}"
            );
        }

        // 2. B = 4 verification with partial & full masks (0b0101, 0b1010, 0b1111) and distinct per-token weights
        let (x4_i8, x4_sc, x4_deq) = quantize_random_inputs(0xB400_0004, 4);
        let xq4 = QuantInputBatch::from_canonical_i8_boxed(&x4_i8, &x4_sc);
        let weights4 = [0.42f32, 0.73, 0.29, 0.91, 0.0, 0.0, 0.0, 0.0];

        for &mask in &[0b0101u8, 0b1010u8, 0b1111u8] {
            for kind in [2u8, 3, 4] {
                let mut y_got = vec![0.0f32; 4 * HIDDEN];
                let mut y_ref = vec![0.0f32; 4 * HIDDEN];
                match kind {
                    2 => run_q2_cpu_masked_add(
                        &pool,
                        &mut scratch,
                        &[(exp.base2.view(), mask, weights4)],
                        &xq4,
                        keep_k,
                        4,
                        &mut y_got,
                    ),
                    3 => run_q3_cpu_masked_add(
                        &pool,
                        &mut scratch,
                        &[(exp.base2.view(), exp.lsb1.view(), mask, weights4)],
                        &xq4,
                        keep_k,
                        4,
                        &mut y_got,
                    ),
                    _ => run_q4_cpu_masked_add(
                        &pool,
                        &mut scratch,
                        &[(&exp.q4, mask, weights4)],
                        &xq4,
                        keep_k,
                        4,
                        &mut y_got,
                    ),
                }
                eval_ref_masked(kind, &exp, &x4_deq, mask, weights4, keep_k, &mut y_ref);

                for t in 0..4 {
                    let got_t = &y_got[t * HIDDEN..(t + 1) * HIDDEN];
                    let ref_t = &y_ref[t * HIDDEN..(t + 1) * HIDDEN];
                    if (mask & (1u8 << t)) != 0 {
                        let cos = cosine(got_t, ref_t);
                        assert!(
                            cos > 0.9999,
                            "B=4 Q{kind} mask=0b{mask:04b} tok={t} cosine too low: {cos:.7}"
                        );
                    } else {
                        assert!(
                            got_t.iter().all(|&v| v == 0.0),
                            "inactive tok={t} for mask=0b{mask:04b} Q{kind} must remain strictly zero"
                        );
                    }
                }
            }
        }

        // 3. B = 8 verification exercising 8-bit `tok_mask` and chunking `> 4` tokens across Q2, Q3, Q4!
        let (x8_i8, x8_sc, x8_deq) = quantize_random_inputs(0xB800_0008, 8);
        let xq8 = QuantInputBatch::from_canonical_i8_boxed(&x8_i8, &x8_sc);
        let weights8 = [0.35f32, 0.62, 0.19, 0.84, 0.51, 0.77, 0.28, 0.93];
        for &mask in &[0b1010_0101u8, 0b1111_1111u8] {
            for kind in [2u8, 3, 4] {
                let mut y_got = vec![0.0f32; 8 * HIDDEN];
                let mut y_ref = vec![0.0f32; 8 * HIDDEN];
                match kind {
                    2 => run_q2_cpu_masked_add(
                        &pool,
                        &mut scratch,
                        &[(exp.base2.view(), mask, weights8)],
                        &xq8,
                        256,
                        4,
                        &mut y_got,
                    ),
                    3 => run_q3_cpu_masked_add(
                        &pool,
                        &mut scratch,
                        &[(exp.base2.view(), exp.lsb1.view(), mask, weights8)],
                        &xq8,
                        256,
                        4,
                        &mut y_got,
                    ),
                    _ => run_q4_cpu_masked_add(
                        &pool,
                        &mut scratch,
                        &[(&exp.q4, mask, weights8)],
                        &xq8,
                        256,
                        4,
                        &mut y_got,
                    ),
                }
                eval_ref_masked(kind, &exp, &x8_deq, mask, weights8, 256, &mut y_ref);
                for t in 0..8 {
                    let got_t = &y_got[t * HIDDEN..(t + 1) * HIDDEN];
                    let ref_t = &y_ref[t * HIDDEN..(t + 1) * HIDDEN];
                    if (mask & (1u8 << t)) != 0 {
                        let cos = cosine(got_t, ref_t);
                        assert!(
                            cos > 0.9999,
                            "B=8 Q{kind} mask=0b{mask:08b} tok={t} cosine too low: {cos:.7}"
                        );
                    } else {
                        assert!(
                            got_t.iter().all(|&v| v == 0.0),
                            "inactive tok={t} for mask=0b{mask:08b} Q{kind} must remain zero"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_residency_table_lfu_and_fast_query() {
        let freqs = synthetic_coding_zipf_freqs(NUM_EXPERTS, 0.85);
        let summary = optimize_coding_allocation("coding_32gb", &freqs, NUM_MOE_LAYERS, 3.5, 26.5, 76);

        // Custom hotmap for layer 0: reverse order so expert 287 is hottest and 0 is coldest.
        let mut hotmap = Vec::with_capacity(NUM_MOE_LAYERS);
        for l in 0..NUM_MOE_LAYERS {
            let mut order: Vec<usize> = (0..NUM_EXPERTS).collect();
            if l == 0 {
                order.reverse();
            }
            hotmap.push(order);
        }

        let res = ModelResidency::from_allocation(NUM_MOE_LAYERS, NUM_EXPERTS, &summary, Some(&hotmap));
        assert_eq!(res.num_layers(), NUM_MOE_LAYERS);
        assert_eq!(res.num_experts(), NUM_EXPERTS);

        // Check exact tier counts on layer 0
        let counts = res.layer(0).unwrap().tier_counts();
        assert_eq!(counts[0], summary.vram_q4_per_layer);
        assert_eq!(counts[1], summary.ram_q4_per_layer);
        assert_eq!(counts[2], summary.ram_q3_per_layer);
        assert_eq!(counts[3], summary.ram_q2_per_layer);
        assert_eq!(counts[4], summary.ssd_q2_per_layer);

        // On layer 0, expert 287 is hottest -> VramQ4 (fast resident), expert 0 is coldest -> SsdQ2!
        assert_eq!(res.tier(0, 287), ExpertTier::VramQ4);
        assert!(res.is_fast_resident(0, 287));
        assert_eq!(res.tier(0, 0), ExpertTier::SsdQ2);
        assert!(!res.is_fast_resident(0, 0));
        // Out-of-bounds lookup is safe and returns false.
        assert!(!res.is_fast_resident(99, 0));
        assert!(!res.is_fast_resident(0, 999));

        // On layer 1 (ascending order), expert 0 is hottest -> VramQ4, expert 287 -> SsdQ2.
        assert_eq!(res.tier(1, 0), ExpertTier::VramQ4);
        assert!(res.is_fast_resident(1, 0));
        assert_eq!(res.tier(1, 287), ExpertTier::SsdQ2);
        assert!(!res.is_fast_resident(1, 287));

        // Record LFU/LRU activations: expert 42 hit 5 times, expert 17 hit 3 times, expert 99 hit 3 times later.
        for _ in 0..5 {
            res.record_activation(0, 42);
        }
        for _ in 0..3 {
            res.record_activation(0, 17);
        }
        for _ in 0..3 {
            res.record_activation(0, 99);
        }

        let exported = res.export_hotmap();
        assert_eq!(exported.len(), NUM_MOE_LAYERS);
        assert_eq!(exported[0][42], 5);
        assert_eq!(exported[0][17], 3);
        assert_eq!(exported[0][99], 3);
        assert_eq!(exported[0][1], 0);

        // LFU ranking breaks tie (3 vs 3) by LRU recency (99 was touched after 17)!
        let ranked = res.ranked_experts(0);
        assert_eq!(ranked[0], 42);
        assert_eq!(ranked[1], 99);
        assert_eq!(ranked[2], 17);

        // Rebuilding residency from exported hotmap promotes expert 42 to VramQ4!
        let rebuilt = ModelResidency::from_hotmap_counts(&summary, &exported);
        assert_eq!(rebuilt.tier(0, 42), ExpertTier::VramQ4);
        assert!(rebuilt.is_fast_resident(0, 42));
    }

    #[test]
    fn test_dispatcher_3way_dedup_and_fast_cap() {
        // Build 8 distinct experts:
        //   0, 1 -> VramQ4 (served by GPU callback)
        //   2    -> RamQ4  (CPU RAM Q4)
        //   3    -> RamQ3  (CPU RAM Q3)
        //   4    -> RamQ2  (CPU RAM Q2)
        //   5, 6, 7 -> SsdQ2 (read from real .flact2 file via NvmeColdReader!)
        let n_exp = 8usize;
        let experts: Vec<SyntheticExpertSet> = (0..n_exp)
            .map(|e| build_synthetic_expert(0x5500_0000 + (e as u64) * 101))
            .collect();

        // Write a real `.flact2` file to temp dir and register it with NvmeColdReader.
        let tmp_path = std::env::temp_dir().join(format!(
            "flact_tier_dispatcher_test_{}_{}.flact2",
            std::process::id(),
            0xA1B2u32
        ));
        let _cleanup = TempFileGuard(tmp_path.clone());
        let compiled_list: Vec<CompiledExpertV2> = experts
            .iter()
            .map(|e| CompiledExpertV2 {
                imp: e.compiled.imp.clone(),
                gate_sc2: e.compiled.gate_sc2.clone(),
                up_sc2: e.compiled.up_sc2.clone(),
                dn_sc2: e.compiled.dn_sc2.clone(),
                gate_base2: e.compiled.gate_base2.clone(),
                up_base2: e.compiled.up_base2.clone(),
                dn_base2: e.compiled.dn_base2.clone(),
                gate_sc3: e.compiled.gate_sc3.clone(),
                up_sc3: e.compiled.up_sc3.clone(),
                dn_sc3: e.compiled.dn_sc3.clone(),
                gate_lsb1: e.compiled.gate_lsb1.clone(),
                up_lsb1: e.compiled.up_lsb1.clone(),
                dn_lsb1: e.compiled.dn_lsb1.clone(),
            })
            .collect();
        let router_w = vec![0.0f32; n_exp * HIDDEN];
        let router_b = vec![0.0f32; n_exp];
        let hdr = write_layer_v2(
            &tmp_path,
            0,
            HIDDEN as u32,
            MOE_INTER as u32,
            4,
            1234,
            5678,
            &router_w,
            &router_b,
            &compiled_list,
        )
        .expect("write temp .flact2");
        assert_eq!(hdr.base2_stride as usize, BASE2_EXPERT_BYTES);
        assert_eq!(hdr.lsb1_stride as usize, LSB1_EXPERT_BYTES);

        // Configure residency table
        let mut residency = ModelResidency::new_uniform(1, n_exp, ExpertTier::SsdQ2);
        residency.set_tier(0, 0, ExpertTier::VramQ4, 0);
        residency.set_tier(0, 1, ExpertTier::VramQ4, 1);
        residency.set_tier(0, 2, ExpertTier::RamQ4, 0);
        residency.set_tier(0, 3, ExpertTier::RamQ3, 0);
        residency.set_tier(0, 4, ExpertTier::RamQ2, 0);
        let residency = Arc::new(residency);

        // Populate CPU RAM store for experts 2 (Q4), 3 (Q3), 4 (Q2)
        let mut ram_store = CpuRamExpertStore::new(1, n_exp);
        ram_store.insert_q4(
            0,
            2,
            Arc::new(CpuQ4Expert::from_blob(experts[2].q4.as_bytes()).unwrap()),
        );
        ram_store.insert_q3(
            0,
            3,
            Arc::new(OwnedBase2Expert::from_view(experts[3].base2.view()).unwrap()),
            Arc::new(OwnedLsb1Expert::from_view(experts[3].lsb1.view()).unwrap()),
        );
        ram_store.insert_q2(
            0,
            4,
            Arc::new(OwnedBase2Expert::from_view(experts[4].base2.view()).unwrap()),
        );
        let ram_store = Arc::new(ram_store);

        // Open real NvmeColdReader (QD=4, 8 bounce slots)
        let mut nvme_reader = NvmeColdReader::new(4, 8).expect("nvme reader");
        nvme_reader
            .register_layer_file(0, &tmp_path)
            .expect("register layer 0");
        let nvme_reader = Arc::new(nvme_reader);

        let cpu_pool = Arc::new(CpuSpinPool::new(4));
        let keep_k = 256usize;
        let mut dispatcher = TierDispatcher::new(
            Arc::clone(&residency),
            Arc::clone(&ram_store),
            Some(Arc::clone(&nvme_reader)),
            Arc::clone(&cpu_pool),
            DispatcherConfig::default()
                .with_keep_k(keep_k)
                .with_cpu_threads(4)
                .with_max_ssd_misses(None),
        );

        // 4 tokens with overlapping experts across all 3 tiers!
        // Each token's weights sum to 2.5 (GLM-5.3-Flash routed_scaling_factor).
        let routed: [Vec<(usize, f32)>; 4] = [
            vec![(0, 0.9), (2, 0.7), (5, 0.6), (6, 0.3)], // tok 0: VRAM 0, RAM-Q4 2, SSD 5,6
            vec![(0, 0.8), (3, 0.7), (5, 0.6), (7, 0.4)], // tok 1: VRAM 0, RAM-Q3 3, SSD 5,7
            vec![(1, 1.0), (2, 0.5), (4, 0.6), (6, 0.4)], // tok 2: VRAM 1, RAM-Q4 2, RAM-Q2 4, SSD 6
            vec![(1, 0.7), (3, 0.8), (4, 0.7), (7, 0.3)], // tok 3: VRAM 1, RAM-Q3 3, RAM-Q2 4, SSD 7
        ];

        // Verify strict partition deduplication:
        // Unique experts: VRAM={0(mask 0b0011), 1(mask 0b1100)}, RAM={2(0b0101), 3(0b1010), 4(0b1100)},
        // SSD={5(0b0011, w=1.2), 6(0b0101, w=0.7), 7(0b1010, w=0.7)}!
        let part_strict = dispatcher.partition_batch(0, &routed);
        assert_eq!(part_strict.vram_list.len(), 2);
        assert_eq!(part_strict.ram_list.len(), 3);
        assert_eq!(part_strict.ssd_list.len(), 3);
        assert_eq!(part_strict.ssd_dropped, 0);
        let e0 = part_strict.vram_list.iter().find(|e| e.expert_id == 0).unwrap();
        assert_eq!(e0.tok_mask, 0b0011);
        assert!((e0.per_tok_weight[0] - 0.9).abs() < 1e-6);
        assert!((e0.per_tok_weight[1] - 0.8).abs() < 1e-6);
        assert_eq!(e0.per_tok_weight[2], 0.0);

        let (x_i8, x_sc, x_deq) = quantize_random_inputs(0xD15A_0004, 4);

        // --- Test A: Strict mode (`max_ssd_misses = None`) ---
        let mut y_strict = vec![0.0f32; 4 * HIDDEN];
        let experts_for_gpu = &experts;
        let x_deq_for_gpu = &x_deq;
        let stats_strict = dispatcher
            .dispatch_layer(
                0,
                &x_i8,
                &x_sc,
                &routed,
                |vram_exps| {
                    let mut out = vec![0.0f32; 4 * HIDDEN];
                    for e in vram_exps {
                        eval_ref_masked(
                            4,
                            &experts_for_gpu[e.expert_id],
                            x_deq_for_gpu,
                            e.tok_mask,
                            e.per_tok_weight,
                            keep_k,
                            &mut out,
                        );
                    }
                    out
                },
                &mut y_strict,
            )
            .expect("strict dispatch");

        assert_eq!(stats_strict.vram_hits, 2);
        assert_eq!(stats_strict.ram_hits, 3);
        assert_eq!(stats_strict.ssd_misses, 3);
        assert_eq!(stats_strict.ssd_dropped, 0);

        // Sequential ground-truth sum across all 8 unique experts at their exact tier precisions!
        let mut y_ref_strict = vec![0.0f32; 4 * HIDDEN];
        for list in [&part_strict.vram_list, &part_strict.ram_list, &part_strict.ssd_list] {
            for e in list {
                let kind = match e.tier {
                    ExpertTier::VramQ4 | ExpertTier::RamQ4 => 4,
                    ExpertTier::RamQ3 => 3,
                    ExpertTier::VramQ2 | ExpertTier::RamQ2 | ExpertTier::RamQ2Half | ExpertTier::SsdQ2 => 2,
                    ExpertTier::RamSign1 => 1,
                };
                eval_ref_masked(
                    kind,
                    &experts[e.expert_id],
                    &x_deq,
                    e.tok_mask,
                    e.per_tok_weight,
                    keep_k,
                    &mut y_ref_strict,
                );
            }
        }
        for t in 0..4 {
            let cos = cosine(
                &y_strict[t * HIDDEN..(t + 1) * HIDDEN],
                &y_ref_strict[t * HIDDEN..(t + 1) * HIDDEN],
            );
            assert!(
                cos > 0.9999,
                "strict 3-way dispatch tok={t} cosine mismatch: {cos:.7}"
            );
        }

        // --- Test B: `--fast` cap (`max_ssd_misses = Some(1)`) + weight renormalization ---
        dispatcher.set_config(dispatcher.config().with_max_ssd_misses(Some(1)));
        let part_fast = dispatcher.partition_batch(0, &routed);
        assert_eq!(part_fast.vram_list.len(), 2);
        assert_eq!(part_fast.ram_list.len(), 3);
        assert_eq!(part_fast.ssd_list.len(), 1);
        assert_eq!(part_fast.ssd_dropped, 2);
        // Expert 5 has total weight 1.2 (vs 0.7 for 6 and 7), so expert 5 MUST be the one kept!
        assert_eq!(part_fast.ssd_list[0].expert_id, 5);

        // Verify RMS-preserving `sqrt(orig_sum / kept_sum)` renormalization for all 4 tokens!
        // Kept weights before renorm: tok 0 = 2.2 (dropped 6:0.3), tok 1 = 2.1 (dropped 7:0.4),
        // tok 2 = 2.1 (dropped 6:0.4), tok 3 = 2.2 (dropped 7:0.3).
        let expected_kept = [2.2f32, 2.1, 2.1, 2.2];
        for t in 0..4 {
            let expected_scale = (2.5f32 / expected_kept[t]).sqrt();
            assert!(
                (part_fast.vram_renorm[t] - expected_scale).abs() < 1e-5,
                "tok {t} vram_renorm expected sqrt(ratio)={expected_scale}, got {}",
                part_fast.vram_renorm[t]
            );
            let mut sum_t = 0.0f32;
            for list in [&part_fast.vram_list, &part_fast.ram_list, &part_fast.ssd_list] {
                for e in list {
                    if (e.tok_mask & (1u8 << t)) != 0 {
                        sum_t += e.per_tok_weight[t];
                    }
                }
            }
            let expected_sum = (2.5f32 * expected_kept[t]).sqrt();
            assert!(
                (sum_t - expected_sum).abs() < 1e-5,
                "tok {t} RMS-renormalized weight sum expected {expected_sum}, got {sum_t}"
            );
        }

        let mut y_fast = vec![0.0f32; 4 * HIDDEN];
        let stats_fast = dispatcher
            .dispatch_layer(
                0,
                &x_i8,
                &x_sc,
                &routed,
                |vram_exps| {
                    let mut out = vec![0.0f32; 4 * HIDDEN];
                    for e in vram_exps {
                        eval_ref_masked(
                            4,
                            &experts_for_gpu[e.expert_id],
                            x_deq_for_gpu,
                            e.tok_mask,
                            e.per_tok_weight,
                            keep_k,
                            &mut out,
                        );
                    }
                    out
                },
                &mut y_fast,
            )
            .expect("fast dispatch");

        assert_eq!(stats_fast.vram_hits, 2);
        assert_eq!(stats_fast.ram_hits, 3);
        assert_eq!(stats_fast.ssd_misses, 1);
        assert_eq!(stats_fast.ssd_dropped, 2);

        // Sequential reference on the exact fast-capped renormalized partition!
        let mut y_ref_fast = vec![0.0f32; 4 * HIDDEN];
        for list in [&part_fast.vram_list, &part_fast.ram_list, &part_fast.ssd_list] {
            for e in list {
                let kind = match e.tier {
                    ExpertTier::VramQ4 | ExpertTier::RamQ4 => 4,
                    ExpertTier::RamQ3 => 3,
                    ExpertTier::VramQ2 | ExpertTier::RamQ2 | ExpertTier::RamQ2Half | ExpertTier::SsdQ2 => 2,
                    ExpertTier::RamSign1 => 1,
                };
                eval_ref_masked(
                    kind,
                    &experts[e.expert_id],
                    &x_deq,
                    e.tok_mask,
                    e.per_tok_weight,
                    keep_k,
                    &mut y_ref_fast,
                );
            }
        }
        for t in 0..4 {
            let cos = cosine(
                &y_fast[t * HIDDEN..(t + 1) * HIDDEN],
                &y_ref_fast[t * HIDDEN..(t + 1) * HIDDEN],
            );
            assert!(
                cos > 0.9999,
                "fast 3-way dispatch tok={t} cosine mismatch: {cos:.7}"
            );
        }

        // Verify explicit `submit_cold_reads` + `wait_and_get_buf` alignment & exact bytes!
        {
            let batch_handle = nvme_reader
                .submit_cold_reads(0, &[5, 7])
                .expect("submit_cold_reads");
            let buf5 = nvme_reader
                .wait_and_get_buf(&batch_handle, 0)
                .expect("wait_and_get_buf 0");
            let buf7 = nvme_reader
                .wait_and_get_buf(&batch_handle, 1)
                .expect("wait_and_get_buf 1");
            assert_eq!((buf5.as_ptr() as usize) % PAGE_ALIGN, 0);
            assert_eq!((buf7.as_ptr() as usize) % PAGE_ALIGN, 0);
            assert_eq!(buf5.len(), BASE2_EXPERT_BYTES);
            assert_eq!(buf5, experts[5].base2.view().base);
            assert_eq!(buf7, experts[7].base2.view().base);
        }

        // Verify bounce pool has zero leaked slots after all dispatches and explicit reads!
        assert_eq!(nvme_reader.pool().available(), nvme_reader.pool().capacity());
    }

    #[test]
    fn test_cpu_spin_pool_futex_stress_10k() {
        use std::time::Duration;
        let pool = CpuSpinPool::new(8);
        let acc = AtomicUsize::new(0);

        // 10,000 rapid back-to-back dispatches exercising varying active thread counts (1..=8)
        for iter in 0..10_000usize {
            let nt = [1, 2, 4, 6, 8][iter % 5];
            acc.store(0, Ordering::Relaxed);
            pool.run(nt, &|tid, n_act| {
                assert_eq!(n_act, nt);
                acc.fetch_add(tid + 1, Ordering::Relaxed);
            });
            let expected = nt * (nt + 1) / 2;
            assert_eq!(acc.load(Ordering::Relaxed), expected, "rapid iter {iter}");
        }

        // Mixed sleep/wake intervals that force workers past the spin threshold into futex/condvar park
        for iter in 0..120usize {
            if iter % 3 == 0 {
                thread::sleep(Duration::from_micros(60));
            } else if iter % 3 == 1 {
                thread::sleep(Duration::from_micros(250));
            }
            let nt = if iter % 2 == 0 { 8 } else { 4 };
            acc.store(0, Ordering::Relaxed);
            pool.run(nt, &|tid, _| {
                acc.fetch_add(tid + 1, Ordering::Relaxed);
            });
            assert_eq!(acc.load(Ordering::Relaxed), nt * (nt + 1) / 2, "sleep/wake iter {iter}");
        }
    }

    #[test]
    fn test_detect_pcore_cpus_valid() {
        let pcores = detect_pcore_cpus();
        let mut uniq = pcores.clone();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(uniq.len(), pcores.len(), "duplicate CPU IDs in detect_pcore_cpus: {pcores:?}");
        let ecores = detect_ecore_cpus();
        let mut uniq_e = ecores.clone();
        uniq_e.sort_unstable();
        uniq_e.dedup();
        assert_eq!(uniq_e.len(), ecores.len(), "duplicate CPU IDs in detect_ecore_cpus: {ecores:?}");
        for &c in &ecores {
            assert!(
                !pcores.contains(&c),
                "CPU {c} cannot be both P-core and E-core: pcores={pcores:?} ecores={ecores:?}"
            );
        }
        // Smoke-test calling-thread affinity helper (no-op on non-Linux, P-core pin/mask on Linux)
        pin_calling_thread_to_pcores();
    }

    #[test]
    fn test_sign1_extraction_cosine_and_scale_vs_base2() {
        assert_eq!(SIGN1_EXPERT_BYTES, 3_178_496);
        assert_eq!(SIGN1_EXPERT_BYTES % PAGE_ALIGN, 0);

        // 1. Row-level extraction: zero scale, exact outer-code count, scale accuracy & cosine vs Base2
        let mut rng = Rng::new(0x5161_0001);
        let mut row = vec![0.0f32; HIDDEN];
        for v in &mut row {
            *v = rng.next_normal() * 0.04;
        }
        let mut b2 = vec![0u8; HIDDEN / 4];
        let mut l1 = vec![0u8; HIDDEN / 8];
        let (sc2, _sc3) = encode_row_prog23(&row, &mut b2, &mut l1);

        let mut s1 = vec![0u8; SIGN1_ROW_BYTES];
        let sc1 = extract_sign1_row_from_base2(&b2, sc2, &mut s1);
        assert!(sc1 > 0.0 && sc1.is_finite());

        // Zero scale -> strictly zero sc1
        let mut s1_zero = vec![0u8; SIGN1_ROW_BYTES];
        assert_eq!(extract_sign1_row_from_base2(&b2, 0.0, &mut s1_zero), 0.0);

        // Decode Base2 and Sign1 into canonical order and compare exact signs, scale, and cosine!
        let mut dec_b2 = vec![0.0f32; HIDDEN];
        let mut dec_s1 = vec![0.0f32; HIDDEN];
        decode_row_q2_ref(&b2, sc2, &mut dec_b2);
        decode_row_sign1_ref(&s1, sc1, &mut dec_s1);

        // Every single weight's sign MUST match Base2 bit-for-bit!
        let mut mean_abs_b2 = 0.0f64;
        for i in 0..HIDDEN {
            assert_eq!(
                dec_s1[i] > 0.0,
                dec_b2[i] > 0.0,
                "sign mismatch at canonical idx {i}: s1={} b2={}",
                dec_s1[i],
                dec_b2[i]
            );
            assert!(
                (dec_s1[i].abs() - sc1).abs() < 1e-6,
                "decoded Sign1 magnitude must equal sc1"
            );
            mean_abs_b2 += dec_b2[i].abs() as f64;
        }
        mean_abs_b2 /= HIDDEN as f64;
        // Exact least-squares scale of Sign1 against Base2 is `mean_abs_b2`; our formula has `0.9964` factor.
        let rel_scale_err = ((sc1 as f64) - 0.9964 * mean_abs_b2).abs() / mean_abs_b2;
        assert!(
            rel_scale_err < 1e-5,
            "Sign1 scale recovery error too large: {rel_scale_err:.7} (sc1={sc1}, mean_abs_b2={mean_abs_b2})"
        );
        // Theoretical Gaussian 1-bit vs 2-bit cosine is ~0.85..0.90
        let cos_vs_b2 = cosine(&dec_s1, &dec_b2);
        assert!(
            cos_vs_b2 > 0.84,
            "Sign1 vs Base2 cosine unexpectedly low: {cos_vs_b2:.6}"
        );

        // 2. Full-expert extraction: `extract_sign1_from_base2` == `extract_sign1_into_buf`
        let exp = build_synthetic_expert(0x5161_E001);
        let owned = extract_sign1_from_base2(&exp.base2.view()).expect("extract_sign1_from_base2");
        assert_eq!(owned.byte_len(), SIGN1_EXPERT_BYTES);
        assert_eq!((owned.as_bytes().as_ptr() as usize) % PAGE_ALIGN, 0);

        let mut raw_buf = vec![0xAAu8; SIGN1_EXPERT_BYTES];
        extract_sign1_into_buf(&exp.base2.view(), &mut raw_buf).expect("extract_sign1_into_buf");
        assert_eq!(owned.as_bytes(), raw_buf.as_slice());

        // Importance scores copied verbatim and scales all positive & finite
        assert_eq!(owned.view().imp(), exp.base2.view().imp());
        assert!(owned.view().gate_sc1().iter().all(|&s| s > 0.0 && s.is_finite()));
        assert!(owned.view().up_sc1().iter().all(|&s| s > 0.0 && s.is_finite()));
        assert!(owned.view().dn_sc1().iter().all(|&s| s > 0.0 && s.is_finite()));
    }

    #[test]
    fn test_sign1_dot_and_axpy_b1_b4_b8_matches_reference() {
        let exp = build_synthetic_expert(0x5161_B148);
        let pool = CpuSpinPool::new(4);
        let mut scratch = CpuScratch::new();
        let keep_k = 256usize;

        // 1. Verify portable 4-neuron 16-entry `i8` LUT quantization accuracy (`cos > 0.99999`)!
        let mut coeffs = [[0.0f32; MAX_BATCH]; 4];
        coeffs[0][0] = 1.73;
        coeffs[1][0] = -0.89;
        coeffs[2][0] = 0.42;
        coeffs[3][0] = -1.21;
        let (lut, inv_sc) = build_sign1_lut4_i8(&coeffs, 4, 0);
        let mut lut_deq = [0.0f32; 16];
        let mut lut_ref = [0.0f32; 16];
        for idx in 0..16usize {
            lut_deq[idx] = (lut[idx] as f32) * inv_sc;
            let s0 = if (idx & 1) != 0 { coeffs[0][0] } else { -coeffs[0][0] };
            let s1 = if (idx & 2) != 0 { coeffs[1][0] } else { -coeffs[1][0] };
            let s2 = if (idx & 4) != 0 { coeffs[2][0] } else { -coeffs[2][0] };
            let s3 = if (idx & 8) != 0 { coeffs[3][0] } else { -coeffs[3][0] };
            lut_ref[idx] = s0 + s1 + s2 + s3;
        }
        let cos_lut = cosine(&lut_deq, &lut_ref);
        assert!(
            cos_lut > 0.99995,
            "Sign1 LUT4 quantization cosine too low: {cos_lut:.7}"
        );

        // 2. B = 1, B = 4, B = 8 full Sign1 forward vs exact `eval_ref_masked(1, ...)`!
        let test_cases: &[(usize, &[u8])] = &[
            (1, &[0b0001]),
            (4, &[0b0101, 0b1010, 0b1111]),
            (8, &[0b1010_0101, 0b0101_1010, 0b1111_1111]),
        ];
        let weights_all = [0.42f32, 0.73, 0.29, 0.91, 0.55, 0.68, 0.37, 0.84];

        for &(batch, masks) in test_cases {
            let (x_i8, x_sc, x_deq) = quantize_random_inputs(0x5161_1000 + batch as u64, batch);
            let xq = QuantInputBatch::from_canonical_i8_boxed(&x_i8, &x_sc);
            let mut weights = [0.0f32; MAX_BATCH];
            weights[..batch].copy_from_slice(&weights_all[..batch]);

            for &mask in masks {
                let mut y_got = vec![0.0f32; batch * HIDDEN];
                let mut y_ref = vec![0.0f32; batch * HIDDEN];
                run_sign1_cpu_masked_add(
                    &pool,
                    &mut scratch,
                    &[(exp.sign1.view(), mask, weights)],
                    &xq,
                    keep_k,
                    4,
                    &mut y_got,
                );
                eval_ref_masked(1, &exp, &x_deq, mask, weights, keep_k, &mut y_ref);
                for t in 0..batch {
                    let got_t = &y_got[t * HIDDEN..(t + 1) * HIDDEN];
                    let ref_t = &y_ref[t * HIDDEN..(t + 1) * HIDDEN];
                    if (mask & (1u8 << t)) != 0 {
                        let cos = cosine(got_t, ref_t);
                        assert!(
                            cos > 0.9999,
                            "Sign1 B={batch} mask=0b{mask:08b} tok={t} cosine too low: {cos:.7}"
                        );
                    } else {
                        assert!(
                            got_t.iter().all(|&v| v == 0.0),
                            "Sign1 B={batch} inactive tok={t} must remain zero"
                        );
                    }
                }
            }

            // On x86_64 AVX-VNNI CPUs, ALSO directly compare SIMD kernels against scalar kernels!
            #[cfg(target_arch = "x86_64")]
            if has_avx_vnni() {
                let s1v = exp.sign1.view();
                let toks: Vec<usize> = (0..batch).collect();
                for j in [0usize, 17, 1023, 2047] {
                    let row = &s1v.gate_sign1()[j * SIGN1_ROW_BYTES..(j + 1) * SIGN1_ROW_BYTES];
                    let sc = s1v.gate_sc1()[j];
                    let v_simd = unsafe { dot_sign1_vnni_masked(row.as_ptr(), sc, &xq, &toks) };
                    let v_ref = dot_sign1_scalar_masked(row, sc, &xq, &toks);
                    for &t in &toks {
                        assert!(
                            (v_simd[t] - v_ref[t]).abs() < 1e-4,
                            "dot_sign1_vnni mismatch B={batch} j={j} t={t}: simd={} ref={}",
                            v_simd[t],
                            v_ref[t]
                        );
                    }
                }
                let mut dn_s = [ptr::null::<u8>(); 4];
                let mut dn_c = [[0.0f32; MAX_BATCH]; 4];
                let mut y_simd = vec![0.0f32; batch * HIDDEN];
                let mut y_ref = vec![0.0f32; batch * HIDDEN];
                for m in 0..4usize {
                    let (_, ds) = s1v.neuron_sign1(m * 13);
                    dn_s[m] = ds.as_ptr();
                    for &t in &toks {
                        dn_c[m][t] = ((m as f32) - 1.5) * 0.7 + (t as f32) * 0.13;
                    }
                    axpy_sign1_scalar_masked(ds, dn_c[m], &toks, &mut y_ref);
                }
                unsafe {
                    axpy_sign1_lut4_i8_masked(dn_s, dn_c, 4, &toks, y_simd.as_mut_ptr());
                }
                for &t in &toks {
                    let cos = cosine(
                        &y_simd[t * HIDDEN..(t + 1) * HIDDEN],
                        &y_ref[t * HIDDEN..(t + 1) * HIDDEN],
                    );
                    assert!(
                        cos > 0.9999,
                        "axpy_sign1_lut4_i8_masked B={batch} tok={t} cosine too low: {cos:.7}"
                    );
                }
            }
        }

        // 3. Verify official `swiglu_limit = 10.0` clamping (`gate > 10` AND `|up| > 10`) on all 4 CPU paths!
        let (x_big_i8, mut x_big_sc, mut x_big_deq) = quantize_random_inputs(0x5161_B160, 1);
        x_big_sc[0] *= 25.0; // amplify activation scale so gate/up dots exceed +-10.0!
        for v in &mut x_big_deq[0] {
            *v *= 25.0;
        }
        let xq_big = QuantInputBatch::from_canonical_i8_boxed(&x_big_i8, &x_big_sc);
        let mut w_big = [0.0f32; MAX_BATCH];
        w_big[0] = 1.0;
        for kind in [1u8, 2, 3, 4] {
            let mut y_got = vec![0.0f32; HIDDEN];
            let mut y_ref = vec![0.0f32; HIDDEN];
            match kind {
                1 => run_sign1_cpu_masked_add(&pool, &mut scratch, &[(exp.sign1.view(), 1, w_big)], &xq_big, 128, 4, &mut y_got),
                2 => run_q2_cpu_masked_add(&pool, &mut scratch, &[(exp.base2.view(), 1, w_big)], &xq_big, 128, 4, &mut y_got),
                3 => run_q3_cpu_masked_add(&pool, &mut scratch, &[(exp.base2.view(), exp.lsb1.view(), 1, w_big)], &xq_big, 128, 4, &mut y_got),
                _ => run_q4_cpu_masked_add(&pool, &mut scratch, &[(&exp.q4, 1, w_big)], &xq_big, 128, 4, &mut y_got),
            }
            eval_ref_masked(kind, &exp, &x_big_deq, 1, w_big, 128, &mut y_ref);
            let cos = cosine(&y_got, &y_ref);
            assert!(
                cos > 0.9999,
                "swiglu_limit=10 clamping mismatch on kind={kind}: cos={cos:.7}"
            );
        }
    }

    #[test]
    fn test_flact1_roundtrip_write_and_nvme_read() {
        let n_exp = 4usize;
        let experts: Vec<SyntheticExpertSet> = (0..n_exp)
            .map(|e| build_synthetic_expert(0xF1AC_0001 + (e as u64) * 37))
            .collect();
        let sign1_owned: Vec<OwnedSign1Expert> = experts
            .iter()
            .map(|e| OwnedSign1Expert::from_bytes(e.sign1.as_bytes(), HIDDEN, MOE_INTER).unwrap())
            .collect();

        let tmp_path = std::env::temp_dir().join(format!(
            "flact_sign1_roundtrip_{}_{}.flact1",
            std::process::id(),
            0xF101u32
        ));
        let _cleanup = TempFileGuard(tmp_path.clone());

        let hdr = write_layer_v1(
            &tmp_path,
            3,
            HIDDEN as u32,
            MOE_INTER as u32,
            0x1122_3344_5566_7788,
            0x8877_6655_4433_2211,
            &sign1_owned,
        )
        .expect("write_layer_v1");

        assert_eq!(&hdr.to_bytes()[0..8], &MAGIC_V1);
        assert_eq!(hdr.layer_idx, 3);
        assert_eq!(hdr.num_experts as usize, n_exp);
        assert_eq!(hdr.sign1_off as usize, HEADER_V1_SIZE);
        assert_eq!(hdr.sign1_stride as usize, SIGN1_EXPERT_BYTES);
        let file_len = std::fs::metadata(&tmp_path).expect("stat .flact1").len();
        assert_eq!(file_len, hdr.expected_file_len());
        assert_eq!(file_len as usize, HEADER_V1_SIZE + n_exp * SIGN1_EXPERT_BYTES);

        // Parse header back from disk
        let hdr_bytes = std::fs::read(&tmp_path).expect("read .flact1");
        let parsed = LayerHeaderV1::from_bytes(&hdr_bytes[..HEADER_V1_SIZE]).expect("parse header");
        assert_eq!(parsed, hdr);

        // Register with `NvmeColdReader::new_sign1` and verify direct reads + 4096 B alignment + exact bytes!
        let mut reader = NvmeColdReader::new_sign1(4, 6).expect("nvme sign1 reader");
        let reg_hdr = reader
            .register_layer_sign1_file(0, &tmp_path)
            .expect("register_layer_sign1_file");
        assert_eq!(reg_hdr, hdr);
        assert!(reader.is_layer_sign1(0));
        assert!(!reader.is_layer_sign1(1));
        assert_eq!(reader.pool().buf_bytes(), SIGN1_EXPERT_BYTES);

        {
            let batch_handle = reader
                .submit_cold_reads(0, &[0, 2, 3])
                .expect("submit_cold_reads sign1");
            assert!(batch_handle.is_sign1());
            let b0 = reader.wait_and_get_buf(&batch_handle, 0).unwrap();
            let b2 = reader.wait_and_get_buf(&batch_handle, 1).unwrap();
            let b3 = reader.wait_and_get_buf(&batch_handle, 2).unwrap();
            assert_eq!((b0.as_ptr() as usize) % PAGE_ALIGN, 0);
            assert_eq!((b2.as_ptr() as usize) % PAGE_ALIGN, 0);
            assert_eq!((b3.as_ptr() as usize) % PAGE_ALIGN, 0);
            assert_eq!(b0.len(), SIGN1_EXPERT_BYTES);
            assert_eq!(b0, experts[0].sign1.as_bytes());
            assert_eq!(b2, experts[2].sign1.as_bytes());
            assert_eq!(b3, experts[3].sign1.as_bytes());
        }
        assert_eq!(reader.pool().available(), reader.pool().capacity());

        // End-to-end `TierDispatcher::dispatch_layer` reading cold experts from `.flact1`!
        let residency = Arc::new(ModelResidency::new_uniform(1, n_exp, ExpertTier::SsdQ2));
        let ram_store = Arc::new(CpuRamExpertStore::new(1, n_exp));
        let cpu_pool = Arc::new(CpuSpinPool::new(4));
        let mut dispatcher = TierDispatcher::new(
            residency,
            ram_store,
            Some(Arc::new(reader)),
            cpu_pool,
            DispatcherConfig::default()
                .with_keep_k(192)
                .with_cpu_threads(4)
                .with_max_ssd_misses(None),
        );

        let (x_i8, x_sc, x_deq) = quantize_random_inputs(0xF1AC_BEEF, 2);
        let routed = [vec![(0, 1.3), (2, 1.2)], vec![(1, 0.9), (3, 1.6)]];
        let mut y_got = vec![0.0f32; 2 * HIDDEN];
        let stats = dispatcher
            .dispatch_layer(0, &x_i8, &x_sc, &routed, |_| vec![0.0; 2 * HIDDEN], &mut y_got)
            .expect("flact1 cold dispatch");
        assert_eq!(stats.ssd_misses, 4);

        let mut y_ref = vec![0.0f32; 2 * HIDDEN];
        for (t, tok_r) in routed.iter().enumerate() {
            for &(eid, w) in tok_r {
                let mut wts = [0.0f32; MAX_BATCH];
                wts[t] = w;
                eval_ref_masked(1, &experts[eid], &x_deq, 1u8 << t, wts, 192, &mut y_ref);
            }
        }
        for t in 0..2 {
            let cos = cosine(
                &y_got[t * HIDDEN..(t + 1) * HIDDEN],
                &y_ref[t * HIDDEN..(t + 1) * HIDDEN],
            );
            assert!(
                cos > 0.9999,
                ".flact1 cold dispatch tok={t} cosine mismatch: {cos:.7}"
            );
        }
    }

    #[test]
    fn test_dynamic_sign1_cache_promotion_eviction_and_aging() {
        // 8 experts: 0=VramQ4, 1=RamQ4, 2=RamQ3, 3=RamQ2 (ALL pinned!), 4..8=SsdQ2 (cold!)
        let n_exp = 8usize;
        let experts: Vec<SyntheticExpertSet> = (0..n_exp)
            .map(|e| build_synthetic_expert(0xCA0E_0000 + (e as u64) * 53))
            .collect();

        // Write BOTH `.flact2` and `.flact1` temp files so we verify BOTH extraction and O(1) swap!
        let tmp_v2 = std::env::temp_dir().join(format!(
            "flact_dyn_sign1_{}_v2.flact2",
            std::process::id()
        ));
        let tmp_v1 = std::env::temp_dir().join(format!(
            "flact_dyn_sign1_{}_v1.flact1",
            std::process::id()
        ));
        let _cleanup_v2 = TempFileGuard(tmp_v2.clone());
        let _cleanup_v1 = TempFileGuard(tmp_v1.clone());

        let compiled_list: Vec<CompiledExpertV2> = experts
            .iter()
            .map(|e| CompiledExpertV2 {
                imp: e.compiled.imp.clone(),
                gate_sc2: e.compiled.gate_sc2.clone(),
                up_sc2: e.compiled.up_sc2.clone(),
                dn_sc2: e.compiled.dn_sc2.clone(),
                gate_base2: e.compiled.gate_base2.clone(),
                up_base2: e.compiled.up_base2.clone(),
                dn_base2: e.compiled.dn_base2.clone(),
                gate_sc3: e.compiled.gate_sc3.clone(),
                up_sc3: e.compiled.up_sc3.clone(),
                dn_sc3: e.compiled.dn_sc3.clone(),
                gate_lsb1: e.compiled.gate_lsb1.clone(),
                up_lsb1: e.compiled.up_lsb1.clone(),
                dn_lsb1: e.compiled.dn_lsb1.clone(),
            })
            .collect();
        let router_w = vec![0.0f32; n_exp * HIDDEN];
        let router_b = vec![0.0f32; n_exp];
        write_layer_v2(
            &tmp_v2,
            0,
            HIDDEN as u32,
            MOE_INTER as u32,
            4,
            1,
            2,
            &router_w,
            &router_b,
            &compiled_list,
        )
        .expect("write temp .flact2");
        let s1_owned: Vec<OwnedSign1Expert> = experts
            .iter()
            .map(|e| OwnedSign1Expert::from_bytes(e.sign1.as_bytes(), HIDDEN, MOE_INTER).unwrap())
            .collect();
        write_layer_v1(&tmp_v1, 0, HIDDEN as u32, MOE_INTER as u32, 1, 2, &s1_owned)
            .expect("write temp .flact1");

        // --- Part A & B: `.flact2` dynamic extraction, LFU/LRU eviction, pinned protection & aging ---
        let mut residency = ModelResidency::new_uniform(1, n_exp, ExpertTier::SsdQ2);
        residency.set_tier(0, 0, ExpertTier::VramQ4, 0);
        residency.set_tier(0, 1, ExpertTier::RamQ4, 0);
        residency.set_tier(0, 2, ExpertTier::RamQ3, 0);
        residency.set_tier(0, 3, ExpertTier::RamQ2, 0);

        let mut ram_store = CpuRamExpertStore::new(1, n_exp);
        ram_store.insert_q4(0, 1, Arc::new(CpuQ4Expert::from_blob(experts[1].q4.as_bytes()).unwrap()));
        ram_store.insert_q3(
            0,
            2,
            Arc::new(OwnedBase2Expert::from_view(experts[2].base2.view()).unwrap()),
            Arc::new(OwnedLsb1Expert::from_view(experts[2].lsb1.view()).unwrap()),
        );
        ram_store.insert_q2(
            0,
            3,
            Arc::new(OwnedBase2Expert::from_view(experts[3].base2.view()).unwrap()),
        );
        // Pre-allocate dynamic `Sign1` pool with capacity = 2 slots!
        ram_store.allocate_sign1_pool(0, 2).unwrap();

        let mut nvme_v2 = NvmeColdReader::new(4, 6).unwrap();
        nvme_v2.register_layer_file(0, &tmp_v2).unwrap();
        let nvme_v2 = Arc::new(nvme_v2);
        let cpu_pool = Arc::new(CpuSpinPool::new(4));

        let mut dispatcher = TierDispatcher::new_mutable(
            residency,
            ram_store,
            Some(Arc::clone(&nvme_v2)),
            Arc::clone(&cpu_pool),
            DispatcherConfig::default()
                .with_keep_k(128)
                .with_cpu_threads(4)
                .with_max_ssd_misses(None),
        )
        .with_dynamic_sign1_cache(true)
        .with_sign1_aging_interval(8);
        let residency = Arc::clone(dispatcher.residency());
        let ram_store = Arc::clone(dispatcher.ram_store());

        let (x_i8, x_sc, _x_deq) = quantize_random_inputs(0xCA0E_1234, 1);
        let mut y = vec![0.0f32; HIDDEN];

        // 1. Cold miss on expert 4 -> read from `.flact2`, extracted & promoted into `RamSign1` slot 0!
        let st1 = dispatcher
            .dispatch_layer(0, &x_i8, &x_sc, &[vec![(0, 1.0), (4, 1.5)]], |_| vec![0.0; HIDDEN], &mut y)
            .unwrap();
        assert_eq!(st1.ssd_misses, 1);
        assert_eq!(residency.tier(0, 4), ExpertTier::RamSign1);
        assert!(ram_store.contains_sign1(0, 4));
        assert_eq!(dispatcher.dynamic_cache_stats().promotions, 1);
        assert_eq!(dispatcher.dynamic_cache_stats().base2_extractions, 1);
        assert_eq!(dispatcher.dynamic_cache_stats().evictions, 0);

        // 2. Re-dispatch expert 4 three times -> MUST hit `RamSign1` with 0 SSD misses (builds hits=4)!
        for _ in 0..3 {
            let st_hit = dispatcher
                .dispatch_layer(0, &x_i8, &x_sc, &[vec![(4, 2.5)]], |_| vec![0.0; HIDDEN], &mut y)
                .unwrap();
            assert_eq!(st_hit.ssd_misses, 0);
            assert_eq!(st_hit.ram_hits, 1);
        }

        // 3. Cold miss on expert 5 -> fills second free slot (capacity=2), no eviction yet!
        let st2 = dispatcher
            .dispatch_layer(0, &x_i8, &x_sc, &[vec![(5, 2.5)]], |_| vec![0.0; HIDDEN], &mut y)
            .unwrap();
        assert_eq!(st2.ssd_misses, 1);
        assert_eq!(residency.tier(0, 5), ExpertTier::RamSign1);
        assert_eq!(ram_store.sign1_resident_count(0), 2);
        assert_eq!(dispatcher.dynamic_cache_stats().evictions, 0);

        // 4. Cold miss on expert 6 -> pool is full (4 has hits=4, 5 has hits=1), MUST evict 5!
        let st3 = dispatcher
            .dispatch_layer(0, &x_i8, &x_sc, &[vec![(6, 2.5)]], |_| vec![0.0; HIDDEN], &mut y)
            .unwrap();
        assert_eq!(st3.ssd_misses, 1);
        assert_eq!(residency.tier(0, 6), ExpertTier::RamSign1);
        assert_eq!(residency.tier(0, 4), ExpertTier::RamSign1);
        assert_eq!(residency.tier(0, 5), ExpertTier::SsdQ2);
        assert_eq!(dispatcher.dynamic_cache_stats().evictions, 1);
        // Pinned tiers MUST NEVER be evicted!
        assert_eq!(residency.tier(0, 0), ExpertTier::VramQ4);
        assert_eq!(residency.tier(0, 1), ExpertTier::RamQ4);
        assert_eq!(residency.tier(0, 2), ExpertTier::RamQ3);
        assert_eq!(residency.tier(0, 3), ExpertTier::RamQ2);

        // 5. Periodic hit-counter aging (`interval = 8`): pump expert 6 (and pinned 1) without touching 4.
        //    After enough steps, aging halves expert 4's stale hits so expert 6 overtakes 4, and
        //    cold expert 7 evicts stale expert 4 instead of hot expert 6!
        let hits_4_before = residency.layer(0).unwrap().entries[4].hits();
        assert!(hits_4_before >= 4);
        for _ in 0..10 {
            dispatcher
                .dispatch_layer(0, &x_i8, &x_sc, &[vec![(1, 1.0), (6, 1.5)]], |_| vec![0.0; HIDDEN], &mut y)
                .unwrap();
        }
        assert!(
            dispatcher.dynamic_cache_stats().aging_passes >= 1,
            "expected at least 1 aging pass"
        );
        let hits_4_after = residency.layer(0).unwrap().entries[4].hits();
        let hits_6_after = residency.layer(0).unwrap().entries[6].hits();
        assert!(
            hits_4_after < hits_4_before,
            "expert 4 stale hits should halve on aging: before={hits_4_before} after={hits_4_after}"
        );
        assert!(
            hits_6_after > hits_4_after,
            "active expert 6 hits ({hits_6_after}) should exceed aged expert 4 ({hits_4_after})"
        );
        dispatcher
            .dispatch_layer(0, &x_i8, &x_sc, &[vec![(7, 2.5)]], |_| vec![0.0; HIDDEN], &mut y)
            .unwrap();
        assert_eq!(residency.tier(0, 7), ExpertTier::RamSign1);
        assert_eq!(residency.tier(0, 6), ExpertTier::RamSign1);
        assert_eq!(residency.tier(0, 4), ExpertTier::SsdQ2);
        assert_eq!(nvme_v2.pool().available(), nvme_v2.pool().capacity());

        // --- Part C: `.flact1` O(1) zero-alloc `AlignedBounceBuf` swap! ---
        let res_v1 = ModelResidency::new_uniform(1, n_exp, ExpertTier::SsdQ2);
        let mut ram_v1 = CpuRamExpertStore::new(1, n_exp);
        ram_v1.allocate_sign1_pool(0, 2).unwrap();
        let mut nvme_v1 = NvmeColdReader::new_sign1(4, 6).unwrap();
        nvme_v1.register_layer_sign1_file(0, &tmp_v1).unwrap();
        let nvme_v1 = Arc::new(nvme_v1);

        let mut disp_v1 = TierDispatcher::new_mutable(
            res_v1,
            ram_v1,
            Some(Arc::clone(&nvme_v1)),
            Arc::clone(&cpu_pool),
            DispatcherConfig::default()
                .with_keep_k(128)
                .with_cpu_threads(4)
                .with_max_ssd_misses(None),
        )
        .with_dynamic_sign1_cache(true);

        // Cold miss on 4, 5, then 6 (evicting 4 via O(1) bounce swap!)
        for eid in [4usize, 5, 6] {
            disp_v1
                .dispatch_layer(0, &x_i8, &x_sc, &[vec![(eid, 2.5)]], |_| vec![0.0; HIDDEN], &mut y)
                .unwrap();
        }
        assert_eq!(disp_v1.dynamic_cache_stats().promotions, 3);
        assert_eq!(disp_v1.dynamic_cache_stats().zero_copy_swaps, 3);
        assert_eq!(disp_v1.dynamic_cache_stats().base2_extractions, 0);
        assert_eq!(disp_v1.dynamic_cache_stats().evictions, 1);
        // Subsequent hit on 6 must serve from `RamSign1` with 0 SSD misses!
        let st_v1_hit = disp_v1
            .dispatch_layer(0, &x_i8, &x_sc, &[vec![(6, 2.5)]], |_| vec![0.0; HIDDEN], &mut y)
            .unwrap();
        assert_eq!(st_v1_hit.ssd_misses, 0);
        assert_eq!(st_v1_hit.ram_hits, 1);
        assert_eq!(nvme_v1.pool().available(), nvme_v1.pool().capacity());
    }

    #[test]
    fn test_adaptive_k_admission_and_renormalization() {
        // 9 experts: 0..4 fast-resident (`VramQ4`, `VramQ2`, `RamQ4`, `RamQ3`, `RamSign1`), 5..9 cold `SsdQ2`
        let n_exp = 9usize;
        let experts: Vec<SyntheticExpertSet> = (0..n_exp)
            .map(|e| build_synthetic_expert(0xAD40_0000 + (e as u64) * 29))
            .collect();

        let tmp_path = std::env::temp_dir().join(format!(
            "flact_adaptive_k_{}.flact1",
            std::process::id()
        ));
        let _cleanup = TempFileGuard(tmp_path.clone());
        let s1_owned: Vec<OwnedSign1Expert> = experts
            .iter()
            .map(|e| OwnedSign1Expert::from_bytes(e.sign1.as_bytes(), HIDDEN, MOE_INTER).unwrap())
            .collect();
        write_layer_v1(&tmp_path, 0, HIDDEN as u32, MOE_INTER as u32, 11, 22, &s1_owned).unwrap();

        let mut residency = ModelResidency::new_uniform(1, n_exp, ExpertTier::SsdQ2);
        residency.set_tier(0, 0, ExpertTier::VramQ4, 0);
        residency.set_tier(0, 1, ExpertTier::VramQ2, 1);
        residency.set_tier(0, 2, ExpertTier::RamQ4, 0);
        residency.set_tier(0, 3, ExpertTier::RamQ3, 0);
        residency.set_tier(0, 4, ExpertTier::RamSign1, 0);
        let residency = Arc::new(residency);

        let mut ram_store = CpuRamExpertStore::new(1, n_exp);
        ram_store.insert_q4(0, 2, Arc::new(CpuQ4Expert::from_blob(experts[2].q4.as_bytes()).unwrap()));
        ram_store.insert_q3(
            0,
            3,
            Arc::new(OwnedBase2Expert::from_view(experts[3].base2.view()).unwrap()),
            Arc::new(OwnedLsb1Expert::from_view(experts[3].lsb1.view()).unwrap()),
        );
        ram_store.allocate_sign1_pool(0, 1).unwrap();
        ram_store
            .insert_sign1(
                0,
                4,
                OwnedSign1Expert::from_bytes(experts[4].sign1.as_bytes(), HIDDEN, MOE_INTER).unwrap(),
            )
            .unwrap();
        let ram_store = Arc::new(ram_store);

        let mut nvme = NvmeColdReader::new_sign1(4, 6).unwrap();
        nvme.register_layer_sign1_file(0, &tmp_path).unwrap();
        let nvme = Arc::new(nvme);
        let cpu_pool = Arc::new(CpuSpinPool::new(4));

        // Adaptive-K policy:
        // - admit SSD miss if any token has relative weight >= 0.15 OR M_fast(t) < 0.70
        // - cap total SSD reads per layer at 2!
        let ak = AdaptiveKConfig {
            tau_min: 0.15,
            tau_cov: 0.70,
            max_ssd_cap: 2,
        };
        let mut dispatcher = TierDispatcher::new(
            Arc::clone(&residency),
            Arc::clone(&ram_store),
            Some(Arc::clone(&nvme)),
            Arc::clone(&cpu_pool),
            DispatcherConfig::default()
                .with_keep_k(128)
                .with_cpu_threads(4)
                .with_max_ssd_misses(None),
        )
        .with_adaptive_k(Some(ak));

        // Each token has orig_sum = 2.5 (GLM-5.3-Flash routed scaling factor):
        //   tok 0: fast={0(1.1), 2(1.0)} -> M_fast = 2.1/2.5 = 0.84 >= 0.70;
        //          cold={5(0.40)} -> 0.40/2.5 = 0.16 >= 0.15 -> 5 ELIGIBLE (total_w=0.40)
        //   tok 1: fast={1(1.3), 4(1.0)} -> M_fast = 2.3/2.5 = 0.92 >= 0.70;
        //          cold={6(0.20)} -> 0.20/2.5 = 0.08 < 0.15 -> 6 NOT eligible via tok 1!
        //   tok 2: fast={3(1.25)} -> M_fast = 1.25/2.5 = 0.50 < 0.70!
        //          cold={7(0.75), 8(0.50)} -> BOTH eligible because M_fast < 0.70!
        // Eligible set: {7 (w=0.75), 8 (w=0.50), 5 (w=0.40)}.
        // With `max_ssd_cap = 2`, top-2 by total weight are {7, 8}; {5, 6} are dropped!
        let routed: [Vec<(usize, f32)>; 3] = [
            vec![(0, 1.1), (2, 1.0), (5, 0.4)],
            vec![(1, 1.3), (4, 1.0), (6, 0.2)],
            vec![(3, 1.25), (7, 0.75), (8, 0.50)],
        ];

        let part = dispatcher.partition_batch(0, &routed);
        assert_eq!(part.vram_list.len(), 2); // 0 (VramQ4), 1 (VramQ2)
        assert_eq!(part.ram_list.len(), 3); // 2 (RamQ4), 3 (RamQ3), 4 (RamSign1)
        assert_eq!(part.ssd_list.len(), 2); // 7, 8
        assert_eq!(part.ssd_dropped, 2); // 5 (capped) and 6 (below tau_min & high M_fast)
        assert_eq!(part.ssd_list[0].expert_id, 7);
        assert_eq!(part.ssd_list[1].expert_id, 8);

        // Verify RMS-preserving `sqrt(orig_sum / kept_sum)` renormalization for all 3 tokens!
        // Kept sums before renorm: tok 0 = 2.1 (dropped 5:0.4), tok 1 = 2.3 (dropped 6:0.2), tok 2 = 2.5 (0 dropped).
        let expected_kept = [2.1f32, 2.3, 2.5];
        for t in 0..3 {
            let expected_scale = (2.5f32 / expected_kept[t]).sqrt();
            assert!(
                (part.vram_renorm[t] - expected_scale).abs() < 1e-5,
                "Adaptive-K tok {t} vram_renorm expected sqrt(ratio)={expected_scale}, got {}",
                part.vram_renorm[t]
            );
            let mut sum_t = 0.0f32;
            for list in [&part.vram_list, &part.ram_list, &part.ssd_list] {
                for e in list {
                    if (e.tok_mask & (1u8 << t)) != 0 {
                        sum_t += e.per_tok_weight[t];
                    }
                }
            }
            let expected_sum = (2.5f32 * expected_kept[t]).sqrt();
            assert!(
                (sum_t - expected_sum).abs() < 1e-5,
                "Adaptive-K tok {t} RMS-renormalized sum expected {expected_sum}, got {sum_t}"
            );
        }

        // Verify full `dispatch_layer` matches exact sequential reference on the renormalized partition!
        let (x_i8, x_sc, x_deq) = quantize_random_inputs(0xAD40_BEEF, 3);
        let mut y_got = vec![0.0f32; 3 * HIDDEN];
        let experts_for_gpu = &experts;
        let x_deq_for_gpu = &x_deq;
        let stats = dispatcher
            .dispatch_layer(
                0,
                &x_i8,
                &x_sc,
                &routed,
                |vram_exps| {
                    let mut out = vec![0.0f32; 3 * HIDDEN];
                    for e in vram_exps {
                        let kind = if e.tier == ExpertTier::VramQ2 { 2 } else { 4 };
                        eval_ref_masked(
                            kind,
                            &experts_for_gpu[e.expert_id],
                            x_deq_for_gpu,
                            e.tok_mask,
                            e.per_tok_weight,
                            128,
                            &mut out,
                        );
                    }
                    out
                },
                &mut y_got,
            )
            .expect("adaptive-k dispatch");
        assert_eq!(stats.vram_hits, 2);
        assert_eq!(stats.ram_hits, 3);
        assert_eq!(stats.ssd_misses, 2);
        assert_eq!(stats.ssd_dropped, 2);

        let mut y_ref = vec![0.0f32; 3 * HIDDEN];
        for list in [&part.vram_list, &part.ram_list, &part.ssd_list] {
            for e in list {
                let kind = match e.tier {
                    ExpertTier::VramQ4 | ExpertTier::RamQ4 => 4,
                    ExpertTier::RamQ3 => 3,
                    ExpertTier::VramQ2 | ExpertTier::RamQ2 | ExpertTier::RamQ2Half => 2,
                    ExpertTier::RamSign1 | ExpertTier::SsdQ2 => 1, // cold file is `.flact1`
                };
                eval_ref_masked(
                    kind,
                    &experts[e.expert_id],
                    &x_deq,
                    e.tok_mask,
                    e.per_tok_weight,
                    128,
                    &mut y_ref,
                );
            }
        }
        for t in 0..3 {
            let cos = cosine(
                &y_got[t * HIDDEN..(t + 1) * HIDDEN],
                &y_ref[t * HIDDEN..(t + 1) * HIDDEN],
            );
            assert!(
                cos > 0.9999,
                "Adaptive-K dispatch tok={t} cosine mismatch: {cos:.7}"
            );
        }
        assert_eq!(nvme.pool().available(), nvme.pool().capacity());
    }

    /// Exact portable scalar model of `axpy_q2_lut4_i8_masked` (including simulated 16-bit shift
    /// masking and `i8::checked_add` overflow assertions!) so Mac ARM64 and x86_64 both verify
    /// the bit-packing, LUT quantization accuracy, and strict signed-`i8` overflow freedom.
    fn axpy_q2_lut4_i8_model(
        b_rows: &[&[u8]],
        coeffs: [[f32; MAX_BATCH]; 4],
        count: usize,
        toks: &[usize],
        y_perm: &mut [f32],
    ) {
        if count == 0 {
            return;
        }
        // Simulate `_mm256_slli_epi16` and `_mm256_srli_epi16` on 32-byte chunks to prove
        // cross-byte shift spills are completely eliminated by `0x03` / `0x0C` masks!
        let slli_u16_32 = |src: &[u8; 32], sh: u32| -> [u8; 32] {
            let mut out = [0u8; 32];
            for k in 0..16 {
                let v = u16::from_le_bytes([src[2 * k], src[2 * k + 1]]) << sh;
                let b = v.to_le_bytes();
                out[2 * k] = b[0];
                out[2 * k + 1] = b[1];
            }
            out
        };
        let srli_u16_32 = |src: &[u8; 32], sh: u32| -> [u8; 32] {
            let mut out = [0u8; 32];
            for k in 0..16 {
                let v = u16::from_le_bytes([src[2 * k], src[2 * k + 1]]) >> sh;
                let b = v.to_le_bytes();
                out[2 * k] = b[0];
                out[2 * k + 1] = b[1];
            }
            out
        };

        for chunk in toks.chunks(4) {
            let nt_c = chunk.len();
            let mut luts01 = [[0i8; 16]; 4];
            let mut luts23 = [[0i8; 16]; 4];
            let mut inv_sc = [0.0f32; 4];
            let mut any_nz = false;
            for (st, &tok) in chunk.iter().enumerate() {
                let (l01, l23, isc) = build_q2_lut4_i8(&coeffs, count, tok);
                luts01[st] = l01;
                luts23[st] = l23;
                inv_sc[st] = isc;
                if isc != 0.0 {
                    any_nz = true;
                }
            }
            if !any_nz {
                continue;
            }

            let mut off = 0usize;
            while off < 1024 {
                let mut b0 = [0u8; 32];
                let mut b1 = [0u8; 32];
                let mut b2 = [0u8; 32];
                let mut b3 = [0u8; 32];
                b0.copy_from_slice(&b_rows[0][off..off + 32]);
                if count >= 2 {
                    b1.copy_from_slice(&b_rows[1][off..off + 32]);
                }
                if count >= 3 {
                    b2.copy_from_slice(&b_rows[2][off..off + 32]);
                }
                if count >= 4 {
                    b3.copy_from_slice(&b_rows[3][off..off + 32]);
                }

                let b0_hi = srli_u16_32(&b0, 4);
                let b1_hi = srli_u16_32(&b1, 4);
                let b2_hi = srli_u16_32(&b2, 4);
                let b3_hi = srli_u16_32(&b3, 4);

                let planes: [([u8; 32], [u8; 32], usize); 4] = [
                    // Plane 0: (b0 & 0x03) | ((b1 << 2) & 0x0C)
                    {
                        let s1 = slli_u16_32(&b1, 2);
                        let s3 = slli_u16_32(&b3, 2);
                        let mut i01 = [0u8; 32];
                        let mut i23 = [0u8; 32];
                        for l in 0..32 {
                            i01[l] = (b0[l] & 0x03) | (s1[l] & 0x0C);
                            i23[l] = (b2[l] & 0x03) | (s3[l] & 0x0C);
                        }
                        (i01, i23, 0)
                    },
                    // Plane 1: ((b0 >> 2) & 0x03) | (b1 & 0x0C)
                    {
                        let r0 = srli_u16_32(&b0, 2);
                        let r2 = srli_u16_32(&b2, 2);
                        let mut i01 = [0u8; 32];
                        let mut i23 = [0u8; 32];
                        for l in 0..32 {
                            i01[l] = (r0[l] & 0x03) | (b1[l] & 0x0C);
                            i23[l] = (r2[l] & 0x03) | (b3[l] & 0x0C);
                        }
                        (i01, i23, 32)
                    },
                    // Plane 2: (b0_hi & 0x03) | ((b1_hi << 2) & 0x0C)
                    {
                        let s1 = slli_u16_32(&b1_hi, 2);
                        let s3 = slli_u16_32(&b3_hi, 2);
                        let mut i01 = [0u8; 32];
                        let mut i23 = [0u8; 32];
                        for l in 0..32 {
                            i01[l] = (b0_hi[l] & 0x03) | (s1[l] & 0x0C);
                            i23[l] = (b2_hi[l] & 0x03) | (s3[l] & 0x0C);
                        }
                        (i01, i23, 64)
                    },
                    // Plane 3: ((b0_hi >> 2) & 0x03) | (b1_hi & 0x0C)
                    {
                        let r0 = srli_u16_32(&b0_hi, 2);
                        let r2 = srli_u16_32(&b2_hi, 2);
                        let mut i01 = [0u8; 32];
                        let mut i23 = [0u8; 32];
                        for l in 0..32 {
                            i01[l] = (r0[l] & 0x03) | (b1_hi[l] & 0x0C);
                            i23[l] = (r2[l] & 0x03) | (b3_hi[l] & 0x0C);
                        }
                        (i01, i23, 96)
                    },
                ];

                let ybase = off * 4;
                for (i01, i23, po) in &planes {
                    for st in 0..nt_c {
                        if inv_sc[st] == 0.0 {
                            continue;
                        }
                        let dst = &mut y_perm[chunk[st] * HIDDEN + ybase + po..chunk[st] * HIDDEN + ybase + po + 32];
                        for l in 0..32 {
                            let v01 = luts01[st][i01[l] as usize];
                            let w = if count <= 2 {
                                v01
                            } else {
                                let v23 = luts23[st][i23[l] as usize];
                                v01.checked_add(v23)
                                    .expect("Q2 LUT4 signed i8 addition must never wrap around!")
                            };
                            dst[l] += (w as f32) * inv_sc[st];
                        }
                    }
                }
                off += 32;
            }
        }
    }

    #[test]
    fn test_axpy_q2_lut4_i8_masked_precision_and_skewed_coeffs() {
        let exp = build_synthetic_expert(0x0210_7400);
        let b2 = exp.base2.view();
        let rows: [&[u8]; 4] = [
            b2.neuron_base2(3).1,
            b2.neuron_base2(19).1,
            b2.neuron_base2(127).1,
            b2.neuron_base2(1021).1,
        ];

        // 1. Verify B=1, 4, 8 across count=1..=4 with diverse coeff regimes including skewed
        //    `[50.0, -0.2, 0.05, 1.0]` and worst-case equal-saturation `[1.0, 1.0, 1.0, 1.0]`!
        let coeff_sets: &[(&str, [f32; 4])] = &[
            ("balanced", [1.35, -0.92, 0.67, -1.18]),
            ("skewed", [50.0, -0.2, 0.05, 1.0]),
            ("max_sat_pos", [1.0, 1.0, 1.0, 1.0]),
            ("max_sat_neg", [-3.7, -3.7, -3.7, -3.7]),
            ("all_zero", [0.0, 0.0, 0.0, 0.0]),
        ];

        for &(label, base_c) in coeff_sets {
            for &(batch, toks) in &[
                (1usize, &[0usize][..]),
                (4usize, &[0usize, 2, 3][..]),
                (8usize, &[0usize, 1, 3, 4, 6, 7][..]),
            ] {
                for count in 1..=4usize {
                    let mut coeffs = [[0.0f32; MAX_BATCH]; 4];
                    for m in 0..count {
                        for (st, &t) in toks.iter().enumerate() {
                            let scale = if label == "skewed" || label == "all_zero" {
                                1.0
                            } else {
                                1.0 + 0.17 * (st as f32) * (if (m + st) % 2 == 0 { 1.0 } else { -1.0 })
                            };
                            coeffs[m][t] = base_c[m] * scale;
                        }
                    }

                    let mut y_ref = vec![0.0f32; batch * HIDDEN];
                    for m in 0..count {
                        axpy_p23_scalar_masked::<false>(rows[m], None, coeffs[m], toks, &mut y_ref);
                    }

                    let mut y_model = vec![0.0f32; batch * HIDDEN];
                    axpy_q2_lut4_i8_model(&rows[..count], coeffs, count, toks, &mut y_model);

                    for t in 0..batch {
                        let got_t = &y_model[t * HIDDEN..(t + 1) * HIDDEN];
                        let ref_t = &y_ref[t * HIDDEN..(t + 1) * HIDDEN];
                        if !toks.contains(&t) || label == "all_zero" {
                            assert!(
                                got_t.iter().all(|&v| v == 0.0),
                                "Q2 LUT4 model {label} B={batch} count={count} tok={t} expected zero"
                            );
                        } else {
                            let cos = cosine(got_t, ref_t);
                            assert!(
                                cos > 0.9999,
                                "Q2 LUT4 model {label} B={batch} count={count} tok={t} cos={cos:.7}"
                            );
                        }
                    }

                    #[cfg(target_arch = "x86_64")]
                    if std::arch::is_x86_feature_detected!("avx2")
                        && std::arch::is_x86_feature_detected!("fma")
                    {
                        let mut b_ptrs = [ptr::null::<u8>(); 4];
                        for m in 0..count {
                            b_ptrs[m] = rows[m].as_ptr();
                        }
                        let mut y_simd = vec![0.0f32; batch * HIDDEN];
                        unsafe {
                            axpy_q2_lut4_i8_masked(b_ptrs, coeffs, count, toks, y_simd.as_mut_ptr());
                        }
                        for t in 0..batch {
                            let simd_t = &y_simd[t * HIDDEN..(t + 1) * HIDDEN];
                            let model_t = &y_model[t * HIDDEN..(t + 1) * HIDDEN];
                            let ref_t = &y_ref[t * HIDDEN..(t + 1) * HIDDEN];
                            if !toks.contains(&t) || label == "all_zero" {
                                assert!(simd_t.iter().all(|&v| v == 0.0));
                            } else {
                                let cos = cosine(simd_t, ref_t);
                                assert!(
                                    cos > 0.9999,
                                    "Q2 LUT4 SIMD {label} B={batch} count={count} tok={t} cos={cos:.7}"
                                );
                                let max_diff = simd_t
                                    .iter()
                                    .zip(model_t.iter())
                                    .map(|(a, b)| (a - b).abs())
                                    .fold(0.0f32, f32::max);
                                assert!(
                                    max_diff < 1e-3,
                                    "Q2 LUT4 SIMD vs model mismatch {label} B={batch} count={count} tok={t}: max_diff={max_diff}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_expert_parallel_q2_and_sign1_matches_reference() {
        // n_exp = 10, nt = 4 -> triggers the single-barrier Expert-Parallel fast path (`n_exp >= nt && n_exp >= 4`)!
        let n_exp = 10usize;
        let nt = 4usize;
        let experts: Vec<SyntheticExpertSet> = (0..n_exp)
            .map(|e| build_synthetic_expert(0xE9A4_0000 + (e as u64) * 71))
            .collect();
        let pool = CpuSpinPool::new(nt);
        let mut scratch = CpuScratch::new();
        let wts = [0.41f32, 0.73, 0.28, 0.89, 0.53, 0.64, 0.31, 0.77];
        let masks4 = [
            0b0001u8, 0b0011, 0b0101, 0b1111, 0b0010,
            0b1010, 0b0110, 0b0100, 0b1000, 0b1100,
        ];
        let masks8 = [
            0b0000_0011u8, 0b0000_1101, 0b0011_0010, 0b1111_0001, 0b0101_0101,
            0b1010_0010, 0b0001_1000, 0b0100_0100, 0b1000_1000, 0b0010_0001,
        ];

        for &(batch, masks, keep_k) in &[
            (4usize, &masks4[..], 256usize),
            (8usize, &masks8[..], 256usize),
            (4usize, &masks4[..], MOE_INTER), // full dense edge case (k == MOE_INTER)
        ] {
            let (x_i8, x_sc, x_deq) = quantize_random_inputs(0xE9A4_1000 + batch as u64 + keep_k as u64, batch);
            let xq = QuantInputBatch::from_canonical_i8_boxed(&x_i8, &x_sc);

            // Q2 single-barrier Expert-Parallel
            let q2_batch: Vec<_> = (0..n_exp)
                .map(|i| (experts[i].base2.view(), masks[i], wts))
                .collect();
            let mut y_q2 = vec![0.0f32; batch * HIDDEN];
            run_q2_cpu_masked_add(&pool, &mut scratch, &q2_batch, &xq, keep_k, nt, &mut y_q2);

            let mut y_q2_ref = vec![0.0f32; batch * HIDDEN];
            for i in 0..n_exp {
                eval_ref_masked(2, &experts[i], &x_deq, masks[i], wts, keep_k, &mut y_q2_ref);
            }
            for t in 0..batch {
                let cos = cosine(
                    &y_q2[t * HIDDEN..(t + 1) * HIDDEN],
                    &y_q2_ref[t * HIDDEN..(t + 1) * HIDDEN],
                );
                assert!(
                    cos > 0.9999,
                    "Expert-parallel Q2 B={batch} k={keep_k} tok={t} cosine too low: {cos:.7}"
                );
            }

            // Sign1 single-barrier Expert-Parallel
            let s1_batch: Vec<_> = (0..n_exp)
                .map(|i| (experts[i].sign1.view(), masks[i], wts))
                .collect();
            let mut y_s1 = vec![0.0f32; batch * HIDDEN];
            run_sign1_cpu_masked_add(&pool, &mut scratch, &s1_batch, &xq, keep_k, nt, &mut y_s1);

            let mut y_s1_ref = vec![0.0f32; batch * HIDDEN];
            for i in 0..n_exp {
                eval_ref_masked(1, &experts[i], &x_deq, masks[i], wts, keep_k, &mut y_s1_ref);
            }
            for t in 0..batch {
                let cos = cosine(
                    &y_s1[t * HIDDEN..(t + 1) * HIDDEN],
                    &y_s1_ref[t * HIDDEN..(t + 1) * HIDDEN],
                );
                assert!(
                    cos > 0.9999,
                    "Expert-parallel Sign1 B={batch} k={keep_k} tok={t} cosine too low: {cos:.7}"
                );
            }
        }
    }

    #[test]
    fn test_dynamic_q2_cache_promotion_eviction_and_aging() {
        // 8 experts: 0=VramQ4, 1=RamQ4, 2=RamQ3, 3=RamQ2 (ALL static/pinned!), 4..8=SsdQ2 (cold .flact2!)
        let n_exp = 8usize;
        let experts: Vec<SyntheticExpertSet> = (0..n_exp)
            .map(|e| build_synthetic_expert(0x02CA_0000 + (e as u64) * 61))
            .collect();

        // Smoke-test `OwnedBase2Expert::alloc_empty` + `from_buf` + `buf_mut`
        let mut empty_b2 = OwnedBase2Expert::alloc_empty(HIDDEN, MOE_INTER).unwrap();
        assert_eq!(empty_b2.byte_len(), BASE2_EXPERT_BYTES);
        assert_eq!(empty_b2.hidden(), HIDDEN);
        assert_eq!(empty_b2.inter(), MOE_INTER);
        empty_b2.buf_mut().as_mut_slice().copy_from_slice(experts[4].base2.as_bytes());
        assert_eq!(empty_b2.as_bytes(), experts[4].base2.as_bytes());
        let mut raw_buf = AlignedBounceBuf::alloc(BASE2_EXPERT_BYTES).unwrap();
        raw_buf.as_mut_slice().copy_from_slice(experts[5].base2.as_bytes());
        let from_buf_b2 = OwnedBase2Expert::from_buf(raw_buf, HIDDEN, MOE_INTER).unwrap();
        assert_eq!(from_buf_b2.as_bytes(), experts[5].base2.as_bytes());
        // Smoke-test `insert_q2_pooled` into a standalone store
        let mut tmp_store = CpuRamExpertStore::new(1, n_exp);
        tmp_store.allocate_q2_pool(0, 1).unwrap();
        let slot_id = tmp_store.insert_q2_pooled(0, 5, from_buf_b2).unwrap();
        assert_eq!(slot_id, 0);
        assert!(tmp_store.contains_q2_pooled(0, 5));
        assert_eq!(tmp_store.q2_resident_count(0), 1);

        // Write real `.flact2` file for `NvmeColdReader`
        let tmp_v2 = std::env::temp_dir().join(format!(
            "flact_dyn_q2_{}_v2.flact2",
            std::process::id()
        ));
        let _cleanup_v2 = TempFileGuard(tmp_v2.clone());
        let compiled_list: Vec<CompiledExpertV2> = experts
            .iter()
            .map(|e| CompiledExpertV2 {
                imp: e.compiled.imp.clone(),
                gate_sc2: e.compiled.gate_sc2.clone(),
                up_sc2: e.compiled.up_sc2.clone(),
                dn_sc2: e.compiled.dn_sc2.clone(),
                gate_base2: e.compiled.gate_base2.clone(),
                up_base2: e.compiled.up_base2.clone(),
                dn_base2: e.compiled.dn_base2.clone(),
                gate_sc3: e.compiled.gate_sc3.clone(),
                up_sc3: e.compiled.up_sc3.clone(),
                dn_sc3: e.compiled.dn_sc3.clone(),
                gate_lsb1: e.compiled.gate_lsb1.clone(),
                up_lsb1: e.compiled.up_lsb1.clone(),
                dn_lsb1: e.compiled.dn_lsb1.clone(),
            })
            .collect();
        let router_w = vec![0.0f32; n_exp * HIDDEN];
        let router_b = vec![0.0f32; n_exp];
        write_layer_v2(
            &tmp_v2,
            0,
            HIDDEN as u32,
            MOE_INTER as u32,
            4,
            11,
            22,
            &router_w,
            &router_b,
            &compiled_list,
        )
        .expect("write temp .flact2");

        let mut residency = ModelResidency::new_uniform(1, n_exp, ExpertTier::SsdQ2);
        residency.set_tier(0, 0, ExpertTier::VramQ4, 0);
        residency.set_tier(0, 1, ExpertTier::RamQ4, 0);
        residency.set_tier(0, 2, ExpertTier::RamQ3, 0);
        residency.set_tier(0, 3, ExpertTier::RamQ2, 0);

        let mut ram_store = CpuRamExpertStore::new(1, n_exp);
        ram_store.insert_q4(0, 1, Arc::new(CpuQ4Expert::from_blob(experts[1].q4.as_bytes()).unwrap()));
        ram_store.insert_q3(
            0,
            2,
            Arc::new(OwnedBase2Expert::from_view(experts[2].base2.view()).unwrap()),
            Arc::new(OwnedLsb1Expert::from_view(experts[2].lsb1.view()).unwrap()),
        );
        ram_store.insert_q2(
            0,
            3,
            Arc::new(OwnedBase2Expert::from_view(experts[3].base2.view()).unwrap()),
        );
        let static_bytes = ram_store.resident_bytes();
        // Pre-allocate dynamic Q2 pool with capacity = 2 slots!
        ram_store.allocate_q2_pools_all(2).unwrap();
        assert_eq!(ram_store.q2_pool_capacity(0), 2);
        assert_eq!(ram_store.q2_resident_count(0), 0);
        assert_eq!(ram_store.resident_bytes(), static_bytes + 2 * BASE2_EXPERT_BYTES);

        let mut nvme_v2 = NvmeColdReader::new(4, 6).unwrap();
        nvme_v2.register_layer_file(0, &tmp_v2).unwrap();
        let nvme_v2 = Arc::new(nvme_v2);
        let cpu_pool = Arc::new(CpuSpinPool::new(4));

        // `new_mutable` auto-enables `dynamic_q2_cache` because `q2_pool_capacity(0) > 0`!
        let mut dispatcher = TierDispatcher::new_mutable(
            residency,
            ram_store,
            Some(Arc::clone(&nvme_v2)),
            Arc::clone(&cpu_pool),
            DispatcherConfig::default()
                .with_keep_k(128)
                .with_cpu_threads(4)
                .with_max_ssd_misses(None),
        )
        .with_sign1_aging_interval(8);
        assert!(dispatcher.dynamic_q2_cache_enabled());
        assert!(!dispatcher.dynamic_sign1_cache_enabled());
        let residency = Arc::clone(dispatcher.residency());
        let ram_store = Arc::clone(dispatcher.ram_store());

        let (x_i8, x_sc, x_deq) = quantize_random_inputs(0x02CA_5678, 1);
        let mut y = vec![0.0f32; HIDDEN];

        // 1. Cold miss on expert 4 -> read from `.flact2` and O(1) zero-copy swapped into Q2 pool!
        let st1 = dispatcher
            .dispatch_layer(0, &x_i8, &x_sc, &[vec![(3, 1.0), (4, 1.5)]], |_| vec![0.0; HIDDEN], &mut y)
            .unwrap();
        assert_eq!(st1.ram_hits, 1);
        assert_eq!(st1.ssd_misses, 1);
        assert_eq!(residency.tier(0, 4), ExpertTier::RamQ2);
        assert!(ram_store.contains_q2_pooled(0, 4));
        assert!(ram_store.contains(0, 4));
        assert_eq!(ram_store.q2_resident_count(0), 1);
        assert_eq!(dispatcher.dynamic_cache_stats().promotions, 1);
        assert_eq!(dispatcher.dynamic_cache_stats().zero_copy_swaps, 1);
        assert_eq!(dispatcher.dynamic_cache_stats().evictions, 0);

        // Verify numerical match against exact Q2 reference for static 3 + cold-promoted 4!
        let mut y_ref = vec![0.0f32; HIDDEN];
        let mut w3 = [0.0f32; MAX_BATCH];
        w3[0] = 1.0;
        let mut w4 = [0.0f32; MAX_BATCH];
        w4[0] = 1.5;
        eval_ref_masked(2, &experts[3], &x_deq, 1, w3, 128, &mut y_ref);
        eval_ref_masked(2, &experts[4], &x_deq, 1, w4, 128, &mut y_ref);
        assert!(cosine(&y, &y_ref) > 0.9999);

        // 2. Re-dispatch static 3 + dynamically cached 4 three times -> 0 SSD misses, 2 RAM hits, exact match!
        for _ in 0..3 {
            let st_hit = dispatcher
                .dispatch_layer(0, &x_i8, &x_sc, &[vec![(3, 1.0), (4, 1.5)]], |_| vec![0.0; HIDDEN], &mut y)
                .unwrap();
            assert_eq!(st_hit.ssd_misses, 0);
            assert_eq!(st_hit.ram_hits, 2);
            assert!(cosine(&y, &y_ref) > 0.9999);
        }

        // 3. Cold miss on expert 5 -> fills second free slot (capacity=2), zero-copy swap, no eviction!
        let st2 = dispatcher
            .dispatch_layer(0, &x_i8, &x_sc, &[vec![(5, 2.5)]], |_| vec![0.0; HIDDEN], &mut y)
            .unwrap();
        assert_eq!(st2.ssd_misses, 1);
        assert_eq!(residency.tier(0, 5), ExpertTier::RamQ2);
        assert_eq!(ram_store.q2_resident_count(0), 2);
        assert_eq!(dispatcher.dynamic_cache_stats().promotions, 2);
        assert_eq!(dispatcher.dynamic_cache_stats().zero_copy_swaps, 2);
        assert_eq!(dispatcher.dynamic_cache_stats().evictions, 0);

        // 4. Cold miss on expert 6 -> pool is full (4 has hits=4, 5 has hits=1).
        //    First cold miss (`hits = 1 < 2`) is blocked by the 2-hit TinyLFU admission filter;
        //    second cold miss (`hits = 2 > 1`) MUST evict expert 5!
        let st3a = dispatcher
            .dispatch_layer(0, &x_i8, &x_sc, &[vec![(6, 2.5)]], |_| vec![0.0; HIDDEN], &mut y)
            .unwrap();
        assert_eq!(st3a.ssd_misses, 1);
        assert_eq!(residency.tier(0, 6), ExpertTier::SsdQ2);
        assert_eq!(residency.tier(0, 5), ExpertTier::RamQ2);
        assert_eq!(dispatcher.dynamic_cache_stats().promotions, 2);
        assert_eq!(dispatcher.dynamic_cache_stats().evictions, 0);

        let st3b = dispatcher
            .dispatch_layer(0, &x_i8, &x_sc, &[vec![(6, 2.5)]], |_| vec![0.0; HIDDEN], &mut y)
            .unwrap();
        assert_eq!(st3b.ssd_misses, 1);
        assert_eq!(residency.tier(0, 6), ExpertTier::RamQ2);
        assert_eq!(residency.tier(0, 4), ExpertTier::RamQ2);
        assert_eq!(residency.tier(0, 5), ExpertTier::SsdQ2);
        assert!(!ram_store.contains_q2_pooled(0, 5));
        assert_eq!(dispatcher.dynamic_cache_stats().promotions, 3);
        assert_eq!(dispatcher.dynamic_cache_stats().zero_copy_swaps, 3);
        assert_eq!(dispatcher.dynamic_cache_stats().evictions, 1);
        // Pinned VRAM & static RAM tiers (including static RamQ2 expert 3!) MUST NEVER be evicted!
        assert_eq!(residency.tier(0, 0), ExpertTier::VramQ4);
        assert_eq!(residency.tier(0, 1), ExpertTier::RamQ4);
        assert_eq!(residency.tier(0, 2), ExpertTier::RamQ3);
        assert_eq!(residency.tier(0, 3), ExpertTier::RamQ2);
        assert!(ram_store.get(0, 3).is_some());

        // 5. Periodic hit-counter aging (`interval = 8`): pump 6 and static 1 without touching 4.
        let hits_4_before = residency.layer(0).unwrap().entries[4].hits();
        assert!(hits_4_before >= 4);
        for _ in 0..10 {
            dispatcher
                .dispatch_layer(0, &x_i8, &x_sc, &[vec![(1, 1.0), (6, 1.5)]], |_| vec![0.0; HIDDEN], &mut y)
                .unwrap();
        }
        assert!(dispatcher.dynamic_cache_stats().aging_passes >= 1);
        let hits_4_after = residency.layer(0).unwrap().entries[4].hits();
        let hits_6_after = residency.layer(0).unwrap().entries[6].hits();
        assert!(hits_4_after < hits_4_before);
        assert!(hits_6_after > hits_4_after);

        // Cold miss on expert 7: 1st miss (`hits = 1 < 2`) is blocked by TinyLFU; 2nd miss
        // (`hits = 2 > hits_4_after == 1`) MUST evict stale 4 (NOT hot 6, NOT static RamQ2 3)!
        dispatcher
            .dispatch_layer(0, &x_i8, &x_sc, &[vec![(7, 2.5)]], |_| vec![0.0; HIDDEN], &mut y)
            .unwrap();
        assert_eq!(residency.tier(0, 7), ExpertTier::SsdQ2);
        assert_eq!(residency.tier(0, 4), ExpertTier::RamQ2);
        dispatcher
            .dispatch_layer(0, &x_i8, &x_sc, &[vec![(7, 2.5)]], |_| vec![0.0; HIDDEN], &mut y)
            .unwrap();
        assert_eq!(residency.tier(0, 7), ExpertTier::RamQ2);
        assert_eq!(residency.tier(0, 6), ExpertTier::RamQ2);
        assert_eq!(residency.tier(0, 4), ExpertTier::SsdQ2);
        assert_eq!(residency.tier(0, 3), ExpertTier::RamQ2);
        assert!(ram_store.get(0, 3).is_some());
        assert_eq!(dispatcher.dynamic_cache_stats().zero_copy_swaps, 4);
        assert_eq!(nvme_v2.pool().available(), nvme_v2.pool().capacity());
    }

    #[test]
    fn test_spin_limit_default_and_update_from_canonical_i8_opt() {
        if std::env::var("FLACT_SPIN_ITERS").is_err() {
            assert_eq!(pool_spin_limit(), 50_000);
        }

        let (x_i8, x_sc, _) = quantize_random_inputs(0x5110_0401, 4);
        let mut xq_full = QuantInputBatch::boxed_zeroed();
        xq_full.update_from_canonical_i8(&x_i8, &x_sc);

        let mut xq_no_q4 = QuantInputBatch::boxed_zeroed();
        for t in 0..4 {
            xq_no_q4.x_q4[t].fill(0x5Ai8);
        }
        xq_no_q4.update_from_canonical_i8_opt(&x_i8, &x_sc, false);
        assert_eq!(xq_no_q4.batch, 4);
        for t in 0..4 {
            assert_eq!(xq_no_q4.sum_x[t], xq_full.sum_x[t]);
            assert_eq!(xq_no_q4.inv_sc[t], xq_full.inv_sc[t]);
            assert_eq!(xq_no_q4.x_p23[t], xq_full.x_p23[t]);
            // Q4 permutation was cleanly skipped when `need_q4 == false`.
            assert!(xq_no_q4.x_q4[t].iter().all(|&v| v == 0x5Ai8));
        }

        xq_no_q4.update_from_canonical_i8_opt(&x_i8, &x_sc, true);
        for t in 0..4 {
            assert_eq!(xq_no_q4.x_q4[t], xq_full.x_q4[t]);
        }
    }

    #[test]
    fn test_hybrid_rank_policy_sacred_upgrades_and_spec_renorm_cap() {
        // 32 experts so we can construct realistic 4-token Top-8 batches without collisions.
        let n_exp = 32usize;
        let cpu_pool = Arc::new(CpuSpinPool::new(2));

        // --- Part A: Rank #1 (t=0..3) & Rank #2 (t=0,1) in RamSign1 upgrade to ssd_list and
        //     survive max_ssd_cap = 0, while Ranks #3..#8 (and spec Rank #2 < 0.18) stay in ram_list! ---
        let mut residency_a = ModelResidency::new_uniform(1, n_exp, ExpertTier::RamSign1);
        let mut ram_store_a = CpuRamExpertStore::new(1, n_exp);
        ram_store_a.allocate_sign1_pool(0, n_exp).unwrap();
        let dummy_s1 = OwnedSign1Expert::alloc_empty(HIDDEN, MOE_INTER).unwrap();
        for eid in 0..n_exp {
            let slot = ram_store_a
                .insert_sign1(
                    0,
                    eid,
                    OwnedSign1Expert::from_bytes(dummy_s1.as_bytes(), HIDDEN, MOE_INTER).unwrap(),
                )
                .unwrap();
            residency_a.set_tier(0, eid, ExpertTier::RamSign1, slot);
        }

        let policy = HybridRankPolicy::default();
        let ak_zero_cap = AdaptiveKConfig {
            tau_min: 0.15,
            tau_cov: 0.65,
            max_ssd_cap: 0,
        };
        let dispatcher_a = TierDispatcher::new(
            Arc::new(residency_a),
            Arc::new(ram_store_a),
            None,
            Arc::clone(&cpu_pool),
            DispatcherConfig::default(),
        )
        .with_adaptive_k(Some(ak_zero_cap))
        .with_hybrid_rank_policy(Some(policy));
        assert_eq!(dispatcher_a.hybrid_rank_policy(), Some(policy));

        // Deliberately pass UNSORTED Top-8 routes for B=4 (orig_sum = 1.0 per token):
        //   t=0 (anchor): Rank #1=0 (0.24, sacred), Rank #2=1 (0.15, sacred), Ranks #3..#8=2..7 (0.12,0.11,0.10,0.10,0.09,0.09)
        //   t=1 (anchor): Rank #1=8 (0.23, sacred), Rank #2=9 (0.15, sacred), Ranks #3..#8=10..15 (0.12,0.11,0.10,0.10,0.10,0.09)
        //   t=2 (spec):   Rank #1=16 (0.22, sacred), Rank #2=17 (0.15 < 0.18, NOT sacred!), Ranks #3..#8=18..23 (0.13,0.11,0.10,0.10,0.10,0.09)
        //   t=3 (spec):   Rank #1=24 (0.21, sacred), Rank #2=25 (0.15 < 0.18, NOT sacred!), Ranks #3..#8=26..31 (0.13,0.12,0.10,0.10,0.10,0.09)
        let routed_a: [Vec<(usize, f32)>; 4] = [
            vec![
                (7, 0.09), (2, 0.12), (5, 0.10), (1, 0.15),
                (6, 0.09), (0, 0.24), (4, 0.10), (3, 0.11),
            ],
            vec![
                (15, 0.09), (14, 0.10), (9, 0.15), (12, 0.10),
                (8, 0.23), (11, 0.11), (10, 0.12), (13, 0.10),
            ],
            vec![
                (23, 0.09), (22, 0.10), (17, 0.15), (20, 0.10),
                (19, 0.11), (16, 0.22), (18, 0.13), (21, 0.10),
            ],
            vec![
                (31, 0.09), (30, 0.10), (25, 0.15), (28, 0.10),
                (27, 0.12), (26, 0.13), (24, 0.21), (29, 0.10),
            ],
        ];

        let part_a = dispatcher_a.partition_batch(0, &routed_a);
        // Sacred set = {0, 1, 8, 9, 16, 24} (6 experts) — ALL upgraded and survive max_ssd_cap = 0!
        let mut ssd_ids: Vec<usize> = part_a.ssd_list.iter().map(|e| e.expert_id).collect();
        ssd_ids.sort_unstable();
        assert_eq!(ssd_ids, vec![0, 1, 8, 9, 16, 24]);
        assert_eq!(part_a.ssd_sacred_count, 6);
        assert_eq!(part_a.sacred_upgrades, 6);
        assert_eq!(part_a.ssd_dropped, 0);
        // All remaining 26 experts (Ranks #3..#8 + spec Rank #2 < 0.18) stay in ram_list (`RamSign1`)!
        assert_eq!(part_a.ram_list.len(), 26);
        assert_eq!(part_a.sign1_hits, 26);
        assert!(part_a.ram_list.iter().all(|e| e.tier == ExpertTier::RamSign1));
        assert!(part_a.ssd_list.iter().all(|e| e.tier == ExpertTier::SsdQ2));

        // --- Part B: Speculative t>=2 tail misses dropped, shared Rank #6 CANNOT evict t=0 Rank #1,
        //     and anchor t=0 rescues highest-weight dropped misses so `renorm[0] <= max_renorm (1.30)`! ---
        let mut residency_b = ModelResidency::new_uniform(1, n_exp, ExpertTier::SsdQ2);
        // Fast VRAM experts for t=1,2,3 (eids 20..25)
        for (slot, eid) in (20..26).enumerate() {
            residency_b.set_tier(0, eid, ExpertTier::VramQ4, slot as u32);
        }
        let dispatcher_b = TierDispatcher::new(
            Arc::new(residency_b),
            Arc::new(CpuRamExpertStore::new(1, n_exp)),
            None,
            Arc::clone(&cpu_pool),
            DispatcherConfig::default(),
        )
        .with_adaptive_k(Some(AdaptiveKConfig {
            tau_min: 0.15,
            tau_cov: 0.65,
            max_ssd_cap: 1, // Deliberately tiny cap to test sacred protection + anchor max_renorm rescue!
        }))
        .with_hybrid_rank_policy(Some(HybridRankPolicy::default()));

        // t=0 (anchor): ALL 8 experts on SSD (`orig_sum = 1.0`):
        //   Rank #1 = 0 (0.26, sacred), Rank #2 = 1 (0.15, sacred),
        //   non-sacred tails: 2 (0.12), 3 (0.11), 4 (0.10), 5 (0.10), 6 (0.08), 7 (0.08)
        //   Sacred sum = 0.41 -> renorm would be 2.44 > 1.30!
        //   Rescue must add 2 (0.12 -> 0.53), 3 (0.11 -> 0.64), 4 (0.10 -> 0.74), 5 (0.10 -> 0.84 -> 1.0/0.84 = 1.190 <= 1.30)!
        // t=1 (anchor): VRAM {20 (0.45), 21 (0.37)} (M_fast = 0.82 >= 0.65, 1/0.82 = 1.22 <= 1.30),
        //   non-sacred SSD tails: 10 (0.10), 11 (0.08) -> dropped!
        // t=2 (spec): VRAM {22 (0.44), 23 (0.40)} (M_fast = 0.84 >= spec_tau_cov 0.78),
        //   non-sacred SSD tails: 10 (0.09), 12 (0.07) -> dropped!
        // t=3 (spec): VRAM {24 (0.44), 25 (0.40)} (M_fast = 0.84 >= spec_tau_cov 0.78),
        //   non-sacred SSD tails: 10 (0.09), 13 (0.07) -> dropped!
        // Note: shared non-sacred expert `10` has batch total_weight = 0.10 + 0.09 + 0.09 = 0.28 > t=0 Rank #1 (0.26)!
        let routed_b: [Vec<(usize, f32)>; 4] = [
            vec![(0, 0.26), (1, 0.15), (2, 0.12), (3, 0.11), (4, 0.10), (5, 0.10), (6, 0.08), (7, 0.08)],
            vec![(20, 0.45), (21, 0.37), (10, 0.10), (11, 0.08)],
            vec![(22, 0.44), (23, 0.40), (10, 0.09), (12, 0.07)],
            vec![(24, 0.44), (25, 0.40), (10, 0.09), (13, 0.07)],
        ];

        let part_b = dispatcher_b.partition_batch(0, &routed_b);
        // Sacred front prefix MUST contain {0, 1} (never evicted by shared Rank #6 expert 10!)
        assert_eq!(part_b.ssd_sacred_count, 2);
        let sacred_ids: Vec<usize> = part_b.ssd_list[..part_b.ssd_sacred_count]
            .iter()
            .map(|e| e.expert_id)
            .collect();
        assert_eq!(sacred_ids, vec![0, 1]);
        // Shared speculative tail expert 10 and tail experts 11, 12, 13, 6, 7 MUST be dropped!
        let all_ssd_ids: Vec<usize> = part_b.ssd_list.iter().map(|e| e.expert_id).collect();
        assert!(!all_ssd_ids.contains(&10), "shared Rank #6 tail must not evict or sneak in: {all_ssd_ids:?}");
        assert!(!all_ssd_ids.contains(&12));
        assert!(!all_ssd_ids.contains(&13));
        assert_eq!(part_b.ssd_dropped, 6); // 6, 7, 10, 11, 12, 13
        // Anchor tokens t=0,1 MUST strictly satisfy mass ratio `<= 1.30` (so RMS-preserving
        // `vram_renorm[t] = sqrt(ratio) <= sqrt(1.30)`!).
        let max_sqrt_renorm = 1.30_f32.sqrt();
        assert!(
            part_b.vram_renorm[0] <= max_sqrt_renorm + 1e-6,
            "anchor t=0 sqrt-renorm exceeded sqrt(1.30)={max_sqrt_renorm}: {}",
            part_b.vram_renorm[0]
        );
        assert!(
            part_b.vram_renorm[1] <= max_sqrt_renorm + 1e-6,
            "anchor t=1 sqrt-renorm exceeded sqrt(1.30)={max_sqrt_renorm}: {}",
            part_b.vram_renorm[1]
        );
        // Verify exact RMS-preserving `sqrt(orig_sum / kept_sum)` weight sums across all 4 tokens!
        // Kept sums before renorm: tok 0 = 0.84, tok 1 = 0.82, tok 2 = 0.84, tok 3 = 0.84.
        let expected_kept_b = [0.84f32, 0.82, 0.84, 0.84];
        for t in 0..4 {
            let expected_scale = (1.0f32 / expected_kept_b[t]).sqrt();
            assert!(
                (part_b.vram_renorm[t] - expected_scale).abs() < 1e-5,
                "tok {t} vram_renorm={} expected {expected_scale}",
                part_b.vram_renorm[t]
            );
            let mut sum_t = 0.0f32;
            for list in [&part_b.vram_list, &part_b.ram_list, &part_b.ssd_list] {
                for e in list {
                    if (e.tok_mask & (1u8 << t)) != 0 {
                        sum_t += e.per_tok_weight[t];
                    }
                }
            }
            let expected_sum = (1.0f32 * expected_kept_b[t]).sqrt();
            assert!(
                (sum_t - expected_sum).abs() < 1e-5,
                "tok {t} weight sum={sum_t} expected {expected_sum}"
            );
        }
    }

    #[test]
    fn test_no_drop_rank_uses_non_sacred_sign1_and_preserves_ram_sign1() {
        let n_exp = 16usize;
        let cpu_pool = Arc::new(CpuSpinPool::new(2));
        let mut residency = ModelResidency::new_uniform(1, n_exp, ExpertTier::SsdQ2);
        let mut ram_store = CpuRamExpertStore::new(1, n_exp);
        ram_store.allocate_sign1_pool(0, 1).unwrap();
        let dummy_s1 = OwnedSign1Expert::alloc_empty(HIDDEN, MOE_INTER).unwrap();
        let s1_slot = ram_store.insert_sign1(0, 2, dummy_s1).unwrap();
        // Expert 2 sits in RamSign1; Experts 0, 1, 3, 4.. sit on SsdQ2.
        residency.set_tier(0, 2, ExpertTier::RamSign1, s1_slot);
        residency.set_tier(0, 5, ExpertTier::VramQ2, 0);
        residency.set_tier(0, 6, ExpertTier::VramQ2, 1);

        let dispatcher = TierDispatcher::new(
            Arc::new(residency),
            Arc::new(ram_store),
            None,
            cpu_pool,
            DispatcherConfig::default(),
        )
        .with_adaptive_k(Some(AdaptiveKConfig {
            tau_min: 0.14,
            tau_cov: 0.80,
            max_ssd_cap: 0,
        }))
        .with_hybrid_rank_policy(Some(HybridRankPolicy {
            sacred_q2_rank_all: u8::MAX,
            sacred_q2_frac_all: 1.0,
            anchor_tokens: 1,
            sacred_q2_rank_anchor: 0,
            sacred_q2_frac_anchor: 0.25,
            spec_tau_min: 0.16,
            spec_tau_cov: 0.78,
            max_renorm: 1.45,
            use_sign1_for_non_sacred_ssd: true,
            no_drop_rank_all: 0,
            upgrade_q2_half_tokens: 1,
        }));

        // t=0 (anchor): Rank #1 = 0 (SsdQ2 -> sacred Q2!), plus VRAM {5, 6} so renorm <= 1.45
        // t=1 (spec):   Rank #1 = 2 (RamSign1 -> must STAY in ram_list, 0 sacred upgrades!)
        // t=2 (spec):   Rank #1 = 3 (SsdQ2 -> no_drop_ssd, placed AFTER ssd_sacred_count so `.flact1`!)
        //               tail = 4 (SsdQ2 -> dropped because max_ssd_cap = 0!)
        let routed: [Vec<(usize, f32)>; 3] = [
            vec![(0, 0.30), (5, 0.40), (6, 0.30)],
            vec![(2, 0.35), (5, 0.35), (6, 0.30)],
            vec![(3, 0.35), (5, 0.35), (6, 0.20), (4, 0.10)],
        ];

        let part = dispatcher.partition_batch(0, &routed);
        // Only t=0 Rank #1 (eid 0) is sacred Q2; t=2 Rank #1 (eid 3) sits AFTER `ssd_sacred_count`!
        assert_eq!(part.ssd_sacred_count, 1);
        assert_eq!(part.ssd_list.len(), 2);
        assert_eq!(part.ssd_list[0].expert_id, 0);
        assert_eq!(part.ssd_list[1].expert_id, 3);
        assert!(!part.ssd_list[1].is_primary);
        // t=1 Rank #1 (eid 2 in RamSign1) was NOT upgraded to SSD!
        assert_eq!(part.sacred_upgrades, 0);
        assert_eq!(part.sign1_hits, 1);
        assert_eq!(part.ram_list.len(), 1);
        assert_eq!(part.ram_list[0].expert_id, 2);
        // Tail eid 4 was dropped, while Rank #1 across ALL tokens was never dropped!
        assert_eq!(part.ssd_dropped, 1);
        assert_eq!(part.dropped_rank0_mask, 0);
    }

    #[test]
    fn test_hybrid_ram_sign1_to_ram_q2_promotion_and_slot_reuse() {
        // 6 synthetic experts:
        //   0 = VramQ4, 1 = RamQ2 (static), 2 & 3 = RamSign1 (pool cap=2, FULL!), 4 & 5 = SsdQ2
        let n_exp = 6usize;
        let experts: Vec<SyntheticExpertSet> = (0..n_exp)
            .map(|e| build_synthetic_expert(0x4B1D_0000 + (e as u64) * 53))
            .collect();

        let tmp_v2 = std::env::temp_dir().join(format!(
            "flact_hybrid_prom_{}_v2.flact2",
            std::process::id()
        ));
        let _cleanup_v2 = TempFileGuard(tmp_v2.clone());
        let compiled_list: Vec<CompiledExpertV2> = experts
            .iter()
            .map(|e| CompiledExpertV2 {
                imp: e.compiled.imp.clone(),
                gate_sc2: e.compiled.gate_sc2.clone(),
                up_sc2: e.compiled.up_sc2.clone(),
                dn_sc2: e.compiled.dn_sc2.clone(),
                gate_base2: e.compiled.gate_base2.clone(),
                up_base2: e.compiled.up_base2.clone(),
                dn_base2: e.compiled.dn_base2.clone(),
                gate_sc3: e.compiled.gate_sc3.clone(),
                up_sc3: e.compiled.up_sc3.clone(),
                dn_sc3: e.compiled.dn_sc3.clone(),
                gate_lsb1: e.compiled.gate_lsb1.clone(),
                up_lsb1: e.compiled.up_lsb1.clone(),
                dn_lsb1: e.compiled.dn_lsb1.clone(),
            })
            .collect();
        write_layer_v2(
            &tmp_v2,
            0,
            HIDDEN as u32,
            MOE_INTER as u32,
            4,
            11,
            22,
            &vec![0.0f32; n_exp * HIDDEN],
            &vec![0.0f32; n_exp],
            &compiled_list,
        )
        .expect("write temp .flact2");

        let mut residency = ModelResidency::new_uniform(1, n_exp, ExpertTier::SsdQ2);
        residency.set_tier(0, 0, ExpertTier::VramQ4, 0);
        residency.set_tier(0, 1, ExpertTier::RamQ2, 0);

        let mut ram_store = CpuRamExpertStore::new(1, n_exp);
        ram_store.insert_q2(
            0,
            1,
            Arc::new(OwnedBase2Expert::from_view(experts[1].base2.view()).unwrap()),
        );
        ram_store.allocate_q2_pool(0, 2).unwrap();
        ram_store.allocate_sign1_pool(0, 2).unwrap();
        // Fill BOTH Sign1 slots with experts 2 & 3.
        let s2 = ram_store
            .insert_sign1(
                0,
                2,
                OwnedSign1Expert::from_bytes(experts[2].sign1.as_bytes(), HIDDEN, MOE_INTER).unwrap(),
            )
            .unwrap();
        let s3 = ram_store
            .insert_sign1(
                0,
                3,
                OwnedSign1Expert::from_bytes(experts[3].sign1.as_bytes(), HIDDEN, MOE_INTER).unwrap(),
            )
            .unwrap();
        residency.set_tier(0, 2, ExpertTier::RamSign1, s2);
        residency.set_tier(0, 3, ExpertTier::RamSign1, s3);
        assert_eq!(ram_store.sign1_resident_count(0), 2);
        assert_eq!(ram_store.q2_resident_count(0), 0);

        let mut nvme = NvmeColdReader::new(4, 6).unwrap();
        nvme.register_layer_file(0, &tmp_v2).unwrap();
        let nvme = Arc::new(nvme);
        let cpu_pool = Arc::new(CpuSpinPool::new(4));

        let mut dispatcher = TierDispatcher::new_mutable(
            residency,
            ram_store,
            Some(Arc::clone(&nvme)),
            Arc::clone(&cpu_pool),
            DispatcherConfig::default()
                .with_keep_k(128)
                .with_cpu_threads(4),
        )
        .with_hybrid_rank_policy(Some(HybridRankPolicy::default()));
        assert!(dispatcher.dynamic_q2_cache_enabled());
        assert!(dispatcher.dynamic_sign1_cache_enabled());
        let residency = Arc::clone(dispatcher.residency());
        let ram_store = Arc::clone(dispatcher.ram_store());

        // Step 1: Route B=1 (t=0 anchor) with Rank #1 = expert 2 (RamSign1 -> sacred upgrade to .flact2 Q2!),
        //         Rank #2 = expert 1 (static RamQ2), Rank #3 = expert 3 (RamSign1, non-sacred -> 0 SSD!).
        //         Note: no RamQ4 experts -> also exercises `need_q4 = false` + pre-submitted NVMe overlap!
        let (x_i8, x_sc, x_deq) = quantize_random_inputs(0x4B1D_1111, 1);
        let route1 = [vec![(3, 0.10f32), (2, 0.55f32), (1, 0.35f32)]];
        let mut y1 = vec![0.0f32; HIDDEN];
        let st1 = dispatcher
            .dispatch_layer_split_gpu(
                0,
                &x_i8,
                &x_sc,
                &route1,
                |_vram| (),
                |()| Vec::new(),
                &mut y1,
            )
            .expect("hybrid dispatch 1");
        assert_eq!(st1.ssd_misses, 1); // ONLY sacred expert 2 upgraded!
        assert_eq!(st1.ram_hits, 2); // static RamQ2 (1) + non-sacred RamSign1 (3)
        assert_eq!(dispatcher.dynamic_cache_stats().sacred_upgrades, 1);
        assert_eq!(dispatcher.dynamic_cache_stats().sign1_hits, 1);
        assert_eq!(dispatcher.dynamic_cache_stats().promotions, 1);
        assert_eq!(dispatcher.dynamic_cache_stats().zero_copy_swaps, 1);
        assert_eq!(dispatcher.dynamic_cache_stats().evictions, 0);

        // Verify clean `RamSign1 -> RamQ2` promotion with ZERO leaked Sign1 slot or stale tier!
        assert_eq!(residency.tier(0, 2), ExpertTier::RamQ2);
        assert!(ram_store.contains_q2_pooled(0, 2));
        assert!(!ram_store.contains_sign1(0, 2));
        assert_eq!(ram_store.q2_resident_count(0), 1);
        assert_eq!(ram_store.sign1_resident_count(0), 1); // Expert 2's old Sign1 slot was freed!
        assert_eq!(residency.tier(0, 3), ExpertTier::RamSign1);
        assert!(ram_store.contains_sign1(0, 3));

        // Verify numerical accuracy matches exact reference (expert 2 = Q2, expert 1 = Q2, expert 3 = Sign1)!
        let mut y_ref = vec![0.0f32; HIDDEN];
        let mut w = [0.0f32; MAX_BATCH];
        w[0] = 0.55;
        eval_ref_masked(2, &experts[2], &x_deq, 1, w, 128, &mut y_ref);
        w[0] = 0.35;
        eval_ref_masked(2, &experts[1], &x_deq, 1, w, 128, &mut y_ref);
        w[0] = 0.10;
        eval_ref_masked(1, &experts[3], &x_deq, 1, w, 128, &mut y_ref);
        let cos1 = cosine(&y1, &y_ref);
        assert!(cos1 > 0.9999, "sacred Q2 upgrade output mismatch: cos={cos1:.7}");

        // Step 2: Re-run the exact same route -> expert 2 now hits `RamQ2` with 0 SSD reads!
        let mut y2 = vec![0.0f32; HIDDEN];
        let st2 = dispatcher
            .dispatch_layer_split_gpu(0, &x_i8, &x_sc, &route1, |_| (), |_| Vec::new(), &mut y2)
            .expect("hybrid dispatch 2");
        assert_eq!(st2.ssd_misses, 0);
        assert_eq!(st2.ram_hits, 3);
        assert!(cosine(&y2, &y_ref) > 0.9999);

        // Step 3: Route cold non-sacred expert 4 (`SsdQ2`, read from `.flact2`):
        //   Must O(1) zero-copy swap directly into the free `Q2LayerPool` slot (0 evictions,
        //   0 CPU-burning `extract_sign1_from_base2` extractions!).
        let route3 = [vec![(2, 0.50f32), (1, 0.40f32), (4, 0.10f32)]];
        let mut y3 = vec![0.0f32; HIDDEN];
        let st3 = dispatcher
            .dispatch_layer(0, &x_i8, &x_sc, &route3, |_| Vec::new(), &mut y3)
            .expect("hybrid dispatch 3");
        assert_eq!(st3.ssd_misses, 1);
        assert_eq!(residency.tier(0, 4), ExpertTier::RamQ2);
        assert!(ram_store.contains_q2_pooled(0, 4));
        assert!(!ram_store.contains_sign1(0, 4));
        assert_eq!(ram_store.q2_resident_count(0), 2);
        assert_eq!(ram_store.sign1_resident_count(0), 1); // Freed Sign1 slot stays available for `.flact1`
        assert_eq!(dispatcher.dynamic_cache_stats().evictions, 0);
        assert_eq!(dispatcher.dynamic_cache_stats().zero_copy_swaps, 2);
        assert_eq!(dispatcher.dynamic_cache_stats().base2_extractions, 0);

        // Step 4: Hit expert 4 once more so BOTH Q2 pool slots (2 and 4) have `hits >= 2`, then
        //   route a 1-shot cold `.flact2` miss on expert 5 (`hits = 1 < min_q2_hits`).
        //   LFU declines evicting hotter Q2 slots, AND hybrid mode MUST NEVER fall through to
        //   synchronous `extract_sign1_from_base2` even though `Sign1LayerPool` has a free slot!
        let st4_warm = dispatcher
            .dispatch_layer(0, &x_i8, &x_sc, &route3, |_| Vec::new(), &mut y3)
            .expect("hybrid dispatch 4 warm");
        assert_eq!(st4_warm.ssd_misses, 0);
        let route5 = [vec![(2, 0.50f32), (1, 0.40f32), (5, 0.10f32)]];
        let st5 = dispatcher
            .dispatch_layer(0, &x_i8, &x_sc, &route5, |_| Vec::new(), &mut y3)
            .expect("hybrid dispatch 5");
        assert_eq!(st5.ssd_misses, 1);
        assert_eq!(residency.tier(0, 5), ExpertTier::SsdQ2);
        assert!(!ram_store.contains_q2_pooled(0, 5));
        assert!(!ram_store.contains_sign1(0, 5));
        assert_eq!(ram_store.q2_resident_count(0), 2);
        assert_eq!(ram_store.sign1_resident_count(0), 1);
        assert_eq!(dispatcher.dynamic_cache_stats().evictions, 0);
        assert_eq!(dispatcher.dynamic_cache_stats().base2_extractions, 0);
        assert_eq!(nvme.pool().available(), nvme.pool().capacity());
    }

    #[test]
    fn test_b6_shared_expert_per_token_topk_matches_b1_exact() {
        // 6 distinct random tokens with widely varying activation scales (25x spread: 0.2x vs 5.0x)
        // sharing ALL 8 experts across RamQ2, RamQ3, RamSign1, and RamQ4 at `keep_k = 512`.
        // Verifies BOTH Expert-Parallel (`nt = 4`, since `n_exp = 8 >= 2 * 4`) AND Neuron-Parallel
        // (`nt = 6`, since `n_exp = 8 < 2 * 6`, plus `n_exp = 1` inline Stage 1.5) match 6
        // independent `B = 1` calls to `max_abs < 1e-4` and `cos > 0.99999` for EVERY token `0..6`!
        let batch = 6usize;
        let n_exp = 8usize;
        let keep_k = 512usize;
        let all_mask = 0b0011_1111u8;
        let scales = [0.5f32, 2.0, 0.2, 5.0, 1.0, 3.0];

        let experts: Vec<SyntheticExpertSet> = (0..n_exp)
            .map(|e| build_synthetic_expert(0xB651_2000 + (e as u64) * 97))
            .collect();

        let (x_i8, mut x_sc, _) = quantize_random_inputs(0xB651_2999, batch);
        // Preserve the exact 25x per-token activation scale spread `[0.5, 2.0, 0.2, 5.0, 1.0, 3.0]`
        // while keeping `gate` below `swiglu_limit = 10.0` and `|y|` in realistic O(1) range
        // (compensating for `build_synthetic_expert`'s 12-pattern repetition).
        for t in 0..batch {
            x_sc[t] *= 0.2 * scales[t];
        }
        let xq_b6 = QuantInputBatch::from_canonical_i8_boxed(&x_i8, &x_sc);
        let xq_b1: Vec<_> = (0..batch)
            .map(|t| QuantInputBatch::from_canonical_i8_boxed(&x_i8[t..t + 1], &x_sc[t..t + 1]))
            .collect();

        let mut weights = [[0.0f32; MAX_BATCH]; 8];
        for t in 0..batch {
            let mut sum = 0.0f32;
            for e in 0..n_exp {
                let w = 0.05 + 0.03 * (((e * 3 + t * 5 + 1) % 8) as f32);
                weights[e][t] = w;
                sum += w;
            }
            for e in 0..n_exp {
                weights[e][t] /= sum;
            }
        }

        let pool = CpuSpinPool::new(6);
        let mut scratch = CpuScratch::new();
        let use_vnni = has_avx_vnni();

        let assert_matches_b1 = |label: &str, is_fp32_axpy: bool, y_b6: &[f32], y_b1: &[Vec<f32>]| {
            let (cos_min, max_abs_tol) = if !use_vnni || is_fp32_axpy {
                (0.99999f64, 1e-4f32)
            } else {
                // On x86_64 AVX-VNNI, 4-neuron i8/i16 quantized LUT down-projection groups
                // union neurons differently from B=1 (~1 LSB per 4-group), while still keeping
                // `cos > 0.9999` (vs `0.5068` under the buggy max-pooled selection!).
                (0.9999f64, 0.05f32)
            };
            for t in 0..batch {
                let got = &y_b6[t * HIDDEN..(t + 1) * HIDDEN];
                let expected = &y_b1[t];
                let cos = cosine(got, expected);
                let max_abs = got
                    .iter()
                    .zip(expected.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    cos > cos_min,
                    "{label} tok={t} (scale={}): cos={cos:.8} <= {cos_min} (max_abs={max_abs:.3e})",
                    scales[t]
                );
                let tok_max_tol = max_abs_tol * scales[t].max(1.0);
                assert!(
                    max_abs < tok_max_tol,
                    "{label} tok={t} (scale={}): max_abs={max_abs:.3e} >= {tok_max_tol:.1e} (cos={cos:.8})",
                    scales[t]
                );
            }
        };

        // 0. Direct bit-exact invariant on `select_per_token_union_topk` (architecture-independent!)
        {
            let imp = experts[0].base2.view().imp();
            let mut rng = Rng::new(0xB651_7099);
            let mut g_orig = vec![0.0f32; batch * MOE_INTER];
            for t in 0..batch {
                for j in 0..MOE_INTER {
                    g_orig[t * MOE_INTER + j] = silu_clamped(rng.next_normal() * scales[t]);
                }
            }
            let mut g_masked = g_orig.clone();
            let rows = [0usize, 1, 2, 3, 4, 5];
            let mut scores_buf = vec![(0.0f32, 0u16); MOE_INTER];
            let mut union_idx = [0u16; MOE_INTER];
            let ulen = select_per_token_union_topk(
                &mut g_masked,
                imp,
                &rows,
                keep_k,
                &mut scores_buf,
                &mut union_idx,
            );
            assert!(ulen >= keep_k && ulen <= (keep_k * batch).min(MOE_INTER));
            assert!(union_idx[..ulen].windows(2).all(|w| w[0] < w[1]));
            for t in 0..batch {
                let mut ref_sc: Vec<(f32, u16)> = (0..MOE_INTER)
                    .map(|j| (g_orig[t * MOE_INTER + j].abs() * imp[j], j as u16))
                    .collect();
                ref_sc.select_nth_unstable_by(keep_k, |a, b| b.0.total_cmp(&a.0));
                let mut in_ref = [false; MOE_INTER];
                for &(_, j) in &ref_sc[..keep_k] {
                    in_ref[j as usize] = true;
                }
                let mut seen_for_t = 0usize;
                for &j16 in &union_idx[..ulen] {
                    let j = j16 as usize;
                    if in_ref[j] {
                        assert_eq!(g_masked[t * MOE_INTER + j], g_orig[t * MOE_INTER + j]);
                        seen_for_t += 1;
                    } else {
                        assert_eq!(g_masked[t * MOE_INTER + j], 0.0);
                    }
                }
                assert_eq!(seen_for_t, keep_k);
            }
        }

        // 1. RamQ2: Expert-Parallel (nt=4: 8 >= 2*4) AND Neuron-Parallel (nt=6: 8 < 2*6) + n_exp=1 inline
        {
            let q2_all: Vec<_> = (0..n_exp)
                .map(|e| (experts[e].base2.view(), all_mask, weights[e]))
                .collect();
            let mut y_b1 = vec![vec![0.0f32; HIDDEN]; batch];
            for t in 0..batch {
                let q2_t: Vec<_> = (0..n_exp)
                    .map(|e| {
                        let mut wt = [0.0f32; MAX_BATCH];
                        wt[0] = weights[e][t];
                        (experts[e].base2.view(), 1u8, wt)
                    })
                    .collect();
                run_q2_cpu_masked_add(&pool, &mut scratch, &q2_t, &xq_b1[t], keep_k, 4, &mut y_b1[t]);
            }

            let mut y_ep = vec![0.0f32; batch * HIDDEN];
            run_q2_cpu_masked_add(&pool, &mut scratch, &q2_all, &xq_b6, keep_k, 4, &mut y_ep);
            assert_matches_b1("RamQ2-EP(n=8,nt=4)", false, &y_ep, &y_b1);

            let mut y_np = vec![0.0f32; batch * HIDDEN];
            run_q2_cpu_masked_add(&pool, &mut scratch, &q2_all, &xq_b6, keep_k, 6, &mut y_np);
            assert_matches_b1("RamQ2-NP(n=8,nt=6)", false, &y_np, &y_b1);

            // n_exp == 1 inline Stage 1.5 path
            let mut y_1_b6 = vec![0.0f32; batch * HIDDEN];
            run_q2_cpu_masked_add(&pool, &mut scratch, &q2_all[..1], &xq_b6, keep_k, 4, &mut y_1_b6);
            let mut y_1_b1 = vec![vec![0.0f32; HIDDEN]; batch];
            for t in 0..batch {
                let mut wt = [0.0f32; MAX_BATCH];
                wt[0] = weights[0][t];
                run_q2_cpu_masked_add(
                    &pool,
                    &mut scratch,
                    &[(experts[0].base2.view(), 1u8, wt)],
                    &xq_b1[t],
                    keep_k,
                    4,
                    &mut y_1_b1[t],
                );
            }
            assert_matches_b1("RamQ2-NP(n=1,nt=4)", false, &y_1_b6, &y_1_b1);
        }

        // 2. RamQ3: Neuron-Parallel (n=8 and n=1 inline)
        {
            let q3_all: Vec<_> = (0..n_exp)
                .map(|e| (experts[e].base2.view(), experts[e].lsb1.view(), all_mask, weights[e]))
                .collect();
            let mut y_b1 = vec![vec![0.0f32; HIDDEN]; batch];
            for t in 0..batch {
                let q3_t: Vec<_> = (0..n_exp)
                    .map(|e| {
                        let mut wt = [0.0f32; MAX_BATCH];
                        wt[0] = weights[e][t];
                        (experts[e].base2.view(), experts[e].lsb1.view(), 1u8, wt)
                    })
                    .collect();
                run_q3_cpu_masked_add(&pool, &mut scratch, &q3_t, &xq_b1[t], keep_k, 4, &mut y_b1[t]);
            }

            let mut y_np = vec![0.0f32; batch * HIDDEN];
            run_q3_cpu_masked_add(&pool, &mut scratch, &q3_all, &xq_b6, keep_k, 4, &mut y_np);
            assert_matches_b1("RamQ3-NP(n=8,nt=4)", false, &y_np, &y_b1);

            let mut y_1_b6 = vec![0.0f32; batch * HIDDEN];
            run_q3_cpu_masked_add(&pool, &mut scratch, &q3_all[..1], &xq_b6, keep_k, 4, &mut y_1_b6);
            let mut y_1_b1 = vec![vec![0.0f32; HIDDEN]; batch];
            for t in 0..batch {
                let mut wt = [0.0f32; MAX_BATCH];
                wt[0] = weights[0][t];
                run_q3_cpu_masked_add(
                    &pool,
                    &mut scratch,
                    &[(experts[0].base2.view(), experts[0].lsb1.view(), 1u8, wt)],
                    &xq_b1[t],
                    keep_k,
                    4,
                    &mut y_1_b1[t],
                );
            }
            assert_matches_b1("RamQ3-NP(n=1,nt=4)", false, &y_1_b6, &y_1_b1);
        }

        // 3. RamSign1: Expert-Parallel (nt=4: 8 >= 2*4) AND Neuron-Parallel (nt=6: 8 < 2*6) + n_exp=1 inline
        {
            let s1_all: Vec<_> = (0..n_exp)
                .map(|e| (experts[e].sign1.view(), all_mask, weights[e]))
                .collect();
            let mut y_b1 = vec![vec![0.0f32; HIDDEN]; batch];
            for t in 0..batch {
                let s1_t: Vec<_> = (0..n_exp)
                    .map(|e| {
                        let mut wt = [0.0f32; MAX_BATCH];
                        wt[0] = weights[e][t];
                        (experts[e].sign1.view(), 1u8, wt)
                    })
                    .collect();
                run_sign1_cpu_masked_add(&pool, &mut scratch, &s1_t, &xq_b1[t], keep_k, 4, &mut y_b1[t]);
            }

            let mut y_ep = vec![0.0f32; batch * HIDDEN];
            run_sign1_cpu_masked_add(&pool, &mut scratch, &s1_all, &xq_b6, keep_k, 4, &mut y_ep);
            assert_matches_b1("RamSign1-EP(n=8,nt=4)", false, &y_ep, &y_b1);

            let mut y_np = vec![0.0f32; batch * HIDDEN];
            run_sign1_cpu_masked_add(&pool, &mut scratch, &s1_all, &xq_b6, keep_k, 6, &mut y_np);
            assert_matches_b1("RamSign1-NP(n=8,nt=6)", false, &y_np, &y_b1);

            let mut y_1_b6 = vec![0.0f32; batch * HIDDEN];
            run_sign1_cpu_masked_add(&pool, &mut scratch, &s1_all[..1], &xq_b6, keep_k, 4, &mut y_1_b6);
            let mut y_1_b1 = vec![vec![0.0f32; HIDDEN]; batch];
            for t in 0..batch {
                let mut wt = [0.0f32; MAX_BATCH];
                wt[0] = weights[0][t];
                run_sign1_cpu_masked_add(
                    &pool,
                    &mut scratch,
                    &[(experts[0].sign1.view(), 1u8, wt)],
                    &xq_b1[t],
                    keep_k,
                    4,
                    &mut y_1_b1[t],
                );
            }
            assert_matches_b1("RamSign1-NP(n=1,nt=4)", false, &y_1_b6, &y_1_b1);
        }

        // 4. RamQ4: Neuron-Parallel (n=8 and n=1 inline; pure FP32 FMA on BOTH scalar and AVX2!)
        {
            let q4_all: Vec<_> = (0..n_exp)
                .map(|e| (&experts[e].q4, all_mask, weights[e]))
                .collect();
            let mut y_b1 = vec![vec![0.0f32; HIDDEN]; batch];
            for t in 0..batch {
                let q4_t: Vec<_> = (0..n_exp)
                    .map(|e| {
                        let mut wt = [0.0f32; MAX_BATCH];
                        wt[0] = weights[e][t];
                        (&experts[e].q4, 1u8, wt)
                    })
                    .collect();
                run_q4_cpu_masked_add(&pool, &mut scratch, &q4_t, &xq_b1[t], keep_k, 4, &mut y_b1[t]);
            }

            let mut y_np = vec![0.0f32; batch * HIDDEN];
            run_q4_cpu_masked_add(&pool, &mut scratch, &q4_all, &xq_b6, keep_k, 4, &mut y_np);
            assert_matches_b1("RamQ4-NP(n=8,nt=4)", true, &y_np, &y_b1);

            let mut y_1_b6 = vec![0.0f32; batch * HIDDEN];
            run_q4_cpu_masked_add(&pool, &mut scratch, &q4_all[..1], &xq_b6, keep_k, 4, &mut y_1_b6);
            let mut y_1_b1 = vec![vec![0.0f32; HIDDEN]; batch];
            for t in 0..batch {
                let mut wt = [0.0f32; MAX_BATCH];
                wt[0] = weights[0][t];
                run_q4_cpu_masked_add(
                    &pool,
                    &mut scratch,
                    &[(&experts[0].q4, 1u8, wt)],
                    &xq_b1[t],
                    keep_k,
                    4,
                    &mut y_1_b1[t],
                );
            }
            assert_matches_b1("RamQ4-NP(n=1,nt=4)", true, &y_1_b6, &y_1_b1);
        }
    }

    #[test]
    fn test_dual_flact2_flact1_cold_reader_with_hybrid_policy() {
        // 5 experts: 0 = VramQ4, 1 = RamQ2 (static), 2..5 = SsdQ2
        let n_exp = 5usize;
        let experts: Vec<SyntheticExpertSet> = (0..n_exp)
            .map(|e| build_synthetic_expert(0xD0A1_0000 + (e as u64) * 47))
            .collect();

        let tmp_v2 = std::env::temp_dir().join(format!(
            "flact_dual_{}_v2.flact2",
            std::process::id()
        ));
        let tmp_v1 = std::env::temp_dir().join(format!(
            "flact_dual_{}_v1.flact1",
            std::process::id()
        ));
        let _cleanup_v2 = TempFileGuard(tmp_v2.clone());
        let _cleanup_v1 = TempFileGuard(tmp_v1.clone());

        let compiled_list: Vec<CompiledExpertV2> = experts
            .iter()
            .map(|e| CompiledExpertV2 {
                imp: e.compiled.imp.clone(),
                gate_sc2: e.compiled.gate_sc2.clone(),
                up_sc2: e.compiled.up_sc2.clone(),
                dn_sc2: e.compiled.dn_sc2.clone(),
                gate_base2: e.compiled.gate_base2.clone(),
                up_base2: e.compiled.up_base2.clone(),
                dn_base2: e.compiled.dn_base2.clone(),
                gate_sc3: e.compiled.gate_sc3.clone(),
                up_sc3: e.compiled.up_sc3.clone(),
                dn_sc3: e.compiled.dn_sc3.clone(),
                gate_lsb1: e.compiled.gate_lsb1.clone(),
                up_lsb1: e.compiled.up_lsb1.clone(),
                dn_lsb1: e.compiled.dn_lsb1.clone(),
            })
            .collect();
        write_layer_v2(
            &tmp_v2,
            0,
            HIDDEN as u32,
            MOE_INTER as u32,
            4,
            11,
            22,
            &vec![0.0f32; n_exp * HIDDEN],
            &vec![0.0f32; n_exp],
            &compiled_list,
        )
        .expect("write .flact2");

        let sign1_list: Vec<OwnedSign1Expert> = experts
            .iter()
            .map(|e| OwnedSign1Expert::from_bytes(e.sign1.as_bytes(), HIDDEN, MOE_INTER).unwrap())
            .collect();
        write_layer_v1(
            &tmp_v1,
            0,
            HIDDEN as u32,
            MOE_INTER as u32,
            11,
            22,
            &sign1_list,
        )
        .expect("write .flact1");

        let mut residency = ModelResidency::new_uniform(1, n_exp, ExpertTier::SsdQ2);
        residency.set_tier(0, 0, ExpertTier::VramQ4, 0);
        residency.set_tier(0, 1, ExpertTier::RamQ2, 0);

        let mut ram_store = CpuRamExpertStore::new(1, n_exp);
        ram_store.insert_q2(
            0,
            1,
            Arc::new(OwnedBase2Expert::from_view(experts[1].base2.view()).unwrap()),
        );
        ram_store.allocate_q2_pool(0, 2).unwrap();
        ram_store.allocate_sign1_pool(0, 2).unwrap();

        let mut nvme = NvmeColdReader::new(4, 6).unwrap();
        nvme.register_layer_file(0, &tmp_v2).unwrap();
        nvme.register_secondary_sign1_file(0, &tmp_v1).unwrap();
        assert!(nvme.has_layer(0));
        assert!(nvme.has_secondary_sign1_layer(0));
        assert!(!nvme.is_layer_sign1(0));
        let nvme = Arc::new(nvme);
        let cpu_pool = Arc::new(CpuSpinPool::new(4));

        let dual_policy = HybridRankPolicy {
            use_sign1_for_non_sacred_ssd: true,
            ..HybridRankPolicy::default()
        };
        let mut dispatcher = TierDispatcher::new_mutable(
            residency,
            ram_store,
            Some(Arc::clone(&nvme)),
            Arc::clone(&cpu_pool),
            DispatcherConfig::default()
                .with_keep_k(128)
                .with_cpu_threads(4),
        )
        .with_hybrid_rank_policy(Some(dual_policy));
        let residency = Arc::clone(dispatcher.residency());
        let ram_store = Arc::clone(dispatcher.ram_store());

        // B=1 (t=0 anchor):
        //   Rank #1 = 2 (SsdQ2, sacred -> MUST read .flact2 Base-2b!)
        //   Rank #2 = 1 (static RamQ2)
        //   Rank #3 = 4 (SsdQ2, non-sacred -> reads secondary .flact1 Sign1 in the SAME ColdReadBatch!)
        let (x_i8, x_sc, x_deq) = quantize_random_inputs(0xD0A1_2222, 1);
        let routed = [vec![(2, 0.55f32), (1, 0.35f32), (4, 0.10f32)]];
        let mut y_got = vec![0.0f32; HIDDEN];
        let st = dispatcher
            .dispatch_layer_split_gpu(0, &x_i8, &x_sc, &routed, |_| (), |_| Vec::new(), &mut y_got)
            .expect("dual-format dispatch");
        assert_eq!(st.ssd_misses, 2);
        assert_eq!(st.ram_hits, 1);

        // Verify numerical match against exact mixed reference: expert 2 in Q2, expert 1 in Q2, expert 4 in Sign1!
        let mut y_ref = vec![0.0f32; HIDDEN];
        let mut w = [0.0f32; MAX_BATCH];
        w[0] = 0.55;
        eval_ref_masked(2, &experts[2], &x_deq, 1, w, 128, &mut y_ref);
        w[0] = 0.35;
        eval_ref_masked(2, &experts[1], &x_deq, 1, w, 128, &mut y_ref);
        w[0] = 0.10;
        eval_ref_masked(1, &experts[4], &x_deq, 1, w, 128, &mut y_ref);
        let cos = cosine(&y_got, &y_ref);
        assert!(cos > 0.9999, "dual .flact2/.flact1 dispatch cosine mismatch: {cos:.7}");

        // Verify sacred expert 2 promoted to Q2LayerPool (zero-copy swap!) and non-sacred expert 4
        // promoted to Sign1LayerPool directly from secondary .flact1 (zero base2 extraction!)
        assert_eq!(residency.tier(0, 2), ExpertTier::RamQ2);
        assert!(ram_store.contains_q2_pooled(0, 2));
        assert_eq!(residency.tier(0, 4), ExpertTier::RamSign1);
        assert!(ram_store.contains_sign1(0, 4));
        assert_eq!(dispatcher.dynamic_cache_stats().promotions, 2);
        assert_eq!(dispatcher.dynamic_cache_stats().zero_copy_swaps, 1);
        assert_eq!(dispatcher.dynamic_cache_stats().base2_extractions, 0);
        assert_eq!(nvme.pool().available(), nvme.pool().capacity());
    }

    #[test]
    fn test_cross_layer_nvme_prefetch_hit_miss_and_zero_leak() {
        let n_layers = 3usize;
        let n_exp = 6usize;
        let keep_k = 128usize;

        let all_experts: Vec<Vec<SyntheticExpertSet>> = (0..n_layers)
            .map(|l| {
                (0..n_exp)
                    .map(|e| {
                        build_synthetic_expert(0x9F02_0000 + (l as u64) * 1009 + (e as u64) * 53)
                    })
                    .collect()
            })
            .collect();

        let pid = std::process::id();
        let tmp_paths: Vec<PathBuf> = (0..n_layers)
            .map(|l| std::env::temp_dir().join(format!("flact_p2_pf_{pid}_l{l}.flact2")))
            .collect();
        let _guards: Vec<TempFileGuard> = tmp_paths.iter().cloned().map(TempFileGuard).collect();

        for l in 0..n_layers {
            let compiled_list: Vec<CompiledExpertV2> = all_experts[l]
                .iter()
                .map(|e| CompiledExpertV2 {
                    imp: e.compiled.imp.clone(),
                    gate_sc2: e.compiled.gate_sc2.clone(),
                    up_sc2: e.compiled.up_sc2.clone(),
                    dn_sc2: e.compiled.dn_sc2.clone(),
                    gate_base2: e.compiled.gate_base2.clone(),
                    up_base2: e.compiled.up_base2.clone(),
                    dn_base2: e.compiled.dn_base2.clone(),
                    gate_sc3: e.compiled.gate_sc3.clone(),
                    up_sc3: e.compiled.up_sc3.clone(),
                    dn_sc3: e.compiled.dn_sc3.clone(),
                    gate_lsb1: e.compiled.gate_lsb1.clone(),
                    up_lsb1: e.compiled.up_lsb1.clone(),
                    dn_lsb1: e.compiled.dn_lsb1.clone(),
                })
                .collect();
            write_layer_v2(
                &tmp_paths[l],
                l as u32,
                HIDDEN as u32,
                MOE_INTER as u32,
                4,
                11 + l as u64,
                22 + l as u64,
                &vec![0.0f32; n_exp * HIDDEN],
                &vec![0.0f32; n_exp],
                &compiled_list,
            )
            .expect("write .flact2");
        }

        let build_dispatcher = |pool_slots: usize| {
            let mut residency = ModelResidency::new_uniform(n_layers, n_exp, ExpertTier::SsdQ2);
            let mut ram_store = CpuRamExpertStore::new(n_layers, n_exp);
            for l in 0..n_layers {
                residency.set_tier(l, 0, ExpertTier::VramQ4, 0);
                residency.set_tier(l, 1, ExpertTier::RamQ2, 0);
                ram_store.insert_q2(
                    l,
                    1,
                    Arc::new(OwnedBase2Expert::from_view(all_experts[l][1].base2.view()).unwrap()),
                );
            }
            ram_store.allocate_q2_pool(1, 4).unwrap();
            ram_store.allocate_q2_pool(2, 2).unwrap();
            ram_store.allocate_sign1_pool(2, 2).unwrap();
            let s1_slot = ram_store
                .insert_sign1(
                    2,
                    2,
                    OwnedSign1Expert::from_bytes(
                        all_experts[2][2].sign1.as_bytes(),
                        HIDDEN,
                        MOE_INTER,
                    )
                    .unwrap(),
                )
                .unwrap();
            residency.set_tier(2, 2, ExpertTier::RamSign1, s1_slot);

            let mut nvme = NvmeColdReader::new(4, pool_slots).unwrap();
            for l in 0..n_layers {
                nvme.register_layer_file(l, &tmp_paths[l]).unwrap();
            }
            let nvme = Arc::new(nvme);
            let cpu_pool = Arc::new(CpuSpinPool::new(4));
            let disp = TierDispatcher::new_mutable(
                residency,
                ram_store,
                Some(Arc::clone(&nvme)),
                cpu_pool,
                DispatcherConfig::default()
                    .with_keep_k(keep_k)
                    .with_cpu_threads(4),
            );
            (disp, nvme)
        };

        let (mut disp, nvme) = build_dispatcher(6);
        let (mut ref_disp, ref_nvme) = build_dispatcher(6);
        let residency = Arc::clone(disp.residency());
        let ram_store = Arc::clone(disp.ram_store());

        let (x_i8, x_sc, x_deq) = quantize_random_inputs(0x9F02_7777, 1);

        // -----------------------------------------------------------------
        // 1. Hit path: prefetch Layer 1 expert 2 during Layer 0 (0-SSD early trigger).
        //    Predicted list contains VramQ4(0), RamQ2(1), and duplicate SsdQ2(2, 2) ->
        //    must filter to [2] only, produce BIT-EXACT output on Layer 1, promote via
        //    O(1) zero-copy swap into Q2LayerPool, and leak 0 bounce slots!
        // -----------------------------------------------------------------
        let route_l0 = [vec![(1usize, 1.0f32)]];
        let mut y_l0 = vec![0.0f32; HIDDEN];
        let st0 = disp
            .dispatch_layer_split_gpu_with_prefetch(
                0,
                &x_i8,
                &x_sc,
                &route_l0,
                |_| (),
                |_| Vec::new(),
                Some((1, &[0, 1, 2, 2], 1)),
                &mut y_l0,
            )
            .expect("L0 dispatch with early prefetch");
        assert_eq!(st0.ssd_misses, 0);
        assert_eq!(disp.pending_prefetch_info(), Some((1, &[2][..])));
        assert_eq!(disp.dynamic_cache_stats().prefetch_issued, 1);
        assert_eq!(nvme.pool().available(), nvme.pool().capacity() - 1);

        let route_l1_hit = [vec![(2usize, 0.65f32), (1usize, 0.35f32)]];
        let mut y_l1_pf = vec![0.0f32; HIDDEN];
        let mut y_l1_nopf = vec![0.0f32; HIDDEN];
        let st1_pf = disp
            .dispatch_layer_split_gpu_with_prefetch(
                1,
                &x_i8,
                &x_sc,
                &route_l1_hit,
                |_| (),
                |_| Vec::new(),
                None,
                &mut y_l1_pf,
            )
            .expect("L1 prefetched dispatch");
        let st1_nopf = ref_disp
            .dispatch_layer_split_gpu(
                1,
                &x_i8,
                &x_sc,
                &route_l1_hit,
                |_| (),
                |_| Vec::new(),
                &mut y_l1_nopf,
            )
            .expect("L1 ref dispatch");
        assert_eq!(st1_pf.ssd_misses, 1);
        assert_eq!(st1_pf.ram_hits, 1);
        assert_eq!(st1_nopf.ssd_misses, 1);
        assert_eq!(y_l1_pf, y_l1_nopf, "prefetched Layer 1 output must be bit-exact!");
        assert_eq!(disp.dynamic_cache_stats().prefetch_issued, 1);
        assert_eq!(disp.dynamic_cache_stats().prefetch_hits, 1);
        assert_eq!(disp.dynamic_cache_stats().prefetch_misses, 0);
        assert_eq!(residency.tier(1, 2), ExpertTier::RamQ2);
        assert!(ram_store.contains_q2_pooled(1, 2));
        assert_eq!(disp.dynamic_cache_stats().promotions, 1);
        assert_eq!(disp.dynamic_cache_stats().zero_copy_swaps, 1);
        assert_eq!(disp.pending_prefetch_info(), None);
        assert_eq!(nvme.pool().available(), nvme.pool().capacity());
        assert_eq!(ref_nvme.pool().available(), ref_nvme.pool().capacity());

        // -----------------------------------------------------------------
        // 2a. Wrong-expert miss on Layer 1: prefetch expert 5, actually route expert 3.
        //     Must cleanly drain/drop without leaking bounce slots and match exact output!
        // -----------------------------------------------------------------
        let _ = disp
            .dispatch_layer_split_gpu_with_prefetch(
                0,
                &x_i8,
                &x_sc,
                &route_l0,
                |_| (),
                |_| Vec::new(),
                Some((1, &[5], 1)),
                &mut y_l0,
            )
            .expect("L0 prefetch wrong expert");
        assert_eq!(disp.pending_prefetch_info(), Some((1, &[5][..])));
        let route_l1_miss = [vec![(3usize, 0.70f32), (1usize, 0.30f32)]];
        let mut y_l1_miss = vec![0.0f32; HIDDEN];
        let mut y_l1_miss_ref = vec![0.0f32; HIDDEN];
        let st_miss = disp
            .dispatch_layer_split_gpu(
                1,
                &x_i8,
                &x_sc,
                &route_l1_miss,
                |_| (),
                |_| Vec::new(),
                &mut y_l1_miss,
            )
            .expect("L1 miss dispatch");
        let _ = ref_disp
            .dispatch_layer_split_gpu(
                1,
                &x_i8,
                &x_sc,
                &route_l1_miss,
                |_| (),
                |_| Vec::new(),
                &mut y_l1_miss_ref,
            )
            .expect("L1 miss ref");
        assert_eq!(st_miss.ssd_misses, 1);
        assert_eq!(y_l1_miss, y_l1_miss_ref, "miss-path output must match bit-exact!");
        assert_eq!(disp.dynamic_cache_stats().prefetch_issued, 2);
        assert_eq!(disp.dynamic_cache_stats().prefetch_hits, 1);
        assert_eq!(disp.dynamic_cache_stats().prefetch_misses, 1);
        assert_eq!(residency.tier(1, 3), ExpertTier::RamQ2);
        assert_eq!(residency.tier(1, 5), ExpertTier::SsdQ2);
        while !disp.retired_batches.is_empty() {
            disp.reap_retired_batches();
            thread::yield_now();
        }
        assert_eq!(nvme.pool().available(), nvme.pool().capacity());

        // -----------------------------------------------------------------
        // 2b. Stale past-layer (`pf.layer < layer`) AND `clear_pending_prefetch()` zero-leak check.
        // -----------------------------------------------------------------
        let issued_skip = disp.prefetch_layer_q2(0, &[3, 4], 2).expect("prefetch L0");
        assert_eq!(issued_skip, 2);
        assert_eq!(nvme.pool().available(), nvme.pool().capacity() - 2);
        // Dispatch Layer 2 (> prefetched Layer 0) -> stale past-layer prefetch retired & cancelled!
        let _ = disp
            .dispatch_layer(2, &x_i8, &x_sc, &route_l0, |_| Vec::new(), &mut y_l0)
            .expect("L2 retires stale L0 prefetch");
        assert_eq!(disp.pending_prefetch_info(), None);
        assert_eq!(disp.dynamic_cache_stats().prefetch_issued, 4);
        assert_eq!(disp.dynamic_cache_stats().prefetch_hits, 1);
        assert_eq!(disp.dynamic_cache_stats().prefetch_misses, 3);
        while !disp.retired_batches.is_empty() {
            disp.reap_retired_batches();
            thread::yield_now();
        }
        assert_eq!(nvme.pool().available(), nvme.pool().capacity());

        let issued_clr = disp.prefetch_layer_q2(2, &[3], 1).expect("prefetch for clear");
        assert_eq!(issued_clr, 1);
        assert_eq!(nvme.pool().available(), nvme.pool().capacity() - 1);
        disp.clear_pending_prefetch();
        assert_eq!(disp.pending_prefetch_info(), None);
        assert_eq!(nvme.pool().available(), nvme.pool().capacity());

        // -----------------------------------------------------------------
        // 3. Mixed case: Layer 1 needs 2 cold experts (4 & 5); 4 is prefetched and 5 is NOT.
        //    Also tests deferred post-SSD-wave `next_prefetch` targeting Layer 2's sacred
        //    `RamSign1` expert 2 + false-prediction `SsdQ2` expert 5!
        // -----------------------------------------------------------------
        disp.set_hybrid_rank_policy(Some(HybridRankPolicy::default()));
        ref_disp.set_hybrid_rank_policy(Some(HybridRankPolicy::default()));

        let issued_mix = disp.prefetch_layer_q2(1, &[4], 1).expect("prefetch L1 e4");
        assert_eq!(issued_mix, 1);

        let route_l1_mixed = [vec![(4usize, 0.55f32), (5usize, 0.30f32), (1usize, 0.15f32)]];
        let mut y_l1_mix = vec![0.0f32; HIDDEN];
        let mut y_l1_mix_ref = vec![0.0f32; HIDDEN];
        let st_mix = disp
            .dispatch_layer_split_gpu_with_prefetch(
                1,
                &x_i8,
                &x_sc,
                &route_l1_mixed,
                |_| (),
                |_| Vec::new(),
                Some((2, &[2, 5], 2)), // Deferred trigger: RamSign1(2) + SsdQ2(5)
                &mut y_l1_mix,
            )
            .expect("L1 mixed dispatch");
        let _ = ref_disp
            .dispatch_layer_split_gpu(
                1,
                &x_i8,
                &x_sc,
                &route_l1_mixed,
                |_| (),
                |_| Vec::new(),
                &mut y_l1_mix_ref,
            )
            .expect("L1 mixed ref");
        assert_eq!(st_mix.ssd_misses, 2);
        let cos_mix = cosine(&y_l1_mix, &y_l1_mix_ref);
        assert!(cos_mix > 0.99999, "L1 mixed prefetch cosine too low: {cos_mix:.8}");
        assert_eq!(residency.tier(1, 4), ExpertTier::RamQ2);
        assert_eq!(residency.tier(1, 5), ExpertTier::RamQ2);
        // Deferred Layer 2 prefetch must now hold [2, 5] (RamSign1 sacred candidate + SsdQ2)!
        assert_eq!(disp.pending_prefetch_info(), Some((2, &[2, 5][..])));
        assert_eq!(nvme.pool().available(), nvme.pool().capacity() - 2);

        // Now dispatch Layer 2 with Rank #1 = 2 (RamSign1 -> sacred upgrade -> HITS prefetched 2!),
        // Rank #2 = 3 (SsdQ2 -> un-prefetched!), Rank #3 = 1 (RamQ2); prefetched 5 is a MISS inside
        // the SAME 2-item ColdReadBatch!
        let route_l2 = [vec![(2usize, 0.60f32), (3usize, 0.25f32), (1usize, 0.15f32)]];
        let mut y_l2 = vec![0.0f32; HIDDEN];
        let st_l2 = disp
            .dispatch_layer_split_gpu(
                2,
                &x_i8,
                &x_sc,
                &route_l2,
                |_| (),
                |_| Vec::new(),
                &mut y_l2,
            )
            .expect("L2 sacred RamSign1 prefetch hit + partial miss");
        assert_eq!(st_l2.ssd_misses, 2);
        let mut y_l2_math = vec![0.0f32; HIDDEN];
        let mut w = [0.0f32; MAX_BATCH];
        w[0] = 0.60;
        eval_ref_masked(2, &all_experts[2][2], &x_deq, 1, w, keep_k, &mut y_l2_math);
        w[0] = 0.25;
        eval_ref_masked(2, &all_experts[2][3], &x_deq, 1, w, keep_k, &mut y_l2_math);
        w[0] = 0.15;
        eval_ref_masked(2, &all_experts[2][1], &x_deq, 1, w, keep_k, &mut y_l2_math);
        let cos_l2 = cosine(&y_l2, &y_l2_math);
        assert!(cos_l2 > 0.9999, "L2 sacred RamSign1 prefetch cosine too low: {cos_l2:.8}");
        assert_eq!(residency.tier(2, 2), ExpertTier::RamQ2);
        assert!(ram_store.contains_q2_pooled(2, 2));
        assert!(!ram_store.contains_sign1(2, 2));
        assert_eq!(residency.tier(2, 3), ExpertTier::RamQ2);
        assert_eq!(residency.tier(2, 5), ExpertTier::SsdQ2);
        assert_eq!(disp.dynamic_cache_stats().prefetch_issued, 8);
        assert_eq!(disp.dynamic_cache_stats().prefetch_hits, 3);
        assert_eq!(disp.dynamic_cache_stats().prefetch_misses, 4);
        assert_eq!(nvme.pool().available(), nvme.pool().capacity());

        // -----------------------------------------------------------------
        // 4. Tight BouncePool (capacity = 4) headroom + overflow non-deadlock check.
        // -----------------------------------------------------------------
        let (mut tight_disp, tight_nvme) = build_dispatcher(4);
        // Pool capacity = 4 -> headroom reserves 2 slots, so max prefetch is capped at 2!
        let n_tight = tight_disp
            .prefetch_layer_q2(0, &[2, 3, 4, 5], 4)
            .expect("tight prefetch");
        assert_eq!(n_tight, 2);
        assert_eq!(tight_nvme.pool().available(), 2);

        // Route ALL 4 cold experts on Layer 0: [2, 3] hit prefetch, [4, 5] take the remaining 2 slots!
        let route_tight_hit = [vec![
            (2usize, 0.35f32),
            (3usize, 0.30f32),
            (4usize, 0.20f32),
            (5usize, 0.15f32),
        ]];
        let mut y_tight = vec![0.0f32; HIDDEN];
        let st_tight = tight_disp
            .dispatch_layer_split_gpu(
                0,
                &x_i8,
                &x_sc,
                &route_tight_hit,
                |_| (),
                |_| Vec::new(),
                &mut y_tight,
            )
            .expect("tight 4-cold dispatch with 2 hits");
        assert_eq!(st_tight.ssd_misses, 4);
        let mut y_tight_math = vec![0.0f32; HIDDEN];
        for &(eid, wt) in &route_tight_hit[0] {
            w[0] = wt;
            eval_ref_masked(2, &all_experts[0][eid], &x_deq, 1, w, keep_k, &mut y_tight_math);
        }
        assert!(cosine(&y_tight, &y_tight_math) > 0.9999);
        assert_eq!(tight_nvme.pool().available(), 4);

        // Overflow with 2-slot miss: demote Layer 0 expert 1 to `SsdQ2` so Layer 0 has 5 cold
        // experts; prefetch `[2, 3]` (2 slots, 0 hits -> leaves only 2 free slots out of 4!),
        // then route 3 un-prefetched experts `[1, 4, 5]`! Forces `first_batch` (2 slots) + drop
        // `stale_pf` + `rest_ssd` (1 slot) -> proves zero deadlock and exact accuracy!
        tight_disp
            .residency()
            .set_tier_atomic(0, 1, ExpertTier::SsdQ2, INVALID_SLOT);
        let n_miss2 = tight_disp
            .prefetch_layer_q2(0, &[2, 3], 2)
            .expect("tight prefetch 2 misses");
        assert_eq!(n_miss2, 2);
        assert_eq!(tight_nvme.pool().available(), 2);
        let route_overflow = [vec![(1usize, 0.45f32), (4usize, 0.35f32), (5usize, 0.20f32)]];
        let mut y_ovf = vec![0.0f32; HIDDEN];
        let st_ovf = tight_disp
            .dispatch_layer_split_gpu_with_prefetch(
                0,
                &x_i8,
                &x_sc,
                &route_overflow,
                |_| (),
                |_| Vec::new(),
                Some((1, &[2, 3], 2)),
                &mut y_ovf,
            )
            .expect("tight miss + rest_ssd overflow + deferred prefetch");
        assert_eq!(st_ovf.ssd_misses, 3);
        let mut y_ovf_math = vec![0.0f32; HIDDEN];
        for &(eid, wt) in &route_overflow[0] {
            w[0] = wt;
            eval_ref_masked(2, &all_experts[0][eid], &x_deq, 1, w, keep_k, &mut y_ovf_math);
        }
        assert!(cosine(&y_ovf, &y_ovf_math) > 0.9999);
        assert_eq!(tight_disp.pending_prefetch_info(), Some((1, &[2, 3][..])));
        assert_eq!(tight_nvme.pool().available(), 2);
        // Drop `tight_disp` with pending prefetch still in flight -> Drop must drain & free all slots!
        drop(tight_disp);
        assert_eq!(tight_nvme.pool().available(), tight_nvme.pool().capacity());
    }

    #[test]
    fn test_tail_keep_k_primary_vs_tail_and_b1_equivalence() {
        // Verify DispatcherConfig tail_keep_k default, builder, and effective_tail_keep_k helper.
        let cfg_default = DispatcherConfig::default();
        assert_eq!(cfg_default.tail_keep_k, 0);
        assert_eq!(cfg_default.effective_tail_keep_k(512), 512);
        let cfg_tail = cfg_default.with_keep_k(512).with_tail_keep_k(256);
        assert_eq!(cfg_tail.tail_keep_k, 256);
        assert_eq!(cfg_tail.effective_tail_keep_k(512), 256);
        assert_eq!(cfg_tail.effective_tail_keep_k(256), 256);
        assert_eq!(cfg_tail.effective_tail_keep_k(128), 128);
        assert_eq!(cfg_default.with_tail_keep_k(0).effective_tail_keep_k(512), 512);

        // 10 synthetic experts on layer 0:
        //   0: RamQ3 (Rank #1, primary -> keep_k = 512)
        //   1: RamQ2 (Rank #2, primary -> keep_k = 512)
        //   2: RamQ2 (Rank #3 with frac = 0.15 >= 0.14, primary -> keep_k = 512)
        //   3: RamQ2 (Rank #4 with frac < 0.14, tail -> tail_keep_k = 256)
        //   4: RamQ3 (Rank #5 with frac < 0.14, tail -> tail_keep_k = 256)
        //   5: RamQ2 (Rank #6 with frac < 0.14, tail -> tail_keep_k = 256)
        //   6: RamSign1 (Rank #7, Sign1 tail -> tail_keep_k = 256)
        //   7: RamSign1 (Rank #8, Sign1 tail -> tail_keep_k = 256)
        //   8: SsdQ2 (for partition_batch sacred/non-sacred classification checks)
        //   9: RamSign1 (for partition_batch RamSign1 Rank #1 / sacred upgrade checks)
        let n_exp = 10usize;
        let keep_k = 512usize;
        let tail_keep_k = 256usize;
        let batch = 4usize;

        let experts: Vec<SyntheticExpertSet> = (0..n_exp)
            .map(|e| build_synthetic_expert(0x7A11_0000 + (e as u64) * 89))
            .collect();

        let mut residency = ModelResidency::new_uniform(1, n_exp, ExpertTier::SsdQ2);
        let mut ram_store = CpuRamExpertStore::new(1, n_exp);
        ram_store.allocate_sign1_pool(0, 3).unwrap();

        for &eid in &[0usize, 4usize] {
            ram_store.insert_q3(
                0,
                eid,
                Arc::new(OwnedBase2Expert::from_view(experts[eid].base2.view()).unwrap()),
                Arc::new(OwnedLsb1Expert::from_view(experts[eid].lsb1.view()).unwrap()),
            );
            residency.set_tier(0, eid, ExpertTier::RamQ3, eid as u32);
        }
        for &eid in &[1usize, 2usize, 3usize, 5usize] {
            ram_store.insert_q2(
                0,
                eid,
                Arc::new(OwnedBase2Expert::from_view(experts[eid].base2.view()).unwrap()),
            );
            residency.set_tier(0, eid, ExpertTier::RamQ2, eid as u32);
        }
        for &eid in &[6usize, 7usize, 9usize] {
            let slot = ram_store
                .insert_sign1(
                    0,
                    eid,
                    OwnedSign1Expert::from_bytes(experts[eid].sign1.as_bytes(), HIDDEN, MOE_INTER)
                        .unwrap(),
                )
                .unwrap();
            residency.set_tier(0, eid, ExpertTier::RamSign1, slot);
        }

        let pool = Arc::new(CpuSpinPool::new(4));
        let mut disp = TierDispatcher::new_mutable(
            residency,
            ram_store,
            None,
            Arc::clone(&pool),
            DispatcherConfig::default()
                .with_keep_k(keep_k)
                .with_tail_keep_k(tail_keep_k)
                .with_cpu_threads(4),
        );

        // Route B=4 tokens with shared experts across tokens (deliberately unsorted order so
        // partition_batch must compute true per-token ranks!).
        // Weights per token sum to 1.0:
        //   primary (k=512): 0 (Rank #1), 1 (Rank #2), 2 (Rank #3, frac >= 0.14)
        //   tail    (k=256): 3, 4, 5 (Ranks #4..#6, frac < 0.14) and 6, 7 (RamSign1)
        let routed: [Vec<(usize, f32)>; 4] = [
            vec![
                (7, 0.04),
                (3, 0.10),
                (0, 0.28),
                (5, 0.07),
                (1, 0.22),
                (6, 0.06),
                (4, 0.08),
                (2, 0.15),
            ],
            vec![
                (6, 0.05),
                (2, 0.16),
                (4, 0.09),
                (1, 0.24),
                (7, 0.04),
                (0, 0.25),
                (3, 0.11),
                (5, 0.06),
            ],
            vec![
                (5, 0.08),
                (0, 0.30),
                (7, 0.05),
                (1, 0.20),
                (3, 0.09),
                (2, 0.145),
                (6, 0.065),
                (4, 0.07),
            ],
            vec![
                (4, 0.08),
                (6, 0.055),
                (1, 0.27),
                (0, 0.21),
                (5, 0.075),
                (2, 0.155),
                (7, 0.045),
                (3, 0.11),
            ],
        ];

        // (a) Verify partition_batch sets is_primary cleanly for primary vs tail & RamSign1.
        let part = disp.partition_batch(0, &routed);
        assert_eq!(part.ram_list.len(), 8);
        assert!(part.ssd_list.is_empty());
        for exp in &part.ram_list {
            let expected_primary = matches!(exp.expert_id, 0 | 1 | 2);
            assert_eq!(
                exp.is_primary, expected_primary,
                "expert {} (tier={:?}) expected is_primary={expected_primary}, got {}",
                exp.expert_id, exp.tier, exp.is_primary
            );
        }

        // Verify RamSign1 is ALWAYS is_primary=false even at Rank #1 without hybrid SSD upgrade,
        // and becomes is_primary=true ONLY when HybridRankPolicy upgrades it to sacred SsdQ2!
        let sign1_rank1_route = [vec![(9usize, 0.55f32), (8usize, 0.25f32), (3usize, 0.10f32), (6usize, 0.10f32)]];
        let part_no_hyb = disp.partition_batch(0, &sign1_rank1_route);
        let exp9_no_hyb = part_no_hyb
            .ram_list
            .iter()
            .find(|e| e.expert_id == 9)
            .expect("exp 9 in ram_list");
        assert_eq!(exp9_no_hyb.tier, ExpertTier::RamSign1);
        assert!(!exp9_no_hyb.is_primary, "RamSign1 must never be primary");
        let exp8_no_hyb = part_no_hyb
            .ssd_list
            .iter()
            .find(|e| e.expert_id == 8)
            .expect("exp 8 in ssd_list");
        assert!(exp8_no_hyb.is_primary, "Rank #2 SsdQ2 must be primary");

        disp.set_hybrid_rank_policy(Some(HybridRankPolicy::default()));
        let part_hyb = disp.partition_batch(0, &sign1_rank1_route);
        assert_eq!(part_hyb.ssd_sacred_count, 2);
        for exp in &part_hyb.ssd_list[..part_hyb.ssd_sacred_count] {
            assert!(
                exp.is_primary,
                "sacred SSD expert {} (tier={:?}) must be is_primary=true",
                exp.expert_id, exp.tier
            );
        }
        for exp in &part_hyb.ram_list {
            assert!(
                !exp.is_primary,
                "tail RAM expert {} (tier={:?}) must be is_primary=false",
                exp.expert_id, exp.tier
            );
        }
        disp.set_hybrid_rank_policy(None);

        // (b) Execute B=4 with tail_keep_k=256 and verify primary experts run at k=512 while
        //     tail experts (Ranks #4..#6, frac < 0.14) and RamSign1 run at k=256!
        let (x_i8, mut x_sc, mut x_deq) = quantize_random_inputs(0x7A11_B400, batch);
        let scales = [0.6f32, 1.8, 0.4, 2.5];
        for t in 0..batch {
            let s = 0.2 * scales[t];
            x_sc[t] *= s;
            for v in &mut x_deq[t] {
                *v *= s;
            }
        }

        let mut y_b4 = vec![0.0f32; batch * HIDDEN];
        disp.dispatch_layer(0, &x_i8, &x_sc, &routed, |_| Vec::new(), &mut y_b4)
            .expect("B=4 dispatch with tail_keep_k");

        let mut y_ref_mixed = vec![0.0f32; batch * HIDDEN];
        let mut y_ref_all_512 = vec![0.0f32; batch * HIDDEN];
        let mut y_ref_all_256 = vec![0.0f32; batch * HIDDEN];
        let kinds = [3u8, 2, 2, 2, 3, 2, 1, 1];
        for t in 0..batch {
            for &(eid, w) in &routed[t] {
                let mut wts = [0.0f32; MAX_BATCH];
                wts[t] = w;
                let mask = 1u8 << t;
                let k_expected = if matches!(eid, 0 | 1 | 2) {
                    keep_k
                } else {
                    tail_keep_k
                };
                eval_ref_masked(kinds[eid], &experts[eid], &x_deq, mask, wts, k_expected, &mut y_ref_mixed);
                eval_ref_masked(kinds[eid], &experts[eid], &x_deq, mask, wts, keep_k, &mut y_ref_all_512);
                eval_ref_masked(kinds[eid], &experts[eid], &x_deq, mask, wts, tail_keep_k, &mut y_ref_all_256);
            }
        }

        let (cos_min, max_abs_tol) = if !has_avx_vnni() {
            (0.99999f64, 1e-4f32)
        } else {
            (0.9999f64, 0.05f32)
        };

        for t in 0..batch {
            let got = &y_b4[t * HIDDEN..(t + 1) * HIDDEN];
            let exp_mixed = &y_ref_mixed[t * HIDDEN..(t + 1) * HIDDEN];
            let exp_512 = &y_ref_all_512[t * HIDDEN..(t + 1) * HIDDEN];
            let exp_256 = &y_ref_all_256[t * HIDDEN..(t + 1) * HIDDEN];
            let cos_mixed = cosine(got, exp_mixed);
            let max_err_mixed = got
                .iter()
                .zip(exp_mixed.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                cos_mixed > cos_min,
                "B=4 vs mixed ref tok={t}: cos={cos_mixed:.8} <= {cos_min} (max_err={max_err_mixed:.3e})"
            );
            assert!(
                max_err_mixed < max_abs_tol * scales[t].max(1.0),
                "B=4 vs mixed ref tok={t}: max_err={max_err_mixed:.3e}"
            );

            // Prove tail pruning actually happened AND primary experts were NOT pruned to 256!
            let err_vs_all_512 = got
                .iter()
                .zip(exp_512.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let err_vs_all_256 = got
                .iter()
                .zip(exp_256.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                err_vs_all_512 > 1e-3,
                "tok={t}: output unexpectedly matched all-512 ref (err={err_vs_all_512:.3e})"
            );
            assert!(
                err_vs_all_256 > 1e-3,
                "tok={t}: output unexpectedly matched all-256 ref (err={err_vs_all_256:.3e})"
            );
        }

        // (c) Independent B=1 per-token output must match B=4 shared-expert output!
        for t in 0..batch {
            let mut y_b1 = vec![0.0f32; HIDDEN];
            disp.dispatch_layer(
                0,
                &x_i8[t..t + 1],
                &x_sc[t..t + 1],
                &routed[t..t + 1],
                |_| Vec::new(),
                &mut y_b1,
            )
            .expect("B=1 dispatch with tail_keep_k");
            let got_b4 = &y_b4[t * HIDDEN..(t + 1) * HIDDEN];
            let cos = cosine(got_b4, &y_b1);
            let max_abs_err = got_b4
                .iter()
                .zip(y_b1.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                cos > cos_min,
                "B=4 vs B=1 tok={t}: cos={cos:.8} <= {cos_min} (max_abs_err={max_abs_err:.3e})"
            );
            assert!(
                max_abs_err < max_abs_tol * scales[t].max(1.0),
                "B=4 vs B=1 tok={t}: max_abs_err={max_abs_err:.3e}"
            );
        }

        // (d) Verify tail_keep_k == 0 disables tail pruning completely (matches all-512 ref).
        let cfg_off = disp.config().with_tail_keep_k(0);
        disp.set_config(cfg_off);
        let mut y_off = vec![0.0f32; batch * HIDDEN];
        disp.dispatch_layer(0, &x_i8, &x_sc, &routed, |_| Vec::new(), &mut y_off)
            .expect("B=4 dispatch with tail_keep_k=0");
        for t in 0..batch {
            let got = &y_off[t * HIDDEN..(t + 1) * HIDDEN];
            let exp_512 = &y_ref_all_512[t * HIDDEN..(t + 1) * HIDDEN];
            let cos = cosine(got, exp_512);
            let max_err = got
                .iter()
                .zip(exp_512.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                cos > cos_min && max_err < max_abs_tol * scales[t].max(1.0),
                "tail_keep_k=0 tok={t}: cos={cos:.8}, max_err={max_err:.3e}"
            );
        }
    }

    #[test]
    fn test_expert_parallel_threshold_matches_neuron_parallel() {
        // n_exp = 6 with nt_ep = 3 (`n_exp == 2 * nt && n_exp >= 4`) triggers Expert-Parallel,
        // while nt_np = 6 (`n_exp < 2 * nt`) triggers Neuron-Parallel (with `axpy_q2_lut4_i8_masked`
        // on x86_64 AVX-VNNI). Verify identical output for BOTH `ntok == 1` and `ntok > 1` with
        // mixed primary/tail per-expert `keep_k`!
        let n_exp = 6usize;
        let nt_ep = 3usize;
        let nt_np = 6usize;
        let experts: Vec<SyntheticExpertSet> = (0..n_exp)
            .map(|e| build_synthetic_expert(0xE974_0000 + (e as u64) * 67))
            .collect();
        let pool = CpuSpinPool::new(nt_np);
        let mut scratch = CpuScratch::new();

        let mixed_ks = [512usize, 512, 256, 256, 512, 256];
        let wts = [0.32f32, 0.26, 0.22, 0.20, 0.0, 0.0, 0.0, 0.0];

        let (x_i8_b4, mut x_sc_b4, x_deq_b4_raw) = quantize_random_inputs(0xE974_1234, 4);
        let mut x_deq_b4 = x_deq_b4_raw;
        for t in 0..4 {
            x_sc_b4[t] *= 0.25;
            for v in &mut x_deq_b4[t] {
                *v *= 0.25;
            }
        }
        let xq_b1 = QuantInputBatch::from_canonical_i8_boxed(&x_i8_b4[..1], &x_sc_b4[..1]);
        let xq_b4 = QuantInputBatch::from_canonical_i8_boxed(&x_i8_b4, &x_sc_b4);

        let masks_ntok1 = [0b0001u8; 6];
        let masks_ntok_gt1 = [0b1111u8, 0b0111, 0b1011, 0b0011, 0b1101, 0b0110];

        // 1. Q2 (`!Q3`) with mixed primary/tail `keep_k`: `ntok == 1` AND `ntok > 1`
        for &(label, batch, masks, is_single_tok) in &[
            ("Q2-ntok1", 1usize, &masks_ntok1[..], true),
            ("Q2-ntok>1", 4usize, &masks_ntok_gt1[..], false),
        ] {
            let xq = if batch == 1 { &xq_b1 } else { &xq_b4 };
            let q2_wrapped: Vec<_> = (0..n_exp)
                .map(|i| (experts[i].base2.view(), None, masks[i], wts, mixed_ks[i]))
                .collect();

            let mut y_ep = vec![0.0f32; batch * HIDDEN];
            assert!(accumulate_p23_into_partials::<false>(
                &pool,
                &mut scratch,
                &q2_wrapped,
                xq,
                nt_ep,
                true,
            ));
            reduce_unpermute_p23(&pool, &mut scratch, nt_ep, batch, &mut y_ep);

            let mut y_np = vec![0.0f32; batch * HIDDEN];
            assert!(accumulate_p23_into_partials::<false>(
                &pool,
                &mut scratch,
                &q2_wrapped,
                xq,
                nt_np,
                true,
            ));
            reduce_unpermute_p23(&pool, &mut scratch, nt_np, batch, &mut y_np);

            // For `ntok == 1`, both 512 and 256 are exact multiples of `4 * nt_np = 32`, so even on
            // x86_64 AVX-VNNI the 4-neuron LUT4 groups match identically -> `max_abs_err < 1e-4`!
            let max_abs_tol = if !has_avx_vnni() || is_single_tok {
                1e-4f32
            } else {
                0.05f32
            };
            let cos_min = if !has_avx_vnni() || is_single_tok {
                0.99999f64
            } else {
                0.9999f64
            };

            for t in 0..batch {
                let ep_t = &y_ep[t * HIDDEN..(t + 1) * HIDDEN];
                let np_t = &y_np[t * HIDDEN..(t + 1) * HIDDEN];
                let max_abs_err = ep_t
                    .iter()
                    .zip(np_t.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let cos = cosine(ep_t, np_t);
                assert!(
                    max_abs_err < max_abs_tol && cos > cos_min,
                    "{label} tok={t}: EP(n={n_exp},nt={nt_ep}) vs NP(n={n_exp},nt={nt_np}) max_abs_err={max_abs_err:.3e}, cos={cos:.8}"
                );
            }

            // Cross-check against independent scalar math reference with exact mixed `keep_k`!
            let mut y_ref = vec![0.0f32; batch * HIDDEN];
            for i in 0..n_exp {
                eval_ref_masked(
                    2,
                    &experts[i],
                    &x_deq_b4[..batch],
                    masks[i],
                    wts,
                    mixed_ks[i],
                    &mut y_ref,
                );
            }
            for t in 0..batch {
                let cos_ref = cosine(
                    &y_ep[t * HIDDEN..(t + 1) * HIDDEN],
                    &y_ref[t * HIDDEN..(t + 1) * HIDDEN],
                );
                assert!(
                    cos_ref > 0.9999,
                    "{label} tok={t} vs ref: cos={cos_ref:.8}"
                );
            }
        }

        // 2. Sign1 (`n_exp == nt_ep` EP vs `n_exp < nt_np` NP) at `tail_keep_k = 256`
        for &(label, batch, masks, is_single_tok) in &[
            ("Sign1-ntok1", 1usize, &masks_ntok1[..], true),
            ("Sign1-ntok>1", 4usize, &masks_ntok_gt1[..], false),
        ] {
            let xq = if batch == 1 { &xq_b1 } else { &xq_b4 };
            let s1_batch: Vec<_> = (0..n_exp)
                .map(|i| (experts[i].sign1.view(), masks[i], wts))
                .collect();

            let mut y_ep = vec![0.0f32; batch * HIDDEN];
            assert!(accumulate_sign1_into_partials(
                &pool,
                &mut scratch,
                &s1_batch,
                xq,
                256,
                nt_ep,
                true,
            ));
            reduce_unpermute_p23(&pool, &mut scratch, nt_ep, batch, &mut y_ep);

            let mut y_np = vec![0.0f32; batch * HIDDEN];
            assert!(accumulate_sign1_into_partials(
                &pool,
                &mut scratch,
                &s1_batch,
                xq,
                256,
                nt_np,
                true,
            ));
            reduce_unpermute_p23(&pool, &mut scratch, nt_np, batch, &mut y_np);

            let max_abs_tol = if !has_avx_vnni() || is_single_tok {
                1e-4f32
            } else {
                0.05f32
            };
            let cos_min = if !has_avx_vnni() || is_single_tok {
                0.99999f64
            } else {
                0.9999f64
            };
            for t in 0..batch {
                let ep_t = &y_ep[t * HIDDEN..(t + 1) * HIDDEN];
                let np_t = &y_np[t * HIDDEN..(t + 1) * HIDDEN];
                let max_abs_err = ep_t
                    .iter()
                    .zip(np_t.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let cos = cosine(ep_t, np_t);
                assert!(
                    max_abs_err < max_abs_tol && cos > cos_min,
                    "{label} tok={t}: EP(n={n_exp},nt={nt_ep}) vs NP(n={n_exp},nt={nt_np}) max_abs_err={max_abs_err:.3e}, cos={cos:.8}"
                );
            }
        }
    }

    #[test]
    fn test_fused_full_width_q2_and_sign1_matches_reference() {
        let max_exp = 16usize;
        let max_b = 6usize;
        let nt = 6usize; // 2048 / 6 = 341..342 -> exercises non-multiple-of-4 tail groups (cnt=1,2)

        let experts: Vec<SyntheticExpertSet> = (0..max_exp)
            .map(|e| build_synthetic_expert(0xF05E_0000 + (e as u64) * 97))
            .collect();
        let pool = CpuSpinPool::new(nt);
        let mut scratch = CpuScratch::new();

        let (x_i8_b6, mut x_sc_b6, mut x_deq_b6) = quantize_random_inputs(0xF05E_B600, max_b);
        let tok_scales = [0.25f32, 0.40, 0.18, 0.55, 0.30, 0.45];
        for t in 0..max_b {
            let s = tok_scales[t];
            x_sc_b6[t] *= s;
            for v in &mut x_deq_b6[t] {
                *v *= s;
            }
        }
        let xq_b1 = QuantInputBatch::from_canonical_i8_boxed(&x_i8_b6[..1], &x_sc_b6[..1]);
        let xq_b4 = QuantInputBatch::from_canonical_i8_boxed(&x_i8_b6[..4], &x_sc_b6[..4]);
        let xq_b6 = QuantInputBatch::from_canonical_i8_boxed(&x_i8_b6[..6], &x_sc_b6[..6]);

        // Distinct realistic router weights per expert & token
        let mut weights = vec![[0.0f32; MAX_BATCH]; max_exp];
        for e in 0..max_exp {
            for t in 0..max_b {
                weights[e][t] = 0.04 + 0.015 * (((e * 7 + t * 11) % 13) as f32);
            }
        }

        // Precompute exact per-expert full-width scalar references ONCE for all 6 tokens
        // (full-width `keep_k == MOE_INTER` has zero cross-token coupling!).
        let full_mask_6 = (1u8 << max_b) - 1;
        let mut ref_q2_per_exp = vec![vec![0.0f32; max_b * HIDDEN]; max_exp];
        let mut ref_s1_per_exp = vec![vec![0.0f32; max_b * HIDDEN]; max_exp];
        for e in 0..max_exp {
            eval_ref_masked(
                2,
                &experts[e],
                &x_deq_b6,
                full_mask_6,
                weights[e],
                MOE_INTER,
                &mut ref_q2_per_exp[e],
            );
            eval_ref_masked(
                1,
                &experts[e],
                &x_deq_b6,
                full_mask_6,
                weights[e],
                MOE_INTER,
                &mut ref_s1_per_exp[e],
            );
        }

        // Base masks for 16 experts: expert 0 hits all 6 tokens so even `n_exp == 1` exercises
        // every token in `0..batch`; remaining experts span 1..=6 active tokens (crossing the
        // 4-token chunk boundary for B=6).
        let base_masks: [u8; 16] = [
            0b11_1111, 0b01_0101, 0b10_1010, 0b11_0011, 0b00_1111, 0b11_1100, 0b10_0111, 0b01_1101,
            0b00_0001, 0b00_0010, 0b00_0100, 0b00_1000, 0b01_0000, 0b10_0000, 0b11_0111, 0b01_1011,
        ];

        let use_vnni = has_avx_vnni();
        let assert_close = |label: &str, batch: usize, n_exp: usize, got: &[f32], expected: &[f32]| {
            let (max_abs_tol, cos_min) = if !use_vnni {
                (1e-4f32, 0.999999f64)
            } else {
                (0.12f32 * (n_exp as f32).sqrt().max(1.0), 0.9999f64)
            };
            for t in 0..batch {
                let g = &got[t * HIDDEN..(t + 1) * HIDDEN];
                let r = &expected[t * HIDDEN..(t + 1) * HIDDEN];
                let max_abs_err = g
                    .iter()
                    .zip(r.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let cos = cosine(g, r);
                assert!(
                    max_abs_err < max_abs_tol && cos > cos_min,
                    "{label} (B={batch}, n_exp={n_exp}, tok={t}): max_abs_err={max_abs_err:.3e} (tol={max_abs_tol:.3e}), cos={cos:.8} (min={cos_min})"
                );
            }
        };

        let sentinel = -9876.5f32;
        for &batch in &[1usize, 4, 6] {
            let xq = match batch {
                1 => &xq_b1,
                4 => &xq_b4,
                _ => &xq_b6,
            };
            let b_mask = (1u8 << batch) - 1;

            for &n_exp in &[1usize, 6, 16] {
                let masks: Vec<u8> = (0..n_exp)
                    .map(|e| {
                        let m = base_masks[e] & b_mask;
                        if m == 0 {
                            1u8 << (e % batch)
                        } else {
                            m
                        }
                    })
                    .collect();

                let mut y_ref_q2 = vec![0.0f32; batch * HIDDEN];
                let mut y_ref_s1 = vec![0.0f32; batch * HIDDEN];
                for e in 0..n_exp {
                    for t in 0..batch {
                        if (masks[e] & (1u8 << t)) != 0 {
                            let off = t * HIDDEN;
                            for i in 0..HIDDEN {
                                y_ref_q2[off + i] += ref_q2_per_exp[e][off + i];
                                y_ref_s1[off + i] += ref_s1_per_exp[e][off + i];
                            }
                        }
                    }
                }

                let q2_batch: Vec<_> = (0..n_exp)
                    .map(|e| (experts[e].base2.view(), None, masks[e], weights[e], MOE_INTER))
                    .collect();
                let s1_batch: Vec<_> = (0..n_exp)
                    .map(|e| (experts[e].sign1.view(), masks[e], weights[e]))
                    .collect();

                // 1. Q2 fused full-width with `zero_partials = true` (poison partials + sentinel `gate_silu`)
                scratch.ensure_capacity(n_exp, batch, nt, false);
                scratch.partials_p23.fill(f32::NAN);
                scratch.gate_silu.fill(sentinel);
                assert!(accumulate_p23_into_partials::<false>(
                    &pool,
                    &mut scratch,
                    &q2_batch,
                    xq,
                    nt,
                    true,
                ));
                assert!(
                    scratch.gate_silu.iter().all(|&v| v == sentinel),
                    "Q2 fused full-width unexpectedly touched gate_silu (B={batch}, n_exp={n_exp})"
                );
                let mut y_q2 = vec![0.0f32; batch * HIDDEN];
                reduce_unpermute_p23(&pool, &mut scratch, nt, batch, &mut y_q2);
                assert_close("Q2-zero_partials=true", batch, n_exp, &y_q2, &y_ref_q2);

                // 2. Q2 fused full-width with `zero_partials = false` (two-wave accumulation into partials)
                scratch.partials_p23.fill(f32::NAN);
                scratch.gate_silu.fill(sentinel);
                let y_ref_q2_acc = if n_exp == 1 {
                    assert!(accumulate_p23_into_partials::<false>(
                        &pool,
                        &mut scratch,
                        &q2_batch,
                        xq,
                        nt,
                        true,
                    ));
                    assert!(accumulate_p23_into_partials::<false>(
                        &pool,
                        &mut scratch,
                        &q2_batch,
                        xq,
                        nt,
                        false,
                    ));
                    y_ref_q2.iter().map(|&v| v * 2.0).collect::<Vec<f32>>()
                } else {
                    let mid = n_exp / 2;
                    assert!(accumulate_p23_into_partials::<false>(
                        &pool,
                        &mut scratch,
                        &q2_batch[..mid],
                        xq,
                        nt,
                        true,
                    ));
                    assert!(accumulate_p23_into_partials::<false>(
                        &pool,
                        &mut scratch,
                        &q2_batch[mid..],
                        xq,
                        nt,
                        false,
                    ));
                    y_ref_q2.clone()
                };
                assert!(
                    scratch.gate_silu.iter().all(|&v| v == sentinel),
                    "Q2 fused full-width (zero_partials=false) touched gate_silu (B={batch}, n_exp={n_exp})"
                );
                let mut y_q2_acc = vec![0.0f32; batch * HIDDEN];
                reduce_unpermute_p23(&pool, &mut scratch, nt, batch, &mut y_q2_acc);
                assert_close("Q2-zero_partials=false", batch, n_exp, &y_q2_acc, &y_ref_q2_acc);

                // 3. Sign1 fused full-width with `zero_partials = true`
                scratch.partials_p23.fill(f32::NAN);
                scratch.gate_silu.fill(sentinel);
                assert!(accumulate_sign1_into_partials(
                    &pool,
                    &mut scratch,
                    &s1_batch,
                    xq,
                    MOE_INTER,
                    nt,
                    true,
                ));
                assert!(
                    scratch.gate_silu.iter().all(|&v| v == sentinel),
                    "Sign1 fused full-width unexpectedly touched gate_silu (B={batch}, n_exp={n_exp})"
                );
                let mut y_s1 = vec![0.0f32; batch * HIDDEN];
                reduce_unpermute_p23(&pool, &mut scratch, nt, batch, &mut y_s1);
                assert_close("Sign1-zero_partials=true", batch, n_exp, &y_s1, &y_ref_s1);

                // 4. Sign1 fused full-width with `zero_partials = false` (split + cross-tier Q2+Sign1)
                scratch.partials_p23.fill(f32::NAN);
                scratch.gate_silu.fill(sentinel);
                let y_ref_s1_acc = if n_exp == 1 {
                    assert!(accumulate_sign1_into_partials(
                        &pool,
                        &mut scratch,
                        &s1_batch,
                        xq,
                        MOE_INTER,
                        nt,
                        true,
                    ));
                    assert!(accumulate_sign1_into_partials(
                        &pool,
                        &mut scratch,
                        &s1_batch,
                        xq,
                        MOE_INTER,
                        nt,
                        false,
                    ));
                    y_ref_s1.iter().map(|&v| v * 2.0).collect::<Vec<f32>>()
                } else {
                    let mid = n_exp / 2;
                    assert!(accumulate_sign1_into_partials(
                        &pool,
                        &mut scratch,
                        &s1_batch[..mid],
                        xq,
                        MOE_INTER,
                        nt,
                        true,
                    ));
                    assert!(accumulate_sign1_into_partials(
                        &pool,
                        &mut scratch,
                        &s1_batch[mid..],
                        xq,
                        MOE_INTER,
                        nt,
                        false,
                    ));
                    y_ref_s1.clone()
                };
                assert!(
                    scratch.gate_silu.iter().all(|&v| v == sentinel),
                    "Sign1 fused full-width (zero_partials=false) touched gate_silu (B={batch}, n_exp={n_exp})"
                );
                let mut y_s1_acc = vec![0.0f32; batch * HIDDEN];
                reduce_unpermute_p23(&pool, &mut scratch, nt, batch, &mut y_s1_acc);
                assert_close("Sign1-zero_partials=false", batch, n_exp, &y_s1_acc, &y_ref_s1_acc);

                // 5. Cross-tier fused accumulation: Q2 (`zero_partials=true`) + Sign1 (`zero_partials=false`)
                scratch.partials_p23.fill(f32::NAN);
                scratch.gate_silu.fill(sentinel);
                assert!(accumulate_p23_into_partials::<false>(
                    &pool,
                    &mut scratch,
                    &q2_batch,
                    xq,
                    nt,
                    true,
                ));
                assert!(accumulate_sign1_into_partials(
                    &pool,
                    &mut scratch,
                    &s1_batch,
                    xq,
                    MOE_INTER,
                    nt,
                    false,
                ));
                assert!(
                    scratch.gate_silu.iter().all(|&v| v == sentinel),
                    "Q2+Sign1 cross-tier fused full-width touched gate_silu (B={batch}, n_exp={n_exp})"
                );
                let mut y_both = vec![0.0f32; batch * HIDDEN];
                reduce_unpermute_p23(&pool, &mut scratch, nt, batch, &mut y_both);
                let y_ref_both: Vec<f32> = y_ref_q2
                    .iter()
                    .zip(y_ref_s1.iter())
                    .map(|(a, b)| a + b)
                    .collect();
                assert_close("Q2+Sign1-cross-tier", batch, n_exp * 2, &y_both, &y_ref_both);
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_cpu_q2_and_sign1_bandwidth() {
        let n_exp = 10usize; // 60 MiB Q2 (> 24 MiB L3!)
        eprintln!(
            "has_avx_vnni={} pcores={:?} ecores={:?}",
            has_avx_vnni(),
            detect_pcore_cpus(),
            detect_ecore_cpus()
        );
        let experts: Vec<SyntheticExpertSet> = (0..n_exp)
            .map(|e| build_synthetic_expert(0xBEEF_0000 + e as u64 * 17))
            .collect();
        let pool = CpuSpinPool::new(16);
        let mut scratch = CpuScratch::new();
        let (x8_i8, x8_sc, _) = quantize_random_inputs(0x1234_5678, 8);
        let xq4 = QuantInputBatch::from_canonical_i8_boxed(&x8_i8[..4], &x8_sc[..4]);
        let xq8 = QuantInputBatch::from_canonical_i8_boxed(&x8_i8[..8], &x8_sc[..8]);
        let wts = [0.35f32, 0.25, 0.20, 0.15, 0.12, 0.10, 0.08, 0.06];

        // Realistic masks for B=4 (avg 1.8 tok/exp) and B=8 (avg 2.2 tok/exp)
        let masks4 = [0b0001u8, 0b0011, 0b0101, 0b1111, 0b0010, 0b1010, 0b0110, 0b0100, 0b1000, 0b1100];
        let masks8 = [0b0000_0011u8, 0b0000_1101, 0b0011_0010, 0b1111_0001, 0b0101_0101, 0b1010_0010, 0b0001_1000, 0b0100_0100, 0b1000_1000, 0b0010_0001];

        let q2_b4: Vec<_> = (0..n_exp).map(|i| (experts[i].base2.view(), masks4[i], wts)).collect();
        let q2_b8: Vec<_> = (0..n_exp).map(|i| (experts[i].base2.view(), masks8[i], wts)).collect();
        let s1_b4: Vec<_> = (0..n_exp).map(|i| (experts[i].sign1.view(), masks4[i], wts)).collect();
        let mut y = vec![0.0f32; 8 * HIDDEN];

        for &(label, keep_k) in &[("k=717", 717usize), ("k=512", 512usize)] {
            let bytes_q2 = n_exp as f64 * (2048.0 * 1024.0 + keep_k as f64 * 2048.0);
            let bytes_s1 = n_exp as f64 * (2048.0 * 512.0 + keep_k as f64 * 1024.0);
            for &nt in &[6usize, 8, 10, 12, 16] {
                // Warmup
                run_q2_cpu_masked_add(&pool, &mut scratch, &q2_b4, &xq4, keep_k, nt, &mut y);
                let iters = 15usize;
                let t0 = Instant::now();
                for _ in 0..iters {
                    run_q2_cpu_masked_add(&pool, &mut scratch, &q2_b4, &xq4, keep_k, nt, &mut y);
                }
                let dt_b4 = t0.elapsed().as_secs_f64() / iters as f64;

                let t1 = Instant::now();
                for _ in 0..iters {
                    run_q2_cpu_masked_add(&pool, &mut scratch, &q2_b8, &xq8, keep_k, nt, &mut y);
                }
                let dt_b8 = t1.elapsed().as_secs_f64() / iters as f64;

                let t2 = Instant::now();
                for _ in 0..iters {
                    run_sign1_cpu_masked_add(&pool, &mut scratch, &s1_b4, &xq4, keep_k, nt, &mut y);
                }
                let dt_s1 = t2.elapsed().as_secs_f64() / iters as f64;

                eprintln!(
                    "  [{label} nt={nt:2}] Q2_B4: {:5.2}ms ({:5.1} GB/s) | Q2_B8: {:5.2}ms ({:5.1} GB/s) | S1_B4: {:5.2}ms ({:5.1} GB/s)",
                    dt_b4 * 1000.0, (bytes_q2 / dt_b4) / 1e9,
                    dt_b8 * 1000.0, (bytes_q2 / dt_b8) / 1e9,
                    dt_s1 * 1000.0, (bytes_s1 / dt_s1) / 1e9,
                );
            }
        }

        // Per-stage breakdown for Q2 B=4 k=717 at nt=6 and nt=10 (Expert-Parallel vs Reduce)
        let wrapped_b4: Vec<_> = q2_b4
            .iter()
            .map(|&(b2, m, w)| (b2, None, m, w, DEFAULT_KEEP_K))
            .collect();
        for &nt in &[6usize, 10usize] {
            let iters = 15usize;
            let mut acc_s = 0.0f64;
            let mut red_s = 0.0f64;
            for _ in 0..iters {
                let ta = Instant::now();
                accumulate_p23_into_partials::<false>(
                    &pool,
                    &mut scratch,
                    &wrapped_b4,
                    &xq4,
                    nt,
                    true,
                );
                acc_s += ta.elapsed().as_secs_f64();
                let tr = Instant::now();
                reduce_unpermute_p23(&pool, &mut scratch, nt, 4, &mut y);
                red_s += tr.elapsed().as_secs_f64();
            }
            eprintln!(
                "  [breakdown Q2_B4 k=717 nt={nt:2}] fused_ep={:.3}ms | reduce_unperm={:.3}ms",
                (acc_s / iters as f64) * 1000.0,
                (red_s / iters as f64) * 1000.0,
            );
        }
    }

    #[test]
    fn test_fused_q2_gate_skip_eps_exact_b1_b4_equivalence() {
        let exp0 = build_synthetic_expert(0xAA11_0001);
        let exp1 = build_synthetic_expert(0xAA11_0002);
        let pool = CpuSpinPool::new(4);
        let mut scratch = CpuScratch::new();
        let (x4_i8, x4_sc, _x4_deq) = quantize_random_inputs(0x6A7E_5C19, 4);
        let xq4 = QuantInputBatch::from_canonical_i8_boxed(&x4_i8, &x4_sc);
        let w0 = [0.60f32, 0.35, 0.50, 0.25, 0.0, 0.0, 0.0, 0.0];
        let w1 = [0.22f32, 0.45, 0.30, 0.55, 0.0, 0.0, 0.0, 0.0];
        let eps = [0.15f32, 0.25f32];

        // B=4 fused call with distinct per-expert `eps` and partial/full masks
        let mut y_b4 = vec![0.0f32; 4 * HIDDEN];
        let batch_exps = [
            (exp0.base2.view(), None, 0b1101u8, w0, MOE_INTER),
            (exp1.base2.view(), None, 0b1011u8, w1, MOE_INTER),
        ];
        assert!(accumulate_p23_into_partials_eps::<false>(
            &pool,
            &mut scratch,
            &batch_exps,
            Some(&eps),
            &xq4,
            4,
            true,
        ));
        reduce_unpermute_p23(&pool, &mut scratch, 4, 4, &mut y_b4);

        // Compare against independent B=1 runs for each token `t = 0..4` -> exact B=1 == B>1!
        for t in 0..4 {
            let xq1 = QuantInputBatch::from_canonical_i8_boxed(&x4_i8[t..t + 1], &x4_sc[t..t + 1]);
            let mut y_b1 = vec![0.0f32; HIDDEN];
            let mut m0 = [0.0f32; MAX_BATCH];
            let mut m1 = [0.0f32; MAX_BATCH];
            m0[0] = w0[t];
            m1[0] = w1[t];
            let mut exps_t = Vec::new();
            let mut eps_t = Vec::new();
            if (0b1101u8 & (1u8 << t)) != 0 {
                exps_t.push((exp0.base2.view(), None, 0b0001u8, m0, MOE_INTER));
                eps_t.push(eps[0]);
            }
            if (0b1011u8 & (1u8 << t)) != 0 {
                exps_t.push((exp1.base2.view(), None, 0b0001u8, m1, MOE_INTER));
                eps_t.push(eps[1]);
            }
            assert!(accumulate_p23_into_partials_eps::<false>(
                &pool,
                &mut scratch,
                &exps_t,
                Some(&eps_t),
                &xq1,
                4,
                true,
            ));
            reduce_unpermute_p23(&pool, &mut scratch, 4, 1, &mut y_b1);
            let got = &y_b4[t * HIDDEN..(t + 1) * HIDDEN];
            let cos = cosine(got, &y_b1);
            assert!(
                cos > 0.9998,
                "gate_skip_eps B=4 vs B=1 mismatch at tok={t}: cos={cos:.7}"
            );
        }
    }

    #[test]
    fn test_nvme_priority_queue_cancellation_and_tagged_prefetch() {
        let dir = std::env::temp_dir().join(format!(
            "flact_prio_cancel_tagged_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("layer_00.flact2");

        let n_exp = 6usize;
        let experts: Vec<SyntheticExpertSet> = (0..n_exp)
            .map(|e| build_synthetic_expert(0xC0DE_1000 + e as u64 * 13))
            .collect();
        let compiled: Vec<CompiledExpertV2> = experts
            .iter()
            .map(|e| CompiledExpertV2 {
                imp: e.compiled.imp.clone(),
                gate_sc2: e.compiled.gate_sc2.clone(),
                up_sc2: e.compiled.up_sc2.clone(),
                dn_sc2: e.compiled.dn_sc2.clone(),
                gate_base2: e.compiled.gate_base2.clone(),
                up_base2: e.compiled.up_base2.clone(),
                dn_base2: e.compiled.dn_base2.clone(),
                gate_sc3: e.compiled.gate_sc3.clone(),
                up_sc3: e.compiled.up_sc3.clone(),
                dn_sc3: e.compiled.dn_sc3.clone(),
                gate_lsb1: e.compiled.gate_lsb1.clone(),
                up_lsb1: e.compiled.up_lsb1.clone(),
                dn_lsb1: e.compiled.dn_lsb1.clone(),
            })
            .collect();
        write_layer_v2(
            &path,
            0,
            HIDDEN as u32,
            MOE_INTER as u32,
            4,
            11,
            22,
            &vec![0.0f32; n_exp * HIDDEN],
            &vec![0.0f32; n_exp],
            &compiled,
        )
        .unwrap();

        // 1. Single-worker NvmeColdReader: verify cooperative cancellation & high/low priority queue
        //    safety (no hangs, no stale reads, zero bounce-slot leaks).
        let mut reader = NvmeColdReader::new(1, 10).unwrap();
        reader.register_layer_file(0, &path).unwrap();
        let reader = Arc::new(reader);

        // Submit speculative low-prio batch and cancel it immediately, while submitting a high-prio batch.
        let low_batch = reader
            .try_submit_cold_reads(0, &[0, 1, 2, 3], 2)
            .unwrap()
            .expect("low prio batch");
        low_batch.cancel();
        assert!(low_batch.is_cancelled());
        let high_batch = reader.submit_cold_reads(0, &[4, 5]).unwrap();

        // High-prio batch must complete cleanly with valid data.
        let mut ready = Vec::new();
        let mut high_seen = Vec::new();
        while reader.drain_ready_indices(&high_batch, &mut ready).unwrap() {
            for &(idx, eid) in &ready {
                let sl = high_batch.slot_slice(idx);
                let view = high_batch.base2_view(sl);
                assert_eq!(view.gate_base2(), experts[eid].compiled.gate_base2.as_slice());
                high_seen.push(eid);
            }
        }
        high_seen.sort_unstable();
        assert_eq!(high_seen, vec![4, 5]);

        // Cancelled batch must refuse wait_and_get_buf / try_swap_completed_buf and drop cleanly.
        assert!(reader.wait_and_get_buf(&low_batch, 3).is_err());
        let mut dummy = AlignedBounceBuf::alloc(BASE2_EXPERT_BYTES).unwrap();
        assert!(!low_batch.try_swap_completed_buf(3, &mut dummy));
        drop(high_batch);
        drop(low_batch);
        assert_eq!(reader.pool().available(), reader.pool().capacity());

        // 2. Verify `prefetch_layer_q2_tagged`: `is_sacred_pred` gates resident `RamSign1`!
        //    - exp 0: VramQ4
        //    - exp 1: RamQ2 (resident)
        //    - exp 2: RamSign1 (resident in Sign1 pool!)
        //    - exp 3, 4, 5: SsdQ2
        let mut residency = ModelResidency::new_uniform(1, n_exp, ExpertTier::SsdQ2);
        residency.set_tier(0, 0, ExpertTier::VramQ4, 0);
        residency.set_tier(0, 1, ExpertTier::RamQ2, 0);

        let mut ram_store = CpuRamExpertStore::new(1, n_exp);
        ram_store.allocate_sign1_pool(0, 2).unwrap();
        ram_store.insert_q2(
            0,
            1,
            Arc::new(OwnedBase2Expert::from_view(experts[1].base2.view()).unwrap()),
        );
        let s1_slot = ram_store
            .insert_sign1(
                0,
                2,
                OwnedSign1Expert::from_bytes(experts[2].sign1.as_bytes(), HIDDEN, MOE_INTER)
                    .unwrap(),
            )
            .unwrap();
        residency.set_tier(0, 2, ExpertTier::RamSign1, s1_slot);

        let pool = Arc::new(CpuSpinPool::new(2));
        let mut disp = TierDispatcher::new_mutable(
            residency,
            ram_store,
            Some(Arc::clone(&reader)),
            pool,
            DispatcherConfig::default().with_cpu_threads(2),
        )
        .with_hybrid_rank_policy(Some(HybridRankPolicy::default()));

        // Non-sacred RamSign1 (2, false) MUST be skipped; SsdQ2 (3, false) MUST be prefetched.
        let n1 = disp
            .prefetch_layer_q2_tagged(0, &[(0, true), (1, true), (2, false), (3, false)], 2)
            .unwrap();
        assert_eq!(n1, 1);
        assert_eq!(disp.pending_prefetch_info(), Some((0, &[3][..])));

        // Sacred RamSign1 (2, true) MUST be prefetched under HybridRankPolicy!
        let n2 = disp
            .prefetch_layer_q2_tagged(0, &[(2, true), (4, false)], 2)
            .unwrap();
        assert_eq!(n2, 2);
        assert_eq!(disp.pending_prefetch_info(), Some((0, &[2, 4][..])));

        // Duplicate with non-sacred first then sacred second: still prefetches RamSign1 (2)!
        let n3 = disp
            .prefetch_layer_q2_tagged(0, &[(2, false), (2, true)], 2)
            .unwrap();
        assert_eq!(n3, 1);
        assert_eq!(disp.pending_prefetch_info(), Some((0, &[2][..])));

        disp.clear_pending_prefetch();
        assert_eq!(reader.pool().available(), reader.pool().capacity());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_fused_full_width_ram_q2_sign1_and_ready_prefetch_bit_exact() {
        let dir = std::env::temp_dir().join(format!(
            "flact_fused_fw_pf_exact_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("layer_00.flact2");

        // 5 experts: 0=RamQ2(owned), 1=RamQ2(pooled), 2=RamSign1(pooled), 3=SsdQ2(prefetched), 4=SsdQ2(unprefetched)
        let n_exp = 5usize;
        let experts: Vec<SyntheticExpertSet> = (0..n_exp)
            .map(|e| build_synthetic_expert(0xF05E_0000 + e as u64 * 29))
            .collect();
        let compiled: Vec<CompiledExpertV2> = experts
            .iter()
            .map(|e| CompiledExpertV2 {
                imp: e.compiled.imp.clone(),
                gate_sc2: e.compiled.gate_sc2.clone(),
                up_sc2: e.compiled.up_sc2.clone(),
                dn_sc2: e.compiled.dn_sc2.clone(),
                gate_base2: e.compiled.gate_base2.clone(),
                up_base2: e.compiled.up_base2.clone(),
                dn_base2: e.compiled.dn_base2.clone(),
                gate_sc3: e.compiled.gate_sc3.clone(),
                up_sc3: e.compiled.up_sc3.clone(),
                dn_sc3: e.compiled.dn_sc3.clone(),
                gate_lsb1: e.compiled.gate_lsb1.clone(),
                up_lsb1: e.compiled.up_lsb1.clone(),
                dn_lsb1: e.compiled.dn_lsb1.clone(),
            })
            .collect();
        write_layer_v2(
            &path,
            0,
            HIDDEN as u32,
            MOE_INTER as u32,
            4,
            11,
            22,
            &vec![0.0f32; n_exp * HIDDEN],
            &vec![0.0f32; n_exp],
            &compiled,
        )
        .unwrap();

        let make_disp = || {
            let mut residency = ModelResidency::new_uniform(1, n_exp, ExpertTier::SsdQ2);
            let mut ram_store = CpuRamExpertStore::new(1, n_exp);
            ram_store.allocate_q2_pool(0, 2).unwrap();
            ram_store.allocate_sign1_pool(0, 2).unwrap();

            residency.set_tier(0, 0, ExpertTier::RamQ2, 0);
            ram_store.insert_q2(
                0,
                0,
                Arc::new(OwnedBase2Expert::from_view(experts[0].base2.view()).unwrap()),
            );
            let q2_slot = ram_store
                .insert_q2_pooled(
                    0,
                    1,
                    OwnedBase2Expert::from_view(experts[1].base2.view()).unwrap(),
                )
                .unwrap();
            residency.set_tier(0, 1, ExpertTier::RamQ2, q2_slot);
            let s1_slot = ram_store
                .insert_sign1(
                    0,
                    2,
                    OwnedSign1Expert::from_bytes(experts[2].sign1.as_bytes(), HIDDEN, MOE_INTER)
                        .unwrap(),
                )
                .unwrap();
            residency.set_tier(0, 2, ExpertTier::RamSign1, s1_slot);

            // Use 1 NVMe worker thread so `disp_ref` completes `[3, 4]` in deterministic order
            // matching `disp_pf` (`ReadyPrefetch(3)` followed by cold `4`) for 0-ULP bit-exactness!
            let mut reader = NvmeColdReader::new(1, 8).unwrap();
            reader.register_layer_file(0, &path).unwrap();
            let reader = Arc::new(reader);

            let pool = Arc::new(CpuSpinPool::new(4));
            let cfg = DispatcherConfig::default()
                .with_keep_k(MOE_INTER)
                .with_cpu_threads(4);
            let disp = TierDispatcher::new_mutable(
                residency,
                ram_store,
                Some(Arc::clone(&reader)),
                pool,
                cfg,
            );
            (disp, reader)
        };

        let (x4_i8, x4_sc, _) = quantize_random_inputs(0x5151_ABCD, 4);
        let routed_b4: [Vec<(usize, f32)>; 4] = [
            vec![(0, 0.35), (1, 0.25), (2, 0.15), (3, 0.15), (4, 0.10)],
            vec![(1, 0.40), (2, 0.30), (3, 0.30)],
            vec![(0, 0.50), (3, 0.30), (4, 0.20)],
            vec![(2, 0.45), (4, 0.55)],
        ];

        for &batch in &[1usize, 4usize] {
            let (mut disp_pf, reader_pf) = make_disp();
            let (mut disp_ref, reader_ref) = make_disp();

            // Prefetch expert 3 and wait until it is ALREADY complete so the fused
            // `RamQ2 + RamSign1 + ReadyPrefetch` 1-barrier fast path triggers!
            assert_eq!(disp_pf.prefetch_layer_q2(0, &[3], 1).unwrap(), 1);
            while !disp_pf.pending_prefetches[0]
                .as_ref()
                .unwrap()
                .batch
                .is_complete()
            {
                thread::yield_now();
            }

            let mut y_pf = vec![0.0f32; batch * HIDDEN];
            let mut y_ref = vec![0.0f32; batch * HIDDEN];
            disp_pf
                .dispatch_layer_split_gpu(
                    0,
                    &x4_i8[..batch],
                    &x4_sc[..batch],
                    &routed_b4[..batch],
                    |_| (),
                    |_| Vec::new(),
                    &mut y_pf,
                )
                .unwrap();
            disp_ref
                .dispatch_layer_split_gpu(
                    0,
                    &x4_i8[..batch],
                    &x4_sc[..batch],
                    &routed_b4[..batch],
                    |_| (),
                    |_| Vec::new(),
                    &mut y_ref,
                )
                .unwrap();

            assert_eq!(
                y_pf, y_ref,
                "1-barrier fused RamQ2+RamSign1+ReadyPrefetch must be 100% bit-exact (B={batch})!"
            );
            assert_eq!(reader_pf.pool().available(), reader_pf.pool().capacity());
            assert_eq!(reader_ref.pool().available(), reader_ref.pool().capacity());
        }

        // Also verify padded `partials_p23` (+16 floats NaN-poisoned) + parallel `reduce_unpermute_p23`
        // matches single-threaded reduction bit-for-bit across `nt = 1, 2, 4, 8` and `batch = 1, 4, 8`.
        let pool = CpuSpinPool::new(8);
        let mut scratch = CpuScratch::new();
        for &batch in &[1usize, 4usize, 8usize] {
            for &nt in &[1usize, 2usize, 4usize, 8usize] {
                scratch.ensure_p23_partials_only(batch, nt);
                scratch.partials_p23.fill(f32::NAN);
                let stride = p23_partials_stride(batch);
                let mut rng = Rng::new(0x7777_0000 ^ ((batch as u64) << 8) ^ nt as u64);
                for tid in 0..nt {
                    let base = tid * stride;
                    for i in 0..batch * HIDDEN {
                        scratch.partials_p23[base + i] = rng.next_f32() * 3.0 - 1.5;
                    }
                    // Verify trailing 16 floats remain NaN!
                    for p in 0..PARTIALS_P23_PAD {
                        assert!(scratch.partials_p23[base + batch * HIDDEN + p].is_nan());
                    }
                }
                let mut y_par = vec![0.25f32; batch * HIDDEN];
                reduce_unpermute_p23(&pool, &mut scratch, nt, batch, &mut y_par);

                let mut y_ser = vec![0.25f32; batch * HIDDEN];
                for t in 0..batch {
                    let tok_off = t * HIDDEN;
                    for pos in 0..HIDDEN {
                        let mut sum = 0.0f32;
                        for tid in 0..nt {
                            sum += scratch.partials_p23[tid * stride + tok_off + pos];
                        }
                        y_ser[tok_off + cpu_slot_to_canon(pos)] += sum;
                    }
                }
                assert!(y_par.iter().all(|v| v.is_finite()));
                assert_eq!(
                    y_par, y_ser,
                    "parallel padded reduce_unpermute_p23 must be bit-exact (B={batch}, nt={nt})"
                );
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_axpy_q2_lut4_i8_masked_m16_bit_exact() {
        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma"))
        {
            return;
        }
        let mut rng = Rng::new(0x1616_2026);
        let mut rows = vec![[0u8; 1024]; 16];
        for r in &mut rows {
            for b in r.iter_mut() {
                *b = (rng.next_u64() & 0xFF) as u8;
            }
        }
        let mut all_ptrs = [ptr::null::<u8>(); 16];
        for m in 0..16 {
            all_ptrs[m] = rows[m].as_ptr();
        }

        for &batch in &[1usize, 2, 3, 4, 6, 8] {
            let toks: Vec<usize> = (0..batch).collect();
            for cnt_total in 1..=16usize {
                let mut coeffs = [[0.0f32; MAX_BATCH]; 16];
                for m in 0..cnt_total {
                    for &t in &toks {
                        // Mix normal, skewed, and exact-zero tokens to exercise compaction & tiling!
                        if batch >= 3 && t == 1 && m % 3 == 0 {
                            coeffs[m][t] = 0.0;
                        } else if batch >= 4 && t == 2 {
                            coeffs[m][t] = 0.0;
                        } else {
                            coeffs[m][t] = rng.next_f32() * 5.0 - 2.5;
                        }
                    }
                }

                let mut y_m16 = vec![0.125f32; batch * HIDDEN];
                let mut y_m4 = vec![0.125f32; batch * HIDDEN];

                unsafe {
                    axpy_q2_lut4_i8_masked_m16(
                        &all_ptrs,
                        &coeffs,
                        cnt_total,
                        &toks,
                        y_m16.as_mut_ptr(),
                    );
                    let mut base = 0usize;
                    while base < cnt_total {
                        let cnt = (cnt_total - base).min(4);
                        let mut bp = [ptr::null::<u8>(); 4];
                        let mut cc = [[0.0f32; MAX_BATCH]; 4];
                        for m in 0..cnt {
                            bp[m] = all_ptrs[base + m];
                            cc[m] = coeffs[base + m];
                        }
                        axpy_q2_lut4_i8_masked(bp, cc, cnt, &toks, y_m4.as_mut_ptr());
                        base += cnt;
                    }
                }

                assert_eq!(
                    y_m16, y_m4,
                    "M=16 L1d-tiled Q2 AXPY must be 100% bit-exact vs 4-neuron calls (B={batch}, M={cnt_total})"
                );
            }
        }
    }

    #[test]
    fn test_dual_format_tail_prefetch_lossless_guard_and_byte_budget() {
        let dir = std::env::temp_dir().join(format!(
            "flact_dual_pf_guard_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path_v2 = dir.join("layer_00.flact2");
        let path_v1 = dir.join("layer_00.flact1");

        // 8 experts: 0,1 = VRAM; 2 = RamQ2; 3,4,5,6,7 = SsdQ2
        let n_exp = 8usize;
        let experts: Vec<SyntheticExpertSet> = (0..n_exp)
            .map(|e| build_synthetic_expert(0xD0A1_0000 + e as u64 * 41))
            .collect();
        let compiled_v2: Vec<CompiledExpertV2> = experts
            .iter()
            .map(|e| CompiledExpertV2 {
                imp: e.compiled.imp.clone(),
                gate_sc2: e.compiled.gate_sc2.clone(),
                up_sc2: e.compiled.up_sc2.clone(),
                dn_sc2: e.compiled.dn_sc2.clone(),
                gate_base2: e.compiled.gate_base2.clone(),
                up_base2: e.compiled.up_base2.clone(),
                dn_base2: e.compiled.dn_base2.clone(),
                gate_sc3: e.compiled.gate_sc3.clone(),
                up_sc3: e.compiled.up_sc3.clone(),
                dn_sc3: e.compiled.dn_sc3.clone(),
                gate_lsb1: e.compiled.gate_lsb1.clone(),
                up_lsb1: e.compiled.up_lsb1.clone(),
                dn_lsb1: e.compiled.dn_lsb1.clone(),
            })
            .collect();
        write_layer_v2(
            &path_v2,
            0,
            HIDDEN as u32,
            MOE_INTER as u32,
            4,
            17,
            29,
            &vec![0.0f32; n_exp * HIDDEN],
            &vec![0.0f32; n_exp],
            &compiled_v2,
        )
        .unwrap();
        let sign1_owned: Vec<OwnedSign1Expert> = experts
            .iter()
            .map(|e| OwnedSign1Expert::from_bytes(e.sign1.as_bytes(), HIDDEN, MOE_INTER).unwrap())
            .collect();
        write_layer_v1(
            &path_v1,
            0,
            HIDDEN as u32,
            MOE_INTER as u32,
            17,
            29,
            &sign1_owned,
        )
        .unwrap();

        let make_disp = || {
            let mut residency = ModelResidency::new_uniform(1, n_exp, ExpertTier::SsdQ2);
            residency.set_tier(0, 0, ExpertTier::VramQ4, 0);
            residency.set_tier(0, 1, ExpertTier::VramQ4, 1);
            residency.set_tier(0, 2, ExpertTier::RamQ2, 0);

            let mut ram_store = CpuRamExpertStore::new(1, n_exp);
            ram_store.insert_q2(
                0,
                2,
                Arc::new(OwnedBase2Expert::from_view(experts[2].base2.view()).unwrap()),
            );

            // Use 1 NVMe worker so `disp_ref` completes `[3, 4]` in deterministic order matching
            // serialized `low_prio` prefetch (`3` then `4`) for 0-ULP bit-exact comparison!
            let mut reader = NvmeColdReader::new(1, 12).unwrap();
            reader.register_layer_file(0, &path_v2).unwrap();
            reader.register_secondary_sign1_file(0, &path_v1).unwrap();
            let reader = Arc::new(reader);

            let pool = Arc::new(CpuSpinPool::new(4));
            let policy = HybridRankPolicy {
                sacred_q2_rank_all: 0,
                sacred_q2_frac_all: 0.25,
                anchor_tokens: 1,
                sacred_q2_rank_anchor: 0,
                sacred_q2_frac_anchor: 0.25,
                max_renorm: 1.35, // 1 / 1.35 = 0.7407
                use_sign1_for_non_sacred_ssd: true,
                ..HybridRankPolicy::default()
            };
            let disp = TierDispatcher::new_mutable(
                residency,
                ram_store,
                Some(Arc::clone(&reader)),
                pool,
                DispatcherConfig::default()
                    .with_keep_k(256)
                    .with_cpu_threads(4),
            )
            .with_adaptive_k(Some(AdaptiveKConfig {
                tau_min: 0.14,
                tau_cov: 0.80,
                max_ssd_cap: 0,
            }))
            .with_hybrid_rank_policy(Some(policy));
            (disp, reader)
        };

        let (mut disp, reader) = make_disp();
        let (mut disp_ref, reader_ref) = make_disp();

        // 1. Byte-budget cap (`6.5 MiB`): 2 cold sacred `.flact2` candidates -> MUST cap at 1 × `.flact2`!
        let n_sacred = disp
            .prefetch_layer_smart(SmartPrefetchRequest {
                next_layer: 0,
                candidates: &[(3, true, false), (4, true, false)],
                t0_top_k: &[(3, 0.35), (4, 0.25), (0, 0.20), (1, 0.20)],
                max_experts: 2,
                max_bytes: DEFAULT_PREFETCH_BYTE_BUDGET,
            })
            .unwrap();
        assert_eq!(n_sacred, 1, "6.5 MiB byte budget must cap .flact2 prefetch at 1");
        assert_eq!(disp.pending_prefetch_info(), Some((0, &[3][..])));
        assert_eq!(disp.pending_prefetch_item_is_sign1(0), Some(false));
        disp.clear_pending_prefetch();

        // 2. Rank #1 resident (VRAM 0) + sufficient fast mass (0.80 >= 1/1.35 = 0.7407) + `max_ssd_cap == 0`:
        //    MUST emit 0 prefetches (no wasted non-sacred SSD read)!
        let n_zero = disp
            .prefetch_layer_smart(SmartPrefetchRequest {
                next_layer: 0,
                candidates: &[(0, true, false), (3, false, true)],
                t0_top_k: &[
                    (0, 0.35),
                    (1, 0.25),
                    (2, 0.20),
                    (3, 0.10),
                    (4, 0.10),
                ],
                max_experts: 2,
                max_bytes: DEFAULT_PREFETCH_BYTE_BUDGET,
            })
            .unwrap();
        assert_eq!(n_zero, 0, "high fast mass with max_ssd_cap=0 must emit 0 prefetches");

        // 3a. Pass 3 `.flact1` tail-rescue gates (`pred_covered < target_mass - 0.02`,
        //     `frac >= 0.12`, `rescue_cap = limit.min(1)`):
        //     - Borderline fast mass `0.73 >= target_mass - 0.02 (0.7207)` MUST emit 0 prefetches!
        let n_borderline = disp
            .prefetch_layer_smart(SmartPrefetchRequest {
                next_layer: 0,
                candidates: &[(0, true, false)],
                t0_top_k: &[(0, 0.42), (1, 0.31), (3, 0.15), (4, 0.12)],
                max_experts: 2,
                max_bytes: DEFAULT_PREFETCH_BYTE_BUDGET,
            })
            .unwrap();
        assert_eq!(
            n_borderline, 0,
            "borderline pred_covered >= target_mass - 0.02 must emit 0 prefetches"
        );

        //     - Low fast mass (0.56) with tail `frac = 0.11 < 0.12` MUST emit 0 prefetches!
        let n_low_frac = disp
            .prefetch_layer_smart(SmartPrefetchRequest {
                next_layer: 0,
                candidates: &[(0, true, false)],
                t0_top_k: &[
                    (0, 0.28),
                    (1, 0.28),
                    (3, 0.11),
                    (4, 0.11),
                    (5, 0.11),
                    (6, 0.11),
                ],
                max_experts: 2,
                max_bytes: DEFAULT_PREFETCH_BYTE_BUDGET,
            })
            .unwrap();
        assert_eq!(
            n_low_frac, 0,
            "Pass 3 tail rescue must reject candidates with frac < 0.12"
        );

        //     - Fast mass `0.70 < target_mass - 0.02 (0.7207)` with heavy tail `frac = 0.15 >= 0.12`:
        //       MUST emit 1 `.flact1` tail rescue (expert 3)!
        let n_heavy_tail = disp
            .prefetch_layer_smart(SmartPrefetchRequest {
                next_layer: 0,
                candidates: &[(0, true, false)],
                t0_top_k: &[(0, 0.40), (1, 0.30), (3, 0.15), (4, 0.15)],
                max_experts: 2,
                max_bytes: DEFAULT_PREFETCH_BYTE_BUDGET,
            })
            .unwrap();
        assert_eq!(
            n_heavy_tail, 1,
            "pred_covered < target_mass - 0.02 with frac >= 0.12 must emit 1 .flact1 tail rescue"
        );
        assert_eq!(disp.pending_prefetch_info(), Some((0, &[3][..])));
        assert_eq!(disp.pending_prefetch_item_is_sign1(0), Some(true));
        disp.clear_pending_prefetch();

        // 3b. Rank #1 resident (VRAM 0) + low fast mass (0.45 < 0.7207) + high-weight non-sacred
        //     tails (`>= 0.12`): `rescue_cap = limit.min(1)` MUST emit 1 `.flact1` rescue (expert 3)!
        let t0_low_fast = [
            (0usize, 0.25f32), // VRAM (Rank #1, resident)
            (1, 0.20),         // VRAM -> fast mass = 0.45 < 0.7207!
            (3, 0.19),         // SsdQ2 non-sacred rescue #1 (`0.19 >= 0.12`) -> emitted!
            (4, 0.18),         // SsdQ2 non-sacred rescue #2 (capped by `rescue_cap = 1`)
            (5, 0.09),         // SsdQ2
            (6, 0.09),         // SsdQ2
        ];
        let n_tail = disp
            .prefetch_layer_smart(SmartPrefetchRequest {
                next_layer: 0,
                candidates: &[(0, true, false)],
                t0_top_k: &t0_low_fast,
                max_experts: 2,
                max_bytes: DEFAULT_PREFETCH_BYTE_BUDGET,
            })
            .unwrap();
        assert_eq!(
            n_tail, 1,
            "Pass 3 rescue_cap = 1 must emit 1 .flact1 tail rescue"
        );
        assert_eq!(disp.pending_prefetch_info(), Some((0, &[3][..])));
        assert_eq!(disp.pending_prefetch_item_is_sign1(0), Some(true));

        // 4. Lossless format guard (HIT case): dispatch with `t0_low_fast` where {3, 4} are NON-SACRED
        //    rescues -> MUST hit `.flact1` prefetch (expert 3) and match unprefetched reference bit-for-bit!
        let (x_i8, x_sc, _) = quantize_random_inputs(0xD0A1_BEEF, 1);
        let routed_non_sacred = [t0_low_fast.to_vec()];
        let hits_before = disp.dynamic_cache_stats().prefetch_hits;
        let mut y_pf = vec![0.0f32; HIDDEN];
        let mut y_ref = vec![0.0f32; HIDDEN];
        disp.dispatch_layer_split_gpu(
            0,
            &x_i8,
            &x_sc,
            &routed_non_sacred,
            |_| (),
            |_| Vec::new(),
            &mut y_pf,
        )
        .unwrap();
        disp_ref
            .dispatch_layer_split_gpu(
                0,
                &x_i8,
                &x_sc,
                &routed_non_sacred,
                |_| (),
                |_| Vec::new(),
                &mut y_ref,
            )
            .unwrap();
        assert_eq!(
            disp.dynamic_cache_stats().prefetch_hits - hits_before,
            1,
            "non-sacred tail rescue must match the .flact1 prefetch!"
        );
        assert_eq!(y_pf, y_ref, ".flact1 tail prefetch output must be bit-exact!");

        // 5. Lossless format guard (REJECT sacred case): prefetch expert 3 as `.flact1`, then
        //    actually route expert 3 as SACRED Rank #1! Guard MUST reject `.flact1`, record a miss,
        //    and fetch exact `.flact2` Q2 so output is bit-exact vs reference `.flact2`!
        let n_s1 = disp
            .prefetch_layer_smart(SmartPrefetchRequest {
                next_layer: 0,
                candidates: &[(0, true, false)],
                t0_top_k: &[(0, 0.30), (1, 0.25), (3, 0.20), (4, 0.15), (5, 0.10)],
                max_experts: 1,
                max_bytes: DEFAULT_PREFETCH_BYTE_BUDGET,
            })
            .unwrap();
        assert_eq!(n_s1, 1);
        assert_eq!(disp.pending_prefetch_info(), Some((0, &[3][..])));
        assert_eq!(disp.pending_prefetch_item_is_sign1(0), Some(true));

        let hits_before_guard = disp.dynamic_cache_stats().prefetch_hits;
        let misses_before_guard = disp.dynamic_cache_stats().prefetch_misses;
        // Expert 3 is now Rank #1 (SACRED exact Q2!)
        let routed_sacred = [vec![(3usize, 0.45f32), (0, 0.30), (1, 0.25)]];
        let mut y_sacred_pf = vec![0.0f32; HIDDEN];
        let mut y_sacred_ref = vec![0.0f32; HIDDEN];
        disp.dispatch_layer_split_gpu(
            0,
            &x_i8,
            &x_sc,
            &routed_sacred,
            |_| (),
            |_| Vec::new(),
            &mut y_sacred_pf,
        )
        .unwrap();
        disp_ref
            .dispatch_layer_split_gpu(
                0,
                &x_i8,
                &x_sc,
                &routed_sacred,
                |_| (),
                |_| Vec::new(),
                &mut y_sacred_ref,
            )
            .unwrap();
        assert_eq!(
            disp.dynamic_cache_stats().prefetch_hits,
            hits_before_guard,
            "lossless format guard MUST reject .flact1 prefetch for a sacred Q2 slot!"
        );
        assert_eq!(
            disp.dynamic_cache_stats().prefetch_misses,
            misses_before_guard + 1,
            "rejected .flact1 sacred mismatch must be counted as a prefetch miss"
        );
        assert_eq!(
            y_sacred_pf, y_sacred_ref,
            "sacred slot must execute exact .flact2 Q2, NEVER degraded .flact1!"
        );

        // 6. Non-blocking retire + zero bounce-pool leak check
        let _ = disp.prefetch_layer_q2(0, &[5, 6], 2).unwrap();
        disp.retire_pending_prefetch_nonblocking();
        assert_eq!(disp.pending_prefetch_info(), None);
        disp.clear_pending_prefetch();
        assert_eq!(reader.pool().available(), reader.pool().capacity());
        assert_eq!(reader_ref.pool().available(), reader_ref.pool().capacity());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_nvme_in_flight_low_cap_promote_and_chunked_cancel() {
        let dir = std::env::temp_dir().join(format!(
            "flact_nvme_low_prio_sched_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path_v2 = dir.join("layer_00.flact2");
        let path_v1 = dir.join("layer_00.flact1");

        let n_exp = 8usize;
        let experts: Vec<SyntheticExpertSet> = (0..n_exp)
            .map(|e| build_synthetic_expert(0x5C4E_0000 + e as u64 * 53))
            .collect();
        let compiled_v2: Vec<CompiledExpertV2> = experts
            .iter()
            .map(|e| CompiledExpertV2 {
                imp: e.compiled.imp.clone(),
                gate_sc2: e.compiled.gate_sc2.clone(),
                up_sc2: e.compiled.up_sc2.clone(),
                dn_sc2: e.compiled.dn_sc2.clone(),
                gate_base2: e.compiled.gate_base2.clone(),
                up_base2: e.compiled.up_base2.clone(),
                dn_base2: e.compiled.dn_base2.clone(),
                gate_sc3: e.compiled.gate_sc3.clone(),
                up_sc3: e.compiled.up_sc3.clone(),
                dn_sc3: e.compiled.dn_sc3.clone(),
                gate_lsb1: e.compiled.gate_lsb1.clone(),
                up_lsb1: e.compiled.up_lsb1.clone(),
                dn_lsb1: e.compiled.dn_lsb1.clone(),
            })
            .collect();
        write_layer_v2(
            &path_v2,
            0,
            HIDDEN as u32,
            MOE_INTER as u32,
            4,
            11,
            22,
            &vec![0.0f32; n_exp * HIDDEN],
            &vec![0.0f32; n_exp],
            &compiled_v2,
        )
        .unwrap();
        let sign1_owned: Vec<OwnedSign1Expert> = experts
            .iter()
            .map(|e| OwnedSign1Expert::from_bytes(e.sign1.as_bytes(), HIDDEN, MOE_INTER).unwrap())
            .collect();
        write_layer_v1(
            &path_v1,
            0,
            HIDDEN as u32,
            MOE_INTER as u32,
            11,
            22,
            &sign1_owned,
        )
        .unwrap();

        let mut reader = NvmeColdReader::new(4, 16).unwrap();
        reader.register_layer_file(0, &path_v2).unwrap();
        reader.register_secondary_sign1_file(0, &path_v1).unwrap();

        // 1. Stress `in_flight_low <= 1` across 4 workers with dual-format low_prio + interleaved high_prio!
        for _round in 0..4 {
            let low_a = reader
                .try_submit_cold_reads_dual(0, &[(0, false), (1, true), (2, false)], 4)
                .unwrap()
                .expect("low_a");
            let low_b = reader
                .try_submit_cold_reads(0, &[3, 4], 4)
                .unwrap()
                .expect("low_b");
            // Interleave high_prio reads while low_prio is active (tests chunked preemption & requeue!).
            let high = reader.submit_cold_reads(0, &[5, 6]).unwrap();

            // Promote `low_a` to high_prio while `low_b` is cancelled mid-read!
            assert!(!low_a.is_promoted_high());
            let _moved = reader.promote_batch_to_high_prio(&low_a);
            assert!(low_a.is_promoted_high());
            low_b.cancel();

            // Verify high_prio batch data is 100% exact.
            for (i, &eid) in [5usize, 6].iter().enumerate() {
                let buf = reader.wait_and_get_buf(&high, i).unwrap();
                assert!(high.is_item_done(i));
                assert_eq!(
                    high.base2_view(buf).gate_base2(),
                    experts[eid].compiled.gate_base2.as_slice()
                );
            }

            // Verify promoted dual-format `low_a` items completed with 100% exact data (`.flact2` & `.flact1`)!
            let b0 = reader.wait_and_get_buf(&low_a, 0).unwrap();
            assert!(!low_a.item_is_sign1(0));
            assert!(low_a.is_item_done(0));
            assert_eq!(
                low_a.base2_view(b0).gate_base2(),
                experts[0].compiled.gate_base2.as_slice()
            );

            let b1 = reader.wait_and_get_buf(&low_a, 1).unwrap();
            assert!(low_a.item_is_sign1(1));
            assert!(low_a.is_item_done(1));
            assert_eq!(b1, experts[1].sign1.as_bytes());

            let b2 = reader.wait_and_get_buf(&low_a, 2).unwrap();
            assert!(!low_a.item_is_sign1(2));
            assert!(low_a.is_item_done(2));
            assert_eq!(
                low_a.base2_view(b2).gate_base2(),
                experts[2].compiled.gate_base2.as_slice()
            );

            drop(high);
            drop(low_a);
            drop(low_b);
            assert_eq!(
                reader.pool().available(),
                reader.pool().capacity(),
                "zero bounce-pool leaks after chunked cancel + promotion!"
            );
        }

        assert!(
            reader.max_observed_in_flight_low() <= 1,
            "in_flight_low must NEVER exceed 1 (observed {})",
            reader.max_observed_in_flight_low()
        );

        // 2. Single-worker deterministic promotion test: block worker on high_prio so `low_batch`
        //    jobs remain queued, then verify `promote_batch_to_high_prio` moves queued jobs to high_prio!
        let mut reader1 = NvmeColdReader::new(1, 10).unwrap();
        reader1.register_layer_file(0, &path_v2).unwrap();
        let blocker = reader1.submit_cold_reads(0, &[0, 1]).unwrap();
        let pf = reader1
            .try_submit_cold_reads(0, &[2, 3], 2)
            .unwrap()
            .expect("queued low_prio batch");
        assert!(!pf.is_promoted_high());
        let moved = reader1.promote_batch_to_high_prio(&pf);
        assert!(pf.is_promoted_high());
        // With 1 worker busy on `blocker`, at least 1 (usually 2) queued jobs were promoted.
        assert!(moved <= 2);
        let b2 = reader1.wait_and_get_buf(&pf, 0).unwrap();
        assert_eq!(
            pf.base2_view(b2).gate_base2(),
            experts[2].compiled.gate_base2.as_slice()
        );
        let b3 = reader1.wait_and_get_buf(&pf, 1).unwrap();
        assert_eq!(
            pf.base2_view(b3).gate_base2(),
            experts[3].compiled.gate_base2.as_slice()
        );
        drop(blocker);
        drop(pf);
        assert_eq!(reader1.pool().available(), reader1.pool().capacity());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_equal_anchor_max_renorm_and_sqrt_renorm_ratio_guard() {
        let n_exp = 16usize;
        let cpu_pool = Arc::new(CpuSpinPool::new(2));
        let mut residency = ModelResidency::new_uniform(1, n_exp, ExpertTier::SsdQ2);
        // Fast VRAM experts {10, 11, 12, 13}
        for (slot, eid) in (10..14).enumerate() {
            residency.set_tier(0, eid, ExpertTier::VramQ4, slot as u32);
        }

        let policy = HybridRankPolicy {
            sacred_q2_rank_all: 0,
            sacred_q2_frac_all: 0.30,
            anchor_tokens: 2, // Both t=0 and t=1 are anchors -> equal strict `max_renorm = 1.30`!
            sacred_q2_rank_anchor: 0,
            sacred_q2_frac_anchor: 0.30,
            max_renorm: 1.30, // requires kept_frac >= 1 / 1.30 = 0.7692
            use_sign1_for_non_sacred_ssd: true,
            ..HybridRankPolicy::default()
        };
        let disp = TierDispatcher::new(
            Arc::new(residency),
            Arc::new(CpuRamExpertStore::new(1, n_exp)),
            None,
            cpu_pool,
            DispatcherConfig::default(),
        )
        .with_adaptive_k(Some(AdaptiveKConfig {
            tau_min: 0.20,
            tau_cov: 0.70,
            max_ssd_cap: 0,
        }))
        .with_hybrid_rank_policy(Some(policy));

        // t=0 (anchor): VRAM {10(0.45), 11(0.40)} -> 0.85 >= 0.7692 (no rescue needed)
        // t=1 (anchor): VRAM {10(0.32), 11(0.30)} -> 0.62 -> ratio = 1/0.62 = 1.613 > eff(1.52)!
        //               MUST rescue eid 2 (0.20 -> 0.82 -> ratio = 1.22 <= 1.52) so `t=1` stays
        //               strictly below the `1.60` `dropped_rank0_mask` integrity guard!
        // t=2 (spec, >= anchor_limit): VRAM {12(0.26), 13(0.19)} = 0.45 -> ratio = 2.222 > 1.60!
        //               MUST NOT rescue eid 4 (no `2.10` rescue for `t >= anchor_limit`) and MUST
        //               set `dropped_rank0_mask` bit 2 under the uniform `max_spec_ratio = 1.60` guard!
        let routed: [Vec<(usize, f32)>; 3] = [
            vec![(10, 0.45), (11, 0.40), (1, 0.15)],
            vec![(10, 0.32), (11, 0.30), (2, 0.20), (3, 0.18)],
            vec![(12, 0.26), (13, 0.19), (4, 0.25), (5, 0.20), (6, 0.10)],
        ];
        let part = disp.partition_batch(0, &routed);

        // Anchor t=1 MUST have rescued expert 2 (0.20) so kept_sum[1] = 0.82 -> ratio = 1.22 <= 1.52!
        let ssd_ids: Vec<usize> = part.ssd_list.iter().map(|e| e.expert_id).collect();
        assert!(
            ssd_ids.contains(&2),
            "anchor t=1 must enforce bounded max_renorm<=1.58 and rescue eid 2: {ssd_ids:?}"
        );
        assert!(
            (part.vram_renorm[1] - (1.0f32 / 0.82).sqrt()).abs() < 1e-5,
            "anchor t=1 vram_renorm={} expected sqrt(1/0.82)",
            part.vram_renorm[1]
        );
        // Non-anchor spec t=2 MUST NOT rescue eid 4, and MUST flag bit 2 in `dropped_rank0_mask`!
        assert!(
            !ssd_ids.contains(&4),
            "spec t=2 >= anchor_limit must NOT perform 2.10 rescue: {ssd_ids:?}"
        );
        assert_eq!(
            part.dropped_rank0_mask,
            1u8 << 2,
            "strict max_spec_ratio=1.60 must flag unrescued t=2 while keeping anchor t=0,1 clear!"
        );
        assert!(
            (part.vram_renorm[2] - (1.0f32 / 0.45).sqrt()).abs() < 1e-5,
            "spec t=2 vram_renorm={} expected sqrt(1/0.45)",
            part.vram_renorm[2]
        );

        // Without `max_renorm` rescue (`max_renorm = f32::INFINITY`), BOTH `t=1` (true ratio
        // `1/0.62 = 1.613 > 1.60` even though `sqrt(1.613) = 1.270 <= 1.60`) AND `t=2` (true ratio
        // `1/0.45 = 2.222 > 1.60` even though `sqrt(2.222) = 1.491 <= 1.60`) MUST set their bits!
        let mut disp_no_rescue = disp;
        disp_no_rescue.set_hybrid_rank_policy(Some(HybridRankPolicy {
            max_renorm: f32::INFINITY,
            ..policy
        }));
        let part_nr = disp_no_rescue.partition_batch(0, &routed);
        assert_eq!(
            part_nr.dropped_rank0_mask,
            (1u8 << 1) | (1u8 << 2),
            "dropped_rank0_mask must check true mass ratio > 1.60 uniformly on ALL t>0 (not sqrt(ratio)!)"
        );
        assert!(
            (part_nr.vram_renorm[2] - (1.0f32 / 0.45).sqrt()).abs() < 1e-5,
            "unrescued spec t=2 vram_renorm={} expected sqrt(1/0.45)",
            part_nr.vram_renorm[2]
        );
    }

    #[test]
    fn test_fast_expf_accuracy() {
        let mut max_rel_f64 = 0.0f64;
        let mut max_rel_f32 = 0.0f32;
        for k in -20_000i32..=20_000 {
            let x = (k as f32) * 0.001;
            let got = fast_expf(x);
            let ref64 = (x as f64).exp();
            let ref32 = x.exp();
            let rel64 = ((got as f64) - ref64).abs() / ref64;
            let rel32 = (got - ref32).abs() / ref32;
            max_rel_f64 = max_rel_f64.max(rel64);
            max_rel_f32 = max_rel_f32.max(rel32);
        }
        assert!(
            max_rel_f64 < 2e-7,
            "fast_expf max rel err vs f64 on [-20, 20] = {max_rel_f64:.3e} >= 2e-7"
        );
        assert!(
            max_rel_f32 < 1e-6,
            "fast_expf max rel err vs f32 on [-20, 20] = {max_rel_f32:.3e} >= 1e-6"
        );

        // Exact zero & edge clamps (underflow -> 0.0, overflow -> +inf)
        assert_eq!(fast_expf(0.0), 1.0);
        assert_eq!(fast_expf(-88.0), 0.0);
        assert_eq!(fast_expf(-1000.0), 0.0);
        assert_eq!(fast_expf(f32::NEG_INFINITY), 0.0);
        assert!(fast_expf(88.0).is_finite() && fast_expf(88.0) > 1e38);
        assert!(fast_expf(88.5).is_infinite() && fast_expf(88.5).is_sign_positive());
        assert!(fast_expf(1000.0).is_infinite() && fast_expf(1000.0).is_sign_positive());
        assert!(fast_expf(f32::INFINITY).is_infinite() && fast_expf(f32::INFINITY).is_sign_positive());

        // Verify `silu_clamped` accuracy across [-20, 20] and edge clamps
        for k in -2000i32..=2000 {
            let x = (k as f32) * 0.01;
            let g = x.min(SWIGLU_LIMIT);
            let ref_v = g / (1.0 + (-g).exp());
            let got_v = silu_clamped(x);
            let abs_err = (got_v - ref_v).abs();
            assert!(
                abs_err < 1e-5,
                "silu_clamped({x}) mismatch: got={got_v}, ref={ref_v}, err={abs_err:.3e}"
            );
        }
        assert_eq!(silu_clamped(0.0), 0.0);
        assert_eq!(silu_clamped(50.0), silu_clamped(SWIGLU_LIMIT));
        assert_eq!(silu_clamped(1e6), silu_clamped(SWIGLU_LIMIT));
        assert_eq!(silu_clamped(-1000.0), 0.0);
        assert!(silu_clamped(-50.0).abs() < 1e-18);
    }

    /// Exact portable scalar model of `axpy_q2_lut8_i8_masked_m16` (including simulated 16-bit shift
    /// masking and `i8::checked_add` overflow assertions on EVERY pairwise and 4-pair sum!) so both
    /// ARM64 Mac and x86_64 verify LUT8 quantization accuracy, tiling, and strict overflow freedom.
    fn axpy_q2_lut8_i8_model_m16(
        b_rows: &[&[u8]],
        coeffs: &[[f32; MAX_BATCH]; 16],
        count_total: usize,
        toks: &[usize],
        y_perm: &mut [f32],
    ) {
        if count_total == 0 {
            return;
        }
        if count_total <= 4 {
            let mut cc = [[0.0f32; MAX_BATCH]; 4];
            for m in 0..count_total {
                cc[m] = coeffs[m];
            }
            axpy_q2_lut4_i8_model(&b_rows[..count_total], cc, count_total, toks, y_perm);
            return;
        }

        let slli_u16_32 = |src: &[u8; 32], sh: u32| -> [u8; 32] {
            let mut out = [0u8; 32];
            for k in 0..16 {
                let v = u16::from_le_bytes([src[2 * k], src[2 * k + 1]]) << sh;
                let b = v.to_le_bytes();
                out[2 * k] = b[0];
                out[2 * k + 1] = b[1];
            }
            out
        };
        let srli_u16_32 = |src: &[u8; 32], sh: u32| -> [u8; 32] {
            let mut out = [0u8; 32];
            for k in 0..16 {
                let v = u16::from_le_bytes([src[2 * k], src[2 * k + 1]]) >> sh;
                let b = v.to_le_bytes();
                out[2 * k] = b[0];
                out[2 * k + 1] = b[1];
            }
            out
        };

        let eval_lut8_group = |g_rows: &[&[u8]], g_coeffs: &[[f32; MAX_BATCH]], cnt: usize, y_out: &mut [f32]| {
            let mut padded = [g_rows[0]; 8];
            for m in 0..cnt {
                padded[m] = g_rows[m];
            }
            for chunk in toks.chunks(4) {
                let mut luts = [[[[0i8; 16]; 4]]; 4];
                let mut inv_sc = [0.0f32; 4];
                let mut any_nz = false;
                for (st, &tok) in chunk.iter().enumerate() {
                    let (lt, isc) = build_q2_lut8_i8(g_coeffs, cnt, tok);
                    luts[st][0] = lt;
                    inv_sc[st] = isc;
                    if isc != 0.0 {
                        any_nz = true;
                    }
                }
                if !any_nz {
                    continue;
                }
                let mut off = 0usize;
                while off < 1024 {
                    let mut b = [[0u8; 32]; 8];
                    let mut b_hi = [[0u8; 32]; 8];
                    for m in 0..8 {
                        b[m].copy_from_slice(&padded[m][off..off + 32]);
                        b_hi[m] = srli_u16_32(&b[m], 4);
                    }
                    let ybase = off * 4;
                    let make_even = |src: &[[u8; 32]; 8]| -> [[u8; 32]; 4] {
                        let mut idxs = [[0u8; 32]; 4];
                        for p in 0..4 {
                            let s1 = slli_u16_32(&src[2 * p + 1], 2);
                            for l in 0..32 {
                                idxs[p][l] = (src[2 * p][l] & 0x03) | (s1[l] & 0x0C);
                            }
                        }
                        idxs
                    };
                    let make_odd = |src: &[[u8; 32]; 8]| -> [[u8; 32]; 4] {
                        let mut idxs = [[0u8; 32]; 4];
                        for p in 0..4 {
                            let r0 = srli_u16_32(&src[2 * p], 2);
                            for l in 0..32 {
                                idxs[p][l] = (r0[l] & 0x03) | (src[2 * p + 1][l] & 0x0C);
                            }
                        }
                        idxs
                    };
                    let planes = [
                        (make_even(&b), 0usize),
                        (make_odd(&b), 32usize),
                        (make_even(&b_hi), 64usize),
                        (make_odd(&b_hi), 96usize),
                    ];
                    for (idxs, po) in &planes {
                        for (st, &tok) in chunk.iter().enumerate() {
                            if inv_sc[st] == 0.0 {
                                continue;
                            }
                            let dst =
                                &mut y_out[tok * HIDDEN + ybase + po..tok * HIDDEN + ybase + po + 32];
                            let lt = &luts[st][0];
                            for l in 0..32 {
                                let v01 = lt[0][idxs[0][l] as usize];
                                let v23 = lt[1][idxs[1][l] as usize];
                                let v45 = lt[2][idxs[2][l] as usize];
                                let v67 = lt[3][idxs[3][l] as usize];
                                let w0123 = v01
                                    .checked_add(v23)
                                    .expect("Q2 LUT8 pair01+pair23 must never overflow i8!");
                                let w4567 = v45
                                    .checked_add(v67)
                                    .expect("Q2 LUT8 pair45+pair67 must never overflow i8!");
                                let w = w0123
                                    .checked_add(w4567)
                                    .expect("Q2 LUT8 4-pair sum must never overflow i8!");
                                dst[l] += (w as f32) * inv_sc[st];
                            }
                        }
                    }
                    off += 32;
                }
            }
        };

        let cnt0 = count_total.min(8);
        eval_lut8_group(&b_rows[..cnt0], &coeffs[..cnt0], cnt0, y_perm);
        if count_total > 8 {
            let rem = count_total - 8;
            if rem <= 4 {
                let mut cc = [[0.0f32; MAX_BATCH]; 4];
                for m in 0..rem {
                    cc[m] = coeffs[8 + m];
                }
                axpy_q2_lut4_i8_model(&b_rows[8..8 + rem], cc, rem, toks, y_perm);
            } else {
                eval_lut8_group(&b_rows[8..8 + rem], &coeffs[8..8 + rem], rem, y_perm);
            }
        }
    }

    #[test]
    fn test_axpy_q2_lut8_m16_matches_scalar_b1_b2_b3() {
        // Generate 16 independent realistic Gaussian Q2 rows (avoiding `build_synthetic_expert`'s
        // 12-pattern reuse which creates identical duplicate rows for `m = 0..4` vs `12..16`).
        let mut rng = Rng::new(0x0008_0016_CAFE);
        let mut raw_row = vec![0.0f32; HIDDEN];
        let mut lsb_tmp = vec![0u8; HIDDEN / 8];
        let mut owned_rows = vec![vec![0u8; HIDDEN / 4]; 16];
        for r in &mut owned_rows {
            for v in &mut raw_row {
                *v = rng.next_normal() * 0.03;
            }
            let _ = encode_row_prog23(&raw_row, r, &mut lsb_tmp);
        }
        let rows: Vec<&[u8]> = owned_rows.iter().map(|r| r.as_slice()).collect();

        for &batch in &[1usize, 2, 3] {
            let toks: Vec<usize> = (0..batch).collect();
            for &count_total in &[1usize, 4, 5, 7, 8, 9, 12, 13, 15, 16] {
                for &regime in &["swiglu", "skewed", "max_sat"] {
                    let mut coeffs = [[0.0f32; MAX_BATCH]; 16];
                    for m in 0..count_total {
                        for &t in &toks {
                            coeffs[m][t] = match regime {
                                "swiglu" => {
                                    let g = rng.next_normal() * 1.4;
                                    let u = rng.next_normal() * 1.2;
                                    silu_clamped(g) * clamp_up(u) * 0.15
                                }
                                "skewed" => {
                                    if m == 0 {
                                        40.0
                                    } else if m == 7 {
                                        -12.5
                                    } else {
                                        0.08 * ((m as f32) - 4.0) * (1.0 + 0.1 * t as f32)
                                    }
                                }
                                _ => {
                                    // Worst-case equal saturation on all 8 lanes (proves zero i8 overflow!)
                                    if (m + t) % 2 == 0 { 1.0 } else { -1.0 }
                                }
                            };
                        }
                    }

                    let mut y_ref = vec![0.0f32; batch * HIDDEN];
                    for m in 0..count_total {
                        axpy_p23_scalar_masked::<false>(rows[m], None, coeffs[m], &toks, &mut y_ref);
                    }

                    let mut y_model = vec![0.0f32; batch * HIDDEN];
                    axpy_q2_lut8_i8_model_m16(&rows[..count_total], &coeffs, count_total, &toks, &mut y_model);

                    let min_cos = if regime == "max_sat" { 0.9997 } else { 0.9998 };
                    for t in 0..batch {
                        let ref_t = &y_ref[t * HIDDEN..(t + 1) * HIDDEN];
                        let mod_t = &y_model[t * HIDDEN..(t + 1) * HIDDEN];
                        let cos = cosine(mod_t, ref_t);
                        let rms_ref = (ref_t.iter().map(|v| v * v).sum::<f32>() / HIDDEN as f32).sqrt();
                        let max_abs_err = mod_t
                            .iter()
                            .zip(ref_t.iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            cos > min_cos,
                            "LUT8 model {regime} B={batch} M={count_total} tok={t}: cos={cos:.7} (min={min_cos})"
                        );
                        assert!(
                            max_abs_err < 0.08 * rms_ref.max(1e-3),
                            "LUT8 model {regime} B={batch} M={count_total} tok={t}: max_abs_err={max_abs_err:.4e} vs rms={rms_ref:.4e}"
                        );
                    }

                    #[cfg(target_arch = "x86_64")]
                    if std::arch::is_x86_feature_detected!("avx2")
                        && std::arch::is_x86_feature_detected!("fma")
                    {
                        let mut b_ptrs = [ptr::null::<u8>(); 16];
                        for m in 0..count_total {
                            b_ptrs[m] = rows[m].as_ptr();
                        }
                        let mut y_simd = vec![0.0f32; batch * HIDDEN];
                        unsafe {
                            axpy_q2_lut8_i8_masked_m16(
                                &b_ptrs,
                                &coeffs,
                                count_total,
                                &toks,
                                y_simd.as_mut_ptr(),
                            );
                        }
                        for t in 0..batch {
                            let ref_t = &y_ref[t * HIDDEN..(t + 1) * HIDDEN];
                            let mod_t = &y_model[t * HIDDEN..(t + 1) * HIDDEN];
                            let simd_t = &y_simd[t * HIDDEN..(t + 1) * HIDDEN];
                            let cos = cosine(simd_t, ref_t);
                            assert!(
                                cos > min_cos,
                                "LUT8 SIMD {regime} B={batch} M={count_total} tok={t}: cos={cos:.7} (min={min_cos})"
                            );
                            let max_diff = simd_t
                                .iter()
                                .zip(mod_t.iter())
                                .map(|(a, b)| (a - b).abs())
                                .fold(0.0f32, f32::max);
                            assert!(
                                max_diff < 1e-3,
                                "LUT8 SIMD vs model mismatch {regime} B={batch} M={count_total} tok={t}: max_diff={max_diff:.3e}"
                            );
                        }
                    }
                }
            }
        }

        // On AVX-VNNI x86_64 hosts, also verify `dot2_p23_vnni_masked` and 6-acc `NT = 3` kernels!
        #[cfg(target_arch = "x86_64")]
        if has_avx_vnni() {
            let exp = build_synthetic_expert(0x8816_2026);
            let b2 = exp.base2.view();
            let (x_i8, x_sc, _) = quantize_random_inputs(0xD072_0003, 4);
            let xq = QuantInputBatch::from_canonical_i8_boxed(&x_i8, &x_sc);
            let gate_b2 = b2.gate_base2();
            let l1 = exp.lsb1.view();
            let gate_l1 = l1.gate_lsb1();
            let s1 = exp.sign1.view();
            let gate_s1 = s1.gate_sign1();
            for &nt in &[1usize, 2, 3, 4] {
                let toks: Vec<usize> = (0..nt).collect();
                let r0_b = &gate_b2[0..1024];
                let r1_b = &gate_b2[1024..2048];
                let r0_l = &gate_l1[0..512];
                let r1_l = &gate_l1[512..1024];
                let ref_q2_0 = dot_p23_scalar_masked::<false>(r0_b, None, b2.gate_sc2()[0], &xq, &toks);
                let ref_q2_1 = dot_p23_scalar_masked::<false>(r1_b, None, b2.gate_sc2()[1], &xq, &toks);
                let (got_q2_0, got_q2_1) = unsafe {
                    dot2_p23_vnni_masked::<false>(
                        r0_b.as_ptr(),
                        ptr::null(),
                        b2.gate_sc2()[0],
                        r1_b.as_ptr(),
                        ptr::null(),
                        b2.gate_sc2()[1],
                        &xq,
                        &toks,
                    )
                };
                assert_eq!(got_q2_0, ref_q2_0, "dot2 Q2 row0 mismatch at NT={nt}");
                assert_eq!(got_q2_1, ref_q2_1, "dot2 Q2 row1 mismatch at NT={nt}");

                let ref_q3_0 = dot_p23_scalar_masked::<true>(r0_b, Some(r0_l), l1.gate_sc3()[0], &xq, &toks);
                let ref_q3_1 = dot_p23_scalar_masked::<true>(r1_b, Some(r1_l), l1.gate_sc3()[1], &xq, &toks);
                let (got_q3_0, got_q3_1) = unsafe {
                    dot2_p23_vnni_masked::<true>(
                        r0_b.as_ptr(),
                        r0_l.as_ptr(),
                        l1.gate_sc3()[0],
                        r1_b.as_ptr(),
                        r1_l.as_ptr(),
                        l1.gate_sc3()[1],
                        &xq,
                        &toks,
                    )
                };
                assert_eq!(got_q3_0, ref_q3_0, "dot2 Q3 row0 mismatch at NT={nt}");
                assert_eq!(got_q3_1, ref_q3_1, "dot2 Q3 row1 mismatch at NT={nt}");

                let got_single = unsafe {
                    dot_p23_vnni_masked::<false>(r0_b.as_ptr(), ptr::null(), b2.gate_sc2()[0], &xq, &toks)
                };
                assert_eq!(got_single, ref_q2_0, "dot_p23 Q2 mismatch at NT={nt}");

                let s1_row = &gate_s1[0..SIGN1_ROW_BYTES];
                let ref_s1 = dot_sign1_scalar_masked(s1_row, s1.gate_sc1()[0], &xq, &toks);
                let got_s1 = unsafe { dot_sign1_vnni_masked(s1_row.as_ptr(), s1.gate_sc1()[0], &xq, &toks) };
                assert_eq!(got_s1, ref_s1, "dot_sign1 mismatch at NT={nt}");
            }
        }
    }

    #[test]
    fn test_cauchy_schwarz_gate_skip_protects_rank0_and_skips_small_tail() {
        let n_exp = 8usize;
        let experts: Vec<SyntheticExpertSet> = (0..n_exp)
            .map(|e| build_synthetic_expert(0xC56A_7E00 + (e as u64) * 37))
            .collect();

        let make_disp = |tail_eps: f32| {
            let mut residency = ModelResidency::new_uniform(1, n_exp, ExpertTier::RamQ2);
            let mut ram_store = CpuRamExpertStore::new(1, n_exp);
            for e in 0..n_exp {
                residency.set_tier(0, e, ExpertTier::RamQ2, e as u32);
                ram_store.insert_q2(
                    0,
                    e,
                    Arc::new(OwnedBase2Expert::from_view(experts[e].base2.view()).unwrap()),
                );
            }
            let pool = Arc::new(CpuSpinPool::new(4));
            let mut cfg = DispatcherConfig::default()
                .with_keep_k(MOE_INTER)
                .with_cpu_threads(4);
            cfg.gate_skip_eps = 0.0;
            cfg.tail_gate_skip_eps = tail_eps;
            TierDispatcher::new(Arc::new(residency), Arc::new(ram_store), None, pool, cfg)
        };

        let mut disp_exact = make_disp(0.0);
        let mut disp_skip = make_disp(0.20);

        // 1. Verify `partition_batch` sets clamped `gate_skip_weight_factor` in `[0.5, 1.35]`:
        //    - t=0: exp 0 is Rank #1 (w=0.28 -> factor=0.0), exp 1 is Rank #2 (w=0.16 -> factor=0.78125),
        //           ..., exp 7 is Rank #8 (w=0.05 -> raw 2.50, clamped to 1.35!).
        //    - t=1: exp 1 is Rank #1 (w=0.30 -> factor=0.0), exp 2 is Rank #2 with frac=0.26 >= 0.25 (factor=0.0!),
        //           exp 0 is Rank #6 (w=0.07 -> raw 1.7857, clamped to 1.35!), exp 7 is Rank #8 (w=0.04 -> clamped to 1.35!).
        let routed_full: [Vec<(usize, f32)>; 2] = [
            vec![
                (0, 0.28),
                (1, 0.16),
                (2, 0.13),
                (3, 0.11),
                (4, 0.10),
                (5, 0.09),
                (6, 0.08),
                (7, 0.05),
            ],
            vec![
                (1, 0.30),
                (2, 0.26),
                (3, 0.11),
                (4, 0.09),
                (5, 0.08),
                (0, 0.07),
                (6, 0.05),
                (7, 0.04),
            ],
        ];
        let part = disp_skip.partition_batch(0, &routed_full);
        let by_id = |id: usize| -> DispatchedExpert {
            *part
                .ram_list
                .iter()
                .find(|e| e.expert_id == id)
                .expect("expert in ram_list")
        };
        let e0 = by_id(0);
        let e1 = by_id(1);
        let e2 = by_id(2);
        let e7 = by_id(7);
        assert_eq!(e0.gate_skip_weight_factor[0], 0.0, "Rank #1 for t=0 must have factor=0.0");
        assert!(e0.is_primary_for_gate_skip(0));
        assert!(
            (e0.gate_skip_weight_factor[1] - 1.35).abs() < 1e-5,
            "Rank #6 for t=1 (raw 1.786) must clamp to 1.35 (got {})",
            e0.gate_skip_weight_factor[1]
        );
        assert!(!e0.is_primary_for_gate_skip(1));
        assert!(
            (e1.gate_skip_weight_factor[0] - (1.0 / (8.0 * 0.16))).abs() < 1e-5,
            "Rank #2 for t=0 (0.78125 inside [0.5, 1.35]) must stay exact"
        );
        assert!(
            (e7.gate_skip_weight_factor[0] - 1.35).abs() < 1e-5
                && (e7.gate_skip_weight_factor[1] - 1.35).abs() < 1e-5,
            "Rank #8 factor must clamp to 1.35 (prevent 3.1x blowout!)"
        );
        assert_eq!(e1.gate_skip_weight_factor[1], 0.0, "Rank #1 for t=1 must have factor=0.0");
        assert_eq!(
            e2.gate_skip_weight_factor[1], 0.0,
            "Dominant frac=0.26 >= 0.25 expert must also have factor=0.0!"
        );
        assert!(
            e1.gate_skip_weight_factor[0] < e7.gate_skip_weight_factor[0],
            "KKT scaling must give Rank #2 a tighter factor than Rank #8 ({} vs {})",
            e1.gate_skip_weight_factor[0],
            e7.gate_skip_weight_factor[0]
        );

        let (x2_i8, x2_sc, _) = quantize_random_inputs(0xC56A_BEEF, 2);

        // 2. Shared-expert Rank #1 `all_skip` fast-path test:
        //    Expert 0 is Rank #1 for t=0 (exact) AND Rank #2 (w=0.10, non-sacred) for t=1
        //    in the SAME batch while `tail_gate_skip_eps = 0.20`.
        //    Because `all_skip` only activates when ALL active tokens have `thr > 0`, Expert 0 stays
        //    on the faster contiguous fused `(gate, up)` kernel -> BOTH `t=0` and `t=1` get
        //    BIT-EXACT `0.0` diff on shared Rank #1 Expert 0!
        let routed_rank0_shared: [Vec<(usize, f32)>; 2] = [
            vec![(0, 1.0)],                 // t=0: ONLY Rank #1 expert 0!
            vec![(1, 0.90), (0, 0.10)],     // t=1: expert 0 is shared with t=0 Rank #1!
        ];
        // Pre-poison `y_rot_out` with NaN to ALSO prove Item 7 overwrite skips redundant zero-fill safely!
        let mut y_exact_shared = vec![f32::NAN; 2 * HIDDEN];
        let mut y_skip_shared = vec![f32::NAN; 2 * HIDDEN];
        disp_exact
            .dispatch_layer_split_gpu(
                0,
                &x2_i8,
                &x2_sc,
                &routed_rank0_shared,
                |_| (),
                |_| Vec::new(),
                &mut y_exact_shared,
            )
            .unwrap();
        disp_skip
            .dispatch_layer_split_gpu(
                0,
                &x2_i8,
                &x2_sc,
                &routed_rank0_shared,
                |_| (),
                |_| Vec::new(),
                &mut y_skip_shared,
            )
            .unwrap();
        assert!(y_exact_shared.iter().all(|v| v.is_finite()));
        assert!(y_skip_shared.iter().all(|v| v.is_finite()));

        // Rank #1 token `t = 0` AND shared-expert token `t = 1`: MUST be 100% BIT-EXACT (`0.0` diff!)
        let max_diff_rank0 = y_skip_shared[..HIDDEN]
            .iter()
            .zip(y_exact_shared[..HIDDEN].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            max_diff_rank0, 0.0,
            "Rank #1 token MUST be bit-exact 0.0 diff under tail_gate_skip_eps=0.20!"
        );
        let max_diff_tail_t1 = y_skip_shared[HIDDEN..2 * HIDDEN]
            .iter()
            .zip(y_exact_shared[HIDDEN..2 * HIDDEN].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            max_diff_tail_t1, 0.0,
            "all_skip must keep shared Rank #1 + tail expert on the contiguous exact kernel!"
        );

        // 3. Full 8-expert Top-8 routing with `tail_gate_skip_eps = 0.20`:
        //    both tokens skip small tail neurons cleanly and maintain `cos > 0.998` vs exact!
        let mut y_exact_full = vec![f32::NAN; 2 * HIDDEN];
        let mut y_skip_full = vec![f32::NAN; 2 * HIDDEN];
        disp_exact
            .dispatch_layer_split_gpu(
                0,
                &x2_i8,
                &x2_sc,
                &routed_full,
                |_| (),
                |_| Vec::new(),
                &mut y_exact_full,
            )
            .unwrap();
        disp_skip
            .dispatch_layer_split_gpu(
                0,
                &x2_i8,
                &x2_sc,
                &routed_full,
                |_| (),
                |_| Vec::new(),
                &mut y_skip_full,
            )
            .unwrap();
        for t in 0..2 {
            let g = &y_skip_full[t * HIDDEN..(t + 1) * HIDDEN];
            let r = &y_exact_full[t * HIDDEN..(t + 1) * HIDDEN];
            let cos = cosine(g, r);
            let diff = g
                .iter()
                .zip(r.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff > 0.0, "tok={t} should skip small tail neurons at tail_eps=0.20");
            assert!(
                cos > 0.998,
                "Cauchy-Schwarz gate-skip full Top-8 tok={t} accuracy too low: cos={cos:.6}"
            );
        }

        // 4. Verify Pure-Q2 Pass-3 blind tail prefetch suppression (Item 10):
        //    When `can_dual_sign1 == false`, `prefetch_layer_smart` MUST NOT emit blind `.flact2`
        //    tail rescues when `candidates` has no cold sacred misses and `max_ssd_cap == 0`!
        let dir = std::env::temp_dir().join(format!(
            "flact_pure_q2_pass3_guard_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path_v2 = dir.join("layer_00.flact2");
        let compiled_v2: Vec<CompiledExpertV2> = experts
            .iter()
            .map(|e| CompiledExpertV2 {
                imp: e.compiled.imp.clone(),
                gate_sc2: e.compiled.gate_sc2.clone(),
                up_sc2: e.compiled.up_sc2.clone(),
                dn_sc2: e.compiled.dn_sc2.clone(),
                gate_base2: e.compiled.gate_base2.clone(),
                up_base2: e.compiled.up_base2.clone(),
                dn_base2: e.compiled.dn_base2.clone(),
                gate_sc3: e.compiled.gate_sc3.clone(),
                up_sc3: e.compiled.up_sc3.clone(),
                dn_sc3: e.compiled.dn_sc3.clone(),
                gate_lsb1: e.compiled.gate_lsb1.clone(),
                up_lsb1: e.compiled.up_lsb1.clone(),
                dn_lsb1: e.compiled.dn_lsb1.clone(),
            })
            .collect();
        write_layer_v2(
            &path_v2,
            0,
            HIDDEN as u32,
            MOE_INTER as u32,
            4,
            11,
            22,
            &vec![0.0f32; n_exp * HIDDEN],
            &vec![0.0f32; n_exp],
            &compiled_v2,
        )
        .unwrap();
        let mut reader = NvmeColdReader::new(2, 10).unwrap();
        reader.register_layer_file(0, &path_v2).unwrap();
        let reader = Arc::new(reader);
        let mut res_pq2 = ModelResidency::new_uniform(1, n_exp, ExpertTier::SsdQ2);
        res_pq2.set_tier(0, 0, ExpertTier::VramQ4, 0);
        res_pq2.set_tier(0, 1, ExpertTier::VramQ4, 1);
        let mut disp_pq2 = TierDispatcher::new(
            Arc::new(res_pq2),
            Arc::new(CpuRamExpertStore::new(1, n_exp)),
            Some(Arc::clone(&reader)),
            Arc::new(CpuSpinPool::new(2)),
            DispatcherConfig::default(),
        )
        .with_adaptive_k(Some(AdaptiveKConfig {
            tau_min: 0.14,
            tau_cov: 0.80,
            max_ssd_cap: 0,
        }))
        .with_hybrid_rank_policy(Some(HybridRankPolicy {
            sacred_q2_rank_all: 0,
            sacred_q2_frac_all: 0.25,
            anchor_tokens: 1,
            sacred_q2_rank_anchor: 0,
            sacred_q2_frac_anchor: 0.25,
            max_renorm: 1.35,
            use_sign1_for_non_sacred_ssd: false, // Pure-Q2 mode!
            ..HybridRankPolicy::default()
        }));
        let n_pq2_tail = disp_pq2
            .prefetch_layer_smart(SmartPrefetchRequest {
                next_layer: 0,
                candidates: &[(0, true, false)], // Rank #1 resident in VRAM!
                t0_top_k: &[(0, 0.25), (1, 0.20), (3, 0.16), (4, 0.15), (5, 0.12), (6, 0.12)],
                max_experts: 2,
                max_bytes: DEFAULT_PREFETCH_BYTE_BUDGET,
            })
            .unwrap();
        assert_eq!(
            n_pq2_tail, 0,
            "Pure-Q2 mode must NOT emit Pass-3 blind 6.03 MiB .flact2 tail prefetches!"
        );
        assert_eq!(reader.pool().available(), reader.pool().capacity());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Exact scalar FP32 reference for any `ExpertBase2View` with arbitrary `b2.inter`
    /// (`768`, `1024`, `1280`, `2048`), summing all `0..b2.inter` neurons without double-pruning.
    fn eval_ref_base2_view_masked(
        b2: ExpertBase2View<'_>,
        x_deq: &[[f32; HIDDEN]],
        tok_mask: u8,
        weights: [f32; MAX_BATCH],
        y_out: &mut [f32],
    ) {
        let batch = x_deq.len();
        let (tok_list, nt) = decode_tok_mask(tok_mask, batch);
        if nt == 0 {
            return;
        }
        let toks = &tok_list[..nt];
        let vec_b = b2.hidden / 4;
        let gate_b2 = b2.gate_base2();
        let gate_sc = b2.gate_sc2();
        let up_sc = b2.up_sc2();
        let dn_sc = b2.dn_sc2();
        let mut dec_g = vec![0.0f32; HIDDEN];
        let mut dec_u = vec![0.0f32; HIDDEN];
        let mut dec_d = vec![0.0f32; HIDDEN];

        for j in 0..b2.inter {
            decode_row_q2_ref(&gate_b2[j * vec_b..(j + 1) * vec_b], gate_sc[j], &mut dec_g);
            let (ub, db) = b2.neuron_base2(j);
            decode_row_q2_ref(ub, up_sc[j], &mut dec_u);
            decode_row_q2_ref(db, dn_sc[j], &mut dec_d);
            for &t in toks {
                let mut gdot = 0.0f32;
                let mut udot = 0.0f32;
                for i in 0..HIDDEN {
                    gdot += dec_g[i] * x_deq[t][i];
                    udot += dec_u[i] * x_deq[t][i];
                }
                let cf = silu_clamped(gdot) * clamp_up(udot) * weights[t];
                let dst = &mut y_out[t * HIDDEN..(t + 1) * HIDDEN];
                for i in 0..HIDDEN {
                    dst[i] += cf * dec_d[i];
                }
            }
        }
    }

    #[test]
    fn test_q2_half_extract_top_k_and_kernel_matches_scalar_b1_b2_b3() {
        let exp_full = build_synthetic_expert(0x0A1F_2048);
        let exp_half_src = build_synthetic_expert(0x0A1F_1024);
        let src_view = exp_half_src.base2.view();

        // 1. Verify `extract_top_k_from_view` & `extract_top_k_into` for K=1024 and K=768
        for &(k, expected_bytes) in &[(1024usize, 3_162_112usize), (768usize, 2_371_584usize)] {
            let extracted = OwnedBase2Expert::extract_top_k_from_view(&src_view, k);
            assert_eq!(extracted.inter(), k);
            assert_eq!(extracted.hidden(), HIDDEN);
            assert_eq!(extracted.byte_len(), expected_bytes);

            let v = extracted.view();
            assert_eq!(v.inter, k);
            assert_eq!(v.hidden, HIDDEN);
            assert_eq!(v.hdr_bytes, align4096(k * 16));

            // Compute ground-truth Top-K neuron indices by descending `imp[j]`, sorted ascending
            let src_imp = src_view.imp();
            let mut gt: Vec<usize> = (0..MOE_INTER).collect();
            gt.sort_by(|&a, &b| {
                src_imp[b]
                    .total_cmp(&src_imp[a])
                    .then_with(|| a.cmp(&b))
            });
            gt.truncate(k);
            gt.sort_unstable();

            let vec_b = HIDDEN / 4;
            let src_gate_b2 = src_view.gate_base2();
            let dst_gate_b2 = v.gate_base2();
            for (new_j, &orig_j) in gt.iter().enumerate() {
                // Exact Wiener-optimal gain = 1.0 (no scale distortion) + verbatim row bytes!
                assert_eq!(v.imp()[new_j], src_view.imp()[orig_j]);
                assert_eq!(v.gate_sc2()[new_j], src_view.gate_sc2()[orig_j]);
                assert_eq!(v.up_sc2()[new_j], src_view.up_sc2()[orig_j]);
                assert_eq!(v.dn_sc2()[new_j], src_view.dn_sc2()[orig_j]);
                assert_eq!(
                    &dst_gate_b2[new_j * vec_b..(new_j + 1) * vec_b],
                    &src_gate_b2[orig_j * vec_b..(orig_j + 1) * vec_b]
                );
                let (su, sd) = src_view.neuron_base2(orig_j);
                let (du, dd) = v.neuron_base2(new_j);
                assert_eq!(du, su);
                assert_eq!(dd, sd);
            }

            // `extract_top_k_into` into pre-allocated slot must be bit-identical
            let mut slot = OwnedBase2Expert::alloc_empty(HIDDEN, k).unwrap();
            slot.extract_top_k_into(&src_view);
            assert_eq!(slot.as_bytes(), extracted.as_bytes());
        }

        // Clamping when keep_inter >= src.inter
        let clamped = OwnedBase2Expert::extract_top_k_from_view(&src_view, MOE_INTER + 512);
        assert_eq!(clamped.inter(), MOE_INTER);
        assert_eq!(clamped.as_bytes(), exp_half_src.base2.as_bytes());

        // 2. Verify fused `RamQ2Full (2048) + RamQ2Half (1024)` in ONE single barrier matches
        //    exact FP32 scalar reference (`cos > 0.9999`) for B = 1, 2, 3!
        let n_exp = 4usize;
        let half_1024 = OwnedBase2Expert::extract_top_k_from_view(&src_view, 1024);
        let half_768 = OwnedBase2Expert::extract_top_k_from_view(&src_view, 768);

        let mut residency = ModelResidency::new_uniform(1, n_exp, ExpertTier::SsdQ2);
        let mut ram_store = CpuRamExpertStore::new(1, n_exp);
        ram_store.insert_q2(
            0,
            0,
            Arc::new(OwnedBase2Expert::from_view(exp_full.base2.view()).unwrap()),
        );
        residency.set_tier(0, 0, ExpertTier::RamQ2, 0);

        ram_store.init_q2_half_pool(0, 2, 0, 1024, n_exp);
        let h_slot = ram_store
            .insert_q2_half_initial_from_view(0, 1, &src_view)
            .unwrap();
        residency.set_tier(0, 1, ExpertTier::RamQ2Half, h_slot);

        let cpu_pool = Arc::new(CpuSpinPool::new(4));
        let mut dispatcher = TierDispatcher::new(
            Arc::new(residency),
            Arc::new(ram_store),
            None,
            Arc::clone(&cpu_pool),
            DispatcherConfig::default()
                .with_keep_k(MOE_INTER)
                .with_cpu_threads(4),
        );

        let routed_by_b: [Vec<Vec<(usize, f32)>>; 3] = [
            vec![vec![(0, 0.65), (1, 0.35)]],
            vec![vec![(0, 0.60), (1, 0.40)], vec![(1, 0.55), (0, 0.45)]],
            vec![
                vec![(0, 0.70), (1, 0.30)],
                vec![(1, 0.62), (0, 0.38)],
                vec![(1, 1.00)],
            ],
        ];

        for (bi, routed) in routed_by_b.iter().enumerate() {
            let batch = bi + 1;
            let (x_i8, x_sc, x_deq) = quantize_random_inputs(0x924A_0000 + batch as u64, batch);
            let mut y_got = vec![f32::NAN; batch * HIDDEN];
            let stats = dispatcher
                .dispatch_layer_split_gpu(
                    0,
                    &x_i8,
                    &x_sc,
                    routed,
                    |_| (),
                    |_| Vec::new(),
                    &mut y_got,
                )
                .unwrap();
            assert_eq!(stats.ram_hits, 2);
            assert_eq!(stats.ssd_misses, 0);
            assert!(y_got.iter().all(|v| v.is_finite()));

            let part = dispatcher.partition_batch(0, routed);
            let mut y_ref = vec![0.0f32; batch * HIDDEN];
            for e in &part.ram_list {
                let v = if e.expert_id == 0 {
                    exp_full.base2.view()
                } else {
                    half_1024.view()
                };
                eval_ref_base2_view_masked(v, &x_deq, e.tok_mask, e.per_tok_weight, &mut y_ref);
            }
            for t in 0..batch {
                let cos = cosine(
                    &y_got[t * HIDDEN..(t + 1) * HIDDEN],
                    &y_ref[t * HIDDEN..(t + 1) * HIDDEN],
                );
                assert!(
                    cos > 0.9999,
                    "fused RamQ2Full(2048)+RamQ2Half(1024) B={batch} tok={t} cos={cos:.7} <= 0.9999"
                );
            }
        }

        // 3. Also verify K=768 direct kernel AND non-`all_fw` (`keep_k = 512 < MOE_INTER`) fallback
        //    AND `tail_gate_skip_eps = 0.25` never double-pruning `RamQ2Half`!
        let (x2_i8, x2_sc, x2_deq) = quantize_random_inputs(0x924A_0768, 2);
        let xq2 = QuantInputBatch::from_canonical_i8_boxed(&x2_i8, &x2_sc);
        let mut scratch = CpuScratch::new();
        let mut y_768 = vec![0.0f32; 2 * HIDDEN];
        let w768 = [0.55f32, 0.85, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        run_q2_cpu_masked_add(
            &cpu_pool,
            &mut scratch,
            &[(half_768.view(), 0b11, w768)],
            &xq2,
            768,
            4,
            &mut y_768,
        );
        let mut y_768_ref = vec![0.0f32; 2 * HIDDEN];
        eval_ref_base2_view_masked(half_768.view(), &x2_deq, 0b11, w768, &mut y_768_ref);
        for t in 0..2 {
            let cos = cosine(
                &y_768[t * HIDDEN..(t + 1) * HIDDEN],
                &y_768_ref[t * HIDDEN..(t + 1) * HIDDEN],
            );
            assert!(cos > 0.9999, "RamQ2Half(768) tok={t} cos={cos:.7} <= 0.9999");
        }

        // Verify `tail_gate_skip_eps = 0.25` never double-prunes `RamQ2Half` (bit-exact vs eps = 0.0!)
        let routed_half_only = vec![vec![(1, 1.0)], vec![(1, 0.7)]];
        let mut y_half_exact = vec![0.0f32; 2 * HIDDEN];
        let mut y_half_with_eps = vec![0.0f32; 2 * HIDDEN];
        dispatcher
            .dispatch_layer_split_gpu(
                0,
                &x2_i8,
                &x2_sc,
                &routed_half_only,
                |_| (),
                |_| Vec::new(),
                &mut y_half_exact,
            )
            .unwrap();
        let mut eps_cfg = dispatcher.config();
        eps_cfg.gate_skip_eps = 0.25;
        eps_cfg.tail_gate_skip_eps = 0.25;
        dispatcher.set_config(eps_cfg);
        dispatcher
            .dispatch_layer_split_gpu(
                0,
                &x2_i8,
                &x2_sc,
                &routed_half_only,
                |_| (),
                |_| Vec::new(),
                &mut y_half_with_eps,
            )
            .unwrap();
        assert_eq!(
            y_half_with_eps, y_half_exact,
            "RamQ2Half must receive GateSkipSpec::none() and NEVER be double-pruned!"
        );

        // Non-`all_fw` fallback (`keep_k = 512 < MOE_INTER`) with RamQ2Full + RamQ2Half must not OOB
        dispatcher.set_config(
            DispatcherConfig::default()
                .with_keep_k(512)
                .with_cpu_threads(4),
        );
        let mut y_fallback = vec![0.0f32; 2 * HIDDEN];
        dispatcher
            .dispatch_layer_split_gpu(
                0,
                &x2_i8,
                &x2_sc,
                &routed_by_b[1],
                |_| (),
                |_| Vec::new(),
                &mut y_fallback,
            )
            .unwrap();
        assert!(y_fallback.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_q2_half_exclusive_4level_demotion_and_upgrade_tokens() {
        let n_exp = 6usize;
        let experts: Vec<SyntheticExpertSet> = (0..n_exp)
            .map(|e| build_synthetic_expert(0x41E7_0000 + (e as u64) * 53))
            .collect();

        let tmp_path = std::env::temp_dir().join(format!(
            "flact_q2_half_4level_test_{}_{}.flact2",
            std::process::id(),
            0x4C51u32
        ));
        let _cleanup = TempFileGuard(tmp_path.clone());
        let compiled_list: Vec<CompiledExpertV2> = experts
            .iter()
            .map(|e| CompiledExpertV2 {
                imp: e.compiled.imp.clone(),
                gate_sc2: e.compiled.gate_sc2.clone(),
                up_sc2: e.compiled.up_sc2.clone(),
                dn_sc2: e.compiled.dn_sc2.clone(),
                gate_base2: e.compiled.gate_base2.clone(),
                up_base2: e.compiled.up_base2.clone(),
                dn_base2: e.compiled.dn_base2.clone(),
                gate_sc3: e.compiled.gate_sc3.clone(),
                up_sc3: e.compiled.up_sc3.clone(),
                dn_sc3: e.compiled.dn_sc3.clone(),
                gate_lsb1: e.compiled.gate_lsb1.clone(),
                up_lsb1: e.compiled.up_lsb1.clone(),
                dn_lsb1: e.compiled.dn_lsb1.clone(),
            })
            .collect();
        write_layer_v2(
            &tmp_path,
            0,
            HIDDEN as u32,
            MOE_INTER as u32,
            4,
            111,
            222,
            &vec![0.0f32; n_exp * HIDDEN],
            &vec![0.0f32; n_exp],
            &compiled_list,
        )
        .expect("write temp .flact2");

        let mut nvme_reader = NvmeColdReader::new(2, 8).expect("nvme reader");
        nvme_reader.register_layer_file(0, &tmp_path).expect("register layer 0");
        let nvme_reader = Arc::new(nvme_reader);
        let cpu_pool = Arc::new(CpuSpinPool::new(4));

        // --- (a) Zero-copy eviction demotes `victim_eid` from `RamQ2` -> `RamQ2Half` (ZERO SSD re-read!) ---
        let mut residency = ModelResidency::new_uniform(1, n_exp, ExpertTier::SsdQ2);
        let mut ram_store = CpuRamExpertStore::new(1, n_exp);
        ram_store.allocate_q2_pool(0, 1).unwrap();
        let q2_slot0 = ram_store
            .insert_q2_pooled(
                0,
                0,
                OwnedBase2Expert::from_view(experts[0].base2.view()).unwrap(),
            )
            .unwrap();
        residency.set_tier(0, 0, ExpertTier::RamQ2, q2_slot0);
        residency.seed_hits(0, 0, 2); // victim in RamQ2
        residency.seed_hits(0, 1, 5); // hotter SSD miss -> evicts eid=0 from RamQ2
        residency.seed_hits(0, 2, 1); // cooler SSD miss -> falls through into RamQ2Half

        ram_store.init_q2_half_pool(0, 2, 0, 1024, n_exp);
        assert_eq!(
            ram_store.ram_bytes(),
            BASE2_EXPERT_BYTES + 2 * 3_162_112,
            "ram_bytes() must include both q2_pools and q2_half_pools"
        );
        assert_eq!(ram_store.ram_bytes(), ram_store.resident_bytes());

        let mut disp = TierDispatcher::new_mutable(
            residency,
            ram_store,
            Some(Arc::clone(&nvme_reader)),
            Arc::clone(&cpu_pool),
            DispatcherConfig::default()
                .with_keep_k(MOE_INTER)
                .with_cpu_threads(4),
        );
        assert!(disp.dynamic_q2_cache_enabled());
        assert!(disp.dynamic_q2_half_cache_enabled());

        let (x1_i8, x1_sc, _) = quantize_random_inputs(0xDE40_0001, 1);
        let mut y_out = vec![0.0f32; HIDDEN];

        // Dispatch cold eid=1 (hits 5 -> 6 >= 2): zero-copy swaps into RamQ2, demotes victim eid=0 to RamQ2Half!
        disp.dispatch_layer_split_gpu(
            0,
            &x1_i8,
            &x1_sc,
            &[vec![(1, 1.0)]],
            |_| (),
            |_| Vec::new(),
            &mut y_out,
        )
        .unwrap();

        let dc1 = disp.dynamic_cache_stats();
        assert_eq!(dc1.promotions, 1);
        assert_eq!(dc1.evictions, 1);
        assert_eq!(dc1.zero_copy_swaps, 1);
        assert_eq!(dc1.q2_half_demotions, 1);
        assert_eq!(dc1.q2_half_promotions, 0);
        assert_eq!(disp.residency().tier(0, 1), ExpertTier::RamQ2);
        assert_eq!(disp.residency().tier(0, 0), ExpertTier::RamQ2Half);
        assert!(disp.ram_store().contains_q2_pooled(0, 1));
        assert!(!disp.ram_store().contains_q2_pooled(0, 0));
        assert!(disp.ram_store().contains_q2_half(0, 0));
        assert!(disp.ram_store().contains(0, 0));

        // Verify demoted weights in RamQ2Half match direct Top-1024 extraction of eid=0 BIT-FOR-BIT!
        let expected_half_0 = OwnedBase2Expert::extract_top_k_from_view(&experts[0].base2.view(), 1024);
        {
            let guard = disp.ram_store().q2_half_pools[0].read().unwrap();
            let stored = guard.get(0).expect("demoted victim eid=0 must reside in q2_half_pools[0]");
            assert_eq!(stored.as_bytes(), expected_half_0.as_bytes());
        }

        // Dispatch cold eid=2 (hits 1 -> 2 < 6 of eid=1 in RamQ2): falls through into RamQ2Half!
        disp.dispatch_layer_split_gpu(
            0,
            &x1_i8,
            &x1_sc,
            &[vec![(2, 1.0)]],
            |_| (),
            |_| Vec::new(),
            &mut y_out,
        )
        .unwrap();
        let dc2 = disp.dynamic_cache_stats();
        assert_eq!(dc2.q2_half_promotions, 1);
        assert_eq!(dc2.q2_half_demotions, 1);
        assert_eq!(disp.residency().tier(0, 2), ExpertTier::RamQ2Half);
        assert!(disp.ram_store().contains_q2_half(0, 2));

        // 2-level upgrade exclusivity (`RamQ2Half -> RamQ2`) + victim demotion into freed slot!
        disp.residency().seed_hits(0, 0, 10); // eid=0 hotter than eid=1 (hits=6)
        disp.set_hybrid_rank_policy(Some(HybridRankPolicy::default()));
        disp.dispatch_layer_split_gpu(
            0,
            &x1_i8,
            &x1_sc,
            &[vec![(0, 1.0)]],
            |_| (),
            |_| Vec::new(),
            &mut y_out,
        )
        .unwrap();
        let dc3 = disp.dynamic_cache_stats();
        assert_eq!(dc3.sacred_upgrades, 1);
        assert_eq!(dc3.q2_half_demotions, 2);
        assert_eq!(disp.residency().tier(0, 0), ExpertTier::RamQ2);
        assert!(!disp.ram_store().contains_q2_half(0, 0));
        assert!(disp.ram_store().contains_q2_pooled(0, 0));
        assert_eq!(disp.residency().tier(0, 1), ExpertTier::RamQ2Half);
        assert!(disp.ram_store().contains_q2_half(0, 1));
        assert_eq!(
            disp.residency().tier(0, 2),
            ExpertTier::RamQ2Half,
            "victim eid=1 must reuse eid=0's freed RamQ2Half slot without evicting eid=2"
        );

        // Verify `pinned_slots` protection in `Q2HalfLayerPool::pick_target_slot`
        {
            let mut pin_res = ModelResidency::new_uniform(1, n_exp, ExpertTier::SsdQ2);
            let mut pin_pool = Q2HalfLayerPool::new(2, 1, 1024, n_exp);
            let s0 = pin_pool
                .insert_initial_from_view(0, &experts[0].base2.view())
                .unwrap();
            let s1 = pin_pool
                .insert_initial_from_view(1, &experts[1].base2.view())
                .unwrap();
            pin_res.set_tier(0, 0, ExpertTier::RamQ2Half, s0);
            pin_res.set_tier(0, 1, ExpertTier::RamQ2Half, s1);
            pin_res.seed_hits(0, 0, 0); // pinned slot 0 has fewer hits than dynamic slot 1
            pin_res.seed_hits(0, 1, 3);
            // Must pick dynamic slot 1 (NEVER pinned slot 0!)
            assert_eq!(pin_pool.pick_target_slot(0, 5, &pin_res), Some((1, Some(1))));
            assert_eq!(pin_pool.pick_target_slot(0, 2, &pin_res), None);

            // 100%-pinned pool (pinned == capacity) never evicts
            let all_pinned = Q2HalfLayerPool::new(1, 1, 1024, n_exp);
            assert_eq!(all_pinned.pick_target_slot(0, 100, &pin_res), None);
        }

        // --- (b) & (c) `upgrade_q2_half_tokens = 1` (default) vs `upgrade_q2_half_tokens = 0` ---
        assert_eq!(HybridRankPolicy::default().upgrade_q2_half_tokens, 1);
        let mut res_upg = ModelResidency::new_uniform(1, n_exp, ExpertTier::SsdQ2);
        let mut store_upg = CpuRamExpertStore::new(1, n_exp);
        store_upg.init_q2_half_pool(0, 3, 1, 1024, n_exp);
        for eid in 0..3usize {
            let slot = store_upg
                .insert_q2_half_initial_from_view(0, eid, &experts[eid].base2.view())
                .unwrap();
            res_upg.set_tier(0, eid, ExpertTier::RamQ2Half, slot);
        }
        res_upg.set_tier(0, 4, ExpertTier::VramQ2, 0);
        res_upg.set_tier(0, 5, ExpertTier::VramQ2, 1);

        let mut disp_upg = TierDispatcher::new_mutable(
            res_upg,
            store_upg,
            Some(Arc::clone(&nvme_reader)),
            Arc::clone(&cpu_pool),
            DispatcherConfig::default(),
        );

        let routed_3: [Vec<(usize, f32)>; 3] = [
            vec![(0, 0.40), (4, 0.35), (5, 0.25)], // t=0 Rank #1 = eid 0 (RamQ2Half)
            vec![(1, 0.40), (4, 0.35), (5, 0.25)], // t=1 Rank #1 = eid 1 (RamQ2Half)
            vec![(2, 0.40), (4, 0.35), (5, 0.25)], // t=2 Rank #1 = eid 2 (RamQ2Half)
        ];

        // (b) `upgrade_q2_half_tokens = 1`: ONLY t=0 sacred Rank #1 upgrades to SsdQ2; t=1,2 stay in RamQ2Half!
        disp_upg.set_hybrid_rank_policy(Some(HybridRankPolicy {
            upgrade_q2_half_tokens: 1,
            ..HybridRankPolicy::default()
        }));
        let part_u1 = disp_upg.partition_batch(0, &routed_3);
        assert_eq!(part_u1.ssd_list.len(), 1);
        assert_eq!(part_u1.ssd_list[0].expert_id, 0);
        assert_eq!(part_u1.ssd_sacred_count, 1);
        assert_eq!(part_u1.sacred_upgrades, 1);
        assert_eq!(part_u1.q2_half_hits, 2);
        assert_eq!(part_u1.ram_list.len(), 2);
        assert!(part_u1.ram_list.iter().all(|e| {
            (e.expert_id == 1 || e.expert_id == 2)
                && e.tier == ExpertTier::RamQ2Half
                && !e.is_primary
        }));

        // Smart prefetch guard at `upgrade_q2_half_tokens = 1`:
        // - `t=1` Rank #1 in `RamQ2Half` (not sacred on `t=0`) MUST NOT be upgrade-prefetched!
        let n_pf_t1 = disp_upg
            .prefetch_layer_smart(SmartPrefetchRequest {
                next_layer: 0,
                candidates: &[(1, true, false)],
                t0_top_k: &[(4, 0.55), (5, 0.45)],
                max_experts: 2,
                max_bytes: DEFAULT_PREFETCH_BYTE_BUDGET,
            })
            .unwrap();
        assert_eq!(
            n_pf_t1, 0,
            "upgrade_q2_half_tokens=1 must NOT falsely upgrade-prefetch t>=1 RamQ2Half!"
        );
        // - `t=0` Rank #1 in `RamQ2Half` IS sacred on `t=0` -> SHOULD be upgrade-prefetched!
        let n_pf_t0 = disp_upg
            .prefetch_layer_smart(SmartPrefetchRequest {
                next_layer: 0,
                candidates: &[(0, true, false)],
                t0_top_k: &[(0, 0.40), (4, 0.35), (5, 0.25)],
                max_experts: 2,
                max_bytes: DEFAULT_PREFETCH_BYTE_BUDGET,
            })
            .unwrap();
        assert_eq!(n_pf_t0, 1);
        disp_upg.clear_pending_prefetch();

        // (c) `upgrade_q2_half_tokens = 0`: EVEN t=0 Rank #1 stays in RamQ2Half (`0` SSD misses!)
        disp_upg.set_hybrid_rank_policy(Some(HybridRankPolicy {
            upgrade_q2_half_tokens: 0,
            ..HybridRankPolicy::default()
        }));
        let part_u0 = disp_upg.partition_batch(0, &routed_3);
        assert!(part_u0.ssd_list.is_empty());
        assert_eq!(part_u0.sacred_upgrades, 0);
        assert_eq!(part_u0.q2_half_hits, 3);
        assert_eq!(part_u0.ram_list.len(), 3);
        assert!(part_u0
            .ram_list
            .iter()
            .all(|e| e.tier == ExpertTier::RamQ2Half && !e.is_primary));

        let n_pf_u0 = disp_upg
            .prefetch_layer_smart(SmartPrefetchRequest {
                next_layer: 0,
                candidates: &[(0, true, false)],
                t0_top_k: &[(0, 0.40), (4, 0.35), (5, 0.25)],
                max_experts: 2,
                max_bytes: DEFAULT_PREFETCH_BYTE_BUDGET,
            })
            .unwrap();
        assert_eq!(
            n_pf_u0, 0,
            "upgrade_q2_half_tokens=0 must NOT upgrade-prefetch RamQ2Half!"
        );

        disp.clear_pending_prefetch();
        disp_upg.clear_pending_prefetch();
        assert_eq!(nvme_reader.pool().available(), nvme_reader.pool().capacity());
    }

    #[test]
    fn test_deferred_promotions_bit_exact_and_bounce_pool_safety() {
        let dir = std::env::temp_dir().join(format!(
            "flact_deferred_promo_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path_v2_l0 = dir.join("layer_00.flact2");
        let path_v1_l0 = dir.join("layer_00.flact1");

        let n_exp = 6usize;
        let experts: Vec<SyntheticExpertSet> = (0..n_exp)
            .map(|e| build_synthetic_expert(0xDF00_1234 + (e as u64) * 79))
            .collect();
        let compiled_v2: Vec<CompiledExpertV2> = experts
            .iter()
            .map(|e| CompiledExpertV2 {
                imp: e.compiled.imp.clone(),
                gate_sc2: e.compiled.gate_sc2.clone(),
                up_sc2: e.compiled.up_sc2.clone(),
                dn_sc2: e.compiled.dn_sc2.clone(),
                gate_base2: e.compiled.gate_base2.clone(),
                up_base2: e.compiled.up_base2.clone(),
                dn_base2: e.compiled.dn_base2.clone(),
                gate_sc3: e.compiled.gate_sc3.clone(),
                up_sc3: e.compiled.up_sc3.clone(),
                dn_sc3: e.compiled.dn_sc3.clone(),
                gate_lsb1: e.compiled.gate_lsb1.clone(),
                up_lsb1: e.compiled.up_lsb1.clone(),
                dn_lsb1: e.compiled.dn_lsb1.clone(),
            })
            .collect();
        write_layer_v2(
            &path_v2_l0,
            0,
            HIDDEN as u32,
            MOE_INTER as u32,
            4,
            19,
            31,
            &vec![0.0f32; n_exp * HIDDEN],
            &vec![0.0f32; n_exp],
            &compiled_v2,
        )
        .unwrap();
        let sign1_owned: Vec<OwnedSign1Expert> = experts
            .iter()
            .map(|e| OwnedSign1Expert::from_bytes(e.sign1.as_bytes(), HIDDEN, MOE_INTER).unwrap())
            .collect();
        write_layer_v1(
            &path_v1_l0,
            0,
            HIDDEN as u32,
            MOE_INTER as u32,
            19,
            31,
            &sign1_owned,
        )
        .unwrap();

        let make_disp = |pool_slots: usize| {
            let mut residency = ModelResidency::new_uniform(1, n_exp, ExpertTier::SsdQ2);
            residency.set_tier(0, 0, ExpertTier::RamQ2, 0);
            let mut ram_store = CpuRamExpertStore::new(1, n_exp);
            ram_store.insert_q2(
                0,
                0,
                Arc::new(OwnedBase2Expert::from_view(experts[0].base2.view()).unwrap()),
            );
            ram_store.allocate_q2_pool(0, 2).unwrap();
            ram_store.init_q2_half_pool(0, 2, 0, 1024, n_exp);
            ram_store.allocate_sign1_pool(0, 2).unwrap();

            // Single worker gives deterministic completion ordering for bit-exact `y_defer == y_imm`.
            let mut reader = NvmeColdReader::new(1, pool_slots).unwrap();
            reader.register_layer_file(0, &path_v2_l0).unwrap();
            reader.register_secondary_sign1_file(0, &path_v1_l0).unwrap();
            let reader = Arc::new(reader);

            let cpu_pool = Arc::new(CpuSpinPool::new(2));
            let policy = HybridRankPolicy {
                sacred_q2_rank_all: 0,
                sacred_q2_frac_all: 0.25,
                anchor_tokens: 1,
                sacred_q2_rank_anchor: 0,
                sacred_q2_frac_anchor: 0.25,
                max_renorm: 1.5,
                use_sign1_for_non_sacred_ssd: true,
                ..HybridRankPolicy::default()
            };
            let disp = TierDispatcher::new_mutable(
                residency,
                ram_store,
                Some(Arc::clone(&reader)),
                cpu_pool,
                DispatcherConfig::default()
                    .with_keep_k(MOE_INTER)
                    .with_cpu_threads(2),
            )
            .with_hybrid_rank_policy(Some(policy));
            (disp, reader)
        };

        let (x_i8, x_sc, _) = quantize_random_inputs(0xD3F3_0001, 1);

        // (a) Regular cold wave (`first_batch`): deferred vs immediate promotion is bit-exact,
        //     holds promotion + bounce slots until `flush_deferred_promotions()`, then promotes
        //     identically and releases 100% of bounce slots!
        let (mut disp_imm, reader_imm) = make_disp(8);
        let (mut disp_def, reader_def) = make_disp(8);
        assert!(!disp_imm.defer_promotions_enabled());
        disp_def.set_defer_promotions(true);
        assert!(disp_def.defer_promotions_enabled());

        // Route: eid 1 (sacred Rank #1 -> .flact2 -> RamQ2), eid 2 (non-sacred -> .flact1 -> RamSign1),
        // eid 0 (resident RamQ2).
        let routed = [vec![(1usize, 0.45f32), (0, 0.35), (2, 0.20)]];
        let mut y_imm = vec![0.0f32; HIDDEN];
        let mut y_def = vec![0.0f32; HIDDEN];
        disp_imm
            .dispatch_layer_split_gpu(0, &x_i8, &x_sc, &routed, |_| (), |_| Vec::new(), &mut y_imm)
            .unwrap();
        disp_def
            .dispatch_layer_split_gpu(0, &x_i8, &x_sc, &routed, |_| (), |_| Vec::new(), &mut y_def)
            .unwrap();

        assert_eq!(y_def, y_imm, "deferred promotion must produce bit-exact y_rot_out!");
        assert_eq!(disp_imm.dynamic_cache_stats().promotions, 2);
        assert_eq!(disp_imm.residency().tier(0, 1), ExpertTier::RamQ2);
        assert_eq!(disp_imm.residency().tier(0, 2), ExpertTier::RamSign1);
        assert_eq!(reader_imm.pool().available(), reader_imm.pool().capacity());

        // Before flush: promotions are STILL deferred and bounce slots are held!
        assert_eq!(disp_def.deferred_promotion_count(), 1);
        assert_eq!(disp_def.dynamic_cache_stats().promotions, 0);
        assert_eq!(disp_def.residency().tier(0, 1), ExpertTier::SsdQ2);
        assert_eq!(disp_def.residency().tier(0, 2), ExpertTier::SsdQ2);
        assert_eq!(reader_def.pool().available(), reader_def.pool().capacity() - 2);

        // Flush deferred promotions -> identical residency/stats AND 100% bounce slots freed!
        disp_def.flush_deferred_promotions().unwrap();
        assert_eq!(disp_def.deferred_promotion_count(), 0);
        assert_eq!(disp_def.dynamic_cache_stats().promotions, 2);
        assert_eq!(disp_def.residency().tier(0, 1), ExpertTier::RamQ2);
        assert_eq!(disp_def.residency().tier(0, 2), ExpertTier::RamSign1);
        assert_eq!(reader_def.pool().available(), reader_def.pool().capacity());

        // (b) `matched_pf` split across BOTH early-ready (Step 3) AND later-drained (Step 4a)
        //     in ONE `ColdReadBatch`: must accumulate BOTH ready items and enqueue the batch ONCE!
        let (mut disp_mpf_imm, reader_mpf_imm) = make_disp(8);
        let (mut disp_mpf_def, reader_mpf_def) = make_disp(8);
        disp_mpf_def.set_defer_promotions(true);

        let make_split_mpf = |reader: &NvmeColdReader| {
            let batch = reader.submit_cold_reads(0, &[3, 4]).unwrap();
            while !batch.is_complete() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            // Keep item 0 ready (harvested at Step 3) while re-arming item 1 as still in-flight
            // (drained at Step 4a after a short background release)!
            {
                let mut g = batch.completion.state.lock().unwrap();
                g.done[1] = false;
                g.remaining = 1;
                g.ready_queue.clear();
                g.ready_queue.push_back(0);
            }
            batch.completion.done_mask.store(1u64 << 0, Ordering::Release);
            batch.completion.remaining_atomic.store(1, Ordering::Release);
            let comp = Arc::clone(&batch.completion);
            let t_handle = std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(8));
                let mut g = comp.state.lock().unwrap();
                g.done[1] = true;
                g.remaining = 0;
                g.ready_queue.push_back(1);
                comp.done_mask.fetch_or(1u64 << 1, Ordering::Release);
                comp.remaining_atomic.store(0, Ordering::Release);
                comp.cv.notify_all();
            });
            let meta3 = DispatchedExpert {
                expert_id: 3,
                tier: ExpertTier::SsdQ2,
                slot: 0,
                tok_mask: 1,
                per_tok_weight: [0.60, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                is_primary: true,
                rank0_tok_mask: 1,
                gate_skip_weight_factor: [0.0; MAX_BATCH],
            };
            let meta4 = DispatchedExpert {
                expert_id: 4,
                tier: ExpertTier::SsdQ2,
                slot: 0,
                tok_mask: 1,
                per_tok_weight: [0.40, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                is_primary: true,
                rank0_tok_mask: 0,
                gate_skip_weight_factor: [0.0; MAX_BATCH],
            };
            let mpf = MatchedPrefetch {
                batch,
                slot_meta: vec![Some(meta3), Some(meta4)],
                pending_indices: vec![0, 1],
            };
            (mpf, t_handle)
        };

        let (mpf_imm, h_imm) = make_split_mpf(&reader_mpf_imm);
        let (mpf_def, h_def) = make_split_mpf(&reader_mpf_def);
        disp_mpf_imm.xq.update_from_canonical_i8_opt(&x_i8, &x_sc, false);
        disp_mpf_def.xq.update_from_canonical_i8_opt(&x_i8, &x_sc, false);
        let mut y_mpf_imm = vec![0.0f32; HIDDEN];
        let mut y_mpf_def = vec![0.0f32; HIDDEN];
        let (mut nvme_a, mut cpu_a) = (0u64, 0u64);
        let (mut nvme_b, mut cpu_b) = (0u64, 0u64);
        disp_mpf_imm
            .run_ram_and_ssd_overlapped_with_first_wave(
                0,
                &[],
                &[],
                &[],
                0,
                None,
                Some(mpf_imm),
                None,
                None,
                MOE_INTER,
                2,
                &mut y_mpf_imm,
                &mut nvme_a,
                &mut cpu_a,
            )
            .unwrap();
        disp_mpf_def
            .run_ram_and_ssd_overlapped_with_first_wave(
                0,
                &[],
                &[],
                &[],
                0,
                None,
                Some(mpf_def),
                None,
                None,
                MOE_INTER,
                2,
                &mut y_mpf_def,
                &mut nvme_b,
                &mut cpu_b,
            )
            .unwrap();
        h_imm.join().unwrap();
        h_def.join().unwrap();

        assert_eq!(y_mpf_def, y_mpf_imm, "split early+drained matched_pf must be bit-exact!");
        assert_eq!(
            disp_mpf_def.deferred_promotion_count(),
            1,
            "matched_pf with both early-ready and later-drained items must enqueue ONCE"
        );
        assert_eq!(disp_mpf_def.residency().tier(0, 3), ExpertTier::SsdQ2);
        assert_eq!(disp_mpf_def.residency().tier(0, 4), ExpertTier::SsdQ2);
        disp_mpf_def.flush_deferred_promotions().unwrap();
        assert_eq!(disp_mpf_def.deferred_promotion_count(), 0);
        assert_eq!(disp_mpf_def.residency().tier(0, 3), ExpertTier::RamQ2);
        assert_eq!(disp_mpf_def.residency().tier(0, 4), ExpertTier::RamQ2);
        assert_eq!(reader_mpf_imm.pool().available(), reader_mpf_imm.pool().capacity());
        assert_eq!(reader_mpf_def.pool().available(), reader_mpf_def.pool().capacity());

        // (c) Overflow `rest_ssd` (`5` cold misses > `3`-slot bounce pool) with `defer_promotions=true`:
        //     MUST flush earlier wave cleanly before submitting overflow chunks (zero deadlock!),
        //     match immediate promotion bit-for-bit, and `clear_pending_prefetch()` flushes tail!
        let (mut disp_ov_imm, reader_ov_imm) = make_disp(3);
        let (mut disp_ov_def, reader_ov_def) = make_disp(3);
        disp_ov_def.set_defer_promotions(true);
        let routed_ov = [vec![
            (1usize, 0.30f32),
            (2, 0.25),
            (3, 0.20),
            (4, 0.15),
            (5, 0.10),
        ]];
        let mut y_ov_imm = vec![0.0f32; HIDDEN];
        let mut y_ov_def = vec![0.0f32; HIDDEN];
        disp_ov_imm
            .dispatch_layer_split_gpu(0, &x_i8, &x_sc, &routed_ov, |_| (), |_| Vec::new(), &mut y_ov_imm)
            .unwrap();
        disp_ov_def
            .dispatch_layer_split_gpu(0, &x_i8, &x_sc, &routed_ov, |_| (), |_| Vec::new(), &mut y_ov_def)
            .unwrap();
        assert_eq!(y_ov_def, y_ov_imm, "overflow rest_ssd with deferred promotions must be bit-exact!");
        assert!(disp_ov_def.deferred_promotion_count() <= 1);
        disp_ov_def.clear_pending_prefetch();
        assert_eq!(disp_ov_def.deferred_promotion_count(), 0);
        assert_eq!(reader_ov_imm.pool().available(), reader_ov_imm.pool().capacity());
        assert_eq!(reader_ov_def.pool().available(), reader_ov_def.pool().capacity());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_nonblocking_first_batch_harvest_ahead_of_slow_matched_pf_and_low_prio_chunk() {
        // Verify `LOW_PRIO_CHUNK_BYTES = 2 MiB` (exact 4096-byte multiple).
        assert_eq!(LOW_PRIO_CHUNK_BYTES, 2 * 1024 * 1024);
        assert_eq!(LOW_PRIO_CHUNK_BYTES % 4096, 0);

        let dir = std::env::temp_dir().join(format!(
            "flact_nb_first_batch_harvest_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path_v2 = dir.join("layer_00.flact2");
        let path_v1 = dir.join("layer_00.flact1");

        let n_exp = 4usize;
        let experts: Vec<SyntheticExpertSet> = (0..n_exp)
            .map(|e| build_synthetic_expert(0xF1B5_9000 + (e as u64) * 67))
            .collect();
        let compiled_v2: Vec<CompiledExpertV2> = experts
            .iter()
            .map(|e| CompiledExpertV2 {
                imp: e.compiled.imp.clone(),
                gate_sc2: e.compiled.gate_sc2.clone(),
                up_sc2: e.compiled.up_sc2.clone(),
                dn_sc2: e.compiled.dn_sc2.clone(),
                gate_base2: e.compiled.gate_base2.clone(),
                up_base2: e.compiled.up_base2.clone(),
                dn_base2: e.compiled.dn_base2.clone(),
                gate_sc3: e.compiled.gate_sc3.clone(),
                up_sc3: e.compiled.up_sc3.clone(),
                dn_sc3: e.compiled.dn_sc3.clone(),
                gate_lsb1: e.compiled.gate_lsb1.clone(),
                up_lsb1: e.compiled.up_lsb1.clone(),
                dn_lsb1: e.compiled.dn_lsb1.clone(),
            })
            .collect();
        write_layer_v2(
            &path_v2,
            0,
            HIDDEN as u32,
            MOE_INTER as u32,
            4,
            23,
            37,
            &vec![0.0f32; n_exp * HIDDEN],
            &vec![0.0f32; n_exp],
            &compiled_v2,
        )
        .unwrap();
        let sign1_owned: Vec<OwnedSign1Expert> = experts
            .iter()
            .map(|e| OwnedSign1Expert::from_bytes(e.sign1.as_bytes(), HIDDEN, MOE_INTER).unwrap())
            .collect();
        write_layer_v1(
            &path_v1,
            0,
            HIDDEN as u32,
            MOE_INTER as u32,
            23,
            37,
            &sign1_owned,
        )
        .unwrap();

        let (x_i8, x_sc, _) = quantize_random_inputs(0xAA55_7711, 1);

        // Reference output with both experts (eid 1 as .flact2, eid 2 as .flact1) computed cleanly.
        let mut y_ref = vec![0.0f32; HIDDEN];
        {
            let mut reader = NvmeColdReader::new(1, 8).unwrap();
            reader.register_layer_file(0, &path_v2).unwrap();
            reader.register_secondary_sign1_file(0, &path_v1).unwrap();
            let reader = Arc::new(reader);
            let residency = ModelResidency::new_uniform(1, n_exp, ExpertTier::SsdQ2);
            let ram_store = CpuRamExpertStore::new(1, n_exp);
            let mut disp = TierDispatcher::new_mutable(
                residency,
                ram_store,
                Some(reader),
                Arc::new(CpuSpinPool::new(2)),
                DispatcherConfig::default()
                    .with_keep_k(MOE_INTER)
                    .with_cpu_threads(2),
            )
            .with_hybrid_rank_policy(Some(HybridRankPolicy {
                sacred_q2_rank_all: 0,
                sacred_q2_frac_all: 0.25,
                anchor_tokens: 1,
                sacred_q2_rank_anchor: 0,
                sacred_q2_frac_anchor: 0.25,
                use_sign1_for_non_sacred_ssd: true,
                ..HybridRankPolicy::default()
            }));
            disp.dispatch_layer_split_gpu(
                0,
                &x_i8,
                &x_sc,
                // eid 1 (`0.80 >= 0.25`, Rank #1) is sacred `.flact2`; eid 2 (`0.20 < 0.25`) is
                // non-sacred `.flact1`, matching `mpf_batch` (`.flact2`) + `first_batch` (`.flact1`).
                &[vec![(1usize, 0.80f32), (2, 0.20)]],
                |_| (),
                |_| Vec::new(),
                &mut y_ref,
            )
            .unwrap();
        }

        // Test BOTH `defer_promotions = false` AND `defer_promotions = true`!
        let mut y_outputs: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        for (idx, defer) in [false, true].into_iter().enumerate() {
            let mut reader = NvmeColdReader::new(2, 8).unwrap();
            reader.register_layer_file(0, &path_v2).unwrap();
            reader.register_secondary_sign1_file(0, &path_v1).unwrap();
            let reader = Arc::new(reader);

            let residency = ModelResidency::new_uniform(1, n_exp, ExpertTier::SsdQ2);
            let mut ram_store = CpuRamExpertStore::new(1, n_exp);
            ram_store.allocate_q2_pool(0, 2).unwrap();
            ram_store.allocate_sign1_pool(0, 2).unwrap();

            let mut disp = TierDispatcher::new_mutable(
                residency,
                ram_store,
                Some(Arc::clone(&reader)),
                Arc::new(CpuSpinPool::new(2)),
                DispatcherConfig::default()
                    .with_keep_k(MOE_INTER)
                    .with_cpu_threads(2),
            )
            .with_defer_promotions(defer);

            // `first_batch`: fast `.flact1` (eid 2) ALREADY complete on disk.
            let first_batch = reader.submit_cold_reads_dual(0, &[(2, true)]).unwrap();
            while !first_batch.is_complete() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            // `matched_pf`: slow `.flact2` (eid 1) loaded into slot then re-armed incomplete;
            // background thread ONLY marks `matched_pf` done AFTER observing `first_batch`'s
            // `ready_queue` drained — proving causally that Step 4a harvested `first_batch`
            // ahead of blocking on `matched_pf`!
            let mpf_batch = reader.submit_cold_reads(0, &[1]).unwrap();
            while !mpf_batch.is_complete() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            {
                let mut g = mpf_batch.completion.state.lock().unwrap();
                g.done[0] = false;
                g.remaining = 1;
                g.ready_queue.clear();
            }
            mpf_batch.completion.done_mask.store(0, Ordering::Release);
            mpf_batch.completion.remaining_atomic.store(1, Ordering::Release);

            let fb_comp = Arc::clone(&first_batch.completion);
            let mpf_comp = Arc::clone(&mpf_batch.completion);
            let harvested_early = Arc::new(AtomicBool::new(false));
            let harvested_flag = Arc::clone(&harvested_early);
            let releaser = std::thread::spawn(move || {
                let deadline = Instant::now() + std::time::Duration::from_secs(3);
                while Instant::now() < deadline {
                    if fb_comp.state.lock().unwrap().ready_queue.is_empty() {
                        harvested_flag.store(true, Ordering::Release);
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                let mut g = mpf_comp.state.lock().unwrap();
                g.done[0] = true;
                g.remaining = 0;
                g.ready_queue.push_back(0);
                mpf_comp.done_mask.store(1u64 << 0, Ordering::Release);
                mpf_comp.remaining_atomic.store(0, Ordering::Release);
                mpf_comp.cv.notify_all();
            });

            let meta1 = DispatchedExpert {
                expert_id: 1,
                tier: ExpertTier::SsdQ2,
                slot: 0,
                tok_mask: 1,
                per_tok_weight: [0.80, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                is_primary: true,
                rank0_tok_mask: 1,
                gate_skip_weight_factor: [0.0; MAX_BATCH],
            };
            let meta2 = DispatchedExpert {
                expert_id: 2,
                tier: ExpertTier::SsdQ2,
                slot: 0,
                tok_mask: 1,
                per_tok_weight: [0.20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                is_primary: false,
                rank0_tok_mask: 0,
                gate_skip_weight_factor: [0.0; MAX_BATCH],
            };
            let mpf = MatchedPrefetch {
                batch: mpf_batch,
                slot_meta: vec![Some(meta1)],
                pending_indices: vec![0],
            };

            disp.xq.update_from_canonical_i8_opt(&x_i8, &x_sc, false);
            let mut y_out = vec![0.0f32; HIDDEN];
            let (mut nvme_us, mut cpu_us) = (0u64, 0u64);
            disp.run_ram_and_ssd_overlapped_with_first_wave(
                0,
                &[],
                &[meta2],
                &[],
                0,
                Some(first_batch),
                Some(mpf),
                None,
                None,
                MOE_INTER,
                2,
                &mut y_out,
                &mut nvme_us,
                &mut cpu_us,
            )
            .unwrap();
            releaser.join().unwrap();

            assert!(
                harvested_early.load(Ordering::Acquire),
                "defer={defer}: Step 4a MUST harvest ready first_batch ahead of slow matched_pf!"
            );
            let max_abs = y_ref.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            let max_diff = y_out
                .iter()
                .zip(y_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff / max_abs < 1e-6,
                "defer={defer}: harvested first_batch + matched_pf mismatch: max_diff={max_diff}, max_abs={max_abs}"
            );

            if defer {
                assert_eq!(disp.deferred_promotion_count(), 2);
                assert_eq!(disp.residency().tier(0, 1), ExpertTier::SsdQ2);
                assert_eq!(disp.residency().tier(0, 2), ExpertTier::SsdQ2);
                disp.flush_deferred_promotions().unwrap();
                assert_eq!(disp.deferred_promotion_count(), 0);
            }
            assert_eq!(disp.residency().tier(0, 1), ExpertTier::RamQ2);
            assert_eq!(disp.residency().tier(0, 2), ExpertTier::RamSign1);
            assert_eq!(reader.pool().available(), reader.pool().capacity());
            y_outputs[idx] = y_out;
        }
        assert_eq!(
            y_outputs[0], y_outputs[1],
            "deferred vs immediate promotion after early first_batch harvest must be 0-ULP bit-exact!"
        );

        // Also test the concurrent in-flight head-of-line case: BOTH `first_batch` (`.flact1`,
        // ~3 MiB) AND `matched_pf` (`.flact2`, ~6 MiB) start IN-FLIGHT (`done[0] = false`).
        // With `workers > 1` and `fb_rem_bytes < mpf_rem_bytes`, Step 4a MUST wait on the smaller
        // `first_batch` first so `first_batch` drains & computes BEFORE `matched_pf` finishes!
        {
            let mut reader = NvmeColdReader::new(2, 8).unwrap();
            reader.register_layer_file(0, &path_v2).unwrap();
            reader.register_secondary_sign1_file(0, &path_v1).unwrap();
            let reader = Arc::new(reader);

            let residency = ModelResidency::new_uniform(1, n_exp, ExpertTier::SsdQ2);
            let ram_store = CpuRamExpertStore::new(1, n_exp);
            let mut disp = TierDispatcher::new_mutable(
                residency,
                ram_store,
                Some(Arc::clone(&reader)),
                Arc::new(CpuSpinPool::new(2)),
                DispatcherConfig::default()
                    .with_keep_k(MOE_INTER)
                    .with_cpu_threads(2),
            );

            let first_batch = reader.submit_cold_reads_dual(0, &[(2, true)]).unwrap();
            while !first_batch.is_complete() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let mpf_batch = reader.submit_cold_reads(0, &[1]).unwrap();
            while !mpf_batch.is_complete() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            // Re-arm BOTH batches as in-flight simultaneously!
            for b in [&first_batch, &mpf_batch] {
                let mut g = b.completion.state.lock().unwrap();
                g.done[0] = false;
                g.remaining = 1;
                g.ready_queue.clear();
                b.completion.done_mask.store(0, Ordering::Release);
                b.completion.remaining_atomic.store(1, Ordering::Release);
            }
            assert!(
                first_batch.pending_bytes_all() < mpf_batch.pending_bytes_subset(&[0]),
                ".flact1 first_batch must have fewer pending bytes than .flact2 matched_pf"
            );

            let fb_comp = Arc::clone(&first_batch.completion);
            let mpf_comp = Arc::clone(&mpf_batch.completion);
            let harvested_inflight = Arc::new(AtomicBool::new(false));
            let harvested_flag = Arc::clone(&harvested_inflight);
            let releaser = std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(5));
                // Complete the smaller `first_batch` first while `matched_pf` stays in-flight!
                {
                    let mut g = fb_comp.state.lock().unwrap();
                    g.done[0] = true;
                    g.remaining = 0;
                    g.ready_queue.push_back(0);
                    fb_comp.done_mask.store(1u64 << 0, Ordering::Release);
                    fb_comp.remaining_atomic.store(0, Ordering::Release);
                    fb_comp.cv.notify_all();
                }
                let deadline = Instant::now() + std::time::Duration::from_secs(3);
                while Instant::now() < deadline {
                    if fb_comp.state.lock().unwrap().ready_queue.is_empty() {
                        harvested_flag.store(true, Ordering::Release);
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                let mut g = mpf_comp.state.lock().unwrap();
                g.done[0] = true;
                g.remaining = 0;
                g.ready_queue.push_back(0);
                mpf_comp.done_mask.store(1u64 << 0, Ordering::Release);
                mpf_comp.remaining_atomic.store(0, Ordering::Release);
                mpf_comp.cv.notify_all();
            });

            let meta1 = DispatchedExpert {
                expert_id: 1,
                tier: ExpertTier::SsdQ2,
                slot: 0,
                tok_mask: 1,
                per_tok_weight: [0.80, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                is_primary: true,
                rank0_tok_mask: 1,
                gate_skip_weight_factor: [0.0; MAX_BATCH],
            };
            let meta2 = DispatchedExpert {
                expert_id: 2,
                tier: ExpertTier::SsdQ2,
                slot: 0,
                tok_mask: 1,
                per_tok_weight: [0.20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                is_primary: false,
                rank0_tok_mask: 0,
                gate_skip_weight_factor: [0.0; MAX_BATCH],
            };
            let mpf = MatchedPrefetch {
                batch: mpf_batch,
                slot_meta: vec![Some(meta1)],
                pending_indices: vec![0],
            };
            disp.xq.update_from_canonical_i8_opt(&x_i8, &x_sc, false);
            let mut y_out = vec![0.0f32; HIDDEN];
            let (mut nvme_us, mut cpu_us) = (0u64, 0u64);
            disp.run_ram_and_ssd_overlapped_with_first_wave(
                0,
                &[],
                &[meta2],
                &[],
                0,
                Some(first_batch),
                Some(mpf),
                None,
                None,
                MOE_INTER,
                2,
                &mut y_out,
                &mut nvme_us,
                &mut cpu_us,
            )
            .unwrap();
            releaser.join().unwrap();

            assert!(
                harvested_inflight.load(Ordering::Acquire),
                "in-flight smaller first_batch MUST drain before slower matched_pf to prevent HoL stall!"
            );
            let max_abs = y_ref.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            let max_diff = y_out
                .iter()
                .zip(y_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff / max_abs < 1e-6,
                "in-flight HoL-free first_batch + matched_pf mismatch: max_diff={max_diff}, max_abs={max_abs}"
            );
            assert_eq!(reader.pool().available(), reader.pool().capacity());
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_two_slot_pending_prefetch_l2_fallthrough_preservation_and_zero_leaks() {
        let dir = std::env::temp_dir().join(format!(
            "flact_two_slot_pf_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let n_layers = 3usize;
        let n_exp = 6usize;
        let all_experts: Vec<Vec<SyntheticExpertSet>> = (0..n_layers)
            .map(|l| {
                (0..n_exp)
                    .map(|e| build_synthetic_expert(0x2510_0000 + (l as u64) * 1000 + (e as u64) * 43))
                    .collect()
            })
            .collect();
        let mut paths = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let p = dir.join(format!("layer_{l:02}.flact2"));
            let compiled: Vec<CompiledExpertV2> = all_experts[l]
                .iter()
                .map(|e| CompiledExpertV2 {
                    imp: e.compiled.imp.clone(),
                    gate_sc2: e.compiled.gate_sc2.clone(),
                    up_sc2: e.compiled.up_sc2.clone(),
                    dn_sc2: e.compiled.dn_sc2.clone(),
                    gate_base2: e.compiled.gate_base2.clone(),
                    up_base2: e.compiled.up_base2.clone(),
                    dn_base2: e.compiled.dn_base2.clone(),
                    gate_sc3: e.compiled.gate_sc3.clone(),
                    up_sc3: e.compiled.up_sc3.clone(),
                    dn_sc3: e.compiled.dn_sc3.clone(),
                    gate_lsb1: e.compiled.gate_lsb1.clone(),
                    up_lsb1: e.compiled.up_lsb1.clone(),
                    dn_lsb1: e.compiled.dn_lsb1.clone(),
                })
                .collect();
            write_layer_v2(
                &p,
                l as u32,
                HIDDEN as u32,
                MOE_INTER as u32,
                4,
                11 + l as u64,
                22 + l as u64,
                &vec![0.0f32; n_exp * HIDDEN],
                &vec![0.0f32; n_exp],
                &compiled,
            )
            .unwrap();
            paths.push(p);
        }

        let make_disp = || {
            let mut residency = ModelResidency::new_uniform(n_layers, n_exp, ExpertTier::SsdQ2);
            let mut ram_store = CpuRamExpertStore::new(n_layers, n_exp);
            for l in 0..n_layers {
                residency.set_tier(l, 0, ExpertTier::VramQ4, 0);
                residency.set_tier(l, 1, ExpertTier::RamQ2, 0);
                ram_store.insert_q2(
                    l,
                    1,
                    Arc::new(OwnedBase2Expert::from_view(all_experts[l][1].base2.view()).unwrap()),
                );
            }
            let mut reader = NvmeColdReader::new(2, 10).unwrap();
            for l in 0..n_layers {
                reader.register_layer_file(l, &paths[l]).unwrap();
            }
            let reader = Arc::new(reader);
            let disp = TierDispatcher::new(
                Arc::new(residency),
                Arc::new(ram_store),
                Some(Arc::clone(&reader)),
                Arc::new(CpuSpinPool::new(2)),
                DispatcherConfig::default()
                    .with_keep_k(256)
                    .with_cpu_threads(2),
            );
            (disp, reader)
        };

        let (mut disp, reader) = make_disp();
        let (mut disp_ref, reader_ref) = make_disp();
        let (x_i8, x_sc, _) = quantize_random_inputs(0x2510_BEEF, 1);
        let route_ram = [vec![(1usize, 1.0f32)]];
        let mut y = vec![0.0f32; HIDDEN];
        let mut y_ref = vec![0.0f32; HIDDEN];

        // 1. L+1 is 100% resident (emits 0 items) -> MUST immediately fall through to L+2!
        let req_l1_resident = SmartPrefetchRequest {
            next_layer: 1,
            candidates: &[(0, true, false), (1, true, false)],
            t0_top_k: &[(0, 0.60), (1, 0.40)],
            max_experts: 2,
            max_bytes: DEFAULT_PREFETCH_BYTE_BUDGET,
        };
        let req_l2_cold3 = SmartPrefetchRequest {
            next_layer: 2,
            candidates: &[(3, true, false)],
            t0_top_k: &[(3, 0.60), (1, 0.40)],
            max_experts: 2,
            max_bytes: DEFAULT_PREFETCH_BYTE_BUDGET,
        };
        disp.dispatch_layer_split_gpu_with_smart_prefetch2(
            0,
            &x_i8,
            &x_sc,
            &route_ram,
            |_| (),
            |_| Vec::new(),
            Some(req_l1_resident),
            Some(req_l2_cold3),
            &mut y,
        )
        .unwrap();
        assert_eq!(disp.pending_prefetch_count(), 1);
        assert_eq!(disp.pending_prefetch_info_for_layer(2), Some(&[3][..]));
        assert_eq!(disp.dynamic_cache_stats().prefetch_issued, 1);

        // 2. Dispatch Layer 1 (with L+1 = Layer 2 matching `[3]`):
        //    - `resolve_pending_prefetch(1)` MUST preserve `pf.layer (2) > 1`!
        //    - `issue_smart_prefetch_pair` sees Layer 2 `[3]` ALREADY matches -> keeps it without re-issuing!
        let issued_before_l1 = disp.dynamic_cache_stats().prefetch_issued;
        disp.dispatch_layer_split_gpu_with_smart_prefetch2(
            1,
            &x_i8,
            &x_sc,
            &route_ram,
            |_| (),
            |_| Vec::new(),
            Some(req_l2_cold3),
            None,
            &mut y,
        )
        .unwrap();
        assert_eq!(disp.pending_prefetch_count(), 1);
        assert_eq!(disp.pending_prefetch_info_for_layer(2), Some(&[3][..]));
        assert_eq!(
            disp.dynamic_cache_stats().prefetch_issued,
            issued_before_l1,
            "matching L+1 prefetch issued back at L-1 must be preserved without re-issuing!"
        );

        // 3. Dispatch Layer 2 routing expert 3 -> MUST hit the preserved L2 prefetch bit-exact!
        let route_l2_hit = [vec![(3usize, 0.70f32), (1usize, 0.30f32)]];
        let hits_before = disp.dynamic_cache_stats().prefetch_hits;
        disp.dispatch_layer_split_gpu_with_smart_prefetch2(
            2,
            &x_i8,
            &x_sc,
            &route_l2_hit,
            |_| (),
            |_| Vec::new(),
            None,
            None,
            &mut y,
        )
        .unwrap();
        disp_ref
            .dispatch_layer_split_gpu(
                2,
                &x_i8,
                &x_sc,
                &route_l2_hit,
                |_| (),
                |_| Vec::new(),
                &mut y_ref,
            )
            .unwrap();
        assert_eq!(disp.dynamic_cache_stats().prefetch_hits - hits_before, 1);
        assert_eq!(disp.pending_prefetch_count(), 0);
        assert_eq!(y, y_ref, "preserved L+2 prefetch output must be bit-exact!");

        // 4. Simultaneous 2-slot pipeline: pre-seed L1:[4], dispatch L0 with matching L1:[4] AND L2:[5] ->
        //    keeps L1:[4] AND falls through to L2:[5] so BOTH slots are live simultaneously!
        assert_eq!(disp.prefetch_layer_q2(1, &[4], 1).unwrap(), 1);
        let req_l1_cold4 = SmartPrefetchRequest {
            next_layer: 1,
            candidates: &[(4, true, false)],
            t0_top_k: &[(4, 0.65), (1, 0.35)],
            max_experts: 2,
            max_bytes: DEFAULT_PREFETCH_BYTE_BUDGET,
        };
        let req_l2_cold5 = SmartPrefetchRequest {
            next_layer: 2,
            candidates: &[(5, true, false)],
            t0_top_k: &[(5, 0.65), (1, 0.35)],
            max_experts: 2,
            max_bytes: DEFAULT_PREFETCH_BYTE_BUDGET,
        };
        disp.dispatch_layer_split_gpu_with_smart_prefetch2(
            0,
            &x_i8,
            &x_sc,
            &route_ram,
            |_| (),
            |_| Vec::new(),
            Some(req_l1_cold4),
            Some(req_l2_cold5),
            &mut y,
        )
        .unwrap();
        assert_eq!(disp.pending_prefetch_count(), 2);
        assert_eq!(disp.pending_prefetch_info(), Some((1, &[4][..])));
        assert_eq!(disp.pending_prefetch_info_for_layer(1), Some(&[4][..]));
        assert_eq!(disp.pending_prefetch_info_for_layer(2), Some(&[5][..]));

        // Dispatch Layer 1 routing expert 4 -> consumes L1:[4] (HIT) and preserves L2:[5]!
        let hits_before_2 = disp.dynamic_cache_stats().prefetch_hits;
        disp.dispatch_layer_split_gpu_with_smart_prefetch2(
            1,
            &x_i8,
            &x_sc,
            &[vec![(4usize, 0.70f32), (1usize, 0.30f32)]],
            |_| (),
            |_| Vec::new(),
            Some(req_l2_cold5),
            None,
            &mut y,
        )
        .unwrap();
        assert_eq!(disp.dynamic_cache_stats().prefetch_hits - hits_before_2, 1);
        assert_eq!(disp.pending_prefetch_count(), 1);
        assert_eq!(disp.pending_prefetch_info_for_layer(2), Some(&[5][..]));

        // Dispatch Layer 2 routing expert 5 -> consumes L2:[5] (HIT)!
        disp.dispatch_layer_split_gpu_with_smart_prefetch2(
            2,
            &x_i8,
            &x_sc,
            &[vec![(5usize, 0.70f32), (1usize, 0.30f32)]],
            |_| (),
            |_| Vec::new(),
            None,
            None,
            &mut y,
        )
        .unwrap();
        assert_eq!(disp.dynamic_cache_stats().prefetch_hits - hits_before_2, 2);
        assert_eq!(disp.pending_prefetch_count(), 0);

        // 5. Stale L+1 replacement + `unpref_ssd.is_empty()` 2x byte-budget boost (13 MiB):
        //    Seed stale L1:[2], then dispatch L0 (0 SSD misses!) with fresh L1 sacred `[3, 4]` and
        //    `max_bytes = DEFAULT_PREFETCH_BYTE_BUDGET` (6.5 MiB) -> stale `[2]` is replaced, AND
        //    0-SSD boost raises budget to `2 * DEFAULT_PREFETCH_BYTE_BUDGET` (~13 MiB), fitting BOTH `[3, 4]`!
        assert_eq!(disp.prefetch_layer_q2(1, &[2], 1).unwrap(), 1);
        let misses_before_stale = disp.dynamic_cache_stats().prefetch_misses;
        let req_l1_two_sacred = SmartPrefetchRequest {
            next_layer: 1,
            candidates: &[(3, true, false), (4, true, false)],
            t0_top_k: &[(3, 0.55), (4, 0.45)],
            max_experts: 2,
            max_bytes: DEFAULT_PREFETCH_BYTE_BUDGET,
        };
        disp.dispatch_layer_split_gpu_with_smart_prefetch2(
            0,
            &x_i8,
            &x_sc,
            &route_ram,
            |_| (),
            |_| Vec::new(),
            Some(req_l1_two_sacred),
            None,
            &mut y,
        )
        .unwrap();
        assert_eq!(disp.dynamic_cache_stats().prefetch_misses - misses_before_stale, 1);
        assert_eq!(
            disp.pending_prefetch_info_for_layer(1),
            Some(&[3, 4][..]),
            "0-SSD boost must allow 2 x .flact2 (~12.06 MiB <= 13 MiB) when unpref_ssd is empty"
        );

        disp.clear_pending_prefetch();
        assert_eq!(disp.pending_prefetch_count(), 0);
        assert_eq!(reader.pool().available(), reader.pool().capacity());
        assert_eq!(reader_ref.pool().available(), reader_ref.pool().capacity());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_strict_anchor_max_renorm_t2_t3_flagged_and_no_cross_token_contamination() {
        let n_exp = 24usize;
        let cpu_pool = Arc::new(CpuSpinPool::new(2));
        let mut residency = ModelResidency::new_uniform(1, n_exp, ExpertTier::SsdQ2);
        // Fast VRAM experts {0..8}
        for eid in 0..8 {
            residency.set_tier(0, eid, ExpertTier::VramQ4, eid as u32);
        }

        let policy_a2 = HybridRankPolicy {
            sacred_q2_rank_all: 0,
            sacred_q2_frac_all: 0.30,
            anchor_tokens: 2,
            sacred_q2_rank_anchor: 0,
            sacred_q2_frac_anchor: 0.30,
            max_renorm: 1.35,
            use_sign1_for_non_sacred_ssd: true,
            ..HybridRankPolicy::default()
        };
        let disp = TierDispatcher::new(
            Arc::new(residency),
            Arc::new(CpuRamExpertStore::new(1, n_exp)),
            None,
            cpu_pool,
            DispatcherConfig::default(),
        )
        .with_adaptive_k(Some(AdaptiveKConfig {
            tau_min: 0.25,
            tau_cov: 0.70,
            max_ssd_cap: 0,
        }))
        .with_hybrid_rank_policy(Some(policy_a2));

        // 1. B=4 high-entropy routing (`orig_sum = 1.0` per token):
        //    - t=0 (anchor, strict 1.35): VRAM 0(0.45)+1(0.40) = 0.85 -> ratio 1.18 <= 1.35 (0 rescues)
        //    - t=1 (anchor, 1.57): VRAM 2(0.32)+3(0.30) = 0.62 -> ratio 1.61 > 1.57 -> rescues 10(0.20)
        //    - t=2 (>= anchor_limit, old 1.60..2.15 loophole!): VRAM 4(0.34)+5(0.24) = 0.58 ->
        //        ratio 1.724 > 1.60! MUST NOT rescue 12, MUST flag bit 2 in `dropped_rank0_mask`!
        //    - t=3 (>= anchor_limit, old 2.10 emergency): VRAM 6(0.23)+7(0.17) = 0.40 ->
        //        ratio 2.50 > 1.60! MUST NOT rescue 16, MUST flag bit 3 in `dropped_rank0_mask`!
        let routed_b4: [Vec<(usize, f32)>; 4] = [
            vec![(0, 0.45), (1, 0.40), (8, 0.15)],
            vec![(2, 0.32), (3, 0.30), (10, 0.20), (11, 0.18)],
            vec![(4, 0.34), (5, 0.24), (12, 0.16), (13, 0.14), (14, 0.12)],
            vec![(6, 0.23), (7, 0.17), (16, 0.16), (17, 0.15), (18, 0.15), (19, 0.14)],
        ];
        let part = disp.partition_batch(0, &routed_b4);
        let ssd_ids: Vec<usize> = part.ssd_list.iter().map(|e| e.expert_id).collect();
        assert_eq!(ssd_ids, vec![10], "ONLY anchor t=1 may rescue; t=2,3 must NOT do 2.10 rescues!");
        assert_eq!(
            part.dropped_rank0_mask,
            (1u8 << 2) | (1u8 << 3),
            "uniform max_spec_ratio=1.60 must flag BOTH t=2 (ratio=1.72) and t=3 (ratio=2.50)!"
        );
        assert_eq!(part.ssd_sacred_count, 0, "anchor tail rescue remains non-sacred (.flact1 eligible)");

        // 2. With `anchor_tokens = 1`, `t = 1, 2, 3` ALL skip rescue and ALL flag `dropped_rank0_mask`!
        let mut disp_a1 = disp;
        disp_a1.set_hybrid_rank_policy(Some(HybridRankPolicy {
            anchor_tokens: 1,
            ..policy_a2
        }));
        let part_a1 = disp_a1.partition_batch(0, &routed_b4);
        assert!(
            part_a1.ssd_list.is_empty(),
            "anchor_tokens=1 must leave t=1,2,3 unrescued: {:?}",
            part_a1.ssd_list
        );
        assert_eq!(
            part_a1.dropped_rank0_mask,
            (1u8 << 1) | (1u8 << 2) | (1u8 << 3),
            "all unrescued speculative tokens with ratio > 1.60 must be flagged!"
        );

        // 3. Cross-token isolation (Defect #2): `t=1` rescues expert `8` which was ALSO routed and
        //    dropped by `t=0` (and is the ONLY expert in `dropped_pool`!).
        //    Verify `t=1`'s rescue masks off bit 0, zeroes `per_tok_weight[0]`, and leaves `t=0`'s
        //    `kept_sum[0]` and `vram_renorm[0]` BIT-FOR-BIT IDENTICAL to running `t=0` alone!
        disp_a1.set_hybrid_rank_policy(Some(HybridRankPolicy {
            sacred_q2_frac_all: 0.45,
            sacred_q2_frac_anchor: 0.45,
            anchor_tokens: 2,
            ..policy_a2
        }));
        let routed_t0 = vec![(0usize, 0.45f32), (1, 0.40), (8, 0.15)];
        let routed_t1 = vec![(2usize, 0.42f32), (3, 0.18), (8, 0.40)]; // VRAM=0.60 -> rescues 8!
        let part_b1 = disp_a1.partition_batch(0, &[routed_t0.clone()]);
        let part_b2 = disp_a1.partition_batch(0, &[routed_t0, routed_t1]);

        let rescued_8 = part_b2
            .ssd_list
            .iter()
            .find(|e| e.expert_id == 8)
            .expect("t=1 must rescue shared expert 8");
        assert_eq!(
            rescued_8.tok_mask,
            1u8 << 1,
            "t=1 rescue MUST mask off earlier token t=0 to prevent .flact1 contamination!"
        );
        assert_eq!(
            rescued_8.per_tok_weight[0], 0.0,
            "t=1 rescue MUST zero per_tok_weight[0]!"
        );
        assert_eq!(
            part_b2.vram_renorm[0], part_b1.vram_renorm[0],
            "t=0 vram_renorm[0] must be strictly invariant to t=1 rescues even when dropped_pool empties!"
        );
        assert!(
            (part_b2.vram_renorm[0] - (1.0f32 / 0.85).sqrt()).abs() < 1e-6,
            "t=0 vram_renorm[0]={} expected sqrt(1/0.85)",
            part_b2.vram_renorm[0]
        );
        for e0 in &part_b1.vram_list {
            let e2 = part_b2
                .vram_list
                .iter()
                .find(|e| e.expert_id == e0.expert_id)
                .unwrap();
            assert_eq!(
                e2.per_tok_weight[0], e0.per_tok_weight[0],
                "t=0 VRAM weight for eid={} must be invariant to t=1 rescue!",
                e0.expert_id
            );
        }

        // 4. Preserve `dropped_rank0_mask` for `u < t` when `t > 0` rescues an expert that was
        //    `rank0` for an earlier token `u` (and dropped by `u`).
        disp_a1.set_hybrid_rank_policy(Some(HybridRankPolicy {
            sacred_q2_rank_all: u8::MAX,
            sacred_q2_rank_anchor: u8::MAX,
            sacred_q2_frac_all: 1.0,
            sacred_q2_frac_anchor: 1.0,
            anchor_tokens: 2,
            max_renorm: 1.35,
            use_sign1_for_non_sacred_ssd: true,
            ..HybridRankPolicy::default()
        }));
        let routed_r0_preserve: [Vec<(usize, f32)>; 2] = [
            // t=0: cold expert 8 is Rank #1 (0.24), VRAM gives 0.76 -> ratio 1.316 <= 1.35 -> dropped!
            vec![(8, 0.24), (0, 0.20), (1, 0.19), (2, 0.19), (3, 0.18)],
            // t=1: VRAM gives 0.60 -> ratio 1.667 > 1.57 -> rescues expert 8!
            vec![(4, 0.35), (5, 0.25), (8, 0.40)],
        ];
        let part_r0 = disp_a1.partition_batch(0, &routed_r0_preserve);
        let rescued_r0 = part_r0
            .ssd_list
            .iter()
            .find(|e| e.expert_id == 8)
            .expect("t=1 must rescue expert 8");
        assert_eq!(rescued_r0.tok_mask, 1u8 << 1);
        assert_eq!(rescued_r0.rank0_tok_mask & 1u8, 0);
        assert_ne!(
            part_r0.dropped_rank0_mask & 1u8,
            0,
            "t=0's dropped_rank0_mask bit MUST be preserved when t=1 rescues t=0's dropped rank0 expert!"
        );
        assert_eq!(part_r0.dropped_rank0_mask & (1u8 << 1), 0);
    }

    #[test]
    fn test_q2_pool_two_hit_tinylfu_admission_and_gentle_aging() {
        assert_eq!(DEFAULT_SIGN1_AGING_INTERVAL, 256);

        // 1. Verify `ModelResidency::age_hits_gentle()` math (`h > 0 => (h >> 1).max(1)`).
        let res = ModelResidency::new_uniform(1, 8, ExpertTier::SsdQ2);
        res.seed_hits(0, 0, 0);
        res.seed_hits(0, 1, 1);
        res.seed_hits(0, 2, 2);
        res.seed_hits(0, 3, 4);
        res.seed_hits(0, 4, 100);
        res.age_hits_gentle();
        assert_eq!(res.hits(0, 0), 0);
        assert_eq!(res.hits(0, 1), 1);
        assert_eq!(res.hits(0, 2), 1);
        assert_eq!(res.hits(0, 3), 2);
        assert_eq!(res.hits(0, 4), 50);
        // Verify cross-turn decay reaches floor `1` within ~7 calls (100 -> 50 -> 25 -> 12 -> 6 -> 3 -> 1).
        for _ in 0..6 {
            res.age_hits_gentle();
        }
        assert_eq!(res.hits(0, 4), 1);
        assert_eq!(res.hits(0, 0), 0);

        // 2. Verify `Q2LayerPool::pick_target_slot` 2-hit TinyLFU admission + staleness horizons.
        let mut store = CpuRamExpertStore::new(1, 8);
        store.allocate_q2_pool(0, 2).unwrap();
        let static_layer: Vec<Option<CpuRamExpert>> = (0..8).map(|_| None).collect();
        let dummy = OwnedBase2Expert::alloc_empty(HIDDEN, MOE_INTER).unwrap();

        // Free slot -> admits unconditionally even at `incoming_hits = 1`.
        assert_eq!(
            store.q2_pools[0]
                .read()
                .unwrap()
                .pick_target_slot(0, 1, &static_layer, &res),
            Some((0, None))
        );
        let s0 = store
            .insert_q2_pooled(0, 0, OwnedBase2Expert::from_view(dummy.view()).unwrap())
            .unwrap();
        let s1 = store
            .insert_q2_pooled(0, 1, OwnedBase2Expert::from_view(dummy.view()).unwrap())
            .unwrap();
        res.set_tier_atomic(0, 0, ExpertTier::RamQ2, s0);
        res.set_tier_atomic(0, 1, ExpertTier::RamQ2, s1);

        let pool = store.q2_pools[0].read().unwrap();

        // Occupied pool: `incoming_hits = 1` MUST NEVER evict ANY resident slot — not even `b_hits = 0`
        // or a deeply stale (`>= 65_536` steps) victim!
        res.seed_hits(0, 0, 0);
        res.seed_hits(0, 1, 1);
        res.step_counter.store(300_000, Ordering::Relaxed);
        assert_eq!(
            pool.pick_target_slot(0, 1, &static_layer, &res),
            None,
            "1-hit cold miss must NEVER evict an occupied Q2LayerPool slot!"
        );

        // `incoming_hits = 2` beats `b_hits = 0` or `b_hits = 1` immediately!
        res.step_counter.store(100, Ordering::Relaxed);
        res.layer(0).unwrap().entries[0].last_step.store(90, Ordering::Relaxed);
        res.layer(0).unwrap().entries[1].last_step.store(95, Ordering::Relaxed);
        assert_eq!(pool.pick_target_slot(0, 2, &static_layer, &res), Some((0, Some(0))));

        // Equal-hit tie (`incoming_hits == 2 == b_hits`): rejected when fresh (`age < 16_384`),
        // admitted once `age >= 16_384`!
        res.seed_hits(0, 0, 2);
        res.seed_hits(0, 1, 5);
        res.step_counter.store(16_000, Ordering::Relaxed);
        assert_eq!(
            pool.pick_target_slot(0, 2, &static_layer, &res),
            None,
            "equal-hit incoming must not evict fresh (< 16,384 steps) resident victim"
        );
        res.step_counter.store(16_474, Ordering::Relaxed);
        assert_eq!(pool.pick_target_slot(0, 2, &static_layer, &res), Some((0, Some(0))));

        // Hotter victim (`b_hits = 10` vs `incoming_hits = 2`): protected when `< 65_536` steps,
        // evicted once deeply stale (`age >= 65_536`)!
        res.seed_hits(0, 0, 10);
        res.seed_hits(0, 1, 12);
        res.step_counter.store(60_090, Ordering::Relaxed);
        assert_eq!(
            pool.pick_target_slot(0, 2, &static_layer, &res),
            None,
            "hotmap expert must NOT be declared stale before 65,536 steps!"
        );
        res.step_counter.store(65_626, Ordering::Relaxed);
        assert_eq!(pool.pick_target_slot(0, 2, &static_layer, &res), Some((0, Some(0))));
        drop(pool);

        // 3. Verify `TierDispatcher::set_record_telemetry` pauses & resumes hit recording cleanly.
        let res_tel = Arc::new(ModelResidency::new_uniform(1, 4, ExpertTier::VramQ4));
        let mut disp = TierDispatcher::new(
            Arc::clone(&res_tel),
            Arc::new(CpuRamExpertStore::new(1, 4)),
            None,
            Arc::new(CpuSpinPool::new(1)),
            DispatcherConfig::default(),
        );
        let (x_i8, x_sc, _) = quantize_random_inputs(0x7E1E_1234, 1);
        let mut y = vec![0.0f32; HIDDEN];
        assert!(disp.set_record_telemetry(false));
        disp.dispatch_layer_split_gpu(0, &x_i8, &x_sc, &[vec![(0, 1.0)]], |_| (), |_| Vec::new(), &mut y)
            .unwrap();
        assert_eq!(res_tel.hits(0, 0), 0, "paused telemetry must not record activations");
        assert!(!disp.set_record_telemetry(true));
        disp.dispatch_layer_split_gpu(0, &x_i8, &x_sc, &[vec![(0, 1.0)]], |_| (), |_| Vec::new(), &mut y)
            .unwrap();
        assert_eq!(res_tel.hits(0, 0), 1, "resumed telemetry must record activations");
    }

    #[test]
    fn test_gate_skip_all_skip_and_scale_normalized_probe_high_and_low_norm() {
        let n_exp = 6usize;
        let experts: Vec<SyntheticExpertSet> = (0..n_exp)
            .map(|e| build_synthetic_expert(0x5CA1_E000 + (e as u64) * 71))
            .collect();

        let make_disp = |tail_eps: f32, nt: usize| {
            let mut residency = ModelResidency::new_uniform(1, n_exp, ExpertTier::RamQ2);
            let mut ram_store = CpuRamExpertStore::new(1, n_exp);
            for e in 0..n_exp {
                residency.set_tier(0, e, ExpertTier::RamQ2, e as u32);
                ram_store.insert_q2(
                    0,
                    e,
                    Arc::new(OwnedBase2Expert::from_view(experts[e].base2.view()).unwrap()),
                );
            }
            let mut cfg = DispatcherConfig::default()
                .with_keep_k(MOE_INTER)
                .with_cpu_threads(nt);
            cfg.gate_skip_eps = 0.0;
            cfg.tail_gate_skip_eps = tail_eps;
            TierDispatcher::new(
                Arc::new(residency),
                Arc::new(ram_store),
                None,
                Arc::new(CpuSpinPool::new(nt)),
                cfg,
            )
        };

        let mut disp_exact = make_disp(0.0, 4);
        let mut disp_skip = make_disp(0.20, 4);

        // Route where experts 0, 1 are sacred Rank #1 and experts 2..5 are pure non-sacred tails
        // (`all_skip == true` on 2..5, `all_skip == false` on shared Rank #1 expert 0!).
        let routed: [Vec<(usize, f32)>; 2] = [
            vec![(0, 0.34), (2, 0.18), (3, 0.17), (4, 0.16), (5, 0.15)],
            vec![(1, 0.34), (0, 0.18), (3, 0.17), (4, 0.16), (5, 0.15)],
        ];

        // 1. Scale invariance across 1000x dynamic range: low-norm (`0.01x`) AND high-norm (`10.0x`)!
        let (x_base_i8, x_base_sc, _) = quantize_random_inputs(0x5CA1_BEEF, 2);
        for (label, scale) in [("low_norm_0.01x", 0.01f32), ("high_norm_10x", 10.0f32)] {
            let x_sc_scaled = [x_base_sc[0] * scale, x_base_sc[1] * scale];
            let mut y_exact = vec![0.0f32; 2 * HIDDEN];
            let mut y_skip = vec![0.0f32; 2 * HIDDEN];
            disp_exact
                .dispatch_layer_split_gpu(
                    0,
                    &x_base_i8,
                    &x_sc_scaled,
                    &routed,
                    |_| (),
                    |_| Vec::new(),
                    &mut y_exact,
                )
                .unwrap();
            disp_skip
                .dispatch_layer_split_gpu(
                    0,
                    &x_base_i8,
                    &x_sc_scaled,
                    &routed,
                    |_| (),
                    |_| Vec::new(),
                    &mut y_skip,
                )
                .unwrap();
            for t in 0..2 {
                let g = &y_skip[t * HIDDEN..(t + 1) * HIDDEN];
                let r = &y_exact[t * HIDDEN..(t + 1) * HIDDEN];
                let diff = g
                    .iter()
                    .zip(r.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let cos = cosine(g, r);
                assert!(
                    diff > 0.0,
                    "{label} tok={t}: self-normalized gate-skip should skip small tail neurons"
                );
                assert!(
                    cos > 0.999,
                    "{label} tok={t}: self-normalized gate-skip accuracy too low: cos={cos:.6}"
                );
            }
        }

        // 2. Zero-input edge case (`mean_score <= 1e-12`): falls back to `eff_thr = 0.0` cleanly.
        let x_zero_i8 = [[0i8; HIDDEN]; 2];
        let x_zero_sc = [1.0f32; 2];
        let mut y_zero = vec![f32::NAN; 2 * HIDDEN];
        disp_skip
            .dispatch_layer_split_gpu(
                0,
                &x_zero_i8,
                &x_zero_sc,
                &routed,
                |_| (),
                |_| Vec::new(),
                &mut y_zero,
            )
            .unwrap();
        assert!(y_zero.iter().all(|&v| v == 0.0));

        // 3. `slice_len < 16` fallback (e.g. `inter = 16`, `nt = 2` -> `j1 - j0 = 8 < 16`):
        //    must stay exact with zero out-of-bounds access!
        let tiny_exp = OwnedBase2Expert::extract_top_k_from_view(&experts[2].base2.view(), 16);
        let pool2 = CpuSpinPool::new(2);
        let mut sc2 = CpuScratch::new();
        let xq1 = QuantInputBatch::from_canonical_i8_boxed(&x_base_i8[..1], &x_base_sc[..1]);
        let mut w = [0.0f32; MAX_BATCH];
        w[0] = 0.15;
        let tiny_batch = [(tiny_exp.view(), None, 0b1u8, w, 16)];
        let skip_spec = [GateSkipSpec {
            thr: [0.20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            use_imp_norm: true,
        }];
        let mut y_tiny_exact = vec![0.0f32; HIDDEN];
        let mut y_tiny_skip = vec![0.0f32; HIDDEN];
        assert!(accumulate_p23_into_partials_skip::<false>(
            &pool2,
            &mut sc2,
            &tiny_batch,
            None,
            &xq1,
            2,
            true,
        ));
        reduce_unpermute_p23(&pool2, &mut sc2, 2, 1, &mut y_tiny_exact);
        assert!(accumulate_p23_into_partials_skip::<false>(
            &pool2,
            &mut sc2,
            &tiny_batch,
            Some(&skip_spec),
            &xq1,
            2,
            true,
        ));
        reduce_unpermute_p23(&pool2, &mut sc2, 2, 1, &mut y_tiny_skip);
        assert_eq!(
            y_tiny_skip, y_tiny_exact,
            "slice_len < 16 must safely fall back to exact contiguous kernel!"
        );
    }

    /// Exact portable scalar model of `axpy_q2_vnni16_masked_m16` (verifies `quantize_q2_vnni16_coeffs`
    /// + unsigned `PROG_BASE2_U8` dot-product + bias subtraction on all architectures).
    fn axpy_q2_vnni16_model_m16(
        b_rows: &[&[u8]],
        coeffs: &[[f32; MAX_BATCH]; 16],
        count_total: usize,
        toks: &[usize],
        y_perm: &mut [f32],
    ) {
        use flact_core::q23::PROG_BASE2_U8;

        if count_total == 0 {
            return;
        }
        let n = count_total.min(16);
        for &tok in toks {
            let (c_pack, bias, scale) = quantize_q2_vnni16_coeffs(&coeffs[..n], n, tok);
            if scale == 0.0 {
                continue;
            }
            let mut c_i8 = [0i8; 16];
            for g in 0..4 {
                let bytes = c_pack[g].to_le_bytes();
                for k in 0..4 {
                    c_i8[g * 4 + k] = bytes[k] as i8;
                }
            }
            let y = &mut y_perm[tok * HIDDEN..(tok + 1) * HIDDEN];
            for g in 0..NUM_P23_G128 {
                let off = g * 32;
                let ybase = g * 128;
                for plane in 0..4usize {
                    let sh = plane * 2;
                    for j in 0..32 {
                        let mut acc = 0i32;
                        for m in 0..n {
                            let q = ((b_rows[m][off + j] >> sh) & 3) as usize;
                            acc += (PROG_BASE2_U8[q] as i32) * (c_i8[m] as i32);
                        }
                        y[ybase + plane * 32 + j] += ((acc - bias) as f32) * scale;
                    }
                }
            }
        }
    }

    #[test]
    fn test_axpy_q2_vnni16_matches_scalar_b1_to_b4() {
        let mut rng = Rng::new(0x0016_B400_CAFE);
        let mut raw_row = vec![0.0f32; HIDDEN];
        let mut lsb_tmp = vec![0u8; HIDDEN / 8];
        let mut owned_rows = vec![vec![0u8; HIDDEN / 4]; 16];
        let mut dn_sc = [0.0f32; 16];
        for (m, r) in owned_rows.iter_mut().enumerate() {
            for v in &mut raw_row {
                *v = rng.next_normal() * 0.03;
            }
            let (sc2, _) = encode_row_prog23(&raw_row, r, &mut lsb_tmp);
            dn_sc[m] = sc2.max(1e-4);
        }
        let rows: Vec<&[u8]> = owned_rows.iter().map(|r| r.as_slice()).collect();

        for &batch in &[1usize, 2, 3, 4] {
            let toks: Vec<usize> = (0..batch).collect();
            for &count_total in &[1usize, 3, 4, 5, 7, 8, 9, 12, 13, 15, 16] {
                for &regime in &["swiglu", "mixed_sign_dn_sc", "skewed", "max_sat", "zero_tok"] {
                    let mut coeffs = [[0.0f32; MAX_BATCH]; 16];
                    for m in 0..count_total {
                        for &t in &toks {
                            coeffs[m][t] = match regime {
                                "swiglu" => {
                                    let g = rng.next_normal();
                                    let u = rng.next_normal();
                                    silu_clamped(g) * clamp_up(u) * dn_sc[m] * 0.125
                                }
                                "mixed_sign_dn_sc" => {
                                    let sgn = if (m + t) % 2 == 0 { 1.0f32 } else { -1.0f32 };
                                    sgn * (0.25 + 0.12 * (m as f32)) * dn_sc[m] * 0.2
                                }
                                "skewed" => {
                                    if m == 0 {
                                        1.2 * dn_sc[m] * 0.2
                                    } else if m == count_total - 1 {
                                        -0.45 * dn_sc[m] * 0.2
                                    } else {
                                        0.04 * ((m as f32) - 4.0) * (1.0 + 0.1 * t as f32) * dn_sc[m] * 0.2
                                    }
                                }
                                "max_sat" => {
                                    if (m + t) % 2 == 0 {
                                        0.01
                                    } else {
                                        -0.01
                                    }
                                }
                                _ => {
                                    // Zero vector on even tokens (and all tokens at B=1), non-zero on odd tokens.
                                    if t % 2 == 0 {
                                        0.0
                                    } else {
                                        let sgn = if m % 2 == 0 { 1.0f32 } else { -1.0f32 };
                                        sgn * 0.5 * dn_sc[m] * 0.2
                                    }
                                }
                            };
                        }
                    }

                    let mut y_ref = vec![0.0f32; batch * HIDDEN];
                    for m in 0..count_total {
                        axpy_p23_scalar_masked::<false>(rows[m], None, coeffs[m], &toks, &mut y_ref);
                    }

                    let mut y_model = vec![0.0f32; batch * HIDDEN];
                    axpy_q2_vnni16_model_m16(&rows[..count_total], &coeffs, count_total, &toks, &mut y_model);

                    // Information-theoretic 8-bit coefficient quantization bound:
                    // `rel_l2 ≈ (1 / (127 * sqrt(12))) * (max_abs / rms_c)` (exact 0 for `max_sat`,
                    // `~3.5e-3` for `mixed_sign_dn_sc`, `~7e-3` for high-kurtosis `swiglu`/`skewed`).
                    let max_rel_l2 = match regime {
                        "max_sat" => 1e-5,
                        "mixed_sign_dn_sc" | "zero_tok" => 6e-3,
                        _ => 1.6e-2,
                    };
                    for t in 0..batch {
                        let ref_t = &y_ref[t * HIDDEN..(t + 1) * HIDDEN];
                        let mod_t = &y_model[t * HIDDEN..(t + 1) * HIDDEN];
                        if regime == "zero_tok" && t % 2 == 0 {
                            assert!(
                                mod_t.iter().all(|&v| v == 0.0),
                                "VNNI16 model zero_tok B={batch} M={count_total} tok={t} must stay exact 0.0!"
                            );
                            continue;
                        }
                        let max_abs_err = mod_t
                            .iter()
                            .zip(ref_t.iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        let err_l2 = mod_t
                            .iter()
                            .zip(ref_t.iter())
                            .map(|(a, b)| (a - b) * (a - b))
                            .sum::<f32>()
                            .sqrt();
                        let ref_l2 = ref_t.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
                        let rel_l2 = err_l2 / ref_l2;
                        let cos = cosine(mod_t, ref_t);
                        assert!(
                            max_abs_err < 5e-3,
                            "VNNI16 model {regime} B={batch} M={count_total} tok={t}: max_abs_err={max_abs_err:.4e}"
                        );
                        assert!(
                            rel_l2 < max_rel_l2,
                            "VNNI16 model {regime} B={batch} M={count_total} tok={t}: rel_l2={rel_l2:.4e} (max={max_rel_l2:.4e})"
                        );
                        assert!(
                            cos > 0.9998,
                            "VNNI16 model {regime} B={batch} M={count_total} tok={t}: cos={cos:.7}"
                        );
                    }

                    #[cfg(target_arch = "x86_64")]
                    if has_avx_vnni() {
                        let mut b_ptrs = [ptr::null::<u8>(); 16];
                        for m in 0..count_total {
                            b_ptrs[m] = rows[m].as_ptr();
                        }
                        let mut y_simd = vec![0.0f32; batch * HIDDEN];
                        unsafe {
                            axpy_q2_vnni16_masked_m16(
                                &b_ptrs,
                                &coeffs,
                                count_total,
                                &toks,
                                y_simd.as_mut_ptr(),
                            );
                        }
                        for t in 0..batch {
                            let ref_t = &y_ref[t * HIDDEN..(t + 1) * HIDDEN];
                            let mod_t = &y_model[t * HIDDEN..(t + 1) * HIDDEN];
                            let simd_t = &y_simd[t * HIDDEN..(t + 1) * HIDDEN];
                            if regime == "zero_tok" && t % 2 == 0 {
                                assert!(
                                    simd_t.iter().all(|&v| v == 0.0),
                                    "VNNI16 SIMD zero_tok B={batch} M={count_total} tok={t} must stay exact 0.0!"
                                );
                                continue;
                            }
                            let max_vs_model = simd_t
                                .iter()
                                .zip(mod_t.iter())
                                .map(|(a, b)| (a - b).abs())
                                .fold(0.0f32, f32::max);
                            assert!(
                                max_vs_model < 1e-5,
                                "VNNI16 SIMD vs model {regime} B={batch} M={count_total} tok={t}: max_diff={max_vs_model:.4e}"
                            );
                            let max_abs_err = simd_t
                                .iter()
                                .zip(ref_t.iter())
                                .map(|(a, b)| (a - b).abs())
                                .fold(0.0f32, f32::max);
                            let err_l2 = simd_t
                                .iter()
                                .zip(ref_t.iter())
                                .map(|(a, b)| (a - b) * (a - b))
                                .sum::<f32>()
                                .sqrt();
                            let ref_l2 = ref_t.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
                            let rel_l2 = err_l2 / ref_l2;
                            assert!(
                                max_abs_err < 5e-3,
                                "VNNI16 SIMD {regime} B={batch} M={count_total} tok={t}: max_abs_err={max_abs_err:.4e}"
                            );
                            assert!(
                                rel_l2 < max_rel_l2,
                                "VNNI16 SIMD {regime} B={batch} M={count_total} tok={t}: rel_l2={rel_l2:.4e} (max={max_rel_l2:.4e})"
                            );
                        }
                    }
                }
            }
        }

        // Verify zero-spill `dot2_p23_vnni_masked::<false>` matches scalar across `B = 1..=4`!
        #[cfg(target_arch = "x86_64")]
        if has_avx_vnni() {
            let (x4_i8, x4_sc, _) = quantize_random_inputs(0xD072_4444, 4);
            let xq4 = QuantInputBatch::from_canonical_i8_boxed(&x4_i8, &x4_sc);
            for &batch in &[1usize, 2, 3, 4] {
                let toks: Vec<usize> = (0..batch).collect();
                let (ga, gb) = unsafe {
                    dot2_p23_vnni_masked::<false>(
                        rows[0].as_ptr(),
                        ptr::null(),
                        dn_sc[0],
                        rows[1].as_ptr(),
                        ptr::null(),
                        dn_sc[1],
                        &xq4,
                        &toks,
                    )
                };
                let ra = dot_p23_scalar_masked::<false>(rows[0], None, dn_sc[0], &xq4, &toks);
                let rb = dot_p23_scalar_masked::<false>(rows[1], None, dn_sc[1], &xq4, &toks);
                for &t in &toks {
                    assert!(
                        (ga[t] - ra[t]).abs() < 1e-5 && (gb[t] - rb[t]).abs() < 1e-5,
                        "dot2_p23_vnni B={batch} tok={t} mismatch: ({}, {}) vs ({}, {})",
                        ga[t],
                        gb[t],
                        ra[t],
                        rb[t]
                    );
                }
            }
        }

        // Verify `q2_thread_tile_range` produces exact disjoint partitions with zero gaps/overlaps
        // AND eliminates permanent P-Core 2 & 5 SMT sibling skew at `n_act = 12, inter = 2048`!
        for &inter in &[16usize, 768, 1024, 1280, 2048] {
            for n_act in 1..=16usize {
                for ei in 0..6usize {
                    let mut covered = vec![false; inter];
                    for tid in 0..n_act {
                        let (j0, j1) = q2_thread_tile_range(inter, tid, n_act, ei);
                        assert!(j0 <= j1 && j1 <= inter);
                        assert_eq!(j0 % 8, 0);
                        for j in j0..j1 {
                            assert!(
                                !covered[j],
                                "overlap at j={j} (inter={inter}, n_act={n_act}, ei={ei}, tid={tid})"
                            );
                            covered[j] = true;
                        }
                    }
                    assert!(
                        covered.iter().all(|&c| c),
                        "gap in partition (inter={inter}, n_act={n_act}, ei={ei})"
                    );
                }
            }
        }
        // Specific 6P/12T SMT check (`inter = 2048 -> g8 = 256`, siblings `(c, c+6)`):
        let mut core_total_3exp = [0usize; 6];
        for ei in 0..3usize {
            let mut core_tiles = [0usize; 6];
            for tid in 0..12usize {
                let (j0, j1) = q2_thread_tile_range(2048, tid, 12, ei);
                let tiles = (j1 - j0) / 8;
                assert!(tiles == 21 || tiles == 22);
                core_tiles[tid % 6] += tiles;
                core_total_3exp[tid % 6] += tiles;
            }
            // No physical P-core ever receives 22+22=44 tiles on any single expert!
            for (c, &ct) in core_tiles.iter().enumerate() {
                assert!(
                    ct == 42 || ct == 43,
                    "ei={ei} core {c} got {ct} tiles (expected 42 or 43, never 44!)"
                );
            }
        }
        assert_eq!(
            core_total_3exp, [128; 6],
            "rotating by ei must balance all 6 P-cores to exactly 128 tiles across 3 experts!"
        );
    }
}
