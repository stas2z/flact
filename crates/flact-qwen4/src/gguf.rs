//! Zero-dependency Multi-Shard GGUF v3 Parser & Bit-Accurate GGML Dequantizer for `Qwen4-35B-A3B`.
//!
//! Supports all 10 GGML tensor types present in `Qwen4-35B-A3B-UD-IQ4_XS` and
//! `OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF` (Q4_K_M):
//!   - `0  = F32`    (4 B / elem)
//!   - `1  = F16`    (2 B / elem, IEEE 754 binary16)
//!   - `6  = Q5_0`   (QK = 32,  22 B / block; OpenUncensored PLE table)
//!   - `8  = Q8_0`   (QK = 32,  34 B / block)
//!   - `12 = Q4_K`   (QK_K = 256, 144 B / block)
//!   - `13 = Q5_K`   (QK_K = 256, 176 B / block)
//!   - `14 = Q6_K`   (QK_K = 256, 210 B / block)
//!   - `20 = IQ4_NL` (QK = 32,  18 B / block)
//!   - `23 = IQ4_XS` (QK_K = 256, 136 B / block)
//!   - `30 = BF16`   (2 B / elem)
//!
//! Dimension convention (exact GGML/GGUF order):
//!   - `dims[0]` is the innermost contiguous dimension (`K` / columns).
//!   - `dims[1]` is `M` (rows).
//!   - `dims[2]` is the batch / expert axis (e.g. `256` experts).
//!
//! Also provides zero-copy [`EngramPleView`] for `< 200 ns` direct mmap lookup into the 20.5B-param
//! `per_layer_token_embd.weight` (`[128, 160_003_584]`, `IQ4_NL` 72 B/row or `Q5_0` 88 B/row)
//! without ever copying or recompiling the Engram table.

use flact_core::safetensors::MmapFile;
use std::collections::HashMap;
use std::path::Path;

pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
pub const GGUF_DEFAULT_ALIGNMENT: usize = 32;

/// Exact 16-entry non-linear quantization codebook shared by `IQ4_NL` and `IQ4_XS` in `ggml`.
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// GGML tensor types used in Qwen4 GGUF weights.
#[allow(non_camel_case_types)]
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q5_0 = 6,
    Q8_0 = 8,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    IQ4_NL = 20,
    IQ4_XS = 23,
    BF16 = 30,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            6 => Ok(Self::Q5_0),
            8 => Ok(Self::Q8_0),
            12 => Ok(Self::Q4_K),
            13 => Ok(Self::Q5_K),
            14 => Ok(Self::Q6_K),
            20 => Ok(Self::IQ4_NL),
            23 => Ok(Self::IQ4_XS),
            30 => Ok(Self::BF16),
            other => Err(format!("unsupported GGML tensor type id {other}")),
        }
    }

    /// Number of scalar elements per quantization block (`QK` / `QK_K`).
    #[inline]
    pub const fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q5_0 | Self::Q8_0 | Self::IQ4_NL => 32,
            Self::Q4_K | Self::Q5_K | Self::Q6_K | Self::IQ4_XS => 256,
        }
    }

    /// Byte size of one quantization block.
    #[inline]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q5_0 => 22,
            Self::Q8_0 => 34,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
            Self::IQ4_NL => 18,
            Self::IQ4_XS => 136,
        }
    }

    /// Exact byte size for a contiguous row of `n_elems` elements.
    #[inline]
    pub fn row_bytes(self, n_elems: usize) -> Result<usize, String> {
        let be = self.block_elems();
        if n_elems % be != 0 {
            return Err(format!(
                "GGML {:?} row length {} not divisible by block size {}",
                self, n_elems, be
            ));
        }
        (n_elems / be)
            .checked_mul(self.block_bytes())
            .ok_or_else(|| format!("row_bytes overflow for {:?} len {}", self, n_elems))
    }

    /// Exact byte size for a tensor with GGUF `dims` (`dims[0]` is contiguous innermost axis).
    pub fn tensor_bytes(self, dims: &[usize]) -> Result<usize, String> {
        if dims.is_empty() {
            return Err("GGUF tensor has 0 dimensions".to_string());
        }
        let rb = self.row_bytes(dims[0])?;
        let mut n_rows = 1usize;
        for &d in &dims[1..] {
            n_rows = n_rows
                .checked_mul(d)
                .ok_or_else(|| format!("tensor dims overflow: {:?}", dims))?;
        }
        rb.checked_mul(n_rows)
            .ok_or_else(|| format!("tensor byte size overflow: {:?} {:?}", self, dims))
    }
}

// ---------------------------------------------------------------------------
// Scalar FP16 / BF16 conversion & bit-accurate GGML row dequantizers
// ---------------------------------------------------------------------------

/// Exact IEEE 754 binary16 -> binary32 conversion (normals, subnormals, +/-0, +/-Inf, NaN).
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1F) as i32;
    let m = (h & 0x3FF) as u32;
    if e == 0 {
        if m == 0 {
            f32::from_bits(s << 31)
        } else {
            // Subnormal: (-1)^s * m * 2^-24
            let v = (m as f32) * f32::from_bits(0x3380_0000);
            if s != 0 { -v } else { v }
        }
    } else if e == 31 {
        if m == 0 {
            f32::from_bits((s << 31) | 0x7F80_0000)
        } else {
            f32::from_bits((s << 31) | 0x7FC0_0000 | (m << 13))
        }
    } else {
        f32::from_bits((s << 31) | (((e - 15 + 127) as u32) << 23) | (m << 13))
    }
}

/// Exact BFloat16 -> binary32 conversion.
#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Exact `get_scale_min_k4` from `ggml-quants.c` for `Q4_K` and `Q5_K`.
#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

/// Bit-accurate GGML dequantizer for any contiguous row or slice of blocks across all 9 types.
///
/// Works on single rows (e.g., `output.weight` streaming, Engram `128`-elem row) as well as full
/// multi-block contiguous payloads (e.g., an expert slice or full tensor).
pub fn dequant_row(
    ggml_type: GgmlType,
    src_bytes: &[u8],
    n_elems: usize,
    dst_f32: &mut [f32],
) -> Result<(), String> {
    if dst_f32.len() < n_elems {
        return Err(format!(
            "dequant_row dst too small: {} < {}",
            dst_f32.len(),
            n_elems
        ));
    }
    let need_bytes = ggml_type.row_bytes(n_elems)?;
    if src_bytes.len() < need_bytes {
        return Err(format!(
            "dequant_row {:?} src too small: {} < {} for {} elems",
            ggml_type,
            src_bytes.len(),
            need_bytes,
            n_elems
        ));
    }
    let dst = &mut dst_f32[..n_elems];

    match ggml_type {
        GgmlType::F32 => {
            for (o, ch) in dst.iter_mut().zip(src_bytes[..need_bytes].chunks_exact(4)) {
                *o = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            }
        }
        GgmlType::F16 => {
            for (o, ch) in dst.iter_mut().zip(src_bytes[..need_bytes].chunks_exact(2)) {
                *o = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            }
        }
        GgmlType::BF16 => {
            for (o, ch) in dst.iter_mut().zip(src_bytes[..need_bytes].chunks_exact(2)) {
                *o = bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            }
        }
        GgmlType::Q5_0 => {
            let nb = n_elems / 32;
            for i in 0..nb {
                let blk = &src_bytes[i * 22..(i + 1) * 22];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let qs = &blk[6..22];
                let y = &mut dst[i * 32..(i + 1) * 32];
                for j in 0..16 {
                    let x0 = ((qs[j] & 0x0F) as i32) | ((((qh >> j) << 4) & 0x10) as i32);
                    let x1 = ((qs[j] >> 4) as i32) | (((qh >> (j + 12)) & 0x10) as i32);
                    y[j] = d * ((x0 - 16) as f32);
                    y[j + 16] = d * ((x1 - 16) as f32);
                }
            }
        }
        GgmlType::Q8_0 => {
            let nb = n_elems / 32;
            for i in 0..nb {
                let blk = &src_bytes[i * 34..(i + 1) * 34];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let y = &mut dst[i * 32..(i + 1) * 32];
                for j in 0..32 {
                    y[j] = (blk[2 + j] as i8 as f32) * d;
                }
            }
        }
        GgmlType::Q4_K => {
            let nb = n_elems / 256;
            for i in 0..nb {
                let blk = &src_bytes[i * 144..(i + 1) * 144];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let y = &mut dst[i * 256..(i + 1) * 256];

                for g in 0..4 {
                    let is = g * 2;
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);

                    let q = &qs[g * 32..(g + 1) * 32];
                    let base = g * 64;
                    for l in 0..32 {
                        y[base + l] = d1 * ((q[l] & 0x0F) as f32) - min1;
                    }
                    for l in 0..32 {
                        y[base + 32 + l] = d2 * ((q[l] >> 4) as f32) - min2;
                    }
                }
            }
        }
        GgmlType::Q5_K => {
            let nb = n_elems / 256;
            for i in 0..nb {
                let blk = &src_bytes[i * 176..(i + 1) * 176];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let y = &mut dst[i * 256..(i + 1) * 256];

                for g in 0..4 {
                    let is = g * 2;
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);

                    let u1: u8 = 1u8 << (2 * g);
                    let u2: u8 = 2u8 << (2 * g);
                    let ql = &qs[g * 32..(g + 1) * 32];
                    let base = g * 64;
                    for l in 0..32 {
                        let hi = if (qh[l] & u1) != 0 { 16u8 } else { 0u8 };
                        y[base + l] = d1 * (((ql[l] & 0x0F) + hi) as f32) - min1;
                    }
                    for l in 0..32 {
                        let hi = if (qh[l] & u2) != 0 { 16u8 } else { 0u8 };
                        y[base + 32 + l] = d2 * (((ql[l] >> 4) + hi) as f32) - min2;
                    }
                }
            }
        }
        GgmlType::Q6_K => {
            let nb = n_elems / 256;
            for i in 0..nb {
                let blk = &src_bytes[i * 210..(i + 1) * 210];
                let ql_all = &blk[0..128];
                let qh_all = &blk[128..192];
                let sc_all = &blk[192..208];
                let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
                let y_blk = &mut dst[i * 256..(i + 1) * 256];

                for half in 0..2 {
                    let ql = &ql_all[half * 64..(half + 1) * 64];
                    let qh = &qh_all[half * 32..(half + 1) * 32];
                    let sc = &sc_all[half * 8..(half + 1) * 8];
                    let yo = &mut y_blk[half * 128..(half + 1) * 128];

                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) as i32) - 32;
                        let q2 = (((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32) - 32;
                        let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32) - 32;
                        let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32) - 32;

                        yo[l] = d * (sc[is] as i8 as f32) * (q1 as f32);
                        yo[l + 32] = d * (sc[is + 2] as i8 as f32) * (q2 as f32);
                        yo[l + 64] = d * (sc[is + 4] as i8 as f32) * (q3 as f32);
                        yo[l + 96] = d * (sc[is + 6] as i8 as f32) * (q4 as f32);
                    }
                }
            }
        }
        GgmlType::IQ4_NL => {
            let nb = n_elems / 32;
            for i in 0..nb {
                let blk = &src_bytes[i * 18..(i + 1) * 18];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..18];
                let y = &mut dst[i * 32..(i + 1) * 32];
                for j in 0..16 {
                    y[j] = d * (KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as f32);
                    y[j + 16] = d * (KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32);
                }
            }
        }
        GgmlType::IQ4_XS => {
            let nb = n_elems / 256;
            for i in 0..nb {
                let blk = &src_bytes[i * 136..(i + 1) * 136];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
                let scales_l = &blk[4..8];
                let qs_all = &blk[8..136];
                let y_blk = &mut dst[i * 256..(i + 1) * 256];

                for ib in 0..8 {
                    let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
                        | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                    let dl = d * ((ls - 32) as f32);
                    let qs = &qs_all[ib * 16..(ib + 1) * 16];
                    let yo = &mut y_blk[ib * 32..(ib + 1) * 32];
                    for j in 0..16 {
                        yo[j] = dl * (KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as f32);
                        yo[j + 16] = dl * (KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32);
                    }
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// GGUF v3 Metadata Values
// ---------------------------------------------------------------------------

/// Compact typed array representation for GGUF `ARRAY` KV entries (avoids boxing 250k tokenizer entries).
#[derive(Clone, Debug, PartialEq)]
pub enum GgufArray {
    U8(Vec<u8>),
    I8(Vec<i8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    F32(Vec<f32>),
    Bool(Vec<bool>),
    Str(Vec<String>),
    U64(Vec<u64>),
    I64(Vec<i64>),
    F64(Vec<f64>),
    Nested(Vec<GgufValue>),
}

/// Parsed GGUF v3 metadata KV value.
#[derive(Clone, Debug, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(GgufArray),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U32(v) => Some(v),
            Self::U16(v) => Some(v as u32),
            Self::U8(v) => Some(v as u32),
            Self::U64(v) => u32::try_from(v).ok(),
            Self::I32(v) if v >= 0 => Some(v as u32),
            Self::I64(v) if v >= 0 => u32::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U64(v) => Some(v),
            Self::U32(v) => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::U8(v) => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            Self::I32(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_i32(&self) -> Option<i32> {
        match *self {
            Self::I32(v) => Some(v),
            Self::I16(v) => Some(v as i32),
            Self::I8(v) => Some(v as i32),
            Self::U32(v) => i32::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_str_slice(&self) -> Option<&[String]> {
        match self {
            Self::Array(GgufArray::Str(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_i32_slice(&self) -> Option<&[i32]> {
        match self {
            Self::Array(GgufArray::I32(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_u32_slice(&self) -> Option<&[u32]> {
        match self {
            Self::Array(GgufArray::U32(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_u64_slice(&self) -> Option<&[u64]> {
        match self {
            Self::Array(GgufArray::U64(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_bool_slice(&self) -> Option<&[bool]> {
        match self {
            Self::Array(GgufArray::Bool(v)) => Some(v.as_slice()),
            _ => None,
        }
    }
}

/// Extracted tokenizer vocabulary & merges from GGUF KV metadata.
#[derive(Clone, Debug)]
pub struct GgufTokenizerMeta {
    pub model: String,
    pub pre: Option<String>,
    pub tokens: Vec<String>,
    pub token_types: Vec<i32>,
    pub merges: Vec<String>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub pad_token_id: Option<u32>,
    pub chat_template: Option<String>,
}

// ---------------------------------------------------------------------------
// Multi-Shard GGUF v3 Parser
// ---------------------------------------------------------------------------

/// Tensor directory entry inside a [`SplitGguf`].
#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    pub shard_idx: usize,
    /// Exact GGUF dimensions (`dims[0]` = contiguous inner cols `K`, `dims[1]` = rows `M`, `dims[2]` = experts).
    pub dims: Vec<usize>,
    pub ggml_type: GgmlType,
    /// Absolute byte offset from the start of shard `shard_idx` (already includes `data_base`).
    pub byte_offset: usize,
    /// Exact byte size of the raw/quantized payload.
    pub byte_len: usize,
}

impl TensorInfo {
    /// Total scalar elements across all dimensions.
    #[inline]
    pub fn numel(&self) -> usize {
        self.dims.iter().product()
    }
}

struct Cursor<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "GGUF cursor overflow".to_string())?;
        if end > self.b.len() {
            return Err(format!(
                "GGUF unexpected EOF at offset {} (need {} bytes, file len {})",
                self.pos,
                n,
                self.b.len()
            ));
        }
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_i8(&mut self) -> Result<i8, String> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let s = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }

    fn read_i16(&mut self) -> Result<i16, String> {
        let s = self.read_bytes(2)?;
        Ok(i16::from_le_bytes([s[0], s[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let s = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_i32(&mut self) -> Result<i32, String> {
        let s = self.read_bytes(4)?;
        Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        let s = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let s = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn read_i64(&mut self) -> Result<i64, String> {
        let s = self.read_bytes(8)?;
        Ok(i64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn read_f64(&mut self) -> Result<f64, String> {
        let s = self.read_bytes(8)?;
        Ok(f64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn read_string(&mut self) -> Result<String, String> {
        let len = self.read_u64()? as usize;
        let bytes = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn read_value(&mut self, vtype: u32) -> Result<GgufValue, String> {
        match vtype {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_i8()?)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_i16()?)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_i32()?)),
            6 => Ok(GgufValue::F32(self.read_f32()?)),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::Str(self.read_string()?)),
            9 => Ok(GgufValue::Array(self.read_array()?)),
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_i64()?)),
            12 => Ok(GgufValue::F64(self.read_f64()?)),
            other => Err(format!("unknown GGUF metadata value type {other}")),
        }
    }

    fn read_array(&mut self) -> Result<GgufArray, String> {
        let elem_type = self.read_u32()?;
        let count_u64 = self.read_u64()?;
        let count = usize::try_from(count_u64)
            .map_err(|_| format!("GGUF array count overflow: {count_u64}"))?;
        let rem = self.b.len().saturating_sub(self.pos);
        match elem_type {
            0 => {
                let s = self.read_bytes(count)?;
                Ok(GgufArray::U8(s.to_vec()))
            }
            1 => {
                let s = self.read_bytes(count)?;
                Ok(GgufArray::I8(s.iter().map(|&x| x as i8).collect()))
            }
            2 => {
                let bytes = count.checked_mul(2).ok_or("array len overflow")?;
                let s = self.read_bytes(bytes)?;
                let mut v = Vec::with_capacity(count);
                for ch in s.chunks_exact(2) {
                    v.push(u16::from_le_bytes([ch[0], ch[1]]));
                }
                Ok(GgufArray::U16(v))
            }
            3 => {
                let bytes = count.checked_mul(2).ok_or("array len overflow")?;
                let s = self.read_bytes(bytes)?;
                let mut v = Vec::with_capacity(count);
                for ch in s.chunks_exact(2) {
                    v.push(i16::from_le_bytes([ch[0], ch[1]]));
                }
                Ok(GgufArray::I16(v))
            }
            4 => {
                let bytes = count.checked_mul(4).ok_or("array len overflow")?;
                let s = self.read_bytes(bytes)?;
                let mut v = Vec::with_capacity(count);
                for ch in s.chunks_exact(4) {
                    v.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                }
                Ok(GgufArray::U32(v))
            }
            5 => {
                let bytes = count.checked_mul(4).ok_or("array len overflow")?;
                let s = self.read_bytes(bytes)?;
                let mut v = Vec::with_capacity(count);
                for ch in s.chunks_exact(4) {
                    v.push(i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                }
                Ok(GgufArray::I32(v))
            }
            6 => {
                let bytes = count.checked_mul(4).ok_or("array len overflow")?;
                let s = self.read_bytes(bytes)?;
                let mut v = Vec::with_capacity(count);
                for ch in s.chunks_exact(4) {
                    v.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                }
                Ok(GgufArray::F32(v))
            }
            7 => {
                let s = self.read_bytes(count)?;
                Ok(GgufArray::Bool(s.iter().map(|&x| x != 0).collect()))
            }
            8 => {
                if count > rem / 8 {
                    return Err(format!(
                        "GGUF string array count {count} exceeds remaining bytes {rem}"
                    ));
                }
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(self.read_string()?);
                }
                Ok(GgufArray::Str(v))
            }
            9 => {
                if count > rem / 12 {
                    return Err(format!("GGUF nested array count {count} out of bounds"));
                }
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(GgufValue::Array(self.read_array()?));
                }
                Ok(GgufArray::Nested(v))
            }
            10 => {
                let bytes = count.checked_mul(8).ok_or("array len overflow")?;
                let s = self.read_bytes(bytes)?;
                let mut v = Vec::with_capacity(count);
                for ch in s.chunks_exact(8) {
                    v.push(u64::from_le_bytes([
                        ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
                    ]));
                }
                Ok(GgufArray::U64(v))
            }
            11 => {
                let bytes = count.checked_mul(8).ok_or("array len overflow")?;
                let s = self.read_bytes(bytes)?;
                let mut v = Vec::with_capacity(count);
                for ch in s.chunks_exact(8) {
                    v.push(i64::from_le_bytes([
                        ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
                    ]));
                }
                Ok(GgufArray::I64(v))
            }
            12 => {
                let bytes = count.checked_mul(8).ok_or("array len overflow")?;
                let s = self.read_bytes(bytes)?;
                let mut v = Vec::with_capacity(count);
                for ch in s.chunks_exact(8) {
                    v.push(f64::from_le_bytes([
                        ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
                    ]));
                }
                Ok(GgufArray::F64(v))
            }
            other => Err(format!("unknown GGUF array element type {other}")),
        }
    }
}

/// Zero-copy memory-mapped multi-shard GGUF v3 reader.
pub struct SplitGguf {
    shards: Vec<MmapFile>,
    kv: HashMap<String, GgufValue>,
    tensors: HashMap<String, TensorInfo>,
    alignments: Vec<usize>,
}

impl SplitGguf {
    /// Open one or more split GGUF v3 shard files via zero-copy `mmap`.
    pub fn open(paths: &[&Path]) -> Result<Self, String> {
        if paths.is_empty() {
            return Err("SplitGguf::open requires at least one GGUF shard path".to_string());
        }
        let mut shards = Vec::with_capacity(paths.len());
        let mut kv = HashMap::new();
        let mut tensors: HashMap<String, TensorInfo> = HashMap::new();
        let mut alignments = Vec::with_capacity(paths.len());

        for (shard_idx, &path) in paths.iter().enumerate() {
            let mmap = MmapFile::open(path)?;
            mmap.advise_random();
            let bytes = mmap.as_slice();
            let mut cur = Cursor::new(bytes);

            let magic = cur.read_bytes(4)?;
            if magic != GGUF_MAGIC {
                return Err(format!(
                    "bad GGUF magic in {:?}: {:?}",
                    path, magic
                ));
            }
            let version = cur.read_u32()?;
            if version != 3 && version != 2 {
                return Err(format!(
                    "unsupported GGUF version {} in {:?} (expected v3)",
                    version, path
                ));
            }
            let tensor_count = usize::try_from(cur.read_u64()?)
                .map_err(|_| format!("tensor_count overflow in {:?}", path))?;
            let kv_count = usize::try_from(cur.read_u64()?)
                .map_err(|_| format!("kv_count overflow in {:?}", path))?;

            let mut shard_align = GGUF_DEFAULT_ALIGNMENT;
            for _ in 0..kv_count {
                let key = cur.read_string()?;
                let vtype = cur.read_u32()?;
                let val = cur.read_value(vtype)?;
                if key == "general.alignment" {
                    if let Some(a) = val.as_u64() {
                        let a = a as usize;
                        if a == 0 || !a.is_power_of_two() {
                            return Err(format!(
                                "invalid general.alignment {} in {:?}",
                                a, path
                            ));
                        }
                        shard_align = a;
                    }
                }
                // Keep first shard's metadata on collision, except qwen4exp.*: an MTP sidecar
                // carries the complete 41-layer metadata (block_count/nextn/recurrent_layers)
                // while a --no-mtp main GGUF only describes the 40 trunk layers.
                if key.starts_with("qwen4exp.") {
                    kv.insert(key, val);
                } else {
                    kv.entry(key).or_insert(val);
                }
            }

            let mut pending = Vec::with_capacity(tensor_count);
            for _ in 0..tensor_count {
                let name = cur.read_string()?;
                let ndim = cur.read_u32()? as usize;
                if ndim == 0 || ndim > 8 {
                    return Err(format!(
                        "invalid ndim {} for tensor '{}' in {:?}",
                        ndim, name, path
                    ));
                }
                let mut dims = Vec::with_capacity(ndim);
                for _ in 0..ndim {
                    let d = usize::try_from(cur.read_u64()?)
                        .map_err(|_| format!("dim overflow for tensor '{}'", name))?;
                    dims.push(d);
                }
                let ggml_type = GgmlType::from_u32(cur.read_u32()?)
                    .map_err(|e| format!("tensor '{}': {e}", name))?;
                let rel_offset = usize::try_from(cur.read_u64()?)
                    .map_err(|_| format!("offset overflow for tensor '{}'", name))?;
                pending.push((name, dims, ggml_type, rel_offset));
            }

            let data_base = (cur.pos + shard_align - 1) & !(shard_align - 1);
            if data_base > bytes.len() {
                return Err(format!(
                    "GGUF data_base {} exceeds file size {} in {:?}",
                    data_base,
                    bytes.len(),
                    path
                ));
            }

            for (name, dims, ggml_type, rel_offset) in pending {
                let byte_len = ggml_type
                    .tensor_bytes(&dims)
                    .map_err(|e| format!("tensor '{}': {e}", name))?;
                let byte_offset = data_base
                    .checked_add(rel_offset)
                    .ok_or_else(|| format!("byte_offset overflow for tensor '{}'", name))?;
                let end = byte_offset
                    .checked_add(byte_len)
                    .ok_or_else(|| format!("byte_end overflow for tensor '{}'", name))?;
                if end > bytes.len() {
                    return Err(format!(
                        "tensor '{}' [{}..{}] out of bounds for {:?} (len {})",
                        name,
                        byte_offset,
                        end,
                        path,
                        bytes.len()
                    ));
                }
                // A sidecar GGUF (e.g. OpenUncensored's separate MTP head) may repeat shared
                // token_embd.weight/output.weight with identical metadata; keep the first copy.
                if let Some(existing) = tensors.get(&name) {
                    if existing.dims == dims && existing.ggml_type == ggml_type {
                        continue;
                    }
                    return Err(format!(
                        "duplicate GGUF tensor '{}' with conflicting metadata",
                        name
                    ));
                }
                let info = TensorInfo {
                    name: name.clone(),
                    shard_idx,
                    dims,
                    ggml_type,
                    byte_offset,
                    byte_len,
                };
                tensors.insert(name.clone(), info);
            }

            alignments.push(shard_align);
            shards.push(mmap);
        }

        Ok(Self {
            shards,
            kv,
            tensors,
            alignments,
        })
    }

    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }

    pub fn shard_alignment(&self, shard_idx: usize) -> usize {
        self.alignments[shard_idx]
    }

    pub fn kv(&self, key: &str) -> Option<&GgufValue> {
        self.kv.get(key)
    }

    pub fn kv_map(&self) -> &HashMap<String, GgufValue> {
        &self.kv
    }

    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    pub fn tensors(&self) -> &HashMap<String, TensorInfo> {
        &self.tensors
    }

    /// Sorted list of all tensor names across all loaded shards.
    pub fn tensor_names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.tensors.keys().map(|s| s.as_str()).collect();
        names.sort_unstable();
        names
    }

    /// Zero-copy raw byte slice for `name`.
    pub fn tensor_bytes(&self, name: &str) -> Result<(&TensorInfo, &[u8]), String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("GGUF tensor not found: '{name}'"))?;
        let slice = &self.shards[info.shard_idx].as_slice()
            [info.byte_offset..info.byte_offset + info.byte_len];
        Ok((info, slice))
    }

    /// Dequantize a full tensor into `Vec<f32>`.
    /// Returns `(gguf_dims, data_f32)` where `gguf_dims[0]` is the contiguous inner dimension.
    pub fn load_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        let (info, raw) = self.tensor_bytes(name)?;
        let cols = info.dims[0];
        let n_rows: usize = info.dims[1..].iter().product();
        let row_bytes = info.ggml_type.row_bytes(cols)?;
        let mut out = vec![0.0f32; cols * n_rows];
        for r in 0..n_rows {
            let src = &raw[r * row_bytes..(r + 1) * row_bytes];
            let dst = &mut out[r * cols..(r + 1) * cols];
            dequant_row(info.ggml_type, src, cols, dst)?;
        }
        Ok((info.dims.clone(), out))
    }

    /// Dequantize a single row `row_idx` of a 2D (or flattened outer-dim) tensor into `out[..dims[0]]`
    /// without allocating or loading the whole tensor.
    pub fn load_tensor_row_f32(
        &self,
        name: &str,
        row_idx: usize,
        out: &mut [f32],
    ) -> Result<(), String> {
        let (info, raw) = self.tensor_bytes(name)?;
        let cols = info.dims[0];
        let n_rows: usize = info.dims[1..].iter().product();
        if row_idx >= n_rows {
            return Err(format!(
                "row_idx {} out of range {} for tensor '{}'",
                row_idx, n_rows, name
            ));
        }
        let row_bytes = info.ggml_type.row_bytes(cols)?;
        let off = row_idx * row_bytes;
        dequant_row(info.ggml_type, &raw[off..off + row_bytes], cols, out)
    }

    /// Dequantize ONE expert slice `exp_id` in `[0..num_experts)` directly from a 3D GGUF tensor
    /// `(cols, rows, num_experts)` without loading all 256 experts at once!
    ///
    /// Returns `(rows, cols, f32_data)` in row-major `[rows, cols]` order (`row * cols + col`).
    /// For Qwen4-35B-A3B:
    ///   - `ffn_gate_exps.weight`: GGUF `(2048, 512, 256)` -> `(512, 2048, vec)`
    ///   - `ffn_up_exps.weight`:   GGUF `(2048, 512, 256)` -> `(512, 2048, vec)`
    ///   - `ffn_down_exps.weight`: GGUF `(512, 2048, 256)` -> `(2048, 512, vec)`
    pub fn load_expert_slice_f32(
        &self,
        name: &str,
        exp_id: usize,
    ) -> Result<(usize, usize, Vec<f32>), String> {
        let (info, raw) = self.tensor_bytes(name)?;
        if info.dims.len() != 3 {
            return Err(format!(
                "load_expert_slice_f32 expects 3D tensor for '{}', got dims {:?}",
                name, info.dims
            ));
        }
        let cols = info.dims[0];
        let rows = info.dims[1];
        let num_experts = info.dims[2];
        if exp_id >= num_experts {
            return Err(format!(
                "expert id {} out of range {} for '{}'",
                exp_id, num_experts, name
            ));
        }
        let row_bytes = info.ggml_type.row_bytes(cols)?;
        let exp_bytes = row_bytes
            .checked_mul(rows)
            .ok_or_else(|| format!("expert byte size overflow for '{}'", name))?;
        let base = exp_id * exp_bytes;
        let exp_raw = &raw[base..base + exp_bytes];

        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let src = &exp_raw[r * row_bytes..(r + 1) * row_bytes];
            let dst = &mut out[r * cols..(r + 1) * cols];
            dequant_row(info.ggml_type, src, cols, dst)?;
        }
        Ok((rows, cols, out))
    }

    /// Return a zero-copy [`EngramPleView`] directly into the mmap'd `per_layer_token_embd.weight`
    /// (`[128, 160_003_584]`, `IQ4_NL` or `Q5_0`) for `< 200 ns` single-row lookups.
    pub fn engram_ple_view(&self) -> Result<EngramPleView<'_>, String> {
        let (info, raw) = self.tensor_bytes("per_layer_token_embd.weight")?;
        if info.dims.len() != 2 || info.dims[0] != 128 {
            return Err(format!(
                "unexpected per_layer_token_embd.weight dims {:?} (expected [128, N])",
                info.dims
            ));
        }
        let row_bytes = match info.ggml_type {
            GgmlType::IQ4_NL => 4 * 18,
            GgmlType::Q5_0 => 4 * 22,
            other => {
                return Err(format!(
                    "unexpected per_layer_token_embd.weight type {:?} (expected IQ4_NL or Q5_0)",
                    other
                ));
            }
        };
        Ok(EngramPleView {
            data: raw,
            num_rows: info.dims[1],
            row_bytes,
            ggml_type: info.ggml_type,
        })
    }

    /// Extract tokenizer vocab, token types, BPE merges, and special token IDs from GGUF KV metadata.
    pub fn extract_tokenizer(&self) -> Result<GgufTokenizerMeta, String> {
        let model = self
            .kv("tokenizer.ggml.model")
            .and_then(|v| v.as_str())
            .unwrap_or("gpt2")
            .to_string();
        let pre = self
            .kv("tokenizer.ggml.pre")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let tokens = self
            .kv("tokenizer.ggml.tokens")
            .and_then(|v| v.as_str_slice())
            .ok_or_else(|| "missing KV 'tokenizer.ggml.tokens'".to_string())?
            .to_vec();
        let token_types = self
            .kv("tokenizer.ggml.token_type")
            .and_then(|v| v.as_i32_slice())
            .map(|s| s.to_vec())
            .unwrap_or_else(|| vec![1i32; tokens.len()]);
        let merges = self
            .kv("tokenizer.ggml.merges")
            .and_then(|v| v.as_str_slice())
            .map(|s| s.to_vec())
            .unwrap_or_default();
        let bos_token_id = self
            .kv("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u32());
        let eos_token_id = self
            .kv("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u32());
        let pad_token_id = self
            .kv("tokenizer.ggml.padding_token_id")
            .and_then(|v| v.as_u32());
        let chat_template = self
            .kv("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        Ok(GgufTokenizerMeta {
            model,
            pre,
            tokens,
            token_types,
            merges,
            bos_token_id,
            eos_token_id,
            pad_token_id,
            chat_template,
        })
    }
}

/// Zero-copy view into `per_layer_token_embd.weight` (`[128, N]`, `IQ4_NL` 72 B/row or `Q5_0` 88 B/row).
#[derive(Clone, Copy)]
pub struct EngramPleView<'a> {
    data: &'a [u8],
    num_rows: usize,
    row_bytes: usize,
    ggml_type: GgmlType,
}

impl<'a> EngramPleView<'a> {
    pub const ROW_ELEMS: usize = 128;
    pub const ROW_BYTES_IQ4NL: usize = 4 * 18;
    pub const ROW_BYTES_Q5_0: usize = 4 * 22;

    #[inline]
    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    /// Submit non-blocking async `madvise(MADV_WILLNEED)` hints for a batch of PLE rows so the
    /// NVMe SSD fetches all pages concurrently (QD=16..64) while Layer 0 executes on GPU.
    #[inline]
    pub fn prefetch_rows(&self, rows: &[usize]) {
        for &row_idx in rows {
            if row_idx < self.num_rows {
                let off = row_idx * self.row_bytes;
                flact_core::safetensors::advise_slice_willneed(
                    &self.data[off..off + self.row_bytes],
                );
            }
        }
    }

    /// Zero-copy, zero-allocation single-row dequantization straight from the GGUF mmap (`< 200 ns`).
    #[inline]
    pub fn lookup_row(&self, row_idx: usize, out: &mut [f32; 128]) {
        assert!(
            row_idx < self.num_rows,
            "EngramPleView::lookup_row idx {} >= {}",
            row_idx,
            self.num_rows
        );
        let row = &self.data[row_idx * self.row_bytes..(row_idx + 1) * self.row_bytes];
        match self.ggml_type {
            GgmlType::IQ4_NL => {
                for b in 0..4 {
                    let blk = &row[b * 18..(b + 1) * 18];
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let qs = &blk[2..18];
                    let base = b * 32;
                    for j in 0..16 {
                        let byte = qs[j];
                        out[base + j] = d * (KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32);
                        out[base + 16 + j] = d * (KVALUES_IQ4NL[(byte >> 4) as usize] as f32);
                    }
                }
            }
            GgmlType::Q5_0 => {
                for b in 0..4 {
                    let blk = &row[b * 22..(b + 1) * 22];
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                    let qs = &blk[6..22];
                    let base = b * 32;
                    for j in 0..16 {
                        let x0 = ((qs[j] & 0x0F) as i32) | ((((qh >> j) << 4) & 0x10) as i32);
                        let x1 = ((qs[j] >> 4) as i32) | (((qh >> (j + 12)) & 0x10) as i32);
                        out[base + j] = d * ((x0 - 16) as f32);
                        out[base + 16 + j] = d * ((x1 - 16) as f32);
                    }
                }
            }
            other => unreachable!("EngramPleView unexpected type {:?}", other),
        }
    }
}

// ---------------------------------------------------------------------------
// Minimal GGUF v3 writer helper (used by unit tests across `gguf` & `compile`)
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod test_writer {
    use super::*;
    use std::fs::File;
    use std::io::{BufWriter, Write};

    pub struct GgufTensorSpec<'a> {
        pub name: &'a str,
        pub dims: Vec<usize>,
        pub ggml_type: GgmlType,
        pub data: Vec<u8>,
    }

    pub fn f32_to_f16(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x7F_FFFF;
        if exp == 255 {
            return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        if new_exp <= 0 {
            if new_exp < -10 {
                return sign;
            }
            let m = (mant | 0x80_0000) >> (14 - new_exp);
            return sign | (m as u16);
        }
        sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
    }

    pub fn f32_to_bf16(v: f32) -> u16 {
        (v.to_bits() >> 16) as u16
    }

    fn write_str(w: &mut Vec<u8>, s: &str) {
        w.extend_from_slice(&(s.len() as u64).to_le_bytes());
        w.extend_from_slice(s.as_bytes());
    }

    fn write_val(w: &mut Vec<u8>, v: &GgufValue) {
        match v {
            GgufValue::U8(x) => {
                w.extend_from_slice(&0u32.to_le_bytes());
                w.push(*x);
            }
            GgufValue::I8(x) => {
                w.extend_from_slice(&1u32.to_le_bytes());
                w.push(*x as u8);
            }
            GgufValue::U16(x) => {
                w.extend_from_slice(&2u32.to_le_bytes());
                w.extend_from_slice(&x.to_le_bytes());
            }
            GgufValue::I16(x) => {
                w.extend_from_slice(&3u32.to_le_bytes());
                w.extend_from_slice(&x.to_le_bytes());
            }
            GgufValue::U32(x) => {
                w.extend_from_slice(&4u32.to_le_bytes());
                w.extend_from_slice(&x.to_le_bytes());
            }
            GgufValue::I32(x) => {
                w.extend_from_slice(&5u32.to_le_bytes());
                w.extend_from_slice(&x.to_le_bytes());
            }
            GgufValue::F32(x) => {
                w.extend_from_slice(&6u32.to_le_bytes());
                w.extend_from_slice(&x.to_le_bytes());
            }
            GgufValue::Bool(x) => {
                w.extend_from_slice(&7u32.to_le_bytes());
                w.push(if *x { 1 } else { 0 });
            }
            GgufValue::Str(s) => {
                w.extend_from_slice(&8u32.to_le_bytes());
                write_str(w, s);
            }
            GgufValue::U64(x) => {
                w.extend_from_slice(&10u32.to_le_bytes());
                w.extend_from_slice(&x.to_le_bytes());
            }
            GgufValue::I64(x) => {
                w.extend_from_slice(&11u32.to_le_bytes());
                w.extend_from_slice(&x.to_le_bytes());
            }
            GgufValue::F64(x) => {
                w.extend_from_slice(&12u32.to_le_bytes());
                w.extend_from_slice(&x.to_le_bytes());
            }
            GgufValue::Array(arr) => {
                w.extend_from_slice(&9u32.to_le_bytes());
                match arr {
                    GgufArray::I32(xs) => {
                        w.extend_from_slice(&5u32.to_le_bytes());
                        w.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                        for x in xs {
                            w.extend_from_slice(&x.to_le_bytes());
                        }
                    }
                    GgufArray::U32(xs) => {
                        w.extend_from_slice(&4u32.to_le_bytes());
                        w.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                        for x in xs {
                            w.extend_from_slice(&x.to_le_bytes());
                        }
                    }
                    GgufArray::U64(xs) => {
                        w.extend_from_slice(&10u32.to_le_bytes());
                        w.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                        for x in xs {
                            w.extend_from_slice(&x.to_le_bytes());
                        }
                    }
                    GgufArray::Bool(xs) => {
                        w.extend_from_slice(&7u32.to_le_bytes());
                        w.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                        for &x in xs {
                            w.push(if x { 1 } else { 0 });
                        }
                    }
                    GgufArray::Str(xs) => {
                        w.extend_from_slice(&8u32.to_le_bytes());
                        w.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                        for s in xs {
                            write_str(w, s);
                        }
                    }
                    _ => panic!("unsupported array type in test_writer"),
                }
            }
        }
    }

    pub fn write_gguf_file(
        path: &Path,
        alignment: usize,
        kvs: &[(&str, GgufValue)],
        tensors: &[GgufTensorSpec<'_>],
    ) {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(&GGUF_MAGIC);
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());

        for (k, v) in kvs {
            write_str(&mut hdr, k);
            write_val(&mut hdr, v);
        }

        let mut rel_off = 0usize;
        let mut offs = Vec::with_capacity(tensors.len());
        for t in tensors {
            assert_eq!(
                t.data.len(),
                t.ggml_type.tensor_bytes(&t.dims).unwrap(),
                "test tensor '{}' payload length mismatch",
                t.name
            );
            offs.push(rel_off);
            write_str(&mut hdr, t.name);
            hdr.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                hdr.extend_from_slice(&(d as u64).to_le_bytes());
            }
            hdr.extend_from_slice(&(t.ggml_type as u32).to_le_bytes());
            hdr.extend_from_slice(&(rel_off as u64).to_le_bytes());
            rel_off = (rel_off + t.data.len() + alignment - 1) & !(alignment - 1);
        }

        let data_base = (hdr.len() + alignment - 1) & !(alignment - 1);
        hdr.resize(data_base, 0u8);

        let f = File::create(path).unwrap();
        let mut bw = BufWriter::new(f);
        bw.write_all(&hdr).unwrap();
        let mut cur = 0usize;
        for (t, &off) in tensors.iter().zip(offs.iter()) {
            if off > cur {
                bw.write_all(&vec![0u8; off - cur]).unwrap();
                cur = off;
            }
            bw.write_all(&t.data).unwrap();
            cur += t.data.len();
        }
        bw.flush().unwrap();
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::test_writer::{f32_to_bf16, f32_to_f16, write_gguf_file, GgufTensorSpec};
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_path(tag: &str) -> std::path::PathBuf {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("flact_qwen4_gguf_{tag}_{}_{ns}.gguf", std::process::id()))
    }

    fn assert_close(a: &[f32], b: &[f32], tol: f32, label: &str) {
        assert_eq!(a.len(), b.len(), "{label}: len mismatch");
        for i in 0..a.len() {
            let diff = (a[i] - b[i]).abs();
            assert!(
                diff <= tol,
                "{label}[{i}]: got {} expected {} (diff {diff} > {tol})",
                a[i],
                b[i]
            );
        }
    }

    #[test]
    fn test_all_ggml_dequantizers() {
        // 1. F32
        {
            let expected = [0.0f32, -1.5, 3.25, 1e-6, -42.125];
            let mut raw = Vec::new();
            for &v in &expected {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            let mut out = vec![0.0f32; expected.len()];
            dequant_row(GgmlType::F32, &raw, expected.len(), &mut out).unwrap();
            assert_close(&out, &expected, 0.0, "F32");
        }

        // 2. F16 (normals, subnormals, signed zero, negative)
        {
            let bits: [u16; 6] = [
                0x0000, // +0.0
                0x8000, // -0.0
                0x3C00, // 1.0
                0xC000, // -2.0
                0x0001, // smallest subnormal = 2^-24
                0x3555, // ~0.33325195
            ];
            let expected: [f32; 6] = [
                0.0,
                -0.0,
                1.0,
                -2.0,
                2.0f32.powi(-24),
                (1.0 + 0x155 as f32 / 1024.0) * 2.0f32.powi(-2),
            ];
            let mut raw = Vec::new();
            for &h in &bits {
                raw.extend_from_slice(&h.to_le_bytes());
            }
            let mut out = vec![0.0f32; 6];
            dequant_row(GgmlType::F16, &raw, 6, &mut out).unwrap();
            assert_eq!(out[0].to_bits(), 0x0000_0000);
            assert_eq!(out[1].to_bits(), 0x8000_0000);
            assert_close(&out, &expected, 0.0, "F16");
        }

        // 3. BF16
        {
            let expected = [0.0f32, 1.0, -3.5, 128.0, -0.125];
            let mut raw = Vec::new();
            for &v in &expected {
                raw.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            let mut out = vec![0.0f32; expected.len()];
            dequant_row(GgmlType::BF16, &raw, expected.len(), &mut out).unwrap();
            assert_close(&out, &expected, 0.0, "BF16");
        }

        // 4. Q8_0 (32 elems, 34 B)
        {
            let d = 0.25f32;
            let mut blk = vec![0u8; 34];
            blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
            let mut expected = vec![0.0f32; 32];
            for j in 0..32 {
                let q = (j as i8) * 3 - 48;
                blk[2 + j] = q as u8;
                expected[j] = (q as f32) * d;
            }
            let mut out = vec![0.0f32; 32];
            dequant_row(GgmlType::Q8_0, &blk, 32, &mut out).unwrap();
            assert_close(&out, &expected, 1e-6, "Q8_0");
        }

        // 5. Q4_K (256 elems, 144 B) — verify all 8 sub-blocks including high-bit scale packing (j=4..7)!
        {
            let d = 0.5f32;
            let dmin = 0.125f32;
            let sc_vals: [u8; 8] = [5, 17, 33, 62, 41, 19, 55, 7];
            let m_vals: [u8; 8] = [3, 12, 28, 45, 51, 9, 37, 61];
            let mut scales = [0u8; 12];
            for j in 0..4 {
                scales[j] = (sc_vals[j] & 63) | ((sc_vals[j + 4] >> 4) << 6);
                scales[j + 4] = (m_vals[j] & 63) | ((m_vals[j + 4] >> 4) << 6);
                scales[j + 8] = (sc_vals[j + 4] & 0x0F) | ((m_vals[j + 4] & 0x0F) << 4);
            }
            let mut blk = vec![0u8; 144];
            blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
            blk[2..4].copy_from_slice(&f32_to_f16(dmin).to_le_bytes());
            blk[4..16].copy_from_slice(&scales);

            let mut expected = vec![0.0f32; 256];
            for g in 0..4 {
                let d1 = d * (sc_vals[2 * g] as f32);
                let min1 = dmin * (m_vals[2 * g] as f32);
                let d2 = d * (sc_vals[2 * g + 1] as f32);
                let min2 = dmin * (m_vals[2 * g + 1] as f32);
                for l in 0..32 {
                    let lo = ((g * 7 + l) & 0x0F) as u8;
                    let hi = ((g * 11 + l * 3 + 5) & 0x0F) as u8;
                    blk[16 + g * 32 + l] = lo | (hi << 4);
                    expected[g * 64 + l] = d1 * (lo as f32) - min1;
                    expected[g * 64 + 32 + l] = d2 * (hi as f32) - min2;
                }
            }
            let mut out = vec![0.0f32; 256];
            dequant_row(GgmlType::Q4_K, &blk, 256, &mut out).unwrap();
            assert_close(&out, &expected, 1e-6, "Q4_K");
        }

        // 6. Q5_K (256 elems, 176 B) — verify 5th bit `qh` across all 8 sub-blocks (bits 0..7)!
        {
            let d = 0.25f32;
            let dmin = 0.5f32;
            let sc_vals: [u8; 8] = [10, 21, 35, 49, 63, 14, 27, 42];
            let m_vals: [u8; 8] = [2, 18, 31, 40, 11, 53, 22, 60];
            let mut scales = [0u8; 12];
            for j in 0..4 {
                scales[j] = (sc_vals[j] & 63) | ((sc_vals[j + 4] >> 4) << 6);
                scales[j + 4] = (m_vals[j] & 63) | ((m_vals[j + 4] >> 4) << 6);
                scales[j + 8] = (sc_vals[j + 4] & 0x0F) | ((m_vals[j + 4] & 0x0F) << 4);
            }
            let mut blk = vec![0u8; 176];
            blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
            blk[2..4].copy_from_slice(&f32_to_f16(dmin).to_le_bytes());
            blk[4..16].copy_from_slice(&scales);

            let mut expected = vec![0.0f32; 256];
            for g in 0..4 {
                let d1 = d * (sc_vals[2 * g] as f32);
                let min1 = dmin * (m_vals[2 * g] as f32);
                let d2 = d * (sc_vals[2 * g + 1] as f32);
                let min2 = dmin * (m_vals[2 * g + 1] as f32);
                let u1 = 1u8 << (2 * g);
                let u2 = 2u8 << (2 * g);
                for l in 0..32 {
                    let q5_lo = ((g * 13 + l * 5) % 32) as u8;
                    let q5_hi = ((g * 9 + l * 7 + 3) % 32) as u8;
                    blk[48 + g * 32 + l] = (q5_lo & 0x0F) | ((q5_hi & 0x0F) << 4);
                    if q5_lo >= 16 {
                        blk[16 + l] |= u1;
                    }
                    if q5_hi >= 16 {
                        blk[16 + l] |= u2;
                    }
                    expected[g * 64 + l] = d1 * (q5_lo as f32) - min1;
                    expected[g * 64 + 32 + l] = d2 * (q5_hi as f32) - min2;
                }
            }
            let mut out = vec![0.0f32; 256];
            dequant_row(GgmlType::Q5_K, &blk, 256, &mut out).unwrap();
            assert_close(&out, &expected, 1e-6, "Q5_K");
        }

        // 7. Q6_K (256 elems, 210 B) — verify signed i8 scales and 6-bit ql/qh interleave!
        {
            let d = 0.0625f32;
            let sc_vals: [i8; 16] = [
                -15, 12, -7, 31, 4, -22, 19, -1, 8, -30, 11, -5, 25, -13, 6, -18,
            ];
            let mut blk = vec![0u8; 210];
            for i in 0..16 {
                blk[192 + i] = sc_vals[i] as u8;
            }
            blk[208..210].copy_from_slice(&f32_to_f16(d).to_le_bytes());

            let mut expected = vec![0.0f32; 256];
            for half in 0..2 {
                let ql_off = half * 64;
                let qh_off = 128 + half * 32;
                let sc_base = half * 8;
                let y_base = half * 128;
                for l in 0..32 {
                    let is = l / 16;
                    let v1 = ((half * 17 + l * 3 + 1) % 64) as u8;
                    let v2 = ((half * 19 + l * 5 + 7) % 64) as u8;
                    let v3 = ((half * 23 + l * 7 + 13) % 64) as u8;
                    let v4 = ((half * 29 + l * 11 + 19) % 64) as u8;

                    blk[ql_off + l] = (v1 & 0x0F) | ((v3 & 0x0F) << 4);
                    blk[ql_off + 32 + l] = (v2 & 0x0F) | ((v4 & 0x0F) << 4);
                    blk[qh_off + l] = ((v1 >> 4) & 3)
                        | (((v2 >> 4) & 3) << 2)
                        | (((v3 >> 4) & 3) << 4)
                        | (((v4 >> 4) & 3) << 6);

                    expected[y_base + l] = d * (sc_vals[sc_base + is] as f32) * ((v1 as i32 - 32) as f32);
                    expected[y_base + 32 + l] =
                        d * (sc_vals[sc_base + is + 2] as f32) * ((v2 as i32 - 32) as f32);
                    expected[y_base + 64 + l] =
                        d * (sc_vals[sc_base + is + 4] as f32) * ((v3 as i32 - 32) as f32);
                    expected[y_base + 96 + l] =
                        d * (sc_vals[sc_base + is + 6] as f32) * ((v4 as i32 - 32) as f32);
                }
            }
            let mut out = vec![0.0f32; 256];
            dequant_row(GgmlType::Q6_K, &blk, 256, &mut out).unwrap();
            assert_close(&out, &expected, 1e-6, "Q6_K");
        }

        // 8. IQ4_NL (32 elems, 18 B) — verify KVALUES_IQ4NL low-half [0..16] & high-half [16..32]!
        {
            let d = 0.03125f32;
            let mut blk = vec![0u8; 18];
            blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
            let mut expected = vec![0.0f32; 32];
            for j in 0..16 {
                let lo = j as u8;
                let hi = (15 - j) as u8;
                blk[2 + j] = lo | (hi << 4);
                expected[j] = d * (KVALUES_IQ4NL[lo as usize] as f32);
                expected[16 + j] = d * (KVALUES_IQ4NL[hi as usize] as f32);
            }
            let mut out = vec![0.0f32; 32];
            dequant_row(GgmlType::IQ4_NL, &blk, 32, &mut out).unwrap();
            assert_close(&out, &expected, 1e-6, "IQ4_NL");
        }

        // 9. IQ4_XS (256 elems, 136 B) — verify 6-bit sub-block scales (scales_l + scales_h) & KVALUES_IQ4NL!
        {
            let d = 0.015625f32;
            let ls_vals: [u8; 8] = [0, 15, 31, 32, 33, 47, 58, 63]; // signed ls-32 spans [-32, +31]
            let mut scales_h: u16 = 0;
            let mut scales_l = [0u8; 4];
            for ib in 0..8 {
                let ls = ls_vals[ib];
                scales_l[ib / 2] |= (ls & 0x0F) << (4 * (ib % 2));
                scales_h |= (((ls >> 4) & 3) as u16) << (2 * ib);
            }
            let mut blk = vec![0u8; 136];
            blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
            blk[2..4].copy_from_slice(&scales_h.to_le_bytes());
            blk[4..8].copy_from_slice(&scales_l);

            let mut expected = vec![0.0f32; 256];
            for ib in 0..8 {
                let dl = d * ((ls_vals[ib] as i32 - 32) as f32);
                for j in 0..16 {
                    let lo = ((ib * 3 + j) & 0x0F) as u8;
                    let hi = ((ib * 5 + j * 2 + 1) & 0x0F) as u8;
                    blk[8 + ib * 16 + j] = lo | (hi << 4);
                    expected[ib * 32 + j] = dl * (KVALUES_IQ4NL[lo as usize] as f32);
                    expected[ib * 32 + 16 + j] = dl * (KVALUES_IQ4NL[hi as usize] as f32);
                }
            }
            let mut out = vec![0.0f32; 256];
            dequant_row(GgmlType::IQ4_XS, &blk, 256, &mut out).unwrap();
            assert_close(&out, &expected, 1e-6, "IQ4_XS");
        }
    }

    #[test]
    fn test_split_gguf_engram_and_expert_slice() {
        let p1 = tmp_path("shard1");
        let p2 = tmp_path("shard2");

        // Build a tiny 3D Q8_0 expert tensor: GGUF dims = (32, 4, 3) -> 3 experts of [4 rows, 32 cols]
        let mut exp_data = Vec::new();
        for e in 0..3usize {
            for r in 0..4usize {
                let d = 0.5f32;
                exp_data.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                for c in 0..32usize {
                    let q = ((e * 10 + r * 3 + c) as i32 - 40) as i8;
                    exp_data.push(q as u8);
                }
            }
        }

        // Build a 10-row IQ4_NL Engram table: dims = (128, 10) -> 720 bytes
        let mut ple_data = Vec::new();
        for row in 0..10usize {
            for blk in 0..4usize {
                let d = 0.25f32;
                ple_data.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                for j in 0..16usize {
                    let lo = ((row + blk + j) & 0x0F) as u8;
                    let hi = ((row * 3 + blk + j) & 0x0F) as u8;
                    ple_data.push(lo | (hi << 4));
                }
            }
        }

        write_gguf_file(
            &p1,
            64,
            &[
                ("general.alignment", GgufValue::U32(64)),
                ("general.architecture", GgufValue::Str("qwen4exp".into())),
                ("tokenizer.ggml.model", GgufValue::Str("gpt2".into())),
                ("tokenizer.ggml.eos_token_id", GgufValue::U32(2)),
                (
                    "tokenizer.ggml.tokens",
                    GgufValue::Array(GgufArray::Str(vec![
                        "a".into(),
                        "b".into(),
                        "<|im_end|>".into(),
                    ])),
                ),
                (
                    "tokenizer.ggml.token_type",
                    GgufValue::Array(GgufArray::I32(vec![1, 1, 3])),
                ),
            ],
            &[GgufTensorSpec {
                name: "blk.0.ffn_gate_exps.weight",
                dims: vec![32, 4, 3],
                ggml_type: GgmlType::Q8_0,
                data: exp_data,
            }],
        );
        write_gguf_file(
            &p2,
            32,
            &[("split.no", GgufValue::U32(1))],
            &[GgufTensorSpec {
                name: "per_layer_token_embd.weight",
                dims: vec![128, 10],
                ggml_type: GgmlType::IQ4_NL,
                data: ple_data,
            }],
        );

        let gguf = SplitGguf::open(&[p1.as_path(), p2.as_path()]).unwrap();
        assert_eq!(gguf.num_shards(), 2);
        assert_eq!(gguf.shard_alignment(0), 64);
        assert_eq!(gguf.shard_alignment(1), 32);
        assert_eq!(
            gguf.kv("general.architecture").and_then(|v| v.as_str()),
            Some("qwen4exp")
        );

        // Verify tokenizer extraction
        let tok = gguf.extract_tokenizer().unwrap();
        assert_eq!(tok.tokens.len(), 3);
        assert_eq!(tok.eos_token_id, Some(2));
        assert_eq!(tok.token_types, vec![1, 1, 3]);

        // Verify single-expert slice load for expert 2
        let (rows, cols, slice) = gguf
            .load_expert_slice_f32("blk.0.ffn_gate_exps.weight", 2)
            .unwrap();
        assert_eq!((rows, cols), (4, 32));
        for r in 0..4 {
            for c in 0..32 {
                let q = ((2 * 10 + r * 3 + c) as i32 - 40) as i8;
                assert_eq!(slice[r * 32 + c], (q as f32) * 0.5);
            }
        }

        // Verify zero-copy EngramPleView::lookup_row for row 7
        let ple = gguf.engram_ple_view().unwrap();
        assert_eq!(ple.num_rows(), 10);
        let mut row7 = [0.0f32; 128];
        ple.lookup_row(7, &mut row7);
        for blk in 0..4 {
            for j in 0..16 {
                let lo = ((7 + blk + j) & 0x0F) as usize;
                let hi = ((7 * 3 + blk + j) & 0x0F) as usize;
                assert_eq!(row7[blk * 32 + j], 0.25 * (KVALUES_IQ4NL[lo] as f32));
                assert_eq!(row7[blk * 32 + 16 + j], 0.25 * (KVALUES_IQ4NL[hi] as f32));
            }
        }

        let _ = std::fs::remove_file(&p1);
        let _ = std::fs::remove_file(&p2);
    }

    #[test]
    fn test_q5_0_dequant_and_engram_view() {
        // Simple block: d=1.0, qh lower 16 bits set -> first 16 elems = 0, next 16 = -16.
        let mut simple = Vec::new();
        simple.extend_from_slice(&f32_to_f16(1.0).to_le_bytes());
        simple.extend_from_slice(&0x0000_FFFFu32.to_le_bytes());
        simple.extend_from_slice(&[0u8; 16]);
        let mut out = [0.0f32; 32];
        dequant_row(GgmlType::Q5_0, &simple, 32, &mut out).unwrap();
        for j in 0..16 {
            assert_eq!(out[j], 0.0);
            assert_eq!(out[j + 16], -16.0);
        }

        // Full 128-element Q5_0 row (4 blocks) through both dequant_row and EngramPleView.
        let mut row_bytes = Vec::new();
        for b in 0..4usize {
            row_bytes.extend_from_slice(&f32_to_f16(0.25).to_le_bytes());
            let qh: u32 = 0xA5C3_5A3C ^ ((b as u32) * 0x1111_1111);
            row_bytes.extend_from_slice(&qh.to_le_bytes());
            for j in 0..16usize {
                let lo = ((b * 5 + j * 7 + 3) & 0x0F) as u8;
                let hi = ((b * 11 + j * 3 + 5) & 0x0F) as u8;
                row_bytes.push(lo | (hi << 4));
            }
        }
        assert_eq!(row_bytes.len(), EngramPleView::ROW_BYTES_Q5_0);
        let mut expected = [0.0f32; 128];
        dequant_row(GgmlType::Q5_0, &row_bytes, 128, &mut expected).unwrap();
        let view = EngramPleView {
            data: &row_bytes,
            num_rows: 1,
            row_bytes: EngramPleView::ROW_BYTES_Q5_0,
            ggml_type: GgmlType::Q5_0,
        };
        let mut actual = [0.0f32; 128];
        view.lookup_row(0, &mut actual);
        assert_close(&actual, &expected, 0.0, "Q5_0 EngramPleView");
    }
}
