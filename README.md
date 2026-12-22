<p align="center">
  <img src="docs/hero.webp" alt="FLACT: Zero-Dependency Rust, CUDA, and AVX-VNNI MoE Inference Engine" width="100%"/>
</p>

<p align="center">
  <a href="https://github.com/fashffffffff/flact/releases/tag/v0.1.0"><img src="https://img.shields.io/badge/Release-v0.1.0%20binaries-f04a1d?style=flat-square" alt="Release v0.1.0"/></a>
  <a href="https://github.com/fashffffffff/flact/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/fashffffffff/flact/ci.yml?branch=main&style=flat-square&label=CI&color=111315" alt="CI status"/></a>
  <img src="https://img.shields.io/badge/Rust-std%20only%20(0%20crates)-111315?style=flat-square&logo=rust&logoColor=white" alt="Rust std only"/>
  <img src="https://img.shields.io/badge/CUDA-SM%208.0%2B%20%2B%20AVX--VNNI-3a4046?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA + AVX-VNNI"/>
  <img src="https://img.shields.io/badge/License-MIT-525860?style=flat-square" alt="MIT License"/>
</p>

**FLACT** is a from-scratch inference engine and weight compiler for sparse Mixture-of-Experts (MoE) language models built for 8 GB consumer GPUs. It runs **Qwen4-35B-A3B** at **106-117.5 tok/s** across a full **128K context window** (`2.6x-3.8x` faster than standard CPU-offload runtimes on the same laptop) and mounts **GLM-5.3-Flash (320B)** on **8 GB VRAM + 32 GB RAM + NVMe** with **0 B OS swap**.

Everything in the workspace compiles with Rust 2021 `std` alone (zero third-party crates in [`Cargo.lock`](Cargo.lock)), raw CUDA C++ kernels (SM 8.0+), and hand-written x86_64 VEX `AVX-VNNI` (`vpdpbusd`) kernels with scalar fallback: GGUF and Safetensors loaders, BPE tokenizers, quantization codecs, KV cache, CUDA Graphs, native Multi-Token Prediction (MTP) speculative decoding, an OpenAI HTTP/SSE server (`tools`/`tool_calls`, `reasoning_content`, prefix cache), and a Linux thermal watchdog.

---

## Choose Your Edition & Download

Different model sizes hit different hardware walls. FLACT splits into separate editions so you install only what fits your model, without dragging 320B NVMe streaming into a 35B daily driver or Qwen4 specifics into a 320B runtime.

<p align="center">
  <img src="docs/editions.svg" alt="Choose your FLACT edition: flact-qwen4, flact-3tier, or flact-core + flact-guard" width="100%"/>
</p>

| Edition | Target Models & Hardware | Included Binaries | Guide |
|---|---|---|---|
| **`qwen4`** *(recommended)* | 30B-40B MoE fitting in `VRAM + RAM` (`Qwen4-35B-A3B`, `Heretic-v3`, 128K ctx, zero NVMe streaming) | `flact-qwen4`, `flact-qwen4-compile`, `flact-qwen4-bench`, `flact-guard` | [docs/QWEN4.md](docs/QWEN4.md) |
| **`3tier`** | 100B-320B+ MoE larger than RAM (`GLM-5.3-Flash` 320B over `VRAM \|\| DDR5 \|\| NVMe O_DIRECT`, `0 B` swap) | `flact-run`, `flact-compile`, `flact-pack-sign1`, `flact-guard`, `stream_compile_glm53.py` | [docs/GLM53_3TIER.md](docs/GLM53_3TIER.md) |
| **`guard`** | Any Linux ML setup needing CPU/GPU/NVMe thermal protection (no CUDA toolkit required) | `flact-guard` (`440 KB`) | [docs/EXTENDING.md](docs/EXTENDING.md) |
| **`full`** | All editions combined | All binaries + scripts above | [ARCHITECTURE.md](ARCHITECTURE.md) |

### One-Line Install (Auto GPU SM Detection)

The installer detects your GPU compute capability (`sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_120`), downloads the SHA256-verified prebuilt tarball from [Releases `v0.1.0`](https://github.com/fashffffffff/flact/releases/tag/v0.1.0) when your Linux system matches (`sm_89`, CUDA 13, glibc 2.44+), or compiles **only your selected edition** from source for your exact GPU and CUDA toolkit:

```bash
# Daily driver: Qwen4-35B-A3B / Heretic-v3 (128K, OpenAI server)
curl -fsSL https://raw.githubusercontent.com/fashffffffff/flact/main/scripts/install.sh | bash -s -- --edition qwen4

# 320B 3-tier NVMe runtime: GLM-5.3-Flash (0 B swap)
curl -fsSL https://raw.githubusercontent.com/fashffffffff/flact/main/scripts/install.sh | bash -s -- --edition 3tier

# Standalone Linux thermal watchdog only (no CUDA)
curl -fsSL https://raw.githubusercontent.com/fashffffffff/flact/main/scripts/install.sh | bash -s -- --edition guard

# Preview what the installer will do on your machine first
curl -fsSL https://raw.githubusercontent.com/fashffffffff/flact/main/scripts/install.sh | bash -s -- --edition qwen4 --dry-run
```

Prefer manual archives? Download prebuilt tarballs and `SHA256SUMS.txt` directly from the **[v0.1.0 GitHub Release](https://github.com/fashffffffff/flact/releases/tag/v0.1.0)**, or build a single edition from a local clone with `make qwen4`, `make 3tier`, `make guard`, or `make full`.

---

## Why This Breaks the Usual 8 GB Ceiling

A 35B MoE model with 3B active parameters in 4-bit quantization reads roughly `1.5-1.6 GB` of weights per generated token. On an 8 GB laptop GPU, standard CPU-offload runtimes push routed experts into host DDR5-5200 (`55.5 GB/s` sustained), hard-capping decode at roughly `30-42 tok/s` once a 128K context window is allocated.

FLACT crosses `117 tok/s` on that exact same 45W laptop by combining four mechanisms:

1. **Contiguous Hot-Expert VRAM Slab + `K8V4` 128K KV Cache:** Quantizing the KV cache (`K8V4`) frees enough VRAM on an 8 GB card to keep the full backbone, attention, shared experts, and hot routed experts resident in `218.6 GB/s` GDDR6 (`51-79%` real hit rate on `Qwen4`).
2. **Zero PCIe Weight Transfers:** Cold experts stay in host DDR5 and execute directly on CPU `AVX-VNNI` (`55.5-71 GB/s`) in parallel with GPU hot/shared experts, avoiding the `12.7 GB/s` PCIe H2D bottleneck. Only kilobyte-sized activation vectors cross PCIe.
3. **One Bit-Exact Zero-LUT Codec Across GPU and CPU:** All tiers (`Q4`, `Q3`, `Q2`, optional `Sign1`) share one 4096-byte-aligned nibble layout and one per-layer Randomized Walsh-Hadamard Transform (RWHT) seed. CUDA unpacks via `__byte_perm` + `__dp4a` with zero shared-memory LUTs, and x86_64 unpacks via `vpshufb` + VEX `vpdpbusd` with zero L1 LUTs (`Cos = 0.9999995`).
4. **Native Batched MTP Speculative Decoding with `O(1)` Recurrent Rollback:** Native MTP heads (`L40` on Qwen4, `L45` on GLM-5.3) produce `2.5-3.4` accepted tokens per forward pass, amortizing cold DDR5 reads across batched verification. Recurrent Gated DeltaNet / KDA layers run in WY form so rejected draft tokens roll back in `O(1)` without cloning state matrices (`max_state_diff = 9.31e-10`).

---

## Measured Benchmarks

All numbers below were measured on one consumer laptop:
**MSI Cyborg 15 A13VF** (`RTX 4060 Laptop 8 GB GDDR6 / 45W TGP / 218.6 GB/s`, `Intel Core i7-13620H 6P+4E AVX-VNNI`, `32 GB DDR5-5200`, `Samsung PM9C1a PCIe 4.0 x4 NVMe`, `Arch Linux`).

<p align="center">
  <img src="docs/benchmarks.svg" alt="FLACT measured decode and prefill benchmarks on RTX 4060 Laptop 8 GB" width="100%"/>
</p>

### 1. Qwen4-35B-A3B (`flact-qwen4`, 40L + L40 MTP, 128K context)

All 35B weights fit inside 8 GB VRAM + 32 GB RAM (`17 GB` compiled `.fqbb` + `.fqe`, zero NVMe streaming, zero dropped experts). Tested on both regular `Qwen4-35B-A3B` and `Qwen4-35B-A3B-Uncensored` (`Heretic-v3`) in live multi-step coding sessions via the built-in OpenAI `--serve` endpoint.

| Workload (same laptop, 128K window) | Prefill | Decode | Notes / Verification |
|---|---:|---:|---|
| Prior CPU-offload baseline (`llama.cpp` / `Strata`, 13K-16K ctx) | ~600-1,200 tok/s | `29.4-42.0 tok/s` | Same `UD-IQ4_XS` model, measured across multi-turn agent logs (`29.4` avg over 146 steps) |
| **FLACT** warm Rust LRU prompt (`384` tok) | `192.2 tok/s` | **`117.5 tok/s`** | Exact match (`2.47 tok/step` MTP) |
| **FLACT** live 3-step agent run (`13.2K-14.8K` ctx) | **`1,472.9 tok/s`** | **`110.5-117.3 tok/s`** | `98.6-99.7%` KV prefix reuse, `2.91-3.37 tok/step` MTP, `51-79%` VRAM hit |
| **FLACT** live single-shot code gen (`13.2K` in, `3,564` out) | `647.3 tok/s` | **`106.1 tok/s`** | `3.02 tok/step` MTP (`2385/3255` drafts accepted) |
| **FLACT** 16K Needle-in-a-Haystack | **`1,452.4 tok/s`** | **`109.5 tok/s`** | `EXACT` |
| **FLACT** 32K Needle-in-a-Haystack | `1,273.9 tok/s` | **`94.5 tok/s`** | `EXACT` |
| **FLACT** 64K Needle-in-a-Haystack | `1,015.5 tok/s` | **`83.4 tok/s`** | `EXACT` |
| **FLACT** 118K Needle-in-a-Haystack | `740.0 tok/s` | **`49.0 tok/s`** | `EXACT` |

### 2. GLM-5.3-Flash 320B (`flact-run`, 45L + L45 MTP, 8 GB VRAM + 32 GB RAM + NVMe)

`flact-run` mounts the full 45-layer 320B MoE + Layer 45 MTP (`90.55 GB` compiled `.flact2` + `.flact1`) in `~45.5 s`, packing `498` `VramQ2` experts into a contiguous `3.00 GiB` VRAM slab (`280 MiB` free headroom) and `86` `RamQ2` experts per layer in `22.97 GiB` RAM with **`0 B` OS swap**.

| Mode (`max_ctx = 2048`) | Decode Speed | NVMe / CPU Split | Quality Notes |
|---|---:|---|---|
| Default hybrid (`B=4`, `Pure-Q2` VRAM+RAM + `Sign1` cold SSD tail, CAP `B=1`) | **`10.4-13.4 tok/s`** (`11.8` mean, `14.7` peak) | `60-97 ms` NVMe, `36-45 ms` CPU | Passes 4/5 coding/reasoning prompts cleanly; strict safe-Rust `RingBuffer<T>` still loops under hybrid tail approximation |
| Strict `--exact` (`Pure-Q2` Top-8, zero dropped experts, zero `Sign1`) | **`2.9 tok/s`** | `531 ms` NVMe, `80 ms` CPU | Full coherent safe-Rust `RingBuffer<T>` (`[const { None }; N]`, `Result<(), T>`, passing tests) |

---

## Architecture

<p align="center">
  <img src="docs/architecture.webp" alt="FLACT 3-Tier Zero-PCIe-Weight-Transfer Architecture" width="100%"/>
</p>

Deep format specifications, kernel timings (`mHC Sinkhorn-20`, `WY KDA`, `Absorbed MLA`), and quantization cosine tables live in [ARCHITECTURE.md](ARCHITECTURE.md). Porting instructions for new MoE families live in [docs/EXTENDING.md](docs/EXTENDING.md).

### Workspace Map (`0` external crates)

| Crate | Language | Scope |
|---|---|---|
| [`crates/flact-core`](crates/flact-core) | Rust | `.flact2` (`FLCT0002`) zero-copy container, Zero-LUT Progressive `2+1 bit` (`Q2`/`Q3`) and `Q4` Lloyd-Max codecs, normalized RWHT, multi-shard Safetensors FP8 loader |
| [`crates/flact-qwen4`](crates/flact-qwen4) | ~24K Rust + 14.7K CUDA | End-to-end `Qwen4-35B-A3B` (`qwen4exp`) GGUF compiler (`.fqbb`/`.fqe`), CUDA Graph + cuBLAS prefill + AVX-VNNI cold-RAM runtime, L1 Engram PLE, L40 native MTP, `K8V4`/`Q8`/`Q4`/`BF16` KV cache up to 128K, interactive CLI + OpenAI HTTP/SSE server (`--serve`) |
| [`crates/flact-compile`](crates/flact-compile) + [`crates/flact-engine`](crates/flact-engine) | ~55K Rust + 13.9K CUDA | Streaming compiler and 3-tier runtime (`VRAM \|\| DDR5 \|\| NVMe O_DIRECT`) for `GLM-5.3-Flash` 320B (`Glm5Next`): 4-stream `mHC Sinkhorn-20`, `WY` KDA, NoPE Sparse MLA, L45 MTP, `flact-run` CLI |
| [`crates/flact-guard`](crates/flact-guard) | Rust | Standalone Linux thermal and power watchdog (`coretemp`, `nvme`, `nvidia-smi` -> warn / `SIGSTOP` / `SIGCONT` / stop) |
| [`crates/flact-autotune`](crates/flact-autotune), [`flact-bench`](crates/flact-bench), [`flact-probe`](crates/flact-probe) | Rust | Hardware bandwidth calibrator, VEX `AVX-VNNI` + CUDA SM 8.9 microbenchmarks, quantization geometry probes (excluded from default Cargo workspace members) |
| [`scripts/`](scripts) | Bash + Python | Edition installer (`install.sh`), 62-shard streaming compiler (`stream_compile_glm53.py`), benchmark suites |

Total verified codebase: **92,731 lines of Rust**, **28,628 lines of CUDA C++**, **2,072 lines of Python**, **0 third-party Rust dependencies**.

---

## Hardware Ceilings & Honest Limits

Keeping the tradeoffs explicit:

- **35B vs 320B on an 8 GB laptop:** `flact-qwen4` (35B MoE) is the daily-driver engine in this repo. All weights stay in VRAM + DDR5, prefill hits `1,473 tok/s`, and 128K coding sessions feel fast. `flact-run` (320B MoE) proves that a 320B model can mount and generate coherently with `0 B` swap on one 8 GB laptop, while hitting three hard hardware walls:
  1. Prefill must read cold experts across all 42 MoE layers over a single `~3 GB/s` NVMe link (`7-16 s` for `30-60` tokens), so multi-thousand-token prompts take minutes and push an uncooled laptop NVMe past `85°C`.
  2. Long `64K-128K` contexts consume `~2.2 GiB` of VRAM for MLA latent KV and indexer caches, evicting `~350` of the `498` `VramQ2` experts back to RAM/NVMe (`~6-9 tok/s`).
  3. 1-bit cold-tail approximation (`Sign1`) reaches `10.4-13.4 tok/s`, while strict `--exact` (`Pure-Q2` Top-8) drops to `2.9 tok/s`.
- **Architecture scope:** `flact-core` codecs and `.flact2` containers are model-agnostic (`hidden % 128 == 0`), while the full forward graphs (`qwen4exp` and `Glm5Next`) are written per model family.
- **CPU SIMD:** the Qwen4 cold path supports `evex256` (AVX2 + FMA + AVX512F/VL/VNNI), `vex256` (AVX2 + FMA + AVX-VNNI), and scalar; `auto` prefers `evex256 -> vex256 -> scalar`. An explicit `evex512` path (AVX2 + FMA + AVX512F/BW/VNNI, ZMM dot/down/Stage 3) is available via `FLACT_CPU_BACKEND=evex512` or the Rust API and is never auto-selected. CPUs without either VNNI family fall back to scalar.

---

## Building from Source

### Requirements

- **OS:** Linux x86_64 for full CUDA + `O_DIRECT` + `AVX-VNNI` acceleration (macOS builds core and host CPU targets; Windows is unsupported).
- **Toolchain:** Rust `1.80+` (2021 edition), NVIDIA CUDA Toolkit (`nvcc`, `cudart`, `cublas`, SM 8.0+ / RTX 30xx, 40xx, 50xx). Set `CUDA_HOME` if outside `/usr/local/cuda` or `/opt/cuda`, and `FLACT_CUDA_ARCH` (for example `sm_86`, `sm_89`, `sm_90`, `sm_120`; default `sm_89`).
- **Optional:** Python `3.10+` for `scripts/stream_compile_glm53.py` (`urllib3` only needed for live downloads).

### Build & Test Commands

```bash
git clone https://github.com/fashffffffff/flact.git
cd flact

# Build only the edition you want (override GPU arch if needed):
FLACT_CUDA_ARCH=sm_89 make qwen4      # Qwen4-35B RAM+VRAM runtime + compiler + guard
FLACT_CUDA_ARCH=sm_89 make 3tier      # GLM-5.3 320B 3-tier NVMe runtime + compiler + guard
make guard                            # Standalone Linux thermal watchdog (no CUDA)
FLACT_CUDA_ARCH=sm_89 make full       # All default workspace editions

# Run verified release test suite with warnings treated as errors
RUSTFLAGS="-D warnings" FLACT_CUDA_ARCH=sm_89 cargo test --release
```

Next steps after building:
- **Qwen4-35B-A3B / Heretic-v3 setup & OpenAI API:** [docs/QWEN4.md](docs/QWEN4.md)
- **GLM-5.3-Flash 320B streaming compile & run:** [docs/GLM53_3TIER.md](docs/GLM53_3TIER.md)
- **Porting new MoE models on top of `flact-core`:** [docs/EXTENDING.md](docs/EXTENDING.md)

---

## Roadmap

- Incremental token-by-token JSON argument streaming for `<tool_call>` SSE deltas in `flact-qwen4 --serve`.
- Hybrid MTP + prompt-lookup / suffix-tree speculative decoding for repetitive code-editing turns.
- Dynamic online hot-expert VRAM slab promotion to lift cold-prompt VRAM hit rates above `80%`.
- Mixed-precision quality upgrades exploiting the remaining `~15 GB` of free host RAM on 35B models.

## Compute Grants & Collaborations

FLACT is built and verified on a single 45W RTX 4060 Laptop 8 GB GPU. If your team offers open-source GPU compute grants (A100, H100, RTX 4090/5090 hours) for multi-architecture CUDA kernel tuning (`sm_80` / `sm_90` / `sm_120`), formal perplexity and LiveCodeBench runs, and prebuilt release verification, or wants to discuss AI inference engineering collaborations, open a thread in [GitHub Discussions](https://github.com/fashffffffff/flact/discussions).

## License

MIT. See [LICENSE](LICENSE).
