# FLACT Qwen4 Edition (`flact-qwen4`)

This edition targets 30B-40B sparse MoE models whose full weights fit inside **8 GB VRAM + 32 GB RAM** (specifically `Qwen4-35B-A3B` and uncensored `Heretic-v3` GGUF splits). It leaves out all 320B NVMe streaming code and focuses on maximum speed across a 128K context window.

## 1. Install Only `flact-qwen4`

Using the installer (auto-detects GPU SM architecture, downloads prebuilt binaries when compatible, or builds only `flact-qwen4` + `flact-guard`):

```bash
curl -fsSL https://raw.githubusercontent.com/fashffffffff/flact/main/scripts/install.sh | bash -s -- --edition qwen4
```

Or build from a local clone:

```bash
make qwen4
# Equivalent Cargo command:
# FLACT_CUDA_ARCH=sm_89 cargo build --release -p flact-qwen4 -p flact-guard
```

Binaries installed:
- `flact-qwen4`: interactive CLI and OpenAI-compatible HTTP/SSE server
- `flact-qwen4-compile`: split GGUF v3 compiler (`.fqbb` backbone + `.fqe` per-layer experts)
- `flact-qwen4-bench`: decode, prefill, and Needle-in-a-Haystack benchmark runner
- `flact-guard`: optional Linux thermal watchdog

## 2. Compile Split GGUF Weights

Download a 2-shard `Qwen4-35B-A3B` `UD-IQ4_XS` GGUF model (regular or `Heretic-v3`), then compile it once into FLACT's Zero-LUT layout (`~17 GB` total output):

```bash
flact-qwen4-compile \
  --gguf1 /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --gguf2 /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --out-dir ./qwen4-compiled \
  --n-q4 48 \
  --threads 8
```

Need to rebuild only the backbone (`qwen4_backbone.fqbb`, `~12 s`) without touching the 41 expert files? Pass `--backbone-only`.

## 3. Run the OpenAI-Compatible Server (128K Context)

Recommended flags for an 8 GB VRAM + 32 GB RAM laptop:

```bash
flact-qwen4 \
  --data-dir ./qwen4-compiled \
  --gguf /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --max-ctx 131072 \
  --kv k8v4 \
  --keep-k 512 \
  --max-tokens 16384 \
  --serve 127.0.0.1:18085
```

What each flag controls:
- `--max-ctx 131072`: allocates a full 128K context window.
- `--kv k8v4`: stores keys in 8-bit and values in 4-bit, leaving room in 8 GB VRAM for hot experts while keeping 100% EXACT NIAH retrieval up to 118K. Alternatives: `q8`, `q4`, `bf16`.
- `--keep-k 512`: keeps hot routed experts resident in the contiguous VRAM slab (`51-79%` hit rate during coding turns).
- `--max-tokens 16384`: default completion cap when the client omits `max_tokens`.

For interactive terminal chat instead of HTTP, replace `--serve 127.0.0.1:18085` with `--chat`.

## 4. Supported OpenAI Wire Features

The built-in zero-dependency HTTP server (`POST /v1/chat/completions`, `GET /v1/models`, `GET /health`) supports:
- SSE streaming (`stream: true`) and non-streaming JSON responses
- `tools` / `tool_calls` (native Qwen4 XML tool format with JSON fallback and JSON Schema type coercion)
- `reasoning_effort` (`off`, `low`, `high`, `xhigh`) and streamed `reasoning_content`
- Automatic KV prefix cache reuse across multi-step agent turns (`98.6-99.7%` hit rate on consecutive tool loops) with `prompt_tokens_details.cached_tokens` reported in `usage`

Quick smoke test against the running server:

```bash
curl -s http://127.0.0.1:18085/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B",
    "messages": [{"role": "user", "content": "Write a lock-free ring buffer index helper in Rust."}],
    "max_tokens": 512,
    "stream": true
  }'
```

## 5. CPU Cold-Expert Backends

Cold MoE experts run on the host CPU. The backend is chosen once per top-level call and is
validated against real CPUID flags before worker threads start:

| Backend | Required ISA | Gate/up dot | Down projection | Stage 3 reduce/unpermute | Selection |
|---|---|---|---|---|---|
| `scalar` | any | scalar | scalar | scalar | fallback (also non-x86_64) |
| `vex256` | AVX2 + FMA + AVX-VNNI | 256-bit VEX `vpdpbusd` | 8 × f32 AVX2 FMA | AVX2 | automatic fallback |
| `evex256` | AVX2 + FMA + AVX512F + AVX512VL + AVX512-VNNI | 256-bit EVEX `vpdpbusd` | 8 × f32 AVX2 FMA | AVX2 | **preferred by `auto`** |
| `evex512` | AVX2 + FMA + AVX512F + AVX512BW + AVX512-VNNI (no VL) | 512-bit ZMM `vpdpbusd` | 16 × f32 ZMM FMA | 16 × f32 ZMM | **explicit opt-in only** |

`auto` (the default; unset, empty or `auto`) always chooses the first available of
`evex256 -> vex256 -> scalar`, even on CPUs that support AVX-512. The 512-bit path is never
auto-selected: request it with `FLACT_CPU_BACKEND=evex512` or
`CpuColdBackend::Evex512`. Other accepted values are `scalar`, `vex256`, `evex256` (plus
existing aliases such as `vex`, `avx-vnni`, `evex`, `avx512-vnni`, `avx512vnni`, and
`evex-512`). Unsupported forced values fail with the missing feature list before kernels run.

Activation preparation (`Qwen4QuantInputBatch`) remains AVX2-accelerated (scalar fallback on
other CPUs); weights stay zero-copy in the `.fqe` layout. To exercise a specific path in tests:

```bash
FLACT_CPU_BACKEND=evex512 cargo test --locked -p flact-qwen4 --lib
# Optional emulator check for a CPU with AVX-512 (e.g. Intel SDE):
FLACT_CPU_BACKEND=evex512 sde64 -spr -- <flact_qwen4_test_binary> \
  cpu_cold::tests::cold_backend_compact_workload_control --exact --nocapture
```

## 6. Run the Built-In Benchmark Suite

```bash
flact-qwen4-bench \
  --data-dir ./qwen4-compiled \
  --gguf /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --max-ctx 131072 \
  --kv k8v4
```
