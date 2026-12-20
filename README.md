# Magnon

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Stack: Rust + C++20 + CUDA/PTX](https://img.shields.io/badge/Stack-Rust%20%2B%20C%2B%2B20%20%2F%20CUDA%20%2F%20PTX-red.svg)](#architecture--repository-layout)
[![Zero Python / PyTorch](https://img.shields.io/badge/Runtime-Zero%20Python%20%2F%20PyTorch-brightgreen.svg)](#architecture--repository-layout)
[![SM89 Kernels: 287/287 Zero Spill](https://img.shields.io/badge/SM89%20Kernels-287%2F287%20Zero%20Spill-success.svg)](#5-verification-accuracy-audits--benchmarks)
[![ModelScope NVFP4](https://img.shields.io/badge/ModelScope-Qwen4--35B--A3B--NVFP4-indigo.svg)](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-NVFP4)
[![HuggingFace DFlash2-FP8](https://img.shields.io/badge/HuggingFace-DFlash2--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)

**English** | **[中文](README_zh.md)**

**Magnon** is a pure **native C++20 / CUDA / Inline PTX + Rust** LLM inference engine built from the ground up with **zero Python, PyTorch (`libtorch`), `transformers`, Triton, or SGLang runtime overhead**. Currently purpose-built for serving **`Qwen4-35B-A3B-NVFP4` + `DFlash2-FP8`** (text + native 27L BF16 multimodal vision, tool calling, reasoning/thinking parser, OpenAI & SGLang HTTP/SSE APIs) on a **single unlocked RTX 4090 48GB (`sm_89`)**, with a clean **`HAL` + `Model IR` + `KernelRegistry`** architecture designed to expand cleanly to future GPU architectures (`sm_120`, etc.) and models.

- **Zero Python / PyTorch Overhead (`ldd`-Verified)**: Compiles to one native binary (`magnon`) and one CUDA shared library (`libmagnon_engine.so`), linking strictly to `libc`/`libstdc++`, `libcudart.so.13`, and `libcublasLt.so.13`. Eliminates Python GIL stalls, PyTorch allocator fragmentation, and Triton JIT startup overhead via deterministic single-allocation static GPU/pinned arenas.
- **6.4× Faster Weight Loading & 9.6× Faster Ready Time**: Offline `.magnon` pre-packed binary cache + adaptive `mincore` dual-stream DMA + THP UVA pinned PLE loads **`25.20 GB` GPU weights + `20.48 GB` PLE table** in **`17.49 s`** and reaches HTTP `/health` ready (including **17 pre-captured bucketed CUDA Graphs** in `557 ms`) in **`18.70 s`** — vs **`111.43 s` weights / `179.0 s` ready** in SGLang `v2.7.0`.
- **Up to `+51.5%` Faster High-Hit Throughput & `+47.5% ~ +55.5%` Faster Code/Doc Edit vs SGLang `v2.7.0`**:
  - **Multi-Regime Dense SM89 Tensor Core Dispatch (Exploiting Unlocked FP32-Acc RTX 4090)**:
    - `M <= 8` (`B=1` decode): **Exact-Act `W8A16` FP8-E4M3 SM89 TC GEMM** (exact BF16 activations × 512-byte MMA tiles, `-33%` HBM vs DF11, zero-launch self-resetting in-kernel Split-K) lifts `B=1` `edit_t0/t1` to **`1,034.2 / 1,009.7 tok/s` (`+47.5% / +55.5%`)**, `b1_prose` to **`351.5–398.0 tok/s` (`+36.6% ~ +54.7%`)**, and `daily_t0` to **`446.6 tok/s` (`+38.3%`)**.
    - `M = 9..96` (`B=2..12` decode): **DF11-EXPREL** lossless-fidelity exponent-relative compressed BF16 GEMM (`3.61 GB → 2.71 GB`, 0 escapes) + fused Hyper-Connections.
    - `M >= 128` (`B=16..32` & Prefill): **Full FP32-Acc FP8-PC Tensor Core GEMM (`FAST_ACCUM=0`)** unlocks full `~660 TFLOPS` FP32-accumulated FP8 compute without reduced-precision drift, pushing `95K / 110K` cold prefill to **`28.57K / 28.26K tok/s` (`+3.1%`)**.
  - **287 / 287 Zero-Spill SM89 CUDA / Inline PTX Kernels (`LDL=0, STL=0`)**:
    - In-place `W_mma/Ws_mma` repacked **NVFP4 MoE** (`PRMT+HMUL2` exact W4A16 BF16 TC decode `M<=64` + unlocked W4A8 `QMMA.16832` paired-SiLU `M>64`).
    - Unified **W4 Group-512 LM Head** (`256 MB` shared index) serving Target Greedy (`K=1`), Target Exact-BF16 Stochastic (`K=32`), and DFlash2 Draft (`K=16`) via DP4A + 3-stage IMMA + exact BF16 Top-64 rerank.
    - **CUDA 13.2 Hardware Conditional Graph** (`cudaGraphCondTypeIf`) autonomous speculative loop skipping 5L DFlash2 + Draft LM Head in hardware on GPU Suffix Mode 1A hits, paired with **`B=1 W=8` Bayes-Optimal Tree Verify**, **Bucket-Padded Startup-Pre-Captured CUDA Graphs**, **Static `W=1` Auto-Bypass**, **Warp-K4 4-Token-Tiled Ragged GDN Prefill**, **1-Launch Async `reset_mamba_slot_k`**, and **Fast 2-Pass `uint4` SMEM Sampling**.
- **Strict Accuracy Alignment to Original BF16 Reference**: Audited directly against the **Original BF16 Qwen4-35B-A3B checkpoint** (`golden_bf16_ref.json`, not quantized SGLang outputs): **`98.55%` Top-1 (`272/276`), `100.00%` Top-5 (`276/276`), `Mean |d_logprob| = 0.02028`** (BF16 KV + FP32 SSM), **`98.19%` Top-1 / `100.00%` Top-5** (Serve FP4 KV + BF16 ReplaySSM), **`100%` bit-exact Rust tokenizer**, **Vision exact match**, and **`4/6` exact DFlash2 golden matches** (`707.6 tok/s` mixed `B=1` decode).

---

## Measured Head-to-Head Comparison vs [`sglang-Qwen4-35B-A3B-4090`](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090) (`v2.7.0`)

> **Test Environment**: Single unlocked **RTX 4090 48GB (`sm_89`, unlocked FP32-acc Tensor Cores)**, Intel i7-13700KF (24T), 62.5 GiB RAM, SATA SSD (`~540 MB/s`), CUDA `13.2`, Driver `595.104.02`, quiet GPU (`0 MiB` before launch), isolated port `30099`.
> **Apples-to-Apples Protocol**: Both engines serve **`Qwen4-35B-A3B-NVFP4` + `DFlash2-FP8`** (`FP4` KV, `BF16` ReplaySSM, `B=32`, Suffix Mode 1A + `B=1 W=8` Tree Verify + `W=1` Auto-Bypass) with **100% out-of-the-box defaults** on the **exact same prompts and benchmark scripts** (`bench_true_hh.py` & `eval_realworld.py`).

### 1. Model Loading & Server Startup Speed

| Metric | SGLang `v2.7.0` | **Magnon (Native C++/Rust)** | Speedup |
|---|---:|---:|---:|
| **Weight Load (`bench-load` / weights ready)** | `111.43 s` | **`17.49 s`** *(GPU 25.2 GB @ 3.61 GB/s + PLE 20.5 GB + Finalize 1.1 s)* | **`6.4×` faster** 🏆 |
| **HTTP `/health` Ready (`serve` cold start)** | `179.0 s` | **`18.70 s`** *(incl. 17 pre-captured CUDA Graphs in `557 ms`)* | **`9.6×` faster** 🏆 |

### 2. High-Hit Speculative Scaling (`bench_true_hh.py --bs 1 10 24 32 --max-tokens 512`)

| Batch Size (`al = 8.000`) | SGLang `v2.7.0` (`tok/s`) | **Magnon (`tok/s`)** | Magnon `ms/step` | Speedup vs SGLang |
|---|---:|---:|---:|---:|
| **`HH B=1`** | `771.7` | **`1,156.5`** | `6.92 ms` | **`+49.9%`** 🏆 |
| **`HH B=10`** | `4,572.2` | **`6,764.8 – 6,802.0`** | `11.76 – 11.83 ms` | **`+48.0% ~ +48.8%`** 🏆 |
| **`HH B=24`** | `8,760.0` | **`12,780.0 – 12,929.1`** | `14.85 – 15.02 ms` | **`+45.9% ~ +47.6%`** 🏆 |
| **`HH B=32`** | `9,771.6` | **`14,550.5 – 14,802.6`** | `17.29 – 17.59 ms` | **`+48.9% ~ +51.5%`** 🏆 |

### 3. Real-World Production Suite (`eval_realworld.py`, 100% Out-of-the-Box Default)

| Workload (`Qwen4-35B-A3B-NVFP4 + DFlash2-FP8`) | SGLang `v2.7.0` (`tok/s`) | **Magnon (`tok/s`)** | Delta vs SGLang |
|---|---:|---:|---:|
| **Code/JSON/Config/Doc Edit `B=1` (`edit_t0`, `temp=0`)** | `701.3` | **`1,034.2`** | **`+47.5%`** 🏆 |
| **Code/JSON/Config/Doc Edit `B=1` (`edit_t1`, `temp=1`)** | `649.5` | **`1,009.7`** | **`+55.5%`** 🏆 |
| **`B=1` Technical Prose (`b1_prose`, `temp=0`)** | `257.3` | **`351.5`** *(peak `398.0`)* | **`+36.6%`** *(pk `+54.7%`)* 🏆 |
| **`B=1` Chinese Creative (`b1_creative_cn`, `temp=0`)** | `199.8` | **`259.2`** | **`+29.7%`** 🏆 |
| **`B=1` Thinking Math (`b1_math`, `temp=0`)** | `557.1` | **`712.3`** *(peak `735.2`)* | **`+27.9%`** *(pk `+32.0%`)* 🏆 |
| **`B=1` CN+Code (`b1_cn_code`, `temp=0`)** | `542.0` | **`575.8`** *(peak `786.9`)* | **`+6.2%`** *(pk `+45.2%`)* 🏆 |
| **Daily Production 11 Prompts (`daily_t0`, `temp=0`)** | `322.9` | **`446.6`** | **`+38.3%`** 🏆 |
| **Daily Production 11 Prompts (`daily_t1`, `temp=1`)** | `244.1` | **`311.6`** *(peak `354.0`)* | **`+27.7%`** *(pk `+45.0%`)* 🏆 |
| **Daily Concurrent Warmed `B=8` (`daily_b8_warmed`, `temp=1`)** | `791.0` | **`872.0`** *(peak `919.7`)* | **`+10.2%`** *(pk `+16.3%`)* 🏆 |
| **Unshared Coding `B=10` (`coding_b10`)** | `1,640.4` | `1,533.5` *(prior `1,664.2`)* | `-6.5%` *(`+1.5%`)* |
| **Unshared Coding `B=24` (`coding_b24`)** | `2,679.7` | **`2,920.2`** | **`+9.0%`** 🏆 |
| **Unshared Coding `B=32` (`coding_b32`)** | `3,071.2` | **`3,189.3`** | **`+3.8%`** 🏆 |
| **Low-Accept Prose `B=10` (`prose_b10`, `W=1` Bypass)** | `881.8` | **`1,120.0`** | **`+27.0%`** 🏆 |
| **Low-Accept Prose `B=32` (`prose_b32`, `W=1` Bypass)** | `1,793.8` | **`2,558.6`** | **`+42.6%`** 🏆 |
| **Eval Unshared High-Hit `B=1 / B=10 / B=32`** | `714.4 / 4,286.6 / 9,839.5` | **`837.1 / 5,270.0 / 11,336.7`** | **`+17.2% / +22.9% / +15.2%`** 🏆 |
| **Cold Long Prefill `95K` / `110K` (`pf_94825 / pf_110200`)** | `27,703.4 / 27,405.1` | **`28,566.2 / 28,262.1`** | **`+3.1% / +3.1%`** 🏆 |

### 4. Accuracy & Functional Parity Audit (vs Original BF16 Checkpoint Reference)

> Unlike self-consistency checks against a quantized engine, Magnon's logit audit compares directly against the **Original BF16 `Qwen4-35B-A3B` golden reference** (`golden_bf16_ref.json`, 6 diverse prompts covering short chat, math, Chinese code, thinking math, verbatim repetition, and 4K needle-in-a-haystack, 276 teacher-forced steps total).

| Audit Gate (100% Out-of-the-Box Defaults) | Result | Measured Metrics |
|---|---:|---|
| **Pure-Rust Tokenizer (`verify-tokenizer`)** | **PASS** | **`15/15` raw + `5/5` chat = `100% BIT-EXACT`** (`30.3 ms` load) |
| **Teacher-Forced Logits vs Original BF16 (`BF16 KV + FP32 SSM`)** | **PASS** | **Top-1 `272/276 (98.55%)`**, **Top-5 `276/276 (100.00%)`**, **Mean `\|d_logprob\| = 0.02028`**, Max `1.14269` (`short_hi 11/11`, `hh_verbatim 64/64 mean=0.00218`, `long_4k_needle 9/9 mean=0.00405`) |
| **Teacher-Forced Logits vs Original BF16 (`Serve: FP4 KV + BF16 SSM`)** | **PASS** | **Top-1 `271/276 (98.19%)`**, **Top-5 `276/276 (100.00%)`**, **Mean `\|d_logprob\| = 0.03597`** (`short_hi 11/11`, `long_4k_needle 9/9`) |
| **DFlash2-FP8 Speculative Parity (`audit-dflash2 --fp4-kv --bf16-ssm`)** | **PASS** | **`4/6` exact golden matches**, Overall `al = 5.59`, **Avg `B=1` mixed decode `707.6 tok/s`** (`hh_verbatim 1,131.6`, `thinking_math 890.1`, `long_4k_needle 892.3`) |
| **Multimodal 27L BF16 ViT Vision (`audit-vision`)** | **PASS** | **EXACT MATCH (`" Red and blue."`)**, `ViT = 82.9 ms`, `step 4 <|im_end|> \|dlp\| = 0.00000` |
| **SASS Zero-Spill Gate (`check_zero_spill.sh`)** | **PASS** | **`287 / 287` kernels `0` spills (`LDL = 0, STL = 0`)** |
| **OpenAI & SGLang HTTP/SSE Endpoints (`tests/test_server_m2.sh`)** | **PASS** | **`10/10` PASS** (`/v1/models`, `/v1/chat/completions` [greedy+logprobs, thinking, stochastic, tool_calls, vision, SSE], `/v1/completions`, `/v1/responses`, `/generate`, `/metrics`) |

---

## 1. Unlock RTX 4090 FP32-Acc Tensor Core Throughput (Required)

Stock consumer RTX 4090 GPUs cap FP32-accumulated Tensor Core throughput at half rate. Unlock full-rate `sm_89` FP32-acc compute (`~660 TFLOPS` FP8 / `~330 TFLOPS` BF16) with [**JustAResearcher/gpu-unlock-ada**](https://github.com/JustAResearcher/gpu-unlock-ada), then perform a cold power cycle.

---

## 2. Weights (ModelScope & HuggingFace)

| Model | ModelScope | HuggingFace | Notes |
|---|---|---|---|
| **Qwen4-35B-A3B-NVFP4** (Target) | [RadixArk/Qwen4-35B-A3B-NVFP4](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-NVFP4) | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | `25.2 GB` GPU weights + `20.5 GB` host-pinned UVA PLE, `1.05M` GPU FP4 KV tokens (`B=32`) |
| **Qwen4-35B-A3B-Dflash2-FP8** (Draft) | [yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) | [yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) | `534 MB` 5L SWA-2048 FP8 drafter |

---

## 3. Build from Source (Pure C++20/CUDA + Rust, Zero Python)

Requirements: Linux x86_64, unlocked **RTX 4090 48GB** (`sm_89`), **60+ GB Host RAM** (for UVA-pinned PLE table), CUDA Toolkit **13.0+** (`nvcc` + `libcublasLt`), `cmake` + `ninja` + `g++ 13`, and Rust toolchain (`cargo` with Rust 2024 edition). **No Python, Conda, PyTorch, or Triton required.**

```bash
git clone https://github.com/yhfgyyf/magnon.git
cd magnon

# 1. Build C++20 / CUDA / Inline PTX native engine (libmagnon_engine.so)
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DMAGNON_CUDA_ARCHS=89 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build -j$(nproc)

# 2. Verify strict zero register spills across all 287 SM89 kernels
bash scripts/check_zero_spill.sh build/libmagnon_engine.so

# 3. Build pure-Rust CLI, loader, tokenizer, scheduler & HTTP/SSE server
MAGNON_ENGINE_BUILD_DIR=$PWD/build cargo build --release --workspace
```

---

## 4. Pre-Pack Binary Cache & Launch Server

### Step 1: One-Time Offline Pack (`.magnon` + `.magnon.ple`)

Converts HuggingFace safetensors into a zero-deserialization, arena-aligned binary cache (`~17.5 s` subsequent loads):

```bash
export LD_LIBRARY_PATH="$PWD/build:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

./target/release/magnon pack \
  --model-dir ./models/Qwen4-35B-A3B-NVFP4 \
  --draft-dir ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --out ./magnon_cache/qwen4_nvfp4_dflash2_bf16.magnon
```

### Step 2: Launch OpenAI / SGLang-Compatible Server

```bash
export LD_LIBRARY_PATH="$PWD/build:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

./target/release/magnon serve \
  --model-dir ./models/Qwen4-35B-A3B-NVFP4 \
  --pack-path ./magnon_cache/qwen4_nvfp4_dflash2_bf16.magnon \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --host 0.0.0.0 --port 30000
```

Supported endpoints: `/v1/chat/completions` (streaming SSE, tool calls, `reasoning_content`, `logprobs`/`top_logprobs`, multimodal base64/URL images), `/v1/completions`, `/v1/responses`, `/generate`, `/v1/models`, `/flush_cache`, `/health`, `/metrics`.

> **Runtime Diagnostic & A/B Environment Toggles** (all enabled by default for optimal speed + Original BF16 accuracy):
> `MAGNON_W8A16_DENSE=0|1|2` (default `2`, `M<=8`), `MAGNON_FP8_PREFILL=0|2|3|4` (default `4`, `FAST_ACCUM=0` FP32-acc), `MAGNON_NO_DF11=1`, `MAGNON_NO_W4_LMHEAD=1`, `MAGNON_NO_CUDA_GRAPH=1`, `MAGNON_NO_BUCKET_GRAPH=1`, `MAGNON_NO_WARMUP_GRAPHS=1`, `MAGNON_NO_TREE_VERIFY=1`, `MAGNON_NO_RAGGED_PREFILL=1`.

---

## Architecture & Repository Layout

```text
magnon/
├── crates/
│   ├── magnon-cli/        # Unified CLI: pack | bench-load | serve | verify-tokenizer | audit-bf16 | audit-dflash2 | audit-vision
│   ├── magnon-server/     # axum HTTP/SSE OpenAI + SGLang API server + Prometheus /metrics
│   ├── magnon-scheduler/  # Continuous batching + 4-token-page Radix prefix cache + burst coalesce
│   ├── magnon-tokenizer/  # Pure-Rust Qwen4 BPE, chat template, thinking & tool-call parsers
│   ├── magnon-vision/     # Pure-Rust Qwen4 image resize/patchify/MRoPE preprocessing
│   ├── magnon-loader/     # Safetensors -> .magnon packer + adaptive mincore dual-stream DMA loader
│   └── magnon-ffi/        # Safe Rust bindings over Magnon C ABI
├── engine/
│   ├── include/magnon/    # C ABI (c_api.h), HAL (arena/device/kernel_registry), Model IR, SM89 kernel headers
│   ├── src/core/          # Static arenas, CUDA 13.2 Conditional Graphs, bucketed warmup, C ABI entrypoints
│   ├── src/models/        # Qwen4-35B-A3B target, DFlash2-FP8 draft, 27L BF16 Vision tower
│   └── kernels/           # 287 zero-spill SM89 CUDA/PTX kernels (NVFP4 MoE, W8A16/DF11, W4 LM Head, QSA, GDN, DFlash2, Tree, Suffix, ViT)
├── scripts/               # check_zero_spill.sh (SASS LDL/STL audit), sync_and_build_tc.sh
├── tests/                 # End-to-end HTTP/SSE suite (test_server_m2.sh) & C++ kernel parity tests
└── NOTES.md               # Append-only engineering & benchmark log across all optimization waves
```

---

## 5. Verification, Accuracy Audits & Benchmarks

```bash
export LD_LIBRARY_PATH="$PWD/build:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 1. SASS zero-spill verification (287/287 kernels LDL=0, STL=0)
bash scripts/check_zero_spill.sh build/libmagnon_engine.so

# 2. C++ kernel unit parity tests (DF11-EXPREL & NVFP4 MoE)
./build/test_df11_parity
./build/test_moe_parity

# 3. Model loading benchmark
./target/release/magnon bench-load --pack-path ./magnon_cache/qwen4_nvfp4_dflash2_bf16.magnon

# 4. Pure-Rust tokenizer & Original BF16 accuracy / DFlash2 / Vision audits
./target/release/magnon verify-tokenizer --model-dir ./models/Qwen4-35B-A3B-NVFP4 --golden ./golden_tokenizer.json
./target/release/magnon audit-bf16 --model-dir ./models/Qwen4-35B-A3B-NVFP4 --pack-path ./magnon_cache/qwen4_nvfp4_dflash2_bf16.magnon --golden ./golden_bf16_ref.json --teacher-force
./target/release/magnon audit-dflash2 --model-dir ./models/Qwen4-35B-A3B-NVFP4 --pack-path ./magnon_cache/qwen4_nvfp4_dflash2_bf16.magnon --golden ./golden_bf16_ref.json --fp4-kv --bf16-ssm
./target/release/magnon audit-vision --model-dir ./models/Qwen4-35B-A3B-NVFP4 --pack-path ./magnon_cache/qwen4_nvfp4_dflash2_bf16.magnon --golden ./golden_bf16_ref.json

# 5. Full 10-endpoint HTTP/SSE + High-Hit server test
bash tests/test_server_m2.sh
```

## License

Apache License 2.0 (see [LICENSE](LICENSE)).
