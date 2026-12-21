# Magnon

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Stack: Rust + C++20 + CUDA/PTX](https://img.shields.io/badge/Stack-Rust%20%2B%20C%2B%2B20%20%2F%20CUDA%20%2F%20PTX-red.svg)](#architecture--repository-layout)
[![Zero Python / PyTorch](https://img.shields.io/badge/Runtime-Zero%20Python%20%2F%20PyTorch-brightgreen.svg)](#architecture--repository-layout)
[![SM89 Kernels: 293/293 Zero Spill](https://img.shields.io/badge/SM89%20Kernels-293%2F293%20Zero%20Spill-success.svg)](#5-verification-accuracy-audits--benchmarks)
[![ModelScope NVFP4](https://img.shields.io/badge/ModelScope-Qwen4--35B--A3B--NVFP4-indigo.svg)](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-NVFP4)
[![HuggingFace DFlash2-FP8](https://img.shields.io/badge/HuggingFace-DFlash2--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)

**English** | **[中文](README_zh.md)**

**Magnon** is a pure **native C++20 / CUDA / Inline PTX + Rust** LLM inference engine built from the ground up with **zero Python, PyTorch (`libtorch`), `transformers`, Triton, or SGLang runtime overhead**. Currently purpose-built for serving **`Qwen4-35B-A3B-NVFP4` + `DFlash2-FP8`** (text + native 27L BF16 multimodal vision, tool calling, reasoning/thinking parser, OpenAI & SGLang HTTP/SSE APIs) on a **single unlocked RTX 4090 48GB (`sm_89`)**, with a clean **`HAL` + `Model IR` + `KernelRegistry`** architecture designed to expand cleanly to future GPU architectures (`sm_120`, etc.) and models.

- **Zero Python / PyTorch Overhead (`ldd`-Verified)**: Compiles to one native binary (`magnon`) and one CUDA shared library (`libmagnon_engine.so`), linking strictly to `libc`/`libstdc++`, `libcudart.so.13`, and `libcublasLt.so.13`. Eliminates Python GIL stalls, PyTorch allocator fragmentation, and Triton JIT startup overhead via deterministic single-allocation static GPU/pinned arenas.
- **Zero-Cache Direct Streaming `.safetensors` Loading + GPU Scatter (`0` Extra Disk, `14.06 GB/s` Warm GPU Stream)**: Streams HuggingFace `.safetensors` shards directly with **zero pre-packing and zero extra disk cache** (`-43 GiB` saved): parallel header-only indexing parses all 124,267 tensors in **`14.8 ms`** (skipping pure-MTP Shard 11 with `0` bytes read), 64 MB pinned double-buffered sequential reads feed the zero-spill `weight_scatter_spans_k` GPU scatter kernel (`~900 GB/s` HBM scatter, **`25.23 GB` GPU weights in `1.79 s` / `14.06 GB/s`** when cached), and `MemFree`-aware hybrid Page-Cache + `O_DIRECT` PLE streaming (`POSIX_FADV_RANDOM` avoiding Linux 7.0 large-folio `kswapd` eviction) overlaps SATA/NVMe DMA with GPU scatter — **`2.0–2.3×` faster** than legacy `.magnon` under RAM pressure and **`6–9×` faster** than SGLang `v2.7.0` (`111.43 s` weights / `179.0 s` ready). *(Optional `--pack-path` `.magnon` cache remains supported.)*
- **2.45M Pure-VRAM GPU KV + 2.31M L2 Host RAM HiCache (`4.75M` Total KV Capacity, `707 MiB` Margin)**:
  - Reclaims **`+4.27 GB` static VRAM** + **`-640 B/tok`** indexer overhead by freeing 160 redundant raw BF16 dense projections after GPU packing (`+2.82 GB`), phase-overlay aliasing static `scratch_arena` (`2,556 → 1,109 MB`, `+1.45 GB`), and switching QSA indexer K cache to FP8-only (`idx_gather_k_fp8_direct_k`).
  - Packs **`2,445,880` pure-VRAM FP4 KV tokens** (`14.09 GB`, **`+26.7%`** larger pure-VRAM KV than SGLang `v2.7.0`'s `1.93M`) while holding **`707 MiB` steady-state free VRAM**, paired with a zero-VRAM-overhead **L2 Host RAM HiCache** (`16.0 GiB` auto lazy `mmap` + `MADV_HUGEPAGE`, **`2,305,736` KV tokens + `70` Mamba/DFlash2 checkpoints**) for **`4,751,616` combined KV tokens** (`2.90×` faster L2→L1 TTFT restore with `|dlp0| = 0.0000000` bit-exact parity).
- **Up to `+52.7%` Faster High-Hit Throughput & `+48.7% ~ +58.3%` Faster Code/Doc Edit vs SGLang `v2.7.0` (`19/19` Real-World Workloads Faster)**:
  - **Multi-Regime Dense SM89 Tensor Core Dispatch (Exploiting Unlocked FP32-Acc RTX 4090)**:
    - `M <= 8` (`B=1` decode): **Exact-Act `W8A16` FP8-E4M3 SM89 TC GEMM** (exact BF16 activations × 512-byte MMA tiles, `-33%` HBM vs DF11, zero-launch self-resetting in-kernel Split-K) lifts `B=1` `edit_t0/t1` to **`1,042.6 / 1,028.2 tok/s` (`+48.7% / +58.3%`)**, `b1_prose` to **`351.2 tok/s` (`+36.5%`)**, and `daily_t0` to **`434.8 tok/s` (`+34.7%`)**.
    - `M = 9..127` (`B=2..15` decode): **DF11-EXPREL** lossless-fidelity exponent-relative compressed BF16 GEMM (`3.61 GB → 2.71 GB`, 0 escapes) + fused Hyper-Connections (pushing `HH B=10` to **`6,983.3 tok/s` (`+52.7%`)** and `coding_b10` to **`1,731.2 tok/s` (`+5.5%`)**).
    - `M >= 128` (`B=16..32` & Prefill): **Full FP32-Acc FP8-PC Tensor Core GEMM (`FAST_ACCUM=0`)** unlocks full `~660 TFLOPS` FP32-accumulated FP8 compute without reduced-precision drift, pushing `95K / 110K` cold prefill to **`28.41K / 28.20K tok/s` (`+2.5% / +2.9%`)**.
  - **293 / 293 Zero-Spill SM89 CUDA / Inline PTX Kernels (`LDL=0, STL=0`)**:
    - In-place `W_mma/Ws_mma` repacked **NVFP4 MoE** (`PRMT+HMUL2` exact W4A16 BF16 TC decode `M<=64` + unlocked W4A8 `QMMA.16832` paired-SiLU `M>64`).
    - Unified **W4 Group-512 LM Head** (`256 MB` shared index) serving Target Greedy (`K=1`), Target Exact-BF16 Stochastic (`K=32`), and DFlash2 Draft (`K=16`) via DP4A + 3-stage IMMA + exact BF16 Top-64 rerank.
    - **CUDA 13.2 Hardware Conditional Graph** (`cudaGraphCondTypeIf`) autonomous speculative loop skipping 5L DFlash2 + Draft LM Head in hardware on GPU Suffix Mode 1A hits, paired with **`B=1 W=8` Bayes-Optimal Tree Verify**, **Bucket-Padded Startup-Pre-Captured CUDA Graphs**, **Static `W=1` Auto-Bypass**, **Warp-K4 4-Token-Tiled Ragged GDN Prefill**, **1-Launch Async `reset_mamba_slot_k`**, **Zero-Spill `uint4` L1↔L2 HiCache Page Gather/Scatter**, and **Fast 2-Pass `uint4` SMEM Sampling**.
- **Strict Accuracy Alignment to Original BF16 Reference**: Audited directly against the **Original BF16 Qwen4-35B-A3B checkpoint** (`golden_bf16_ref.json`, not quantized SGLang outputs): **`98.55%` Top-1 (`272/276`), `100.00%` Top-5 (`276/276`)** (BF16 KV + FP32 SSM), **`98.19%` Top-1 / `100.00%` Top-5, `Mean |d_logprob| = 0.02999`** (Direct `.safetensors` Serve FP4 KV + BF16 ReplaySSM), **`100%` bit-exact Rust tokenizer**, **Vision exact match**, **`0` HiCache L2→L1 logit drift**, and **`4/6` exact DFlash2 golden matches**.

---

## Measured Head-to-Head Comparison vs [`sglang-Qwen4-35B-A3B-4090`](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090) (`v2.7.0`)

> **Test Environment**: Single unlocked **RTX 4090 48GB (`sm_89`, unlocked FP32-acc Tensor Cores)**, Intel i7-13700KF (24T), 62.5 GiB RAM, SATA SSD (`~540 MB/s`), CUDA `13.2`, Driver `595.104.02`, quiet GPU (`0 MiB` before launch), isolated port `30099`.
> **Apples-to-Apples Protocol**: Both engines serve **`Qwen4-35B-A3B-NVFP4` + `DFlash2-FP8`** (`FP4` KV, `BF16` ReplaySSM, `B=32`, Suffix Mode 1A + `B=1 W=8` Tree Verify + `W=1` Auto-Bypass) with **100% out-of-the-box defaults** on the **exact same prompts and benchmark scripts** (`bench_true_hh.py` & `eval_realworld.py`).

### 1. Model Loading, Startup & KV Cache Capacity

| Metric | SGLang `v2.7.0` | **Magnon (Native C++/Rust)** | Advantage |
|---|---:|---:|---:|
| **Direct `.safetensors` Weight Load (`0` Extra Disk)** | `111.43 s` | **`1.79 s` warm GPU (`14.06 GB/s`, `14.8 ms` index)** / **`~15–20 s` full clean warm** *(hybrid Page-Cache + `O_DIRECT` PLE)* | **`6–9×` faster, `0` extra disk** 🏆 |
| **HTTP `/health` Ready (`serve` warm)** | `179.0 s` | **`~16–20 s` clean 64 GB RAM** *(incl. 17 pre-captured CUDA Graphs in `548 ms`; `2.0–2.3×` faster than `.magnon` under tight RAM)* | **`~9×` faster** 🏆 |
| **L1 Pure-VRAM GPU KV Cache (`B=32`, FP4)** | `1,930,000 tok` | **`2,445,880 tok`** *(`14.09 GB`, `707 MiB` VRAM safety margin)* | **`+26.7%` pure GPU KV** 🏆 |
| **L2 Host RAM HiCache (Two-Tier Radix)** | `~2,895,000 tok` *(ratio `1.5×`)* | **`2,305,736 tok` + `70` Mamba slots** *(`16 GiB` lazy mmap, `0` GPU VRAM)* | **`4.75M` combined L1+L2** 🏆 |

### 2. High-Hit Speculative Scaling (`bench_true_hh.py --bs 1 10 24 32 --max-tokens 512`)

| Batch Size (`al = 8.000`) | SGLang `v2.7.0` (`tok/s`) | **Magnon (`tok/s`)** | Magnon `ms/step` | Speedup vs SGLang |
|---|---:|---:|---:|---:|
| **`HH B=1`** | `771.7` | **`1,159.7`** | `6.90 ms` | **`+50.3%`** 🏆 |
| **`HH B=10`** | `4,572.2` | **`6,983.3`** | `11.46 ms` | **`+52.7%`** 🏆 |
| **`HH B=24`** | `8,760.0` | **`12,937.7`** | `14.84 ms` | **`+47.7%`** 🏆 |
| **`HH B=32`** | `9,771.6` | **`14,919.9`** | `17.16 ms` | **`+52.7%`** 🏆 |

### 3. Real-World Production Suite (`eval_realworld.py`, 100% Out-of-the-Box Default)

| Workload (`Qwen4-35B-A3B-NVFP4 + DFlash2-FP8`) | SGLang `v2.7.0` (`tok/s`) | **Magnon (`tok/s`)** | Delta vs SGLang |
|---|---:|---:|---:|
| **Code/JSON/Config/Doc Edit `B=1` (`edit_t0`, `temp=0`)** | `701.3` | **`1,042.6`** | **`+48.7%`** 🏆 |
| **Code/JSON/Config/Doc Edit `B=1` (`edit_t1`, `temp=1`)** | `649.5` | **`1,028.2`** | **`+58.3%`** 🏆 |
| **`B=1` Technical Prose (`b1_prose`, `temp=0`)** | `257.3` | **`351.2`** | **`+36.5%`** 🏆 |
| **`B=1` Chinese Creative (`b1_creative_cn`, `temp=0`)** | `199.8` | **`258.9`** | **`+29.6%`** 🏆 |
| **`B=1` Thinking Math (`b1_math`, `temp=0`)** | `557.1` | **`680.4`** *(peak `712.3`)* | **`+22.1%`** *(pk `+27.9%`)* 🏆 |
| **`B=1` CN+Code (`b1_cn_code`, `temp=0`)** | `542.0` | **`575.5`** *(peak `786.9`)* | **`+6.2%`** *(pk `+45.2%`)* 🏆 |
| **Daily Production 11 Prompts (`daily_t0`, `temp=0`)** | `322.9` | **`434.8`** | **`+34.7%`** 🏆 |
| **Daily Production 11 Prompts (`daily_t1`, `temp=1`)** | `244.1` | **`322.2`** | **`+32.0%`** 🏆 |
| **Daily Concurrent Warmed `B=8` (`daily_b8_warmed`, `temp=1`)** | `791.0` | **`865.2`** | **`+9.4%`** 🏆 |
| **Unshared Coding `B=10` (`coding_b10`)** | `1,640.4` | **`1,731.2`** | **`+5.5%`** 🏆 |
| **Unshared Coding `B=24` (`coding_b24`)** | `2,679.7` | **`2,981.6`** | **`+11.3%`** 🏆 |
| **Unshared Coding `B=32` (`coding_b32`)** | `3,071.2` | **`3,242.2`** | **`+5.6%`** 🏆 |
| **Low-Accept Prose `B=10` (`prose_b10`, `W=1` Bypass)** | `881.8` | **`1,133.2`** | **`+28.5%`** 🏆 |
| **Low-Accept Prose `B=32` (`prose_b32`, `W=1` Bypass)** | `1,793.8` | **`2,553.4`** | **`+42.3%`** 🏆 |
| **Eval Unshared High-Hit `B=1 / B=10 / B=32`** | `714.4 / 4,286.6 / 9,839.5` | **`839.0 / 5,549.3 / 11,412.5`** | **`+17.4% / +29.5% / +16.0%`** 🏆 |
| **Cold Long Prefill `95K` / `110K` (`pf_94825 / pf_110200`)** | `27,703.4 / 27,405.1` | **`28,407.6 / 28,204.1`** | **`+2.5% / +2.9%`** 🏆 |

### 4. Accuracy & Functional Parity Audit (vs Original BF16 Checkpoint Reference)

> Unlike self-consistency checks against a quantized engine, Magnon's logit audit compares directly against the **Original BF16 `Qwen4-35B-A3B` golden reference** (`golden_bf16_ref.json`, 6 diverse prompts covering short chat, math, Chinese code, thinking math, verbatim repetition, and 4K needle-in-a-haystack, 276 teacher-forced steps total).

| Audit Gate (100% Out-of-the-Box Defaults) | Result | Measured Metrics |
|---|---:|---|
| **Pure-Rust Tokenizer (`verify-tokenizer`)** | **PASS** | **`15/15` raw + `5/5` chat = `100% BIT-EXACT`** (`30.3 ms` load) |
| **Teacher-Forced Logits vs Original BF16 (`BF16 KV + FP32 SSM`)** | **PASS** | **Top-1 `272/276 (98.55%)`**, **Top-5 `276/276 (100.00%)`**, **Mean `\|d_logprob\| = 0.02900`** (`short_hi 11/11`, `hh_verbatim 64/64`, `long_4k_needle 9/9`) |
| **Teacher-Forced Logits vs Original BF16 (`Serve: FP4 KV + BF16 SSM`)** | **PASS** | **Top-1 `271/276 (98.19%)`**, **Top-5 `276/276 (100.00%)`**, **Mean `\|d_logprob\| = 0.02999`** (Direct `.safetensors`: `short_hi 11/11`, `long_4k_needle 9/9`) |
| **DFlash2-FP8 Speculative Parity (`audit-dflash2 --fp4-kv --bf16-ssm`)** | **PASS** | **`4/6` exact golden matches** (`thinking_math 891.4 tok/s`, `long_4k_needle 898.3 tok/s`) |
| **Multimodal 27L BF16 ViT Vision (`audit-vision`, `DET_C2`)** | **PASS** | **EXACT MATCH (`" Red and blue."`)**, `ViT = 79.2 ms`, `step 4 <|im_end|> \|dlp\| = 0.00004` |
| **L2 Host HiCache Parity & Concurrency (`tests/test_hicache.py`)** | **PASS** | **`B=1` restore `68.1 ms` vs `197.2 ms` (`2.90×` faster)**, **`\|dlp0\| = 0.0000000`**, **`B=4` (`4/4`) & `B=8` (`8/8`) exact**, **`0` leaked pages after `/flush_cache`** |
| **SASS Zero-Spill Gate (`check_zero_spill.sh`)** | **PASS** | **`293 / 293` kernels `0` spills (`LDL = 0, STL = 0`)** |
| **OpenAI & SGLang HTTP/SSE Endpoints (`tests/test_server_m2.sh`)** | **PASS** | **`10/10` PASS** (`/v1/models`, `/v1/chat/completions` [greedy+logprobs, thinking, stochastic, tool_calls, vision, SSE], `/v1/completions`, `/v1/responses`, `/generate`, `/metrics`) |

---

## 1. Unlock RTX 4090 FP32-Acc Tensor Core Throughput (Required)

Stock consumer RTX 4090 GPUs cap FP32-accumulated Tensor Core throughput at half rate. Unlock full-rate `sm_89` FP32-acc compute (`~660 TFLOPS` FP8 / `~330 TFLOPS` BF16) with [**JustAResearcher/gpu-unlock-ada**](https://github.com/JustAResearcher/gpu-unlock-ada), then perform a cold power cycle.

---

## 2. Weights (ModelScope & HuggingFace)

| Model | ModelScope | HuggingFace | Notes |
|---|---|---|---|
| **Qwen4-35B-A3B-NVFP4** (Target) | [RadixArk/Qwen4-35B-A3B-NVFP4](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-NVFP4) | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | `25.2 GB` GPU weights (`+2.82 GB` dense BF16 freed post-pack) + `20.5 GB` UVA PLE, **`2.45M` L1 GPU + `2.31M` L2 Host HiCache FP4 KV (`4.75M` total, `B=32`)** |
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

# 2. Verify strict zero register spills across all 293 SM89 kernels
bash scripts/check_zero_spill.sh build/libmagnon_engine.so

# 3. Build pure-Rust CLI, loader, tokenizer, scheduler & HTTP/SSE server
MAGNON_ENGINE_BUILD_DIR=$PWD/build cargo build --release --workspace
```

---

## 4. Launch Server (Zero-Cache Direct `.safetensors`)

Magnon streams HuggingFace `.safetensors` shards directly to GPU via its zero-spill scatter kernel — **no offline pre-packing or extra disk cache required** (sibling `Qwen4-35B-A3B-Dflash2-FP8` is auto-discovered if `--draft-dir` is omitted; optional `--pack-path` `.magnon` cache remains supported):

```bash
export LD_LIBRARY_PATH="$PWD/build:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

./target/release/magnon serve \
  --model-dir ./models/Qwen4-35B-A3B-NVFP4 \
  --draft-dir ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --host 0.0.0.0 --port 30000
```

Supported endpoints: `/v1/chat/completions` (streaming SSE, tool calls, `reasoning_content`, `logprobs`/`top_logprobs`, multimodal base64/URL images), `/v1/completions`, `/v1/responses` (full OpenAI Responses SSE lifecycle, `reasoning_summary`, `encrypted_content`, `function_call`/`custom_tool_call`), `/v1/messages` & `/v1/messages/count_tokens` (Anthropic Messages API with streaming SSE, `thinking`, `tool_use`/`tool_result`, base64/URL images, `stop_sequences`, `cache_read_input_tokens`), `/generate`, `/v1/models`, `/server_info`, `/v1/loads`, `/flush_cache`, `/health`, `/metrics`.

> **Runtime & Memory Environment Toggles** (all enabled by default for optimal speed, `2.45M` L1 + `2.31M` L2 KV, and Original BF16 accuracy):
> `MAGNON_VRAM_RESERVE_MB` (default `700`), `MAGNON_GRAPH_HEADROOM_MB` (default `180`), `MAGNON_HICACHE_HOST_GB` / `--hicache-host-gb` (default auto up to `16 GiB`, `0` disables L2 HiCache), `MAGNON_KEEP_BF16_DENSE=1`, `MAGNON_W8A16_DENSE=0|1|2` (default `2`, `M<=8`), `MAGNON_FP8_PREFILL=0|2|3|4` (default `4`, `FAST_ACCUM=0` FP32-acc), `MAGNON_NO_DF11=1`, `MAGNON_NO_W4_LMHEAD=1`, `MAGNON_NO_CUDA_GRAPH=1`, `MAGNON_NO_BUCKET_GRAPH=1`, `MAGNON_NO_WARMUP_GRAPHS=1`, `MAGNON_NO_TREE_VERIFY=1`, `MAGNON_NO_RAGGED_PREFILL=1`.

---

## Architecture & Repository Layout

```text
magnon/
├── crates/
│   ├── magnon-cli/        # Unified CLI: pack | bench-load | serve | verify-tokenizer | audit-bf16 | audit-dflash2 | audit-vision
│   ├── magnon-server/     # axum HTTP/SSE OpenAI + SGLang API server + Prometheus /metrics
│   ├── magnon-scheduler/  # Continuous batching + Two-Tier L1/L2 Radix HiCache + burst coalesce
│   ├── magnon-tokenizer/  # Pure-Rust Qwen4 BPE, chat template, thinking & tool-call parsers
│   ├── magnon-vision/     # Pure-Rust Qwen4 image resize/patchify/MRoPE preprocessing
│   ├── magnon-loader/     # Direct streaming .safetensors + GPU scatter + hybrid Page-Cache/O_DIRECT PLE loader (plus optional .magnon pack)
│   └── magnon-ffi/        # Safe Rust bindings over Magnon C ABI
├── engine/
│   ├── include/magnon/    # C ABI (c_api.h), HAL (arena/device/kernel_registry), Model IR, SM89 kernel headers
│   ├── src/core/          # Static arenas, CUDA 13.2 Conditional Graphs, L2 Host HiCache pool, C ABI entrypoints
│   ├── src/models/        # Qwen4-35B-A3B target (phase-overlay scratch), DFlash2-FP8 draft, 27L BF16 Vision tower
│   └── kernels/           # 293 zero-spill SM89 CUDA/PTX kernels (NVFP4 MoE, W8A16/DF11, W4 LM Head, QSA, GDN, DFlash2, HiCache, Scatter, Tree, Suffix, ViT)
├── scripts/               # check_zero_spill.sh (SASS LDL/STL audit), sync_and_build_tc.sh
├── tests/                 # HTTP/SSE suite (test_server_m2.sh), L2 HiCache suite (test_hicache.py) & C++ kernel parity tests
└── NOTES.md               # Append-only engineering & benchmark log across all optimization waves
```

---

## 5. Verification, Accuracy Audits & Benchmarks

```bash
export LD_LIBRARY_PATH="$PWD/build:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 1. SASS zero-spill verification (293/293 kernels LDL=0, STL=0)
bash scripts/check_zero_spill.sh build/libmagnon_engine.so

# 2. C++ kernel unit parity tests (DF11-EXPREL & NVFP4 MoE)
./build/test_df11_parity
./build/test_moe_parity

# 3. Direct .safetensors loading benchmark (zero cache)
./target/release/magnon bench-load --model-dir ./models/Qwen4-35B-A3B-NVFP4 --draft-dir ./models/Qwen4-35B-A3B-Dflash2-FP8

# 4. Pure-Rust tokenizer & Original BF16 accuracy / DFlash2 / Vision audits
./target/release/magnon verify-tokenizer --model-dir ./models/Qwen4-35B-A3B-NVFP4 --golden ./golden_tokenizer.json
./target/release/magnon audit-bf16 --model-dir ./models/Qwen4-35B-A3B-NVFP4 --golden ./golden_bf16_ref.json --fp4-kv --bf16-ssm --teacher-force
./target/release/magnon audit-dflash2 --model-dir ./models/Qwen4-35B-A3B-NVFP4 --draft-dir ./models/Qwen4-35B-A3B-Dflash2-FP8 --golden ./golden_bf16_ref.json --fp4-kv --bf16-ssm
./target/release/magnon audit-vision --model-dir ./models/Qwen4-35B-A3B-NVFP4 --golden ./golden_bf16_ref.json

# 5. Full 10-endpoint HTTP/SSE + High-Hit server test
bash tests/test_server_m2.sh
```

## License

Apache License 2.0 (see [LICENSE](LICENSE)).
