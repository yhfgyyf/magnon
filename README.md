# Magnon

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Stack: Rust + C++20 + CUDA/PTX](https://img.shields.io/badge/Stack-Rust%20%2B%20C%2B%2B20%20%2F%20CUDA%20%2F%20PTX-red.svg)](#architecture--repository-layout)
[![Zero Python / PyTorch](https://img.shields.io/badge/Runtime-Zero%20Python%20%2F%20PyTorch-brightgreen.svg)](#architecture--repository-layout)
[![SM120 Kernels: 97/97 Zero Spill](https://img.shields.io/badge/SM120%20Kernels-97%2F97%20Zero%20Spill-success.svg)](#muse-glimmer-15-30b-nvfp4-on-blackwell-rtx-pro-6000-sm_120)
[![SM89 Kernels: 300/300 Zero Spill](https://img.shields.io/badge/SM89%20Kernels-300%2F300%20Zero%20Spill-success.svg)](#qwen4-35b-a3b-nvfp4-on-unlocked-rtx-4090-48gb-sm_89)

**English** | **[中文](README_zh.md)**

**Magnon** is a pure **native C++20 / CUDA / Inline PTX + Rust** LLM & VLM inference engine built from the ground up with **zero Python, PyTorch (`libtorch`), `transformers`, Triton, or SGLang runtime overhead**. Powered by a clean **`HAL` + `Model IR` + `IModelRuntime` + `KernelRegistry`** modular architecture, Magnon delivers roofline-level performance across **Blackwell (`sm_120`)** and **Ada Lovelace (`sm_89`)** GPUs with full text, multimodal vision, speculative decoding (`DFlash2`), tool calling, reasoning/thinking separation, two-tier L1/L2 Radix HiCache, and OpenAI / Anthropic / SGLang HTTP & SSE APIs.

---

## Supported Models & Hardware Platforms

| Model Family | Target GPU | Quantization & Speculative Stack | Zero-Spill Kernels | Peak Highlights |
|---|---|---|---:|---|
| **[Muse-Glimmer-1.5-30B-NVFP4](#muse-glimmer-15-30b-nvfp4-on-blackwell-rtx-pro-6000-sm_120)** *(52L Dense GQA-16 + 50L ViT-G/14 Vision + Official DFlash2 `W=16`)* | **NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 96 GB GDDR7)** | NVFP4 W4A4 (`1,716 TF`) / W4A16 + Dynamic **MXFP8** (`966 TF`) + **FP8-E4M3 TC** Warp-Specialized Attention (`569 TF`) + QAT NVFP4 Global KV / FP8 SWA-2048 + `4.76M` L1+L2 KV | **97 / 97** (`LDL=0, STL=0`) | **`2.06 s`** cold startup (`31.7×` vs SGLang), **`1,090 tok/s`** `B=1` edit (`AL=14.4`), **`1,033 tok/s`** `B=8`, **`3,199 tok/s`** E2E / **`4,455 tok/s`** peak `B=64` (**`2.83×`** vs SGLang), **`1.98–2.80×`** prefill (`4.6K–427.5K`, `6/6` Needle), **`265/265 (100%)`** BF16 / **`261/264 (98.86%)`** QAT parity |
| **[Qwen4-35B-A3B-NVFP4](#qwen4-35b-a3b-nvfp4-on-unlocked-rtx-4090-48gb-sm_89)** *(MoE + GDN + QSA 1M + 27L BF16 ViT + DFlash2-FP8 `W=8`)* | **Unlocked RTX 4090 48GB (`sm_89`, full FP32-acc TC)** | NVFP4 MoE (`W4A16`/`W4A8`) + Exact-Act `W8A16` / `DF11-EXPREL` / FP32-Acc `FP8-PC` + W4 Group-512 LM Head + CUDA 13.2 Conditional Graphs + `4.75M` L1+L2 KV | **300 / 300** (`LDL=0, STL=0`) | **`+52.7%`** high-hit throughput (`14,920 tok/s` `HH B=32`), **`+48.7% ~ +58.3%`** `B=1` edit (`1,043 tok/s`), **`19/19`** real-world workloads faster than SGLang `v2.7.0`, **`98.55%`** Top-1 vs Original BF16 |

### Core Engineering Principles
- **Zero Python / PyTorch Overhead (`ldd`-Verified)**: Compiles to one native binary (`magnon`) and one CUDA shared library (`libmagnon_engine.so`), linking strictly to `libc`/`libstdc++`, `libcudart.so.13`, and `libcublasLt.so.13`. Deterministic static GPU/pinned arenas eliminate Python GIL stalls, allocator fragmentation, and Triton JIT startup.
- **Zero-Cache Direct Streaming `.safetensors` Loading (`~14.1–14.4 GB/s`)**: Streams HuggingFace `.safetensors` shards directly to GPU with **zero offline pre-packing and zero extra disk cache** via parallel header-only indexing, double-buffered pinned DMA, and zero-spill GPU scatter kernels (`1.38 s` for `19.27 GB` Muse-Glimmer + DFlash2 + 50L ViT; `1.79 s` warm GPU stream for `25.23 GB` Qwen4).
- **Modular Multi-Architecture Runtime**: Cleanly separated `IModelRuntime` (`muse_glimmer_runtime.cpp`, `qwen4_runtime_adapter.cpp`), `HAL` (`backend_sm120.cu`, `backend_sm89.cu`), `Model IR`, pure-Rust multi-dialect tokenizers (`Qwen4` + `Muse` BPE/ATEM), pure-Rust vision preprocessors, and two-tier L1/L2 Radix HiCache scheduler.
- **Strict Zero-Spill & `ncu`/`nsys` Roofline Discipline**: Every custom SM120 (`97/97`) and SM89 (`300/300`) kernel is verified for `LDL=0, STL=0` SASS zero register spills via `scripts/check_zero_spill.sh`.

---

## Muse-Glimmer-1.5-30B-NVFP4 on Blackwell RTX PRO 6000 (`sm_120`)

> **Hardware**: Single **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 188 SMs, 96 GB GDDR7, `1,639.5 GB/s` STREAM, `483 TF` BF16 / `966 TF` FP8 / `1,716 TF` NVFP4 TC, 128 MB L2, 100 KiB SMEM/SM), CUDA `13.2`.
> **Full Stack**: 52L Dense GQA-16 (`32Q/2KV`, 39 SWA-2048 FP8 + 13 Global QAT NVFP4) + Official 5L **DFlash2** (`W=16` non-causal grouped-conv + CandidateSelector + Leviathan lossless stochastic/greedy verify) + **50L ViT-G/14** MXFP8/NVFP4 Vision + **2.10M L1 GPU + 2.66M L2 Host RAM HiCache (`4.76M` total KV)** + Static-Shape Bucketed CUDA Graphs.

### 1. SM120 Custom Kernel Roofline Highlights (`ncu` 35-Metric + Unthrottled Wall Timings)

| Kernel / Workload (`sm_120a`) | Baseline Wall | **Optimized Wall (Default)** | BF16 Fallback | Speedup | Hardware Utilization (`ncu`) |
|---|---:|---:|---:|---:|---|
| **Global Prefill Attn `256K`** (`muse_attn_prefill_ws_k`, `BQ=12`, 4P+12C) | `103.555 ms` | **`32.325 ms`** (`532 TF`) | `54.559 ms` | **`3.20×`** (`1.90×` BF16) | `56.6%` FP8 TC sustained, L2 `69.2→25.4 GB` (`2.72×↓`), **0 SMEM st bank conflicts** |
| **Global Prefill Attn `64K`** (`muse_attn_prefill_ws_k`) | `25.801 ms` | **`7.540 ms`** (`569 TF`) | `13.506 ms` | **`3.42×`** (`1.91×` BF16) | `56.4%` FP8 TC sustained, L2 `17.3→6.4 GB` (`2.70×↓`), **0 SMEM st bank conflicts** |
| **Global / SWA Prefill Attn `4K`** (`muse_attn_prefill_ws_k`) | `0.993 / 0.825 ms` | **`0.265 / 0.294 ms`** | `0.437 / 0.470 ms` | **`3.75× / 2.81×`** | `48.2% / 51.1%` FP8 TC, **0 SMEM st bank conflicts** |
| **Shared-KV Decode Verify `256K` (`B=1, W=16`)** | `1.043 ms` | **`0.159 ms`** | `0.225 ms` | **`6.56×`** (`4.64×` BF16) | L2 `1,206→154 MB` (**`7.84×↓`** — 16 warps share 1 KV tile), **0/0 bank conflicts** |
| **Shared-KV Decode Verify `128K` (`B=1, W=16`)** | `0.535 ms` | **`0.092 ms`** | `0.125 ms` | **`5.82×`** (`4.28×` BF16) | L2 `620→117 MB` (`5.29×↓`), **0/0 bank conflicts** |
| **Decode Attention `128K` (`B=1, W=1`)** (`muse_attn_decode_w1_k`) | `0.085 ms` | **`0.036 ms`** | `0.036 ms` | **`2.36×`** | DRAM `20.4%→42.8%`, `1,049 GB/s` incl. combine |
| **Draft Non-Causal SWA-2048 (`B=1 / B=8`)** (16-way Split-KV) | `0.129 / 0.129 ms` | **`0.013 / 0.072 ms`** | Same | **`9.92× / 1.79×`** | 128 CTAs across 188 SMs, XOR-Swizzle `ldmatrix` |
| **Fused On-The-Fly W4A16 `qkvg` / `o` (`M=64`)** (`nvfp4_w4a16_mma_tiled_k`) | `0.135 / 0.045 ms` | **`0.033 / 0.017 ms`** | Same | **`4.09× / 2.65×`** | DRAM RD `158→45 MB` (`3.55×↓`), 0 HBM dequant write, **0 SMEM st conflicts** |
| **Fused On-The-Fly W4A16 `qkvg` / `o` (`M=32`)** | `0.039 / 0.022 ms` | **`0.021 / 0.013 ms`** | Same | **`1.86× / 1.69×`** | `955 GB/s` effective, DRAM `35.7%→63.0%` |
| **Fused On-The-Fly W4A16 `lm_head` (`M=64, 202K vocab`)** | `3.375 ms` | **`0.807 ms`** (`935 GB/s`) | Same | **`4.18×`** | `LDG.E.128` `W_q` + 32B-coalesced `uint2` `W_sf` (`BK=512`), **0 spills** |
| **Dynamic MXFP8 `qkvg` / `o` (`M=4096`, `VEC32_UE8M0`)** | `1.103 / 0.517 ms` | **`0.669 / 0.307 ms`** | `1.103 / 0.517 ms` | **`1.65× / 1.68×`** | **`709 / 727 TF`** effective incl. quant+dequant+swizzle (`78.4%` MXFP8 TC) |

### 2. Full-Engine End-to-End Performance (`nsys --cuda-graph-trace=node` & HTTP Production Server)

#### A. Cold Prefill Scaling & Long-Context Needle Recall (`4.6K → 427.5K`, Needle @ 15% Depth, Vision + DFlash2 ON)

| Context Length | Passcode | Baseline Prefill (TTFT) | **Optimized Prefill (TTFT)** | Prefill Speedup | Decode (`W=16`) B→A | Recall |
|---:|---|---:|---:|---:|---:|:-:|
| **`4,568 tok`** | `ORION-4821` | `11,813 tok/s` (`0.39 s`) | **`14,891 tok/s`** (`0.31 s`) | **`1.26×`** | `165.3 → 485.1 tok/s` (**`2.93×`**) | **PASS** |
| **`35,166 tok`** | `TITAN-9374` | `10,501 tok/s` (`3.35 s`) | **`14,345 tok/s`** (`2.45 s`) | **`1.37×`** | `209.3 → 484.3 tok/s` (**`2.31×`**) | **PASS** |
| **`70,169 tok`** | `VEGA-6159` | `8,616 tok/s` (`8.14 s`) | **`12,929 tok/s`** (`5.43 s`) | **`1.50×`** | `220.6 → 322.4 tok/s` (**`1.46×`**) | **PASS** |
| **`140,184 tok`** | `LYRA-2846` | `6,231 tok/s` (`22.50 s`) | **`10,724 tok/s`** (`13.07 s`) | **`1.72×`** | `166.8 → 346.7 tok/s` (**`2.08×`**) | **PASS** |
| **`280,186 tok`** | `DRACO-7503` | `3,963 tok/s` (`70.70 s`) | **`7,914 tok/s`** (`35.40 s`) | **`2.00×`** | `164.7 → 360.8 tok/s` (**`2.19×`**) | **PASS** |
| **`427,460 tok`** | `NOVA-8612` | `2,859 tok/s` (`149.52 s`) | **`6,111 tok/s`** (`69.95 s`) | **`2.14×`** | `91.6 → 242.7 tok/s` (**`2.65×`**) | **PASS** |

#### B. Concurrent Throughput & `nsys` Whole-Engine Ledger (`B = 1 .. 64`)

| Scenario | GPU Kernel Time (`nsys`) | Launches (`nsys`) | End-to-End Throughput | Peak Steady Decode |
|---|---:|---:|---:|---:|
| **`B=1` Real-World HTTP** (`edit_verbatim / math_reasoning`, `t=0`) | — | — | **`727.4 / 584.2 tok/s`** | **`1,090.1 / 655.6 tok/s`** (`AL=14.4`) |
| **`B=1` Stochastic Leviathan** (`code / math / edit`, `t=1.0, p=0.95`) | — | — | **`428.0 / 473.5 / 529.7 tok/s`** | **`464.4 / 519.0 / 669.9 tok/s`** |
| **`B=8` DFlash2 `W=16`** (200 tok/req / `nsys_batch_b8`) | `3,382 → 2,270 ms` (**`1.49×`**) | `112K → 80K` (`1.40×↓`) | **`1,032.5 tok/s`** (`129.1/req`) | **`1,804.8 tok/s`** |
| **`B=32` Auto-Bypass `W=1`** (200 tok/req / `nsys_batch_b32`) | `4,995 → 3,334 ms` (**`1.50×`**) | `215K → 136K` (`1.58×↓`) | **`1,917.7 tok/s`** (`59.9/req`) | **`2,444.8 tok/s`** |
| **`B=64` Auto-Bypass `W=1`** (200 tok/req / `nsys_batch_b64`) | `11,101 → 5,182 ms` (**`2.14×`**) | `453K → 187K` (`2.42×↓`) | **`3,199.4 tok/s`** (`3.71s`, **`2.64×`**) | **`4,455.4 tok/s`** (`50.0/req`, **0 leaks**) |

#### C. Head-to-Head vs Latest SGLang (`main` + PR `#59635`, Same GPU & Identical Datasets)

> Tested back-to-back on quiet RTX PRO 6000 against `sgl-project/sglang` `main` (`d3297a1dd9`) + official Muse Glimmer 1.5 PR `#59635` (`cc2621c010`, `flashinfer 0.7.8`, `sglang-kernel 0.4.12`) across 3 SGLang configs (all `--language-model-only --context-length 524288 --mem-fraction-static 0.80 --max-running-requests 64`; SGLang OOMs on CUDA Graph `kv_indices` at default `1M` context). Magnon runs with **50L ViT-G/14 Vision + 16 GiB L2 HiCache enabled**.

| Benchmark / Metric | **Magnon (Default)** | SGLang S1 (`fp8_e4m3`, default `marlin`) | SGLang S2 (`nvfp4` PR59635, `marlin`+XQA) | SGLang S3 (`fp8_e4m3`, `flashinfer_cutlass` W4A4) | Magnon vs S1 (Default) / S3 |
|---|---:|---:|---:|---:|---:|
| **Cold Startup to `/health`** | **`2.06 s`** | `478.9 s` *(1st JIT)* | `65.26 s` *(warm JIT)* | `151.65 s` *(autotune)* | **`31.7×`** *(warm)* 🏆 |
| **VRAM Used / Free (96 GB)** | **`37.4 / 59.8 GB`** *(+50L ViT)* | `95.1 / 2.2 GB` *(text-only)* | `90.4 / 6.8 GB` *(text-only)* | `94.9 / 2.3 GB` *(text-only)* | **`-57.7 GB` VRAM** 🏆 |
| **Cold Prefill `4.6K / 70K / 140K`** | **`14,891 / 12,929 / 10,724`** | `5,898 / 5,129 / 4,512` | `5,765 / 5,001 / 4,412` | `12,127 / 9,227 / 7,539` | **`2.38–2.52×` / `1.23–1.42×`** 🏆 |
| **Cold Prefill `280K / 427.5K`** | **`7,914 / 6,111 tok/s`** | `3,657 / 3,091` | `3,605 / 3,235` | `5,470 / 4,264` | **`1.98–2.16×` / `1.43–1.45×`** 🏆 |
| **`B=1` `t=0` Decode (`edit / math / code`)** | **`1,090 / 656 / 253 tok/s`** | `924 / 601 / 197` | `913 / 506 / 233` | `956 / 571 / 275` | **`1.09–1.28×`** 🏆 |
| **`B=1` `t=1.0, p=0.95` (`code / math / edit`)** | **`464 / 519` / `670 tok/s`** | `159–250 / 391–476 / 777–938` | `183–232 / 522–562 / 810–901` | `210–222 / 494–547 / 821–1,008` | **`2.93×` code, `1.33×` math vs S1** |
| **Concurrent `B=8` / `B=32` / `B=64`** | **`1,033 / 1,918 / 3,199 tok/s`** | `642 / 1,082 / 1,130` | `612 / 988 / 1,090` | `774–840 / 1,766 / 1,973–2,010` | **`1.61× / 1.77× / 2.83×`** *(vs S1)* 🏆 |
| **Golden 265-Step TF vs W4A16+BF16** | `262/265 (98.87%)`, `max 0.356` | **`265/265 (100%)`** *(W4A16)* | `263/265 (99.25%)` *(W4A16)* | `262/265 (98.87%)`, `max 0.566` | **Ties S3 W4A4, lower max err** |
| **Golden 264-Step TF vs QAT & 427K Needle** | **`261/264 (98.86%)`**, **`6/6`** | `261/264 (98.86%)`, `6/6` | `261/264 (98.86%)`, `6/6` | `259/264 (98.11%)`, `6/6` | **Ties S1/S2, beats S3 W4A4** 🏆 |

### 3. Muse-Glimmer Accuracy & Functional Verification

| Audit Gate | Result | Measured Metrics |
|---|---:|---|
| **3-Ref Golden Greedy (`audit-bf16`, `W4A16+BF16KV`, `FP8 Attn + MXFP8 QKVG/O`)** | **PASS** | **Top-1 `265/265 (100.00%)`**, **Top-5 `265/265 (100.00%)`**, **Mean `\|d_logprob\| = 0.00426`** |
| **QAT Teacher-Forced (`W4A16 + NVFP4 Global + FP8 SWA`, `FP8 Attn + MXFP8 QKVG/O`)** | **PASS** | **Top-1 `262/264 (99.24%)`**, **Top-5 `264/264 (100.00%)`**, **Mean `\|d_logprob\| = 0.01839`** |
| **Long-Context Needle Recall (`4.6K → 427.5K`, Needle @ 15%)** | **PASS** | **`6/6 (100%)`** exact secret passcode recall, **0 KV/Mamba/L2 leaks** |
| **Pure-Rust Muse Tokenizer & Chat Dialect (`verify-tokenizer`)** | **PASS** | **`12/12` raw + `7/7` chat = `100% BIT-EXACT`** (`235 ms` load) |
| **Full 10-Endpoint HTTP/SSE Suite (50L ViT-G/14 Vision, ATEM Tools, Anthropic `/v1/messages`)** | **PASS** | **`10/10` PASS** (`"Red and blue"` exact ViT, `get_weather` ATEM tool call, Leviathan verify) |
| **L2 Host RAM HiCache (`tests/test_hicache.py --max-tokens 160`)** | **PASS** | **`\|dlp0\| = 0.0000000`** bit-exact L2→L1 restore (`224.6 ms` vs `496.1 ms` cold), `B=4`/`B=8` churn 100% PASS, 0 leaks |
| **SASS Zero-Spill Gate & C++/Rust Unit Tests** | **PASS** | **`97/97` SM120 kernels `0` spills**; `ctest` **3/3 PASS**; `cargo test --release --workspace` **5/5 PASS** |

---

## Qwen4-35B-A3B-NVFP4 on Unlocked RTX 4090 48GB (`sm_89`)

> **Test Environment**: Single unlocked **RTX 4090 48GB (`sm_89`, unlocked FP32-acc Tensor Cores)**, Intel i7-13700KF (24T), 62.5 GiB RAM, SATA SSD (`~540 MB/s`), CUDA `13.2`, quiet GPU (`0 MiB` before launch).
> **Apples-to-Apples Protocol**: Head-to-head vs [`sglang-Qwen4-35B-A3B-4090`](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090) (`v2.7.0`) serving **`Qwen4-35B-A3B-NVFP4` + `DFlash2-FP8`** (`FP4` KV, `BF16` ReplaySSM, `B=32`, Suffix Mode 1A + `B=1 W=8` Tree Verify + `W=1` Auto-Bypass) on identical prompts and benchmark scripts (`bench_true_hh.py` & `eval_realworld.py`). **All 300/300 SM89 kernels verified 0 register spills with zero regression.**

### 1. Model Loading, Startup & KV Cache Capacity

| Metric | SGLang `v2.7.0` | **Magnon (Native C++/Rust)** | Advantage |
|---|---:|---:|---:|
| **Direct `.safetensors` Weight Load (`0` Extra Disk)** | `111.43 s` | **`1.79 s` warm GPU (`14.06 GB/s`, `14.8 ms` index)** / **`~15–20 s` full clean warm** | **`6–9×` faster, `0` extra disk** 🏆 |
| **HTTP `/health` Ready (`serve` warm)** | `179.0 s` | **`~16–20 s` clean 64 GB RAM** *(incl. 17 pre-captured CUDA Graphs in `548 ms`)* | **`~9×` faster** 🏆 |
| **L1 Pure-VRAM GPU KV Cache (`B=32`, FP4)** | `1,930,000 tok` | **`2,445,880 tok`** *(`14.09 GB`, `707 MiB` VRAM safety margin)* | **`+26.7%` pure GPU KV** 🏆 |
| **L2 Host RAM HiCache (Two-Tier Radix)** | `~2,895,000 tok` | **`2,305,736 tok` + `70` Mamba slots** *(`16 GiB` lazy mmap, `0` GPU VRAM)* | **`4.75M` combined L1+L2** 🏆 |

### 2. High-Hit Speculative Scaling (`bench_true_hh.py --bs 1 10 24 32 --max-tokens 512`)

| Batch Size (`al = 8.000`) | SGLang `v2.7.0` (`tok/s`) | **Magnon (`tok/s`)** | Magnon `ms/step` | Speedup vs SGLang |
|---|---:|---:|---:|---:|
| **`HH B=1`** | `771.7` | **`1,159.7`** | `6.90 ms` | **`+50.3%`** 🏆 |
| **`HH B=10`** | `4,572.2` | **`6,983.3`** | `11.46 ms` | **`+52.7%`** 🏆 |
| **`HH B=24`** | `8,760.0` | **`12,937.7`** | `14.84 ms` | **`+47.7%`** 🏆 |
| **`HH B=32`** | `9,771.6` | **`14,919.9`** | `17.16 ms` | **`+52.7%`** 🏆 |

### 3. Real-World Production Suite (`eval_realworld.py`, 19/19 Faster vs SGLang `v2.7.0`)

| Workload (`Qwen4-35B-A3B-NVFP4 + DFlash2-FP8`) | SGLang `v2.7.0` (`tok/s`) | **Magnon (`tok/s`)** | Delta vs SGLang |
|---|---:|---:|---:|
| **Code/JSON/Config/Doc Edit `B=1` (`edit_t0 / edit_t1`)** | `701.3 / 649.5` | **`1,042.6 / 1,028.2`** | **`+48.7% / +58.3%`** 🏆 |
| **`B=1` Technical Prose / CN Creative (`b1_prose / b1_creative_cn`)** | `257.3 / 199.8` | **`351.2 / 258.9`** | **`+36.5% / +29.6%`** 🏆 |
| **`B=1` Thinking Math / CN+Code (`b1_math / b1_cn_code`)** | `557.1 / 542.0` | **`680.4 / 575.5`** *(pk `712 / 787`)* | **`+22.1% / +6.2%`** 🏆 |
| **Daily Production 11 Prompts (`daily_t0 / daily_t1`)** | `322.9 / 244.1` | **`434.8 / 322.2`** | **`+34.7% / +32.0%`** 🏆 |
| **Daily Concurrent Warmed `B=8` (`daily_b8_warmed`, `temp=1`)** | `791.0` | **`865.2`** | **`+9.4%`** 🏆 |
| **Unshared Coding `B=10 / B=24 / B=32`** | `1,640.4 / 2,679.7 / 3,071.2` | **`1,731.2 / 2,981.6 / 3,242.2`** | **`+5.5% / +11.3% / +5.6%`** 🏆 |
| **Low-Accept Prose `B=10 / B=32` (`W=1` Bypass)** | `881.8 / 1,793.8` | **`1,133.2 / 2,553.4`** | **`+28.5% / +42.3%`** 🏆 |
| **Eval Unshared High-Hit `B=1 / B=10 / B=32`** | `714.4 / 4,286.6 / 9,839.5` | **`839.0 / 5,549.3 / 11,412.5`** | **`+17.4% / +29.5% / +16.0%`** 🏆 |
| **Cold Long Prefill `95K / 110K`** | `27,703.4 / 27,405.1` | **`28,407.6 / 28,204.1`** | **`+2.5% / +2.9%`** 🏆 |

### 4. Qwen4 Accuracy Audit (vs Original BF16 Reference)
- **Tokenizer**: `15/15` raw + `5/5` chat = **`100% BIT-EXACT`** (`30.3 ms` load).
- **Logits vs Original BF16**: **`98.55%` Top-1 (`272/276`) / `100.00%` Top-5** (`BF16 KV + FP32 SSM`); **`98.19%` Top-1 / `100.00%` Top-5, `Mean |d_logprob| = 0.02999`** (Serve `FP4 KV + BF16 SSM`).
- **DFlash2-FP8 / Vision / HiCache / SASS**: `4/6` exact golden DFlash2 (`898 tok/s`), Vision exact match (`" Red and blue."`), HiCache `|dlp0| = 0.0000000` (`2.90×` restore), **`300/300` SM89 kernels `0` spills**.

---

## 1. Weights & Prerequisites

| Model | Source / Notes |
|---|---|
| **Muse-Glimmer-1.5-30B-NVFP4** + **Muse-Glimmer-1.5-30B-NVFP4-assistant** (DFlash2 `W=16`) | Blackwell **RTX PRO 6000 (`sm_120`, 96 GB)**: `17.4 GB` target + `1.87 GB` DFlash2 + 50L ViT-G/14, `2.10M` L1 + `2.66M` L2 HiCache (`4.76M` total KV). |
| **Qwen4-35B-A3B-NVFP4** ([ModelScope](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-NVFP4) / [HF](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)) + **DFlash2-FP8** ([ModelScope](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) / [HF](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)) | Unlocked **RTX 4090 48GB (`sm_89`)** *(unlock full FP32-acc TC via [gpu-unlock-ada](https://github.com/JustAResearcher/gpu-unlock-ada))*: `25.2 GB` GPU + `20.5 GB` UVA PLE, `2.45M` L1 + `2.31M` L2 HiCache (`4.75M` total KV). |

---

## 2. Build from Source (Pure C++20/CUDA + Rust, Zero Python)

Requirements: Linux x86_64, CUDA Toolkit **13.0+** (`nvcc` + `libcublasLt`), `cmake` + `ninja` + `g++ 13`, Rust toolchain (`cargo`, Rust 2024 edition). **No Python, Conda, PyTorch, or Triton required.**

```bash
git clone https://github.com/yhfgyyf/magnon.git
cd magnon

# 1. Build C++20 / CUDA / Inline PTX native engine (libmagnon_engine.so)
#    Use -DMAGNON_CUDA_ARCHS=120a for Blackwell RTX PRO 6000 (sm_120),
#    or  -DMAGNON_CUDA_ARCHS=89   for RTX 4090 (sm_89).
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DMAGNON_CUDA_ARCHS=120a \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build -j$(nproc)

# 2. Verify strict zero register spills (LDL=0, STL=0)
#    SM120 (97/97 kernels):
for f in build/CMakeFiles/magnon_engine.dir/engine/kernels/sm120/*.cu.o; do
  bash scripts/check_zero_spill.sh "$f"
done
#    SM89 (300/300 kernels, when built with -DMAGNON_CUDA_ARCHS=89):
#    bash scripts/check_zero_spill.sh build/libmagnon_engine.so

# 3. Build pure-Rust CLI, loader, tokenizer, scheduler & HTTP/SSE server
MAGNON_ENGINE_BUILD_DIR=$PWD/build cargo build --release --workspace
```

---

## 3. Launch Server (Zero-Cache Direct `.safetensors`)

```bash
export LD_LIBRARY_PATH="$PWD/build:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Option A: Muse-Glimmer-1.5-30B-NVFP4 + Official DFlash2 (W=16) + 50L ViT on Blackwell RTX PRO 6000 (sm_120)
./target/release/magnon serve \
  --model-dir ./models/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft-dir ./models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --served-model-name Muse-Glimmer-1.5-30B-NVFP4 \
  --max-running-requests 64 \
  --host 0.0.0.0 --port 30000

# Option B: Qwen4-35B-A3B-NVFP4 + DFlash2-FP8 (W=8) on RTX 4090 48GB (sm_89)
./target/release/magnon serve \
  --model-dir ./models/Qwen4-35B-A3B-NVFP4 \
  --draft-dir ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --host 0.0.0.0 --port 30000
```

Supported endpoints: `/v1/chat/completions` (streaming SSE, OpenAI & ATEM tool calls, `reasoning_content`, `logprobs`/`top_logprobs`, multimodal base64/URL images), `/v1/completions`, `/v1/responses` (full OpenAI Responses SSE lifecycle), `/v1/messages` & `/v1/messages/count_tokens` (full Anthropic Messages API + SSE + `thinking` + `tool_use` + images), `/generate`, `/v1/models`, `/server_info`, `/v1/loads`, `/flush_cache`, `/health`, `/metrics`.

> **Runtime Toggles** (optimal defaults enabled out-of-the-box):
> - **SM120 (Muse-Glimmer)**: `MAGNON_ATTN_FP8=0|1` (default auto: FP8 TC on quantized KV, lossless BF16 TC on `--kv-dtype bf16`), `MAGNON_QKVG_FP8=0|1` (default `1`, hardware MXFP8 `VEC32_UE8M0` for `M>256`), `MAGNON_W4A16_MAX_M` (default `256`, fused on-the-fly W4A16 cutoff), `MAGNON_RAGGED_PREFILL=0|1` (default `1`), `MAGNON_MLP_TILE_M` (default `4096`), `--kv-dtype nvfp4_swa_fp8|bf16`, `--hicache-host-gb`.
> - **SM89 (Qwen4)**: `MAGNON_VRAM_RESERVE_MB` (`700`), `MAGNON_HICACHE_HOST_GB` (auto up to `16 GiB`), `MAGNON_W8A16_DENSE=0|1|2` (`2`), `MAGNON_FP8_PREFILL=0|2|3|4` (`4`, `FAST_ACCUM=0`), `MAGNON_NO_DF11=1`, `MAGNON_NO_W4_LMHEAD=1`, `MAGNON_NO_CUDA_GRAPH=1`, `MAGNON_NO_TREE_VERIFY=1`.

---

## Architecture & Repository Layout

```text
magnon/
├── crates/
│   ├── magnon-cli/        # Unified CLI: pack | bench-load | serve | verify-tokenizer | audit-bf16 | audit-dflash2 | audit-vision
│   ├── magnon-server/     # axum HTTP/SSE OpenAI + Anthropic + SGLang API server + Prometheus /metrics
│   ├── magnon-scheduler/  # Continuous batching + Ragged Short Prefill (incl. prefix-to-ckpt) + Two-Tier L1/L2 Radix HiCache
│   ├── magnon-tokenizer/  # Pure-Rust multi-model BPE & chat dialects (Qwen4 + Muse-Glimmer/ATEM), thinking & tool parsers
│   ├── magnon-vision/     # Pure-Rust multimodal image resize/patchify/RoPE preprocessing (Qwen4 27L ViT + Muse 50L ViT-G/14)
│   ├── magnon-loader/     # Direct streaming .safetensors + GPU scatter + hybrid Page-Cache/O_DIRECT loader
│   └── magnon-ffi/        # Safe Rust bindings over Magnon C ABI
├── engine/
│   ├── include/magnon/    # C ABI (c_api.h), HAL, Model IR, IModelRuntime interface, SM89 & SM120 kernel headers
│   ├── src/core/          # Static arenas, thin model-agnostic C ABI dispatch, L2 Host HiCache
│   ├── src/models/
│   │   ├── muse_glimmer/  # Muse-Glimmer-1.5-30B-NVFP4 runtime + Official DFlash2 (W=16) + 50L ViT-G/14 + 4-bucket Graphs
│   │   └── qwen4_nvfp4/   # Qwen4-35B-A3B-NVFP4 runtime adapter + DFlash2-FP8 (W=8) + CUDA 13.2 Conditional Graphs + 27L ViT
│   └── kernels/
│       ├── sm120/         # 97 zero-spill Blackwell kernels (WS FP8/BF16 Prefill, Shared-KV Decode, Fused W4A16, MXFP8, W4A4, DFlash2, 50L ViT)
│       └── sm89/          # 300 zero-spill Ada kernels (NVFP4 MoE, W8A16/DF11, W4 LM Head, QSA 1M, GDN, DFlash2, HiCache, Tree, ViT)
├── scripts/               # check_zero_spill.sh (SASS LDL/STL audit), sync_and_build_tc.sh
├── tests/                 # HTTP/SSE & L2 HiCache tests, Golden fixtures & C++ kernel parity tests (test_sm120_nvfp4_parity, test_df11_parity, test_moe_parity)
├── NOTES_MUSE_SM120.md    # Full Blackwell SM120 porting, nsys/ncu roofline & optimization log
└── NOTES.md               # Full Qwen4 SM89 engineering & benchmark log
```

---

## 4. Verification, Accuracy Audits & Unit Tests

```bash
export LD_LIBRARY_PATH="$PWD/build:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 1. C++ CUDA unit parity tests & Rust workspace tests
ctest --test-dir build --output-on-failure
MUSE_MODEL_DIR=./models/Muse-Glimmer-1.5-30B-NVFP4 cargo test --release --workspace

# 2. Muse-Glimmer-1.5-30B-NVFP4 (SM120) load, tokenizer, 3-ref accuracy & DFlash2 audits
./target/release/magnon bench-load --model-dir ./models/Muse-Glimmer-1.5-30B-NVFP4 --draft-dir ./models/Muse-Glimmer-1.5-30B-NVFP4-assistant
./target/release/magnon verify-tokenizer --model-dir ./models/Muse-Glimmer-1.5-30B-NVFP4 --golden tests/golden_muse_tokenizer.json
./target/release/magnon audit-bf16 --model-dir ./models/Muse-Glimmer-1.5-30B-NVFP4 --golden tests/golden_muse_ref.json --kv-dtype bf16 --mlp-quant bf16 --ref-key cases_w4a16_bf16kv
./target/release/magnon audit-dflash2 --model-dir ./models/Muse-Glimmer-1.5-30B-NVFP4 --draft-dir ./models/Muse-Glimmer-1.5-30B-NVFP4-assistant --golden tests/golden_muse_ref.json --kv-dtype nvfp4_swa_fp8 --ref-key cases_qat_nvfp4glob_bf16swa

# 3. Qwen4-35B-A3B-NVFP4 (SM89) audits & 10-endpoint HTTP/SSE test
./target/release/magnon audit-bf16 --model-dir ./models/Qwen4-35B-A3B-NVFP4 --golden ./golden_bf16_ref.json --fp4-kv --bf16-ssm --teacher-force
bash tests/test_server_m2.sh
```

## License

Apache License 2.0 (see [LICENSE](LICENSE)).
