# Magnon

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Stack: Rust + C++20 + CUDA/PTX](https://img.shields.io/badge/Stack-Rust%20%2B%20C%2B%2B20%20%2F%20CUDA%20%2F%20PTX-red.svg)](#架构与目录结构)
[![Zero Python / PyTorch](https://img.shields.io/badge/Runtime-Zero%20Python%20%2F%20PyTorch-brightgreen.svg)](#架构与目录结构)
[![SM120 Kernels: 97/97 Zero Spill](https://img.shields.io/badge/SM120%20Kernels-97%2F97%20Zero%20Spill-success.svg)](#muse-glimmer-15-30b-nvfp4--blackwell-rtx-pro-6000-sm_120)
[![SM89 Kernels: 300/300 Zero Spill](https://img.shields.io/badge/SM89%20Kernels-300%2F300%20Zero%20Spill-success.svg)](#qwen4-35b-a3b-nvfp4--已解锁-rtx-4090-48gb-sm_89)

**[English](README.md)** | **中文**

**Magnon** 是完全从底层重构的纯原生 **C++20 / CUDA / Inline PTX + Rust** 大模型与多模态推理引擎，**彻底移除 Python、PyTorch（`libtorch`）、`transformers`、Triton 与 SGLang 运行时开销**。基于模块化解耦的 **`HAL` + `Model IR` + `IModelRuntime` + `KernelRegistry`** 架构，现已全面覆盖 **Blackwell (`sm_120`)** 与 **Ada Lovelace (`sm_89`)** 双架构显卡，完整支持纯文本、视觉多模态、官方 `DFlash2` 投机解码、工具调用（OpenAI / ATEM）、Thinking 思考分离、两级 L1/L2 Radix HiCache 及 OpenAI / Anthropic / SGLang 全套 HTTP/SSE API。

---

## 支持模型与硬件平台

| 模型架构 | 目标显卡 | 核心量化与投机加速栈 | 零溢出内核 | 核心实测亮点 |
|---|---|---|---:|---|
| **[Muse-Glimmer-1.5-30B-NVFP4](#muse-glimmer-15-30b-nvfp4--blackwell-rtx-pro-6000-sm_120)** *（52L 稠密 GQA-16 + 50L ViT-G/14 视觉 + 官方 DFlash2 `W=16`）* | **NVIDIA RTX PRO 6000 Blackwell（`sm_120`, 96 GB GDDR7）** | NVFP4 W4A4（`1,716 TF`）/ 在线融合 W4A16 + 硬件动态 **MXFP8**（`966 TF`）+ **FP8-E4M3 TC** Warp-Specialized 注意力（`569 TF`）+ QAT NVFP4 Global KV / FP8 SWA-2048 + `4.76M` L1+L2 KV | **97 / 97**（`LDL=0, STL=0`） | **`1.38 s`** NVMe 直读（`14.1 GB/s`）、`B=1` 编辑 **`610 tok/s`**、`B=64` 峰值 **`4,455 tok/s`** / 端到端 **`3,182 tok/s`**、**`6/6` 427.5K 大海捞针**（427K Prefill `6,135 tok/s`，280K Decode `320 tok/s`）、**`265/265 (100%)`** 贪婪一致性 |
| **[Qwen4-35B-A3B-NVFP4](#qwen4-35b-a3b-nvfp4--已解锁-rtx-4090-48gb-sm_89)** *（MoE + GDN + 1M QSA + 27L BF16 视觉 + DFlash2-FP8 `W=8`）* | **已解锁 RTX 4090 48GB（`sm_89`, 全速 FP32 累加 TC）** | NVFP4 MoE（`W4A16`/`W4A8`）+ Exact-Act `W8A16` / `DF11-EXPREL` / 全速 FP32 累加 `FP8-PC` + W4 Group-512 LM Head + CUDA 13.2 条件图 + `4.75M` L1+L2 KV | **300 / 300**（`LDL=0, STL=0`） | 高命中吞吐领先 SGLang `v2.7.0` **`+52.7%`**（`HH B=32` `14,920 tok/s`）、`B=1` 编辑 **`+48.7% ~ +58.3%`**（`1,043 tok/s`）、**`19/19`** 真实场景全面领先、对标原版 BF16 **`98.55%`** Top-1 |

### 底层架构特性
- **纯原生零 Python / PyTorch 开销（`ldd` 严格验证）**：仅编译为单个原生可执行文件（`magnon`）与单个 CUDA 动态库（`libmagnon_engine.so`），只链接标准 `libc`/`libstdc++`、`libcudart.so.13` 与 `libcublasLt.so.13`，静态单次分配 Arena 彻底消除 Python GIL、显存碎片与 Triton JIT 冷启动开销。
- **零额外磁盘直读 `.safetensors` 流式加载（`~14.1–14.4 GB/s`）**：无需离线预打包缓存，通过并行无 `Value` 头文件索引、64 MB 锁页双缓冲 DMA 与零溢出 GPU Scatter 核直接流式加载权重（Muse-Glimmer + DFlash2 + 50L ViT `19.27 GB` 仅 **`1.38 s`**；Qwen4 `25.23 GB` GPU 权重热读仅 **`1.79 s`**）。
- **模块化多模型/多架构扩展**：清晰解耦 `IModelRuntime`（`muse_glimmer_runtime.cpp`、`qwen4_runtime_adapter.cpp`）、`HAL`（`backend_sm120.cu`、`backend_sm89.cu`）、`Model IR`、纯 Rust 多方言分词器（`Qwen4` + `Muse` BPE/ATEM）、纯 Rust 视觉预处理及两级 L1/L2 Radix HiCache 连续批处理调度器。
- **严格零寄存器溢出 & `ncu`/`nsys` Roofline 闭环**：全部 SM120（`97/97`）与 SM89（`300/300`）自研内核均通过 `scripts/check_zero_spill.sh` 审计，严格满足 `LDL=0, STL=0`。

---

## Muse-Glimmer-1.5-30B-NVFP4 · Blackwell RTX PRO 6000 (`sm_120`)

> **测试环境**：单卡 **NVIDIA RTX PRO 6000 Blackwell**（`sm_120`，188 SMs，96 GB GDDR7，实测 STREAM `1,639.5 GB/s`，`483 TF` BF16 / `966 TF` FP8 / `1,716 TF` NVFP4 TC，128 MB L2，100 KiB SMEM/SM），CUDA `13.2`。
> **完整功能栈**：52 层稠密 GQA-16（`32Q/2KV`，39 层 SWA-2048 FP8 + 13 层 Global QAT NVFP4）+ 官方 5 层 **DFlash2**（`W=16` 非因果分组卷积 + CandidateSelector + Leviathan 无损随机/贪婪验证）+ **50 层 ViT-G/14** MXFP8/NVFP4 视觉塔 + **`2.10M` L1 GPU + `2.66M` L2 内存 HiCache（合计 `4.76M` KV）** + 四档静态分桶 CUDA Graph。

### 1. SM120 自研算子 Roofline 优化成果（`ncu` 35 指标 + 无节流 Wall Time）

| 算子 / 场景（`sm_120a`） | 优化前 Wall | **优化后 Wall（默认）** | BF16 回退 | 加速比 | 硬件利用率实测（`ncu`） |
|---|---:|---:|---:|---:|---|
| **Global 长上下文 Prefill `256K`**（`muse_attn_prefill_ws_k`, `BQ=12`, 4P+12C） | `103.555 ms` | **`32.325 ms`**（`532 TF`） | `54.559 ms` | **`3.20×`**（BF16 `1.90×`） | FP8 TC 持续 **`56.6%`**，L2 `69.2→25.4 GB`（`2.72×↓`），**0 SMEM 写冲突** |
| **Global 长上下文 Prefill `64K`**（`muse_attn_prefill_ws_k`） | `25.801 ms` | **`7.540 ms`**（`569 TF`） | `13.506 ms` | **`3.42×`**（BF16 `1.91×`） | FP8 TC 持续 **`56.4%`**，L2 `17.3→6.4 GB`（`2.70×↓`），**0 SMEM 写冲突** |
| **Global / SWA Prefill `4K`**（`muse_attn_prefill_ws_k`） | `0.993 / 0.825 ms` | **`0.265 / 0.294 ms`** | `0.437 / 0.470 ms` | **`3.75× / 2.81×`** | FP8 TC `48.2% / 51.1%`，**0 SMEM 写冲突** |
| **Shared-KV Decode Verify `256K`（`B=1, W=16`）** | `1.043 ms` | **`0.159 ms`** | `0.225 ms` | **`6.56×`**（BF16 `4.64×`） | L2 `1,206→154 MB`（**`7.84×↓`**，16 Warp 共享 1 份 KV），**0/0 读写冲突** |
| **Shared-KV Decode Verify `128K`（`B=1, W=16`）** | `0.535 ms` | **`0.092 ms`** | `0.125 ms` | **`5.82×`**（BF16 `4.28×`） | L2 `620→117 MB`（`5.29×↓`），**0/0 读写冲突** |
| **Decode 注意力 `128K`（`B=1, W=1`）**（`muse_attn_decode_w1_k`） | `0.085 ms` | **`0.036 ms`** | `0.036 ms` | **`2.36×`** | DRAM `20.4%→42.8%`，含 Combine 有效 `1,049 GB/s` |
| **Draft 非因果 SWA-2048（`B=1 / B=8`）**（16-way Split-KV） | `0.129 / 0.129 ms` | **`0.013 / 0.072 ms`** | 同左 | **`9.92× / 1.79×`** | 128 CTA 铺满 188 SM，XOR-Swizzle `ldmatrix` |
| **在线融合 W4A16 `qkvg` / `o`（`M=64`）**（`nvfp4_w4a16_mma_tiled_k`） | `0.135 / 0.045 ms` | **`0.033 / 0.017 ms`** | 同左 | **`4.09× / 2.65×`** | DRAM 读 `158→45 MB`（`3.55×↓`），0 HBM 反量化写回，**0 SMEM 写冲突** |
| **在线融合 W4A16 `qkvg` / `o`（`M=32`）** | `0.039 / 0.022 ms` | **`0.021 / 0.013 ms`** | 同左 | **`1.86× / 1.69×`** | 有效带宽 `955 GB/s`，DRAM `35.7%→63.0%` |
| **在线融合 W4A16 `lm_head`（`M=64, 202K` 词表）** | `3.375 ms` | **`0.807 ms`**（`935 GB/s`） | 同左 | **`4.18×`** | `LDG.E.128` `W_q` + 32B 全合并 `uint2` `W_sf`（`BK=512`），**0 溢出** |
| **硬件动态 MXFP8 `qkvg` / `o`（`M=4096`, `VEC32_UE8M0`）** | `1.103 / 0.517 ms` | **`0.669 / 0.307 ms`** | `1.103 / 0.517 ms` | **`1.65× / 1.68×`** | 含双向在线量化有效算力 **`709 / 727 TF`**（`78.4%` MXFP8 TC） |

### 2. 全引擎端到端性能（`nsys --cuda-graph-trace=node` 与 HTTP 实测）

#### A. 超长上下文冷启动 Prefill 扩展与大海捞针召回（`4.6K → 427.5K`，Needle 位于 15% 深度，Vision + DFlash2 全开）

| 上下文长度 | 校验码 | 优化前 Prefill（TTFT） | **优化后 Prefill（TTFT）** | Prefill 提速 | Decode（`W=16`）前→后 | 召回 |
|---:|---|---:|---:|---:|---:|:-:|
| **`4,568 tok`** | `ORION-4821` | `11,813 tok/s`（`0.39 s`） | **`15,053 tok/s`**（`0.30 s`） | **`1.27×`** | `165.3 → 162.9 tok/s` | **通过** |
| **`35,166 tok`** | `TITAN-9374` | `10,501 tok/s`（`3.35 s`） | **`14,452 tok/s`**（`2.43 s`） | **`1.38×`** | `209.3 → 236.4 tok/s` | **通过** |
| **`70,169 tok`** | `VEGA-6159` | `8,616 tok/s`（`8.14 s`） | **`13,025 tok/s`**（`5.39 s`） | **`1.51×`** | `220.6 → 228.5 tok/s` | **通过** |
| **`140,184 tok`** | `LYRA-2846` | `6,231 tok/s`（`22.50 s`） | **`10,795 tok/s`**（`12.99 s`） | **`1.73×`** | `166.8 → 197.0 tok/s` | **通过** |
| **`280,186 tok`** | `DRACO-7503` | `3,963 tok/s`（`70.70 s`） | **`7,953 tok/s`**（`35.23 s`） | **`2.01×`** | `164.7 → 320.1 tok/s`（**`1.94×`**） | **通过** |
| **`427,460 tok`** | `NOVA-8612` | `2,859 tok/s`（`149.52 s`） | **`6,135 tok/s`**（`69.68 s`） | **`2.15×`** | `91.6 → 166.9 tok/s`（**`1.82×`**） | **通过** |

#### B. 并发微批吞吐与 `nsys` 整机账本（`B = 1 .. 64`）

| 测试场景 | GPU Kernel 总耗时（`nsys`） | 启动次数（`nsys`） | 端到端聚合吞吐 | 稳态峰值 Decode |
|---|---:|---:|---:|---:|
| **`B=1` 真实 HTTP**（`edit_verbatim / math`） | — | — | **`610.0 / 382.7 tok/s`** | `770.4 tok/s`（`AL=11.2`） |
| **`B=8` DFlash2 `W=16`**（`nsys_batch_b8`, 96 tok） | `3,382 → 2,270 ms`（**`1.49×`**） | `112K → 80K`（`1.40×↓`） | `449.1 → 686.0 tok/s`（`85.8/路`, **`1.53×`**） | **`1,194.6 tok/s`** |
| **`B=32` Auto-Bypass `W=1`**（`nsys_batch_b32`, 96 tok） | `4,995 → 3,334 ms`（**`1.50×`**） | `215K → 136K`（`1.58×↓`） | `1,219.3 → 1,829.3 tok/s`（`57.2/路`, **`1.50×`**） | **`2,444.8 tok/s`** |
| **`B=64` Auto-Bypass `W=1`**（`nsys_batch_b64`, 96 tok） | `11,101 → 5,182 ms`（**`2.14×`**） | `453K → 187K`（`2.42×↓`） | `1,091.8 → 2,787.7 tok/s`（`43.6/路`, **`2.55×`**） | **`4,455.4 tok/s`**（**`2.03×`**） |
| **`B=64` 200 tok 压测**（`m5_part1`） | — | — | `1,210.7 → 3,182.3 tok/s`（`3.74s` vs `9.86s`, **`2.63×`**） | 单路 `49.7 tok/s`，**0 泄漏** |

### 3. Muse-Glimmer 精度与全功能验收

| 验收项 | 结果 | 实测指标 |
|---|---:|---|
| **3-Ref 黄金贪婪解码（`audit-bf16`, `W4A16+BF16KV`, `FP8 Attn + MXFP8 QKVG/O`）** | **通过** | **Top-1 `265/265 (100.00%)`**、**Top-5 `265/265 (100.00%)`**、**均值 `\|d_logprob\| = 0.00426`** |
| **QAT Teacher-Forced（`W4A16 + NVFP4 Global + FP8 SWA`, `FP8 Attn + MXFP8 QKVG/O`）** | **通过** | **Top-1 `262/264 (99.24%)`**、**Top-5 `264/264 (100.00%)`**、**均值 `\|d_logprob\| = 0.01839`** |
| **超长上下文大海捞针（`4.6K → 427.5K`, 15% 深度）** | **通过** | **`6/6 (100%)`** 校验码精确召回，**0 KV/Mamba/L2 泄漏** |
| **纯 Rust Muse 分词器与对话模板（`verify-tokenizer`）** | **通过** | **`12/12` 原文 + `7/7` 对话 = `100% BIT-EXACT`**（`235 ms` 加载） |
| **10 端点 HTTP/SSE 全套测试（50L ViT 视觉 / ATEM 工具调用 / Anthropic Messages）** | **通过** | **`10/10` 全部通过**（视觉精确输出 `"Red and blue"`、ATEM 工具调用与 Leviathan 随机采样全通） |
| **L2 内存 HiCache 一致性与并发换入换出（`tests/test_hicache.py --max-tokens 160`）** | **通过** | **`\|dlp0\| = 0.0000000`** 比特级精确恢复（`224.6 ms` vs 冷启动 `496.1 ms`），`B=4`/`B=8` 100% 通过且 0 泄漏 |
| **SASS 零溢出与 C++/Rust 单元测试** | **通过** | **`97/97` SM120 内核 0 溢出**；`ctest` **3/3 通过**；`cargo test --release --workspace` **5/5 通过** |

---

## Qwen4-35B-A3B-NVFP4 · 已解锁 RTX 4090 48GB (`sm_89`)

> **测试环境**：单卡已解锁 **RTX 4090 48GB（`sm_89`，FP32 累加算力解锁）**、i7-13700KF（24 线程）、62.5 GiB 内存、SATA SSD（`~540 MB/s`）、CUDA `13.2`，空载 GPU。
> **严格对齐口径**：对比 [`sglang-Qwen4-35B-A3B-4090`](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090)（`v2.7.0`），均以开箱默认配置运行 **`Qwen4-35B-A3B-NVFP4` + `DFlash2-FP8`**（`FP4` KV、`BF16` ReplaySSM、`B=32`、Suffix Mode 1A + `B=1 W=8` Tree Verify + `W=1` Auto-Bypass）。**全部 `300/300` SM89 内核已通过零溢出与零回退验证。**

### 1. 模型加载、服务就绪与 KV Cache 容量

| 指标 | SGLang `v2.7.0` | **Magnon（原生 C++/Rust）** | 优势 |
|---|---:|---:|---:|
| **直读 `.safetensors` 权重加载（零额外磁盘）** | `111.43 s` | **`1.79 s` 热 GPU（`14.06 GB/s`，`14.8 ms` 索引）** / **`~15–20 s` 空闲温启动** | **`6–9×` 提速，省 `43 GiB` 磁盘** 🏆 |
| **HTTP `/health` 就绪（温启动）** | `179.0 s` | **`~16–20 s`（64 GB 空闲内存）** *（含 `548 ms` 预捕获 17 个分桶 CUDA Graph）* | **`~9×` 提速** 🏆 |
| **L1 纯显存 GPU KV 容量（`B=32`, FP4）** | `1,930,000 tok` | **`2,445,880 tok`** *（`14.09 GB`，保留 `707 MiB` 安全余量）* | **`+26.7%` 纯显存 KV** 🏆 |
| **L2 内存 HiCache（两级 Radix 树）** | `~2,895,000 tok` | **`2,305,736 tok` + `70` Mamba 快照** *（`16 GiB` 惰性 mmap，`0` 显存开销）* | **L1+L2 合计 `4.75M`** 🏆 |

### 2. 高命中投机解码并发扩展（`bench_true_hh.py --bs 1 10 24 32 --max-tokens 512`）

| 并发数（`al = 8.000`） | SGLang `v2.7.0` (`tok/s`) | **Magnon (`tok/s`)** | Magnon 单步耗时 | 相对 SGLang 提速 |
|---|---:|---:|---:|---:|
| **`HH B=1`** | `771.7` | **`1,159.7`** | `6.90 ms` | **`+50.3%`** 🏆 |
| **`HH B=10`** | `4,572.2` | **`6,983.3`** | `11.46 ms` | **`+52.7%`** 🏆 |
| **`HH B=24`** | `8,760.0` | **`12,937.7`** | `14.84 ms` | **`+47.7%`** 🏆 |
| **`HH B=32`** | `9,771.6` | **`14,919.9`** | `17.16 ms` | **`+52.7%`** 🏆 |

### 3. 真实业务全场景评测（`eval_realworld.py`，全 `19/19` 场景领先 SGLang `v2.7.0`）

| 测试场景（`Qwen4-35B-A3B-NVFP4 + DFlash2-FP8`） | SGLang `v2.7.0` (`tok/s`) | **Magnon (`tok/s`)** | 相对 SGLang 变化 |
|---|---:|---:|---:|
| **代码/JSON/配置/文档修改 `B=1`（`edit_t0 / edit_t1`）** | `701.3 / 649.5` | **`1,042.6 / 1,028.2`** | **`+48.7% / +58.3%`** 🏆 |
| **单路技术长文 / 中文散文（`b1_prose / b1_creative_cn`）** | `257.3 / 199.8` | **`351.2 / 258.9`** | **`+36.5% / +29.6%`** 🏆 |
| **单路数学推理 / 中文代码（`b1_math / b1_cn_code`）** | `557.1 / 542.0` | **`680.4 / 575.5`** *（峰值 `712 / 787`）* | **`+22.1% / +6.2%`** 🏆 |
| **日常生产 11 条均值（`daily_t0 / daily_t1`）** | `322.9 / 244.1` | **`434.8 / 322.2`** | **`+34.7% / +32.0%`** 🏆 |
| **日常预热并发 `B=8`（`daily_b8_warmed`, `temp=1`）** | `791.0` | **`865.2`** | **`+9.4%`** 🏆 |
| **非共享并发编码 `B=10 / B=24 / B=32`** | `1,640.4 / 2,679.7 / 3,071.2` | **`1,731.2 / 2,981.6 / 3,242.2`** | **`+5.5% / +11.3% / +5.6%`** 🏆 |
| **低命中散文 `B=10 / B=32`（`W=1` Bypass）** | `881.8 / 1,793.8` | **`1,133.2 / 2,553.4`** | **`+28.5% / +42.3%`** 🏆 |
| **非共享高命中 `B=1 / B=10 / B=32`（`hh_b*`）** | `714.4 / 4,286.6 / 9,839.5` | **`839.0 / 5,549.3 / 11,412.5`** | **`+17.4% / +29.5% / +16.0%`** 🏆 |
| **超长冷启动 Prefill `95K / 110K`** | `27,703.4 / 27,405.1` | **`28,407.6 / 28,204.1`** | **`+2.5% / +2.9%`** 🏆 |

### 4. Qwen4 精度验收（直接对标原始 BF16 权重）
- **纯 Rust 分词器**：`15/15` 原文 + `5/5` 对话模板 = **`100% BIT-EXACT`**（`30.3 ms` 加载）。
- **Logits 对标原版 BF16**：**Top-1 `98.55%`（`272/276`）/ Top-5 `100.00%`**（`BF16 KV + FP32 SSM`）；线上默认 `FP4 KV + BF16 SSM` **Top-1 `98.19%` / Top-5 `100.00%`，均值 `|d_logprob| = 0.02999`**。
- **DFlash2 / 视觉 / HiCache / SASS**：`4/6` 黄金逐字一致（`898 tok/s`）、视觉逐字一致（`" Red and blue."`）、HiCache `|dlp0| = 0.0000000`（`2.90×` 恢复）、**`300/300` SM89 内核 0 溢出**。

---

## 1. 权重与前置条件

| 模型 | 说明 |
|---|---|
| **Muse-Glimmer-1.5-30B-NVFP4** + **Muse-Glimmer-1.5-30B-NVFP4-assistant**（官方 DFlash2 `W=16`） | Blackwell **RTX PRO 6000（`sm_120`, 96 GB）**：`17.4 GB` 主模型 + `1.87 GB` 草稿 + 50L ViT-G/14，`2.10M` L1 + `2.66M` L2 HiCache（合计 `4.76M` KV）。 |
| **Qwen4-35B-A3B-NVFP4**（[ModelScope](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-NVFP4) / [HF](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)）+ **DFlash2-FP8**（[ModelScope](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) / [HF](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)） | 已解锁 **RTX 4090 48GB（`sm_89`）** *（先用 [gpu-unlock-ada](https://github.com/JustAResearcher/gpu-unlock-ada) 解锁 FP32 累加 Tensor Core）*：`25.2 GB` 显存权重 + `20.5 GB` UVA PLE，`2.45M` L1 + `2.31M` L2 HiCache（合计 `4.75M` KV）。 |

---

## 2. 从源码编译（纯 C++20/CUDA + Rust，无需 Python）

环境要求：Linux x86_64、CUDA Toolkit **13.0+**（`nvcc` + `libcublasLt`）、`cmake` + `ninja` + `g++ 13`、Rust 工具链（`cargo`，Rust 2024 edition）。**全程无需 Python、Conda、PyTorch 或 Triton。**

```bash
git clone https://github.com/yhfgyyf/magnon.git
cd magnon

# 1. 编译 C++20 / CUDA / Inline PTX 底层推理库（libmagnon_engine.so）
#    Blackwell RTX PRO 6000 使用 -DMAGNON_CUDA_ARCHS=120a
#    RTX 4090               使用 -DMAGNON_CUDA_ARCHS=89
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DMAGNON_CUDA_ARCHS=120a \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build -j$(nproc)

# 2. 校验零寄存器溢出（LDL=0, STL=0）
#    SM120（97/97 内核）：
for f in build/CMakeFiles/magnon_engine.dir/engine/kernels/sm120/*.cu.o; do
  bash scripts/check_zero_spill.sh "$f"
done
#    SM89（300/300 内核，使用 -DMAGNON_CUDA_ARCHS=89 编译时）：
#    bash scripts/check_zero_spill.sh build/libmagnon_engine.so

# 3. 编译纯 Rust CLI、加载器、分词器、调度器与 HTTP/SSE 服务
MAGNON_ENGINE_BUILD_DIR=$PWD/build cargo build --release --workspace
```

---

## 3. 零缓存直读 `.safetensors` 一键启动服务

```bash
export LD_LIBRARY_PATH="$PWD/build:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 方式 A：Blackwell RTX PRO 6000 (sm_120) 启动 Muse-Glimmer-1.5-30B-NVFP4 + 官方 DFlash2 (W=16) + 50L ViT
./target/release/magnon serve \
  --model-dir ./models/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft-dir ./models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --served-model-name Muse-Glimmer-1.5-30B-NVFP4 \
  --max-running-requests 64 \
  --host 0.0.0.0 --port 30000

# 方式 B：RTX 4090 48GB (sm_89) 启动 Qwen4-35B-A3B-NVFP4 + DFlash2-FP8 (W=8)
./target/release/magnon serve \
  --model-dir ./models/Qwen4-35B-A3B-NVFP4 \
  --draft-dir ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --host 0.0.0.0 --port 30000
```

完整兼容 `/v1/chat/completions`（流式 SSE、OpenAI & ATEM 工具调用、`reasoning_content`、`logprobs`/`top_logprobs`、base64/URL 图片多模态）、`/v1/completions`、`/v1/responses`、`/v1/messages` 与 `/v1/messages/count_tokens`（完整 Anthropic Messages API + SSE + `thinking` + `tool_use` + 图片）、`/generate`、`/v1/models`、`/server_info`、`/v1/loads`、`/flush_cache`、`/health`、`/metrics`。

> **运行时开关（开箱默认均为实测最优配置）**：
> - **SM120（Muse-Glimmer）**：`MAGNON_ATTN_FP8=0|1`（默认 auto：量化 KV 走 FP8 TC，`--kv-dtype bf16` 走无损 BF16 TC）、`MAGNON_QKVG_FP8=0|1`（默认 `1`，`M>256` 走硬件动态 MXFP8 `VEC32_UE8M0`）、`MAGNON_W4A16_MAX_M`（默认 `256`，在线融合 W4A16 阈值）、`MAGNON_RAGGED_PREFILL=0|1`（默认 `1`）、`MAGNON_MLP_TILE_M`（默认 `4096`）、`--kv-dtype nvfp4_swa_fp8|bf16`、`--hicache-host-gb`。
> - **SM89（Qwen4）**：`MAGNON_VRAM_RESERVE_MB`（`700`）、`MAGNON_HICACHE_HOST_GB`（自动最高 `16 GiB`）、`MAGNON_W8A16_DENSE=0|1|2`（`2`）、`MAGNON_FP8_PREFILL=0|2|3|4`（`4`，`FAST_ACCUM=0`）、`MAGNON_NO_DF11=1`、`MAGNON_NO_W4_LMHEAD=1`、`MAGNON_NO_CUDA_GRAPH=1`、`MAGNON_NO_TREE_VERIFY=1`。

---

## 架构与目录结构

```text
magnon/
├── crates/
│   ├── magnon-cli/        # 统一 CLI：pack | bench-load | serve | verify-tokenizer | audit-bf16 | audit-dflash2 | audit-vision
│   ├── magnon-server/     # axum HTTP/SSE OpenAI + Anthropic + SGLang API 服务与 Prometheus /metrics
│   ├── magnon-scheduler/  # 连续批处理 + Ragged 短预填充（含前缀检查点合批）+ 两级 L1/L2 Radix HiCache
│   ├── magnon-tokenizer/  # 纯 Rust 多模型 BPE 与对话方言（Qwen4 + Muse-Glimmer/ATEM）、思考与工具解析器
│   ├── magnon-vision/     # 纯 Rust 多模态图像预处理与 RoPE 坐标生成（Qwen4 27L ViT + Muse 50L ViT-G/14）
│   ├── magnon-loader/     # 零缓存直读 .safetensors + GPU Scatter + 混合 Page-Cache/O_DIRECT 加载器
│   └── magnon-ffi/        # Magnon C ABI 安全 Rust 封装
├── engine/
│   ├── include/magnon/    # C ABI（c_api.h）、HAL、Model IR、IModelRuntime 接口与 SM89/SM120 算子头文件
│   ├── src/core/          # 静态 Arena、模型无关薄 C ABI 分发层与 L2 内存 HiCache
│   ├── src/models/
│   │   ├── muse_glimmer/  # Muse-Glimmer-1.5-30B-NVFP4 运行时 + 官方 DFlash2 (W=16) + 50L ViT-G/14 + 4 档分桶图
│   │   └── qwen4_nvfp4/   # Qwen4-35B-A3B-NVFP4 运行时适配 + DFlash2-FP8 (W=8) + CUDA 13.2 条件图 + 27L ViT
│   └── kernels/
│       ├── sm120/         # 97 个零溢出 Blackwell 内核（WS FP8/BF16 Prefill、Shared-KV Decode、在线融合 W4A16、MXFP8、W4A4、DFlash2、50L ViT）
│       └── sm89/          # 300 个零溢出 Ada 内核（NVFP4 MoE、W8A16/DF11、W4 LM Head、1M QSA、GDN、DFlash2、HiCache、Tree、ViT）
├── scripts/               # check_zero_spill.sh（SASS 溢出审计）、sync_and_build_tc.sh
├── tests/                 # HTTP/SSE 与 L2 HiCache 测试、黄金基准与 C++ 内核单测（test_sm120_nvfp4_parity / test_df11_parity / test_moe_parity）
├── NOTES_MUSE_SM120.md    # Blackwell SM120 适配、nsys/ncu Roofline 剖析与极限优化完整实测账本
└── NOTES.md               # Qwen4 SM89 各优化波次完整实测与精度审计记录
```

---

## 4. 验证、精度审计与单元测试

```bash
export LD_LIBRARY_PATH="$PWD/build:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 1. C++ CUDA 内核一致性单测 & Rust 工作区单测
ctest --test-dir build --output-on-failure
MUSE_MODEL_DIR=./models/Muse-Glimmer-1.5-30B-NVFP4 cargo test --release --workspace

# 2. Muse-Glimmer-1.5-30B-NVFP4 (SM120) 加载、分词、3-Ref 精度与 DFlash2 验收
./target/release/magnon bench-load --model-dir ./models/Muse-Glimmer-1.5-30B-NVFP4 --draft-dir ./models/Muse-Glimmer-1.5-30B-NVFP4-assistant
./target/release/magnon verify-tokenizer --model-dir ./models/Muse-Glimmer-1.5-30B-NVFP4 --golden tests/golden_muse_tokenizer.json
./target/release/magnon audit-bf16 --model-dir ./models/Muse-Glimmer-1.5-30B-NVFP4 --golden tests/golden_muse_ref.json --kv-dtype bf16 --mlp-quant bf16 --ref-key cases_w4a16_bf16kv
./target/release/magnon audit-dflash2 --model-dir ./models/Muse-Glimmer-1.5-30B-NVFP4 --draft-dir ./models/Muse-Glimmer-1.5-30B-NVFP4-assistant --golden tests/golden_muse_ref.json --kv-dtype nvfp4_swa_fp8 --ref-key cases_qat_nvfp4glob_bf16swa

# 3. Qwen4-35B-A3B-NVFP4 (SM89) 精度审计与 10 端点 HTTP/SSE 测试
./target/release/magnon audit-bf16 --model-dir ./models/Qwen4-35B-A3B-NVFP4 --golden ./golden_bf16_ref.json --fp4-kv --bf16-ssm --teacher-force
bash tests/test_server_m2.sh
```

## 开源协议

Apache License 2.0（详见 [LICENSE](LICENSE)）。
