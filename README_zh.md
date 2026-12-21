# Magnon

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Stack: Rust + C++20 + CUDA/PTX](https://img.shields.io/badge/Stack-Rust%20%2B%20C%2B%2B20%20%2F%20CUDA%20%2F%20PTX-red.svg)](#架构与目录结构)
[![Zero Python / PyTorch](https://img.shields.io/badge/Runtime-Zero%20Python%20%2F%20PyTorch-brightgreen.svg)](#架构与目录结构)
[![SM89 Kernels: 293/293 Zero Spill](https://img.shields.io/badge/SM89%20Kernels-293%2F293%20Zero%20Spill-success.svg)](#5-验证精度审计与性能基准)
[![ModelScope NVFP4](https://img.shields.io/badge/ModelScope-Qwen4--35B--A3B--NVFP4-indigo.svg)](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-NVFP4)
[![HuggingFace DFlash2-FP8](https://img.shields.io/badge/HuggingFace-DFlash2--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)

**[English](README.md)** | **中文**

**Magnon** 是完全从底层重构的纯原生 **C++20 / CUDA / Inline PTX + Rust** 大模型推理引擎，**彻底移除 Python、PyTorch（`libtorch`）、`transformers`、Triton 与 SGLang 运行时开销**。当前专注于单卡已解锁 **RTX 4090 48GB (`sm_89`)** 上 **`Qwen4-35B-A3B-NVFP4` + `DFlash2-FP8`** 的极限全功能推理（纯文本 + 27 层原版 BF16 视觉多模态、Tool Calling、Thinking 推理分离、OpenAI / SGLang 全套 HTTP/SSE 接口），并通过清晰解耦的 **`HAL` + `Model IR` + `KernelRegistry`** 架构便于后续扩展至更多显卡架构（`sm_120` 等）与模型。

- **纯原生零 Python / PyTorch 开销（`ldd` 严格验证）**：仅编译为单个原生可执行文件（`magnon`）与单个 CUDA 动态库（`libmagnon_engine.so`），只链接标准 `libc`/`libstdc++`、`libcudart.so.13` 与 `libcublasLt.so.13`。静态单次分配 GPU/锁页 Arena 彻底消除 Python GIL、PyTorch 显存碎片与 Triton JIT 冷启动开销。
- **零额外磁盘直读 `.safetensors` 流式加载 + GPU Scatter（省 `43 GiB` 磁盘，热 GPU 流式 `14.06 GB/s`）**：无需离线预打包缓存，直接流式读取原始 HuggingFace `.safetensors` 分片：并行无 `Value` 头文件索引仅 **`14.8 ms`** 解析全部 124,267 个张量（直接跳过纯 MTP Shard 11，0 字节读取）；64 MB 锁页双缓冲顺序流读送入零溢出 `weight_scatter_spans_k` GPU HBM 散射内核（`~900 GB/s`，`25.23 GB` GPU 权重热读仅 **`1.79 s` / `14.06 GB/s`**）；配合 `MemFree` 自稳态混合 Page-Cache + 零污染 `O_DIRECT` PLE 加载（采用 `POSIX_FADV_RANDOM` 规避 Linux 7.0 大 Folio `kswapd` 误驱逐，温启动时后台 `O_DIRECT` 与 GPU DMA 并发重叠）— 在内存紧张场景下比旧版 `.magnon` 还快 **`2.0–2.3×`**，较 SGLang `v2.7.0`（`111.43 s` 权重 / `179.0 s` 就绪）提速 **`6–9×`**。*（仍向下兼容可选 `--pack-path` `.magnon` 模式。）*
- **`2.45M` 纯显存 GPU KV + `2.31M` L2 内存 HiCache（总计 `4.75M` KV 容量，留 `707 MiB` 安全余量）**：
  - 通过 GPU 打包后立即释放 160 个冗余原版 BF16 稠密权重（`+2.82 GB`）、静态 `scratch_arena` 互斥阶段内存复用（`2,556 → 1,109 MB`，`+1.45 GB`）以及移除 QSA 索引器重复 BF16 `idx_comp_k` 副本（`-640 B/tok`，仅留 FP8 零量化 `uint4` 直读），将纯显存 L1 FP4 KV 扩展至 **`2,445,880 tokens`**（`14.09 GB`，较 SGLang `v2.7.0` 的 `1.93M` 多 **`+26.7%`**），同时稳定保留 **`707 MiB`** 显存安全余量。
  - 默认内置零额外显存开销的 **L2 Host RAM HiCache**（自动按需惰性 `mmap` + `MADV_HUGEPAGE` 最高 `16.0 GiB`，提供 **`2,305,736` KV tokens + `70` 个 Mamba/DFlash2 状态快照**），与 L1 构成两级 Radix 树（总容量 **`4,751,616 tokens`**），L2→L1 恢复实测提速 **`2.90×`** 且首 token 精度漂移 **`|dlp0| = 0.0000000`**。
- **高命中吞吐最高领先 SGLang `v2.7.0` `+52.7%`，代码/文档修改领先 `+48.7% ~ +58.3%`（全 `19/19` 真实场景全面领先）**：
  - **多区间稠密层 SM89 Tensor Core 分发（充分释放已解锁 4090 的 FP32 累加翻倍算力）**：
    - `M <= 8`（`B=1` 解码）：**Exact-Act `W8A16` FP8-E4M3 SM89 TC GEMM**（激活 100% 保持精确 BF16，权重 512 字节 MMA 瓦片带宽较 DF11 再降 `33%`，核内自复位 Split-K 零额外启动），将 `edit_t0/t1` 推至 **`1,042.6 / 1,028.2 tok/s`（`+48.7% / +58.3%`）**，`b1_prose` 达 **`351.2 tok/s`（`+36.5%`）**，`daily_t0` 达 **`434.8 tok/s`（`+34.7%`）**。
    - `M = 9..127`（`B=2..15` 解码）：**DF11-EXPREL** 无损保真指数差分压缩 BF16 GEMM（`3.61 GB → 2.71 GB`，0 escape）+ 融合 Hyper-Connections，将 `HH B=10` 推至 **`6,983.3 tok/s`（`+52.7%`）**、`coding_b10` 推至 **`1,731.2 tok/s`（`+5.5%`）**。
    - `M >= 128`（`B=16..32` 与 Prefill）：**全精度 FP32 累加 FP8-PC Tensor Core GEMM（`FAST_ACCUM=0`）**，充分利用解锁后 4090 的 `~660 TFLOPS` 全精度 FP32 累加 FP8 算力，无降精度漂移，推动 `95K / 110K` 冷启动 Prefill 达 **`28.41K / 28.20K tok/s`（`+2.5% / +2.9%`）**。
  - **`293 / 293` 个零寄存器溢出 SM89 CUDA / Inline PTX 算子（`LDL=0, STL=0`）**：
    - 零额外显存原地重排 **NVFP4 MoE**（`M<=64` 纯 BF16 `PRMT+HMUL2` 精确确定性 W4A16 TC 解码 + `M>64` 全速 W4A8 `QMMA.16832` 成对 SiLU）。
    - 统一 **W4 Group-512 LM Head**（共享 `256 MB` 索引），同时加速 Target Greedy（`K=1`）、Target 精确 BF16 随机采样（`K=32`）与 DFlash2 草稿（`K=16`），DP4A + 3 级流水 IMMA + 精确 BF16 Top-64 重排。
    - **CUDA 13.2 硬件条件图（`cudaGraphCondTypeIf`）** GPU 自治投机闭环，在 GPU Suffix Mode 1A 命中时硬件直跳 5 层 DFlash2 与草稿 LM Head（零中途 CPU 同步），融合 **`B=1 W=8` 贝叶斯最优 Tree Verify**、**启动预捕获分桶 CUDA Graph**、**静态 `W=1` Auto-Bypass**、**Warp-K4 四 Token 瓦片 Ragged GDN Prefill**、**单次异步核 `reset_mamba_slot_k`**、**零溢出 `uint4` L1↔L2 HiCache 页搬运** 及 **2-Pass `uint4` 共享内存极速采样**。
- **严格对标原始 BF16 权重精度**：所有精度审计直接对比 **原版 BF16 `Qwen4-35B-A3B` 黄金基准**（`golden_bf16_ref.json`，而非量化版 SGLang 输出）：**Top-1 `98.55%`（`272/276`）、Top-5 `100.00%`（`276/276`）**（BF16 KV + FP32 SSM）；直读 `.safetensors` 线上默认服务配置（FP4 KV + BF16 ReplaySSM）**Top-1 `98.19%` / Top-5 `100.00%`、`Mean |d_logprob| = 0.02999`**；纯 Rust Tokenizer **`100%` bit-exact**；视觉多模态**逐字完全一致**；HiCache L2→L1 恢复 **`0` logit 漂移**；DFlash2 **`4/6` 黄金完全一致**。

---

## 同机同提示词实测对比（vs [`sglang-Qwen4-35B-A3B-4090`](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090) `v2.7.0`）

> **测试环境**：单卡已解锁 **RTX 4090 48GB（`sm_89`，FP32 累加算力解锁）**、i7-13700KF（24 线程）、62.5 GiB 内存、SATA SSD（`~540 MB/s`）、CUDA `13.2`、驱动 `595.104.02`，空载 GPU（`0 MiB`），独立端口 `30099`。
> **严格对齐口径**：两者均以**开箱默认配置**运行 **`Qwen4-35B-A3B-NVFP4` + `DFlash2-FP8`**（`FP4` KV、`BF16` ReplaySSM、`B=32`、Suffix Mode 1A + `B=1 W=8` Tree Verify + `W=1` Auto-Bypass），采用完全相同的提示词与评测脚本（`bench_true_hh.py` 与 `eval_realworld.py`）。

### 1. 模型加载、服务就绪与 KV Cache 容量

| 指标 | SGLang `v2.7.0` | **Magnon（原生 C++/Rust）** | 优势 |
|---|---:|---:|---:|
| **直读 `.safetensors` 权重加载（零额外磁盘）** | `111.43 s` | **`1.79 s` 热 GPU（`14.06 GB/s`，`14.8 ms` 索引）** / **`~15–20 s` 空闲温启动** *（混合 Page-Cache + `O_DIRECT` PLE）* | **`6–9×` 提速，省 `43 GiB` 磁盘** 🏆 |
| **HTTP `/health` 就绪（温启动）** | `179.0 s` | **`~16–20 s`（64 GB 空闲内存）** *（含 `548 ms` 预捕获 17 个分桶 CUDA Graph；内存紧张时较 `.magnon` 快 `2.0–2.3×`）* | **`~9×` 提速** 🏆 |
| **L1 纯显存 GPU KV 容量（`B=32`, FP4）** | `1,930,000 tok` | **`2,445,880 tok`** *（`14.09 GB`，保留 `707 MiB` 安全余量）* | **`+26.7%` 纯显存 KV** 🏆 |
| **L2 内存 HiCache（两级 Radix 树）** | `~2,895,000 tok` *（ratio `1.5×`）* | **`2,305,736 tok` + `70` Mamba 快照** *（`16 GiB` 惰性 mmap，`0` 显存开销）* | **L1+L2 合计 `4.75M`** 🏆 |

### 2. 高命中投机解码并发扩展（`bench_true_hh.py --bs 1 10 24 32 --max-tokens 512`）

| 并发数（`al = 8.000`） | SGLang `v2.7.0` (`tok/s`) | **Magnon (`tok/s`)** | Magnon 单步耗时 | 相对 SGLang 提速 |
|---|---:|---:|---:|---:|
| **`HH B=1`** | `771.7` | **`1,159.7`** | `6.90 ms` | **`+50.3%`** 🏆 |
| **`HH B=10`** | `4,572.2` | **`6,983.3`** | `11.46 ms` | **`+52.7%`** 🏆 |
| **`HH B=24`** | `8,760.0` | **`12,937.7`** | `14.84 ms` | **`+47.7%`** 🏆 |
| **`HH B=32`** | `9,771.6` | **`14,919.9`** | `17.16 ms` | **`+52.7%`** 🏆 |

### 3. 真实业务全场景评测（`eval_realworld.py`，开箱默认零环境变量）

| 测试场景（`Qwen4-35B-A3B-NVFP4 + DFlash2-FP8`） | SGLang `v2.7.0` (`tok/s`) | **Magnon (`tok/s`)** | 相对 SGLang 变化 |
|---|---:|---:|---:|
| **代码/JSON/配置/文档修改 `B=1`（`edit_t0`, `temp=0`）** | `701.3` | **`1,042.6`** | **`+48.7%`** 🏆 |
| **代码/JSON/配置/文档修改 `B=1`（`edit_t1`, `temp=1`）** | `649.5` | **`1,028.2`** | **`+58.3%`** 🏆 |
| **单路技术长文（`b1_prose`, `temp=0`）** | `257.3` | **`351.2`** | **`+36.5%`** 🏆 |
| **单路中文散文（`b1_creative_cn`, `temp=0`）** | `199.8` | **`258.9`** | **`+29.6%`** 🏆 |
| **单路数学推理（`b1_math`, `temp=0`）** | `557.1` | **`680.4`** *（峰值 `712.3`）* | **`+22.1%`** *（峰 `+27.9%`）* 🏆 |
| **单路中文代码（`b1_cn_code`, `temp=0`）** | `542.0` | **`575.5`** *（峰值 `786.9`）* | **`+6.2%`** *（峰 `+45.2%`）* 🏆 |
| **日常生产 11 条均值（`daily_t0`, `temp=0`）** | `322.9` | **`434.8`** | **`+34.7%`** 🏆 |
| **日常生产 11 条均值（`daily_t1`, `temp=1`）** | `244.1` | **`322.2`** | **`+32.0%`** 🏆 |
| **日常预热并发 `B=8`（`daily_b8_warmed`, `temp=1`）** | `791.0` | **`865.2`** | **`+9.4%`** 🏆 |
| **非共享并发编码 `B=10`（`coding_b10`）** | `1,640.4` | **`1,731.2`** | **`+5.5%`** 🏆 |
| **非共享并发编码 `B=24`（`coding_b24`）** | `2,679.7` | **`2,981.6`** | **`+11.3%`** 🏆 |
| **非共享并发编码 `B=32`（`coding_b32`）** | `3,071.2` | **`3,242.2`** | **`+5.6%`** 🏆 |
| **低命中散文 `B=10`（`prose_b10`, `W=1` Bypass）** | `881.8` | **`1,133.2`** | **`+28.5%`** 🏆 |
| **低命中散文 `B=32`（`prose_b32`, `W=1` Bypass）** | `1,793.8` | **`2,553.4`** | **`+42.3%`** 🏆 |
| **非共享高命中 `B=1 / B=10 / B=32`（`hh_b*`）** | `714.4 / 4,286.6 / 9,839.5` | **`839.0 / 5,549.3 / 11,412.5`** | **`+17.4% / +29.5% / +16.0%`** 🏆 |
| **超长冷启动 Prefill `95K / 110K`** | `27,703.4 / 27,405.1` | **`28,407.6 / 28,204.1`** | **`+2.5% / +2.9%`** 🏆 |

### 4. 精度与功能验收（直接对标原始 BF16 权重基准）

> 精度验收以 **原版 BF16 `Qwen4-35B-A3B` 权重输出 logits** 为黄金参考（`golden_bf16_ref.json`，覆盖短对话、数学、中文代码、思考推理、高命中复写与 4K 大海捞针共 6 类用例、276 步 teacher-forced 验证），而非对比量化版 SGLang。

| 验收项（开箱默认配置） | 结果 | 实测指标 |
|---|---:|---|
| **纯 Rust 分词器一致性（`verify-tokenizer`）** | **通过** | **`15/15` 原文 + `5/5` 对话模板 = `100% BIT-EXACT`**（`30.3 ms` 加载） |
| **Teacher-Forced Logits 对比原始 BF16（`BF16 KV + FP32 SSM`）** | **通过** | **Top-1 `272/276 (98.55%)`**、**Top-5 `276/276 (100.00%)`**、**均值 `\|d_logprob\| = 0.02900`**（`short_hi 11/11`、`hh_verbatim 64/64`、`long_4k_needle 9/9`） |
| **Teacher-Forced Logits 对比原始 BF16（线上默认 `FP4 KV + BF16 SSM`）** | **通过** | **Top-1 `271/276 (98.19%)`**、**Top-5 `276/276 (100.00%)`**、**均值 `\|d_logprob\| = 0.02999`**（直读 `.safetensors`：`short_hi 11/11`、`long_4k_needle 9/9`） |
| **DFlash2-FP8 投机解码一致性（`audit-dflash2 --fp4-kv --bf16-ssm`）** | **通过** | **`4/6` 黄金逐字完全一致**（`thinking_math 891.4 tok/s`、`long_4k_needle 898.3 tok/s`） |
| **27 层 BF16 视觉多模态（`audit-vision`, `DET_C2`）** | **通过** | **逐字完全一致（`" Red and blue."`）**，`ViT = 79.2 ms`，`step 4 <|im_end|> \|dlp\| = 0.00004` |
| **L2 内存 HiCache 精度与高并发压力测试（`tests/test_hicache.py`）** | **通过** | **`B=1` 恢复 `68.1 ms` vs 冷启动 `197.2 ms`（提速 `2.90×`）**、**`\|dlp0\| = 0.0000000`**、**`B=4`（`4/4`）与 `B=8`（`8/8`）全一致**、`/flush_cache` 零泄漏 |
| **SASS 零寄存器溢出检查（`check_zero_spill.sh`）** | **通过** | **`293 / 293` 内核 0 溢出（`LDL = 0, STL = 0`）** |
| **OpenAI / SGLang HTTP & SSE 全端点测试（`tests/test_server_m2.sh`）** | **通过** | **`10/10` 全部通过**（`/v1/models`、`/v1/chat/completions` [贪婪+logprobs/思考/采样/工具调用/视觉/SSE]、`/v1/completions`、`/v1/responses`、`/generate`、`/metrics`） |

---

## 1. 解锁 RTX 4090 FP32 累加 Tensor Core 算力（必需）

消费级 RTX 4090 默认限制半速 FP32 累加 Tensor Core，需先通过 [**JustAResearcher/gpu-unlock-ada**](https://github.com/JustAResearcher/gpu-unlock-ada) 解锁全速 `sm_89` 算力（FP8 `~660 TFLOPS` / BF16 `~330 TFLOPS`），并彻底断电重启。

---

## 2. 模型权重下载（ModelScope / HuggingFace）

| 权重名称 | ModelScope | HuggingFace | 说明 |
|---|---|---|---|
| **Qwen4-35B-A3B-NVFP4**（主模型） | [RadixArk/Qwen4-35B-A3B-NVFP4](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-NVFP4) | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | `25.2 GB` GPU 权重（打包后释放 `2.82 GB` 冗余 BF16）+ `20.5 GB` 锁页 UVA PLE，单卡 **`2.45M` L1 纯显存 + `2.31M` L2 内存 HiCache（合计 `4.75M` FP4 KV，`B=32`）** |
| **Qwen4-35B-A3B-Dflash2-FP8**（草稿模型） | [yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) | [yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) | `534 MB` 5 层 SWA-2048 FP8 草稿模型 |

---

## 3. 从源码编译（纯 C++20/CUDA + Rust，无需 Python）

环境要求：Linux x86_64、已解锁的 **RTX 4090 48GB**（`sm_89`）、**60GB+ 内存**（用于 UVA 锁页 PLE 表）、CUDA Toolkit **13.0+**（`nvcc` + `libcublasLt`）、`cmake` + `ninja` + `g++ 13`、Rust 工具链（`cargo`，Rust 2024 edition）。**全程无需 Python、Conda、PyTorch 或 Triton。**

```bash
git clone https://github.com/yhfgyyf/magnon.git
cd magnon

# 1. 编译 C++20 / CUDA / Inline PTX 底层推理库（libmagnon_engine.so）
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DMAGNON_CUDA_ARCHS=89 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build -j$(nproc)

# 2. 校验全部 293 个 SM89 内核零寄存器溢出（LDL=0, STL=0）
bash scripts/check_zero_spill.sh build/libmagnon_engine.so

# 3. 编译纯 Rust CLI、加载器、分词器、调度器与 HTTP/SSE 服务
MAGNON_ENGINE_BUILD_DIR=$PWD/build cargo build --release --workspace
```

---

## 4. 零缓存直读 `.safetensors` 一键启动服务

Magnon 直接从原始 HuggingFace `.safetensors` 分片流式加载并经由零溢出 GPU Scatter 内核归位显存，**无需任何离线预打包或额外 43 GiB 磁盘缓存**（若省略 `--draft-dir` 将自动发现同级 `Qwen4-35B-A3B-Dflash2-FP8` 目录；同时仍向下兼容可选 `--pack-path` `.magnon` 缓存）：

```bash
export LD_LIBRARY_PATH="$PWD/build:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

./target/release/magnon serve \
  --model-dir ./models/Qwen4-35B-A3B-NVFP4 \
  --draft-dir ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --host 0.0.0.0 --port 30000
```

完整兼容 `/v1/chat/completions`（流式 SSE、工具调用、`reasoning_content`、`logprobs`/`top_logprobs`、base64/URL 图片多模态）、`/v1/completions`、`/v1/responses`（完整 OpenAI Responses SSE 生命周期、`reasoning_summary`、`encrypted_content`、`function_call`/`custom_tool_call`）、`/v1/messages` 与 `/v1/messages/count_tokens`（完整 Anthropic Messages API：流式 SSE、`thinking`、`tool_use`/`tool_result`、base64/URL 图片、`stop_sequences`、`cache_read_input_tokens`）、`/generate`、`/v1/models`、`/server_info`、`/v1/loads`、`/flush_cache`、`/health`、`/metrics`。

> **运行时与显存/HiCache 开关（默认全开以获得最优速度、`2.45M` L1 + `2.31M` L2 KV 与原始 BF16 精度）**：
> `MAGNON_VRAM_RESERVE_MB`（默认 `700`）、`MAGNON_GRAPH_HEADROOM_MB`（默认 `180`）、`MAGNON_HICACHE_HOST_GB` / `--hicache-host-gb`（默认自动最高 `16 GiB`，`0` 关闭 L2 HiCache）、`MAGNON_KEEP_BF16_DENSE=1`、`MAGNON_W8A16_DENSE=0|1|2`（默认 `2`，仅 `M<=8`）、`MAGNON_FP8_PREFILL=0|2|3|4`（默认 `4`，全精度 `FAST_ACCUM=0` FP32 累加）、`MAGNON_NO_DF11=1`、`MAGNON_NO_W4_LMHEAD=1`、`MAGNON_NO_CUDA_GRAPH=1`、`MAGNON_NO_BUCKET_GRAPH=1`、`MAGNON_NO_WARMUP_GRAPHS=1`、`MAGNON_NO_TREE_VERIFY=1`、`MAGNON_NO_RAGGED_PREFILL=1`。

---

## 架构与目录结构

```text
magnon/
├── crates/
│   ├── magnon-cli/        # 统一 CLI：pack | bench-load | serve | verify-tokenizer | audit-bf16 | audit-dflash2 | audit-vision
│   ├── magnon-server/     # axum HTTP/SSE OpenAI + SGLang API 服务与 Prometheus /metrics
│   ├── magnon-scheduler/  # 连续批处理 + 两级 L1/L2 Radix HiCache + 突发合并调度
│   ├── magnon-tokenizer/  # 纯 Rust Qwen4 BPE、对话模板、思考与工具调用解析器
│   ├── magnon-vision/     # 纯 Rust Qwen4 图像预处理、切块与 3D MRoPE 坐标生成
│   ├── magnon-loader/     # 零缓存直读 .safetensors + GPU Scatter + 混合 Page-Cache/O_DIRECT PLE 加载器（兼容可选 .magnon）
│   └── magnon-ffi/        # Magnon C ABI 安全 Rust 封装
├── engine/
│   ├── include/magnon/    # C ABI（c_api.h）、HAL（arena/device/kernel_registry）、Model IR 与算子头文件
│   ├── src/core/          # 静态 Arena、CUDA 13.2 条件图、L2 内存 HiCache 池与 C ABI 入口
│   ├── src/models/        # Qwen4-35B-A3B 主模型（阶段复用 scratch）、DFlash2-FP8 草稿与 27L BF16 视觉塔
│   └── kernels/           # 293 个零溢出 SM89 CUDA/PTX 内核（NVFP4 MoE、W8A16/DF11、W4 LM Head、QSA、GDN、DFlash2、HiCache、Scatter、Tree、Suffix、ViT）
├── scripts/               # check_zero_spill.sh（SASS 溢出审计）、sync_and_build_tc.sh
├── tests/                 # HTTP/SSE 测试集（test_server_m2.sh）、L2 HiCache 测试（test_hicache.py）与 C++ 内核一致性单测
└── NOTES.md               # 各优化波次完整实测与精度审计记录
```

---

## 5. 验证、精度审计与性能基准

```bash
export LD_LIBRARY_PATH="$PWD/build:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 1. SASS 零寄存器溢出检查（293/293 内核 LDL=0, STL=0）
bash scripts/check_zero_spill.sh build/libmagnon_engine.so

# 2. C++ 内核级数值一致性单测（DF11-EXPREL 与 NVFP4 MoE）
./build/test_df11_parity
./build/test_moe_parity

# 3. 零缓存直读 .safetensors 加载耗时基准
./target/release/magnon bench-load --model-dir ./models/Qwen4-35B-A3B-NVFP4 --draft-dir ./models/Qwen4-35B-A3B-Dflash2-FP8

# 4. 纯 Rust 分词器、原始 BF16 精度审计、DFlash2 与视觉多模态验收
./target/release/magnon verify-tokenizer --model-dir ./models/Qwen4-35B-A3B-NVFP4 --golden ./golden_tokenizer.json
./target/release/magnon audit-bf16 --model-dir ./models/Qwen4-35B-A3B-NVFP4 --golden ./golden_bf16_ref.json --fp4-kv --bf16-ssm --teacher-force
./target/release/magnon audit-dflash2 --model-dir ./models/Qwen4-35B-A3B-NVFP4 --draft-dir ./models/Qwen4-35B-A3B-Dflash2-FP8 --golden ./golden_bf16_ref.json --fp4-kv --bf16-ssm
./target/release/magnon audit-vision --model-dir ./models/Qwen4-35B-A3B-NVFP4 --golden ./golden_bf16_ref.json

# 5. 全套 10 端点 HTTP/SSE 与高命中服务测试
bash tests/test_server_m2.sh
```

## 开源协议

Apache License 2.0（详见 [LICENSE](LICENSE)）。
