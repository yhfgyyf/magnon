# Magnon

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Stack: Rust + C++20 + CUDA/PTX](https://img.shields.io/badge/Stack-Rust%20%2B%20C%2B%2B20%20%2F%20CUDA%20%2F%20PTX-red.svg)](#架构与目录结构)
[![Zero Python / PyTorch](https://img.shields.io/badge/Runtime-Zero%20Python%20%2F%20PyTorch-brightgreen.svg)](#架构与目录结构)
[![SM89 Kernels: 287/287 Zero Spill](https://img.shields.io/badge/SM89%20Kernels-287%2F287%20Zero%20Spill-success.svg)](#5-验证精度审计与性能基准)
[![ModelScope NVFP4](https://img.shields.io/badge/ModelScope-Qwen4--35B--A3B--NVFP4-indigo.svg)](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-NVFP4)
[![HuggingFace DFlash2-FP8](https://img.shields.io/badge/HuggingFace-DFlash2--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)

**[English](README.md)** | **中文**

**Magnon** 是完全从底层重构的纯原生 **C++20 / CUDA / Inline PTX + Rust** 大模型推理引擎，**彻底移除 Python、PyTorch（`libtorch`）、`transformers`、Triton 与 SGLang 运行时开销**。当前专注于单卡已解锁 **RTX 4090 48GB (`sm_89`)** 上 **`Qwen4-35B-A3B-NVFP4` + `DFlash2-FP8`** 的极限全功能推理（纯文本 + 27 层原版 BF16 视觉多模态、Tool Calling、Thinking 推理分离、OpenAI / SGLang 全套 HTTP/SSE 接口），并通过清晰解耦的 **`HAL` + `Model IR` + `KernelRegistry`** 架构便于后续扩展至更多显卡架构（`sm_120` 等）与模型。

- **纯原生零 Python / PyTorch 开销（`ldd` 严格验证）**：仅编译为单个原生可执行文件（`magnon`）与单个 CUDA 动态库（`libmagnon_engine.so`），只链接标准 `libc`/`libstdc++`、`libcudart.so.13` 与 `libcublasLt.so.13`。静态单次分配 GPU/锁页 Arena 彻底消除 Python GIL、PyTorch 显存碎片与 Triton JIT 冷启动开销。
- **权重加载提速 `6.4×`，服务就绪提速 `9.6×`**：离线 `.magnon` 二进制预打包缓存 + 自适应 `mincore` 双流 DMA + 透明大页 UVA 锁页 PLE，`25.20 GB` GPU 权重 + `20.48 GB` PLE 表总加载仅 **`17.49 s`**，HTTP `/health` 就绪（含 `557 ms` 预捕获 17 个分桶 CUDA Graph）仅 **`18.70 s`** — 对比 SGLang `v2.7.0` 的 **`111.43 s` 权重 / `179.0 s` 就绪**。
- **高命中吞吐最高领先 SGLang `v2.7.0` `+51.5%`，代码/文档修改领先 `+47.5% ~ +55.5%`**：
  - **多区间稠密层 SM89 Tensor Core 分发（充分释放已解锁 4090 的 FP32 累加翻倍算力）**：
    - `M <= 8`（`B=1` 解码）：**Exact-Act `W8A16` FP8-E4M3 SM89 TC GEMM**（激活 100% 保持精确 BF16，权重 512 字节 MMA 瓦片带宽较 DF11 再降 `33%`，核内自复位 Split-K 零额外启动），将 `edit_t0/t1` 推至 **`1,034.2 / 1,009.7 tok/s`（`+47.5% / +55.5%`）**，`b1_prose` 达 **`351.5–398.0 tok/s`（`+36.6% ~ +54.7%`）**，`daily_t0` 达 **`446.6 tok/s`（`+38.3%`）**。
    - `M = 9..96`（`B=2..12` 解码）：**DF11-EXPREL** 无损保真指数差分压缩 BF16 GEMM（`3.61 GB → 2.71 GB`，0 escape）+ 融合 Hyper-Connections。
    - `M >= 128`（`B=16..32` 与 Prefill）：**全精度 FP32 累加 FP8-PC Tensor Core GEMM（`FAST_ACCUM=0`）**，充分利用解锁后 4090 的 `~660 TFLOPS` 全精度 FP32 累加 FP8 算力，无降精度漂移，推动 `95K / 110K` 冷启动 Prefill 达 **`28.57K / 28.26K tok/s`（`+3.1%`）**。
  - **`287 / 287` 个零寄存器溢出 SM89 CUDA / Inline PTX 算子（`LDL=0, STL=0`）**：
    - 零额外显存原地重排 **NVFP4 MoE**（`M<=64` 纯 BF16 `PRMT+HMUL2` 精确确定性 W4A16 TC 解码 + `M>64` 全速 W4A8 `QMMA.16832` 成对 SiLU）。
    - 统一 **W4 Group-512 LM Head**（共享 `256 MB` 索引），同时加速 Target Greedy（`K=1`）、Target 精确 BF16 随机采样（`K=32`）与 DFlash2 草稿（`K=16`），DP4A + 3 级流水 IMMA + 精确 BF16 Top-64 重排。
    - **CUDA 13.2 硬件条件图（`cudaGraphCondTypeIf`）** GPU 自治投机闭环，在 GPU Suffix Mode 1A 命中时硬件直跳 5 层 DFlash2 与草稿 LM Head（零中途 CPU 同步），融合 **`B=1 W=8` 贝叶斯最优 Tree Verify**、**启动预捕获分桶 CUDA Graph**、**静态 `W=1` Auto-Bypass**、**Warp-K4 四 Token 瓦片 Ragged GDN Prefill**、**单次异步核 `reset_mamba_slot_k`** 及 **2-Pass `uint4` 共享内存极速采样**。
- **严格对标原始 BF16 权重精度**：所有精度审计直接对比 **原版 BF16 `Qwen4-35B-A3B` 黄金基准**（`golden_bf16_ref.json`，而非量化版 SGLang 输出）：**Top-1 `98.55%`（`272/276`）、Top-5 `100.00%`（`276/276`）、`Mean |d_logprob| = 0.02028`**（BF16 KV + FP32 SSM）；线上默认服务配置（FP4 KV + BF16 ReplaySSM）**Top-1 `98.19%` / Top-5 `100.00%`**；纯 Rust Tokenizer **`100%` bit-exact**；视觉多模态**逐字完全一致**；DFlash2 **`4/6` 黄金完全一致**（单路混合平均 **`707.6 tok/s`**）。

---

## 同机同提示词实测对比（vs [`sglang-Qwen4-35B-A3B-4090`](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090) `v2.7.0`）

> **测试环境**：单卡已解锁 **RTX 4090 48GB（`sm_89`，FP32 累加算力解锁）**、i7-13700KF（24 线程）、62.5 GiB 内存、SATA SSD（`~540 MB/s`）、CUDA `13.2`、驱动 `595.104.02`，空载 GPU（`0 MiB`），独立端口 `30099`。
> **严格对齐口径**：两者均以**开箱默认配置**运行 **`Qwen4-35B-A3B-NVFP4` + `DFlash2-FP8`**（`FP4` KV、`BF16` ReplaySSM、`B=32`、Suffix Mode 1A + `B=1 W=8` Tree Verify + `W=1` Auto-Bypass），采用完全相同的提示词与评测脚本（`bench_true_hh.py` 与 `eval_realworld.py`）。

### 1. 模型加载与服务就绪速度

| 指标 | SGLang `v2.7.0` | **Magnon（原生 C++/Rust）** | 加速比 |
|---|---:|---:|---:|
| **权重加载耗时（`bench-load`）** | `111.43 s` | **`17.49 s`** *（GPU 25.2 GB @ 3.61 GB/s + PLE 20.5 GB + 初始化 1.1 s）* | **`6.4×` 提速** 🏆 |
| **HTTP `/health` 就绪（冷启动）** | `179.0 s` | **`18.70 s`** *（含 `557 ms` 预捕获 17 个分桶 CUDA Graph）* | **`9.6×` 提速** 🏆 |

### 2. 高命中投机解码并发扩展（`bench_true_hh.py --bs 1 10 24 32 --max-tokens 512`）

| 并发数（`al = 8.000`） | SGLang `v2.7.0` (`tok/s`) | **Magnon (`tok/s`)** | Magnon 单步耗时 | 相对 SGLang 提速 |
|---|---:|---:|---:|---:|
| **`HH B=1`** | `771.7` | **`1,156.5`** | `6.92 ms` | **`+49.9%`** 🏆 |
| **`HH B=10`** | `4,572.2` | **`6,764.8 – 6,802.0`** | `11.76 – 11.83 ms` | **`+48.0% ~ +48.8%`** 🏆 |
| **`HH B=24`** | `8,760.0` | **`12,780.0 – 12,929.1`** | `14.85 – 15.02 ms` | **`+45.9% ~ +47.6%`** 🏆 |
| **`HH B=32`** | `9,771.6` | **`14,550.5 – 14,802.6`** | `17.29 – 17.59 ms` | **`+48.9% ~ +51.5%`** 🏆 |

### 3. 真实业务全场景评测（`eval_realworld.py`，开箱默认零环境变量）

| 测试场景（`Qwen4-35B-A3B-NVFP4 + DFlash2-FP8`） | SGLang `v2.7.0` (`tok/s`) | **Magnon (`tok/s`)** | 相对 SGLang 变化 |
|---|---:|---:|---:|
| **代码/JSON/配置/文档修改 `B=1`（`edit_t0`, `temp=0`）** | `701.3` | **`1,034.2`** | **`+47.5%`** 🏆 |
| **代码/JSON/配置/文档修改 `B=1`（`edit_t1`, `temp=1`）** | `649.5` | **`1,009.7`** | **`+55.5%`** 🏆 |
| **单路技术长文（`b1_prose`, `temp=0`）** | `257.3` | **`351.5`** *（峰值 `398.0`）* | **`+36.6%`** *（峰 `+54.7%`）* 🏆 |
| **单路中文散文（`b1_creative_cn`, `temp=0`）** | `199.8` | **`259.2`** | **`+29.7%`** 🏆 |
| **单路数学推理（`b1_math`, `temp=0`）** | `557.1` | **`712.3`** *（峰值 `735.2`）* | **`+27.9%`** *（峰 `+32.0%`）* 🏆 |
| **单路中文代码（`b1_cn_code`, `temp=0`）** | `542.0` | **`575.8`** *（峰值 `786.9`）* | **`+6.2%`** *（峰 `+45.2%`）* 🏆 |
| **日常生产 11 条均值（`daily_t0`, `temp=0`）** | `322.9` | **`446.6`** | **`+38.3%`** 🏆 |
| **日常生产 11 条均值（`daily_t1`, `temp=1`）** | `244.1` | **`311.6`** *（峰值 `354.0`）* | **`+27.7%`** *（峰 `+45.0%`）* 🏆 |
| **日常预热并发 `B=8`（`daily_b8_warmed`, `temp=1`）** | `791.0` | **`872.0`** *（峰值 `919.7`）* | **`+10.2%`** *（峰 `+16.3%`）* 🏆 |
| **非共享并发编码 `B=10`（`coding_b10`）** | `1,640.4` | `1,533.5` *（前次 `1,664.2`）* | `-6.5%` *（`+1.5%`）* |
| **非共享并发编码 `B=24`（`coding_b24`）** | `2,679.7` | **`2,920.2`** | **`+9.0%`** 🏆 |
| **非共享并发编码 `B=32`（`coding_b32`）** | `3,071.2` | **`3,189.3`** | **`+3.8%`** 🏆 |
| **低命中散文 `B=10`（`prose_b10`, `W=1` Bypass）** | `881.8` | **`1,120.0`** | **`+27.0%`** 🏆 |
| **低命中散文 `B=32`（`prose_b32`, `W=1` Bypass）** | `1,793.8` | **`2,558.6`** | **`+42.6%`** 🏆 |
| **非共享高命中 `B=1 / B=10 / B=32`（`hh_b*`）** | `714.4 / 4,286.6 / 9,839.5` | **`837.1 / 5,270.0 / 11,336.7`** | **`+17.2% / +22.9% / +15.2%`** 🏆 |
| **超长冷启动 Prefill `95K / 110K`** | `27,703.4 / 27,405.1` | **`28,566.2 / 28,262.1`** | **`+3.1% / +3.1%`** 🏆 |

### 4. 精度与功能验收（直接对标原始 BF16 权重基准）

> 精度验收以 **原版 BF16 `Qwen4-35B-A3B` 权重输出 logits** 为黄金参考（`golden_bf16_ref.json`，覆盖短对话、数学、中文代码、思考推理、高命中复写与 4K 大海捞针共 6 类用例、276 步 teacher-forced 验证），而非对比量化版 SGLang。

| 验收项（开箱默认配置） | 结果 | 实测指标 |
|---|---:|---|
| **纯 Rust 分词器一致性（`verify-tokenizer`）** | **通过** | **`15/15` 原文 + `5/5` 对话模板 = `100% BIT-EXACT`**（`30.3 ms` 加载） |
| **Teacher-Forced Logits 对比原始 BF16（`BF16 KV + FP32 SSM`）** | **通过** | **Top-1 `272/276 (98.55%)`**、**Top-5 `276/276 (100.00%)`**、**均值 `\|d_logprob\| = 0.02028`**（`short_hi 11/11`、`hh_verbatim 64/64 mean=0.00218`、`long_4k_needle 9/9 mean=0.00405`） |
| **Teacher-Forced Logits 对比原始 BF16（线上默认 `FP4 KV + BF16 SSM`）** | **通过** | **Top-1 `271/276 (98.19%)`**、**Top-5 `276/276 (100.00%)`**、**均值 `\|d_logprob\| = 0.03597`**（`short_hi 11/11`、`long_4k_needle 9/9`） |
| **DFlash2-FP8 投机解码一致性（`audit-dflash2 --fp4-kv --bf16-ssm`）** | **通过** | **`4/6` 黄金逐字完全一致**，综合 `al = 5.59`，**单路混合解码均值 `707.6 tok/s`**（`hh_verbatim 1,131.6`、`thinking_math 890.1`、`long_4k_needle 892.3`） |
| **27 层 BF16 视觉多模态（`audit-vision`）** | **通过** | **逐字完全一致（`" Red and blue."`）**，`ViT = 82.9 ms`，`step 4 <|im_end|> \|dlp\| = 0.00000` |
| **SASS 零寄存器溢出检查（`check_zero_spill.sh`）** | **通过** | **`287 / 287` 内核 0 溢出（`LDL = 0, STL = 0`）** |
| **OpenAI / SGLang HTTP & SSE 全端点测试（`tests/test_server_m2.sh`）** | **通过** | **`10/10` 全部通过**（`/v1/models`、`/v1/chat/completions` [贪婪+logprobs/思考/采样/工具调用/视觉/SSE]、`/v1/completions`、`/v1/responses`、`/generate`、`/metrics`） |

---

## 1. 解锁 RTX 4090 FP32 累加 Tensor Core 算力（必需）

消费级 RTX 4090 默认限制半速 FP32 累加 Tensor Core，需先通过 [**JustAResearcher/gpu-unlock-ada**](https://github.com/JustAResearcher/gpu-unlock-ada) 解锁全速 `sm_89` 算力（FP8 `~660 TFLOPS` / BF16 `~330 TFLOPS`），并彻底断电重启。

---

## 2. 模型权重下载（ModelScope / HuggingFace）

| 权重名称 | ModelScope | HuggingFace | 说明 |
|---|---|---|---|
| **Qwen4-35B-A3B-NVFP4**（主模型） | [RadixArk/Qwen4-35B-A3B-NVFP4](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-NVFP4) | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | `25.2 GB` GPU 权重 + `20.5 GB` 锁页 UVA PLE，单卡 `1.05M` 纯显存 FP4 KV（`B=32`） |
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

# 2. 校验全部 287 个 SM89 内核零寄存器溢出（LDL=0, STL=0）
bash scripts/check_zero_spill.sh build/libmagnon_engine.so

# 3. 编译纯 Rust CLI、加载器、分词器、调度器与 HTTP/SSE 服务
MAGNON_ENGINE_BUILD_DIR=$PWD/build cargo build --release --workspace
```

---

## 4. 离线预打包与一键启动服务

### 第一步：一次性离线打包（生成 `.magnon` + `.magnon.ple`）

将 safetensors 转为零反序列化、按显存 Arena 对齐的二进制缓存（后续加载仅 `~17.5 s`）：

```bash
export LD_LIBRARY_PATH="$PWD/build:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

./target/release/magnon pack \
  --model-dir ./models/Qwen4-35B-A3B-NVFP4 \
  --draft-dir ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --out ./magnon_cache/qwen4_nvfp4_dflash2_bf16.magnon
```

### 第二步：启动 OpenAI / SGLang 兼容服务

```bash
export LD_LIBRARY_PATH="$PWD/build:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

./target/release/magnon serve \
  --model-dir ./models/Qwen4-35B-A3B-NVFP4 \
  --pack-path ./magnon_cache/qwen4_nvfp4_dflash2_bf16.magnon \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --host 0.0.0.0 --port 30000
```

完整兼容 `/v1/chat/completions`（流式 SSE、工具调用、`reasoning_content`、`logprobs`/`top_logprobs`、base64/URL 图片多模态）、`/v1/completions`、`/v1/responses`、`/generate`、`/v1/models`、`/flush_cache`、`/health`、`/metrics`。

> **运行时开关（默认全开以获得最优速度与原始 BF16 精度）**：
> `MAGNON_W8A16_DENSE=0|1|2`（默认 `2`，仅 `M<=8`）、`MAGNON_FP8_PREFILL=0|2|3|4`（默认 `4`，全精度 `FAST_ACCUM=0` FP32 累加）、`MAGNON_NO_DF11=1`、`MAGNON_NO_W4_LMHEAD=1`、`MAGNON_NO_CUDA_GRAPH=1`、`MAGNON_NO_BUCKET_GRAPH=1`、`MAGNON_NO_WARMUP_GRAPHS=1`、`MAGNON_NO_TREE_VERIFY=1`、`MAGNON_NO_RAGGED_PREFILL=1`。

---

## 架构与目录结构

```text
magnon/
├── crates/
│   ├── magnon-cli/        # 统一 CLI：pack | bench-load | serve | verify-tokenizer | audit-bf16 | audit-dflash2 | audit-vision
│   ├── magnon-server/     # axum HTTP/SSE OpenAI + SGLang API 服务与 Prometheus /metrics
│   ├── magnon-scheduler/  # 连续批处理 + 4-token 页式 Radix 前缀缓存 + 突发合并调度
│   ├── magnon-tokenizer/  # 纯 Rust Qwen4 BPE、对话模板、思考与工具调用解析器
│   ├── magnon-vision/     # 纯 Rust Qwen4 图像预处理、切块与 3D MRoPE 坐标生成
│   ├── magnon-loader/     # Safetensors -> .magnon 打包器 + 自适应 mincore 双流 DMA 加载器
│   └── magnon-ffi/        # Magnon C ABI 安全 Rust 封装
├── engine/
│   ├── include/magnon/    # C ABI（c_api.h）、HAL（arena/device/kernel_registry）、Model IR 与算子头文件
│   ├── src/core/          # 静态 Arena、CUDA 13.2 条件图、启动分桶预捕获与 C ABI 入口
│   ├── src/models/        # Qwen4-35B-A3B 主模型、DFlash2-FP8 草稿与 27L BF16 视觉塔
│   └── kernels/           # 287 个零溢出 SM89 CUDA/PTX 内核（NVFP4 MoE、W8A16/DF11、W4 LM Head、QSA、GDN、DFlash2、Tree、Suffix、ViT）
├── scripts/               # check_zero_spill.sh（SASS 溢出审计）、sync_and_build_tc.sh
├── tests/                 # 端到端 HTTP/SSE 测试集（test_server_m2.sh）与 C++ 内核一致性单测
└── NOTES.md               # 各优化波次完整实测与精度审计记录
```

---

## 5. 验证、精度审计与性能基准

```bash
export LD_LIBRARY_PATH="$PWD/build:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 1. SASS 零寄存器溢出检查（287/287 内核 LDL=0, STL=0）
bash scripts/check_zero_spill.sh build/libmagnon_engine.so

# 2. C++ 内核级数值一致性单测（DF11-EXPREL 与 NVFP4 MoE）
./build/test_df11_parity
./build/test_moe_parity

# 3. 模型加载耗时基准
./target/release/magnon bench-load --pack-path ./magnon_cache/qwen4_nvfp4_dflash2_bf16.magnon

# 4. 纯 Rust 分词器、原始 BF16 精度审计、DFlash2 与视觉多模态验收
./target/release/magnon verify-tokenizer --model-dir ./models/Qwen4-35B-A3B-NVFP4 --golden ./golden_tokenizer.json
./target/release/magnon audit-bf16 --model-dir ./models/Qwen4-35B-A3B-NVFP4 --pack-path ./magnon_cache/qwen4_nvfp4_dflash2_bf16.magnon --golden ./golden_bf16_ref.json --teacher-force
./target/release/magnon audit-dflash2 --model-dir ./models/Qwen4-35B-A3B-NVFP4 --pack-path ./magnon_cache/qwen4_nvfp4_dflash2_bf16.magnon --golden ./golden_bf16_ref.json --fp4-kv --bf16-ssm
./target/release/magnon audit-vision --model-dir ./models/Qwen4-35B-A3B-NVFP4 --pack-path ./magnon_cache/qwen4_nvfp4_dflash2_bf16.magnon --golden ./golden_bf16_ref.json

# 5. 全套 10 端点 HTTP/SSE 与高命中服务测试
bash tests/test_server_m2.sh
```

## 开源协议

Apache License 2.0（详见 [LICENSE](LICENSE)）。
