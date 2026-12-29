# Magnon

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Stack: Rust + C++20 + CUDA/PTX](https://img.shields.io/badge/Stack-Rust%20%2B%20C%2B%2B20%20%2F%20CUDA%20%2F%20PTX-red.svg)](#核心技术与项目结构)
[![Runtime: Zero Python / PyTorch](https://img.shields.io/badge/Runtime-Zero%20Python%20%2F%20PyTorch-brightgreen.svg)](#核心技术与项目结构)
[![GPUs: Blackwell SM120 & Ada SM89](https://img.shields.io/badge/GPUs-Blackwell%20SM120%20%26%20Ada%20SM89-success.svg)](#支持模型与下载地址)

**[English](README.md)** | **中文**

**Magnon** 是一款面向 NVIDIA Blackwell 与 Ada 显卡的原生 **C++20 / CUDA / PTX + Rust** 大语言模型与多模态推理引擎，支持 **Hy4.1-flash、Muse-Glimmer 和 Qwen4**。单个原生可执行程序（`magnon`）与 CUDA 动态库（`libmagnon_engine.so`）即可提供推理服务，**零 Python、PyTorch、`transformers` 与 Triton 运行时依赖**。

Magnon 直读 Hugging Face 与 ModelScope 的 `.safetensors` 权重，通过兼容 OpenAI、Anthropic 和 SGLang 的 HTTP/SSE 接口提供文本生成、视觉理解、工具调用与思考内容分离。Rust 调度器统一管理连续批处理、**DFly2.1 / DFlash2 投机解码**和 **GPU 显存 + 主机内存两级前缀缓存**。

---

## 支持模型与下载地址

| 模型名称 | 支持能力 | 适配显卡 | 权重体积 | ModelScope | HuggingFace |
|---|---|---|---|---|---|
| **Muse-Glimmer-1.5-30B-NVFP4** | 文本 + 视觉多模态 + 工具调用 + 深度思考 | NVIDIA RTX PRO 6000 Blackwell（`sm_120`, 96 GB） | ~17.4 GB | [ModelScope](https://modelscope.cn/models/meta-models/Muse-Glimmer-1.5-30B-NVFP4) | [HuggingFace](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) |
| **Muse-Glimmer-1.5-30B-NVFP4-assistant** | 官方 DFlash2 投机草稿模型（`W=16`） | Muse-Glimmer-1.5 配套草稿 | ~1.87 GB | [ModelScope](https://modelscope.cn/models/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) | [HuggingFace](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) |
| **Qwen4-35B-A3B-NVFP4** | 文本 + 视觉多模态 + 工具调用 + 深度思考 | NVIDIA RTX 4090 48GB（`sm_89`）* | ~45.7 GB（`25.2 GB` 显存 + `20.5 GB` 内存） | [ModelScope](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-NVFP4) | [HuggingFace](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) |
| **Qwen4-35B-A3B-Dflash2-FP8** | DFlash2-FP8 投机草稿模型（`W=8`） | Qwen4-35B-A3B 配套草稿 | ~534 MB | [ModelScope](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) | [HuggingFace](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) |
| **Hy4.1-flash-NVFP4** | 220B MoE + SigLIP2 视觉 + 内置 DFly2.1（`W=8`） | NVIDIA RTX PRO 6000 Blackwell（`sm_120`，96 GB）+ 主机内存 | 原版约 227 GB / NVFP4 + MXFP8 约 221 GB | [ModelScope](https://modelscope.cn/models/RadixArk/Hy4.1-flash-NVFP4) | [HuggingFace](https://huggingface.co/RadixArk/Hy4.1-flash-NVFP4) |

> *\* RTX 4090 48GB（`sm_89`）建议配合 [gpu-unlock-ada](https://github.com/JustAResearcher/gpu-unlock-ada) 解锁全速 FP32 累加 Tensor Core，以获得最佳推理速度。*

> **Hy4.1-flash** 将 Engram 表与词嵌入放在主机内存中。实测 MXFP8 版本的权重占用 `93.76 GB` 显存和 `127.46 GB` 主机内存，另需为 KV 缓存、工作区和操作系统预留空间。

### 模型下载命令

#### 方式一：ModelScope（国内推荐）

```bash
pip install -U modelscope

# 下载 Muse-Glimmer-1.5-30B-NVFP4 及官方 DFlash2 草稿模型
modelscope download --model meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local_dir ./models/Muse-Glimmer-1.5-30B-NVFP4
modelscope download --model meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local_dir ./models/Muse-Glimmer-1.5-30B-NVFP4-assistant

# 下载 Qwen4-35B-A3B-NVFP4 及 DFlash2-FP8 草稿模型
modelscope download --model RadixArk/Qwen4-35B-A3B-NVFP4 --local_dir ./models/Qwen4-35B-A3B-NVFP4
modelscope download --model yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8 --local_dir ./models/Qwen4-35B-A3B-Dflash2-FP8

# 下载 Hy4.1-flash-NVFP4（内置 DFly2.1）
modelscope download --model RadixArk/Hy4.1-flash-NVFP4 --local_dir ./models/Hy4.1-flash-NVFP4
```

#### 方式二：Hugging Face

使用 [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) 将各模型下载至独立目录。

```bash
pip install -U huggingface_hub

# 下载 Muse-Glimmer-1.5-30B-NVFP4 及官方 DFlash2 草稿模型
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local-dir ./models/Muse-Glimmer-1.5-30B-NVFP4
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local-dir ./models/Muse-Glimmer-1.5-30B-NVFP4-assistant

# 下载 Qwen4-35B-A3B-NVFP4 及 DFlash2-FP8 草稿模型
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ./models/Qwen4-35B-A3B-NVFP4
hf download yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8 --local-dir ./models/Qwen4-35B-A3B-Dflash2-FP8

# 下载 Hy4.1-flash-NVFP4（内置 DFly2.1）
hf download RadixArk/Hy4.1-flash-NVFP4 --local-dir ./models/Hy4.1-flash-NVFP4
```

---

## 推理速度与精度对比

### 1. Muse-Glimmer-1.5-30B-NVFP4 · RTX PRO 6000（96 GB）

> 在单卡 **NVIDIA RTX PRO 6000 Blackwell（96 GB）** 上使用相同提示词与数据集，直接对比最新 `sgl-project/sglang`（`main` + 官方 PR `#59635`）。SGLang 以纯文本模式运行（`--language-model-only`，`512K` 上下文）；Magnon 在**同时启用视觉多模态与 16 GiB 内存两级缓存**（`2.10M` 显存 + `2.66M` 内存 = `4.76M` 总 KV 容量）下完成全部实测。

| 测试指标 / 场景 | **Magnon（默认）** | SGLang 默认（`fp8_e4m3`, `marlin`） | SGLang PR `#59635`（`nvfp4`, `marlin`） | SGLang W4A4（`fp8_e4m3`, `cutlass`） | Magnon vs SGLang 默认 / W4A4 |
|---|---:|---:|---:|---:|---:|
| **冷启动至 `/health` 就绪** | **`2.06 s`** | `478.9 s` *（首次运行）* | `65.26 s` *（热缓存）* | `151.65 s` *（含调优）* | **快 `31.7×`** *（对比热缓存）* 🏆 |
| **显存占用 / 剩余（96 GB）** | **`37.4 / 59.8 GB`** *（含视觉）* | `95.1 / 2.2 GB` *（仅文本）* | `90.4 / 6.8 GB` *（仅文本）* | `94.9 / 2.3 GB` *（仅文本）* | **节省 `57.7 GB` 显存** 🏆 |
| **冷启动 Prefill `4.6K / 70K / 140K`** | **`14,891 / 12,929 / 10,724 tok/s`** | `5,898 / 5,129 / 4,512` | `5,765 / 5,001 / 4,412` | `12,127 / 9,227 / 7,539` | **`2.38–2.52×` / `1.23–1.42×`** 🏆 |
| **冷启动 Prefill `280K / 427.5K`** | **`7,914 / 6,111 tok/s`** | `3,657 / 3,091` | `3,605 / 3,235` | `5,470 / 4,264` | **`1.98–2.16×` / `1.43–1.45×`** 🏆 |
| **单路解码 `t=0`（`edit / math / code`）** | **`1,090 / 656 / 253 tok/s`** | `924 / 601 / 197` | `913 / 506 / 233` | `956 / 571 / 275` | **`1.09–1.28×`** 🏆 |
| **单路解码 `t=1.0`（`code / math / edit`）** | **`464 / 519 / 670 tok/s`** | `159–250 / 391–476 / 777–938` | `183–232 / 522–562 / 810–901` | `210–222 / 494–547 / 821–1,008` | **代码最高 `2.93×`、数学 `1.33×`** |
| **长上下文解码 `4.6K / 140K / 427.5K`** | **`485 / 347 / 243 tok/s`** | `193 / 355 / 216` | `157 / 343 / 213` | `172 / 345 / 203` | **4.6K 与 427.5K 领先 `1.12–2.51×`** 🏆 |
| **高并发吞吐 `B=8` / `B=32` / `B=64`** | **`1,033 / 1,918 / 3,199 tok/s`** *（峰值 `4,455`）* | `642 / 1,082 / 1,130` | `612 / 988 / 1,090` | `840 / 1,766 / 2,010` | **`1.61× / 1.77× / 2.83×`** 🏆 |

**精度与功能验证：**
- **输出精度一致**：对标 W4A16+BF16 基线 Top-1 一致率 **`98.87%`（`262/265`）**（`--kv-dtype bf16` 模式下 **`100%`**），对标 QAT 参考基线 Top-1 **`98.86%`（`261/264`）**，全部用例 **Top-5 `100%`**。
- **超长上下文召回**：`4.6K` 至 **`427.5K` token** 大海捞针测试 **`6/6 (100%)`** 精确召回。
- **全功能完整通过**：纯 Rust 分词器 `100%` 比特级一致，视觉图片识别、OpenAI / ATEM 工具调用、L2 内存前缀缓存无损恢复全部通过验收。

**长文多轮问答**　对 `9,217` token 的输入只改写末尾，Magnon 可复用前 `8,192` token。开启额外检查点后，生成 1 个 token 的端到端延迟中位数由 `582.64 ms` 降至 **`87.42 ms`（快 6.67×）**。每种配置独立启动 4 次，每次取 3 轮稳态样本。

---

### 2. Qwen4-35B-A3B-NVFP4 · RTX 4090（48 GB）

> 在单卡已解锁 **RTX 4090 48GB** 上使用相同提示词与默认配置，直接对比 [`sglang-Qwen4-35B-A3B-4090`](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090)（`v2.7.0`），测试组合均为 `Qwen4-35B-A3B-NVFP4 + DFlash2-FP8`。

#### 启动速度与 KV Cache 容量

| 指标 | SGLang `v2.7.0` | **Magnon** | 优势 |
|---|---:|---:|---:|
| **直读 `.safetensors` 至 `/health` 就绪** | `179.0 s` | **`~16–20 s`** *（温启动；`1.79 s` 显存流式加载，零额外磁盘）* | **约 `9×` 提速** 🏆 |
| **GPU 显存 KV 容量（FP4）** | `1,930,000 tok` | **`2,445,880 tok`** | **`+26.7%` 显存 KV** 🏆 |
| **L1 显存 + L2 内存总 KV 容量** | `~2,895,000 tok` | **`4,751,616 tok`** *（`2.45M` 显存 + `2.31M` 内存）* | **总计 `4.75M` KV** 🏆 |

#### 推理吞吐对比（`B = 1 .. 32`）

| 测试场景（`Qwen4-35B-A3B-NVFP4 + DFlash2-FP8`） | SGLang `v2.7.0` (`tok/s`) | **Magnon (`tok/s`)** | 相对 SGLang 提速 |
|---|---:|---:|---:|
| **高命中投机解码 `B=1` / `B=10` / `B=24` / `B=32`** | `771.7 / 4,572.2 / 8,760.0 / 9,771.6` | **`1,159.7 / 6,983.3 / 12,937.7 / 14,919.9`** | **`+47.7% ~ +52.7%`** 🏆 |
| **代码/JSON/文档编辑 `B=1`（`t=0 / t=1`）** | `701.3 / 649.5` | **`1,042.6 / 1,028.2`** | **`+48.7% / +58.3%`** 🏆 |
| **日常生产综合场景 `B=1`（`t=0 / t=1`）** | `322.9 / 244.1` | **`434.8 / 322.2`** | **`+34.7% / +32.0%`** 🏆 |
| **数学推理 / 中文编码 `B=1`** | `557.1 / 542.0` | **`680.4 / 575.5`** | **`+22.1% / +6.2%`** 🏆 |
| **技术长文 / 中文散文 `B=1`** | `257.3 / 199.8` | **`351.2 / 258.9`** | **`+36.5% / +29.6%`** 🏆 |
| **日常并发 `B=8`（`t=1`）** | `791.0` | **`865.2`** | **`+9.4%`** 🏆 |
| **并发编码 `B=10` / `B=24` / `B=32`** | `1,640.4 / 2,679.7 / 3,071.2` | **`1,731.2 / 2,981.6 / 3,242.2`** | **`+5.5% ~ +11.3%`** 🏆 |
| **低命中散文 `B=10` / `B=32`** | `881.8 / 1,793.8` | **`1,133.2 / 2,553.4`** | **`+28.5% / +42.3%`** 🏆 |
| **超长冷启动 Prefill `95K` / `110K`** | `27,703.4 / 27,405.1` | **`28,407.6 / 28,204.1`** | **`+2.5% / +2.9%`** 🏆 |

**精度验证（对标原始 BF16 权重）：** `BF16 KV` 模式 Top-1 **`98.55%`**、默认 `FP4 KV` 模式 Top-1 **`98.19%`**、**Top-5 `100.00%`**，纯 Rust 分词器 `100%` 比特级一致。

**默认配置复测**　在同型号显卡上独立启动两次服务，`B=32` 高命中投机解码吞吐中位数为 **`14,793.2 tok/s`**，`95K / 110K` 冷启动 Prefill 吞吐中位数为 **`28,126 / 27,884 tok/s`**。这组复测与上方的同场对比独立计量。

---

### 3. Hy4.1-flash-NVFP4-MXFP8 · RTX PRO 6000（96 GB）

> 单卡 **NVIDIA RTX PRO 6000 Blackwell**，启用 `W4A4` 路由专家、BF16 MLA KV、内置 **DFly2.1（`W=8`）**、GPU 后缀匹配与 CUDA Graph。下表均为 HTTP 服务实测中位数。

#### 长文多轮问答

| 输入长度 | 复用前缀 | 仅保留末尾检查点 TTFT | 额外保留中间检查点 TTFT | 提速 |
|---|---:|---:|---:|---:|
| **`4.7K` token** | `4,096` | `378.79 ms` | **`110.17 ms`** | **`3.44×`** |
| **`70K` token** | `69,632` | `5,001.64 ms` | **`105.13 ms`** | **`47.58×`** |

每轮先加载文档，再更换末尾的问题。TTFT 从发起追问计至收到第一个非空流式内容包。两组均使用有序归约并关闭分段合批。首次读取文档时仍需计算完整输入。

#### 分段 Prefill 与投机解码

| 测试场景 | 并发数 | Magnon |
|---|---|---:|
| **高命中投机解码**（生成 512 token） | `B=1 / 10 / 24 / 32` | **`456.1 / 2,872.4 / 4,739.6 / 5,973.4 tok/s`** |
| **短请求**（输入 36–41 token，生成 16 token） | `B=4 / 8` | 首包延迟中位数 **`73.0 / 134.3 ms`** |
| **并发文本生成**（输入 44–51 token，最多生成 200 token） | `B=32` | **`893.1 tok/s`** |

与只合批 128 token 段的策略相比，变长合批使 `B=4 / 8` 的短请求首包延迟分别降低 **`37.3% / 41.5%`**，`B=32` 的并发文本生成吞吐提升 **`6.6%`**。

---

## 安装与源码编译

### 环境要求
- **操作系统**：Linux x86_64
- **CUDA Toolkit**：`13.0+`（含 `nvcc` 与 `libcublasLt`）
- **C++ 构建工具**：`cmake >= 3.24`、`ninja`、`g++ >= 13`
- **Rust 工具链**：`cargo`（Rust 2024 edition，可通过 [rustup.rs](https://rustup.rs/) 安装）
- **全程无需 Python、Conda、PyTorch 或 Triton。**

### 编译步骤

```bash
git clone https://github.com/yhfgyyf/magnon.git
cd magnon

# 1. 编译 C++20 / CUDA 推理引擎库（libmagnon_engine.so）
#    按目标显卡选择架构参数：
#      - Blackwell RTX PRO 6000 : -DMAGNON_CUDA_ARCHS=120a
#      - RTX 4090               : -DMAGNON_CUDA_ARCHS=89
#      - 同时支持双架构         : -DMAGNON_CUDA_ARCHS="89;120a"
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DMAGNON_CUDA_ARCHS=120a \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build -j$(nproc)

# 2. 编译原生 Rust CLI 与 HTTP/SSE 服务端（target/release/magnon）
MAGNON_ENGINE_BUILD_DIR=$PWD/build cargo build --release --workspace
```

使用 NVCC 13.2.51 且仅编译 `120a` 时，Hy4.1-flash 默认对五个内核实例启用函数名优化，无需安装 CUTLASS。向 CMake 传入 `-DMAGNON_HY4_PTXAS_TUNING=OFF` 并重新编译即可关闭。

---

## 快速开始与使用方式

### 1. 启动推理服务

以下命令任选其一启动服务。Magnon 会自动发现与主模型同级且使用标准名称的 DFlash2 草稿目录。Hy4.1-flash 已内置 DFly2.1。

```bash
export LD_LIBRARY_PATH="$PWD/build:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 启动 Muse-Glimmer-1.5-30B-NVFP4 + 官方 DFlash2（Blackwell RTX PRO 6000）
./target/release/magnon serve \
  --model-dir ./models/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft-dir ./models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --served-model-name Muse-Glimmer-1.5-30B-NVFP4 \
  --max-running-requests 64 \
  --host 0.0.0.0 --port 30000

# 启动 Qwen4-35B-A3B-NVFP4 + DFlash2-FP8（RTX 4090 48GB）
./target/release/magnon serve \
  --model-dir ./models/Qwen4-35B-A3B-NVFP4 \
  --draft-dir ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --host 0.0.0.0 --port 30000

# 启动 Hy4.1-flash-NVFP4 + 内置 DFly2.1（Blackwell RTX PRO 6000）
./target/release/magnon serve \
  --model-dir ./models/Hy4.1-flash-NVFP4 \
  --host 0.0.0.0 --port 30000
```

#### 可选的 Hy4.1-flash MXFP8 导出

Magnon 可在加载原版时量化稠密层，也可直接读取预量化权重。如需生成独立的 MXFP8 目录，请额外预留约 **221 GB 磁盘空间**，编译完成后执行一次导出。

```bash
./target/release/magnon export-quant \
  --model-dir ./models/Hy4.1-flash-NVFP4 \
  --out-dir ./models/Hy4.1-flash-NVFP4-MXFP8
```

#### SM120 上的 Hy4 分段 Prefill

短文本并发服务可同时开启 W2 有序归约、稀疏注意力同分时按位置排序、固定 cuBLASLt 算法选择和分段预填充。调度器将独立且未命中缓存的文本段合批，每段 17 到 512 个 token。`MAGNON_HY4_PREFILL_GROUP=N`（2 到 16）设置每批段数，每批最多 **N × 128 个 token**（下限为 512）。模型将路由专家合批计算，每条请求独立执行注意力和投影。

```bash
MAGNON_HY4_ORDERED_W2=1 MAGNON_HY4_ORDERED_DSA=1 MAGNON_HY4_FIXED_LT=1 \
MAGNON_HY4_PREFILL_GROUP=16 ./target/release/magnon serve \
  --model-dir ./models/Hy4.1-flash-NVFP4-MXFP8 \
  --host 127.0.0.1 --port 30000
```

设置 `MAGNON_HY4_TRACE_PREFILL=1` 可查看批量与分段长度。设置 `MAGNON_HY4_PREFILL_RAGGED=0` 可限定为仅合批 128 token 的末段。省略 `MAGNON_HY4_PREFILL_GROUP` 即使用默认调度。`MAGNON_HY4_PREFILL_4X128=1` 是每批 4 段的旧写法。

#### SM120 上的 Hy4 解码选项

以下开关默认关闭，可以互相组合，也可以与分段 Prefill 同时使用。

| 变量 | 作用 |
|---|---|
| `MAGNON_HY4_DENSE_ALIGN=1` | 加快 17 到 128 行的 MXFP8 稠密层，结果逐位一致。 |
| `MAGNON_HY4_VERIFY_TAU=<0..1>` | 只验证联合置信度达到阈值的前若干个 DFly2.1 草稿。整批共用一个阈值，置信度高的请求会得到更多验证行。建议从 `0.3` 开始，`0` 表示保留全部 8 行。 |
| `MAGNON_HY4_MAX_DF_BATCH=<1..32>` | 仍使用 DFly2.1 起草的最大并发请求数（默认 `8`）。大于 8 时吞吐更高，但每个 token 在更宽的批次中计算，logits 与默认的单 token 路径有小幅差异。 |

#### Hy4 分层 KV 与长短请求混跑

Hy4.1-flash 在 `serve`、`audit-bf16` 和 `audit-dflash2` 中默认使用 `--kv-arch uva_comp --kv-evict lru --kv-host-gb 16`。16 GiB 主存预算只包括压缩 KV 历史和原文回退池，Engram、词嵌入和其他主存开销另计。启动日志会显示实际架构、逻辑 token 容量和锁页量。

多文档场景下，主存充裕时可用 `--kv-host-gb 32` 保留更多独立前缀。要按主存容量自动选择架构和预算，传入 `--kv-arch auto --kv-host-gb 0`。UVA 注册失败时，引擎会回退到 DMA。

- 仅对同时有预填充和解码就绪的 Hy4 分层纯文本请求，设置 `MAGNON_HY4_INTERLEAVE_TOKENS=4096` 可在一个预填充块后派发一轮解码。支持 512、1024、2048、4096 和 8192，默认关闭。如果有一路本轮只产生思考起止标记，下一块上限暂降为 512。实际输出间隔取决于上下文、硬件和客户端可见内容。
- `MAGNON_HY4_PREFILL_PROBE=0` 可关闭长预填充的缺失组计数，始终按保守行数分批。默认共享临时区为 32,768 组。运行上限不超过 48 时，可用 `MAGNON_HY4_TRANSIENT_GROUPS=24576` 对照较小临时区。
- 诊断时可用 `MAGNON_HY4_KV_TRACE=1` 查看每层累计计数。阶段 0 到 3 依次为预填充、普通解码、草稿与验证。字节计数表示请求的数据量。用 `MAGNON_HY4_PROGRESS=1` 记录排队、调度与输出时间，日志包含请求和输出 token ID，仅用于受控测试。
- [测试脚本](tests/bench_hy4_kv.py) 会清理所连接服务的前缀缓存。只在独立测试实例运行，例如 `python3 tests/bench_hy4_kv.py --port 30100 --cases warmup,C1,C2 --out run-1`。服务打开进度日志后，可追加 `--progress-log server.log` 同时核对服务端提交间隔。
- 做单路确定性审计时，用 `MAGNON_HY4_ORDERED_W2=1 MAGNON_HY4_ORDERED_DSA=1 MAGNON_HY4_FIXED_LT=1` 启动服务。脚本加 `--cases D1 --require-replay-match` 后会对同一份 100 万 token 输入逐个核对冷跑和热重放的全部 512 个输出 ID。

#### 常用启动参数（`magnon serve`）

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model-dir <PATH>` | *（必填）* | 下载好的 ModelScope / HuggingFace 主模型目录路径 |
| `--draft-dir <PATH>` | 自动探测 | 配套 DFlash2 草稿模型目录路径 |
| `--served-model-name <NAME>` | 按架构自动选择 | 对外暴露的模型名（用于 `/v1/models` 及请求体 `model` 字段） |
| `--host <ADDR>` / `--port <PORT>` | `0.0.0.0` / `30099` | HTTP/SSE 监听地址与端口 |
| `--max-running-requests <N>` | `32` | 最大并发请求数。上方 Muse 示例使用 `64`。 |
| `--kv-dtype <MODE>` | `auto` | Hy4 默认 `bf16`，Muse 默认 `nvfp4_swa_fp8`，Qwen4 默认 `fp4` |
| `--kv-arch <MODE>` | Hy4 用 `uva_comp`，其他模型用 `full_gpu` | 支持 `full_gpu`、`uva_raw`、`dma_raw`、`uva_comp`、`dma_comp` 和 `auto`。Hy4 显式指定 `auto` 时按主存容量选择架构。 |
| `--kv-evict <POLICY>` | `lru` | 分层 KV 的 GPU 热池淘汰策略：`lru`、`freq_decay`、`fair_quota` |
| `--kv-host-gb <GiB>` | Hy4 的 `uva_comp` 用 `16`，其他情况用 `0` | 分层 KV 主存预算，0 表示自动分配 |
| `--kv-hot-groups <N>` | `0` | 每层热组上限，0 表示按剩余显存分配 |
| `--kv-nvme-dir <PATH>` / `--kv-nvme-gb <GiB>` | 关闭 / `64` | 可选 L3 NVMe 冷 KV 缓存目录与配额（建议配合高速 NVMe SSD 使用） |
| `--hicache-host-gb <GiB>` | `-1`（自动） | `full_gpu` 模式下 L2 内存前缀缓存上限（`-1` 自动最高 16 GiB，`0` 关闭） |
| `--no-dflash2` | `false` | 关闭投机解码 |
| `--no-suffix` | `false` | 关闭后缀匹配 |
| `--no-vision` | `false` | 关闭视觉编码器（纯文本模式） |

### 2. 调用 API

支持的接口端点：
- **OpenAI 兼容**：`/v1/chat/completions`（流式 SSE、工具调用、`reasoning_content`、`logprobs`、图片多模态）、`/v1/completions`、`/v1/responses`、`/v1/models`
- **Anthropic 兼容**：`/v1/messages`（流式 SSE、`thinking`、`tool_use`、图片输入）、`/v1/messages/count_tokens`
- **SGLang 与运维**：`/generate`、`/health`、`/server_info`、`/metrics`、`/flush_cache`

#### OpenAI 对话接口（`curl`）

```bash
curl http://127.0.0.1:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Muse-Glimmer-1.5-30B-NVFP4",
    "messages": [{"role": "user", "content": "用三句话简要介绍什么是投机解码。"}],
    "temperature": 0.7,
    "max_tokens": 512,
    "stream": true
  }'
```

#### OpenAI Python SDK（文本 / 视觉多模态）

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:30000/v1", api_key="not-needed")

resp = client.chat.completions.create(
    model="Muse-Glimmer-1.5-30B-NVFP4",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "请描述这张图片里的内容。"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64_IMAGE>"}},
        ],
    }],
    max_tokens=512,
)
print(resp.choices[0].message.content)
```

#### Anthropic Messages 接口（`curl` / Claude 客户端）

```bash
curl http://127.0.0.1:30000/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "Muse-Glimmer-1.5-30B-NVFP4",
    "max_tokens": 512,
    "messages": [{"role": "user", "content": "用 Rust 写一个快速排序。"}]
  }'
```

---

## 核心技术与项目结构

### 核心技术简介
- **纯原生零 Python 架构**：Rust 控制面（HTTP/SSE 服务、请求调度、分词、视觉预处理与权重加载）搭配 C++20/CUDA/PTX 计算引擎与静态显存池，消除 Python GIL 与冷启动 JIT 开销。
- **零缓存直读 `.safetensors` 流式加载**：通过并行索引与锁页异步传输将权重直接送入显存，无需离线转换，不占用额外磁盘空间。
- **原生低比特量化计算**：面向 Blackwell（`sm_120`）与 Ada（`sm_89`）Tensor Core 实现 NVFP4、FP8 与 MXFP8 权重、激活及 KV Cache 推理。
- **DFly2.1 与 DFlash2 投机解码**　Hy4 内置 DFly2.1，草稿窗口为 8 个 token。Muse 与 Qwen4 使用独立的 DFlash2 草稿模型，窗口分别为 16 和 8 个 token。
- **CUDA Graph 与连续批处理**：结合预捕获解码计算图与变长预填充合批，显著降低单路延迟并提升高并发吞吐。
- **两级 Radix 前缀缓存（L1 显存 + L2 主机内存）**：跨请求自动复用公共上下文前缀，并将冷 KV 自动换出至主机内存以扩展有效上下文容量。
- **长文公共前缀复用**　同一文档更换末尾问题时，Hy4 与 Muse 可从中间检查点恢复。纯文本请求且状态槽至少有 3 个时，调度器默认在原有分块边界额外保存一份状态，分块间隔分别为 `4,096` 和 `8,192` token。原样重放仍可命中更靠近末尾的整页检查点。设置 `MAGNON_PREFIX_REUSE=0` 可关闭额外检查点，仅关闭 Hy4 时使用 `MAGNON_HY4_PREFIX_REUSE=0`。
- **模块化多模型扩展**：清晰解耦硬件抽象层、模型运行时、分词器与视觉编码模块，便于持续适配更多模型与显卡。

### 目录结构

```text
magnon/
├── crates/
│   ├── magnon-cli/        # 统一命令行：serve | export-quant | bench-load | verify-tokenizer | audit-* | check-env
│   ├── magnon-server/     # OpenAI / Anthropic / SGLang HTTP/SSE 服务与 /metrics
│   ├── magnon-scheduler/  # 连续批处理调度器与 L1/L2 两级 Radix 前缀缓存
│   ├── magnon-tokenizer/  # 纯 Rust BPE 分词器、对话模板、思考与工具解析器
│   ├── magnon-vision/     # 纯 Rust 多模态图像预处理
│   ├── magnon-loader/     # 直读 .safetensors 流式权重加载器
│   └── magnon-ffi/        # libmagnon_engine.so 安全 Rust FFI 封装
├── engine/
│   ├── include/magnon/    # C ABI、HAL、Model IR、运行时与算子头文件
│   ├── src/core/          # 静态内存池、C ABI 分发层与 L2 内存缓存
│   ├── src/models/        # 模型运行时（muse_glimmer、qwen4_nvfp4、hy4_flash）
│   └── kernels/           # 面向 Blackwell（sm120）与 Ada（sm89）的 CUDA/PTX 算子
└── tests/                 # C++ 算子单测、精度基准与 HiCache 测试脚本
```

---

## 运行测试（可选）

```bash
export LD_LIBRARY_PATH="$PWD/build:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 运行 C++ CUDA 单元测试与 Rust 工作区测试
ctest --test-dir build --output-on-failure
MUSE_MODEL_DIR=./models/Muse-Glimmer-1.5-30B-NVFP4 cargo test --release --workspace

# 可选：测试权重加载速度与分词器一致性
./target/release/magnon bench-load --model-dir ./models/Muse-Glimmer-1.5-30B-NVFP4
./target/release/magnon verify-tokenizer --model-dir ./models/Muse-Glimmer-1.5-30B-NVFP4 --golden tests/golden_muse_tokenizer.json
```

以下可选的 Python 3 集成测试会清空前缀缓存。请在专用本地服务上选择对应模型的命令，测试 Hy4 时使用上面的分段 Prefill 配置。

```bash
python3 tests/test_prefix_reuse.py 30000             # Muse
python3 tests/test_prefix_reuse.py 30000 --qwen4     # Qwen4
python3 tests/test_hy4_prefill.py 30000              # Hy4.1-flash
```

## 开源协议

Apache License 2.0（详见 [LICENSE](LICENSE)）。
