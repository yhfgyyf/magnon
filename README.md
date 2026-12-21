# Magnon

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Stack: Rust + C++20 + CUDA/PTX](https://img.shields.io/badge/Stack-Rust%20%2B%20C%2B%2B20%20%2F%20CUDA%20%2F%20PTX-red.svg)](#key-technologies--repository-layout)
[![Runtime: Zero Python / PyTorch](https://img.shields.io/badge/Runtime-Zero%20Python%20%2F%20PyTorch-brightgreen.svg)](#key-technologies--repository-layout)
[![GPUs: Blackwell SM120 & Ada SM89](https://img.shields.io/badge/GPUs-Blackwell%20SM120%20%26%20Ada%20SM89-success.svg)](#supported-models--downloads)

**English** | **[中文](README_zh.md)**

**Magnon** is a native **C++20 / CUDA / PTX + Rust** LLM & VLM inference engine built from scratch with **zero Python, PyTorch, `transformers`, or Triton runtime dependencies**. It compiles into a single native binary (`magnon`) and CUDA shared library (`libmagnon_engine.so`), streams HuggingFace `.safetensors` weights directly to GPU with zero extra disk cache, and exposes OpenAI, Anthropic, and SGLang compatible HTTP/SSE APIs with full support for text generation, multimodal vision, tool calling, reasoning/thinking output, speculative decoding (`DFlash2`), and two-tier GPU + Host RAM prefix caching.

---

## Supported Models & Downloads

| Model | Capabilities | Target GPU | Size | ModelScope | HuggingFace |
|---|---|---|---|---|---|
| **Muse-Glimmer-1.5-30B-NVFP4** | Text + Vision + Tool Calling + Thinking | NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 96 GB) | ~17.4 GB | [ModelScope](https://modelscope.cn/models/meta-models/Muse-Glimmer-1.5-30B-NVFP4) | [HuggingFace](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) |
| **Muse-Glimmer-1.5-30B-NVFP4-assistant** | Official DFlash2 Draft (`W=16`) | Companion draft for Muse-Glimmer-1.5 | ~1.87 GB | [ModelScope](https://modelscope.cn/models/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) | [HuggingFace](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) |
| **Qwen4-35B-A3B-NVFP4** | Text + Vision + Tool Calling + Thinking | NVIDIA RTX 4090 48GB (`sm_89`)* | ~45.7 GB (`25.2 GB` GPU + `20.5 GB` RAM) | [ModelScope](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-NVFP4) | [HuggingFace](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) |
| **Qwen4-35B-A3B-Dflash2-FP8** | DFlash2-FP8 Draft (`W=8`) | Companion draft for Qwen4-35B-A3B | ~534 MB | [ModelScope](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) | [HuggingFace](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) |

> *\* For RTX 4090 48GB (`sm_89`), unlocking full FP32-accumulation Tensor Core throughput via [gpu-unlock-ada](https://github.com/JustAResearcher/gpu-unlock-ada) is recommended for best speed.*

### Download Weights

#### Option A: ModelScope (Recommended in Mainland China)

```bash
pip install -U modelscope

# Muse-Glimmer-1.5-30B-NVFP4 + Official DFlash2 Draft
modelscope download --model meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local_dir ./models/Muse-Glimmer-1.5-30B-NVFP4
modelscope download --model meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local_dir ./models/Muse-Glimmer-1.5-30B-NVFP4-assistant

# Qwen4-35B-A3B-NVFP4 + DFlash2-FP8 Draft
modelscope download --model RadixArk/Qwen4-35B-A3B-NVFP4 --local_dir ./models/Qwen4-35B-A3B-NVFP4
modelscope download --model yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8 --local_dir ./models/Qwen4-35B-A3B-Dflash2-FP8
```

#### Option B: HuggingFace

```bash
pip install -U huggingface_hub

# Muse-Glimmer-1.5-30B-NVFP4 + Official DFlash2 Draft
huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local-dir ./models/Muse-Glimmer-1.5-30B-NVFP4
huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local-dir ./models/Muse-Glimmer-1.5-30B-NVFP4-assistant

# Qwen4-35B-A3B-NVFP4 + DFlash2-FP8 Draft
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ./models/Qwen4-35B-A3B-NVFP4
huggingface-cli download yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8 --local-dir ./models/Qwen4-35B-A3B-Dflash2-FP8
```

---

## Performance & Accuracy Comparison

### 1. Muse-Glimmer-1.5-30B-NVFP4 on RTX PRO 6000 (96 GB)

> Head-to-head on a single **NVIDIA RTX PRO 6000 Blackwell (96 GB)** against latest `sgl-project/sglang` (`main` + PR `#59635`) across identical prompts and datasets. SGLang was run in text-only mode (`--language-model-only`, `512K` context), while Magnon ran with **Vision + 16 GiB Host RAM HiCache enabled** (`2.10M` GPU + `2.66M` Host RAM = `4.76M` total KV).

| Benchmark / Metric | **Magnon (Default)** | SGLang Default (`fp8_e4m3`, `marlin`) | SGLang PR `#59635` (`nvfp4`, `marlin`) | SGLang W4A4 (`fp8_e4m3`, `cutlass`) | Magnon vs SGLang Default / W4A4 |
|---|---:|---:|---:|---:|---:|
| **Cold Startup to `/health`** | **`2.06 s`** | `478.9 s` *(first run)* | `65.26 s` *(warm cache)* | `151.65 s` *(autotune)* | **`31.7×` faster** *(vs warm)* 🏆 |
| **VRAM Used / Free (96 GB)** | **`37.4 / 59.8 GB`** *(+Vision)* | `95.1 / 2.2 GB` *(text-only)* | `90.4 / 6.8 GB` *(text-only)* | `94.9 / 2.3 GB` *(text-only)* | **`-57.7 GB` VRAM** 🏆 |
| **Cold Prefill `4.6K / 70K / 140K`** | **`14,891 / 12,929 / 10,724 tok/s`** | `5,898 / 5,129 / 4,512` | `5,765 / 5,001 / 4,412` | `12,127 / 9,227 / 7,539` | **`2.38–2.52×` / `1.23–1.42×`** 🏆 |
| **Cold Prefill `280K / 427.5K`** | **`7,914 / 6,111 tok/s`** | `3,657 / 3,091` | `3,605 / 3,235` | `5,470 / 4,264` | **`1.98–2.16×` / `1.43–1.45×`** 🏆 |
| **`B=1` Decode `t=0` (`edit / math / code`)** | **`1,090 / 656 / 253 tok/s`** | `924 / 601 / 197` | `913 / 506 / 233` | `956 / 571 / 275` | **`1.09–1.28×`** 🏆 |
| **`B=1` Decode `t=1.0` (`code / math / edit`)** | **`464 / 519 / 670 tok/s`** | `159–250 / 391–476 / 777–938` | `183–232 / 522–562 / 810–901` | `210–222 / 494–547 / 821–1,008` | **Up to `2.93×` code, `1.33×` math** |
| **Long-Context Decode `4.6K / 140K / 427.5K`** | **`485 / 347 / 243 tok/s`** | `193 / 355 / 216` | `157 / 343 / 213` | `172 / 345 / 203` | **`1.12–2.51×` at 4.6K & 427.5K** 🏆 |
| **Concurrent `B=8` / `B=32` / `B=64`** | **`1,033 / 1,918 / 3,199 tok/s`** *(peak `4,455`)* | `642 / 1,082 / 1,130` | `612 / 988 / 1,090` | `840 / 1,766 / 2,010` | **`1.61× / 1.77× / 2.83×`** 🏆 |

**Accuracy & Feature Parity:**
- **Logit Accuracy**: `98.87%` Top-1 (`262/265`) vs W4A16+BF16 (`100%` in `--kv-dtype bf16` mode), `98.86%` Top-1 (`261/264`) vs QAT reference, **`100%` Top-5** across all cases.
- **Long-Context Recall**: **`6/6 (100%)`** Needle-in-a-Haystack exact recall from `4.6K` up to **`427.5K` tokens**.
- **Full Multimodality & Tooling**: `100%` bit-exact Rust tokenizer, Vision OCR/understanding, OpenAI/ATEM tool calling, and bit-exact L2 Host RAM prefix restore verified.

---

### 2. Qwen4-35B-A3B-NVFP4 on RTX 4090 (48 GB)

> Head-to-head on a single unlocked **RTX 4090 48GB** against [`sglang-Qwen4-35B-A3B-4090`](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090) (`v2.7.0`) using identical prompts and default serving configurations (`Qwen4-35B-A3B-NVFP4 + DFlash2-FP8`).

#### Startup & KV Cache Capacity

| Metric | SGLang `v2.7.0` | **Magnon** | Advantage |
|---|---:|---:|---:|
| **Direct `.safetensors` Startup to `/health`** | `179.0 s` | **`~16–20 s`** *(warm; `1.79 s` GPU stream, `0` extra disk)* | **`~9×` faster** 🏆 |
| **GPU KV Cache Capacity (FP4)** | `1,930,000 tok` | **`2,445,880 tok`** | **`+26.7%` GPU KV** 🏆 |
| **Combined L1 GPU + L2 Host RAM KV** | `~2,895,000 tok` | **`4,751,616 tok`** *(`2.45M` GPU + `2.31M` RAM)* | **`4.75M` total KV** 🏆 |

#### Speculative Decoding Throughput (`B = 1 .. 32`)

| Workload (`Qwen4-35B-A3B-NVFP4 + DFlash2-FP8`) | SGLang `v2.7.0` (`tok/s`) | **Magnon (`tok/s`)** | Speedup vs SGLang |
|---|---:|---:|---:|
| **High-Hit Speculative `B=1` / `B=10` / `B=24` / `B=32`** | `771.7 / 4,572.2 / 8,760.0 / 9,771.6` | **`1,159.7 / 6,983.3 / 12,937.7 / 14,919.9`** | **`+47.7% ~ +52.7%`** 🏆 |
| **Code/JSON/Doc Edit `B=1` (`t=0 / t=1`)** | `701.3 / 649.5` | **`1,042.6 / 1,028.2`** | **`+48.7% / +58.3%`** 🏆 |
| **Daily Production Mix `B=1` (`t=0 / t=1`)** | `322.9 / 244.1` | **`434.8 / 322.2`** | **`+34.7% / +32.0%`** 🏆 |
| **Math Reasoning / CN+Code `B=1`** | `557.1 / 542.0` | **`680.4 / 575.5`** | **`+22.1% / +6.2%`** 🏆 |
| **Technical Prose / CN Creative `B=1`** | `257.3 / 199.8` | **`351.2 / 258.9`** | **`+36.5% / +29.6%`** 🏆 |
| **Daily Concurrent `B=8` (`t=1`)** | `791.0` | **`865.2`** | **`+9.4%`** 🏆 |
| **Concurrent Coding `B=10` / `B=24` / `B=32`** | `1,640.4 / 2,679.7 / 3,071.2` | **`1,731.2 / 2,981.6 / 3,242.2`** | **`+5.5% ~ +11.3%`** 🏆 |
| **Low-Accept Prose `B=10` / `B=32`** | `881.8 / 1,793.8` | **`1,133.2 / 2,553.4`** | **`+28.5% / +42.3%`** 🏆 |
| **Cold Long Prefill `95K` / `110K`** | `27,703.4 / 27,405.1` | **`28,407.6 / 28,204.1`** | **`+2.5% / +2.9%`** 🏆 |

**Accuracy vs Original BF16:** **`98.55%` Top-1** (`BF16 KV`) / **`98.19%` Top-1** (default `FP4 KV`), **`100.00%` Top-5**, and `100%` bit-exact Rust tokenizer.

---

## Installation & Build from Source

### Prerequisites
- **OS**: Linux x86_64
- **CUDA Toolkit**: `13.0+` (`nvcc` + `libcublasLt`)
- **C++ Toolchain**: `cmake >= 3.24`, `ninja`, `g++ >= 13`
- **Rust Toolchain**: `cargo` (Rust 2024 edition, install via [rustup.rs](https://rustup.rs/))
- **No Python, Conda, PyTorch, or Triton required.**

### Build Steps

```bash
git clone https://github.com/yhfgyyf/magnon.git
cd magnon

# 1. Build the C++20 / CUDA engine library (libmagnon_engine.so)
#    Choose target GPU architecture:
#      - Blackwell RTX PRO 6000 : -DMAGNON_CUDA_ARCHS=120a
#      - RTX 4090               : -DMAGNON_CUDA_ARCHS=89
#      - Both architectures     : -DMAGNON_CUDA_ARCHS="89;120a"
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DMAGNON_CUDA_ARCHS=120a \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build -j$(nproc)

# 2. Build the native Rust CLI & HTTP/SSE server (target/release/magnon)
MAGNON_ENGINE_BUILD_DIR=$PWD/build cargo build --release --workspace
```

---

## Quick Start & API Usage

### 1. Start the Inference Server

Magnon streams HuggingFace `.safetensors` directories directly—no conversion or pre-packing step is required. If the draft model directory sits next to `--model-dir` with its standard name, `--draft-dir` is also detected automatically.

```bash
export LD_LIBRARY_PATH="$PWD/build:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Muse-Glimmer-1.5-30B-NVFP4 + Official DFlash2 (Blackwell RTX PRO 6000)
./target/release/magnon serve \
  --model-dir ./models/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft-dir ./models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --served-model-name Muse-Glimmer-1.5-30B-NVFP4 \
  --max-running-requests 64 \
  --host 0.0.0.0 --port 30000

# Qwen4-35B-A3B-NVFP4 + DFlash2-FP8 (RTX 4090 48GB)
./target/release/magnon serve \
  --model-dir ./models/Qwen4-35B-A3B-NVFP4 \
  --draft-dir ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --host 0.0.0.0 --port 30000
```

#### Common CLI Flags (`magnon serve`)

| Flag | Default | Description |
|---|---|---|
| `--model-dir <PATH>` | *(required)* | Path to downloaded HuggingFace / ModelScope model directory |
| `--draft-dir <PATH>` | auto-detect | Path to companion DFlash2 draft model directory |
| `--served-model-name <NAME>` | `Qwen4-35B-A3B-NVFP4` | Model name exposed by `/v1/models` and accepted in API requests |
| `--host <ADDR>` / `--port <PORT>` | `0.0.0.0` / `30099` | HTTP/SSE bind address and port |
| `--max-running-requests <N>` | `32` | Max concurrent active sequences (recommended `64` on 96 GB GPU, `32` on 48 GB GPU) |
| `--kv-dtype <MODE>` | `auto` | KV cache format: `auto` (recommended), `nvfp4_swa_fp8`, `fp4`, or `bf16` |
| `--hicache-host-gb <GiB>` | `-1` (auto) | Host RAM L2 prefix cache budget in GiB (`-1` = auto up to 16 GiB, `0` = disable) |
| `--no-dflash2` | `false` | Disable speculative decoding |
| `--no-vision` | `false` | Disable vision encoder (text-only mode) |

### 2. Call the API

Supported endpoints:
- **OpenAI-compatible**: `/v1/chat/completions` (streaming SSE, tool calling, `reasoning_content`, `logprobs`, vision images), `/v1/completions`, `/v1/responses`, `/v1/models`
- **Anthropic-compatible**: `/v1/messages` (streaming SSE, `thinking`, `tool_use`, images), `/v1/messages/count_tokens`
- **SGLang & Ops**: `/generate`, `/health`, `/server_info`, `/metrics`, `/flush_cache`

#### OpenAI Chat Completions (`curl`)

```bash
curl http://127.0.0.1:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Muse-Glimmer-1.5-30B-NVFP4",
    "messages": [{"role": "user", "content": "Explain speculative decoding in 3 bullet points."}],
    "temperature": 0.7,
    "max_tokens": 512,
    "stream": true
  }'
```

#### OpenAI Python SDK (Text or Multimodal Vision)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:30000/v1", api_key="not-needed")

resp = client.chat.completions.create(
    model="Muse-Glimmer-1.5-30B-NVFP4",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe what is in this image."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64_IMAGE>"}},
        ],
    }],
    max_tokens=512,
)
print(resp.choices[0].message.content)
```

#### Anthropic Messages API (`curl` / Claude Clients)

```bash
curl http://127.0.0.1:30000/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "Muse-Glimmer-1.5-30B-NVFP4",
    "max_tokens": 512,
    "messages": [{"role": "user", "content": "Write a quick sort in Rust."}]
  }'
```

---

## Key Technologies & Repository Layout

### Key Technologies (Brief Overview)
- **Zero-Python Native Runtime**: Pure Rust control plane (HTTP/SSE server, scheduler, tokenizer, vision preprocessing, weight loader) paired with a C++20/CUDA/PTX compute engine and static memory pools—eliminating Python GIL overhead and cold JIT startup.
- **Zero-Cache Direct `.safetensors` Streaming**: Parallel shard indexing and asynchronous pinned-memory streaming load weights directly onto GPU without offline conversion or extra disk files.
- **Native Low-Bit Quantization**: End-to-end support for NVFP4, FP8, and MXFP8 weight/activation/KV-cache execution tailored to Blackwell (`sm_120`) and Ada (`sm_89`) Tensor Cores.
- **DFlash2 Speculative Decoding**: Native block-speculative draft + lossless greedy/stochastic verification with automatic bypass under high concurrency.
- **CUDA Graphs & Continuous Batching**: Pre-captured decode graphs and ragged prefill batching minimize CPU launch overhead across both single-stream and high-concurrency traffic.
- **Two-Tier Radix Prefix Cache (L1 GPU + L2 Host RAM)**: Automatically shares and reuses common prompt prefixes across requests and offloads cold KV blocks to host RAM for multi-million-token effective context capacity.
- **Modular Multi-Architecture Design**: Clean separation between hardware abstraction, model runtimes, tokenizers, and vision preprocessors makes extending to new models and GPUs straightforward.

### Repository Layout

```text
magnon/
├── crates/
│   ├── magnon-cli/        # CLI entrypoints: serve | bench-load | verify-tokenizer | audit-* | check-env
│   ├── magnon-server/     # OpenAI, Anthropic & SGLang HTTP/SSE server + /metrics
│   ├── magnon-scheduler/  # Continuous batching + Two-tier L1/L2 Radix prefix cache
│   ├── magnon-tokenizer/  # Pure-Rust BPE tokenizers, chat templates, thinking & tool parsers
│   ├── magnon-vision/     # Pure-Rust multimodal image preprocessing
│   ├── magnon-loader/     # Direct .safetensors streaming loader
│   └── magnon-ffi/        # Safe Rust FFI bindings to libmagnon_engine.so
├── engine/
│   ├── include/magnon/    # C ABI, HAL, Model IR, runtime & kernel headers
│   ├── src/core/          # Static memory arenas, C ABI dispatch & L2 Host RAM cache
│   ├── src/models/        # Model runtimes (muse_glimmer, qwen4_nvfp4)
│   └── kernels/           # CUDA/PTX kernels for Blackwell (sm120) and Ada (sm89)
└── tests/                 # C++ kernel unit tests, golden accuracy fixtures & HiCache tests
```

---

## Running Tests (Optional)

```bash
export LD_LIBRARY_PATH="$PWD/build:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# C++ CUDA unit tests & Rust workspace tests
ctest --test-dir build --output-on-failure
MUSE_MODEL_DIR=./models/Muse-Glimmer-1.5-30B-NVFP4 cargo test --release --workspace

# Optional: verify weight loading speed & tokenizer parity
./target/release/magnon bench-load --model-dir ./models/Muse-Glimmer-1.5-30B-NVFP4
./target/release/magnon verify-tokenizer --model-dir ./models/Muse-Glimmer-1.5-30B-NVFP4 --golden tests/golden_muse_tokenizer.json
```

## License

Apache License 2.0 (see [LICENSE](LICENSE)).
