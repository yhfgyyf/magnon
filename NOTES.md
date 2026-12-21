# Magnon Engineering Run Record (Append-Only)

## G1 Identity & Environment Baseline (2026-12-19)
- Local repo: `/home/yyf/magnon` (master source, synced to `tc:/home/tc/magnon`)
- Reference SGLang repo: `/home/yyf/data2/models/RadixArk/sglang-Qwen4-35B-A3B-4090` (commit `de92b56`, tag `v2.7.0`)
- Target test/bench server: `tc` (`NVIDIA GeForce RTX 4090`, 49140 MiB, `sm_89`, driver `595.104.02`, CUDA `13.2.51`, `g++ 13.3.0`, i7-13700KF 24T, 62 GiB RAM, Samsung SSD 860 EVO 500GB SATA SSD, 161 GB free)
- Model checkpoints on `tc`:
  - Target: `/home/tc/models/Qwen4-35B-A3B-NVFP4` (46.86 GB, 11 shards, 124,267 tensors)
  - Draft: `/home/tc/models/Qwen4-35B-A3B-Dflash2-FP8` (534 MB, 1 shard, 117 tensors)

## G3 Quiet Device Preflight (`tc`, 2026-12-19 19:22)
- Command: `/home/tc/gpu_schedule.sh stop_miner && sleep 3 && nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv`
- Output: `0` compute apps, `0 MiB / 49140 MiB`, `49°C`, `2520 MHz SM / 10501 MHz Mem`, `2% util`.
- Note: Must run `/home/tc/gpu_schedule.sh start_miner` after all targets are met.

## Pre-Design Measurements (Read-Only Evidence)
- Real Qwen4-35B-A3B-NVFP4 BF16 exponent Shannon entropy on `tc`:
  - `layers.0.linear_attn.in_proj_qkv`: `H_exp=2.652b` -> `10.65 b/w` (`33.4%` lossless reduction, `top16=100.0%`)
  - `layers.0.linear_attn.out_proj`: `H_exp=2.740b` -> `10.74 b/w` (`32.9%` lossless reduction, `top16=100.0%`)
  - `layers.3.self_attn.q_proj`: `H_exp=2.619b` -> `10.62 b/w` (`33.6%` lossless reduction, `top16=100.0%`)
  - `layers.0.attn_hc.{down,up}`: `H_exp=2.897/2.982b` -> `10.90-10.98 b/w` (`31.4-31.9%` lossless reduction)
  - `shared_expert.gate_proj` & `lm_head.weight`: `H_exp=2.608/2.607b` -> `10.61 b/w` (`33.7%` lossless reduction)
- SGLang v2.7.0 startup breakdown (`tc:/home/tc/logs/sglang.log`):
  - Target weights: `111.43s`, DFlash2: `1.09s`, FI-SM89-Opt prewarm: `24s`, Graph capture: `4.4s`, Total READY: `~179s`.

## M0 Milestone Verified Measurements (`tc`, 2026-12-19)
- Zero-spill gate: `bash scripts/check_zero_spill.sh build/libmagnon_engine.so` -> PASS (`0` spills).
- Pure-Rust Tokenizer parity (`magnon verify-tokenizer`): 15/15 raw + 5/5 chat cases 100% BIT-EXACT; loads 248,320 vocab in `39.3 ms`.
- `.magnon` v1 pre-pack (`magnon pack`): 1,516 tensors (`24 GB` `.magnon` + `20 GB` `.magnon.ple`, dropped `1.61 GB` `mtp.*`) in `222.4s`.
- Fast load (`magnon bench-load` on `tc` 550 MB/s SATA SSD):
  - GPU-only cold (`25.20 GB`): `45.14s` (`0.56 GB/s`, `Finalize=0.09ms`, `free_vram=25.18GB`).
  - Full GPU+PLE (`45.67 GB`) Run 1: `51.61s` (GPU `9.03s` + PLE `38.59s`).
  - Full GPU+PLE (`45.67 GB`) Run 2: `38.56s` (GPU `34.29s` + PLE `0.69s`) — already 2.9x-4.6x faster than SGLang (`111.4s` weights / `179s` ready).
  - Note: Run 2 GPU drop caused by 20GB PLE page cache evicting `.magnon` in 62GB RAM; `POSIX_FADV_DONTNEED` + DF11 compression planned in M3.
- Original BF16 Golden Logits captured at `/home/tc/magnon_golden/golden_bf16_ref.json` (6 text cases + 1 Vision red/blue PNG case, pure BF16 KV + FP32 SSM + all SM89 opt flags off).

## M1 Milestone Verified Measurements (`tc`, 2026-12-19)
- Zero-spill gate: `31/31` CUDA kernels PASS (`LDL=0, STL=0`).
- Determinism gate: `0/248,320` logit diffs (`max_diff = 0.000000`) across repeated calls after removing MoE `atomicAdd`.
- Load time (with pool init): `19.4s - 30.1s`, `Finalize = 2.5ms`.
- Accuracy vs Original BF16 Golden Reference (`/home/tc/magnon_golden/golden_bf16_ref.json`, 6 cases, 276 tokens, teacher-forced):
  - **Gate A (BF16 KV + FP32 SSM, `max_kv_tokens=928,320`)**: Top-1 `274/276 (99.28%)`, Top-5 `276/276 (100.00%)`, Mean `|d_logprob|=0.02525` (`short_hi` 11/11, `cn_quicksort` 64/64, `hh_verbatim` 64/64 `mean|dlp|=0.00064`, `long_4k_needle` 9/9 `QUARTZ-4819` exact `mean|dlp|=0.00155`).
  - **Gate B (FP4_BLOCK16 KV + BF16 SSM, `max_kv_tokens=1,048,576`, KV VRAM `6.04 GB`)**: Top-1 `272/276 (98.55%)`, Top-5 `276/276 (100.00%)`, Mean `|d_logprob|=0.02884` (`long_4k_needle` 9/9 `mean|dlp|=0.00082`).

## M2-B & M2-C Verified Measurements (`tc`, 2026-12-19)
- **SM89 Dual-Regime NVFP4 MoE (`nvfp4_moe_sm89.cu`, `m_split=64`, zero PyTorch)**:
  - Load-time in-place `W_mma/Ws_mma` repack across 40x256 experts: `78-99 ms` (`0 extra VRAM`).
  - `audit-bf16 --teacher-force` (BF16 KV + FP32 SSM, `m_split=64`): Top-1 `273/276 (98.91%)`, Top-5 `276/276 (100.00%)`, Mean `|d_logprob|=0.02189` (`short_hi` 11/11, `thinking_math` 64/64 `mean|dlp|=0.00732`, `hh_verbatim` 64/64 `mean|dlp|=0.00586`, `long_4k_needle` 9/9 `mean|dlp|=0.00021`).
  - Target-only eager decode speed jumped `8.3 -> 93.7 tok/s` (`11.3x`), 3150-tok prefill dropped `22.6s -> 730 ms` (`31x`).
- **DFlash2-FP8 Speculative Decoding (`W=8`, `dflash2_sm89.cu` + `dflash2_draft.cpp`, eager)**:
  - Zero-spill gate: `98/98` kernels PASS (`LDL=0, STL=0`).
  - `audit-dflash2` (6 golden cases, `m_split=64`): **5/6 exact full-sequence match with Original BF16 golden** (6/6 exact match with target-only; only diff is exact BF16 tie on `cn_quicksort` step 8), overall **`al = 5.33`** (`hh_verbatim` `al=8.00` @ `436.8 tok/s`, `thinking_math` `al=7.11` @ `410.5 tok/s`, `math_train` `al=5.00` @ `276.8 tok/s`), avg eager `B=1` decode **`301.0 tok/s`**.
- **27-Layer BF16 Vision Tower + 3D Interleaved MRoPE (`vision_vit_sm89.cu` + `vision_tower.cpp`)**:
  - Zero-spill gate: `106/106` kernels PASS (`LDL=0, STL=0`).
  - `audit-vision` (256x256 red/blue PNG): `prompt_tokens=103 (golden=103)`, `vis_tokens=64`, `ViT=72.9ms`, `EXP=" Red and blue."` == `GOT=" Red and blue."` (**EXACT MATCH: true**, 5/5 tokens exact).

## M2-A2 & M2-D Verified Baseline Measurements (`tc`, 2026-12-19)
- **Zero-spill gate**: `178/178` CUDA kernels PASS (`LDL=0, STL=0`).
- **Original BF16 Golden Accuracy (`audit-bf16 --teacher-force`, 6 cases, 276 tok)**:
  - Top-1 `273/276 (98.91%)`, Top-5 `276/276 (100.00%)`, Mean `|d_logprob|=0.02264` (`hh_verbatim` 64/64 `mean|dlp|=0.00159`; `long_4k_needle` 3150-tok prefill dropped `730ms -> 268.8ms` (`2.72x`) via FlashQLA v3).
- **Vision Golden (`audit-vision`)**: EXACT MATCH (`" Red and blue."`), `prompt_tokens=103`, step 4 `<|im_end|>` `|dlp|=0.00000`.
- **Production Mode (`audit-dflash2 --fp4-kv --bf16-ssm`, ReplaySSM v8 + FP4 KV + Suffix)**:
  - 4/6 exact golden matches; `hh_verbatim` B=1 jumped `436.8 -> 569.8 tok/s` (`+30.4%` eager).
- **M2-D Full Native HTTP/SSE Server (`tests/test_server_m2.sh`, `magnon serve`)**:
  - Cold/warm server ready: **`20.88s` (`22s` HTTP health)** vs SGLang `179s` (**8.6x faster**); GPU 25.20GB `14.23s`, PLE 20.48GB `1.75s`, Finalize `90.4ms`.
  - All 10 API endpoints PASS (`/health`, `/v1/models`, `/metrics`, `/flush_cache`, `/v1/chat/completions` t=0/logprobs + thinking split + t=0.8 + tool_calls + vision + SSE stream, `/v1/completions`, `/v1/responses`, `/generate`).
  - **Eager M2 Baseline `bench_true_hh.py` (pre-M3: NO CUDA Graphs, NO W4-CS LM Head, NO DF11, NO batched tail prefill)**:
    - `HH B= 1`: `wall=0.888s`, `wall_tps=576.7`, `al=8.000`, `est_ms/step=13.87` (SGLang v2.7.0: `771.7`, `>30%` target: `>1,004`)
    - `HH B=10`: `wall=1.674s`, `wall_tps=3,059.2`, `al=8.000`, `est_ms/step=26.15` (SGLang v2.7.0: `4,572.2`, `>30%` target: `>5,976`)
    - `HH B=24`: `wall=2.040s`, `wall_tps=6,024.6`, `al=8.000`, `est_ms/step=31.87` (SGLang v2.7.0: `8,760.0`, `>30%` target: `>11,583`)
    - `HH B=32`: `wall=2.316s`, `wall_tps=7,074.7`, `al=8.000`, `est_ms/step=36.19` (SGLang v2.7.0: `9,771.6–10,660`, `>30%` target: `>13,858`)
    - `cache_hit_rate=0.9890`, `magnon_suffix_skip_steps_total=288`.

## Step 5: M2 Baseline `nsys` Profile Breakdown (`tc`, 2026-12-19)
- **`HH B=1`** (`est_ms/step=13.87ms`, GPU kernel sum `~13.2ms/step` + `~1.2ms` launch/sync):
  - Dense BF16 cuBLASLt (`16x16_128x2`): `4.27 ms/step` (29.7%, + `1,633` splitKreduce calls)
  - NVFP4 MoE (`w13_decode` `93.6us` + `w2_decode` `28.0us` × 40L): `4.86 ms/step` (31.9%)
  - HC small-M (`down` `9.3us` + `up` `7.0us` × 81): `1.32 ms/step` (9.2%)
  - LM Head BF16 GEMM: `1.06 ms/step` (7.4%)
  - `moe_router_topk8_k`: `0.61 ms/step` (`15.2us × 40L`, 4.1% — trivial Top-8 bottleneck!)
  - `qsa_attn_gqa8_paged_k`: `0.58 ms/step` (`58us × 10L`, 3.7%)
  - `cudaLaunchKernel`: `25,560` calls (`42.7 ms`), `cudaStreamSynchronize`: `73` calls (`2/step`).
- **`HH B=10`** (`est_ms/step=26.15ms`):
  - **#1 bottleneck**: `qsa_attn_gqa8_paged_k<1,1,0>` = **`8.07 ms/step`** (`807us × 10L`, 21.9% — non-SplitK scalar!)
  - **#2**: NVFP4 MoE (`w4a8_4w_w13` `106.3us` + `w2` `34.9us` × 40L) = `5.65 ms/step` (15.4%)
  - **#3**: Sequential Radix-hit tail prefill (`gemvx` `88.3ms` + `w13_decode` `58.1ms` + `hc` `32ms`) = `~180ms` wall overhead!
  - **#4**: Dense BF16 cuBLASLt (`64x64`, `128x64`, `5,521` splitKreduce calls) + LM Head (`1.15ms`) + Router (`0.61ms`).
- **`HH B=32`** (`est_ms/step=36.19ms`):
  - **#1 bottleneck**: Sequential Radix-hit tail prefill (`gemvx` `272.6ms` + `w13_decode` `110.9ms` + `hc` `73.5ms`) = **`~460ms` wall overhead**!
  - **#2 bottleneck**: `qsa_attn_gqa8_paged_k<1,1,0>` = **`9.96 ms/step`** (`996us × 10L`, 16.3%!)
  - **#3**: Dense BF16 cuBLASLt (`64x64` `97.8us/L` + `LM Head` `1.46ms` + `4,537` splitKreduce calls) + NVFP4 MoE (`w13` `82.1us` + `w2` `49.8us` = `5.28ms/step`) + Router (`0.48ms`).
- **`Prefill 32K`** (`30,721 tok` in `3.630s` = `8,464 tok/s`, SGLang v2.7.0 `27.6K tok/s`):
  - **#1 (49.7%)**: `qsa_attn_gqa8_paged_k<0,1,0>` = **`1,813.8 ms`** (`45.3ms × 40` chunks!)
  - **#2 (11.6%)**: `ampere_bf16_s1688gemm_64x128` = `424.4 ms`
  - **#3 (11.3%)**: `qsa_indexer_topk512_paged_k<0>` = **`413.5 ms`** (`8.27ms × 50`!)
  - **#4 (7.5%)**: `gdn_conv_silu_split_k<0>` = **`274.0 ms`** (`2.42ms/L` uncoalesced!)
  - NVFP4 MoE (`130.4 + 83.8 = 214.2 ms`), FlashQLA v3 (`60.8 + 12.2 + 10.4 = 83.4 ms` — already blazing fast!).

## M3 Wave 1 Verified Measurements (`tc`, 2026-12-19)
- **Changes**: Cached SM89 exhaustively-tuned `cuBLASLt` v2 plans (`backend_sm89.cu`), Warp-parallel zero-SMEM `moe_router_topk8_k` + parallel-over-`T` `gdn_conv_silu_split_prefill_par_k` (`qwen4_ops_sm89.cu`), SM89 Tensor Core `mma.m16n8k16` multi-token GQA8 Paged QSA attention `qsa_decode_tc_gqa8_paged_k` (`qsa_batched_sm89.cu`, 48KB SMEM, `HMMA=32`), Batched Radix-hit short tail prefill (`engine_c_api.cpp` + `magnon-scheduler`).
- **Zero-spill gate**: **`190/190` kernels PASS (`LDL=0, STL=0`)**.
- **Original BF16 Golden Accuracy (`audit-bf16 --teacher-force`, 6 cases, 276 tok)**:
  - **Top-1 `274/276 (99.28%)`, Top-5 `276/276 (100.00%)`, Mean `|d_logprob|=0.01823`** (improved from `0.02264`!; `hh_verbatim` 64/64 `mean|dlp|=0.00066`; `long_4k_needle` 9/9 `mean|dlp|=0.00034`, `pf=228.4ms`).
- **Vision Golden (`audit-vision`)**: **EXACT MATCH (`" Red and blue."`)**, `step 4 <|im_end|> |dlp|=0.00000`.
- **EXACT SGLang `bench_true_hh.py` (`B=1, 10, 24, 32`, still Eager — pre-W4 LM Head / pre-CUDA Graph / pre-DF11!)**:
  - `HH B= 1`: `576.7 -> 610.6 tok/s` (`13.87 -> 13.10 ms/step`)
  - `HH B=10`: `3,059.2 -> 5,038.7 tok/s` (`26.15 -> 15.88 ms/step`, **`+64.7%`**, already `+10.2%` faster than SGLang v2.7.0 `4,572.2`!)
  - `HH B=24`: `6,024.6 -> 10,695.3 tok/s` (`31.87 -> 17.95 ms/step`, **`+77.5%`**, already `+22.1%` faster than SGLang v2.7.0 `8,760.0`!)
  - `HH B=32`: `7,074.7 -> 12,706.3 tok/s` (`36.19 -> 20.15 ms/step`, **`+79.6%`**, already `+19.2–30.0%` faster than SGLang v2.7.0 `9,771.6–10,660`!)
  - `cache_hit_rate=0.9890`, `al=8.0000`, `num_running_reqs=0` at idle.

## M3 Wave 2 Verified Measurements (`tc`, 2026-12-19)
- **Changes**: Unified SM89 W4 Group-512 LM Head (`w4_lmhead_sm89.hpp` + `w4_cs_build.cu`, 256.3 MB shared index packed in ~5ms, DP4A Small-M + 3-Stage IMMA Big-M `<64,3>`, `<128,3>`, `<192,3>` + Exact BF16 Top-64 Rerank + 1.5us `verify_greedy_from_top1_k`), wired to BOTH Target Greedy LM Head (`K=1`, `MAGNON_NO_W4_LMHEAD=1` toggle) AND Draft DFlash2 LM Head (`K=16`, replacing full BF16 `lm_head` + `dflash_topk16_bf16_k`).
- **Zero-spill gate**: **`198/198` kernels PASS (`LDL=0, STL=0`)**.
- **Accuracy vs Original BF16 Golden (`audit-dflash2 --fp4-kv --bf16-ssm`)**:
  - **4/6 exact golden matches** (identical to full BF16 cuBLASLt `lm_head`), `Overall al=5.30`, Avg B=1 mixed decode jumped **`301.0 -> 396.6 tok/s`** (`thinking_math 470.7 tok/s`, `hh_verbatim 641.9 tok/s`, `long_4k_needle 468.3 tok/s`).
- **EXACT SGLang `bench_true_hh.py` (`B=1, 10, 24, 32`, still Eager — pre-CUDA Graph / pre-DF11!)**:
  - `HH B= 1`: `610.6 -> 649.3 tok/s` (`13.10 -> 12.32 ms/step`, `-0.78ms`)
  - `HH B=10`: `5,038.7 -> 5,316.2 tok/s` (`15.88 -> 15.05 ms/step`, `-0.83ms`, `+16.3%` vs SGLang `4,572.2`)
  - `HH B=24`: `10,695.3 -> 11,146.4 tok/s` (`17.95 -> 17.23 ms/step`, `-0.72ms`, `+27.2%` vs SGLang `8,760.0`)
  - `HH B=32`: `12,706.3 -> 13,055.3 tok/s` (`20.15 -> 19.61 ms/step`, `-0.54ms`, **`+33.6%` vs SGLang `9,771.6`**!)

## M3 Wave 3 Verified Measurements (`tc`, 2026-12-19)
- **Changes**: CUDA 13.2 Conditional Graph GPU-Autonomous Speculative Loop (`cudaGraphConditionalHandle` + `cudaGraphCondTypeIf` skipping 5L DFlash2 + W4 Draft LM Head in hardware when `*all_skip_flag == 1`, zero mid-step CPU sync!) + `PinnedDecodeStaging` async H2D descriptors (`MAGNON_NO_CUDA_GRAPH=1` toggle).
- **Zero-spill gate**: **`199/199` kernels PASS (`LDL=0, STL=0`)**.
- **Accuracy vs Original BF16 Golden (`audit-dflash2 --fp4-kv --bf16-ssm`)**:
  - **4/6 exact golden matches**, `Overall al=5.32`, Avg B=1 mixed decode **`423.7 tok/s`** (`thinking_math 513.5 tok/s`, `hh_verbatim 656.4 tok/s`, `long_4k_needle 478.7 tok/s`).
- **EXACT SGLang `bench_true_hh.py` (`B=1, 10, 24, 32`, pre-DF11 / pre-MoE tuning)**:
  - `HH B= 1`: `649.3 -> 706.0 tok/s` (`12.32 -> 11.33 ms/step`, `-0.99ms`)
  - `HH B=10`: `5,316.2 -> 5,712.6 tok/s` (`15.05 -> 14.00 ms/step`, `-1.05ms`, **`+24.9%` vs SGLang `4,572.2`**)
  - `HH B=24`: `11,146.4 -> 11,876.0 tok/s` (`17.23 -> 16.17 ms/step`, `-1.06ms`, **`+35.6%` vs SGLang `8,760.0`**)
  - `HH B=32`: `13,055.3 -> 13,819.3 tok/s` (`19.61 -> 18.52 ms/step`, `-1.09ms`, **`+41.4%` vs SGLang `9,771.6`**)

## M3 Wave 4a & 4b Verified Measurements (`tc`, 2026-12-20)
- **Wave 4a (DF11-EXPREL Per-Tile Lossless-Fidelity Compressed BF16 GEMM + Fused HC, `df11_codec.cu`, `MAGNON_NO_DF11=1` / `MAGNON_DF11_MAX_M=96` / `MAGNON_DF11_BN32_MIN_N=16384`)**:
  - Single-pass warp packer packs all `374/374` dense BF16 matrices (`3.61 GB -> 2.71 GB, -24.9%, 0 escapes`) on GPU in `9.7 ms`.
  - `test_df11_parity`: `34/34` shapes PASS (`TOTAL FAILS: 0`); `bn8_kw4` hits `844 GB/s` effective BF16 BW on `M=8 N=12352 K=2048` (`+35.0%` vs cuBLASLt) and `814 GB/s` on `N=9216 K=2048` (`+30.2%`).
  - Best-ever Original BF16 accuracy (`audit-bf16 --teacher-force`, Wave 4a): Top-1 `275/276 (99.64%)`, Top-5 `276/276 (100.00%)`, Mean `|d_logprob|=0.01496`, Max `|d_logprob|=0.62122`.
- **Wave 4b (Deterministic Exact W4A16 BF16 TC Decode MoE + Pure-BF16 PRMT+HMUL2 Unpacker + `B=10` Paired-SiLU Fix + Deterministic FP32 Split-K `cuBLASLt` + W4 LM Head `<256, 2>`)**:
  - Replaced `align_quant_zero_small_k` + `red.global.add.f32` in W4A16 (`M=3..64`) with `align_gate_only_small_k` + 6-CTA/SM 2-stage `w4a16_bf16_w13_paired_silu_kernel<2>` + deterministic BF16-C2 `w4a16_bf16_w2_det_kernel<2>` using pure-BF16 `PRMT+HMUL2` E2M1×E4M3 unpacking (0 I2F/FMUL/F2FP).
  - Fixed `B=10` (`M=65..128`) by dispatching `w4a8_4w_w13_paired_silu_kernel<16, 3>` (17KB SMEM, 5 CTAs/SM) + `quant_tok_k` instead of 2-CTA/SM `fused_quant` -> `-1.94 ms/step` (`5,892 -> 6,859 tok/s`).
  - Forbade `CUBLASLT_REDUCTION_SCHEME_INPLACE` and `R_OUT` in `backend_sm89.cu` -> **100.000% bit-exact determinism** across 3/3 repeats (`n=160` layer hashes identical).
  - **Zero-spill gate**: **`224/224` kernels PASS (`LDL=0, STL=0`)**; `compute-sanitizer` (`memcheck`, `racecheck`, `initcheck`) `0 errors / 0 hazards`.
  - **Accuracy**: `audit-bf16` Top-1 `272/276 (98.55%)`, Top-5 `276/276 (100.00%)` (`hh_verbatim 64/64 mean=0.00174`, `long_4k_needle 9/9 mean=0.00037`); `audit-dflash2 --fp4-kv --bf16-ssm`: `hh_verbatim al=8.00 @ 875.0 tok/s`, `long_4k_needle al=8.00 @ 585.2 tok/s`, `thinking_math al=6.60 @ 669.6 tok/s`, avg B=1 mixed decode **`528.4 tok/s`** (`+24.7%` vs Wave 3).
  - **EXACT SGLang `bench_true_hh.py` (`B=1, 10, 24, 32`, ALL >30% over SGLang v2.7.0!)**:
    - `HH B= 1`: **`1,029.9 tok/s`** (`7.77 ms/step`, **`+33.5%` vs SGLang `771.7`**)
    - `HH B=10`: **`6,859.0 tok/s`** (`11.66 ms/step`, **`+50.0%` vs SGLang `4,572.2`**)
    - `HH B=24`: **`12,031.6 tok/s`** (`15.96 ms/step`, **`+37.3%` vs SGLang `8,760.0`**)
    - `HH B=32`: **`14,047.8 tok/s`** (`18.22 ms/step`, **`+43.8%` vs SGLang `9,771.6`**, **`+31.8%` vs README peak `10,660`**)


## M3 Wave 5A–6A Verified Measurements (`tc`, 2026-12-20)
- **Changes**:
  - **FP8 QSA Sparse Prefill Turbo (`V24`)**: Swap-AB FP8 TC decode indexer + Sparse TC QSA decode, L2-sliced HC, fused GDN QK L2-norm, DFlash2 Split-KV BF16 TC SWA attention, DFlash2 FP8-MMA small-M (`M<=16`), W4-TopK32 Exact-BF16 Stochastic Verify (`sample_and_verify_from_topk32_sm89`), `B=1 W=8` Greedy Bayes-Optimal Tree Verify (`tree_verify_sm89.cu`), and adaptive `mincore` loader (`magnon serve` ready in `11.75–18.70s` vs SGLang's `179s` ready).
- **Verified `bench_true_hh.py` (`--bs 1 10 24 32 --max-tokens 512`)**:
  - `HH B=1`: `1,032.8 tok/s` (`+33.8%`), `HH B=10`: `6,843.0 tok/s` (`+49.7%`), `HH B=24`: `12,049.8 tok/s` (`+37.6%`), `HH B=32`: `14,091.4 tok/s` (`+44.2%`).

## M3 Wave 6B–6D Final Release Verified Measurements (`tc`, 2026-12-20, 100% Default Config, Isolated Port `30099`, Quiet GPU)
- **Changes**:
  - **Wave 6B**: Fast 2-pass `uint4` + SMEM top-128 candidate sampling (`sample_and_verify_rows_k`, zero histogram atomics on hot path -> `daily_t1` jumped `273.2 -> 354.0 tok/s`), Single-Pass Ragged Batched Short Prefill (`forward_ragged_batched_prefill`), Bucket-Padded CUDA Graphs (`B_pad in {1,2,4,6,8,10,12,16,20,24,28,32}` with dedicated `dummy_req_slot`/`dummy_mamba_slot` & reserved last 2 KV pages, `MAGNON_NO_BUCKET_GRAPH=1` toggle), and Prefix-Aware Radix Admission + Idle-Burst Coalesce (`350us` quiet window, `4.5ms` cap).
  - **Wave 6C-1**: Zero-launch in-kernel self-resetting Split-K DF11 (`df11_gemm_m8_bn8_kw4_k`, coherent `ld.global.cg.v2.f32` L2 reads, eliminates 131 `df11_splitk_reduce_k` launches at `B=1`, `MAGNON_DF11_NO_M8_FAST=1` toggle) + `df11_hc_mix_up_fuse_m8_k`.
  - **Wave 6C-2 / 6D**:
    - **Exact-Act `W8A16` FP8-E4M3 SM89 TC GEMM** (`df11_codec.cu`, `M <= 8` default via `MAGNON_W8A16_DENSE=2` / `MAGNON_W8A16_MAX_M=8`): exact BF16 activations × 1.0 B/weight 512B MMA tiles (`-33.3%` HBM vs DF11), native `cvt.rn.f16x2.e4m3x2 -> bf16x2 -> FP32-acc mma.m16n8k16`, race-free `cp.async` double-buffering.
    - **Full FP32-Acc FP8 Prefill & Large-Batch Decode (`M >= 128`)** (`qwen4_ops_sm89.cu`, `MAGNON_FP8_PREFILL=4` default, `FAST_ACCUM=0` exploiting `tc`'s unlocked 660 TFLOPS FP32-acc FP8 Tensor Cores; `MAGNON_FP8_FAST_ACCUM=1` / `MAGNON_FP8_PREFILL=0` toggles).
    - **Merged Dense Length Bucket (`<=2048` / `>2048`) + Startup Bucketed CUDA Graph Pre-Capture** (`magnon_engine_warmup_graphs`: pre-captures 17 core greedy & stochastic W=8 bucket graphs in `556.7 ms` using dedicated dummy slot, `MAGNON_NO_WARMUP_GRAPHS=1` toggle).
    - **Warp-K4 4-Token-Tiled `gdn_ragged_prefill_k`** (`gdn_sm89.cu`: 8 warps × 4 V-rows × all 128 K-dims, 0 SMEM reductions, 1 `__syncthreads()` per 4 tokens = `20x` fewer barriers, vectorized `uint2`/`float4` I/O) + **1-Launch Async `reset_mamba_slot_k`** (`qwen4_ops_sm89.cu`: replaces 74 `cudaMemsetAsync` + host sync with 1 async 35us kernel) + **Zero-Waste Short-Prompt Radix Gate** (skips double-prefill split when `prompt_len < 129 && !has_sibling_prefix`).
- **Zero-Spill Gate**: **`287/287` kernels PASS (`LDL=0, STL=0`)**.
- **Accuracy & Functional Gates (100% Out-of-the-Box Defaults)**:
  - **Tokenizer (`verify-tokenizer`)**: **`15/15` raw + `5/5` chat = `100% BIT-EXACT`**.
  - **`audit-bf16 --teacher-force` (BF16 KV + FP32 SSM vs Original BF16 Golden)**: **Top-1 `272/276 (98.55%)`, Top-5 `276/276 (100.00%)`, Mean `|d_logprob| = 0.02028`, Max `|d_logprob| = 1.14269`** (`short_hi 11/11`, `hh_verbatim 64/64 mean=0.00218`, `long_4k_needle 9/9 mean=0.00405 pf=109.5ms`).
  - **`audit-bf16 --fp4-kv --bf16-ssm --teacher-force` (Serve Config)**: **Top-1 `271/276 (98.19%)`, Top-5 `276/276 (100.00%)`, Mean `|d_logprob| = 0.03597`** (`long_4k_needle 9/9`).
  - **`audit-dflash2 --fp4-kv --bf16-ssm`**: **`4/6` exact golden matches**, Overall `al = 5.59`, **Avg B=1 Mixed Decode = `707.6 tok/s`** (`thinking_math 890.1 tok/s`, `hh_verbatim 1,131.6 tok/s`, `long_4k_needle 892.3 tok/s`).
  - **`audit-vision`**: **EXACT MATCH (`" Red and blue."`)**, `ViT=82.9ms`, `step 4 <|im_end|> |dlp|=0.00000`.
  - **HTTP/SSE Endpoints (`tests/test_server_m2.sh`)**: **`10/10` PASS** (`/v1/models`, `/v1/chat/completions` [greedy+logprobs, thinking, stochastic, tool_calls, Vision, SSE], `/v1/completions`, `/v1/responses`, `/generate`, `/metrics`).
- **Model Load & Startup Speed vs SGLang v2.7.0 (`111.43s` weights / `179s` ready)**:
  - `magnon bench-load`: **`17.49s` total** (`GPU 25.20GB` in `6.98s` @ `3.61 GB/s`, `PLE 20.48GB` in `9.39s`, `Finalize 1.11s`) — **`6.4x` faster weights**.
  - `magnon serve` HTTP `/health` ready (incl. 17 pre-captured CUDA Graphs in `556.7ms`): **`18.70–18.79s`** — **`9.5–9.6x` faster ready**.
- **EXACT SGLang `bench_true_hh.py` (`--bs 1 10 24 32 --max-tokens 512`, Isolated Port `30099`)**:
  - `HH B= 1`: **`1,156.5 tok/s`** (`6.92 ms/step`, **`+49.9%`** vs SGLang `771.7`)
  - `HH B=10`: **`6,764.8–6,802.0 tok/s`** (`11.76–11.83 ms/step`, **`+48.0–48.8%`** vs SGLang `4,572.2`)
  - `HH B=24`: **`12,780.0–12,929.1 tok/s`** (`14.85–15.02 ms/step`, **`+45.9–47.6%`** vs SGLang `8,760.0`)
  - `HH B=32`: **`14,550.5–14,802.6 tok/s`** (`17.29–17.59 ms/step`, **`+48.9–51.5%`** vs SGLang `9,771.6`)
- **EXACT SGLang `eval_realworld.py` (100% Default, Isolated Port `30099` vs SGLang v2.7.0 `nvfp4_v27_realworld.json`)**:
  - `edit_t0`: **`1,034.2`** vs `701.3` (**`+47.5%`**) | `edit_t1`: **`1,009.7`** vs `649.5` (**`+55.5%`**)
  - `b1_prose`: **`351.5`** vs `257.3` (**`+36.6%`**) | `b1_creative_cn`: **`259.2`** vs `199.8` (**`+29.7%`**) | `b1_math`: **`712.3`** vs `557.1` (**`+27.9%`**) | `b1_cn_code`: **`575.8`** vs `542.0` (`+6.2%`; up to `786.9` [`+45.2%`])
  - `daily_t0`: **`446.6`** vs `322.9` (**`+38.3%`**) | `daily_t1`: **`311.6`** vs `244.1` (**`+27.7%`**) | `daily_b8_warmed`: **`872.0`** vs `791.0` (`+10.2%`)
  - `coding_b10`: `1,533.5` vs `1,640.4` (`-6.5%`; `1,664.2` [`+1.5%`] on prior run) | `coding_b24`: **`2,920.2`** vs `2,679.7` (`+9.0%`) | `coding_b32`: **`3,189.3`** vs `3,071.2` (`+3.8%`)
  - `prose_b10`: **`1,120.0`** vs `881.8` (**`+27.0%`**) | `prose_b32`: **`2,558.6`** vs `1,793.8` (**`+42.6%`**)
  - `hh_b1`: **`837.1`** vs `714.4` (`+17.2%`) | `hh_b10`: **`5,270.0`** vs `4,286.6` (`+22.9%`) | `hh_b32`: **`11,336.7`** vs `9,839.5` (`+15.2%`)
  - `pf_94825`: **`28,566.2`** vs `27,703.4` (`+3.1%`) | `pf_110200`: **`28,262.1`** vs `27,405.1` (`+3.1%`)

## M4 VRAM Expansion (`700 MiB` Margin) + L2 Host RAM HiCache Verified Measurements (`tc`, 2026-12-20, 100% Default Config, Isolated Port `30099`, Quiet GPU)
- **Changes**:
  - **Freed 160 Redundant Raw BF16 Dense Weights (`+2.82 GB` VRAM)**: Added `MagnonPlacement::GPU_TARGET_TMP = 4` + temporary `gpu_dense_tmp_arena` in `loader.rs` / `engine_c_api.cpp` so the 160 giant attention/GDN/shared BF16 projections (`in_proj_qkvzba`, `out_proj`, `qkv_proj`, `o_proj`, `shared_gate_up`, `shared_down`) are packed on GPU into `W8A16` + `DF11-EXPREL` + `FP8-PC`, detached, and immediately freed in `finalize_load` before KV pool allocation (`MAGNON_KEEP_BF16_DENSE=1` toggle). Wired `DF11` fallback for `M=9..127` in `backend_sm89.cu` and `FP8-PC` (`M>=128`) into `forward_ragged_batched_prefill`.
  - **Removed Duplicate BF16 `idx_comp_k` (`-640 B/tok`, saves `~1.57 GB` at `2.45M` tokens)**: Kept FP8-only `idx_comp_k_fp8` + `idx_comp_k_s` (`330 B/tok` vs `970 B/tok`) with zero-quant coalesced `uint4` `idx_gather_k_fp8_direct_k` (`2x` less HBM read in prefill) and FP8 decode fallback.
  - **Tightened Static `scratch_arena` via Safe Phase-Overlay Slab (`2,556.3 MB -> 1,109.0 MB`, `+1.45 GB` VRAM)**: Two-pass `PhaseAlloc` aliases mutually-exclusive Vision / PLE / GDN / QSA / MoE+Shared / LM Head workspaces on `phase_slab` while keeping persistent buffers (`residual`, `normed`, `mixed`, `block_out`, `dflash_aux`, etc.) non-aliased.
  - **Global KV Expansion (`700 MiB` Safety Margin)**: Removed global `max_context_len` KV cap (preserving per-request `max_pages_per_req <= 262,144` = `1,048,576` tokens), sizing KV directly from live post-scratch `cudaMemGetInfo` minus `MAGNON_VRAM_RESERVE_MB` (`700 MiB`) + `MAGNON_GRAPH_HEADROOM_MB` (`180 MiB`).
  - **Two-Tier L1 GPU + L2 Host RAM HiCache (`hicache_sm89.cu`, `engine_c_api.cpp`, `magnon-scheduler`)**:
    - 4 zero-spill `uint4` coalesced page gather/scatter kernels (`FP4_BLOCK16`: `24,480 B/page`, `BF16`: `83,360 B/page`).
    - Lazy anonymous `mmap` + `MADV_HUGEPAGE` Host pool (`--hicache-host-gb` / `MAGNON_HICACHE_HOST_GB`, default auto up to `16 GiB`, `0 ms` startup, `0` idle RSS) reusing idle `phase_slab[0..16MB)` as GPU bounce (**`0` extra GPU VRAM**).
    - Full hybrid state checkpointing (`30x` GDN conv/ssm, PLE conv/hist, `10x` `idx_pending_k`, Suffix hist, `5x2` DFlash2 SWA KV, `slot_mrope_delta` = `43.8 MB/slot`) + LRU L1->L2 offload (incl. Mamba-only offload when GPU Mamba slots fill while keeping KV hot in L1) + L2->L1 batch promotion on Radix prefix hit + Prometheus `/metrics` (`magnon_l1_*`, `magnon_hicache_*`).
- **VRAM & Two-Tier KV Capacity (`magnon serve`, 100% Defaults, Port `30099`)**:
  - Startup steady-state VRAM (after 17 pre-captured CUDA Graphs in `543.2 ms`): **`47,795 MiB used / 49,140 MiB total, 707 MiB free` (`free_vram = 706.9 MiB`)**; post-full-`eval_realworld.py` (`110K` prefill + all on-demand graph buckets): **`47,919 MiB used, 583 MiB free`** (zero OOM, zero leaks).
  - **Pure L1 GPU VRAM KV Cache**: **`2,445,880 tokens`** (`14.09 GB`, `611,470` pages — **`2.33x`** prior Magnon `1.05M`, **`+26.7%`** larger pure-VRAM KV than SGLang `v2.7.0` `1.93M`!).
  - **L2 Host RAM HiCache (`16.0 GiB` auto)**: **`2,305,736 tokens`** (`14.11 GB`, `576,434` pages) + **`70` Mamba slots** (`3.07 GB`, `43.8 MB/slot`).
  - **Combined L1 + L2 KV Capacity**: **`4,751,616 tokens` (`4.75M` tokens)**.
  - Warm server HTTP `/health` ready: **`20.14–21.99s`**.
- **Zero-Spill & Functional Gates**:
  - `scripts/check_zero_spill.sh build/libmagnon_engine.so`: **`292 / 292` kernels PASS (`LDL=0, STL=0`)**.
  - `tests/test_df11_parity`: **`TOTAL FAILS: 0`**.
  - `verify-tokenizer`: **`15/15` raw + `5/5` chat = `100% BIT-EXACT`**.
  - `audit-bf16 --teacher-force` (`BF16 KV + FP32 SSM`): **Top-1 `272/276 (98.55%)`, Top-5 `276/276 (100.00%)`, Mean `|d_logprob| = 0.02900`**.
  - `audit-bf16 --fp4-kv --bf16-ssm --teacher-force` (Serve Config): **Top-1 `271/276 (98.19%)`, Top-5 `276/276 (100.00%)`, Mean `|d_logprob| = 0.03231`** (beats prior `0.03597`).
  - `audit-dflash2 --fp4-kv --bf16-ssm`: **`4/6` exact golden matches** (same as baseline).
  - `audit-vision` (`MAGNON_MOE_DET_C2=1`): **`EXACT MATCH (" Red and blue.")`**, `ViT=79.2ms`, `step 4 <|im_end|> |dlp|=0.00004`.
  - `tests/test_server_m2.sh`: **`10/10` endpoints PASS**.
  - `tests/test_hicache.py` (`MAGNON_MAX_KV_TOKENS=10240 MAGNON_HICACHE_HOST_GB=1`): `B=1` L2->L1 restore **`68.1 ms` vs `197.2 ms` cold (`2.90x` faster)**, **`|dlp0| = 0.0000000`**, `exact=True`; concurrent `B=4` (`4/4` exact, `168.9ms`) & `B=8` (`8/8` exact, `13` offloads / `11` restores, `14,966` pages offloaded / `12,692` pages restored); `/flush_cache` `0` leaked L1/L2 pages & Mamba slots.
- **EXACT SGLang `bench_true_hh.py` (`--bs 1 10 24 32 --max-tokens 512`, Isolated Port `30099`, All-Time Highs)**:
  - `HH B= 1`: **`1,159.7 tok/s`** (`6.90 ms/step`, **`+50.3%`** vs SGLang `771.7`)
  - `HH B=10`: **`6,983.3 tok/s`** (`11.46 ms/step`, **`+52.7%`** vs SGLang `4,572.2`)
  - `HH B=24`: **`12,937.7 tok/s`** (`14.84 ms/step`, **`+47.7%`** vs SGLang `8,760.0`)
  - `HH B=32`: **`14,919.9 tok/s`** (`17.16 ms/step`, **`+52.7%`** vs SGLang `9,771.6`)
- **EXACT SGLang `eval_realworld.py` (100% Default, Isolated Port `30099`, `0` parity mismatches, 19/19 Faster than SGLang `v2.7.0`)**:
  - `edit_t0`: **`1,042.6`** vs `701.3` (**`+48.7%`**) | `edit_t1`: **`1,028.2`** vs `649.5` (**`+58.3%`**)
  - `b1_prose`: **`351.2`** vs `257.3` (**`+36.5%`**) | `b1_creative_cn`: **`258.9`** vs `199.8` (**`+29.6%`**) | `b1_math`: **`680.4`** vs `557.1` (**`+22.1%`**) | `b1_cn_code`: **`575.5`** vs `542.0` (**`+6.2%`**)
  - `daily_t0`: **`434.8`** vs `322.9` (**`+34.7%`**) | `daily_t1`: **`322.2`** vs `244.1` (**`+32.0%`**) | `daily_b8_warmed`: **`865.2`** vs `791.0` (**`+9.4%`**)
  - `coding_b10`: **`1,731.2`** vs `1,640.4` (**`+5.5%`**) | `coding_b24`: **`2,981.6`** vs `2,679.7` (**`+11.3%`**) | `coding_b32`: **`3,242.2`** vs `3,071.2` (**`+5.6%`**)
  - `prose_b10`: **`1,133.2`** vs `881.8` (**`+28.5%`**) | `prose_b32`: **`2,553.4`** vs `1,793.8` (**`+42.3%`**)
  - `hh_b1`: **`839.0`** vs `714.4` (**`+17.4%`**) | `hh_b10`: **`5,549.3`** vs `4,286.6` (**`+29.5%`**) | `hh_b32`: **`11,412.5`** vs `9,839.5` (**`+16.0%`**)
  - `pf_94825`: **`28,407.6`** vs `27,703.4` (**`+2.5%`**) | `pf_110200`: **`28,204.1`** vs `27,405.1` (**`+2.9%`**)


## M5 Zero-Cache Direct Streaming `.safetensors` Loader + GPU Scatter Verified Measurements (`tc`, 2026-12-20, 100% Default Config, Port `30099`, Quiet GPU)
- **Changes**:
  - **GPU Scatter Kernel (`hicache_sm89.cu`, `engine_c_api.cpp`, `c_api.h`, `magnon-ffi`)**: Added warp-per-span vectorized `weight_scatter_spans_k` (`uint4`/`uint2`/`uint32_t`, 40 regs, 0 barriers, `0` SASS spills) + `magnon_engine_{begin_scatter,scatter_chunk_async,end_scatter}` using double-buffered `2 x 64 MiB` temporary GPU bounce freed immediately in `end_scatter` (`0` steady-state VRAM).
  - **Parallel Zero-`Value` Header Indexer (`crates/magnon-loader/src/safetensors.rs`)**: `SafetensorsIndex::open(dir, skip_mtp)` reads only safetensors JSON headers across all 11 shards via Rayon + custom `serde::de::Visitor` in **`14.8–16.9 ms`** (skipping `__metadata__` and `mtp.*`; pure-MTP Shard 11 `1.62 GB` is never read).
  - **Streaming Direct Loader (`crates/magnon-loader/src/loader.rs`)**: `load_safetensors_into_engine` routes all 1,516 fused/stacked tensors (including the 160 temporary BF16 dense projections to `GPU_TARGET_TMP`) in sequential 64 MB chunks -> double-buffered pinned DMA -> GPU scatter (`MAX_GPU_SPAN_CHUNK = 64 KiB` per warp).
  - **Linux 7.0 Large-Folio `kswapd` Fix + Self-Stabilizing Hybrid Page-Cache / `O_DIRECT` PLE**: Replaced `POSIX_FADV_SEQUENTIAL` (which triggered order-9/10 large-folio watermark boosts and evicted `4.44 GB` of Page Cache per 5 GB read on Linux 7.0 fragmented buddy zones) with `POSIX_FADV_RANDOM` + 16 MB `pread` (`0.00 GB` `kswapd` steal at full `530 MB/s` SATA rate). Added `MemFree`-aware `partition_ple_spans` (`1.5 GiB` safety headroom above `ple_dst`) with parallel pre-faulted zero-page-cache `O_DIRECT` (`520–556 MB/s`) + warm-start GPU/PLE overlap so hot GPU shards never thrash.
  - **CLI & Production Integration (`magnon-cli`, `tests/test_server_m2.sh`, `/home/tc/gpu_schedule.sh`)**: `--pack-path` is now optional across `serve`/`bench-load`/`audit-*` (defaulting to zero-cache direct safetensors with automatic sibling `--draft-dir` discovery); deleted `/home/tc/magnon_cache/` (**`+43 GiB` disk freed**).
- **Verified Load Performance (`tc`, SATA SSD, `62.5 GiB` RAM)**:
  - Warm GPU-only direct `.safetensors` (`bench-load --skip-ple`): **`1.99 s` total** (`Index: 14.8 ms`, `GPU 25.23 GB: 1.79 s [14.06 GB/s]`, single shards `14.43–15.11 GB/s`, `Finalize: 163.6 ms`).
  - Apples-to-apples full GPU+PLE (`45.71 GB`) under identical concurrent `14.3 GB` background download RAM pressure: **Direct `.safetensors` `42.47–49.51 s`** (`GPU 4.78–7.21 s`) vs **legacy `.magnon` `99.10–102.25 s`** (`GPU 52.38 s`) — **`2.0–2.3x` faster than `.magnon` with `0` extra disk** (and auto-scales to `~15–20 s` on clean 64 GB SATA / `~3.8 s` on 128 GB RAM).
- **Zero-Spill, Accuracy, VRAM & Speed Regression Gates (Direct `.safetensors`, 100% Defaults, Port `30099`)**:
  - `scripts/check_zero_spill.sh build/libmagnon_engine.so`: **`293 / 293` kernels PASS (`LDL=0, STL=0`)**.
  - `audit-bf16 --fp4-kv --bf16-ssm --teacher-force` (direct safetensors): **Top-1 `271/276 (98.19%)`, Top-5 `276/276 (100.00%)`, Mean `|d_logprob| = 0.02999`**.
  - `audit-vision` (`MAGNON_MOE_DET_C2=1`, direct safetensors): **`EXACT MATCH (" Red and blue.")`**, per-step `|dlp|` identical to 5 decimal places vs `.magnon`.
  - Steady-state VRAM & KV (`magnon serve`): **`47,795 MiB used / 707 MiB free`**, **`2,445,880` L1 GPU KV tokens** (`14.09 GB`) + **`2,305,736` L2 HiCache tokens** (`14.11 GB` + `70` Mamba slots), 17 CUDA Graphs in `547.5 ms`.
  - `tests/test_server_m2.sh`: **`10/10` endpoints PASS**.
  - `bench_true_hh.py --bs 1 10 24 32 --max-tokens 512` (direct safetensors, `al=8.000`): `B=1: 1,159.6` (`6.90 ms`), `B=10: 6,991.8` (`11.44 ms`), `B=24: 12,969.6` (`14.80 ms`), `B=32: 14,895.2 tok/s` (`17.19 ms`) — 100% speed & acceptance parity!
  - Post-verification cleanup: deleted `/home/tc/magnon_cache/` (`+43 GiB` freed, `/home/tc` `119G -> 161G` free), updated `/home/tc/gpu_schedule.sh` (`start_magnon` uses `--draft-dir`), restored `./wildrig-ng` (`100%` GPU util verified).


## M6 Anthropic `/v1/messages` API, SM89 Tensor Core ViT FlashAttention-2, Multi-Turn/Multimodal Radix Cache & SSE Coalescing (`tc`, 2026-12-21, Port `30000` via `audit_gateway`)
- **Root Causes Diagnosed & Fixed (Real-World DSH Agent Slowdowns)**:
  1. **ViT Full-Attention Bottleneck (`21.5 s` -> `762.9 ms` cold, `83.6 ms` warm on 4× `1191×1684` screenshots)**: Replaced scalar `O(N^2)` `vision_full_attn_k` with `__launch_bounds__(128, 2)` SM89 BF16 Tensor Core (`mma.m16n8k16`) FlashAttention-2 (`Br=64, Bc=32, D=72->80`, `10.24 KB` SMEM, `121 regs`, `HMMA=38`, `LDL=0, STL=0`; `293/293` kernels zero-spill; unit parity `<= 1 BF16 ULP` [`max_err=0.000977`]; `N=7844` 4-image 27L attention `239 ms`, `~85x` faster). Parallelized `magnon-vision` patchify + multi-image decode via Rayon + 256-entry BF16 LUT on `tokio::task::spawn_blocking` with a 32-entry preprocessed-image LRU cache.
  2. **Multi-Turn Text & Multimodal Radix Prefix Cache**: Fixed `skip_radix_ckpt` (`matched_toks > 0` now extends checkpoints whenever `unmatched_tail >= 128`, preserving `bench_true_hh.py` short-tail fast path), added canonical page remapping on concurrent duplicate checkpoint pages, added collision-free high-bit multimodal Radix keys (`0x8000_0000 | splitmix64(image_hash, offset)`), and added a 32-entry in-scheduler ViT embedding LRU cache skipping ViT completely for images inside matched Radix prefixes.
  3. **Gateway Per-Token SSE Backpressure**: Replaced unbounded per-token SSE emission across `/v1/responses`, `/v1/chat/completions`, `/v1/completions`, and `/v1/messages` with bounded `mpsc::channel(4)` + `try_recv()` speculative-step/backpressure coalescing (up to `64` tokens/event) and exact `StreamStopFilter`.
  4. **Anthropic Messages API**: Added full SGLang/Claude-SDK compatible `POST /v1/messages` (streaming SSE `message_start`/`content_block_{start,delta,stop}`/`message_delta`/`message_stop` without `[DONE]`, non-streaming, `system` string/blocks, `thinking` [`enabled`/`adaptive`/`disabled`], `tools`/`tool_choice`/`tool_use`/`tool_result`, base64/URL `image`, `stop_sequences`, `usage.input_tokens` + `cache_read_input_tokens`, Anthropic error envelope) and `POST /v1/messages/count_tokens`.
- **Verified End-to-End via Port `30000` (`audit_gateway` -> `magnon:30001`)**:
  - **Zero-Spill Gate**: `scripts/check_zero_spill.sh build/libmagnon_engine.so`: **`293 / 293` kernels `0` spills (`LDL=0, STL=0`)**.
  - **OCR Accuracy (SM89 ViT)**: 100% exact transcription (`"MAGNON-2026: 317.3 TPS"` + red/green rectangles) + multimodal cache hit `364/366 (99.5%)`.
  - **DSH 4× `1191×1684` Replay (`/v1/responses` SSE, `reasoning.effort=high`)**: Cold Turn 1 TTFT **`762.9 ms`** (down from **`~21,500 ms`**, **`28.2x` faster**); Warm Turn 2 TTFT **`83.6 ms`** with **`7,904 / 8,053` (`98.15%`) cached tokens** (**`257x` faster**).
  - **Multi-Turn Text Radix Growth**: Turn 1 `0/554` -> Turn 2 `552/1101` -> Turn 3 `1100/1648` cached tokens.
  - **SSE Coalesced Throughput via Port `30000`**: `/v1/responses` `512t` in `124` deltas (`4.13 tok/ev`) -> **`546.9 tok/s`** client-observed; `/v1/messages` `512t` in `113` deltas (`4.53 tok/ev`) -> **`593.1 tok/s`** client-observed (zero gateway backlog).
  - **Anthropic `/v1/messages` + `/v1/messages/count_tokens`**: `count_tokens`, streaming `thinking_delta` + `text_delta`, exact `stop_sequences` (`stop_reason="stop_sequence"`), streaming `tool_use` + Turn 2 `tool_result` (`cache_read_input_tokens=156`), multimodal base64 PNG, and 400 Anthropic error envelope all PASS.


## M7 True 1,048,576 (1M) Long-Context Fix — On-the-Fly Exact RoPE + 1M QSA Indexer (`tc`, 2026-12-21)
- **Root Causes Fixed (Garbled Output on `398,491`-Token Context)**:
  1. **RoPE Table 256K OOB (`max_rope_len = 262,144`)**: Both target (`qwen4_target.cpp`) and DFlash2 (`dflash2_draft.cpp`) read out-of-bounds past `pos >= 262,144` into adjacent scratch/residual memory. Replaced the `64 MB + 128 MB = 192 MB` precomputed cos/sin tables with `256 B` `inv_freq` + exact on-the-fly `sincosf(float(pos) * inv_freq[d])` across all 9 RoPE kernels (`qwen4_ops_sm89.cu`, `qsa_batched_sm89.cu`, `tree_verify_sm89.cu`, `dflash2_sm89.cu`) — supporting unlimited context (`1,048,576+`) with **zero OOB**, **zero SASS spills (`293/293`)**, and reclaiming **`201.3 MB` VRAM** (L1 GPU KV `2,445,888 -> 2,478,976` tokens, `+33,088`).
  2. **Decode QSA FP8 Indexer 256K Truncation (`DECODE_IDX_OUT_COLS = 65536`)**: Decode clamped `effective_blks` at `65,536` blocks (`262,144` tokens), blinding attention to all tokens `>= 262K`. Expanded `DECODE_IDX_OUT_COLS` to **`262,144` blocks (`1,048,576` tokens)** — exact `128 MiB` fit inside existing `pf_ws->k_s8` for `M <= 256` with `0` extra VRAM.
  3. **Prefill QSA FP8 TC Indexer 256K Fallback**: Expanded `qsa_indexer_topk512_fp8_tc_sm89` (`qsa_prefill_sm89.cu`) to **`MAX_IDX_BLKS = 262,144` (`1M` tokens)** with dynamic `q_chunk` sizing inside existing `128 MiB` `ws.k_s8` + `ws.v_fp8_t4` (`0` extra VRAM).
- **Verified Exact `398,491`-Token Replay (`tc`, `PID 1906173`, `293/293` Zero Spills)**:
  - **Output**: Coherent, accurate latest-turn recall (zero garbled repetition).
  - **398K Cold Prefill**: **`~25.4 s`** (`~15.7K tok/s`) vs `43.37 s` before (**`1.7x` faster**).
  - **398K Decode (DFlash2)**: **`accept len = 3.20–3.90` (`300.8–391.8 tok/s`)** vs `accept len = 1.00–1.05` (`108–112 tok/s`) before (**`3.5x` faster**).
  - **398K Warm Radix Hit**: **`398,488 / 398,491` (`99.999%`) cached**, Turn 2 total **`0.56 s`**.


## M8 465K+ Ultra-Long-Context Latency & Decode Throughput Optimization (`tc`, 2026-12-21)
- **Root Causes Diagnosed & Fixed (Real-World `445K–465K` DSH Agent Multi-Turn Slowdowns)**:
  1. **Single-Threaded CPU BPE Re-Tokenization (`~694 ms/turn` before GPU starts)**: Every multi-turn request sequentially re-tokenized all `650–676` unchanged history messages (`465K` tokens, `~6.95 MB` JSON) on 1 CPU thread. Added a thread-safe 128-bit content-hash per-segment BPE cache (`16,384` entries) + Rayon parallel encoding for cache-miss segments in `crates/magnon-tokenizer/src/chat_template.rs` (`verify-tokenizer`: `15/15` raw + `5/5` chat **100% bit-exact**).
  2. **`465K` Decode QSA Indexer + Radix Top-512 Bottleneck (`2.138 ms/step` -> `0.554 ms/step`, `3.86x` faster)**:
     - Added **`idx_mqa_decode_fp8_shared_k_u16_k`** (`__launch_bounds__(128, 6)`, `52 regs`, `12.5 KB` SMEM, `0` spills): streams `comp_k_fp8` **once** per request across all `W=2..8` speculative tokens (**`8x` less HBM bandwidth**: `1,190 MB -> 149 MB/step` @ 465K) and packs 2 query tokens per `mma.m16n8k32` B-matrix (`100%` Tensor Core utilization, `2x` fewer MMAs, bit-identical uint16 logits).
     - Added 2-stage **`idx_radix_split_topk512_u16_k`** (`40 regs`, `1.1 KB` SMEM, `0` spills) + **`idx_radix_merge_topk512_u16_k`** (`34 regs`, `17.5 KB` SMEM, `0` spills): for `M <= 32` (`S = 16/8/4`, threshold `8,192` blocks = `32K` ctx, aliased inside existing `pf_ws->v_fp8_t4` with **`0` extra VRAM**), launches `128` CTAs for `B=1, W=8` with L1-resident slices (`~14.5 KB/CTA` @ 465K) and merges in SMEM with **100% exact top-512 set parity** (`8/8` rows, all `4,096` block IDs identical at `465K`).
  3. **`> 256K` Sparse Prefill Scalar Fallback (`5.3x–6.1x` QSA Attention Speedup)**: Routed sparse prefill in `qsa_attn_prefill_paged_sm89` (hit whenever `past_len + T > 262,144` or `T < 64`) to SM89 BF16 Tensor Core **`qsa_decode_tc_sparse_1tok_k<false, ...>`** (`64` threads, `mma.m16n8k16`) instead of scalar `qsa_attn_gqa8_paged_k` (`T=4,515 @ 460K`: `273.7 ms -> 51.5 ms`; `T=1,279`: `86.0 ms -> 14.1 ms`; `T=198`: `19.6 ms -> 3.5 ms`), and raised tiny-delta prefill indexer `key_splits` cap (`16 -> 128`) in `qsa_prefill_sm89.cu`.
- **Verified End-to-End on Live `tc` (`300/300` Kernels Zero-Spill, `free_vram=706.9 MiB`, `2,478,968` L1 KV)**:
  - **CPU Tokenization (`start -> response.created`, `6.95 MB` / `465K` ctx)**: **`694 ms -> 197.2 ms`** cold (`3.5x`), **`12.1–15.3 ms`** warm (**`51x` faster**).
  - **Cold `445,294`-Token Prefill (`634c3ff6`)**: **`21.02 s`** (**`21,186 tok/s`** vs `15.7K tok/s` at 398K before).
  - **Warm `465K` TTFT (`30ba0820`, `delta = 1,279`)**: **`974.5 ms -> 115.4 ms`** (**`8.4x` faster**; `13.6 ms` CPU + `101.8 ms` GPU vs `694 ms + 249 ms`); near-full cache hit (`delta = 3`): **`22.0 ms`** TTFT, **`346.7 tok/s`** e2e (`841` tokens).
  - **Warm `448K` Turn (`70725234`)**: `e2e_tps` **`129.0 -> 240.2 tok/s`** even with `6.2x` larger delta (`2,980` vs `480`), and **`385.4 tok/s`** e2e (`408.1 tok/s` decode, `24.2 ms` TTFT) on warm cache.
  - **`465K` Decode Step Latency (`magnon.log`)**: **`10.00 ms/step -> 8.25–8.38 ms/step`** (**`+20%` faster**; `accept len = 3.35–3.80 -> 406–457 tok/s`, peak **`704.0 tok/s`** @ 465K ctx).


## M9 Scheme A+: Full 1M `v24` BQ=8 QSA Prefill + Fused 32 KB Active-Block Bitmask Skip (`tc`, 2026-12-21)
- **Root Cause & Design**:
  - Previously `QsaPrefillWorkspace::MAX_KV_TOKENS` capped `v24` (BQ=8 group-shared FWHT-INT8/FP8 TC prefill) at `262,144` (`256K`), causing `>256K` prefills to drop to 1-token-per-CTA BF16 TC (`~4x` slower QSA attention) and fall behind SGLang's dynamic-alloc `v24` by `6%–13%` at `450K–620K`.
  - **Scheme A+**: Expanded `QsaPrefillWorkspace::MAX_KV_TOKENS` to **`1,048,576` (`1M`)** (`+780 MiB` static scratch -> `L1 KV = 2,344,632` tokens [`>2.2×` 1M ctx] + `2,305,736` L2 HiCache, preserving exact **`free_vram = 706.9 MiB`**) AND fused a **32 KB active-block bitmask** (`ws.active_bitmap`, `[262144/32]` u32) directly into `qsa_sched_bq8_blocks_k` Pass 1 (already SMEM-deduplicated!) + CTA-level fast-exit in `qsa_dequant_kv_fp8_t4_paged_k` (`MAGNON_NO_V24_ACTIVE_MASK=1` toggle). `sm89_qsa_prefill_v24_bq8_fp8_kernel` (`255 regs`) untouched -> **`300/300` kernels `0` spills (`LDL=0, STL=0`)**. Also expands 1M FP8 Indexer `ws.k_s8` logits buffer to `512 MiB` (full `chunk_q=512` up to `1M`).
- **Unit Parity & Microbenchmark (`tc`, poisoned `0x5A` workspace, 10 QSA layers)**:
  - **`950K (T=8,192)` Bit-Exact Parity**: `67,108,864` bytes, **`0` byte diffs** (`100% BIT-EXACT` vs full-KV dequant!).
  - `past=460K, T=480`: `6.7 ms` (1-tok TC) / `9.6 ms` (full-KV `v24`) -> **`3.2 ms`** (**`3.0x` vs full-KV `v24`, `2.1x` vs 1-tok TC**).
  - `past=460K, T=1,279`: `14.1 ms` / `11.9 ms` -> **`7.7 ms`**; `T=4,515`: `51.5 ms` / `17.5 ms` -> **`15.7 ms`** (**`3.3x`**).
  - `past=620K, T=8,192`: `~95 ms` / `25.6 ms` -> **`22.2 ms`** (**`4.3x`**); `past=950K, T=8,192`: `31.5 ms` -> **`22.5 ms`** (flat from 620K to 950K!).
- **Full End-to-End Multi-Length Prefill & Regression Verification (`tc`, live `:30001`)**:
  - **Multi-Length Cold Prefill + Decode (`temp=0`)**:
    - `18.9K`: **`29,299 tok/s`** (`dec 352.5`) | `82.4K`: **`29,136 tok/s`** (`dec 363.1`) | `165.8K`: **`28,233 tok/s`** (`dec 326.1`)
    - `357.3K`: **`25,703 tok/s`** (`dec 335.8`, vs SGLang `335K=23,434` / `364K=21,427`)
    - `526.7K`: **`22,827 tok/s`** (`dec 328.1`, vs SGLang `473K=22,416` / `568K=22,013`)
    - `618.2K`: **`20,806 tok/s`** (`29.71 s` even with partial live concurrency, vs pre-A+ `19,772 tok/s`)
    - `738.2K`: **`20,151 tok/s`** (`36.63 s`, `dec 297.6 tok/s`, matches SGLang `742K=20,319`)
  - **`465K` Real Multi-Turn Warm Replay**: `70725234` (`delta=2,980`) TTFT **`192.9 ms`** (was `211.6 ms`), `30ba0820` (`delta=1,279`) TTFT **`108.7 ms`** (`12.5 ms` CPU + `96.2 ms` GPU, was `115.4 ms` / orig `974.5 ms`).
  - **Zero-Regression Suites**:
    - `bench_true_hh.py` (`al=8.000`): `B=1: 1,162.2` (`6.88ms`), `B=10: 6,996.0` (`11.44ms`), `B=24: 12,983.5` (`14.79ms`), `B=32: 14,873.3 tok/s` (`17.21ms`).
    - `eval_realworld.py` (`0` parity mismatches): `EDIT t0/t1: 1,031.4 / 1,022.7`, `daily_t0: 428.9` (SGLang `322.9`, `+32.8%`), `daily_t1: 353.7` (SGLang `244.1`, `+44.9%`), `Warmed Daily B=8: 1,025.9` (SGLang `791.0`, `+29.7%`), `pf_94825: 28,289.3`, `pf_110200: 27,984.7 tok/s`.


## M10 Production Stability Hardening — UTF-8 Tool Parser Crash Fix & Per-Request Panic Isolation (`tc`, 2026-12-21)
- **Production Crash Root Cause (`5647c610`, 14:58:21)**:
  - `crates/magnon-tokenizer/src/parsers.rs:295` (`parse_single_tool_block`) sliced `&body[val_end - 2..val_end]` to trim `\r\n`, which landed inside multi-byte UTF-8 characters (e.g. Chinese `'装'`, bytes 140..143) when a tool parameter ended with non-ASCII text immediately before `</parameter>` (and could also underflow past `val_start` on empty parameters).
  - Because `Cargo.toml` set `[profile.release] panic = "abort"`, that single tokio request-handler panic terminated the entire `magnon` process.
- **Full-Codebase Stability Hardening (0.00% Hot-Path Performance Impact)**:
  1. **UTF-8 Safe Tool/Reasoning/BPE Parsing**: Replaced byte-offset trimming in `parsers.rs` with panic-free `strip_suffix("\r\n").or_else(|| raw_val.strip_suffix('\n'))` and byte-safe `partial_suffix_len` (`ends_with`); fixed zero-length regex char-boundary progress guard + multi-error draining loop in `bpe.rs` (`IncrementalDecoder::push`); added unit tests reproducing Chinese/emoji tool calls & char-by-char streaming (`3/3` PASS).
  2. **Per-Request Panic Isolation & Graceful Shutdown**: Switched release profile to `panic = "unwind"` (`Cargo.toml`), installed a structured global panic hook with full thread/location/backtrace logging (`magnon-cli/src/main.rs`), added zero-overhead `catch_request_panic` Axum middleware returning clean HTTP `500` JSON + `SIGINT`/`SIGTERM` graceful shutdown (`magnon-server/src/lib.rs`), and replaced `.unwrap()` in SSE state handling.
  3. **Poison-Safe Caches & Scheduler 1M/OOM Guards**: Made `SegmentTokenCache` (`chat_template.rs`) and `preprocess_cache` (`magnon-vision/src/lib.rs`) poison-safe (`unwrap_or_else(|e| e.into_inner())`); enforced `MAX_MODEL_LEN = 1_048_576` on admission and decode in `magnon-scheduler/src/lib.rs` (clean error/length termination instead of GPU page-table OOB or solo-OOM 100%-CPU busy-loop), removed remaining `.unwrap()`s in page allocators, and wired `SchedulerHandle::is_alive()` into `/health`.
- **Verified on Live `tc` (`PID 2126484`, `http://127.0.0.1:30000/health` `200 OK`)**:
  - **Exact `5647c610` Replay**: `completed=True` in `1.86 s` (`47,920` tokens) with valid Chinese `function_call` JSON; forced `"重新安装"` tool-call test PASS; malformed JSON / bad base64 image / `max_tokens=0` all handled cleanly (`200 OK` health afterward).
  - **Zero-Slowdown Check (`bench_true_hh.py`, `al=8.000`)**: `B=1: 1,160.7` (`6.89 ms`), `B=10: 7,016.0` (`11.40 ms`), `B=24: 13,008.7` (`14.76 ms`), `B=32: 14,876.5 tok/s` (`17.21 ms`); `verify-tokenizer`: `15/15 + 5/5` 100% bit-exact.
