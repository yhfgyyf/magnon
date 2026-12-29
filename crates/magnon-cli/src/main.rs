//! Magnon CLI: `magnon check-env | verify-tokenizer | pack | bench-load | serve`

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use magnon_ffi::{
    EngineHandle, MagnonEngineConfig, MagnonKvArch, MagnonKvEvictPolicy, MagnonSamplingParams,
    query_device,
};
use magnon_loader::{
    LoadReport, ModelArch, PackOptions, PleLoadMode, detect_model_arch,
    export_hy4_mxfp8_safetensors, load_packed_into_engine, load_safetensors_into_engine,
    pack_qwen4_dflash2,
};
use magnon_tokenizer::{
    ChatMessage, ChatTemplateOptions, ModelTokenizer, Qwen4Tokenizer, render_chat_string,
    render_chat_tokens, render_hy4_chat_string, render_hy4_chat_tokens, render_muse_chat_string,
    render_muse_chat_tokens,
};
use serde_json::Value;
use std::path::{Path, PathBuf};
use tracing::info;

fn read_host_mem_total_gib() -> f64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("MemTotal:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse::<u64>().ok())
        })
        .map(|kb| kb as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0)
}

fn parse_kv_arch_flag(flag: &str, arch: ModelArch) -> Result<MagnonKvArch> {
    use MagnonKvArch::*;
    Ok(match flag.to_ascii_lowercase().as_str() {
        "auto" if arch == ModelArch::Hy4Flash => {
            let ram_gib = read_host_mem_total_gib();
            if ram_gib >= 180.0 {
                TieredUvaComp
            } else if ram_gib >= 140.0 {
                TieredDmaComp
            } else {
                FullGpu
            }
        }
        "auto" | "full_gpu" | "s0" | "0" => FullGpu,
        "uva_raw" | "s1" | "1" => TieredUvaRaw,
        "dma_raw" | "s2" | "2" => TieredDmaRaw,
        "uva_comp" | "s3a" | "3" => TieredUvaComp,
        "dma_comp" | "s3b" | "4" => TieredDmaComp,
        other => bail!(
            "unsupported --kv-arch '{other}' (expected auto|full_gpu|uva_raw|dma_raw|uva_comp|dma_comp)"
        ),
    })
}

fn parse_kv_evict_flag(flag: &str) -> Result<MagnonKvEvictPolicy> {
    Ok(match flag.to_ascii_lowercase().as_str() {
        "lru" | "global_lru" | "e1" | "0" => MagnonKvEvictPolicy::GlobalLru,
        "freq_decay" | "freq_decay_bypass" | "e2" | "1" => MagnonKvEvictPolicy::FreqDecayBypass,
        "fair_quota" | "fair_quota_qos" | "e3" | "2" => MagnonKvEvictPolicy::FairQuotaQos,
        other => bail!("unsupported --kv-evict '{other}' (expected lru|freq_decay|fair_quota)"),
    })
}

fn print_tiered_kv_summary(engine: &EngineHandle, arch: ModelArch) {
    if let Ok(ts) = engine.get_tiered_kv_stats() {
        if ts.kv_arch != 0 {
            let tot = ts.hot_hits + ts.hot_misses;
            let hit_pct = if tot > 0 { 100.0 * ts.hot_hits as f64 / tot as f64 } else { 0.0 };
            let raw_unit = if arch == ModelArch::Qwen4 { 4096.0 } else { 4608.0 };
            let cratio = if ts.comp_encoded_groups > 0 && ts.comp_encoded_bytes > 0 {
                (ts.comp_encoded_groups as f64 * raw_unit) / ts.comp_encoded_bytes as f64
            } else {
                1.0
            };
            println!(
                "TIERED KV TELEMETRY: arch={} evict={} prefetch={} | logical_cap={} tok (max_req={}) hot_grp/L={} | \
                 hits={} misses={} (hit_rate={hit_pct:.2}%) evicts={} ovf={} | H2D={:.2} MB D2H={:.2} MB | \
                 EXP4(units={} fallbacks={} ratio={cratio:.4}x) | pref(issued={} hits={})",
                ts.kv_arch, ts.evict_policy, ts.prefetch_enabled,
                ts.logical_kv_tokens_capacity, ts.max_single_req_tokens, ts.gpu_hot_groups_per_layer,
                ts.hot_hits, ts.hot_misses, ts.hot_evictions, ts.hot_overflows,
                ts.pcie_h2d_bytes as f64 / 1e6, ts.pcie_d2h_bytes as f64 / 1e6,
                ts.comp_encoded_groups, ts.comp_raw_fallbacks,
                ts.prefetch_issued, ts.prefetch_hits,
            );
        }
    }
}

fn resolve_draft_dir(
    model_dir: &Path,
    draft_dir: Option<&Path>,
    enable_dflash2: bool,
) -> Option<PathBuf> {
    if !enable_dflash2 {
        return None;
    }
    if let Some(d) = draft_dir {
        return Some(d.to_path_buf());
    }
    if let Some(parent) = model_dir.parent() {
        let arch = detect_model_arch(model_dir);
        let cand = match arch {
            ModelArch::MuseGlimmer => parent.join("Muse-Glimmer-1.5-30B-NVFP4-assistant"),
            ModelArch::Qwen4 => parent.join("Qwen4-35B-A3B-Dflash2-FP8"),
            ModelArch::Hy4Flash => return None, // DFly2.1 draft is bundled inside model_dir
        };
        if cand.is_dir() {
            return Some(cand);
        }
    }
    None
}

fn load_weights(
    model_dir: Option<&Path>,
    draft_dir: Option<&Path>,
    pack_path: Option<&Path>,
    enable_dflash2: bool,
    engine: &mut EngineHandle,
    ple_mode: PleLoadMode,
) -> Result<LoadReport> {
    if let Some(pp) = pack_path {
        return load_packed_into_engine(pp, engine, ple_mode);
    }
    let mdir = model_dir.context(
        "either --model-dir (direct streaming safetensors) or --pack-path (.magnon) must be provided",
    )?;
    let resolved_draft = resolve_draft_dir(mdir, draft_dir, enable_dflash2);
    if enable_dflash2 && resolved_draft.is_none() && detect_model_arch(mdir) != ModelArch::Hy4Flash {
        tracing::warn!(
            "DFlash2 enabled but no --draft-dir provided or auto-found next to {}; running without draft weights",
            mdir.display()
        );
    }
    load_safetensors_into_engine(mdir, resolved_draft.as_deref(), engine, ple_mode)
}

#[derive(Parser)]
#[command(name = "magnon", version, about = "Native Rust + C++20/CUDA/PTX LLM & VLM inference engine")]
struct Cli {
    #[command(subcommand)]
    cmd: Commands,
}

#[derive(clap::Args)]
struct TieredKvArgs {
    /// Sparse KV mode (Hy4 defaults to uva_comp, others to full_gpu).
    /// Use auto for RAM-based selection, or full_gpu, uva_raw, dma_raw, uva_comp, dma_comp
    #[arg(long)]
    kv_arch: Option<String>,
    /// GPU hot pool eviction policy (lru, freq_decay, fair_quota)
    #[arg(long, default_value = "lru")]
    kv_evict: String,
    /// Enable S4 cross-layer predictive UVA prefetch
    #[arg(long, default_value_t = false)]
    kv_prefetch: bool,
    /// Host L2 budget in GiB (16 for Hy4 uva_comp, otherwise auto, 0 forces auto)
    #[arg(long)]
    kv_host_gb: Option<f64>,
    /// GPU hot groups per DSA layer (0 fills the remaining VRAM budget)
    #[arg(long, default_value_t = 0)]
    kv_hot_groups: i32,
}

impl TieredKvArgs {
    fn apply(mut self, arch: ModelArch, cfg: &mut MagnonEngineConfig) -> Result<()> {
        let env = |key: &str| std::env::var(key).ok().filter(|s| !s.is_empty());
        let arch_key = match arch {
            ModelArch::Hy4Flash => "MAGNON_HY4_KV_ARCH",
            ModelArch::Qwen4 => "MAGNON_QWEN4_KV_ARCH",
            ModelArch::MuseGlimmer => "MAGNON_MUSE_KV_ARCH",
        };
        self.kv_arch = env("MAGNON_KV_ARCH")
            .or_else(|| env(arch_key))
            .or(self.kv_arch);
        if let Some(policy) = env("MAGNON_KV_EVICT").or_else(|| env("MAGNON_HY4_KV_EVICT")) {
            self.kv_evict = policy;
        }
        self.apply_flags(arch, cfg)
    }

    fn apply_flags(&self, arch: ModelArch, cfg: &mut MagnonEngineConfig) -> Result<()> {
        let kv_arch = match self.kv_arch.as_deref() {
            Some(flag) => parse_kv_arch_flag(flag, arch)?,
            None if arch == ModelArch::Hy4Flash => MagnonKvArch::TieredUvaComp,
            None => MagnonKvArch::FullGpu,
        };
        cfg.kv_arch = kv_arch as i32;
        cfg.kv_evict_policy = parse_kv_evict_flag(&self.kv_evict)? as i32;
        cfg.kv_enable_prefetch = i32::from(self.kv_prefetch);
        cfg.kv_host_budget_bytes = match self.kv_host_gb {
            Some(gb) if gb > 0.0 => (gb * (1u64 << 30) as f64) as u64,
            None if arch == ModelArch::Hy4Flash && kv_arch == MagnonKvArch::TieredUvaComp => {
                16 << 30
            }
            _ => 0,
        };
        cfg.kv_hot_groups_per_layer = self.kv_hot_groups;
        Ok(())
    }
}

#[derive(Subcommand)]
enum Commands {
    /// Query CUDA GPU capabilities via HAL
    CheckEnv {
        #[arg(long, default_value_t = 0)]
        device_id: i32,
    },
    /// Verify 100% token-ID parity of pure-Rust Tiktoken + ChatTemplate against golden_tokenizer.json
    VerifyTokenizer {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        golden: PathBuf,
    },
    /// Pre-pack raw HuggingFace Safetensors into 4K-aligned .magnon + .magnon.ple binary cache
    Pack {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        draft_dir: Option<PathBuf>,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 0)]
        device_id: i32,
        /// 0=raw BF16, 1=DF11-LUT12 (100% lossless -25%), 2=DF11-Huff (100% lossless -32%)
        #[arg(long, default_value_t = 0)]
        df11_mode: i32,
        #[arg(long, default_value_t = false)]
        w4_cs_lmhead: bool,
        #[arg(long, default_value_t = true)]
        include_vision: bool,
        #[arg(long, default_value_t = true)]
        write_ple: bool,
    },
    /// Export standalone pre-quantized HuggingFace safetensors checkpoint (e.g. Hy4.1-flash-NVFP4-MXFP8)
    ExportQuant {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, default_value_t = 0)]
        device_id: i32,
    },
    /// Benchmark model loading directly into GPU + Pinned Host arenas (direct safetensors or .magnon)
    BenchLoad {
        #[arg(long)]
        model_dir: Option<PathBuf>,
        #[arg(long)]
        draft_dir: Option<PathBuf>,
        #[arg(long)]
        pack_path: Option<PathBuf>,
        #[arg(long, default_value_t = 0)]
        device_id: i32,
        #[arg(long, default_value_t = false)]
        skip_ple: bool,
    },
    /// Audit target model greedy generation & step-by-step logprobs against Original BF16 golden_bf16_ref.json
    AuditBf16 {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        pack_path: Option<PathBuf>,
        #[arg(long)]
        golden: PathBuf,
        #[arg(long, default_value_t = 0)]
        device_id: i32,
        /// Use FP4_BLOCK16 KV cache instead of Original BF16 KV cache
        #[arg(long, default_value_t = false)]
        fp4_kv: bool,
        /// Explicit KV cache dtype override: "bf16", "fp4", "nvfp4_swa_fp8"
        #[arg(long)]
        kv_dtype: Option<String>,
        /// MLP activation quantization mode: "auto", "dynamic", "static", "bf16"
        #[arg(long, default_value = "auto")]
        mlp_quant: String,
        /// Golden JSON top-level key ("cases", "cases_w4a16_bf16kv", "cases_qat_nvfp4glob_bf16swa")
        #[arg(long)]
        ref_key: Option<String>,
        /// Use BF16 GDN SSM state instead of Original FP32 GDN SSM state
        #[arg(long, default_value_t = false)]
        bf16_ssm: bool,
        /// Optional comma-separated case names (default: all 6 cases)
        #[arg(long)]
        cases: Option<String>,
        /// Teacher-force golden tokens to measure exact per-step logit parity without drift
        #[arg(long, default_value_t = false)]
        teacher_force: bool,
        #[arg(long, default_value_t = 1)]
        repeat: usize,
        #[arg(long, default_value_t = 0)]
        max_steps: usize,
        #[command(flatten)]
        tiered_kv: TieredKvArgs,
    },
    /// Audit DFlash2-FP8 speculative decoding (W=8): lossless greedy parity vs target-only + accept length + tok/s
    AuditDflash2 {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        draft_dir: Option<PathBuf>,
        #[arg(long)]
        pack_path: Option<PathBuf>,
        #[arg(long)]
        golden: PathBuf,
        #[arg(long, default_value_t = 0)]
        device_id: i32,
        #[arg(long, default_value_t = false)]
        fp4_kv: bool,
        /// Explicit KV cache dtype override: "bf16", "fp4", "nvfp4_swa_fp8"
        #[arg(long)]
        kv_dtype: Option<String>,
        /// MLP activation quantization mode: "auto", "dynamic", "static", "bf16"
        #[arg(long, default_value = "auto")]
        mlp_quant: String,
        /// Golden JSON top-level key ("cases", "cases_w4a16_bf16kv", "cases_qat_nvfp4glob_bf16swa")
        #[arg(long)]
        ref_key: Option<String>,
        /// Disable CUDA Graph capture (for A/B speed check)
        #[arg(long, default_value_t = false)]
        no_graph: bool,
        #[arg(long, default_value_t = false)]
        bf16_ssm: bool,
        #[arg(long, default_value_t = 64)]
        max_tokens: usize,
        #[arg(long)]
        cases: Option<String>,
        #[command(flatten)]
        tiered_kv: TieredKvArgs,
    },
    /// Audit Vision Tower + 3D MRoPE (Qwen4 golden check, or Hy4.1-flash ViT parity dump + benchmark)
    AuditVision {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        draft_dir: Option<PathBuf>,
        #[arg(long)]
        pack_path: Option<PathBuf>,
        #[arg(long)]
        golden: Option<PathBuf>,
        #[arg(long, default_value_t = 0)]
        device_id: i32,
        #[arg(long, default_value_t = false)]
        dflash2: bool,
        /// Optional raw BF16 patches input path (.bin) for exact PyTorch parity check
        #[arg(long)]
        patches_in: Option<PathBuf>,
        /// Optional raw BF16 embeddings output path (.bin)
        #[arg(long)]
        embeds_out: Option<PathBuf>,
        /// Grid dimensions T,H,W (e.g. "1,32,32" for 512x512, "1,64,64" for 1024x1024, "1,128,128" for 2048x2048)
        #[arg(long, default_value = "1,32,32")]
        grid: String,
        /// Number of timed Vision encode iterations (for ncu/nsys & latency benchmark)
        #[arg(long, default_value_t = 1)]
        iters: usize,
    },
    /// Launch OpenAI-compatible inference server
    Serve {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        draft_dir: Option<PathBuf>,
        /// Optional legacy pre-packed .magnon cache; omit to stream directly from HuggingFace safetensors!
        #[arg(long)]
        pack_path: Option<PathBuf>,
        #[arg(long, default_value = "0.0.0.0")]
        host: String,
        #[arg(long, default_value_t = 30099)]
        port: u16,
        /// Model name reported by /v1/models (defaults automatically from detected model architecture)
        #[arg(long)]
        served_model_name: Option<String>,
        #[arg(long, default_value_t = 0)]
        device_id: i32,
        #[arg(long, default_value_t = 32)]
        max_running_requests: i32,
        #[arg(long, default_value_t = 96)]
        max_mamba_cache_size: i32,
        /// KV cache dtype: "auto" (Qwen4=fp4, Muse=nvfp4_swa_fp8), "fp4", "nvfp4_swa_fp8", or "bf16"
        #[arg(long, default_value = "auto")]
        kv_dtype: String,
        /// GDN SSM dtype: "bf16" (default ReplaySSM v8) or "fp32" (golden ref)
        #[arg(long, default_value = "bf16")]
        ssm_dtype: String,
        #[arg(long, default_value_t = false)]
        no_dflash2: bool,
        #[arg(long, default_value_t = false)]
        no_suffix: bool,
        #[arg(long, default_value_t = false)]
        no_auto_bypass: bool,
        #[arg(long, default_value_t = false)]
        no_vision: bool,
        /// L2 Host RAM HiCache budget in GiB (-1 = auto up to 16 GiB from free RAM, 0 = disable)
        #[arg(long, default_value_t = -1.0)]
        hicache_host_gb: f64,
        #[command(flatten)]
        tiered_kv: TieredKvArgs,
        /// L3 NVMe cold KV cache directory (S5; enables NVMe cold prefixes & paused sessions when set with --kv-nvme-gb > 0)
        #[arg(long)]
        kv_nvme_dir: Option<PathBuf>,
        /// L3 NVMe cold KV cache disk quota in GiB (0 = disable L3 NVMe)
        #[arg(long, default_value_t = 0.0)]
        kv_nvme_gb: f64,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    // Structured panic hook: logs full thread, location, message & backtrace cleanly to magnon.log
    std::panic::set_hook(Box::new(|info| {
        let thread_name = std::thread::current()
            .name()
            .unwrap_or("<unnamed>")
            .to_owned();
        let loc = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_else(|| "<unknown>".to_owned());
        let msg = if let Some(s) = info.payload().downcast_ref::<&str>() {
            *s
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.as_str()
        } else {
            "<non-string panic payload>"
        };
        let bt = std::backtrace::Backtrace::force_capture();
        tracing::error!(
            "PANIC on thread '{thread_name}' at {loc}: {msg}\nbacktrace:\n{bt}"
        );
    }));

    let cli = Cli::parse();
    match cli.cmd {
        Commands::CheckEnv { device_id } => {
            let info = query_device(device_id)?;
            println!(
                "GPU[{}]: {} | SM {}.{} | {} SMs | L2={:.1} MB | VRAM={:.2} GB (free {:.2} GB) | OptInSMEM={} KB | CondGraph={}",
                device_id,
                info.name_str(),
                info.sm_major,
                info.sm_minor,
                info.sm_count,
                info.l2_cache_bytes as f64 / (1024.0 * 1024.0),
                info.total_vram_bytes as f64 / 1e9,
                info.free_vram_bytes as f64 / 1e9,
                info.max_smem_per_block_optin / 1024,
                info.supports_conditional_graph != 0
            );
        }
        Commands::VerifyTokenizer { model_dir, golden } => {
            let t0 = std::time::Instant::now();
            let tok = ModelTokenizer::from_model_dir(&model_dir)?;
            info!(
                "Loaded pure-Rust {} Tokenizer (vocab={}) in {:.1}ms",
                if tok.is_hy4_flash() {
                    "Hy4Flash"
                } else if tok.is_muse_glimmer() {
                    "MuseGlimmer"
                } else {
                    "Qwen4"
                },
                tok.vocab_size(),
                t0.elapsed().as_secs_f64() * 1000.0
            );
            let data: Value = serde_json::from_str(&std::fs::read_to_string(&golden)?)?;
            let raw = data["raw"].as_array().context("missing raw array")?;
            let mut mismatches = 0usize;
            for (idx, item) in raw.iter().enumerate() {
                let text = item["text"].as_str().unwrap();
                let exp_arr = item
                    .get("ids_allow_special")
                    .or_else(|| item.get("ids_no_bos"))
                    .context("missing ids_allow_special / ids_no_bos")?
                    .as_array()
                    .unwrap();
                let exp_sp: Vec<u32> = exp_arr.iter().map(|v| v.as_u64().unwrap() as u32).collect();
                let exp_dec = item["decoded"].as_str().unwrap();
                let got_sp = tok.encode(text, true);
                let got_dec = tok.decode(&got_sp, false);
                if got_sp != exp_sp || got_dec != exp_dec {
                    eprintln!(
                        "[RAW MISMATCH #{idx}] text={text:?}\n  exp_ids={exp_sp:?}\n  got_ids={got_sp:?}\n  exp_dec={exp_dec:?}\n  got_dec={got_dec:?}"
                    );
                    mismatches += 1;
                }
            }
            let chat = data["chat"].as_array().context("missing chat array")?;
            for (idx, item) in chat.iter().enumerate() {
                let msgs: Vec<ChatMessage> = serde_json::from_value(item["messages"].clone())?;
                let tools_vec: Option<Vec<Value>> = item
                    .get("tools")
                    .and_then(|v| v.as_array())
                    .map(|a| a.clone());
                let tools_slice = tools_vec.as_deref();
                let en = item.get("enable_thinking").and_then(|v| v.as_bool());
                let effort = item
                    .get("reasoning_effort")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string());
                let cur_date = item.get("current_date").and_then(|v| v.as_str());
                let opts = ChatTemplateOptions {
                    add_generation_prompt: true,
                    enable_thinking: en,
                    reasoning_effort: effort,
                    preserve_thinking: Some(true),
                };
                let exp_str = item["rendered"].as_str().unwrap();
                let exp_ids: Vec<u32> = item["ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32)
                    .collect();
                let (got_str, got_ids) = match &tok {
                    ModelTokenizer::Qwen4(qt) => {
                        let s = render_chat_string(&msgs, tools_slice, &opts)?;
                        let (ids, _) = render_chat_tokens(qt, &msgs, tools_slice, &opts)?;
                        (s, ids)
                    }
                    ModelTokenizer::MuseGlimmer(mt) => {
                        let s = render_muse_chat_string(&msgs, tools_slice, &opts, cur_date)?;
                        let (ids, _) = render_muse_chat_tokens(mt, &msgs, tools_slice, &opts, cur_date)?;
                        (s, ids)
                    }
                    ModelTokenizer::Hy4Flash(ht) => {
                        let s = render_hy4_chat_string(&msgs, tools_slice, &opts)?;
                        let (ids, _) = render_hy4_chat_tokens(ht, &msgs, tools_slice, &opts)?;
                        (s, ids)
                    }
                };
                if got_str != exp_str || got_ids != exp_ids {
                    eprintln!(
                        "[CHAT MISMATCH #{idx}]\n  exp_str={exp_str:?}\n  got_str={got_str:?}\n  exp_ids={exp_ids:?}\n  got_ids={got_ids:?}"
                    );
                    mismatches += 1;
                }
            }
            if mismatches > 0 {
                bail!("Tokenizer verification FAILED with {mismatches} mismatches");
            }
            println!(
                "TOKENIZER PARITY PASS: {}/{} raw cases + {}/{} chat cases 100% BIT-EXACT!",
                raw.len(),
                raw.len(),
                chat.len(),
                chat.len()
            );
        }
        Commands::Pack {
            model_dir,
            draft_dir,
            out,
            device_id,
            df11_mode,
            w4_cs_lmhead,
            include_vision,
            write_ple,
        } => {
            let opts = PackOptions {
                device_id,
                df11_mode,
                build_w4_cs_lmhead: w4_cs_lmhead,
                include_vision,
                write_ple_file: write_ple,
            };
            pack_qwen4_dflash2(&model_dir, draft_dir.as_deref(), &out, &opts)?;
        }
        Commands::ExportQuant {
            model_dir,
            out_dir,
            device_id,
        } => {
            let rep = export_hy4_mxfp8_safetensors(&model_dir, &out_dir, device_id)?;
            println!(
                "EXPORT_QUANT OK: {} shards | {} tensors ({} MXFP8) | {:.2} GB | {:.1}s -> {}",
                rep.num_shards,
                rep.total_tensors_out,
                rep.num_mxfp8_quantized,
                rep.total_bytes_written as f64 / 1e9,
                rep.elapsed_ms / 1000.0,
                out_dir.display()
            );
        }
        Commands::BenchLoad {
            model_dir,
            draft_dir,
            pack_path,
            device_id,
            skip_ple,
        } => {
            let mut cfg = MagnonEngineConfig::default();
            cfg.device_id = device_id;
            if let Some(ref mdir) = model_dir {
                cfg.model_arch = match detect_model_arch(mdir) {
                    ModelArch::Hy4Flash => 3,
                    ModelArch::MuseGlimmer => 2,
                    ModelArch::Qwen4 => 1,
                };
            }
            let mut engine = EngineHandle::create(&cfg)?;
            let ple_mode = if skip_ple {
                PleLoadMode::Skip
            } else {
                PleLoadMode::Sync
            };
            let rep = load_weights(
                model_dir.as_deref(),
                draft_dir.as_deref(),
                pack_path.as_deref(),
                true,
                &mut engine,
                ple_mode,
            )?;
            let st = engine.get_stats()?;
            println!(
                "LOAD BENCHMARK: total={:.2}s | GPU {:.2}GB in {:.2}s ({:.2} GB/s) | PLE {:.2}GB in {:.2}s | Finalize={:.2}ms | tensors={} | free_vram={:.2}GB",
                rep.total_ms / 1000.0,
                rep.gpu_bytes as f64 / 1e9,
                rep.gpu_load_ms / 1000.0,
                (rep.gpu_bytes as f64 / 1e9) / (rep.gpu_load_ms / 1000.0).max(1e-6),
                rep.ple_bytes as f64 / 1e9,
                rep.ple_load_ms / 1000.0,
                rep.finalize_ms,
                rep.num_tensors,
                st.gpu_free_bytes as f64 / 1e9,
            );
        }
        Commands::AuditBf16 {
            model_dir,
            pack_path,
            golden,
            device_id,
            fp4_kv,
            kv_dtype,
            mlp_quant,
            ref_key,
            bf16_ssm,
            cases,
            teacher_force,
            repeat,
            max_steps,
            tiered_kv,
        } => {
            let tok = ModelTokenizer::from_model_dir(&model_dir)?;
            let arch = detect_model_arch(&model_dir);
            let mut cfg = MagnonEngineConfig::default();
            cfg.device_id = device_id;
            cfg.max_running_requests = 4;
            cfg.model_arch = match arch {
                ModelArch::Hy4Flash => 3,
                ModelArch::MuseGlimmer => 2,
                ModelArch::Qwen4 => 1,
            };
            cfg.kv_dtype = match kv_dtype.as_deref() {
                Some("bf16") => 1,
                Some("fp4") | Some("nvfp4") => 0,
                Some("nvfp4_swa_fp8") | Some("fp8_swa") => 2,
                Some("fp8") => 3,
                Some(other) => bail!("unsupported --kv-dtype: {other}"),
                None => if fp4_kv { 0 } else { 1 },
            };
            cfg.mlp_act_quant = match mlp_quant.as_str() {
                "auto" => 0,
                "dynamic" => 1,
                "static" => 2,
                "bf16" | "w4a16" => 3,
                other => bail!("unsupported --mlp-quant: {other}"),
            };
            cfg.ssm_dtype = if bf16_ssm { 0 } else { 1 };
            cfg.df11_mode = 0;
            cfg.enable_dflash2 = 0;
            tiered_kv.apply(arch, &mut cfg)?;

            let mut engine = EngineHandle::create(&cfg)?;
            let rep = load_weights(
                Some(&model_dir),
                None,
                pack_path.as_deref(),
                false,
                &mut engine,
                PleLoadMode::Sync,
            )?;
            let kv_label = match cfg.kv_dtype {
                0 => "FP4_BLOCK16",
                1 => "BF16",
                2 => "NVFP4_SWA_FP8",
                _ => "FP8",
            };
            info!(
                "Loaded model in {:.2}s (kv={kv_label}, mlp_quant={mlp_quant}, ssm={})",
                rep.total_ms / 1000.0,
                if bf16_ssm { "BF16" } else { "FP32" }
            );

            let data: Value = serde_json::from_str(&std::fs::read_to_string(&golden)?)?;
            // Direct Hy4.1-flash 3-Reference golden logit + live generation audit!
            if arch == ModelArch::Hy4Flash && data.get("prompts").is_some() {
                let prompts = data["prompts"].as_array().context("missing prompts array")?;
                let vocab = tok.vocab_size();
                let sampling = MagnonSamplingParams {
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: -1,
                    seed: 0,
                    return_logprobs: 1,
                    top_logprobs_num: 16,
                    ignore_eos: 0,
                };
                let mut r1_w4a16_t1 = 0usize;
                let mut r1_w4a4_t1 = 0usize;
                let mut r1_w4a4_t5 = 0usize;
                let gen_steps = if max_steps > 0 { max_steps } else { 24 };

                for item in prompts {
                    let pname = item["name"].as_str().unwrap_or("?");
                    let ids: Vec<i32> = item["token_ids"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_i64().unwrap() as i32)
                        .collect();
                    let r16_ids: Vec<i32> = item["R1_W4A16_top20_ids"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_i64().unwrap() as i32)
                        .collect();
                    let r16_lg: Vec<f64> = item["R1_W4A16_top20_logits"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_f64().unwrap())
                        .collect();
                    let r44_ids: Vec<i32> = item["R1_W4A4_top20_ids"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_i64().unwrap() as i32)
                        .collect();
                    let r44_lg: Vec<f64> = item["R1_W4A4_top20_logits"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_f64().unwrap())
                        .collect();

                    let t_ev = std::time::Instant::now();
                    let logits = engine.eval_last_logits(&ids, vocab)?;
                    let ev_ms = t_ev.elapsed().as_secs_f64() * 1000.0;

                    // Top-5 of Magnon logits
                    let mut top5: Vec<(i32, f32)> = logits
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| (i as i32, v))
                        .collect();
                    top5.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                    top5.truncate(5);
                    let got_t1 = top5[0].0;
                    if got_t1 == r16_ids[0] { r1_w4a16_t1 += 1; }
                    if got_t1 == r44_ids[0] { r1_w4a4_t1 += 1; }
                    if top5.iter().any(|&(id, _)| id == r44_ids[0]) { r1_w4a4_t5 += 1; }

                    let cmp_top20 = |ref_ids: &[i32], ref_lg: &[f64]| -> (f64, f64, f64) {
                        let mut dot = 0.0f64;
                        let mut nr = 0.0f64;
                        let mut nm = 0.0f64;
                        let mut max_e = 0.0f64;
                        let mut m_lg = Vec::with_capacity(ref_ids.len());
                        for (i, &id) in ref_ids.iter().enumerate() {
                            let mv = logits[id as usize] as f64;
                            let rv = ref_lg[i];
                            m_lg.push(mv);
                            dot += mv * rv;
                            nr += rv * rv;
                            nm += mv * mv;
                            max_e = max_e.max((mv - rv).abs());
                        }
                        let cos = dot / (nr.sqrt() * nm.sqrt()).max(1e-12);
                        // Truncated top-20 KL(P_ref || P_magnon)
                        let rmax = ref_lg.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                        let mmax = m_lg.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                        let rsum: f64 = ref_lg.iter().map(|&v| (v - rmax).exp()).sum();
                        let msum: f64 = m_lg.iter().map(|&v| (v - mmax).exp()).sum();
                        let mut kl = 0.0f64;
                        for i in 0..ref_ids.len() {
                            let pr = ((ref_lg[i] - rmax).exp()) / rsum;
                            let pm = (((m_lg[i] - mmax).exp()) / msum).max(1e-30);
                            if pr > 1e-30 {
                                kl += pr * (pr.ln() - pm.ln());
                            }
                        }
                        (cos, max_e, kl)
                    };
                    let (cos16, err16, kl16) = cmp_top20(&r16_ids, &r16_lg);
                    let (cos44, err44, kl44) = cmp_top20(&r44_ids, &r44_lg);

                    // Live greedy generation via prefill + decode_step!
                    engine.reset_req_slot(0)?;
                    let t_pf = std::time::Instant::now();
                    let res = engine.prefill_single(0, &ids, 0, true, sampling)?;
                    let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
                    let mut gen_toks: Vec<u32> = vec![res.accepted_tokens[0] as u32];
                    let mut cur_len = ids.len() as i32;
                    let eos_ids = tok.eos_token_ids();
                    let t_dec = std::time::Instant::now();
                    for _ in 1..gen_steps {
                        let last_u32 = *gen_toks.last().unwrap();
                        if eos_ids.contains(&last_u32) { break; }
                        let dres = engine.decode_single(0, cur_len, last_u32 as i32, sampling)?;
                        cur_len += 1;
                        gen_toks.push(dres.accepted_tokens[0] as u32);
                    }
                    let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
                    let dec_toks = (gen_toks.len().saturating_sub(1)).max(1);
                    let dec_tps = dec_toks as f64 / (dec_ms / 1000.0).max(1e-6);
                    let gen_txt = tok.decode(&gen_toks, false);

                    println!(
                        "[HY4 AUDIT {pname:15}] eval={ev_ms:.1}ms | got={got_t1}({:?}) vs R16={} R44={} | \
                         vs_W4A16(cos={cos16:.6} maxE={err16:.3} kl20={kl16:.5}) | \
                         vs_W4A4(cos={cos44:.6} maxE={err44:.3} kl20={kl44:.5}) | \
                         pf={pf_ms:.1}ms dec={dec_tps:.1} tok/s | gen={gen_txt:?}",
                        tok.decode(&[got_t1 as u32], false),
                        r16_ids[0],
                        r44_ids[0],
                    );
                }
                println!(
                    "HY4 GOLDEN AUDIT SUMMARY: top1_vs_R1_W4A16={r1_w4a16_t1}/{} | top1_vs_R1_W4A4={r1_w4a4_t1}/{} | top5_vs_R1_W4A4={r1_w4a4_t5}/{}",
                    prompts.len(), prompts.len(), prompts.len()
                );
                print_tiered_kv_summary(&engine, arch);
                return Ok(());
            }
            let resolved_key = if let Some(ref rk) = ref_key {
                rk.as_str()
            } else if data.get("cases").is_some() {
                "cases"
            } else if cfg.mlp_act_quant == 3 && cfg.kv_dtype == 1 {
                "cases_w4a16_bf16kv"
            } else {
                "cases_qat_nvfp4glob_bf16swa"
            };
            let cases_obj = data[resolved_key]
                .as_object()
                .with_context(|| format!("missing golden key '{resolved_key}'"))?;
            let filter: Option<Vec<String>> = cases.map(|s| s.split(',').map(|x| x.trim().to_string()).collect());
            let case_order = ["short_hi", "math_train", "cn_quicksort", "thinking_math", "hh_verbatim", "long_4k_needle"];

            let sampling = MagnonSamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                top_k: -1,
                seed: 0,
                return_logprobs: 1,
                top_logprobs_num: 16,
                ignore_eos: 0,
            };

            let mut total_steps = 0usize;
            let mut total_top1 = 0usize;
            let mut total_top5 = 0usize;
            let mut max_lp_diff = 0.0f64;
            let mut sum_lp_diff = 0.0f64;

            for _rep in 0..repeat {
            for name in case_order {
                if let Some(ref flt) = filter {
                    if !flt.iter().any(|x| x == name) {
                        continue;
                    }
                }
                let Some(c) = cases_obj.get(name) else { continue };
                let prompt = c["prompt"].as_str().unwrap();
                let exp_text = c["text"].as_str().unwrap();
                let exp_lps_all = c["output_token_logprobs"].as_array().unwrap();
                let n_steps = if max_steps > 0 { max_steps.min(exp_lps_all.len()) } else { exp_lps_all.len() };
                let exp_lps = &exp_lps_all[..n_steps];
                let exp_tops = c["output_top_logprobs"].as_array().unwrap();
                let prompt_ids: Vec<i32> = tok.encode(prompt, true).into_iter().map(|x| x as i32).collect();

                engine.reset_req_slot(0)?;
                let t0 = std::time::Instant::now();
                let mut res = engine.prefill_single(0, &prompt_ids, 0, true, sampling)?;
                let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;

                let mut gen_ids: Vec<u32> = Vec::with_capacity(exp_lps.len());
                let mut cur_seq_len = prompt_ids.len() as i32;
                let mut case_top1 = 0usize;
                let mut case_top5 = 0usize;
                let mut case_lp_sum = 0.0f64;
                let mut case_lp_max = 0.0f64;
                let mut first_mismatch: Option<String> = None;

                let dec_t0 = std::time::Instant::now();
                for step in 0..exp_lps.len() {
                    let exp_lp = exp_lps[step][0].as_f64().unwrap();
                    let exp_id = exp_lps[step][1].as_i64().unwrap() as i32;
                    let got_id = res.accepted_tokens[0];
                    let got_lp = res.accepted_logprobs[0] as f64;
                    gen_ids.push(got_id as u32);

                    let top1_ok = got_id == exp_id;
                    let top5_ok = res.top_ids[0][..5].contains(&exp_id);
                    if top1_ok { case_top1 += 1; }
                    if top5_ok { case_top5 += 1; }

                    // Compare logprob of expected token (search top-16)
                    let mut got_exp_lp = None;
                    for k in 0..16 {
                        if res.top_ids[0][k] == exp_id {
                            got_exp_lp = Some(res.top_logprobs[0][k] as f64);
                            break;
                        }
                    }
                    let diff = match got_exp_lp {
                        Some(v) => (v - exp_lp).abs(),
                        None => (got_lp - exp_lp).abs(),
                    };
                    case_lp_sum += diff;
                    if diff > case_lp_max { case_lp_max = diff; }

                    if !top1_ok && first_mismatch.is_none() {
                        let exp_top2: Vec<(i64, f64)> = exp_tops[step].as_array().unwrap().iter().take(3)
                            .map(|x| (x[1].as_i64().unwrap(), x[0].as_f64().unwrap())).collect();
                        let got_top2: Vec<(i32, f32)> = (0..3).map(|k| (res.top_ids[0][k], res.top_logprobs[0][k])).collect();
                        first_mismatch = Some(format!(
                            "step={step}: exp=({exp_id}, lp={exp_lp:.4}) got=({got_id}, lp={got_lp:.4}) | exp_top3={exp_top2:?} got_top3={got_top2:?}"
                        ));
                    }

                    if step + 1 < exp_lps.len() {
                        let next_in = if teacher_force { exp_id } else { got_id };
                        res = engine.decode_single(0, cur_seq_len, next_in, sampling)?;
                        cur_seq_len += 1;
                    }
                }
                let dec_ms = dec_t0.elapsed().as_secs_f64() * 1000.0;
                let got_text = tok.decode(&gen_ids, true);
                let n = exp_lps.len();
                total_steps += n;
                total_top1 += case_top1;
                total_top5 += case_top5;
                sum_lp_diff += case_lp_sum;
                if case_lp_max > max_lp_diff { max_lp_diff = case_lp_max; }

                println!(
                    "[AUDIT {name}] prompt={} | steps={n} | top1={case_top1}/{n} ({:.1}%) | top5={case_top5}/{n} | mean|dlp|={:.5} max|dlp|={:.5} | pf={prefill_ms:.1}ms dec={dec_ms:.1}ms ({:.1} tok/s)",
                    prompt_ids.len(),
                    100.0 * case_top1 as f64 / n.max(1) as f64,
                    case_lp_sum / n.max(1) as f64,
                    case_lp_max,
                    (n.saturating_sub(1)) as f64 / (dec_ms / 1000.0).max(1e-6),
                );
                if let Some(mm) = first_mismatch {
                    println!("  FIRST MISMATCH: {mm}");
                }
                let eq = got_text == exp_text;
                println!("  TEXT MATCH: {eq}");
                if !eq {
                    let exp_snip: String = exp_text.chars().take(120).collect();
                    let got_snip: String = got_text.chars().take(120).collect();
                    println!("    EXP: {exp_snip:?}");
                    println!("    GOT: {got_snip:?}");
                }
            }
            }
            println!(
                "\n=== OVERALL AUDIT SUMMARY (mode={}) ===\n  Top-1: {total_top1}/{total_steps} ({:.2}%) | Top-5: {total_top5}/{total_steps} ({:.2}%) | Mean |d_logprob|={:.5} | Max |d_logprob|={:.5}",
                if teacher_force { "teacher-forced" } else { "free-running greedy" },
                100.0 * total_top1 as f64 / total_steps.max(1) as f64,
                100.0 * total_top5 as f64 / total_steps.max(1) as f64,
                sum_lp_diff / total_steps.max(1) as f64,
                max_lp_diff,
            );
            print_tiered_kv_summary(&engine, arch);
        }
        Commands::AuditDflash2 {
            model_dir,
            draft_dir,
            pack_path,
            golden,
            device_id,
            fp4_kv,
            kv_dtype,
            mlp_quant,
            ref_key,
            no_graph,
            bf16_ssm,
            max_tokens,
            cases,
            tiered_kv,
        } => {
            let tok = ModelTokenizer::from_model_dir(&model_dir)?;
            let arch = detect_model_arch(&model_dir);
            let eos_ids: Vec<i32> = tok.eos_token_ids().into_iter().map(|x| x as i32).collect();
            let mut cfg = MagnonEngineConfig::default();
            cfg.device_id = device_id;
            cfg.max_running_requests = 4;
            cfg.model_arch = match arch {
                ModelArch::Hy4Flash => 3,
                ModelArch::MuseGlimmer => 2,
                ModelArch::Qwen4 => 1,
            };
            cfg.kv_dtype = match kv_dtype.as_deref() {
                Some("bf16") => 1,
                Some("fp4") | Some("nvfp4") => 0,
                Some("nvfp4_swa_fp8") | Some("fp8_swa") => 2,
                Some("fp8") => 3,
                Some(other) => bail!("unsupported --kv-dtype: {other}"),
                None => if fp4_kv { 0 } else { 1 },
            };
            cfg.mlp_act_quant = match mlp_quant.as_str() {
                "auto" => 0,
                "dynamic" => 1,
                "static" => 2,
                "bf16" | "w4a16" => 3,
                other => bail!("unsupported --mlp-quant: {other}"),
            };
            cfg.enable_cuda_graph = if no_graph { 0 } else { 1 };
            cfg.ssm_dtype = if bf16_ssm { 0 } else { 1 };
            cfg.df11_mode = 0;
            cfg.enable_dflash2 = 1;
            tiered_kv.apply(arch, &mut cfg)?;

            let mut engine = EngineHandle::create(&cfg)?;
            let rep = load_weights(
                Some(&model_dir),
                draft_dir.as_deref(),
                pack_path.as_deref(),
                true,
                &mut engine,
                PleLoadMode::Sync,
            )?;
            if !no_graph {
                let _ = engine.warmup_graphs();
            }
            info!(
                "Loaded model with DFlash2 in {:.2}s (kv={}, mlp={mlp_quant}, graph={})",
                rep.total_ms / 1000.0,
                cfg.kv_dtype,
                !no_graph
            );

            let data: Value = serde_json::from_str(&std::fs::read_to_string(&golden)?)?;
            if arch == ModelArch::Hy4Flash && data.get("prompts").is_some() {
                let prompts = data["prompts"].as_array().context("missing prompts array")?;
                let eos_ids = tok.eos_token_ids();
                let sampling = MagnonSamplingParams {
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: -1,
                    seed: 0,
                    return_logprobs: 0,
                    top_logprobs_num: 0,
                    ignore_eos: 0,
                };
                let target_n = max_tokens.max(128);
                let mut grand_steps = 0usize;
                let mut grand_toks = 0usize;
                let mut grand_dec_s = 0.0f64;

                for item in prompts {
                    let pname = item["name"].as_str().unwrap_or("?");
                    let ids: Vec<i32> = item["token_ids"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_i64().unwrap() as i32)
                        .collect();

                    engine.reset_req_slot(0)?;
                    let t_pf = std::time::Instant::now();
                    let res0 = engine.prefill_single(0, &ids, 0, true, sampling)?;
                    let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;

                    let mut gen_ids: Vec<u32> = vec![res0.accepted_tokens[0] as u32];
                    let mut cur_len = ids.len() as i32;
                    let mut steps = 0usize;
                    let mut step_accs: Vec<usize> = Vec::new();

                    let t_dec = std::time::Instant::now();
                    while gen_ids.len() < target_n {
                        let last_u32 = *gen_ids.last().unwrap();
                        if eos_ids.contains(&last_u32) {
                            break;
                        }
                        let dres = engine.decode_single(0, cur_len, last_u32 as i32, sampling)?;
                        let n_acc = (dres.num_accepted as usize).clamp(1, 8);
                        steps += 1;
                        step_accs.push(n_acc);
                        cur_len += n_acc as i32;
                        let mut hit_eos = false;
                        for k in 0..n_acc {
                            let tid = dres.accepted_tokens[k] as u32;
                            gen_ids.push(tid);
                            if eos_ids.contains(&tid) || gen_ids.len() >= target_n {
                                hit_eos = true;
                                break;
                            }
                        }
                        if hit_eos {
                            break;
                        }
                    }
                    let dec_s = t_dec.elapsed().as_secs_f64();
                    let dec_toks = gen_ids.len().saturating_sub(1);
                    grand_steps += steps;
                    grand_toks += dec_toks;
                    grand_dec_s += dec_s;
                    let mean_al = if steps > 0 { dec_toks as f64 / steps as f64 } else { 0.0 };
                    let tps = if dec_s > 0.0 && dec_toks > 0 { dec_toks as f64 / dec_s } else { 0.0 };
                    let txt = tok.decode(&gen_ids, false);
                    let preview: String = txt.chars().take(160).collect();
                    println!(
                        "[HY4 DFLY2.1 {pname:15}] pf={pf_ms:.1}ms | steps={steps:2} toks={dec_toks:3} AL={mean_al:.2} | \
                         dec={tps:.1} tok/s ({:.2}ms/step) | accs={:?} | text={preview:?}",
                        if steps > 0 { (dec_s * 1000.0) / steps as f64 } else { 0.0 },
                        &step_accs[..step_accs.len().min(12)],
                    );
                }
                let g_al = if grand_steps > 0 { grand_toks as f64 / grand_steps as f64 } else { 0.0 };
                let g_tps = if grand_dec_s > 0.0 { grand_toks as f64 / grand_dec_s } else { 0.0 };
                println!(
                    "HY4 DFLY2.1 SUMMARY: steps={grand_steps} toks={grand_toks} mean_AL={g_al:.2} | aggregate_decode={g_tps:.1} tok/s ({:.2}ms/step)",
                    if grand_steps > 0 { (grand_dec_s * 1000.0) / grand_steps as f64 } else { 0.0 }
                );
                print_tiered_kv_summary(&engine, arch);
                return Ok(());
            }
            let resolved_key = if let Some(ref rk) = ref_key {
                rk.as_str()
            } else if data.get("cases").is_some() {
                "cases"
            } else if cfg.mlp_act_quant == 3 && cfg.kv_dtype == 1 {
                "cases_w4a16_bf16kv"
            } else {
                "cases_qat_nvfp4glob_bf16swa"
            };
            let cases_obj = data[resolved_key]
                .as_object()
                .with_context(|| format!("missing golden key '{resolved_key}'"))?;
            let filter: Option<Vec<String>> = cases.map(|s| s.split(',').map(|x| x.trim().to_string()).collect());
            let case_order = ["short_hi", "math_train", "cn_quicksort", "thinking_math", "hh_verbatim", "long_4k_needle"];

            let sampling = MagnonSamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                top_k: -1,
                seed: 0,
                return_logprobs: 0,
                top_logprobs_num: 0,
                ignore_eos: 0,
            };

            let mut grand_steps = 0usize;
            let mut grand_toks = 0usize;
            let mut grand_dec_s = 0.0f64;
            let mut exact_cases = 0usize;
            let mut total_cases = 0usize;

            for name in case_order {
                if let Some(ref flt) = filter {
                    if !flt.iter().any(|x| x == name) {
                        continue;
                    }
                }
                let Some(c) = cases_obj.get(name) else { continue };
                let prompt = c["prompt"].as_str().unwrap();
                let exp_text = c["text"].as_str().unwrap();
                let exp_lps = c["output_token_logprobs"].as_array().unwrap();
                let exp_ids: Vec<u32> = exp_lps.iter().map(|x| x[1].as_u64().unwrap() as u32).collect();
                let target_n = max_tokens.max(exp_lps.len());
                let prompt_ids: Vec<i32> = tok.encode(prompt, true).into_iter().map(|x| x as i32).collect();

                let mut prefill_sampling = sampling;
                prefill_sampling.return_logprobs = 1;
                prefill_sampling.top_logprobs_num = 5;
                engine.reset_req_slot(0)?;
                let t0 = std::time::Instant::now();
                let res0 = engine.prefill_single(0, &prompt_ids, 0, true, prefill_sampling)?;
                let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;

                let mut gen_ids: Vec<u32> = Vec::with_capacity(target_n + 16);
                let mut cur_seq_len = prompt_ids.len() as i32;
                let mut last_tok = res0.accepted_tokens[0];
                gen_ids.push(last_tok as u32);

                let mut steps = 0usize;
                let mut acc_sum = 0usize;
                let dec_t0 = std::time::Instant::now();
                while gen_ids.len() < target_n && !eos_ids.contains(&last_tok) {
                    let res = engine.decode_single(0, cur_seq_len, last_tok, sampling)?;
                    let na = res.num_accepted as usize;
                    steps += 1;
                    acc_sum += na;
                    for k in 0..na {
                        let tid = res.accepted_tokens[k];
                        gen_ids.push(tid as u32);
                        last_tok = tid;
                        if eos_ids.contains(&tid) || gen_ids.len() >= target_n {
                            break;
                        }
                    }
                    cur_seq_len += na as i32;
                }
                let dec_s = dec_t0.elapsed().as_secs_f64();
                let cmp_n = gen_ids.len().min(exp_ids.len());
                let eq = gen_ids[..cmp_n] == exp_ids[..cmp_n];
                total_cases += 1;
                if eq { exact_cases += 1; }
                grand_steps += steps;
                grand_toks += acc_sum;
                grand_dec_s += dec_s;

                let al = if steps > 0 { acc_sum as f64 / steps as f64 } else { 0.0 };
                let tps = if dec_s > 0.0 { acc_sum as f64 / dec_s } else { 0.0 };
                println!(
                    "[DFLASH2 {name}] prompt={} | gen={} | steps={steps} | al={al:.2} | pf={prefill_ms:.1}ms dec={:.1}ms ({tps:.1} tok/s) | GOLDEN_ID_MATCH={eq}",
                    prompt_ids.len(),
                    gen_ids.len(),
                    dec_s * 1000.0,
                );
                if !eq {
                    let first_diff = gen_ids.iter().zip(exp_ids.iter()).position(|(a, b)| a != b);
                    let got_text = tok.decode(&gen_ids[..cmp_n], false);
                    let exp_snip: String = exp_text.chars().take(120).collect();
                    let got_snip: String = got_text.chars().take(120).collect();
                    let p0_top3: Vec<(i32, f32)> = (0..3).map(|k| (res0.top_ids[0][k], res0.top_logprobs[0][k])).collect();
                    println!("  FIRST DIFF AT STEP {:?} (step0_top3={p0_top3:?}):\n    EXP={exp_snip:?}\n    GOT={got_snip:?}", first_diff);
                }
            }
            println!(
                "\n=== DFLASH2 SUMMARY ===\n  Exact golden matches: {exact_cases}/{total_cases} | Overall al={:.2} ({grand_toks} toks / {grand_steps} steps) | Avg Decode={:.1} tok/s",
                if grand_steps > 0 { grand_toks as f64 / grand_steps as f64 } else { 0.0 },
                if grand_dec_s > 0.0 { grand_toks as f64 / grand_dec_s } else { 0.0 },
            );
        }
        Commands::AuditVision {
            model_dir,
            draft_dir,
            pack_path,
            golden,
            device_id,
            dflash2,
            patches_in,
            embeds_out,
            grid,
            iters,
        } => {
            let arch = detect_model_arch(&model_dir);
            if arch == ModelArch::Hy4Flash {
                let mut cfg = MagnonEngineConfig::default();
                cfg.device_id = device_id;
                cfg.max_running_requests = 4;
                cfg.model_arch = magnon_ffi::MagnonModelArch::Hy4Flash as i32;
                cfg.kv_dtype = 1;
                cfg.enable_dflash2 = if dflash2 { 1 } else { 0 };
                cfg.enable_vision = 1;

                let mut engine = EngineHandle::create(&cfg)?;
                let rep = load_weights(
                    Some(&model_dir),
                    draft_dir.as_deref(),
                    pack_path.as_deref(),
                    dflash2,
                    &mut engine,
                    PleLoadMode::Skip, // Skip 118GB CPU Engram when auditing ViT standalone!
                )?;
                info!("Loaded Hy4 Vision Tower in {:.2}s", rep.total_ms / 1000.0);

                let parts: Vec<usize> = grid
                    .split(',')
                    .map(|s| s.trim().parse::<usize>().context("invalid --grid (expected T,H,W)"))
                    .collect::<Result<Vec<_>>>()?;
                if parts.len() != 3 {
                    bail!("--grid must be T,H,W (e.g. 1,64,64)");
                }
                let (gt, gh, gw) = (parts[0], parts[1], parts[2]);
                let num_patches = gt * gh * gw;
                let patches_bf16: Vec<u16> = if let Some(ref ppath) = patches_in {
                    let raw = std::fs::read(ppath)?;
                    if raw.len() != num_patches * 768 * 2 {
                        bail!(
                            "patches_in byte size {} != expected {} (T={} H={} W={})",
                            raw.len(),
                            num_patches * 768 * 2,
                            gt, gh, gw
                        );
                    }
                    raw.chunks_exact(2)
                        .map(|c| u16::from_le_bytes([c[0], c[1]]))
                        .collect()
                } else {
                    // Deterministic synthetic 2D gradient RGB image resized to (gh*16, gw*16)
                    let h = (gh * 16) as u32;
                    let w = (gw * 16) as u32;
                    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
                    for y in 0..h {
                        for x in 0..w {
                            rgb.push(((x * 255) / w.max(1)) as u8);
                            rgb.push(((y * 255) / h.max(1)) as u8);
                            rgb.push((((x + y) * 127) / (w + h).max(1)) as u8);
                        }
                    }
                    let prep = magnon_vision::preprocess_hy4_rgb_raw(w, h, rgb)?;
                    let mut out = Vec::with_capacity(num_patches * 768);
                    for _ in 0..gt {
                        out.extend_from_slice(&prep.patches_bf16);
                    }
                    out
                };

                // Warmup 1 call (builds cuBLASLt plans)
                let (mut embeds, mut out_n) =
                    engine.encode_vision(&patches_bf16, num_patches, gt, gh, gw)?;
                let n_iters = iters.max(1);
                let t0 = std::time::Instant::now();
                for _ in 0..n_iters {
                    let r = engine.encode_vision(&patches_bf16, num_patches, gt, gh, gw)?;
                    embeds = r.0;
                    out_n = r.1;
                }
                let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / (n_iters as f64);
                println!(
                    "[HY4 AUDIT VISION] grid=({gt},{gh},{gw}) patches={num_patches} -> out_tokens={out_n} (len={}) | avg={avg_ms:.3} ms ({:.1} img/s, iters={n_iters})",
                    embeds.len(),
                    1000.0 / avg_ms.max(1e-6),
                );
                if let Some(ref opath) = embeds_out {
                    let mut bytes = Vec::with_capacity(embeds.len() * 2);
                    for &u in &embeds {
                        bytes.extend_from_slice(&u.to_le_bytes());
                    }
                    std::fs::write(opath, &bytes)?;
                    println!("Wrote {} BF16 elements ({} bytes) to {}", embeds.len(), bytes.len(), opath.display());
                }
                return Ok(());
            }

            let golden = golden.context("--golden is required for Qwen4 audit-vision")?;
            let tok = Qwen4Tokenizer::from_model_dir(&model_dir)?;
            let mut cfg = MagnonEngineConfig::default();
            cfg.device_id = device_id;
            cfg.max_running_requests = 4;
            cfg.kv_dtype = 1; // BF16 KV
            cfg.ssm_dtype = 1; // FP32 SSM
            cfg.df11_mode = 0;
            cfg.enable_dflash2 = if dflash2 { 1 } else { 0 };
            cfg.enable_vision = 1;

            let mut engine = EngineHandle::create(&cfg)?;
            let rep = load_weights(
                Some(&model_dir),
                draft_dir.as_deref(),
                pack_path.as_deref(),
                dflash2,
                &mut engine,
                PleLoadMode::Sync,
            )?;
            info!("Loaded pack with Vision in {:.2}s", rep.total_ms / 1000.0);

            // Build exact 256x256 left-red / right-blue image matching golden_bf16_ref.json
            let (w, h) = (256u32, 256u32);
            let mut rgb = Vec::with_capacity((w * h * 3) as usize);
            for _y in 0..h {
                for x in 0..w {
                    if x < w / 2 {
                        rgb.extend_from_slice(&[255, 0, 0]);
                    } else {
                        rgb.extend_from_slice(&[0, 0, 255]);
                    }
                }
            }
            let t_pre = std::time::Instant::now();
            let prep = magnon_vision::preprocess_rgb_raw(w, h, rgb)?;
            let (vis_embeds, num_vis) = engine.encode_vision(
                &prep.patches_bf16,
                prep.num_patches,
                prep.grid_t,
                prep.grid_h,
                prep.grid_w,
            )?;
            let vis_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

            let msgs = vec![ChatMessage {
                role: "user".to_string(),
                content: Some(serde_json::json!([
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,"}},
                    {"type": "text", "text": "What two colors are on the left and right halves? Reply briefly."}
                ])),
                reasoning_content: None,
                reasoning: None,
                tool_calls: None,
                tool_call_id: None,
                id: None,
                name: None,
            }];
            let opts = ChatTemplateOptions {
                add_generation_prompt: true,
                enable_thinking: Some(false),
                reasoning_effort: None,
                preserve_thinking: Some(true),
            };
            let (raw_ids, _) = render_chat_tokens(&tok, &msgs, None, &opts)?;
            let mut exp_ids: Vec<u32> = Vec::with_capacity(raw_ids.len() + num_vis);
            for &id in &raw_ids {
                if id == 248056 {
                    for _ in 0..num_vis {
                        exp_ids.push(248056);
                    }
                } else {
                    exp_ids.push(id);
                }
            }
            let pos_3d = magnon_vision::build_mrope_positions(
                &exp_ids,
                248056,
                &[(prep.grid_t, prep.grid_h / 2, prep.grid_w / 2)],
            );
            let prompt_i32: Vec<i32> = exp_ids.iter().map(|&x| x as i32).collect();

            let sampling = MagnonSamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                top_k: -1,
                seed: 0,
                return_logprobs: if dflash2 { 0 } else { 1 },
                top_logprobs_num: if dflash2 { 0 } else { 5 },
                ignore_eos: 0,
            };

            engine.reset_req_slot(0)?;
            let t_pf = std::time::Instant::now();
            let mut res = engine.prefill_single_mm(
                0,
                &prompt_i32,
                Some(&pos_3d),
                Some(&vis_embeds),
                num_vis,
                0,
                true,
                sampling,
            )?;
            let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;

            let mut gen_ids: Vec<u32> = Vec::new();
            let mut gen_lps: Vec<f32> = Vec::new();
            let mut seq_len = prompt_i32.len() as i32;
            let mut last_tok = res.accepted_tokens[0];
            gen_ids.push(last_tok as u32);
            gen_lps.push(res.accepted_logprobs[0]);

            while gen_ids.len() < 32 && last_tok != 248044 && last_tok != 248046 {
                res = engine.decode_single(0, seq_len, last_tok, sampling)?;
                let na = res.num_accepted as usize;
                for k in 0..na {
                    let tid = res.accepted_tokens[k];
                    gen_ids.push(tid as u32);
                    gen_lps.push(res.accepted_logprobs[k]);
                    last_tok = tid;
                    if tid == 248044 || tid == 248046 || gen_ids.len() >= 32 {
                        break;
                    }
                }
                seq_len += na as i32;
            }
            let got_text = tok.decode(&gen_ids, true);

            let data: Value = serde_json::from_str(&std::fs::read_to_string(&golden)?)?;
            let exp_text = data["vision"]["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("");
            let exp_ptok = data["vision"]["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
            println!(
                "[AUDIT VISION] prompt_tokens={} (golden={exp_ptok}) | vis_tokens={num_vis} | ViT={vis_ms:.1}ms pf={pf_ms:.1}ms\n  EXP: {exp_text:?}\n  GOT: {got_text:?}\n  EXACT MATCH: {}",
                prompt_i32.len(),
                got_text == exp_text
            );
            if !dflash2 {
                if let Some(arr) = data["vision"]["choices"][0]["logprobs"]["content"].as_array() {
                    for (i, item) in arr.iter().enumerate() {
                        let etok = item["token"].as_str().unwrap_or("");
                        let elp = item["logprob"].as_f64().unwrap_or(0.0);
                        let glp = gen_lps.get(i).copied().unwrap_or(0.0);
                        println!("  step {i}: golden=({etok:?}, lp={elp:.4}) got_lp={glp:.4} |dlp|={:.5}", (glp as f64 - elp).abs());
                    }
                }
            }
        }
        Commands::Serve {
            model_dir,
            draft_dir,
            pack_path,
            host,
            port,
            served_model_name,
            device_id,
            max_running_requests,
            max_mamba_cache_size,
            kv_dtype,
            ssm_dtype,
            no_dflash2,
            no_suffix,
            no_auto_bypass,
            no_vision,
            hicache_host_gb,
            tiered_kv,
            kv_nvme_dir,
            kv_nvme_gb,
        } => {
            let t0 = std::time::Instant::now();
            let arch = detect_model_arch(&model_dir);
            let tok = std::sync::Arc::new(ModelTokenizer::from_model_dir(&model_dir)?);
            let mut cfg = MagnonEngineConfig::default();
            cfg.device_id = device_id;
            cfg.model_arch = match arch {
                ModelArch::Qwen4 => magnon_ffi::MagnonModelArch::Qwen435BNvfp4 as i32,
                ModelArch::MuseGlimmer => magnon_ffi::MagnonModelArch::MuseGlimmer30B as i32,
                ModelArch::Hy4Flash => magnon_ffi::MagnonModelArch::Hy4Flash as i32,
            };
            cfg.max_running_requests = max_running_requests.clamp(1, 64);
            cfg.max_mamba_cache_size = if arch == ModelArch::Hy4Flash {
                max_mamba_cache_size.max(cfg.max_running_requests).min(40)
            } else {
                max_mamba_cache_size.max(cfg.max_running_requests)
            };
            cfg.kv_dtype = if kv_dtype.eq_ignore_ascii_case("bf16") {
                1
            } else if kv_dtype.eq_ignore_ascii_case("nvfp4_swa_fp8") || kv_dtype.eq_ignore_ascii_case("fp8_swa") {
                2
            } else if kv_dtype.eq_ignore_ascii_case("fp8") {
                3
            } else if kv_dtype.eq_ignore_ascii_case("auto") {
                match arch {
                    ModelArch::Hy4Flash => 1,    // Pure BF16 MLA KV (~422K tokens, matches kv_scale_policy=forbidden & DFly2.1!)
                    ModelArch::MuseGlimmer => 2, // Proven optimal Blackwell recipe: NVFP4 Global + FP8-E4M3 SWA!
                    ModelArch::Qwen4 => 0,
                }
            } else {
                0
            };
            cfg.ssm_dtype = if ssm_dtype.eq_ignore_ascii_case("fp32") { 1 } else { 0 };
            cfg.enable_dflash2 = if no_dflash2 { 0 } else { 1 };
            cfg.enable_suffix_draft = if no_suffix { 0 } else { 1 };
            cfg.enable_auto_bypass = if no_auto_bypass { 0 } else { 1 };
            cfg.enable_vision = if no_vision { 0 } else { 1 };
            tiered_kv.apply(arch, &mut cfg)?;

            let mut engine = EngineHandle::create(&cfg)?;
            load_weights(
                Some(&model_dir),
                draft_dir.as_deref(),
                pack_path.as_deref(),
                !no_dflash2,
                &mut engine,
                PleLoadMode::Sync,
            )?;
            engine.warmup_graphs()?;

            let st = engine.get_stats()?;

            // Resolve L2 Host RAM HiCache budget (disabled when Tiered Sparse KV owns Host L2!)
            let eff_hc_gb = std::env::var("MAGNON_HICACHE_HOST_GB")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(hicache_host_gb);
            cfg.host_hicache_bytes = if cfg.kv_arch != 0 {
                0
            } else if eff_hc_gb >= 0.0 {
                (eff_hc_gb * (1024.0 * 1024.0 * 1024.0)) as u64
            } else {
                // Auto-size from host total RAM minus resident Host PLE/Engram & 22 GiB OS headroom, capped at 16 GiB
                let total_ram_kb = std::fs::read_to_string("/proc/meminfo")
                    .ok()
                    .and_then(|s| {
                        s.lines()
                            .find(|l| l.starts_with("MemTotal:"))
                            .and_then(|l| l.split_whitespace().nth(1))
                            .and_then(|v| v.parse::<u64>().ok())
                    })
                    .unwrap_or(0);
                let total_gb = total_ram_kb as f64 / (1024.0 * 1024.0);
                let resident_host_gb = st.host_ple_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                let auto_gb = ((total_gb - resident_host_gb - 22.0).floor()).clamp(0.0, 16.0);
                if auto_gb >= 1.0 {
                    (auto_gb * (1024.0 * 1024.0 * 1024.0)) as u64
                } else {
                    0
                }
            };

            // Resolve optional L3 NVMe Cold KV Store (S5)
            let eff_nvme_dir = kv_nvme_dir.or_else(|| {
                std::env::var("MAGNON_KV_NVME_DIR")
                    .ok()
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from)
            });
            let eff_nvme_gb = std::env::var("MAGNON_KV_NVME_GB")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(kv_nvme_gb);
            let nvme_cfg = if let Some(dir) = eff_nvme_dir {
                let qgb = if eff_nvme_gb > 0.0 { eff_nvme_gb } else { 64.0 };
                // FNV-1a model fingerprint from model_arch + vocab_size + kv_dtype + model_dir filename
                let mut fp: u64 = 0xcbf29ce484222325;
                for b in format!(
                    "{}:{}:{}:{}",
                    cfg.model_arch,
                    tok.vocab_size(),
                    cfg.kv_dtype,
                    model_dir.file_name().and_then(|s| s.to_str()).unwrap_or("model")
                )
                .as_bytes()
                {
                    fp ^= *b as u64;
                    fp = fp.wrapping_mul(0x100000001b3);
                }
                Some(magnon_scheduler::NvmeSchedulerConfig {
                    dir,
                    quota_bytes: (qgb * (1024.0 * 1024.0 * 1024.0)) as u64,
                    model_fingerprint: fp,
                })
            } else {
                None
            };

            let kv_label = match cfg.kv_dtype {
                0 => "FP4_BLOCK16",
                1 => "BF16",
                2 => "NVFP4_SWA_FP8",
                _ => "FP8",
            };
            info!(
                "Magnon Engine ready in {:.2}s (kv={}, kv_arch={}, kv_evict={}, kv_prefetch={}, max_kv_tokens={}, ssm={}, dflash2={}, suffix={}, vision={}, hicache_host={:.1}GiB, nvme_l3={:.1}GiB)",
                t0.elapsed().as_secs_f64(),
                kv_label,
                cfg.kv_arch,
                cfg.kv_evict_policy,
                cfg.kv_enable_prefetch,
                st.max_kv_tokens,
                if cfg.ssm_dtype == 1 { "FP32" } else { "BF16-ReplaySSM" },
                cfg.enable_dflash2,
                cfg.enable_suffix_draft,
                cfg.enable_vision,
                cfg.host_hicache_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                nvme_cfg.as_ref().map_or(0.0, |c| c.quota_bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
            );
            let default_sampling = magnon_server::DefaultSampling::from_model_dir(&model_dir);
            info!(
                "Default sampling (generation_config.json): temperature={}, top_p={}, top_k={}",
                default_sampling.temperature, default_sampling.top_p, default_sampling.top_k
            );
            let resolved_model_name = served_model_name.unwrap_or_else(|| match arch {
                ModelArch::Hy4Flash => "Hy4.1-flash-NVFP4".to_string(),
                ModelArch::MuseGlimmer => "Muse-Glimmer-1.5-30B-NVFP4".to_string(),
                ModelArch::Qwen4 => "Qwen4-35B-A3B-NVFP4".to_string(),
            });
            let scheduler = magnon_scheduler::SchedulerHandle::spawn_with_nvme(engine, cfg, nvme_cfg)?;
            let sched_shutdown = scheduler.clone();
            let state = std::sync::Arc::new(magnon_server::ServerState {
                served_model_name: resolved_model_name,
                tokenizer: tok,
                scheduler,
                default_sampling,
                ready: std::sync::atomic::AtomicBool::new(true),
            });
            let res = magnon_server::serve_http(&host, port, state).await;
            sched_shutdown.shutdown();
            res?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod kv_tests {
    use super::*;

    fn config(arch: ModelArch, args: &[&str]) -> MagnonEngineConfig {
        let cli = Cli::try_parse_from(
            ["magnon", "serve", "--model-dir", "."]
                .into_iter()
                .chain(args.iter().copied()),
        )
        .unwrap();
        let Commands::Serve { tiered_kv, .. } = cli.cmd else {
            unreachable!()
        };
        let mut cfg = MagnonEngineConfig::default();
        tiered_kv.apply_flags(arch, &mut cfg).unwrap();
        cfg
    }

    #[test]
    fn hy4_defaults_to_uva_comp_lru_16_gib() {
        let cfg = config(ModelArch::Hy4Flash, &[]);
        assert_eq!(cfg.kv_arch, 3);
        assert_eq!(cfg.kv_evict_policy, 0);
        assert_eq!(cfg.kv_host_budget_bytes, 16 << 30);
    }

    #[test]
    fn explicit_kv_settings_override_hy4_defaults() {
        let cfg = config(
            ModelArch::Hy4Flash,
            &[
                "--kv-arch",
                "dma_comp",
                "--kv-evict",
                "fair_quota",
                "--kv-host-gb",
                "32",
            ],
        );
        assert_eq!(cfg.kv_arch, 4);
        assert_eq!(cfg.kv_evict_policy, 2);
        assert_eq!(cfg.kv_host_budget_bytes, 32 << 30);
        let auto = config(
            ModelArch::Hy4Flash,
            &["--kv-arch", "auto", "--kv-host-gb", "0"],
        );
        assert_eq!(auto.kv_host_budget_bytes, 0);
        assert_eq!(
            config(ModelArch::Hy4Flash, &["--kv-host-gb", "0"]).kv_host_budget_bytes,
            0
        );
        let full_gpu = config(ModelArch::Hy4Flash, &["--kv-arch", "full_gpu"]);
        assert_eq!(full_gpu.kv_arch, 0);
        assert_eq!(full_gpu.kv_host_budget_bytes, 0);
    }

    #[test]
    fn other_models_keep_full_gpu_and_auto_budget() {
        for arch in [ModelArch::Qwen4, ModelArch::MuseGlimmer] {
            let cfg = config(arch, &[]);
            assert_eq!(cfg.kv_arch, 0);
            assert_eq!(cfg.kv_host_budget_bytes, 0);
            let tiered = config(arch, &["--kv-arch", "uva_comp"]);
            assert_eq!(tiered.kv_arch, 3);
            assert_eq!(tiered.kv_host_budget_bytes, 0);
        }
    }
}
