//! Continuous Batching Scheduler + Paged Radix Prefix Cache
//! (L1 GPU Hot Pool + L2 Host RAM Tiered KV / HiCache + L3 NVMe Cold Store).

pub mod nvme_store;

use anyhow::Result;
use magnon_ffi::{
    EngineHandle, MagnonDecodeReq, MagnonEngineConfig, MagnonPrefillReq, MagnonSamplingParams,
    MagnonStepResult, MagnonTieredKvStats,
};
use nvme_store::{AlignedBuf, NVME_HEADER_BYTES, NvmeCacheConfig, NvmeKvStore, NvmeSegmentInfo};
use rustc_hash::FxHashMap;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::time::Instant;
use tokio::sync::{mpsc, oneshot};
use tracing::{error, info, warn};

pub const KV_PAGE_SIZE: usize = 4;
pub const MAX_KV_PAGE_SIZE: usize = 16;
pub const MAX_MODEL_LEN: usize = 1_048_576;
pub const QWEN4_EOS_IM_END: u32 = 248044;
pub const QWEN4_EOS_ENDOFTEXT: u32 = 248046;
pub const MUSE_EOS_END_OF_TEXT: u32 = 200001;
pub const MUSE_EOS_EOT: u32 = 200008;
pub const HY4_EOS_END: u32 = 120025;
const HY4_THINK_BEGIN: i32 = 120029;
const HY4_THINK_END: i32 = 120030;

/// Model-agnostic runtime specification queried from the loaded C++ `IModelRuntime`.
#[derive(Debug, Clone)]
pub struct ModelRuntimeSpec {
    pub kv_page_size: usize,
    pub max_spec_tokens: usize,
    pub eos_token_ids: Vec<u32>,
    pub image_pad_id: u32,
    pub video_pad_id: u32,
    pub vision_hidden_size: usize,
}

impl Default for ModelRuntimeSpec {
    fn default() -> Self {
        Self {
            kv_page_size: KV_PAGE_SIZE,
            max_spec_tokens: 8,
            eos_token_ids: vec![QWEN4_EOS_IM_END, QWEN4_EOS_ENDOFTEXT],
            image_pad_id: 248056,
            video_pad_id: u32::MAX,
            vision_hidden_size: 2048,
        }
    }
}

impl ModelRuntimeSpec {
    #[inline]
    pub fn is_vision_pad(&self, id: u32) -> bool {
        id == self.image_pad_id || id == self.video_pad_id
    }

    pub fn from_c_spec(c: magnon_ffi::MagnonModelSpec) -> Self {
        if c.model_arch == magnon_ffi::MagnonModelArch::Hy4Flash as i32 {
            Self {
                kv_page_size: (c.kv_page_size.clamp(4, MAX_KV_PAGE_SIZE as i32)) as usize,
                max_spec_tokens: (c.max_spec_tokens.clamp(1, magnon_ffi::MAGNON_MAX_SPEC_TOKENS as i32)) as usize,
                eos_token_ids: vec![HY4_EOS_END],
                image_pad_id: 120_120,
                video_pad_id: 120_124,
                vision_hidden_size: c.vision_hidden_size.max(1) as usize,
            }
        } else if c.model_arch == magnon_ffi::MagnonModelArch::MuseGlimmer30B as i32 {
            Self {
                kv_page_size: (c.kv_page_size.clamp(4, MAX_KV_PAGE_SIZE as i32)) as usize,
                max_spec_tokens: (c.max_spec_tokens.clamp(1, magnon_ffi::MAGNON_MAX_SPEC_TOKENS as i32)) as usize,
                eos_token_ids: vec![MUSE_EOS_END_OF_TEXT, MUSE_EOS_EOT],
                image_pad_id: 200_092,
                video_pad_id: u32::MAX,
                vision_hidden_size: c.vision_hidden_size.max(1) as usize,
            }
        } else {
            Self {
                kv_page_size: (c.kv_page_size.clamp(4, MAX_KV_PAGE_SIZE as i32)) as usize,
                max_spec_tokens: (c.max_spec_tokens.clamp(1, magnon_ffi::MAGNON_MAX_SPEC_TOKENS as i32)) as usize,
                eos_token_ids: vec![QWEN4_EOS_IM_END, QWEN4_EOS_ENDOFTEXT],
                image_pad_id: 248_056,
                video_pad_id: u32::MAX,
                vision_hidden_size: c.vision_hidden_size.max(1) as usize,
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    Aborted,
}

impl FinishReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::Aborted => "abort",
        }
    }
}

#[derive(Debug, Clone)]
pub struct VisionImageInput {
    pub image_hash: u64,
    pub patches_bf16: Arc<Vec<u16>>,
    pub num_patches: usize,
    pub num_merged_tokens: usize,
    pub grid_t: usize,
    pub grid_h: usize,
    pub grid_w: usize,
}

#[derive(Debug, Clone)]
pub struct GenerationRequest {
    pub req_id: String,
    pub prompt_tokens: Vec<u32>,
    /// Optional collision-free Radix keys (used for multimodal sequences where IMAGE_PAD tokens
    /// carry image-hash-derived synthetic keys while `prompt_tokens` retains real token IDs).
    pub radix_keys: Option<Vec<u32>>,
    pub positions_3d: Option<Vec<i32>>,
    pub vision_images: Vec<VisionImageInput>,
    pub max_tokens: usize,
    pub sampling: MagnonSamplingParams,
    pub stop_token_ids: Vec<u32>,
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    Token {
        token_id: u32,
        logprob: f32,
        top_logprobs: Option<Vec<(u32, f32)>>,
    },
    Done {
        finish_reason: FinishReason,
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
    },
    Error(String),
}

enum SchedulerCmd {
    Submit {
        req: GenerationRequest,
        tx: mpsc::UnboundedSender<StreamEvent>,
    },
    FlushCache {
        reply: oneshot::Sender<usize>,
    },
    Shutdown,
}

/// Lock-free atomic metrics exported at `/metrics` in SGLang-compatible Prometheus format.
#[derive(Default)]
pub struct SchedulerMetrics {
    pub running_reqs: AtomicI64,
    pub waiting_reqs: AtomicI64,
    pub used_kv_pages: AtomicI64,
    pub total_kv_pages: AtomicI64,
    pub total_prompt_tokens: AtomicU64,
    pub total_cached_tokens: AtomicU64,
    pub total_generation_tokens: AtomicU64,
    pub total_verify_steps: AtomicU64,
    pub total_accepted_tokens: AtomicU64,
    pub total_suffix_skips: AtomicU64,
    pub total_bypass_steps: AtomicU64,
    /// EMA accept length scaled by 1000 (stored as u64 for atomic access)
    pub ema_accept_len_x1000: AtomicU64,
    // L2 Host RAM HiCache metrics
    pub l2_kv_pages_total: AtomicI64,
    pub l2_kv_pages_used: AtomicI64,
    pub l2_mamba_slots_total: AtomicI64,
    pub l2_mamba_slots_used: AtomicI64,
    pub hicache_offloads_total: AtomicU64,
    pub hicache_restores_total: AtomicU64,
    pub hicache_offloaded_pages_total: AtomicU64,
    pub hicache_restored_pages_total: AtomicU64,
    pub kv_page_size: AtomicI64,
    pub max_spec_tokens: AtomicI64,
    // Tiered Sparse KV Cache telemetry (S1-S4)
    pub tiered_kv_arch: AtomicI64,
    pub tiered_evict_policy: AtomicI64,
    pub tiered_prefetch_enabled: AtomicI64,
    pub tiered_gpu_hot_groups_per_layer: AtomicI64,
    pub tiered_max_single_req_tokens: AtomicI64,
    pub tiered_logical_tokens_cap: AtomicI64,
    pub tiered_gpu_index_bytes: AtomicU64,
    pub tiered_gpu_dir_bytes: AtomicU64,
    pub tiered_gpu_hot_bytes: AtomicU64,
    pub tiered_host_kv_bytes: AtomicU64,
    pub tiered_host_pinned_bytes: AtomicU64,
    pub tiered_hot_hits: AtomicU64,
    pub tiered_hot_misses: AtomicU64,
    pub tiered_hot_evictions: AtomicU64,
    pub tiered_hot_overflows: AtomicU64,
    pub tiered_pcie_h2d_bytes: AtomicU64,
    pub tiered_pcie_d2h_bytes: AtomicU64,
    pub tiered_comp_encoded_groups: AtomicU64,
    pub tiered_comp_raw_fallbacks: AtomicU64,
    pub tiered_comp_encoded_bytes: AtomicU64,
    pub tiered_exp4_raw_unit_bytes: AtomicU64,
    pub tiered_prefetch_issued: AtomicU64,
    pub tiered_prefetch_hits: AtomicU64,
    // L3 NVMe Cold Store telemetry (S5)
    pub nvme_bytes_used: AtomicU64,
    pub nvme_quota_bytes: AtomicU64,
    pub nvme_offloads_total: AtomicU64,
    pub nvme_restores_total: AtomicU64,
    pub nvme_offloaded_pages_total: AtomicU64,
    pub nvme_restored_pages_total: AtomicU64,
    pub nvme_read_bytes_total: AtomicU64,
    pub nvme_write_bytes_total: AtomicU64,
    pub nvme_paused_sessions_total: AtomicU64,
}

impl SchedulerMetrics {
    pub fn update_tiered_stats(&self, s: &MagnonTieredKvStats) {
        self.tiered_kv_arch.store(s.kv_arch as i64, Ordering::Relaxed);
        self.tiered_evict_policy.store(s.evict_policy as i64, Ordering::Relaxed);
        self.tiered_prefetch_enabled.store(s.prefetch_enabled as i64, Ordering::Relaxed);
        self.tiered_gpu_hot_groups_per_layer.store(s.gpu_hot_groups_per_layer as i64, Ordering::Relaxed);
        self.tiered_max_single_req_tokens.store(s.max_single_req_tokens, Ordering::Relaxed);
        self.tiered_logical_tokens_cap.store(s.logical_kv_tokens_capacity, Ordering::Relaxed);
        self.tiered_gpu_index_bytes.store(s.gpu_index_bytes, Ordering::Relaxed);
        self.tiered_gpu_dir_bytes.store(s.gpu_dir_bytes, Ordering::Relaxed);
        self.tiered_gpu_hot_bytes.store(s.gpu_hot_kv_bytes, Ordering::Relaxed);
        self.tiered_host_kv_bytes.store(s.host_kv_bytes, Ordering::Relaxed);
        self.tiered_host_pinned_bytes.store(s.host_kv_pinned_bytes, Ordering::Relaxed);
        self.tiered_hot_hits.store(s.hot_hits, Ordering::Relaxed);
        self.tiered_hot_misses.store(s.hot_misses, Ordering::Relaxed);
        self.tiered_hot_evictions.store(s.hot_evictions, Ordering::Relaxed);
        self.tiered_hot_overflows.store(s.hot_overflows, Ordering::Relaxed);
        self.tiered_pcie_h2d_bytes.store(s.pcie_h2d_bytes, Ordering::Relaxed);
        self.tiered_pcie_d2h_bytes.store(s.pcie_d2h_bytes, Ordering::Relaxed);
        self.tiered_comp_encoded_groups.store(s.comp_encoded_groups, Ordering::Relaxed);
        self.tiered_comp_raw_fallbacks.store(s.comp_raw_fallbacks, Ordering::Relaxed);
        self.tiered_comp_encoded_bytes.store(s.comp_encoded_bytes, Ordering::Relaxed);
        self.tiered_prefetch_issued.store(s.prefetch_issued, Ordering::Relaxed);
        self.tiered_prefetch_hits.store(s.prefetch_hits, Ordering::Relaxed);
    }

    pub fn spec_accept_length(&self) -> f64 {
        let ema = self.ema_accept_len_x1000.load(Ordering::Relaxed);
        if ema > 0 {
            ema as f64 / 1000.0
        } else {
            let steps = self.total_verify_steps.load(Ordering::Relaxed);
            let acc = self.total_accepted_tokens.load(Ordering::Relaxed);
            if steps > 0 { acc as f64 / steps as f64 } else { 0.0 }
        }
    }

    pub fn spec_accept_rate(&self) -> f64 {
        let al = self.spec_accept_length();
        let denom = (self.max_spec_tokens.load(Ordering::Relaxed).max(2) - 1) as f64;
        if al > 1.0 { ((al - 1.0) / denom).clamp(0.0, 1.0) } else { 0.0 }
    }

    pub fn format_prometheus(&self) -> String {
        let al = self.spec_accept_length();
        let ar = self.spec_accept_rate();
        let gen_toks = self.total_generation_tokens.load(Ordering::Relaxed);
        let vsteps = self.total_verify_steps.load(Ordering::Relaxed);
        let acctoks = self.total_accepted_tokens.load(Ordering::Relaxed);
        let running = self.running_reqs.load(Ordering::Relaxed);
        let waiting = self.waiting_reqs.load(Ordering::Relaxed);
        let used_p = self.used_kv_pages.load(Ordering::Relaxed);
        let tot_p = self.total_kv_pages.load(Ordering::Relaxed).max(1);
        let usage = used_p as f64 / tot_p as f64;
        let pt = self.total_prompt_tokens.load(Ordering::Relaxed);
        let ct = self.total_cached_tokens.load(Ordering::Relaxed);
        let hit_rate = if pt > 0 { ct as f64 / pt as f64 } else { 0.0 };
        let suf_skips = self.total_suffix_skips.load(Ordering::Relaxed);
        let byp = self.total_bypass_steps.load(Ordering::Relaxed);
        let ps = self.kv_page_size.load(Ordering::Relaxed).max(1);
        let l1_tok_cap = tot_p * ps;
        let l1_tok_used = used_p * ps;
        let l2_p_tot = self.l2_kv_pages_total.load(Ordering::Relaxed);
        let l2_p_used = self.l2_kv_pages_used.load(Ordering::Relaxed);
        let l2_tok_cap = l2_p_tot * ps;
        let l2_tok_used = l2_p_used * ps;
        let l2_m_tot = self.l2_mamba_slots_total.load(Ordering::Relaxed);
        let l2_m_used = self.l2_mamba_slots_used.load(Ordering::Relaxed);
        let hc_off = self.hicache_offloads_total.load(Ordering::Relaxed);
        let hc_res = self.hicache_restores_total.load(Ordering::Relaxed);
        let hc_off_p = self.hicache_offloaded_pages_total.load(Ordering::Relaxed);
        let hc_res_p = self.hicache_restored_pages_total.load(Ordering::Relaxed);

        let t_arch = self.tiered_kv_arch.load(Ordering::Relaxed);
        let t_evict = self.tiered_evict_policy.load(Ordering::Relaxed);
        let t_pref = self.tiered_prefetch_enabled.load(Ordering::Relaxed);
        let t_hot_g = self.tiered_gpu_hot_groups_per_layer.load(Ordering::Relaxed);
        let t_max_req = self.tiered_max_single_req_tokens.load(Ordering::Relaxed);
        let t_log_cap = self.tiered_logical_tokens_cap.load(Ordering::Relaxed);
        let t_gidx = self.tiered_gpu_index_bytes.load(Ordering::Relaxed);
        let t_gdir = self.tiered_gpu_dir_bytes.load(Ordering::Relaxed);
        let t_ghot = self.tiered_gpu_hot_bytes.load(Ordering::Relaxed);
        let t_host = self.tiered_host_kv_bytes.load(Ordering::Relaxed);
        let t_hpin = self.tiered_host_pinned_bytes.load(Ordering::Relaxed);
        let t_hits = self.tiered_hot_hits.load(Ordering::Relaxed);
        let t_miss = self.tiered_hot_misses.load(Ordering::Relaxed);
        let t_hit_rate = if t_hits + t_miss > 0 {
            t_hits as f64 / (t_hits + t_miss) as f64
        } else {
            0.0
        };
        let t_evic = self.tiered_hot_evictions.load(Ordering::Relaxed);
        let t_ovf = self.tiered_hot_overflows.load(Ordering::Relaxed);
        let t_h2d = self.tiered_pcie_h2d_bytes.load(Ordering::Relaxed);
        let t_d2h = self.tiered_pcie_d2h_bytes.load(Ordering::Relaxed);
        let t_cg = self.tiered_comp_encoded_groups.load(Ordering::Relaxed);
        let t_cf = self.tiered_comp_raw_fallbacks.load(Ordering::Relaxed);
        let t_cb = self.tiered_comp_encoded_bytes.load(Ordering::Relaxed);
        let raw_unit_b = {
            let v = self.tiered_exp4_raw_unit_bytes.load(Ordering::Relaxed);
            if v > 0 { v as f64 } else { 4608.0 }
        };
        let t_cratio = if t_cg > 0 && t_cb > 0 {
            (t_cg as f64 * raw_unit_b) / t_cb as f64
        } else {
            1.0
        };
        let t_piss = self.tiered_prefetch_issued.load(Ordering::Relaxed);
        let t_phit = self.tiered_prefetch_hits.load(Ordering::Relaxed);
        let t_phit_rate = if t_piss > 0 {
            (t_phit as f64 / t_piss as f64).min(1.0)
        } else {
            0.0
        };
        let nv_used = self.nvme_bytes_used.load(Ordering::Relaxed);
        let nv_quota = self.nvme_quota_bytes.load(Ordering::Relaxed);
        let nv_off = self.nvme_offloads_total.load(Ordering::Relaxed);
        let nv_res = self.nvme_restores_total.load(Ordering::Relaxed);
        let nv_off_p = self.nvme_offloaded_pages_total.load(Ordering::Relaxed);
        let nv_res_p = self.nvme_restored_pages_total.load(Ordering::Relaxed);
        let nv_rb = self.nvme_read_bytes_total.load(Ordering::Relaxed);
        let nv_wb = self.nvme_write_bytes_total.load(Ordering::Relaxed);
        let nv_ps = self.nvme_paused_sessions_total.load(Ordering::Relaxed);

        format!(
            "# HELP sglang:spec_accept_length Mean speculative accept length\n\
             # TYPE sglang:spec_accept_length gauge\n\
             sglang:spec_accept_length {al:.4}\n\
             # HELP sglang:spec_accept_rate Speculative draft token accept rate\n\
             # TYPE sglang:spec_accept_rate gauge\n\
             sglang:spec_accept_rate {ar:.4}\n\
             # HELP sglang:generation_tokens_total Total generated tokens\n\
             # TYPE sglang:generation_tokens_total counter\n\
             sglang:generation_tokens_total {gen_toks}\n\
             # HELP sglang:num_spec_verify_ct Total speculative verify steps\n\
             # TYPE sglang:num_spec_verify_ct counter\n\
             sglang:num_spec_verify_ct {vsteps}\n\
             # HELP sglang:num_spec_accept_tokens Total speculative accepted tokens\n\
             # TYPE sglang:num_spec_accept_tokens counter\n\
             sglang:num_spec_accept_tokens {acctoks}\n\
             # HELP sglang:num_running_reqs Currently running requests\n\
             # TYPE sglang:num_running_reqs gauge\n\
             sglang:num_running_reqs {running}\n\
             # HELP sglang:num_queue_reqs Currently queued requests\n\
             # TYPE sglang:num_queue_reqs gauge\n\
             sglang:num_queue_reqs {waiting}\n\
             # HELP sglang:token_usage KV cache utilization ratio\n\
             # TYPE sglang:token_usage gauge\n\
             sglang:token_usage {usage:.4}\n\
             # HELP sglang:cache_hit_rate Radix prefix cache hit rate\n\
             # TYPE sglang:cache_hit_rate gauge\n\
             sglang:cache_hit_rate {hit_rate:.4}\n\
             magnon_suffix_skip_steps_total {suf_skips}\n\
             magnon_auto_bypass_steps_total {byp}\n\
             magnon_l1_kv_tokens_capacity {l1_tok_cap}\n\
             magnon_l1_kv_tokens_used {l1_tok_used}\n\
             magnon_hicache_l2_kv_tokens_capacity {l2_tok_cap}\n\
             magnon_hicache_l2_kv_tokens_used {l2_tok_used}\n\
             magnon_hicache_l2_mamba_slots_capacity {l2_m_tot}\n\
             magnon_hicache_l2_mamba_slots_used {l2_m_used}\n\
             magnon_hicache_offloads_total {hc_off}\n\
             magnon_hicache_restores_total {hc_res}\n\
             magnon_hicache_offloaded_pages_total {hc_off_p}\n\
             magnon_hicache_restored_pages_total {hc_res_p}\n\
             magnon_tiered_kv_arch {t_arch}\n\
             magnon_tiered_kv_evict_policy {t_evict}\n\
             magnon_tiered_kv_prefetch_enabled {t_pref}\n\
             magnon_tiered_kv_gpu_hot_groups_per_layer {t_hot_g}\n\
             magnon_tiered_kv_max_single_req_tokens {t_max_req}\n\
             magnon_tiered_kv_logical_tokens_capacity {t_log_cap}\n\
             magnon_tiered_kv_gpu_index_bytes {t_gidx}\n\
             magnon_tiered_kv_gpu_dir_bytes {t_gdir}\n\
             magnon_tiered_kv_gpu_hot_bytes {t_ghot}\n\
             magnon_tiered_kv_host_bytes {t_host}\n\
             magnon_tiered_kv_host_pinned_bytes {t_hpin}\n\
             magnon_tiered_kv_hot_hits_total {t_hits}\n\
             magnon_tiered_kv_hot_misses_total {t_miss}\n\
             magnon_tiered_kv_hot_hit_rate {t_hit_rate:.6}\n\
             magnon_tiered_kv_hot_evictions_total {t_evic}\n\
             magnon_tiered_kv_hot_overflows_total {t_ovf}\n\
             magnon_tiered_kv_pcie_h2d_bytes_total {t_h2d}\n\
             magnon_tiered_kv_pcie_d2h_bytes_total {t_d2h}\n\
             magnon_tiered_kv_exp4_encoded_groups_total {t_cg}\n\
             magnon_tiered_kv_exp4_raw_fallbacks_total {t_cf}\n\
             magnon_tiered_kv_exp4_ratio {t_cratio:.6}\n\
             magnon_tiered_kv_prefetch_issued_total {t_piss}\n\
             magnon_tiered_kv_prefetch_hits_total {t_phit}\n\
             magnon_tiered_kv_prefetch_hit_rate {t_phit_rate:.6}\n\
             magnon_nvme_kv_bytes_used {nv_used}\n\
             magnon_nvme_kv_quota_bytes {nv_quota}\n\
             magnon_nvme_kv_offloads_total {nv_off}\n\
             magnon_nvme_kv_restores_total {nv_res}\n\
             magnon_nvme_kv_offloaded_pages_total {nv_off_p}\n\
             magnon_nvme_kv_restored_pages_total {nv_res_p}\n\
             magnon_nvme_kv_read_bytes_total {nv_rb}\n\
             magnon_nvme_kv_write_bytes_total {nv_wb}\n\
             magnon_nvme_paused_sessions_total {nv_ps}\n"
        )
    }
}

/// 4-Token-Page Two-Tier (L1 GPU + L2 Host HiCache) Radix Prefix Tree for Hybrid GDN+PLE+QSA+DFlash2 Reuse.
/// Every node edge holds `k` full 4-token pages either in L1 GPU (`kv_pages`) or L2 Host (`host_pages`).
/// Invariant: if a node's KV is in L1 (`!kv_pages.is_empty()`), all of its ancestors are also in L1.
/// Only checkpoints with `mamba_slot.is_some() || host_mamba_slot.is_some()` are returned as match targets.
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
struct PageKey {
    tokens: [u32; MAX_KV_PAGE_SIZE],
    // Hy4 projections can round differently at different prefill heights.
    // A matching token page alone is insufficient to merge their KV.
    first_rows: u32,
}

struct RadixNode {
    page_keys: Vec<PageKey>,
    kv_pages: Vec<i32>,
    host_pages: Vec<i32>,
    nvme_seg: Option<NvmeSegmentInfo>,
    nvme_has_state: bool,
    mamba_slot: Option<i32>,
    host_mamba_slot: Option<i32>,
    children: FxHashMap<PageKey, usize>,
    parent: Option<usize>,
    ref_count: u32,
    last_access: u64,
    alive: bool,
}

impl RadixNode {
    #[inline]
    fn is_kv_in_l1(&self) -> bool {
        !self.kv_pages.is_empty()
    }

    #[inline]
    fn is_kv_in_nvme(&self) -> bool {
        self.nvme_seg.is_some()
    }
}

pub struct RadixPrefixTree {
    nodes: Vec<RadixNode>,
    clock: u64,
    page_size: usize,
}

impl Default for RadixPrefixTree {
    fn default() -> Self {
        Self::new()
    }
}

impl RadixPrefixTree {
    pub fn new() -> Self {
        Self::with_page_size(KV_PAGE_SIZE)
    }

    pub fn with_page_size(page_size: usize) -> Self {
        Self {
            nodes: vec![RadixNode {
                page_keys: Vec::new(),
                kv_pages: Vec::new(),
                host_pages: Vec::new(),
                nvme_seg: None,
                nvme_has_state: false,
                mamba_slot: None,
                host_mamba_slot: None,
                children: FxHashMap::default(),
                parent: None,
                ref_count: 1, // root is pinned forever
                last_access: 0,
                alive: true,
            }],
            clock: 1,
            page_size: page_size.clamp(1, MAX_KV_PAGE_SIZE),
        }
    }

    fn to_page_keys(&self, tokens: &[u32], first_rows: u32) -> Vec<PageKey> {
        let ps = self.page_size;
        let n_pages = tokens.len() / ps;
        let mut out = Vec::with_capacity(n_pages);
        for p in 0..n_pages {
            let mut key = [0u32; MAX_KV_PAGE_SIZE];
            let b = p * ps;
            key[..ps].copy_from_slice(&tokens[b..b + ps]);
            out.push(PageKey { tokens: key, first_rows: if p == 0 { first_rows } else { 0 } });
        }
        out
    }

    fn has_l1_child(&self, id: usize) -> bool {
        self.nodes[id]
            .children
            .values()
            .any(|&cid| self.nodes[cid].alive && self.nodes[cid].is_kv_in_l1())
    }

    fn path_to_node(&self, mut id: usize) -> Vec<usize> {
        let mut path = Vec::new();
        while id != 0 {
            path.push(id);
            id = self.nodes[id].parent.unwrap_or(0);
        }
        path.reverse();
        path
    }

    /// Match longest 4-token-aligned prefix across L1 GPU + L2 Host tiers that ends at a valid
    /// `mamba_slot` or `host_mamba_slot` checkpoint, leaving at least 1 token uncached.
    /// Pins `best_node` and all ancestors (`ref_count += 1`).
    /// Returns `(matched_tokens, best_node, needs_l2_restore)`.
    pub fn match_prefix_and_lock(&mut self, query: &[u32]) -> (usize, usize, bool) {
        self.match_with_rows(query, 0)
    }

    fn match_with_rows(&mut self, query: &[u32], first_rows: u32) -> (usize, usize, bool) {
        let ps = self.page_size;
        if query.len() < ps + 1 {
            return (0, 0, false);
        }
        let max_pages = (query.len() - 1) / ps;
        let keys = self.to_page_keys(&query[..max_pages * ps], first_rows);

        self.clock += 1;
        let now = self.clock;
        let mut cur = 0usize;
        let mut p_idx = 0usize;
        let mut best_pages_len = 0usize;
        let mut best_node = 0usize;
        let mut any_l2_so_far = false;
        let mut best_needs_restore = false;

        while p_idx < keys.len() {
            let first_key = keys[p_idx];
            let Some(&child_id) = self.nodes[cur].children.get(&first_key) else {
                break;
            };
            self.nodes[child_id].last_access = now;
            let node_keys = &self.nodes[child_id].page_keys;
            let common = node_keys
                .iter()
                .zip(&keys[p_idx..])
                .take_while(|(a, b)| a == b)
                .count();
            if common < node_keys.len() {
                // Partial match inside edge: no mamba checkpoint mid-edge -> stop
                break;
            }
            if !self.nodes[child_id].is_kv_in_l1() {
                any_l2_so_far = true;
            }
            p_idx += common;
            cur = child_id;
            if self.nodes[cur].mamba_slot.is_some()
                || self.nodes[cur].host_mamba_slot.is_some()
                || self.nodes[cur].nvme_has_state
            {
                best_pages_len = p_idx;
                best_node = cur;
                best_needs_restore = any_l2_so_far || self.nodes[cur].mamba_slot.is_none();
            }
        }

        if best_node == 0 {
            return (0, 0, false);
        }

        self.inc_ref(best_node);
        (best_pages_len * ps, best_node, best_needs_restore)
    }

    /// Collect L1 GPU pages and L1 GPU mamba_slot along `root..node_id` (requires all nodes on path to be in L1).
    pub fn collect_l1_prefix(&self, node_id: usize) -> (Vec<i32>, Option<i32>) {
        if node_id == 0 {
            return (Vec::new(), None);
        }
        let path = self.path_to_node(node_id);
        let total: usize = path.iter().map(|&nid| self.nodes[nid].kv_pages.len()).sum();
        let mut pages = Vec::with_capacity(total);
        for nid in path {
            debug_assert!(self.nodes[nid].is_kv_in_l1());
            pages.extend_from_slice(&self.nodes[nid].kv_pages);
        }
        (pages, self.nodes[node_id].mamba_slot)
    }

    pub fn inc_ref(&mut self, mut node_id: usize) {
        while node_id != 0 {
            self.nodes[node_id].ref_count += 1;
            self.nodes[node_id].last_access = self.clock;
            node_id = self.nodes[node_id].parent.unwrap_or(0);
        }
    }

    pub fn dec_ref(&mut self, mut node_id: usize) {
        while node_id != 0 {
            if self.nodes[node_id].ref_count > 0 {
                self.nodes[node_id].ref_count -= 1;
            }
            node_id = self.nodes[node_id].parent.unwrap_or(0);
        }
    }

    /// Insert a full aligned L1 prefix checkpoint `(tokens, kv_pages, mamba_slot)`.
    /// Promotes any traversed L2/L3 prefix edges into L1 using the caller's newly computed pages.
    /// Returns `(node_id, dup_private_gpu_pages, replaced_gpu_mamba, freed_l2_pages, freed_l2_mambas, freed_nvme_segs)`.
    pub fn insert_and_lock(
        &mut self,
        tokens: &[u32],
        kv_pages: &[i32],
        mamba_slot: i32,
        already_shared_pages: usize,
    ) -> (usize, Vec<i32>, Option<i32>, Vec<i32>, Vec<i32>) {
        let (nid, dup, rep, l2p, l2m, _nv) =
            self.insert_with_rows_nvme(tokens, kv_pages, mamba_slot, already_shared_pages, 0);
        (nid, dup, rep, l2p, l2m)
    }

    #[cfg(test)]
    fn insert_with_rows(
        &mut self,
        tokens: &[u32],
        kv_pages: &[i32],
        mamba_slot: i32,
        already_shared_pages: usize,
        first_rows: u32,
    ) -> (usize, Vec<i32>, Option<i32>, Vec<i32>, Vec<i32>) {
        let (nid, dup, rep, l2p, l2m, _nv) =
            self.insert_with_rows_nvme(tokens, kv_pages, mamba_slot, already_shared_pages, first_rows);
        (nid, dup, rep, l2p, l2m)
    }

    fn insert_with_rows_nvme(
        &mut self,
        tokens: &[u32],
        kv_pages: &[i32],
        mamba_slot: i32,
        already_shared_pages: usize,
        first_rows: u32,
    ) -> (usize, Vec<i32>, Option<i32>, Vec<i32>, Vec<i32>, Vec<u64>) {
        let keys = self.to_page_keys(tokens, first_rows);
        debug_assert_eq!(keys.len(), kv_pages.len());
        if keys.is_empty() {
            return (0, Vec::new(), Some(mamba_slot), Vec::new(), Vec::new(), Vec::new());
        }

        self.clock += 1;
        let now = self.clock;
        let mut cur = 0usize;
        let mut p_idx = 0usize;
        let mut dup_private_pages = Vec::new();
        let mut replaced_mamba = None;
        let mut freed_l2_pages = Vec::new();
        let mut freed_l2_mambas = Vec::new();
        let mut freed_nvme_segs = Vec::new();

        while p_idx < keys.len() {
            let first_key = keys[p_idx];
            if let Some(&child_id) = self.nodes[cur].children.get(&first_key) {
                let common = self.nodes[child_id]
                    .page_keys
                    .iter()
                    .zip(&keys[p_idx..])
                    .take_while(|(a, b)| a == b)
                    .count();
                let child_in_l1 = self.nodes[child_id].is_kv_in_l1();
                let child_in_nvme = self.nodes[child_id].is_kv_in_nvme();

                if child_in_l1 {
                    for k in p_idx..(p_idx + common) {
                        if k >= already_shared_pages
                            && kv_pages[k] != self.nodes[child_id].kv_pages[k - p_idx]
                        {
                            dup_private_pages.push(kv_pages[k]);
                        }
                    }
                }

                if common == self.nodes[child_id].page_keys.len() {
                    if !child_in_l1 {
                        // Promote traversed L2 or L3 NVMe node straight into L1 using caller's pages!
                        freed_l2_pages.extend(std::mem::take(&mut self.nodes[child_id].host_pages));
                        if let Some(seg) = self.nodes[child_id].nvme_seg.take() {
                            freed_nvme_segs.push(seg.seg_id);
                        }
                        self.nodes[child_id].nvme_has_state = false;
                        self.nodes[child_id].kv_pages = kv_pages[p_idx..p_idx + common].to_vec();
                    }
                    self.nodes[child_id].last_access = now;
                    p_idx += common;
                    cur = child_id;
                    if p_idx == keys.len() {
                        if self.nodes[cur].mamba_slot.is_some() {
                            replaced_mamba = Some(mamba_slot);
                        } else {
                            if let Some(old_hms) = self.nodes[cur].host_mamba_slot.take() {
                                freed_l2_mambas.push(old_hms);
                            }
                            self.nodes[cur].nvme_has_state = false;
                            self.nodes[cur].mamba_slot = Some(mamba_slot);
                        }
                    }
                    continue;
                }

                // Partial split on an unreferenced L3 NVMe node: drop the cold NVMe subtree cleanly
                // (invariant: nodes in NVMe always have ref_count == 0) and insert fresh L1 edge!
                if !child_in_l1 && child_in_nvme && self.nodes[child_id].ref_count == 0 {
                    let (p1, _m1, p2, m2, nv) = self.remove_subtree_unreferenced_nvme(child_id);
                    debug_assert!(p1.is_empty());
                    freed_l2_pages.extend(p2);
                    freed_l2_mambas.extend(m2);
                    freed_nvme_segs.extend(nv);
                    let new_id = self.nodes.len();
                    self.nodes.push(RadixNode {
                        page_keys: keys[p_idx..].to_vec(),
                        kv_pages: kv_pages[p_idx..].to_vec(),
                        host_pages: Vec::new(),
                        nvme_seg: None,
                        nvme_has_state: false,
                        mamba_slot: Some(mamba_slot),
                        host_mamba_slot: None,
                        children: FxHashMap::default(),
                        parent: Some(cur),
                        ref_count: 0,
                        last_access: now,
                        alive: true,
                    });
                    self.nodes[cur].children.insert(first_key, new_id);
                    cur = new_id;
                    break;
                }

                // Split existing edge at `common`:
                // CRITICAL: keep `child_id` as the SUFFIX node so any in-flight ActiveRequest
                // holding `ar.radix_node == child_id` still references its full pinned prefix
                // and cleanly decrements both `child_id` and the new `prefix_id` on finish!
                let prefix_id = self.nodes.len();
                let rem_keys = self.nodes[child_id].page_keys.split_off(common);
                let pref_keys = std::mem::replace(&mut self.nodes[child_id].page_keys, rem_keys);
                let rem_first = self.nodes[child_id].page_keys[0];

                let pref_gpu_pages = if child_in_l1 {
                    let rem_g = self.nodes[child_id].kv_pages.split_off(common);
                    std::mem::replace(&mut self.nodes[child_id].kv_pages, rem_g)
                } else {
                    let rem_h = self.nodes[child_id].host_pages.split_off(common);
                    freed_l2_pages.extend(std::mem::replace(&mut self.nodes[child_id].host_pages, rem_h));
                    kv_pages[p_idx..p_idx + common].to_vec()
                };
                let child_ref = self.nodes[child_id].ref_count;

                let mut pref_children = FxHashMap::default();
                pref_children.insert(rem_first, child_id);
                self.nodes.push(RadixNode {
                    page_keys: pref_keys,
                    kv_pages: pref_gpu_pages,
                    host_pages: Vec::new(),
                    nvme_seg: None,
                    nvme_has_state: false,
                    mamba_slot: None,
                    host_mamba_slot: None,
                    children: pref_children,
                    parent: Some(cur),
                    ref_count: child_ref,
                    last_access: now,
                    alive: true,
                });
                self.nodes[child_id].parent = Some(prefix_id);
                self.nodes[cur].children.insert(first_key, prefix_id);

                p_idx += common;
                cur = prefix_id;
                if p_idx == keys.len() {
                    self.nodes[cur].mamba_slot = Some(mamba_slot);
                }
            } else {
                let new_id = self.nodes.len();
                self.nodes.push(RadixNode {
                    page_keys: keys[p_idx..].to_vec(),
                    kv_pages: kv_pages[p_idx..].to_vec(),
                    host_pages: Vec::new(),
                    nvme_seg: None,
                    nvme_has_state: false,
                    mamba_slot: Some(mamba_slot),
                    host_mamba_slot: None,
                    children: FxHashMap::default(),
                    parent: Some(cur),
                    ref_count: 0,
                    last_access: now,
                    alive: true,
                });
                self.nodes[cur].children.insert(first_key, new_id);
                cur = new_id;
                break;
            }
        }

        self.inc_ref(cur);
        (cur, dup_private_pages, replaced_mamba, freed_l2_pages, freed_l2_mambas, freed_nvme_segs)
    }

    /// Find oldest unreferenced L1-leaf (in L1, zero L1 children -> safe to offload L1->L2!).
    fn find_l1_kv_evict_lru(&self) -> Option<usize> {
        let mut best_id = None;
        let mut best_ts = u64::MAX;
        for (id, n) in self.nodes.iter().enumerate().skip(1) {
            if n.alive
                && n.ref_count == 0
                && n.is_kv_in_l1()
                && !self.has_l1_child(id)
                && n.last_access < best_ts
            {
                best_ts = n.last_access;
                best_id = Some(id);
            }
        }
        best_id
    }

    /// Find oldest unreferenced node holding a GPU L1 `mamba_slot` (prefer L1-leaves first).
    fn find_l1_mamba_evict_lru(&self) -> Option<usize> {
        let mut best_leaf = None;
        let mut best_leaf_ts = u64::MAX;
        let mut best_any = None;
        let mut best_any_ts = u64::MAX;
        for (id, n) in self.nodes.iter().enumerate().skip(1) {
            if !n.alive || n.ref_count > 0 || n.mamba_slot.is_none() {
                continue;
            }
            if !self.has_l1_child(id) && n.last_access < best_leaf_ts {
                best_leaf_ts = n.last_access;
                best_leaf = Some(id);
            }
            if n.last_access < best_any_ts {
                best_any_ts = n.last_access;
                best_any = Some(id);
            }
        }
        best_leaf.or(best_any)
    }

    /// Find oldest unreferenced true tree-leaf in L2 Host RAM (`children.is_empty()`).
    fn find_l2_leaf_evict_lru(&self) -> Option<usize> {
        let mut best_id = None;
        let mut best_ts = u64::MAX;
        for (id, n) in self.nodes.iter().enumerate().skip(1) {
            if n.alive
                && n.ref_count == 0
                && n.children.is_empty()
                && !n.host_pages.is_empty()
                && n.last_access < best_ts
            {
                best_ts = n.last_access;
                best_id = Some(id);
            }
        }
        best_id
    }

    /// Find oldest unreferenced node holding an L2 `host_mamba_slot` (prefer tree-leaves first).
    fn find_l2_mamba_evict_lru(&self) -> Option<usize> {
        let mut best_leaf = None;
        let mut best_leaf_ts = u64::MAX;
        let mut best_any = None;
        let mut best_any_ts = u64::MAX;
        for (id, n) in self.nodes.iter().enumerate().skip(1) {
            if !n.alive || n.ref_count > 0 || n.host_mamba_slot.is_none() {
                continue;
            }
            if n.children.is_empty() && n.last_access < best_leaf_ts {
                best_leaf_ts = n.last_access;
                best_leaf = Some(id);
            }
            if n.last_access < best_any_ts {
                best_any_ts = n.last_access;
                best_any = Some(id);
            }
        }
        best_leaf.or(best_any)
    }

    /// Find oldest unreferenced true tree-leaf stored in L3 NVMe (`children.is_empty()`).
    fn find_nvme_leaf_evict_lru(&self) -> Option<usize> {
        let mut best_id = None;
        let mut best_ts = u64::MAX;
        for (id, n) in self.nodes.iter().enumerate().skip(1) {
            if n.alive
                && n.ref_count == 0
                && n.children.is_empty()
                && n.nvme_seg.is_some()
                && n.last_access < best_ts
            {
                best_ts = n.last_access;
                best_id = Some(id);
            }
        }
        best_id
    }

    fn remove_leaf_all_nvme(
        &mut self,
        id: usize,
    ) -> Option<(Vec<i32>, Option<i32>, Vec<i32>, Option<i32>, Option<u64>)> {
        if id == 0
            || !self.nodes[id].alive
            || !self.nodes[id].children.is_empty()
            || self.nodes[id].ref_count > 0
        {
            return None;
        }
        let parent_id = self.nodes[id].parent.unwrap_or(0);
        if let Some(&first_k) = self.nodes[id].page_keys.first() {
            self.nodes[parent_id].children.remove(&first_k);
        }
        self.nodes[id].alive = false;
        let l1_pages = std::mem::take(&mut self.nodes[id].kv_pages);
        let l1_ms = self.nodes[id].mamba_slot.take();
        let l2_pages = std::mem::take(&mut self.nodes[id].host_pages);
        let l2_ms = self.nodes[id].host_mamba_slot.take();
        let nv_seg = self.nodes[id].nvme_seg.take().map(|s| s.seg_id);
        self.nodes[id].nvme_has_state = false;
        self.nodes[id].page_keys.clear();
        Some((l1_pages, l1_ms, l2_pages, l2_ms, nv_seg))
    }

    fn remove_leaf_all(&mut self, id: usize) -> Option<(Vec<i32>, Option<i32>, Vec<i32>, Option<i32>)> {
        let (p1, m1, p2, m2, _nv) = self.remove_leaf_all_nvme(id)?;
        Some((p1, m1, p2, m2))
    }

    /// Permanently drop an unreferenced node AND all descendants beneath it (all descendants must have ref_count==0).
    fn remove_subtree_unreferenced_nvme(
        &mut self,
        root_id: usize,
    ) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>, Vec<u64>) {
        let mut l1_p = Vec::new();
        let mut l1_m = Vec::new();
        let mut l2_p = Vec::new();
        let mut l2_m = Vec::new();
        let mut nv_s = Vec::new();
        if root_id == 0 || !self.nodes[root_id].alive || self.nodes[root_id].ref_count > 0 {
            return (l1_p, l1_m, l2_p, l2_m, nv_s);
        }
        // Post-order DFS so leaves are removed before parents
        let mut stack = vec![(root_id, false)];
        while let Some((nid, expanded)) = stack.pop() {
            if !self.nodes[nid].alive {
                continue;
            }
            if !expanded {
                stack.push((nid, true));
                let kids: Vec<usize> = self.nodes[nid].children.values().copied().collect();
                for k in kids {
                    stack.push((k, false));
                }
            } else if let Some((p1, m1, p2, m2, nv)) = self.remove_leaf_all_nvme(nid) {
                l1_p.extend(p1);
                if let Some(m) = m1 {
                    l1_m.push(m);
                }
                l2_p.extend(p2);
                if let Some(m) = m2 {
                    l2_m.push(m);
                }
                if let Some(sid) = nv {
                    nv_s.push(sid);
                }
            }
        }
        (l1_p, l1_m, l2_p, l2_m, nv_s)
    }

    /// Flush all unreferenced nodes across ALL tiers (L1, L2, L3 NVMe).
    pub fn flush_unreferenced_nvme(&mut self) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>, Vec<u64>) {
        let mut l1_p = Vec::new();
        let mut l1_m = Vec::new();
        let mut l2_p = Vec::new();
        let mut l2_m = Vec::new();
        let mut nv_s = Vec::new();
        loop {
            let mut leaf_id = None;
            for (id, n) in self.nodes.iter().enumerate().skip(1) {
                if n.alive && n.ref_count == 0 && n.children.is_empty() {
                    leaf_id = Some(id);
                    break;
                }
            }
            let Some(id) = leaf_id else { break };
            if let Some((p1, m1, p2, m2, nv)) = self.remove_leaf_all_nvme(id) {
                l1_p.extend(p1);
                if let Some(m) = m1 {
                    l1_m.push(m);
                }
                l2_p.extend(p2);
                if let Some(m) = m2 {
                    l2_m.push(m);
                }
                if let Some(sid) = nv {
                    nv_s.push(sid);
                }
            }
        }
        for n in self.nodes.iter_mut().skip(1) {
            if n.alive && n.ref_count == 0 {
                if let Some(m) = n.mamba_slot.take() {
                    l1_m.push(m);
                }
                if let Some(m) = n.host_mamba_slot.take() {
                    l2_m.push(m);
                }
            }
        }
        (l1_p, l1_m, l2_p, l2_m, nv_s)
    }

    pub fn flush_unreferenced(&mut self) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>) {
        let (p1, m1, p2, m2, _nv) = self.flush_unreferenced_nvme();
        (p1, m1, p2, m2)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReqPhase {
    Prefill,
    Decode,
}

struct ActiveRequest {
    req: GenerationRequest,
    tx: mpsc::UnboundedSender<StreamEvent>,
    req_slot: i32,
    mamba_slot: i32,
    kv_pages: Vec<i32>,
    /// Number of leading pages in `kv_pages` owned by `radix_node` (must NOT be freed directly!)
    shared_page_count: usize,
    radix_node: usize,
    first_rows: u32,
    cached_prefix_len: usize,
    prefill_pos: usize,
    seq_len: usize,
    last_token_id: i32,
    completion_tokens: usize,
    phase: ReqPhase,
    prompt_i32: Vec<i32>,
    vision_embeds_bf16: Option<Vec<u16>>,
    num_vision_tokens: usize,
    vis_consumed: usize,
    radix_ckpt_saved: bool,
}

/// Optional L3 NVMe cold KV cache configuration (`S5`).
#[derive(Debug, Clone)]
pub struct NvmeSchedulerConfig {
    pub dir: PathBuf,
    pub quota_bytes: u64,
    pub model_fingerprint: u64,
}

/// A decoding request temporarily preempted to L3 NVMe when active sessions exceed Host L2 RAM.
struct PausedSession {
    req: GenerationRequest,
    tx: mpsc::UnboundedSender<StreamEvent>,
    radix_node: usize,
    shared_page_count: usize,
    first_rows: u32,
    cached_prefix_len: usize,
    prefill_pos: usize,
    seq_len: usize,
    last_token_id: i32,
    completion_tokens: usize,
    radix_ckpt_saved: bool,
    seg_info: NvmeSegmentInfo,
}

/// Cloneable async handle to submit generation requests to the dedicated GPU engine thread.
#[derive(Clone)]
pub struct SchedulerHandle {
    progress_epoch: Option<Instant>,
    cmd_tx: mpsc::UnboundedSender<SchedulerCmd>,
    join_handle: Arc<std::sync::Mutex<Option<std::thread::JoinHandle<()>>>>,
    pub metrics: Arc<SchedulerMetrics>,
    pub max_kv_tokens: i64,
    pub max_running_requests: usize,
    pub kv_page_size: usize,
    pub max_spec_tokens: usize,
}

impl SchedulerHandle {
    #[inline]
    pub fn is_alive(&self) -> bool {
        !self.cmd_tx.is_closed()
    }

    pub fn spawn(engine: EngineHandle, cfg: MagnonEngineConfig) -> Result<Self> {
        Self::spawn_with_nvme(engine, cfg, None)
    }

    pub fn spawn_with_nvme(
        mut engine: EngineHandle,
        cfg: MagnonEngineConfig,
        nvme_cfg: Option<NvmeSchedulerConfig>,
    ) -> Result<Self> {
        let stats = engine.get_stats()?;
        let spec = engine
            .get_model_spec()
            .map(ModelRuntimeSpec::from_c_spec)
            .unwrap_or_default();
        let page_size = spec.kv_page_size;
        let max_kv_tokens = stats.max_kv_tokens;
        let max_kv_pages = (max_kv_tokens / page_size as i64).max((4096 / page_size as i64).max(64)) as usize;
        let max_running = cfg.max_running_requests.clamp(1, 64) as usize;
        let ssm_fp32 = cfg.ssm_dtype == 1;
        let req_mamba = if cfg.max_mamba_cache_size > 0 {
            cfg.max_mamba_cache_size as usize
        } else {
            max_running
        };
        let max_mamba = if max_running <= 4 && ssm_fp32 {
            req_mamba.min(4).max(max_running)
        } else {
            req_mamba.min(if ssm_fp32 { 48 } else { 96 }).max(max_running)
        };
        let chunk_size = (cfg.chunked_prefill_size.max(512) as usize).min(8192);

        // Do not double-allocate legacy L2 HiCache when Tiered Sparse KV already owns Host L2!
        let (l2_kv_pages, l2_mamba_slots) =
            if cfg.kv_arch == 0 && cfg.host_hicache_bytes >= 128 * 1024 * 1024 {
                match engine.hicache_init(cfg.host_hicache_bytes) {
                    Ok(v) => v,
                    Err(e) => {
                        warn!("L2 Host HiCache init failed ({e}), running L1-only");
                        (0, 0)
                    }
                }
            } else {
                (0, 0)
            };

        let (nvme_store, nvme_bpp, nvme_state_b) = if let Some(nc) = nvme_cfg {
            if nc.quota_bytes >= 64 * 1024 * 1024 {
                match engine.kv_page_export_bytes() {
                    Ok((bpp, sb)) if bpp > 0 && sb > 0 => match NvmeKvStore::new(NvmeCacheConfig {
                        dir: nc.dir,
                        quota_bytes: nc.quota_bytes,
                        model_fingerprint: nc.model_fingerprint,
                    }) {
                        Ok(st) => (Some(st), bpp, sb as usize),
                        Err(e) => {
                            warn!("L3 NVMe KV store init failed ({e}), continuing without L3 NVMe");
                            (None, 0, 0)
                        }
                    },
                    Ok(_) => {
                        warn!("Engine does not report KV page export size; L3 NVMe disabled");
                        (None, 0, 0)
                    }
                    Err(e) => {
                        warn!("L3 NVMe KV export unsupported by current model ({e}); disabled");
                        (None, 0, 0)
                    }
                }
            } else {
                (None, 0, 0)
            }
        } else {
            (None, 0, 0)
        };

        let metrics = Arc::new(SchedulerMetrics::default());
        metrics.kv_page_size.store(page_size as i64, Ordering::Relaxed);
        metrics.max_spec_tokens.store(spec.max_spec_tokens as i64, Ordering::Relaxed);
        metrics.total_kv_pages.store(max_kv_pages as i64, Ordering::Relaxed);
        metrics.l2_kv_pages_total.store(l2_kv_pages as i64, Ordering::Relaxed);
        metrics.l2_mamba_slots_total.store(l2_mamba_slots as i64, Ordering::Relaxed);
        if let Some(ref ns) = nvme_store {
            metrics.nvme_quota_bytes.store(ns.quota_bytes(), Ordering::Relaxed);
        }
        metrics
            .tiered_exp4_raw_unit_bytes
            .store(if page_size == 4 { 4096 } else { 4608 }, Ordering::Relaxed);
        if let Ok(ts) = engine.get_tiered_kv_stats() {
            metrics.update_tiered_stats(&ts);
        }

        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
        let m_clone = Arc::clone(&metrics);
        let spec_clone = spec.clone();
        let enabled = |key| std::env::var(key).is_ok_and(|v| v.starts_with('1'));
        let prefix = PrefixCheckpoints::new(
            cfg.model_arch,
            chunk_size,
            max_mamba,
            std::env::var("MAGNON_PREFIX_REUSE").ok().as_deref(),
            std::env::var("MAGNON_HY4_PREFIX_REUSE").as_deref() != Ok("0"),
        );
        let collect_hy4 = cfg.model_arch == magnon_ffi::MagnonModelArch::Hy4Flash as i32
            && max_running >= 2
            && cfg.mlp_act_quant != 3 // MAGNON_MLP_ACT_BF16
            && !enabled("MAGNON_HY4_FORCE_W4A16")
            && hy4_groups_prefill(
                std::env::var("MAGNON_HY4_PREFILL_GROUP").ok().as_deref(),
                std::env::var("MAGNON_HY4_PREFILL_4X128").ok().as_deref(),
            )
            && enabled("MAGNON_HY4_ORDERED_W2")
            && enabled("MAGNON_HY4_ORDERED_DSA")
            && enabled("MAGNON_HY4_FIXED_LT");

        let hy4_prefill = if !collect_hy4 {
            Hy4Prefill::Off
        } else if std::env::var("MAGNON_HY4_PREFILL_RAGGED").as_deref() == Ok("0") {
            Hy4Prefill::Fixed128
        } else {
            Hy4Prefill::Ragged
        };

        let nvme_quota_gib = nvme_store
            .as_ref()
            .map_or(0.0, |s| s.quota_bytes() as f64 / (1024.0 * 1024.0 * 1024.0));
        let is_tiered = cfg.kv_arch != 0;
        let interleave_tokens = hy4_interleave_tokens(
            cfg.model_arch,
            is_tiered,
            std::env::var("MAGNON_HY4_INTERLEAVE_TOKENS")
                .ok()
                .as_deref(),
        );
        let progress_epoch = (cfg.model_arch == magnon_ffi::MagnonModelArch::Hy4Flash as i32
            && std::env::var("MAGNON_HY4_PROGRESS").as_deref() == Ok("1"))
        .then(Instant::now);
        let join_handle = std::thread::Builder::new()
            .name("magnon-gpu-scheduler".to_owned())
            .spawn(move || {
                run_scheduler_loop(
                    &mut engine,
                    cmd_rx,
                    m_clone,
                    spec_clone,
                    max_running,
                    max_mamba,
                    max_kv_pages,
                    l2_kv_pages,
                    l2_mamba_slots,
                    nvme_store,
                    nvme_bpp,
                    nvme_state_b,
                    chunk_size,
                    hy4_prefill,
                    prefix,
                    is_tiered,
                    interleave_tokens,
                    progress_epoch,
                );
            })?;

        info!(
            "Magnon Scheduler started: max_running={max_running}, max_mamba={max_mamba}, page_size={page_size}, max_spec={}, L1_L2_kv={max_kv_pages} pages ({} tokens), L2_hicache={l2_kv_pages} pages ({} tokens) + {l2_mamba_slots} mamba slots, L3_nvme={nvme_quota_gib:.1}GiB, chunk={chunk_size}, hy4_group_wait={collect_hy4}, hy4_prefill={hy4_prefill:?}, prefix={prefix:?}, hy4_interleave_tokens={interleave_tokens}, hy4_progress={}",
            spec.max_spec_tokens,
            max_kv_pages * page_size,
            l2_kv_pages * page_size,
            progress_epoch.is_some(),
        );

        Ok(Self {
            progress_epoch,
            cmd_tx,
            join_handle: Arc::new(std::sync::Mutex::new(Some(join_handle))),
            metrics,
            max_kv_tokens,
            max_running_requests: max_running,
            kv_page_size: page_size,
            max_spec_tokens: spec.max_spec_tokens,
        })
    }

    pub fn submit(&self, req: GenerationRequest) -> Result<mpsc::UnboundedReceiver<StreamEvent>> {
        let (tx, rx) = mpsc::unbounded_channel();
        if let Some(epoch) = self.progress_epoch {
            info!(
                "HY4_QUEUED req_id={} t_us={}",
                req.req_id,
                epoch.elapsed().as_micros()
            );
        }
        self.cmd_tx
            .send(SchedulerCmd::Submit { req, tx })
            .map_err(|_| anyhow::anyhow!("scheduler thread terminated"))?;
        Ok(rx)
    }

    pub async fn flush_cache(&self) -> Result<usize> {
        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send(SchedulerCmd::FlushCache { reply: tx })
            .map_err(|_| anyhow::anyhow!("scheduler thread terminated"))?;
        Ok(rx.await.unwrap_or(0))
    }

    pub fn shutdown(&self) {
        let _ = self.cmd_tx.send(SchedulerCmd::Shutdown);
        if let Ok(mut guard) = self.join_handle.lock() {
            if let Some(jh) = guard.take() {
                let _ = jh.join();
            }
        }
    }
}

struct PoolAllocator {
    free_pages: Vec<i32>,
    quarantined: Vec<i32>,
    free_req_slots: Vec<i32>,
    free_mamba_slots: Vec<i32>,
    total_pages: usize,
    // L2 Host RAM HiCache free pools (0 when disabled)
    free_l2_pages: Vec<i32>,
    free_l2_mamba: Vec<i32>,
    total_l2_pages: usize,
    total_l2_mamba: usize,
    // L3 NVMe Cold Store (S5, None when disabled)
    nvme_store: Option<NvmeKvStore>,
    nvme_bytes_per_page: u64,
    nvme_state_bytes: usize,
    radix: RadixPrefixTree,
}

impl PoolAllocator {
    #[allow(clippy::too_many_arguments)]
    fn new(
        max_running: usize,
        max_mamba: usize,
        max_kv_pages: usize,
        l2_kv_pages: usize,
        l2_mamba_slots: usize,
        nvme_store: Option<NvmeKvStore>,
        nvme_bytes_per_page: u64,
        nvme_state_bytes: usize,
        page_size: usize,
    ) -> Self {
        Self {
            quarantined: Vec::new(),
            free_pages: (0..max_kv_pages as i32).rev().collect(),
            free_req_slots: (0..max_running as i32).rev().collect(),
            free_mamba_slots: (0..max_mamba as i32).rev().collect(),
            total_pages: max_kv_pages,
            free_l2_pages: (0..l2_kv_pages as i32).rev().collect(),
            free_l2_mamba: (0..l2_mamba_slots as i32).rev().collect(),
            total_l2_pages: l2_kv_pages,
            total_l2_mamba: l2_mamba_slots,
            nvme_store,
            nvme_bytes_per_page,
            nvme_state_bytes,
            radix: RadixPrefixTree::with_page_size(page_size),
        }
    }

    /// Return logical pages to the free pool AND invalidate their GPU hot directory mappings
    /// so reused logical page IDs never read stale GPU hot-pool entries!
    #[inline]
    fn free_logical_pages(&mut self, pages: &[i32], engine: &mut EngineHandle) {
        self.recycle_pages(pages, |ids| engine.invalidate_kv_pages(ids));
    }

    fn recycle_pages(&mut self, pages: &[i32], mut invalidate: impl FnMut(&[i32]) -> Result<()>) {
        // Invalidation is idempotent. Only return a failed batch after a later
        // successful fence, independently of pages released by other requests.
        if !self.quarantined.is_empty() && invalidate(&self.quarantined).is_ok() {
            self.free_pages.append(&mut self.quarantined);
        }
        if !pages.is_empty() {
            match invalidate(pages) {
                Ok(()) => self.free_pages.extend_from_slice(pages),
                Err(e) => {
                    self.quarantined.extend_from_slice(pages);
                    error!(
                        "KV invalidation failed, {} pages quarantined: {e}",
                        self.quarantined.len()
                    );
                }
            }
        }
    }

    #[inline]
    fn delete_nvme_segs(&mut self, segs: &[u64], metrics: &SchedulerMetrics) {
        if let Some(ref mut ns) = self.nvme_store {
            for &sid in segs {
                ns.delete_segment(sid);
            }
            self.sync_nvme_metrics(metrics);
        }
    }

    #[inline]
    fn sync_l2_metrics(&self, metrics: &SchedulerMetrics) {
        let used_p = self.total_l2_pages.saturating_sub(self.free_l2_pages.len());
        let used_m = self.total_l2_mamba.saturating_sub(self.free_l2_mamba.len());
        metrics.l2_kv_pages_used.store(used_p as i64, Ordering::Relaxed);
        metrics.l2_mamba_slots_used.store(used_m as i64, Ordering::Relaxed);
    }

    #[inline]
    fn sync_nvme_metrics(&self, metrics: &SchedulerMetrics) {
        if let Some(ref ns) = self.nvme_store {
            metrics.nvme_bytes_used.store(ns.bytes_used(), Ordering::Relaxed);
            metrics.nvme_offloads_total.store(ns.offloads_total.load(Ordering::Relaxed), Ordering::Relaxed);
            metrics.nvme_restores_total.store(ns.restores_total.load(Ordering::Relaxed), Ordering::Relaxed);
            metrics.nvme_write_bytes_total.store(ns.write_bytes_total.load(Ordering::Relaxed), Ordering::Relaxed);
            metrics.nvme_read_bytes_total.store(ns.read_bytes_total.load(Ordering::Relaxed), Ordering::Relaxed);
        }
    }

    fn ensure_nvme_space(
        &mut self,
        need_disk_bytes: u64,
        metrics: &SchedulerMetrics,
        engine: &mut EngineHandle,
    ) -> bool {
        let Some(quota) = self.nvme_store.as_ref().map(|s| s.quota_bytes()) else {
            return false;
        };
        if need_disk_bytes > quota {
            return false;
        }
        while !self.nvme_store.as_ref().is_some_and(|s| s.can_fit(need_disk_bytes)) {
            let Some(lid) = self.radix.find_nvme_leaf_evict_lru() else {
                return false;
            };
            let Some((p1, m1, p2, m2, nv)) = self.radix.remove_leaf_all_nvme(lid) else {
                return false;
            };
            self.free_logical_pages(&p1, engine);
            if let Some(m) = m1 {
                self.free_mamba_slots.push(m);
            }
            self.free_l2_pages.extend(p2);
            if let Some(m) = m2 {
                self.free_l2_mamba.push(m);
            }
            if let Some(sid) = nv {
                if let Some(ref mut ns) = self.nvme_store {
                    ns.delete_segment(sid);
                }
            }
        }
        self.sync_nvme_metrics(metrics);
        true
    }

    /// Offload an unreferenced L1-leaf Radix node (its pages + optional state slot) to L3 NVMe.
    fn try_offload_node_to_nvme(
        &mut self,
        vid: usize,
        engine: &mut EngineHandle,
        metrics: &SchedulerMetrics,
    ) -> bool {
        if self.nvme_store.is_none() || self.nvme_bytes_per_page == 0 {
            return false;
        }
        let n_pages = self.radix.nodes[vid].kv_pages.len();
        if n_pages == 0 {
            return false;
        }
        let gpu_ms = self.radix.nodes[vid].mamba_slot;
        let st_bytes = if gpu_ms.is_some() { self.nvme_state_bytes } else { 0 };
        let disk_b = NvmeKvStore::segment_disk_bytes(n_pages, self.nvme_bytes_per_page, st_bytes);
        if !self.ensure_nvme_space(disk_b, metrics, engine) {
            return false;
        }
        let Ok(mut buf) = AlignedBuf::alloc(disk_b as usize) else {
            return false;
        };
        let pages_len = n_pages * (self.nvme_bytes_per_page as usize);
        let kv_slice = &self.radix.nodes[vid].kv_pages;
        if let Err(e) = engine.export_pages_to_host(
            kv_slice,
            &mut buf.as_mut_slice()[NVME_HEADER_BYTES..NVME_HEADER_BYTES + pages_len],
        ) {
            warn!("L3 NVMe export_pages_to_host failed: {e}");
            return false;
        }
        let mut written_state = 0usize;
        if let Some(gms) = gpu_ms {
            match engine.export_state_to_host(
                gms,
                &mut buf.as_mut_slice()
                    [NVME_HEADER_BYTES + pages_len..NVME_HEADER_BYTES + pages_len + st_bytes],
            ) {
                Ok(w) => written_state = w,
                Err(e) => {
                    warn!("L3 NVMe export_state_to_host failed: {e}");
                    return false;
                }
            }
        }
        let seg_res = self.nvme_store.as_mut().unwrap().write_aligned_segment(
            &mut buf,
            n_pages,
            self.nvme_bytes_per_page,
            written_state,
        );
        match seg_res {
            Ok(seg_info) => {
                let freed_gpu = std::mem::take(&mut self.radix.nodes[vid].kv_pages);
                self.radix.nodes[vid].nvme_seg = Some(seg_info);
                self.radix.nodes[vid].nvme_has_state = written_state > 0;
                if let Some(gms) = self.radix.nodes[vid].mamba_slot.take() {
                    self.free_mamba_slots.push(gms);
                }
                self.free_logical_pages(&freed_gpu, engine);
                metrics
                    .nvme_offloaded_pages_total
                    .fetch_add(n_pages as u64, Ordering::Relaxed);
                self.sync_nvme_metrics(metrics);
                true
            }
            Err(e) => {
                warn!("L3 NVMe write_aligned_segment failed: {e}");
                false
            }
        }
    }

    // A checkpoint owns complete pages and a copy of the state at precisely
    // that boundary. Pin the new path before releasing the previous one.
    fn save_checkpoint(
        &mut self,
        ar: &mut ActiveRequest,
        engine: &mut EngineHandle,
        metrics: &SchedulerMetrics,
    ) {
        let end = ar.prefill_pos;
        debug_assert!(end.is_multiple_of(self.radix.page_size));
        let Some(slot) = self.alloc_mamba_slot(engine, metrics) else {
            return;
        };
        if engine.clone_mamba_state(ar.mamba_slot, slot).is_err() {
            self.free_mamba_slots.push(slot);
            return;
        }
        let pages = end / self.radix.page_size;
        let keys = ar.req.radix_keys.as_deref().unwrap_or(&ar.req.prompt_tokens);
        let (node, dup, unused, l2_pages, l2_states, nvme_segs) = self.radix.insert_with_rows_nvme(
            &keys[..end],
            &ar.kv_pages[..pages],
            slot,
            ar.shared_page_count,
            ar.first_rows,
        );
        if ar.radix_node != 0 {
            self.radix.dec_ref(ar.radix_node);
        }
        if !dup.is_empty() {
            let (canonical, _) = self.radix.collect_l1_prefix(node);
            ar.kv_pages[..pages].copy_from_slice(&canonical);
            self.free_logical_pages(&dup, engine);
        }
        self.free_mamba_slots.extend(unused);
        self.free_l2_pages.extend(l2_pages);
        self.free_l2_mamba.extend(l2_states);
        self.delete_nvme_segs(&nvme_segs, metrics);
        self.sync_l2_metrics(metrics);
        ar.radix_node = node;
        ar.shared_page_count = pages;
    }

    fn alloc_l2_pages(&mut self, count: usize, engine: &mut EngineHandle) -> Option<Vec<i32>> {
        if count == 0 {
            return Some(Vec::new());
        }
        if count > self.total_l2_pages {
            return None;
        }
        while self.free_l2_pages.len() < count {
            let Some(lid) = self.radix.find_l2_leaf_evict_lru() else {
                return None;
            };
            let Some((p1, m1, p2, m2)) = self.radix.remove_leaf_all(lid) else {
                return None;
            };
            self.free_logical_pages(&p1, engine);
            if let Some(m) = m1 {
                self.free_mamba_slots.push(m);
            }
            self.free_l2_pages.extend(p2);
            if let Some(m) = m2 {
                self.free_l2_mamba.push(m);
            }
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let Some(p) = self.free_l2_pages.pop() else {
                self.free_l2_pages.extend(out);
                return None;
            };
            out.push(p);
        }
        Some(out)
    }

    fn alloc_l2_mamba(&mut self, engine: &mut EngineHandle) -> Option<i32> {
        if self.total_l2_mamba == 0 {
            return None;
        }
        if let Some(ms) = self.free_l2_mamba.pop() {
            return Some(ms);
        }
        let vid = self.radix.find_l2_mamba_evict_lru()?;
        if self.radix.nodes[vid].children.is_empty() && !self.radix.nodes[vid].is_kv_in_l1() {
            let (p1, m1, p2, m2) = self.radix.remove_leaf_all(vid)?;
            self.free_logical_pages(&p1, engine);
            if let Some(m) = m1 {
                self.free_mamba_slots.push(m);
            }
            self.free_l2_pages.extend(p2);
            return m2;
        }
        self.radix.nodes[vid].host_mamba_slot.take()
    }

    fn alloc_pages(
        &mut self,
        count: usize,
        engine: &mut EngineHandle,
        metrics: &SchedulerMetrics,
    ) -> Option<Vec<i32>> {
        if self.free_pages.len() < count && !self.quarantined.is_empty() {
            self.free_logical_pages(&[], engine);
        }
        while self.free_pages.len() < count {
            let Some(vid) = self.radix.find_l1_kv_evict_lru() else {
                return None;
            };
            let n_pages = self.radix.nodes[vid].kv_pages.len();
            let mut offloaded = false;
            if self.total_l2_pages > 0 && n_pages > 0 && n_pages <= self.total_l2_pages {
                if let Some(l2_pages) = self.alloc_l2_pages(n_pages, engine) {
                    let gpu_ms = self.radix.nodes[vid].mamba_slot;
                    let l2_ms = if gpu_ms.is_some() {
                        self.alloc_l2_mamba(engine)
                    } else {
                        None
                    };
                    let pages_ok = engine
                        .hicache_offload_pages(&self.radix.nodes[vid].kv_pages, &l2_pages)
                        .is_ok();
                    let mamba_ok = match (gpu_ms, l2_ms) {
                        (Some(gms), Some(lms)) if pages_ok => {
                            engine.hicache_offload_mamba(gms, lms).is_ok()
                        }
                        _ => true,
                    };
                    if pages_ok {
                        let freed_gpu = std::mem::take(&mut self.radix.nodes[vid].kv_pages);
                        self.radix.nodes[vid].host_pages = l2_pages;
                        self.free_logical_pages(&freed_gpu, engine);
                        if let Some(gms) = self.radix.nodes[vid].mamba_slot.take() {
                            self.free_mamba_slots.push(gms);
                            if mamba_ok {
                                if let Some(lms) = l2_ms {
                                    self.radix.nodes[vid].host_mamba_slot = Some(lms);
                                }
                            } else if let Some(lms) = l2_ms {
                                self.free_l2_mamba.push(lms);
                            }
                        } else if let Some(lms) = l2_ms {
                            self.free_l2_mamba.push(lms);
                        }
                        metrics.hicache_offloads_total.fetch_add(1, Ordering::Relaxed);
                        metrics
                            .hicache_offloaded_pages_total
                            .fetch_add(n_pages as u64, Ordering::Relaxed);
                        self.sync_l2_metrics(metrics);
                        offloaded = true;
                    } else {
                        self.free_l2_pages.extend(l2_pages);
                        if let Some(lms) = l2_ms {
                            self.free_l2_mamba.push(lms);
                        }
                    }
                }
            }
            if !offloaded && self.nvme_store.is_some() && n_pages >= 16 {
                offloaded = self.try_offload_node_to_nvme(vid, engine, metrics);
            }
            if !offloaded {
                let (p1, m1, p2, m2, nv) = self.radix.remove_subtree_unreferenced_nvme(vid);
                self.free_logical_pages(&p1, engine);
                self.free_mamba_slots.extend(m1);
                self.free_l2_pages.extend(p2);
                self.free_l2_mamba.extend(m2);
                self.delete_nvme_segs(&nv, metrics);
                self.sync_l2_metrics(metrics);
            }
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let Some(p) = self.free_pages.pop() else {
                self.free_pages.extend(out);
                return None;
            };
            out.push(p);
        }
        Some(out)
    }

    fn alloc_mamba_slot(
        &mut self,
        engine: &mut EngineHandle,
        metrics: &SchedulerMetrics,
    ) -> Option<i32> {
        if let Some(ms) = self.free_mamba_slots.pop() {
            return Some(ms);
        }
        let vid = self.radix.find_l1_mamba_evict_lru()?;
        let gpu_ms = self.radix.nodes[vid].mamba_slot?;
        // With HiCache enabled, offload ONLY the Mamba checkpoint to L2 Host while keeping KV hot in L1!
        if self.total_l2_mamba > 0 {
            if let Some(l2_ms) = self.alloc_l2_mamba(engine) {
                if engine.hicache_offload_mamba(gpu_ms, l2_ms).is_ok() {
                    self.radix.nodes[vid].mamba_slot = None;
                    self.radix.nodes[vid].host_mamba_slot = Some(l2_ms);
                    metrics.hicache_offloads_total.fetch_add(1, Ordering::Relaxed);
                    self.sync_l2_metrics(metrics);
                    return Some(gpu_ms);
                } else {
                    self.free_l2_mamba.push(l2_ms);
                }
            }
        }
        if self.nvme_store.is_some()
            && !self.radix.has_l1_child(vid)
            && self.radix.nodes[vid].is_kv_in_l1()
            && self.try_offload_node_to_nvme(vid, engine, metrics)
        {
            return self.free_mamba_slots.pop();
        }
        if self.radix.nodes[vid].children.is_empty() {
            let (p1, m1, p2, m2, nv) = self.radix.remove_leaf_all_nvme(vid)?;
            self.free_logical_pages(&p1, engine);
            self.free_l2_pages.extend(p2);
            if let Some(lm) = m2 {
                self.free_l2_mamba.push(lm);
            }
            if let Some(sid) = nv {
                self.delete_nvme_segs(&[sid], metrics);
            }
            self.sync_l2_metrics(metrics);
            return m1;
        }
        self.radix.nodes[vid].mamba_slot.take()
    }

    /// Promote any L2 Host HiCache OR L3 NVMe nodes along `root..node_id` back into L1/L2!
    /// Precondition: `node_id` already has `ref_count >= 1` so its ancestor chain is pinned during evictions.
    fn restore_prefix_to_l1(
        &mut self,
        node_id: usize,
        engine: &mut EngineHandle,
        metrics: &SchedulerMetrics,
    ) -> bool {
        let path = self.radix.path_to_node(node_id);
        let mut l2_nodes: Vec<(usize, usize)> = Vec::new();
        let mut nvme_nodes: Vec<(usize, NvmeSegmentInfo)> = Vec::new();
        let mut need_gpu_pages = 0usize;
        for &nid in &path {
            if !self.radix.nodes[nid].is_kv_in_l1() {
                if !self.radix.nodes[nid].host_pages.is_empty() {
                    let np = self.radix.nodes[nid].host_pages.len();
                    l2_nodes.push((nid, np));
                    need_gpu_pages += np;
                } else if let Some(seg) = self.radix.nodes[nid].nvme_seg {
                    nvme_nodes.push((nid, seg));
                    need_gpu_pages += seg.num_pages;
                } else {
                    return false;
                }
            }
        }
        let need_mamba = self.radix.nodes[node_id].mamba_slot.is_none();
        let host_ms = if need_mamba {
            self.radix.nodes[node_id].host_mamba_slot
        } else {
            None
        };
        let nvme_ms = need_mamba && host_ms.is_none() && self.radix.nodes[node_id].nvme_has_state;
        if need_mamba && host_ms.is_none() && !nvme_ms {
            return false;
        }

        let new_gpu_pages = if need_gpu_pages > 0 {
            let Some(p) = self.alloc_pages(need_gpu_pages, engine, metrics) else {
                return false;
            };
            p
        } else {
            Vec::new()
        };

        let new_gpu_ms = if need_mamba {
            match self.alloc_mamba_slot(engine, metrics) {
                Some(ms) => Some(ms),
                None => {
                    self.free_logical_pages(&new_gpu_pages, engine);
                    return false;
                }
            }
        } else {
            None
        };

        let mut cursor = 0usize;
        if !l2_nodes.is_empty() {
            let l2_total: usize = l2_nodes.iter().map(|&(_, np)| np).sum();
            let mut l2_ids = Vec::with_capacity(l2_total);
            for &(nid, _) in &l2_nodes {
                l2_ids.extend_from_slice(&self.radix.nodes[nid].host_pages);
            }
            if let Err(e) = engine.hicache_load_pages(&l2_ids, &new_gpu_pages[..l2_total]) {
                error!("HiCache L2->L1 page restore failed: {e}");
                self.free_logical_pages(&new_gpu_pages, engine);
                if let Some(ms) = new_gpu_ms {
                    self.free_mamba_slots.push(ms);
                }
                return false;
            }
            cursor += l2_total;
        }
        if let (Some(hms), Some(gms)) = (host_ms, new_gpu_ms) {
            if let Err(e) = engine.hicache_load_mamba(hms, gms) {
                error!("HiCache L2->L1 mamba restore failed: {e}");
                self.free_logical_pages(&new_gpu_pages, engine);
                self.free_mamba_slots.push(gms);
                return false;
            }
        }

        let mut nvme_restored_pages = 0usize;
        let mut nvme_read_segs: Vec<u64> = Vec::new();
        for &(nid, seg) in &nvme_nodes {
            let Some(ref ns) = self.nvme_store else {
                self.free_logical_pages(&new_gpu_pages, engine);
                if let Some(ms) = new_gpu_ms {
                    self.free_mamba_slots.push(ms);
                }
                return false;
            };
            let (rbuf, rinfo) = match ns.read_segment(seg.seg_id) {
                Ok(v) => v,
                Err(e) => {
                    error!("L3 NVMe read_segment({}) failed: {e}", seg.seg_id);
                    self.free_logical_pages(&new_gpu_pages, engine);
                    if let Some(ms) = new_gpu_ms {
                        self.free_mamba_slots.push(ms);
                    }
                    return false;
                }
            };
            let pages_len = rinfo.num_pages * (rinfo.bytes_per_page as usize);
            let target_pages = &new_gpu_pages[cursor..cursor + rinfo.num_pages];
            if let Err(e) = engine.import_pages_from_host(
                target_pages,
                &rbuf.as_slice()[NVME_HEADER_BYTES..NVME_HEADER_BYTES + pages_len],
            ) {
                error!("L3 NVMe import_pages_from_host failed: {e}");
                self.free_logical_pages(&new_gpu_pages, engine);
                if let Some(ms) = new_gpu_ms {
                    self.free_mamba_slots.push(ms);
                }
                return false;
            }
            if nid == node_id && nvme_ms {
                let gms = new_gpu_ms.unwrap();
                if rinfo.state_bytes == 0
                    || engine
                        .import_state_from_host(
                            gms,
                            &rbuf.as_slice()[NVME_HEADER_BYTES + pages_len
                                ..NVME_HEADER_BYTES + pages_len + rinfo.state_bytes],
                        )
                        .is_err()
                {
                    error!("L3 NVMe import_state_from_host failed for seg {}", seg.seg_id);
                    self.free_logical_pages(&new_gpu_pages, engine);
                    self.free_mamba_slots.push(gms);
                    return false;
                }
            }
            cursor += rinfo.num_pages;
            nvme_restored_pages += rinfo.num_pages;
            nvme_read_segs.push(seg.seg_id);
        }

        // Commit promoted pages & state atomically and recycle L2 / L3 slots
        let mut c2 = 0usize;
        for (nid, np) in l2_nodes {
            let old_l2 = std::mem::take(&mut self.radix.nodes[nid].host_pages);
            self.free_l2_pages.extend(old_l2);
            self.radix.nodes[nid].kv_pages = new_gpu_pages[c2..c2 + np].to_vec();
            c2 += np;
        }
        for (nid, seg) in nvme_nodes {
            self.radix.nodes[nid].nvme_seg = None;
            self.radix.nodes[nid].nvme_has_state = false;
            self.radix.nodes[nid].kv_pages = new_gpu_pages[c2..c2 + seg.num_pages].to_vec();
            c2 += seg.num_pages;
        }
        if let Some(gms) = new_gpu_ms {
            if let Some(old_hms) = self.radix.nodes[node_id].host_mamba_slot.take() {
                self.free_l2_mamba.push(old_hms);
            }
            self.radix.nodes[node_id].nvme_has_state = false;
            self.radix.nodes[node_id].mamba_slot = Some(gms);
        }

        if !nvme_read_segs.is_empty() {
            self.delete_nvme_segs(&nvme_read_segs, metrics);
            metrics
                .nvme_restored_pages_total
                .fetch_add(nvme_restored_pages as u64, Ordering::Relaxed);
        }
        let l2_restored = need_gpu_pages.saturating_sub(nvme_restored_pages);
        if l2_restored > 0 || host_ms.is_some() {
            metrics.hicache_restores_total.fetch_add(1, Ordering::Relaxed);
            metrics
                .hicache_restored_pages_total
                .fetch_add(l2_restored as u64, Ordering::Relaxed);
            self.sync_l2_metrics(metrics);
        }
        true
    }

    fn flush_all_unreferenced(
        &mut self,
        engine: &mut EngineHandle,
        metrics: &SchedulerMetrics,
    ) -> usize {
        let (p1, m1, p2, m2, nv) = self.radix.flush_unreferenced_nvme();
        let freed = p1.len() + p2.len() + nv.len();
        self.free_logical_pages(&p1, engine);
        self.free_mamba_slots.extend(m1);
        self.free_l2_pages.extend(p2);
        self.free_l2_mamba.extend(m2);
        self.delete_nvme_segs(&nv, metrics);
        metrics
            .used_kv_pages
            .store(self.used_pages() as i64, Ordering::Relaxed);
        self.sync_l2_metrics(metrics);
        freed
    }

    fn used_pages(&self) -> usize {
        self.total_pages.saturating_sub(self.free_pages.len())
    }
}

fn is_stop_token(tok: u32, req: &GenerationRequest, eos_ids: &[u32]) -> bool {
    if req.sampling.ignore_eos != 0 {
        return false;
    }
    eos_ids.contains(&tok) || req.stop_token_ids.contains(&tok)
}

fn emit_token_event(
    ar: &mut ActiveRequest,
    tok: i32,
    lp: f32,
    top_ids: &[i32; 16],
    top_lps: &[f32; 16],
    eos_ids: &[u32],
) -> Option<FinishReason> {
    let tid = tok as u32;
    if is_stop_token(tid, &ar.req, eos_ids) {
        return Some(FinishReason::Stop);
    }
    let top_vec = if ar.req.sampling.return_logprobs != 0 {
        let n = ar.req.sampling.top_logprobs_num.clamp(1, 16) as usize;
        let mut v = Vec::with_capacity(n);
        for k in 0..n {
            if top_ids[k] >= 0 {
                v.push((top_ids[k] as u32, top_lps[k]));
            }
        }
        Some(v)
    } else {
        None
    };

    ar.completion_tokens += 1;
    let _ = ar.tx.send(StreamEvent::Token {
        token_id: tid,
        logprob: lp,
        top_logprobs: top_vec,
    });
    if ar.completion_tokens >= ar.req.max_tokens {
        return Some(FinishReason::Length);
    }
    None
}

fn finish_request(
    ar: ActiveRequest,
    reason: FinishReason,
    pools: &mut PoolAllocator,
    engine: &mut EngineHandle,
    metrics: &SchedulerMetrics,
) {
    let _ = ar.tx.send(StreamEvent::Done {
        finish_reason: reason,
        prompt_tokens: ar.req.prompt_tokens.len(),
        cached_tokens: ar.cached_prefix_len,
        completion_tokens: ar.completion_tokens,
    });
    // Free private pages ONLY (shared pages belong to Radix tree) and invalidate GPU hot dir!
    if ar.kv_pages.len() > ar.shared_page_count {
        pools.free_logical_pages(&ar.kv_pages[ar.shared_page_count..], engine);
    }
    if ar.radix_node != 0 {
        pools.radix.dec_ref(ar.radix_node);
    }
    pools.free_req_slots.push(ar.req_slot);
    pools.free_mamba_slots.push(ar.mamba_slot);
    metrics
        .used_kv_pages
        .store(pools.used_pages() as i64, Ordering::Relaxed);
}

// Pausing private tails alone cannot help if the pinned checkpoints leave
// too little space for even one decoder to reach its requested length.
fn can_keep_paused_prefix(
    running: &[ActiveRequest],
    free: usize,
    page_size: usize,
    max_spec: usize,
) -> bool {
    let mut decoders = running.iter().filter(|r| r.phase == ReqPhase::Decode);
    let reclaimable = free
        + decoders
            .clone()
            .map(|r| r.kv_pages.len() - r.shared_page_count)
            .sum::<usize>();
    decoders.any(|r| {
        let remaining = r.req.max_tokens.saturating_sub(r.completion_tokens);
        let end = r.seq_len.saturating_add(remaining).saturating_add(max_spec);
        end.div_ceil(page_size) <= reclaimable + r.shared_page_count
    })
}

// Wait for enough headroom for one more page per running request. When
// idle, let the allocator reclaim unused checkpoints to resume the queue.
fn can_resume_pages(need: usize, free: usize, active: usize) -> bool {
    active == 0 || free > need + active
}

/// Offload one decoding request. Normally its shared prefix stays pinned.
fn pause_victim_to_nvme(
    running: &mut Vec<ActiveRequest>,
    paused: &mut VecDeque<PausedSession>,
    pools: &mut PoolAllocator,
    engine: &mut EngineHandle,
    metrics: &SchedulerMetrics,
) -> bool {
    if pools.nvme_store.is_none() || running.len() < 2 {
        return false;
    }
    // Prefer the most recently added decoding request with private pages to offload
    let Some(vidx) = running
        .iter()
        .enumerate()
        .rev()
        .find(|(_, r)| r.phase == ReqPhase::Decode && r.kv_pages.len() > r.shared_page_count)
        .map(|(i, _)| i)
    else {
        return false;
    };
    let victim = &running[vidx];
    let keep_prefix = can_keep_paused_prefix(
        running,
        pools.free_pages.len(),
        pools.radix.page_size,
        metrics.max_spec_tokens.load(Ordering::Relaxed) as usize,
    );
    let start = if keep_prefix {
        victim.shared_page_count
    } else {
        0
    };
    let snapshot = &victim.kv_pages[start..];
    let n_pages = snapshot.len();
    let st_b = pools.nvme_state_bytes;
    let disk_b = NvmeKvStore::segment_disk_bytes(n_pages, pools.nvme_bytes_per_page, st_b);
    if !pools.ensure_nvme_space(disk_b, metrics, engine) {
        return false;
    }
    let Ok(mut buf) = AlignedBuf::alloc(disk_b as usize) else {
        return false;
    };
    let pages_len = n_pages * (pools.nvme_bytes_per_page as usize);
    if engine
        .export_pages_to_host(
            snapshot,
            &mut buf.as_mut_slice()[NVME_HEADER_BYTES..NVME_HEADER_BYTES + pages_len],
        )
        .is_err()
    {
        return false;
    }
    let Ok(written_st) = engine.export_state_to_host(
        running[vidx].mamba_slot,
        &mut buf.as_mut_slice()
            [NVME_HEADER_BYTES + pages_len..NVME_HEADER_BYTES + pages_len + st_b],
    ) else {
        return false;
    };
    let Ok(seg_info) = pools.nvme_store.as_mut().unwrap().write_aligned_segment(
        &mut buf,
        n_pages,
        pools.nvme_bytes_per_page,
        written_st,
    ) else {
        return false;
    };

    let mut ar = running.remove(vidx);
    pools.free_logical_pages(&ar.kv_pages[ar.shared_page_count..], engine);
    if !keep_prefix && ar.radix_node != 0 {
        // The complete snapshot is durable. Release only this reference.
        // Any live siblings retain their mappings through the radix tree.
        pools.radix.dec_ref(ar.radix_node);
        ar.radix_node = 0;
        ar.shared_page_count = 0;
    }
    pools.free_req_slots.push(ar.req_slot);
    pools.free_mamba_slots.push(ar.mamba_slot);
    metrics
        .nvme_offloaded_pages_total
        .fetch_add(n_pages as u64, Ordering::Relaxed);
    metrics
        .nvme_paused_sessions_total
        .fetch_add(1, Ordering::Relaxed);
    pools.sync_nvme_metrics(metrics);
    info!(
        "Paused decoding req {} (seq_len={}, {} private pages) to L3 NVMe seg {}",
        ar.req.req_id, ar.seq_len, n_pages, seg_info.seg_id
    );
    paused.push_back(PausedSession {
        req: ar.req,
        tx: ar.tx,
        radix_node: ar.radix_node,
        shared_page_count: ar.shared_page_count,
        first_rows: ar.first_rows,
        cached_prefix_len: ar.cached_prefix_len,
        prefill_pos: ar.prefill_pos,
        seq_len: ar.seq_len,
        last_token_id: ar.last_token_id,
        completion_tokens: ar.completion_tokens,
        radix_ckpt_saved: ar.radix_ckpt_saved,
        seg_info,
    });
    true
}

// Busy schedulers defer to the next round. An idle scheduler has no
// other requests to free capacity, so a persistent failure must surface.
fn restore_with_idle_retry(idle: bool, mut restore: impl FnMut() -> bool) -> bool {
    restore() || (idle && restore())
}

fn try_resume_paused_session(
    paused: &mut VecDeque<PausedSession>,
    running: &mut Vec<ActiveRequest>,
    pools: &mut PoolAllocator,
    engine: &mut EngineHandle,
    metrics: &SchedulerMetrics,
    max_running: usize,
) {
    while running.len() < max_running {
        let Some(ps) = paused.pop_front() else {
            break;
        };
        if ps.tx.is_closed() {
            pools.delete_nvme_segs(&[ps.seg_info.seg_id], metrics);
            if ps.radix_node != 0 {
                pools.radix.dec_ref(ps.radix_node);
            }
            continue;
        }
        if !can_resume_pages(ps.seg_info.num_pages, pools.free_pages.len(), running.len()) {
            paused.push_front(ps);
            break;
        }
        let Some(req_slot) = pools.free_req_slots.pop() else {
            paused.push_front(ps);
            break;
        };
        let Some(mamba_slot) = pools.alloc_mamba_slot(engine, metrics) else {
            pools.free_req_slots.push(req_slot);
            paused.push_front(ps);
            break;
        };
        let need_pages = ps.seg_info.num_pages;
        let Some(priv_pages) = pools.alloc_pages(need_pages, engine, metrics) else {
            pools.free_req_slots.push(req_slot);
            pools.free_mamba_slots.push(mamba_slot);
            paused.push_front(ps);
            break;
        };
        let read_res = pools
            .nvme_store
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing nvme store"))
            .and_then(|ns| ns.read_segment(ps.seg_info.seg_id));
        let (rbuf, rinfo) = match read_res {
            Ok(v) => v,
            Err(e) => {
                error!("Failed to resume paused req {} from NVMe: {e}", ps.req.req_id);
                let _ = ps.tx.send(StreamEvent::Error(format!("NVMe resume failed: {e}")));
                pools.free_logical_pages(&priv_pages, engine);
                pools.free_req_slots.push(req_slot);
                pools.free_mamba_slots.push(mamba_slot);
                pools.delete_nvme_segs(&[ps.seg_info.seg_id], metrics);
                if ps.radix_node != 0 {
                    pools.radix.dec_ref(ps.radix_node);
                }
                continue;
            }
        };
        let pages_len = rinfo.num_pages * (rinfo.bytes_per_page as usize);
        let imp_ok = engine
            .import_pages_from_host(
                &priv_pages,
                &rbuf.as_slice()[NVME_HEADER_BYTES..NVME_HEADER_BYTES + pages_len],
            )
            .and_then(|_| {
                engine.import_state_from_host(
                    mamba_slot,
                    &rbuf.as_slice()[NVME_HEADER_BYTES + pages_len
                        ..NVME_HEADER_BYTES + pages_len + rinfo.state_bytes],
                )
            });
        pools.delete_nvme_segs(&[ps.seg_info.seg_id], metrics);
        if let Err(e) = imp_ok {
            error!("Failed to import resumed req {} state/pages: {e}", ps.req.req_id);
            let _ = ps.tx.send(StreamEvent::Error(format!("NVMe import failed: {e}")));
            pools.free_logical_pages(&priv_pages, engine);
            pools.free_req_slots.push(req_slot);
            pools.free_mamba_slots.push(mamba_slot);
            if ps.radix_node != 0 {
                pools.radix.dec_ref(ps.radix_node);
            }
            continue;
        }
        let mut kv_pages = if ps.radix_node != 0 {
            pools.radix.collect_l1_prefix(ps.radix_node).0
        } else {
            Vec::new()
        };
        kv_pages.extend(priv_pages);
        metrics
            .nvme_restored_pages_total
            .fetch_add(rinfo.num_pages as u64, Ordering::Relaxed);
        pools.sync_nvme_metrics(metrics);
        let prompt_i32: Vec<i32> = ps.req.prompt_tokens.iter().map(|&t| t as i32).collect();
        info!(
            "Resumed decoding req {} (seq_len={}, {} private pages) from L3 NVMe seg {}",
            ps.req.req_id, ps.seq_len, rinfo.num_pages, ps.seg_info.seg_id
        );
        running.push(ActiveRequest {
            req: ps.req,
            tx: ps.tx,
            req_slot,
            mamba_slot,
            kv_pages,
            shared_page_count: ps.shared_page_count,
            radix_node: ps.radix_node,
            first_rows: ps.first_rows,
            cached_prefix_len: ps.cached_prefix_len,
            prefill_pos: ps.prefill_pos,
            seq_len: ps.seq_len,
            last_token_id: ps.last_token_id,
            completion_tokens: ps.completion_tokens,
            phase: ReqPhase::Decode,
            prompt_i32,
            vision_embeds_bf16: None,
            num_vision_tokens: 0,
            vis_consumed: 0,
            radix_ckpt_saved: ps.radix_ckpt_saved,
        });
    }
}

fn plain_text(req: &GenerationRequest) -> bool {
    req.positions_3d.is_none() && req.vision_images.is_empty() && req.radix_keys.is_none()
}

// Retain at most one state before the last question. Only split at a
// boundary that the unmodified forward pass would already have taken.
// The runtime owns the snapshot format (SWA, GDN, KDA, draft state, ...).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PrefixCheckpoints {
    step: Option<usize>,
}

impl PrefixCheckpoints {
    fn new(arch: i32, chunk: usize, slots: usize, setting: Option<&str>, hy4_enabled: bool) -> Self {
        use magnon_ffi::MagnonModelArch as Arch;
        // Leave room for the live state and the exact replay checkpoint.
        let step = if setting == Some("0") || slots < 3 || chunk == 0 {
            None
        } else if arch == Arch::Hy4Flash as i32 && hy4_enabled {
            Some(if chunk.is_multiple_of(4096) { 4096 } else { chunk })
        } else if arch == Arch::MuseGlimmer30B as i32
            // Qwen4 opts in explicitly to saving a second checkpoint.
            || (arch == Arch::Qwen435BNvfp4 as i32 && setting == Some("1"))
        {
            Some(chunk)
        } else {
            None
        };
        Self { step }
    }

    fn boundary(self, len: usize, cached: usize, page_size: usize) -> Option<usize> {
        const QUESTION_RESERVE: usize = 128;
        let step = self.step?;
        let available = len.checked_sub(cached + QUESTION_RESERVE)?;
        let pos = cached + available / step * step;
        (pos > cached && pos.is_multiple_of(page_size)).then_some(pos)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PrefillStep {
    Chunk,
    Checkpoint,
    Final,
}

fn aligned_checkpoint(len: usize, page_size: usize) -> usize {
    (len.saturating_sub(1) / page_size) * page_size
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Hy4Prefill {
    Off,
    Fixed128,
    Ragged,
}

impl Hy4Prefill {
    fn checkpoint_rows(self, req: &GenerationRequest, page_size: usize) -> u32 {
        if self == Self::Ragged && self.eligible(req) {
            aligned_checkpoint(req.prompt_tokens.len(), page_size) as u32
        } else {
            0
        }
    }

    fn eligible(self, req: &GenerationRequest) -> bool {
        let len = req.prompt_tokens.len();
        let supported = match self {
            Self::Off => false,
            Self::Fixed128 => len == 128,
            // M <= 16 uses the small-token kernel. A prompt of 496
            // contributes a 480-row checkpoint, leaving room for 32.
            Self::Ragged => (17..=496).contains(&len),
        };
        supported && plain_text(req)
    }

    // The last sibling has no peer left in the admission queue. Match its
    // checkpoint shape to the cold requests already admitted in this burst.
    fn has_checkpoint_peer(self, req: &GenerationRequest, running: &[ActiveRequest]) -> bool {
        self.eligible(req)
            && req.prompt_tokens.len() >= 32
            && running.iter().any(|ar| {
                ar.phase == ReqPhase::Prefill
                    && ar.prefill_pos == 0
                    && !ar.radix_ckpt_saved
                    && self.eligible(&ar.req)
                    && ar.req.prompt_tokens.starts_with(&req.prompt_tokens[..32])
            })
    }
}

// The same BF16 projection can round differently in different decode rows.
// Keep admission FIFO and move complete requests, including their reply channels,
// only at first decode. Cached and shorter neighbours affect row assignment
// even when they cannot share the expert dispatch.
fn order_hy4_first_decode(batch: &mut [ActiveRequest], mode: Hy4Prefill) {
    if batch.len() > 1
        && batch.iter().all(|ar| {
            ar.completion_tokens == 1
                && ar.req.prompt_tokens.len() <= 512
                && plain_text(&ar.req)
        })
        && batch.iter().any(|ar| mode.eligible(&ar.req))
    {
        batch.sort_by(|a, b| {
            a.req
                .prompt_tokens
                .cmp(&b.req.prompt_tokens)
                .then_with(|| a.req.sampling.seed.cmp(&b.req.sampling.seed))
        });
    }
}

// Mirrors hy4_prefill_group_limit in the engine, which also caps the size.
fn hy4_groups_prefill(group: Option<&str>, four: Option<&str>) -> bool {
    match group.filter(|g| !g.is_empty()) {
        Some(g) => g.trim().parse::<u32>().is_ok_and(|n| n >= 2),
        None => four.is_some_and(|v| v.starts_with('1')),
    }
}

fn hy4_interleave_tokens(arch: i32, tiered: bool, value: Option<&str>) -> usize {
    if !tiered || arch != magnon_ffi::MagnonModelArch::Hy4Flash as i32 {
        return 0;
    }
    value
        .and_then(|v| v.parse().ok())
        .filter(|&n| matches!(n, 512 | 1024 | 2048 | 4096 | 8192))
        .unwrap_or(0)
}

// A decode consisting only of reasoning delimiters can leave a text
// stream waiting across two prefills. Bound just the next one without
// changing token emission or depending on the HTTP consumer's timing.
fn hy4_followup_limit(limit: usize, accepted: &[i32]) -> usize {
    if !accepted.is_empty()
        && accepted
            .iter()
            .all(|&id| matches!(id, HY4_THINK_BEGIN | HY4_THINK_END))
    {
        limit.min(512)
    } else {
        limit
    }
}

// One dispatch per turn, including batched short prefills. Preserve both
// queues' relative order and move the reply channel with its request.
fn next_prefill(
    running: &mut [ActiveRequest],
    chunk_size: usize,
    limit: usize,
    decode_due: &mut bool,
) -> Option<(usize, usize)> {
    let first = running.iter().position(|r| r.phase == ReqPhase::Prefill);
    let mixed = limit != 0
        && first.is_some()
        && running.iter().any(|r| r.phase == ReqPhase::Decode)
        && running.iter().all(|r| plain_text(&r.req));
    if !mixed {
        *decode_due = false;
        return first.map(|idx| (idx, chunk_size));
    }
    *decode_due = !*decode_due;
    if *decode_due {
        first.map(|idx| (idx, chunk_size.min(limit)))
    } else {
        running.sort_by_key(|r| r.phase == ReqPhase::Prefill);
        None
    }
}

// A pause or cancellation during page reservation can shrink this prefix.
fn decode_prefix_len(running: &[ActiveRequest]) -> usize {
    running.partition_point(|r| r.phase == ReqPhase::Decode)
}

fn decode_slots_match(batch: &[ActiveRequest], results: &[MagnonStepResult]) -> bool {
    results.len() == batch.len()
        && results
            .iter()
            .zip(batch)
            .all(|(res, ar)| res.req_slot == ar.req_slot)
}

fn log_progress(
    epoch: Instant,
    start_us: u128,
    ar: &ActiveRequest,
    input: usize,
    before: usize,
    result: &MagnonStepResult,
) {
    let phase = if input == 0 { "decode" } else { "prefill" };
    let accepted = if input == 0 {
        result.num_accepted
    } else {
        i32::from(ar.prefill_pos == ar.req.prompt_tokens.len())
    };
    let ids = &result.accepted_tokens[..ar.completion_tokens - before];
    info!(
        "HY4_PROGRESS req_id={} t_us={} start_us={start_us} phase={phase} prompt={} cached={} input={input} emitted={} accepted={accepted} suffix={} bypass={} ids={ids:?}",
        ar.req.req_id,
        epoch.elapsed().as_micros(),
        ar.req.prompt_tokens.len(),
        ar.cached_prefix_len,
        ar.completion_tokens,
        result.used_suffix,
        result.used_bypass,
    );
}

fn quiet_window_us(hy4_burst: bool, pending: usize) -> u128 {
    if hy4_burst && !pending.is_multiple_of(4) {
        1500
    } else {
        350
    }
}

#[allow(clippy::too_many_arguments)]
fn run_scheduler_loop(
    engine: &mut EngineHandle,
    mut cmd_rx: mpsc::UnboundedReceiver<SchedulerCmd>,
    metrics: Arc<SchedulerMetrics>,
    spec: ModelRuntimeSpec,
    max_running: usize,
    max_mamba: usize,
    max_kv_pages: usize,
    l2_kv_pages: usize,
    l2_mamba_slots: usize,
    nvme_store: Option<NvmeKvStore>,
    nvme_bpp: u64,
    nvme_state_b: usize,
    chunk_size: usize,
    hy4_prefill: Hy4Prefill,
    prefix: PrefixCheckpoints,
    is_tiered: bool,
    interleave_tokens: usize,
    progress_epoch: Option<Instant>,
) {
    let mut decode_due = false;
    let mut next_limit = interleave_tokens;
    let page_size = spec.kv_page_size;
    let max_spec = spec.max_spec_tokens;
    let mut pools = PoolAllocator::new(
        max_running,
        max_mamba,
        max_kv_pages,
        l2_kv_pages,
        l2_mamba_slots,
        nvme_store,
        nvme_bpp,
        nvme_state_b,
        page_size,
    );
    // Hard per-request context cap matching GPU page table capacity (<= 1,048,576 tokens)
    let max_model_len: usize = (max_kv_pages * page_size).min(MAX_MODEL_LEN);
    // In-scheduler ViT embedding LRU cache: image_hash -> (last_use_tick, num_merged_tokens, embeds_bf16)
    let mut vit_cache: FxHashMap<u64, (u64, usize, Vec<u16>)> = FxHashMap::default();
    let mut vit_cache_tick: u64 = 0;
    const MAX_VIT_CACHE_ENTRIES: usize = 32;
    let mut waiting: VecDeque<(GenerationRequest, mpsc::UnboundedSender<StreamEvent>)> =
        VecDeque::new();
    let mut paused: VecDeque<PausedSession> = VecDeque::new();
    let mut running: Vec<ActiveRequest> = Vec::new();
    let mut ema_al: f64 = 0.0;
    let mut win_steps: u64 = 0;
    let mut win_spec_reqs: u64 = 0;
    let mut win_spec_acc: u64 = 0;
    let mut win_gen_toks: u64 = 0;
    let mut win_decode_s: f64 = 0.0;

    loop {
        // 1. If completely idle, block on channel recv (0% CPU/GPU usage!)
        if running.is_empty() && waiting.is_empty() && paused.is_empty() {
            metrics.running_reqs.store(0, Ordering::Relaxed);
            metrics.waiting_reqs.store(0, Ordering::Relaxed);
            match cmd_rx.blocking_recv() {
                Some(SchedulerCmd::Submit { req, tx }) => {
                    let is_short = req.prompt_tokens.len() <= 512 && req.vision_images.is_empty();
                    let is_128 = req.prompt_tokens.len() == 128;
                    let mut hy4_burst = hy4_prefill.eligible(&req);
                    waiting.push_back((req, tx));
                    // Only extend an incomplete Hy4 group while the GPU is idle.
                    // Preserve the normal quiet window and the 4.5 ms absolute cap.
                    if is_short {
                        let start = Instant::now();
                        let mut last_rx = start;
                        while waiting.len() < max_running
                            && start.elapsed().as_micros() < 4500
                            && last_rx.elapsed().as_micros()
                                < quiet_window_us(
                                    hy4_burst && (is_128 || waiting.len() > 1),
                                    waiting.len(),
                                )
                        {
                            let mut got_any = false;
                            while let Ok(cmd) = cmd_rx.try_recv() {
                                match cmd {
                                    SchedulerCmd::Submit { req, tx } => {
                                        hy4_burst = hy4_burst && hy4_prefill.eligible(&req);
                                        waiting.push_back((req, tx));
                                        got_any = true;
                                    }
                                    SchedulerCmd::FlushCache { reply } => {
                                        let freed = pools.flush_all_unreferenced(engine, &metrics);
                                        let _ = reply.send(freed);
                                    }
                                    SchedulerCmd::Shutdown => return,
                                }
                            }
                            if got_any {
                                last_rx = Instant::now();
                            } else {
                                std::thread::sleep(std::time::Duration::from_micros(80));
                            }
                        }
                    }
                }
                Some(SchedulerCmd::FlushCache { reply }) => {
                    let freed = pools.flush_all_unreferenced(engine, &metrics);
                    let _ = reply.send(freed);
                }
                Some(SchedulerCmd::Shutdown) | None => break,
            }
        }

        // 2. Non-blocking drain of all arrived commands
        let mut shutdown_req = false;
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                SchedulerCmd::Submit { req, tx } => waiting.push_back((req, tx)),
                SchedulerCmd::FlushCache { reply } => {
                    let freed = pools.flush_all_unreferenced(engine, &metrics);
                    let _ = reply.send(freed);
                }
                SchedulerCmd::Shutdown => shutdown_req = true,
            }
        }
        if shutdown_req {
            break;
        }

        // Drop disconnected waiting requests early and resume any paused NVMe sessions if capacity opened up
        waiting.retain(|(_, tx)| !tx.is_closed());
        if !paused.is_empty() {
            try_resume_paused_session(&mut paused, &mut running, &mut pools, engine, &metrics, max_running);
        }

        // 3. Admit waiting requests into running slots
        // Smart admission: if a cold-prefix request is already prefilling, wait until it checkpoints
        // so sibling requests sharing the same prompt hit the Radix cache cleanly!
        let has_cold_prefill = running
            .iter()
            .any(|r| r.phase == ReqPhase::Prefill && r.cached_prefix_len == 0 && !r.radix_ckpt_saved);

        let mut blocked_by = "max_running";
        while running.len() < max_running && !waiting.is_empty() {
            if has_cold_prefill {
                blocked_by = "cold_prefill";
                break;
            }
            let Some(req_slot) = pools.free_req_slots.pop() else {
                blocked_by = "request_slot";
                break;
            };
            let Some(mamba_slot) = pools.alloc_mamba_slot(engine, &metrics) else {
                pools.free_req_slots.push(req_slot);
                blocked_by = "state_slot";
                break;
            };
            let Some((mut req, tx)) = waiting.pop_front() else {
                pools.free_req_slots.push(req_slot);
                pools.free_mamba_slots.push(mamba_slot);
                break;
            };
            if req.prompt_tokens.is_empty() || req.max_tokens == 0 {
                pools.free_req_slots.push(req_slot);
                pools.free_mamba_slots.push(mamba_slot);
                let _ = tx.send(StreamEvent::Done {
                    finish_reason: FinishReason::Length,
                    prompt_tokens: req.prompt_tokens.len(),
                    cached_tokens: 0,
                    completion_tokens: 0,
                });
                continue;
            }
            if req.prompt_tokens.len() >= max_model_len {
                warn!(
                    "Rejecting oversized prompt for req {}: {} >= max_model_len {}",
                    req.req_id,
                    req.prompt_tokens.len(),
                    max_model_len
                );
                pools.free_req_slots.push(req_slot);
                pools.free_mamba_slots.push(mamba_slot);
                let _ = tx.send(StreamEvent::Error(format!(
                    "Prompt length ({} tokens) exceeds maximum supported context length ({} tokens)",
                    req.prompt_tokens.len(),
                    max_model_len
                )));
                continue;
            }
            let max_allowed_gen = max_model_len.saturating_sub(req.prompt_tokens.len());
            if req.max_tokens > max_allowed_gen {
                req.max_tokens = max_allowed_gen;
            }

            let is_multimodal = !req.vision_images.is_empty();
            let first_rows = hy4_prefill.checkpoint_rows(&req, page_size);
            let (matched_toks, radix_node, needs_l2_restore) = {
                let rkeys = req.radix_keys.as_deref().unwrap_or(&req.prompt_tokens);
                if !is_multimodal || req.radix_keys.is_some() {
                    pools.radix.match_with_rows(rkeys, first_rows)
                } else {
                    (0, 0, false)
                }
            };

            if needs_l2_restore && radix_node != 0 {
                if !restore_with_idle_retry(running.is_empty(), || {
                    pools.restore_prefix_to_l1(radix_node, engine, &metrics)
                }) {
                    pools.radix.dec_ref(radix_node);
                    pools.free_req_slots.push(req_slot);
                    pools.free_mamba_slots.push(mamba_slot);
                    if running.is_empty() {
                        let _ = tx.send(StreamEvent::Error(
                            "KV prefix restore failed after retry".into(),
                        ));
                        continue;
                    }
                    waiting.push_front((req, tx));
                    blocked_by = "prefix_restore";
                    break;
                }
            }
            let (shared_pages, ckpt_ms) = if radix_node != 0 {
                pools.radix.collect_l1_prefix(radix_node)
            } else {
                (Vec::new(), None)
            };

            let total_prompt_pages = (req.prompt_tokens.len() + page_size - 1) / page_size;
            let shared_cnt = shared_pages.len();
            let need_priv_pages = total_prompt_pages.saturating_sub(shared_cnt) + 2; // +2 decode headroom
            let Some(priv_pages) = pools.alloc_pages(need_priv_pages, engine, &metrics) else {
                // If no other requests are running and we still cannot fit after full eviction, reject
                // this single request cleanly instead of spinning at 100% CPU forever!
                if radix_node != 0 {
                    pools.radix.dec_ref(radix_node);
                }
                pools.free_req_slots.push(req_slot);
                pools.free_mamba_slots.push(mamba_slot);
                if running.is_empty() {
                    error!(
                        "Insufficient KV cache for solo req {} (need {} pages, max_kv_pages={})",
                        req.req_id, need_priv_pages, max_kv_pages
                    );
                    let _ = tx.send(StreamEvent::Error(format!(
                        "Insufficient GPU KV cache capacity for prompt ({} tokens)",
                        req.prompt_tokens.len()
                    )));
                    continue;
                }
                waiting.push_front((req, tx));
                blocked_by = "kv_pages";
                break;
            };

            let mut kv_pages = shared_pages;
            kv_pages.extend(priv_pages);

            // Prepare GPU state for `mamba_slot`
            let prep_res = if let Some(src_ms) = ckpt_ms {
                engine.clone_mamba_state(src_ms, mamba_slot)
            } else {
                engine.reset_req_slot(mamba_slot)
            };
            if let Err(e) = prep_res {
                error!("State init failed for req {}: {e}", req.req_id);
                let _ = tx.send(StreamEvent::Error(format!("GPU state init failed: {e}")));
                if kv_pages.len() > shared_cnt {
                    pools.free_logical_pages(&kv_pages[shared_cnt..], engine);
                }
                if radix_node != 0 {
                    pools.radix.dec_ref(radix_node);
                }
                pools.free_req_slots.push(req_slot);
                pools.free_mamba_slots.push(mamba_slot);
                continue;
            }

            // Encode only uncached vision images (using ViT LRU cache + skipping images fully inside matched Radix prefix!)
            let mut vis_embeds_all: Option<Vec<u16>> = None;
            let mut num_vis_toks = 0usize;
            let mut initial_vis_consumed = 0usize;
            if is_multimodal {
                let cached_vis_toks = req.prompt_tokens[..matched_toks]
                    .iter()
                    .filter(|&&t| spec.is_vision_pad(t))
                    .count();
                let mut combined = Vec::new();
                let mut ok = true;
                let mut img_vis_cursor = 0usize;
                let mut skipped_vis_toks = 0usize;
                for img in &req.vision_images {
                    let img_ntok = if img.num_merged_tokens > 0 {
                        img.num_merged_tokens
                    } else {
                        img.grid_t * (img.grid_h / 2) * (img.grid_w / 2)
                    };
                    if img_vis_cursor + img_ntok <= cached_vis_toks {
                        // Entire image is already in matched Radix KV prefix -> 0 ms ViT!
                        img_vis_cursor += img_ntok;
                        skipped_vis_toks += img_ntok;
                        continue;
                    }
                    vit_cache_tick += 1;
                    if let Some((last_t, ntok, emb)) = vit_cache.get_mut(&img.image_hash) {
                        *last_t = vit_cache_tick;
                        combined.extend_from_slice(emb);
                        num_vis_toks += *ntok;
                        img_vis_cursor += *ntok;
                        continue;
                    }
                    match engine.encode_vision(
                        &img.patches_bf16,
                        img.num_patches,
                        img.grid_t,
                        img.grid_h,
                        img.grid_w,
                    ) {
                        Ok((emb, ntok)) => {
                            if vit_cache.len() >= MAX_VIT_CACHE_ENTRIES {
                                if let Some((&old_k, _)) =
                                    vit_cache.iter().min_by_key(|(_, (t, _, _))| *t)
                                {
                                    vit_cache.remove(&old_k);
                                }
                            }
                            combined.extend_from_slice(&emb);
                            vit_cache.insert(img.image_hash, (vit_cache_tick, ntok, emb));
                            num_vis_toks += ntok;
                            img_vis_cursor += ntok;
                        }
                        Err(e) => {
                            let _ = tx.send(StreamEvent::Error(format!("Vision encode failed: {e}")));
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    if kv_pages.len() > shared_cnt {
                        pools.free_logical_pages(&kv_pages[shared_cnt..], engine);
                    }
                    if radix_node != 0 {
                        pools.radix.dec_ref(radix_node);
                    }
                    pools.free_req_slots.push(req_slot);
                    pools.free_mamba_slots.push(mamba_slot);
                    continue;
                }
                initial_vis_consumed = cached_vis_toks.saturating_sub(skipped_vis_toks);
                if !combined.is_empty() {
                    vis_embeds_all = Some(combined);
                }
            }

            metrics
                .total_prompt_tokens
                .fetch_add(req.prompt_tokens.len() as u64, Ordering::Relaxed);
            metrics
                .total_cached_tokens
                .fetch_add(matched_toks as u64, Ordering::Relaxed);

            let prompt_len = req.prompt_tokens.len();
            let prompt_i32: Vec<i32> = req.prompt_tokens.iter().map(|&t| t as i32).collect();
            let has_queued_prefix = !is_multimodal
                && prompt_len >= 32
                && waiting.iter().any(|(w, _)| {
                    w.vision_images.is_empty()
                        && w.prompt_tokens.len() >= 32
                        && w.prompt_tokens[..32] == req.prompt_tokens[..32]
                });
            let has_sibling_prefix = has_queued_prefix
                || (matched_toks == 0 && hy4_prefill.has_checkpoint_peer(&req, &running));
            // Let the first long prompt populate the tree before a sibling
            // reuses its state. Independent cold segments can run together.
            let will_cold_prefill = running.is_empty()
                && matched_toks == 0
                && !is_multimodal
                && prompt_len >= 256
                && (first_rows == 0
                    || waiting.iter().any(|(w, _)| {
                        hy4_prefill.checkpoint_rows(w, page_size) == first_rows
                            && w.prompt_tokens.starts_with(&req.prompt_tokens[..first_rows as usize])
                    }));
            let unmatched_tail = prompt_len.saturating_sub(matched_toks);
            let can_radix_key = !is_multimodal || req.radix_keys.is_some();
            // Always extend Radix checkpoint on multi-turn growth (>=128 new tokens) and multimodal prompts,
            // while still skipping tiny <=127-token concurrent tails (preserves bench_true_hh.py fast path!).
            let skip_radix_ckpt = !can_radix_key
                || if matched_toks > 0 {
                    unmatched_tail < 128
                } else {
                    prompt_len < 129 && !has_sibling_prefix
                };

            if let Some(epoch) = progress_epoch {
                info!(
                    "HY4_ADMIT req_id={} t_us={} prompt={prompt_len} cached={matched_toks} slot={req_slot}",
                    req.req_id,
                    epoch.elapsed().as_micros(),
                );
            }
            running.push(ActiveRequest {
                req,
                tx,
                req_slot,
                mamba_slot,
                kv_pages,
                shared_page_count: shared_cnt,
                radix_node,
                first_rows,
                cached_prefix_len: matched_toks,
                prefill_pos: matched_toks,
                seq_len: matched_toks,
                last_token_id: 0,
                completion_tokens: 0,
                phase: ReqPhase::Prefill,
                prompt_i32,
                vision_embeds_bf16: vis_embeds_all,
                num_vision_tokens: num_vis_toks,
                vis_consumed: initial_vis_consumed,
                radix_ckpt_saved: skip_radix_ckpt,
            });

            if will_cold_prefill {
                // Let this request run its prefill & populate the Radix prefix cache first!
                blocked_by = "cold_prefill";
                break;
            }
        }
        if let Some(epoch) = progress_epoch
            && let Some((req, _)) = waiting.front()
        {
            info!(
                "HY4_BLOCKED req_id={} t_us={} reason={blocked_by} waiting={}",
                req.req_id,
                epoch.elapsed().as_micros(),
                waiting.len(),
            );
        }

        metrics
            .running_reqs
            .store(running.len() as i64, Ordering::Relaxed);
        metrics
            .waiting_reqs
            .store(waiting.len() as i64, Ordering::Relaxed);
        metrics
            .used_kv_pages
            .store(pools.used_pages() as i64, Ordering::Relaxed);

        if running.is_empty() {
            continue;
        }

        // 4. Execute Prefill (Single-Pass Ragged Short Prefill, Fixed-W Batched Tail, OR Single Chunked Prefill!)
        let limit = std::mem::replace(&mut next_limit, interleave_tokens);
        if let Some((pf_idx, budget)) =
            next_prefill(&mut running, chunk_size, limit, &mut decode_due)
        {
            // Collect all text-only short prefill requests eligible for batched execution
            let short_pf_indices: Vec<usize> = running
                .iter()
                .enumerate()
                .filter(|(_, ar)| {
                    ar.phase == ReqPhase::Prefill
                        && !ar.tx.is_closed()
                        && ar.req.vision_images.is_empty()
                        && ar.req.positions_3d.is_none()
                        && (ar.req.prompt_tokens.len() - ar.prefill_pos) <= 512
                })
                .map(|(idx, _)| idx)
                .collect();

            let batch_limit = if decode_due { budget.min(2048) } else { 2048 };
            let mut batch_plan: Option<(Vec<(usize, usize)>, PrefillStep)> = None;
            if short_pf_indices.len() >= 2 {
                // Finish tails first, then prefill page-aligned checkpoints.
                // Never mix requests that sample with requests that only save state.
                for step in [PrefillStep::Final, PrefillStep::Checkpoint] {
                    let mut items = Vec::new();
                    let mut rows = 0;
                    for &i in &short_pf_indices {
                        let ar = &running[i];
                        let len = ar.req.prompt_tokens.len();
                        if len > 2048 {
                            continue;
                        }
                        let end = aligned_checkpoint(len, page_size);
                        let pending = !ar.radix_ckpt_saved && end >= 32 && ar.prefill_pos < end;
                        if pending != (step == PrefillStep::Checkpoint) {
                            continue;
                        }
                        let width = (if pending { end } else { len }) - ar.prefill_pos;
                        if (1..=512).contains(&width) && rows + width <= batch_limit {
                            items.push((i, width));
                            rows += width;
                        }
                    }
                    if items.len() >= 2 {
                        batch_plan = Some((items, step));
                        break;
                    }
                }

                // Only non-ckpt-pending requests fall into legacy Case A / Case B
                let no_ckpt_indices: Vec<usize> = short_pf_indices
                    .iter()
                    .copied()
                    .filter(|&i| {
                        let ar = &running[i];
                        let rem = ar.req.prompt_tokens.len() - ar.prefill_pos;
                        ar.radix_ckpt_saved || rem <= 64
                    })
                    .collect();

                // Case A: identical final tail 1..8 (e.g., long-context Radix prefix hits >2048!)
                if batch_plan.is_none() && no_ckpt_indices.len() >= 2 {
                    let r0 = running[no_ckpt_indices[0]].req.prompt_tokens.len()
                        - running[no_ckpt_indices[0]].prefill_pos;
                    if r0 >= 1 && r0 <= 8 {
                        let same_fin: Vec<(usize, usize)> = no_ckpt_indices
                            .iter()
                            .copied()
                            .filter(|&i| {
                                (running[i].req.prompt_tokens.len() - running[i].prefill_pos) == r0
                            })
                            .map(|i| (i, r0))
                            .collect();
                        if same_fin.len() >= 2 {
                            batch_plan = Some((same_fin, PrefillStep::Final));
                        }
                    }
                }
                // Case B: binary-chunked batched short prefill (fallback for >2048 ctx tails)
                if batch_plan.is_none() && no_ckpt_indices.len() >= 2 {
                    for &w_step in &[8usize, 4, 2, 1] {
                        let gt_w: Vec<(usize, usize)> = no_ckpt_indices
                            .iter()
                            .copied()
                            .filter(|&i| {
                                (running[i].req.prompt_tokens.len() - running[i].prefill_pos) > w_step
                            })
                            .map(|i| (i, w_step))
                            .collect();
                        if gt_w.len() >= 2 {
                            batch_plan = Some((gt_w, PrefillStep::Chunk));
                            break;
                        }
                    }
                }
                if batch_plan.is_none() && no_ckpt_indices.len() >= 2 {
                    let eq1: Vec<(usize, usize)> = no_ckpt_indices
                        .iter()
                        .copied()
                        .filter(|&i| {
                            (running[i].req.prompt_tokens.len() - running[i].prefill_pos) == 1
                        })
                        .map(|i| (i, 1))
                        .collect();
                    if eq1.len() >= 2 {
                        batch_plan = Some((eq1, PrefillStep::Final));
                    }
                }
            }

            if let Some((batch_items, step)) = batch_plan {
                let is_final_step = step == PrefillStep::Final;
                let prefill_reqs: Vec<MagnonPrefillReq> = batch_items
                    .iter()
                    .map(|&(idx, step_w)| {
                        let ar = &running[idx];
                        MagnonPrefillReq {
                            req_slot: ar.req_slot,
                            mamba_slot: ar.mamba_slot,
                            token_ids: unsafe { ar.prompt_i32.as_ptr().add(ar.prefill_pos) },
                            positions_3d: ptr::null(),
                            num_new_tokens: step_w as i32,
                            cached_prefix_len: ar.prefill_pos as i32,
                            kv_page_indices: ar.kv_pages.as_ptr(),
                            is_final_chunk: if is_final_step { 1 } else { 0 },
                            vision_embeds_bf16: ptr::null(),
                            num_vision_tokens: 0,
                            sampling: ar.req.sampling,
                        }
                    })
                    .collect();

                let mut done_list: Vec<(usize, FinishReason)> = Vec::new();
                let start = progress_epoch.map(|t| t.elapsed().as_micros());
                match engine.prefill_batch(&prefill_reqs) {
                    Ok(results) => {
                        for (&(idx, step_w), res) in batch_items.iter().zip(results.iter()) {
                            let ar = &mut running[idx];
                            let before = ar.completion_tokens;
                            ar.prefill_pos += step_w;
                            ar.seq_len = ar.prefill_pos;
                            if step == PrefillStep::Checkpoint && !ar.radix_ckpt_saved {
                                let plen = ar.req.prompt_tokens.len();
                                let aligned_ckpt = aligned_checkpoint(plen, page_size);
                                if ar.prefill_pos == aligned_ckpt && aligned_ckpt >= 32 {
                                    ar.radix_ckpt_saved = true;
                                    pools.save_checkpoint(ar, engine, &metrics);
                                }
                            }
                            if is_final_step {
                                let tok0 = res.accepted_tokens[0];
                                ar.last_token_id = tok0;
                                metrics
                                    .total_generation_tokens
                                    .fetch_add(1, Ordering::Relaxed);
                                if let Some(fr) = emit_token_event(
                                    ar,
                                    tok0,
                                    res.accepted_logprobs[0],
                                    &res.top_ids[0],
                                    &res.top_logprobs[0],
                                    &spec.eos_token_ids,
                                ) {
                                    done_list.push((idx, fr));
                                } else {
                                    ar.phase = ReqPhase::Decode;
                                }
                            }
                            if let (Some(epoch), Some(t)) = (progress_epoch, start) {
                                log_progress(epoch, t, ar, step_w, before, res);
                            }
                        }
                    }
                    Err(e) => {
                        error!("Batched prefill error: {e}");
                        for &(idx, _) in &batch_items {
                            let _ = running[idx]
                                .tx
                                .send(StreamEvent::Error(format!("Prefill failed: {e}")));
                            done_list.push((idx, FinishReason::Aborted));
                        }
                    }
                }
                done_list.sort_unstable_by_key(|(idx, _)| *idx);
                for &(idx, fr) in done_list.iter().rev() {
                    let ar = running.remove(idx);
                    finish_request(ar, fr, &mut pools, engine, &metrics);
                }
                if is_tiered {
                    if let Ok(ts) = engine.get_tiered_kv_stats() {
                        metrics.update_tiered_stats(&ts);
                    }
                }
                continue;
            }

            let mut finished_reason: Option<FinishReason> = None;
            {
                let ar = &mut running[pf_idx];
                if ar.tx.is_closed() {
                    finished_reason = Some(FinishReason::Aborted);
                } else {
                    let prompt_len = ar.req.prompt_tokens.len();
                    let aligned_ckpt = aligned_checkpoint(prompt_len, page_size);
                    let can_ckpt = !ar.radix_ckpt_saved
                        && (ar.req.vision_images.is_empty() || ar.req.radix_keys.is_some())
                        && aligned_ckpt >= 32
                        && ar.prefill_pos < aligned_ckpt;

                    let mut checkpoint = aligned_ckpt;
                    if can_ckpt && plain_text(&ar.req)
                        && let Some(pos) = prefix.boundary(prompt_len, ar.cached_prefix_len, page_size)
                        && pos > ar.prefill_pos
                    {
                        checkpoint = pos;
                    }
                    let target_end = (ar.prefill_pos + budget).min(if can_ckpt {
                        checkpoint
                    } else {
                        prompt_len
                    });
                    let cur = target_end - ar.prefill_pos;
                    let is_final = target_end == prompt_len;

                    // Slice 3D MRoPE positions if multimodal
                    let mut chunk_pos3d: Vec<i32> = Vec::new();
                    let pos3d_ptr = if let Some(ref p3) = ar.req.positions_3d {
                        if ar.prefill_pos == 0 && cur == prompt_len {
                            p3.as_ptr()
                        } else {
                            chunk_pos3d.resize(3 * cur, 0);
                            for ax in 0..3 {
                                let src_off = ax * prompt_len + ar.prefill_pos;
                                chunk_pos3d[ax * cur..(ax + 1) * cur]
                                    .copy_from_slice(&p3[src_off..src_off + cur]);
                            }
                            chunk_pos3d.as_ptr()
                        }
                    } else {
                        ptr::null()
                    };

                    // Slice vision embeds if any image_pad tokens fall in this chunk
                    let mut chunk_vis = 0usize;
                    let vis_ptr = if let Some(ref ve) = ar.vision_embeds_bf16 {
                        if ar.num_vision_tokens > ar.vis_consumed {
                            let cnt = ar.req.prompt_tokens[ar.prefill_pos..target_end]
                                .iter()
                                .filter(|&&t| spec.is_vision_pad(t))
                                .count();
                            if cnt > 0 {
                                chunk_vis = cnt.min(ar.num_vision_tokens - ar.vis_consumed);
                                unsafe { ve.as_ptr().add(ar.vis_consumed * spec.vision_hidden_size) }
                            } else {
                                ptr::null()
                            }
                        } else {
                            ptr::null()
                        }
                    } else {
                        ptr::null()
                    };

                    let prefill_req = MagnonPrefillReq {
                        req_slot: ar.req_slot,
                        mamba_slot: ar.mamba_slot,
                        token_ids: unsafe { ar.prompt_i32.as_ptr().add(ar.prefill_pos) },
                        positions_3d: pos3d_ptr,
                        num_new_tokens: cur as i32,
                        cached_prefix_len: ar.prefill_pos as i32,
                        kv_page_indices: ar.kv_pages.as_ptr(),
                        is_final_chunk: if is_final { 1 } else { 0 },
                        vision_embeds_bf16: vis_ptr,
                        num_vision_tokens: chunk_vis as i32,
                        sampling: ar.req.sampling,
                    };

                    let start = progress_epoch.map(|t| t.elapsed().as_micros());
                    match engine.prefill_batch(&[prefill_req]) {
                        Ok(results) => {
                            let before = ar.completion_tokens;
                            ar.vis_consumed += chunk_vis;
                            ar.prefill_pos = target_end;
                            ar.seq_len = target_end;

                            if can_ckpt && target_end == checkpoint {
                                // The intermediate state must not suppress the
                                // final checkpoint used for exact replays.
                                ar.radix_ckpt_saved = checkpoint == aligned_ckpt;
                                pools.save_checkpoint(ar, engine, &metrics);
                            }

                            if is_final {
                                let res: &MagnonStepResult = &results[0];
                                let tok0 = res.accepted_tokens[0];
                                ar.last_token_id = tok0;
                                metrics
                                    .total_generation_tokens
                                    .fetch_add(1, Ordering::Relaxed);
                                if let Some(fr) = emit_token_event(
                                    ar,
                                    tok0,
                                    res.accepted_logprobs[0],
                                    &res.top_ids[0],
                                    &res.top_logprobs[0],
                                    &spec.eos_token_ids,
                                ) {
                                    finished_reason = Some(fr);
                                } else {
                                    ar.phase = ReqPhase::Decode;
                                }
                            }
                            if let (Some(epoch), Some(t)) = (progress_epoch, start) {
                                log_progress(epoch, t, ar, cur, before, &results[0]);
                            }
                        }
                        Err(e) => {
                            error!("Prefill error for {}: {e}", ar.req.req_id);
                            let _ = ar.tx.send(StreamEvent::Error(format!("Prefill failed: {e}")));
                            finished_reason = Some(FinishReason::Aborted);
                        }
                    }
                }
            }
            if let Some(fr) = finished_reason {
                let ar = running.remove(pf_idx);
                finish_request(ar, fr, &mut pools, engine, &metrics);
            }
            if is_tiered {
                if let Ok(ts) = engine.get_tiered_kv_stats() {
                    metrics.update_tiered_stats(&ts);
                }
            }
            continue;
        }

        // 5. Batched Decode/Verify Step for ALL Decoding Requests (B = 1..32)!
        // First ensure each decoding request has enough KV pages for `seq_len + max_spec`!
        // If L1+L2 is full under high concurrency and L3 NVMe is enabled, preempt a peer to NVMe cleanly!
        let mut aborted_indices = Vec::new();
        let mut idx = 0usize;
        while idx < running.len() && running[idx].phase == ReqPhase::Decode {
            if running[idx].tx.is_closed() {
                aborted_indices.push((idx, FinishReason::Aborted));
                idx += 1;
                continue;
            }
            if running[idx].seq_len + max_spec > max_model_len {
                warn!(
                    "Request {} reached max_model_len ({}), finishing cleanly",
                    running[idx].req.req_id, max_model_len
                );
                aborted_indices.push((idx, FinishReason::Length));
                idx += 1;
                continue;
            }
            let need_pages = (running[idx].seq_len + max_spec + page_size - 1) / page_size;
            if running[idx].kv_pages.len() < need_pages {
                let max_req_pages = max_model_len / page_size;
                let extra = (need_pages - running[idx].kv_pages.len() + 4)
                    .min(max_req_pages.saturating_sub(running[idx].kv_pages.len()));
                if extra > 0 {
                    let mut got = pools.alloc_pages(extra, engine, &metrics);
                    let required = need_pages - running[idx].kv_pages.len();
                    if got.is_none() && extra > required {
                        got = pools.alloc_pages(required, engine, &metrics);
                    }
                    if got.is_none() && pause_victim_to_nvme(&mut running, &mut paused, &mut pools, engine, &metrics) {
                        // Restart scan since `running` shrank
                        aborted_indices.clear();
                        idx = 0;
                        continue;
                    }
                    if let Some(more) = got.take() {
                        running[idx].kv_pages.extend(more);
                    } else {
                        warn!("KV cache full, finishing request {} early", running[idx].req.req_id);
                        aborted_indices.push((idx, FinishReason::Length));
                    }
                } else {
                    aborted_indices.push((idx, FinishReason::Length));
                }
            }
            idx += 1;
        }
        for &(idx, fr) in aborted_indices.iter().rev() {
            let ar = running.remove(idx);
            finish_request(ar, fr, &mut pools, engine, &metrics);
        }
        let n_decode = decode_prefix_len(&running);
        if n_decode == 0 {
            continue;
        }
        let mixed = interleave_tokens != 0 && n_decode < running.len();
        let batch = &mut running[..n_decode];
        if hy4_prefill != Hy4Prefill::Off {
            order_hy4_first_decode(batch, hy4_prefill);
        }
        let decode_reqs: Vec<MagnonDecodeReq> = batch
            .iter()
            .map(|ar| MagnonDecodeReq {
                req_slot: ar.req_slot,
                mamba_slot: ar.mamba_slot,
                seq_len: ar.seq_len as i32,
                last_token_id: ar.last_token_id,
                kv_page_indices: ar.kv_pages.as_ptr(),
                kv_page_capacity: ar.kv_pages.len() as i32,
                sampling: ar.req.sampling,
            })
            .collect();

        let step_t0 = Instant::now();
        let decoded = engine.decode_batch(&decode_reqs).and_then(|results| {
            if interleave_tokens != 0 && !decode_slots_match(batch, &results) {
                anyhow::bail!("HY4 decode result slot mismatch");
            }
            Ok(results)
        });
        match decoded {
            Ok(results) => {
                let step_dt_s = step_t0.elapsed().as_secs_f64();
                let mut done_list: Vec<(usize, FinishReason)> = Vec::new();
                let mut step_gen_toks = 0u64;
                let mut step_spec_reqs = 0u64;
                let mut step_spec_acc = 0u64;
                let mut any_suffix_skip = false;
                let mut any_bypass = false;

                for (idx, (ar, res)) in batch.iter_mut().zip(results.iter()).enumerate() {
                    let before = ar.completion_tokens;
                    let n_acc = (res.num_accepted.clamp(1, max_spec as i32)) as usize;
                    ar.seq_len += n_acc;
                    if res.used_suffix != 0 {
                        any_suffix_skip = true;
                    }
                    if res.used_bypass != 0 {
                        any_bypass = true;
                    } else {
                        step_spec_reqs += 1;
                        step_spec_acc += n_acc as u64;
                    }

                    let mut req_done = None;
                    for k in 0..n_acc {
                        let tok = res.accepted_tokens[k];
                        ar.last_token_id = tok;
                        step_gen_toks += 1;
                        if let Some(fr) = emit_token_event(
                            ar,
                            tok,
                            res.accepted_logprobs[k],
                            &res.top_ids[k],
                            &res.top_logprobs[k],
                            &spec.eos_token_ids,
                        ) {
                            req_done = Some(fr);
                            break;
                        }
                    }
                    if let Some(epoch) = progress_epoch {
                        log_progress(
                            epoch,
                            step_t0.duration_since(epoch).as_micros(),
                            ar,
                            0,
                            before,
                            res,
                        );
                    }
                    if let Some(fr) = req_done {
                        done_list.push((idx, fr));
                    } else if mixed {
                        next_limit = hy4_followup_limit(next_limit, &res.accepted_tokens[..n_acc]);
                    }
                }

                metrics
                    .total_generation_tokens
                    .fetch_add(step_gen_toks, Ordering::Relaxed);
                if step_spec_reqs > 0 {
                    metrics
                        .total_verify_steps
                        .fetch_add(step_spec_reqs, Ordering::Relaxed);
                    metrics
                        .total_accepted_tokens
                        .fetch_add(step_spec_acc, Ordering::Relaxed);
                    let batch_al = step_spec_acc as f64 / step_spec_reqs as f64;
                    ema_al = if ema_al == 0.0 {
                        batch_al
                    } else {
                        0.85 * ema_al + 0.15 * batch_al
                    };
                    metrics
                        .ema_accept_len_x1000
                        .store((ema_al * 1000.0).round() as u64, Ordering::Relaxed);
                }
                if any_suffix_skip {
                    metrics.total_suffix_skips.fetch_add(1, Ordering::Relaxed);
                }
                if any_bypass {
                    metrics.total_bypass_steps.fetch_add(1, Ordering::Relaxed);
                }

                win_steps += 1;
                win_spec_reqs += step_spec_reqs;
                win_spec_acc += step_spec_acc;
                win_gen_toks += step_gen_toks;
                win_decode_s += step_dt_s;
                let should_log = win_steps >= 20 || (!done_list.is_empty() && win_steps >= 4);
                if should_log && win_decode_s > 0.0 {
                    let al = if win_spec_reqs > 0 {
                        win_spec_acc as f64 / win_spec_reqs as f64
                    } else {
                        1.0
                    };
                    let ar = if win_spec_reqs > 0 {
                        (al - 1.0).max(0.0) / (max_spec.saturating_sub(1).max(1) as f64)
                    } else {
                        0.0
                    };
                    let gen_tps = win_gen_toks as f64 / win_decode_s;
                    info!(
                        "Decode batch, #running-req: {}, accept len: {:.2}, accept rate: {:.2}, gen throughput (token/s): {:.2}",
                        n_decode, al, ar, gen_tps
                    );
                    win_steps = 0;
                    win_spec_reqs = 0;
                    win_spec_acc = 0;
                    win_gen_toks = 0;
                    win_decode_s = 0.0;
                }

                for &(idx, fr) in done_list.iter().rev() {
                    let ar = running.remove(idx);
                    finish_request(ar, fr, &mut pools, engine, &metrics);
                }
                if is_tiered && ((win_steps & 3) == 0 || !done_list.is_empty()) {
                    if let Ok(ts) = engine.get_tiered_kv_stats() {
                        metrics.update_tiered_stats(&ts);
                    }
                }
            }
            Err(e) => {
                error!("Batched decode_step failed: {e}");
                for ar in running.drain(..n_decode) {
                    let _ = ar.tx.send(StreamEvent::Error(format!("Decode failed: {e}")));
                    finish_request(ar, FinishReason::Aborted, &mut pools, engine, &metrics);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn prefix_restore_retry_is_bounded() {
        for (idle, succeeds_at, expected_calls, expected) in [
            (true, 1, 1, true),
            (true, 2, 2, true),
            (true, 3, 2, false),
            (false, 2, 1, false),
        ] {
            let mut calls = 0;
            let ok = restore_with_idle_retry(idle, || {
                calls += 1;
                calls == succeeds_at
            });
            assert_eq!((ok, calls), (expected, expected_calls));
        }
    }

    #[test]
    fn nvme_pause_must_leave_one_decoder_room_to_finish() {
        for (length, keep) in [(21760, false), (21504, true)] {
            let mut running: Vec<_> = (0..3).map(request).collect();
            for r in &mut running {
                r.req.max_tokens = 512;
                r.seq_len = length;
                r.shared_page_count = length / 16 - 1;
                r.kv_pages.resize(length / 16 + 2, 0);
                r.phase = ReqPhase::Decode;
            }
            let free = 4096 - 3 * (length / 16 + 2);
            assert_eq!(can_keep_paused_prefix(&running, free, 16, 8), keep);
            // Do not immediately import the same three pages when there is
            // still no space to grow the next decode batch.
            assert!(!can_resume_pages(3, 3, 2));
            assert!(can_resume_pages(3, 6, 2));
            assert!(can_resume_pages(3, 0, 0));
        }
    }

    #[test]
    fn quarantine_until_invalidation_completes() {
        let mut pool = PoolAllocator::new(1, 1, 3, 0, 0, None, 0, 0, 16);
        pool.free_pages.clear();
        pool.recycle_pages(&[1, 2], |_| anyhow::bail!("injected failure"));
        assert!(pool.free_pages.is_empty());
        assert_eq!(pool.quarantined, [1, 2]);
        pool.recycle_pages(&[0], |pages| {
            if pages == [1, 2] {
                anyhow::bail!("still busy");
            }
            Ok(())
        });
        assert_eq!(pool.free_pages, [0]);
        pool.recycle_pages(&[], |pages| {
            assert_eq!(pages, [1, 2]);
            Ok(())
        });
        pool.recycle_pages(&[], |_| panic!("released twice"));
        assert_eq!(pool.free_pages, [0, 1, 2]);
        assert!(pool.quarantined.is_empty());
    }

    fn hy4_checkpoint(len: usize, cached: usize, chunk: usize, page: usize) -> Option<usize> {
        PrefixCheckpoints::new(magnon_ffi::MagnonModelArch::Hy4Flash as i32, chunk, 3, None, true)
            .boundary(len, cached, page)
    }

    #[test]
    fn document_state_respects_native_boundaries_and_slot_budget() {
        use magnon_ffi::MagnonModelArch as Arch;
        for (model, page) in [(Arch::MuseGlimmer30B, 16), (Arch::Qwen435BNvfp4, 4)] {
            let arch = model as i32;
            let default = PrefixCheckpoints::new(arch, 8192, 3, None, true);
            assert_eq!(default.step.is_some(), model == Arch::MuseGlimmer30B);
            let policy = PrefixCheckpoints::new(arch, 8192, 3, Some("1"), false);
            assert_eq!(policy.boundary(4681, 0, page), None);
            assert_eq!(policy.boundary(8319, 0, page), None);
            assert_eq!(policy.boundary(8320, 0, page), Some(8192));
            assert_eq!(policy.boundary(9217, 8192, page), None);
            assert_eq!(policy.boundary(17920, 32, page), Some(16416));
            assert_eq!(aligned_checkpoint(9217, page), 9216);
            assert_eq!(PrefixCheckpoints::new(arch, 8192, 2, Some("1"), true).step, None);
            assert_eq!(PrefixCheckpoints::new(arch, 8192, 3, Some("0"), true).step, None);
            assert_eq!(PrefixCheckpoints::new(arch, 513, 3, Some("1"), true).boundary(700, 0, page), None);
        }
        assert_eq!(PrefixCheckpoints::new(-1, 8192, 3, Some("1"), true).step, None);
        assert_eq!(PrefixCheckpoints::new(Arch::Hy4Flash as i32, 8192, 3, Some("1"), false).step, None);
    }

    #[test]
    fn hy4_document_checkpoint_precedes_the_question() {
        // Prompt pairs from the long-context retrieval and summary suite.
        for (len, common, expected) in [
            (4681, 4649, 4096), (69794, 69762, 69632),
            (139561, 139529, 139264), (279066, 279034, 278528),
            (340574, 340542, 339968), (341034, 341002, 339968),
        ] {
            let pos = hy4_checkpoint(len, 0, 8192, 16).unwrap();
            assert_eq!(pos, expected);
            assert!(pos <= common);
            assert_eq!(hy4_checkpoint(len + 7, pos, 8192, 16), None);
        }
        assert_eq!(hy4_checkpoint(128, 0, 8192, 16), None);
        assert_eq!(hy4_checkpoint(8500, 0, 2048, 16), Some(8192));
        assert_eq!(hy4_checkpoint(4700, 4480, 8192, 16), None);
    }

    #[test]
    fn hy4_short_kv_pages_stay_with_their_projection_shape() {
        let mut tree = RadixPrefixTree::with_page_size(16);
        let mut tokens = vec![220; 145];
        let (a, ..) = tree.insert_with_rows(&tokens[..128], &[1, 2, 3, 4, 5, 6, 7, 8], 1, 0, 128);
        tree.dec_ref(a);
        // A shared first token page, with a different projection height.
        tokens[17] = 19;
        let pages = [9, 10, 11, 12, 13, 14, 15, 16, 17];
        let (b, dup, ..) = tree.insert_with_rows(&tokens[..144], &pages, 2, 0, 144);
        assert!(dup.is_empty());
        assert_eq!(tree.collect_l1_prefix(b), (pages.to_vec(), Some(2)));
        tree.dec_ref(b);
        let (matched, id, _) = tree.match_with_rows(&tokens, 144);
        assert_eq!((matched, id), (144, b));
        tree.dec_ref(id);
        tokens[17] = 220;
        let (matched, id, _) = tree.match_with_rows(&tokens[..129], 128);
        assert_eq!((matched, id), (128, a));
        tree.dec_ref(id);
        let (freed, states, ..) = tree.flush_unreferenced();
        assert_eq!((freed.len(), states.len()), (17, 2));
    }

    #[test]
    fn hy4_radix_branches_keep_both_snapshots_and_release_all_pages() {
        let mut tree = RadixPrefixTree::with_page_size(16);
        let mut tokens: Vec<_> = (0..4681).collect();
        let pages: Vec<_> = (0..292).collect();
        let mid = hy4_checkpoint(tokens.len(), 0, 8192, 16).unwrap();
        let (doc, ..) = tree.insert_and_lock(&tokens[..mid], &pages[..mid / 16], 0, 0);
        let (exact, dup, ..) = tree.insert_and_lock(&tokens[..4672], &pages, 1, mid / 16);
        assert!(dup.is_empty());
        tree.dec_ref(doc);
        tree.dec_ref(exact);
        let (hit, node, _) = tree.match_prefix_and_lock(&tokens);
        assert_eq!((hit, node), (4672, exact));
        tree.dec_ref(node);
        tokens[4649] += 1;
        let (hit, node, _) = tree.match_prefix_and_lock(&tokens);
        assert_eq!((hit, node), (mid, doc));
        let mut other = pages.clone();
        for p in &mut other[mid / 16..] {
            *p += 1000;
        }
        let (branch, dup, ..) = tree.insert_and_lock(&tokens[..4672], &other, 2, mid / 16);
        assert_eq!(dup, other[mid / 16..4649 / 16]);
        tree.dec_ref(node);
        tree.dec_ref(branch);
        tokens[10] += 1;
        assert_eq!(tree.match_prefix_and_lock(&tokens).0, 0);
        let (freed, slots, _, _) = tree.flush_unreferenced();
        assert_eq!(freed.len(), 294);
        assert_eq!(slots.len(), 3);
    }

    fn request(slot: i32) -> ActiveRequest {
        ActiveRequest {
            req: GenerationRequest {
                req_id: slot.to_string(),
                prompt_tokens: vec![slot as u32; 128],
                radix_keys: None,
                positions_3d: None,
                vision_images: vec![],
                max_tokens: 64,
                sampling: MagnonSamplingParams::default(),
                stop_token_ids: vec![],
            },
            tx: mpsc::unbounded_channel().0,
            req_slot: slot,
            mamba_slot: 10 + slot,
            kv_pages: vec![slot],
            shared_page_count: 0,
            radix_node: 0,
            first_rows: 0,
            cached_prefix_len: 0,
            prefill_pos: 128,
            seq_len: 128,
            last_token_id: slot,
            completion_tokens: 1,
            phase: ReqPhase::Decode,
            prompt_i32: vec![],
            vision_embeds_bf16: None,
            num_vision_tokens: 0,
            vis_consumed: 0,
            radix_ckpt_saved: true,
        }
    }

    #[test]
    fn hy4_marker_only_decode_shortens_one_mixed_turn() {
        assert_eq!(hy4_followup_limit(4096, &[120029]), 512);
        assert_eq!(hy4_followup_limit(4096, &[120030]), 512);
        assert_eq!(hy4_followup_limit(8192, &[120029, 120030]), 512);
        assert_eq!(hy4_followup_limit(4096, &[120030, 42]), 4096);
        assert_eq!(hy4_followup_limit(4096, &[]), 4096);
        assert_eq!(hy4_followup_limit(0, &[120030]), 0);
        assert_eq!(hy4_followup_limit(512, &[42]), 512);
    }

    #[test]
    fn hy4_interleave_is_opt_in_for_tiered_hy4() {
        use magnon_ffi::MagnonModelArch as Arch;
        let hy4 = Arch::Hy4Flash as i32;
        for setting in [
            None,
            Some("0"),
            Some("1"),
            Some("513"),
            Some("65536"),
            Some("a"),
        ] {
            assert_eq!(hy4_interleave_tokens(hy4, true, setting), 0);
        }
        for limit in [512, 1024, 2048, 4096, 8192] {
            let text = limit.to_string();
            assert_eq!(hy4_interleave_tokens(hy4, true, Some(&text)), limit);
        }
        assert_eq!(hy4_interleave_tokens(hy4, false, Some("512")), 0);
        for model in [Arch::MuseGlimmer30B, Arch::Qwen435BNvfp4] {
            assert_eq!(hy4_interleave_tokens(model as i32, true, Some("512")), 0);
        }
    }

    #[test]
    fn hy4_interleave_only_caps_mixed_plain_text() {
        let mut due = false;
        let mut batch = [request(1), request(2)];
        assert_eq!(next_prefill(&mut [], 8192, 512, &mut due), None);
        assert_eq!(next_prefill(&mut batch, 8192, 512, &mut due), None);
        batch[0].phase = ReqPhase::Prefill;
        batch[1].phase = ReqPhase::Prefill;
        assert_eq!(
            next_prefill(&mut batch, 8192, 512, &mut due),
            Some((0, 8192))
        );
        batch[0].phase = ReqPhase::Decode;
        assert_eq!(next_prefill(&mut batch, 8192, 0, &mut due), Some((1, 8192)));
        batch[0].req.positions_3d = Some(vec![0; 384]);
        assert_eq!(
            next_prefill(&mut batch, 8192, 512, &mut due),
            Some((1, 8192))
        );
        batch[0].req.positions_3d = None;
        batch[1].req.radix_keys = Some(vec![]);
        assert_eq!(
            next_prefill(&mut batch, 8192, 512, &mut due),
            Some((1, 8192))
        );
        batch[1].req.radix_keys = None;
        assert!(!due);
        assert_eq!(
            next_prefill(&mut batch, 2048, 8192, &mut due),
            Some((1, 2048))
        );
        assert!(due);
    }

    #[test]
    fn hy4_interleave_bounds_both_phases_and_keeps_checkpoint() {
        let mut due = false;
        let mut batch = [request(7), request(2), request(9)];
        for ar in &mut batch[..2] {
            ar.phase = ReqPhase::Prefill;
            ar.prefill_pos = 0;
            ar.req.prompt_tokens.resize(4681, 1);
        }
        let mut events = vec![];
        let mut clock = 0;
        for _ in 0..20 {
            match next_prefill(&mut batch, 8192, 512, &mut due) {
                Some((idx, budget)) => {
                    let ar = &mut batch[idx];
                    let len = ar.req.prompt_tokens.len();
                    let end = hy4_checkpoint(len, 0, 8192, 16)
                        .filter(|&p| p > ar.prefill_pos)
                        .unwrap_or_else(|| aligned_checkpoint(len, 16));
                    ar.prefill_pos = (ar.prefill_pos + budget).min(end);
                    clock += 7;
                    events.push((clock, ar.prefill_pos));
                }
                None => {
                    assert_eq!(batch[0].req_slot, 9);
                    assert_eq!(batch[1].req_slot, 7);
                    assert_eq!(batch[2].req_slot, 2);
                    clock += 2;
                }
            }
        }
        assert_eq!(events.len(), 10);
        assert!(events.windows(2).all(|w| w[1].0 - w[0].0 == 9));
        assert_eq!(events[7].1, 4096);
        assert_eq!(events[9].1, 4672);
    }

    #[test]
    fn hy4_interleave_rebuilds_decode_batch_after_removal() {
        let mut batch = vec![request(5), request(4), request(7), request(2), request(6)];
        batch[0].phase = ReqPhase::Prefill;
        batch[2].phase = ReqPhase::Prefill;
        let mut due = true;
        assert_eq!(next_prefill(&mut batch, 8192, 512, &mut due), None);
        assert_eq!(decode_prefix_len(&batch), 3);
        // Preempt the newest decode, then cancel the oldest.
        assert_eq!(batch.remove(2).req_slot, 6);
        assert_eq!(batch.remove(0).req_slot, 4);
        let n = decode_prefix_len(&batch);
        assert_eq!(n, 1);
        assert_eq!((batch[0].req_slot, batch[0].mamba_slot), (2, 12));
        // A decode error must finish only the participating requests.
        batch.drain(..n);
        assert_eq!(decode_prefix_len(&batch), 0);
        assert_eq!(
            next_prefill(&mut batch, 8192, 512, &mut due),
            Some((0, 8192))
        );
        assert_eq!((batch[0].req_slot, batch[1].req_slot), (5, 7));
    }

    #[test]
    fn hy4_interleave_handles_new_prefills_and_reversed_completions() {
        let mut batch = vec![request(1), request(7), request(4)];
        let mut due = false;
        for slot in 9..16 {
            let mut cold = request(slot);
            cold.phase = ReqPhase::Prefill;
            batch.push(cold);
            assert_eq!(
                next_prefill(&mut batch, 8192, 1024, &mut due),
                Some((3, 1024))
            );
            // Another short prefill arrives after a long chunk.
            let mut tail = request(slot + 10);
            tail.phase = ReqPhase::Prefill;
            batch.push(tail);
            assert_eq!(next_prefill(&mut batch, 8192, 1024, &mut due), None);
            let n = decode_prefix_len(&batch);
            assert_eq!(n, 3);
            let mut results: Vec<_> = batch[..n]
                .iter()
                .map(|ar| MagnonStepResult {
                    req_slot: ar.req_slot,
                    ..Default::default()
                })
                .collect();
            assert!(decode_slots_match(&batch[..n], &results));
            results.swap(0, 1);
            assert!(!decode_slots_match(&batch[..n], &results));
            assert!(!decode_slots_match(&batch[..n], &results[..0]));
            // Cancel both prefills in reverse order. The next arrival starts a fresh turn.
            assert_eq!(batch.pop().unwrap().req_slot, slot + 10);
            assert_eq!(batch.pop().unwrap().req_slot, slot);
        }
    }

    #[test]
    fn hy4_first_decode_handles_short_tails_without_reordering_active_requests() {
        let mut peer = [request(0)];
        let mut sibling = request(1);
        sibling.req.prompt_tokens[..32].fill(0);
        assert!(!Hy4Prefill::Fixed128.has_checkpoint_peer(&sibling.req, &peer));
        peer[0].phase = ReqPhase::Prefill;
        peer[0].prefill_pos = 0;
        peer[0].radix_ckpt_saved = false;
        assert!(Hy4Prefill::Fixed128.has_checkpoint_peer(&sibling.req, &peer));
        sibling.req.prompt_tokens[31] = 2;
        assert!(!Hy4Prefill::Fixed128.has_checkpoint_peer(&sibling.req, &peer));

        sibling.req.prompt_tokens.truncate(24);
        assert!(!Hy4Prefill::Ragged.has_checkpoint_peer(&sibling.req, &peer));
        sibling.req.prompt_tokens.resize(77, 0);
        assert!(Hy4Prefill::Ragged.has_checkpoint_peer(&sibling.req, &peer));
        assert!(!Hy4Prefill::Fixed128.has_checkpoint_peer(&sibling.req, &peer));
        let mut mixed = [request(2), request(0), request(1)];
        for (ar, len) in mixed.iter_mut().zip([35, 97, 161]) {
            ar.req.prompt_tokens.resize(len, 0);
        }
        order_hy4_first_decode(&mut mixed, Hy4Prefill::Ragged);
        assert_eq!(mixed.map(|ar| ar.req_slot), [0, 1, 2]);

        let mut batch = [request(2), request(0), request(1)];
        for ar in &mut batch {
            ar.cached_prefix_len = 112;
        }
        order_hy4_first_decode(&mut batch, Hy4Prefill::Fixed128);
        assert_eq!(batch[0].req_slot, 0);
        let mut batch = [request(2), request(0), request(1)];
        batch[1].completion_tokens = 2;
        order_hy4_first_decode(&mut batch, Hy4Prefill::Fixed128);
        assert_eq!(batch[0].req_slot, 2);
        batch[1].completion_tokens = 1;
        batch[1].req.positions_3d = Some(vec![0; 384]);
        order_hy4_first_decode(&mut batch, Hy4Prefill::Fixed128);
        assert_eq!(batch[0].req_slot, 2);
        batch[1].req.positions_3d = None;
        batch[1].req.radix_keys = Some(vec![0; 128]);
        order_hy4_first_decode(&mut batch, Hy4Prefill::Fixed128);
        assert_eq!(batch[0].req_slot, 2);
        batch[1].req.radix_keys = None;
        batch[1].req.prompt_tokens.resize(513, 0);
        order_hy4_first_decode(&mut batch, Hy4Prefill::Fixed128);
        assert_eq!(batch[0].req_slot, 2);
        for ar in &mut batch {
            ar.req.prompt_tokens.truncate(127);
        }
        order_hy4_first_decode(&mut batch, Hy4Prefill::Fixed128);
        assert_eq!(batch[0].req_slot, 2);
        batch[0].req.prompt_tokens.push(2);
        batch[2].req.prompt_tokens.push(1);
        order_hy4_first_decode(&mut batch, Hy4Prefill::Fixed128);
        for (i, ar) in batch.iter().enumerate() {
            assert_eq!(ar.req.prompt_tokens[0], i as u32);
            assert_eq!(ar.req_slot, i as i32);
            assert_eq!(ar.mamba_slot, 10 + i as i32);
            assert_eq!(ar.kv_pages, [i as i32]);
        }
        batch[0].req.prompt_tokens = batch[1].req.prompt_tokens.clone();
        batch[0].req.sampling.seed = 42;
        order_hy4_first_decode(&mut batch, Hy4Prefill::Fixed128);
        assert_eq!(batch[0].req_slot, 1);
        assert_eq!(batch[1].req_slot, 0);
    }

    #[test]
    fn hy4_waits_only_for_incomplete_groups() {
        for n in 1..=16 {
            assert_eq!(super::quiet_window_us(false, n), 350);
            assert_eq!(
                super::quiet_window_us(true, n),
                if n % 4 == 0 { 350 } else { 1500 }
            );
        }
    }

    use super::*;

    #[test]
    fn radix_concurrent_edge_split_zero_leak() {
        let mut tree = RadixPrefixTree::with_page_size(16);
        // Req A inserts 3 pages [P0, P1, P2_A] and stays pinned (ref_count=1)
        let mut tok_a: Vec<u32> = (0..32).collect();
        tok_a.extend(100..116);
        let (node_a, dup_a, _, _, _) = tree.insert_and_lock(&tok_a, &[10, 11, 12], 0, 0);
        assert!(dup_a.is_empty());

        // Req B concurrently inserts [P0, P1, P2_B], splitting node_a while node_a is pinned!
        let mut tok_b: Vec<u32> = (0..32).collect();
        tok_b.extend(200..216);
        let (node_b, dup_b, _, _, _) = tree.insert_and_lock(&tok_b, &[20, 21, 22], 1, 0);
        assert_eq!(dup_b, vec![20, 21]);

        // Both requests finish -> dec_ref on their held handles must bring EVERY node to ref_count=0!
        tree.dec_ref(node_a);
        tree.dec_ref(node_b);

        let (p1, m1, p2, m2) = tree.flush_unreferenced();
        assert_eq!(p1.len(), 4, "All 4 unique pages (10,11,12,22) must be reclaimed");
        assert_eq!(m1.len(), 2, "Both mamba slots must be reclaimed");
        assert!(p2.is_empty() && m2.is_empty());
        assert!(
            tree.nodes.iter().skip(1).all(|n| !n.alive),
            "No leaked live nodes after flush_unreferenced"
        );
    }
}
