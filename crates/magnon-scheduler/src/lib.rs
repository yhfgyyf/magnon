//! Continuous Batching Scheduler + 4-Token-Page Radix Prefix Cache
//! (KV pages + GDN/PLE/QSA/DFlash2/Suffix mamba_slot checkpoints).

use anyhow::Result;
use magnon_ffi::{
    EngineHandle, MagnonDecodeReq, MagnonEngineConfig, MagnonPrefillReq, MagnonSamplingParams,
    MagnonStepResult,
};
use rustc_hash::FxHashMap;
use std::collections::VecDeque;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::time::Instant;
use tokio::sync::{mpsc, oneshot};
use tracing::{error, info, warn};

pub const KV_PAGE_SIZE: usize = 4;
pub const QWEN4_EOS_IM_END: u32 = 248044;
pub const QWEN4_EOS_ENDOFTEXT: u32 = 248046;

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
    pub patches_bf16: Vec<u16>,
    pub num_patches: usize,
    pub grid_t: usize,
    pub grid_h: usize,
    pub grid_w: usize,
}

#[derive(Debug, Clone)]
pub struct GenerationRequest {
    pub req_id: String,
    pub prompt_tokens: Vec<u32>,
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
}

impl SchedulerMetrics {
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
        if al > 1.0 { ((al - 1.0) / 7.0).clamp(0.0, 1.0) } else { 0.0 }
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
             magnon_auto_bypass_steps_total {byp}\n"
        )
    }
}

/// 4-Token-Page Radix Prefix Tree for Hybrid GDN+PLE+QSA+DFlash2 Prefix Reuse.
/// Every node edge holds `k` full 4-token pages (`page_keys: Vec<[u32; 4]>`, `kv_pages: Vec<i32>`).
/// Only checkpoints with `mamba_slot: Some(ms)` are returned as match targets (100% lossless hybrid state!).
struct RadixNode {
    page_keys: Vec<[u32; 4]>,
    kv_pages: Vec<i32>,
    mamba_slot: Option<i32>,
    children: FxHashMap<[u32; 4], usize>,
    parent: Option<usize>,
    ref_count: u32,
    last_access: u64,
    alive: bool,
}

pub struct RadixPrefixTree {
    nodes: Vec<RadixNode>,
    clock: u64,
}

impl Default for RadixPrefixTree {
    fn default() -> Self {
        Self::new()
    }
}

impl RadixPrefixTree {
    pub fn new() -> Self {
        Self {
            nodes: vec![RadixNode {
                page_keys: Vec::new(),
                kv_pages: Vec::new(),
                mamba_slot: None,
                children: FxHashMap::default(),
                parent: None,
                ref_count: 1, // root is pinned forever
                last_access: 0,
                alive: true,
            }],
            clock: 1,
        }
    }

    fn to_page_keys(tokens: &[u32]) -> Vec<[u32; 4]> {
        let n_pages = tokens.len() / KV_PAGE_SIZE;
        let mut out = Vec::with_capacity(n_pages);
        for p in 0..n_pages {
            let b = p * 4;
            out.push([tokens[b], tokens[b + 1], tokens[b + 2], tokens[b + 3]]);
        }
        out
    }

    /// Match longest 4-token-aligned prefix that ends at a valid `mamba_slot` checkpoint,
    /// strictly leaving at least 1 token uncached (`max_pages = (query.len()-1)/4`).
    /// Increments `ref_count` along the matched path (caller MUST call `dec_ref(node_id)` on finish!).
    pub fn match_prefix_and_lock(&mut self, query: &[u32]) -> (usize, Vec<i32>, Option<i32>, usize) {
        if query.len() < KV_PAGE_SIZE + 1 {
            return (0, Vec::new(), None, 0);
        }
        let max_pages = (query.len() - 1) / KV_PAGE_SIZE;
        let keys = Self::to_page_keys(&query[..max_pages * KV_PAGE_SIZE]);

        self.clock += 1;
        let now = self.clock;
        let mut cur = 0usize;
        let mut p_idx = 0usize;
        let mut acc_pages: Vec<i32> = Vec::new();
        let mut best_pages_len = 0usize;
        let mut best_mamba: Option<i32> = None;
        let mut best_node = 0usize;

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
            acc_pages.extend_from_slice(&self.nodes[child_id].kv_pages);
            p_idx += common;
            cur = child_id;
            if let Some(ms) = self.nodes[cur].mamba_slot {
                best_pages_len = acc_pages.len();
                best_mamba = Some(ms);
                best_node = cur;
            }
        }

        if best_node == 0 || best_mamba.is_none() {
            return (0, Vec::new(), None, 0);
        }

        acc_pages.truncate(best_pages_len);
        self.inc_ref(best_node);
        (best_pages_len * KV_PAGE_SIZE, acc_pages, best_mamba, best_node)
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

    /// Insert a full 4-token-aligned prefix checkpoint `(tokens, kv_pages, mamba_slot)`.
    /// Returns `(node_id, unused_duplicate_pages, replaced_mamba_slot)` where `unused_duplicate_pages`
    /// are any input pages that overlapped an already-cached edge (caller should free them only if
    /// they were NOT already shared!). Caller gets `ref_count += 1` on `node_id`!
    pub fn insert_and_lock(
        &mut self,
        tokens: &[u32],
        kv_pages: &[i32],
        mamba_slot: i32,
        already_shared_pages: usize,
    ) -> (usize, Vec<i32>, Option<i32>) {
        let keys = Self::to_page_keys(tokens);
        debug_assert_eq!(keys.len(), kv_pages.len());
        if keys.is_empty() {
            return (0, Vec::new(), Some(mamba_slot));
        }

        self.clock += 1;
        let now = self.clock;
        let mut cur = 0usize;
        let mut p_idx = 0usize;
        let mut dup_private_pages = Vec::new();
        let mut replaced_mamba = None;

        while p_idx < keys.len() {
            let first_key = keys[p_idx];
            if let Some(&child_id) = self.nodes[cur].children.get(&first_key) {
                let common = self.nodes[child_id]
                    .page_keys
                    .iter()
                    .zip(&keys[p_idx..])
                    .take_while(|(a, b)| a == b)
                    .count();
                // Any pages in [p_idx .. p_idx + common) that were privately allocated by this req are duplicates!
                for k in p_idx..(p_idx + common) {
                    if k >= already_shared_pages && kv_pages[k] != self.nodes[child_id].kv_pages[k - p_idx] {
                        dup_private_pages.push(kv_pages[k]);
                    }
                }
                if common == self.nodes[child_id].page_keys.len() {
                    self.nodes[child_id].last_access = now;
                    p_idx += common;
                    cur = child_id;
                    if p_idx == keys.len() {
                        if let Some(old_ms) = self.nodes[cur].mamba_slot {
                            // Keep existing checkpoint slot; return new mamba_slot to caller!
                            let _ = old_ms;
                            replaced_mamba = Some(mamba_slot);
                        } else {
                            self.nodes[cur].mamba_slot = Some(mamba_slot);
                        }
                    }
                    continue;
                }

                // Split existing edge at `common`
                let split_id = self.nodes.len();
                let rem_keys = self.nodes[child_id].page_keys.split_off(common);
                let rem_pages = self.nodes[child_id].kv_pages.split_off(common);
                let old_children = std::mem::take(&mut self.nodes[child_id].children);
                let old_mamba = self.nodes[child_id].mamba_slot.take();
                let old_ref = self.nodes[child_id].ref_count;
                let rem_first = rem_keys[0];

                for &grandchild in old_children.values() {
                    self.nodes[grandchild].parent = Some(split_id);
                }
                self.nodes.push(RadixNode {
                    page_keys: rem_keys,
                    kv_pages: rem_pages,
                    mamba_slot: old_mamba,
                    children: old_children,
                    parent: Some(child_id),
                    ref_count: old_ref,
                    last_access: now,
                    alive: true,
                });
                self.nodes[child_id].children.insert(rem_first, split_id);

                p_idx += common;
                cur = child_id;
                if p_idx == keys.len() {
                    self.nodes[cur].mamba_slot = Some(mamba_slot);
                }
            } else {
                let new_id = self.nodes.len();
                self.nodes.push(RadixNode {
                    page_keys: keys[p_idx..].to_vec(),
                    kv_pages: kv_pages[p_idx..].to_vec(),
                    mamba_slot: Some(mamba_slot),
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
        (cur, dup_private_pages, replaced_mamba)
    }

    /// Evict ONE LRU unreferenced leaf node -> returns freed `(kv_pages, mamba_slot)`.
    pub fn evict_one_lru(&mut self) -> Option<(Vec<i32>, Option<i32>)> {
        let mut best_id = None;
        let mut best_ts = u64::MAX;
        for (id, n) in self.nodes.iter().enumerate().skip(1) {
            if n.alive && n.ref_count == 0 && n.children.is_empty() && n.last_access < best_ts {
                best_ts = n.last_access;
                best_id = Some(id);
            }
        }
        let id = best_id?;
        self.remove_leaf(id)
    }

    /// Evict ONE LRU node that specifically owns a `mamba_slot` (may clear `mamba_slot` on an internal node
    /// or evict a leaf) -> returns freed `(kv_pages, Some(mamba_slot))`.
    pub fn evict_one_mamba_slot(&mut self) -> Option<(Vec<i32>, i32)> {
        // Prefer evicting an unreferenced leaf with a mamba_slot first
        let mut best_leaf = None;
        let mut best_leaf_ts = u64::MAX;
        let mut best_any = None;
        let mut best_any_ts = u64::MAX;

        for (id, n) in self.nodes.iter().enumerate().skip(1) {
            if !n.alive || n.mamba_slot.is_none() || n.ref_count > 0 {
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

        if let Some(lid) = best_leaf {
            let (pages, ms) = self.remove_leaf(lid)?;
            if let Some(m) = ms {
                return Some((pages, m));
            }
        }
        if let Some(aid) = best_any {
            if let Some(m) = self.nodes[aid].mamba_slot.take() {
                return Some((Vec::new(), m));
            }
        }
        None
    }

    fn remove_leaf(&mut self, id: usize) -> Option<(Vec<i32>, Option<i32>)> {
        if id == 0 || !self.nodes[id].alive || !self.nodes[id].children.is_empty() || self.nodes[id].ref_count > 0 {
            return None;
        }
        let parent_id = self.nodes[id].parent.unwrap_or(0);
        if let Some(&first_k) = self.nodes[id].page_keys.first() {
            self.nodes[parent_id].children.remove(&first_k);
        }
        self.nodes[id].alive = false;
        let pages = std::mem::take(&mut self.nodes[id].kv_pages);
        let ms = self.nodes[id].mamba_slot.take();
        self.nodes[id].page_keys.clear();
        Some((pages, ms))
    }

    /// Flush all unreferenced nodes, returning all freed `(kv_pages, mamba_slots)`.
    pub fn flush_unreferenced(&mut self) -> (Vec<i32>, Vec<i32>) {
        let mut pages = Vec::new();
        let mut mambas = Vec::new();
        while let Some((p, m)) = self.evict_one_lru() {
            pages.extend(p);
            if let Some(ms) = m {
                mambas.push(ms);
            }
        }
        // Also detach any unreferenced internal mamba slots if children are still referenced
        for n in self.nodes.iter_mut().skip(1) {
            if n.alive && n.ref_count == 0 {
                if let Some(ms) = n.mamba_slot.take() {
                    mambas.push(ms);
                }
            }
        }
        (pages, mambas)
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

/// Cloneable async handle to submit generation requests to the dedicated GPU engine thread.
#[derive(Clone)]
pub struct SchedulerHandle {
    cmd_tx: mpsc::UnboundedSender<SchedulerCmd>,
    pub metrics: Arc<SchedulerMetrics>,
    pub max_kv_tokens: i64,
    pub max_running_requests: usize,
}

impl SchedulerHandle {
    pub fn spawn(mut engine: EngineHandle, cfg: MagnonEngineConfig) -> Result<Self> {
        let stats = engine.get_stats()?;
        let max_kv_tokens = stats.max_kv_tokens;
        let max_kv_pages = (max_kv_tokens / KV_PAGE_SIZE as i64).max(1024) as usize;
        let max_running = cfg.max_running_requests.clamp(1, 32) as usize;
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

        let metrics = Arc::new(SchedulerMetrics::default());
        metrics.total_kv_pages.store(max_kv_pages as i64, Ordering::Relaxed);

        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
        let m_clone = Arc::clone(&metrics);

        std::thread::Builder::new()
            .name("magnon-gpu-scheduler".to_owned())
            .spawn(move || {
                run_scheduler_loop(
                    &mut engine,
                    cmd_rx,
                    m_clone,
                    max_running,
                    max_mamba,
                    max_kv_pages,
                    chunk_size,
                );
            })?;

        info!(
            "Magnon Scheduler started: max_running={max_running}, max_mamba={max_mamba}, max_kv_pages={max_kv_pages} ({} tokens), chunk={chunk_size}",
            max_kv_pages * KV_PAGE_SIZE
        );

        Ok(Self {
            cmd_tx,
            metrics,
            max_kv_tokens,
            max_running_requests: max_running,
        })
    }

    pub fn submit(&self, req: GenerationRequest) -> Result<mpsc::UnboundedReceiver<StreamEvent>> {
        let (tx, rx) = mpsc::unbounded_channel();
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
}

struct PoolAllocator {
    free_pages: Vec<i32>,
    free_req_slots: Vec<i32>,
    free_mamba_slots: Vec<i32>,
    total_pages: usize,
    radix: RadixPrefixTree,
}

impl PoolAllocator {
    fn new(max_running: usize, max_mamba: usize, max_kv_pages: usize) -> Self {
        Self {
            free_pages: (0..max_kv_pages as i32).rev().collect(),
            free_req_slots: (0..max_running as i32).rev().collect(),
            free_mamba_slots: (0..max_mamba as i32).rev().collect(),
            total_pages: max_kv_pages,
            radix: RadixPrefixTree::new(),
        }
    }

    fn alloc_pages(&mut self, count: usize) -> Option<Vec<i32>> {
        while self.free_pages.len() < count {
            let Some((p, m)) = self.radix.evict_one_lru() else {
                return None;
            };
            self.free_pages.extend(p);
            if let Some(ms) = m {
                self.free_mamba_slots.push(ms);
            }
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.free_pages.pop().unwrap());
        }
        Some(out)
    }

    fn alloc_mamba_slot(&mut self) -> Option<i32> {
        if let Some(ms) = self.free_mamba_slots.pop() {
            return Some(ms);
        }
        let (pages, ms) = self.radix.evict_one_mamba_slot()?;
        self.free_pages.extend(pages);
        Some(ms)
    }

    fn used_pages(&self) -> usize {
        self.total_pages.saturating_sub(self.free_pages.len())
    }
}

fn is_stop_token(tok: u32, req: &GenerationRequest) -> bool {
    if req.sampling.ignore_eos != 0 {
        return false;
    }
    tok == QWEN4_EOS_IM_END
        || tok == QWEN4_EOS_ENDOFTEXT
        || req.stop_token_ids.contains(&tok)
}

fn emit_token_event(
    ar: &mut ActiveRequest,
    tok: i32,
    lp: f32,
    top_ids: &[i32; 16],
    top_lps: &[f32; 16],
) -> Option<FinishReason> {
    let tid = tok as u32;
    if is_stop_token(tid, &ar.req) {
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
    metrics: &SchedulerMetrics,
) {
    let _ = ar.tx.send(StreamEvent::Done {
        finish_reason: reason,
        prompt_tokens: ar.req.prompt_tokens.len(),
        cached_tokens: ar.cached_prefix_len,
        completion_tokens: ar.completion_tokens,
    });
    // Free private pages ONLY (shared pages belong to Radix tree)
    if ar.kv_pages.len() > ar.shared_page_count {
        pools
            .free_pages
            .extend_from_slice(&ar.kv_pages[ar.shared_page_count..]);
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

fn run_scheduler_loop(
    engine: &mut EngineHandle,
    mut cmd_rx: mpsc::UnboundedReceiver<SchedulerCmd>,
    metrics: Arc<SchedulerMetrics>,
    max_running: usize,
    max_mamba: usize,
    max_kv_pages: usize,
    chunk_size: usize,
) {
    let mut pools = PoolAllocator::new(max_running, max_mamba, max_kv_pages);
    let mut waiting: VecDeque<(GenerationRequest, mpsc::UnboundedSender<StreamEvent>)> =
        VecDeque::new();
    let mut running: Vec<ActiveRequest> = Vec::new();
    let mut ema_al: f64 = 0.0;
    let mut win_steps: u64 = 0;
    let mut win_spec_reqs: u64 = 0;
    let mut win_spec_acc: u64 = 0;
    let mut win_gen_toks: u64 = 0;
    let mut win_decode_s: f64 = 0.0;

    loop {
        // 1. If completely idle, block on channel recv (0% CPU/GPU usage!)
        if running.is_empty() && waiting.is_empty() {
            metrics.running_reqs.store(0, Ordering::Relaxed);
            metrics.waiting_reqs.store(0, Ordering::Relaxed);
            match cmd_rx.blocking_recv() {
                Some(SchedulerCmd::Submit { req, tx }) => {
                    let is_short = req.prompt_tokens.len() <= 512 && req.vision_images.is_empty();
                    waiting.push_back((req, tx));
                    // Tiny idle-burst coalesce (350us quiet window, <=4.5ms cap) so concurrent short bursts
                    // land in Batch #1 together (eliminates solo Request-#0 prefill & enables Radix sharing!)
                    if is_short {
                        let start = Instant::now();
                        let mut last_rx = start;
                        while waiting.len() < max_running
                            && start.elapsed().as_micros() < 4500
                            && last_rx.elapsed().as_micros() < 350
                        {
                            let mut got_any = false;
                            while let Ok(cmd) = cmd_rx.try_recv() {
                                match cmd {
                                    SchedulerCmd::Submit { req, tx } => {
                                        waiting.push_back((req, tx));
                                        got_any = true;
                                    }
                                    SchedulerCmd::FlushCache { reply } => {
                                        let (p, m) = pools.radix.flush_unreferenced();
                                        let freed = p.len();
                                        pools.free_pages.extend(p);
                                        pools.free_mamba_slots.extend(m);
                                        metrics
                                            .used_kv_pages
                                            .store(pools.used_pages() as i64, Ordering::Relaxed);
                                        let _ = reply.send(freed);
                                    }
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
                    let (p, m) = pools.radix.flush_unreferenced();
                    let freed = p.len();
                    pools.free_pages.extend(p);
                    pools.free_mamba_slots.extend(m);
                    metrics
                        .used_kv_pages
                        .store(pools.used_pages() as i64, Ordering::Relaxed);
                    let _ = reply.send(freed);
                }
                None => break,
            }
        }

        // 2. Non-blocking drain of all arrived commands
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                SchedulerCmd::Submit { req, tx } => waiting.push_back((req, tx)),
                SchedulerCmd::FlushCache { reply } => {
                    let (p, m) = pools.radix.flush_unreferenced();
                    let freed = p.len();
                    pools.free_pages.extend(p);
                    pools.free_mamba_slots.extend(m);
                    metrics
                        .used_kv_pages
                        .store(pools.used_pages() as i64, Ordering::Relaxed);
                    let _ = reply.send(freed);
                }
            }
        }

        // Drop disconnected waiting requests early
        waiting.retain(|(_, tx)| !tx.is_closed());

        // 3. Admit waiting requests into running slots
        // Smart admission: if a cold-prefix request is already prefilling, wait until it checkpoints
        // so sibling requests sharing the same prompt hit the Radix cache cleanly!
        let has_cold_prefill = running
            .iter()
            .any(|r| r.phase == ReqPhase::Prefill && r.cached_prefix_len == 0 && !r.radix_ckpt_saved);

        while running.len() < max_running && !waiting.is_empty() {
            if has_cold_prefill && running.len() >= 1 {
                break;
            }
            let Some(req_slot) = pools.free_req_slots.pop() else {
                break;
            };
            let Some(mamba_slot) = pools.alloc_mamba_slot() else {
                pools.free_req_slots.push(req_slot);
                break;
            };
            let (req, tx) = waiting.pop_front().unwrap();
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

            let is_multimodal = !req.vision_images.is_empty();
            let (matched_toks, shared_pages, ckpt_ms, radix_node) = if !is_multimodal {
                pools.radix.match_prefix_and_lock(&req.prompt_tokens)
            } else {
                (0, Vec::new(), None, 0)
            };

            let total_prompt_pages = (req.prompt_tokens.len() + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
            let shared_cnt = shared_pages.len();
            let need_priv_pages = total_prompt_pages.saturating_sub(shared_cnt) + 2; // +2 decode headroom
            let Some(priv_pages) = pools.alloc_pages(need_priv_pages) else {
                // Not enough KV pages yet -> push back and wait for running requests to finish!
                if radix_node != 0 {
                    pools.radix.dec_ref(radix_node);
                }
                pools.free_req_slots.push(req_slot);
                pools.free_mamba_slots.push(mamba_slot);
                waiting.push_front((req, tx));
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
                    pools.free_pages.extend_from_slice(&kv_pages[shared_cnt..]);
                }
                if radix_node != 0 {
                    pools.radix.dec_ref(radix_node);
                }
                pools.free_req_slots.push(req_slot);
                pools.free_mamba_slots.push(mamba_slot);
                continue;
            }

            // Encode vision images (if multimodal)
            let mut vis_embeds_all: Option<Vec<u16>> = None;
            let mut num_vis_toks = 0usize;
            if is_multimodal {
                let mut combined = Vec::new();
                let mut ok = true;
                for img in &req.vision_images {
                    match engine.encode_vision(
                        &img.patches_bf16,
                        img.num_patches,
                        img.grid_t,
                        img.grid_h,
                        img.grid_w,
                    ) {
                        Ok((emb, ntok)) => {
                            combined.extend_from_slice(&emb);
                            num_vis_toks += ntok;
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
                        pools.free_pages.extend_from_slice(&kv_pages[shared_cnt..]);
                    }
                    pools.free_req_slots.push(req_slot);
                    pools.free_mamba_slots.push(mamba_slot);
                    continue;
                }
                vis_embeds_all = Some(combined);
            }

            metrics
                .total_prompt_tokens
                .fetch_add(req.prompt_tokens.len() as u64, Ordering::Relaxed);
            metrics
                .total_cached_tokens
                .fetch_add(matched_toks as u64, Ordering::Relaxed);

            let prompt_len = req.prompt_tokens.len();
            let prompt_i32: Vec<i32> = req.prompt_tokens.iter().map(|&t| t as i32).collect();
            let has_sibling_prefix = !is_multimodal
                && prompt_len >= 32
                && waiting.iter().any(|(w, _)| {
                    w.vision_images.is_empty()
                        && w.prompt_tokens.len() >= 32
                        && w.prompt_tokens[..32] == req.prompt_tokens[..32]
                });
            let will_cold_prefill = matched_toks == 0
                && !is_multimodal
                && (prompt_len >= 256 || has_sibling_prefix);
            let skip_radix_ckpt = matched_toks > 0
                || is_multimodal
                || (prompt_len < 129 && !has_sibling_prefix);

            running.push(ActiveRequest {
                req,
                tx,
                req_slot,
                mamba_slot,
                kv_pages,
                shared_page_count: shared_cnt,
                radix_node,
                cached_prefix_len: matched_toks,
                prefill_pos: matched_toks,
                seq_len: matched_toks,
                last_token_id: 0,
                completion_tokens: 0,
                phase: ReqPhase::Prefill,
                prompt_i32,
                vision_embeds_bf16: vis_embeds_all,
                num_vision_tokens: num_vis_toks,
                vis_consumed: 0,
                radix_ckpt_saved: skip_radix_ckpt,
            });

            if will_cold_prefill {
                // Let this request run its prefill & populate the Radix prefix cache first!
                break;
            }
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
        if let Some(pf_idx) = running.iter().position(|r| r.phase == ReqPhase::Prefill) {
            // Collect all text-only prefill requests eligible for batched execution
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

            // Plan: Vec<(running_idx, step_w)> + is_final_step
            let mut batch_plan: Option<(Vec<(usize, usize)>, bool)> = None;
            if short_pf_indices.len() >= 2 {
                // Case 0: Single-Pass Ragged Batched Short Prefill (variable L_b<=512, sum<=2048, prompt_len<=2048!)
                // Runs ALL concurrent short prompts in ONE GPU forward pass (~25ms vs ~180ms binary-chunked!)
                let mut ragged_items: Vec<(usize, usize)> = Vec::new();
                let mut ragged_sum = 0usize;
                for &i in &short_pf_indices {
                    let ar = &running[i];
                    let plen = ar.req.prompt_tokens.len();
                    let rem = plen - ar.prefill_pos;
                    let aligned_ckpt = ((plen.saturating_sub(1)) / KV_PAGE_SIZE) * KV_PAGE_SIZE;
                    let needs_ckpt = !ar.radix_ckpt_saved && aligned_ckpt >= 128 && ar.prefill_pos < aligned_ckpt;
                    if !needs_ckpt && plen <= 2048 && rem >= 1 && rem <= 512 && ragged_sum + rem <= 2048 {
                        ragged_items.push((i, rem));
                        ragged_sum += rem;
                    }
                }
                if ragged_items.len() >= 2 {
                    batch_plan = Some((ragged_items, true));
                }

                // Case A: identical final tail 1..8 (e.g., long-context Radix prefix hits >2048!)
                if batch_plan.is_none() {
                    let r0 = running[short_pf_indices[0]].req.prompt_tokens.len()
                        - running[short_pf_indices[0]].prefill_pos;
                    if r0 >= 1 && r0 <= 8 {
                        let same_fin: Vec<(usize, usize)> = short_pf_indices
                            .iter()
                            .copied()
                            .filter(|&i| {
                                (running[i].req.prompt_tokens.len() - running[i].prefill_pos) == r0
                            })
                            .map(|i| (i, r0))
                            .collect();
                        if same_fin.len() >= 2 {
                            batch_plan = Some((same_fin, true));
                        }
                    }
                }
                // Case B: binary-chunked batched short prefill (fallback for >2048 ctx tails)
                if batch_plan.is_none() {
                    for &w_step in &[8usize, 4, 2, 1] {
                        let gt_w: Vec<(usize, usize)> = short_pf_indices
                            .iter()
                            .copied()
                            .filter(|&i| {
                                (running[i].req.prompt_tokens.len() - running[i].prefill_pos) > w_step
                            })
                            .map(|i| (i, w_step))
                            .collect();
                        if gt_w.len() >= 2 {
                            batch_plan = Some((gt_w, false));
                            break;
                        }
                    }
                }
                if batch_plan.is_none() {
                    let eq1: Vec<(usize, usize)> = short_pf_indices
                        .iter()
                        .copied()
                        .filter(|&i| {
                            (running[i].req.prompt_tokens.len() - running[i].prefill_pos) == 1
                        })
                        .map(|i| (i, 1))
                        .collect();
                    if eq1.len() >= 2 {
                        batch_plan = Some((eq1, true));
                    }
                }
            }

            if let Some((batch_items, is_final_step)) = batch_plan {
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
                match engine.prefill_batch(&prefill_reqs) {
                    Ok(results) => {
                        for (&(idx, step_w), res) in batch_items.iter().zip(results.iter()) {
                            let ar = &mut running[idx];
                            ar.prefill_pos += step_w;
                            ar.seq_len = ar.prefill_pos;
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
                                ) {
                                    done_list.push((idx, fr));
                                } else {
                                    ar.phase = ReqPhase::Decode;
                                }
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
                    finish_request(ar, fr, &mut pools, &metrics);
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
                    let aligned_ckpt = ((prompt_len - 1) / KV_PAGE_SIZE) * KV_PAGE_SIZE;
                    let can_ckpt = !ar.radix_ckpt_saved
                        && ar.req.vision_images.is_empty()
                        && aligned_ckpt >= 32
                        && ar.prefill_pos < aligned_ckpt;

                    // Stop chunk right at `aligned_ckpt` so we can snapshot a 100% clean Radix prefix checkpoint!
                    let target_end = if can_ckpt {
                        (ar.prefill_pos + chunk_size).min(aligned_ckpt)
                    } else {
                        (ar.prefill_pos + chunk_size).min(prompt_len)
                    };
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
                                .filter(|&&t| t == 248056)
                                .count();
                            if cnt > 0 {
                                chunk_vis = cnt.min(ar.num_vision_tokens - ar.vis_consumed);
                                unsafe { ve.as_ptr().add(ar.vis_consumed * 2048) }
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

                    match engine.prefill_batch(&[prefill_req]) {
                        Ok(results) => {
                            ar.vis_consumed += chunk_vis;
                            ar.prefill_pos = target_end;
                            ar.seq_len = target_end;

                            // Save Radix Prefix Checkpoint right at `aligned_ckpt`!
                            if can_ckpt && target_end == aligned_ckpt {
                                ar.radix_ckpt_saved = true;
                                if let Some(ckpt_ms) = pools.alloc_mamba_slot() {
                                    if engine.clone_mamba_state(ar.mamba_slot, ckpt_ms).is_ok() {
                                        let ckpt_pages = aligned_ckpt / KV_PAGE_SIZE;
                                        let old_node = ar.radix_node;
                                        let (new_node, dup_pages, ret_ms) = pools.radix.insert_and_lock(
                                            &ar.req.prompt_tokens[..aligned_ckpt],
                                            &ar.kv_pages[..ckpt_pages],
                                            ckpt_ms,
                                            ar.shared_page_count,
                                        );
                                        if old_node != 0 {
                                            pools.radix.dec_ref(old_node);
                                        }
                                        pools.free_pages.extend(dup_pages);
                                        if let Some(unused_ms) = ret_ms {
                                            pools.free_mamba_slots.push(unused_ms);
                                        }
                                        ar.radix_node = new_node;
                                        ar.shared_page_count = ckpt_pages;
                                    } else {
                                        pools.free_mamba_slots.push(ckpt_ms);
                                    }
                                }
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
                                ) {
                                    finished_reason = Some(fr);
                                } else {
                                    ar.phase = ReqPhase::Decode;
                                }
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
                finish_request(ar, fr, &mut pools, &metrics);
            }
            continue;
        }

        // 5. Batched Decode/Verify Step for ALL Decoding Requests (B = 1..32)!
        // First ensure each decoding request has enough KV pages for `seq_len + 8`!
        let mut aborted_indices = Vec::new();
        for (idx, ar) in running.iter_mut().enumerate() {
            if ar.tx.is_closed() {
                aborted_indices.push((idx, FinishReason::Aborted));
                continue;
            }
            let need_pages = (ar.seq_len + 8 + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
            if ar.kv_pages.len() < need_pages {
                let extra = need_pages - ar.kv_pages.len() + 4; // grow in 16-token chunks
                if let Some(more) = pools.alloc_pages(extra) {
                    ar.kv_pages.extend(more);
                } else {
                    warn!("KV cache full, finishing request {} early", ar.req.req_id);
                    aborted_indices.push((idx, FinishReason::Length));
                }
            }
        }
        for &(idx, fr) in aborted_indices.iter().rev() {
            let ar = running.remove(idx);
            finish_request(ar, fr, &mut pools, &metrics);
        }
        if running.is_empty() {
            continue;
        }

        let decode_reqs: Vec<MagnonDecodeReq> = running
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
        match engine.decode_batch(&decode_reqs) {
            Ok(results) => {
                let step_dt_s = step_t0.elapsed().as_secs_f64();
                let mut done_list: Vec<(usize, FinishReason)> = Vec::new();
                let mut step_gen_toks = 0u64;
                let mut step_spec_reqs = 0u64;
                let mut step_spec_acc = 0u64;
                let mut any_suffix_skip = false;
                let mut any_bypass = false;

                for (idx, (ar, res)) in running.iter_mut().zip(results.iter()).enumerate() {
                    let n_acc = (res.num_accepted.clamp(1, 8)) as usize;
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
                        ) {
                            req_done = Some(fr);
                            break;
                        }
                    }
                    if let Some(fr) = req_done {
                        done_list.push((idx, fr));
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
                        (al - 1.0).max(0.0) / 7.0
                    } else {
                        0.0
                    };
                    let gen_tps = win_gen_toks as f64 / win_decode_s;
                    info!(
                        "Decode batch, #running-req: {}, accept len: {:.2}, accept rate: {:.2}, gen throughput (token/s): {:.2}",
                        running.len(),
                        al,
                        ar,
                        gen_tps
                    );
                    win_steps = 0;
                    win_spec_reqs = 0;
                    win_spec_acc = 0;
                    win_gen_toks = 0;
                    win_decode_s = 0.0;
                }

                for &(idx, fr) in done_list.iter().rev() {
                    let ar = running.remove(idx);
                    finish_request(ar, fr, &mut pools, &metrics);
                }
            }
            Err(e) => {
                error!("Batched decode_step failed: {e}");
                for ar in running.drain(..) {
                    let _ = ar.tx.send(StreamEvent::Error(format!("Decode failed: {e}")));
                    finish_request(ar, FinishReason::Aborted, &mut pools, &metrics);
                }
            }
        }
    }
}
