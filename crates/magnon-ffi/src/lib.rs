//! Zero-overhead safe Rust FFI wrapper around `libmagnon_engine.so`.

use anyhow::{Result, bail};
use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr;

#[repr(C)]
pub struct MagnonEngineOpaque {
    _private: [u8; 0],
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MagnonStatus {
    Ok = 0,
    InvalidArg = -1,
    Cuda = -2,
    Oom = -3,
    Io = -4,
    Unsupported = -5,
    Internal = -6,
}

pub const MAGNON_MAX_SPEC_TOKENS: usize = 16;

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MagnonModelArch {
    Auto = 0,
    Qwen435BNvfp4 = 1,
    MuseGlimmer30B = 2,
    Hy4Flash = 3,
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MagnonKvArch {
    FullGpu = 0,
    TieredUvaRaw = 1,
    TieredDmaRaw = 2,
    TieredUvaComp = 3,
    TieredDmaComp = 4,
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MagnonKvEvictPolicy {
    GlobalLru = 0,
    FreqDecayBypass = 1,
    FairQuotaQos = 2,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MagnonEngineConfig {
    pub device_id: i32,
    pub max_running_requests: i32,
    pub max_context_len: i32,
    pub chunked_prefill_size: i32,
    pub max_mamba_cache_size: i32,
    pub replayssm_cache_len: i32,
    pub mem_fraction_static: f32,
    pub kv_dtype: i32,
    pub ssm_dtype: i32,
    pub qsa_indexer_fp8: i32,
    pub enable_dflash2: i32,
    pub enable_suffix_draft: i32,
    pub suffix_min_match: i32,
    pub enable_tree_verify: i32,
    pub tree_beta: f32,
    pub enable_auto_bypass: i32,
    pub auto_bypass_min_bs: i32,
    pub enable_cuda_graph: i32,
    pub df11_mode: i32,
    pub enable_w4_cs_lmhead: i32,
    pub ple_on_gpu: i32,
    pub enable_vision: i32,
    pub host_hicache_bytes: u64,
    pub model_arch: i32,
    pub kv_page_size: i32,
    pub mlp_act_quant: i32,
    pub kv_arch: i32,
    pub kv_evict_policy: i32,
    pub kv_enable_prefetch: i32,
    pub kv_host_budget_bytes: u64,
    pub kv_hot_groups_per_layer: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MagnonModelSpec {
    pub model_arch: i32,
    pub vocab_size: i32,
    pub hidden_size: i32,
    pub kv_page_size: i32,
    pub max_spec_tokens: i32,
    pub has_recurrent_state: i32,
    pub vision_hidden_size: i32,
    pub swa_window_size: i32,
}

impl Default for MagnonEngineConfig {
    fn default() -> Self {
        Self {
            device_id: 0,
            max_running_requests: 32,
            max_context_len: 1_048_576,
            chunked_prefill_size: 8192,
            max_mamba_cache_size: 128,
            replayssm_cache_len: 32,
            mem_fraction_static: 0.90,
            kv_dtype: 0, // FP4_BLOCK16
            ssm_dtype: 0, // BF16 ReplaySSM
            qsa_indexer_fp8: 1,
            enable_dflash2: 1,
            enable_suffix_draft: 1,
            suffix_min_match: 6,
            enable_tree_verify: 1,
            tree_beta: 0.75,
            enable_auto_bypass: 1,
            auto_bypass_min_bs: 8,
            enable_cuda_graph: 1,
            df11_mode: 2, // DF11_HUFF
            enable_w4_cs_lmhead: 1,
            ple_on_gpu: 0,
            enable_vision: 1,
            host_hicache_bytes: 0,
            model_arch: 0,
            kv_page_size: 0,
            mlp_act_quant: 0,
            kv_arch: 0,
            kv_evict_policy: 0,
            kv_enable_prefetch: 0,
            kv_host_budget_bytes: 0,
            kv_hot_groups_per_layer: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct MagnonDeviceInfo {
    pub name: [c_char; 128],
    pub sm_major: i32,
    pub sm_minor: i32,
    pub sm_count: i32,
    pub l2_cache_bytes: i32,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub max_smem_per_block_optin: i32,
    pub supports_conditional_graph: i32,
}

impl Default for MagnonDeviceInfo {
    fn default() -> Self {
        Self {
            name: [0; 128],
            sm_major: 0,
            sm_minor: 0,
            sm_count: 0,
            l2_cache_bytes: 0,
            total_vram_bytes: 0,
            free_vram_bytes: 0,
            max_smem_per_block_optin: 0,
            supports_conditional_graph: 0,
        }
    }
}

impl MagnonDeviceInfo {
    pub fn name_str(&self) -> String {
        unsafe { CStr::from_ptr(self.name.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MagnonTieredKvStats {
    pub kv_arch: i32,
    pub evict_policy: i32,
    pub prefetch_enabled: i32,
    pub gpu_hot_groups_per_layer: i32,
    pub max_single_req_tokens: i64,
    pub logical_kv_tokens_capacity: i64,
    pub host_kv_tokens_capacity: i64,
    pub gpu_index_bytes: u64,
    pub gpu_dir_bytes: u64,
    pub gpu_hot_kv_bytes: u64,
    pub host_kv_bytes: u64,
    pub host_kv_pinned_bytes: u64,
    pub hot_hits: u64,
    pub hot_misses: u64,
    pub hot_evictions: u64,
    pub hot_overflows: u64,
    pub pcie_h2d_bytes: u64,
    pub pcie_d2h_bytes: u64,
    pub comp_encoded_groups: u64,
    pub comp_raw_fallbacks: u64,
    pub comp_encoded_bytes: u64,
    pub prefetch_issued: u64,
    pub prefetch_hits: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MagnonEngineStats {
    pub gpu_weights_bytes: u64,
    pub gpu_kv_bytes: u64,
    pub gpu_state_bytes: u64,
    pub gpu_free_bytes: u64,
    pub host_ple_bytes: u64,
    pub max_kv_tokens: i64,
    pub max_draft_kv_tokens: i64,
    pub weight_load_ms: f64,
    pub graph_capture_ms: f64,
    pub total_verify_steps: u64,
    pub total_accepted_tokens: u64,
    pub total_suffix_skips: u64,
    pub total_bypass_steps: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MagnonSamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub seed: u64,
    pub return_logprobs: i32,
    pub top_logprobs_num: i32,
    pub ignore_eos: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MagnonPrefillReq {
    pub req_slot: i32,
    pub mamba_slot: i32,
    pub token_ids: *const i32,
    pub positions_3d: *const i32,
    pub num_new_tokens: i32,
    pub cached_prefix_len: i32,
    pub kv_page_indices: *const i32,
    pub is_final_chunk: i32,
    pub vision_embeds_bf16: *const u16,
    pub num_vision_tokens: i32,
    pub sampling: MagnonSamplingParams,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MagnonDecodeReq {
    pub req_slot: i32,
    pub mamba_slot: i32,
    pub seq_len: i32,
    pub last_token_id: i32,
    pub kv_page_indices: *const i32,
    pub kv_page_capacity: i32,
    pub sampling: MagnonSamplingParams,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MagnonScatterSpan {
    pub src_off: u32,
    pub dst_placement: u32,
    pub dst_off: u64,
    pub byte_len: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MagnonStepResult {
    pub req_slot: i32,
    pub num_accepted: i32,
    pub accepted_tokens: [i32; MAGNON_MAX_SPEC_TOKENS],
    pub accepted_logprobs: [f32; MAGNON_MAX_SPEC_TOKENS],
    pub top_ids: [[i32; 16]; MAGNON_MAX_SPEC_TOKENS],
    pub top_logprobs: [[f32; 16]; MAGNON_MAX_SPEC_TOKENS],
    pub used_suffix: i32,
    pub used_tree: i32,
    pub used_bypass: i32,
}

impl Default for MagnonStepResult {
    fn default() -> Self {
        Self {
            req_slot: 0,
            num_accepted: 0,
            accepted_tokens: [0; MAGNON_MAX_SPEC_TOKENS],
            accepted_logprobs: [0.0; MAGNON_MAX_SPEC_TOKENS],
            top_ids: [[0; 16]; MAGNON_MAX_SPEC_TOKENS],
            top_logprobs: [[0.0; 16]; MAGNON_MAX_SPEC_TOKENS],
            used_suffix: 0,
            used_tree: 0,
            used_bypass: 0,
        }
    }
}

unsafe extern "C" {
    pub fn magnon_query_device(device_id: i32, out_info: *mut MagnonDeviceInfo) -> i32;
    pub fn magnon_engine_create(
        cfg: *const MagnonEngineConfig,
        out_engine: *mut *mut MagnonEngineOpaque,
    ) -> i32;
    pub fn magnon_engine_destroy(engine: *mut MagnonEngineOpaque);

    pub fn magnon_alloc_pinned_buffer(bytes: usize, out_ptr: *mut *mut c_void) -> i32;
    pub fn magnon_free_pinned_buffer(ptr: *mut c_void);

    pub fn magnon_engine_begin_load(
        engine: *mut MagnonEngineOpaque,
        gpu_target_bytes: u64,
        gpu_draft_bytes: u64,
        gpu_vision_bytes: u64,
        host_ple_bytes: u64,
    ) -> i32;

    pub fn magnon_engine_reserve_tmp_dense(
        engine: *mut MagnonEngineOpaque,
        gpu_dense_tmp_bytes: u64,
    ) -> i32;

    pub fn magnon_engine_upload_blob_async(
        engine: *mut MagnonEngineOpaque,
        placement: u32,
        arena_offset: u64,
        pinned_src: *const c_void,
        byte_size: u64,
        stream_idx: i32,
    ) -> i32;

    pub fn magnon_engine_begin_scatter(
        engine: *mut MagnonEngineOpaque,
        chunk_bytes: u64,
    ) -> i32;

    pub fn magnon_engine_scatter_chunk_async(
        engine: *mut MagnonEngineOpaque,
        host_pinned_src: *const c_void,
        chunk_bytes: u64,
        spans: *const MagnonScatterSpan,
        num_spans: u32,
        stream_idx: i32,
    ) -> i32;

    pub fn magnon_engine_end_scatter(engine: *mut MagnonEngineOpaque) -> i32;

    pub fn magnon_engine_upload_bf16_as_mxfp8_async(
        engine: *mut MagnonEngineOpaque,
        dst_placement: u32,
        dst_qdata_off: u64,
        dst_scale_off: u64,
        host_pinned_bf16: *const c_void,
        rows: i64,
        cols: i64,
        stream_idx: i32,
    ) -> i32;

    pub fn magnon_engine_swizzle_ue8m0_inplace_async(
        engine: *mut MagnonEngineOpaque,
        dst_placement: u32,
        dst_scale_off: u64,
        rows: i64,
        cols: i64,
        stream_idx: i32,
    ) -> i32;

    pub fn magnon_quantize_bf16_to_mxfp8_linear(
        device_id: i32,
        host_bf16: *const c_void,
        host_out_fp8: *mut c_void,
        host_out_ue8m0_lin: *mut c_void,
        rows: i64,
        cols: i64,
    ) -> i32;

    pub fn magnon_engine_sync_copy_stream(
        engine: *mut MagnonEngineOpaque,
        stream_idx: i32,
    ) -> i32;

    pub fn magnon_engine_get_host_ple_ptr(
        engine: *mut MagnonEngineOpaque,
        out_host_ptr: *mut *mut c_void,
        out_capacity_bytes: *mut u64,
    ) -> i32;

    pub fn magnon_engine_register_tensor(
        engine: *mut MagnonEngineOpaque,
        name: *const c_char,
        dtype: u32,
        placement: u32,
        ndim: u32,
        shape: *const i64,
        arena_offset: u64,
        byte_size: u64,
    ) -> i32;

    pub fn magnon_engine_finalize_load(engine: *mut MagnonEngineOpaque) -> i32;
    pub fn magnon_engine_warmup_graphs(engine: *mut MagnonEngineOpaque) -> i32;

    pub fn magnon_gpu_df11_compress(
        device_id: i32,
        df11_mode: i32,
        host_bf16: *const u16,
        rows: i64,
        cols: i64,
        out_host_blob: *mut *mut c_void,
        out_blob_bytes: *mut u64,
    ) -> i32;
    pub fn magnon_free_host_blob(ptr: *mut c_void);

    pub fn magnon_gpu_build_w4_cs_lmhead(
        device_id: i32,
        host_lmhead_bf16: *const u16,
        vocab_size: i64,
        hidden_size: i64,
        out_host_blob: *mut *mut c_void,
        out_blob_bytes: *mut u64,
    ) -> i32;

    pub fn magnon_engine_encode_vision(
        engine: *mut MagnonEngineOpaque,
        host_patches_bf16: *const u16,
        num_patches: i32,
        grid_t: i32,
        grid_h: i32,
        grid_w: i32,
        out_embeds_bf16: *mut u16,
        out_num_tokens: *mut i32,
    ) -> i32;

    pub fn magnon_engine_prefill(
        engine: *mut MagnonEngineOpaque,
        reqs: *const MagnonPrefillReq,
        num_reqs: i32,
        out_results: *mut MagnonStepResult,
    ) -> i32;

    pub fn magnon_engine_decode_step(
        engine: *mut MagnonEngineOpaque,
        reqs: *const MagnonDecodeReq,
        num_reqs: i32,
        out_results: *mut MagnonStepResult,
    ) -> i32;

    pub fn magnon_engine_eval_last_logits(
        engine: *mut MagnonEngineOpaque,
        token_ids: *const i32,
        num_tokens: i32,
        out_logits_f32: *mut f32,
        vocab_size: i32,
    ) -> i32;

    pub fn magnon_engine_clone_mamba_state(
        engine: *mut MagnonEngineOpaque,
        src_slot: i32,
        dst_slot: i32,
    ) -> i32;
    pub fn magnon_engine_reset_req_slot(engine: *mut MagnonEngineOpaque, req_slot: i32) -> i32;
    pub fn magnon_engine_get_stats(
        engine: *mut MagnonEngineOpaque,
        out_stats: *mut MagnonEngineStats,
    ) -> i32;
    pub fn magnon_engine_get_model_spec(
        engine: *mut MagnonEngineOpaque,
        out_spec: *mut MagnonModelSpec,
    ) -> i32;
    pub fn magnon_engine_get_tiered_kv_stats(
        engine: *mut MagnonEngineOpaque,
        out_stats: *mut MagnonTieredKvStats,
    ) -> i32;
    pub fn magnon_engine_invalidate_kv_pages(
        engine: *mut MagnonEngineOpaque,
        page_ids: *const i32,
        num_pages: i32,
    ) -> i32;
    pub fn magnon_engine_kv_page_export_bytes(
        engine: *mut MagnonEngineOpaque,
        out_bytes_per_page: *mut u64,
        out_state_bytes: *mut u64,
    ) -> i32;
    pub fn magnon_engine_export_pages_to_host(
        engine: *mut MagnonEngineOpaque,
        page_ids: *const i32,
        num_pages: i32,
        dst_host_buf: *mut c_void,
        dst_bytes: u64,
    ) -> i32;
    pub fn magnon_engine_import_pages_from_host(
        engine: *mut MagnonEngineOpaque,
        page_ids: *const i32,
        num_pages: i32,
        src_host_buf: *const c_void,
        src_bytes: u64,
    ) -> i32;
    pub fn magnon_engine_export_state_to_host(
        engine: *mut MagnonEngineOpaque,
        mamba_slot: i32,
        dst_host_buf: *mut c_void,
        dst_cap: u64,
        out_written: *mut u64,
    ) -> i32;
    pub fn magnon_engine_import_state_from_host(
        engine: *mut MagnonEngineOpaque,
        mamba_slot: i32,
        src_host_buf: *const c_void,
        src_bytes: u64,
    ) -> i32;

    pub fn magnon_engine_hicache_init(
        engine: *mut MagnonEngineOpaque,
        host_budget_bytes: u64,
        out_l2_kv_pages: *mut i32,
        out_l2_mamba_slots: *mut i32,
    ) -> i32;
    pub fn magnon_engine_hicache_offload_pages(
        engine: *mut MagnonEngineOpaque,
        gpu_page_ids: *const i32,
        l2_page_ids: *const i32,
        num_pages: i32,
    ) -> i32;
    pub fn magnon_engine_hicache_load_pages(
        engine: *mut MagnonEngineOpaque,
        l2_page_ids: *const i32,
        gpu_page_ids: *const i32,
        num_pages: i32,
    ) -> i32;
    pub fn magnon_engine_hicache_offload_mamba(
        engine: *mut MagnonEngineOpaque,
        gpu_mamba_slot: i32,
        l2_mamba_slot: i32,
    ) -> i32;
    pub fn magnon_engine_hicache_load_mamba(
        engine: *mut MagnonEngineOpaque,
        l2_mamba_slot: i32,
        gpu_mamba_slot: i32,
    ) -> i32;
}

fn check(code: i32, ctx: &str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        bail!("{ctx} failed with MagnonStatus={code}")
    }
}

pub fn query_device(device_id: i32) -> Result<MagnonDeviceInfo> {
    let mut info = MagnonDeviceInfo::default();
    check(unsafe { magnon_query_device(device_id, &mut info) }, "magnon_query_device")?;
    Ok(info)
}

/// GPU-quantize host BF16 `[rows, cols]` -> `(fp8_e4m3 [rows, cols], linear_ue8m0 [rows, cols/32])`
/// using the exact SM120 kernel (`quantize_bf16_to_mxfp8_linear_sm120`), bit-exact with online load.
pub fn quantize_bf16_to_mxfp8_linear(
    device_id: i32,
    bf16_bytes: &[u8],
    rows: i64,
    cols: i64,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let expect_in = (rows as usize) * (cols as usize) * 2;
    if bf16_bytes.len() != expect_in || (cols & 31) != 0 {
        anyhow::bail!(
            "quantize_bf16_to_mxfp8_linear invalid shape [{rows}, {cols}] for {} bytes",
            bf16_bytes.len()
        );
    }
    let mut fp8 = vec![0u8; (rows as usize) * (cols as usize)];
    let mut sf = vec![0u8; (rows as usize) * ((cols as usize) >> 5)];
    check(
        unsafe {
            magnon_quantize_bf16_to_mxfp8_linear(
                device_id,
                bf16_bytes.as_ptr() as *const c_void,
                fp8.as_mut_ptr() as *mut c_void,
                sf.as_mut_ptr() as *mut c_void,
                rows,
                cols,
            )
        },
        "magnon_quantize_bf16_to_mxfp8_linear",
    )?;
    Ok((fp8, sf))
}

pub struct PinnedBuffer {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for PinnedBuffer {}
unsafe impl Sync for PinnedBuffer {}

impl PinnedBuffer {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let mut raw: *mut c_void = ptr::null_mut();
        check(
            unsafe { magnon_alloc_pinned_buffer(bytes, &mut raw) },
            "magnon_alloc_pinned_buffer",
        )?;
        Ok(Self {
            ptr: raw as *mut u8,
            len: bytes,
        })
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    pub fn len(&self) -> usize {
        self.len
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { magnon_free_pinned_buffer(self.ptr as *mut c_void) };
            self.ptr = ptr::null_mut();
        }
    }
}

pub struct EngineHandle {
    ptr: *mut MagnonEngineOpaque,
}

unsafe impl Send for EngineHandle {}

impl EngineHandle {
    pub fn create(cfg: &MagnonEngineConfig) -> Result<Self> {
        let mut raw: *mut MagnonEngineOpaque = ptr::null_mut();
        check(
            unsafe { magnon_engine_create(cfg, &mut raw) },
            "magnon_engine_create",
        )?;
        Ok(Self { ptr: raw })
    }

    pub fn begin_load(
        &mut self,
        gpu_target_bytes: u64,
        gpu_draft_bytes: u64,
        gpu_vision_bytes: u64,
        host_ple_bytes: u64,
    ) -> Result<()> {
        check(
            unsafe {
                magnon_engine_begin_load(
                    self.ptr,
                    gpu_target_bytes,
                    gpu_draft_bytes,
                    gpu_vision_bytes,
                    host_ple_bytes,
                )
            },
            "magnon_engine_begin_load",
        )
    }

    pub fn reserve_tmp_dense(&mut self, gpu_dense_tmp_bytes: u64) -> Result<()> {
        check(
            unsafe { magnon_engine_reserve_tmp_dense(self.ptr, gpu_dense_tmp_bytes) },
            "magnon_engine_reserve_tmp_dense",
        )
    }

    pub fn upload_blob_async(
        &mut self,
        placement: u32,
        arena_offset: u64,
        pinned_src: *const u8,
        byte_size: u64,
        stream_idx: i32,
    ) -> Result<()> {
        check(
            unsafe {
                magnon_engine_upload_blob_async(
                    self.ptr,
                    placement,
                    arena_offset,
                    pinned_src as *const c_void,
                    byte_size,
                    stream_idx,
                )
            },
            "magnon_engine_upload_blob_async",
        )
    }

    pub fn begin_scatter(&mut self, chunk_bytes: u64) -> Result<()> {
        check(
            unsafe { magnon_engine_begin_scatter(self.ptr, chunk_bytes) },
            "magnon_engine_begin_scatter",
        )
    }

    pub fn scatter_chunk_async(
        &mut self,
        pinned_src: *const u8,
        chunk_bytes: u64,
        spans: &[MagnonScatterSpan],
        stream_idx: i32,
    ) -> Result<()> {
        check(
            unsafe {
                magnon_engine_scatter_chunk_async(
                    self.ptr,
                    pinned_src as *const c_void,
                    chunk_bytes,
                    spans.as_ptr(),
                    spans.len() as u32,
                    stream_idx,
                )
            },
            "magnon_engine_scatter_chunk_async",
        )
    }

    pub fn end_scatter(&mut self) -> Result<()> {
        check(
            unsafe { magnon_engine_end_scatter(self.ptr) },
            "magnon_engine_end_scatter",
        )
    }

    pub fn upload_bf16_as_mxfp8_async(
        &mut self,
        dst_placement: u32,
        dst_qdata_off: u64,
        dst_scale_off: u64,
        host_pinned_bf16: *const u8,
        rows: i64,
        cols: i64,
        stream_idx: i32,
    ) -> Result<()> {
        check(
            unsafe {
                magnon_engine_upload_bf16_as_mxfp8_async(
                    self.ptr,
                    dst_placement,
                    dst_qdata_off,
                    dst_scale_off,
                    host_pinned_bf16 as *const c_void,
                    rows,
                    cols,
                    stream_idx,
                )
            },
            "magnon_engine_upload_bf16_as_mxfp8_async",
        )
    }

    pub fn swizzle_ue8m0_inplace_async(
        &mut self,
        dst_placement: u32,
        dst_scale_off: u64,
        rows: i64,
        cols: i64,
        stream_idx: i32,
    ) -> Result<()> {
        check(
            unsafe {
                magnon_engine_swizzle_ue8m0_inplace_async(
                    self.ptr,
                    dst_placement,
                    dst_scale_off,
                    rows,
                    cols,
                    stream_idx,
                )
            },
            "magnon_engine_swizzle_ue8m0_inplace_async",
        )
    }

    pub fn sync_copy_stream(&mut self, stream_idx: i32) -> Result<()> {
        check(
            unsafe { magnon_engine_sync_copy_stream(self.ptr, stream_idx) },
            "magnon_engine_sync_copy_stream",
        )
    }

    pub fn host_ple_slice_mut(&mut self) -> Result<Option<&mut [u8]>> {
        let mut p: *mut c_void = ptr::null_mut();
        let mut cap: u64 = 0;
        check(
            unsafe { magnon_engine_get_host_ple_ptr(self.ptr, &mut p, &mut cap) },
            "magnon_engine_get_host_ple_ptr",
        )?;
        if p.is_null() || cap == 0 {
            Ok(None)
        } else {
            Ok(Some(unsafe { std::slice::from_raw_parts_mut(p as *mut u8, cap as usize) }))
        }
    }

    pub fn register_tensor(
        &mut self,
        name: &str,
        dtype: u32,
        placement: u32,
        shape: &[i64],
        arena_offset: u64,
        byte_size: u64,
    ) -> Result<()> {
        let cname = CString::new(name)?;
        let mut sh = [0i64; 4];
        for (i, &v) in shape.iter().take(4).enumerate() {
            sh[i] = v;
        }
        check(
            unsafe {
                magnon_engine_register_tensor(
                    self.ptr,
                    cname.as_ptr(),
                    dtype,
                    placement,
                    shape.len() as u32,
                    sh.as_ptr(),
                    arena_offset,
                    byte_size,
                )
            },
            "magnon_engine_register_tensor",
        )
    }

    pub fn finalize_load(&mut self) -> Result<()> {
        check(
            unsafe { magnon_engine_finalize_load(self.ptr) },
            "magnon_engine_finalize_load",
        )
    }

    pub fn warmup_graphs(&mut self) -> Result<()> {
        check(
            unsafe { magnon_engine_warmup_graphs(self.ptr) },
            "magnon_engine_warmup_graphs",
        )
    }

    pub fn get_stats(&self) -> Result<MagnonEngineStats> {
        let mut st = MagnonEngineStats::default();
        check(
            unsafe { magnon_engine_get_stats(self.ptr, &mut st) },
            "magnon_engine_get_stats",
        )?;
        Ok(st)
    }

    pub fn get_model_spec(&self) -> Result<MagnonModelSpec> {
        let mut sp = MagnonModelSpec::default();
        check(
            unsafe { magnon_engine_get_model_spec(self.ptr, &mut sp) },
            "magnon_engine_get_model_spec",
        )?;
        Ok(sp)
    }

    pub fn get_tiered_kv_stats(&self) -> Result<MagnonTieredKvStats> {
        let mut st = MagnonTieredKvStats::default();
        check(
            unsafe { magnon_engine_get_tiered_kv_stats(self.ptr, &mut st) },
            "magnon_engine_get_tiered_kv_stats",
        )?;
        Ok(st)
    }

    pub fn invalidate_kv_pages(&mut self, page_ids: &[i32]) -> Result<()> {
        if page_ids.is_empty() {
            return Ok(());
        }
        check(
            unsafe {
                magnon_engine_invalidate_kv_pages(
                    self.ptr,
                    page_ids.as_ptr(),
                    page_ids.len() as i32,
                )
            },
            "magnon_engine_invalidate_kv_pages",
        )
    }

    pub fn kv_page_export_bytes(&self) -> Result<(u64, u64)> {
        let mut pb: u64 = 0;
        let mut sb: u64 = 0;
        check(
            unsafe { magnon_engine_kv_page_export_bytes(self.ptr, &mut pb, &mut sb) },
            "magnon_engine_kv_page_export_bytes",
        )?;
        Ok((pb, sb))
    }

    pub fn export_pages_to_host(&mut self, page_ids: &[i32], dst: &mut [u8]) -> Result<()> {
        if page_ids.is_empty() {
            return Ok(());
        }
        check(
            unsafe {
                magnon_engine_export_pages_to_host(
                    self.ptr,
                    page_ids.as_ptr(),
                    page_ids.len() as i32,
                    dst.as_mut_ptr() as *mut c_void,
                    dst.len() as u64,
                )
            },
            "magnon_engine_export_pages_to_host",
        )
    }

    pub fn import_pages_from_host(&mut self, page_ids: &[i32], src: &[u8]) -> Result<()> {
        if page_ids.is_empty() {
            return Ok(());
        }
        check(
            unsafe {
                magnon_engine_import_pages_from_host(
                    self.ptr,
                    page_ids.as_ptr(),
                    page_ids.len() as i32,
                    src.as_ptr() as *const c_void,
                    src.len() as u64,
                )
            },
            "magnon_engine_import_pages_from_host",
        )
    }

    pub fn export_state_to_host(&mut self, mamba_slot: i32, dst: &mut [u8]) -> Result<usize> {
        let mut written: u64 = 0;
        check(
            unsafe {
                magnon_engine_export_state_to_host(
                    self.ptr,
                    mamba_slot,
                    dst.as_mut_ptr() as *mut c_void,
                    dst.len() as u64,
                    &mut written,
                )
            },
            "magnon_engine_export_state_to_host",
        )?;
        Ok(written as usize)
    }

    pub fn import_state_from_host(&mut self, mamba_slot: i32, src: &[u8]) -> Result<()> {
        check(
            unsafe {
                magnon_engine_import_state_from_host(
                    self.ptr,
                    mamba_slot,
                    src.as_ptr() as *const c_void,
                    src.len() as u64,
                )
            },
            "magnon_engine_import_state_from_host",
        )
    }

    pub fn eval_last_logits(&mut self, token_ids: &[i32], vocab_size: usize) -> Result<Vec<f32>> {
        let mut logits = vec![0.0f32; vocab_size];
        check(
            unsafe {
                magnon_engine_eval_last_logits(
                    self.ptr,
                    token_ids.as_ptr(),
                    token_ids.len() as i32,
                    logits.as_mut_ptr(),
                    vocab_size as i32,
                )
            },
            "magnon_engine_eval_last_logits",
        )?;
        Ok(logits)
    }

    pub fn reset_req_slot(&mut self, req_slot: i32) -> Result<()> {
        check(
            unsafe { magnon_engine_reset_req_slot(self.ptr, req_slot) },
            "magnon_engine_reset_req_slot",
        )
    }

    pub fn clone_mamba_state(&mut self, src_slot: i32, dst_slot: i32) -> Result<()> {
        check(
            unsafe { magnon_engine_clone_mamba_state(self.ptr, src_slot, dst_slot) },
            "magnon_engine_clone_mamba_state",
        )
    }

    pub fn prefill_batch(&mut self, reqs: &[MagnonPrefillReq]) -> Result<Vec<MagnonStepResult>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = vec![MagnonStepResult::default(); reqs.len()];
        check(
            unsafe {
                magnon_engine_prefill(self.ptr, reqs.as_ptr(), reqs.len() as i32, out.as_mut_ptr())
            },
            "magnon_engine_prefill",
        )?;
        Ok(out)
    }

    pub fn decode_batch(&mut self, reqs: &[MagnonDecodeReq]) -> Result<Vec<MagnonStepResult>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = vec![MagnonStepResult::default(); reqs.len()];
        check(
            unsafe {
                magnon_engine_decode_step(
                    self.ptr,
                    reqs.as_ptr(),
                    reqs.len() as i32,
                    out.as_mut_ptr(),
                )
            },
            "magnon_engine_decode_step",
        )?;
        Ok(out)
    }

    pub fn encode_vision(
        &mut self,
        patches_bf16: &[u16],
        num_patches: usize,
        grid_t: usize,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<(Vec<u16>, usize)> {
        let spec = self.get_model_spec().ok();
        let hidden = spec
            .as_ref()
            .map(|s| s.vision_hidden_size.max(1) as usize)
            .unwrap_or(2048);
        let is_hy4 = spec
            .as_ref()
            .map_or(false, |s| s.model_arch == MagnonModelArch::Hy4Flash as i32);
        let num_merged = if is_hy4 {
            grid_t * (grid_h / 2) * (grid_w / 2 + 1)
        } else {
            num_patches / 4
        };
        let mut out = vec![0u16; num_merged * hidden];
        let mut out_n: i32 = 0;
        check(
            unsafe {
                magnon_engine_encode_vision(
                    self.ptr,
                    patches_bf16.as_ptr(),
                    num_patches as i32,
                    grid_t as i32,
                    grid_h as i32,
                    grid_w as i32,
                    out.as_mut_ptr(),
                    &mut out_n,
                )
            },
            "magnon_engine_encode_vision",
        )?;
        let out_n_us = (out_n.max(0) as usize).min(num_merged);
        out.truncate(out_n_us * hidden);
        Ok((out, out_n_us))
    }

    pub fn prefill_single(
        &mut self,
        req_slot: i32,
        token_ids: &[i32],
        cached_prefix_len: i32,
        is_final_chunk: bool,
        sampling: MagnonSamplingParams,
    ) -> Result<MagnonStepResult> {
        self.prefill_single_mm(req_slot, token_ids, None, None, 0, cached_prefix_len, is_final_chunk, sampling)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prefill_single_mm(
        &mut self,
        req_slot: i32,
        token_ids: &[i32],
        positions_3d: Option<&[i32]>,
        vision_embeds_bf16: Option<&[u16]>,
        num_vision_tokens: usize,
        cached_prefix_len: i32,
        is_final_chunk: bool,
        sampling: MagnonSamplingParams,
    ) -> Result<MagnonStepResult> {
        let req = MagnonPrefillReq {
            req_slot,
            mamba_slot: req_slot,
            token_ids: token_ids.as_ptr(),
            positions_3d: positions_3d.map_or(ptr::null(), |s| s.as_ptr()),
            num_new_tokens: token_ids.len() as i32,
            cached_prefix_len,
            kv_page_indices: ptr::null(),
            is_final_chunk: if is_final_chunk { 1 } else { 0 },
            vision_embeds_bf16: vision_embeds_bf16.map_or(ptr::null(), |s| s.as_ptr()),
            num_vision_tokens: num_vision_tokens as i32,
            sampling,
        };
        let mut res = MagnonStepResult::default();
        check(
            unsafe { magnon_engine_prefill(self.ptr, &req, 1, &mut res) },
            "magnon_engine_prefill",
        )?;
        Ok(res)
    }

    pub fn decode_single(
        &mut self,
        req_slot: i32,
        seq_len: i32,
        last_token_id: i32,
        sampling: MagnonSamplingParams,
    ) -> Result<MagnonStepResult> {
        let req = MagnonDecodeReq {
            req_slot,
            mamba_slot: req_slot,
            seq_len,
            last_token_id,
            kv_page_indices: ptr::null(),
            kv_page_capacity: 0,
            sampling,
        };
        let mut res = MagnonStepResult::default();
        check(
            unsafe { magnon_engine_decode_step(self.ptr, &req, 1, &mut res) },
            "magnon_engine_decode_step",
        )?;
        Ok(res)
    }

    pub fn hicache_init(&mut self, host_budget_bytes: u64) -> Result<(usize, usize)> {
        let mut l2_pages: i32 = 0;
        let mut l2_mamba: i32 = 0;
        check(
            unsafe {
                magnon_engine_hicache_init(
                    self.ptr,
                    host_budget_bytes,
                    &mut l2_pages,
                    &mut l2_mamba,
                )
            },
            "magnon_engine_hicache_init",
        )?;
        Ok((l2_pages.max(0) as usize, l2_mamba.max(0) as usize))
    }

    pub fn hicache_offload_pages(&mut self, gpu_pages: &[i32], l2_pages: &[i32]) -> Result<()> {
        if gpu_pages.is_empty() {
            return Ok(());
        }
        if gpu_pages.len() != l2_pages.len() {
            bail!("hicache_offload_pages length mismatch");
        }
        check(
            unsafe {
                magnon_engine_hicache_offload_pages(
                    self.ptr,
                    gpu_pages.as_ptr(),
                    l2_pages.as_ptr(),
                    gpu_pages.len() as i32,
                )
            },
            "magnon_engine_hicache_offload_pages",
        )
    }

    pub fn hicache_load_pages(&mut self, l2_pages: &[i32], gpu_pages: &[i32]) -> Result<()> {
        if l2_pages.is_empty() {
            return Ok(());
        }
        if l2_pages.len() != gpu_pages.len() {
            bail!("hicache_load_pages length mismatch");
        }
        check(
            unsafe {
                magnon_engine_hicache_load_pages(
                    self.ptr,
                    l2_pages.as_ptr(),
                    gpu_pages.as_ptr(),
                    l2_pages.len() as i32,
                )
            },
            "magnon_engine_hicache_load_pages",
        )
    }

    pub fn hicache_offload_mamba(&mut self, gpu_mamba_slot: i32, l2_mamba_slot: i32) -> Result<()> {
        check(
            unsafe {
                magnon_engine_hicache_offload_mamba(self.ptr, gpu_mamba_slot, l2_mamba_slot)
            },
            "magnon_engine_hicache_offload_mamba",
        )
    }

    pub fn hicache_load_mamba(&mut self, l2_mamba_slot: i32, gpu_mamba_slot: i32) -> Result<()> {
        check(
            unsafe { magnon_engine_hicache_load_mamba(self.ptr, l2_mamba_slot, gpu_mamba_slot) },
            "magnon_engine_hicache_load_mamba",
        )
    }

    pub fn raw(&self) -> *mut MagnonEngineOpaque {
        self.ptr
    }
}

impl Drop for EngineHandle {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { magnon_engine_destroy(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

pub fn gpu_df11_compress(
    device_id: i32,
    df11_mode: i32,
    bf16_bytes: &[u8],
    rows: i64,
    cols: i64,
) -> Result<Vec<u8>> {
    let mut ptr_out: *mut c_void = ptr::null_mut();
    let mut sz_out: u64 = 0;
    check(
        unsafe {
            magnon_gpu_df11_compress(
                device_id,
                df11_mode,
                bf16_bytes.as_ptr() as *const u16,
                rows,
                cols,
                &mut ptr_out,
                &mut sz_out,
            )
        },
        "magnon_gpu_df11_compress",
    )?;
    let slice = unsafe { std::slice::from_raw_parts(ptr_out as *const u8, sz_out as usize) };
    let vec = slice.to_vec();
    unsafe { magnon_free_host_blob(ptr_out) };
    Ok(vec)
}

pub fn gpu_build_w4_cs_lmhead(
    device_id: i32,
    bf16_bytes: &[u8],
    vocab_size: i64,
    hidden_size: i64,
) -> Result<Vec<u8>> {
    let mut ptr_out: *mut c_void = ptr::null_mut();
    let mut sz_out: u64 = 0;
    check(
        unsafe {
            magnon_gpu_build_w4_cs_lmhead(
                device_id,
                bf16_bytes.as_ptr() as *const u16,
                vocab_size,
                hidden_size,
                &mut ptr_out,
                &mut sz_out,
            )
        },
        "magnon_gpu_build_w4_cs_lmhead",
    )?;
    let slice = unsafe { std::slice::from_raw_parts(ptr_out as *const u8, sz_out as usize) };
    let vec = slice.to_vec();
    unsafe { magnon_free_host_blob(ptr_out) };
    Ok(vec)
}
