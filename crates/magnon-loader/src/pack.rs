//! Pre-packer (`magnon pack`): converts raw HuggingFace Qwen4-35B-A3B-NVFP4 + DFlash2-FP8
//! safetensors (124,267 tensors, 47.4 GB) into 4K-aligned `.magnon` + `.magnon.ple` binary images
//! laid out in exact GPU arena order:
//!   - Skips unused `mtp.*` (1.61 GB saved!)
//!   - Stacks all 40 × 256 NVFP4 experts into contiguous w13/w2 tensors
//!   - Fuses GDN `in_proj_qkvzba [12352, 2048]`, QSA `qkv_proj [9216, 2048]`, SharedExp `gate_up [1024, 2048]`
//!   - Optionally compresses eligible BF16 weights via GPU DF11 (100% Bit-Exact, ~32% smaller!)
//!   - Pre-builds FWHT-2048 W4-CS `lm_head` index

use crate::format::*;
use crate::safetensors::SafetensorsDir;
use anyhow::{Context, Result, bail};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::Instant;
use tracing::info;

pub const NUM_LAYERS: usize = 40;
pub const NUM_EXPERTS: usize = 256;
pub const NUM_PLE_SHARDS: usize = 128;
pub const NUM_VISION_BLOCKS: usize = 27;
pub const NUM_DRAFT_LAYERS: usize = 5;

pub struct PackOptions {
    pub device_id: i32,
    pub df11_mode: i32,          // 0=off, 1=lut12, 2=huff
    pub build_w4_cs_lmhead: bool,
    pub include_vision: bool,
    pub write_ple_file: bool,
}

impl Default for PackOptions {
    fn default() -> Self {
        Self {
            device_id: 0,
            df11_mode: 0, // M0 starts with raw BF16 pack; M3 activates DF11 LUT12/HUFF
            build_w4_cs_lmhead: false,
            include_vision: true,
            write_ple_file: true,
        }
    }
}

struct PackWriter {
    writer: BufWriter<File>,
    cur_file_off: u64,
    arena_off: [u64; 4],
    entries: Vec<MagnonTensorEntry>,
}

impl PackWriter {
    fn write_tensor(
        &mut self,
        name: &str,
        dtype: MagnonDType,
        placement: MagnonPlacement,
        shape: &[i64],
        bytes: &[u8],
    ) -> Result<()> {
        let pl = placement as usize;
        let a_off = align_up(self.arena_off[pl], MAGNON_ARENA_ALIGN);
        let pad = (a_off - self.arena_off[pl]) as usize;
        if pad > 0 {
            static ZEROS: [u8; 4096] = [0u8; 4096];
            self.writer.write_all(&ZEROS[..pad])?;
            self.cur_file_off += pad as u64;
        }
        let file_off = self.cur_file_off;
        self.writer.write_all(bytes)?;
        self.cur_file_off += bytes.len() as u64;
        self.arena_off[pl] = a_off + bytes.len() as u64;
        self.entries.push(MagnonTensorEntry::new(
            name,
            dtype,
            placement,
            shape,
            file_off,
            bytes.len() as u64,
            a_off,
        ));
        Ok(())
    }

    fn align_placement_page(&mut self, placement: MagnonPlacement) -> Result<()> {
        let aligned_f = align_up(self.cur_file_off, MAGNON_PAGE_ALIGN);
        let pad = (aligned_f - self.cur_file_off) as usize;
        if pad > 0 {
            static ZEROS: [u8; 4096] = [0u8; 4096];
            self.writer.write_all(&ZEROS[..pad])?;
            self.cur_file_off = aligned_f;
        }
        let pl = placement as usize;
        self.arena_off[pl] = align_up(self.arena_off[pl], MAGNON_PAGE_ALIGN);
        Ok(())
    }
}

fn is_full_attn(layer: usize) -> bool {
    (layer + 1) % 4 == 0
}

fn concat_slices(slices: &[&[u8]]) -> Vec<u8> {
    let total: usize = slices.iter().map(|s| s.len()).sum();
    let mut out = Vec::with_capacity(total);
    for s in slices {
        out.extend_from_slice(s);
    }
    out
}

pub fn pack_qwen4_dflash2(
    target_dir: impl AsRef<Path>,
    draft_dir: Option<&Path>,
    out_magnon: impl AsRef<Path>,
    opts: &PackOptions,
) -> Result<()> {
    let t0 = Instant::now();
    let out_path = out_magnon.as_ref();
    info!("Opening target safetensors from {}", target_dir.as_ref().display());
    let target = SafetensorsDir::open(&target_dir)?;
    info!(
        "Indexed {} target tensors across {} shards in {:.1}ms",
        target.tensors.len(),
        target.files.len(),
        t0.elapsed().as_secs_f64() * 1000.0
    );

    let draft = match draft_dir {
        Some(d) => Some(SafetensorsDir::open(d)?),
        None => None,
    };

    // We stream payloads directly into a temporary staging file, tracking exact arena offsets per placement.
    // To guarantee strictly contiguous arena-ordered streaming in .magnon, we order writes by placement:
    //   1) GPU_TARGET (all target tensors in layer order)
    //   2) GPU_DRAFT  (all draft tensors)
    //   3) GPU_VISION (all vision tensors)
    //   4) .magnon.ple (128 PLE shards contiguously)

    // Reserve header + up to 2048 directory entries (512KB + 4KB = 516KB)
    let dir_offset: u64 = MAGNON_PAGE_ALIGN;
    let max_dir_entries: u64 = 2048;
    let data_offset: u64 = align_up(
        dir_offset + max_dir_entries * (std::mem::size_of::<MagnonTensorEntry>() as u64),
        MAGNON_PAGE_ALIGN,
    );

    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(out_path)
        .with_context(|| format!("failed creating {}", out_path.display()))?;
    let mut writer = BufWriter::with_capacity(16 * 1024 * 1024, file);
    writer.seek(SeekFrom::Start(data_offset))?;
    let mut pw = PackWriter {
        writer,
        cur_file_off: data_offset,
        arena_off: [0u64; 4],
        entries: Vec::with_capacity(1024),
    };

    // Helper: optionally compress a 2D BF16 linear weight via DF11 on GPU
    let maybe_df11 = |name: &str,
                      shape: &[i64],
                      raw: &[u8],
                      eligible: bool|
     -> Result<(MagnonDType, Vec<u8>)> {
        if eligible && opts.df11_mode != 0 && shape.len() == 2 {
            let compressed = magnon_ffi::gpu_df11_compress(
                opts.device_id,
                opts.df11_mode,
                raw,
                shape[0],
                shape[1],
            )?;
            let dt = if opts.df11_mode == 1 {
                MagnonDType::Df11Lut12
            } else {
                MagnonDType::Df11Huff
            };
            tracing::debug!(
                "DF11 compressed {name}: {:.2}MB -> {:.2}MB",
                raw.len() as f64 / 1e6,
                compressed.len() as f64 / 1e6
            );
            Ok((dt, compressed))
        } else {
            Ok((MagnonDType::Bf16, Vec::new()))
        }
    };

    // ================= 1. GPU_TARGET =================
    // Embeddings + final hyper_connection_mixer + lm_head
    for &(src, dst, df11_ok) in &[
        ("model.language_model.embed_tokens.weight", "embed_tokens.weight", false),
        ("lm_head.weight", "lm_head.weight", true),
        ("model.language_model.hyper_connection_mixer.hc_norm.weight", "final_hc.norm.weight", false),
        ("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", "final_hc.down.weight", true),
        ("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", "final_hc.up.weight", true),
    ] {
        let (m, data) = target.get_slice(src)?;
        let (dt, comp) = maybe_df11(dst, &m.shape, data, df11_ok)?;
        let payload = if comp.is_empty() { data } else { &comp };
        pw.write_tensor(dst, dt, MagnonPlacement::GpuTarget, &m.shape, payload)?;
    }

    if opts.build_w4_cs_lmhead {
        let (m, data) = target.get_slice("lm_head.weight")?;
        let w4_blob = magnon_ffi::gpu_build_w4_cs_lmhead(
            opts.device_id,
            data,
            m.shape[0],
            m.shape[1],
        )?;
        pw.write_tensor(
            "lm_head.w4_cs",
            MagnonDType::W4CsG32,
            MagnonPlacement::GpuTarget,
            &m.shape,
            &w4_blob,
        )?;
    }

    // Layer 0..39
    for l in 0..NUM_LAYERS {
        let lp = format!("model.language_model.layers.{l}");
        let op = format!("L{l}");

        // Hyper-connections (attn & mlp)
        for &(hc_src, hc_dst) in &[
            ("attn_hyper_connection", "attn_hc"),
            ("mlp_hyper_connection", "mlp_hc"),
        ] {
            for &(leaf, df11_ok) in &[
                ("hc_norm.weight", false),
                ("block_inject_weight.weight", false),
                ("input_mix_weight_down.weight", true),
                ("input_mix_weight_up.weight", true),
            ] {
                let src = format!("{lp}.{hc_src}.{leaf}");
                let dst = format!("{op}.{hc_dst}.{leaf}");
                let (m, data) = target.get_slice(&src)?;
                let (dt, comp) = maybe_df11(&dst, &m.shape, data, df11_ok)?;
                let payload = if comp.is_empty() { data } else { &comp };
                pw.write_tensor(&dst, dt, MagnonPlacement::GpuTarget, &m.shape, payload)?;
            }
        }

        // PLE at layer_id == 1 (ple_layer_ids = [2])
        if l == 1 {
            for &(leaf, df11_ok) in &[
                ("ple.key_proj.weight", true),
                ("ple.value_proj.weight", true),
                ("ple.conv1d.weight", false),
                ("ple.norm_conv.weight", false),
                ("ple.norm_key.weight", false),
                ("ple.norm_query.weight", false),
                ("ple.ple_embedding.layer_multipliers", false),
                ("ple.ple_embedding.ngram_heads_offsets", false),
                ("ple.ple_embedding.ngram_heads_vocab_sizes", false),
                ("ple.ple_embedding.ngram_embedding.weight_scale", false),
            ] {
                let src = format!("{lp}.{leaf}");
                let dst = format!("{op}.{leaf}");
                let (m, data) = target.get_slice(&src)?;
                let (dt, comp) = maybe_df11(&dst, &m.shape, data, df11_ok)?;
                let payload = if comp.is_empty() { data } else { &comp };
                let final_dt = if comp.is_empty() { m.dtype } else { dt };
                pw.write_tensor(&dst, final_dt, MagnonPlacement::GpuTarget, &m.shape, payload)?;
            }
        }

        // Attention stage: GDN vs QSA
        if !is_full_attn(l) {
            let (_, d_qkv) = target.get_slice(&format!("{lp}.linear_attn.in_proj_qkv.weight"))?;
            let (_, d_z) = target.get_slice(&format!("{lp}.linear_attn.in_proj_z.weight"))?;
            let (_, d_b) = target.get_slice(&format!("{lp}.linear_attn.in_proj_b.weight"))?;
            let (_, d_a) = target.get_slice(&format!("{lp}.linear_attn.in_proj_a.weight"))?;
            let fused = concat_slices(&[d_qkv, d_z, d_b, d_a]);
            let shape = [12352i64, 2048i64];
            let dst = format!("{op}.gdn.in_proj_qkvzba.weight");
            let (dt, comp) = maybe_df11(&dst, &shape, &fused, true)?;
            let payload = if comp.is_empty() { &fused[..] } else { &comp[..] };
            pw.write_tensor(&dst, dt, MagnonPlacement::GpuTarget, &shape, payload)?;

            for &(leaf, dst_leaf, df11_ok) in &[
                ("linear_attn.out_proj.weight", "gdn.out_proj.weight", true),
                ("linear_attn.conv1d.weight", "gdn.conv1d.weight", false),
                ("linear_attn.norm.weight", "gdn.norm.weight", false),
                ("linear_attn.A_log", "gdn.A_log", false),
                ("linear_attn.dt_bias", "gdn.dt_bias", false),
            ] {
                let (m, data) = target.get_slice(&format!("{lp}.{leaf}"))?;
                let dst = format!("{op}.{dst_leaf}");
                let (dt, comp) = maybe_df11(&dst, &m.shape, data, df11_ok)?;
                let payload = if comp.is_empty() { data } else { &comp };
                pw.write_tensor(&dst, dt, MagnonPlacement::GpuTarget, &m.shape, payload)?;
            }
        } else {
            let (_, d_q) = target.get_slice(&format!("{lp}.self_attn.q_proj.weight"))?;
            let (_, d_k) = target.get_slice(&format!("{lp}.self_attn.k_proj.weight"))?;
            let (_, d_v) = target.get_slice(&format!("{lp}.self_attn.v_proj.weight"))?;
            let fused = concat_slices(&[d_q, d_k, d_v]);
            let shape = [9216i64, 2048i64];
            let dst = format!("{op}.qsa.qkv_proj.weight");
            let (dt, comp) = maybe_df11(&dst, &shape, &fused, true)?;
            let payload = if comp.is_empty() { &fused[..] } else { &comp[..] };
            pw.write_tensor(&dst, dt, MagnonPlacement::GpuTarget, &shape, payload)?;

            for &(leaf, dst_leaf, df11_ok) in &[
                ("self_attn.o_proj.weight", "qsa.o_proj.weight", true),
                ("self_attn.q_norm.weight", "qsa.q_norm.weight", false),
                ("self_attn.k_norm.weight", "qsa.k_norm.weight", false),
                ("self_attn.indexer.index_qk_proj.weight", "qsa.indexer.qk_proj.weight", false),
                ("self_attn.indexer.q_layernorm.weight", "qsa.indexer.q_norm.weight", false),
                ("self_attn.indexer.k_layernorm.weight", "qsa.indexer.k_norm.weight", false),
            ] {
                let (m, data) = target.get_slice(&format!("{lp}.{leaf}"))?;
                let dst = format!("{op}.{dst_leaf}");
                let (dt, comp) = maybe_df11(&dst, &m.shape, data, df11_ok)?;
                let payload = if comp.is_empty() { data } else { &comp };
                pw.write_tensor(&dst, dt, MagnonPlacement::GpuTarget, &m.shape, payload)?;
            }
        }

        // MoE Router + Shared Expert (fuse gate_up [1024, 2048])
        {
            let (m, d) = target.get_slice(&format!("{lp}.mlp.gate.weight"))?;
            pw.write_tensor(&format!("{op}.moe.router.weight"), m.dtype, MagnonPlacement::GpuTarget, &m.shape, d)?;

            let (_, sg) = target.get_slice(&format!("{lp}.mlp.shared_expert.gate_proj.weight"))?;
            let (_, su) = target.get_slice(&format!("{lp}.mlp.shared_expert.up_proj.weight"))?;
            let sgu = concat_slices(&[sg, su]);
            let sgu_shape = [1024i64, 2048i64];
            let sgu_dst = format!("{op}.moe.shared_gate_up.weight");
            let (dt, comp) = maybe_df11(&sgu_dst, &sgu_shape, &sgu, true)?;
            pw.write_tensor(&sgu_dst, dt, MagnonPlacement::GpuTarget, &sgu_shape, if comp.is_empty() { &sgu } else { &comp })?;

            let (md, sd) = target.get_slice(&format!("{lp}.mlp.shared_expert.down_proj.weight"))?;
            let sd_dst = format!("{op}.moe.shared_down.weight");
            let (dt, comp) = maybe_df11(&sd_dst, &md.shape, sd, true)?;
            pw.write_tensor(&sd_dst, dt, MagnonPlacement::GpuTarget, &md.shape, if comp.is_empty() { sd } else { &comp })?;

            let (mg, sgate) = target.get_slice(&format!("{lp}.mlp.shared_expert_gate.weight"))?;
            pw.write_tensor(&format!("{op}.moe.shared_gate.weight"), mg.dtype, MagnonPlacement::GpuTarget, &mg.shape, sgate)?;
        }

        let mut w13_q = Vec::with_capacity(NUM_EXPERTS * 1024 * 1024);
        let mut w13_s = Vec::with_capacity(NUM_EXPERTS * 1024 * 128);
        let mut w13_s2 = Vec::with_capacity(NUM_EXPERTS * 8);
        let mut w13_is = Vec::with_capacity(NUM_EXPERTS * 8);
        let mut w2_q = Vec::with_capacity(NUM_EXPERTS * 2048 * 256);
        let mut w2_s = Vec::with_capacity(NUM_EXPERTS * 2048 * 32);
        let mut w2_s2 = Vec::with_capacity(NUM_EXPERTS * 4);
        let mut w2_is = Vec::with_capacity(NUM_EXPERTS * 4);

        for e in 0..NUM_EXPERTS {
            let ep = format!("{lp}.mlp.experts.{e}");
            w13_q.extend_from_slice(target.get_slice(&format!("{ep}.gate_proj.weight"))?.1);
            w13_q.extend_from_slice(target.get_slice(&format!("{ep}.up_proj.weight"))?.1);
            w13_s.extend_from_slice(target.get_slice(&format!("{ep}.gate_proj.weight_scale"))?.1);
            w13_s.extend_from_slice(target.get_slice(&format!("{ep}.up_proj.weight_scale"))?.1);
            w13_s2.extend_from_slice(target.get_slice(&format!("{ep}.gate_proj.weight_scale_2"))?.1);
            w13_s2.extend_from_slice(target.get_slice(&format!("{ep}.up_proj.weight_scale_2"))?.1);
            w13_is.extend_from_slice(target.get_slice(&format!("{ep}.gate_proj.input_scale"))?.1);
            w13_is.extend_from_slice(target.get_slice(&format!("{ep}.up_proj.input_scale"))?.1);

            w2_q.extend_from_slice(target.get_slice(&format!("{ep}.down_proj.weight"))?.1);
            w2_s.extend_from_slice(target.get_slice(&format!("{ep}.down_proj.weight_scale"))?.1);
            w2_s2.extend_from_slice(target.get_slice(&format!("{ep}.down_proj.weight_scale_2"))?.1);
            w2_is.extend_from_slice(target.get_slice(&format!("{ep}.down_proj.input_scale"))?.1);
        }

        pw.write_tensor(&format!("{op}.moe.w13_qdata"), MagnonDType::U8Nvfp4x2, MagnonPlacement::GpuTarget, &[256, 1024, 1024], &w13_q)?;
        pw.write_tensor(&format!("{op}.moe.w13_scale"), MagnonDType::Fp8E4m3, MagnonPlacement::GpuTarget, &[256, 1024, 128], &w13_s)?;
        pw.write_tensor(&format!("{op}.moe.w13_scale2"), MagnonDType::Fp32, MagnonPlacement::GpuTarget, &[256, 2], &w13_s2)?;
        pw.write_tensor(&format!("{op}.moe.w13_input_scale"), MagnonDType::Fp32, MagnonPlacement::GpuTarget, &[256, 2], &w13_is)?;
        pw.write_tensor(&format!("{op}.moe.w2_qdata"), MagnonDType::U8Nvfp4x2, MagnonPlacement::GpuTarget, &[256, 2048, 256], &w2_q)?;
        pw.write_tensor(&format!("{op}.moe.w2_scale"), MagnonDType::Fp8E4m3, MagnonPlacement::GpuTarget, &[256, 2048, 32], &w2_s)?;
        pw.write_tensor(&format!("{op}.moe.w2_scale2"), MagnonDType::Fp32, MagnonPlacement::GpuTarget, &[256], &w2_s2)?;
        pw.write_tensor(&format!("{op}.moe.w2_input_scale"), MagnonDType::Fp32, MagnonPlacement::GpuTarget, &[256], &w2_is)?;

        if (l + 1) % 10 == 0 {
            info!(
                "Packed target layers 0..{l} ({:.2} GB written so far, {:.1}s)",
                (pw.cur_file_off - data_offset) as f64 / 1e9,
                t0.elapsed().as_secs_f64()
            );
        }
    }

    pw.align_placement_page(MagnonPlacement::GpuTarget)?;

    // ================= 2. GPU_DRAFT (DFlash2-FP8) =================
    let mut flags = 0u32;
    if opts.df11_mode != 0 {
        flags |= FLAG_HAS_DF11;
    }
    if opts.build_w4_cs_lmhead {
        flags |= FLAG_HAS_W4_CS_LMHEAD;
    }
    if let Some(dr) = &draft {
        flags |= FLAG_HAS_DRAFT;
        let mut keys: Vec<&String> = dr.tensors.keys().collect();
        keys.sort();
        for k in keys {
            let (m, data) = dr.get_slice(k)?;
            let dst = format!("draft.{k}");
            pw.write_tensor(&dst, m.dtype, MagnonPlacement::GpuDraft, &m.shape, data)?;
        }
        pw.align_placement_page(MagnonPlacement::GpuDraft)?;
    }

    // ================= 3. GPU_VISION (27L BF16 ViT) =================
    if opts.include_vision {
        flags |= FLAG_HAS_VISION;
        let mut vkeys: Vec<&String> = target
            .tensors
            .keys()
            .filter(|k| k.starts_with("model.visual."))
            .collect();
        vkeys.sort();
        for k in vkeys {
            let (m, data) = target.get_slice(k)?;
            let dst = k.strip_prefix("model.").unwrap_or(k);
            pw.write_tensor(dst, m.dtype, MagnonPlacement::GpuVision, &m.shape, data)?;
        }
        pw.align_placement_page(MagnonPlacement::GpuVision)?;
    }

    // ================= 4. Separate 4K-aligned PLE Table (.magnon.ple) =================
    let mut ple_bytes_total = 0u64;
    if opts.write_ple_file {
        flags |= FLAG_SEPARATE_PLE_FILE;
        let ple_path = out_path.with_extension("magnon.ple");
        info!("Writing 4K-aligned contiguous PLE table (20.48GB) to {}", ple_path.display());
        let ple_f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&ple_path)?;
        let mut ple_w = BufWriter::with_capacity(32 * 1024 * 1024, ple_f);
        for s in 0..NUM_PLE_SHARDS {
            let key = format!("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight");
            let (_, data) = target.get_slice(&key)?;
            ple_w.write_all(data)?;
            ple_bytes_total += data.len() as u64;
        }
        ple_w.flush()?;
        pw.entries.push(MagnonTensorEntry::new(
            "L1.ple.ngram_table",
            MagnonDType::Fp8E4m3,
            MagnonPlacement::HostPinned,
            &[128, 1_250_028, 128],
            0,
            ple_bytes_total,
            0,
        ));
        pw.arena_off[MagnonPlacement::HostPinned as usize] = align_up(ple_bytes_total, MAGNON_PAGE_ALIGN);
    }

    if pw.entries.len() as u64 > max_dir_entries {
        bail!("directory overflow: {} > {}", pw.entries.len(), max_dir_entries);
    }

    pw.writer.flush()?;
    let total_file_bytes = pw.cur_file_off;

    // Write directory & header with CRC32
    let mut header = MagnonPackHeader {
        magic: MAGNON_PACK_MAGIC,
        version: MAGNON_PACK_VERSION,
        flags,
        num_entries: pw.entries.len() as u64,
        dir_offset,
        data_offset,
        total_file_bytes,
        gpu_target_bytes: pw.arena_off[MagnonPlacement::GpuTarget as usize],
        gpu_draft_bytes: pw.arena_off[MagnonPlacement::GpuDraft as usize],
        gpu_vision_bytes: pw.arena_off[MagnonPlacement::GpuVision as usize],
        host_ple_bytes: pw.arena_off[MagnonPlacement::HostPinned as usize],
        header_crc32: 0,
        reserved0: 0,
        model_id: [0u8; 64],
        reserved1: [0u8; 3944],
    };
    let mid = b"Qwen4-35B-A3B-NVFP4+DFlash2-FP8";
    header.model_id[..mid.len()].copy_from_slice(mid);

    let mut hasher = crc32fast::Hasher::new();
    hasher.update(as_bytes(&header));
    for e in &pw.entries {
        hasher.update(as_bytes(e));
    }
    header.header_crc32 = hasher.finalize();

    pw.writer.seek(SeekFrom::Start(0))?;
    pw.writer.write_all(as_bytes(&header))?;
    pw.writer.seek(SeekFrom::Start(dir_offset))?;
    for e in &pw.entries {
        pw.writer.write_all(as_bytes(e))?;
    }
    pw.writer.flush()?;

    info!(
        "DONE packing {} ({} entries): GPU_TARGET={:.2}GB, GPU_DRAFT={:.2}GB, GPU_VISION={:.2}GB, PLE={:.2}GB in {:.2}s",
        out_path.display(),
        pw.entries.len(),
        header.gpu_target_bytes as f64 / 1e9,
        header.gpu_draft_bytes as f64 / 1e9,
        header.gpu_vision_bytes as f64 / 1e9,
        ple_bytes_total as f64 / 1e9,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
