//! Standalone HuggingFace Safetensors Pre-Quantized Exporter for Hy4.1-flash-NVFP4-MXFP8.
//!
//! Exports a 100% self-contained, uploadable HuggingFace `.safetensors` directory (no symlinks,
//! no dependency on the original model directory):
//! - Quantizes the exact Scheme C-A BF16 attention/MoE-dense/DFly2.1 weights (361 tensors) on GPU
//!   using `quantize_bf16_to_mxfp8_linear` -> standard `F8_E4M3` (`{name}`) + row-major `U8` UE8M0
//!   (`{name}_scale_ue8m0`), bit-for-bit identical to online quantization.
//! - Preserves ALL other weights verbatim (`L0 MLP`, `q_a`/`kv_a`/`kv_b`, `lm_head`, `router`,
//!   `IndexPool`, `iHC`, `Engram` GPU+Host, `embed_tokens`, all 251,904 NVFP4 routed expert tensors,
//!   and all `vit.*` Vision encoder weights).
//! - Packs shards in clean locality-separated groups (GPU Dense/MXFP8 -> DFly2.1 -> NVFP4 Experts
//!   -> Vision -> Host Embed/Lookup -> Host Engram) so Magnon streams only needed GPU shards in a
//!   single sequential pass with zero online quantization!

use crate::format::MagnonDType;
use crate::loader::{ModelArch, detect_model_arch};
use crate::safetensors::{SafetensorMeta, SafetensorsIndex};
use anyhow::{Context, Result, bail};
use magnon_ffi::quantize_bf16_to_mxfp8_linear;
use rustc_hash::FxHashSet;
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::time::Instant;
use tracing::info;

#[derive(Debug, Clone)]
pub struct ExportReport {
    pub num_shards: usize,
    pub total_tensors_out: usize,
    pub num_mxfp8_quantized: usize,
    pub total_bytes_written: u64,
    pub elapsed_ms: f64,
}

fn dtype_to_st_str(dt: MagnonDType) -> Result<&'static str> {
    match dt {
        MagnonDType::Bf16 => Ok("BF16"),
        MagnonDType::Fp16 => Ok("F16"),
        MagnonDType::Fp32 => Ok("F32"),
        MagnonDType::Fp8E4m3 => Ok("F8_E4M3"),
        MagnonDType::U8Nvfp4x2 | MagnonDType::Ue8m0 => Ok("U8"),
        MagnonDType::I64 => Ok("I64"),
        MagnonDType::I32 => Ok("I32"),
        other => bail!("unsupported safetensors export dtype: {other:?}"),
    }
}

/// Exact set of Scheme C-A BF16 tensors quantized to MXFP8-E4M3 + linear UE8M0.
fn hy4_mxfp8_tensor_set() -> FxHashSet<String> {
    let mut s = FxHashSet::default();
    for l in 0..42usize {
        s.insert(format!("model.layers.{l}.self_attn.q_b_proj.weight"));
        s.insert(format!("model.layers.{l}.self_attn.linear_gate.weight"));
        s.insert(format!("model.layers.{l}.self_attn.o_proj.weight"));
    }
    for l in 1..42usize {
        s.insert(format!("model.layers.{l}.mlp.routed_expert_down_proj.weight"));
        s.insert(format!("model.layers.{l}.mlp.routed_expert_up_proj.weight"));
        s.insert(format!("model.layers.{l}.mlp.shared_experts.gate_proj.weight"));
        s.insert(format!("model.layers.{l}.mlp.shared_experts.up_proj.weight"));
        s.insert(format!("model.layers.{l}.mlp.shared_experts.down_proj.weight"));
    }
    for d in 0..5usize {
        s.insert(format!("model.dfly_layers.{d}.self_attn.q_b_proj.weight"));
        s.insert(format!("model.dfly_layers.{d}.self_attn.linear_gate.weight"));
        s.insert(format!("model.dfly_layers.{d}.self_attn.o_proj.weight"));
        s.insert(format!("model.dfly_layers.{d}.mlp.gate_proj.weight"));
        s.insert(format!("model.dfly_layers.{d}.mlp.up_proj.weight"));
        s.insert(format!("model.dfly_layers.{d}.mlp.down_proj.weight"));
    }
    s
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum TensorGroup {
    GpuDense = 0,
    GpuDfly = 1,
    GpuExperts = 2,
    Vision = 3,
    HostSmall = 4,
    HostEngram = 5,
}

fn classify_tensor(name: &str) -> TensorGroup {
    if name.contains(".multi_head_embedding.embedding.weight") {
        TensorGroup::HostEngram
    } else if name == "model.embed_tokens.weight" || name.ends_with(".engram_layer.lookup_table") {
        TensorGroup::HostSmall
    } else if name.starts_with("vit.") || name.starts_with("visual.") {
        TensorGroup::Vision
    } else if name.starts_with("model.dfly_layers.") {
        TensorGroup::GpuDfly
    } else if name.contains(".mlp.experts.") {
        TensorGroup::GpuExperts
    } else {
        TensorGroup::GpuDense
    }
}

/// Natural layer-order sort key so GPU Target Dense/MXFP8 shards stream sequentially by layer!
fn natural_sort_key(name: &str) -> (u8, usize, String) {
    if let Some(rest) = name.strip_prefix("model.layers.") {
        if let Some((num_s, tail)) = rest.split_once('.') {
            if let Ok(l) = num_s.parse::<usize>() {
                return (1, l, tail.to_owned());
            }
        }
    }
    if let Some(rest) = name.strip_prefix("model.dfly_layers.") {
        if let Some((num_s, tail)) = rest.split_once('.') {
            if let Ok(d) = num_s.parse::<usize>() {
                return (2, d, tail.to_owned());
            }
        }
    }
    (0, 0, name.to_owned())
}

struct OutTensorPlan {
    name: String,
    dtype_str: &'static str,
    shape: Vec<i64>,
    byte_size: u64,
    src_file_idx: usize,
    src_offset: u64,
    src_bytes: u64,
    is_mxfp8_q: bool,     // read BF16 from src, quantize -> emit F8_E4M3
    is_mxfp8_scale: bool, // companion scale emitted right after is_mxfp8_q
}

enum ShardJob {
    /// Raw byte-for-byte copy of an untouched single-group source shard (e.g. pure Experts or 30GB Engram)
    VerbatimCopy {
        src_file_idx: usize,
        tensor_names: Vec<String>,
        file_bytes: u64,
    },
    /// Repacked shard built from ordered source/quantized tensors (strictly contiguous 0-gap safetensors!)
    Repack {
        entries: Vec<OutTensorPlan>,
        payload_bytes: u64,
    },
}

fn write_repacked_shard(
    out_path: &Path,
    src_files: &[File],
    entries: &[OutTensorPlan],
    device_id: i32,
) -> Result<u64> {
    // 1. Build strictly contiguous 0-gap safetensors JSON header (padded to 64B boundary with spaces)
    let mut hdr_map = Map::with_capacity(entries.len() + 1);
    hdr_map.insert(
        "__metadata__".to_owned(),
        json!({
            "format": "pt",
            "magnon_quant": "hy4_nvfp4_mxfp8_ue8m0_linear"
        }),
    );
    let mut cursor = 0u64;
    for e in entries {
        let start = cursor;
        let end = cursor + e.byte_size;
        hdr_map.insert(
            e.name.clone(),
            json!({
                "dtype": e.dtype_str,
                "shape": e.shape,
                "data_offsets": [start, end]
            }),
        );
        cursor = end;
    }
    let mut hdr_bytes = serde_json::to_vec(&Value::Object(hdr_map))?;
    // Pad (8 + hdr_bytes.len()) to 64-byte alignment using legal trailing JSON whitespace (0x20)
    let pad = (64 - ((8 + hdr_bytes.len()) % 64)) % 64;
    hdr_bytes.resize(hdr_bytes.len() + pad, b' ');

    let out_f = File::create(out_path)
        .with_context(|| format!("failed creating shard {}", out_path.display()))?;
    let mut writer = BufWriter::with_capacity(16 * 1024 * 1024, out_f);
    writer.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
    writer.write_all(&hdr_bytes)?;

    // 2. Stream payloads in exact header order (cache companion scale from immediately preceding quant!)
    let mut pending_scale: Option<Vec<u8>> = None;
    let mut io_buf = Vec::<u8>::new();
    for e in entries {
        if e.is_mxfp8_q {
            let rows = e.shape[0];
            let cols = e.shape[1];
            io_buf.resize(e.src_bytes as usize, 0);
            src_files[e.src_file_idx]
                .read_exact_at(&mut io_buf, e.src_offset)
                .with_context(|| format!("read_exact_at failed for {}", e.name))?;
            let (fp8, sf) = quantize_bf16_to_mxfp8_linear(device_id, &io_buf, rows, cols)?;
            if fp8.len() as u64 != e.byte_size {
                bail!("MXFP8 qdata size mismatch for {}", e.name);
            }
            writer.write_all(&fp8)?;
            pending_scale = Some(sf);
        } else if e.is_mxfp8_scale {
            let sf = pending_scale
                .take()
                .with_context(|| format!("missing pending scale for {}", e.name))?;
            if sf.len() as u64 != e.byte_size {
                bail!("MXFP8 scale size mismatch for {}", e.name);
            }
            writer.write_all(&sf)?;
        } else {
            // Verbatim tensor payload copy (chunked for large tensors like embed_tokens)
            let mut rem = e.byte_size as usize;
            let mut off = e.src_offset;
            const CHUNK: usize = 32 * 1024 * 1024;
            if io_buf.len() < rem.min(CHUNK) {
                io_buf.resize(rem.min(CHUNK), 0);
            }
            while rem > 0 {
                let take = rem.min(CHUNK);
                src_files[e.src_file_idx]
                    .read_exact_at(&mut io_buf[..take], off)
                    .with_context(|| format!("read_exact_at failed for {}", e.name))?;
                writer.write_all(&io_buf[..take])?;
                off += take as u64;
                rem -= take;
            }
        }
    }
    writer.flush()?;
    Ok(8 + hdr_bytes.len() as u64 + cursor)
}

fn copy_file_buffered(src: &Path, dst: &Path) -> Result<u64> {
    let mut r = File::open(src).with_context(|| format!("open {}", src.display()))?;
    let mut w = File::create(dst).with_context(|| format!("create {}", dst.display()))?;
    let mut buf = vec![0u8; 32 * 1024 * 1024];
    let mut total = 0u64;
    loop {
        let n = r.read(&mut buf)?;
        if n == 0 {
            break;
        }
        w.write_all(&buf[..n])?;
        total += n as u64;
    }
    w.flush()?;
    Ok(total)
}

pub fn export_hy4_mxfp8_safetensors(
    src_dir: &Path,
    out_dir: &Path,
    device_id: i32,
) -> Result<ExportReport> {
    let t0 = Instant::now();
    if detect_model_arch(src_dir) != ModelArch::Hy4Flash {
        bail!(
            "export_hy4_mxfp8_safetensors currently supports Hy4.1-flash-NVFP4 only (got {:?})",
            detect_model_arch(src_dir)
        );
    }
    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed creating output dir {}", out_dir.display()))?;

    // 1. Index ALL tensors (skip_mtp = false -> 100% lossless preservation of every tensor!)
    let idx = SafetensorsIndex::open(src_dir, false)?;
    let mxfp8_set = hy4_mxfp8_tensor_set();

    // Verify source isn't already pre-quantized
    let mut already_quant = 0usize;
    let mut to_quant = 0usize;
    for name in &mxfp8_set {
        if let Some(m) = idx.tensors.get(name) {
            if m.dtype == MagnonDType::Fp8E4m3 {
                already_quant += 1;
            } else if m.dtype == MagnonDType::Bf16 {
                to_quant += 1;
            }
        }
    }
    if already_quant > 0 && to_quant == 0 {
        bail!(
            "source directory {} already appears to be MXFP8 pre-quantized ({already_quant} FP8 tensors)",
            src_dir.display()
        );
    }
    info!(
        "Exporting standalone Hy4.1-flash-NVFP4-MXFP8: {} source shards, {} source tensors ({} BF16 -> MXFP8-E4M3+UE8M0)",
        idx.files.len(),
        idx.tensors.len(),
        to_quant
    );

    // 2. Group source tensors by source file to identify pure untouched shards (Experts / 30GB Engram)
    let mut by_file: Vec<Vec<(String, SafetensorMeta)>> =
        (0..idx.files.len()).map(|_| Vec::new()).collect();
    for (name, meta) in &idx.tensors {
        by_file[meta.file_idx].push((name.clone(), meta.clone()));
    }

    let mut verbatim_experts: Vec<ShardJob> = Vec::new();
    let mut verbatim_engrams: Vec<ShardJob> = Vec::new();
    let mut repack_by_group: BTreeMap<TensorGroup, Vec<(String, SafetensorMeta)>> = BTreeMap::new();

    for (file_idx, entries) in by_file.into_iter().enumerate() {
        let has_mxfp8 = entries.iter().any(|(n, _)| mxfp8_set.contains(n));
        let first_grp = entries.first().map(|(n, _)| classify_tensor(n));
        let all_same_grp = !entries.is_empty()
            && entries.iter().all(|(n, _)| Some(classify_tensor(n)) == first_grp);
        if !has_mxfp8
            && all_same_grp
            && matches!(
                first_grp,
                Some(TensorGroup::GpuExperts) | Some(TensorGroup::HostEngram)
            )
        {
            let file_bytes = fs::metadata(&idx.files[file_idx])?.len();
            let names: Vec<String> = entries.into_iter().map(|(n, _)| n).collect();
            let job = ShardJob::VerbatimCopy {
                src_file_idx: file_idx,
                tensor_names: names,
                file_bytes,
            };
            if first_grp == Some(TensorGroup::GpuExperts) {
                verbatim_experts.push(job);
            } else {
                verbatim_engrams.push(job);
            }
        } else {
            for (n, m) in entries {
                repack_by_group.entry(classify_tensor(&n)).or_default().push((n, m));
            }
        }
    }

    // 3. Build ordered ShardJob list:
    //    GpuDense (split <= 4.5 GB) -> GpuDfly -> Verbatim Experts -> Vision -> HostSmall -> Verbatim Engrams
    const MAX_SHARD_BYTES: u64 = 4_500_000_000;
    let mut jobs: Vec<ShardJob> = Vec::new();
    let mut num_mxfp8_quantized = 0usize;

    let mut push_repack_group =
        |jobs: &mut Vec<ShardJob>, mut items: Vec<(String, SafetensorMeta)>| -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        items.sort_by(|a, b| natural_sort_key(&a.0).cmp(&natural_sort_key(&b.0)));
        let mut cur_entries: Vec<OutTensorPlan> = Vec::new();
        let mut cur_bytes = 0u64;

        for (name, m) in items {
            if mxfp8_set.contains(&name) && m.dtype == MagnonDType::Bf16 {
                if m.shape.len() != 2 || (m.shape[0] & 127) != 0 || (m.shape[1] & 127) != 0 {
                    bail!("MXFP8 tensor {name} unexpected shape {:?}", m.shape);
                }
                let rows = m.shape[0];
                let cols = m.shape[1];
                let q_bytes = (rows as u64) * (cols as u64);
                let s_bytes = (rows as u64) * ((cols as u64) >> 5);
                if !cur_entries.is_empty() && cur_bytes + q_bytes + s_bytes > MAX_SHARD_BYTES {
                    jobs.push(ShardJob::Repack {
                        entries: std::mem::take(&mut cur_entries),
                        payload_bytes: cur_bytes,
                    });
                    cur_bytes = 0;
                }
                cur_entries.push(OutTensorPlan {
                    name: name.clone(),
                    dtype_str: "F8_E4M3",
                    shape: vec![rows, cols],
                    byte_size: q_bytes,
                    src_file_idx: m.file_idx,
                    src_offset: m.data_offset,
                    src_bytes: m.byte_size,
                    is_mxfp8_q: true,
                    is_mxfp8_scale: false,
                });
                cur_entries.push(OutTensorPlan {
                    name: format!("{name}_scale_ue8m0"),
                    dtype_str: "U8",
                    shape: vec![rows, cols >> 5],
                    byte_size: s_bytes,
                    src_file_idx: m.file_idx,
                    src_offset: 0,
                    src_bytes: 0,
                    is_mxfp8_q: false,
                    is_mxfp8_scale: true,
                });
                cur_bytes += q_bytes + s_bytes;
                num_mxfp8_quantized += 1;
            } else {
                let dt_str = dtype_to_st_str(m.dtype)?;
                if !cur_entries.is_empty() && cur_bytes + m.byte_size > MAX_SHARD_BYTES {
                    jobs.push(ShardJob::Repack {
                        entries: std::mem::take(&mut cur_entries),
                        payload_bytes: cur_bytes,
                    });
                    cur_bytes = 0;
                }
                cur_entries.push(OutTensorPlan {
                    name,
                    dtype_str: dt_str,
                    shape: m.shape,
                    byte_size: m.byte_size,
                    src_file_idx: m.file_idx,
                    src_offset: m.data_offset,
                    src_bytes: m.byte_size,
                    is_mxfp8_q: false,
                    is_mxfp8_scale: false,
                });
                cur_bytes += m.byte_size;
            }
        }
        if !cur_entries.is_empty() {
            jobs.push(ShardJob::Repack {
                entries: cur_entries,
                payload_bytes: cur_bytes,
            });
        }
        Ok(())
    };

    if let Some(v) = repack_by_group.remove(&TensorGroup::GpuDense) {
        push_repack_group(&mut jobs, v)?;
    }
    if let Some(v) = repack_by_group.remove(&TensorGroup::GpuDfly) {
        push_repack_group(&mut jobs, v)?;
    }
    jobs.extend(verbatim_experts);
    if let Some(v) = repack_by_group.remove(&TensorGroup::GpuExperts) {
        push_repack_group(&mut jobs, v)?;
    }
    if let Some(v) = repack_by_group.remove(&TensorGroup::Vision) {
        push_repack_group(&mut jobs, v)?;
    }
    if let Some(v) = repack_by_group.remove(&TensorGroup::HostSmall) {
        push_repack_group(&mut jobs, v)?;
    }
    jobs.extend(verbatim_engrams);
    if let Some(v) = repack_by_group.remove(&TensorGroup::HostEngram) {
        push_repack_group(&mut jobs, v)?;
    }

    // 4. Open source shard file descriptors for pread
    let src_files: Vec<File> = idx
        .files
        .iter()
        .map(|p| File::open(p).with_context(|| format!("failed opening {}", p.display())))
        .collect::<Result<Vec<_>>>()?;

    let total_shards = jobs.len();
    let mut weight_map: BTreeMap<String, String> = BTreeMap::new();
    let mut total_bytes_written = 0u64;
    let mut total_payload_size = 0u64;

    for (i, job) in jobs.iter().enumerate() {
        let shard_name = format!("model-{:05}-of-{:05}.safetensors", i + 1, total_shards);
        let out_path = out_dir.join(&shard_name);
        let ts = Instant::now();
        match job {
            ShardJob::Repack {
                entries,
                payload_bytes,
            } => {
                let written = write_repacked_shard(&out_path, &src_files, entries, device_id)?;
                for e in entries {
                    weight_map.insert(e.name.clone(), shard_name.clone());
                }
                total_bytes_written += written;
                total_payload_size += *payload_bytes;
                info!(
                    "  [{:>2}/{}] Wrote repacked {} ({:.2} GB, {} tensors) in {:.2}s",
                    i + 1,
                    total_shards,
                    shard_name,
                    written as f64 / 1e9,
                    entries.len(),
                    ts.elapsed().as_secs_f64()
                );
            }
            ShardJob::VerbatimCopy {
                src_file_idx,
                tensor_names,
                file_bytes,
            } => {
                let written = copy_file_buffered(&idx.files[*src_file_idx], &out_path)?;
                for n in tensor_names {
                    weight_map.insert(n.clone(), shard_name.clone());
                }
                total_bytes_written += written;
                total_payload_size += *file_bytes;
                info!(
                    "  [{:>2}/{}] Copied verbatim {} ({:.2} GB, {} tensors) in {:.2}s",
                    i + 1,
                    total_shards,
                    shard_name,
                    written as f64 / 1e9,
                    tensor_names.len(),
                    ts.elapsed().as_secs_f64()
                );
            }
        }
    }

    // 5. Write standard HuggingFace model.safetensors.index.json
    let index_json = json!({
        "metadata": {
            "total_size": total_payload_size,
            "format": "safetensors",
            "magnon_quant": "hy4_nvfp4_mxfp8_ue8m0_linear"
        },
        "weight_map": weight_map
    });
    fs::write(
        out_dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&index_json)?,
    )?;

    // 6. Copy all auxiliary files (tokenizer*, chat_template*, generation_config, processor_config, etc.)
    //    and annotate config.json with clean MXFP8 quantization metadata!
    for entry in fs::read_dir(src_dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let fname = match path.file_name().and_then(|s| s.to_str()) {
            Some(s) => s,
            None => continue,
        };
        if fname.ends_with(".safetensors") || fname == "model.safetensors.index.json" {
            continue;
        }
        if fname == "config.json" {
            let mut cfg: Value = serde_json::from_str(&fs::read_to_string(&path)?)?;
            if let Some(obj) = cfg.as_object_mut() {
                obj.insert(
                    "magnon_mxfp8_quantization".to_owned(),
                    json!({
                        "format": "mxfp8_e4m3_ue8m0_block32_linear",
                        "block_size": 32,
                        "weight_dtype": "F8_E4M3",
                        "scale_dtype": "U8_UE8M0",
                        "scale_layout": "row_major_linear",
                        "scale_suffix": "_scale_ue8m0",
                        "num_quantized_tensors": num_mxfp8_quantized,
                        "quantized_modules": [
                            "model.layers.*.self_attn.q_b_proj",
                            "model.layers.*.self_attn.linear_gate",
                            "model.layers.*.self_attn.o_proj",
                            "model.layers.1..41.mlp.routed_expert_down_proj",
                            "model.layers.1..41.mlp.routed_expert_up_proj",
                            "model.layers.1..41.mlp.shared_experts.gate_proj",
                            "model.layers.1..41.mlp.shared_experts.up_proj",
                            "model.layers.1..41.mlp.shared_experts.down_proj",
                            "model.dfly_layers.*.self_attn.q_b_proj",
                            "model.dfly_layers.*.self_attn.linear_gate",
                            "model.dfly_layers.*.self_attn.o_proj",
                            "model.dfly_layers.*.mlp.gate_proj",
                            "model.dfly_layers.*.mlp.up_proj",
                            "model.dfly_layers.*.mlp.down_proj"
                        ],
                        "preserved_bf16_modules": [
                            "lm_head",
                            "model.embed_tokens",
                            "model.layers.0.mlp.*",
                            "model.layers.*.self_attn.q_a_proj",
                            "model.layers.*.self_attn.kv_a_proj_with_mqa",
                            "model.layers.*.self_attn.kv_b_proj",
                            "model.layers.*.self_attn.compressed_indexer.*",
                            "model.layers.*.mlp.gate",
                            "model.layers.*.engram_layer.*",
                            "vit.*"
                        ]
                    }),
                );
            }
            fs::write(out_dir.join("config.json"), serde_json::to_vec_pretty(&cfg)?)?;
        } else {
            fs::copy(&path, out_dir.join(fname))?;
        }
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    info!(
        "Exported standalone Hy4.1-flash-NVFP4-MXFP8 to {} ({} shards, {} tensors, {} MXFP8 quantized, {:.2} GB) in {:.1}s",
        out_dir.display(),
        total_shards,
        weight_map.len(),
        num_mxfp8_quantized,
        total_bytes_written as f64 / 1e9,
        elapsed_ms / 1000.0
    );

    Ok(ExportReport {
        num_shards: total_shards,
        total_tensors_out: weight_map.len(),
        num_mxfp8_quantized,
        total_bytes_written,
        elapsed_ms,
    })
}
