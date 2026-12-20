//! Fast parallel HuggingFace `.safetensors` directory indexer & zero-copy mmap reader.

use crate::format::MagnonDType;
use anyhow::{Context, Result, bail};
use memmap2::Mmap;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde_json::Value;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct SafetensorMeta {
    pub file_idx: usize,
    pub dtype: MagnonDType,
    pub shape: Vec<i64>,
    pub data_offset: u64, // absolute offset from start of file
    pub byte_size: u64,
}

pub struct SafetensorsDir {
    pub files: Vec<PathBuf>,
    pub mmaps: Vec<Mmap>,
    pub tensors: FxHashMap<String, SafetensorMeta>,
}

fn parse_dtype(s: &str) -> Result<MagnonDType> {
    match s {
        "BF16" => Ok(MagnonDType::Bf16),
        "F16" => Ok(MagnonDType::Fp16),
        "F32" => Ok(MagnonDType::Fp32),
        "F8_E4M3" => Ok(MagnonDType::Fp8E4m3),
        "U8" => Ok(MagnonDType::U8Nvfp4x2),
        "I64" => Ok(MagnonDType::I64),
        "I32" => Ok(MagnonDType::I32),
        other => bail!("unsupported safetensors dtype: {other}"),
    }
}

impl SafetensorsDir {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let mut files: Vec<PathBuf> = fs::read_dir(dir)
            .with_context(|| format!("failed reading dir {}", dir.display()))?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
            .collect();
        files.sort();
        if files.is_empty() {
            bail!("no .safetensors files found in {}", dir.display());
        }

        // Parse headers in parallel across all shards (<20ms for 124,267 tensors)
        let per_file: Vec<(Mmap, Vec<(String, SafetensorMeta)>)> = files
            .par_iter()
            .enumerate()
            .map(|(file_idx, path)| -> Result<_> {
                let mut f = File::open(path)?;
                let mut len_buf = [0u8; 8];
                f.read_exact(&mut len_buf)?;
                let hdr_len = u64::from_le_bytes(len_buf);
                let mut hdr_bytes = vec![0u8; hdr_len as usize];
                f.read_exact(&mut hdr_bytes)?;
                let base_off = 8 + hdr_len;
                let root: Value = serde_json::from_slice(&hdr_bytes)?;
                let obj = root
                    .as_object()
                    .ok_or_else(|| anyhow::anyhow!("invalid safetensors header"))?;

                let mut entries = Vec::with_capacity(obj.len());
                for (name, val) in obj {
                    if name == "__metadata__" {
                        continue;
                    }
                    let dt = parse_dtype(val["dtype"].as_str().unwrap_or(""))?;
                    let shape: Vec<i64> = val["shape"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_i64().unwrap())
                        .collect();
                    let offs = val["data_offsets"].as_array().unwrap();
                    let o0 = offs[0].as_u64().unwrap();
                    let o1 = offs[1].as_u64().unwrap();
                    entries.push((
                        name.clone(),
                        SafetensorMeta {
                            file_idx,
                            dtype: dt,
                            shape,
                            data_offset: base_off + o0,
                            byte_size: o1 - o0,
                        },
                    ));
                }

                f.seek(SeekFrom::Start(0))?;
                let mmap = unsafe { Mmap::map(&f)? };
                Ok((mmap, entries))
            })
            .collect::<Result<Vec<_>>>()?;

        let mut mmaps = Vec::with_capacity(files.len());
        let total_est: usize = per_file.iter().map(|(_, v)| v.len()).sum();
        let mut tensors = FxHashMap::with_capacity_and_hasher(total_est, Default::default());
        for (mmap, entries) in per_file {
            mmaps.push(mmap);
            for (k, v) in entries {
                tensors.insert(k, v);
            }
        }

        Ok(Self {
            files,
            mmaps,
            tensors,
        })
    }

    pub fn get_slice(&self, name: &str) -> Result<(&SafetensorMeta, &[u8])> {
        let meta = self
            .tensors
            .get(name)
            .with_context(|| format!("missing tensor: {name}"))?;
        let mm = &self.mmaps[meta.file_idx];
        let s = meta.data_offset as usize;
        let e = s + meta.byte_size as usize;
        Ok((meta, &mm[s..e]))
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }
}
