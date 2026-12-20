//! Fast parallel HuggingFace `.safetensors` directory indexer & zero-copy mmap reader.

use crate::format::MagnonDType;
use anyhow::{Context, Result, bail};
use memmap2::Mmap;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde::Deserialize;
use serde::de::{IgnoredAny, MapAccess, Visitor};
use std::fmt;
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

/// Lightweight header-only safetensors index (does NOT mmap all shards; skips `mtp.*` & `__metadata__`).
pub struct SafetensorsIndex {
    pub files: Vec<PathBuf>,
    pub tensors: FxHashMap<String, SafetensorMeta>,
}

#[derive(Deserialize)]
struct RawTensorDesc<'a> {
    dtype: &'a str,
    shape: Vec<i64>,
    data_offsets: [u64; 2],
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

struct HeaderMapSeed {
    file_idx: usize,
    base_off: u64,
    skip_mtp: bool,
}

impl<'de> serde::de::DeserializeSeed<'de> for HeaderMapSeed {
    type Value = Vec<(String, SafetensorMeta)>;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct HeaderVisitor {
            file_idx: usize,
            base_off: u64,
            skip_mtp: bool,
        }
        impl<'de> Visitor<'de> for HeaderVisitor {
            type Value = Vec<(String, SafetensorMeta)>;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("safetensors header JSON object")
            }
            fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut entries = Vec::with_capacity(map.size_hint().unwrap_or(256));
                while let Some(key) = map.next_key::<&str>()? {
                    if key == "__metadata__" || (self.skip_mtp && key.starts_with("mtp.")) {
                        let _: IgnoredAny = map.next_value()?;
                        continue;
                    }
                    let desc: RawTensorDesc<'de> = map.next_value()?;
                    let dt = parse_dtype(desc.dtype).map_err(serde::de::Error::custom)?;
                    entries.push((
                        key.to_owned(),
                        SafetensorMeta {
                            file_idx: self.file_idx,
                            dtype: dt,
                            shape: desc.shape,
                            data_offset: self.base_off + desc.data_offsets[0],
                            byte_size: desc.data_offsets[1] - desc.data_offsets[0],
                        },
                    ));
                }
                Ok(entries)
            }
        }
        deserializer.deserialize_map(HeaderVisitor {
            file_idx: self.file_idx,
            base_off: self.base_off,
            skip_mtp: self.skip_mtp,
        })
    }
}

fn parse_shard_header(
    path: &Path,
    file_idx: usize,
    skip_mtp: bool,
) -> Result<(File, Vec<(String, SafetensorMeta)>)> {
    let mut f = File::open(path).with_context(|| format!("failed opening {}", path.display()))?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)?;
    let hdr_len = u64::from_le_bytes(len_buf);
    let mut hdr_bytes = vec![0u8; hdr_len as usize];
    f.read_exact(&mut hdr_bytes)?;
    let base_off = 8 + hdr_len;
    let mut de = serde_json::Deserializer::from_slice(&hdr_bytes);
    let entries = serde::de::DeserializeSeed::deserialize(
        HeaderMapSeed {
            file_idx,
            base_off,
            skip_mtp,
        },
        &mut de,
    )
    .with_context(|| format!("failed parsing safetensors header in {}", path.display()))?;
    Ok((f, entries))
}

fn list_safetensors_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .with_context(|| format!("failed reading dir {}", dir.display()))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .collect();
    files.sort();
    if files.is_empty() {
        bail!("no .safetensors files found in {}", dir.display());
    }
    Ok(files)
}

impl SafetensorsIndex {
    pub fn open(dir: impl AsRef<Path>, skip_mtp: bool) -> Result<Self> {
        let files = list_safetensors_files(dir.as_ref())?;
        let per_file: Vec<Vec<(String, SafetensorMeta)>> = files
            .par_iter()
            .enumerate()
            .map(|(file_idx, path)| -> Result<_> {
                let (_f, entries) = parse_shard_header(path, file_idx, skip_mtp)?;
                Ok(entries)
            })
            .collect::<Result<Vec<_>>>()?;

        let total_est: usize = per_file.iter().map(|v| v.len()).sum();
        let mut tensors = FxHashMap::with_capacity_and_hasher(total_est, Default::default());
        for entries in per_file {
            for (k, v) in entries {
                tensors.insert(k, v);
            }
        }
        Ok(Self { files, tensors })
    }

    pub fn get(&self, name: &str) -> Result<&SafetensorMeta> {
        self.tensors
            .get(name)
            .with_context(|| format!("missing tensor in safetensors: {name}"))
    }
}

impl SafetensorsDir {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let files = list_safetensors_files(dir.as_ref())?;
        let per_file: Vec<(Mmap, Vec<(String, SafetensorMeta)>)> = files
            .par_iter()
            .enumerate()
            .map(|(file_idx, path)| -> Result<_> {
                let (mut f, entries) = parse_shard_header(path, file_idx, false)?;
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
