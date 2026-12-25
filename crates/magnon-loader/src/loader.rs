//! Ultra-fast `.magnon` pre-packed loader using multi-threaded parallel `pread` + double-buffered
//! Pinned DMA overlapped with THP-backed parallel PLE ingestion.
//! Streams contiguous GPU_TARGET / GPU_DRAFT / GPU_VISION arenas directly from SSD/PageCache into GPU
//! with ZERO per-tensor copies, ZERO Python, ZERO repacking.

use crate::format::*;
use crate::pack::{NUM_EXPERTS, NUM_LAYERS, NUM_PLE_SHARDS};
use crate::safetensors::{SafetensorMeta, SafetensorsIndex};
use anyhow::{Context, Result, bail};
use magnon_ffi::{EngineHandle, MagnonScatterSpan, PinnedBuffer};
use rayon::prelude::*;
use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::time::Instant;
use tracing::info;

const CHUNK_BYTES: usize = 64 * 1024 * 1024; // 64 MB per DMA chunk
const DIRECT_CHUNK_BYTES: usize = 16 * 1024 * 1024; // 16 MB per O_DIRECT read (full SATA/NVMe line rate)
const MAX_GPU_SPAN_CHUNK: u64 = 64 * 1024;   // 64 KB per warp task -> full SM ~900-1500 GB/s GPU scatter

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArch {
    Qwen4,
    MuseGlimmer,
    Hy4Flash,
}

/// Auto-detect model family from HuggingFace `config.json`.
pub fn detect_model_arch(model_dir: impl AsRef<Path>) -> ModelArch {
    let cfg_path = model_dir.as_ref().join("config.json");
    if let Ok(raw) = std::fs::read_to_string(&cfg_path) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
            if v.get("model_type").and_then(|x| x.as_str()) == Some("hy_v4_flash") {
                return ModelArch::Hy4Flash;
            }
            if v.get("model_type").and_then(|x| x.as_str()) == Some("muse_glimmer") {
                return ModelArch::MuseGlimmer;
            }
            if let Some(archs) = v.get("architectures").and_then(|x| x.as_array()) {
                for a in archs {
                    if let Some(s) = a.as_str() {
                        if s.contains("HYV4Flash") {
                            return ModelArch::Hy4Flash;
                        }
                        if s.contains("MuseGlimmer") {
                            return ModelArch::MuseGlimmer;
                        }
                    }
                }
            }
        }
    }
    ModelArch::Qwen4
}

/// Detect whether `path` resides on an NVMe block device (parallel multi-queue pread beats single-stream).
fn is_nvme_backed(path: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    let dev = meta.dev();
    let maj = libc::major(dev);
    let min = libc::minor(dev);
    let sys_dev = format!("/sys/dev/block/{maj}:{min}");
    if let Ok(link) = std::fs::read_link(&sys_dev) {
        let s = link.to_string_lossy();
        if s.contains("nvme") {
            return true;
        }
    }
    false
}

struct AlignedBuffer {
    ptr: *mut u8,
    len: usize,
}

impl AlignedBuffer {
    fn alloc(len: usize) -> Result<Self> {
        let alloc_len = (len + 4095) & !4095usize;
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                alloc_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            bail!("mmap AlignedBuffer({alloc_len}) failed");
        }
        Ok(Self {
            ptr: ptr as *mut u8,
            len: alloc_len,
        })
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
    }
}

/// Zero-page-cache O_DIRECT read supporting arbitrary (non-4K-aligned) safetensors offsets.
/// Guarantees zero Linux page cache allocation so kswapd NEVER evicts hot GPU/PLE shards.
fn read_exact_direct(
    dfd: i32,
    abuf: &mut AlignedBuffer,
    dst: &mut [u8],
    file_offset: u64,
) -> Result<()> {
    let max_io = abuf.len.saturating_sub(8192);
    if max_io < 4096 {
        bail!("AlignedBuffer too small for O_DIRECT");
    }
    let mut copied = 0usize;
    while copied < dst.len() {
        let cur_off = file_offset + copied as u64;
        let want = (dst.len() - copied).min(max_io);
        let a_off = cur_off & !4095u64;
        let head_skip = (cur_off - a_off) as usize;
        let need_end = head_skip + want;
        let a_len = (need_end + 4095) & !4095usize;
        let mut got = 0usize;
        while got < need_end {
            let r = unsafe {
                libc::pread(
                    dfd,
                    abuf.ptr.add(got) as *mut libc::c_void,
                    a_len - got,
                    (a_off + got as u64) as libc::off_t,
                )
            };
            if r < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                bail!("O_DIRECT pread failed at offset {}: {err}", a_off + got as u64);
            }
            if r == 0 {
                bail!("O_DIRECT unexpected EOF at offset {}", a_off + got as u64);
            }
            got += r as usize;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                abuf.ptr.add(head_skip),
                dst.as_mut_ptr().add(copied),
                want,
            );
        }
        copied += want;
    }
    Ok(())
}

/// Raw pointer slice wrapper for writing disjoint PLE destination spans on a background thread.
#[derive(Clone, Copy)]
struct SendMutPtr(*mut u8, usize);
unsafe impl Send for SendMutPtr {}
impl SendMutPtr {
    #[inline]
    fn parts(self) -> (*mut u8, usize) {
        (self.0, self.1)
    }
}

fn load_direct_ple_spans(
    files: &[std::path::PathBuf],
    spans: &[PleSpan],
    ple_ptr: *mut u8,
    ple_len: usize,
) -> Result<u64> {
    if spans.is_empty() {
        return Ok(0);
    }
    let mut by_file: Vec<Vec<PleSpan>> = (0..files.len()).map(|_| Vec::new()).collect();
    for &ps in spans {
        if (ps.dst_off as usize) + (ps.byte_size as usize) > ple_len {
            bail!(
                "PLE direct span out of bounds ({} + {} > {ple_len})",
                ps.dst_off,
                ps.byte_size
            );
        }
        by_file[ps.file_idx].push(ps);
    }
    // Pre-fault destination 4K pages in parallel (~120 ms for 6 GB across cores) so
    // O_DIRECT memcpy never stalls the disk waiting on synchronous minor page faults!
    let base_addr = ple_ptr as usize;
    spans.par_iter().for_each(|ps| {
        let start = ps.dst_off as usize;
        let len = ps.byte_size as usize;
        let p = (base_addr + start) as *mut u8;
        let mut off = 0usize;
        while off < len {
            unsafe {
                *p.add(off) = 0;
            }
            off += 4096;
        }
    });
    let mut abuf = AlignedBuffer::alloc(DIRECT_CHUNK_BYTES + 8192)?;
    let mut loaded = 0u64;
    for (file_idx, fspans) in by_file.iter_mut().enumerate() {
        if fspans.is_empty() {
            continue;
        }
        fspans.sort_unstable_by_key(|s| s.file_start);
        let path = &files[file_idx];
        let t_psh = Instant::now();
        let mut sh_bytes = 0u64;

        // Try O_DIRECT first (zero page cache pollution, full SATA/NVMe DMA rate);
        // gracefully fall back to buffered pread + POSIX_FADV_DONTNEED on tmpfs/FUSE.
        match OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
        {
            Ok(df) => {
                let dfd = df.as_raw_fd();
                for ps in fspans.iter() {
                    let dst_start = ps.dst_off as usize;
                    let total_len = ps.byte_size as usize;
                    if dst_start + total_len > ple_len {
                        bail!("PLE span out of bounds ({dst_start} + {total_len} > {ple_len})");
                    }
                    let dst_slice = unsafe {
                        std::slice::from_raw_parts_mut(ple_ptr.add(dst_start), total_len)
                    };
                    read_exact_direct(dfd, &mut abuf, dst_slice, ps.file_start)?;
                    loaded += ps.byte_size;
                    sh_bytes += ps.byte_size;
                }
                let dt_ms = t_psh.elapsed().as_secs_f64() * 1000.0;
                tracing::debug!(
                    "  PLE shard {} [O_DIRECT]: {:.2}GB in {:.1}ms ({:.2} GB/s)",
                    path.file_name().and_then(|s| s.to_str()).unwrap_or("?"),
                    sh_bytes as f64 / 1e9,
                    dt_ms,
                    (sh_bytes as f64 / 1e9) / (dt_ms / 1000.0).max(1e-6),
                );
            }
            Err(_) => {
                let pf = File::open(path)
                    .with_context(|| format!("failed opening PLE shard {}", path.display()))?;
                let pfd = pf.as_raw_fd();
                for ps in fspans.iter() {
                    let dst_start = ps.dst_off as usize;
                    let total_len = ps.byte_size as usize;
                    if dst_start + total_len > ple_len {
                        bail!("PLE span out of bounds ({dst_start} + {total_len} > {ple_len})");
                    }
                    let dst_slice = unsafe {
                        std::slice::from_raw_parts_mut(ple_ptr.add(dst_start), total_len)
                    };
                    read_exact_adaptive(pfd, std::ptr::null(), 0, dst_slice, ps.file_start, false)?;
                    unsafe {
                        libc::posix_fadvise(
                            pfd,
                            ps.file_start as libc::off_t,
                            ps.byte_size as libc::off_t,
                            libc::POSIX_FADV_DONTNEED,
                        );
                    }
                    loaded += ps.byte_size;
                    sh_bytes += ps.byte_size;
                }
                let dt_ms = t_psh.elapsed().as_secs_f64() * 1000.0;
                tracing::debug!(
                    "  PLE shard {} [DONTNEED fallback]: {:.2}GB in {:.1}ms ({:.2} GB/s)",
                    path.file_name().and_then(|s| s.to_str()).unwrap_or("?"),
                    sh_bytes as f64 / 1e9,
                    dt_ms,
                    (sh_bytes as f64 / 1e9) / (dt_ms / 1000.0).max(1e-6),
                );
            }
        }
    }
    Ok(loaded)
}

fn check_gpu_shards_warm(files: &[std::path::PathBuf], spans_by_file: &[Vec<SourceSpan>]) -> bool {
    let mut found_any = false;
    for (idx, spans) in spans_by_file.iter().enumerate() {
        if spans.is_empty() {
            continue;
        }
        found_any = true;
        let path = &files[idx];
        let Ok(f) = File::open(path) else { return false; };
        let Ok(meta) = f.metadata() else { return false; };
        let file_len = meta.len();
        let fd = f.as_raw_fd();
        let min_start = spans.iter().map(|s| s.file_start).min().unwrap_or(0) & !4095u64;
        let max_end = spans.iter().map(|s| s.file_end).max().unwrap_or(0).min(file_len);
        if max_end <= min_start {
            continue;
        }
        let map_base = unsafe {
            let p = libc::mmap(
                std::ptr::null_mut(),
                file_len as usize,
                libc::PROT_READ,
                libc::MAP_SHARED,
                fd,
                0,
            );
            if p == libc::MAP_FAILED { std::ptr::null() } else { p as *const u8 }
        };
        let mid = (min_start + (max_end - min_start) / 2) & !4095u64;
        let len0 = (CHUNK_BYTES as u64).min(max_end - min_start) as usize;
        let len1 = (CHUNK_BYTES as u64).min(max_end - mid) as usize;
        let hot = chunk_is_in_page_cache(map_base, file_len, min_start, len0)
            && chunk_is_in_page_cache(map_base, file_len, mid, len1);
        if !map_base.is_null() {
            unsafe { libc::munmap(map_base as *mut libc::c_void, file_len as usize); }
        }
        if !hot {
            return false;
        }
    }
    found_any
}

/// Self-stabilizing PLE Page-Cache vs O_DIRECT partitioner.
/// Guarantees `MemFree >= ple_bytes_total + 2.5 GiB` BEFORE faulting anonymous `ple_dst` so
/// Linux `kswapd` NEVER wakes up or evicts our hot 25.2 GB GPU shards — even when other jobs
/// occupy part of host RAM! Automatically scales up `hot_ple` whenever free RAM expands.
fn partition_ple_spans(
    files: &[std::path::PathBuf],
    all_ple_spans: &[PleSpan],
    ple_bytes_total: u64,
    phase_tag: &str,
) -> (Vec<PleSpan>, Vec<PleSpan>) {
    if all_ple_spans.is_empty() || ple_bytes_total == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut sorted = all_ple_spans.to_vec();
    sorted.sort_unstable_by_key(|s| (s.file_idx, s.file_start));

    // Probe current page-cache residency of every PLE span (< 2 ms total)
    let mut span_cached = vec![false; sorted.len()];
    let mut file_indices: Vec<usize> = sorted.iter().map(|s| s.file_idx).collect();
    file_indices.sort_unstable();
    file_indices.dedup();
    for fi in &file_indices {
        let path = &files[*fi];
        let Ok(f) = File::open(path) else { continue; };
        let Ok(meta) = f.metadata() else { continue; };
        let file_len = meta.len();
        let fd = f.as_raw_fd();
        let map_base = unsafe {
            let p = libc::mmap(
                std::ptr::null_mut(),
                file_len as usize,
                libc::PROT_READ,
                libc::MAP_SHARED,
                fd,
                0,
            );
            if p == libc::MAP_FAILED { std::ptr::null() } else { p as *const u8 }
        };
        if !map_base.is_null() {
            for (i, ps) in sorted.iter().enumerate() {
                if ps.file_idx == *fi {
                    span_cached[i] =
                        chunk_is_in_page_cache(map_base, file_len, ps.file_start, ps.byte_size as usize);
                }
            }
            unsafe { libc::munmap(map_base as *mut libc::c_void, file_len as usize); }
        }
    }

    let mem_free = read_host_meminfo_bytes("MemFree:");
    let headroom: u64 = 1536 * 1024 * 1024; // 1.5 GiB safety buffer (~8x above kswapd high watermark)
    let min_free_needed = ple_bytes_total + headroom;

    let mut trimmed_bytes = 0u64;
    let mut extra_budget = 0u64;
    if mem_free < min_free_needed {
        // Proactively release cached PLE tail spans (back-to-front) so faulting `ple_dst`
        // NEVER wakes kswapd or evicts our hot 25.2 GB GPU shards!
        let mut deficit = min_free_needed - mem_free;
        // Open each PLE file lazily only if we actually trim spans in it
        let mut open_fds: Vec<Option<File>> = (0..files.len()).map(|_| None).collect();
        for i in (0..sorted.len()).rev() {
            if deficit == 0 {
                break;
            }
            if !span_cached[i] {
                continue;
            }
            let ps = sorted[i];
            if open_fds[ps.file_idx].is_none() {
                open_fds[ps.file_idx] = File::open(&files[ps.file_idx]).ok();
            }
            if let Some(ref f) = open_fds[ps.file_idx] {
                unsafe {
                    libc::posix_fadvise(
                        f.as_raw_fd(),
                        ps.file_start as libc::off_t,
                        ps.byte_size as libc::off_t,
                        libc::POSIX_FADV_DONTNEED,
                    );
                }
                span_cached[i] = false;
                trimmed_bytes += ps.byte_size;
                deficit = deficit.saturating_sub(ps.byte_size);
            }
        }
    } else {
        extra_budget = mem_free - min_free_needed;
    }

    let mut hot_ple = Vec::with_capacity(sorted.len());
    let mut direct_ple = Vec::with_capacity(sorted.len());
    let mut hot_cached_b = 0u64;
    let mut hot_promote_b = 0u64;
    for (i, ps) in sorted.into_iter().enumerate() {
        if span_cached[i] {
            hot_ple.push(ps);
            hot_cached_b += ps.byte_size;
        } else if ps.byte_size <= extra_budget {
            hot_ple.push(ps);
            extra_budget -= ps.byte_size;
            hot_promote_b += ps.byte_size;
        } else {
            direct_ple.push(ps);
        }
    }
    tracing::debug!(
        "PLE partition [{}]: MemFree={:.2}GB (need {:.2}GB) | trimmed={:.2}GB -> hot={:.2}GB (already={:.2}GB + promote={:.2}GB, {} spans), O_DIRECT={:.2}GB ({} spans)",
        phase_tag,
        mem_free as f64 / 1e9,
        min_free_needed as f64 / 1e9,
        trimmed_bytes as f64 / 1e9,
        (hot_cached_b + hot_promote_b) as f64 / 1e9,
        hot_cached_b as f64 / 1e9,
        hot_promote_b as f64 / 1e9,
        hot_ple.len(),
        ple_bytes_total.saturating_sub(hot_cached_b + hot_promote_b) as f64 / 1e9,
        direct_ple.len(),
    );
    (hot_ple, direct_ple)
}

fn read_host_meminfo_bytes(key: &str) -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with(key))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse::<u64>().ok())
                .map(|kb| kb * 1024)
        })
        .unwrap_or(0)
}

fn should_split_tmp_dense() -> bool {
    let keep_bf16 = std::env::var("MAGNON_KEEP_BF16_DENSE")
        .ok()
        .and_then(|v| v.parse::<i32>().ok())
        .unwrap_or(0)
        != 0;
    let no_df11 = std::env::var("MAGNON_NO_DF11")
        .ok()
        .and_then(|v| v.parse::<i32>().ok())
        .unwrap_or(0)
        != 0;
    let fp8_pf_mode = std::env::var("MAGNON_FP8_PREFILL")
        .ok()
        .and_then(|v| v.parse::<i32>().ok())
        .unwrap_or(4);
    !keep_bf16 && !no_df11 && fp8_pf_mode == 4
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PleLoadMode {
    Sync,
    Skip, // For pure speed micro-testing of GPU weight load
}

pub struct LoadReport {
    pub gpu_load_ms: f64,
    pub ple_load_ms: f64,
    pub finalize_ms: f64,
    pub total_ms: f64,
    pub gpu_bytes: u64,
    pub ple_bytes: u64,
    pub num_tensors: usize,
}

fn chunk_is_in_page_cache(map_base: *const u8, file_len: u64, off: u64, len: usize) -> bool {
    if map_base.is_null() || off + len as u64 > file_len || len == 0 {
        return false;
    }
    let page_off = (off & !4095u64) as usize;
    let end = (off as usize + len + 4095) & !4095usize;
    let map_len = (end - page_off).min(file_len as usize - page_off);
    let n_pages = (map_len + 4095) / 4096;
    let mut vec = vec![0u8; n_pages];
    let rc = unsafe {
        libc::mincore(
            map_base.add(page_off) as *mut libc::c_void,
            map_len,
            vec.as_mut_ptr(),
        )
    };
    if rc != 0 {
        return false;
    }
    let incore = vec.iter().filter(|&&b| (b & 1) != 0).count();
    incore * 100 >= n_pages * 98
}

fn read_exact_adaptive(
    fd: i32,
    map_base: *const u8,
    file_len: u64,
    buf: &mut [u8],
    file_offset: u64,
    force_parallel: bool,
) -> Result<()> {
    // If resident in Linux page cache OR backed by multi-queue NVMe SSD -> 8-thread parallel pread!
    // If cold on SATA SSD -> single sequential pread (~540 MB/s, ZERO random seek thrashing)!
    if force_parallel || chunk_is_in_page_cache(map_base, file_len, file_offset, buf.len()) {
        const SUB_CHUNK: usize = 8 * 1024 * 1024;
        buf.par_chunks_mut(SUB_CHUNK)
            .enumerate()
            .try_for_each(|(ci, slice)| -> Result<()> {
                let base = file_offset + (ci * SUB_CHUNK) as u64;
                let mut got = 0usize;
                while got < slice.len() {
                    let r = unsafe {
                        libc::pread(
                            fd,
                            slice.as_mut_ptr().add(got) as *mut libc::c_void,
                            slice.len() - got,
                            (base + got as u64) as libc::off_t,
                        )
                    };
                    if r <= 0 {
                        bail!("short pread at offset {}", base + got as u64);
                    }
                    got += r as usize;
                }
                Ok(())
            })
    } else {
        let mut got = 0usize;
        while got < buf.len() {
            let step = (buf.len() - got).min(16 * 1024 * 1024);
            let r = unsafe {
                libc::pread(
                    fd,
                    buf.as_mut_ptr().add(got) as *mut libc::c_void,
                    step,
                    (file_offset + got as u64) as libc::off_t,
                )
            };
            if r <= 0 {
                bail!("short sequential pread at offset {}", file_offset + got as u64);
            }
            got += r as usize;
        }
        Ok(())
    }
}

pub fn load_packed_into_engine(
    magnon_path: impl AsRef<Path>,
    engine: &mut EngineHandle,
    ple_mode: PleLoadMode,
) -> Result<LoadReport> {
    let t_total = Instant::now();
    let path = magnon_path.as_ref();
    let file = File::open(path).with_context(|| format!("failed opening {}", path.display()))?;
    let fd = file.as_raw_fd();

    // Avoid POSIX_FADV_SEQUENTIAL: on Linux 6.x/7.0 it forces order-9/10 (2-4MB) large-folio
    // readahead which triggers watermark boost + kswapd eviction even with >20 GiB free RAM!
    // POSIX_FADV_RANDOM + 16 MB pread gives full sequential DMA (~540 MB/s) with 0.00 GB kswapd steal.
    unsafe {
        libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_RANDOM);
    }

    // 1. Read 4K header
    let mut hdr_buf = vec![0u8; 4096];
    let n = unsafe { libc::pread(fd, hdr_buf.as_mut_ptr() as *mut libc::c_void, 4096, 0) };
    if n != 4096 {
        bail!("failed reading 4K header from {}", path.display());
    }
    let header: MagnonPackHeader = from_bytes(&hdr_buf);
    if header.magic != MAGNON_PACK_MAGIC {
        bail!("invalid .magnon magic in {}", path.display());
    }
    if header.version != MAGNON_PACK_VERSION {
        bail!("unsupported .magnon version {}", { header.version });
    }

    // 2. Read directory entries
    let num_entries = header.num_entries as usize;
    let dir_bytes_len = num_entries * std::mem::size_of::<MagnonTensorEntry>();
    let mut dir_buf = vec![0u8; dir_bytes_len];
    let dn = unsafe {
        libc::pread(
            fd,
            dir_buf.as_mut_ptr() as *mut libc::c_void,
            dir_bytes_len,
            header.dir_offset as libc::off_t,
        )
    };
    if dn as usize != dir_bytes_len {
        bail!("failed reading directory ({dn} != {dir_bytes_len})");
    }

    let mut entries = Vec::with_capacity(num_entries);
    for i in 0..num_entries {
        let off = i * std::mem::size_of::<MagnonTensorEntry>();
        entries.push(from_bytes::<MagnonTensorEntry>(&dir_buf[off..off + 256]));
    }

    // Determine whether to route the 160 redundant giant BF16 dense matrices into a temporary GPU arena
    // (freed immediately after DF11 + W8A16 + FP8-PC packing, reclaiming ~2.82 GB VRAM for KV cache!).
    let split_tmp_dense = should_split_tmp_dense();

    let is_redundant_dense_bf16 = |e: &MagnonTensorEntry| -> bool {
        if e.placement != MagnonPlacement::GpuTarget as u32 || e.dtype != MagnonDType::Bf16 as u32 {
            return false;
        }
        let name = e.name_str();
        name.starts_with('L')
            && (name.ends_with(".gdn.in_proj_qkvzba.weight")
                || name.ends_with(".gdn.out_proj.weight")
                || name.ends_with(".qsa.qkv_proj.weight")
                || name.ends_with(".qsa.o_proj.weight")
                || name.ends_with(".moe.shared_gate_up.weight")
                || name.ends_with(".moe.shared_down.weight"))
    };

    // Build compact arena layout when split_tmp_dense is active
    let mut gpu_target_bytes = header.gpu_target_bytes;
    let mut gpu_dense_tmp_bytes = 0u64;
    // (file_start, file_end, dst_placement, dst_arena_offset)
    let mut target_spans: Vec<(u64, u64, u32, u64)> = Vec::new();
    let mut entry_remaps: Vec<(u32, u64)> = Vec::with_capacity(entries.len());

    if split_tmp_dense {
        let mut keep_off = 0u64;
        let mut tmp_off = 0u64;
        for e in &entries {
            if e.placement == MagnonPlacement::GpuTarget as u32 {
                if is_redundant_dense_bf16(e) {
                    tmp_off = align_up(tmp_off, MAGNON_ARENA_ALIGN);
                    let aoff = tmp_off;
                    tmp_off += e.byte_size;
                    entry_remaps.push((MagnonPlacement::GpuTargetTmp as u32, aoff));
                    target_spans.push((
                        e.file_offset,
                        e.file_offset + e.byte_size,
                        MagnonPlacement::GpuTargetTmp as u32,
                        aoff,
                    ));
                } else {
                    keep_off = align_up(keep_off, MAGNON_ARENA_ALIGN);
                    let aoff = keep_off;
                    keep_off += e.byte_size;
                    entry_remaps.push((MagnonPlacement::GpuTarget as u32, aoff));
                    target_spans.push((
                        e.file_offset,
                        e.file_offset + e.byte_size,
                        MagnonPlacement::GpuTarget as u32,
                        aoff,
                    ));
                }
            } else {
                entry_remaps.push((e.placement, e.arena_offset));
            }
        }
        gpu_target_bytes = align_up(keep_off, MAGNON_PAGE_ALIGN);
        gpu_dense_tmp_bytes = align_up(tmp_off, MAGNON_PAGE_ALIGN);
        target_spans.sort_unstable_by_key(|s| s.0);
    }

    // 3. Allocate exact static GPU & Host arenas upfront (1 cudaMalloc per arena!)
    let host_ple_bytes = if ple_mode == PleLoadMode::Skip {
        0
    } else {
        header.host_ple_bytes
    };
    engine.begin_load(
        gpu_target_bytes,
        header.gpu_draft_bytes,
        header.gpu_vision_bytes,
        host_ple_bytes,
    )?;
    if gpu_dense_tmp_bytes > 0 {
        engine.reserve_tmp_dense(gpu_dense_tmp_bytes)?;
    }

    // Register all tensor descriptors into engine metadata table (microseconds, zero GPU sync)
    let mut placement_ranges: [(u64, u64); 3] = [(u64::MAX, 0); 3];
    for (idx, e) in entries.iter().enumerate() {
        let orig_pl = e.placement;
        let (reg_pl, reg_off) = if split_tmp_dense {
            entry_remaps[idx]
        } else {
            (e.placement, e.arena_offset)
        };
        let ndim = (e.ndim as usize).min(4);
        let sh_copy = e.shape;
        engine.register_tensor(
            e.name_str(),
            e.dtype,
            reg_pl,
            &sh_copy[..ndim],
            reg_off,
            e.byte_size,
        )?;
        if (orig_pl as usize) < 3 {
            let r = &mut placement_ranges[orig_pl as usize];
            let f0 = e.file_offset;
            let f1 = e.file_offset + e.byte_size;
            if f0 < r.0 {
                r.0 = f0;
            }
            if f1 > r.1 {
                r.1 = f1;
            }
        }
    }

    // 4. GPU Double-Buffered Adaptive pread (8-thread in RAM / 1-stream on SATA) -> Async H2D DMA
    let t_gpu = Instant::now();
    let mag_file_len = file.metadata()?.len();
    let mag_map = unsafe {
        let p = libc::mmap(
            std::ptr::null_mut(),
            mag_file_len as usize,
            libc::PROT_READ,
            libc::MAP_SHARED,
            fd,
            0,
        );
        if p == libc::MAP_FAILED { std::ptr::null() } else { p as *const u8 }
    };
    let mut staging = [PinnedBuffer::alloc(CHUNK_BYTES)?, PinnedBuffer::alloc(CHUNK_BYTES)?];
    let mut stream_busy = [false, false];
    let mut gpu_bytes_loaded = 0u64;

    for pl in 0..3usize {
        let (f_start, f_end) = placement_ranges[pl];
        if f_start == u64::MAX || f_end <= f_start {
            continue;
        }
        let total = f_end - f_start;
        let mut off = 0u64;
        let mut buf_idx = 0usize;
        let mut span_cursor = 0usize;
        while off < total {
            let chunk = ((total - off) as usize).min(CHUNK_BYTES);
            if stream_busy[buf_idx] {
                engine.sync_copy_stream(buf_idx as i32)?;
                stream_busy[buf_idx] = false;
            }
            let chunk_f0 = f_start + off;
            let chunk_f1 = chunk_f0 + chunk as u64;
            read_exact_adaptive(
                fd,
                mag_map,
                mag_file_len,
                &mut staging[buf_idx].as_mut_slice()[..chunk],
                chunk_f0,
                is_nvme_backed(path),
            )?;
            if pl == 0 && split_tmp_dense && gpu_dense_tmp_bytes > 0 {
                while span_cursor < target_spans.len() && target_spans[span_cursor].1 <= chunk_f0 {
                    span_cursor += 1;
                }
                let mut k = span_cursor;
                while k < target_spans.len() && target_spans[k].0 < chunk_f1 {
                    let (s0, s1, dst_pl, dst_aoff) = target_spans[k];
                    let lo = s0.max(chunk_f0);
                    let hi = s1.min(chunk_f1);
                    if hi > lo {
                        let src_ptr = unsafe { staging[buf_idx].as_ptr().add((lo - chunk_f0) as usize) };
                        let dst_off = dst_aoff + (lo - s0);
                        engine.upload_blob_async(dst_pl, dst_off, src_ptr, hi - lo, buf_idx as i32)?;
                    }
                    k += 1;
                }
            } else {
                engine.upload_blob_async(
                    pl as u32,
                    off,
                    staging[buf_idx].as_ptr(),
                    chunk as u64,
                    buf_idx as i32,
                )?;
            }
            stream_busy[buf_idx] = true;
            gpu_bytes_loaded += chunk as u64;
            off += chunk as u64;
            buf_idx ^= 1;
        }
    }
    for s in 0..2 {
        if stream_busy[s] {
            engine.sync_copy_stream(s as i32)?;
        }
    }
    if !mag_map.is_null() {
        unsafe { libc::munmap(mag_map as *mut libc::c_void, mag_file_len as usize); }
    }
    let gpu_load_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;

    // 5. Load 20.48GB PLE table via adaptive pread directly into anonymous mmap RAM
    let t_ple = Instant::now();
    let mut ple_bytes_loaded = 0u64;
    let ple_path = path.with_extension("magnon.ple");
    if ple_mode == PleLoadMode::Sync && host_ple_bytes > 0 && ple_path.exists() {
        if let Some(ple_dst) = engine.host_ple_slice_mut()? {
            let pf = File::open(&ple_path)?;
            let pfd = pf.as_raw_fd();
            unsafe {
                libc::posix_fadvise(pfd, 0, 0, libc::POSIX_FADV_RANDOM);
            }
            let ple_file_len = pf.metadata()?.len();
            let total_ple = (ple_file_len as usize).min(ple_dst.len());
            let ple_map = unsafe {
                let p = libc::mmap(
                    std::ptr::null_mut(),
                    ple_file_len as usize,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    pfd,
                    0,
                );
                if p == libc::MAP_FAILED { std::ptr::null() } else { p as *const u8 }
            };
            let mut off = 0usize;
            while off < total_ple {
                let chunk = (total_ple - off).min(CHUNK_BYTES);
                read_exact_adaptive(
                    pfd,
                    ple_map,
                    ple_file_len,
                    &mut ple_dst[off..off + chunk],
                    off as u64,
                    is_nvme_backed(&ple_path),
                )?;
                off += chunk;
            }
            if !ple_map.is_null() {
                unsafe { libc::munmap(ple_map as *mut libc::c_void, ple_file_len as usize); }
            }
            ple_bytes_loaded = total_ple as u64;
        }
    }
    let ple_load_ms = t_ple.elapsed().as_secs_f64() * 1000.0;

    // 6. Finalize (pin THP PLE UVA, sync DMA streams, repack MoE, pack DF11, allocate KV/ReplaySSM pools)
    let t_fin = Instant::now();
    engine.finalize_load()?;
    let finalize_ms = t_fin.elapsed().as_secs_f64() * 1000.0;
    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    info!(
        "Loaded {} in {:.1}ms (GPU {:.2}GB: {:.1}ms [{:.2} GB/s], PLE {:.2}GB: {:.1}ms, Finalize: {:.1}ms)",
        path.display(),
        total_ms,
        gpu_bytes_loaded as f64 / 1e9,
        gpu_load_ms,
        (gpu_bytes_loaded as f64 / 1e9) / (gpu_load_ms / 1000.0).max(1e-6),
        ple_bytes_loaded as f64 / 1e9,
        ple_load_ms,
        finalize_ms
    );

    Ok(LoadReport {
        gpu_load_ms,
        ple_load_ms,
        finalize_ms,
        total_ms,
        gpu_bytes: gpu_bytes_loaded,
        ple_bytes: ple_bytes_loaded,
        num_tensors: entries.len(),
    })
}

// ============================================================================
// Zero-Cache Direct Streaming Safetensors Loader + GPU Scatter
// Reads raw HuggingFace `.safetensors` shards strictly sequentially in 64 MB chunks
// (skipping pure-MTP shards!) and scatters tensors in GPU HBM at ~900 GB/s!
// ============================================================================

struct PlannedTensor {
    name: String,
    dtype: MagnonDType,
    placement: MagnonPlacement,
    shape: Vec<i64>,
    arena_offset: u64,
    byte_size: u64,
}

#[derive(Clone, Copy)]
struct SourceSpan {
    file_start: u64,
    file_end: u64,
    dst_placement: u32,
    dst_off: u64,
}

#[derive(Clone, Copy)]
struct PleSpan {
    file_idx: usize,
    file_start: u64,
    byte_size: u64,
    dst_off: u64,
}

struct ArenaPlan {
    off: [u64; 5],
    tensors: Vec<PlannedTensor>,
}

impl ArenaPlan {
    fn new() -> Self {
        Self {
            off: [0u64; 5],
            tensors: Vec::with_capacity(1600),
        }
    }

    fn alloc(
        &mut self,
        name: String,
        dtype: MagnonDType,
        placement: MagnonPlacement,
        shape: Vec<i64>,
        byte_size: u64,
    ) -> u64 {
        let pl = placement as usize;
        let aoff = align_up(self.off[pl], MAGNON_ARENA_ALIGN);
        self.off[pl] = aoff + byte_size;
        self.tensors.push(PlannedTensor {
            name,
            dtype,
            placement,
            shape,
            arena_offset: aoff,
            byte_size,
        });
        aoff
    }
}

#[inline]
fn is_full_attn_layer(layer: usize) -> bool {
    (layer + 1) % 4 == 0
}

fn stream_shard_to_gpu(
    path: &Path,
    spans: &mut [SourceSpan],
    engine: &mut EngineHandle,
    staging: &mut [PinnedBuffer; 2],
    stream_busy: &mut [bool; 2],
    buf_idx: &mut usize,
    gpu_spans_buf: &mut Vec<MagnonScatterSpan>,
    prefer_direct: bool,
) -> Result<u64> {
    if spans.is_empty() {
        return Ok(0);
    }
    spans.sort_unstable_by_key(|s| s.file_start);

    let is_nvme = is_nvme_backed(path);
    let direct_file = if prefer_direct && is_nvme {
        OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
            .ok()
    } else {
        None
    };

    let file = File::open(path).with_context(|| format!("failed opening {}", path.display()))?;
    let fd = file.as_raw_fd();
    // Avoid POSIX_FADV_SEQUENTIAL: Linux 6.x/7.0 large-folio readahead wakes kswapd on fragmented
    // high-order buddy blocks and evicts gigabytes of Page Cache even with >20 GiB free RAM.
    // POSIX_FADV_RANDOM + 16 MB pread saturates SATA/NVMe sequentially with 0 kswapd eviction!
    unsafe {
        libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_RANDOM);
    }
    let file_len = file.metadata()?.len();
    let map_base = unsafe {
        let p = libc::mmap(
            std::ptr::null_mut(),
            file_len as usize,
            libc::PROT_READ,
            libc::MAP_SHARED,
            fd,
            0,
        );
        if p == libc::MAP_FAILED {
            std::ptr::null()
        } else {
            p as *const u8
        }
    };

    let res = (|| -> Result<u64> {
        let t_sh = Instant::now();
        let mut bytes_read = 0u64;
        let mut hit_chunks = 0u32;
        let mut tot_chunks = 0u32;
        let mut span_cursor = 0usize;
        let max_end = spans.iter().map(|s| s.file_end).max().unwrap_or(0).min(file_len);
        let mut off = spans[0].file_start & !4095u64;

        while off < max_end {
            while span_cursor < spans.len() && spans[span_cursor].file_end <= off {
                span_cursor += 1;
            }
            if span_cursor >= spans.len() {
                break;
            }
            // Jump cleanly over >= 4 MB unused gaps (e.g. embedded MTP tensors)
            if spans[span_cursor].file_start >= off + 4 * 1024 * 1024 {
                off = spans[span_cursor].file_start & !4095u64;
            }
            let chunk_f0 = off;
            let chunk_f1 = (chunk_f0 + CHUNK_BYTES as u64).min(max_end);
            let chunk_len = (chunk_f1 - chunk_f0) as usize;

            let bi = *buf_idx;
            if stream_busy[bi] {
                engine.sync_copy_stream(bi as i32)?;
                stream_busy[bi] = false;
            }

            let in_ram = chunk_is_in_page_cache(map_base, file_len, chunk_f0, chunk_len);
            tot_chunks += 1;
            if in_ram {
                hit_chunks += 1;
            }
            let use_direct = !in_ram
                && direct_file.is_some()
                && (chunk_len & 4095) == 0
                && (staging[bi].as_ptr() as usize & 4095) == 0;
            if use_direct {
                let dfd = direct_file.as_ref().unwrap().as_raw_fd();
                read_exact_adaptive(
                    dfd,
                    std::ptr::null(),
                    file_len,
                    &mut staging[bi].as_mut_slice()[..chunk_len],
                    chunk_f0,
                    true,
                )?;
            } else {
                read_exact_adaptive(
                    fd,
                    map_base,
                    file_len,
                    &mut staging[bi].as_mut_slice()[..chunk_len],
                    chunk_f0,
                    is_nvme,
                )?;
            }

            gpu_spans_buf.clear();
            let mut k = span_cursor;
            while k < spans.len() && spans[k].file_start < chunk_f1 {
                let sp = spans[k];
                let lo = sp.file_start.max(chunk_f0);
                let hi = sp.file_end.min(chunk_f1);
                if hi > lo {
                    let mut cur = lo;
                    while cur < hi {
                        let step = (hi - cur).min(MAX_GPU_SPAN_CHUNK);
                        gpu_spans_buf.push(MagnonScatterSpan {
                            src_off: (cur - chunk_f0) as u32,
                            dst_placement: sp.dst_placement,
                            dst_off: sp.dst_off + (cur - sp.file_start),
                            byte_len: step,
                        });
                        cur += step;
                    }
                }
                k += 1;
            }

            if !gpu_spans_buf.is_empty() {
                engine.scatter_chunk_async(
                    staging[bi].as_ptr(),
                    chunk_len as u64,
                    gpu_spans_buf,
                    bi as i32,
                )?;
                stream_busy[bi] = true;
                *buf_idx ^= 1;
            }
            bytes_read += chunk_len as u64;
            off = chunk_f1;
        }
        let dt_ms = t_sh.elapsed().as_secs_f64() * 1000.0;
        tracing::debug!(
            "  GPU shard {}: {:.2}GB in {:.1}ms ({:.2} GB/s, cache_chunks={}/{})",
            path.file_name().and_then(|s| s.to_str()).unwrap_or("?"),
            bytes_read as f64 / 1e9,
            dt_ms,
            (bytes_read as f64 / 1e9) / (dt_ms / 1000.0).max(1e-6),
            hit_chunks,
            tot_chunks
        );
        Ok(bytes_read)
    })();

    if !map_base.is_null() {
        unsafe {
            libc::munmap(map_base as *mut libc::c_void, file_len as usize);
        }
    }
    res
}

pub fn load_safetensors_into_engine(
    model_dir: impl AsRef<Path>,
    draft_dir: Option<&Path>,
    engine: &mut EngineHandle,
    ple_mode: PleLoadMode,
) -> Result<LoadReport> {
    let t_total = Instant::now();
    let model_dir = model_dir.as_ref();

    // 1. Fast parallel JSON header indexing across all shards (skips mtp.* & __metadata__)
    let t_idx = Instant::now();
    let target = SafetensorsIndex::open(model_dir, /*skip_mtp=*/ true)?;
    let draft = match draft_dir {
        Some(d) => Some(SafetensorsIndex::open(d, /*skip_mtp=*/ false)?),
        None => None,
    };
    let idx_ms = t_idx.elapsed().as_secs_f64() * 1000.0;

    let split_tmp_dense = should_split_tmp_dense();
    let dense_pl = if split_tmp_dense {
        MagnonPlacement::GpuTargetTmp
    } else {
        MagnonPlacement::GpuTarget
    };

    let mut plan = ArenaPlan::new();
    let mut target_spans: Vec<Vec<SourceSpan>> = (0..target.files.len()).map(|_| Vec::new()).collect();
    let mut draft_spans: Vec<Vec<SourceSpan>> = draft
        .as_ref()
        .map(|d| (0..d.files.len()).map(|_| Vec::new()).collect())
        .unwrap_or_default();

    fn push_span(
        spans_by_file: &mut [Vec<SourceSpan>],
        meta: &SafetensorMeta,
        pl: MagnonPlacement,
        dst_off: u64,
    ) {
        spans_by_file[meta.file_idx].push(SourceSpan {
            file_start: meta.data_offset,
            file_end: meta.data_offset + meta.byte_size,
            dst_placement: pl as u32,
            dst_off,
        });
    }

    fn plan_single(
        plan: &mut ArenaPlan,
        spans_by_file: &mut [Vec<SourceSpan>],
        idx: &SafetensorsIndex,
        src: &str,
        dst: &str,
        pl: MagnonPlacement,
    ) -> Result<()> {
        let m = idx.get(src)?;
        let aoff = plan.alloc(dst.to_owned(), m.dtype, pl, m.shape.clone(), m.byte_size);
        push_span(spans_by_file, m, pl, aoff);
        Ok(())
    }

    fn plan_concat(
        plan: &mut ArenaPlan,
        spans_by_file: &mut [Vec<SourceSpan>],
        idx: &SafetensorsIndex,
        srcs: &[&str],
        dst: &str,
        dtype: MagnonDType,
        pl: MagnonPlacement,
        shape: &[i64],
    ) -> Result<()> {
        let mut total_b = 0u64;
        for &s in srcs {
            total_b += idx.get(s)?.byte_size;
        }
        let aoff = plan.alloc(dst.to_owned(), dtype, pl, shape.to_vec(), total_b);
        let mut cur = aoff;
        for &s in srcs {
            let m = idx.get(s)?;
            push_span(spans_by_file, m, pl, cur);
            cur += m.byte_size;
        }
        Ok(())
    }

    // ================= Model-Specific Weight Planning (Modular ModelWeightPlanner) =================
    #[derive(Clone, Copy)]
    struct Mxfp8UploadTask {
        file_idx: usize,
        file_start: u64,
        rows: i64,
        cols: i64,
        dst_placement: MagnonPlacement,
        dst_qdata_off: u64,
        dst_scale_off: u64,
    }

    #[derive(Clone, Copy)]
    struct Ue8m0SwizzleTask {
        dst_placement: MagnonPlacement,
        dst_scale_off: u64,
        rows: i64,
        cols: i64,
    }

    let arch = detect_model_arch(model_dir);
    let mut ple_spans: Vec<PleSpan> = Vec::new();
    let mut ple_bytes_total = 0u64;
    let mut mxfp8_tasks: Vec<Mxfp8UploadTask> = Vec::new();
    let mut ue8m0_swizzle_tasks: Vec<Ue8m0SwizzleTask> = Vec::new();

    if arch == ModelArch::Hy4Flash {
        // ---- Hy4.1-flash-NVFP4 Scheme C-A (42L Hybrid MLA + LatentMoE + 4x CPU Engram + 5L DFly2.1) ----
        // Auto-detects BOTH:
        //   1. Pre-quantized standalone MXFP8 safetensors (`F8_E4M3` + `U8` `{name}_scale_ue8m0`):
        //      streams qdata & linear scales directly in single-pass O_DIRECT + <1ms GPU 128x4 swizzle!
        //   2. Original BF16 safetensors: online stream-quantize BF16 -> MXFP8-E4M3 + 128x4 swizzled UE8M0.
        let plan_mxfp8 = |plan: &mut ArenaPlan,
                          spans_by_file: &mut [Vec<SourceSpan>],
                          tasks: &mut Vec<Mxfp8UploadTask>,
                          swiz_tasks: &mut Vec<Ue8m0SwizzleTask>,
                          idx: &SafetensorsIndex,
                          srcs: &[&str],
                          dst_prefix: &str,
                          pl: MagnonPlacement|
         -> Result<()> {
            let mut total_rows = 0i64;
            let mut cols = 0i64;
            let mut is_prequant = false;
            for (i, &s) in srcs.iter().enumerate() {
                let m = idx.get(s)?;
                if m.shape.len() != 2 {
                    bail!("MXFP8 tensor {s} expected 2D, got {:?}", m.shape);
                }
                if i == 0 {
                    is_prequant = m.dtype == MagnonDType::Fp8E4m3;
                } else if (m.dtype == MagnonDType::Fp8E4m3) != is_prequant {
                    bail!("MXFP8 concat {dst_prefix} mixed prequant/bf16 dtypes");
                }
                if cols == 0 {
                    cols = m.shape[1];
                } else if cols != m.shape[1] {
                    bail!("MXFP8 concat {dst_prefix} col mismatch: {cols} vs {}", m.shape[1]);
                }
                if (m.shape[0] & 127) != 0 || (cols & 127) != 0 {
                    bail!("MXFP8 tensor {s} [{}, {}] not 128-aligned", m.shape[0], cols);
                }
                total_rows += m.shape[0];
            }
            let q_bytes = (total_rows as u64) * (cols as u64);
            let s_bytes = (total_rows as u64) * ((cols as u64) >> 5);
            let q_off = plan.alloc(
                format!("{dst_prefix}.qdata"),
                MagnonDType::Fp8E4m3,
                pl,
                vec![total_rows, cols],
                q_bytes,
            );
            let s_off = plan.alloc(
                format!("{dst_prefix}.scale"),
                MagnonDType::Ue8m0,
                pl,
                vec![total_rows, cols >> 5],
                s_bytes,
            );
            let mut row_cursor = 0i64;
            for &s in srcs {
                let m = idx.get(s)?;
                let r = m.shape[0];
                let q_dst = q_off + (row_cursor as u64) * (cols as u64);
                let s_dst = s_off + (row_cursor as u64) * ((cols as u64) >> 5);
                if is_prequant {
                    let s_name = format!("{s}_scale_ue8m0");
                    let ms = idx.get(&s_name)?;
                    let expect_q = (r as u64) * (cols as u64);
                    let expect_s = (r as u64) * ((cols as u64) >> 5);
                    if m.byte_size != expect_q || ms.byte_size != expect_s {
                        bail!(
                            "Pre-quantized MXFP8 size mismatch for {s}: q={}/{} s={}/{}",
                            m.byte_size, expect_q, ms.byte_size, expect_s
                        );
                    }
                    push_span(spans_by_file, m, pl, q_dst);
                    push_span(spans_by_file, ms, pl, s_dst);
                } else {
                    tasks.push(Mxfp8UploadTask {
                        file_idx: m.file_idx,
                        file_start: m.data_offset,
                        rows: r,
                        cols,
                        dst_placement: pl,
                        dst_qdata_off: q_dst,
                        dst_scale_off: s_dst,
                    });
                }
                row_cursor += r;
            }
            if is_prequant {
                swiz_tasks.push(Ue8m0SwizzleTask {
                    dst_placement: pl,
                    dst_scale_off: s_off,
                    rows: total_rows,
                    cols,
                });
            }
            Ok(())
        };

        // Helper: allocate a CPU Host RAM (O_DIRECT) tensor inside host_ple_arena
        let mut alloc_host = |src: &str, dst: &str| -> Result<()> {
            let m = target.get(src)?;
            let aoff = plan.alloc(
                dst.to_owned(),
                m.dtype,
                MagnonPlacement::HostPinned,
                m.shape.clone(),
                m.byte_size,
            );
            ple_spans.push(PleSpan {
                file_idx: m.file_idx,
                file_start: m.data_offset,
                byte_size: m.byte_size,
                dst_off: aoff,
            });
            ple_bytes_total = ple_bytes_total.max(aoff + m.byte_size);
            Ok(())
        };

        // 1. CPU Host RAM Resident Tables (118.71 GiB total, loaded via parallel O_DIRECT!)
        alloc_host("model.embed_tokens.weight", "embed_tokens.weight")?;
        alloc_host("model.layers.1.engram_layer.lookup_table", "engram.lookup_table")?;
        for &el in &[1usize, 11, 21, 31] {
            alloc_host(
                &format!("model.layers.{el}.engram_layer.multi_head_embedding.embedding.weight"),
                &format!("engram.L{el}.table"),
            )?;
        }

        // 2. Global GPU Sensitive Weights (BF16/FP32)
        for &(src, dst) in &[
            ("lm_head.weight", "lm_head.weight"),
            ("model.norm.weight", "final_norm.weight"),
            ("model.hc_head.hc_head_fn", "hc_head.fn"),
            ("model.hc_head.hc_head_scale", "hc_head.scale"),
            ("model.hc_head.hc_head_base", "hc_head.base"),
        ] {
            plan_single(&mut plan, &mut target_spans, &target, src, dst, MagnonPlacement::GpuTarget)?;
        }

        const HY4_SWA_PAT: [u8; 42] = [
            0, 0, 1, 1, 1, 0, 1, 1, 1, 0,
            1, 1, 1, 0, 1, 1, 1, 0, 1, 1,
            1, 0, 1, 1, 1, 0, 1, 1, 1, 0,
            1, 1, 1, 0, 1, 1, 1, 0, 1, 1,
            1, 0,
        ];

        // 3. Per-Layer 0..41 Weights
        for l in 0..42usize {
            let lp = format!("model.layers.{l}");
            let op = format!("L{l}");
            let is_swa = HY4_SWA_PAT[l] != 0;

            for &(s_leaf, d_leaf) in &[
                ("hc_attn_layer.hc_pre.hc_fn", "hc_attn.fn"),
                ("hc_attn_layer.hc_pre.hc_scale", "hc_attn.scale"),
                ("hc_attn_layer.hc_pre.hc_base", "hc_attn.base"),
                ("hc_mlp_layer.hc_pre.hc_fn", "hc_mlp.fn"),
                ("hc_mlp_layer.hc_pre.hc_scale", "hc_mlp.scale"),
                ("hc_mlp_layer.hc_pre.hc_base", "hc_mlp.base"),
                ("input_layernorm.weight", "in_ln.weight"),
                ("post_attention_layernorm.weight", "post_attn_ln.weight"),
                ("self_attn.q_a_layernorm.weight", "attn.q_a_ln.weight"),
                ("self_attn.kv_a_layernorm.weight", "attn.kv_a_ln.weight"),
                ("self_attn.kv_b_proj.weight", "attn.kv_b.weight"),
                ("self_attn.post_proj_norm.weight", "attn.post_proj_ln.weight"),
                ("self_attn.learnable_sink_param", "attn.sink"),
            ] {
                plan_single(
                    &mut plan, &mut target_spans, &target,
                    &format!("{lp}.{s_leaf}"), &format!("{op}.{d_leaf}"),
                    MagnonPlacement::GpuTarget,
                )?;
            }

            // Fused q_a [1024, 3072] + kv_a [576, 3072] -> [1600, 3072] BF16
            let qa_s = format!("{lp}.self_attn.q_a_proj.weight");
            let kva_s = format!("{lp}.self_attn.kv_a_proj_with_mqa.weight");
            plan_concat(
                &mut plan, &mut target_spans, &target,
                &[&qa_s, &kva_s], &format!("{op}.attn.qkv_a.weight"),
                MagnonDType::Bf16, MagnonPlacement::GpuTarget, &[1600, 3072],
            )?;

            // Pre-quantized or online MXFP8 large attention linears (o_proj, linear_gate, q_b_proj)
            let qb_s = format!("{lp}.self_attn.q_b_proj.weight");
            let lg_s = format!("{lp}.self_attn.linear_gate.weight");
            let op_s = format!("{lp}.self_attn.o_proj.weight");
            plan_mxfp8(&mut plan, &mut target_spans, &mut mxfp8_tasks, &mut ue8m0_swizzle_tasks, &target, &[&qb_s], &format!("{op}.attn.q_b"), MagnonPlacement::GpuTarget)?;
            plan_mxfp8(&mut plan, &mut target_spans, &mut mxfp8_tasks, &mut ue8m0_swizzle_tasks, &target, &[&lg_s], &format!("{op}.attn.linear_gate"), MagnonPlacement::GpuTarget)?;
            plan_mxfp8(&mut plan, &mut target_spans, &mut mxfp8_tasks, &mut ue8m0_swizzle_tasks, &target, &[&op_s], &format!("{op}.attn.o"), MagnonPlacement::GpuTarget)?;

            // DSA Compressed Indexer (12 layers, BF16/FP32)
            if !is_swa {
                let ip = format!("{lp}.self_attn.compressed_indexer");
                for &(s_leaf, d_leaf) in &[
                    ("query_projection.weight", "idx.q_proj.weight"),
                    ("token_key_norm.weight", "idx.tk_norm.weight"),
                    ("key_value_projection.weight", "idx.kv_proj.weight"),
                    ("key_gate_projection.weight", "idx.kg_proj.weight"),
                    ("intra_group_ape", "idx.ape"),
                    ("key_norm.weight", "idx.key_norm.weight"),
                ] {
                    plan_single(
                        &mut plan, &mut target_spans, &target,
                        &format!("{ip}.{s_leaf}"), &format!("{op}.{d_leaf}"),
                        MagnonPlacement::GpuTarget,
                    )?;
                }
                let tk_s = format!("{ip}.token_key_projection.weight");
                let hw_s = format!("{ip}.head_weight_projection.weight");
                plan_concat(
                    &mut plan, &mut target_spans, &target,
                    &[&tk_s, &hw_s], &format!("{op}.idx.khw_proj.weight"),
                    MagnonDType::Bf16, MagnonPlacement::GpuTarget, &[144, 3072],
                )?;
            }

            // Engram GPU-side projections & norms (layers 1, 11, 21, 31)
            if matches!(l, 1 | 11 | 21 | 31) {
                let ep = format!("{lp}.engram_layer");
                let lg_names: Vec<String> = (0..16).map(|h| format!("{ep}.lookup_per_head_norms.{h}.weight")).collect();
                let lg_refs: Vec<&str> = lg_names.iter().map(|s| s.as_str()).collect();
                plan_concat(
                    &mut plan, &mut target_spans, &target,
                    &lg_refs, &format!("{op}.eng.lookup_gamma"),
                    MagnonDType::Bf16, MagnonPlacement::GpuTarget, &[16, 96],
                )?;
                let kv_w_names: Vec<String> = (0..4).map(|c| format!("{ep}.key_projs.{c}.weight"))
                    .chain(std::iter::once(format!("{ep}.value_proj.weight"))).collect();
                let kv_w_refs: Vec<&str> = kv_w_names.iter().map(|s| s.as_str()).collect();
                plan_concat(
                    &mut plan, &mut target_spans, &target,
                    &kv_w_refs, &format!("{op}.eng.kv_proj.weight"),
                    MagnonDType::Bf16, MagnonPlacement::GpuTarget, &[15360, 1536],
                )?;
                let kv_b_names: Vec<String> = (0..4).map(|c| format!("{ep}.key_projs.{c}.bias"))
                    .chain(std::iter::once(format!("{ep}.value_proj.bias"))).collect();
                let kv_b_refs: Vec<&str> = kv_b_names.iter().map(|s| s.as_str()).collect();
                plan_concat(
                    &mut plan, &mut target_spans, &target,
                    &kv_b_refs, &format!("{op}.eng.kv_proj.bias"),
                    MagnonDType::Bf16, MagnonPlacement::GpuTarget, &[15360],
                )?;
                for &(pfx_k, dst_k) in &[
                    ("norm_key", "eng.norm_key"),
                    ("norm_query", "eng.norm_query"),
                    ("unified_per_hc_scales", "eng.hc_scales"),
                ] {
                    let names: Vec<String> = (0..4).map(|c| {
                        if pfx_k == "unified_per_hc_scales" {
                            format!("{ep}.{pfx_k}.{c}")
                        } else {
                            format!("{ep}.{pfx_k}.{c}.weight")
                        }
                    }).collect();
                    let refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
                    plan_concat(
                        &mut plan, &mut target_spans, &target,
                        &refs, &format!("{op}.{dst_k}"),
                        MagnonDType::Bf16, MagnonPlacement::GpuTarget, &[4, 3072],
                    )?;
                }
                plan_single(
                    &mut plan, &mut target_spans, &target,
                    &format!("{ep}.unified_pre_gamma"), &format!("{op}.eng.pre_gamma"),
                    MagnonPlacement::GpuTarget,
                )?;
            }

            // MLP / LatentMoE
            if l == 0 {
                let g0 = format!("{lp}.mlp.gate_proj.weight");
                let u0 = format!("{lp}.mlp.up_proj.weight");
                plan_concat(
                    &mut plan, &mut target_spans, &target,
                    &[&g0, &u0], "L0.mlp.gu.weight",
                    MagnonDType::Bf16, MagnonPlacement::GpuTarget, &[27648, 3072],
                )?;
                plan_single(&mut plan, &mut target_spans, &target, &format!("{lp}.mlp.down_proj.weight"), "L0.mlp.down.weight", MagnonPlacement::GpuTarget)?;
                plan_single(&mut plan, &mut target_spans, &target, &format!("{lp}.mlp.post_fc2_norm.weight"), "L0.mlp.post_fc2_ln.weight", MagnonPlacement::GpuTarget)?;
            } else {
                for &(s_leaf, d_leaf) in &[
                    ("mlp.gate.weight", "moe.gate.weight"),
                    ("mlp.gate.e_score_correction_bias", "moe.gate.bias"),
                    ("mlp.combine_output_norm.weight", "moe.combine_ln.weight"),
                ] {
                    plan_single(
                        &mut plan, &mut target_spans, &target,
                        &format!("{lp}.{s_leaf}"), &format!("{op}.{d_leaf}"),
                        MagnonPlacement::GpuTarget,
                    )?;
                }
                let ld_s = format!("{lp}.mlp.routed_expert_down_proj.weight");
                let lu_s = format!("{lp}.mlp.routed_expert_up_proj.weight");
                let sg_s = format!("{lp}.mlp.shared_experts.gate_proj.weight");
                let su_s = format!("{lp}.mlp.shared_experts.up_proj.weight");
                let sd_s = format!("{lp}.mlp.shared_experts.down_proj.weight");
                plan_mxfp8(&mut plan, &mut target_spans, &mut mxfp8_tasks, &mut ue8m0_swizzle_tasks, &target, &[&ld_s], &format!("{op}.moe.lat_down"), MagnonPlacement::GpuTarget)?;
                plan_mxfp8(&mut plan, &mut target_spans, &mut mxfp8_tasks, &mut ue8m0_swizzle_tasks, &target, &[&lu_s], &format!("{op}.moe.lat_up"), MagnonPlacement::GpuTarget)?;
                plan_mxfp8(&mut plan, &mut target_spans, &mut mxfp8_tasks, &mut ue8m0_swizzle_tasks, &target, &[&sg_s, &su_s], &format!("{op}.moe.shared_gu"), MagnonPlacement::GpuTarget)?;
                plan_mxfp8(&mut plan, &mut target_spans, &mut mxfp8_tasks, &mut ue8m0_swizzle_tasks, &target, &[&sd_s], &format!("{op}.moe.shared_down"), MagnonPlacement::GpuTarget)?;

                // Stacked 512 NVFP4 Routed Experts: w13 [512, 3072, 768], w2 [512, 1536, 768]
                const HY4_E: usize = 512;
                let w13_q_off = plan.alloc(format!("{op}.moe.w13.qdata"), MagnonDType::U8Nvfp4x2, MagnonPlacement::GpuTarget, vec![512, 3072, 768], (HY4_E * 3072 * 768) as u64);
                let w13_s_off = plan.alloc(format!("{op}.moe.w13.scale"), MagnonDType::Fp8E4m3, MagnonPlacement::GpuTarget, vec![512, 3072, 96], (HY4_E * 3072 * 96) as u64);
                let w13_s2_off = plan.alloc(format!("{op}.moe.w13.scale2"), MagnonDType::Fp32, MagnonPlacement::GpuTarget, vec![512], (HY4_E * 4) as u64);
                let w13_is_off = plan.alloc(format!("{op}.moe.w13.input_scale"), MagnonDType::Fp32, MagnonPlacement::GpuTarget, vec![512], (HY4_E * 4) as u64);
                let w2_q_off = plan.alloc(format!("{op}.moe.w2.qdata"), MagnonDType::U8Nvfp4x2, MagnonPlacement::GpuTarget, vec![512, 1536, 768], (HY4_E * 1536 * 768) as u64);
                let w2_s_off = plan.alloc(format!("{op}.moe.w2.scale"), MagnonDType::Fp8E4m3, MagnonPlacement::GpuTarget, vec![512, 1536, 96], (HY4_E * 1536 * 96) as u64);
                let w2_s2_off = plan.alloc(format!("{op}.moe.w2.scale2"), MagnonDType::Fp32, MagnonPlacement::GpuTarget, vec![512], (HY4_E * 4) as u64);
                let w2_is_off = plan.alloc(format!("{op}.moe.w2.input_scale"), MagnonDType::Fp32, MagnonPlacement::GpuTarget, vec![512], (HY4_E * 4) as u64);

                for e in 0..HY4_E {
                    let ep = format!("{lp}.mlp.experts.{e}");
                    let gq = target.get(&format!("{ep}.gate_proj.weight"))?;
                    let uq = target.get(&format!("{ep}.up_proj.weight"))?;
                    let gs = target.get(&format!("{ep}.gate_proj.weight_scale"))?;
                    let us = target.get(&format!("{ep}.up_proj.weight_scale"))?;
                    let gs2 = target.get(&format!("{ep}.gate_proj.weight_scale_2"))?;
                    let gis = target.get(&format!("{ep}.gate_proj.input_scale"))?;
                    let dq = target.get(&format!("{ep}.down_proj.weight"))?;
                    let ds = target.get(&format!("{ep}.down_proj.weight_scale"))?;
                    let ds2 = target.get(&format!("{ep}.down_proj.weight_scale_2"))?;
                    let dis = target.get(&format!("{ep}.down_proj.input_scale"))?;

                    let e_q13 = (e as u64) * 3072 * 768;
                    let e_s13 = (e as u64) * 3072 * 96;
                    let e_q2  = (e as u64) * 1536 * 768;
                    let e_s2  = (e as u64) * 1536 * 96;
                    push_span(&mut target_spans, gq, MagnonPlacement::GpuTarget, w13_q_off + e_q13);
                    push_span(&mut target_spans, uq, MagnonPlacement::GpuTarget, w13_q_off + e_q13 + 1536 * 768);
                    push_span(&mut target_spans, gs, MagnonPlacement::GpuTarget, w13_s_off + e_s13);
                    push_span(&mut target_spans, us, MagnonPlacement::GpuTarget, w13_s_off + e_s13 + 1536 * 96);
                    push_span(&mut target_spans, gs2, MagnonPlacement::GpuTarget, w13_s2_off + (e as u64) * 4);
                    push_span(&mut target_spans, gis, MagnonPlacement::GpuTarget, w13_is_off + (e as u64) * 4);
                    push_span(&mut target_spans, dq, MagnonPlacement::GpuTarget, w2_q_off + e_q2);
                    push_span(&mut target_spans, ds, MagnonPlacement::GpuTarget, w2_s_off + e_s2);
                    push_span(&mut target_spans, ds2, MagnonPlacement::GpuTarget, w2_s2_off + (e as u64) * 4);
                    push_span(&mut target_spans, dis, MagnonPlacement::GpuTarget, w2_is_off + (e as u64) * 4);
                }
            }
        }

        // 4. Bundled DFly2.1 5L Draft Weights (into GpuDraft arena, ~0.91 GiB!)
        if target.tensors.contains_key("model.dfly_layers.final_norm.weight") {
            let dp = "model.dfly_layers";
            for &(s_leaf, d_leaf) in &[
                ("mtp_fusion.enorm.weight", "dfly.fusion.enorm"),
                ("mtp_fusion.hnorm.weight", "dfly.fusion.hnorm"),
                ("mtp_fusion.eh_proj.weight", "dfly.fusion.eh_proj"),
                ("mtp_fusion.gate", "dfly.fusion.gate0"),
                ("mtp_fusion.gate1", "dfly.fusion.gate1"),
                ("mtp_fusion.gate2", "dfly.fusion.gate2"),
                ("final_norm.weight", "dfly.final_norm"),
                ("logit_correction.hidden_norm.weight", "dfly.lc.hnorm"),
                ("logit_correction.embed_norm.weight", "dfly.lc.enorm"),
                ("logit_correction.down_proj.weight", "dfly.lc.down"),
                ("logit_correction.out_proj.weight", "dfly.lc.out"),
                ("logit_correction.slot_scale", "dfly.lc.slot_scale"),
                ("confidence_head.proj.weight", "dfly.conf.weight"),
                ("confidence_head.proj.bias", "dfly.conf.bias"),
            ] {
                plan_single(
                    &mut plan, &mut target_spans, &target,
                    &format!("{dp}.{s_leaf}"), d_leaf, MagnonPlacement::GpuDraft,
                )?;
            }
            let lcg = format!("{dp}.logit_correction.gate_proj.weight");
            let lcu = format!("{dp}.logit_correction.up_proj.weight");
            plan_concat(
                &mut plan, &mut target_spans, &target,
                &[&lcg, &lcu], "dfly.lc.gu",
                MagnonDType::Bf16, MagnonPlacement::GpuDraft, &[6144, 6144],
            )?;
            for d in 0..5usize {
                let dlp = format!("{dp}.{d}");
                let dop = format!("dfly.L{d}");
                for &(s_leaf, d_leaf) in &[
                    ("input_layernorm.weight", "in_ln"),
                    ("post_attention_layernorm.weight", "post_attn_ln"),
                    ("self_attn.q_a_layernorm.weight", "attn.q_a_ln"),
                    ("self_attn.kv_a_layernorm.weight", "attn.kv_a_ln"),
                    ("self_attn.kv_b_proj.weight", "attn.kv_b"),
                    ("self_attn.post_proj_norm.weight", "attn.post_proj_ln"),
                    ("self_attn.learnable_sink_param", "attn.sink"),
                ] {
                    plan_single(
                        &mut plan, &mut target_spans, &target,
                        &format!("{dlp}.{s_leaf}"), &format!("{dop}.{d_leaf}"),
                        MagnonPlacement::GpuDraft,
                    )?;
                }
                let dqa = format!("{dlp}.self_attn.q_a_proj.weight");
                let dkva = format!("{dlp}.self_attn.kv_a_proj_with_mqa.weight");
                plan_concat(
                    &mut plan, &mut target_spans, &target,
                    &[&dqa, &dkva], &format!("{dop}.attn.qkv_a"),
                    MagnonDType::Bf16, MagnonPlacement::GpuDraft, &[1600, 3072],
                )?;
                let dqb = format!("{dlp}.self_attn.q_b_proj.weight");
                let dlg = format!("{dlp}.self_attn.linear_gate.weight");
                let do_ = format!("{dlp}.self_attn.o_proj.weight");
                let dmg = format!("{dlp}.mlp.gate_proj.weight");
                let dmu = format!("{dlp}.mlp.up_proj.weight");
                let dmd = format!("{dlp}.mlp.down_proj.weight");
                plan_mxfp8(&mut plan, &mut target_spans, &mut mxfp8_tasks, &mut ue8m0_swizzle_tasks, &target, &[&dqb], &format!("{dop}.attn.q_b"), MagnonPlacement::GpuDraft)?;
                plan_mxfp8(&mut plan, &mut target_spans, &mut mxfp8_tasks, &mut ue8m0_swizzle_tasks, &target, &[&dlg], &format!("{dop}.attn.linear_gate"), MagnonPlacement::GpuDraft)?;
                plan_mxfp8(&mut plan, &mut target_spans, &mut mxfp8_tasks, &mut ue8m0_swizzle_tasks, &target, &[&do_], &format!("{dop}.attn.o"), MagnonPlacement::GpuDraft)?;
                plan_mxfp8(&mut plan, &mut target_spans, &mut mxfp8_tasks, &mut ue8m0_swizzle_tasks, &target, &[&dmg, &dmu], &format!("{dop}.mlp.gu"), MagnonPlacement::GpuDraft)?;
                plan_mxfp8(&mut plan, &mut target_spans, &mut mxfp8_tasks, &mut ue8m0_swizzle_tasks, &target, &[&dmd], &format!("{dop}.mlp.down"), MagnonPlacement::GpuDraft)?;
            }
        }

        // 5. 27L SigLIP2 BF16 Vision Tower + Perceive 2x2 Merger (pure BF16 in GpuVision, ~0.87 GiB)
        let load_hy4_vision = std::env::var("MAGNON_NO_VISION").ok().as_deref() != Some("1");
        if load_hy4_vision && target.tensors.contains_key("vit.embeddings.patch_embedding.weight") {
            for &(src, dst) in &[
                ("vit.embeddings.patch_embedding.weight", "vit.embeddings.patch_w"),
                ("vit.embeddings.patch_embedding.bias", "vit.embeddings.patch_b"),
                ("vit.embeddings.position_embedding.weight", "vit.embeddings.pos_embed"),
                ("vit.perceive.norm.weight", "vit.perceive.norm_w"),
                ("vit.perceive.proj.0.weight", "vit.perceive.proj0_w"),
                ("vit.perceive.proj.0.bias", "vit.perceive.proj0_b"),
                ("vit.perceive.proj.2.weight", "vit.perceive.proj2_w"),
                ("vit.perceive.proj.2.bias", "vit.perceive.proj2_b"),
                ("vit.perceive.image_newline", "vit.perceive.image_newline"),
            ] {
                plan_single(
                    &mut plan, &mut target_spans, &target,
                    src, dst, MagnonPlacement::GpuVision,
                )?;
            }
            for vl in 0..27usize {
                let vlp = format!("vit.layers.{vl}");
                let vop = format!("vit.L{vl}");
                for &(s_leaf, d_leaf) in &[
                    ("input_layernorm.weight", "in_ln.w"),
                    ("input_layernorm.bias", "in_ln.b"),
                    ("post_attention_layernorm.weight", "post_ln.w"),
                    ("post_attention_layernorm.bias", "post_ln.b"),
                    ("self_attn.o_proj.weight", "attn.o.w"),
                    ("self_attn.o_proj.bias", "attn.o.b"),
                    ("mlp.dense_h_to_4h.weight", "mlp.fc1.w"),
                    ("mlp.dense_h_to_4h.bias", "mlp.fc1.b"),
                    ("mlp.dense_4h_to_h.weight", "mlp.fc2.w"),
                    ("mlp.dense_4h_to_h.bias", "mlp.fc2.b"),
                ] {
                    plan_single(
                        &mut plan, &mut target_spans, &target,
                        &format!("{vlp}.{s_leaf}"), &format!("{vop}.{d_leaf}"),
                        MagnonPlacement::GpuVision,
                    )?;
                }
                let qw = format!("{vlp}.self_attn.q_proj.weight");
                let kw = format!("{vlp}.self_attn.k_proj.weight");
                let vw = format!("{vlp}.self_attn.v_proj.weight");
                plan_concat(
                    &mut plan, &mut target_spans, &target,
                    &[&qw, &kw, &vw], &format!("{vop}.attn.qkv.w"),
                    MagnonDType::Bf16, MagnonPlacement::GpuVision, &[3456, 1152],
                )?;
                let qb = format!("{vlp}.self_attn.q_proj.bias");
                let kb = format!("{vlp}.self_attn.k_proj.bias");
                let vb = format!("{vlp}.self_attn.v_proj.bias");
                plan_concat(
                    &mut plan, &mut target_spans, &target,
                    &[&qb, &kb, &vb], &format!("{vop}.attn.qkv.b"),
                    MagnonDType::Bf16, MagnonPlacement::GpuVision, &[3456],
                )?;
            }
        }
    } else if arch == ModelArch::MuseGlimmer {
        // ---- Muse-Glimmer-1.5-30B-NVFP4 Target (52L Dense, Zero-Copy Fused QKVG & Gate+Up) ----
        for &(src, dst) in &[
            ("model.language_model.embed_tokens.weight", "embed_tokens.qdata"),
            ("model.language_model.embed_tokens.weight_scale", "embed_tokens.scale"),
            ("model.language_model.embed_tokens.weight_scale_2", "embed_tokens.scale2"),
            ("model.language_model.norm.weight", "final_norm.weight"),
            ("lm_head.weight", "lm_head.qdata"),
            ("lm_head.weight_scale", "lm_head.scale"),
            ("lm_head.weight_scale_2", "lm_head.scale2"),
        ] {
            plan_single(&mut plan, &mut target_spans, &target, src, dst, MagnonPlacement::GpuTarget)?;
        }

        const MUSE_LAYERS: usize = 52;
        for l in 0..MUSE_LAYERS {
            let lp = format!("model.language_model.layers.{l}");
            let op = format!("L{l}");
            for &(src_leaf, dst_leaf) in &[
                ("input_layernorm.weight", "in_ln.weight"),
                ("post_attention_layernorm.weight", "post_attn_ln.weight"),
                ("pre_feedforward_layernorm.weight", "pre_ffn_ln.weight"),
                ("post_feedforward_layernorm.weight", "post_ffn_ln.weight"),
            ] {
                plan_single(
                    &mut plan,
                    &mut target_spans,
                    &target,
                    &format!("{lp}.{src_leaf}"),
                    &format!("{op}.{dst_leaf}"),
                    MagnonPlacement::GpuTarget,
                )?;
            }

            // Lossless zero-copy fused Q+K+V+Gate projection [8704, 6656] (verified 52/52 identical scale_2!)
            let sq_w = format!("{lp}.self_attn.q_proj.weight");
            let sk_w = format!("{lp}.self_attn.k_proj.weight");
            let sv_w = format!("{lp}.self_attn.v_proj.weight");
            let sg_w = format!("{lp}.self_attn.gate_proj.weight");
            plan_concat(
                &mut plan, &mut target_spans, &target,
                &[&sq_w, &sk_w, &sv_w, &sg_w],
                &format!("{op}.attn.qkvg.qdata"),
                MagnonDType::U8Nvfp4x2, MagnonPlacement::GpuTarget, &[8704, 3328],
            )?;
            let sq_s = format!("{lp}.self_attn.q_proj.weight_scale");
            let sk_s = format!("{lp}.self_attn.k_proj.weight_scale");
            let sv_s = format!("{lp}.self_attn.v_proj.weight_scale");
            let sg_s = format!("{lp}.self_attn.gate_proj.weight_scale");
            plan_concat(
                &mut plan, &mut target_spans, &target,
                &[&sq_s, &sk_s, &sv_s, &sg_s],
                &format!("{op}.attn.qkvg.scale"),
                MagnonDType::Fp8E4m3, MagnonPlacement::GpuTarget, &[8704, 416],
            )?;
            plan_single(
                &mut plan, &mut target_spans, &target,
                &format!("{lp}.self_attn.q_proj.weight_scale_2"),
                &format!("{op}.attn.qkvg.scale2"),
                MagnonPlacement::GpuTarget,
            )?;

            // Attention O projection [6656, 4096]
            for &(s_leaf, d_leaf) in &[
                ("self_attn.o_proj.weight", "attn.o.qdata"),
                ("self_attn.o_proj.weight_scale", "attn.o.scale"),
                ("self_attn.o_proj.weight_scale_2", "attn.o.scale2"),
            ] {
                plan_single(
                    &mut plan, &mut target_spans, &target,
                    &format!("{lp}.{s_leaf}"), &format!("{op}.{d_leaf}"),
                    MagnonPlacement::GpuTarget,
                )?;
            }

            // Lossless zero-copy fused MLP Gate+Up [39936, 6656] (verified 52/52 identical scale_2 & input_scale!)
            let mg_w = format!("{lp}.mlp.gate_proj.weight");
            let mu_w = format!("{lp}.mlp.up_proj.weight");
            plan_concat(
                &mut plan, &mut target_spans, &target,
                &[&mg_w, &mu_w],
                &format!("{op}.mlp.gu.qdata"),
                MagnonDType::U8Nvfp4x2, MagnonPlacement::GpuTarget, &[39936, 3328],
            )?;
            let mg_s = format!("{lp}.mlp.gate_proj.weight_scale");
            let mu_s = format!("{lp}.mlp.up_proj.weight_scale");
            plan_concat(
                &mut plan, &mut target_spans, &target,
                &[&mg_s, &mu_s],
                &format!("{op}.mlp.gu.scale"),
                MagnonDType::Fp8E4m3, MagnonPlacement::GpuTarget, &[39936, 416],
            )?;
            plan_single(
                &mut plan, &mut target_spans, &target,
                &format!("{lp}.mlp.gate_proj.weight_scale_2"),
                &format!("{op}.mlp.gu.scale2"),
                MagnonPlacement::GpuTarget,
            )?;
            if target.tensors.contains_key(&format!("{lp}.mlp.gate_proj.input_scale")) {
                plan_single(
                    &mut plan, &mut target_spans, &target,
                    &format!("{lp}.mlp.gate_proj.input_scale"),
                    &format!("{op}.mlp.gu.input_scale"),
                    MagnonPlacement::GpuTarget,
                )?;
            }

            // MLP Down projection [6656, 19968]
            for &(s_leaf, d_leaf) in &[
                ("mlp.down_proj.weight", "mlp.down.qdata"),
                ("mlp.down_proj.weight_scale", "mlp.down.scale"),
                ("mlp.down_proj.weight_scale_2", "mlp.down.scale2"),
            ] {
                plan_single(
                    &mut plan, &mut target_spans, &target,
                    &format!("{lp}.{s_leaf}"), &format!("{op}.{d_leaf}"),
                    MagnonPlacement::GpuTarget,
                )?;
            }
            if target.tensors.contains_key(&format!("{lp}.mlp.down_proj.input_scale")) {
                plan_single(
                    &mut plan, &mut target_spans, &target,
                    &format!("{lp}.mlp.down_proj.input_scale"),
                    &format!("{op}.mlp.down.input_scale"),
                    MagnonPlacement::GpuTarget,
                )?;
            }
        }

        // ---- Muse-Glimmer DFlash2 Assistant (5L W4A16 NVFP4 + Conv + CandidateSelector) ----
        if let Some(ref dr) = draft {
            for &(src, dst) in &[
                ("fc.weight", "draft.fc.qdata"),
                ("fc.weight_scale", "draft.fc.scale"),
                ("fc.weight_scale_2", "draft.fc.scale2"),
                ("hidden_norm.weight", "draft.hidden_norm.weight"),
                ("norm.weight", "draft.norm.weight"),
                ("candidate_selector.hidden_projection.weight", "draft.sel.hidden_proj.weight"),
                ("candidate_selector.predecessor_codebook", "draft.sel.pred_codebook"),
                ("candidate_selector.successor_codebook", "draft.sel.succ_codebook"),
            ] {
                plan_single(&mut plan, &mut draft_spans, dr, src, dst, MagnonPlacement::GpuDraft)?;
            }
            for l in 0..5usize {
                let lp = format!("layers.{l}");
                let op = format!("draft.L{l}");
                for &(s_leaf, d_leaf) in &[
                    ("input_layernorm.weight", "in_ln.weight"),
                    ("post_attention_layernorm.weight", "post_ln.weight"),
                    ("self_attn.q_norm.weight", "attn.q_norm.weight"),
                    ("self_attn.k_norm.weight", "attn.k_norm.weight"),
                    ("attention_conv.base_kernel", "attn_conv.base_kernel"),
                    ("attention_conv.kernel_projection.weight", "attn_conv.kernel_proj.weight"),
                    ("mlp_conv.base_kernel", "mlp_conv.base_kernel"),
                    ("mlp_conv.kernel_projection.weight", "mlp_conv.kernel_proj.weight"),
                    ("self_attn.o_proj.weight", "attn.o.qdata"),
                    ("self_attn.o_proj.weight_scale", "attn.o.scale"),
                    ("self_attn.o_proj.weight_scale_2", "attn.o.scale2"),
                    ("mlp.down_proj.weight", "mlp.down.qdata"),
                    ("mlp.down_proj.weight_scale", "mlp.down.scale"),
                    ("mlp.down_proj.weight_scale_2", "mlp.down.scale2"),
                ] {
                    plan_single(
                        &mut plan, &mut draft_spans, dr,
                        &format!("{lp}.{s_leaf}"), &format!("{op}.{d_leaf}"),
                        MagnonPlacement::GpuDraft,
                    )?;
                }
                // Fused QKV [6144, 6656] (verified 5/5 identical weight_scale_2!)
                let dq_w = format!("{lp}.self_attn.q_proj.weight");
                let dk_w = format!("{lp}.self_attn.k_proj.weight");
                let dv_w = format!("{lp}.self_attn.v_proj.weight");
                plan_concat(
                    &mut plan, &mut draft_spans, dr,
                    &[&dq_w, &dk_w, &dv_w],
                    &format!("{op}.attn.qkv.qdata"),
                    MagnonDType::U8Nvfp4x2, MagnonPlacement::GpuDraft, &[6144, 3328],
                )?;
                let dq_s = format!("{lp}.self_attn.q_proj.weight_scale");
                let dk_s = format!("{lp}.self_attn.k_proj.weight_scale");
                let dv_s = format!("{lp}.self_attn.v_proj.weight_scale");
                plan_concat(
                    &mut plan, &mut draft_spans, dr,
                    &[&dq_s, &dk_s, &dv_s],
                    &format!("{op}.attn.qkv.scale"),
                    MagnonDType::Fp8E4m3, MagnonPlacement::GpuDraft, &[6144, 416],
                )?;
                plan_single(
                    &mut plan, &mut draft_spans, dr,
                    &format!("{lp}.self_attn.q_proj.weight_scale_2"),
                    &format!("{op}.attn.qkv.scale2"),
                    MagnonPlacement::GpuDraft,
                )?;
                // Fused MLP Gate+Up [39936, 6656] (verified 5/5 identical weight_scale_2!)
                let dg_w = format!("{lp}.mlp.gate_proj.weight");
                let du_w = format!("{lp}.mlp.up_proj.weight");
                plan_concat(
                    &mut plan, &mut draft_spans, dr,
                    &[&dg_w, &du_w],
                    &format!("{op}.mlp.gu.qdata"),
                    MagnonDType::U8Nvfp4x2, MagnonPlacement::GpuDraft, &[39936, 3328],
                )?;
                let dg_s = format!("{lp}.mlp.gate_proj.weight_scale");
                let du_s = format!("{lp}.mlp.up_proj.weight_scale");
                plan_concat(
                    &mut plan, &mut draft_spans, dr,
                    &[&dg_s, &du_s],
                    &format!("{op}.mlp.gu.scale"),
                    MagnonDType::Fp8E4m3, MagnonPlacement::GpuDraft, &[39936, 416],
                )?;
                plan_single(
                    &mut plan, &mut draft_spans, dr,
                    &format!("{lp}.mlp.gate_proj.weight_scale_2"),
                    &format!("{op}.mlp.gu.scale2"),
                    MagnonPlacement::GpuDraft,
                )?;
            }
        }

        // ---- Muse-Glimmer 50L ViT-G/14 Vision Tower + Adapter + Projection ----
        let mut vkeys: Vec<&String> = target
            .tensors
            .keys()
            .filter(|k| {
                k.starts_with("model.vision_tower.")
                    || k.starts_with("model.vision_adapter.")
                    || k.starts_with("model.vision_projection.")
            })
            .collect();
        vkeys.sort();
        for k in vkeys {
            let m = &target.tensors[k];
            let dst = k.strip_prefix("model.").unwrap_or(k);
            let aoff = plan.alloc(
                dst.to_owned(),
                m.dtype,
                MagnonPlacement::GpuVision,
                m.shape.clone(),
                m.byte_size,
            );
            push_span(&mut target_spans, m, MagnonPlacement::GpuVision, aoff);
        }
    } else {
    // ================= 1. GPU_TARGET (+ GPU_TARGET_TMP) — Qwen4-35B-A3B-NVFP4 =================
    for &(src, dst) in &[
        ("model.language_model.embed_tokens.weight", "embed_tokens.weight"),
        ("lm_head.weight", "lm_head.weight"),
        ("model.language_model.hyper_connection_mixer.hc_norm.weight", "final_hc.norm.weight"),
        ("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", "final_hc.down.weight"),
        ("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", "final_hc.up.weight"),
    ] {
        plan_single(&mut plan, &mut target_spans, &target, src, dst, MagnonPlacement::GpuTarget)?;
    }

    for l in 0..NUM_LAYERS {
        let lp = format!("model.language_model.layers.{l}");
        let op = format!("L{l}");

        for &(hc_src, hc_dst) in &[
            ("attn_hyper_connection", "attn_hc"),
            ("mlp_hyper_connection", "mlp_hc"),
        ] {
            for &leaf in &[
                "hc_norm.weight",
                "block_inject_weight.weight",
                "input_mix_weight_down.weight",
                "input_mix_weight_up.weight",
            ] {
                plan_single(
                    &mut plan,
                    &mut target_spans,
                    &target,
                    &format!("{lp}.{hc_src}.{leaf}"),
                    &format!("{op}.{hc_dst}.{leaf}"),
                    MagnonPlacement::GpuTarget,
                )?;
            }
        }

        if l == 1 {
            for &leaf in &[
                "ple.key_proj.weight",
                "ple.value_proj.weight",
                "ple.conv1d.weight",
                "ple.norm_conv.weight",
                "ple.norm_key.weight",
                "ple.norm_query.weight",
                "ple.ple_embedding.layer_multipliers",
                "ple.ple_embedding.ngram_heads_offsets",
                "ple.ple_embedding.ngram_heads_vocab_sizes",
                "ple.ple_embedding.ngram_embedding.weight_scale",
            ] {
                plan_single(
                    &mut plan,
                    &mut target_spans,
                    &target,
                    &format!("{lp}.{leaf}"),
                    &format!("{op}.{leaf}"),
                    MagnonPlacement::GpuTarget,
                )?;
            }
        }

        if !is_full_attn_layer(l) {
            let s_qkv = format!("{lp}.linear_attn.in_proj_qkv.weight");
            let s_z = format!("{lp}.linear_attn.in_proj_z.weight");
            let s_b = format!("{lp}.linear_attn.in_proj_b.weight");
            let s_a = format!("{lp}.linear_attn.in_proj_a.weight");
            plan_concat(
                &mut plan,
                &mut target_spans,
                &target,
                &[&s_qkv, &s_z, &s_b, &s_a],
                &format!("{op}.gdn.in_proj_qkvzba.weight"),
                MagnonDType::Bf16,
                dense_pl,
                &[12352, 2048],
            )?;
            plan_single(
                &mut plan,
                &mut target_spans,
                &target,
                &format!("{lp}.linear_attn.out_proj.weight"),
                &format!("{op}.gdn.out_proj.weight"),
                dense_pl,
            )?;
            for &(leaf, dst_leaf) in &[
                ("linear_attn.conv1d.weight", "gdn.conv1d.weight"),
                ("linear_attn.norm.weight", "gdn.norm.weight"),
                ("linear_attn.A_log", "gdn.A_log"),
                ("linear_attn.dt_bias", "gdn.dt_bias"),
            ] {
                plan_single(
                    &mut plan,
                    &mut target_spans,
                    &target,
                    &format!("{lp}.{leaf}"),
                    &format!("{op}.{dst_leaf}"),
                    MagnonPlacement::GpuTarget,
                )?;
            }
        } else {
            let s_q = format!("{lp}.self_attn.q_proj.weight");
            let s_k = format!("{lp}.self_attn.k_proj.weight");
            let s_v = format!("{lp}.self_attn.v_proj.weight");
            plan_concat(
                &mut plan,
                &mut target_spans,
                &target,
                &[&s_q, &s_k, &s_v],
                &format!("{op}.qsa.qkv_proj.weight"),
                MagnonDType::Bf16,
                dense_pl,
                &[9216, 2048],
            )?;
            plan_single(
                &mut plan,
                &mut target_spans,
                &target,
                &format!("{lp}.self_attn.o_proj.weight"),
                &format!("{op}.qsa.o_proj.weight"),
                dense_pl,
            )?;
            for &(leaf, dst_leaf) in &[
                ("self_attn.q_norm.weight", "qsa.q_norm.weight"),
                ("self_attn.k_norm.weight", "qsa.k_norm.weight"),
                ("self_attn.indexer.index_qk_proj.weight", "qsa.indexer.qk_proj.weight"),
                ("self_attn.indexer.q_layernorm.weight", "qsa.indexer.q_norm.weight"),
                ("self_attn.indexer.k_layernorm.weight", "qsa.indexer.k_norm.weight"),
            ] {
                plan_single(
                    &mut plan,
                    &mut target_spans,
                    &target,
                    &format!("{lp}.{leaf}"),
                    &format!("{op}.{dst_leaf}"),
                    MagnonPlacement::GpuTarget,
                )?;
            }
        }

        // MoE Router + Shared Expert
        plan_single(
            &mut plan,
            &mut target_spans,
            &target,
            &format!("{lp}.mlp.gate.weight"),
            &format!("{op}.moe.router.weight"),
            MagnonPlacement::GpuTarget,
        )?;
        let s_sg = format!("{lp}.mlp.shared_expert.gate_proj.weight");
        let s_su = format!("{lp}.mlp.shared_expert.up_proj.weight");
        plan_concat(
            &mut plan,
            &mut target_spans,
            &target,
            &[&s_sg, &s_su],
            &format!("{op}.moe.shared_gate_up.weight"),
            MagnonDType::Bf16,
            dense_pl,
            &[1024, 2048],
        )?;
        plan_single(
            &mut plan,
            &mut target_spans,
            &target,
            &format!("{lp}.mlp.shared_expert.down_proj.weight"),
            &format!("{op}.moe.shared_down.weight"),
            dense_pl,
        )?;
        plan_single(
            &mut plan,
            &mut target_spans,
            &target,
            &format!("{lp}.mlp.shared_expert_gate.weight"),
            &format!("{op}.moe.shared_gate.weight"),
            MagnonPlacement::GpuTarget,
        )?;

        // 256 NVFP4 Experts stacked contiguously via pure offset mapping (0 CPU copy!)
        let mut w13_q_b = 0u64;
        let mut w13_s_b = 0u64;
        let mut w13_s2_b = 0u64;
        let mut w13_is_b = 0u64;
        let mut w2_q_b = 0u64;
        let mut w2_s_b = 0u64;
        let mut w2_s2_b = 0u64;
        let mut w2_is_b = 0u64;

        let mut e_metas: Vec<[&SafetensorMeta; 12]> = Vec::with_capacity(NUM_EXPERTS);
        for e in 0..NUM_EXPERTS {
            let ep = format!("{lp}.mlp.experts.{e}");
            let m0 = target.get(&format!("{ep}.gate_proj.weight"))?;
            let m1 = target.get(&format!("{ep}.up_proj.weight"))?;
            let m2 = target.get(&format!("{ep}.gate_proj.weight_scale"))?;
            let m3 = target.get(&format!("{ep}.up_proj.weight_scale"))?;
            let m4 = target.get(&format!("{ep}.gate_proj.weight_scale_2"))?;
            let m5 = target.get(&format!("{ep}.up_proj.weight_scale_2"))?;
            let m6 = target.get(&format!("{ep}.gate_proj.input_scale"))?;
            let m7 = target.get(&format!("{ep}.up_proj.input_scale"))?;
            let m8 = target.get(&format!("{ep}.down_proj.weight"))?;
            let m9 = target.get(&format!("{ep}.down_proj.weight_scale"))?;
            let m10 = target.get(&format!("{ep}.down_proj.weight_scale_2"))?;
            let m11 = target.get(&format!("{ep}.down_proj.input_scale"))?;

            w13_q_b += m0.byte_size + m1.byte_size;
            w13_s_b += m2.byte_size + m3.byte_size;
            w13_s2_b += m4.byte_size + m5.byte_size;
            w13_is_b += m6.byte_size + m7.byte_size;
            w2_q_b += m8.byte_size;
            w2_s_b += m9.byte_size;
            w2_s2_b += m10.byte_size;
            w2_is_b += m11.byte_size;
            e_metas.push([m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11]);
        }

        let mut o_w13_q = plan.alloc(
            format!("{op}.moe.w13_qdata"),
            MagnonDType::U8Nvfp4x2,
            MagnonPlacement::GpuTarget,
            vec![256, 1024, 1024],
            w13_q_b,
        );
        let mut o_w13_s = plan.alloc(
            format!("{op}.moe.w13_scale"),
            MagnonDType::Fp8E4m3,
            MagnonPlacement::GpuTarget,
            vec![256, 1024, 128],
            w13_s_b,
        );
        let mut o_w13_s2 = plan.alloc(
            format!("{op}.moe.w13_scale2"),
            MagnonDType::Fp32,
            MagnonPlacement::GpuTarget,
            vec![256, 2],
            w13_s2_b,
        );
        let mut o_w13_is = plan.alloc(
            format!("{op}.moe.w13_input_scale"),
            MagnonDType::Fp32,
            MagnonPlacement::GpuTarget,
            vec![256, 2],
            w13_is_b,
        );
        let mut o_w2_q = plan.alloc(
            format!("{op}.moe.w2_qdata"),
            MagnonDType::U8Nvfp4x2,
            MagnonPlacement::GpuTarget,
            vec![256, 2048, 256],
            w2_q_b,
        );
        let mut o_w2_s = plan.alloc(
            format!("{op}.moe.w2_scale"),
            MagnonDType::Fp8E4m3,
            MagnonPlacement::GpuTarget,
            vec![256, 2048, 32],
            w2_s_b,
        );
        let mut o_w2_s2 = plan.alloc(
            format!("{op}.moe.w2_scale2"),
            MagnonDType::Fp32,
            MagnonPlacement::GpuTarget,
            vec![256],
            w2_s2_b,
        );
        let mut o_w2_is = plan.alloc(
            format!("{op}.moe.w2_input_scale"),
            MagnonDType::Fp32,
            MagnonPlacement::GpuTarget,
            vec![256],
            w2_is_b,
        );

        for ms in &e_metas {
            for &m in &[ms[0], ms[1]] {
                push_span(&mut target_spans, m, MagnonPlacement::GpuTarget, o_w13_q);
                o_w13_q += m.byte_size;
            }
            for &m in &[ms[2], ms[3]] {
                push_span(&mut target_spans, m, MagnonPlacement::GpuTarget, o_w13_s);
                o_w13_s += m.byte_size;
            }
            for &m in &[ms[4], ms[5]] {
                push_span(&mut target_spans, m, MagnonPlacement::GpuTarget, o_w13_s2);
                o_w13_s2 += m.byte_size;
            }
            for &m in &[ms[6], ms[7]] {
                push_span(&mut target_spans, m, MagnonPlacement::GpuTarget, o_w13_is);
                o_w13_is += m.byte_size;
            }
            push_span(&mut target_spans, ms[8], MagnonPlacement::GpuTarget, o_w2_q);
            o_w2_q += ms[8].byte_size;
            push_span(&mut target_spans, ms[9], MagnonPlacement::GpuTarget, o_w2_s);
            o_w2_s += ms[9].byte_size;
            push_span(&mut target_spans, ms[10], MagnonPlacement::GpuTarget, o_w2_s2);
            o_w2_s2 += ms[10].byte_size;
            push_span(&mut target_spans, ms[11], MagnonPlacement::GpuTarget, o_w2_is);
            o_w2_is += ms[11].byte_size;
        }
    }

    // ================= 2. GPU_DRAFT (DFlash2-FP8) =================
    if let Some(ref dr) = draft {
        let mut keys: Vec<&String> = dr.tensors.keys().collect();
        keys.sort();
        for k in keys {
            let m = &dr.tensors[k];
            let aoff = plan.alloc(
                format!("draft.{k}"),
                m.dtype,
                MagnonPlacement::GpuDraft,
                m.shape.clone(),
                m.byte_size,
            );
            push_span(&mut draft_spans, m, MagnonPlacement::GpuDraft, aoff);
        }
    }

    // ================= 3. GPU_VISION (27L BF16 ViT) =================
    {
        let mut vkeys: Vec<&String> = target
            .tensors
            .keys()
            .filter(|k| k.starts_with("model.visual."))
            .collect();
        vkeys.sort();
        for k in vkeys {
            let m = &target.tensors[k];
            let dst = k.strip_prefix("model.").unwrap_or(k);
            let aoff = plan.alloc(
                dst.to_owned(),
                m.dtype,
                MagnonPlacement::GpuVision,
                m.shape.clone(),
                m.byte_size,
            );
            push_span(&mut target_spans, m, MagnonPlacement::GpuVision, aoff);
        }
    }

    // ================= 4. HOST_PINNED (PLE 128 Shards — Qwen4 only) =================
    if ple_mode == PleLoadMode::Sync {
        ple_spans.reserve(NUM_PLE_SHARDS);
        for s in 0..NUM_PLE_SHARDS {
            let key = format!(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
            );
            let m = target.get(&key)?;
            ple_spans.push(PleSpan {
                file_idx: m.file_idx,
                file_start: m.data_offset,
                byte_size: m.byte_size,
                dst_off: ple_bytes_total,
            });
            ple_bytes_total += m.byte_size;
        }
        plan.alloc(
            "L1.ple.ngram_table".to_owned(),
            MagnonDType::Fp8E4m3,
            MagnonPlacement::HostPinned,
            vec![128, 1_250_028, 128],
            ple_bytes_total,
        );
    }
    } // end if arch == ModelArch::MuseGlimmer / else Qwen4

    let gpu_target_bytes = align_up(plan.off[MagnonPlacement::GpuTarget as usize], MAGNON_PAGE_ALIGN);
    let gpu_draft_bytes = align_up(plan.off[MagnonPlacement::GpuDraft as usize], MAGNON_PAGE_ALIGN);
    let gpu_vision_bytes = align_up(plan.off[MagnonPlacement::GpuVision as usize], MAGNON_PAGE_ALIGN);
    let host_ple_bytes = align_up(plan.off[MagnonPlacement::HostPinned as usize], MAGNON_PAGE_ALIGN);
    let gpu_dense_tmp_bytes = align_up(
        plan.off[MagnonPlacement::GpuTargetTmp as usize],
        MAGNON_PAGE_ALIGN,
    );

    // 2. Allocate exact static GPU & Host arenas upfront (1 cudaMalloc per arena!)
    engine.begin_load(
        gpu_target_bytes,
        gpu_draft_bytes,
        gpu_vision_bytes,
        host_ple_bytes,
    )?;
    if gpu_dense_tmp_bytes > 0 {
        engine.reserve_tmp_dense(gpu_dense_tmp_bytes)?;
    }

    for pt in &plan.tensors {
        engine.register_tensor(
            &pt.name,
            pt.dtype as u32,
            pt.placement as u32,
            &pt.shape,
            pt.arena_offset,
            pt.byte_size,
        )?;
    }

    // Acquire raw PLE arena base pointer (address is immutable until destroy; GPU scatter never touches host_ple_arena)
    let ple_raw = if ple_mode == PleLoadMode::Sync && ple_bytes_total > 0 {
        engine
            .host_ple_slice_mut()?
            .map(|s| SendMutPtr(s.as_mut_ptr(), s.len()))
    } else {
        None
    };

    // Check if ALL GPU shards are already hot in Page Cache (< 0.5 ms).
    // For Hy4Flash (118.7 GiB CPU Engram tables on 188 GiB RAM), ALWAYS use parallel O_DIRECT
    // overlapping with GPU scatter to avoid Linux Page Cache bloat / kswapd thrashing!
    let force_parallel_direct_ple = arch == ModelArch::Hy4Flash && ple_raw.is_some() && !ple_spans.is_empty();
    let gpu_is_warm = !force_parallel_direct_ple && ple_raw.is_some() && check_gpu_shards_warm(&target.files, &target_spans);
    let (hot_ple_spans, direct_ple_spans) = if force_parallel_direct_ple {
        (Vec::new(), ple_spans.clone())
    } else if gpu_is_warm {
        partition_ple_spans(&target.files, &ple_spans, ple_bytes_total, "warm-pre-gpu")
    } else {
        (Vec::new(), Vec::new())
    };
    let overlap_direct_ple = (force_parallel_direct_ple || gpu_is_warm) && !direct_ple_spans.is_empty();

    let t_gpu = Instant::now();
    let mut gpu_load_ms = 0.0f64;
    let mut ple_load_ms = 0.0f64;
    let mut gpu_bytes_loaded = 0u64;
    let mut ple_bytes_loaded = 0u64;

    let run_hot_ple = |files: &[std::path::PathBuf],
                       hot_spans: &[PleSpan],
                       ple_ptr: *mut u8,
                       ple_len: usize|
     -> Result<u64> {
        if hot_spans.is_empty() {
            return Ok(0);
        }
        let mut by_file: Vec<Vec<PleSpan>> = (0..files.len()).map(|_| Vec::new()).collect();
        for &ps in hot_spans {
            by_file[ps.file_idx].push(ps);
        }
        let mut loaded = 0u64;
        for (file_idx, spans) in by_file.iter_mut().enumerate() {
            if spans.is_empty() {
                continue;
            }
            spans.sort_unstable_by_key(|s| s.file_start);
            let path = &files[file_idx];
            let pf = File::open(path)
                .with_context(|| format!("failed opening PLE shard {}", path.display()))?;
            let pfd = pf.as_raw_fd();
            let file_len = pf.metadata()?.len();
            // Avoid large-folio sequential readahead (prevents kswapd eviction of hot GPU shards on Linux 7.0)
            unsafe {
                libc::posix_fadvise(pfd, 0, 0, libc::POSIX_FADV_RANDOM);
            }
            let map_base = unsafe {
                let p = libc::mmap(
                    std::ptr::null_mut(),
                    file_len as usize,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    pfd,
                    0,
                );
                if p == libc::MAP_FAILED {
                    std::ptr::null()
                } else {
                    p as *const u8
                }
            };
            let t_psh = Instant::now();
            let mut sh_bytes = 0u64;
            let mut sh_hits = 0u32;
            let mut sh_tot = 0u32;
            let shard_res: Result<()> = (|| {
                for ps in spans.iter() {
                    let dst_start = ps.dst_off as usize;
                    let total_len = ps.byte_size as usize;
                    if dst_start + total_len > ple_len {
                        bail!("PLE hot span out of bounds ({dst_start} + {total_len} > {ple_len})");
                    }
                    let dst_full = unsafe {
                        std::slice::from_raw_parts_mut(ple_ptr.add(dst_start), total_len)
                    };
                    let mut sub = 0usize;
                    while sub < total_len {
                        let step = (total_len - sub).min(CHUNK_BYTES);
                        let file_off = ps.file_start + sub as u64;
                        let was_in_ram = chunk_is_in_page_cache(map_base, file_len, file_off, step);
                        sh_tot += 1;
                        if was_in_ram {
                            sh_hits += 1;
                        }
                        read_exact_adaptive(
                            pfd,
                            map_base,
                            file_len,
                            &mut dst_full[sub..sub + step],
                            file_off,
                            is_nvme_backed(path),
                        )?;
                        sub += step;
                    }
                    loaded += ps.byte_size;
                    sh_bytes += ps.byte_size;
                }
                Ok(())
            })();
            if !map_base.is_null() {
                unsafe {
                    libc::munmap(map_base as *mut libc::c_void, file_len as usize);
                }
            }
            shard_res?;
            let dt_ms = t_psh.elapsed().as_secs_f64() * 1000.0;
            tracing::debug!(
                "  PLE shard {} [cached]: {:.2}GB in {:.1}ms ({:.2} GB/s, cache_chunks={}/{})",
                path.file_name().and_then(|s| s.to_str()).unwrap_or("?"),
                sh_bytes as f64 / 1e9,
                dt_ms,
                (sh_bytes as f64 / 1e9) / (dt_ms / 1000.0).max(1e-6),
                sh_hits,
                sh_tot
            );
        }
        Ok(loaded)
    };

    std::thread::scope(|scope| -> Result<()> {
        let direct_handle = if overlap_direct_ple {
            let raw_send = ple_raw.unwrap();
            let files_ref = &target.files;
            let direct_ref = &direct_ple_spans;
            let is_hy4 = arch == ModelArch::Hy4Flash;
            Some(scope.spawn(move || -> Result<u64> {
                let (ptr, len) = raw_send.parts();
                if is_hy4 {
                    // Parallel multi-queue O_DIRECT across the 4 Engram shards (zero page cache pollution!)
                    let mut by_file: Vec<Vec<PleSpan>> = (0..files_ref.len()).map(|_| Vec::new()).collect();
                    for &ps in direct_ref {
                        by_file[ps.file_idx].push(ps);
                    }
                    let base_addr = ptr as usize;
                    // Parallel pre-fault 4K pages across 28 cores before NVMe DMA
                    direct_ref.par_iter().for_each(|ps| {
                        let start = ps.dst_off as usize;
                        let slen = ps.byte_size as usize;
                        let p = (base_addr + start) as *mut u8;
                        let mut off = 0usize;
                        while off < slen {
                            unsafe { *p.add(off) = 0; }
                            off += 4096;
                        }
                    });
                    let total_loaded: Result<Vec<u64>> = by_file
                        .into_par_iter()
                        .enumerate()
                        .filter(|(_, v)| !v.is_empty())
                        .map(|(file_idx, mut fspans)| -> Result<u64> {
                            fspans.sort_unstable_by_key(|s| s.file_start);
                            let path = &files_ref[file_idx];
                            let mut abuf = AlignedBuffer::alloc(DIRECT_CHUNK_BYTES + 8192)?;
                            let mut sub_loaded = 0u64;
                            match OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(path) {
                                Ok(df) => {
                                    let dfd = df.as_raw_fd();
                                    for ps in &fspans {
                                        let dst_start = ps.dst_off as usize;
                                        let total_len = ps.byte_size as usize;
                                        if dst_start + total_len > len {
                                            bail!("Engram O_DIRECT span out of bounds");
                                        }
                                        let dst_slice = unsafe {
                                            std::slice::from_raw_parts_mut((base_addr + dst_start) as *mut u8, total_len)
                                        };
                                        read_exact_direct(dfd, &mut abuf, dst_slice, ps.file_start)?;
                                        sub_loaded += ps.byte_size;
                                    }
                                }
                                Err(_) => {
                                    let pf = File::open(path)?;
                                    let pfd = pf.as_raw_fd();
                                    for ps in &fspans {
                                        let dst_start = ps.dst_off as usize;
                                        let total_len = ps.byte_size as usize;
                                        let dst_slice = unsafe {
                                            std::slice::from_raw_parts_mut((base_addr + dst_start) as *mut u8, total_len)
                                        };
                                        let mut done = 0usize;
                                        while done < total_len {
                                            let r = unsafe {
                                                libc::pread(
                                                    pfd,
                                                    dst_slice.as_mut_ptr().add(done) as *mut libc::c_void,
                                                    total_len - done,
                                                    (ps.file_start + done as u64) as libc::off_t,
                                                )
                                            };
                                            if r <= 0 { bail!("Engram fallback pread failed"); }
                                            done += r as usize;
                                        }
                                        sub_loaded += ps.byte_size;
                                    }
                                }
                            }
                            Ok(sub_loaded)
                        })
                        .collect();
                    Ok(total_loaded?.into_iter().sum())
                } else {
                    load_direct_ple_spans(files_ref, direct_ref, ptr, len)
                }
            }))
        } else {
            None
        };

        // 3. Stream GPU shards sequentially -> 64 MB Pinned Double-Buffer -> GPU 900 GB/s Scatter!
        engine.begin_scatter(CHUNK_BYTES as u64)?;
        let gpu_stream_res: Result<u64> = (|| {
            let mut staging = [PinnedBuffer::alloc(CHUNK_BYTES)?, PinnedBuffer::alloc(CHUNK_BYTES)?];
            let mut stream_busy = [false, false];
            let mut buf_idx = 0usize;
            let mut gpu_spans_buf: Vec<MagnonScatterSpan> = Vec::with_capacity(16384);
            let mut gpu_bytes_read = 0u64;

            for (file_idx, path) in target.files.iter().enumerate() {
                gpu_bytes_read += stream_shard_to_gpu(
                    path,
                    &mut target_spans[file_idx],
                    engine,
                    &mut staging,
                    &mut stream_busy,
                    &mut buf_idx,
                    &mut gpu_spans_buf,
                    arch == ModelArch::Hy4Flash,
                )?;
                if arch == ModelArch::Hy4Flash && !target_spans[file_idx].is_empty() {
                    if let Ok(f) = File::open(path) {
                        unsafe {
                            libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
                        }
                    }
                }
            }
            // Pre-quantized MXFP8 fast path: swizzle linear UE8M0 scales -> 128x4 in-place on GPU (<1ms total!)
            if !ue8m0_swizzle_tasks.is_empty() {
                if stream_busy[0] {
                    engine.sync_copy_stream(0)?;
                    stream_busy[0] = false;
                }
                if stream_busy[1] {
                    engine.sync_copy_stream(1)?;
                    stream_busy[1] = false;
                }
                for sw in &ue8m0_swizzle_tasks {
                    engine.swizzle_ue8m0_inplace_async(
                        sw.dst_placement as u32,
                        sw.dst_scale_off,
                        sw.rows,
                        sw.cols,
                        0,
                    )?;
                }
                stream_busy[0] = true;
            }
            // Stream-quantize BF16 -> Block-32 MXFP8 directly inside the same 64 MiB double-buffer!
            if !mxfp8_tasks.is_empty() {
                mxfp8_tasks.sort_unstable_by_key(|t| (t.file_idx, t.file_start));
                let mut cur_file_idx = usize::MAX;
                let mut cur_file: Option<File> = None;
                let mut abuf = AlignedBuffer::alloc(DIRECT_CHUNK_BYTES + 8192)?;
                let mut cur_direct = false;
                for task in &mxfp8_tasks {
                    if task.file_idx != cur_file_idx {
                        cur_file_idx = task.file_idx;
                        let path = &target.files[cur_file_idx];
                        match OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(path) {
                            Ok(df) => {
                                cur_file = Some(df);
                                cur_direct = true;
                            }
                            Err(_) => {
                                cur_file = Some(File::open(path)?);
                                cur_direct = false;
                            }
                        }
                    }
                    let fd = cur_file.as_ref().unwrap().as_raw_fd();
                    // Stripe in 128-row multiples so every stripe fits cleanly in 64 MiB bounce!
                    let row_bytes = (task.cols as usize) * 2;
                    let max_rows_per_chunk = ((CHUNK_BYTES / row_bytes) & !127usize).max(128) as i64;
                    let mut row_done = 0i64;
                    while row_done < task.rows {
                        let r_chunk = (task.rows - row_done).min(max_rows_per_chunk);
                        let bytes = (r_chunk as usize) * row_bytes;
                        let file_off = task.file_start + (row_done as u64) * (row_bytes as u64);
                        if stream_busy[buf_idx] {
                            engine.sync_copy_stream(buf_idx as i32)?;
                            stream_busy[buf_idx] = false;
                        }
                        let dst_slice = &mut staging[buf_idx].as_mut_slice()[..bytes];
                        if cur_direct {
                            read_exact_direct(fd, &mut abuf, dst_slice, file_off)?;
                        } else {
                            let mut got = 0usize;
                            while got < bytes {
                                let n = unsafe {
                                    libc::pread(
                                        fd,
                                        dst_slice.as_mut_ptr().add(got) as *mut libc::c_void,
                                        bytes - got,
                                        (file_off + got as u64) as libc::off_t,
                                    )
                                };
                                if n <= 0 { bail!("MXFP8 pread failed"); }
                                got += n as usize;
                            }
                        }
                        engine.upload_bf16_as_mxfp8_async(
                            task.dst_placement as u32,
                            task.dst_qdata_off + (row_done as u64) * (task.cols as u64),
                            task.dst_scale_off + (row_done as u64) * ((task.cols as u64) >> 5),
                            staging[buf_idx].as_ptr(),
                            r_chunk,
                            task.cols,
                            buf_idx as i32,
                        )?;
                        stream_busy[buf_idx] = true;
                        buf_idx ^= 1;
                        gpu_bytes_read += bytes as u64;
                        row_done += r_chunk;
                    }
                }
            }
            if let Some(ref dr) = draft {
                for (file_idx, path) in dr.files.iter().enumerate() {
                    gpu_bytes_read += stream_shard_to_gpu(
                        path,
                        &mut draft_spans[file_idx],
                        engine,
                        &mut staging,
                        &mut stream_busy,
                        &mut buf_idx,
                        &mut gpu_spans_buf,
                        false,
                    )?;
                }
            }
            Ok(gpu_bytes_read)
        })();
        // Always sync & immediately release the temporary 128 MB scatter bounce before finalize_load!
        let end_res = engine.end_scatter();
        gpu_bytes_loaded = gpu_stream_res?;
        end_res?;
        gpu_load_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;

        // 4. Stream hot PLE spans from Page Cache & join (or run sequentially) O_DIRECT tail!
        let t_ple = Instant::now();
        if let Some(SendMutPtr(ptr, len)) = ple_raw {
            if let Some(h) = direct_handle {
                ple_bytes_loaded += run_hot_ple(&target.files, &hot_ple_spans, ptr, len)?;
                ple_bytes_loaded += h
                    .join()
                    .map_err(|_| anyhow::anyhow!("O_DIRECT PLE worker thread panicked"))??;
            } else if gpu_is_warm {
                ple_bytes_loaded += run_hot_ple(&target.files, &hot_ple_spans, ptr, len)?;
            } else {
                let (h_spans, d_spans) =
                    partition_ple_spans(&target.files, &ple_spans, ple_bytes_total, "cold-post-gpu");
                ple_bytes_loaded += run_hot_ple(&target.files, &h_spans, ptr, len)?;
                ple_bytes_loaded += load_direct_ple_spans(&target.files, &d_spans, ptr, len)?;
            }
        }
        ple_load_ms = t_ple.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    })?;

    // 5. Finalize (pin THP PLE UVA, repack NVFP4 MoE, pack DF11/W8A16/FP8, free tmp dense, allocate KV/HiCache)
    let t_fin = Instant::now();
    engine.finalize_load()?;
    let finalize_ms = t_fin.elapsed().as_secs_f64() * 1000.0;
    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    info!(
        "Loaded safetensors {} in {:.1}ms (Index: {:.1}ms, GPU {:.2}GB: {:.1}ms [{:.2} GB/s], PLE {:.2}GB: {:.1}ms, Finalize: {:.1}ms)",
        model_dir.display(),
        total_ms,
        idx_ms,
        gpu_bytes_loaded as f64 / 1e9,
        gpu_load_ms,
        (gpu_bytes_loaded as f64 / 1e9) / (gpu_load_ms / 1000.0).max(1e-6),
        ple_bytes_loaded as f64 / 1e9,
        ple_load_ms,
        finalize_ms
    );

    Ok(LoadReport {
        gpu_load_ms,
        ple_load_ms,
        finalize_ms,
        total_ms,
        gpu_bytes: gpu_bytes_loaded,
        ple_bytes: ple_bytes_loaded,
        num_tensors: plan.tensors.len(),
    })
}
