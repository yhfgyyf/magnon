//! Ultra-fast `.magnon` pre-packed loader using multi-threaded parallel `pread` + double-buffered
//! Pinned DMA overlapped with THP-backed parallel PLE ingestion.
//! Streams contiguous GPU_TARGET / GPU_DRAFT / GPU_VISION arenas directly from SSD/PageCache into GPU
//! with ZERO per-tensor copies, ZERO Python, ZERO repacking.

use crate::format::*;
use anyhow::{Context, Result, bail};
use magnon_ffi::{EngineHandle, PinnedBuffer};
use rayon::prelude::*;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::time::Instant;
use tracing::info;

const CHUNK_BYTES: usize = 64 * 1024 * 1024; // 64 MB per DMA chunk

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
    vec.iter().all(|&b| (b & 1) != 0)
}

fn read_exact_adaptive(
    fd: i32,
    map_base: *const u8,
    file_len: u64,
    buf: &mut [u8],
    file_offset: u64,
) -> Result<()> {
    // If 100% resident in Linux page cache -> 8-thread parallel pread (~20 GB/s)!
    // If ANY page is on SATA SSD -> single sequential pread (~540 MB/s, ZERO random seek thrashing)!
    if chunk_is_in_page_cache(map_base, file_len, file_offset, buf.len()) {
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

    // Advise kernel for aggressive sequential readahead
    unsafe {
        libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_SEQUENTIAL);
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

    // 3. Allocate exact static GPU & Host arenas upfront (1 cudaMalloc per arena!)
    let host_ple_bytes = if ple_mode == PleLoadMode::Skip {
        0
    } else {
        header.host_ple_bytes
    };
    engine.begin_load(
        header.gpu_target_bytes,
        header.gpu_draft_bytes,
        header.gpu_vision_bytes,
        host_ple_bytes,
    )?;

    // Register all tensor descriptors into engine metadata table (microseconds, zero GPU sync)
    let mut placement_ranges: [(u64, u64); 3] = [(u64::MAX, 0); 3];
    for e in &entries {
        let pl = e.placement;
        let ndim = (e.ndim as usize).min(4);
        let sh_copy = e.shape;
        engine.register_tensor(
            e.name_str(),
            e.dtype,
            pl,
            &sh_copy[..ndim],
            e.arena_offset,
            e.byte_size,
        )?;
        if (pl as usize) < 3 {
            let r = &mut placement_ranges[pl as usize];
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
        while off < total {
            let chunk = ((total - off) as usize).min(CHUNK_BYTES);
            if stream_busy[buf_idx] {
                engine.sync_copy_stream(buf_idx as i32)?;
                stream_busy[buf_idx] = false;
            }
            read_exact_adaptive(
                fd,
                mag_map,
                mag_file_len,
                &mut staging[buf_idx].as_mut_slice()[..chunk],
                f_start + off,
            )?;
            engine.upload_blob_async(
                pl as u32,
                off,
                staging[buf_idx].as_ptr(),
                chunk as u64,
                buf_idx as i32,
            )?;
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
                libc::posix_fadvise(pfd, 0, 0, libc::POSIX_FADV_SEQUENTIAL);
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
