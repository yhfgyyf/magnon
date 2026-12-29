//! L3 NVMe Cold Prefix & Paused-Session Store (S5).
//!
//! Uses 4 KiB-aligned `O_DIRECT` parallel `pwrite`/`pread` I/O (with automatic buffered fallback
//! on filesystems without `O_DIRECT`, e.g. tmpfs) so NVMe cold offload & resume runs near raw
//! PCIe Gen4/Gen5 SSD bandwidth (~6 GB/s) without polluting Linux host page cache.

use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::ffi::CString;
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use tracing::{info, warn};

pub const NVME_ALIGN: usize = 4096;
pub const NVME_HEADER_BYTES: usize = 4096;
const NVME_MAGIC: [u8; 8] = *b"MGKV0001";
const NVME_VERSION: u32 = 1;
const PARALLEL_STRIPE_BYTES: usize = 4 * 1024 * 1024; // 4 MiB aligned parallel stripes

#[inline]
pub fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

/// 4 KiB-aligned RAII host buffer suitable for `O_DIRECT` Linux I/O with zero extra copies.
pub struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let alloc_len = align_up(bytes.max(NVME_ALIGN), NVME_ALIGN);
        let mut raw: *mut libc::c_void = ptr::null_mut();
        let rc = unsafe { libc::posix_memalign(&mut raw, NVME_ALIGN, alloc_len) };
        if rc != 0 || raw.is_null() {
            bail!("posix_memalign({alloc_len}) failed with rc={rc}");
        }
        Ok(Self {
            ptr: raw as *mut u8,
            len: alloc_len,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { libc::free(self.ptr as *mut libc::c_void) };
            self.ptr = ptr::null_mut();
        }
    }
}

#[derive(Debug, Clone)]
pub struct NvmeCacheConfig {
    pub dir: PathBuf,
    pub quota_bytes: u64,
    pub model_fingerprint: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct NvmeSegmentInfo {
    pub seg_id: u64,
    pub num_pages: usize,
    pub bytes_per_page: u64,
    pub state_bytes: usize,
    pub disk_bytes: u64,
}

struct SegmentEntry {
    path: PathBuf,
    info: NvmeSegmentInfo,
}

fn encode_header(
    hdr: &mut [u8],
    model_fingerprint: u64,
    num_pages: u32,
    bytes_per_page: u64,
    state_bytes: u64,
    payload_bytes: u64,
) {
    debug_assert!(hdr.len() >= NVME_HEADER_BYTES);
    hdr[..NVME_HEADER_BYTES].fill(0);
    hdr[0..8].copy_from_slice(&NVME_MAGIC);
    hdr[8..12].copy_from_slice(&NVME_VERSION.to_le_bytes());
    hdr[16..24].copy_from_slice(&model_fingerprint.to_le_bytes());
    hdr[24..28].copy_from_slice(&num_pages.to_le_bytes());
    hdr[32..40].copy_from_slice(&bytes_per_page.to_le_bytes());
    hdr[40..48].copy_from_slice(&state_bytes.to_le_bytes());
    hdr[48..56].copy_from_slice(&payload_bytes.to_le_bytes());
}

fn decode_header(hdr: &[u8], expected_fp: u64) -> Result<(u32, u64, u64, u64)> {
    if hdr.len() < NVME_HEADER_BYTES {
        bail!("NVMe segment header truncated");
    }
    if hdr[0..8] != NVME_MAGIC {
        bail!("NVMe segment bad magic");
    }
    let ver = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
    if ver != NVME_VERSION {
        bail!("NVMe segment unsupported version {ver}");
    }
    let fp = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
    if fp != expected_fp {
        bail!("NVMe segment model fingerprint mismatch ({fp:#x} != {expected_fp:#x})");
    }
    let num_pages = u32::from_le_bytes(hdr[24..28].try_into().unwrap());
    let bpp = u64::from_le_bytes(hdr[32..40].try_into().unwrap());
    let st_b = u64::from_le_bytes(hdr[40..48].try_into().unwrap());
    let pay_b = u64::from_le_bytes(hdr[48..56].try_into().unwrap());
    Ok((num_pages, bpp, st_b, pay_b))
}

fn open_direct_or_buffered(path: &Path, write: bool) -> Result<(libc::c_int, bool)> {
    let cpath = CString::new(path.as_os_str().as_bytes())
        .with_context(|| format!("invalid path {:?}", path))?;
    let base_flags = if write {
        libc::O_CREAT | libc::O_TRUNC | libc::O_WRONLY
    } else {
        libc::O_RDONLY
    };
    let mode = 0o600 as libc::mode_t;
    let fd = unsafe { libc::open(cpath.as_ptr(), base_flags | libc::O_DIRECT, mode) };
    if fd >= 0 {
        return Ok((fd, true));
    }
    let fd2 = unsafe { libc::open(cpath.as_ptr(), base_flags, mode) };
    if fd2 < 0 {
        let err = std::io::Error::last_os_error();
        bail!("open({:?}) failed: {err}", path);
    }
    Ok((fd2, false))
}

fn pwrite_all_fd(fd: libc::c_int, buf: &[u8], offset: u64) -> Result<()> {
    let mut done = 0usize;
    while done < buf.len() {
        let n = unsafe {
            libc::pwrite(
                fd,
                buf.as_ptr().add(done) as *const libc::c_void,
                buf.len() - done,
                (offset + done as u64) as libc::off_t,
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            bail!("pwrite failed at offset {}: {err}", offset + done as u64);
        }
        if n == 0 {
            bail!("pwrite returned 0 bytes at offset {}", offset + done as u64);
        }
        done += n as usize;
    }
    Ok(())
}

fn pread_all_fd(fd: libc::c_int, buf: &mut [u8], offset: u64) -> Result<()> {
    let mut done = 0usize;
    while done < buf.len() {
        let n = unsafe {
            libc::pread(
                fd,
                buf.as_mut_ptr().add(done) as *mut libc::c_void,
                buf.len() - done,
                (offset + done as u64) as libc::off_t,
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            bail!("pread failed at offset {}: {err}", offset + done as u64);
        }
        if n == 0 {
            bail!("unexpected EOF in pread at offset {}", offset + done as u64);
        }
        done += n as usize;
    }
    Ok(())
}

/// Manages L3 NVMe cold segments under `<dir>/pid_<pid>/seg_<id>.mgkv` with strict quota accounting
/// and automatic cleanup on `flush_all()` / `Drop`.
pub struct NvmeKvStore {
    session_dir: PathBuf,
    quota_bytes: u64,
    model_fingerprint: u64,
    next_seg_id: u64,
    bytes_used: u64,
    segments: FxHashMap<u64, SegmentEntry>,
    pub offloads_total: AtomicU64,
    pub restores_total: AtomicU64,
    pub write_bytes_total: AtomicU64,
    pub read_bytes_total: AtomicU64,
}

impl NvmeKvStore {
    pub fn new(cfg: NvmeCacheConfig) -> Result<Self> {
        if cfg.quota_bytes < 64 * 1024 * 1024 {
            bail!("NVMe KV cache quota must be >= 64 MiB");
        }
        let pid = std::process::id();
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let session_dir = cfg.dir.join(format!("magnon_l3_{pid}_{ts}"));
        fs::create_dir_all(&session_dir)
            .with_context(|| format!("failed to create NVMe KV cache dir {:?}", session_dir))?;
        info!(
            "L3 NVMe KV Store initialized at {} (quota={:.2} GiB, O_DIRECT parallel stripes)",
            session_dir.display(),
            cfg.quota_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        Ok(Self {
            session_dir,
            quota_bytes: cfg.quota_bytes,
            model_fingerprint: cfg.model_fingerprint,
            next_seg_id: 1,
            bytes_used: 0,
            segments: FxHashMap::default(),
            offloads_total: AtomicU64::new(0),
            restores_total: AtomicU64::new(0),
            write_bytes_total: AtomicU64::new(0),
            read_bytes_total: AtomicU64::new(0),
        })
    }

    #[inline]
    pub fn quota_bytes(&self) -> u64 {
        self.quota_bytes
    }

    #[inline]
    pub fn bytes_used(&self) -> u64 {
        self.bytes_used
    }

    #[inline]
    pub fn can_fit(&self, need_disk_bytes: u64) -> bool {
        self.bytes_used.saturating_add(need_disk_bytes) <= self.quota_bytes
    }

    #[inline]
    pub fn segment_disk_bytes(num_pages: usize, bytes_per_page: u64, state_bytes: usize) -> u64 {
        let payload = (num_pages as u64)
            .saturating_mul(bytes_per_page)
            .saturating_add(state_bytes as u64);
        align_up(NVME_HEADER_BYTES + payload as usize, NVME_ALIGN) as u64
    }

    /// Write a pre-populated `AlignedBuf` whose payload starts at byte offset `NVME_HEADER_BYTES` (4096):
    ///   - `[4096 .. 4096 + num_pages * bytes_per_page)`: serialized logical pages
    ///   - `[4096 + pages_bytes .. 4096 + pages_bytes + state_bytes)`: optional state snapshot
    pub fn write_aligned_segment(
        &mut self,
        buf: &mut AlignedBuf,
        num_pages: usize,
        bytes_per_page: u64,
        state_bytes: usize,
    ) -> Result<NvmeSegmentInfo> {
        let pages_bytes = (num_pages as u64).saturating_mul(bytes_per_page);
        let payload_bytes = pages_bytes.saturating_add(state_bytes as u64);
        let disk_bytes = align_up(NVME_HEADER_BYTES + payload_bytes as usize, NVME_ALIGN) as u64;
        if buf.len() < disk_bytes as usize {
            bail!(
                "AlignedBuf too small: {} < required {disk_bytes}",
                buf.len()
            );
        }
        if !self.can_fit(disk_bytes) {
            bail!(
                "NVMe quota exceeded: used={} + need={disk_bytes} > quota={}",
                self.bytes_used,
                self.quota_bytes
            );
        }

        let slice = &mut buf.as_mut_slice()[..disk_bytes as usize];
        encode_header(
            slice,
            self.model_fingerprint,
            num_pages as u32,
            bytes_per_page,
            state_bytes as u64,
            payload_bytes,
        );
        // Zero-pad tail bytes inside last 4 KiB sector
        let data_end = NVME_HEADER_BYTES + payload_bytes as usize;
        if data_end < slice.len() {
            slice[data_end..].fill(0);
        }

        let seg_id = self.next_seg_id;
        self.next_seg_id += 1;
        let path = self.session_dir.join(format!("seg_{seg_id:08}.mgkv"));
        let (fd, _direct) = open_direct_or_buffered(&path, true)?;

        let write_res = if slice.len() >= 2 * PARALLEL_STRIPE_BYTES {
            slice
                .par_chunks(PARALLEL_STRIPE_BYTES)
                .enumerate()
                .try_for_each(|(idx, chunk)| {
                    let off = (idx * PARALLEL_STRIPE_BYTES) as u64;
                    pwrite_all_fd(fd, chunk, off)
                })
        } else {
            pwrite_all_fd(fd, slice, 0)
        };
        unsafe { libc::close(fd) };

        if let Err(e) = write_res {
            let _ = fs::remove_file(&path);
            return Err(e);
        }

        let info = NvmeSegmentInfo {
            seg_id,
            num_pages,
            bytes_per_page,
            state_bytes,
            disk_bytes,
        };
        self.bytes_used = self.bytes_used.saturating_add(disk_bytes);
        self.segments.insert(seg_id, SegmentEntry { path, info });
        self.offloads_total.fetch_add(1, Ordering::Relaxed);
        self.write_bytes_total.fetch_add(disk_bytes, Ordering::Relaxed);
        Ok(info)
    }

    /// Read segment `seg_id` back into a 4 KiB-aligned buffer and validate header & fingerprint.
    pub fn read_segment(&self, seg_id: u64) -> Result<(AlignedBuf, NvmeSegmentInfo)> {
        let Some(entry) = self.segments.get(&seg_id) else {
            bail!("NVMe segment {seg_id} not found");
        };
        let disk_bytes = entry.info.disk_bytes as usize;
        let mut buf = AlignedBuf::alloc(disk_bytes)?;
        let (fd, _direct) = open_direct_or_buffered(&entry.path, false)?;
        let slice = &mut buf.as_mut_slice()[..disk_bytes];
        let read_res = if slice.len() >= 2 * PARALLEL_STRIPE_BYTES {
            slice
                .par_chunks_mut(PARALLEL_STRIPE_BYTES)
                .enumerate()
                .try_for_each(|(idx, chunk)| {
                    let off = (idx * PARALLEL_STRIPE_BYTES) as u64;
                    pread_all_fd(fd, chunk, off)
                })
        } else {
            pread_all_fd(fd, slice, 0)
        };
        unsafe { libc::close(fd) };
        read_res?;

        let (np, bpp, st_b, _pay_b) = decode_header(slice, self.model_fingerprint)?;
        if np as usize != entry.info.num_pages
            || bpp != entry.info.bytes_per_page
            || st_b as usize != entry.info.state_bytes
        {
            bail!("NVMe segment {seg_id} metadata mismatch on disk");
        }
        self.restores_total.fetch_add(1, Ordering::Relaxed);
        self.read_bytes_total
            .fetch_add(disk_bytes as u64, Ordering::Relaxed);
        Ok((buf, entry.info))
    }

    /// Delete one NVMe segment and reclaim its quota immediately.
    pub fn delete_segment(&mut self, seg_id: u64) -> u64 {
        if let Some(entry) = self.segments.remove(&seg_id) {
            if let Err(e) = fs::remove_file(&entry.path) {
                warn!("failed to remove NVMe segment {:?}: {e}", entry.path);
            }
            self.bytes_used = self.bytes_used.saturating_sub(entry.info.disk_bytes);
            entry.info.disk_bytes
        } else {
            0
        }
    }

    /// Remove all tracked NVMe segments and reset quota usage to 0.
    pub fn flush_all(&mut self) -> usize {
        let count = self.segments.len();
        for (_, entry) in self.segments.drain() {
            let _ = fs::remove_file(&entry.path);
        }
        self.bytes_used = 0;
        count
    }
}

impl Drop for NvmeKvStore {
    fn drop(&mut self) {
        self.flush_all();
        let _ = fs::remove_dir(&self.session_dir);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvme_store_roundtrip_and_cleanup() {
        let tmp = std::env::temp_dir().join(format!("magnon_nvme_test_{}", std::process::id()));
        let mut store = NvmeKvStore::new(NvmeCacheConfig {
            dir: tmp.clone(),
            quota_bytes: 128 * 1024 * 1024,
            model_fingerprint: 0xDEAD_BEEF_1234_5678,
        })
        .expect("init store");

        let bpp = 8192u64;
        let np = 64usize;
        let st_b = 12345usize;
        let disk_b = NvmeKvStore::segment_disk_bytes(np, bpp, st_b);
        let mut buf = AlignedBuf::alloc(disk_b as usize).unwrap();
        let pages_len = np * (bpp as usize);
        for (i, b) in buf.as_mut_slice()[NVME_HEADER_BYTES..NVME_HEADER_BYTES + pages_len]
            .iter_mut()
            .enumerate()
        {
            *b = ((i * 37 + 13) & 0xFF) as u8;
        }
        for (i, b) in buf.as_mut_slice()
            [NVME_HEADER_BYTES + pages_len..NVME_HEADER_BYTES + pages_len + st_b]
            .iter_mut()
            .enumerate()
        {
            *b = ((i * 19 + 7) & 0xFF) as u8;
        }

        let info = store.write_aligned_segment(&mut buf, np, bpp, st_b).unwrap();
        assert_eq!(store.bytes_used(), info.disk_bytes);

        let (rbuf, rinfo) = store.read_segment(info.seg_id).unwrap();
        assert_eq!(rinfo.num_pages, np);
        assert_eq!(rinfo.state_bytes, st_b);
        assert_eq!(
            &rbuf.as_slice()[NVME_HEADER_BYTES..NVME_HEADER_BYTES + pages_len + st_b],
            &buf.as_slice()[NVME_HEADER_BYTES..NVME_HEADER_BYTES + pages_len + st_b]
        );

        let freed = store.delete_segment(info.seg_id);
        assert_eq!(freed, info.disk_bytes);
        assert_eq!(store.bytes_used(), 0);
        drop(store);
        let _ = fs::remove_dir_all(&tmp);
    }
}
