//! Exact `#[repr(C, packed)]` mirror of `engine/include/magnon/pack_format.hpp`.

pub const MAGNON_PACK_MAGIC: [u8; 8] = *b"MAGNONP1";
pub const MAGNON_PACK_VERSION: u32 = 1;
pub const MAGNON_PAGE_ALIGN: u64 = 4096;
pub const MAGNON_ARENA_ALIGN: u64 = 256;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MagnonDType {
    Bf16 = 0,
    Fp16 = 1,
    Fp32 = 2,
    Fp8E4m3 = 3,
    U8Nvfp4x2 = 4,
    I64 = 5,
    I32 = 6,
    Ue8m0 = 7,
    Df11Huff = 10,
    Df11Lut12 = 11,
    W4CsG32 = 12,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MagnonPlacement {
    GpuTarget = 0,
    GpuDraft = 1,
    GpuVision = 2,
    HostPinned = 3,
    GpuTargetTmp = 4,
}

pub const FLAG_HAS_DF11: u32 = 1 << 0;
pub const FLAG_HAS_W4_CS_LMHEAD: u32 = 1 << 1;
pub const FLAG_HAS_DRAFT: u32 = 1 << 2;
pub const FLAG_HAS_VISION: u32 = 1 << 3;
pub const FLAG_SEPARATE_PLE_FILE: u32 = 1 << 4;

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct MagnonPackHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub num_entries: u64,
    pub dir_offset: u64,
    pub data_offset: u64,
    pub total_file_bytes: u64,
    pub gpu_target_bytes: u64,
    pub gpu_draft_bytes: u64,
    pub gpu_vision_bytes: u64,
    pub host_ple_bytes: u64,
    pub header_crc32: u32,
    pub reserved0: u32,
    pub model_id: [u8; 64],
    pub reserved1: [u8; 3944],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct MagnonTensorEntry {
    pub name: [u8; 176],
    pub dtype: u32,
    pub placement: u32,
    pub ndim: u32,
    pub flags: u32,
    pub shape: [i64; 4],
    pub file_offset: u64,
    pub byte_size: u64,
    pub arena_offset: u64,
    pub crc32: u32,
    pub reserved: u32,
}

const _: () = assert!(std::mem::size_of::<MagnonPackHeader>() == 4096);
const _: () = assert!(std::mem::size_of::<MagnonTensorEntry>() == 256);

pub fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) & !(a - 1)
}

impl MagnonTensorEntry {
    pub fn new(
        name: &str,
        dtype: MagnonDType,
        placement: MagnonPlacement,
        shape: &[i64],
        file_offset: u64,
        byte_size: u64,
        arena_offset: u64,
    ) -> Self {
        let mut name_buf = [0u8; 176];
        let nb = name.as_bytes();
        let copy_len = nb.len().min(175);
        name_buf[..copy_len].copy_from_slice(&nb[..copy_len]);
        let mut sh = [0i64; 4];
        for (i, &d) in shape.iter().take(4).enumerate() {
            sh[i] = d;
        }
        Self {
            name: name_buf,
            dtype: dtype as u32,
            placement: placement as u32,
            ndim: shape.len() as u32,
            flags: 0,
            shape: sh,
            file_offset,
            byte_size,
            arena_offset,
            crc32: 0,
            reserved: 0,
        }
    }

    pub fn name_str(&self) -> &str {
        let len = self.name.iter().position(|&b| b == 0).unwrap_or(self.name.len());
        std::str::from_utf8(&self.name[..len]).unwrap_or("")
    }
}

pub fn as_bytes<T: Copy>(v: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts((v as *const T) as *const u8, std::mem::size_of::<T>()) }
}

pub fn from_bytes<T: Copy>(b: &[u8]) -> T {
    assert!(b.len() >= std::mem::size_of::<T>());
    unsafe { std::ptr::read_unaligned(b.as_ptr() as *const T) }
}
