#pragma once
// Magnon Native Pre-Packed Binary Format (.magnon v1)
// Shared exact C ABI layout between Rust `magnon-loader` and C++/CUDA `magnon_engine`.
// All data payloads are 4096-byte aligned for O_DIRECT + io_uring zero-copy DMA.

#include <cstdint>

namespace magnon {

static constexpr uint8_t  MAGNON_PACK_MAGIC[8] = {'M','A','G','N','O','N','P','1'};
static constexpr uint32_t MAGNON_PACK_VERSION  = 1;
static constexpr uint64_t MAGNON_PAGE_ALIGN    = 4096;

enum class MagnonDType : uint32_t {
    BF16         = 0,
    FP16         = 1,
    FP32         = 2,
    FP8_E4M3     = 3,
    U8_NVFP4X2   = 4,   // 2x FP4 E2M1 packed per uint8
    I64          = 5,
    I32          = 6,
    UE8M0        = 7,   // OCP MXFP8 block-32 UE8M0 exponent scale byte
    DF11_HUFF    = 10,  // 100% Bit-Exact BF16: raw (sign|mant8) + 32-lane canonical Huffman exp stream
    DF11_LUT12   = 11,  // 100% Bit-Exact BF16: raw (sign|mant8) + 4-bit exp LUT + sparse escape
    W4_CS_G32    = 12,  // FWHT-2048 + Group-32 symmetric INT4 + Cauchy-Schwarz error norms
};

enum class MagnonPlacement : uint32_t {
    GPU_TARGET     = 0,
    GPU_DRAFT      = 1,
    GPU_VISION     = 2,
    HOST_PINNED    = 3,   // PLE 20.48GB table on 48GB GPU (or GPU_TARGET on 96GB GPU)
    GPU_TARGET_TMP = 4,   // Temporary BF16 dense weights freed right after DF11/W8A16/FP8-PC packing
};

#pragma pack(push, 1)
struct MagnonPackHeader {
    uint8_t  magic[8];          // "MAGNONP1"
    uint32_t version;           // 1
    uint32_t flags;             // bit0: has_df11, bit1: has_w4_cs_lmhead, bit2: has_draft, bit3: has_vision, bit4: separate_ple_file
    uint64_t num_entries;       // number of MagnonTensorEntry records
    uint64_t dir_offset;        // byte offset of MagnonTensorEntry[num_entries] (4096-aligned)
    uint64_t data_offset;       // byte offset of start of tensor payload region (4096-aligned)
    uint64_t total_file_bytes;  // total size of this .magnon file
    uint64_t gpu_target_bytes;  // exact GPU arena bytes required for target weights
    uint64_t gpu_draft_bytes;   // exact GPU arena bytes required for draft weights
    uint64_t gpu_vision_bytes;  // exact GPU arena bytes required for vision weights
    uint64_t host_ple_bytes;    // exact host pinned bytes required for PLE table
    uint32_t header_crc32;      // CRC32 over header (with this field = 0) + directory
    uint32_t reserved0;
    uint8_t  model_id[64];      // e.g. "Qwen4-35B-A3B-NVFP4+DFlash2-FP8"
    uint8_t  reserved1[3944];   // pad total header to exactly 4096 bytes
};
static_assert(sizeof(MagnonPackHeader) == 4096, "MagnonPackHeader must be 4096 bytes");

struct MagnonTensorEntry {
    char     name[176];         // null-terminated canonical tensor name
    uint32_t dtype;             // MagnonDType
    uint32_t placement;         // MagnonPlacement
    uint32_t ndim;              // 0..4
    uint32_t flags;             // tensor-specific flags
    int64_t  shape[4];          // logical tensor shape
    uint64_t file_offset;       // 4096-aligned offset in .magnon (or .magnon.ple if separate)
    uint64_t byte_size;         // exact payload size in bytes
    uint64_t arena_offset;      // pre-computed 256-byte aligned offset inside target GPU/Host arena!
    uint32_t crc32;             // optional payload CRC32 (0 = unchecked)
    uint32_t reserved;
};
static_assert(sizeof(MagnonTensorEntry) == 256, "MagnonTensorEntry must be 256 bytes");
#pragma pack(pop)

} // namespace magnon
