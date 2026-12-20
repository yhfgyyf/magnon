#pragma once
// Magnon Model IR — Zero-Allocation Tensor Views & Weight Descriptors

#include "magnon/pack_format.hpp"
#include <cstdint>
#include <string>

namespace magnon::ir {

struct TensorView {
    void*       ptr = nullptr;
    MagnonDType dtype = MagnonDType::BF16;
    MagnonPlacement placement = MagnonPlacement::GPU_TARGET;
    uint32_t    ndim = 0;
    int64_t     shape[4] = {0, 0, 0, 0};
    uint64_t    byte_size = 0;

    bool valid() const { return ptr != nullptr && byte_size > 0; }

    template <typename T>
    T* as() const { return reinterpret_cast<T*>(ptr); }

    int64_t numel() const {
        if (ndim == 0) return ptr ? 1 : 0;
        int64_t n = 1;
        for (uint32_t i = 0; i < ndim; ++i) n *= shape[i];
        return n;
    }
};

// Unified linear weight view supporting both raw BF16 and 100% Bit-Exact DF11 compressed blobs
struct LinearWeight {
    TensorView raw_bf16;            // valid when df11_mode == OFF or for uncompressed small layers
    TensorView df11_blob;           // valid when df11_mode != OFF (LUT12 or HUFF)
    void*      df11_lut12 = nullptr;// optional runtime-packed SM89 Df11Lut12Weight* (100% bit-exact!)
    void*      w8a16_fp8  = nullptr;// optional runtime-packed SM89 W8A16Fp8Weight* (exact BF16 acts x FP8 wts!)
    void*      fp8_b128   = nullptr;// optional runtime-packed SM89 Fp8B128Weight* (Block-128 E4M3, 660 TF!)
    const uint8_t* fp8_qweight = nullptr; // optional per-channel E4M3 weight for 660 TF prefill (M >= 256)
    const float*   fp8_w_scale = nullptr; // optional [out_features] FP32 per-channel scale
    int64_t    out_features = 0;
    int64_t    in_features  = 0;

    bool is_df11() const { return df11_blob.valid(); }
};

// Stacked 256-expert NVFP4 block-16 MoE weights for one layer
struct Nvfp4MoeWeights {
    // Stacked [256, 1024, 1024] uint8 (gate+up fused) & [256, 2048, 256] uint8 (down)
    void*    w13_qdata       = nullptr; // [256, 1024, 1024] u8 (2x FP4)
    void*    w13_scale       = nullptr; // [256, 1024, 128]  fp8_e4m3
    float*   w13_scale2      = nullptr; // [256, 2]          fp32 (gate_s2, up_s2)
    float*   w13_input_scale = nullptr; // [256, 2]          fp32
    void*    w2_qdata        = nullptr; // [256, 2048, 256]  u8
    void*    w2_scale        = nullptr; // [256, 2048, 32]   fp8_e4m3
    float*   w2_scale2       = nullptr; // [256]             fp32
    float*   w2_input_scale  = nullptr; // [256]             fp32
};

// Per-channel FP8 linear weight (DFlash2-FP8 draft layers)
struct Fp8PcLinearWeight {
    void*    qweight = nullptr; // [N, K] fp8_e4m3
    float*   scale   = nullptr; // [N]    fp32
    int64_t  out_features = 0;
    int64_t  in_features  = 0;
};

} // namespace magnon::ir
