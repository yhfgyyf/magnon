#pragma once
// Magnon HAL — Device Capabilities & Architecture Identity

#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <stdexcept>
#include <cstdio>

#define MAGNON_CUDA_CHECK(expr)                                                \
    do {                                                                       \
        cudaError_t _err = (expr);                                             \
        if (_err != cudaSuccess) {                                             \
            char _buf[512];                                                    \
            std::snprintf(_buf, sizeof(_buf), "CUDA error %d (%s) at %s:%d",   \
                          int(_err), cudaGetErrorString(_err), __FILE__, __LINE__); \
            throw std::runtime_error(_buf);                                    \
        }                                                                      \
    } while (0)

namespace magnon::hal {

enum class ArchId : uint32_t {
    UNKNOWN     = 0,
    CUDA_SM89   = 89,   // Ada Lovelace: RTX 4090 / L40S
    CUDA_SM90   = 90,   // Hopper: H100 / H20
    CUDA_SM100  = 100,  // Blackwell DC: B200 / B300
    CUDA_SM120  = 120,  // Blackwell Workstation: RTX PRO 6000 / RTX 5090
};

struct DeviceCaps {
    int device_id = 0;
    std::string name;
    int sm_major = 0;
    int sm_minor = 0;
    ArchId arch = ArchId::UNKNOWN;
    int sm_count = 0;
    int l2_bytes = 0;
    int max_smem_optin = 0;
    uint64_t total_vram = 0;
    uint64_t free_vram = 0;
    bool supports_fp4_tc = false;
    bool supports_conditional_graph = false;

    static DeviceCaps probe(int dev_id) {
        DeviceCaps c{};
        c.device_id = dev_id;
        MAGNON_CUDA_CHECK(cudaSetDevice(dev_id));
        cudaDeviceProp prop{};
        MAGNON_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev_id));
        size_t free_b = 0, total_b = 0;
        MAGNON_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));

        c.name = prop.name;
        c.sm_major = prop.major;
        c.sm_minor = prop.minor;
        c.sm_count = prop.multiProcessorCount;
        c.l2_bytes = prop.l2CacheSize;
        c.max_smem_optin = prop.sharedMemPerBlockOptin;
        c.total_vram = total_b;
        c.free_vram = free_b;

        int sm = prop.major * 10 + prop.minor;
        if (sm == 89) c.arch = ArchId::CUDA_SM89;
        else if (sm == 90) c.arch = ArchId::CUDA_SM90;
        else if (sm == 100 || sm == 103) c.arch = ArchId::CUDA_SM100;
        else if (sm == 120) c.arch = ArchId::CUDA_SM120;
        else c.arch = ArchId::UNKNOWN;

        c.supports_fp4_tc = (sm >= 100);
        // CUDA 12.4+ driver supports cudaGraphConditionalHandle on SM70+
        int driver_ver = 0;
        cudaDriverGetVersion(&driver_ver);
        c.supports_conditional_graph = (driver_ver >= 12040);
        return c;
    }
};

} // namespace magnon::hal
