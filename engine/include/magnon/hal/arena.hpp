#pragma once
// Magnon HAL — Deterministic Zero-Fragmentation Static Arenas (GPU + Pinned Host)
// Zero runtime cudaMalloc/cudaFree on the serving hot path.

#include "magnon/hal/device.hpp"
#include <cuda_runtime.h>
#include <sys/mman.h>
#include <cstdint>
#include <cstddef>
#include <stdexcept>

namespace magnon::hal {

inline constexpr uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) & ~(a - 1);
}

class StaticGpuArena {
public:
    StaticGpuArena() = default;
    ~StaticGpuArena() { release(); }

    StaticGpuArena(const StaticGpuArena&) = delete;
    StaticGpuArena& operator=(const StaticGpuArena&) = delete;

    StaticGpuArena(StaticGpuArena&& o) noexcept
        : base_(o.base_), capacity_(o.capacity_), offset_(o.offset_) {
        o.base_ = nullptr; o.capacity_ = 0; o.offset_ = 0;
    }
    StaticGpuArena& operator=(StaticGpuArena&& o) noexcept {
        if (this != &o) {
            release();
            base_ = o.base_; capacity_ = o.capacity_; offset_ = o.offset_;
            o.base_ = nullptr; o.capacity_ = 0; o.offset_ = 0;
        }
        return *this;
    }

    void reserve(uint64_t bytes) {
        release();
        if (bytes == 0) return;
        uint64_t aligned = align_up(bytes, 4096);
        MAGNON_CUDA_CHECK(cudaMalloc(&base_, aligned));
        capacity_ = aligned;
        offset_ = 0;
    }

    void release() {
        if (base_) {
            cudaFree(base_);
            base_ = nullptr;
        }
        capacity_ = 0;
        offset_ = 0;
    }

    void* alloc(uint64_t bytes, uint64_t alignment = 256) {
        uint64_t off = align_up(offset_, alignment);
        if (off + bytes > capacity_) {
            throw std::runtime_error("StaticGpuArena OOM");
        }
        offset_ = off + bytes;
        return static_cast<uint8_t*>(base_) + off;
    }

    void* at(uint64_t byte_offset) const {
        if (!base_ || byte_offset > capacity_) {
            throw std::runtime_error("StaticGpuArena offset out of range");
        }
        return static_cast<uint8_t*>(base_) + byte_offset;
    }

    void reset_bump() { offset_ = 0; }
    void* base() const { return base_; }
    uint64_t capacity() const { return capacity_; }
    uint64_t used() const { return offset_; }

private:
    void*    base_     = nullptr;
    uint64_t capacity_ = 0;
    uint64_t offset_   = 0;
};

class StaticPinnedArena {
public:
    StaticPinnedArena() = default;
    ~StaticPinnedArena() { release(); }

    StaticPinnedArena(const StaticPinnedArena&) = delete;
    StaticPinnedArena& operator=(const StaticPinnedArena&) = delete;

    void reserve(uint64_t bytes, bool mapped_uva = true) {
        release();
        if (bytes == 0) return;
        uint64_t aligned = align_up(bytes, 4096);
        unsigned flags = mapped_uva ? (cudaHostAllocMapped | cudaHostAllocPortable)
                                    : cudaHostAllocDefault;
        MAGNON_CUDA_CHECK(cudaHostAlloc(&base_, aligned, flags));
        if (mapped_uva) {
            MAGNON_CUDA_CHECK(cudaHostGetDevicePointer(&dev_ptr_, base_, 0));
        }
        capacity_ = aligned;
        offset_ = 0;
        is_mmap_ = false;
        is_pinned_ = true;
    }

    // Two-phase anonymous mmap (0.01ms alloc, NO THP compaction stall!) -> fill via pread -> pin_uva()!
    void reserve_unpinned_thp(uint64_t bytes) {
        release();
        if (bytes == 0) return;
        uint64_t aligned = align_up(bytes, 4096);
        void* p = mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            throw std::runtime_error("StaticPinnedArena mmap failed");
        }
        madvise(p, aligned, MADV_NOHUGEPAGE);
        base_ = p;
        dev_ptr_ = nullptr;
        capacity_ = aligned;
        offset_ = 0;
        is_mmap_ = true;
        is_pinned_ = false;
    }

    void pin_uva() {
        if (!base_ || capacity_ == 0 || is_pinned_) return;
        MAGNON_CUDA_CHECK(cudaHostRegister(base_, capacity_, cudaHostRegisterMapped | cudaHostRegisterPortable));
        MAGNON_CUDA_CHECK(cudaHostGetDevicePointer(&dev_ptr_, base_, 0));
        is_pinned_ = true;
    }

    void release() {
        if (base_) {
            if (is_mmap_) {
                if (is_pinned_) {
                    cudaHostUnregister(base_);
                }
                munmap(base_, capacity_);
            } else {
                cudaFreeHost(base_);
            }
            base_ = nullptr;
            dev_ptr_ = nullptr;
        }
        capacity_ = 0;
        offset_ = 0;
        is_mmap_ = false;
        is_pinned_ = false;
    }

    void* host_at(uint64_t off) const {
        return static_cast<uint8_t*>(base_) + off;
    }

    void* dev_at(uint64_t off) const {
        return static_cast<uint8_t*>(dev_ptr_) + off;
    }

    void* host_base() const { return base_; }
    void* dev_base() const { return dev_ptr_; }
    uint64_t capacity() const { return capacity_; }
    bool is_pinned() const { return is_pinned_; }

private:
    void*    base_      = nullptr;
    void*    dev_ptr_   = nullptr;
    uint64_t capacity_  = 0;
    uint64_t offset_    = 0;
    bool     is_mmap_   = false;
    bool     is_pinned_ = false;
};

} // namespace magnon::hal
