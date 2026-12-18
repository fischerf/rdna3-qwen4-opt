#pragma once

#include <hip/hip_runtime.h>
#include "qwen4/vram_guard.hpp"
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#define HIP_CHECK(expr)                                                                 \
    do {                                                                                \
        hipError_t _err = (expr);                                                       \
        if (_err != hipSuccess) {                                                       \
            throw std::runtime_error(std::string("HIP error at ") + __FILE__ + ":" +    \
                                     std::to_string(__LINE__) + " (" #expr "): " +      \
                                     hipGetErrorString(_err));                          \
        }                                                                               \
    } while (0)

namespace qwen4 {

struct DeviceBuffer {
    void * ptr   = nullptr;
    size_t bytes = 0;

    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t n) { alloc(n); }
    ~DeviceBuffer() { free(); }

    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer & operator=(const DeviceBuffer &) = delete;
    DeviceBuffer(DeviceBuffer && o) noexcept : ptr(o.ptr), bytes(o.bytes) { o.ptr = nullptr; o.bytes = 0; }
    DeviceBuffer & operator=(DeviceBuffer && o) noexcept {
        if (this != &o) { free(); ptr = o.ptr; bytes = o.bytes; o.ptr = nullptr; o.bytes = 0; }
        return *this;
    }

    void alloc(size_t n) {
        free();
        if (n > 0) {
            HIP_CHECK(hipMalloc(&ptr, n));
            bytes = n;
        }
    }
    void zero(hipStream_t s = nullptr) {
        if (ptr && bytes) HIP_CHECK(hipMemsetAsync(ptr, 0, bytes, s));
    }
    void free() {
        if (ptr) { (void)hipFree(ptr); ptr = nullptr; bytes = 0; }
    }
    template <typename T> T * as() const { return reinterpret_cast<T *>(ptr); }
};

struct PinnedBuffer {
    void * ptr   = nullptr;
    size_t bytes = 0;

    PinnedBuffer() = default;
    explicit PinnedBuffer(size_t n) { alloc(n); }
    ~PinnedBuffer() { free(); }

    PinnedBuffer(const PinnedBuffer &) = delete;
    PinnedBuffer & operator=(const PinnedBuffer &) = delete;
    PinnedBuffer(PinnedBuffer && o) noexcept : ptr(o.ptr), bytes(o.bytes) { o.ptr = nullptr; o.bytes = 0; }
    PinnedBuffer & operator=(PinnedBuffer && o) noexcept {
        if (this != &o) { free(); ptr = o.ptr; bytes = o.bytes; o.ptr = nullptr; o.bytes = 0; }
        return *this;
    }

    void alloc(size_t n) {
        free();
        if (n > 0) {
            HIP_CHECK(hipHostMalloc(&ptr, n, hipHostMallocDefault));
            bytes = n;
            add_pinned_host_bytes((long long)n);
        }
    }
    void free() {
        if (ptr) { (void)hipHostFree(ptr); add_pinned_host_bytes(-(long long)bytes); ptr = nullptr; bytes = 0; }
    }
    template <typename T> T * as() const { return reinterpret_cast<T *>(ptr); }
};

} // namespace qwen4
