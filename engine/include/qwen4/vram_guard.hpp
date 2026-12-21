#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace qwen4 {

struct VramStatus {
    size_t total_mib         = 0;
    size_t hip_free_mib      = 0;
    size_t sysfs_used_mib    = 0;
    size_t sysfs_free_mib    = 0;
    bool   display_attached  = false;
    std::string drm_card;
};

// Windows (WDDM) view of this process's memory on the HIP device's adapter (DXGI QueryVideoMemoryInfo).
// hipMemGetInfo does not show it, but when the adapter is full WDDM silently keeps part of the process's
// allocations in system memory; kernels reading them over PCIe make decode ~10 % slower.
//   budget_mib   = local (VRAM) memory the OS currently grants this process
//   local_mib    = VRAM the process has allocated; local_mib > budget_mib = that much lives in system memory
//   nonlocal_mib = system memory the process has mapped for the GPU (pinned host buffers + ~200 MiB HIP runtime;
//                  memory WDDM moved out of VRAM is NOT counted here)
struct WddmMemory {
    bool   ok           = false; // false on Linux or if the adapter was not found
    size_t budget_mib   = 0;
    size_t local_mib    = 0;
    size_t nonlocal_mib = 0;
};

// Host memory pinned on purpose (hipHostMalloc / hipHostRegister); counted by PinnedBuffer, the upload stager and
// the PLE table registration (reported in /metrics for diagnosis).
size_t pinned_host_bytes();
void   add_pinned_host_bytes(long long delta);

// Hard-enforced VRAM safety guard for display-attached RX 7900 XT (card1-DP-3).
// Prevents GNOME Wayland / amdgpu -ENOMEM framebuffer pin crashes.
class VramGuard {
public:
    static constexpr size_t kMinDisplayMarginMiB = 1536; // >= 1.5 GiB reserved for GNOME
    static constexpr size_t kMaxIdleVramMiB      = 2500; // abort if another GPU job is running

    static VramStatus query(int hip_device = 0);
    // WDDM budget / usage of this process on the adapter of `hip_device` (cheap; safe to call per /metrics poll).
    static WddmMemory query_wddm(int hip_device = 0);
    // PCI bus id of a HIP device, lower case "domain:bus:device.function" (empty if unknown).
    static std::string pci_bus_id(int hip_device = 0);
    static void assert_safe_idle(int hip_device = 0);
    // Returns maximum safe allocation budget in bytes (always leaves >= margin_mib free).
    static size_t safe_budget_bytes(size_t margin_mib = kMinDisplayMarginMiB, int hip_device = 0);
};

} // namespace qwen4
