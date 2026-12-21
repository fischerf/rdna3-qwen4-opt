#include "qwen4/vram_guard.hpp"
#include "qwen4/hip_check.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>
#pragma comment(lib, "dxgi.lib")
#endif

namespace qwen4 {

namespace {

std::atomic<long long> g_pinned_host_bytes{0};

#ifdef _WIN32
// The DXGI adapter of a HIP device: by LUID (hipDeviceProp_t::luid), else by name with the most dedicated memory.
// Opened once per device and kept (QueryVideoMemoryInfo itself is cheap).
IDXGIAdapter3 * open_dxgi_adapter(int hip_device) {
    static std::mutex mu;
    static int cached_dev = -1;
    static IDXGIAdapter3 * cached = nullptr;
    std::lock_guard<std::mutex> lock(mu);
    if (cached_dev == hip_device) return cached;

    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, hip_device) != hipSuccess) return nullptr;
    LUID want{};
    std::memcpy(&want, prop.luid, sizeof(want));
    const bool have_luid = want.LowPart != 0 || want.HighPart != 0;
    wchar_t want_name[256] = {};
    MultiByteToWideChar(CP_UTF8, 0, prop.name, -1, want_name, 255);

    IDXGIFactory1 * factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void **>(&factory)))) return nullptr;
    IDXGIAdapter1 * pick = nullptr;
    SIZE_T pick_mem = 0;
    IDXGIAdapter1 * a = nullptr;
    for (UINT i = 0; factory->EnumAdapters1(i, &a) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 d{};
        a->GetDesc1(&d);
        const bool luid_match = have_luid && d.AdapterLuid.LowPart == want.LowPart && d.AdapterLuid.HighPart == want.HighPart;
        const bool name_match = !have_luid && wcsstr(d.Description, want_name) != nullptr && d.DedicatedVideoMemory > pick_mem;
        if (luid_match || name_match) {
            if (pick) pick->Release();
            pick = a;
            pick_mem = d.DedicatedVideoMemory;
            if (luid_match) break;
        } else {
            a->Release();
        }
    }
    factory->Release();
    if (pick) {
        if (FAILED(pick->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void **>(&cached)))) cached = nullptr;
        pick->Release();
    }
    cached_dev = hip_device;
    return cached;
}
#endif

bool read_u64_file(const std::string & path, uint64_t & out) {
    std::ifstream f(path);
    if (!f.is_open()) return false;
    f >> out;
    return f.good() || f.eof();
}

std::string find_amdgpu_dgpu_card(bool & display_connected) {
    display_connected = false;
    namespace fs = std::filesystem;
    if (!fs::exists("/sys/class/drm")) return "";

    std::string best_card;
    uint64_t best_vram = 0;

    for (const auto & entry : fs::directory_iterator("/sys/class/drm")) {
        const std::string name = entry.path().filename().string();
        if (name.rfind("card", 0) != 0 || name.find('-') != std::string::npos) continue;
        uint64_t tot = 0;
        if (!read_u64_file(entry.path().string() + "/device/mem_info_vram_total", tot)) continue;
        if (tot > best_vram) {
            best_vram = tot;
            best_card = name;
        }
    }

    if (!best_card.empty()) {
        const std::string prefix = best_card + "-";
        for (const auto & entry : fs::directory_iterator("/sys/class/drm")) {
            const std::string name = entry.path().filename().string();
            if (name.rfind(prefix, 0) != 0) continue;
            std::ifstream st(entry.path().string() + "/status");
            std::string line;
            if (st && std::getline(st, line) && line == "connected") {
                display_connected = true;
                break;
            }
        }
    }
    return best_card;
}

} // namespace

VramStatus VramGuard::query(int hip_device) {
    VramStatus s;
    HIP_CHECK(hipSetDevice(hip_device));

    size_t hip_free = 0, hip_total = 0;
    HIP_CHECK(hipMemGetInfo(&hip_free, &hip_total));
    s.total_mib    = hip_total / (1024 * 1024);
    s.hip_free_mib = hip_free  / (1024 * 1024);

    s.drm_card = find_amdgpu_dgpu_card(s.display_attached);
    if (!s.drm_card.empty()) {
        uint64_t used_b = 0, tot_b = 0;
        if (read_u64_file("/sys/class/drm/" + s.drm_card + "/device/mem_info_vram_used", used_b) &&
            read_u64_file("/sys/class/drm/" + s.drm_card + "/device/mem_info_vram_total", tot_b)) {
            s.sysfs_used_mib = (size_t)(used_b / (1024 * 1024));
            s.sysfs_free_mib = tot_b > used_b ? (size_t)((tot_b - used_b) / (1024 * 1024)) : 0;
        }
    } else {
        s.sysfs_free_mib = s.hip_free_mib;
        s.sysfs_used_mib = s.total_mib > s.hip_free_mib ? (s.total_mib - s.hip_free_mib) : 0;
    }
    return s;
}

size_t pinned_host_bytes() {
    const long long v = g_pinned_host_bytes.load();
    return v > 0 ? (size_t)v : 0;
}

void add_pinned_host_bytes(long long delta) { g_pinned_host_bytes.fetch_add(delta); }

WddmMemory VramGuard::query_wddm(int hip_device) {
    WddmMemory m;
#ifdef _WIN32
    IDXGIAdapter3 * a = open_dxgi_adapter(hip_device);
    if (!a) return m;
    DXGI_QUERY_VIDEO_MEMORY_INFO local{}, nonlocal{};
    if (FAILED(a->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local))) return m;
    if (FAILED(a->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &nonlocal))) return m;
    m.ok           = true;
    m.budget_mib   = (size_t)(local.Budget >> 20);
    m.local_mib    = (size_t)(local.CurrentUsage >> 20);
    m.nonlocal_mib = (size_t)(nonlocal.CurrentUsage >> 20);
#else
    (void)hip_device;
#endif
    return m;
}

void VramGuard::assert_safe_idle(int hip_device) {
    const auto s = query(hip_device);
    if (s.sysfs_used_mib > kMaxIdleVramMiB) {
        throw std::runtime_error(
            "VramGuard ABORT: " + s.drm_card + " already using " + std::to_string(s.sysfs_used_mib) +
            " MiB VRAM (> " + std::to_string(kMaxIdleVramMiB) + " MiB idle limit). Stop other GPU jobs first.");
    }
}

size_t VramGuard::safe_budget_bytes(size_t margin_mib, int hip_device) {
    const auto s = query(hip_device);
    const size_t effective_margin = s.display_attached ? std::max(margin_mib, kMinDisplayMarginMiB) : margin_mib;
    const size_t free_mib = std::min(s.hip_free_mib, s.sysfs_free_mib);
    if (free_mib <= effective_margin) {
        throw std::runtime_error("VramGuard ABORT: insufficient free VRAM (" + std::to_string(free_mib) + " MiB)");
    }
    return (free_mib - effective_margin) * 1024ULL * 1024ULL;
}

std::string VramGuard::pci_bus_id(int hip_device) {
    char buf[64] = {};
    if (hipDeviceGetPCIBusId(buf, (int)sizeof(buf), hip_device) != hipSuccess) return {};
    std::string s(buf);
    for (auto & c : s) c = (char)((c >= 'A' && c <= 'Z') ? c - 'A' + 'a' : c);
    return s;   // "0000:03:00.0"
}

} // namespace qwen4
