#include "qwen4/model_path.hpp"
#include "qwen4/gguf.hpp"
#include "qwen4/hip_check.hpp"
#include "qwen4/vram_guard.hpp"

#include <chrono>
#include <cstdio>
#include <cmath>
#include <vector>

namespace {

__global__ void saxpy_kernel(float * y, const float * x, float a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}

} // namespace

int main(int argc, char ** argv) {
    const std::string model_path = argc > 1
        ? argv[1]
        : qwen4::default_model_path();

    // 1. Verify HIP device & VRAM safety guard
    hipDeviceProp_t prop {};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("HIP Device 0: %s | arch=%s | CUs=%d | warpSize=%d | L2=%d KiB\n",
                prop.name, prop.gcnArchName, prop.multiProcessorCount, prop.warpSize, prop.l2CacheSize / 1024);

    qwen4::VramGuard::assert_safe_idle(0);
    const auto vs = qwen4::VramGuard::query(0);
    const size_t budget = qwen4::VramGuard::safe_budget_bytes();
    std::printf("VramGuard: card=%s display=%s total=%zu MiB sysfs_used=%zu MiB hip_free=%zu MiB -> safe_budget=%zu MiB\n",
                vs.drm_card.c_str(), vs.display_attached ? "YES" : "NO",
                vs.total_mib, vs.sysfs_used_mib, vs.hip_free_mib, budget / (1024 * 1024));

    // 2. Load real multi-shard Qwen4-35B-A3B-UD-IQ4_XS GGUF metadata
    const auto t0 = std::chrono::steady_clock::now();
    qwen4::GgufModelFile gguf;
    gguf.open(model_path);
    const auto t1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const auto & cfg = gguf.config();
    std::printf("GGUF loaded in %.2f ms: shards=%zu tensors=%zu\n", load_ms, gguf.num_shards(), gguf.tensors().size());
    std::printf("  n_layer_all=%u (main=%u nextn=%u) n_embd=%u hc=%u(lr=%u) vocab=%u\n",
                cfg.n_layer_all, cfg.n_layer_main(), cfg.n_layer_nextn,
                cfg.n_embd, cfg.hc_count, cfg.hc_lowrank, cfg.n_vocab);
    std::printf("  QSA: heads=%u kv=%u dim=%u rope_dim=%u idx=(%ux%u topk=%u)\n",
                cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.rope_dim,
                cfg.idx_n_head, cfg.idx_head_dim, cfg.idx_top_k);
    std::printf("  GDN: inner=%u state=%u groups=%u dt_rank=%u conv=%u\n",
                cfg.ssm_inner_size, cfg.ssm_state_size, cfg.ssm_group_count,
                cfg.ssm_time_step_rank, cfg.ssm_conv_kernel);
    std::printf("  MoE: n_expert=%u top_k=%u ff_exp=%u ff_shexp=%u\n",
                cfg.n_expert, cfg.n_expert_used, cfg.n_ff_exp, cfg.n_ff_shexp);
    std::printf("  PLE: layer=%u ngram=%u heads=%u dim=%u conv=%u\n",
                gguf.ple().layer_idx, gguf.ple().ngram_size, gguf.ple().n_heads,
                gguf.ple().head_dim, gguf.ple().conv_kernel);

    // Summarize exact VRAM byte categories
    size_t bytes_dense = 0, bytes_moe_trunk = 0, bytes_mtp = 0, bytes_embd = 0, bytes_ple = 0;
    for (const auto & [name, ti] : gguf.tensors()) {
        if (name == "per_layer_token_embd.weight") {
            bytes_ple += ti.nbytes;
        } else if (name == "token_embd.weight") {
            bytes_embd += ti.nbytes;
        } else if (name.rfind("blk.40.", 0) == 0) {
            bytes_mtp += ti.nbytes;
        } else if (name.find("_exps.weight") != std::string::npos) {
            bytes_moe_trunk += ti.nbytes;
        } else {
            bytes_dense += ti.nbytes;
        }
    }
    auto mib = [](size_t b) { return (double)b / (1024.0 * 1024.0); };
    std::printf("Weight breakdown [MiB]: dense=%.1f | moe_trunk=%.1f | blk40_mtp=%.1f | tok_embd=%.1f | ple_engram=%.1f\n",
                mib(bytes_dense), mib(bytes_moe_trunk), mib(bytes_mtp), mib(bytes_embd), mib(bytes_ple));

    // Verify expected Qwen4-35B-A3B invariants
    if (gguf.tensors().size() != 912 || cfg.n_layer_all != 41 || cfg.n_vocab != 248320) {
        std::fprintf(stderr, "FAIL: unexpected GGUF tensor/config counts!\n");
        return 1;
    }

    // 3. Smoke-test hipGraph capture + replay on gfx1100
    constexpr int N = 4096;
    qwen4::DeviceBuffer d_x(N * sizeof(float)), d_y(N * sizeof(float));
    std::vector<float> h_x(N, 2.0f), h_y(N, 1.0f);
    HIP_CHECK(hipMemcpy(d_x.ptr, h_x.data(), N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_y.ptr, h_y.data(), N * sizeof(float), hipMemcpyHostToDevice));

    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));

    hipGraph_t graph;
    hipGraphExec_t graph_exec;
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    for (int k = 0; k < 10; ++k) {
        hipLaunchKernelGGL(saxpy_kernel, dim3((N + 255) / 256), dim3(256), 0, stream,
                           d_y.as<float>(), d_x.as<float>(), 1.5f, N);
    }
    HIP_CHECK(hipStreamEndCapture(stream, &graph));
    HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    // Warmup + measure 100 replays of 10-kernel hipGraph
    HIP_CHECK(hipGraphLaunch(graph_exec, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    const auto g0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 100; ++r) {
        HIP_CHECK(hipGraphLaunch(graph_exec, stream));
    }
    HIP_CHECK(hipStreamSynchronize(stream));
    const auto g1 = std::chrono::steady_clock::now();
    const double us_per_graph = std::chrono::duration<double, std::micro>(g1 - g0).count() / 100.0;

    HIP_CHECK(hipMemcpy(h_y.data(), d_y.ptr, N * sizeof(float), hipMemcpyDeviceToHost));
    const float expected = 1.0f + 101 * 10 * 1.5f * 2.0f; // 1 + 3030 = 3031
    if (std::fabs(h_y[0] - expected) > 1e-3f) {
        std::fprintf(stderr, "FAIL: hipGraph output %.3f != expected %.3f\n", h_y[0], expected);
        return 1;
    }
    std::printf("hipGraph smoke PASS: 10-kernel graph replay = %.2f us/launch (%.2f us/kernel!)\n",
                us_per_graph, us_per_graph / 10.0);

    HIP_CHECK(hipGraphExecDestroy(graph_exec));
    HIP_CHECK(hipGraphDestroy(graph));
    HIP_CHECK(hipStreamDestroy(stream));
    return 0;
}
