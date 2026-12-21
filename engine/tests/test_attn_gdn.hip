#include "qwen4/kernels.hpp"
#include "qwen4/hip_check.hpp"
#include "qwen4/vram_guard.hpp"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>

namespace {

float fp16_to_f32_cpu(uint16_t h) {
    uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 0) return (m == 0) ? (s ? -0.0f : 0.0f) : std::ldexp((s ? -1.0f : 1.0f) * (float)m, -24);
    if (e == 31) return 0.0f;
    uint32_t f = (s << 31) | ((e + 112) << 23) | (m << 13);
    float out; std::memcpy(&out, &f, 4); return out;
}

uint16_t f32_to_fp16_cpu(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000u;
    int32_t e = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}

void dequant_q8_1_row(const qwen4::BlockQ8_1 * b, float * out, int n) {
    for (int i = 0; i < n / 32; ++i) {
        float d = fp16_to_f32_cpu(b[i].d);
        for (int j = 0; j < 32; ++j) out[i * 32 + j] = d * (float)b[i].qs[j];
    }
}

double cosine_sim(const std::vector<float> & a, const std::vector<float> & b) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double)a[i] * b[i];
        na  += (double)a[i] * a[i];
        nb  += (double)b[i] * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

template <typename Fn>
double bench_us(hipStream_t stream, Fn && fn, int warmup = 5, int iters = 30) {
    for (int i = 0; i < warmup; ++i) fn();
    HIP_CHECK(hipStreamSynchronize(stream));
    hipEvent_t t0, t1;
    HIP_CHECK(hipEventCreate(&t0));
    HIP_CHECK(hipEventCreate(&t1));
    HIP_CHECK(hipEventRecord(t0, stream));
    for (int i = 0; i < iters; ++i) fn();
    HIP_CHECK(hipEventRecord(t1, stream));
    HIP_CHECK(hipEventSynchronize(t1));
    float ms = 0;
    HIP_CHECK(hipEventElapsedTime(&ms, t0, t1));
    HIP_CHECK(hipEventDestroy(t0));
    HIP_CHECK(hipEventDestroy(t1));
    return (double)ms * 1000.0 / (double)iters;
}

} // namespace

int main() {
    qwen4::VramGuard::assert_safe_idle();
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    auto rand_vec = [&](size_t n) {
        std::vector<float> v(n);
        for (auto & x : v) x = dist(rng);
        return v;
    };

    bool all_ok = true;

    // ------------------------------------------------------------------------
    // Test 1: GDN Conv1D + SiLU + L2-Norm + Mega-Fused DeltaNet Step + Norm + Sigmoid(Z)
    // ------------------------------------------------------------------------
    {
        const int T = 4;
        const float eps = 1e-6f;
        auto h_qkvz = rand_vec(T * 12288);
        auto h_conv_s = rand_vec(3 * 8192);
        auto h_conv_w = rand_vec(4 * 8192);
        auto h_ba = rand_vec(T * 64);
        auto h_dt = rand_vec(32);
        std::vector<float> h_a(32);
        for (int i = 0; i < 32; ++i) h_a[i] = -0.5f - 0.1f * (i % 7);
        auto h_norm = rand_vec(128);
        for (auto & x : h_norm) x += 1.0f;
        auto h_state = rand_vec(32 * 128 * 128);

        // CPU Reference
        std::vector<float> ref_conv_s = h_conv_s;
        std::vector<float> ref_qkv(T * 8192);
        for (int c = 0; c < 8192; ++c) {
            float s0 = ref_conv_s[0 * 8192 + c], s1 = ref_conv_s[1 * 8192 + c], s2 = ref_conv_s[2 * 8192 + c];
            for (int t = 0; t < T; ++t) {
                float x = h_qkvz[t * 12288 + c];
                float y = h_conv_w[c * 4 + 0] * s0 + h_conv_w[c * 4 + 1] * s1
                        + h_conv_w[c * 4 + 2] * s2 + h_conv_w[c * 4 + 3] * x;
                ref_qkv[t * 8192 + c] = y / (1.0f + std::exp(-y));
                s0 = s1; s1 = s2; s2 = x;
            }
        }
        // L2 norm Q & K
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < 32; ++h) {
                float ss = 0;
                for (int i = 0; i < 128; ++i) { float v = ref_qkv[t * 8192 + h * 128 + i]; ss += v * v; }
                float inv = 1.0f / std::sqrt(ss + eps);
                for (int i = 0; i < 128; ++i) ref_qkv[t * 8192 + h * 128 + i] *= inv;
            }
        }
        std::vector<float> ref_state = h_state;
        std::vector<float> ref_out(T * 4096);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < 32; ++h) {
                int kh = h % 16;
                float beta = 1.0f / (1.0f + std::exp(-h_ba[t * 64 + h]));
                float a_in = h_ba[t * 64 + 32 + h] + h_dt[h];
                float sp = a_in > 20.0f ? a_in : std::log1p(std::exp(a_in));
                float decay = std::exp(sp * h_a[h]);
                float * S = &ref_state[h * 128 * 128];
                const float * q = &ref_qkv[t * 8192 + kh * 128];
                const float * k = &ref_qkv[t * 8192 + 2048 + kh * 128];
                const float * v = &ref_qkv[t * 8192 + 4096 + h * 128];
                std::vector<float> oj(128, 0.0f);
                for (int j = 0; j < 128; ++j) {
                    float sk = 0;
                    for (int i = 0; i < 128; ++i) { S[j * 128 + i] *= decay; sk += S[j * 128 + i] * k[i]; }
                    float delta = (v[j] - sk) * beta;
                    float o = 0;
                    for (int i = 0; i < 128; ++i) { S[j * 128 + i] += k[i] * delta; o += S[j * 128 + i] * q[i]; }
                    oj[j] = o / std::sqrt(128.0f);
                }
                float ss = 0;
                for (int j = 0; j < 128; ++j) ss += oj[j] * oj[j];
                float inv_rms = 1.0f / std::sqrt(ss / 128.0f + eps);
                for (int j = 0; j < 128; ++j) {
                    float z = h_qkvz[t * 12288 + 8192 + h * 128 + j];
                    ref_out[t * 4096 + h * 128 + j] = oj[j] * inv_rms * h_norm[j] / (1.0f + std::exp(-z));
                }
            }
        }

        // GPU run
        qwen4::DeviceBuffer d_qkvz(h_qkvz.size() * 4), d_cs(h_conv_s.size() * 4), d_cw(h_conv_w.size() * 4);
        qwen4::DeviceBuffer d_qkv_out(T * 8192 * 4), d_ba(h_ba.size() * 4), d_dt(32 * 4), d_a(32 * 4);
        qwen4::DeviceBuffer d_norm(128 * 4), d_st(h_state.size() * 4);
        qwen4::DeviceBuffer d_out_q8(T * 128 * sizeof(qwen4::BlockQ8_1));

        HIP_CHECK(hipMemcpy(d_qkvz.ptr, h_qkvz.data(), d_qkvz.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_cs.ptr, h_conv_s.data(), d_cs.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_cw.ptr, h_conv_w.data(), d_cw.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_ba.ptr, h_ba.data(), d_ba.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_dt.ptr, h_dt.data(), d_dt.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_a.ptr, h_a.data(), d_a.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_norm.ptr, h_norm.data(), d_norm.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_st.ptr, h_state.data(), d_st.bytes, hipMemcpyHostToDevice));

        qwen4::launch_gdn_conv1d_silu_l2(d_qkvz.as<float>(), d_cs.as<float>(), d_cw.as<float>(), d_qkv_out.as<float>(), T, eps, stream);
        qwen4::launch_gdn_delta_step_norm_gate(d_qkv_out.as<float>(), d_qkvz.as<float>(), d_ba.as<float>(),
            d_dt.as<float>(), d_a.as<float>(), d_norm.as<float>(), d_st.as<float>(), d_out_q8.as<qwen4::BlockQ8_1>(), T, eps, stream);
        HIP_CHECK(hipStreamSynchronize(stream));

        std::vector<qwen4::BlockQ8_1> h_q8(T * 128);
        HIP_CHECK(hipMemcpy(h_q8.data(), d_out_q8.ptr, d_out_q8.bytes, hipMemcpyDeviceToHost));
        std::vector<float> got(T * 4096);
        dequant_q8_1_row(h_q8.data(), got.data(), T * 4096);

        double cos_out = cosine_sim(ref_out, got);
        std::vector<float> got_st(h_state.size());
        HIP_CHECK(hipMemcpy(got_st.data(), d_st.ptr, d_st.bytes, hipMemcpyDeviceToHost));
        double cos_st = cosine_sim(ref_state, got_st);

        double us_t1 = bench_us(stream, [&]() {
            qwen4::launch_gdn_conv1d_silu_l2(d_qkvz.as<float>(), d_cs.as<float>(), d_cw.as<float>(), d_qkv_out.as<float>(), 1, eps, stream);
            qwen4::launch_gdn_delta_step_norm_gate(d_qkv_out.as<float>(), d_qkvz.as<float>(), d_ba.as<float>(),
                d_dt.as<float>(), d_a.as<float>(), d_norm.as<float>(), d_st.as<float>(), d_out_q8.as<qwen4::BlockQ8_1>(), 1, eps, stream);
        });
        double us_t4 = bench_us(stream, [&]() {
            qwen4::launch_gdn_conv1d_silu_l2(d_qkvz.as<float>(), d_cs.as<float>(), d_cw.as<float>(), d_qkv_out.as<float>(), 4, eps, stream);
            qwen4::launch_gdn_delta_step_norm_gate(d_qkv_out.as<float>(), d_qkvz.as<float>(), d_ba.as<float>(),
                d_dt.as<float>(), d_a.as<float>(), d_norm.as<float>(), d_st.as<float>(), d_out_q8.as<qwen4::BlockQ8_1>(), 4, eps, stream);
        });
        bool ok = cos_out > 0.9999 && cos_st > 0.99999;
        if (!ok) all_ok = false;
        std::printf("GDN Conv+DeltaNet+Norm+Gate T=4    | cos_y=%.6f cos_S=%.6f | T1=%6.2f us T4=%6.2f us | %s\n",
                    cos_out, cos_st, us_t1, us_t4, ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    // Test 2: QSA Sparse Flash Attention + Lightning Indexer at 256K Context!
    // ------------------------------------------------------------------------
    {
        const int max_ctx = 262144;
        const int test_pos = 250000; // 250K context!
        const int n_pool = (test_pos + 1) / 4; // 62,500 blocks!
        const float eps = 1e-6f;
        const float rope_base = 1e7f;

        // Allocate ONE layer's 256K Q4_0 KV cache (72 MiB K + 72 MiB V) + pooled indexer keys (16 MiB)
        const size_t kv_bytes_q4 = (size_t)2 * max_ctx * 8 * sizeof(qwen4::BlockQ4_0);
        qwen4::DeviceBuffer d_k_cache(kv_bytes_q4), d_v_cache(kv_bytes_q4);
        qwen4::DeviceBuffer d_k_ring(16 * 128 * 2), d_k_pool((size_t)(max_ctx / 4) * 128 * 2);
        qwen4::DeviceBuffer d_scores((size_t)4 * (max_ctx / 4) * 4), d_sel(4 * 512 * 4);
        HIP_CHECK(hipMemset(d_k_cache.ptr, 0, kv_bytes_q4));
        HIP_CHECK(hipMemset(d_v_cache.ptr, 0, kv_bytes_q4));
        HIP_CHECK(hipMemset(d_k_ring.ptr, 0, d_k_ring.bytes));

        // Populate d_k_pool with random FP16 pooled keys so Radix Top-512 does real work across 62,500 blocks!
        std::vector<uint16_t> h_kpool((size_t)n_pool * 128);
        for (auto & u : h_kpool) u = f32_to_fp16_cpu(dist(rng));
        HIP_CHECK(hipMemcpy(d_k_pool.ptr, h_kpool.data(), h_kpool.size() * 2, hipMemcpyHostToDevice));

        auto h_q_full = rand_vec(16 * 512);
        auto h_k_in   = rand_vec(2 * 256);
        auto h_v_in   = rand_vec(2 * 256);
        auto h_qn     = rand_vec(256); for (auto & x : h_qn) x += 1.0f;
        auto h_kn     = rand_vec(256); for (auto & x : h_kn) x += 1.0f;
        auto h_ik_raw = rand_vec(128);
        auto h_iq     = rand_vec(4 * 128);
        auto h_ikn    = rand_vec(128); for (auto & x : h_ikn) x += 1.0f;
        auto h_iqn    = rand_vec(128); for (auto & x : h_iqn) x += 1.0f;

        qwen4::DeviceBuffer d_qfull(h_q_full.size() * 4), d_kin(h_k_in.size() * 4), d_vin(h_v_in.size() * 4);
        qwen4::DeviceBuffer d_qn(256 * 4), d_kn(256 * 4), d_qrot(16 * 256 * 4), d_gate(16 * 256 * 4);
        qwen4::DeviceBuffer d_ikraw(128 * 4), d_iq(4 * 128 * 4), d_ikn(128 * 4), d_iqn(128 * 4);
        qwen4::DeviceBuffer d_out_q8(128 * sizeof(qwen4::BlockQ8_1));

        HIP_CHECK(hipMemcpy(d_qfull.ptr, h_q_full.data(), d_qfull.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_kin.ptr, h_k_in.data(), d_kin.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_vin.ptr, h_v_in.data(), d_vin.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_qn.ptr, h_qn.data(), d_qn.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_kn.ptr, h_kn.data(), d_kn.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_ikraw.ptr, h_ik_raw.data(), d_ikraw.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_iq.ptr, h_iq.data(), d_iq.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_ikn.ptr, h_ikn.data(), d_ikn.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_iqn.ptr, h_iqn.data(), d_iqn.bytes, hipMemcpyHostToDevice));

        // Verify Top-512 selection exactness against CPU sort!
        qwen4::launch_qsa_indexer_update_and_select(
            d_ikraw.as<float>(), d_iq.as<float>(), d_ikn.as<float>(), d_iqn.as<float>(),
            d_k_ring.as<uint16_t>(), d_k_pool.as<uint16_t>(),
            d_scores.as<float>(), d_sel.as<int32_t>(),
            test_pos, 1, 512, rope_base, eps, stream);
        HIP_CHECK(hipStreamSynchronize(stream));

        std::vector<uint16_t> h_scores_fp16(n_pool);
        std::vector<float> h_scores(n_pool);
        std::vector<int32_t> h_sel(512);
        HIP_CHECK(hipMemcpy(h_scores_fp16.data(), d_scores.ptr, n_pool * 2, hipMemcpyDeviceToHost));
        for (int i = 0; i < n_pool; ++i) h_scores[i] = fp16_to_f32_cpu(h_scores_fp16[i]);
        HIP_CHECK(hipMemcpy(h_sel.data(), d_sel.ptr, 512 * 4, hipMemcpyDeviceToHost));

        std::vector<float> sorted_sc = h_scores;
        std::nth_element(sorted_sc.begin(), sorted_sc.begin() + 511, sorted_sc.end(), std::greater<float>());
        const float kth_score = sorted_sc[511];
        float min_sel_score = 1e30f;
        for (int b : h_sel) min_sel_score = std::min(min_sel_score, h_scores[b]);
        bool topk_ok = (min_sel_score >= kth_score - 1e-5f);

        // Benchmark FULL QSA at 250K context (Indexer + Top-512 + Sparse FlashAttn Q4_0)!
        double us_idx = bench_us(stream, [&]() {
            qwen4::launch_qsa_indexer_update_and_select(
                d_ikraw.as<float>(), d_iq.as<float>(), d_ikn.as<float>(), d_iqn.as<float>(),
                d_k_ring.as<uint16_t>(), d_k_pool.as<uint16_t>(),
                d_scores.as<float>(), d_sel.as<int32_t>(),
                test_pos, 1, 512, rope_base, eps, stream);
        });
        double us_fa = bench_us(stream, [&]() {
            qwen4::launch_qsa_qkv_prep_store(
                d_qfull.as<float>(), d_kin.as<float>(), d_vin.as<float>(),
                d_qn.as<float>(), d_kn.as<float>(), d_qrot.as<float>(), d_gate.as<float>(),
                d_k_cache.ptr, d_v_cache.ptr, qwen4::KvQuantType::Q4_0,
                test_pos, 1, max_ctx, rope_base, eps, stream);
            qwen4::launch_qsa_sparse_flash_attn_gate_q8(
                d_qrot.as<float>(), d_gate.as<float>(),
                d_k_cache.ptr, d_v_cache.ptr, qwen4::KvQuantType::Q4_0,
                d_sel.as<int32_t>(), d_out_q8.as<qwen4::BlockQ8_1>(),
                test_pos, 1, max_ctx, 512, stream);
        });
        if (!topk_ok) all_ok = false;
        std::printf("QSA @ 250K Context (62.5K blocks)  | top512_min=%.4f kth=%.4f | Idx=%6.2f us FA=%6.2f us | %s\n",
                    min_sel_score, kth_score, us_idx, us_fa, topk_ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    // Test 3: Layer-1 PLE Injection exact CPU vs GPU parity
    // ------------------------------------------------------------------------
    {
        const int T = 4;
        const float eps = 1e-6f;
        auto h_key = rand_vec(T * 8192);
        auto h_val = rand_vec(T * 2048);
        auto h_res = rand_vec(T * 8192);
        auto h_nk  = rand_vec(8192); for (auto & x : h_nk) x += 1.0f;
        auto h_nq  = rand_vec(8192); for (auto & x : h_nq) x += 1.0f;
        auto h_nc  = rand_vec(8192); for (auto & x : h_nc) x += 1.0f;
        auto h_hist = rand_vec(9 * 8192);
        auto h_cw_f32 = rand_vec(4 * 8192);
        std::vector<uint16_t> h_cw(4 * 8192);
        for (size_t i = 0; i < h_cw.size(); ++i) h_cw[i] = f32_to_fp16_cpu(h_cw_f32[i]);

        // CPU ref
        std::vector<float> ref_res = h_res;
        std::vector<float> ref_hist = h_hist;
        std::vector<float> gated(T * 8192), nconv(T * 8192);
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < 4; ++c) {
                float ssk = 0, ssq = 0;
                for (int i = 0; i < 2048; ++i) {
                    float kv = h_key[(t * 4 + c) * 2048 + i];
                    float qv = h_res[(t * 4 + c) * 2048 + i];
                    ssk += kv * kv; ssq += qv * qv;
                }
                float ik = 1.0f / std::sqrt(ssk / 2048.0f + eps);
                float iq = 1.0f / std::sqrt(ssq / 2048.0f + eps);
                float dot = 0;
                for (int i = 0; i < 2048; ++i) {
                    float kn = h_key[(t * 4 + c) * 2048 + i] * ik * h_nk[c * 2048 + i];
                    float qn = h_res[(t * 4 + c) * 2048 + i] * iq * h_nq[c * 2048 + i];
                    dot += kn * qn;
                }
                float s = dot / std::sqrt(2048.0f);
                float mag = std::sqrt(std::max(std::fabs(s), 1e-6f));
                float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
                float gate = 1.0f / (1.0f + std::exp(-(sgn * mag)));
                float ssg = 0;
                for (int i = 0; i < 2048; ++i) {
                    float gv = h_val[t * 2048 + i] * gate;
                    gated[(t * 4 + c) * 2048 + i] = gv;
                    ssg += gv * gv;
                }
                float ig = 1.0f / std::sqrt(ssg / 2048.0f + eps);
                for (int i = 0; i < 2048; ++i) {
                    nconv[(t * 4 + c) * 2048 + i] = gated[(t * 4 + c) * 2048 + i] * ig * h_nc[c * 2048 + i];
                }
            }
        }
        for (int ch = 0; ch < 8192; ++ch) {
            float w0 = fp16_to_f32_cpu(h_cw[ch * 4 + 0]);
            float w1 = fp16_to_f32_cpu(h_cw[ch * 4 + 1]);
            float w2 = fp16_to_f32_cpu(h_cw[ch * 4 + 2]);
            float w3 = fp16_to_f32_cpu(h_cw[ch * 4 + 3]);
            float h[9]; for (int i = 0; i < 9; ++i) h[i] = ref_hist[i * 8192 + ch];
            for (int t = 0; t < T; ++t) {
                float x = nconv[t * 8192 + ch];
                float y = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * x;
                float co = y / (1.0f + std::exp(-y));
                ref_res[t * 8192 + ch] += gated[t * 8192 + ch] + co;
                for (int i = 0; i < 8; ++i) h[i] = h[i + 1];
                h[8] = x;
            }
        }

        qwen4::DeviceBuffer d_key(h_key.size() * 4), d_val(h_val.size() * 4), d_res(h_res.size() * 4);
        qwen4::DeviceBuffer d_nk(8192 * 4), d_nq(8192 * 4), d_nc(8192 * 4), d_hist(h_hist.size() * 4), d_cw(h_cw.size() * 2);
        HIP_CHECK(hipMemcpy(d_key.ptr, h_key.data(), d_key.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_val.ptr, h_val.data(), d_val.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_res.ptr, h_res.data(), d_res.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_nk.ptr, h_nk.data(), d_nk.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_nq.ptr, h_nq.data(), d_nq.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_nc.ptr, h_nc.data(), d_nc.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_hist.ptr, h_hist.data(), d_hist.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_cw.ptr, h_cw.data(), d_cw.bytes, hipMemcpyHostToDevice));

        qwen4::launch_ple_inject(d_key.as<float>(), d_val.as<float>(), d_nk.as<float>(), d_nq.as<float>(),
            d_nc.as<float>(), d_cw.as<uint16_t>(), d_hist.as<float>(), d_res.as<float>(), T, eps, stream);
        HIP_CHECK(hipStreamSynchronize(stream));

        std::vector<float> got(h_res.size());
        HIP_CHECK(hipMemcpy(got.data(), d_res.ptr, d_res.bytes, hipMemcpyDeviceToHost));
        double cos_ple = cosine_sim(ref_res, got);
        double us_ple = bench_us(stream, [&]() {
            qwen4::launch_ple_inject(d_key.as<float>(), d_val.as<float>(), d_nk.as<float>(), d_nq.as<float>(),
                d_nc.as<float>(), d_cw.as<uint16_t>(), d_hist.as<float>(), d_res.as<float>(), 1, eps, stream);
        });
        bool ok = cos_ple > 0.999999;
        if (!ok) all_ok = false;
        std::printf("PLE Layer-1 Inject + DilatedConv   | cos=%.6f             | T1=%6.2f us           | %s\n",
                    cos_ple, us_ple, ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    // Test 4: M-RoPE position table (images). Identity table == no table bit for bit (text path unchanged);
    // image positions (t, t + row, t + col) against a CPU IMRoPE reference (pair i takes component i % 3).
    // ------------------------------------------------------------------------
    {
        const int T = 8, pos0 = 100, max_ctx = 1024, nx = 4;
        const float eps = 1e-6f, rope_base = 1e7f;
        auto h_q_full = rand_vec(T * 16 * 512);
        auto h_k_in   = rand_vec(T * 2 * 256);
        auto h_v_in   = rand_vec(T * 2 * 256);
        auto h_qn     = rand_vec(256); for (auto & x : h_qn) x += 1.0f;
        auto h_kn     = rand_vec(256); for (auto & x : h_kn) x += 1.0f;
        auto h_ik_raw = rand_vec(T * 128);
        auto h_iq     = rand_vec(T * 4 * 128);
        auto h_ikn    = rand_vec(128); for (auto & x : h_ikn) x += 1.0f;
        auto h_iqn    = rand_vec(128); for (auto & x : h_iqn) x += 1.0f;

        std::vector<int32_t> tab_id((size_t)max_ctx * 4, 0), tab_img;
        for (int s = 0; s < max_ctx; ++s) tab_id[s * 4 + 0] = tab_id[s * 4 + 1] = tab_id[s * 4 + 2] = s;
        tab_img = tab_id;
        for (int t = 0; t < T; ++t) {               // an image of nx x 2 tokens at slots pos0 .. pos0 + T - 1
            tab_img[(pos0 + t) * 4 + 0] = pos0;
            tab_img[(pos0 + t) * 4 + 1] = pos0 + t / nx;
            tab_img[(pos0 + t) * 4 + 2] = pos0 + t % nx;
        }

        const size_t kv_bytes = (size_t)2 * max_ctx * 8 * sizeof(qwen4::BlockQ8_0);
        qwen4::DeviceBuffer d_k_cache(kv_bytes), d_v_cache(kv_bytes), d_k_ring(16 * 128 * 2),
            d_k_pool((size_t)(max_ctx / 4) * 128 * 2), d_scores((size_t)64 * (max_ctx / 4 + 64) * 4), d_sel((size_t)T * 512 * 4);
        qwen4::DeviceBuffer d_qfull(h_q_full.size() * 4), d_kin(h_k_in.size() * 4), d_vin(h_v_in.size() * 4);
        qwen4::DeviceBuffer d_qn(256 * 4), d_kn(256 * 4), d_qrot((size_t)T * 16 * 256 * 4), d_gate((size_t)T * 16 * 256 * 4);
        qwen4::DeviceBuffer d_ikraw(h_ik_raw.size() * 4), d_iq(h_iq.size() * 4), d_ikn(128 * 4), d_iqn(128 * 4);
        qwen4::DeviceBuffer d_tab(tab_id.size() * 4);
        HIP_CHECK(hipMemcpy(d_qfull.ptr, h_q_full.data(), d_qfull.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_kin.ptr, h_k_in.data(), d_kin.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_vin.ptr, h_v_in.data(), d_vin.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_qn.ptr, h_qn.data(), d_qn.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_kn.ptr, h_kn.data(), d_kn.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_ikraw.ptr, h_ik_raw.data(), d_ikraw.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_iq.ptr, h_iq.data(), d_iq.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_ikn.ptr, h_ikn.data(), d_ikn.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_iqn.ptr, h_iqn.data(), d_iqn.bytes, hipMemcpyHostToDevice));

        struct Out { std::vector<float> qrot; std::vector<uint8_t> kc; std::vector<uint16_t> kpool; };
        auto run = [&](const std::vector<int32_t> * tab) {
            const int32_t * dt = nullptr;
            if (tab) {
                HIP_CHECK(hipMemcpy(d_tab.ptr, tab->data(), d_tab.bytes, hipMemcpyHostToDevice));
                dt = d_tab.as<int32_t>();
            }
            HIP_CHECK(hipMemset(d_k_cache.ptr, 0, kv_bytes));
            HIP_CHECK(hipMemset(d_k_ring.ptr, 0, d_k_ring.bytes));
            HIP_CHECK(hipMemset(d_k_pool.ptr, 0, d_k_pool.bytes));
            qwen4::launch_qsa_indexer_update_and_select(
                d_ikraw.as<float>(), d_iq.as<float>(), d_ikn.as<float>(), d_iqn.as<float>(),
                d_k_ring.as<uint16_t>(), d_k_pool.as<uint16_t>(), d_scores.as<float>(), d_sel.as<int32_t>(),
                pos0, T, 512, rope_base, eps, stream, nullptr, 0, dt);
            qwen4::launch_qsa_qkv_prep_store(
                d_qfull.as<float>(), d_kin.as<float>(), d_vin.as<float>(), d_qn.as<float>(), d_kn.as<float>(),
                d_qrot.as<float>(), d_gate.as<float>(), d_k_cache.ptr, d_v_cache.ptr, qwen4::KvQuantType::Q8_0,
                pos0, T, max_ctx, rope_base, eps, stream, nullptr, dt);
            HIP_CHECK(hipStreamSynchronize(stream));
            Out o;
            o.qrot.resize((size_t)T * 16 * 256);
            o.kc.resize(kv_bytes);
            o.kpool.resize((size_t)(pos0 + T) / 4 * 128);
            HIP_CHECK(hipMemcpy(o.qrot.data(), d_qrot.ptr, o.qrot.size() * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(o.kc.data(), d_k_cache.ptr, kv_bytes, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(o.kpool.data(), d_k_pool.ptr, o.kpool.size() * 2, hipMemcpyDeviceToHost));
            return o;
        };
        const Out o_null = run(nullptr), o_id = run(&tab_id), o_img = run(&tab_img);
        const bool same = o_null.qrot == o_id.qrot && o_null.kc == o_id.kc && o_null.kpool == o_id.kpool;
        const bool moved = o_img.qrot != o_id.qrot;

        // CPU reference for the attention Q (RMSNorm + IMRoPE) and the two pooled indexer keys (slots 100..103, 104..107)
        auto rope_ref = [&](float * x, const int32_t * p3) {           // x: 64 rotary dims (pairs i, i + 32)
            for (int i = 0; i < 32; ++i) {
                const double th = (double)p3[i % 3] * std::pow((double)rope_base, -2.0 * i / 64.0);
                const double c = std::cos(th), s = std::sin(th), x0 = x[i], x1 = x[i + 32];
                x[i] = (float)(x0 * c - x1 * s);
                x[i + 32] = (float)(x0 * s + x1 * c);
            }
        };
        double max_err_q = 0.0;
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < 16; ++h) {
                const float * src = h_q_full.data() + ((size_t)t * 16 + h) * 512;
                double ss = 0; for (int i = 0; i < 256; ++i) ss += (double)src[i] * src[i];
                const float r = 1.0f / std::sqrt((float)(ss / 256.0) + eps);
                float ref[256];
                for (int i = 0; i < 256; ++i) ref[i] = src[i] * r * h_qn[i];
                rope_ref(ref, &tab_img[(size_t)(pos0 + t) * 4]);
                for (int i = 0; i < 256; ++i) {
                    max_err_q = std::max(max_err_q, (double)std::fabs(ref[i] - o_img.qrot[((size_t)t * 16 + h) * 256 + i]));
                }
            }
        }
        double max_err_k = 0.0;
        for (int b = pos0 / 4; b < (pos0 + T) / 4; ++b) {
            const int p0 = b * 4;
            float mean[128];
            double ss = 0;
            for (int i = 0; i < 128; ++i) {
                float m = 0;
                for (int j = 0; j < 4; ++j) m += fp16_to_f32_cpu(f32_to_fp16_cpu(h_ik_raw[(size_t)(p0 + j - pos0) * 128 + i]));
                mean[i] = 0.25f * m;
                ss += (double)mean[i] * mean[i];
            }
            const float r = 1.0f / std::sqrt((float)(ss / 128.0) + eps);
            for (int i = 0; i < 128; ++i) mean[i] = mean[i] * r * h_ikn[i];
            rope_ref(mean, &tab_img[(size_t)p0 * 4]);
            for (int i = 0; i < 128; ++i) {
                max_err_k = std::max(max_err_k, (double)std::fabs(mean[i] - fp16_to_f32_cpu(o_img.kpool[(size_t)b * 128 + i])));
            }
        }
        const bool ok = same && moved && max_err_q < 2e-3 && max_err_k < 1e-2;
        if (!ok) all_ok = false;
        std::printf("M-RoPE table (images)              | id==null %s, img q err=%.2e kpool err=%.2e | %s\n",
                    same ? "yes" : "NO", max_err_q, max_err_k, ok ? "PASS" : "FAIL");
    }

    HIP_CHECK(hipStreamDestroy(stream));
    std::printf("\nALL ATTN/GDN/PLE TESTS: %s\n", all_ok ? "100% PASS" : "FAILED");
    return all_ok ? 0 : 1;
}
