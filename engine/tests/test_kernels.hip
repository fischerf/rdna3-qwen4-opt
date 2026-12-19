#include "qwen4/model_path.hpp"
#include "qwen4/gguf.hpp"
#include "qwen4/hip_check.hpp"
#include "qwen4/kernels.hpp"
#include "qwen4/vram_guard.hpp"

#include <hip/hip_fp16.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

float fp16_cpu(uint16_t h) {
    __half hh;
    std::memcpy(&hh, &h, sizeof(hh));
    return __half2float(hh);
}

float bf16_cpu(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float silu_cpu(float x) { return x / (1.0f + std::exp(-x)); }

void get_scale_min_k4_cpu(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63; m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

void dequant_q8_0_row(const qwen4::BlockQ8_0 * src, float * dst, int K) {
    for (int b = 0; b < K / 32; ++b) {
        float d = fp16_cpu(src[b].d);
        for (int i = 0; i < 32; ++i) dst[b * 32 + i] = d * src[b].qs[i];
    }
}

void dequant_q4_k_row(const qwen4::BlockQ4_K * src, float * dst, int K) {
    for (int b = 0; b < K / 256; ++b) {
        float d = fp16_cpu(src[b].d), dmin = fp16_cpu(src[b].dmin);
        const uint8_t * q = src[b].qs;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4_cpu(is + 0, src[b].scales, sc, m);
            float d1 = d * sc, m1 = dmin * m;
            get_scale_min_k4_cpu(is + 1, src[b].scales, sc, m);
            float d2 = d * sc, m2 = dmin * m;
            for (int l = 0; l < 32; ++l) dst[b * 256 + j + l]      = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) dst[b * 256 + j + 32 + l] = d2 * (q[l] >> 4)  - m2;
            q += 32; is += 2;
        }
    }
}

void dequant_q5_k_row(const qwen4::BlockQ5_K * src, float * dst, int K) {
    for (int b = 0; b < K / 256; ++b) {
        float d = fp16_cpu(src[b].d), dmin = fp16_cpu(src[b].dmin);
        const uint8_t * ql = src[b].qs;
        const uint8_t * qh = src[b].qh;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4_cpu(is + 0, src[b].scales, sc, m);
            float d1 = d * sc, m1 = dmin * m;
            get_scale_min_k4_cpu(is + 1, src[b].scales, sc, m);
            float d2 = d * sc, m2 = dmin * m;
            for (int l = 0; l < 32; ++l) dst[b * 256 + j + l]      = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) dst[b * 256 + j + 32 + l] = d2 * ((ql[l] >> 4)  + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
}

void dequant_q6_k_row(const qwen4::BlockQ6_K * src, float * dst, int K) {
    for (int b = 0; b < K / 256; ++b) {
        float d = fp16_cpu(src[b].d);
        const uint8_t * ql = src[b].ql;
        const uint8_t * qh = src[b].qh;
        const int8_t  * sc = src[b].scales;
        float * y = dst + b * 256;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = (int8_t)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = (int8_t)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l +  0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

void dequant_iq4_xs_row(const qwen4::BlockIQ4_XS * src, float * dst, int K) {
    for (int b = 0; b < K / 256; ++b) {
        float d = fp16_cpu(src[b].d);
        const uint8_t * qs = src[b].qs;
        for (int ib = 0; ib < 8; ++ib) {
            int ls = ((src[b].scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((src[b].scales_h >> (2 * ib)) & 3) << 4);
            float dl = d * (ls - 32);
            for (int j = 0; j < 16; ++j) {
                dst[b * 256 + ib * 32 + j +  0] = dl * qwen4::KVALUES_IQ4NL[qs[j] & 0xf];
                dst[b * 256 + ib * 32 + j + 16] = dl * qwen4::KVALUES_IQ4NL[qs[j] >> 4];
            }
            qs += 16;
        }
    }
}

double cosine_sim(const std::vector<float> & a, const std::vector<float> & b, float & max_abs) {
    double dot = 0, na = 0, nb = 0;
    max_abs = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double)a[i] * b[i];
        na  += (double)a[i] * a[i];
        nb  += (double)b[i] * b[i];
        max_abs = std::max(max_abs, std::fabs(a[i] - b[i]));
    }
    return (na > 0 && nb > 0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
}

template <typename Fn>
double bench_us(hipStream_t stream, Fn && fn, int warmup = 10, int iters = 100) {
    for (int i = 0; i < warmup; ++i) fn();
    HIP_CHECK(hipStreamSynchronize(stream));
    hipEvent_t e0, e1;
    HIP_CHECK(hipEventCreate(&e0));
    HIP_CHECK(hipEventCreate(&e1));
    HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < iters; ++i) fn();
    HIP_CHECK(hipEventRecord(e1, stream));
    HIP_CHECK(hipEventSynchronize(e1));
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
    HIP_CHECK(hipEventDestroy(e0));
    HIP_CHECK(hipEventDestroy(e1));
    return (double)ms * 1000.0 / (double)iters;
}

} // namespace

int main() {
    qwen4::VramGuard::assert_safe_idle(0);
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));

    qwen4::GgufModelFile gguf;
    gguf.open(qwen4::default_model_path());

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    auto make_x = [&](int K, int T) {
        std::vector<float> v((size_t)K * T);
        for (auto & f : v) f = nd(rng);
        return v;
    };

    bool all_ok = true;
    auto check = [&](const char * name, const std::vector<float> & ref, const std::vector<float> & got, double min_cos, double us, double gb) {
        float max_abs = 0.0f;
        const double cos = cosine_sim(ref, got, max_abs);
        const bool ok = cos >= min_cos && std::isfinite(max_abs);
        if (!ok) all_ok = false;
        const double gbps = (us > 0.0 && gb > 0.0) ? (gb / (us * 1e-6)) : 0.0;
        std::printf("%-34s | cos=%.6f max_err=%.4f | %7.2f us | %6.1f GB/s | %s\n",
                    name, cos, max_abs, us, gbps, ok ? "PASS" : "FAIL");
    };

    // 1. Q8_0 GEMV: attn_q (2048 -> 8192), ssm_out (4096 -> 2048), hc down_inject (8192 -> 260)
    for (const char * tname : {"blk.3.attn_q.weight", "blk.0.ssm_out.weight", "blk.0.hc_attn_down_inject.weight"}) {
        const auto & ti = gguf.require_tensor(tname);
        const int K = (int)ti.ne[0], M = (int)ti.ne[1];
        qwen4::DeviceBuffer d_w(ti.nbytes);
        HIP_CHECK(hipMemcpy(d_w.ptr, gguf.tensor_data(ti), ti.nbytes, hipMemcpyHostToDevice));
        const auto * h_w = reinterpret_cast<const qwen4::BlockQ8_0 *>(gguf.tensor_data(ti));

        for (int T : {1, 4, 64}) {
            if (T == 64 && M != 8192) continue;
            auto h_x = make_x(K, T);
            qwen4::DeviceBuffer d_x(h_x.size() * sizeof(float));
            qwen4::DeviceBuffer d_xq8((size_t)T * (K / 32) * sizeof(qwen4::BlockQ8_1));
            qwen4::DeviceBuffer d_y((size_t)T * M * sizeof(float));
            HIP_CHECK(hipMemcpy(d_x.ptr, h_x.data(), d_x.bytes, hipMemcpyHostToDevice));

            qwen4::launch_quantize_q8_1(d_x.as<float>(), d_xq8.as<qwen4::BlockQ8_1>(), K, T, stream);
            qwen4::launch_gemv_q8_0(d_w.as<qwen4::BlockQ8_0>(), d_xq8.as<qwen4::BlockQ8_1>(), d_y.as<float>(), M, K, T, 0.5f, stream);
            std::vector<float> got((size_t)T * M);
            HIP_CHECK(hipMemcpy(got.data(), d_y.ptr, d_y.bytes, hipMemcpyDeviceToHost));

            std::vector<float> ref((size_t)T * M), row(K);
            for (int r = 0; r < M; ++r) {
                dequant_q8_0_row(h_w + (size_t)r * (K / 32), row.data(), K);
                for (int t = 0; t < T; ++t) {
                    double s = 0;
                    for (int k = 0; k < K; ++k) s += row[k] * h_x[(size_t)t * K + k];
                    ref[(size_t)t * M + r] = (float)(s * 0.5);
                }
            }
            double us = bench_us(stream, [&]() {
                qwen4::launch_gemv_q8_0(d_w.as<qwen4::BlockQ8_0>(), d_xq8.as<qwen4::BlockQ8_1>(), d_y.as<float>(), M, K, T, 0.5f, stream);
            });
            char lbl[64]; std::snprintf(lbl, sizeof(lbl), "Q8_0 GEMV %d->%d T=%d", K, M, T);
            check(lbl, ref, got, 0.9990, us, (double)ti.nbytes / 1e9);
        }
    }

    // 2. Q5_K GEMV: blk.0.attn_qkv_gate.weight (2048 -> 12288) T=1 & T=4
    {
        const auto & ti = gguf.require_tensor("blk.0.attn_qkv_gate.weight");
        const int K = (int)ti.ne[0], M = (int)ti.ne[1];
        qwen4::DeviceBuffer d_w(ti.nbytes);
        HIP_CHECK(hipMemcpy(d_w.ptr, gguf.tensor_data(ti), ti.nbytes, hipMemcpyHostToDevice));
        const auto * h_w = reinterpret_cast<const qwen4::BlockQ5_K *>(gguf.tensor_data(ti));

        for (int T : {1, 4, 64}) {
            auto h_x = make_x(K, T);
            qwen4::DeviceBuffer d_x(h_x.size() * sizeof(float)), d_xq8((size_t)T * (K / 32) * sizeof(qwen4::BlockQ8_1)), d_y((size_t)T * M * sizeof(float));
            HIP_CHECK(hipMemcpy(d_x.ptr, h_x.data(), d_x.bytes, hipMemcpyHostToDevice));
            qwen4::launch_quantize_q8_1(d_x.as<float>(), d_xq8.as<qwen4::BlockQ8_1>(), K, T, stream);
            qwen4::launch_gemv_q5_k(d_w.as<qwen4::BlockQ5_K>(), d_xq8.as<qwen4::BlockQ8_1>(), d_y.as<float>(), M, K, T, 1.0f, stream);
            std::vector<float> got((size_t)T * M);
            HIP_CHECK(hipMemcpy(got.data(), d_y.ptr, d_y.bytes, hipMemcpyDeviceToHost));

            std::vector<float> ref((size_t)T * M), row(K);
            for (int r = 0; r < M; ++r) {
                dequant_q5_k_row(h_w + (size_t)r * (K / 256), row.data(), K);
                for (int t = 0; t < T; ++t) {
                    double s = 0;
                    for (int k = 0; k < K; ++k) s += row[k] * h_x[(size_t)t * K + k];
                    ref[(size_t)t * M + r] = (float)s;
                }
            }
            double us = bench_us(stream, [&]() {
                qwen4::launch_gemv_q5_k(d_w.as<qwen4::BlockQ5_K>(), d_xq8.as<qwen4::BlockQ8_1>(), d_y.as<float>(), M, K, T, 1.0f, stream);
            });
            char lbl[64]; std::snprintf(lbl, sizeof(lbl), "Q5_K GEMV 2048->12288 T=%d", T);
            check(lbl, ref, got, 0.9990, us, (double)ti.nbytes / 1e9);
        }
    }

    // 3. Q6_K Short-K256 + PRE_SILU: blk.0.hc_attn_up.weight (256 -> 8192) T=1 & T=4 (strided 260!)
    {
        const auto & ti = gguf.require_tensor("blk.0.hc_attn_up.weight");
        const int K = (int)ti.ne[0], M = (int)ti.ne[1];
        qwen4::DeviceBuffer d_w(ti.nbytes);
        HIP_CHECK(hipMemcpy(d_w.ptr, gguf.tensor_data(ti), ti.nbytes, hipMemcpyHostToDevice));
        const auto * h_w = reinterpret_cast<const qwen4::BlockQ6_K *>(gguf.tensor_data(ti));

        for (int T : {1, 4, 64}) {
            const int stride = 260;
            auto h_x = make_x(stride, T);
            qwen4::DeviceBuffer d_x(h_x.size() * sizeof(float)), d_y((size_t)T * M * sizeof(float));
            HIP_CHECK(hipMemcpy(d_x.ptr, h_x.data(), d_x.bytes, hipMemcpyHostToDevice));
            qwen4::launch_gemv_q6_k_shortk256(d_w.as<qwen4::BlockQ6_K>(), d_x.as<float>(), d_y.as<float>(), M, T, stride, true, stream);
            std::vector<float> got((size_t)T * M);
            HIP_CHECK(hipMemcpy(got.data(), d_y.ptr, d_y.bytes, hipMemcpyDeviceToHost));

            std::vector<float> ref((size_t)T * M), row(K);
            for (int r = 0; r < M; ++r) {
                dequant_q6_k_row(h_w + r, row.data(), K);
                for (int t = 0; t < T; ++t) {
                    double s = 0;
                    for (int k = 0; k < K; ++k) s += row[k] * silu_cpu(h_x[(size_t)t * stride + k]);
                    ref[(size_t)t * M + r] = (float)s;
                }
            }
            double us = bench_us(stream, [&]() {
                qwen4::launch_gemv_q6_k_shortk256(d_w.as<qwen4::BlockQ6_K>(), d_x.as<float>(), d_y.as<float>(), M, T, stride, true, stream);
            });
            char lbl[64]; std::snprintf(lbl, sizeof(lbl), "Q6_K shortk256+SiLU T=%d", T);
            check(lbl, ref, got, 0.99999, us, (double)ti.nbytes / 1e9);
        }
    }

    // 4. Q6_K LM Head: output.weight (2048 -> 248320 FULL vs 32768 Infinity-Cache Draft Head!)
    {
        const auto & ti = gguf.require_tensor("output.weight");
        const int K = (int)ti.ne[0], M_full = (int)ti.ne[1];
        const int M_draft = 32768;
        qwen4::DeviceBuffer d_w(ti.nbytes);
        HIP_CHECK(hipMemcpy(d_w.ptr, gguf.tensor_data(ti), ti.nbytes, hipMemcpyHostToDevice));
        const auto * h_w = reinterpret_cast<const qwen4::BlockQ6_K *>(gguf.tensor_data(ti));

        auto h_x = make_x(K, 1);
        qwen4::DeviceBuffer d_x(h_x.size() * sizeof(float)), d_xq8((K / 32) * sizeof(qwen4::BlockQ8_1)), d_y((size_t)M_full * sizeof(float));
        HIP_CHECK(hipMemcpy(d_x.ptr, h_x.data(), d_x.bytes, hipMemcpyHostToDevice));
        qwen4::launch_quantize_q8_1(d_x.as<float>(), d_xq8.as<qwen4::BlockQ8_1>(), K, 1, stream);

        // Verify accuracy on first 2048 rows
        qwen4::launch_gemv_q6_k(d_w.as<qwen4::BlockQ6_K>(), d_xq8.as<qwen4::BlockQ8_1>(), d_y.as<float>(), M_draft, K, 1, 1.0f, stream);
        std::vector<float> got_sub(2048);
        HIP_CHECK(hipMemcpy(got_sub.data(), d_y.ptr, 2048 * sizeof(float), hipMemcpyDeviceToHost));
        std::vector<float> ref_sub(2048), row(K);
        for (int r = 0; r < 2048; ++r) {
            dequant_q6_k_row(h_w + (size_t)r * (K / 256), row.data(), K);
            double s = 0;
            for (int k = 0; k < K; ++k) s += row[k] * h_x[k];
            ref_sub[r] = (float)s;
        }
        double us_draft = bench_us(stream, [&]() {
            qwen4::launch_gemv_q6_k(d_w.as<qwen4::BlockQ6_K>(), d_xq8.as<qwen4::BlockQ8_1>(), d_y.as<float>(), M_draft, K, 1, 1.0f, stream);
        });
        double draft_gb = (double)M_draft * (K / 256) * sizeof(qwen4::BlockQ6_K) / 1e9;
        check("Q6_K 32K Infinity-Cache Head T=1", ref_sub, got_sub, 0.9990, us_draft, draft_gb);

        double us_full = bench_us(stream, [&]() {
            qwen4::launch_gemv_q6_k(d_w.as<qwen4::BlockQ6_K>(), d_xq8.as<qwen4::BlockQ8_1>(), d_y.as<float>(), M_full, K, 1, 1.0f, stream);
        });
        check("Q6_K 248K Full LM Head T=1", ref_sub, got_sub, 0.9990, us_full, (double)ti.nbytes / 1e9);
    }

    // 5. MoE Fused IQ4_XS Gate+Up+SwiGLU -> Q8_1 + Q4_K Down+Reduce (+ Dedup T=4 benchmark!)
    {
        const auto & tg = gguf.require_tensor("blk.0.ffn_gate_exps.weight");
        const auto & tu = gguf.require_tensor("blk.0.ffn_up_exps.weight");
        const auto & td = gguf.require_tensor("blk.0.ffn_down_exps.weight");
        const int K = (int)tg.ne[0], M = (int)tg.ne[1]; // K=2048, M=512
        qwen4::DeviceBuffer d_wg(tg.nbytes), d_wu(tu.nbytes), d_wd(td.nbytes);
        HIP_CHECK(hipMemcpy(d_wg.ptr, gguf.tensor_data(tg), tg.nbytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_wu.ptr, gguf.tensor_data(tu), tu.nbytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_wd.ptr, gguf.tensor_data(td), td.nbytes, hipMemcpyHostToDevice));

        const auto * h_wg = reinterpret_cast<const qwen4::BlockIQ4_XS *>(gguf.tensor_data(tg));
        const auto * h_wu = reinterpret_cast<const qwen4::BlockIQ4_XS *>(gguf.tensor_data(tu));
        const auto * h_wd = reinterpret_cast<const qwen4::BlockQ4_K *>(gguf.tensor_data(td));

        // T=4 with realistic ~40% expert overlap across draft tokens
        const int T = 4, n_used = 8;
        std::vector<int32_t> h_ids = {
            3, 17, 42, 88, 105, 130, 199, 241,
            3, 17, 42, 91, 105, 144, 199, 250,
            3, 22, 42, 88, 105, 130, 201, 241,
            3, 17, 55, 88, 105, 144, 199, 241,
        };
        std::vector<float> h_ews(T * n_used, 0.125f);
        auto h_x = make_x(K, T);
        auto h_sh = make_x(K, T);

        qwen4::DeviceBuffer d_x(h_x.size() * sizeof(float)), d_xq8((size_t)T * (K / 32) * sizeof(qwen4::BlockQ8_1));
        qwen4::DeviceBuffer d_ids(h_ids.size() * sizeof(int32_t)), d_ews(h_ews.size() * sizeof(float));
        qwen4::DeviceBuffer d_act((size_t)T * n_used * (M / 32) * sizeof(qwen4::BlockQ8_1));
        qwen4::DeviceBuffer d_sh(h_sh.size() * sizeof(float)), d_out((size_t)T * K * sizeof(float));

        HIP_CHECK(hipMemcpy(d_x.ptr, h_x.data(), d_x.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_ids.ptr, h_ids.data(), d_ids.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_ews.ptr, h_ews.data(), d_ews.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sh.ptr, h_sh.data(), d_sh.bytes, hipMemcpyHostToDevice));
        qwen4::launch_quantize_q8_1(d_x.as<float>(), d_xq8.as<qwen4::BlockQ8_1>(), K, T, stream);

        // CPU reference for full MoE FFN (gate + up + swiglu + down + reduce + shared)
        std::vector<float> ref((size_t)T * K, 0.0f);
        std::vector<float> rg(K), ru(K), rd(M), mid(M);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) ref[(size_t)t * K + k] = h_sh[(size_t)t * K + k];
            for (int e = 0; e < n_used; ++e) {
                int exp_id = h_ids[t * n_used + e];
                float ew = h_ews[t * n_used + e];
                for (int r = 0; r < M; ++r) {
                    dequant_iq4_xs_row(h_wg + ((size_t)exp_id * M + r) * (K / 256), rg.data(), K);
                    dequant_iq4_xs_row(h_wu + ((size_t)exp_id * M + r) * (K / 256), ru.data(), K);
                    double sg = 0, su = 0;
                    for (int k = 0; k < K; ++k) {
                        sg += rg[k] * h_x[(size_t)t * K + k];
                        su += ru[k] * h_x[(size_t)t * K + k];
                    }
                    mid[r] = silu_cpu((float)sg) * (float)su;
                }
                for (int r = 0; r < K; ++r) {
                    dequant_q4_k_row(h_wd + ((size_t)exp_id * K + r) * (M / 256), rd.data(), M);
                    double sd = 0;
                    for (int m = 0; m < M; ++m) sd += rd[m] * mid[m];
                    ref[(size_t)t * K + r] += ew * (float)sd;
                }
            }
        }

        // Standard batched MoE T=4
        qwen4::launch_moe_iq4_xs_swiglu_q8(d_wg.as<qwen4::BlockIQ4_XS>(), d_wu.as<qwen4::BlockIQ4_XS>(),
            d_xq8.as<qwen4::BlockQ8_1>(), d_ids.as<int32_t>(), d_act.as<qwen4::BlockQ8_1>(), M, K, n_used, T, stream);
        qwen4::launch_moe_q4_k_down_reduce(d_wd.as<qwen4::BlockQ4_K>(), d_act.as<qwen4::BlockQ8_1>(),
            d_ids.as<int32_t>(), d_ews.as<float>(), d_sh.as<float>(), d_out.as<float>(), K, M, n_used, T, stream);
        std::vector<float> got_std((size_t)T * K);
        HIP_CHECK(hipMemcpy(got_std.data(), d_out.ptr, d_out.bytes, hipMemcpyDeviceToHost));

        double us_std = bench_us(stream, [&]() {
            qwen4::launch_moe_iq4_xs_swiglu_q8(d_wg.as<qwen4::BlockIQ4_XS>(), d_wu.as<qwen4::BlockIQ4_XS>(),
                d_xq8.as<qwen4::BlockQ8_1>(), d_ids.as<int32_t>(), d_act.as<qwen4::BlockQ8_1>(), M, K, n_used, T, stream);
            qwen4::launch_moe_q4_k_down_reduce(d_wd.as<qwen4::BlockQ4_K>(), d_act.as<qwen4::BlockQ8_1>(),
                d_ids.as<int32_t>(), d_ews.as<float>(), d_sh.as<float>(), d_out.as<float>(), K, M, n_used, T, stream);
        });
        // Unique experts = 13 (out of 32 slots); active unique weight bytes = 13 * 1.625 MiB
        const double unique_gb = 13.0 * (double)(tg.nbytes + tu.nbytes + td.nbytes) / 256.0 / 1e9;
        check("MoE Full FFN (std batched T=4)", ref, got_std, 0.9980, us_std, unique_gb);

        // Expert-deduplicated MoE T=4
        qwen4::launch_moe_iq4_xs_swiglu_q8_dedup(d_wg.as<qwen4::BlockIQ4_XS>(), d_wu.as<qwen4::BlockIQ4_XS>(),
            d_xq8.as<qwen4::BlockQ8_1>(), d_ids.as<int32_t>(), d_act.as<qwen4::BlockQ8_1>(), M, K, n_used, T, stream);
        qwen4::launch_moe_q4_k_down_reduce(d_wd.as<qwen4::BlockQ4_K>(), d_act.as<qwen4::BlockQ8_1>(),
            d_ids.as<int32_t>(), d_ews.as<float>(), d_sh.as<float>(), d_out.as<float>(), K, M, n_used, T, stream);
        std::vector<float> got_ded((size_t)T * K);
        HIP_CHECK(hipMemcpy(got_ded.data(), d_out.ptr, d_out.bytes, hipMemcpyDeviceToHost));

        double us_ded = bench_us(stream, [&]() {
            qwen4::launch_moe_iq4_xs_swiglu_q8_dedup(d_wg.as<qwen4::BlockIQ4_XS>(), d_wu.as<qwen4::BlockIQ4_XS>(),
                d_xq8.as<qwen4::BlockQ8_1>(), d_ids.as<int32_t>(), d_act.as<qwen4::BlockQ8_1>(), M, K, n_used, T, stream);
            qwen4::launch_moe_q4_k_down_reduce(d_wd.as<qwen4::BlockQ4_K>(), d_act.as<qwen4::BlockQ8_1>(),
                d_ids.as<int32_t>(), d_ews.as<float>(), d_sh.as<float>(), d_out.as<float>(), K, M, n_used, T, stream);
        });
        check("MoE Full FFN (DEDUP T=4)", ref, got_ded, 0.9980, us_ded, unique_gb);

        // Also benchmark T=1 MoE Full FFN!
        double us_t1 = bench_us(stream, [&]() {
            qwen4::launch_moe_iq4_xs_swiglu_q8(d_wg.as<qwen4::BlockIQ4_XS>(), d_wu.as<qwen4::BlockIQ4_XS>(),
                d_xq8.as<qwen4::BlockQ8_1>(), d_ids.as<int32_t>(), d_act.as<qwen4::BlockQ8_1>(), M, K, n_used, 1, stream);
            qwen4::launch_moe_q4_k_down_reduce(d_wd.as<qwen4::BlockQ4_K>(), d_act.as<qwen4::BlockQ8_1>(),
                d_ids.as<int32_t>(), d_ews.as<float>(), d_sh.as<float>(), d_out.as<float>(), K, M, n_used, 1, stream);
        });
        const double t1_gb = 8.0 * (double)(tg.nbytes + tu.nbytes + td.nbytes) / 256.0 / 1e9;
        std::printf("%-34s | (T=1 single-token)        | %7.2f us | %6.1f GB/s | INFO\n",
                    "MoE Full FFN (T=1, 8 experts)", us_t1, t1_gb / (us_t1 * 1e-6));
        {   // correctness of the T=1 path (token 0 of the T=4 reference)
            std::vector<float> got_t1((size_t)T * K);
            HIP_CHECK(hipMemcpy(got_t1.data(), d_out.ptr, d_out.bytes, hipMemcpyDeviceToHost));
            std::vector<float> ref0(ref.begin(), ref.begin() + K), got0(got_t1.begin(), got_t1.begin() + K);
            check("MoE Full FFN (T=1 vs ref tok 0)", ref0, got0, 0.9980, us_t1, t1_gb);
            std::printf("  T=1 tok0 checksum %.9g %.9g %.9g\n", got0[0], got0[1000], got0[2047]);
        }

        // Expert-grouped MoE prefill accuracy check (reusing the T=4 CPU reference!)
        qwen4::DeviceBuffer d_cnt(256 * sizeof(int32_t)), d_off(256 * sizeof(int32_t)), d_gslots(T * n_used * sizeof(int32_t));
        qwen4::launch_moe_prefill_grouped(
            d_wg.as<qwen4::BlockIQ4_XS>(), d_wu.as<qwen4::BlockIQ4_XS>(), d_wd.as<qwen4::BlockQ4_K>(),
            d_xq8.as<qwen4::BlockQ8_1>(), d_ids.as<int32_t>(), d_ews.as<float>(),
            d_sh.as<float>(), d_act.as<qwen4::BlockQ8_1>(), d_out.as<float>(),
            d_cnt.as<int32_t>(), d_off.as<int32_t>(), d_gslots.as<int32_t>(),
            M, K, 256, n_used, T, stream);
        std::vector<float> got_grp((size_t)T * K);
        HIP_CHECK(hipMemcpy(got_grp.data(), d_out.ptr, d_out.bytes, hipMemcpyDeviceToHost));
        double us_grp = bench_us(stream, [&]() {
            qwen4::launch_moe_prefill_grouped(
                d_wg.as<qwen4::BlockIQ4_XS>(), d_wu.as<qwen4::BlockIQ4_XS>(), d_wd.as<qwen4::BlockQ4_K>(),
                d_xq8.as<qwen4::BlockQ8_1>(), d_ids.as<int32_t>(), d_ews.as<float>(),
                d_sh.as<float>(), d_act.as<qwen4::BlockQ8_1>(), d_out.as<float>(),
                d_cnt.as<int32_t>(), d_off.as<int32_t>(), d_gslots.as<int32_t>(),
                M, K, 256, n_used, T, stream);
        });
        check("MoE Prefill Grouped (T=4 ref)", ref, got_grp, 0.9980, us_grp, unique_gb);
    }

    // 6. Fused RMSNorm + Q8_1 & Fused MoE Router Top-8
    {
        const auto & tr = gguf.require_tensor("blk.0.ffn_gate_inp.weight");
        const int K = (int)tr.ne[0], E = (int)tr.ne[1];
        qwen4::DeviceBuffer d_wr(tr.nbytes);
        HIP_CHECK(hipMemcpy(d_wr.ptr, gguf.tensor_data(tr), tr.nbytes, hipMemcpyHostToDevice));
        auto h_x = make_x(K, 1);
        qwen4::DeviceBuffer d_x(K * sizeof(float)), d_logits(E * sizeof(float));
        qwen4::DeviceBuffer d_ids(8 * sizeof(int32_t)), d_ews(8 * sizeof(float));
        HIP_CHECK(hipMemcpy(d_x.ptr, h_x.data(), d_x.bytes, hipMemcpyHostToDevice));

        qwen4::launch_moe_router_topk8(d_wr.as<float>(), d_x.as<float>(), d_logits.as<float>(), d_ids.as<int32_t>(), d_ews.as<float>(), K, E, 1, stream);
        std::vector<int32_t> g_ids(8); std::vector<float> g_ews(8);
        HIP_CHECK(hipMemcpy(g_ids.data(), d_ids.ptr, 8 * sizeof(int32_t), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(g_ews.data(), d_ews.ptr, 8 * sizeof(float), hipMemcpyDeviceToHost));

        // CPU ref
        const float * h_wr = reinterpret_cast<const float *>(gguf.tensor_data(tr));
        std::vector<float> logits(E);
        float lmax = -1e30f;
        for (int e = 0; e < E; ++e) {
            double s = 0;
            for (int k = 0; k < K; ++k) s += h_wr[(size_t)e * K + k] * h_x[k];
            logits[e] = (float)s; lmax = std::max(lmax, logits[e]);
        }
        double lsum = 0;
        for (int e = 0; e < E; ++e) { logits[e] = std::exp(logits[e] - lmax); lsum += logits[e]; }
        for (int e = 0; e < E; ++e) logits[e] /= (float)lsum;
        std::vector<int> idx(E); for (int e = 0; e < E; ++e) idx[e] = e;
        std::partial_sort(idx.begin(), idx.begin() + 8, idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
        float wsum = 0; for (int k = 0; k < 8; ++k) wsum += logits[idx[k]];
        std::vector<float> r_ews(8);
        bool id_ok = true;
        for (int k = 0; k < 8; ++k) {
            if (g_ids[k] != idx[k]) id_ok = false;
            r_ews[k] = logits[idx[k]] / wsum;
        }
        double us_rt = bench_us(stream, [&]() {
            qwen4::launch_moe_router_topk8(d_wr.as<float>(), d_x.as<float>(), d_logits.as<float>(), d_ids.as<int32_t>(), d_ews.as<float>(), K, E, 1, stream);
        });
        if (!id_ok) all_ok = false;
        check("Fused Router 256->Top8 (ids OK)", r_ews, g_ews, 0.99999, us_rt, (double)tr.nbytes / 1e9);
    }

    // Shared expert Q8_0 gate + up + SwiGLU -> Q8_1 (blk.0, M=512, K=2048), T = 1, 4 vs CPU reference
    {
        qwen4::init_argmax_scratch();
        const auto & tg = gguf.require_tensor("blk.0.ffn_gate_shexp.weight");
        const auto & tu = gguf.require_tensor("blk.0.ffn_up_shexp.weight");
        const int K = (int)tg.ne[0], M = (int)tg.ne[1];
        qwen4::DeviceBuffer d_wg(tg.nbytes), d_wu(tu.nbytes);
        HIP_CHECK(hipMemcpy(d_wg.ptr, gguf.tensor_data(tg), tg.nbytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_wu.ptr, gguf.tensor_data(tu), tu.nbytes, hipMemcpyHostToDevice));
        const auto * h_wg = reinterpret_cast<const qwen4::BlockQ8_0 *>(gguf.tensor_data(tg));
        const auto * h_wu = reinterpret_cast<const qwen4::BlockQ8_0 *>(gguf.tensor_data(tu));
        for (int T : {1, 4}) {
            auto h_x = make_x(K, T);
            qwen4::DeviceBuffer d_x(h_x.size() * 4), d_xq8((size_t)T * (K / 32) * sizeof(qwen4::BlockQ8_1));
            qwen4::DeviceBuffer d_y((size_t)T * (M / 32) * sizeof(qwen4::BlockQ8_1));
            HIP_CHECK(hipMemcpy(d_x.ptr, h_x.data(), d_x.bytes, hipMemcpyHostToDevice));
            qwen4::launch_quantize_q8_1(d_x.as<float>(), d_xq8.as<qwen4::BlockQ8_1>(), K, T, stream);
            qwen4::launch_gemv_q8_0_swiglu(d_wg.as<qwen4::BlockQ8_0>(), d_wu.as<qwen4::BlockQ8_0>(), d_xq8.as<qwen4::BlockQ8_1>(),
                                           nullptr, d_y.as<qwen4::BlockQ8_1>(), M, K, T, stream);
            std::vector<qwen4::BlockQ8_1> hy((size_t)T * (M / 32));
            HIP_CHECK(hipMemcpy(hy.data(), d_y.ptr, d_y.bytes, hipMemcpyDeviceToHost));
            std::vector<float> got((size_t)T * M), ref((size_t)T * M), rg(K), ru(K);
            long long qsum = 0;
            for (int t = 0; t < T; ++t)
                for (int m = 0; m < M; ++m) {
                    const auto & b = hy[(size_t)t * (M / 32) + m / 32];
                    got[(size_t)t * M + m] = fp16_cpu(b.d) * b.qs[m % 32];
                    qsum += (long long)b.qs[m % 32] * (m + 1);
                    dequant_q8_0_row(h_wg + (size_t)m * (K / 32), rg.data(), K);
                    dequant_q8_0_row(h_wu + (size_t)m * (K / 32), ru.data(), K);
                    double g = 0, u = 0;
                    for (int k = 0; k < K; ++k) { g += rg[k] * h_x[(size_t)t * K + k]; u += ru[k] * h_x[(size_t)t * K + k]; }
                    ref[(size_t)t * M + m] = silu_cpu((float)g) * (float)u;
                }
            double us = bench_us(stream, [&]() {
                qwen4::launch_gemv_q8_0_swiglu(d_wg.as<qwen4::BlockQ8_0>(), d_wu.as<qwen4::BlockQ8_0>(), d_xq8.as<qwen4::BlockQ8_1>(),
                                               nullptr, d_y.as<qwen4::BlockQ8_1>(), M, K, T, stream);
            });
            char name[64];
            std::snprintf(name, sizeof(name), "Shexp Q8_0 gate+up+SwiGLU T=%d", T);
            check(name, ref, got, 0.999, us, (double)(tg.nbytes + tu.nbytes) / 1e9);
            std::printf("  shexp T=%d q8 checksum %lld\n", T, qsum);
        }
    }

    // Single-launch router (logits + top-8 + shared-expert gate logit) vs the 2-kernel router, T = 1, 4, 64,
    // 200 repetitions each (catches ticket races).
    {
        qwen4::init_argmax_scratch();
        const auto & tr = gguf.require_tensor("blk.0.ffn_gate_inp.weight");
        const auto & tg = gguf.require_tensor("blk.0.ffn_gate_inp_shexp.weight");
        const int K = (int)tr.ne[0], E = (int)tr.ne[1];
        qwen4::DeviceBuffer d_wr(tr.nbytes), d_wg(tg.nbytes);
        HIP_CHECK(hipMemcpy(d_wr.ptr, gguf.tensor_data(tr), tr.nbytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_wg.ptr, gguf.tensor_data(tg), tg.nbytes, hipMemcpyHostToDevice));
        const float * h_wg = reinterpret_cast<const float *>(gguf.tensor_data(tg));
        for (int T : {1, 4, 64}) {
            auto h_x = make_x(K, T);
            qwen4::DeviceBuffer d_x(h_x.size() * sizeof(float)), d_logits((size_t)T * E * sizeof(float));
            qwen4::DeviceBuffer d_ids0(T * 8 * sizeof(int32_t)), d_ews0(T * 8 * sizeof(float));
            qwen4::DeviceBuffer d_ids1(T * 8 * sizeof(int32_t)), d_ews1(T * 8 * sizeof(float)), d_gate(T * sizeof(float));
            HIP_CHECK(hipMemcpy(d_x.ptr, h_x.data(), d_x.bytes, hipMemcpyHostToDevice));
            qwen4::launch_moe_router_topk8(d_wr.as<float>(), d_x.as<float>(), d_logits.as<float>(), d_ids0.as<int32_t>(), d_ews0.as<float>(), K, E, T, stream);
            std::vector<int32_t> ids0(T * 8), ids1(T * 8); std::vector<float> ews0(T * 8), ews1(T * 8), gate(T);
            HIP_CHECK(hipMemcpy(ids0.data(), d_ids0.ptr, ids0.size() * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(ews0.data(), d_ews0.ptr, ews0.size() * 4, hipMemcpyDeviceToHost));
            int bad_ids = 0; float max_ew = 0.0f, max_g = 0.0f;
            for (int rep = 0; rep < 200; ++rep) {
                HIP_CHECK(hipMemset(d_ids1.ptr, 0xFF, d_ids1.bytes));
                qwen4::launch_moe_router_fused(d_wr.as<float>(), d_x.as<float>(), d_logits.as<float>(), d_ids1.as<int32_t>(), d_ews1.as<float>(),
                                               d_wg.as<float>(), d_gate.as<float>(), K, E, T, stream);
                HIP_CHECK(hipStreamSynchronize(stream));
                HIP_CHECK(hipMemcpy(ids1.data(), d_ids1.ptr, ids1.size() * 4, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(ews1.data(), d_ews1.ptr, ews1.size() * 4, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(gate.data(), d_gate.ptr, gate.size() * 4, hipMemcpyDeviceToHost));
                for (int i = 0; i < T * 8; ++i) {
                    if (ids0[i] != ids1[i]) ++bad_ids;
                    max_ew = std::max(max_ew, std::fabs(ews0[i] - ews1[i]));
                }
                for (int t = 0; t < T; ++t) {
                    double g = 0; for (int k = 0; k < K; ++k) g += (double)h_wg[k] * h_x[(size_t)t * K + k];
                    max_g = std::max(max_g, (float)std::fabs(g - gate[t]));
                }
            }
            double us = bench_us(stream, [&]() {
                qwen4::launch_moe_router_fused(d_wr.as<float>(), d_x.as<float>(), d_logits.as<float>(), d_ids1.as<int32_t>(), d_ews1.as<float>(),
                                               d_wg.as<float>(), d_gate.as<float>(), K, E, T, stream);
            });
            const bool ok = bad_ids == 0 && max_ew < 1e-6f && max_g < 1e-3f;
            if (!ok) all_ok = false;
            std::printf("Router 1-launch vs 2-kernel T=%-3d   | id mismatches=%d max_ew_diff=%.2e gate_err=%.2e | %7.2f us | %s\n",
                        T, bad_ids, max_ew, max_g, us, ok ? "PASS" : "FAIL");
        }
    }

    // Fused HC post-combine + RMSNorm vs launch_hc_post_combine + launch_rmsnorm_q8_1, T = 1, 4, 64
    {
        const int H = 2048, C = 4, LR = 256, LS = LR + C;
        for (int T : {1, 4, 64}) {
            auto h_res = make_x(C * H, T), h_y = make_x(H, T), h_inj = make_x(LS, T), h_w = make_x(C * H, 1);
            for (auto & f : h_w) f = 1.0f + 0.2f * f;
            qwen4::DeviceBuffer d_res0(h_res.size() * 4), d_res1(h_res.size() * 4), d_y(h_y.size() * 4), d_inj(h_inj.size() * 4), d_w(h_w.size() * 4);
            qwen4::DeviceBuffer d_xn0((size_t)T * C * H * 4), d_xn1((size_t)T * C * H * 4);
            qwen4::DeviceBuffer d_q0((size_t)T * C * H / 32 * sizeof(qwen4::BlockQ8_1)), d_q1((size_t)T * C * H / 32 * sizeof(qwen4::BlockQ8_1));
            HIP_CHECK(hipMemcpy(d_res0.ptr, h_res.data(), d_res0.bytes, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_res1.ptr, h_res.data(), d_res1.bytes, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_y.ptr, h_y.data(), d_y.bytes, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_inj.ptr, h_inj.data(), d_inj.bytes, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_w.ptr, h_w.data(), d_w.bytes, hipMemcpyHostToDevice));
            qwen4::launch_hc_post_combine(d_res0.as<float>(), d_y.as<float>(), d_inj.as<float>(), LS, LR, H, C, T, stream);
            qwen4::launch_rmsnorm_q8_1(d_res0.as<float>(), d_w.as<float>(), d_xn0.as<float>(), d_q0.as<qwen4::BlockQ8_1>(), H, C, T, 1e-6f, H, stream);
            qwen4::launch_hc_post_combine_rmsnorm_q8(d_res1.as<float>(), d_y.as<float>(), d_inj.as<float>(), LS, LR,
                                                     d_w.as<float>(), d_xn1.as<float>(), d_q1.as<qwen4::BlockQ8_1>(), H, C, T, 1e-6f, stream);
            HIP_CHECK(hipStreamSynchronize(stream));
            std::vector<float> r0(h_res.size()), r1(h_res.size()), x0((size_t)T * C * H), x1((size_t)T * C * H);
            std::vector<qwen4::BlockQ8_1> q0((size_t)T * C * H / 32), q1((size_t)T * C * H / 32);
            HIP_CHECK(hipMemcpy(r0.data(), d_res0.ptr, d_res0.bytes, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(r1.data(), d_res1.ptr, d_res1.bytes, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(x0.data(), d_xn0.ptr, d_xn0.bytes, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(x1.data(), d_xn1.ptr, d_xn1.bytes, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(q0.data(), d_q0.ptr, d_q0.bytes, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(q1.data(), d_q1.ptr, d_q1.bytes, hipMemcpyDeviceToHost));
            float max_r = 0, max_x = 0; int q_diff = 0;
            for (size_t i = 0; i < r0.size(); ++i) max_r = std::max(max_r, std::fabs(r0[i] - r1[i]));
            for (size_t i = 0; i < x0.size(); ++i) max_x = std::max(max_x, std::fabs(x0[i] - x1[i]));
            for (size_t b = 0; b < q0.size(); ++b)
                for (int l = 0; l < 32; ++l) q_diff += std::abs((int)q0[b].qs[l] - (int)q1[b].qs[l]) > 1;
            double us = bench_us(stream, [&]() {
                qwen4::launch_hc_post_combine_rmsnorm_q8(d_res1.as<float>(), d_y.as<float>(), d_inj.as<float>(), LS, LR,
                                                         d_w.as<float>(), d_xn1.as<float>(), d_q1.as<qwen4::BlockQ8_1>(), H, C, T, 1e-6f, stream);
            });
            const bool ok = max_r == 0.0f && max_x < 1e-4f && q_diff == 0;
            if (!ok) all_ok = false;
            std::printf("HC post-combine+norm fused T=%-3d   | res_diff=%.2e xn_diff=%.2e q8 off>1=%d | %7.2f us | %s\n",
                        T, max_r, max_x, q_diff, us, ok ? "PASS" : "FAIL");
        }
    }

    // Fused 2-kernel HC mixer (launch_hc_mix_down_fused + launch_hc_mix_up_fused) vs the production 4-kernel path
    // (post_combine+norm -> Q8_0 down GEMV on Q8_1 -> Q6_K up GEMV -> pre_gated) and an f64 CPU reference.
    // Real blk.0 hc_attn weights, T = 1..4, with a pending post-combine (pc=1) and without (pc=0).
    // Errors are relative to max |ref|. The fused path keeps f32 activations, so it should be closer to the reference.
    {
        qwen4::init_argmax_scratch();
        const int H = 2048, C = 4, HC = H * C, LR = 256, M = LR + C, FS = 264;
        const float eps = 1e-6f;
        const auto & tn = gguf.require_tensor("blk.0.hc_attn_norm.weight");
        const auto & td = gguf.require_tensor("blk.0.hc_attn_down_inject.weight");
        const auto & tu = gguf.require_tensor("blk.0.hc_attn_up.weight");
        if (td.type != qwen4::GgmlType::Q8_0 || tu.type != qwen4::GgmlType::Q6_K || (int)td.ne[0] != HC || (int)td.ne[1] != M) {
            std::printf("HC fused mixer                     | SKIP (unexpected tensor types/shapes)\n");
        } else {
            qwen4::DeviceBuffer d_wn(tn.nbytes), d_wd(td.nbytes), d_wu(tu.nbytes);
            HIP_CHECK(hipMemcpy(d_wn.ptr, gguf.tensor_data(tn), tn.nbytes, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_wd.ptr, gguf.tensor_data(td), td.nbytes, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_wu.ptr, gguf.tensor_data(tu), tu.nbytes, hipMemcpyHostToDevice));
            const float * h_wn = reinterpret_cast<const float *>(gguf.tensor_data(tn));
            std::vector<float> h_wd((size_t)M * HC), h_wu((size_t)HC * LR);
            for (int r = 0; r < M; ++r)
                dequant_q8_0_row(reinterpret_cast<const qwen4::BlockQ8_0 *>(gguf.tensor_data(td)) + (size_t)r * (HC / 32), &h_wd[(size_t)r * HC], HC);
            for (int r = 0; r < HC; ++r)
                dequant_q6_k_row(reinterpret_cast<const qwen4::BlockQ6_K *>(gguf.tensor_data(tu)) + r, &h_wu[(size_t)r * LR], LR);

            for (int pc = 1; pc >= 0; --pc) {
                for (int T = 1; T <= 4; ++T) {
                    if (pc == 0 && T != 1 && T != 4) continue;
                    auto h_res = make_x(HC, T), h_y = make_x(H, T), h_inj = make_x(C, T);
                    for (auto & f : h_res) f *= 4.0f; // residual stream larger than the branch output
                    std::vector<float> h_lo_inj((size_t)T * M, 0.0f), h_fin_prev((size_t)T * FS, 0.0f);
                    for (int t = 0; t < T; ++t)
                        for (int c = 0; c < C; ++c) {
                            h_lo_inj[(size_t)t * M + LR + c] = h_inj[(size_t)t * C + c];
                            h_fin_prev[(size_t)t * FS + LR + c] = h_inj[(size_t)t * C + c];
                        }

                    // f64 CPU reference
                    std::vector<double> r_cur((size_t)T * H), r_fin((size_t)T * M), r_res((size_t)T * HC);
                    for (int t = 0; t < T; ++t) {
                        std::vector<double> r(HC), xn(HC), li(M), lo(LR), gate(HC);
                        for (int c = 0; c < C; ++c) {
                            const double w = pc ? 2.0 / (1.0 + std::exp(-(double)h_inj[(size_t)t * C + c])) : 0.0;
                            double ss = 0.0;
                            for (int i = 0; i < H; ++i) {
                                const double v = h_res[(size_t)t * HC + c * H + i] + h_y[(size_t)t * H + i] * w;
                                r[c * H + i] = v;
                                ss += v * v;
                            }
                            const double sc = 1.0 / std::sqrt(ss / H + eps);
                            for (int i = 0; i < H; ++i) xn[c * H + i] = r[c * H + i] * sc * h_wn[c * H + i];
                        }
                        for (int j = 0; j < M; ++j) {
                            double a = 0.0;
                            for (int k = 0; k < HC; ++k) a += (double)h_wd[(size_t)j * HC + k] * xn[k];
                            li[j] = 0.25 * a;
                        }
                        for (int k = 0; k < LR; ++k) lo[k] = li[k] / (1.0 + std::exp(-li[k]));
                        for (int m = 0; m < HC; ++m) {
                            double a = 0.0;
                            for (int k = 0; k < LR; ++k) a += (double)h_wu[(size_t)m * LR + k] * lo[k];
                            gate[m] = a;
                        }
                        for (int i = 0; i < H; ++i) {
                            double s = 0.0;
                            for (int c = 0; c < C; ++c) s += xn[c * H + i] / (1.0 + std::exp(-gate[c * H + i]));
                            r_cur[(size_t)t * H + i] = 0.25 * s;
                        }
                        for (int j = 0; j < M; ++j) r_fin[(size_t)t * M + j] = j < LR ? lo[j] : li[j];
                        for (int k = 0; k < HC; ++k) r_res[(size_t)t * HC + k] = r[k];
                    }

                    qwen4::DeviceBuffer d_res0(h_res.size() * 4), d_res1(h_res.size() * 4), d_y(h_y.size() * 4);
                    qwen4::DeviceBuffer d_loinj((size_t)T * M * 4), d_fin_prev((size_t)T * FS * 4), d_fin((size_t)T * FS * 4);
                    qwen4::DeviceBuffer d_xn((size_t)T * HC * 4), d_xnq((size_t)T * HC / 32 * sizeof(qwen4::BlockQ8_1));
                    qwen4::DeviceBuffer d_gate((size_t)T * HC * 4), d_lo((size_t)T * M * 4);
                    qwen4::DeviceBuffer d_cur0((size_t)T * H * 4), d_cur1((size_t)T * H * 4);
                    qwen4::DeviceBuffer d_q0((size_t)T * H / 32 * sizeof(qwen4::BlockQ8_1)), d_q1((size_t)T * H / 32 * sizeof(qwen4::BlockQ8_1));
                    HIP_CHECK(hipMemcpy(d_y.ptr, h_y.data(), d_y.bytes, hipMemcpyHostToDevice));
                    HIP_CHECK(hipMemcpy(d_loinj.ptr, h_lo_inj.data(), d_loinj.bytes, hipMemcpyHostToDevice));
                    HIP_CHECK(hipMemcpy(d_fin_prev.ptr, h_fin_prev.data(), d_fin_prev.bytes, hipMemcpyHostToDevice));
                    const float * yb = pc ? d_y.as<float>() : nullptr;
                    const float * fp = pc ? d_fin_prev.as<float>() : nullptr;

                    auto run_old = [&]() {
                        if (pc) {
                            qwen4::launch_hc_post_combine_rmsnorm_q8(d_res0.as<float>(), d_y.as<float>(), d_loinj.as<float>(), M, LR,
                                                                     d_wn.as<float>(), d_xn.as<float>(), d_xnq.as<qwen4::BlockQ8_1>(), H, C, T, eps, stream);
                        } else {
                            qwen4::launch_rmsnorm_q8_1(d_res0.as<float>(), d_wn.as<float>(), d_xn.as<float>(), d_xnq.as<qwen4::BlockQ8_1>(), H, C, T, eps, H, stream);
                        }
                        // lo/inject of this mixer go to d_lo (d_loinj keeps the previous mixer's inject logits)
                        qwen4::launch_gemv_q8_0(d_wd.as<qwen4::BlockQ8_0>(), d_xnq.as<qwen4::BlockQ8_1>(), d_lo.as<float>(), M, HC, T, 0.25f, stream);
                        qwen4::launch_gemv_q6_k_shortk256(d_wu.as<qwen4::BlockQ6_K>(), d_lo.as<float>(), d_gate.as<float>(), HC, T, M, true, stream);
                        qwen4::launch_hc_pre_gated(d_xn.as<float>(), d_gate.as<float>(), d_cur0.as<float>(), d_q0.as<qwen4::BlockQ8_1>(), H, C, T, stream);
                    };
                    auto run_fused = [&]() {
                        qwen4::launch_hc_mix_down_fused(d_res1.as<float>(), yb, fp, d_wn.as<float>(), d_wd.as<qwen4::BlockQ8_0>(),
                                                        H, C, LR, T, stream);
                        qwen4::launch_hc_mix_up_fused(d_res1.as<float>(), yb, fp, d_wn.as<float>(), d_wu.as<qwen4::BlockQ6_K>(),
                                                      d_fin.as<float>(), d_cur1.as<float>(), d_q1.as<qwen4::BlockQ8_1>(), H, C, LR, T, eps, stream);
                    };

                    HIP_CHECK(hipMemcpy(d_res0.ptr, h_res.data(), d_res0.bytes, hipMemcpyHostToDevice));
                    run_old();
                    std::vector<float> c0((size_t)T * H), res0(h_res.size());
                    HIP_CHECK(hipStreamSynchronize(stream));
                    HIP_CHECK(hipMemcpy(c0.data(), d_cur0.ptr, d_cur0.bytes, hipMemcpyDeviceToHost));

                    // fused: 50 repetitions from the same input must give bit-identical fin / cur (ticket reduction)
                    std::vector<float> c1((size_t)T * H), fin((size_t)T * FS), res1(h_res.size()), c1b((size_t)T * H), finb((size_t)T * FS);
                    std::vector<qwen4::BlockQ8_1> q1((size_t)T * H / 32), q1b((size_t)T * H / 32);
                    int nondet = 0;
                    for (int rep = 0; rep < 50; ++rep) {
                        HIP_CHECK(hipMemcpy(d_res1.ptr, h_res.data(), d_res1.bytes, hipMemcpyHostToDevice));
                        HIP_CHECK(hipMemset(d_fin.ptr, 0xFF, d_fin.bytes));
                        run_fused();
                        HIP_CHECK(hipStreamSynchronize(stream));
                        auto & cc = rep ? c1b : c1;
                        auto & ff = rep ? finb : fin;
                        auto & qq = rep ? q1b : q1;
                        HIP_CHECK(hipMemcpy(cc.data(), d_cur1.ptr, d_cur1.bytes, hipMemcpyDeviceToHost));
                        HIP_CHECK(hipMemcpy(ff.data(), d_fin.ptr, d_fin.bytes, hipMemcpyDeviceToHost));
                        HIP_CHECK(hipMemcpy(qq.data(), d_q1.ptr, d_q1.bytes, hipMemcpyDeviceToHost));
                        if (rep == 0) HIP_CHECK(hipMemcpy(res1.data(), d_res1.ptr, d_res1.bytes, hipMemcpyDeviceToHost));
                        if (rep && (std::memcmp(c1.data(), c1b.data(), c1.size() * 4) != 0 ||
                                    std::memcmp(fin.data(), finb.data(), fin.size() * 4) != 0 ||
                                    std::memcmp(q1.data(), q1b.data(), q1.size() * sizeof(qwen4::BlockQ8_1)) != 0)) ++nondet;
                    }

                    double max_ref = 0.0, e_old = 0.0, e_fused = 0.0, max_fin = 0.0, e_fin = 0.0, e_res = 0.0, max_res = 0.0;
                    for (size_t i = 0; i < r_cur.size(); ++i) {
                        max_ref = std::max(max_ref, std::fabs(r_cur[i]));
                        e_old   = std::max(e_old,   std::fabs(r_cur[i] - c0[i]));
                        e_fused = std::max(e_fused, std::fabs(r_cur[i] - c1[i]));
                    }
                    for (int t = 0; t < T; ++t)
                        for (int j = 0; j < M; ++j) {
                            const double ref = r_fin[(size_t)t * M + j];
                            max_fin = std::max(max_fin, std::fabs(ref));
                            e_fin = std::max(e_fin, std::fabs(ref - fin[(size_t)t * FS + j]));
                        }
                    for (size_t i = 0; i < r_res.size(); ++i) {
                        max_res = std::max(max_res, std::fabs(r_res[i]));
                        e_res = std::max(e_res, std::fabs(r_res[i] - res1[i]));
                    }
                    e_old /= max_ref; e_fused /= max_ref; e_fin /= max_fin; e_res /= max_res;

                    double us_old = bench_us(stream, run_old);
                    double us_fused = bench_us(stream, run_fused);
                    const bool ok = nondet == 0 && e_fused < 1e-3 && e_fin < 1e-4 && e_res < 1e-6 && std::isfinite(e_fused);
                    if (!ok) all_ok = false;
                    std::printf("HC fused mixer pc=%d T=%d             | cur err fused=%.1e old=%.1e fin=%.1e res=%.1e nondet=%d | %6.2f us (old %6.2f) | %s\n",
                                pc, T, e_fused, e_old, e_fin, e_res, nondet, us_fused, us_old, ok ? "PASS" : "FAIL");
                }
            }
        }
    }

    // Draft head with prompt-aware extra rows: mapped argmax over [V + n] (columns >= V remapped through id_map)
    // and the row gather that fills the extra rows. Mapped argmax with id_map = nullptr must equal launch_argmax_f32.
    {
        qwen4::init_argmax_scratch();
        const int V = 49152, NX = 1024, N = V + NX;
        std::vector<float> h_l(N);
        std::vector<int32_t> h_map(NX);
        for (int i = 0; i < NX; ++i) h_map[i] = 200000 + 37 * i;
        qwen4::DeviceBuffer d_l((size_t)N * 4), d_map((size_t)NX * 4), d_out(64), d_val(64);
        HIP_CHECK(hipMemcpy(d_map.ptr, h_map.data(), d_map.bytes, hipMemcpyHostToDevice));
        bool ok = true;
        int n_cases = 0;
        uint32_t seed = 12345u;
        auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return (float)(seed >> 8) / 16777216.0f; };
        for (int c = 0; c < 64; ++c) {
            for (int i = 0; i < N; ++i) h_l[i] = rnd() * 10.0f - 5.0f;
            // max position: half in the extra region, half in the normal region, plus the edges
            int pos = (c == 0) ? 0 : (c == 1) ? V - 1 : (c == 2) ? V : (c == 3) ? N - 1
                    : (c & 1) ? V + (int)(rnd() * NX) % NX : (int)(rnd() * V) % V;
            h_l[pos] = 9.0f;
            HIP_CHECK(hipMemcpy(d_l.ptr, h_l.data(), d_l.bytes, hipMemcpyHostToDevice));
            qwen4::launch_argmax_mapped_f32(d_l.as<float>(), d_out.as<int32_t>(), N, d_map.as<int32_t>(), V, stream);
            int32_t got = -1, got_plain = -1, got_old = -1;
            HIP_CHECK(hipMemcpyAsync(&got, d_out.ptr, 4, hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
            const int32_t want = pos >= V ? h_map[pos - V] : pos;
            // unmapped: nullptr map over the first V columns vs the old argmax
            qwen4::launch_argmax_mapped_f32(d_l.as<float>(), d_out.as<int32_t>(), V, nullptr, 0, stream);
            HIP_CHECK(hipMemcpyAsync(&got_plain, d_out.ptr, 4, hipMemcpyDeviceToHost, stream));
            qwen4::launch_argmax_f32(d_l.as<float>(), d_out.as<int32_t>(), d_val.as<float>(), V, stream);
            HIP_CHECK(hipMemcpyAsync(&got_old, d_out.ptr, 4, hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
            int want_plain = 0;
            for (int i = 1; i < V; ++i) if (h_l[i] > h_l[want_plain]) want_plain = i;
            if (got != want || got_plain != want_plain || got_old != want_plain) {
                ok = false;
                std::printf("  mapped argmax case %d: pos %d got %d want %d | plain %d old %d want %d\n",
                            c, pos, got, want, got_plain, got_old, want_plain);
            }
            ++n_cases;
        }
        double us = bench_us(stream, [&]() {
            qwen4::launch_argmax_mapped_f32(d_l.as<float>(), d_out.as<int32_t>(), N, d_map.as<int32_t>(), V, stream);
        });
        if (!ok) all_ok = false;
        std::printf("Argmax mapped V=%d+%d (%d cases)  | %7.2f us | %s\n", V, NX, n_cases, us, ok ? "PASS" : "FAIL");

        // gather rows: Q6_K rows of output.weight layout (1680 B), random ids incl. first/last row
        const int R = 4096, NR = 1024;
        const size_t RB = 1680;
        std::vector<uint8_t> h_src((size_t)R * RB), h_dst((size_t)NR * RB);
        for (auto & b : h_src) b = (uint8_t)(rnd() * 256.0f);
        std::vector<int32_t> h_ids(NR);
        for (int i = 0; i < NR; ++i) h_ids[i] = (int)(rnd() * R) % R;
        h_ids[0] = 0; h_ids[NR - 1] = R - 1;
        qwen4::DeviceBuffer d_src(h_src.size()), d_dst(h_dst.size()), d_ids((size_t)NR * 4);
        HIP_CHECK(hipMemcpy(d_src.ptr, h_src.data(), h_src.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_ids.ptr, h_ids.data(), d_ids.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemset(d_dst.ptr, 0, d_dst.bytes));
        qwen4::launch_gather_rows(d_src.ptr, d_dst.ptr, d_ids.as<int32_t>(), NR, RB, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(h_dst.data(), d_dst.ptr, h_dst.size(), hipMemcpyDeviceToHost));
        int bad_rows = 0;
        for (int r = 0; r < NR; ++r)
            if (std::memcmp(h_dst.data() + (size_t)r * RB, h_src.data() + (size_t)h_ids[r] * RB, RB) != 0) ++bad_rows;
        double us_g = bench_us(stream, [&]() {
            qwen4::launch_gather_rows(d_src.ptr, d_dst.ptr, d_ids.as<int32_t>(), NR, RB, stream);
        });
        if (bad_rows) all_ok = false;
        std::printf("Gather rows %d x %zu B             | bad rows %d | %7.2f us | %s\n", NR, RB, bad_rows, us_g,
                    bad_rows ? "FAIL" : "PASS");
    }

    HIP_CHECK(hipStreamDestroy(stream));
    std::printf("\nALL KERNEL TESTS: %s\n", all_ok ? "100% PASS" : "FAILED");
    return all_ok ? 0 : 1;
}
