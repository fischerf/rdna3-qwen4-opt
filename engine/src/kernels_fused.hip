#include "qwen4/kernels.hpp"
#include "qwen4/hip_check.hpp"

#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace qwen4 {

namespace {

__constant__ int8_t kIq4nlValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ uint16_t f32_to_fp16(float f) {
    __half hh = __float2half(f);
    uint16_t u;
    memcpy(&u, &hh, sizeof(u));
    return u;
}

__device__ __forceinline__ float warp_sum32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float warp_max32(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__global__ __launch_bounds__(128)
void kernel_quantize_q8_1(
    const float * __restrict__ x, BlockQ8_1 * __restrict__ out,
    int K, int T, int x_stride_floats, bool pre_silu)
{
    const int nb_tok  = K >> 5;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int b_glob  = blockIdx.x * 4 + wave_id;
    if (b_glob >= nb_tok * T) return;

    const int tok = b_glob / nb_tok;
    const int b   = b_glob - tok * nb_tok;
    float v = x[(size_t)tok * x_stride_floats + b * 32 + lane];
    if (pre_silu) {
        v = v / (1.0f + __expf(-v));
    }
    const float amax = warp_max32(fabsf(v));
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * inv_d)));
    out[b_glob].qs[lane] = (int8_t)q;
    const float q_sum = warp_sum32((float)q);
    if (lane == 0) {
        out[b_glob].d = f32_to_fp16(d);
        out[b_glob].s = f32_to_fp16(d * q_sum);
    }
}

// Fused RMSNorm + Weight + Optional BlockQ8_1 output (256 threads = 8 waves per row)
// Each wave handles D/8 elements (e.g. D=2048 -> 256 elems/wave = 8 Q8_1 blocks/wave, zero LDS spill!)
__global__ __launch_bounds__(256)
void kernel_rmsnorm_q8_1(
    const float * __restrict__ x,
    const float * __restrict__ w,
    float * __restrict__ out_f32,
    BlockQ8_1 * __restrict__ out_q8,
    int D, int n_groups, float eps, int w_group_stride)
{
    __shared__ float s_wave_ss[8];
    const int g   = blockIdx.x % n_groups;
    const int tok = blockIdx.x / n_groups;
    const int row_idx = tok * n_groups + g;

    const float * xr = x + (size_t)row_idx * D;
    const float * wr = w + (size_t)g * w_group_stride;

    const int wave_id = threadIdx.x >> 5; // 0..7
    const int lane    = threadIdx.x & 31;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += 256) {
        const float v = xr[i];
        ss += v * v;
    }
    ss = warp_sum32(ss);
    if (lane == 0) s_wave_ss[wave_id] = ss;
    __syncthreads();

    float tot_ss = 0.0f;
    if (wave_id == 0) {
        tot_ss = (lane < 8) ? s_wave_ss[lane] : 0.0f;
        tot_ss = warp_sum32(tot_ss);
        if (lane == 0) s_wave_ss[0] = rsqrtf(tot_ss / (float)D + eps);
    }
    __syncthreads();
    const float inv_rms = s_wave_ss[0];

    const int nb = D >> 5; // D / 32
    float * of = out_f32 ? (out_f32 + (size_t)row_idx * D) : nullptr;
    BlockQ8_1 * oq = out_q8 ? (out_q8 + (size_t)row_idx * nb) : nullptr;

    // Each wave quantizes its strided 32-element blocks directly!
    for (int b = wave_id; b < nb; b += 8) {
        const int idx = b * 32 + lane;
        const float y = xr[idx] * inv_rms * wr[idx];
        if (of) of[idx] = y;
        if (oq) {
            const float amax = warp_max32(fabsf(y));
            const float d = amax / 127.0f;
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = max(-127, min(127, __float2int_rn(y * inv_d)));
            oq[b].qs[lane] = (int8_t)q;
            const float q_sum = warp_sum32((float)q);
            if (lane == 0) {
                oq[b].d = f32_to_fp16(d);
                oq[b].s = f32_to_fp16(d * q_sum);
            }
        }
    }
}

// Fast 2-pass MoE Router:
//   Pass 1: 32 WGs x 4 waves = 128 waves (2 rows/wave = 256 experts) across all 42 WGPs! (~4 us)
//   Pass 2: 1 WG (256 threads) softmax + Top-8 renormalize (~2 us)
__global__ __launch_bounds__(128)
void kernel_router_logits(
    const float * __restrict__ W_router,
    const float * __restrict__ x,
    float * __restrict__ logits,
    int K, int n_expert)
{
    const int tok     = blockIdx.y;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int e0      = (blockIdx.x * 4 + wave_id) * 2;
    if (e0 >= n_expert) return;
    const bool has_e1 = (e0 + 1) < n_expert;

    const float4 * x4  = reinterpret_cast<const float4 *>(x + (size_t)tok * K);
    const float4 * w0  = reinterpret_cast<const float4 *>(W_router + (size_t)e0 * K);
    const float4 * w1  = has_e1 ? reinterpret_cast<const float4 *>(W_router + (size_t)(e0 + 1) * K) : w0;
    const int K4 = K >> 2;

    float a0 = 0.0f, a1 = 0.0f;
    for (int i = lane; i < K4; i += 32) {
        const float4 xv = x4[i];
        const float4 v0 = w0[i];
        a0 += v0.x * xv.x + v0.y * xv.y + v0.z * xv.z + v0.w * xv.w;
        if (has_e1) {
            const float4 v1 = w1[i];
            a1 += v1.x * xv.x + v1.y * xv.y + v1.z * xv.z + v1.w * xv.w;
        }
    }
    a0 = warp_sum32(a0);
    if (has_e1) a1 = warp_sum32(a1);
    if (lane == 0) {
        logits[(size_t)tok * n_expert + e0] = a0;
        if (has_e1) logits[(size_t)tok * n_expert + e0 + 1] = a1;
    }
}

// Warp-parallel Softmax + Top-8 over 256 experts (1 Wave32 = 8 experts/lane -> ~3 us instead of 28 us!)
// `lt` is read through a volatile pointer: the fused router calls this from the last block after other blocks
// wrote the logits (device-scope visibility via __threadfence + ticket).
__device__ __forceinline__ void router_softmax_topk8_wave(
    const float * lt_in, int32_t * __restrict__ out_ids, float * __restrict__ out_weights,
    int tok, int n_expert, int lane)
{
    const volatile float * lt = lt_in;
    // Each lane holds 8 contiguous experts (32 * 8 = 256) in registers!
    float v[8];
    float lmax = -1e30f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = lane * 8 + i;
        v[i] = (idx < n_expert) ? lt[idx] : -1e30f;
        lmax = fmaxf(lmax, v[i]);
    }
    lmax = warp_max32(lmax);

    float lsum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = lane * 8 + i;
        v[i] = (idx < n_expert) ? __expf(v[i] - lmax) : 0.0f;
        lsum += v[i];
    }
    lsum = warp_sum32(lsum);
    const float inv_sum = 1.0f / lsum;
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= inv_sum;

    // 8 rounds of warp-parallel argmax (only 8 iterations x 5 shuffles = 40 instructions total!)
    int32_t top_id[8];
    float   top_w[8];
    float   w_sum = 0.0f;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float best_v = -1.0f;
        int   best_i = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (v[i] > best_v) {
                best_v = v[i];
                best_i = lane * 8 + i;
            }
        }
        // Warp-wide argmax across 32 lanes
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const int   oi = __shfl_xor(best_i, off, 32);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        top_id[k] = best_i;
        top_w[k]  = best_v;
        w_sum    += best_v;

        // Mask out winning expert in its owning lane
        if ((best_i >> 3) == lane) {
            v[best_i & 7] = -2.0f;
        }
    }

    if (lane < 8) {
        const float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.125f;
        out_ids[tok * 8 + lane]     = top_id[lane];
        out_weights[tok * 8 + lane] = top_w[lane] * inv_w;
    }
}

__global__ __launch_bounds__(32)
void kernel_router_softmax_topk8(
    const float * __restrict__ logits_in,
    int32_t * __restrict__ out_ids,
    float * __restrict__ out_weights,
    int n_expert)
{
    const int tok = blockIdx.x;
    router_softmax_topk8_wave(logits_in + (size_t)tok * n_expert, out_ids, out_weights, tok, n_expert, threadIdx.x);
}

// Router logits + shared-expert gate logit + softmax/top-8 in one launch.
//   blocks 0..n_logit_blocks-1: 2 experts per WG, 4 waves per expert (each a quarter of K, unrolled), LDS reduce
//   block n_logit_blocks (only if w_shexp_gate): 8 waves split K for dot(w_shexp_gate, x[t])
//   the last block to finish (per token) runs the top-8 with wave 0 and resets the ticket.
template <int K>
__global__ __launch_bounds__(256)
void kernel_router_fused(
    const float * __restrict__ W_router,
    const float * __restrict__ x,
    float * __restrict__ logits,
    int n_expert, int n_logit_blocks,
    const float * __restrict__ w_shexp_gate,
    float * __restrict__ shexp_gate_logit,
    int32_t * __restrict__ out_ids,
    float * __restrict__ out_weights,
    uint32_t * __restrict__ tickets)
{
    constexpr int K4 = K / 4;
    __shared__ float s_part[8];
    __shared__ bool  s_last;
    const int tok     = blockIdx.y;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const float4 * x4 = reinterpret_cast<const float4 *>(x + (size_t)tok * K);

    const bool is_gate = (int)blockIdx.x >= n_logit_blocks;
    // logit blocks: wave -> (expert e = 2*blockIdx.x + (wave_id >> 2), quarter = wave_id & 3)
    // gate block:   wave -> eighth of K
    const int parts = is_gate ? 8 : 4;
    const int part  = is_gate ? wave_id : (wave_id & 3);
    const int e     = 2 * blockIdx.x + (wave_id >> 2);
    const float4 * w4 = is_gate ? reinterpret_cast<const float4 *>(w_shexp_gate)
                                : reinterpret_cast<const float4 *>(W_router + (size_t)min(e, n_expert - 1) * K);
    float a = 0.0f;
    if (is_gate) {
        #pragma unroll
        for (int i = 0; i < K4 / (8 * 32); ++i) {
            const int idx = part * (K4 / 8) + i * 32 + lane;
            const float4 xv = x4[idx], v = w4[idx];
            a += v.x * xv.x + v.y * xv.y + v.z * xv.z + v.w * xv.w;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < K4 / (4 * 32); ++i) {
            const int idx = part * (K4 / 4) + i * 32 + lane;
            const float4 xv = x4[idx], v = w4[idx];
            a += v.x * xv.x + v.y * xv.y + v.z * xv.z + v.w * xv.w;
        }
    }
    (void)parts;
    a = warp_sum32(a);
    if (lane == 0) s_part[wave_id] = a;
    __syncthreads();
    if (threadIdx.x == 0) {
        if (is_gate) {
            float g = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) g += s_part[w];
            shexp_gate_logit[tok] = g;
        } else {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int ej = 2 * blockIdx.x + j;
                if (ej < n_expert)
                    logits[(size_t)tok * n_expert + ej] = s_part[4 * j] + s_part[4 * j + 1] + s_part[4 * j + 2] + s_part[4 * j + 3];
            }
        }
        __threadfence();
        const uint32_t t = atomicAdd(&tickets[tok], 1u);
        s_last = (t == gridDim.x - 1);
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    if (wave_id == 0) {
        router_softmax_topk8_wave(logits + (size_t)tok * n_expert, out_ids, out_weights, tok, n_expert, lane);
        if (lane == 0) tickets[tok] = 0u;
    }
}

// Exact Qwen4 HC pre_gated: mixed[t, i] = (1/C) * sum_c xn[t, c, i] * sigmoid(gate[t, c, i])
__global__ __launch_bounds__(256)
void kernel_hc_pre_gated(
    const float * __restrict__ xn,
    const float * __restrict__ gate,
    float * __restrict__ x_out,
    BlockQ8_1 * __restrict__ x_out_q8,
    int H, int C)
{
    const int tok     = blockIdx.y;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int b       = blockIdx.x * 8 + wave_id;
    const int nb      = H >> 5;
    if (b >= nb) return;

    const int idx = b * 32 + lane;
    const float * xt = xn   + (size_t)tok * C * H;
    const float * gt = gate + (size_t)tok * C * H;

    float sum = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < C) {
            const float g = gt[(size_t)c * H + idx];
            const float sig = 1.0f / (1.0f + __expf(-g));
            sum += xt[(size_t)c * H + idx] * sig;
        }
    }
    sum *= (1.0f / (float)C);

    if (x_out) x_out[(size_t)tok * H + idx] = sum;
    if (x_out_q8) {
        const float amax = warp_max32(fabsf(sum));
        const float d = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(sum * inv_d)));
        BlockQ8_1 * dst = x_out_q8 + (size_t)tok * nb + b;
        dst->qs[lane] = (int8_t)q;
        const float q_sum = warp_sum32((float)q);
        if (lane == 0) {
            dst->d = f32_to_fp16(d);
            dst->s = f32_to_fp16(d * q_sum);
        }
    }
}

// Exact Qwen4 HC post combine: res_hc[t, c, i] += block_out[t, i] * (2 * sigmoid(inject[t, c]))
__global__ __launch_bounds__(256)
void kernel_hc_post_combine(
    float * __restrict__ res_hc,
    const float * __restrict__ block_out,
    const float * __restrict__ lo_inject,
    int lo_stride, int inject_off, int H, int C)
{
    const int tok = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H) return;

    const float yb = block_out[(size_t)tok * H + idx];
    float * hs = res_hc + (size_t)tok * C * H;
    const float * inj = lo_inject + (size_t)tok * lo_stride + inject_off;

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < C) {
            const float w = 2.0f / (1.0f + __expf(-inj[c]));
            hs[(size_t)c * H + idx] += yb * w;
        }
    }
}

// Fused HC post-combine + grouped RMSNorm (+ Q8_1) of the updated residual stream. One block per (token, stream);
// D == 2048 -> 8 values per thread kept in registers (same 32-element block mapping as kernel_rmsnorm_q8_1).
__global__ __launch_bounds__(256)
void kernel_hc_post_combine_rmsnorm_q8(
    float * __restrict__ res_hc,
    const float * __restrict__ block_out,
    const float * __restrict__ lo_inject,
    int lo_stride, int inject_off,
    const float * __restrict__ w,
    float * __restrict__ out_f32,
    BlockQ8_1 * __restrict__ out_q8,
    int D, int n_groups, float eps, int w_group_stride)
{
    constexpr int kPer = 8; // D / 256
    __shared__ float s_wave_ss[8];
    const int g   = blockIdx.x % n_groups;
    const int tok = blockIdx.x / n_groups;
    const int row_idx = tok * n_groups + g;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;

    float * xr = res_hc + (size_t)row_idx * D;
    const float * yb = block_out + (size_t)tok * D;
    const float * wr = w + (size_t)g * w_group_stride;
    const float wi = 2.0f / (1.0f + __expf(-lo_inject[(size_t)tok * lo_stride + inject_off + g]));

    float v[kPer];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const int idx = (wave_id + 8 * k) * 32 + lane;
        const float val = xr[idx] + yb[idx] * wi;
        xr[idx] = val;
        v[k] = val;
        ss += val * val;
    }
    ss = warp_sum32(ss);
    if (lane == 0) s_wave_ss[wave_id] = ss;
    __syncthreads();
    if (wave_id == 0) {
        float tot = (lane < 8) ? s_wave_ss[lane] : 0.0f;
        tot = warp_sum32(tot);
        if (lane == 0) s_wave_ss[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    const float inv_rms = s_wave_ss[0];

    const int nb = D >> 5;
    float * of = out_f32 + (size_t)row_idx * D;
    BlockQ8_1 * oq = out_q8 + (size_t)row_idx * nb;
    #pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const int b = wave_id + 8 * k;
        const int idx = b * 32 + lane;
        const float y = v[k] * inv_rms * wr[idx];
        of[idx] = y;
        const float amax = warp_max32(fabsf(y));
        const float d = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(y * inv_d)));
        oq[b].qs[lane] = (int8_t)q;
        const float q_sum = warp_sum32((float)q);
        if (lane == 0) {
            oq[b].d = f32_to_fp16(d);
            oq[b].s = f32_to_fp16(d * q_sum);
        }
    }
}

// Shared-expert sigmoid gate: shexp_out[t, i] *= sigmoid(dot(w, x[t]))
__global__ __launch_bounds__(256)
void kernel_shexp_gate_scale(
    const float * __restrict__ w,
    const float * __restrict__ x,
    float * __restrict__ shexp_out,
    int H)
{
    __shared__ float s_wave[8];
    const int tok     = blockIdx.x;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;

    const float * xt = x + (size_t)tok * H;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < H; i += 256) {
        acc += w[i] * xt[i];
    }
    acc = warp_sum32(acc);
    if (lane == 0) s_wave[wave_id] = acc;
    __syncthreads();

    if (wave_id == 0) {
        float tot = (lane < 8) ? s_wave[lane] : 0.0f;
        tot = warp_sum32(tot);
        if (lane == 0) s_wave[0] = 1.0f / (1.0f + __expf(-tot));
    }
    __syncthreads();
    const float g = s_wave[0];

    float * yt = shexp_out + (size_t)tok * H;
    for (int i = threadIdx.x; i < H; i += 256) {
        yt[i] *= g;
    }
}

__global__ __launch_bounds__(256)
void kernel_hc_init(const float * __restrict__ embd, float * __restrict__ res_hc, int H, int C) {
    const int tok = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H) return;
    const float v = embd[(size_t)tok * H + idx];
    float * dst = res_hc + (size_t)tok * C * H;
    for (int c = 0; c < C; ++c) dst[(size_t)c * H + idx] = v;
}

__global__ __launch_bounds__(128)
void kernel_mtp_eh_concat_q8(
    const float * __restrict__ e_norm,
    const float * __restrict__ h_norm,
    BlockQ8_1 * __restrict__ eh_q8,
    int H, int C, int T)
{
    const int nb_vec  = (2 * H) >> 5;
    const int nb_half = H >> 5;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int b_glob  = blockIdx.x * 4 + wave_id;
    if (b_glob >= T * C * nb_vec) return;

    const int vec = b_glob / nb_vec;
    const int b   = b_glob - vec * nb_vec;
    const int tok = vec / C;
    const int c   = vec - tok * C;

    float v;
    if (b < nb_half) {
        v = e_norm[(size_t)tok * H + b * 32 + lane];
    } else {
        v = h_norm[((size_t)tok * C + c) * H + (b - nb_half) * 32 + lane];
    }
    const float amax = warp_max32(fabsf(v));
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * inv_d)));
    eh_q8[b_glob].qs[lane] = (int8_t)q;
    const float q_sum = warp_sum32((float)q);
    if (lane == 0) {
        eh_q8[b_glob].d = f32_to_fp16(d);
        eh_q8[b_glob].s = f32_to_fp16(d * q_sum);
    }
}

__global__ __launch_bounds__(256)
void kernel_collect_logit_candidates_f32(
    const float * __restrict__ logits,
    const float * __restrict__ max_vals,
    LogitCandidate * __restrict__ out_cands,
    uint32_t * __restrict__ out_counts,
    int V, float margin, int max_cands)
{
    const int tok = blockIdx.y;
    const float thresh = max_vals[tok] - margin;
    const float * row = logits + (size_t)tok * V;
    LogitCandidate * dst = out_cands + (size_t)tok * max_cands;

    const int start = blockIdx.x * 256 + threadIdx.x;
    const int step  = gridDim.x * 256;
    for (int i = start; i < V; i += step) {
        const float v = row[i];
        if (v >= thresh) {
            const uint32_t slot = atomicAdd(&out_counts[tok], 1u);
            if ((int)slot < max_cands) {
                dst[slot].id    = i;
                dst[slot].logit = v;
            }
        }
    }
}

} // namespace

void launch_quantize_q8_1(
    const float * x, BlockQ8_1 * out, int K, int T, hipStream_t stream,
    int x_stride_floats, bool pre_silu)
{
    if (x_stride_floats <= 0) x_stride_floats = K;
    const int n_blocks = (K >> 5) * T;
    dim3 grid((n_blocks + 3) / 4), block(128);
    hipLaunchKernelGGL(kernel_quantize_q8_1, grid, block, 0, stream,
                       x, out, K, T, x_stride_floats, pre_silu);
}

void launch_rmsnorm_q8_1(
    const float * x, const float * w,
    float * out_f32, BlockQ8_1 * out_q8,
    int D, int n_groups, int T, float eps, int w_group_stride, hipStream_t stream) {
    dim3 grid(n_groups * T), block(256);
    hipLaunchKernelGGL(kernel_rmsnorm_q8_1, grid, block, 0, stream,
                       x, w, out_f32, out_q8, D, n_groups, eps, w_group_stride);
}

void launch_hc_pre_gated(
    const float * xn, const float * gate,
    float * x_out, BlockQ8_1 * x_out_q8, int H, int C, int T, hipStream_t stream) {
    const int nb = H >> 5;
    dim3 grid((nb + 7) / 8, T), block(256);
    hipLaunchKernelGGL(kernel_hc_pre_gated, grid, block, 0, stream, xn, gate, x_out, x_out_q8, H, C);
}

void launch_hc_post_combine(
    float * res_hc, const float * block_out, const float * lo_inject,
    int lo_stride, int inject_off, int H, int C, int T, hipStream_t stream) {
    dim3 grid((H + 255) / 256, T), block(256);
    hipLaunchKernelGGL(kernel_hc_post_combine, grid, block, 0, stream,
                       res_hc, block_out, lo_inject, lo_stride, inject_off, H, C);
}

void launch_shexp_gate_scale(
    const float * w_gate_inp, const float * x, float * shexp_out,
    int H, int T, hipStream_t stream) {
    dim3 grid(T), block(256);
    hipLaunchKernelGGL(kernel_shexp_gate_scale, grid, block, 0, stream, w_gate_inp, x, shexp_out, H);
}

void launch_hc_init(const float * embd, float * res_hc, int H, int C, int T, hipStream_t stream) {
    dim3 grid((H + 255) / 256, T), block(256);
    hipLaunchKernelGGL(kernel_hc_init, grid, block, 0, stream, embd, res_hc, H, C);
}

void launch_mtp_eh_concat_q8(
    const float * e_norm, const float * h_norm, BlockQ8_1 * eh_q8,
    int H, int C, int T, hipStream_t stream) {
    const int n_blocks = ((2 * H) >> 5) * C * T;
    dim3 grid((n_blocks + 3) / 4), block(128);
    hipLaunchKernelGGL(kernel_mtp_eh_concat_q8, grid, block, 0, stream, e_norm, h_norm, eh_q8, H, C, T);
}

void launch_moe_router_topk8(
    const float * w_router, const float * x,
    float * logits_scratch, int32_t * out_ids, float * out_weights,
    int K, int n_expert, int T, hipStream_t stream) {
    dim3 g1((n_expert + 7) / 8, T), b1(128);
    hipLaunchKernelGGL(kernel_router_logits, g1, b1, 0, stream,
                       w_router, x, logits_scratch, K, n_expert);
    dim3 g2(T), b2(32);
    hipLaunchKernelGGL(kernel_router_softmax_topk8, g2, b2, 0, stream,
                       logits_scratch, out_ids, out_weights, n_expert);
}

__global__ void kernel_timestamp(uint64_t * slot) {
    *slot = wall_clock64();
}

void launch_timestamp(uint64_t * slot, hipStream_t stream) {
    hipLaunchKernelGGL(kernel_timestamp, dim3(1), dim3(1), 0, stream, slot);
}

// ----------------------------------------------------------------------------
// Multi-block argmax: kArgmaxBlocks blocks per row scan the row, the last block to finish (atomic ticket)
// reduces the per-block partials. One launch, ~10x faster than the former 1-workgroup scan (218 us for 248K).
// Ties resolve to the lowest index. Rows of one launch use separate partial/ticket slots.
// ----------------------------------------------------------------------------
namespace {

constexpr int kArgmaxBlocks  = 64;
constexpr int kArgmaxMaxRows = 8;

struct ArgmaxScratch {
    float    * vals    = nullptr; // [kArgmaxMaxRows * kArgmaxBlocks]
    int32_t  * idxs    = nullptr;
    uint32_t * tickets = nullptr; // [kArgmaxMaxRows], self-resetting
    void ensure() {
        if (vals) return;
        HIP_CHECK(hipMalloc(&vals, kArgmaxMaxRows * kArgmaxBlocks * sizeof(float)));
        HIP_CHECK(hipMalloc(&idxs, kArgmaxMaxRows * kArgmaxBlocks * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&tickets, kArgmaxMaxRows * sizeof(uint32_t)));
        HIP_CHECK(hipMemset(tickets, 0, kArgmaxMaxRows * sizeof(uint32_t)));
    }
};
ArgmaxScratch g_argmax;

constexpr int kRouterMaxT = 1024;
uint32_t * g_router_tickets = nullptr; // [kRouterMaxT], self-resetting

__device__ __forceinline__ bool argmax_better(float v, int32_t i, float bv, int32_t bi) {
    return v > bv || (v == bv && i < bi);
}

__device__ __forceinline__ void argmax_block_reduce(float & v, int32_t & i, float * s_val, int32_t * s_idx) {
    const int tid = threadIdx.x;
    s_val[tid] = v;
    s_idx[tid] = i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride && argmax_better(s_val[tid + stride], s_idx[tid + stride], s_val[tid], s_idx[tid])) {
            s_val[tid] = s_val[tid + stride];
            s_idx[tid] = s_idx[tid + stride];
        }
        __syncthreads();
    }
    v = s_val[0];
    i = s_idx[0];
}

// grid (kArgmaxBlocks, rows), block 256. Row r reads logits + r * row_stride.
__global__ __launch_bounds__(256)
void kernel_argmax_multi_f32(
    const float * __restrict__ logits, size_t row_stride, int V,
    int32_t * __restrict__ out_ids, float * __restrict__ out_vals, uint32_t * __restrict__ out_counts,
    float * __restrict__ part_val, int32_t * __restrict__ part_idx, uint32_t * __restrict__ tickets,
    const int32_t * __restrict__ id_map, int map_base)
{
    __shared__ float   s_val[256];
    __shared__ int32_t s_idx[256];
    __shared__ bool    s_last;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const float * x = logits + (size_t)row * row_stride;

    float bv = -__builtin_huge_valf();
    int32_t bi = 0x7fffffff;
    for (int i = blockIdx.x * 256 + tid; i < V; i += kArgmaxBlocks * 256) {
        const float v = x[i];
        if (argmax_better(v, i, bv, bi)) { bv = v; bi = i; }
    }
    argmax_block_reduce(bv, bi, s_val, s_idx);

    if (tid == 0) {
        part_val[row * kArgmaxBlocks + blockIdx.x] = bv;
        part_idx[row * kArgmaxBlocks + blockIdx.x] = bi;
        __threadfence();
        const uint32_t ticket = atomicAdd(&tickets[row], 1u);
        s_last = (ticket == kArgmaxBlocks - 1);
    }
    __syncthreads();
    if (!s_last) return;

    __threadfence();
    bv = -__builtin_huge_valf();
    bi = 0x7fffffff;
    if (tid < kArgmaxBlocks) {
        bv = ((volatile const float *)part_val)[row * kArgmaxBlocks + tid];
        bi = ((volatile const int32_t *)part_idx)[row * kArgmaxBlocks + tid];
    }
    argmax_block_reduce(bv, bi, s_val, s_idx);
    if (tid == 0) {
        // Remapped columns (draft head extra rows): column map_base + j holds the row of token id_map[j].
        out_ids[row] = (id_map != nullptr && bi >= map_base) ? id_map[bi - map_base] : bi;
        if (out_vals)   out_vals[row]   = bv;
        if (out_counts) out_counts[row] = 0u;
        tickets[row] = 0u; // ready for the next launch (kernels on a stream are serialized)
    }
}

struct HostCopyArgs {
    const uint32_t * src[4];
    uint32_t       * dst[4];
    int              n[4];
};

// Zero-copy upload: read pinned host memory directly from the kernel (~13 us for 16 KB) instead of an SDMA
// hipMemcpyAsync H2D, which costs ~110-200 us on the GPU timeline on Windows (engine-hip/microbench/h2d_small.hip).
__global__ __launch_bounds__(256)
void kernel_copy_from_host(HostCopyArgs a) {
    const int seg = blockIdx.y;
    const uint32_t * __restrict__ src = a.src[seg];
    uint32_t * __restrict__ dst = a.dst[seg];
    const int n = a.n[seg];
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) dst[i] = src[i];
}

// Zero-copy download of the logit candidates: row t's count and its first min(count, max_cands) candidates
// go straight into pinned host memory (device-visible pointers), visible to the host after the next sync.
// Replaces 1 + T SDMA copies with host round trips by one sync (engine generate_stream).
__global__ __launch_bounds__(256)
void kernel_cands_to_host(const LogitCandidate * __restrict__ cands, const uint32_t * __restrict__ cnts,
                          LogitCandidate * __restrict__ h_cands, uint32_t * __restrict__ h_cnts, int max_cands) {
    const int t = blockIdx.x;
    const uint32_t c = cnts[t];
    const int n = (int)min(c, (uint32_t)max_cands);
    const uint2 * __restrict__ src = reinterpret_cast<const uint2 *>(cands + (size_t)t * max_cands);
    uint2 * __restrict__ dst = reinterpret_cast<uint2 *>(h_cands + (size_t)t * max_cands);
    for (int i = threadIdx.x; i < n; i += 256) dst[i] = src[i];
    if (threadIdx.x == 0) h_cnts[t] = c;
}

// PLE n-gram gather on the GPU (= Qwen4Engine::gather_ple_embd_cpu): token i's head h hashes the n-gram of tokens
// i, i-1, ... (earlier ones from `hist`, cut at EOS / unknown), picks one IQ4_NL row (4 blocks = 72 bytes) of the
// host-resident table through its device-visible pointer (pinned RAM, zero-copy) and dequantises it.
// Grid (n_heads, T), 32 threads.
__global__ __launch_bounds__(32)
void kernel_ple_gather(PleGatherArgs a) {
    const int h = blockIdx.x;
    const int i = blockIdx.y;
    const int lane = threadIdx.x;
    __shared__ uint32_t row_words[18];
    __shared__ uint64_t s_row;
    if (lane == 0) {
        int64_t ctx[4];
        ctx[0] = a.tokens[i];
        bool cut = false;
        for (int s = 1; s < a.n_gram; ++s) {
            int64_t pred = -1;
            if (!cut) pred = (i - s >= 0) ? a.tokens[i - s] : a.hist[2 + i - s];   // i - s in {-1, -2}
            cut = cut || pred < 0 || pred == a.eos;
            ctx[s] = cut ? a.eos : pred;
        }
        const int n = 2 + h / a.per_gram;
        uint64_t mixed = (uint64_t)ctx[0] * a.mult[0];
        for (int j = 1; j < n; ++j) mixed ^= (uint64_t)ctx[j] * a.mult[j];
        s_row = mixed % a.head_vocab[h] + a.head_off[h];
    }
    __syncthreads();
    if (lane < 18) row_words[lane] = reinterpret_cast<const uint32_t *>(a.table + s_row * 72)[lane];
    __syncthreads();
    const uint8_t * row = reinterpret_cast<const uint8_t *>(row_words);
    const int b = lane >> 3;            // block 0..3 of the row
    const int w = lane & 7;             // this lane: qs[2w], qs[2w+1] -> values 2w, 2w+1, 16+2w, 16+2w+1
    const uint8_t * blk = row + b * 18;
    const float d = __half2float(__ushort_as_half((uint16_t)(blk[0] | (blk[1] << 8))));
    const uint8_t q0 = blk[2 + 2 * w], q1 = blk[3 + 2 * w];
    float * o = a.out + (size_t)i * a.out_stride + h * 128 + b * 32;
    o[2 * w]          = d * (float)kIq4nlValues[q0 & 0xF];
    o[2 * w + 1]      = d * (float)kIq4nlValues[q1 & 0xF];
    o[16 + 2 * w]     = d * (float)kIq4nlValues[q0 >> 4];
    o[16 + 2 * w + 1] = d * (float)kIq4nlValues[q1 >> 4];
}

// Completion flag for a host spin-wait: one thread stores `value` into pinned host memory (device pointer).
__global__ void kernel_signal_host(volatile uint32_t * flag, uint32_t value) {
    __threadfence_system();
    *flag = value;
    __threadfence_system();
}

} // namespace

void launch_signal_host(uint32_t * flag_dev, uint32_t value, hipStream_t stream) {
    hipLaunchKernelGGL(kernel_signal_host, dim3(1), dim3(1), 0, stream, flag_dev, value);
}

void launch_ple_gather(const PleGatherArgs & a, int n_heads, int T, hipStream_t stream) {
    hipLaunchKernelGGL(kernel_ple_gather, dim3(n_heads, T), dim3(32), 0, stream, a);
}

void launch_cands_to_host(const LogitCandidate * cands, const uint32_t * cnts, LogitCandidate * h_cands_dev,
                          uint32_t * h_cnts_dev, int T, int max_cands, hipStream_t stream) {
    hipLaunchKernelGGL(kernel_cands_to_host, dim3(T), dim3(256), 0, stream, cands, cnts, h_cands_dev, h_cnts_dev,
                       max_cands);
}

void init_argmax_scratch() {
    g_argmax.ensure();
    init_quant_scratch();
    if (!g_router_tickets) {
        HIP_CHECK(hipMalloc(&g_router_tickets, kRouterMaxT * sizeof(uint32_t)));
        HIP_CHECK(hipMemset(g_router_tickets, 0, kRouterMaxT * sizeof(uint32_t)));
    }
}

void launch_moe_router_fused(
    const float * w_router, const float * x,
    float * logits_scratch, int32_t * out_ids, float * out_weights,
    const float * w_shexp_gate, float * shexp_gate_logit,
    int K, int n_expert, int T, hipStream_t stream) {
    if (!g_router_tickets) throw std::runtime_error("launch_moe_router_fused: call init_argmax_scratch() first");
    if (T > kRouterMaxT || K != 2048) throw std::runtime_error("launch_moe_router_fused: unsupported shape");
    const int n_logit_blocks = (n_expert + 1) / 2;
    dim3 grid(n_logit_blocks + (w_shexp_gate ? 1 : 0), T), block(256);
    hipLaunchKernelGGL(kernel_router_fused<2048>, grid, block, 0, stream,
                       w_router, x, logits_scratch, n_expert, n_logit_blocks,
                       w_shexp_gate, shexp_gate_logit, out_ids, out_weights, g_router_tickets);
}

void launch_hc_post_combine_rmsnorm_q8(
    float * res_hc, const float * block_out, const float * lo_inject, int lo_stride, int inject_off,
    const float * w_norm, float * xn_f32, BlockQ8_1 * xn_q8, int H, int C, int T, float eps, hipStream_t stream) {
    if (H != 2048) throw std::runtime_error("launch_hc_post_combine_rmsnorm_q8: H must be 2048");
    dim3 grid(C * T), block(256);
    hipLaunchKernelGGL(kernel_hc_post_combine_rmsnorm_q8, grid, block, 0, stream,
                       res_hc, block_out, lo_inject, lo_stride, inject_off, w_norm, xn_f32, xn_q8, H, C, eps, H);
}

void launch_copy_from_host(const void * const * src_dev, void * const * dst, const size_t * bytes, int n_seg,
                           hipStream_t stream) {
    if (n_seg <= 0) return;
    if (n_seg > 4) throw std::runtime_error("launch_copy_from_host: at most 4 segments");
    HostCopyArgs a{};
    int max_words = 0;
    for (int s = 0; s < n_seg; ++s) {
        if (bytes[s] % 4 != 0) throw std::runtime_error("launch_copy_from_host: size must be a multiple of 4");
        a.src[s] = static_cast<const uint32_t *>(src_dev[s]);
        a.dst[s] = static_cast<uint32_t *>(dst[s]);
        a.n[s]   = (int)(bytes[s] / 4);
        max_words = std::max(max_words, a.n[s]);
    }
    const int blocks = std::max(1, std::min(64, (max_words + 255) / 256));
    hipLaunchKernelGGL(kernel_copy_from_host, dim3(blocks, n_seg), dim3(256), 0, stream, a);
}

void launch_argmax_f32(
    const float * logits, int32_t * out_id, float * out_val, int V, hipStream_t stream) {
    g_argmax.ensure();
    hipLaunchKernelGGL(kernel_argmax_multi_f32, dim3(kArgmaxBlocks, 1), dim3(256), 0, stream,
                       logits, (size_t)V, V, out_id, out_val, (uint32_t *)nullptr,
                       g_argmax.vals, g_argmax.idxs, g_argmax.tickets, (const int32_t *)nullptr, 0);
}

void launch_argmax_mapped_f32(
    const float * logits, int32_t * out_id, int V, const int32_t * id_map, int map_base, hipStream_t stream) {
    g_argmax.ensure();
    hipLaunchKernelGGL(kernel_argmax_multi_f32, dim3(kArgmaxBlocks, 1), dim3(256), 0, stream,
                       logits, (size_t)V, V, out_id, (float *)nullptr, (uint32_t *)nullptr,
                       g_argmax.vals, g_argmax.idxs, g_argmax.tickets, id_map, map_base);
}

// dst row r (words_per_row uint32) = src row ids[r]; grid (n_rows), block 256.
__global__ __launch_bounds__(256)
void kernel_gather_rows_u32(const uint32_t * __restrict__ src, uint32_t * __restrict__ dst,
                            const int32_t * __restrict__ ids, int words_per_row) {
    const int r = blockIdx.x;
    const uint32_t * s = src + (size_t)ids[r] * words_per_row;
    uint32_t * d = dst + (size_t)r * words_per_row;
    for (int i = threadIdx.x; i < words_per_row; i += 256) d[i] = s[i];
}

void launch_gather_rows(const void * src, void * dst, const int32_t * ids, int n_rows, size_t row_bytes,
                        hipStream_t stream) {
    if (n_rows <= 0) return;
    if (row_bytes % 4 != 0) throw std::runtime_error("launch_gather_rows: row_bytes must be a multiple of 4");
    hipLaunchKernelGGL(kernel_gather_rows_u32, dim3(n_rows), dim3(256), 0, stream,
                       static_cast<const uint32_t *>(src), static_cast<uint32_t *>(dst), ids, (int)(row_bytes / 4));
}

void launch_argmax_rows_f32(
    const float * logits, int V, int T, int32_t * out_ids, hipStream_t stream) {
    g_argmax.ensure();
    if (T > kArgmaxMaxRows) throw std::runtime_error("launch_argmax_rows_f32: too many rows");
    hipLaunchKernelGGL(kernel_argmax_multi_f32, dim3(kArgmaxBlocks, T), dim3(256), 0, stream,
                       logits, (size_t)V, V, out_ids, (float *)nullptr, (uint32_t *)nullptr,
                       g_argmax.vals, g_argmax.idxs, g_argmax.tickets, (const int32_t *)nullptr, 0);
}

void launch_logit_candidates_f32(
    const float * logits, int V, int T, float margin, int max_cands,
    int32_t * out_argmax, float * out_max_val,
    LogitCandidate * out_cands, uint32_t * out_counts, hipStream_t stream) {
    g_argmax.ensure();
    if (T > kArgmaxMaxRows) throw std::runtime_error("launch_logit_candidates_f32: too many rows");
    hipLaunchKernelGGL(kernel_argmax_multi_f32, dim3(kArgmaxBlocks, T), dim3(256), 0, stream,
                       logits, (size_t)V, V, out_argmax, out_max_val, out_counts,
                       g_argmax.vals, g_argmax.idxs, g_argmax.tickets, (const int32_t *)nullptr, 0);
    hipLaunchKernelGGL(kernel_collect_logit_candidates_f32, dim3(64, T), dim3(256), 0, stream,
                       logits, out_max_val, out_cands, out_counts, V, margin, max_cands);
}

} // namespace qwen4
