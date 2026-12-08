#include "qwen4/kernels.hpp"
#include "qwen4/hip_check.hpp"

#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdlib>

namespace qwen4 {

namespace {

// RDNA3 (gfx1100) Wave32 hardware integer dot-product: v_dot4_i32_i8 (sudot4 with both signed)
__device__ __forceinline__ int sdot4(int a, int b, int c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}

__device__ __forceinline__ float fp16_to_f32(uint16_t h) {
    __half hh;
    memcpy(&hh, &h, sizeof(hh));
    return __half2float(hh);
}

__device__ __forceinline__ uint16_t f32_to_fp16(float f) {
    __half hh = __float2half(f);
    uint16_t u;
    memcpy(&u, &hh, sizeof(u));
    return u;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

// Wave32 butterfly reduction (all 32 lanes)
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

// Helper: quantize 32 F32 values (1 per lane in Wave32) into a BlockQ8_1
__device__ __forceinline__ void wave32_store_q8_1(float val, BlockQ8_1 * dst, int lane) {
    const float amax = warp_max32(fabsf(val));
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(val * inv_d);
    const int q_clamped = max(-127, min(127, q));
    dst->qs[lane] = (int8_t)q_clamped;
    const float q_sum = warp_sum32((float)q_clamped);
    if (lane == 0) {
        dst->d = f32_to_fp16(d);
        dst->s = f32_to_fp16(d * q_sum);
    }
}

__device__ __forceinline__ int load_i32_aligned(const void * p) {
    return *reinterpret_cast<const int *>(p);
}

__device__ __forceinline__ uint32_t load_u32_aligned(const void * p) {
    return *reinterpret_cast<const uint32_t *>(p);
}

__device__ __forceinline__ int load_i32_unaligned(const void * p) {
    int v;
    memcpy(&v, p, sizeof(int));
    return v;
}

__device__ __forceinline__ uint32_t load_u32_unaligned(const void * p) {
    uint32_t v;
    memcpy(&v, p, sizeof(uint32_t));
    return v;
}

__device__ __forceinline__ uint16_t load_u16_unaligned(const void * p) {
    uint16_t v;
    memcpy(&v, p, sizeof(uint16_t));
    return v;
}

__device__ __forceinline__ void get_scale_min_k4_dev(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

__constant__ int8_t c_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

// High-occupancy 1-WG-per-row Q8_0 GEMV for small-M, large-K projections!
// (hc_attn_down_inject / hc_ffn_down_inject: M=260 K=8192; ssm_beta_alpha: M=64 K=2048; attn_k/v: M=512 K=2048)
// 8 waves/WG (256 threads) collaborate across K -> 260 WGs saturate all 42 WGPs (~4 us instead of 25 us!)
template <int T_COLS>
__global__ __launch_bounds__(256)
void kernel_gemv_q8_0_smallm(
    const BlockQ8_0 * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, float scale_const)
{
    __shared__ float s_wave[T_COLS][8];
    const int row = blockIdx.x;
    if (row >= M) return;

    const int nb      = K >> 5;
    const int wave_id = threadIdx.x >> 5; // 0..7
    const int lane    = threadIdx.x & 31;
    const int b_off   = wave_id * 8 + (lane >> 2); // 64 blocks per WG step across 8 waves!
    const int q_off   = (lane & 3) * 8;

    const BlockQ8_0 * wr = W + (size_t)row * nb;
    float acc[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) acc[t] = 0.0f;

    #pragma unroll 4
    for (int b = b_off; b < nb; b += 64) {
        const float d0 = fp16_to_f32(wr[b].d);
        const int a0 = load_i32_unaligned(wr[b].qs + q_off);
        const int a1 = load_i32_unaligned(wr[b].qs + q_off + 4);
        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            const BlockQ8_1 & xb = X[(size_t)t * nb + b];
            const float dx = fp16_to_f32(xb.d);
            const int x0 = load_i32_aligned(xb.qs + q_off);
            const int x1 = load_i32_aligned(xb.qs + q_off + 4);
            acc[t] += (d0 * dx) * (float)sdot4(a1, x1, sdot4(a0, x0, 0));
        }
    }

    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const float sw = warp_sum32(acc[t]);
        if (lane == 0) s_wave[t][wave_id] = sw;
    }
    __syncthreads();

    if (wave_id == 0) {
        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            float tot = (lane < 8) ? s_wave[t][lane] : 0.0f;
            tot = warp_sum32(tot) * scale_const;
            if (lane == 0) Y[(size_t)t * M + row] = tot;
        }
    }
}

// ============================================================================
// 1. Q8_0 x Q8_1 Dense GEMV (Wave32: 4 lanes/block = 8 blocks/wave-step, R=2 rows/wave)
// ============================================================================
template <int T_COLS>
__global__ __launch_bounds__(128)
void kernel_gemv_q8_0(
    const BlockQ8_0 * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, float scale_const)
{
    const int nb = K >> 5; // K / 32
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + wave_id) * 2;
    if (row0 >= M) return;
    const bool has_r1 = (row0 + 1) < M;

    const BlockQ8_0 * w0 = W + (size_t)row0 * nb;
    const BlockQ8_0 * w1 = has_r1 ? (w0 + nb) : w0;

    // 4 lanes per 32-elem block (each lane reads 8 int8s = 2 x int32 -> 2 sdot4)
    const int b_off = lane >> 2;  // 0..7 blocks per step
    const int q_off = (lane & 3) * 8; // byte offset inside qs[32]

    float acc0[T_COLS];
    float acc1[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    #pragma unroll 4
    for (int b = b_off; b < nb; b += 8) {
        const float d0 = fp16_to_f32(w0[b].d);
        const int a0_0 = load_i32_unaligned(w0[b].qs + q_off);
        const int a0_1 = load_i32_unaligned(w0[b].qs + q_off + 4);

        const float d1 = has_r1 ? fp16_to_f32(w1[b].d) : 0.0f;
        const int a1_0 = has_r1 ? load_i32_unaligned(w1[b].qs + q_off) : 0;
        const int a1_1 = has_r1 ? load_i32_unaligned(w1[b].qs + q_off + 4) : 0;

        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            const BlockQ8_1 & xb = X[(size_t)t * nb + b];
            const float dx = fp16_to_f32(xb.d);
            const int x_0 = load_i32_aligned(xb.qs + q_off);
            const int x_1 = load_i32_aligned(xb.qs + q_off + 4);

            const int p0 = sdot4(a0_1, x_1, sdot4(a0_0, x_0, 0));
            acc0[t] += (d0 * dx) * (float)p0;
            if (has_r1) {
                const int p1 = sdot4(a1_1, x_1, sdot4(a1_0, x_0, 0));
                acc1[t] += (d1 * dx) * (float)p1;
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const float s0 = warp_sum32(acc0[t]) * scale_const;
        const float s1 = has_r1 ? (warp_sum32(acc1[t]) * scale_const) : 0.0f;
        if (lane == 0) {
            Y[(size_t)t * M + row0] = s0;
            if (has_r1) Y[(size_t)t * M + row0 + 1] = s1;
        }
    }
}

// ============================================================================
// 2. Q8_0 Fused Gate + Up + SwiGLU -> BlockQ8_1 (shared experts: M=512, K=2048)
// ============================================================================
__global__ __launch_bounds__(256)
void kernel_gemv_q8_0_swiglu_q8(
    const BlockQ8_0 * __restrict__ W_gate,
    const BlockQ8_0 * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y_f32,
    BlockQ8_1 * __restrict__ Y_q8,
    int M, int K)
{
    __shared__ float s_out[32];
    const int nb      = K >> 5;
    const int nb_out  = M >> 5;
    const int out_blk = blockIdx.x;
    const int tok     = blockIdx.y;
    const int wave_id = threadIdx.x >> 5; // 0..7
    const int lane    = threadIdx.x & 31;
    const int b_off   = lane >> 2;
    const int q_off   = (lane & 3) * 8;
    const BlockQ8_1 * xt = X + (size_t)tok * nb;

    #pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
        const int r_loc = r_it * 8 + wave_id;
        const int row   = out_blk * 32 + r_loc;
        const BlockQ8_0 * wg = W_gate + (size_t)row * nb;
        const BlockQ8_0 * wu = W_up   + (size_t)row * nb;
        float ag = 0.0f, au = 0.0f;
        for (int b = b_off; b < nb; b += 8) {
            const float dg = fp16_to_f32(wg[b].d);
            const int g0 = load_i32_unaligned(wg[b].qs + q_off);
            const int g1 = load_i32_unaligned(wg[b].qs + q_off + 4);
            const float du = fp16_to_f32(wu[b].d);
            const int u0 = load_i32_unaligned(wu[b].qs + q_off);
            const int u1 = load_i32_unaligned(wu[b].qs + q_off + 4);

            const BlockQ8_1 & xb = xt[b];
            const float dx = fp16_to_f32(xb.d);
            const int x0 = load_i32_aligned(xb.qs + q_off);
            const int x1 = load_i32_aligned(xb.qs + q_off + 4);
            ag += (dg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));
            au += (du * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0));
        }
        const float sg = warp_sum32(ag);
        const float su = warp_sum32(au);
        if (lane == 0) s_out[r_loc] = silu_f32(sg) * su;
    }
    __syncthreads();

    if (wave_id == 0) {
        const float v = s_out[lane];
        if (Y_f32) Y_f32[(size_t)tok * M + out_blk * 32 + lane] = v;
        wave32_store_q8_1(v, Y_q8 + (size_t)tok * nb_out + out_blk, lane);
    }
}

// v2: K = NB * 32 known at compile time -> fully unrolled block loop (all weight/x loads of a row in flight).
// Same summation order as kernel_gemv_q8_0_swiglu_q8 (bit-identical).
template <int NB>
__global__ __launch_bounds__(256)
void kernel_gemv_q8_0_swiglu_q8_v2(
    const BlockQ8_0 * __restrict__ W_gate,
    const BlockQ8_0 * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y_f32,
    BlockQ8_1 * __restrict__ Y_q8,
    int M)
{
    __shared__ float s_out[32];
    const int nb_out  = M >> 5;
    const int out_blk = blockIdx.x;
    const int tok     = blockIdx.y;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int b_off   = lane >> 2;
    const int q_off   = (lane & 3) * 8;
    const BlockQ8_1 * xt = X + (size_t)tok * NB;

    #pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
        const int r_loc = r_it * 8 + wave_id;
        const int row   = out_blk * 32 + r_loc;
        const BlockQ8_0 * wg = W_gate + (size_t)row * NB;
        const BlockQ8_0 * wu = W_up   + (size_t)row * NB;
        float ag = 0.0f, au = 0.0f;
        #pragma unroll
        for (int i = 0; i < NB / 8; ++i) {
            const int b = b_off + 8 * i;
            const float dg = fp16_to_f32(wg[b].d);
            const int g0 = load_i32_unaligned(wg[b].qs + q_off);
            const int g1 = load_i32_unaligned(wg[b].qs + q_off + 4);
            const float du = fp16_to_f32(wu[b].d);
            const int u0 = load_i32_unaligned(wu[b].qs + q_off);
            const int u1 = load_i32_unaligned(wu[b].qs + q_off + 4);
            const BlockQ8_1 & xb = xt[b];
            const float dx = fp16_to_f32(xb.d);
            const int x0 = load_i32_aligned(xb.qs + q_off);
            const int x1 = load_i32_aligned(xb.qs + q_off + 4);
            ag += (dg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));
            au += (du * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0));
        }
        const float sg = warp_sum32(ag);
        const float su = warp_sum32(au);
        if (lane == 0) s_out[r_loc] = silu_f32(sg) * su;
    }
    __syncthreads();
    if (wave_id == 0) {
        const float v = s_out[lane];
        if (Y_f32) Y_f32[(size_t)tok * M + out_blk * 32 + lane] = v;
        wave32_store_q8_1(v, Y_q8 + (size_t)tok * nb_out + out_blk, lane);
    }
}

// v3 (T <= 4): 4 rows per WG, 2 waves per row (each half of K) -> M/4 WGs (128 for the shared expert instead of 16).
// Each WG writes its 4 SwiGLU values to a global scratch; the last of the 8 WGs of a 32-row group (ticket) quantizes
// the group to BlockQ8_1 and resets the ticket.
constexpr int kShexpMaxT = 4, kShexpMaxM = 4096;
float    * g_shexp_vals    = nullptr; // [kShexpMaxT * kShexpMaxM]
uint32_t * g_shexp_tickets = nullptr; // [kShexpMaxT * kShexpMaxM / 32]

template <int NB>
__global__ __launch_bounds__(256)
void kernel_gemv_q8_0_swiglu_q8_v3(
    const BlockQ8_0 * __restrict__ W_gate,
    const BlockQ8_0 * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y_f32,
    BlockQ8_1 * __restrict__ Y_q8,
    int M, float * __restrict__ vals, uint32_t * __restrict__ tickets)
{
    __shared__ float s_g[8], s_u[8];
    __shared__ bool  s_last;
    const int tok     = blockIdx.y;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int r_loc   = wave_id >> 1;          // 0..3
    const int half    = wave_id & 1;
    const int row     = blockIdx.x * 4 + r_loc;
    const int b_off   = lane >> 2;
    const int q_off   = (lane & 3) * 8;
    const BlockQ8_1 * xt = X + (size_t)tok * NB;
    const BlockQ8_0 * wg = W_gate + (size_t)row * NB;
    const BlockQ8_0 * wu = W_up   + (size_t)row * NB;

    float ag = 0.0f, au = 0.0f;
    #pragma unroll
    for (int i = 0; i < NB / 16; ++i) {
        const int b = half * (NB / 2) + b_off + 8 * i;
        const float dg = fp16_to_f32(wg[b].d);
        const int g0 = load_i32_unaligned(wg[b].qs + q_off);
        const int g1 = load_i32_unaligned(wg[b].qs + q_off + 4);
        const float du = fp16_to_f32(wu[b].d);
        const int u0 = load_i32_unaligned(wu[b].qs + q_off);
        const int u1 = load_i32_unaligned(wu[b].qs + q_off + 4);
        const BlockQ8_1 & xb = xt[b];
        const float dx = fp16_to_f32(xb.d);
        const int x0 = load_i32_aligned(xb.qs + q_off);
        const int x1 = load_i32_aligned(xb.qs + q_off + 4);
        ag += (dg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));
        au += (du * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0));
    }
    ag = warp_sum32(ag);
    au = warp_sum32(au);
    if (lane == 0) { s_g[wave_id] = ag; s_u[wave_id] = au; }
    __syncthreads();

    const int grp    = (blockIdx.x * 4) >> 5;   // 32-row output group
    const int nb_out = M >> 5;
    if (threadIdx.x < 4) {
        const int r = blockIdx.x * 4 + threadIdx.x;
        const float g = s_g[2 * threadIdx.x] + s_g[2 * threadIdx.x + 1];
        const float u = s_u[2 * threadIdx.x] + s_u[2 * threadIdx.x + 1];
        vals[(size_t)tok * M + r] = silu_f32(g) * u;
        __threadfence();
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t t = atomicAdd(&tickets[tok * nb_out + grp], 1u);
        s_last = (t == 7u);
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    if (wave_id == 0) {
        const float v = ((volatile const float *)vals)[(size_t)tok * M + grp * 32 + lane];
        if (Y_f32) Y_f32[(size_t)tok * M + grp * 32 + lane] = v;
        wave32_store_q8_1(v, Y_q8 + (size_t)tok * nb_out + grp, lane);
        if (lane == 0) tickets[tok * nb_out + grp] = 0u;
    }
}

template <int T_COLS>
__global__ __launch_bounds__(128)
void kernel_gemv_q8_0_swiglu(
    const BlockQ8_0 * __restrict__ W_gate,
    const BlockQ8_0 * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y_f32,
    BlockQ8_1 * __restrict__ Y_q8,
    int M, int K)
{
    (void)Y_q8;
    const int nb = K >> 5;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= M) return;

    const BlockQ8_0 * wg = W_gate + (size_t)row * nb;
    const BlockQ8_0 * wu = W_up   + (size_t)row * nb;
    const int b_off = lane >> 2;
    const int q_off = (lane & 3) * 8;

    float ag[T_COLS], au[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    for (int b = b_off; b < nb; b += 8) {
        const float dg = fp16_to_f32(wg[b].d);
        const int g0 = load_i32_unaligned(wg[b].qs + q_off);
        const int g1 = load_i32_unaligned(wg[b].qs + q_off + 4);
        const float du = fp16_to_f32(wu[b].d);
        const int u0 = load_i32_unaligned(wu[b].qs + q_off);
        const int u1 = load_i32_unaligned(wu[b].qs + q_off + 4);

        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            const BlockQ8_1 & xb = X[(size_t)t * nb + b];
            const float dx = fp16_to_f32(xb.d);
            const int x0 = load_i32_aligned(xb.qs + q_off);
            const int x1 = load_i32_aligned(xb.qs + q_off + 4);
            ag[t] += (dg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));
            au[t] += (du * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0));
        }
    }

    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const float sg = warp_sum32(ag[t]);
        const float su = warp_sum32(au[t]);
        if (lane == 0 && Y_f32) {
            Y_f32[(size_t)t * M + row] = silu_f32(sg) * su;
        }
    }
}

// ============================================================================
// 3. Q5_K x Q8_1 Dense GEMV (attn_qkv_gate M=12288 K=2048, blk.40 weights)
//    Wave32: 1 superblock (256 elems) per wave step!
// ============================================================================
// Branchless aligned 32-bit scale+min unpack for Q4_K / Q5_K (zero warp divergence!)
__device__ __forceinline__ void unpack_k4_scales_pair(
    const uint8_t * scales, int pair, uint32_t & sc0, uint32_t & m0, uint32_t & sc1, uint32_t & m1)
{
    const uint32_t s0 = load_u32_aligned(scales + 0);
    const uint32_t s1 = load_u32_aligned(scales + 4);
    const uint32_t s2 = load_u32_aligned(scales + 8);
    const uint32_t sh = (pair & 1) * 16;

    const uint32_t lo_sc0 = (s0 >> sh) & 63u;
    const uint32_t lo_sc1 = (s0 >> (sh + 8)) & 63u;
    const uint32_t lo_m0  = (s1 >> sh) & 63u;
    const uint32_t lo_m1  = (s1 >> (sh + 8)) & 63u;

    const uint32_t t2_0   = (s2 >> sh) & 0xFFu;
    const uint32_t t2_1   = (s2 >> (sh + 8)) & 0xFFu;
    const uint32_t hi_sc0 = (t2_0 & 0xFu) | (((s0 >> (sh + 6)) & 3u) << 4);
    const uint32_t hi_m0  = (t2_0 >> 4)   | (((s1 >> (sh + 6)) & 3u) << 4);
    const uint32_t hi_sc1 = (t2_1 & 0xFu) | (((s0 >> (sh + 14)) & 3u) << 4);
    const uint32_t hi_m1  = (t2_1 >> 4)   | (((s1 >> (sh + 14)) & 3u) << 4);

    const bool hi = (pair >= 2);
    sc0 = hi ? hi_sc0 : lo_sc0;
    sc1 = hi ? hi_sc1 : lo_sc1;
    m0  = hi ? hi_m0  : lo_m0;
    m1  = hi ? hi_m1  : lo_m1;
}

__device__ __forceinline__ void unpack_q5_k_lane(
    const BlockQ5_K & blk, int pair, int q,
    int & w0, int & w1, float & ds0, float & ds1, float & dm0, float & dm1)
{
    const uint32_t dd = load_u32_aligned(&blk.d);
    const float d    = fp16_to_f32((uint16_t)(dd & 0xFFFFu));
    const float dmin = fp16_to_f32((uint16_t)(dd >> 16));
    uint32_t sc0, m0, sc1, m1;
    unpack_k4_scales_pair(blk.scales, pair, sc0, m0, sc1, m1);
    ds0 = d * (float)sc0;
    ds1 = d * (float)sc1;
    dm0 = dmin * (float)m0;
    dm1 = dmin * (float)m1;

    const uint32_t ql4 = load_u32_aligned(blk.qs + pair * 32 + q * 4);
    const uint32_t qh4 = load_u32_aligned(blk.qh + q * 4);
    const uint32_t sh0 = pair * 2;
    const uint32_t sh1 = sh0 + 1;

    w0 = (int)((ql4 & 0x0F0F0F0Fu) | (((qh4 >> sh0) & 0x01010101u) << 4));
    w1 = (int)(((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> sh1) & 0x01010101u) << 4));
}

// Ultra-fast 16-lanes/superblock (2 superblocks/step, uint2 64-bit loads, chained 2x sdot4!) Q5_K GEMV
// for K == 2048 (attn_qkv_gate across all 30 GDN layers!). Cuts scale unpacks & FP32 FMAs in HALF!
template <int T_COLS>
__global__ __launch_bounds__(256)
void kernel_gemv_q5_k_k2048_lds(
    const BlockQ5_K * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    int M, float scale_const)
{
    // 16 int2s per (odd, t, b): indexed by (pair * 4 + q4) -> 100% bank-conflict-free ds_load_b64!
    __shared__ int2   s_xq[2][T_COLS][8][16];
    __shared__ float2 s_xds[2][T_COLS][8][4];

    const int tid     = threadIdx.x; // 0..255
    const int blk_idx = tid >> 2;    // 0..63
    const int q4_ld   = tid & 3;     // 0..3 -> 8 bytes (int2)
    const int b_ld    = blk_idx >> 3;
    const int pair_ld = (blk_idx >> 1) & 3;
    const int odd_ld  = blk_idx & 1;

    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const BlockQ8_1 & xb = X[(size_t)t * 64 + blk_idx];
        int2 x2;
        x2.x = load_i32_aligned(xb.qs + q4_ld * 8 + 0);
        x2.y = load_i32_aligned(xb.qs + q4_ld * 8 + 4);
        s_xq[odd_ld][t][b_ld][pair_ld * 4 + q4_ld] = x2;
        if (q4_ld == 0) {
            const uint32_t xds = load_u32_aligned(&xb.d);
            s_xds[odd_ld][t][b_ld][pair_ld] = make_float2(
                fp16_to_f32((uint16_t)(xds & 0xFFFFu)),
                fp16_to_f32((uint16_t)(xds >> 16)));
        }
    }
    __syncthreads();

    const int wave_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = blockIdx.x * 8 + wave_id;
    if (row >= M) return;

    const int b_half = lane >> 4;          // 0 or 1 (2 superblocks in parallel per wave!)
    const int pair   = (lane >> 2) & 3;    // 0..3
    const int q4     = lane & 3;           // 0..3 -> 8 elems
    const int pq_idx = pair * 4 + q4;
    const uint32_t sh0 = pair * 2;
    const uint32_t sh1 = sh0 + 1;
    const float q0_mask = (q4 == 0) ? 1.0f : 0.0f;

    const BlockQ5_K * w0 = W + (size_t)row * 8;

    float acc[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) acc[t] = 0.0f;

    #pragma unroll 1
    for (int b = 0; b < 8; b += 2) {
        const int bi = b + b_half;
        const BlockQ5_K & blk = w0[bi];

        const uint32_t dd = load_u32_aligned(&blk.d);
        const float d     = fp16_to_f32((uint16_t)(dd & 0xFFFFu));
        const float dmin  = fp16_to_f32((uint16_t)(dd >> 16));
        uint32_t sc0, m0, sc1, m1;
        unpack_k4_scales_pair(blk.scales, pair, sc0, m0, sc1, m1);
        const float ds0 = d * (float)sc0;
        const float ds1 = d * (float)sc1;
        const float dm0 = (dmin * (float)m0) * q0_mask;
        const float dm1 = (dmin * (float)m1) * q0_mask;

        const uint2 ql = *reinterpret_cast<const uint2 *>(blk.qs + pair * 32 + q4 * 8);
        const uint2 qh = *reinterpret_cast<const uint2 *>(blk.qh + q4 * 8);

        const int a0_lo = (int)((ql.x & 0x0F0F0F0Fu) | (((qh.x >> sh0) & 0x01010101u) << 4));
        const int a0_hi = (int)((ql.y & 0x0F0F0F0Fu) | (((qh.y >> sh0) & 0x01010101u) << 4));
        const int a1_lo = (int)(((ql.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> sh1) & 0x01010101u) << 4));
        const int a1_hi = (int)(((ql.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> sh1) & 0x01010101u) << 4));

        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            const int2   xv0  = s_xq[0][t][bi][pq_idx];
            const int2   xv1  = s_xq[1][t][bi][pq_idx];
            const float2 xds0 = s_xds[0][t][bi][pair];
            const float2 xds1 = s_xds[1][t][bi][pair];
            const int p0 = sdot4(a0_hi, xv0.y, sdot4(a0_lo, xv0.x, 0));
            const int p1 = sdot4(a1_hi, xv1.y, sdot4(a1_lo, xv1.x, 0));
            acc[t] += (ds0 * xds0.x) * (float)p0
                    + (ds1 * xds1.x) * (float)p1
                    - (dm0 * xds0.y + dm1 * xds1.y);
        }
    }

    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const float s0 = warp_sum32(acc[t]) * scale_const;
        if (lane == 0) Y[(size_t)t * M + row] = s0;
    }
}

__device__ __forceinline__ float dot_q5_k_block_lane(
    const BlockQ5_K & blk, const BlockQ8_1 * xb_base, int lane)
{
    const int pair = lane >> 3;
    const int q    = lane & 7;
    const int sb0  = pair * 2;
    const int sb1  = sb0 + 1;
    int w0, w1;
    float ds0, ds1, dm0, dm1;
    unpack_q5_k_lane(blk, pair, q, w0, w1, ds0, ds1, dm0, dm1);
    const BlockQ8_1 & x0 = xb_base[sb0];
    const BlockQ8_1 & x1 = xb_base[sb1];
    const uint32_t xds0 = load_u32_aligned(&x0.d);
    const uint32_t xds1 = load_u32_aligned(&x1.d);
    float sum = (ds0 * fp16_to_f32((uint16_t)(xds0 & 0xFFFFu))) * (float)sdot4(w0, load_i32_aligned(x0.qs + q * 4), 0)
              + (ds1 * fp16_to_f32((uint16_t)(xds1 & 0xFFFFu))) * (float)sdot4(w1, load_i32_aligned(x1.qs + q * 4), 0);
    if (q == 0) sum -= dm0 * fp16_to_f32((uint16_t)(xds0 >> 16)) + dm1 * fp16_to_f32((uint16_t)(xds1 >> 16));
    return sum;
}

// R=1 row/wave for T >= 2 halves VGPR pressure on RDNA3 (2x occupancy for Q5_K T=2..4!)
template <int T_COLS>
__global__ __launch_bounds__(128)
void kernel_gemv_q5_k_r1(
    const BlockQ5_K * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, float scale_const)
{
    const int nb_k    = K >> 8;
    const int nb_q8   = K >> 5;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= M) return;

    const int pair = lane >> 3;
    const int q    = lane & 7;
    const int sb0  = pair * 2;
    const int sb1  = sb0 + 1;

    const BlockQ5_K * w0 = W + (size_t)row * nb_k;
    float acc[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) acc[t] = 0.0f;

    #pragma unroll 4
    for (int b = 0; b < nb_k; ++b) {
        int a0, a1;
        float ds0, ds1, dm0, dm1;
        unpack_q5_k_lane(w0[b], pair, q, a0, a1, ds0, ds1, dm0, dm1);

        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            const BlockQ8_1 & x0 = X[(size_t)t * nb_q8 + b * 8 + sb0];
            const BlockQ8_1 & x1 = X[(size_t)t * nb_q8 + b * 8 + sb1];
            const int xv0 = load_i32_aligned(x0.qs + q * 4);
            const int xv1 = load_i32_aligned(x1.qs + q * 4);
            const uint32_t xds0 = load_u32_aligned(&x0.d);
            const uint32_t xds1 = load_u32_aligned(&x1.d);
            const float dx0 = fp16_to_f32((uint16_t)(xds0 & 0xFFFFu));
            const float dx1 = fp16_to_f32((uint16_t)(xds1 & 0xFFFFu));
            acc[t] += (ds0 * dx0) * (float)sdot4(a0, xv0, 0) + (ds1 * dx1) * (float)sdot4(a1, xv1, 0);
            if (q == 0) {
                acc[t] -= dm0 * fp16_to_f32((uint16_t)(xds0 >> 16))
                        + dm1 * fp16_to_f32((uint16_t)(xds1 >> 16));
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const float s0 = warp_sum32(acc[t]) * scale_const;
        if (lane == 0) Y[(size_t)t * M + row] = s0;
    }
}

template <int T_COLS>
__global__ __launch_bounds__(128)
void kernel_gemv_q5_k(
    const BlockQ5_K * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, float scale_const)
{
    const int nb_k  = K >> 8;
    const int nb_q8 = K >> 5;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + wave_id) * 2;
    if (row0 >= M) return;
    const bool has_r1 = (row0 + 1) < M;

    const int pair = lane >> 3;
    const int q    = lane & 7;
    const int sb0  = pair * 2;
    const int sb1  = sb0 + 1;

    const BlockQ5_K * w0 = W + (size_t)row0 * nb_k;
    const BlockQ5_K * w1 = has_r1 ? (w0 + nb_k) : w0;

    float acc0[T_COLS], acc1[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    for (int b = 0; b < nb_k; ++b) {
        int a0_0, a0_1, a1_0 = 0, a1_1 = 0;
        float ds0_0, ds0_1, dm0_0, dm0_1, ds1_0 = 0, ds1_1 = 0, dm1_0 = 0, dm1_1 = 0;
        unpack_q5_k_lane(w0[b], pair, q, a0_0, a0_1, ds0_0, ds0_1, dm0_0, dm0_1);
        if (has_r1) unpack_q5_k_lane(w1[b], pair, q, a1_0, a1_1, ds1_0, ds1_1, dm1_0, dm1_1);

        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            const BlockQ8_1 & x0 = X[(size_t)t * nb_q8 + b * 8 + sb0];
            const BlockQ8_1 & x1 = X[(size_t)t * nb_q8 + b * 8 + sb1];
            const int xv0 = load_i32_aligned(x0.qs + q * 4);
            const int xv1 = load_i32_aligned(x1.qs + q * 4);
            const uint32_t xds0 = load_u32_aligned(&x0.d);
            const uint32_t xds1 = load_u32_aligned(&x1.d);
            const float dx0 = fp16_to_f32((uint16_t)(xds0 & 0xFFFFu));
            const float dx1 = fp16_to_f32((uint16_t)(xds1 & 0xFFFFu));
            const float xs0 = fp16_to_f32((uint16_t)(xds0 >> 16));
            const float xs1 = fp16_to_f32((uint16_t)(xds1 >> 16));
            acc0[t] += (ds0_0 * dx0) * (float)sdot4(a0_0, xv0, 0) + (ds0_1 * dx1) * (float)sdot4(a0_1, xv1, 0);
            if (q == 0) acc0[t] -= dm0_0 * xs0 + dm0_1 * xs1;
            if (has_r1) {
                acc1[t] += (ds1_0 * dx0) * (float)sdot4(a1_0, xv0, 0) + (ds1_1 * dx1) * (float)sdot4(a1_1, xv1, 0);
                if (q == 0) acc1[t] -= dm1_0 * xs0 + dm1_1 * xs1;
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const float s0 = warp_sum32(acc0[t]) * scale_const;
        const float s1 = has_r1 ? (warp_sum32(acc1[t]) * scale_const) : 0.0f;
        if (lane == 0) {
            Y[(size_t)t * M + row0] = s0;
            if (has_r1) Y[(size_t)t * M + row0 + 1] = s1;
        }
    }
}

template <int T_COLS>
__global__ __launch_bounds__(128)
void kernel_gemv_q5_k_swiglu(
    const BlockQ5_K * __restrict__ W_gate,
    const BlockQ5_K * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y_f32,
    int M, int K)
{
    const int nb_k  = K >> 8;
    const int nb_q8 = K >> 5;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= M) return;

    const BlockQ5_K * wg = W_gate + (size_t)row * nb_k;
    const BlockQ5_K * wu = W_up   + (size_t)row * nb_k;
    float ag[T_COLS], au[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    for (int b = 0; b < nb_k; ++b) {
        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            const BlockQ8_1 * xb = X + (size_t)t * nb_q8 + b * 8;
            ag[t] += dot_q5_k_block_lane(wg[b], xb, lane);
            au[t] += dot_q5_k_block_lane(wu[b], xb, lane);
        }
    }
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const float sg = warp_sum32(ag[t]);
        const float su = warp_sum32(au[t]);
        if (lane == 0) Y_f32[(size_t)t * M + row] = silu_f32(sg) * su;
    }
}

// ============================================================================
// 4. Q6_K x Q8_1 Dense GEMV (output.weight M=248320 K=2048 + 32K Infinity-Cache draft head!)
//    Wave32: 1 superblock (256 elems) per wave step:
//      half = lane >> 4 (0..1 -> 128 elems), l4 = (lane & 15) * 2 (actually 8 lanes x 4 elems per 32-elem sub-half!)
//      Specifically: half = lane >> 4 (0..1), seg = (lane >> 3) & 1 (0..1 -> 0..15 vs 16..31),
//      sub = (lane & 7) -> 4 elems? Even cleaner:
//      half = lane >> 4 (0..1 -> n=0 or n=128)
//      group4 = (lane >> 3) & 1 (0..1 -> q1/q2 vs q3/q4? Wait: 16 lanes per half = 8 elems/lane!)
//      Let l0 = (lane & 7) * 4 (0,4,8,12,16,20,24,28 inside [0..31]):
//      quad = (lane >> 3) & 1 (0 -> q1 & q2 [offsets 0, 32], 1 -> q3 & q4 [offsets 64, 96])!
//      Each lane handles 4+4 = 8 contiguous elements -> 2 x sdot4! 100% coalesced!
// ============================================================================
template <int T_COLS>
__global__ __launch_bounds__(128)
void kernel_gemv_q6_k(
    const BlockQ6_K * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, float scale_const)
{
    const int nb_k  = K >> 8;
    const int nb_q8 = K >> 5;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + wave_id) * 2;
    if (row0 >= M) return;
    const bool has_r1 = (row0 + 1) < M;

    const int half = lane >> 4;          // 0 or 1 (128-elem half)
    const int quad = (lane >> 3) & 1;    // 0 -> (q1,q2) low nibbles; 1 -> (q3,q4) high nibbles
    const int l    = (lane & 7) * 4;     // 0,4,8,12,16,20,24,28
    const int is   = l >> 4;             // 0 or 1 (16-elem scale half)
    const int sb_a = half * 4 + quad * 2;     // Q8_1 block index for first 4 elems (0,2,4,6)
    const int sb_b = sb_a + 1;                // Q8_1 block index for second 4 elems (1,3,5,7)
    const int sc_a_idx = half * 8 + quad * 4 + is;
    const int sc_b_idx = sc_a_idx + 2;
    const int ql_shift = quad * 4;
    const int qh_sh_a  = quad * 4;
    const int qh_sh_b  = quad * 4 + 2;

    const BlockQ6_K * w0 = W + (size_t)row0 * nb_k;
    const BlockQ6_K * w1 = has_r1 ? (w0 + nb_k) : w0;

    float acc0[T_COLS], acc1[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    auto unpack_q6k_pair = [&](const BlockQ6_K & blk, int & wa, int & wb, float & da, float & db) {
        const uint32_t qla = load_u32_unaligned(blk.ql + half * 64 + l);
        const uint32_t qlb = load_u32_unaligned(blk.ql + half * 64 + 32 + l);
        const uint32_t qh  = load_u32_unaligned(blk.qh + half * 32 + l);
        const uint32_t va  = ((qla >> ql_shift) & 0x0F0F0F0Fu) | (((qh >> qh_sh_a) & 0x03030303u) << 4);
        const uint32_t vb  = ((qlb >> ql_shift) & 0x0F0F0F0Fu) | (((qh >> qh_sh_b) & 0x03030303u) << 4);
        // Signed subtract 32 per byte: ((v ^ 0x80808080) - 0x20202020) ^ 0x80808080
        wa = (int)(((va ^ 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        wb = (int)(((vb ^ 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const float d = fp16_to_f32(load_u16_unaligned(&blk.d));
        da = d * (float)blk.scales[sc_a_idx];
        db = d * (float)blk.scales[sc_b_idx];
    };

    for (int b = 0; b < nb_k; ++b) {
        int wa0, wb0, wa1 = 0, wb1 = 0;
        float da0, db0, da1 = 0.0f, db1 = 0.0f;
        unpack_q6k_pair(w0[b], wa0, wb0, da0, db0);
        if (has_r1) unpack_q6k_pair(w1[b], wa1, wb1, da1, db1);

        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            const BlockQ8_1 & xa = X[(size_t)t * nb_q8 + b * 8 + sb_a];
            const BlockQ8_1 & xb = X[(size_t)t * nb_q8 + b * 8 + sb_b];
            const int xva = load_i32_unaligned(xa.qs + l);
            const int xvb = load_i32_unaligned(xb.qs + l);
            const float dxa = fp16_to_f32(xa.d);
            const float dxb = fp16_to_f32(xb.d);

            acc0[t] += (da0 * dxa) * (float)sdot4(wa0, xva, 0) + (db0 * dxb) * (float)sdot4(wb0, xvb, 0);
            if (has_r1) {
                acc1[t] += (da1 * dxa) * (float)sdot4(wa1, xva, 0) + (db1 * dxb) * (float)sdot4(wb1, xvb, 0);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const float s0 = warp_sum32(acc0[t]) * scale_const;
        const float s1 = has_r1 ? (warp_sum32(acc1[t]) * scale_const) : 0.0f;
        if (lane == 0) {
            Y[(size_t)t * M + row0] = s0;
            if (has_r1) Y[(size_t)t * M + row0 + 1] = s1;
        }
    }
}

// ============================================================================
// 5. Wave32 Short-K Q6_K x F32 (K == 256: hc_attn_up / hc_ffn_up, fused PRE_SILU)
//    32 lanes = 1 full 256-element superblock! Zero loop, 4 rows/wave (16 rows/WG)!
// ============================================================================
template <int T_COLS, bool PRE_SILU>
__global__ __launch_bounds__(128)
void kernel_gemv_q6_k_shortk256(
    const BlockQ6_K * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int M, int x_stride_floats)
{
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + wave_id) * 2;
    if (row0 >= M) return;
    const bool has_r1 = (row0 + 1) < M;

    const int half = lane >> 4;
    const int quad = (lane >> 3) & 1;
    const int l    = (lane & 7) * 4;
    const int is   = l >> 4;
    const int off_a = half * 128 + quad * 64 + l;
    const int off_b = off_a + 32;
    const int sc_a_idx = half * 8 + quad * 4 + is;
    const int sc_b_idx = sc_a_idx + 2;
    const int ql_shift = quad * 4;
    const int qh_sh_a  = quad * 4;
    const int qh_sh_b  = quad * 4 + 2;

    // Preload X[t] into registers once (with optional PRE_SILU!)
    float4 xa[T_COLS], xb[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const float * xt = X + (size_t)t * x_stride_floats;
        xa[t] = *reinterpret_cast<const float4 *>(xt + off_a);
        xb[t] = *reinterpret_cast<const float4 *>(xt + off_b);
        if constexpr (PRE_SILU) {
            xa[t].x = silu_f32(xa[t].x); xa[t].y = silu_f32(xa[t].y);
            xa[t].z = silu_f32(xa[t].z); xa[t].w = silu_f32(xa[t].w);
            xb[t].x = silu_f32(xb[t].x); xb[t].y = silu_f32(xb[t].y);
            xb[t].z = silu_f32(xb[t].z); xb[t].w = silu_f32(xb[t].w);
        }
    }

    auto dot_row = [&](int r) {
        const BlockQ6_K & blk = W[r];
        const uint32_t qla = load_u32_unaligned(blk.ql + half * 64 + l);
        const uint32_t qlb = load_u32_unaligned(blk.ql + half * 64 + 32 + l);
        const uint32_t qh  = load_u32_unaligned(blk.qh + half * 32 + l);
        const uint32_t va  = ((qla >> ql_shift) & 0x0F0F0F0Fu) | (((qh >> qh_sh_a) & 0x03030303u) << 4);
        const uint32_t vb  = ((qlb >> ql_shift) & 0x0F0F0F0Fu) | (((qh >> qh_sh_b) & 0x03030303u) << 4);
        const float d  = fp16_to_f32(load_u16_unaligned(&blk.d));
        const float da = d * (float)blk.scales[sc_a_idx];
        const float db = d * (float)blk.scales[sc_b_idx];

        const float wa0 = (float)((int)(va & 0xFFu) - 32);
        const float wa1 = (float)((int)((va >> 8) & 0xFFu) - 32);
        const float wa2 = (float)((int)((va >> 16) & 0xFFu) - 32);
        const float wa3 = (float)((int)((va >> 24) & 0xFFu) - 32);
        const float wb0 = (float)((int)(vb & 0xFFu) - 32);
        const float wb1 = (float)((int)((vb >> 8) & 0xFFu) - 32);
        const float wb2 = (float)((int)((vb >> 16) & 0xFFu) - 32);
        const float wb3 = (float)((int)((vb >> 24) & 0xFFu) - 32);

        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            float acc = da * (wa0 * xa[t].x + wa1 * xa[t].y + wa2 * xa[t].z + wa3 * xa[t].w)
                      + db * (wb0 * xb[t].x + wb1 * xb[t].y + wb2 * xb[t].z + wb3 * xb[t].w);
            acc = warp_sum32(acc);
            if (lane == 0) Y[(size_t)t * M + r] = acc;
        }
    };

    dot_row(row0);
    if (has_r1) dot_row(row0 + 1);
}

// ============================================================================
// 6. BF16 x F32 Dense GEMV
// ============================================================================
template <int T_COLS>
__global__ __launch_bounds__(128)
void kernel_gemv_bf16(
    const uint16_t * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int M, int K)
{
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= M) return;

    const uint16_t * wr = W + (size_t)row * K;
    float acc[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) acc[t] = 0.0f;

    for (int k = lane * 4; k < K; k += 128) {
        const uint2 wu = *reinterpret_cast<const uint2 *>(wr + k);
        const float w0 = bf16_to_f32(wu.x & 0xFFFFu);
        const float w1 = bf16_to_f32(wu.x >> 16);
        const float w2 = bf16_to_f32(wu.y & 0xFFFFu);
        const float w3 = bf16_to_f32(wu.y >> 16);
        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            const float4 xv = *reinterpret_cast<const float4 *>(X + (size_t)t * K + k);
            acc[t] += w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
        }
    }
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const float s = warp_sum32(acc[t]);
        if (lane == 0) Y[(size_t)t * M + row] = s;
    }
}

// ============================================================================
// 7. MoE Fused IQ4_XS Gate + Up + SwiGLU -> BlockQ8_1 (blk.0..39, M=512, K=2048)
//    Grid: x = M / 32 (16 blocks -> each WG computes 32 output rows = 1 Q8_1 block directly in LDS!)
//          y = n_used * T (single batched dispatch for ALL tokens & slots!)
//    Each WG has 4 waves (128 threads), looping 8 iterations of 4 rows = 32 rows,
//    then 1 Wave32 quantizes all 32 SwiGLU outputs directly into 1 BlockQ8_1! ZERO intermediate F32 write!
// ============================================================================
__device__ __forceinline__ float dot_iq4_xs_block_lane(
    const BlockIQ4_XS & blk, const BlockQ8_1 * xb_base, int lane, const int8_t * lut)
{
    // 32 lanes = 8 subblocks of 32 x 4 lanes per subblock
    const int sb = lane >> 2;         // 0..7
    const int q  = (lane & 3) * 4;    // 0,4,8,12 inside 16-byte qs[sb]
    const uint32_t dsh = load_u32_aligned(&blk.d);
    const uint32_t sl4 = load_u32_aligned(blk.scales_l);
    const uint32_t sh  = dsh >> 16;
    const int ls = (int)(((sl4 >> (4 * sb)) & 0xFu) | (((sh >> (2 * sb)) & 3u) << 4));
    const float dl = fp16_to_f32((uint16_t)(dsh & 0xFFFFu)) * (float)(ls - 32);

    const uint32_t q4 = load_u32_aligned(blk.qs + sb * 16 + q);
    const uint32_t b0 = (uint8_t)lut[q4 & 0xFu]
                      | ((uint32_t)(uint8_t)lut[(q4 >> 8)  & 0xFu] << 8)
                      | ((uint32_t)(uint8_t)lut[(q4 >> 16) & 0xFu] << 16)
                      | ((uint32_t)(uint8_t)lut[(q4 >> 24) & 0xFu] << 24);
    const uint32_t b1 = (uint8_t)lut[(q4 >> 4)  & 0xFu]
                      | ((uint32_t)(uint8_t)lut[(q4 >> 12) & 0xFu] << 8)
                      | ((uint32_t)(uint8_t)lut[(q4 >> 20) & 0xFu] << 16)
                      | ((uint32_t)(uint8_t)lut[(q4 >> 28) & 0xFu] << 24);

    const BlockQ8_1 & xb = xb_base[sb];
    const int x0 = load_i32_aligned(xb.qs + q);
    const int x1 = load_i32_aligned(xb.qs + q + 16);
    const int dp = sdot4((int)b1, x1, sdot4((int)b0, x0, 0));
    return (dl * fp16_to_f32(xb.d)) * (float)dp;
}

__global__ __launch_bounds__(128)
void kernel_moe_iq4_xs_swiglu_q8(
    const BlockIQ4_XS * __restrict__ W_gate,
    const BlockIQ4_XS * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    const int32_t * __restrict__ expert_ids,
    BlockQ8_1 * __restrict__ act_q8_out,
    int M, int K, int n_used)
{
    __shared__ int8_t s_lut[16];
    __shared__ float  s_out[32];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = c_iq4nl[threadIdx.x];
    __syncthreads();

    const int slot_global = blockIdx.y; // 0 .. T*n_used - 1
    const int tok         = slot_global / n_used;
    const int expert      = expert_ids[slot_global];
    const int out_blk     = blockIdx.x; // 0 .. M/32 - 1
    const int row_base    = out_blk * 32;
    const int nb_out      = M >> 5;

    if (expert < 0) {
        if (threadIdx.x < 32) {
            BlockQ8_1 * dst = act_q8_out + (size_t)slot_global * nb_out + out_blk;
            dst->qs[threadIdx.x] = 0;
            if (threadIdx.x == 0) { dst->d = 0; dst->s = 0; }
        }
        return;
    }

    const int nb_k  = K >> 8;
    const int nb_q8 = K >> 5;
    const size_t exp_stride = (size_t)M * nb_k;
    const BlockIQ4_XS * wg_exp = W_gate + (size_t)expert * exp_stride;
    const BlockIQ4_XS * wu_exp = W_up   + (size_t)expert * exp_stride;
    const BlockQ8_1   * xt     = X      + (size_t)tok * nb_q8;

    const int wave_id = threadIdx.x >> 5; // 0..3
    const int lane    = threadIdx.x & 31;

    // 4 waves compute 32 rows (8 rows per wave)
    #pragma unroll
    for (int r_it = 0; r_it < 8; ++r_it) {
        const int r_loc = r_it * 4 + wave_id;
        const int row   = row_base + r_loc;
        const BlockIQ4_XS * wg = wg_exp + (size_t)row * nb_k;
        const BlockIQ4_XS * wu = wu_exp + (size_t)row * nb_k;
        float ag = 0.0f, au = 0.0f;
        for (int b = 0; b < nb_k; ++b) {
            const BlockQ8_1 * xb = xt + b * 8;
            ag += dot_iq4_xs_block_lane(wg[b], xb, lane, s_lut);
            au += dot_iq4_xs_block_lane(wu[b], xb, lane, s_lut);
        }
        const float sg = warp_sum32(ag);
        const float su = warp_sum32(au);
        if (lane == 0) s_out[r_loc] = silu_f32(sg) * su;
    }
    __syncthreads();

    // Wave 0 quantizes all 32 SwiGLU outputs directly to BlockQ8_1!
    if (wave_id == 0) {
        wave32_store_q8_1(s_out[lane], act_q8_out + (size_t)slot_global * nb_out + out_blk, lane);
    }
}

// IQ4_NL 16-entry int8 table in 4 registers + v_perm_b32 lookup (no LDS traffic):
// lo = table[low nibbles of q4's 4 bytes], hi = table[high nibbles].
__device__ __forceinline__ void iq4nl_table_regs(uint32_t (&t)[4]) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        t[i] = (uint32_t)(uint8_t)c_iq4nl[4 * i]
             | ((uint32_t)(uint8_t)c_iq4nl[4 * i + 1] << 8)
             | ((uint32_t)(uint8_t)c_iq4nl[4 * i + 2] << 16)
             | ((uint32_t)(uint8_t)c_iq4nl[4 * i + 3] << 24);
    }
}

__device__ __forceinline__ void iq4nl_lookup(uint32_t q4, const uint32_t (&t)[4], uint32_t & lo, uint32_t & hi) {
    const uint32_t qo = q4 >> 4;
    const uint32_t el = __builtin_amdgcn_perm(t[1], t[0], q4 & 0x07070707u);
    const uint32_t eh = __builtin_amdgcn_perm(t[3], t[2], q4 & 0x07070707u);
    const uint32_t ol = __builtin_amdgcn_perm(t[1], t[0], qo & 0x07070707u);
    const uint32_t oh = __builtin_amdgcn_perm(t[3], t[2], qo & 0x07070707u);
    lo = __builtin_amdgcn_perm(eh, el, 0x03020100u | ((q4 & 0x08080808u) >> 1));
    hi = __builtin_amdgcn_perm(oh, ol, 0x03020100u | ((qo & 0x08080808u) >> 1));
}

// Same math (and summation order) as dot_iq4_xs_block_lane, table in registers.
__device__ __forceinline__ float dot_iq4_xs_block_lane_r(
    const BlockIQ4_XS & blk, const BlockQ8_1 * xb_base, int lane, const uint32_t (&t)[4])
{
    const int sb = lane >> 2;
    const int q  = (lane & 3) * 4;
    const uint32_t dsh = load_u32_aligned(&blk.d);
    const uint32_t sl4 = load_u32_aligned(blk.scales_l);
    const uint32_t sh  = dsh >> 16;
    const int ls = (int)(((sl4 >> (4 * sb)) & 0xFu) | (((sh >> (2 * sb)) & 3u) << 4));
    const float dl = fp16_to_f32((uint16_t)(dsh & 0xFFFFu)) * (float)(ls - 32);

    const uint32_t q4 = load_u32_aligned(blk.qs + sb * 16 + q);
    uint32_t b0, b1;
    iq4nl_lookup(q4, t, b0, b1);

    const BlockQ8_1 & xb = xb_base[sb];
    const int x0 = load_i32_aligned(xb.qs + q);
    const int x1 = load_i32_aligned(xb.qs + q + 16);
    const int dp = sdot4((int)b1, x1, sdot4((int)b0, x0, 0));
    return (dl * fp16_to_f32(xb.d)) * (float)dp;
}

// T=1 MoE gate+up+SwiGLU, K = NB_K * 256 known at compile time (fully unrolled superblock loop),
// register LUT, 8 waves x 4 rows = 32 rows per WG. Bit-identical to kernel_moe_iq4_xs_swiglu_q8.
template <int NB_K>
__global__ __launch_bounds__(256)
void kernel_moe_iq4_xs_swiglu_q8_v2(
    const BlockIQ4_XS * __restrict__ W_gate,
    const BlockIQ4_XS * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    const int32_t * __restrict__ expert_ids,
    BlockQ8_1 * __restrict__ act_q8_out,
    int M, int n_used)
{
    __shared__ float s_out[32];
    uint32_t tbl[4];
    iq4nl_table_regs(tbl);

    const int slot_global = blockIdx.y;
    const int tok         = slot_global / n_used;
    const int expert      = expert_ids[slot_global];
    const int out_blk     = blockIdx.x;
    const int row_base    = out_blk * 32;
    const int nb_out      = M >> 5;

    if (expert < 0) {
        if (threadIdx.x < 32) {
            BlockQ8_1 * dst = act_q8_out + (size_t)slot_global * nb_out + out_blk;
            dst->qs[threadIdx.x] = 0;
            if (threadIdx.x == 0) { dst->d = 0; dst->s = 0; }
        }
        return;
    }

    constexpr int nb_q8 = NB_K * 8;
    const size_t exp_stride = (size_t)M * NB_K;
    const BlockIQ4_XS * wg_exp = W_gate + (size_t)expert * exp_stride;
    const BlockIQ4_XS * wu_exp = W_up   + (size_t)expert * exp_stride;
    const BlockQ8_1   * xt     = X      + (size_t)tok * nb_q8;

    const int wave_id = threadIdx.x >> 5; // 0..7
    const int lane    = threadIdx.x & 31;

    #pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
        const int r_loc = r_it * 8 + wave_id;
        const int row   = row_base + r_loc;
        const BlockIQ4_XS * wg = wg_exp + (size_t)row * NB_K;
        const BlockIQ4_XS * wu = wu_exp + (size_t)row * NB_K;
        float ag = 0.0f, au = 0.0f;
        #pragma unroll
        for (int b = 0; b < NB_K; ++b) {
            const BlockQ8_1 * xb = xt + b * 8;
            ag += dot_iq4_xs_block_lane_r(wg[b], xb, lane, tbl);
            au += dot_iq4_xs_block_lane_r(wu[b], xb, lane, tbl);
        }
        const float sg = warp_sum32(ag);
        const float su = warp_sum32(au);
        if (lane == 0) s_out[r_loc] = silu_f32(sg) * su;
    }
    __syncthreads();
    if (wave_id == 0) {
        wave32_store_q8_1(s_out[lane], act_q8_out + (size_t)slot_global * nb_out + out_blk, lane);
    }
}

// ============================================================================
// 7b. Expert-Deduplicated MoE IQ4_XS Gate+Up+SwiGLU for T=2..4 verify passes!
//     Loads each unique expert's W_gate & W_up ONCE and dots against all matching
//     tokens in registers! On T=4 with ~30-50% expert overlap, saves ~30-45% MoE BW!
// ============================================================================
template <int MAX_T>
__global__ __launch_bounds__(256)
void kernel_moe_iq4_xs_swiglu_q8_dedup(
    const BlockIQ4_XS * __restrict__ W_gate,
    const BlockIQ4_XS * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    const int32_t * __restrict__ expert_ids,
    BlockQ8_1 * __restrict__ act_q8_out,
    int M, int K, int n_used, int T)
{
    __shared__ int8_t  s_lut[16];
    __shared__ float   s_out[MAX_T][32];
    __shared__ int32_t s_match_slots[MAX_T];
    __shared__ int32_t s_match_toks[MAX_T];
    __shared__ int32_t s_n_match;

    const int my_slot = blockIdx.y; // 0 .. T*n_used - 1
    const int total_slots = T * n_used;
    const int expert = expert_ids[my_slot];

    if (threadIdx.x < 16) s_lut[threadIdx.x] = c_iq4nl[threadIdx.x];

    if (threadIdx.x == 0) {
        int nm = 0;
        if (expert >= 0) {
            bool is_first = true;
            for (int s = 0; s < my_slot; ++s) {
                if (expert_ids[s] == expert) { is_first = false; break; }
            }
            if (is_first) {
                for (int s = my_slot; s < total_slots && nm < MAX_T; ++s) {
                    if (expert_ids[s] == expert) {
                        s_match_slots[nm] = s;
                        s_match_toks[nm]  = s / n_used;
                        nm++;
                    }
                }
            }
        }
        s_n_match = nm;
    }
    __syncthreads();

    const int out_blk = blockIdx.x;
    const int nb_out  = M >> 5;
    if (expert < 0) {
        if (threadIdx.x < 32) {
            BlockQ8_1 * dst = act_q8_out + (size_t)my_slot * nb_out + out_blk;
            dst->qs[threadIdx.x] = 0;
            if (threadIdx.x == 0) { dst->d = 0; dst->s = 0; }
        }
        return;
    }
    const int n_match = s_n_match;
    if (n_match == 0) return;

    const int nb_k  = K >> 8;
    const int nb_q8 = K >> 5;
    const size_t exp_stride = (size_t)M * nb_k;
    const BlockIQ4_XS * wg_exp = W_gate + (size_t)expert * exp_stride;
    const BlockIQ4_XS * wu_exp = W_up   + (size_t)expert * exp_stride;

    const int wave_id  = threadIdx.x >> 5; // 0..7 (8 waves/WG!)
    const int lane     = threadIdx.x & 31;
    uint32_t tbl[4];
    iq4nl_table_regs(tbl);
    const int row_base = out_blk * 32;
    const int sb       = lane >> 2;
    const int q        = (lane & 3) * 4;

    #pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
        const int r_loc = r_it * 8 + wave_id;
        const int row   = row_base + r_loc;
        const BlockIQ4_XS * wg = wg_exp + (size_t)row * nb_k;
        const BlockIQ4_XS * wu = wu_exp + (size_t)row * nb_k;

        float ag[MAX_T], au[MAX_T];
        #pragma unroll
        for (int m = 0; m < MAX_T; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

        for (int b = 0; b < nb_k; ++b) {
            const BlockIQ4_XS & bg = wg[b];
            const uint32_t dshg = load_u32_aligned(&bg.d);
            const uint32_t slg  = load_u32_aligned(bg.scales_l);
            const int lsg = (int)(((slg >> (4 * sb)) & 0xFu) | ((((dshg >> 16) >> (2 * sb)) & 3u) << 4));
            const float dlg = fp16_to_f32((uint16_t)(dshg & 0xFFFFu)) * (float)(lsg - 32);
            const uint32_t qg = load_u32_aligned(bg.qs + sb * 16 + q);
            uint32_t qg_lo, qg_hi;
            iq4nl_lookup(qg, tbl, qg_lo, qg_hi);
            const int g0 = (int)qg_lo;
            const int g1 = (int)qg_hi;

            const BlockIQ4_XS & bu = wu[b];
            const uint32_t dshu = load_u32_aligned(&bu.d);
            const uint32_t slu  = load_u32_aligned(bu.scales_l);
            const int lsu = (int)(((slu >> (4 * sb)) & 0xFu) | ((((dshu >> 16) >> (2 * sb)) & 3u) << 4));
            const float dlu = fp16_to_f32((uint16_t)(dshu & 0xFFFFu)) * (float)(lsu - 32);
            const uint32_t qu = load_u32_aligned(bu.qs + sb * 16 + q);
            uint32_t qu_lo, qu_hi;
            iq4nl_lookup(qu, tbl, qu_lo, qu_hi);
            const int u0 = (int)qu_lo;
            const int u1 = (int)qu_hi;

            for (int m = 0; m < n_match; ++m) {
                const BlockQ8_1 & xb = X[(size_t)s_match_toks[m] * nb_q8 + b * 8 + sb];
                const float dx = fp16_to_f32(xb.d);
                const int x0 = load_i32_aligned(xb.qs + q);
                const int x1 = load_i32_aligned(xb.qs + q + 16);
                ag[m] += (dlg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));
                au[m] += (dlu * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0));
            }
        }

        for (int m = 0; m < n_match; ++m) {
            const float sg = warp_sum32(ag[m]);
            const float su = warp_sum32(au[m]);
            if (lane == 0) s_out[m][r_loc] = silu_f32(sg) * su;
        }
    }
    __syncthreads();

    if (wave_id < n_match) {
        wave32_store_q8_1(s_out[wave_id][lane], act_q8_out + (size_t)s_match_slots[wave_id] * nb_out + out_blk, lane);
    }
}

// ============================================================================
// 8. MoE Fused Q5_K Gate + Up + SwiGLU -> BlockQ8_1 (blk.40 MTP head)
// ============================================================================
__global__ __launch_bounds__(128)
void kernel_moe_q5_k_swiglu_q8(
    const BlockQ5_K * __restrict__ W_gate,
    const BlockQ5_K * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    const int32_t * __restrict__ expert_ids,
    BlockQ8_1 * __restrict__ act_q8_out,
    int M, int K, int n_used)
{
    __shared__ float s_out[32];
    const int slot_global = blockIdx.y;
    const int tok         = slot_global / n_used;
    const int expert      = expert_ids[slot_global];
    const int out_blk     = blockIdx.x;
    const int row_base    = out_blk * 32;
    const int nb_out      = M >> 5;

    if (expert < 0) {
        if (threadIdx.x < 32) {
            BlockQ8_1 * dst = act_q8_out + (size_t)slot_global * nb_out + out_blk;
            dst->qs[threadIdx.x] = 0;
            if (threadIdx.x == 0) { dst->d = 0; dst->s = 0; }
        }
        return;
    }

    const int nb_k  = K >> 8;
    const int nb_q8 = K >> 5;
    const size_t exp_stride = (size_t)M * nb_k;
    const BlockQ5_K * wg_exp = W_gate + (size_t)expert * exp_stride;
    const BlockQ5_K * wu_exp = W_up   + (size_t)expert * exp_stride;
    const BlockQ8_1 * xt     = X      + (size_t)tok * nb_q8;

    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;

    #pragma unroll
    for (int r_it = 0; r_it < 8; ++r_it) {
        const int r_loc = r_it * 4 + wave_id;
        const int row   = row_base + r_loc;
        const BlockQ5_K * wg = wg_exp + (size_t)row * nb_k;
        const BlockQ5_K * wu = wu_exp + (size_t)row * nb_k;
        float ag = 0.0f, au = 0.0f;
        for (int b = 0; b < nb_k; ++b) {
            const BlockQ8_1 * xb = xt + b * 8;
            ag += dot_q5_k_block_lane(wg[b], xb, lane);
            au += dot_q5_k_block_lane(wu[b], xb, lane);
        }
        const float sg = warp_sum32(ag);
        const float su = warp_sum32(au);
        if (lane == 0) s_out[r_loc] = silu_f32(sg) * su;
    }
    __syncthreads();

    if (wave_id == 0) {
        wave32_store_q8_1(s_out[lane], act_q8_out + (size_t)slot_global * nb_out + out_blk, lane);
    }
}

// ============================================================================
// 9. Fused MoE Down + Routing-Weight Scale + Reduce across n_used (+ shared_out add!)
//    Eliminates intermediate [M, 8, T] tensor, MUL, SUM_ROWS, and ADD dispatches!
//    Grid: x = M / 4 (4 waves/WG = 4 rows/WG), y = T
// ============================================================================
__device__ __forceinline__ float dot_q4_k_block_lane(
    const BlockQ4_K & blk, const BlockQ8_1 * xb_base, int lane)
{
    const int pair = lane >> 3; // 0..3
    const int q    = lane & 7;  // 0..7
    const int sb0  = pair * 2;
    const int sb1  = sb0 + 1;

    const uint32_t dd = load_u32_aligned(&blk.d);
    const float d    = fp16_to_f32((uint16_t)(dd & 0xFFFFu));
    const float dmin = fp16_to_f32((uint16_t)(dd >> 16));
    uint32_t sc0, m0, sc1, m1;
    unpack_k4_scales_pair(blk.scales, pair, sc0, m0, sc1, m1);

    const uint32_t ql4 = load_u32_aligned(blk.qs + pair * 32 + q * 4);
    const int w0 = (int)(ql4 & 0x0F0F0F0Fu);
    const int w1 = (int)((ql4 >> 4) & 0x0F0F0F0Fu);

    const BlockQ8_1 & x0 = xb_base[sb0];
    const BlockQ8_1 & x1 = xb_base[sb1];
    const uint32_t xds0 = load_u32_aligned(&x0.d);
    const uint32_t xds1 = load_u32_aligned(&x1.d);
    const int xv0 = load_i32_aligned(x0.qs + q * 4);
    const int xv1 = load_i32_aligned(x1.qs + q * 4);

    float sum = (d * (float)sc0 * fp16_to_f32((uint16_t)(xds0 & 0xFFFFu))) * (float)sdot4(w0, xv0, 0)
              + (d * (float)sc1 * fp16_to_f32((uint16_t)(xds1 & 0xFFFFu))) * (float)sdot4(w1, xv1, 0);
    if (q == 0) {
        sum -= dmin * ((float)m0 * fp16_to_f32((uint16_t)(xds0 >> 16)) + (float)m1 * fp16_to_f32((uint16_t)(xds1 >> 16)));
    }
    return sum;
}

// Expert-Deduplicated Q4_K Down + Reduce for T=2..4:
//   Reads each unique expert's Q4_K row ONCE across all T tokens in the batch (saves ~40% Down VRAM BW)!
template <int T_COLS>
__global__ __launch_bounds__(128)
void kernel_moe_q4_k_down_reduce_dedup(
    const BlockQ4_K * __restrict__ W_down,
    const BlockQ8_1 * __restrict__ act_q8,
    const int32_t * __restrict__ expert_ids,
    const float * __restrict__ expert_weights,
    const float * __restrict__ shared_out,
    float * __restrict__ out,
    int M, int K, int n_used)
{
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= M) return;

    const int total_slots = T_COLS * n_used;
    const int nb_k  = K >> 8; // 2
    const int nb_q8 = K >> 5; // 16
    const size_t exp_stride = (size_t)M * nb_k;
    const int pair = lane >> 3;
    const int q    = lane & 7;
    const int sb0  = pair * 2;
    const int sb1  = sb0 + 1;

    // Cache unique expert table in LDS once per WG (<= 32 slots -> 256 bytes!)
    __shared__ int32_t s_ids[32];
    __shared__ float   s_ews[32];
    if (threadIdx.x < total_slots) {
        s_ids[threadIdx.x] = expert_ids[threadIdx.x];
        s_ews[threadIdx.x] = expert_weights[threadIdx.x];
    }
    __syncthreads();

    float total[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) total[t] = 0.0f;

    for (int s = 0; s < total_slots; ++s) {
        const int exp_id = s_ids[s];
        if (exp_id < 0) continue;
        // Skip if already processed by an earlier slot!
        bool seen = false;
        for (int p = 0; p < s; ++p) {
            if (s_ids[p] == exp_id) { seen = true; break; }
        }
        if (seen) continue;

        const BlockQ4_K * wr = W_down + (size_t)exp_id * exp_stride + (size_t)row * nb_k;

        for (int b = 0; b < nb_k; ++b) {
            const BlockQ4_K & blk = wr[b];
            const uint32_t dd = load_u32_aligned(&blk.d);
            const float d    = fp16_to_f32((uint16_t)(dd & 0xFFFFu));
            const float dmin = fp16_to_f32((uint16_t)(dd >> 16));
            uint32_t sc0, m0, sc1, m1;
            unpack_k4_scales_pair(blk.scales, pair, sc0, m0, sc1, m1);
            const float ds0 = d * (float)sc0, ds1 = d * (float)sc1;
            const float dm0 = dmin * (float)m0, dm1 = dmin * (float)m1;
            const uint32_t ql4 = load_u32_aligned(blk.qs + pair * 32 + q * 4);
            const int w0 = (int)(ql4 & 0x0F0F0F0Fu);
            const int w1 = (int)((ql4 >> 4) & 0x0F0F0F0Fu);

            // Dot this unpacked block against every matching (tok, slot) sharing exp_id!
            for (int m = s; m < total_slots; ++m) {
                if (s_ids[m] == exp_id) {
                    const int tok = m / n_used;
                    const BlockQ8_1 * xb = act_q8 + (size_t)m * nb_q8 + b * 8;
                    const BlockQ8_1 & x0 = xb[sb0];
                    const BlockQ8_1 & x1 = xb[sb1];
                    const uint32_t xds0 = load_u32_aligned(&x0.d);
                    const uint32_t xds1 = load_u32_aligned(&x1.d);
                    float sum = (ds0 * fp16_to_f32((uint16_t)(xds0 & 0xFFFFu))) * (float)sdot4(w0, load_i32_aligned(x0.qs + q * 4), 0)
                              + (ds1 * fp16_to_f32((uint16_t)(xds1 & 0xFFFFu))) * (float)sdot4(w1, load_i32_aligned(x1.qs + q * 4), 0);
                    if (q == 0) {
                        sum -= dm0 * fp16_to_f32((uint16_t)(xds0 >> 16))
                             + dm1 * fp16_to_f32((uint16_t)(xds1 >> 16));
                    }
                    total[tok] += s_ews[m] * sum;
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const float s = warp_sum32(total[t]);
        if (lane == 0) {
            const float sh = shared_out ? shared_out[(size_t)t * M + row] : 0.0f;
            out[(size_t)t * M + row] = s + sh;
        }
    }
}

// Ultra-fast 16-lanes/superblock Q4_K dot for K == 512 (2 superblocks in parallel, ZERO loop, 2x chained sdot4!)
__device__ __forceinline__ float dot_q4_k_512_lane(
    const BlockQ4_K * wr, const BlockQ8_1 * xt, int lane)
{
    const int b_half = lane >> 4;          // 0 or 1
    const int pair   = (lane >> 2) & 3;    // 0..3
    const int q4     = lane & 3;           // 0..3 -> 8 bytes (uint2)
    const int sb0    = b_half * 8 + pair * 2;
    const int sb1    = sb0 + 1;

    const BlockQ4_K & blk = wr[b_half];
    const uint32_t dd = load_u32_aligned(&blk.d);
    const float d     = fp16_to_f32((uint16_t)(dd & 0xFFFFu));
    const float dmin  = fp16_to_f32((uint16_t)(dd >> 16));
    uint32_t sc0, m0, sc1, m1;
    unpack_k4_scales_pair(blk.scales, pair, sc0, m0, sc1, m1);

    const uint2 ql = *reinterpret_cast<const uint2 *>(blk.qs + pair * 32 + q4 * 8);
    const int w0_lo = (int)(ql.x & 0x0F0F0F0Fu);
    const int w0_hi = (int)(ql.y & 0x0F0F0F0Fu);
    const int w1_lo = (int)((ql.x >> 4) & 0x0F0F0F0Fu);
    const int w1_hi = (int)((ql.y >> 4) & 0x0F0F0F0Fu);

    const BlockQ8_1 & x0 = xt[sb0];
    const BlockQ8_1 & x1 = xt[sb1];
    const uint32_t xds0 = load_u32_aligned(&x0.d);
    const uint32_t xds1 = load_u32_aligned(&x1.d);
    const int xv0_lo = load_i32_aligned(x0.qs + q4 * 8 + 0);
    const int xv0_hi = load_i32_aligned(x0.qs + q4 * 8 + 4);
    const int xv1_lo = load_i32_aligned(x1.qs + q4 * 8 + 0);
    const int xv1_hi = load_i32_aligned(x1.qs + q4 * 8 + 4);

    const int p0 = sdot4(w0_hi, xv0_hi, sdot4(w0_lo, xv0_lo, 0));
    const int p1 = sdot4(w1_hi, xv1_hi, sdot4(w1_lo, xv1_lo, 0));
    float sum = (d * (float)sc0 * fp16_to_f32((uint16_t)(xds0 & 0xFFFFu))) * (float)p0
              + (d * (float)sc1 * fp16_to_f32((uint16_t)(xds1 & 0xFFFFu))) * (float)p1;
    if (q4 == 0) {
        sum -= dmin * ((float)m0 * fp16_to_f32((uint16_t)(xds0 >> 16))
                     + (float)m1 * fp16_to_f32((uint16_t)(xds1 >> 16)));
    }
    return sum;
}

__global__ __launch_bounds__(128)
void kernel_moe_q4_k_down_reduce(
    const BlockQ4_K * __restrict__ W_down,
    const BlockQ8_1 * __restrict__ act_q8,
    const int32_t * __restrict__ expert_ids,
    const float * __restrict__ expert_weights,
    const float * __restrict__ shared_out,
    float * __restrict__ out,
    int M, int K, int n_used,
    const float * __restrict__ shared_gate_logit)
{
    const int tok     = blockIdx.y;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= M) return;

    const int nb_k  = K >> 8; // 2 for K=512
    const int nb_q8 = K >> 5; // 16 for K=512
    const size_t exp_stride = (size_t)M * nb_k;

    float total = 0.0f;
    for (int e = 0; e < n_used; ++e) {
        const int slot = tok * n_used + e;
        const int exp_id = expert_ids[slot];
        if (exp_id < 0) continue;
        const float ew = expert_weights[slot];
        const BlockQ4_K * wr = W_down + (size_t)exp_id * exp_stride + (size_t)row * nb_k;
        const BlockQ8_1 * xt = act_q8 + (size_t)slot * nb_q8;

        if (nb_k == 2) {
            total += ew * dot_q4_k_512_lane(wr, xt, lane);
        } else {
            float acc = 0.0f;
            for (int b = 0; b < nb_k; ++b) {
                acc += dot_q4_k_block_lane(wr[b], xt + b * 8, lane);
            }
            total += ew * acc;
        }
    }

    const float s = warp_sum32(total);
    if (lane == 0) {
        float sh = shared_out ? shared_out[(size_t)tok * M + row] : 0.0f;
        if (shared_gate_logit) sh *= 1.0f / (1.0f + __expf(-shared_gate_logit[tok]));
        out[(size_t)tok * M + row] = s + sh;
    }
}

__global__ __launch_bounds__(128)
void kernel_moe_q5_k_down_reduce(
    const BlockQ5_K * __restrict__ W_down,
    const BlockQ8_1 * __restrict__ act_q8,
    const int32_t * __restrict__ expert_ids,
    const float * __restrict__ expert_weights,
    const float * __restrict__ shared_out,
    float * __restrict__ out,
    int M, int K, int n_used)
{
    const int tok     = blockIdx.y;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= M) return;

    const int nb_k  = K >> 8;
    const int nb_q8 = K >> 5;
    const size_t exp_stride = (size_t)M * nb_k;

    float total = 0.0f;
    for (int e = 0; e < n_used; ++e) {
        const int slot = tok * n_used + e;
        const int exp_id = expert_ids[slot];
        if (exp_id < 0) continue;
        const float ew = expert_weights[slot];
        const BlockQ5_K * wr = W_down + (size_t)exp_id * exp_stride + (size_t)row * nb_k;
        const BlockQ8_1 * xt = act_q8 + (size_t)slot * nb_q8;

        float acc = 0.0f;
        for (int b = 0; b < nb_k; ++b) {
            acc += dot_q5_k_block_lane(wr[b], xt + b * 8, lane);
        }
        total += ew * acc;
    }

    const float s = warp_sum32(total);
    if (lane == 0) {
        const float sh = shared_out ? shared_out[(size_t)tok * M + row] : 0.0f;
        out[(size_t)tok * M + row] = s + sh;
    }
}

// Pointer-table Expert-Deduplicated Gate+Up+SwiGLU for cached MoE layers (T=2..4)!
template <int MAX_T>
__global__ __launch_bounds__(256)
void kernel_moe_iq4_xs_swiglu_q8_ptrs_dedup(
    const BlockIQ4_XS * const * __restrict__ gate_ptrs,
    const BlockIQ4_XS * const * __restrict__ up_ptrs,
    const BlockQ8_1 * __restrict__ X,
    BlockQ8_1 * __restrict__ act_q8_out,
    int M, int K, int n_used, int T)
{
    __shared__ int8_t  s_lut[16];
    __shared__ float   s_out[MAX_T][32];
    __shared__ int32_t s_match_slots[MAX_T];
    __shared__ int32_t s_match_toks[MAX_T];
    __shared__ int32_t s_n_match;

    const int my_slot = blockIdx.y;
    const int total_slots = T * n_used;
    const BlockIQ4_XS * wg_exp = gate_ptrs[my_slot];
    const BlockIQ4_XS * wu_exp = up_ptrs[my_slot];

    if (threadIdx.x < 16) s_lut[threadIdx.x] = c_iq4nl[threadIdx.x];

    if (threadIdx.x == 0) {
        int nm = 0;
        if (wg_exp && wu_exp) {
            bool is_first = true;
            for (int s = 0; s < my_slot; ++s) {
                if (gate_ptrs[s] == wg_exp) { is_first = false; break; }
            }
            if (is_first) {
                for (int s = my_slot; s < total_slots && nm < MAX_T; ++s) {
                    if (gate_ptrs[s] == wg_exp) {
                        s_match_slots[nm] = s;
                        s_match_toks[nm]  = s / n_used;
                        nm++;
                    }
                }
            }
        }
        s_n_match = nm;
    }
    __syncthreads();

    const int out_blk = blockIdx.x;
    const int nb_out  = M >> 5;
    if (!wg_exp || !wu_exp) {
        if (threadIdx.x < 32) {
            BlockQ8_1 * dst = act_q8_out + (size_t)my_slot * nb_out + out_blk;
            dst->qs[threadIdx.x] = 0;
            if (threadIdx.x == 0) { dst->d = 0; dst->s = 0; }
        }
        return;
    }
    const int n_match = s_n_match;
    if (n_match == 0) return;

    const int nb_k  = K >> 8;
    const int nb_q8 = K >> 5;
    const int wave_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int row_base = out_blk * 32;
    const int sb       = lane >> 2;
    const int q        = (lane & 3) * 4;

    #pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
        const int r_loc = r_it * 8 + wave_id;
        const int row   = row_base + r_loc;
        const BlockIQ4_XS * wg = wg_exp + (size_t)row * nb_k;
        const BlockIQ4_XS * wu = wu_exp + (size_t)row * nb_k;

        float ag[MAX_T], au[MAX_T];
        #pragma unroll
        for (int m = 0; m < MAX_T; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

        for (int b = 0; b < nb_k; ++b) {
            const BlockIQ4_XS & bg = wg[b];
            const uint32_t dshg = load_u32_aligned(&bg.d);
            const uint32_t slg  = load_u32_aligned(bg.scales_l);
            const int lsg = (int)(((slg >> (4 * sb)) & 0xFu) | ((((dshg >> 16) >> (2 * sb)) & 3u) << 4));
            const float dlg = fp16_to_f32((uint16_t)(dshg & 0xFFFFu)) * (float)(lsg - 32);
            const uint32_t qg = load_u32_aligned(bg.qs + sb * 16 + q);
            const int g0 = (int)((uint8_t)s_lut[qg & 0xFu]
                         | ((uint32_t)(uint8_t)s_lut[(qg >> 8)  & 0xFu] << 8)
                         | ((uint32_t)(uint8_t)s_lut[(qg >> 16) & 0xFu] << 16)
                         | ((uint32_t)(uint8_t)s_lut[(qg >> 24) & 0xFu] << 24));
            const int g1 = (int)((uint8_t)s_lut[(qg >> 4)  & 0xFu]
                         | ((uint32_t)(uint8_t)s_lut[(qg >> 12) & 0xFu] << 8)
                         | ((uint32_t)(uint8_t)s_lut[(qg >> 20) & 0xFu] << 16)
                         | ((uint32_t)(uint8_t)s_lut[(qg >> 28) & 0xFu] << 24));

            const BlockIQ4_XS & bu = wu[b];
            const uint32_t dshu = load_u32_aligned(&bu.d);
            const uint32_t slu  = load_u32_aligned(bu.scales_l);
            const int lsu = (int)(((slu >> (4 * sb)) & 0xFu) | ((((dshu >> 16) >> (2 * sb)) & 3u) << 4));
            const float dlu = fp16_to_f32((uint16_t)(dshu & 0xFFFFu)) * (float)(lsu - 32);
            const uint32_t qu = load_u32_aligned(bu.qs + sb * 16 + q);
            const int u0 = (int)((uint8_t)s_lut[qu & 0xFu]
                         | ((uint32_t)(uint8_t)s_lut[(qu >> 8)  & 0xFu] << 8)
                         | ((uint32_t)(uint8_t)s_lut[(qu >> 16) & 0xFu] << 16)
                         | ((uint32_t)(uint8_t)s_lut[(qu >> 24) & 0xFu] << 24));
            const int u1 = (int)((uint8_t)s_lut[(qu >> 4)  & 0xFu]
                         | ((uint32_t)(uint8_t)s_lut[(qu >> 12) & 0xFu] << 8)
                         | ((uint32_t)(uint8_t)s_lut[(qu >> 20) & 0xFu] << 16)
                         | ((uint32_t)(uint8_t)s_lut[(qu >> 28) & 0xFu] << 24));

            for (int m = 0; m < n_match; ++m) {
                const BlockQ8_1 & xb = X[(size_t)s_match_toks[m] * nb_q8 + b * 8 + sb];
                const float dx = fp16_to_f32(xb.d);
                const int x0 = load_i32_aligned(xb.qs + q);
                const int x1 = load_i32_aligned(xb.qs + q + 16);
                ag[m] += (dlg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));
                au[m] += (dlu * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0));
            }
        }

        for (int m = 0; m < n_match; ++m) {
            const float sg = warp_sum32(ag[m]);
            const float su = warp_sum32(au[m]);
            if (lane == 0) s_out[m][r_loc] = silu_f32(sg) * su;
        }
    }
    __syncthreads();

    if (wave_id < n_match) {
        wave32_store_q8_1(s_out[wave_id][lane], act_q8_out + (size_t)s_match_slots[wave_id] * nb_out + out_blk, lane);
    }
}

template <int T_COLS>
__global__ __launch_bounds__(128)
void kernel_moe_q4_k_down_reduce_ptrs_dedup(
    const BlockQ4_K * const * __restrict__ down_ptrs,
    const BlockQ8_1 * __restrict__ act_q8,
    const float * __restrict__ expert_weights,
    const float * __restrict__ shared_out,
    float * __restrict__ out,
    int M, int K, int n_used)
{
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= M) return;

    const int total_slots = T_COLS * n_used;
    const int nb_k  = K >> 8;
    const int nb_q8 = K >> 5;
    const int pair = lane >> 3;
    const int q    = lane & 7;
    const int sb0  = pair * 2;
    const int sb1  = sb0 + 1;

    __shared__ const BlockQ4_K * s_ptrs[32];
    __shared__ float             s_ews[32];
    if (threadIdx.x < total_slots) {
        s_ptrs[threadIdx.x] = down_ptrs[threadIdx.x];
        s_ews[threadIdx.x]  = expert_weights[threadIdx.x];
    }
    __syncthreads();

    float total[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) total[t] = 0.0f;

    for (int s = 0; s < total_slots; ++s) {
        const BlockQ4_K * w_exp = s_ptrs[s];
        if (!w_exp) continue;
        bool seen = false;
        for (int p = 0; p < s; ++p) {
            if (s_ptrs[p] == w_exp) { seen = true; break; }
        }
        if (seen) continue;

        const BlockQ4_K * wr = w_exp + (size_t)row * nb_k;
        for (int b = 0; b < nb_k; ++b) {
            const BlockQ4_K & blk = wr[b];
            const uint32_t dd = load_u32_aligned(&blk.d);
            const float d    = fp16_to_f32((uint16_t)(dd & 0xFFFFu));
            const float dmin = fp16_to_f32((uint16_t)(dd >> 16));
            uint32_t sc0, m0, sc1, m1;
            unpack_k4_scales_pair(blk.scales, pair, sc0, m0, sc1, m1);
            const float ds0 = d * (float)sc0, ds1 = d * (float)sc1;
            const float dm0 = dmin * (float)m0, dm1 = dmin * (float)m1;
            const uint32_t ql4 = load_u32_aligned(blk.qs + pair * 32 + q * 4);
            const int w0 = (int)(ql4 & 0x0F0F0F0Fu);
            const int w1 = (int)((ql4 >> 4) & 0x0F0F0F0Fu);

            for (int m = s; m < total_slots; ++m) {
                if (s_ptrs[m] == w_exp) {
                    const int tok = m / n_used;
                    const BlockQ8_1 * xb = act_q8 + (size_t)m * nb_q8 + b * 8;
                    const BlockQ8_1 & x0 = xb[sb0];
                    const BlockQ8_1 & x1 = xb[sb1];
                    const uint32_t xds0 = load_u32_aligned(&x0.d);
                    const uint32_t xds1 = load_u32_aligned(&x1.d);
                    float sum = (ds0 * fp16_to_f32((uint16_t)(xds0 & 0xFFFFu))) * (float)sdot4(w0, load_i32_aligned(x0.qs + q * 4), 0)
                              + (ds1 * fp16_to_f32((uint16_t)(xds1 & 0xFFFFu))) * (float)sdot4(w1, load_i32_aligned(x1.qs + q * 4), 0);
                    if (q == 0) {
                        sum -= dm0 * fp16_to_f32((uint16_t)(xds0 >> 16))
                             + dm1 * fp16_to_f32((uint16_t)(xds1 >> 16));
                    }
                    total[tok] += s_ews[m] * sum;
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const float s = warp_sum32(total[t]);
        if (lane == 0) {
            const float sh = shared_out ? shared_out[(size_t)t * M + row] : 0.0f;
            out[(size_t)t * M + row] = s + sh;
        }
    }
}

__global__ __launch_bounds__(128)
void kernel_moe_iq4_xs_swiglu_q8_ptrs(
    const BlockIQ4_XS * const * __restrict__ gate_ptrs,
    const BlockIQ4_XS * const * __restrict__ up_ptrs,
    const BlockQ8_1 * __restrict__ X,
    BlockQ8_1 * __restrict__ act_q8_out,
    int M, int K, int n_used)
{
    __shared__ int8_t s_lut[16];
    __shared__ float  s_out[32];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = c_iq4nl[threadIdx.x];
    __syncthreads();

    const int slot_global = blockIdx.y;
    const int tok         = slot_global / n_used;
    const BlockIQ4_XS * wg_exp = gate_ptrs[slot_global];
    const BlockIQ4_XS * wu_exp = up_ptrs[slot_global];
    const int out_blk     = blockIdx.x;
    const int row_base    = out_blk * 32;
    const int nb_out      = M >> 5;

    if (!wg_exp || !wu_exp) {
        if (threadIdx.x < 32) {
            BlockQ8_1 * dst = act_q8_out + (size_t)slot_global * nb_out + out_blk;
            dst->qs[threadIdx.x] = 0;
            if (threadIdx.x == 0) { dst->d = 0; dst->s = 0; }
        }
        return;
    }

    const int nb_k  = K >> 8;
    const int nb_q8 = K >> 5;
    const BlockQ8_1 * xt = X + (size_t)tok * nb_q8;

    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;

    #pragma unroll
    for (int r_it = 0; r_it < 8; ++r_it) {
        const int r_loc = r_it * 4 + wave_id;
        const int row   = row_base + r_loc;
        const BlockIQ4_XS * wg = wg_exp + (size_t)row * nb_k;
        const BlockIQ4_XS * wu = wu_exp + (size_t)row * nb_k;
        float ag = 0.0f, au = 0.0f;
        for (int b = 0; b < nb_k; ++b) {
            const BlockQ8_1 * xb = xt + b * 8;
            ag += dot_iq4_xs_block_lane(wg[b], xb, lane, s_lut);
            au += dot_iq4_xs_block_lane(wu[b], xb, lane, s_lut);
        }
        const float sg = warp_sum32(ag);
        const float su = warp_sum32(au);
        if (lane == 0) s_out[r_loc] = silu_f32(sg) * su;
    }
    __syncthreads();

    if (wave_id == 0) {
        wave32_store_q8_1(s_out[lane], act_q8_out + (size_t)slot_global * nb_out + out_blk, lane);
    }
}

__global__ __launch_bounds__(128)
void kernel_moe_q4_k_down_reduce_ptrs(
    const BlockQ4_K * const * __restrict__ down_ptrs,
    const BlockQ8_1 * __restrict__ act_q8,
    const float * __restrict__ expert_weights,
    const float * __restrict__ shared_out,
    float * __restrict__ out,
    int M, int K, int n_used)
{
    const int tok     = blockIdx.y;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= M) return;

    const int nb_k  = K >> 8;
    const int nb_q8 = K >> 5;

    float total = 0.0f;
    for (int e = 0; e < n_used; ++e) {
        const int slot = tok * n_used + e;
        const BlockQ4_K * w_exp = down_ptrs[slot];
        if (!w_exp) continue;
        const float ew = expert_weights[slot];
        const BlockQ4_K * wr = w_exp + (size_t)row * nb_k;
        const BlockQ8_1 * xt = act_q8 + (size_t)slot * nb_q8;

        if (nb_k == 2) {
            total += ew * dot_q4_k_512_lane(wr, xt, lane);
        } else {
            float acc = 0.0f;
            for (int b = 0; b < nb_k; ++b) {
                acc += dot_q4_k_block_lane(wr[b], xt + b * 8, lane);
            }
            total += ew * acc;
        }
    }

    const float s = warp_sum32(total);
    if (lane == 0) {
        const float sh = shared_out ? shared_out[(size_t)tok * M + row] : 0.0f;
        out[(size_t)tok * M + row] = s + sh;
    }
}

// ============================================================================
// 11. Batched Prefill Tiled GEMM Kernels (T > 4, up to T = 256+)
//     Reads each weight row ONCE per 16 tokens (16x weight reuse!) with bank-free LDS X!
// ============================================================================

__global__ __launch_bounds__(256)
void kernel_gemm_q8_0_batched(
    const BlockQ8_0 * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, int T, float scale_const)
{
    __shared__ int   s_xq[16][8][8]; // [t_loc][b_loc][i32_idx] = 4 KiB
    __shared__ float s_xd[16][8];    // [t_loc][b_loc]          = 512 B

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = blockIdx.x * 8 + wave_id;
    const int t0      = blockIdx.y * 16;
    const int t_cnt   = min(16, T - t0);
    if (t_cnt <= 0) return;

    const int nb    = K >> 5;
    const int b_loc = lane >> 2;        // 0..7
    const int q_i32 = (lane & 3) * 2;   // 0, 2, 4, 6
    const int q_off = (lane & 3) * 8;

    const BlockQ8_0 * wr = (row < M) ? (W + (size_t)row * nb) : W;
    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] = 0.0f;

    // Loader thread decomposition: 256 threads = 16 tokens x 8 blocks x 2 halves (4 int32s each)
    const int ld_t    = tid >> 4;        // 0..15
    const int ld_b    = (tid >> 1) & 7;  // 0..7
    const int ld_half = tid & 1;         // 0..1

    for (int b0 = 0; b0 < nb; b0 += 8) {
        if (ld_t < t_cnt && (b0 + ld_b) < nb) {
            const BlockQ8_1 & xb = X[(size_t)(t0 + ld_t) * nb + b0 + ld_b];
            const int base_i = ld_half * 4;
            s_xq[ld_t][ld_b][base_i + 0] = load_i32_aligned(xb.qs + base_i * 4 + 0);
            s_xq[ld_t][ld_b][base_i + 1] = load_i32_aligned(xb.qs + base_i * 4 + 4);
            s_xq[ld_t][ld_b][base_i + 2] = load_i32_aligned(xb.qs + base_i * 4 + 8);
            s_xq[ld_t][ld_b][base_i + 3] = load_i32_aligned(xb.qs + base_i * 4 + 12);
            if (ld_half == 0) s_xd[ld_t][ld_b] = fp16_to_f32(xb.d);
        } else {
            const int base_i = ld_half * 4;
            s_xq[ld_t][ld_b][base_i + 0] = 0;
            s_xq[ld_t][ld_b][base_i + 1] = 0;
            s_xq[ld_t][ld_b][base_i + 2] = 0;
            s_xq[ld_t][ld_b][base_i + 3] = 0;
            if (ld_half == 0) s_xd[ld_t][ld_b] = 0.0f;
        }
        __syncthreads();

        if (row < M && (b0 + b_loc) < nb) {
            const BlockQ8_0 & wb = wr[b0 + b_loc];
            const float d0 = fp16_to_f32(wb.d);
            const int a0 = load_i32_unaligned(wb.qs + q_off);
            const int a1 = load_i32_unaligned(wb.qs + q_off + 4);

            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                const int x0 = s_xq[t][b_loc][q_i32 + 0];
                const int x1 = s_xq[t][b_loc][q_i32 + 1];
                acc[t] += (d0 * s_xd[t][b_loc]) * (float)sdot4(a1, x1, sdot4(a0, x0, 0));
            }
        }
        __syncthreads();
    }

    if (row < M) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            if (t < t_cnt) {
                const float s = warp_sum32(acc[t]) * scale_const;
                if (lane == 0) Y[(size_t)(t0 + t) * M + row] = s;
            }
        }
    }
}

__global__ __launch_bounds__(256)
void kernel_gemm_q5_k_batched(
    const BlockQ5_K * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, int T, float scale_const)
{
    __shared__ int    s_xq[2][16][32];  // [odd][t_loc][lane] = 4 KiB
    __shared__ float2 s_xds[2][16][4];  // [odd][t_loc][pair] = 1 KiB

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = blockIdx.x * 8 + wave_id;
    const int t0      = blockIdx.y * 16;
    const int t_cnt   = min(16, T - t0);
    if (t_cnt <= 0) return;

    const int nb_k  = K >> 8;
    const int nb_q8 = K >> 5;
    const int pair  = lane >> 3;
    const int q     = lane & 7;
    const float q0_mask = (q == 0) ? 1.0f : 0.0f;

    const BlockQ5_K * wr = (row < M) ? (W + (size_t)row * nb_k) : W;
    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] = 0.0f;

    const int ld_t    = tid >> 4;        // 0..15
    const int ld_sb   = (tid >> 1) & 7;  // 0..7
    const int ld_half = tid & 1;         // 0..1
    const int ld_pair = ld_sb >> 1;      // 0..3
    const int ld_odd  = ld_sb & 1;       // 0..1

    for (int b = 0; b < nb_k; ++b) {
        const int base_q = ld_pair * 8 + ld_half * 4;
        if (ld_t < t_cnt) {
            const BlockQ8_1 & xb = X[(size_t)(t0 + ld_t) * nb_q8 + b * 8 + ld_sb];
            s_xq[ld_odd][ld_t][base_q + 0] = load_i32_aligned(xb.qs + ld_half * 16 + 0);
            s_xq[ld_odd][ld_t][base_q + 1] = load_i32_aligned(xb.qs + ld_half * 16 + 4);
            s_xq[ld_odd][ld_t][base_q + 2] = load_i32_aligned(xb.qs + ld_half * 16 + 8);
            s_xq[ld_odd][ld_t][base_q + 3] = load_i32_aligned(xb.qs + ld_half * 16 + 12);
            if (ld_half == 0) {
                const uint32_t xds = load_u32_aligned(&xb.d);
                s_xds[ld_odd][ld_t][ld_pair] = make_float2(
                    fp16_to_f32((uint16_t)(xds & 0xFFFFu)),
                    fp16_to_f32((uint16_t)(xds >> 16)));
            }
        } else {
            s_xq[ld_odd][ld_t][base_q + 0] = 0;
            s_xq[ld_odd][ld_t][base_q + 1] = 0;
            s_xq[ld_odd][ld_t][base_q + 2] = 0;
            s_xq[ld_odd][ld_t][base_q + 3] = 0;
            if (ld_half == 0) s_xds[ld_odd][ld_t][ld_pair] = make_float2(0.0f, 0.0f);
        }
        __syncthreads();

        if (row < M) {
            int a0, a1;
            float ds0, ds1, dm0, dm1;
            unpack_q5_k_lane(wr[b], pair, q, a0, a1, ds0, ds1, dm0, dm1);
            dm0 *= q0_mask;
            dm1 *= q0_mask;

            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                const int    xv0  = s_xq[0][t][lane];
                const int    xv1  = s_xq[1][t][lane];
                const float2 xds0 = s_xds[0][t][pair];
                const float2 xds1 = s_xds[1][t][pair];
                acc[t] += (ds0 * xds0.x) * (float)sdot4(a0, xv0, 0)
                        + (ds1 * xds1.x) * (float)sdot4(a1, xv1, 0)
                        - (dm0 * xds0.y + dm1 * xds1.y);
            }
        }
        __syncthreads();
    }

    if (row < M) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            if (t < t_cnt) {
                const float s = warp_sum32(acc[t]) * scale_const;
                if (lane == 0) Y[(size_t)(t0 + t) * M + row] = s;
            }
        }
    }
}

__global__ __launch_bounds__(256)
void kernel_gemm_q6_k_batched(
    const BlockQ6_K * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, int T, float scale_const)
{
    __shared__ int   s_xq[16][8][8]; // [t_loc][sb][l_i32] = 4 KiB
    __shared__ float s_xd[16][8];

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = blockIdx.x * 8 + wave_id;
    const int t0      = blockIdx.y * 16;
    const int t_cnt   = min(16, T - t0);
    if (t_cnt <= 0) return;

    const int nb_k  = K >> 8;
    const int nb_q8 = K >> 5;
    const int half  = lane >> 4;
    const int quad  = (lane >> 3) & 1;
    const int l_i32 = lane & 7;
    const int l     = l_i32 * 4;
    const int is    = l >> 4;
    const int sb_a  = half * 4 + quad * 2;
    const int sb_b  = sb_a + 1;
    const int sc_a_idx = half * 8 + quad * 4 + is;
    const int sc_b_idx = sc_a_idx + 2;
    const int ql_shift = quad * 4;
    const int qh_sh_a  = quad * 4;
    const int qh_sh_b  = quad * 4 + 2;

    const BlockQ6_K * wr = (row < M) ? (W + (size_t)row * nb_k) : W;
    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] = 0.0f;

    const int ld_t    = tid >> 4;
    const int ld_sb   = (tid >> 1) & 7;
    const int ld_half = tid & 1;

    for (int b = 0; b < nb_k; ++b) {
        const int base_i = ld_half * 4;
        if (ld_t < t_cnt) {
            const BlockQ8_1 & xb = X[(size_t)(t0 + ld_t) * nb_q8 + b * 8 + ld_sb];
            s_xq[ld_t][ld_sb][base_i + 0] = load_i32_aligned(xb.qs + base_i * 4 + 0);
            s_xq[ld_t][ld_sb][base_i + 1] = load_i32_aligned(xb.qs + base_i * 4 + 4);
            s_xq[ld_t][ld_sb][base_i + 2] = load_i32_aligned(xb.qs + base_i * 4 + 8);
            s_xq[ld_t][ld_sb][base_i + 3] = load_i32_aligned(xb.qs + base_i * 4 + 12);
            if (ld_half == 0) s_xd[ld_t][ld_sb] = fp16_to_f32(xb.d);
        } else {
            s_xq[ld_t][ld_sb][base_i + 0] = 0;
            s_xq[ld_t][ld_sb][base_i + 1] = 0;
            s_xq[ld_t][ld_sb][base_i + 2] = 0;
            s_xq[ld_t][ld_sb][base_i + 3] = 0;
            if (ld_half == 0) s_xd[ld_t][ld_sb] = 0.0f;
        }
        __syncthreads();

        if (row < M) {
            const BlockQ6_K & blk = wr[b];
            const uint32_t qla = load_u32_unaligned(blk.ql + half * 64 + l);
            const uint32_t qlb = load_u32_unaligned(blk.ql + half * 64 + 32 + l);
            const uint32_t qh  = load_u32_unaligned(blk.qh + half * 32 + l);
            const uint32_t va  = ((qla >> ql_shift) & 0x0F0F0F0Fu) | (((qh >> qh_sh_a) & 0x03030303u) << 4);
            const uint32_t vb  = ((qlb >> ql_shift) & 0x0F0F0F0Fu) | (((qh >> qh_sh_b) & 0x03030303u) << 4);
            const int wa = (int)(((va ^ 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            const int wb = (int)(((vb ^ 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            const float d  = fp16_to_f32(load_u16_unaligned(&blk.d));
            const float da = d * (float)blk.scales[sc_a_idx];
            const float db = d * (float)blk.scales[sc_b_idx];

            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                const int xva = s_xq[t][sb_a][l_i32];
                const int xvb = s_xq[t][sb_b][l_i32];
                acc[t] += (da * s_xd[t][sb_a]) * (float)sdot4(wa, xva, 0)
                        + (db * s_xd[t][sb_b]) * (float)sdot4(wb, xvb, 0);
            }
        }
        __syncthreads();
    }

    if (row < M) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            if (t < t_cnt) {
                const float s = warp_sum32(acc[t]) * scale_const;
                if (lane == 0) Y[(size_t)(t0 + t) * M + row] = s;
            }
        }
    }
}

template <bool PRE_SILU>
__global__ __launch_bounds__(256)
void kernel_gemm_q6_k_shortk256_batched(
    const BlockQ6_K * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int M, int T, int x_stride_floats)
{
    __shared__ float s_x[8][256]; // 8 KiB -> 2x occupancy!

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = blockIdx.x * 8 + wave_id;
    const int t0      = blockIdx.y * 8;
    const int t_cnt   = min(8, T - t0);
    if (t_cnt <= 0) return;

    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < t_cnt) {
            float v = X[(size_t)(t0 + t) * x_stride_floats + tid];
            if constexpr (PRE_SILU) v = silu_f32(v);
            s_x[t][tid] = v;
        }
    }
    __syncthreads();

    if (row >= M) return;

    const int half = lane >> 4;
    const int quad = (lane >> 3) & 1;
    const int l    = (lane & 7) * 4;
    const int is   = l >> 4;
    const int off_a = half * 128 + quad * 64 + l;
    const int off_b = off_a + 32;
    const int sc_a_idx = half * 8 + quad * 4 + is;
    const int sc_b_idx = sc_a_idx + 2;
    const int ql_shift = quad * 4;
    const int qh_sh_a  = quad * 4;
    const int qh_sh_b  = quad * 4 + 2;

    const BlockQ6_K & blk = W[row];
    const uint32_t qla = load_u32_unaligned(blk.ql + half * 64 + l);
    const uint32_t qlb = load_u32_unaligned(blk.ql + half * 64 + 32 + l);
    const uint32_t qh  = load_u32_unaligned(blk.qh + half * 32 + l);
    const uint32_t va  = ((qla >> ql_shift) & 0x0F0F0F0Fu) | (((qh >> qh_sh_a) & 0x03030303u) << 4);
    const uint32_t vb  = ((qlb >> ql_shift) & 0x0F0F0F0Fu) | (((qh >> qh_sh_b) & 0x03030303u) << 4);
    const float d  = fp16_to_f32(load_u16_unaligned(&blk.d));
    const float da = d * (float)blk.scales[sc_a_idx];
    const float db = d * (float)blk.scales[sc_b_idx];

    const float wa0 = (float)((int)(va & 0xFFu) - 32);
    const float wa1 = (float)((int)((va >> 8) & 0xFFu) - 32);
    const float wa2 = (float)((int)((va >> 16) & 0xFFu) - 32);
    const float wa3 = (float)((int)((va >> 24) & 0xFFu) - 32);
    const float wb0 = (float)((int)(vb & 0xFFu) - 32);
    const float wb1 = (float)((int)((vb >> 8) & 0xFFu) - 32);
    const float wb2 = (float)((int)((vb >> 16) & 0xFFu) - 32);
    const float wb3 = (float)((int)((vb >> 24) & 0xFFu) - 32);

    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < t_cnt) {
            const float4 xa = *reinterpret_cast<const float4 *>(&s_x[t][off_a]);
            const float4 xb = *reinterpret_cast<const float4 *>(&s_x[t][off_b]);
            float acc = da * (wa0 * xa.x + wa1 * xa.y + wa2 * xa.z + wa3 * xa.w)
                      + db * (wb0 * xb.x + wb1 * xb.y + wb2 * xb.z + wb3 * xb.w);
            acc = warp_sum32(acc);
            if (lane == 0) Y[(size_t)(t0 + t) * M + row] = acc;
        }
    }
}

__global__ __launch_bounds__(256)
void kernel_gemm_bf16_batched(
    const uint16_t * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, int T)
{
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 8 + wave_id;
    const int t0      = blockIdx.y * 8;
    const int t_cnt   = min(8, T - t0);
    if (row >= M || t_cnt <= 0) return;

    const uint16_t * wr = W + (size_t)row * K;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k = lane * 4; k < K; k += 128) {
        const uint2 wu = *reinterpret_cast<const uint2 *>(wr + k);
        const float w0 = bf16_to_f32(wu.x & 0xFFFFu);
        const float w1 = bf16_to_f32(wu.x >> 16);
        const float w2 = bf16_to_f32(wu.y & 0xFFFFu);
        const float w3 = bf16_to_f32(wu.y >> 16);
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < t_cnt) {
                const float4 xv = *reinterpret_cast<const float4 *>(X + (size_t)(t0 + t) * K + k);
                acc[t] += w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < t_cnt) {
            const float s = warp_sum32(acc[t]);
            if (lane == 0) Y[(size_t)(t0 + t) * M + row] = s;
        }
    }
}

__global__ __launch_bounds__(256)
void kernel_gemv_q5_k_swiglu_q8(
    const BlockQ5_K * __restrict__ W_gate,
    const BlockQ5_K * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y_f32,
    BlockQ8_1 * __restrict__ Y_q8,
    int M, int K)
{
    __shared__ float s_out[32];
    const int nb_k    = K >> 8;
    const int nb_q8   = K >> 5;
    const int nb_out  = M >> 5;
    const int out_blk = blockIdx.x;
    const int tok     = blockIdx.y;
    const int wave_id = threadIdx.x >> 5; // 0..7
    const int lane    = threadIdx.x & 31;
    const BlockQ8_1 * xt = X + (size_t)tok * nb_q8;

    #pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
        const int r_loc = r_it * 8 + wave_id;
        const int row   = out_blk * 32 + r_loc;
        const BlockQ5_K * wg = W_gate + (size_t)row * nb_k;
        const BlockQ5_K * wu = W_up   + (size_t)row * nb_k;
        float ag = 0.0f, au = 0.0f;
        for (int b = 0; b < nb_k; ++b) {
            const BlockQ8_1 * xb = xt + b * 8;
            ag += dot_q5_k_block_lane(wg[b], xb, lane);
            au += dot_q5_k_block_lane(wu[b], xb, lane);
        }
        const float sg = warp_sum32(ag);
        const float su = warp_sum32(au);
        if (lane == 0) s_out[r_loc] = silu_f32(sg) * su;
    }
    __syncthreads();

    if (wave_id == 0) {
        const float v = s_out[lane];
        if (Y_f32) Y_f32[(size_t)tok * M + out_blk * 32 + lane] = v;
        wave32_store_q8_1(v, Y_q8 + (size_t)tok * nb_out + out_blk, lane);
    }
}

// ============================================================================
// 12. Expert-Grouped MoE Prefill Kernels (T > 4, up to T = 256!)
// ============================================================================

__global__ __launch_bounds__(256)
void kernel_moe_group_experts(
    const int32_t * __restrict__ expert_ids, // [T * n_used]
    int32_t * __restrict__ exp_counts,       // [256]
    int32_t * __restrict__ exp_offsets,      // [256]
    int32_t * __restrict__ grouped_slots,    // [T * n_used]
    int total_slots, int n_expert)
{
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_off[256];
    __shared__ int32_t s_cur[256];
    const int tid = threadIdx.x;

    s_cnt[tid] = 0;
    __syncthreads();

    for (int s = tid; s < total_slots; s += 256) {
        const int e = expert_ids[s];
        if (e >= 0 && e < n_expert) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int32_t sum = 0;
        for (int e = 0; e < n_expert; ++e) {
            s_off[e] = sum;
            s_cur[e] = sum;
            sum += s_cnt[e];
        }
    }
    __syncthreads();

    if (tid < n_expert) {
        exp_counts[tid]  = s_cnt[tid];
        exp_offsets[tid] = s_off[tid];
    }

    for (int s = tid; s < total_slots; s += 256) {
        const int e = expert_ids[s];
        if (e >= 0 && e < n_expert) {
            const int dst = atomicAdd(&s_cur[e], 1);
            grouped_slots[dst] = s;
        }
    }
}

__global__ __launch_bounds__(256)
void kernel_moe_iq4_xs_swiglu_q8_grouped(
    const BlockIQ4_XS * __restrict__ W_gate,
    const BlockIQ4_XS * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    const int32_t * __restrict__ exp_counts,
    const int32_t * __restrict__ exp_offsets,
    const int32_t * __restrict__ grouped_slots,
    BlockQ8_1 * __restrict__ act_q8_out,
    int M, int K, int n_used)
{
    const int exp_id = blockIdx.y;
    const int cnt = exp_counts[exp_id];
    if (cnt <= 0) return;

    __shared__ int8_t  s_lut[16];
    __shared__ int32_t s_slots[8];
    __shared__ int32_t s_toks[8];
    __shared__ float   s_out[8][32];

    const int tid = threadIdx.x;
    if (tid < 16) s_lut[tid] = c_iq4nl[tid];

    const int off      = exp_offsets[exp_id];
    const int out_blk  = blockIdx.x;
    const int row_base = out_blk * 32;
    const int nb_out   = M >> 5;
    const int nb_k     = K >> 8;
    const int nb_q8    = K >> 5;
    const size_t exp_stride = (size_t)M * nb_k;
    const BlockIQ4_XS * wg_exp = W_gate + (size_t)exp_id * exp_stride;
    const BlockIQ4_XS * wu_exp = W_up   + (size_t)exp_id * exp_stride;

    const int wave_id = tid >> 5; // 0..7
    const int lane    = tid & 31;
    const int sb      = lane >> 2;
    const int q       = (lane & 3) * 4;

    for (int m0 = 0; m0 < cnt; m0 += 8) {
        const int nm = min(8, cnt - m0);
        if (tid < 8) {
            const int idx = min(m0 + tid, cnt - 1);
            const int sl = grouped_slots[off + idx];
            s_slots[tid] = sl;
            s_toks[tid]  = sl / n_used;
        }
        __syncthreads();

        #pragma unroll
        for (int r_it = 0; r_it < 4; ++r_it) {
            const int r_loc = r_it * 8 + wave_id;
            const int row   = row_base + r_loc;
            const BlockIQ4_XS * wg = wg_exp + (size_t)row * nb_k;
            const BlockIQ4_XS * wu = wu_exp + (size_t)row * nb_k;

            float ag[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            float au[8] = {0, 0, 0, 0, 0, 0, 0, 0};

            for (int b = 0; b < nb_k; ++b) {
                const BlockIQ4_XS & bg = wg[b];
                const uint32_t dshg = load_u32_aligned(&bg.d);
                const uint32_t slg  = load_u32_aligned(bg.scales_l);
                const int lsg = (int)(((slg >> (4 * sb)) & 0xFu) | ((((dshg >> 16) >> (2 * sb)) & 3u) << 4));
                const float dlg = fp16_to_f32((uint16_t)(dshg & 0xFFFFu)) * (float)(lsg - 32);
                const uint32_t qg = load_u32_aligned(bg.qs + sb * 16 + q);
                const int g0 = (int)((uint8_t)s_lut[qg & 0xFu]
                             | ((uint32_t)(uint8_t)s_lut[(qg >> 8)  & 0xFu] << 8)
                             | ((uint32_t)(uint8_t)s_lut[(qg >> 16) & 0xFu] << 16)
                             | ((uint32_t)(uint8_t)s_lut[(qg >> 24) & 0xFu] << 24));
                const int g1 = (int)((uint8_t)s_lut[(qg >> 4)  & 0xFu]
                             | ((uint32_t)(uint8_t)s_lut[(qg >> 12) & 0xFu] << 8)
                             | ((uint32_t)(uint8_t)s_lut[(qg >> 20) & 0xFu] << 16)
                             | ((uint32_t)(uint8_t)s_lut[(qg >> 28) & 0xFu] << 24));

                const BlockIQ4_XS & bu = wu[b];
                const uint32_t dshu = load_u32_aligned(&bu.d);
                const uint32_t slu  = load_u32_aligned(bu.scales_l);
                const int lsu = (int)(((slu >> (4 * sb)) & 0xFu) | ((((dshu >> 16) >> (2 * sb)) & 3u) << 4));
                const float dlu = fp16_to_f32((uint16_t)(dshu & 0xFFFFu)) * (float)(lsu - 32);
                const uint32_t qu = load_u32_aligned(bu.qs + sb * 16 + q);
                const int u0 = (int)((uint8_t)s_lut[qu & 0xFu]
                             | ((uint32_t)(uint8_t)s_lut[(qu >> 8)  & 0xFu] << 8)
                             | ((uint32_t)(uint8_t)s_lut[(qu >> 16) & 0xFu] << 16)
                             | ((uint32_t)(uint8_t)s_lut[(qu >> 24) & 0xFu] << 24));
                const int u1 = (int)((uint8_t)s_lut[(qu >> 4)  & 0xFu]
                             | ((uint32_t)(uint8_t)s_lut[(qu >> 12) & 0xFu] << 8)
                             | ((uint32_t)(uint8_t)s_lut[(qu >> 20) & 0xFu] << 16)
                             | ((uint32_t)(uint8_t)s_lut[(qu >> 28) & 0xFu] << 24));

                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < nm) {
                        const BlockQ8_1 & xb = X[(size_t)s_toks[m] * nb_q8 + b * 8 + sb];
                        const float dx = fp16_to_f32(xb.d);
                        const int x0 = load_i32_aligned(xb.qs + q);
                        const int x1 = load_i32_aligned(xb.qs + q + 16);
                        ag[m] += (dlg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));
                        au[m] += (dlu * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0));
                    }
                }
            }

            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < nm) {
                    const float sg = warp_sum32(ag[m]);
                    const float su = warp_sum32(au[m]);
                    if (lane == 0) s_out[m][r_loc] = silu_f32(sg) * su;
                }
            }
        }
        __syncthreads();

        if (wave_id < nm) {
            wave32_store_q8_1(s_out[wave_id][lane],
                              act_q8_out + (size_t)s_slots[wave_id] * nb_out + out_blk, lane);
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256)
void kernel_moe_q4_k_down_grouped_atomic(
    const BlockQ4_K * __restrict__ W_down,
    const BlockQ8_1 * __restrict__ act_q8,
    const int32_t * __restrict__ exp_counts,
    const int32_t * __restrict__ exp_offsets,
    const int32_t * __restrict__ grouped_slots,
    const float * __restrict__ expert_weights,
    float * __restrict__ out, // pre-initialized to shared_out!
    int H, int K, int n_used)
{
    const int exp_id = blockIdx.y;
    const int cnt = exp_counts[exp_id];
    if (cnt <= 0) return;

    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 8 + wave_id;
    if (row >= H) return;

    const int off    = exp_offsets[exp_id];
    const int nb_k   = K >> 8; // 2 for K=512
    const int nb_q8  = K >> 5; // 16
    const int b_half = lane >> 4;
    const int pair   = (lane >> 2) & 3;
    const int q4     = lane & 3;
    const int sb0    = b_half * 8 + pair * 2;
    const int sb1    = sb0 + 1;
    const float q0_mask = (q4 == 0) ? 1.0f : 0.0f;

    // Unpack W_down[exp_id, row] (2 superblocks = full K=512) ONCE across ALL tokens routed to exp_id!
    const BlockQ4_K & blk = W_down[((size_t)exp_id * H + row) * nb_k + b_half];
    const uint32_t dd = load_u32_aligned(&blk.d);
    const float d     = fp16_to_f32((uint16_t)(dd & 0xFFFFu));
    const float dmin  = fp16_to_f32((uint16_t)(dd >> 16));
    uint32_t sc0, m0, sc1, m1;
    unpack_k4_scales_pair(blk.scales, pair, sc0, m0, sc1, m1);
    const float ds0 = d * (float)sc0;
    const float ds1 = d * (float)sc1;
    const float dm0 = (dmin * (float)m0) * q0_mask;
    const float dm1 = (dmin * (float)m1) * q0_mask;

    const uint2 ql = *reinterpret_cast<const uint2 *>(blk.qs + pair * 32 + q4 * 8);
    const int w0_lo = (int)(ql.x & 0x0F0F0F0Fu);
    const int w0_hi = (int)(ql.y & 0x0F0F0F0Fu);
    const int w1_lo = (int)((ql.x >> 4) & 0x0F0F0F0Fu);
    const int w1_hi = (int)((ql.y >> 4) & 0x0F0F0F0Fu);

    for (int m = 0; m < cnt; ++m) {
        const int slot = grouped_slots[off + m];
        const int tok  = slot / n_used;
        const float ew = expert_weights[slot];
        const BlockQ8_1 * xt = act_q8 + (size_t)slot * nb_q8;

        const BlockQ8_1 & x0 = xt[sb0];
        const BlockQ8_1 & x1 = xt[sb1];
        const uint32_t xds0 = load_u32_aligned(&x0.d);
        const uint32_t xds1 = load_u32_aligned(&x1.d);
        const int xv0_lo = load_i32_aligned(x0.qs + q4 * 8 + 0);
        const int xv0_hi = load_i32_aligned(x0.qs + q4 * 8 + 4);
        const int xv1_lo = load_i32_aligned(x1.qs + q4 * 8 + 0);
        const int xv1_hi = load_i32_aligned(x1.qs + q4 * 8 + 4);

        const int p0 = sdot4(w0_hi, xv0_hi, sdot4(w0_lo, xv0_lo, 0));
        const int p1 = sdot4(w1_hi, xv1_hi, sdot4(w1_lo, xv1_lo, 0));
        float sum = (ds0 * fp16_to_f32((uint16_t)(xds0 & 0xFFFFu))) * (float)p0
                  + (ds1 * fp16_to_f32((uint16_t)(xds1 & 0xFFFFu))) * (float)p1
                  - (dm0 * fp16_to_f32((uint16_t)(xds0 >> 16))
                   + dm1 * fp16_to_f32((uint16_t)(xds1 >> 16)));
        const float val = warp_sum32(sum) * ew;
        if (lane == 0) atomicAdd(&out[(size_t)tok * H + row], val);
    }
}

// ============================================================================
// 13. RDNA3 (gfx1100) Hardware FP16 WMMA Prefill GEMM Kernels (T >= 16)
//     64(M) x 64(T) x 32(K) tiles using __builtin_amdgcn_wmma_f32_16x16x16_f16_w32
//     (~80-100 TFLOPS, 10 KiB bank-free LDS, 64x weight reuse, zero extra VRAM!)
// ============================================================================

using wmma_half16_t = __attribute__((ext_vector_type(16))) _Float16;
using wmma_float8_t = __attribute__((ext_vector_type(8))) float;

__device__ __forceinline__ void wmma_load_x_q8_tile(
    const BlockQ8_1 * __restrict__ X,
    _Float16 s_X[64][40],
    int t0, int T, int nb_q8, int k_blk, int tid)
{
    const int tx = tid >> 2;        // 0..63
    const int kx = (tid & 3) * 8;   // 0, 8, 16, 24
    if (t0 + tx < T && k_blk < nb_q8) {
        const BlockQ8_1 & xb = X[(size_t)(t0 + tx) * nb_q8 + k_blk];
        const float dx = fp16_to_f32(xb.d);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_X[tx][kx + i] = (_Float16)(dx * (float)xb.qs[kx + i]);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_X[tx][kx + i] = (_Float16)0.0f;
    }
}

__device__ __forceinline__ void wmma_mma_64x64x32(
    const _Float16 s_W[64][40],
    const _Float16 s_X[64][40],
    wmma_float8_t & c0, wmma_float8_t & c1,
    int wm, int wt, int lane)
{
    const int m_row = wm * 16 + (lane & 15);
    const int t_r0  = wt * 32 + (lane & 15);
    const int t_r1  = t_r0 + 16;

    #pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        const int ko = kh * 16;
        wmma_half16_t a_frag, b0_frag, b1_frag;
        memcpy(&a_frag,  &s_W[m_row][ko], 32);
        memcpy(&b0_frag, &s_X[t_r0][ko],  32);
        memcpy(&b1_frag, &s_X[t_r1][ko],  32);
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b0_frag, a_frag, c0);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b1_frag, a_frag, c1);
    }
}

__device__ __forceinline__ void wmma_store_64x64(
    float * __restrict__ Y,
    const wmma_float8_t & c0, const wmma_float8_t & c1,
    int m0, int t0, int M, int T, int wm, int wt, int lane, float scale_const)
{
    const int row = m0 + wm * 16 + (lane & 15);
    if (row >= M) return;
    const int t_base = t0 + wt * 32 + (lane >> 4);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tc0 = t_base + 2 * i;
        if (tc0 < T) Y[(size_t)tc0 * M + row] = c0[i] * scale_const;
        const int tc1 = t_base + 16 + 2 * i;
        if (tc1 < T) Y[(size_t)tc1 * M + row] = c1[i] * scale_const;
    }
}

__global__ __launch_bounds__(256)
void kernel_wmma_q8_0(
    const BlockQ8_0 * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, int T, float scale_const)
{
    __shared__ _Float16 s_W[64][40];
    __shared__ _Float16 s_X[64][40];

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;
    const int wm      = wave_id >> 1; // 0..3
    const int wt      = wave_id & 1;  // 0..1
    const int m0      = blockIdx.x * 64;
    const int t0      = blockIdx.y * 64;
    const int nb      = K >> 5;

    const int rw = tid >> 2;        // 0..63
    const int kw = (tid & 3) * 8;   // 0, 8, 16, 24

    wmma_float8_t c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_float8_t c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int kb = 0; kb < nb; ++kb) {
        if (m0 + rw < M) {
            const BlockQ8_0 & wb = W[(size_t)(m0 + rw) * nb + kb];
            const float dw = fp16_to_f32(wb.d);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_W[rw][kw + i] = (_Float16)(dw * (float)wb.qs[kw + i]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_W[rw][kw + i] = (_Float16)0.0f;
        }
        wmma_load_x_q8_tile(X, s_X, t0, T, nb, kb, tid);
        __syncthreads();

        wmma_mma_64x64x32(s_W, s_X, c0, c1, wm, wt, lane);
        __syncthreads();
    }

    wmma_store_64x64(Y, c0, c1, m0, t0, M, T, wm, wt, lane, scale_const);
}

__global__ __launch_bounds__(256)
void kernel_wmma_q5_k(
    const BlockQ5_K * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, int T, float scale_const)
{
    __shared__ _Float16 s_W[64][40];
    __shared__ _Float16 s_X[64][40];

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;
    const int wm      = wave_id >> 1;
    const int wt      = wave_id & 1;
    const int m0      = blockIdx.x * 64;
    const int t0      = blockIdx.y * 64;
    const int nb_k    = K >> 8;
    const int nb_q8   = K >> 5;

    const int rw = tid >> 2;
    const int kw = (tid & 3) * 8;

    wmma_float8_t c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_float8_t c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int b = 0; b < nb_k; ++b) {
        const bool valid_row = (m0 + rw) < M;
        const BlockQ5_K * bp = valid_row ? &W[(size_t)(m0 + rw) * nb_k + b] : &W[0];
        const float d_blk    = valid_row ? fp16_to_f32(bp->d)    : 0.0f;
        const float dmin_blk = valid_row ? fp16_to_f32(bp->dmin) : 0.0f;

        #pragma unroll 1
        for (int sb = 0; sb < 8; ++sb) {
            if (valid_row) {
                const int pair = sb >> 1;
                const int odd  = sb & 1;
                uint32_t sc0, m0s, sc1, m1s;
                unpack_k4_scales_pair(bp->scales, pair, sc0, m0s, sc1, m1s);
                const float ds = d_blk    * (float)(odd ? sc1 : sc0);
                const float dm = dmin_blk * (float)(odd ? m1s : m0s);
                const uint32_t qh_bit = 1u << sb;
                const uint8_t * qs_p = bp->qs + pair * 32 + kw;
                const uint8_t * qh_p = bp->qh + kw;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t qb = qs_p[i];
                    const int q4 = (int)(odd ? (qb >> 4) : (qb & 0xFu));
                    const int q5 = q4 + ((qh_p[i] & qh_bit) ? 16 : 0);
                    s_W[rw][kw + i] = (_Float16)(ds * (float)q5 - dm);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_W[rw][kw + i] = (_Float16)0.0f;
            }
            wmma_load_x_q8_tile(X, s_X, t0, T, nb_q8, b * 8 + sb, tid);
            __syncthreads();

            wmma_mma_64x64x32(s_W, s_X, c0, c1, wm, wt, lane);
            __syncthreads();
        }
    }

    wmma_store_64x64(Y, c0, c1, m0, t0, M, T, wm, wt, lane, scale_const);
}

__global__ __launch_bounds__(256)
void kernel_wmma_q6_k(
    const BlockQ6_K * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, int T, float scale_const)
{
    __shared__ _Float16 s_W[64][40];
    __shared__ _Float16 s_X[64][40];

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;
    const int wm      = wave_id >> 1;
    const int wt      = wave_id & 1;
    const int m0      = blockIdx.x * 64;
    const int t0      = blockIdx.y * 64;
    const int nb_k    = K >> 8;
    const int nb_q8   = K >> 5;

    const int rw = tid >> 2;
    const int kw = (tid & 3) * 8;
    const int is_hi = (kw >= 16) ? 1 : 0;

    wmma_float8_t c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_float8_t c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int b = 0; b < nb_k; ++b) {
        const bool valid_row = (m0 + rw) < M;
        const BlockQ6_K * bp = valid_row ? &W[(size_t)(m0 + rw) * nb_k + b] : &W[0];
        const float d_blk    = valid_row ? fp16_to_f32(load_u16_unaligned(&bp->d)) : 0.0f;

        #pragma unroll 1
        for (int sb = 0; sb < 8; ++sb) {
            if (valid_row) {
                const int half    = sb >> 2;
                const int sub     = sb & 3;
                const int ql_base = half * 64 + (sub & 1) * 32 + kw;
                const int ql_sh   = (sub >> 1) * 4;
                const int qh_sh   = sub * 2;
                const int sc_idx  = half * 8 + sub * 2 + is_hi;
                const float dl    = d_blk * (float)bp->scales[sc_idx];
                const uint8_t * ql_p = bp->ql + ql_base;
                const uint8_t * qh_p = bp->qh + half * 32 + kw;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int q6 = (int)(((ql_p[i] >> ql_sh) & 0xFu) | (((qh_p[i] >> qh_sh) & 3u) << 4)) - 32;
                    s_W[rw][kw + i] = (_Float16)(dl * (float)q6);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_W[rw][kw + i] = (_Float16)0.0f;
            }
            wmma_load_x_q8_tile(X, s_X, t0, T, nb_q8, b * 8 + sb, tid);
            __syncthreads();

            wmma_mma_64x64x32(s_W, s_X, c0, c1, wm, wt, lane);
            __syncthreads();
        }
    }

    wmma_store_64x64(Y, c0, c1, m0, t0, M, T, wm, wt, lane, scale_const);
}

template <bool PRE_SILU>
__global__ __launch_bounds__(256)
void kernel_wmma_q6_k_shortk256(
    const BlockQ6_K * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int M, int T, int x_stride_floats)
{
    __shared__ _Float16 s_W[64][40];
    __shared__ _Float16 s_X[64][40];

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;
    const int wm      = wave_id >> 1;
    const int wt      = wave_id & 1;
    const int m0      = blockIdx.x * 64;
    const int t0      = blockIdx.y * 64;

    const int rw = tid >> 2;
    const int kw = (tid & 3) * 8;
    const int is_hi = (kw >= 16) ? 1 : 0;

    wmma_float8_t c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_float8_t c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const bool valid_row = (m0 + rw) < M;
    const BlockQ6_K * bp = valid_row ? &W[m0 + rw] : &W[0];
    const float d_blk    = valid_row ? fp16_to_f32(load_u16_unaligned(&bp->d)) : 0.0f;

    #pragma unroll 1
    for (int sb = 0; sb < 8; ++sb) {
        if (valid_row) {
            const int half    = sb >> 2;
            const int sub     = sb & 3;
            const int ql_base = half * 64 + (sub & 1) * 32 + kw;
            const int ql_sh   = (sub >> 1) * 4;
            const int qh_sh   = sub * 2;
            const int sc_idx  = half * 8 + sub * 2 + is_hi;
            const float dl    = d_blk * (float)bp->scales[sc_idx];
            const uint8_t * ql_p = bp->ql + ql_base;
            const uint8_t * qh_p = bp->qh + half * 32 + kw;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int q6 = (int)(((ql_p[i] >> ql_sh) & 0xFu) | (((qh_p[i] >> qh_sh) & 3u) << 4)) - 32;
                s_W[rw][kw + i] = (_Float16)(dl * (float)q6);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_W[rw][kw + i] = (_Float16)0.0f;
        }

        if (t0 + rw < T) {
            const float * xp = X + (size_t)(t0 + rw) * x_stride_floats + sb * 32 + kw;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = xp[i];
                if constexpr (PRE_SILU) v = silu_f32(v);
                s_X[rw][kw + i] = (_Float16)v;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_X[rw][kw + i] = (_Float16)0.0f;
        }
        __syncthreads();

        wmma_mma_64x64x32(s_W, s_X, c0, c1, wm, wt, lane);
        __syncthreads();
    }

    wmma_store_64x64(Y, c0, c1, m0, t0, M, T, wm, wt, lane, 1.0f);
}

__global__ __launch_bounds__(256)
void kernel_wmma_bf16(
    const uint16_t * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, int T)
{
    __shared__ _Float16 s_W[64][40];
    __shared__ _Float16 s_X[64][40];

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;
    const int wm      = wave_id >> 1;
    const int wt      = wave_id & 1;
    const int m0      = blockIdx.x * 64;
    const int t0      = blockIdx.y * 64;

    const int rw = tid >> 2;
    const int kw = (tid & 3) * 8;

    wmma_float8_t c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_float8_t c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (m0 + rw < M) {
            const uint16_t * wp = W + (size_t)(m0 + rw) * K + k0 + kw;
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_W[rw][kw + i] = (_Float16)bf16_to_f32(wp[i]);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_W[rw][kw + i] = (_Float16)0.0f;
        }
        if (t0 + rw < T) {
            const float * xp = X + (size_t)(t0 + rw) * K + k0 + kw;
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_X[rw][kw + i] = (_Float16)xp[i];
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_X[rw][kw + i] = (_Float16)0.0f;
        }
        __syncthreads();

        wmma_mma_64x64x32(s_W, s_X, c0, c1, wm, wt, lane);
        __syncthreads();
    }

    wmma_store_64x64(Y, c0, c1, m0, t0, M, T, wm, wt, lane, 1.0f);
}

// Hardware WMMA Q8_0 Fused Gate+Up+SwiGLU -> BlockQ8_1 (Shared Expert for T >= 16!)
// Grid: (M/32, (T+15)/16), Block: 128 threads (4 waves: 0..1=Gate, 2..3=Up)
__global__ __launch_bounds__(128)
void kernel_wmma_q8_0_swiglu_q8(
    const BlockQ8_0 * __restrict__ W_gate,
    const BlockQ8_0 * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    BlockQ8_1 * __restrict__ Y_q8,
    int M, int K, int T)
{
    __shared__ _Float16 s_Wg[32][40];
    __shared__ _Float16 s_Wu[32][40];
    __shared__ _Float16 s_X[16][40];
    __shared__ float    s_g[16][32];
    __shared__ float    s_u[16][32];

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;   // 0..3
    const int lane    = tid & 31;
    const int out_blk = blockIdx.x; // M / 32
    const int m0      = out_blk * 32;
    const int t0      = blockIdx.y * 16;
    const int nm      = min(16, T - t0);
    if (nm <= 0) return;

    const int nb     = K >> 5;
    const int nb_out = M >> 5;
    const int rw     = tid >> 2;        // 0..31
    const int kw     = (tid & 3) * 8;   // 0, 8, 16, 24
    const int tx     = tid >> 3;        // 0..15
    const int kx     = (tid & 7) * 4;   // 0..28

    const bool is_up = (wave_id >= 2);
    const int m_row  = (wave_id & 1) * 16 + (lane & 15);
    const int t_row  = lane & 15;

    wmma_float8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int kb = 0; kb < nb; ++kb) {
        const BlockQ8_0 & bg = W_gate[(size_t)(m0 + rw) * nb + kb];
        const float dg = fp16_to_f32(bg.d);
        const BlockQ8_0 & bu = W_up[(size_t)(m0 + rw) * nb + kb];
        const float du = fp16_to_f32(bu.d);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_Wg[rw][kw + i] = (_Float16)(dg * (float)bg.qs[kw + i]);
            s_Wu[rw][kw + i] = (_Float16)(du * (float)bu.qs[kw + i]);
        }

        if (tx < nm) {
            const BlockQ8_1 & xb = X[(size_t)(t0 + tx) * nb + kb];
            const float dx = fp16_to_f32(xb.d);
            #pragma unroll
            for (int i = 0; i < 4; ++i) s_X[tx][kx + i] = (_Float16)(dx * (float)xb.qs[kx + i]);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) s_X[tx][kx + i] = (_Float16)0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int ko = kh * 16;
            wmma_half16_t a_frag, b_frag;
            memcpy(&a_frag, is_up ? &s_Wu[m_row][ko] : &s_Wg[m_row][ko], 32);
            memcpy(&b_frag, &s_X[t_row][ko], 32);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b_frag, a_frag, acc);
        }
        __syncthreads();
    }

    const int t_half = lane >> 4;
    if (!is_up) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_g[2 * i + t_half][m_row] = acc[i];
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_u[2 * i + t_half][m_row] = acc[i];
    }
    __syncthreads();

    for (int m = wave_id; m < nm; m += 4) {
        const float v = silu_f32(s_g[m][lane]) * s_u[m][lane];
        wave32_store_q8_1(v, Y_q8 + (size_t)(t0 + m) * nb_out + out_blk, lane);
    }
}

// Hardware WMMA Expert-Grouped IQ4_XS MoE Gate+Up+SwiGLU -> BlockQ8_1 (16 tokens/pass!)
// Grid: (M/32, n_expert), Block: 128 threads (4 waves: 0..1=Gate, 2..3=Up)
__global__ __launch_bounds__(128)
void kernel_moe_wmma_iq4_xs_swiglu_q8_grouped(
    const BlockIQ4_XS * __restrict__ W_gate,
    const BlockIQ4_XS * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    const int32_t * __restrict__ exp_counts,
    const int32_t * __restrict__ exp_offsets,
    const int32_t * __restrict__ grouped_slots,
    BlockQ8_1 * __restrict__ act_q8_out,
    int M, int K, int n_used)
{
    const int exp_id = blockIdx.y;
    const int cnt = exp_counts[exp_id];
    if (cnt <= 0) return;

    __shared__ int8_t   s_lut[16];
    __shared__ int32_t  s_slots[16];
    __shared__ int32_t  s_toks[16];
    __shared__ _Float16 s_Wg[32][40];
    __shared__ _Float16 s_Wu[32][40];
    __shared__ _Float16 s_X[16][40];
    __shared__ float    s_g[16][32];
    __shared__ float    s_u[16][32];

    const int tid = threadIdx.x;
    if (tid < 16) s_lut[tid] = c_iq4nl[tid];

    const int off      = exp_offsets[exp_id];
    const int out_blk  = blockIdx.x;
    const int row_base = out_blk * 32;
    const int nb_out   = M >> 5;
    const int nb_k     = K >> 8;
    const int nb_q8    = K >> 5;
    const size_t exp_stride = (size_t)M * nb_k;
    const BlockIQ4_XS * wg_exp = W_gate + (size_t)exp_id * exp_stride;
    const BlockIQ4_XS * wu_exp = W_up   + (size_t)exp_id * exp_stride;

    const int wave_id = tid >> 5;   // 0..3
    const int lane    = tid & 31;
    const int rw      = tid >> 2;        // 0..31
    const int is_hi   = (tid >> 1) & 1;  // 0..1 (low vs high nibble -> +0 vs +16)
    const int kw_b    = (tid & 1) * 8;   // 0 or 8 bytes inside 16-byte sub-block
    const int tx      = tid >> 3;        // 0..15
    const int kx      = (tid & 7) * 4;   // 0..28

    const bool is_up = (wave_id >= 2);
    const int m_row  = (wave_id & 1) * 16 + (lane & 15);
    const int t_row  = lane & 15;
    const int t_half = lane >> 4;

    for (int m0 = 0; m0 < cnt; m0 += 16) {
        const int nm = min(16, cnt - m0);
        if (tid < 16) {
            const int idx = min(m0 + tid, cnt - 1);
            const int sl  = grouped_slots[off + idx];
            s_slots[tid]  = sl;
            s_toks[tid]   = sl / n_used;
        }
        __syncthreads();

        wmma_float8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};

        for (int b = 0; b < nb_k; ++b) {
            const BlockIQ4_XS & bg = wg_exp[(size_t)(row_base + rw) * nb_k + b];
            const BlockIQ4_XS & bu = wu_exp[(size_t)(row_base + rw) * nb_k + b];
            const uint32_t dshg = load_u32_aligned(&bg.d);
            const uint32_t slg  = load_u32_aligned(bg.scales_l);
            const float dg_blk  = fp16_to_f32((uint16_t)(dshg & 0xFFFFu));
            const uint32_t shg  = dshg >> 16;

            const uint32_t dshu = load_u32_aligned(&bu.d);
            const uint32_t slu  = load_u32_aligned(bu.scales_l);
            const float du_blk  = fp16_to_f32((uint16_t)(dshu & 0xFFFFu));
            const uint32_t shu  = dshu >> 16;

            #pragma unroll 1
            for (int sb = 0; sb < 8; ++sb) {
                const int lsg = (int)(((slg >> (4 * sb)) & 0xFu) | (((shg >> (2 * sb)) & 3u) << 4));
                const float dlg = dg_blk * (float)(lsg - 32);
                const int lsu = (int)(((slu >> (4 * sb)) & 0xFu) | (((shu >> (2 * sb)) & 3u) << 4));
                const float dlu = du_blk * (float)(lsu - 32);

                const uint8_t * qg_p = bg.qs + sb * 16 + kw_b;
                const uint8_t * qu_p = bu.qs + sb * 16 + kw_b;
                const int dst_k = is_hi * 16 + kw_b;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t qg = qg_p[i];
                    const uint32_t qu = qu_p[i];
                    const int ng = is_hi ? (qg >> 4) : (qg & 0xFu);
                    const int nu = is_hi ? (qu >> 4) : (qu & 0xFu);
                    s_Wg[rw][dst_k + i] = (_Float16)(dlg * (float)s_lut[ng]);
                    s_Wu[rw][dst_k + i] = (_Float16)(dlu * (float)s_lut[nu]);
                }

                if (tx < nm) {
                    const BlockQ8_1 & xb = X[(size_t)s_toks[tx] * nb_q8 + b * 8 + sb];
                    const float dx = fp16_to_f32(xb.d);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) s_X[tx][kx + i] = (_Float16)(dx * (float)xb.qs[kx + i]);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) s_X[tx][kx + i] = (_Float16)0.0f;
                }
                __syncthreads();

                #pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int ko = kh * 16;
                    wmma_half16_t a_frag, b_frag;
                    memcpy(&a_frag, is_up ? &s_Wu[m_row][ko] : &s_Wg[m_row][ko], 32);
                    memcpy(&b_frag, &s_X[t_row][ko], 32);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b_frag, a_frag, acc);
                }
                __syncthreads();
            }
        }

        if (!is_up) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_g[2 * i + t_half][m_row] = acc[i];
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_u[2 * i + t_half][m_row] = acc[i];
        }
        __syncthreads();

        for (int m = wave_id; m < nm; m += 4) {
            const float v = silu_f32(s_g[m][lane]) * s_u[m][lane];
            wave32_store_q8_1(v, act_q8_out + (size_t)s_slots[m] * nb_out + out_blk, lane);
        }
        __syncthreads();
    }
}

} // namespace

void init_quant_scratch() {
    if (g_shexp_vals) return;
    HIP_CHECK(hipMalloc(&g_shexp_vals, (size_t)kShexpMaxT * kShexpMaxM * sizeof(float)));
    HIP_CHECK(hipMalloc(&g_shexp_tickets, (size_t)kShexpMaxT * (kShexpMaxM / 32) * sizeof(uint32_t)));
    HIP_CHECK(hipMemset(g_shexp_tickets, 0, (size_t)kShexpMaxT * (kShexpMaxM / 32) * sizeof(uint32_t)));
}

// ============================================================================
// Host Launch Wrappers
// ============================================================================

#define DISPATCH_T(T, FN, ...)                                     \
    switch (T) {                                                   \
        case 1: FN<1>(__VA_ARGS__); break;                         \
        case 2: FN<2>(__VA_ARGS__); break;                         \
        case 3: FN<3>(__VA_ARGS__); break;                         \
        case 4: FN<4>(__VA_ARGS__); break;                         \
        default: throw std::runtime_error("Unsupported T > 4");    \
    }

void launch_gemv_q8_0(const BlockQ8_0 * W, const BlockQ8_1 * x, float * y,
                      int M, int K, int T, float scale_const, hipStream_t stream) {
    if (T >= 16) {
        dim3 grid((M + 63) / 64, (T + 63) / 64), block(256);
        hipLaunchKernelGGL(kernel_wmma_q8_0, grid, block, 0, stream, W, x, y, M, K, T, scale_const);
        return;
    }
    if (T > 4) {
        dim3 grid((M + 7) / 8, (T + 15) / 16), block(256);
        hipLaunchKernelGGL(kernel_gemm_q8_0_batched, grid, block, 0, stream, W, x, y, M, K, T, scale_const);
        return;
    }
    // Use 1-WG-per-row 8-wave kernel when M <= 512 and K >= 2048 so all 42 WGPs stay saturated!
    if (M <= 512 && K >= 2048) {
        dim3 grid(M), block(256);
        switch (T) {
            case 1: hipLaunchKernelGGL(kernel_gemv_q8_0_smallm<1>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
            case 2: hipLaunchKernelGGL(kernel_gemv_q8_0_smallm<2>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
            case 3: hipLaunchKernelGGL(kernel_gemv_q8_0_smallm<3>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
            case 4: hipLaunchKernelGGL(kernel_gemv_q8_0_smallm<4>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
            default: throw std::runtime_error("launch_gemv_q8_0: invalid T");
        }
        return;
    }
    dim3 grid((M + 7) / 8), block(128);
    switch (T) {
        case 1: hipLaunchKernelGGL(kernel_gemv_q8_0<1>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
        case 2: hipLaunchKernelGGL(kernel_gemv_q8_0<2>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
        case 3: hipLaunchKernelGGL(kernel_gemv_q8_0<3>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
        case 4: hipLaunchKernelGGL(kernel_gemv_q8_0<4>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
        default: throw std::runtime_error("launch_gemv_q8_0: invalid T");
    }
}

void launch_gemv_q5_k(const BlockQ5_K * W, const BlockQ8_1 * x, float * y,
                      int M, int K, int T, float scale_const, hipStream_t stream) {
    if (T >= 16) {
        dim3 grid((M + 63) / 64, (T + 63) / 64), block(256);
        hipLaunchKernelGGL(kernel_wmma_q5_k, grid, block, 0, stream, W, x, y, M, K, T, scale_const);
        return;
    }
    if (T > 4) {
        dim3 grid((M + 7) / 8, (T + 15) / 16), block(256);
        hipLaunchKernelGGL(kernel_gemm_q5_k_batched, grid, block, 0, stream, W, x, y, M, K, T, scale_const);
        return;
    }
    if (K == 2048 && M >= 256) {
        dim3 grid((M + 7) / 8), block(256);
        switch (T) {
            case 1: hipLaunchKernelGGL(kernel_gemv_q5_k_k2048_lds<1>, grid, block, 0, stream, W, x, y, M, scale_const); break;
            case 2: hipLaunchKernelGGL(kernel_gemv_q5_k_k2048_lds<2>, grid, block, 0, stream, W, x, y, M, scale_const); break;
            case 3: hipLaunchKernelGGL(kernel_gemv_q5_k_k2048_lds<3>, grid, block, 0, stream, W, x, y, M, scale_const); break;
            case 4: hipLaunchKernelGGL(kernel_gemv_q5_k_k2048_lds<4>, grid, block, 0, stream, W, x, y, M, scale_const); break;
            default: throw std::runtime_error("launch_gemv_q5_k: invalid T");
        }
        return;
    }
    dim3 block(128);
    switch (T) {
        case 1: hipLaunchKernelGGL(kernel_gemv_q5_k_r1<1>, dim3((M + 3) / 4), block, 0, stream, W, x, y, M, K, scale_const); break;
        case 2: hipLaunchKernelGGL(kernel_gemv_q5_k<2>,    dim3((M + 7) / 8), block, 0, stream, W, x, y, M, K, scale_const); break;
        case 3: hipLaunchKernelGGL(kernel_gemv_q5_k<3>,    dim3((M + 7) / 8), block, 0, stream, W, x, y, M, K, scale_const); break;
        case 4: hipLaunchKernelGGL(kernel_gemv_q5_k<4>,    dim3((M + 7) / 8), block, 0, stream, W, x, y, M, K, scale_const); break;
        default: throw std::runtime_error("launch_gemv_q5_k: invalid T");
    }
}

void launch_gemv_q6_k(const BlockQ6_K * W, const BlockQ8_1 * x, float * y,
                      int M, int K, int T, float scale_const, hipStream_t stream) {
    if (T >= 16) {
        dim3 grid((M + 63) / 64, (T + 63) / 64), block(256);
        hipLaunchKernelGGL(kernel_wmma_q6_k, grid, block, 0, stream, W, x, y, M, K, T, scale_const);
        return;
    }
    if (T > 4) {
        dim3 grid((M + 7) / 8, (T + 15) / 16), block(256);
        hipLaunchKernelGGL(kernel_gemm_q6_k_batched, grid, block, 0, stream, W, x, y, M, K, T, scale_const);
        return;
    }
    dim3 grid((M + 7) / 8), block(128);
    switch (T) {
        case 1: hipLaunchKernelGGL(kernel_gemv_q6_k<1>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
        case 2: hipLaunchKernelGGL(kernel_gemv_q6_k<2>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
        case 3: hipLaunchKernelGGL(kernel_gemv_q6_k<3>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
        case 4: hipLaunchKernelGGL(kernel_gemv_q6_k<4>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
        default: throw std::runtime_error("launch_gemv_q6_k: invalid T");
    }
}

void launch_gemv_q6_k_shortk256(const BlockQ6_K * W, const float * x, float * y,
                                int M, int T, int x_stride_floats, bool pre_silu, hipStream_t stream) {
    if (T >= 16) {
        dim3 grid((M + 63) / 64, (T + 63) / 64), block(256);
        if (pre_silu) {
            hipLaunchKernelGGL((kernel_wmma_q6_k_shortk256<true>), grid, block, 0, stream, W, x, y, M, T, x_stride_floats);
        } else {
            hipLaunchKernelGGL((kernel_wmma_q6_k_shortk256<false>), grid, block, 0, stream, W, x, y, M, T, x_stride_floats);
        }
        return;
    }
    if (T > 4) {
        dim3 grid((M + 7) / 8, (T + 7) / 8), block(256);
        if (pre_silu) {
            hipLaunchKernelGGL((kernel_gemm_q6_k_shortk256_batched<true>), grid, block, 0, stream, W, x, y, M, T, x_stride_floats);
        } else {
            hipLaunchKernelGGL((kernel_gemm_q6_k_shortk256_batched<false>), grid, block, 0, stream, W, x, y, M, T, x_stride_floats);
        }
        return;
    }
    dim3 grid((M + 7) / 8), block(128);
    if (pre_silu) {
        switch (T) {
            case 1: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<1, true>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            case 2: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<2, true>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            case 3: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<3, true>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            case 4: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<4, true>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            default: throw std::runtime_error("launch_gemv_q6_k_shortk256: invalid T");
        }
    } else {
        switch (T) {
            case 1: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<1, false>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            case 2: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<2, false>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            case 3: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<3, false>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            case 4: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<4, false>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            default: throw std::runtime_error("launch_gemv_q6_k_shortk256: invalid T");
        }
    }
}

void launch_gemv_q8_0_swiglu(const BlockQ8_0 * W_gate, const BlockQ8_0 * W_up, const BlockQ8_1 * x,
                             float * y_f32, BlockQ8_1 * y_q8, int M, int K, int T, hipStream_t stream) {
    if (y_q8 != nullptr && y_f32 == nullptr && T >= 16 && (M % 32) == 0) {
        dim3 grid(M / 32, (T + 15) / 16), block(128);
        hipLaunchKernelGGL(kernel_wmma_q8_0_swiglu_q8, grid, block, 0, stream,
                           W_gate, W_up, x, y_q8, M, K, T);
        return;
    }
    if (y_q8 != nullptr && (M % 32) == 0) {
        static const bool use_v2 = [] { const char * e = std::getenv("QWEN4_SHEXP_V2"); return !(e && e[0] == '0'); }();
        dim3 grid(M / 32, T), block(256);
        if (use_v2 && K == 2048 && T <= kShexpMaxT && M <= kShexpMaxM && g_shexp_vals) {
            hipLaunchKernelGGL(kernel_gemv_q8_0_swiglu_q8_v3<64>, dim3(M / 4, T), block, 0, stream,
                               W_gate, W_up, x, y_f32, y_q8, M, g_shexp_vals, g_shexp_tickets);
            return;
        }
        hipLaunchKernelGGL(kernel_gemv_q8_0_swiglu_q8, grid, block, 0, stream,
                           W_gate, W_up, x, y_f32, y_q8, M, K);
        return;
    }
    dim3 grid((M + 3) / 4), block(128);
    switch (T) {
        case 1: hipLaunchKernelGGL(kernel_gemv_q8_0_swiglu<1>, grid, block, 0, stream, W_gate, W_up, x, y_f32, y_q8, M, K); break;
        case 2: hipLaunchKernelGGL(kernel_gemv_q8_0_swiglu<2>, grid, block, 0, stream, W_gate, W_up, x, y_f32, y_q8, M, K); break;
        case 3: hipLaunchKernelGGL(kernel_gemv_q8_0_swiglu<3>, grid, block, 0, stream, W_gate, W_up, x, y_f32, y_q8, M, K); break;
        case 4: hipLaunchKernelGGL(kernel_gemv_q8_0_swiglu<4>, grid, block, 0, stream, W_gate, W_up, x, y_f32, y_q8, M, K); break;
        default: throw std::runtime_error("launch_gemv_q8_0_swiglu: invalid T");
    }
    if (y_q8 != nullptr && y_f32 != nullptr) {
        launch_quantize_q8_1(y_f32, y_q8, M, T, stream);
    }
}

void launch_gemv_q5_k_swiglu(const BlockQ5_K * W_gate, const BlockQ5_K * W_up, const BlockQ8_1 * x,
                             float * y_f32, BlockQ8_1 * y_q8, int M, int K, int T, hipStream_t stream) {
    if (y_q8 != nullptr && (M % 32) == 0) {
        dim3 grid(M / 32, T), block(256);
        hipLaunchKernelGGL(kernel_gemv_q5_k_swiglu_q8, grid, block, 0, stream,
                           W_gate, W_up, x, y_f32, y_q8, M, K);
        return;
    }
    dim3 grid((M + 3) / 4), block(128);
    switch (T) {
        case 1: hipLaunchKernelGGL(kernel_gemv_q5_k_swiglu<1>, grid, block, 0, stream, W_gate, W_up, x, y_f32, M, K); break;
        case 2: hipLaunchKernelGGL(kernel_gemv_q5_k_swiglu<2>, grid, block, 0, stream, W_gate, W_up, x, y_f32, M, K); break;
        case 3: hipLaunchKernelGGL(kernel_gemv_q5_k_swiglu<3>, grid, block, 0, stream, W_gate, W_up, x, y_f32, M, K); break;
        case 4: hipLaunchKernelGGL(kernel_gemv_q5_k_swiglu<4>, grid, block, 0, stream, W_gate, W_up, x, y_f32, M, K); break;
        default: throw std::runtime_error("launch_gemv_q5_k_swiglu: invalid T");
    }
    if (y_q8 != nullptr && y_f32 != nullptr) {
        launch_quantize_q8_1(y_f32, y_q8, M, T, stream);
    }
}

void launch_gemv_bf16(const uint16_t * W, const float * x, float * y,
                      int M, int K, int T, hipStream_t stream) {
    if (T >= 16) {
        dim3 grid((M + 63) / 64, (T + 63) / 64), block(256);
        hipLaunchKernelGGL(kernel_wmma_bf16, grid, block, 0, stream, W, x, y, M, K, T);
        return;
    }
    if (T > 4) {
        dim3 grid((M + 7) / 8, (T + 7) / 8), block(256);
        hipLaunchKernelGGL(kernel_gemm_bf16_batched, grid, block, 0, stream, W, x, y, M, K, T);
        return;
    }
    dim3 grid((M + 3) / 4), block(128);
    switch (T) {
        case 1: hipLaunchKernelGGL(kernel_gemv_bf16<1>, grid, block, 0, stream, W, x, y, M, K); break;
        case 2: hipLaunchKernelGGL(kernel_gemv_bf16<2>, grid, block, 0, stream, W, x, y, M, K); break;
        case 3: hipLaunchKernelGGL(kernel_gemv_bf16<3>, grid, block, 0, stream, W, x, y, M, K); break;
        case 4: hipLaunchKernelGGL(kernel_gemv_bf16<4>, grid, block, 0, stream, W, x, y, M, K); break;
        default: throw std::runtime_error("launch_gemv_bf16: invalid T");
    }
}

void launch_moe_iq4_xs_swiglu_q8(
    const BlockIQ4_XS * W_gate, const BlockIQ4_XS * W_up,
    const BlockQ8_1 * x, const int32_t * expert_ids,
    BlockQ8_1 * act_q8_out, int M, int K, int n_used, int T, hipStream_t stream) {
    static const bool use_v2 = [] { const char * e = std::getenv("QWEN4_MOE_V2"); return !(e && e[0] == '0'); }();
    if (use_v2 && K == 2048 && (M % 32) == 0) {
        dim3 grid(M / 32, n_used * T), block(256);
        hipLaunchKernelGGL(kernel_moe_iq4_xs_swiglu_q8_v2<8>, grid, block, 0, stream,
                           W_gate, W_up, x, expert_ids, act_q8_out, M, n_used);
        return;
    }
    dim3 grid(M / 32, n_used * T), block(128);
    hipLaunchKernelGGL(kernel_moe_iq4_xs_swiglu_q8, grid, block, 0, stream,
                       W_gate, W_up, x, expert_ids, act_q8_out, M, K, n_used);
}

void launch_moe_iq4_xs_swiglu_q8_dedup(
    const BlockIQ4_XS * W_gate, const BlockIQ4_XS * W_up,
    const BlockQ8_1 * x, const int32_t * expert_ids,
    BlockQ8_1 * act_q8_out, int M, int K, int n_used, int T, hipStream_t stream) {
    if (T == 1) {
        launch_moe_iq4_xs_swiglu_q8(W_gate, W_up, x, expert_ids, act_q8_out, M, K, n_used, 1, stream);
        return;
    }
    dim3 grid(M / 32, n_used * T), block(256);
    hipLaunchKernelGGL(kernel_moe_iq4_xs_swiglu_q8_dedup<4>, grid, block, 0, stream,
                       W_gate, W_up, x, expert_ids, act_q8_out, M, K, n_used, T);
}

void launch_moe_q5_k_swiglu_q8(
    const BlockQ5_K * W_gate, const BlockQ5_K * W_up,
    const BlockQ8_1 * x, const int32_t * expert_ids,
    BlockQ8_1 * act_q8_out, int M, int K, int n_used, int T, hipStream_t stream) {
    dim3 grid(M / 32, n_used * T), block(128);
    hipLaunchKernelGGL(kernel_moe_q5_k_swiglu_q8, grid, block, 0, stream,
                       W_gate, W_up, x, expert_ids, act_q8_out, M, K, n_used);
}

void launch_moe_q4_k_down_reduce(
    const BlockQ4_K * W_down, const BlockQ8_1 * act_q8,
    const int32_t * expert_ids, const float * expert_weights,
    const float * shared_out, float * out,
    int M, int K, int n_used, int T, hipStream_t stream,
    const float * shared_gate_logit) {
    dim3 grid((M + 3) / 4, T), block(128);
    hipLaunchKernelGGL(kernel_moe_q4_k_down_reduce, grid, block, 0, stream,
                       W_down, act_q8, expert_ids, expert_weights, shared_out, out, M, K, n_used,
                       shared_gate_logit);
}

void launch_moe_q5_k_down_reduce(
    const BlockQ5_K * W_down, const BlockQ8_1 * act_q8,
    const int32_t * expert_ids, const float * expert_weights,
    const float * shared_out, float * out,
    int M, int K, int n_used, int T, hipStream_t stream) {
    dim3 grid((M + 3) / 4, T), block(128);
    hipLaunchKernelGGL(kernel_moe_q5_k_down_reduce, grid, block, 0, stream,
                       W_down, act_q8, expert_ids, expert_weights, shared_out, out, M, K, n_used);
}

void launch_moe_prefill_grouped(
    const BlockIQ4_XS * W_gate, const BlockIQ4_XS * W_up, const BlockQ4_K * W_down,
    const BlockQ8_1 * x_q8, const int32_t * expert_ids, const float * expert_weights,
    const float * shared_out, BlockQ8_1 * act_q8_tmp, float * out,
    int32_t * d_exp_counts, int32_t * d_exp_offsets, int32_t * d_grouped_slots,
    int M_ff, int H, int n_expert, int n_used, int T, hipStream_t stream)
{
    const int total_slots = T * n_used;
    // 1. Group (tok, slot) indices by expert_id on GPU (1 WG, <5 us)
    hipLaunchKernelGGL(kernel_moe_group_experts, dim3(1), dim3(256), 0, stream,
                       expert_ids, d_exp_counts, d_exp_offsets, d_grouped_slots,
                       total_slots, n_expert);
    // 2. Expert-grouped IQ4_XS Gate + Up + SwiGLU -> Q8_1 (WMMA 16-tok/pass for T >= 64!)
    if (T >= 64) {
        hipLaunchKernelGGL(kernel_moe_wmma_iq4_xs_swiglu_q8_grouped,
                           dim3(M_ff / 32, n_expert), dim3(128), 0, stream,
                           W_gate, W_up, x_q8, d_exp_counts, d_exp_offsets, d_grouped_slots,
                           act_q8_tmp, M_ff, H, n_used);
    } else {
        hipLaunchKernelGGL(kernel_moe_iq4_xs_swiglu_q8_grouped,
                           dim3(M_ff / 32, n_expert), dim3(256), 0, stream,
                           W_gate, W_up, x_q8, d_exp_counts, d_exp_offsets, d_grouped_slots,
                           act_q8_tmp, M_ff, H, n_used);
    }
    // 3. Initialize output from shared_out (or zeros), then atomicAdd expert-grouped Q4_K Down!
    if (shared_out != nullptr) {
        HIP_CHECK(hipMemcpyAsync(out, shared_out, (size_t)T * H * sizeof(float),
                                 hipMemcpyDeviceToDevice, stream));
    } else {
        HIP_CHECK(hipMemsetAsync(out, 0, (size_t)T * H * sizeof(float), stream));
    }
    hipLaunchKernelGGL(kernel_moe_q4_k_down_grouped_atomic,
                       dim3((H + 7) / 8, n_expert), dim3(256), 0, stream,
                       W_down, act_q8_tmp, d_exp_counts, d_exp_offsets, d_grouped_slots,
                       expert_weights, out, H, M_ff, n_used);
}

void launch_moe_iq4_xs_swiglu_q8_ptrs(
    const BlockIQ4_XS * const * gate_ptrs, const BlockIQ4_XS * const * up_ptrs,
    const BlockQ8_1 * x, BlockQ8_1 * act_q8_out,
    int M, int K, int n_used, int T, hipStream_t stream) {
    if (T == 1 || T > 4) {
        dim3 grid(M / 32, n_used * T), block(128);
        hipLaunchKernelGGL(kernel_moe_iq4_xs_swiglu_q8_ptrs, grid, block, 0, stream,
                           gate_ptrs, up_ptrs, x, act_q8_out, M, K, n_used);
    } else {
        dim3 grid(M / 32, n_used * T), block(256);
        hipLaunchKernelGGL(kernel_moe_iq4_xs_swiglu_q8_ptrs_dedup<4>, grid, block, 0, stream,
                           gate_ptrs, up_ptrs, x, act_q8_out, M, K, n_used, T);
    }
}

void launch_moe_q4_k_down_reduce_ptrs(
    const BlockQ4_K * const * down_ptrs, const BlockQ8_1 * act_q8,
    const float * expert_weights, const float * shared_out, float * out,
    int M, int K, int n_used, int T, hipStream_t stream) {
    dim3 grid((M + 3) / 4, T), block(128);
    hipLaunchKernelGGL(kernel_moe_q4_k_down_reduce_ptrs, grid, block, 0, stream,
                       down_ptrs, act_q8, expert_weights, shared_out, out, M, K, n_used);
}

// Embedding gather + Q5_K dequant on the GPU. Token ids are read from device memory, so the kernel
// can consume an argmax written by a previous kernel (no host round trip) and is hipGraph-safe.
// One block per token, one thread per output element (H = 2048 -> 8 Q5_K super-blocks per row).
__global__ void kernel_get_rows_q5_k(const BlockQ5_K * __restrict__ table, const int32_t * __restrict__ ids,
                                     float * __restrict__ dst, int H) {
    const int t   = blockIdx.x;
    const int tok = ids[t];
    const BlockQ5_K * row = table + (size_t)tok * (H / 256);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const BlockQ5_K & blk = row[i >> 8];
        const int w  = i & 255;
        const int j  = w >> 6;            // 64-wide chunk 0..3
        const int hi = (w >> 5) & 1;      // second 32 of the chunk uses the high nibble
        const int l  = w & 31;
        uint8_t sc, m;
        get_scale_min_k4_dev(2 * j + hi, blk.scales, sc, m);
        const float d    = fp16_to_f32(blk.d) * (float)sc;
        const float mn   = fp16_to_f32(blk.dmin) * (float)m;
        const uint8_t q  = blk.qs[j * 32 + l];
        const int     lo = hi ? (q >> 4) : (q & 0xF);
        const int     hb = (blk.qh[l] >> (2 * j + hi)) & 1;
        dst[(size_t)t * H + i] = d * (float)(lo + (hb << 4)) - mn;
    }
}

void launch_get_rows_q5_k(const BlockQ5_K * table, const int32_t * ids, float * dst, int H, int T,
                          hipStream_t stream) {
    hipLaunchKernelGGL(kernel_get_rows_q5_k, dim3(T), dim3(256), 0, stream, table, ids, dst, H);
}

} // namespace qwen4
