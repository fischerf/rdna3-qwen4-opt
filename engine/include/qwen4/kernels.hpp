#pragma once

#include "qwen4/types.hpp"
#include <hip/hip_runtime.h>
#include <cstdint>

namespace qwen4 {

// ============================================================================
// Activation Quantization & Fused Norms / Hyper-Connections / Routing
// ============================================================================

// Quantize F32 [T, K] (K % 32 == 0) -> BlockQ8_1 [T, K/32]
// Supports strided input (x_stride_floats >= K) and optional fused SiLU before quantization!
void launch_quantize_q8_1(
    const float * x, BlockQ8_1 * out, int K, int T, hipStream_t stream,
    int x_stride_floats = 0, bool pre_silu = false);

// Fused RMSNorm(x) * w -> F32 out (optional) AND BlockQ8_1 out_q8 (optional).
// Supports grouped norms: n_groups vectors of length D per token (e.g. D=2048, n_groups=4 -> 8192).
// If w has length D*n_groups, w_stride = D; if shared across groups, w_stride = 0.
void launch_rmsnorm_q8_1(
    const float * x, const float * w,
    float * out_f32, BlockQ8_1 * out_q8,
    int D, int n_groups, int T, float eps, int w_group_stride,
    hipStream_t stream);

// Exact Qwen4 4-stream Hyper-Connection PRE (matches ggml_dsv4_hc_pre_gated):
//   xn:   [T, C, H] (grouped RMSNorm output)
//   gate: [T, C, H] (hc_up @ silu(lo))
//   Produces: x_out[t, i] = (1/C) * sum_{c=0..C-1} xn[t, c, i] * sigmoid(gate[t, c, i])
//   Writes BOTH F32 x_out (optional) AND BlockQ8_1 x_out_q8 (optional) in one kernel!
void launch_hc_pre_gated(
    const float * xn, const float * gate,
    float * x_out, BlockQ8_1 * x_out_q8,
    int H, int C, int T, hipStream_t stream);

// Exact Qwen4 4-stream Hyper-Connection POST combine (matches ggml_dsv4_hc_post):
//   res_hc[t, c, i] += block_out[t, i] * (2.0f * sigmoid(lo_inject[t * lo_stride + inject_off + c]))
void launch_hc_post_combine(
    float * res_hc, const float * block_out, const float * lo_inject,
    int lo_stride, int inject_off, int H, int C, int T, hipStream_t stream);

// Fused HC post-combine + grouped RMSNorm of the result (the next HC pre-mix's norm), H == 2048:
//   res_hc[t, c, :] += block_out[t, :] * 2 * sigmoid(lo_inject[t, inject_off + c]);
//   xn[t, c, :] = rmsnorm(res_hc[t, c, :]) * w_norm[c, :]  -> xn_f32 and xn_q8
void launch_hc_post_combine_rmsnorm_q8(
    float * res_hc, const float * block_out, const float * lo_inject, int lo_stride, int inject_off,
    const float * w_norm, float * xn_f32, BlockQ8_1 * xn_q8, int H, int C, int T, float eps, hipStream_t stream);

// Fused 2-kernel HC mixer (T <= 4, H 2048, C 4, LR 256, Q8_0 down_inject + Q6_K up); needs init_argmax_scratch().
// fin [T, 264]: silu(lo) [0, 256) | inject logits [256, 260) | per-stream RMS scale [260, 264).
// branch_out + fin_prev (both or neither): pending post-combine res += branch_out * 2 sigmoid(fin_prev[256 + s]);
// part A applies it on the fly, part B writes the combined residual back to res_hc.
// Part B writes mixed = 0.25 * sum_s xn_s * sigmoid(gate_s) to cur_f32 / cur_q8 like launch_hc_pre_gated.
// Part A writes partial sums to internal scratch; part B reduces them and writes fin.
void launch_hc_mix_down_fused(
    const float * res_hc, const float * branch_out, const float * fin_prev, const float * w_norm,
    const BlockQ8_0 * w_down, int H, int C, int LR, int T, hipStream_t stream);
void launch_hc_mix_up_fused(
    float * res_hc, const float * branch_out, const float * fin_prev, const float * w_norm,
    const BlockQ6_K * w_up, float * fin, float * cur_f32, BlockQ8_1 * cur_q8,
    int H, int C, int LR, int T, float eps, hipStream_t stream);

// Shared-expert sigmoid gate: shexp_out[t, :] *= sigmoid(dot(w_gate_inp, x[t]))
void launch_shexp_gate_scale(
    const float * w_gate_inp, const float * x, float * shexp_out,
    int H, int T, hipStream_t stream);

// Replicate embedding [T, H] -> [T, C, H] (initial res_hc)
void launch_hc_init(
    const float * embd, float * res_hc, int H, int C, int T, hipStream_t stream);

// MTP eh_proj input prep: concat(enorm[t, H], hnorm[t, c, H]) -> BlockQ8_1[T * C, 2*H / 32]
void launch_mtp_eh_concat_q8(
    const float * e_norm, const float * h_norm, BlockQ8_1 * eh_q8,
    int H, int C, int T, hipStream_t stream);

// Fused MoE Router: logits = W_router[256, 2048] * x[T, 2048], Softmax(256) -> Top-8 (renormalized).
// Uses caller-supplied scratch buffer (>= T * n_expert floats) so it is 100% hipGraph-safe!
void launch_moe_router_topk8(
    const float * w_router, const float * x,
    float * logits_scratch, int32_t * out_ids, float * out_weights,
    int K, int n_expert, int T, hipStream_t stream);

// Router logits + softmax/top-8 in ONE launch (the last block of each token does the top-8; self-resetting
// tickets, T <= 1024). If w_shexp_gate != nullptr, one extra block writes the shared-expert gate logit
// dot(w_shexp_gate, x[t]) to shexp_gate_logit[t] (consumed by launch_moe_q4_k_down_reduce).
void launch_moe_router_fused(
    const float * w_router, const float * x,
    float * logits_scratch, int32_t * out_ids, float * out_weights,
    const float * w_shexp_gate, float * shexp_gate_logit,
    int K, int n_expert, int T, hipStream_t stream);

// ============================================================================
// RDNA3 Wave32 v_dot4_i32_i8 Quantized GEMV (T = 1..4 batched in registers)
// ============================================================================

// Dense GEMV: y[T, M] = scale * (W[M, K] * x_q8[T, K/32])
void launch_gemv_q8_0(
    const BlockQ8_0 * W, const BlockQ8_1 * x, float * y,
    int M, int K, int T, float scale_const, hipStream_t stream);

void launch_gemv_q5_k(
    const BlockQ5_K * W, const BlockQ8_1 * x, float * y,
    int M, int K, int T, float scale_const, hipStream_t stream);

void launch_gemv_q6_k(
    const BlockQ6_K * W, const BlockQ8_1 * x, float * y,
    int M, int K, int T, float scale_const, hipStream_t stream);

// Wave32 Short-K Q6_K x F32 (K == 256, 100% active lanes, optional fused PRE_SILU, strided x)
void launch_gemv_q6_k_shortk256(
    const BlockQ6_K * W, const float * x, float * y,
    int M, int T, int x_stride_floats, bool pre_silu, hipStream_t stream);

// Fused Dense Gate + Up + SwiGLU (Q8_0 or Q5_K):
//   y[T, M] = silu(W_gate * x) * (W_up * x) -> also optionally quantizes directly to BlockQ8_1!
void launch_gemv_q8_0_swiglu(
    const BlockQ8_0 * W_gate, const BlockQ8_0 * W_up, const BlockQ8_1 * x,
    float * y_f32, BlockQ8_1 * y_q8,
    int M, int K, int T, hipStream_t stream);

void launch_gemv_q5_k_swiglu(
    const BlockQ5_K * W_gate, const BlockQ5_K * W_up, const BlockQ8_1 * x,
    float * y_f32, BlockQ8_1 * y_q8,
    int M, int K, int T, hipStream_t stream);

// Dense BF16 x F32 GEMV (indexer.q_proj/k_proj, ple_key/value)
void launch_gemv_bf16(
    const uint16_t * W, const float * x, float * y,
    int M, int K, int T, hipStream_t stream);

// ============================================================================
// MoE Fused Kernels (T = 1..4, Single-Launch Batched & Expert-Deduplicated)
// ============================================================================

// Fused MoE Gate + Up + SwiGLU -> directly outputs BlockQ8_1[T * n_used, M/32] for down_proj!
//   W_gate, W_up: [n_expert, M, K/256] (IQ4_XS for blk.0..39, Q5_K for blk.40)
//   expert_ids:   [T, n_used] (or mapped cache slot IDs; -1 skips)
void launch_moe_iq4_xs_swiglu_q8(
    const BlockIQ4_XS * W_gate, const BlockIQ4_XS * W_up,
    const BlockQ8_1 * x, const int32_t * expert_ids,
    BlockQ8_1 * act_q8_out,
    int M, int K, int n_used, int T, hipStream_t stream);

void launch_moe_q5_k_swiglu_q8(
    const BlockQ5_K * W_gate, const BlockQ5_K * W_up,
    const BlockQ8_1 * x, const int32_t * expert_ids,
    BlockQ8_1 * act_q8_out,
    int M, int K, int n_used, int T, hipStream_t stream);

// Fused MoE Down + Routing-Weight Scale + Sum across n_used experts (+ optional shared_out add)!
//   W_down: [n_expert, M, K/256] (Q4_K for blk.0..39, Q5_K for blk.40)
//   act_q8: [T, n_used, K/32]
//   out:    [T, M] = sum_{e=0..n_used-1} weights[t,e] * (W_down[ids[t,e]] * act_q8[t,e]) + (shared_out ? shared_out[t] : 0)
void launch_moe_q4_k_down_reduce(
    const BlockQ4_K * W_down, const BlockQ8_1 * act_q8,
    const int32_t * expert_ids, const float * expert_weights,
    const float * shared_out, float * out,
    int M, int K, int n_used, int T, hipStream_t stream,
    const float * shared_gate_logit = nullptr); // if set: shared_out[t] *= sigmoid(shared_gate_logit[t])

void launch_moe_q5_k_down_reduce(
    const BlockQ5_K * W_down, const BlockQ8_1 * act_q8,
    const int32_t * expert_ids, const float * expert_weights,
    const float * shared_out, float * out,
    int M, int K, int n_used, int T, hipStream_t stream);

// Expert-deduplicated MoE Gate+Up+SwiGLU for T=2..4 verify passes:
//   Groups (token, slot) pairs sharing the same expert ID on GPU so each unique expert's
//   IQ4_XS weights are read from VRAM ONCE across all tokens that selected it!
void launch_moe_iq4_xs_swiglu_q8_dedup(
    const BlockIQ4_XS * W_gate, const BlockIQ4_XS * W_up,
    const BlockQ8_1 * x, const int32_t * expert_ids,
    BlockQ8_1 * act_q8_out,
    int M, int K, int n_used, int T, hipStream_t stream);

// Expert-grouped MoE prefill (T > 4, up to T=256):
//   Groups all (tok, slot) pairs by expert_id on GPU so each active expert's IQ4_XS Gate+Up
//   and Q4_K Down weights are read from VRAM ONCE across all tokens routed to it (~8x BW cut!).
void launch_moe_prefill_grouped(
    const BlockIQ4_XS * W_gate, const BlockIQ4_XS * W_up, const BlockQ4_K * W_down,
    const BlockQ8_1 * x_q8, const int32_t * expert_ids, const float * expert_weights,
    const float * shared_out, BlockQ8_1 * act_q8_tmp, float * out,
    int32_t * d_exp_counts, int32_t * d_exp_offsets, int32_t * d_grouped_slots,
    int M_ff, int H, int n_expert, int n_used, int T, hipStream_t stream);

// Generic MoE pointer-table kernels for GPU-cached (non-resident) MoE layers:
//   exp_ptrs[slot] points directly to the expert's weights in VRAM cache OR pinned host memory!
void launch_moe_iq4_xs_swiglu_q8_ptrs(
    const BlockIQ4_XS * const * gate_ptrs, const BlockIQ4_XS * const * up_ptrs,
    const BlockQ8_1 * x, BlockQ8_1 * act_q8_out,
    int M, int K, int n_used, int T, hipStream_t stream);

void launch_moe_q4_k_down_reduce_ptrs(
    const BlockQ4_K * const * down_ptrs, const BlockQ8_1 * act_q8,
    const float * expert_weights, const float * shared_out, float * out,
    int M, int K, int n_used, int T, hipStream_t stream);

// ============================================================================
// Qwen4 Sequence Mixers: GDN (30 layers), QSA + Lightning Indexer (10+1), PLE (Layer 1)
// ============================================================================

enum class KvQuantType : int {
    Q8_0 = 0, // 272 bytes/head-token (256 dims) -> 3.4 GiB at 256K across 10 layers
    Q4_0 = 1, // 144 bytes/head-token (256 dims) -> 1.8 GiB at 256K across 10 layers
};

// GDN Step 1: Causal 4-tap depthwise Conv1D + SiLU + L2-norm(Q, K)
//   Optional conv_snaps: [3, 3, 8192] F32 (if non-null & T > 1, saves state after each token t=0..T-2!)
void launch_gdn_conv1d_silu_l2(
    const float * qkvz, float * conv_state, const float * conv_w,
    float * qkv_out, int T, float eps, hipStream_t stream,
    float * conv_snaps = nullptr);

// GDN Step 2: Fused DeltaNet recurrent step + RMSNorm + Sigmoid(Z) gate -> BlockQ8_1[T, 128]
//   Optional ssm_snaps: [3, 32, 128, 128] F32 (if non-null & T > 1, saves S after each token t=0..T-2!)
void launch_gdn_delta_step_norm_gate(
    const float * qkv_conv, const float * qkvz, const float * ba,
    const float * ssm_dt, const float * ssm_a, const float * ssm_norm,
    float * ssm_state, BlockQ8_1 * out_q8,
    int T, float eps, hipStream_t stream,
    float * ssm_snaps = nullptr);

// QSA Step 1: Split Q_full[T, 16*512] -> Q_rot[T, 16, 256] (RMSNorm+IMRoPE) & gate[T, 4096];
//             RMSNorm+IMRoPE on K[T, 2, 256]; quantize K & V into KV cache at pos[t] = pos0 + t!
//             If d_pos0 != nullptr, reads pos0 from GPU memory (100% hipGraph-capturable!).
//             rope_tab (optional, device [max_ctx][4] int32 = t, h, w, unused): M-RoPE position of every KV slot
//             (images); nullptr = the slot is the position (text only, as before).
void launch_qsa_qkv_prep_store(
    const float * q_full, const float * k_in, const float * v_in,
    const float * q_norm_w, const float * k_norm_w,
    float * q_rot_out, float * gate_out,
    void * k_cache, void * v_cache, KvQuantType kv_type,
    int pos0, int T, int max_ctx, float rope_base, float eps, hipStream_t stream,
    const int32_t * d_pos0 = nullptr, const int32_t * rope_tab = nullptr);

// QSA Step 2: Lightning Indexer (block-4 k-pool + top-512 block selection)
//   If d_pos0 != nullptr, reads pos0 from GPU memory & uses static max_ctx grid (hipGraph-capturable!).
//   rope_tab: as in launch_qsa_qkv_prep_store (a pooled key is rotated to its first member's position).
void launch_qsa_indexer_update_and_select(
    const float * k_raw_in, const float * q_in,
    const float * k_norm_w, const float * q_norm_w,
    uint16_t * k_raw_ring, uint16_t * k_pooled,
    float * scores_buf, int32_t * sel_blocks,
    int pos0, int T, int top_k_blocks, float rope_base, float eps, hipStream_t stream,
    const int32_t * d_pos0 = nullptr, int max_ctx_for_graph = 0, const int32_t * rope_tab = nullptr);

// QSA Step 3: TRUE SPARSE BLOCK-GATHER Flash Attention + Sigmoid(gate) -> BlockQ8_1[T, 128]!
void launch_qsa_sparse_flash_attn_gate_q8(
    const float * q_rot, const float * gate,
    const void * k_cache, const void * v_cache, KvQuantType kv_type,
    const int32_t * sel_blocks,
    BlockQ8_1 * out_q8,
    int pos0, int T, int max_ctx, int top_k_blocks, hipStream_t stream,
    const int32_t * d_pos0 = nullptr);

// Layer-1 PLE N-gram Injection (exact match to qwen4exp.cpp lines 1442-1514):
//   Optional conv_snaps: [3, 9, 8192] F32 (if non-null & T > 1, saves conv_hist after t=0..T-2!)
void launch_ple_inject(
    const float * key, const float * value,
    const float * norm_key_w, const float * norm_query_w, const float * norm_conv_w,
    const uint16_t * conv_w_f16,
    float * conv_hist, float * res_hc,
    int T, float eps, hipStream_t stream,
    float * conv_snaps = nullptr);

// Pre-allocate small internal scratch buffers before any hipGraph capture
void init_attn_gdn_scratch();

// Allocate the multi-block argmax scratch (call once before any hipGraph capture).
void init_argmax_scratch();
// Scratch for ticket-based kernels in kernels_quant.hip (called by init_argmax_scratch).
void init_quant_scratch();

// Argmax of T consecutive rows of length V (row stride V) -> out_ids[0..T) in ONE launch (T <= 8).
void launch_argmax_rows_f32(const float * logits, int V, int T, int32_t * out_ids, hipStream_t stream);

// Zero-copy upload of up to 4 segments: the kernel reads pinned host memory (device-visible pointers from
// hipHostGetDevicePointer) and writes device memory. Sizes must be multiples of 4 bytes.
void launch_copy_from_host(const void * const * src_dev, void * const * dst, const size_t * bytes, int n_seg,
                           hipStream_t stream);

// Profiling: one thread writes the GPU wall clock (hipDeviceAttributeWallClockRate, 100 MHz) to *slot.
void launch_timestamp(uint64_t * slot, hipStream_t stream);

// Embedding rows: dst[t, 0..H) = dequant(table row ids[t]) for t < T (ids in device memory, hipGraph-safe).
void launch_get_rows_q5_k(const BlockQ5_K * table, const int32_t * ids, float * dst, int H, int T,
                          hipStream_t stream);

// Fast Argmax on GPU logits [V] -> int32_t token ID (1 WG, ~2 us for V=32K, ~12 us for V=248K!)
void launch_argmax_f32(
    const float * logits, int32_t * out_id, float * out_val, int V, hipStream_t stream);

// Argmax over [V] where columns >= map_base are remapped: result j >= map_base -> id_map[j - map_base]
// (draft head with extra rows gathered from output.weight; hipGraph-safe, the map lives in device memory).
void launch_argmax_mapped_f32(
    const float * logits, int32_t * out_id, int V, const int32_t * id_map, int map_base, hipStream_t stream);

// dst row r = src row ids[r] (row_bytes a multiple of 4; ids in device memory).
void launch_gather_rows(const void * src, void * dst, const int32_t * ids, int n_rows, size_t row_bytes,
                        hipStream_t stream);

struct LogitCandidate {
    int32_t id;
    float   logit;
};

// Fast GPU logit candidate filter for stochastic sampling (top-k/top-p/min-p/penalties):
//   Finds max logit for each of T rows, then collects all (id, logit) within `margin` of max
//   into `out_cands[t * max_cands + ...]` and exact count (possibly > max_cands on overflow) into `out_counts[t]`.
void launch_logit_candidates_f32(
    const float * logits, int V, int T, float margin, int max_cands,
    int32_t * out_argmax, float * out_max_val,
    LogitCandidate * out_cands, uint32_t * out_counts, hipStream_t stream);

// PLE n-gram gather on the GPU (bit-identical to the host gather): reads IQ4_NL rows (head_dim 128 = 72 bytes)
// of the pinned host table via its device pointer. hist[0] / hist[1] = tokens at pos0-2 / pos0-1 (-1 = none).
struct PleGatherArgs {
    const uint8_t * table;
    const int32_t * tokens;     // [T] device
    const int32_t * hist;       // [2] device
    float * out;                // [T, out_stride]
    int out_stride;
    int n_gram;
    int per_gram;
    int64_t eos;
    uint64_t mult[4];
    uint32_t head_vocab[16];
    uint32_t head_off[16];
};
void launch_ple_gather(const PleGatherArgs & a, int n_heads, int T, hipStream_t stream);

// One thread writes `value` to a pinned host word (device pointer) after all earlier work of the stream.
void launch_signal_host(uint32_t * flag_dev, uint32_t value, hipStream_t stream);

// Zero-copy download of T rows of candidates (counts + first min(count, max_cands) entries) into pinned host
// memory given by device-visible pointers; the host reads them after the next stream sync.
void launch_cands_to_host(const LogitCandidate * cands, const uint32_t * cnts, LogitCandidate * h_cands_dev,
                          uint32_t * h_cnts_dev, int T, int max_cands, hipStream_t stream);

} // namespace qwen4
