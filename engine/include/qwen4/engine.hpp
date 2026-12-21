#pragma once

#include "qwen4/gguf.hpp"
#include "qwen4/hip_check.hpp"
#include "qwen4/kernels.hpp"
#include "qwen4/vram_guard.hpp"

#include <hip/hip_runtime.h>
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace qwen4 {

struct EngineOptions {
    int         max_ctx          = 65536;
    KvQuantType kv_type          = KvQuantType::Q4_0;
    bool        enable_mtp       = true;
    bool        use_ic_draft_head= true;  // 32K Infinity-Cache draft LM head (50 us!)
    int         draft_vocab_size = 32768;
    // Prompt-aware draft vocabulary: up to this many token ids >= draft_vocab_size that occur in the prompt are added
    // to the draft head per request (rows gathered from output.weight; 0 = off). Only affects which drafts are
    // proposed - the verify pass keeps the output exact.
    int         draft_extra      = 1024;
    size_t      vram_margin_mib  = 1792;  // Keep >= 1.75 GiB free for GNOME Wayland
    int         force_resident_moe = -1;  // -1 = auto from VramGuard; >=0 = override
    // Image input (vision): allocates the M-RoPE position table ([max_ctx] x 16 bytes VRAM) that image tokens need.
    // Without it generate_stream() rejects prompts with images; text-only results are identical either way.
    bool        enable_images    = false;
};

// One image of a prompt. Its tokens are a run of nx * ny image placeholder tokens (<|image_pad|>, the GGUF's
// qwen4exp.ple.image_token_id) in the prompt, normally between <|vision_start|> and <|vision_end|>; the i-th run of
// placeholders belongs to images[i]. The embeddings come from the vision encoder (llama.cpp mtmd, qwen3vl merger).
struct PromptImage {
    uint64_t hash = 0;          // identity (KV reuse compares it: the placeholder tokens of all images are equal)
    int      nx   = 0;          // grid of merged patches: columns
    int      ny   = 0;          //                         rows (token i = row i / nx, column i % nx)
    // Fills nx * ny * n_embd floats (one row per token, row-major). Only called if the image has to be prefilled
    // (not for images that are already in the KV cache). Throws on failure.
    std::function<void(std::vector<float> &)> embed;
};

struct EngineStats {
    int    n_resident_moe_layers = 0;
    int    n_cached_moe_layers   = 0;
    int    moe_cache_slots       = 0;
    size_t vram_allocated_mib    = 0;
    size_t sysfs_vram_used_mib   = 0;
    uint64_t moe_cache_hits      = 0;
    uint64_t moe_cache_misses    = 0;
};

struct ProfileBreakdown {
    double resident_ms   = 0.0;
    double cached_ms     = 0.0;
    double head_ms       = 0.0;
    double cpu_gather_ms = 0.0;
    double mtp_draft_ms  = 0.0;
    double rollback_ms   = 0.0;
    uint64_t trunk_calls = 0;
    uint64_t mtp_calls   = 0;
};

struct MtpStats {
    uint64_t total_tokens      = 0;
    uint64_t draft_proposed    = 0;
    uint64_t draft_accepted    = 0;
    uint64_t verify_calls      = 0;
    uint64_t acc_by_slot[4]    = {};
    uint64_t draft_extra_proposed = 0; // drafts taken from the prompt-aware extra rows (ids >= draft vocab)
    uint64_t draft_extra_accepted = 0;
    double   decode_ms         = 0.0;
};

struct SamplingParams {
    float    temp             = 1.0f;  // <= 0.0f = exact greedy
    float    top_p            = 0.95f;
    int      top_k            = 20;
    float    min_p            = 0.0f;
    float    presence_penalty = 0.0f;
    float    repeat_penalty   = 1.0f;
    uint64_t seed             = 0;     // 0 = random_device
};

struct GenerateResult {
    std::vector<int32_t> tokens;
    int         n_prompt_total   = 0;
    int         n_prompt_reused  = 0;
    int         n_cached_before  = 0;  // tokens held in KV/state before this request (prompt + generated of the last one)
    int         n_prompt_common  = 0;  // longest common prefix of the prompt with that history (what a rewindable cache could reuse)
    int         n_gen            = 0;
    double      prefill_ms       = 0.0;
    double      decode_ms        = 0.0;
    int         n_images         = 0;    // images in the prompt
    int         n_images_encoded = 0;    // ... of them run through the vision encoder (the others were in the KV cache)
    double      image_ms         = 0.0;  // vision encoder time (not in prefill_ms)
    MtpStats    mtp;
    std::string finish_reason    = "stop"; // "stop" | "length"
};

// Complete bespoke C++20/HIP RDNA3 (gfx1100) inference engine for Qwen4-35B-A3B.
class Qwen4Engine {
public:
    Qwen4Engine() = default;
    ~Qwen4Engine();

    Qwen4Engine(const Qwen4Engine &) = delete;
    Qwen4Engine & operator=(const Qwen4Engine &) = delete;

    void load(const std::string & first_shard_path, const EngineOptions & opts = {});
    void reset_kv_and_state();

    // Advance trunk by T tokens (1 <= T <= kPrefillT) starting at current pos_.
    // If compute_logits is true, computes full 248,320 logits into d_logits_.
    // If logits_last_only is true (or T > kMaxT), computes ONLY token (T-1)'s logits into d_logits_[0].
    // Advances pos_ by T and appends tokens to token_history_.
    // d_tokens (optional, T <= kMaxT, needs the GPU token table and GPU PLE): the same tokens in device memory;
    // embeddings and PLE rows are then gathered on the GPU and the call does not wait for the GPU. `tokens` may
    // hold placeholders in that case (they only go to token_history_, which the caller fixes up).
    // emb_rows (optional, host, T entries): a non-null entry replaces token t's token_embd row (image embeddings);
    // the token id (the image placeholder) still feeds the PLE n-gram hash and token_history_.
    void forward_trunk(const int32_t * tokens, int T, bool compute_logits = true, bool logits_last_only = false,
                       const int32_t * d_tokens = nullptr, const float * const * emb_rows = nullptr);

    // Prefill an arbitrary-length prompt in fast batched chunks up to kPrefillT=256 (computes logits for final token into row 0).
    void prefill(const std::vector<int32_t> & prompt_tokens);

    // Copy logits for token index `tok_idx` (0..T-1) of the last forward_trunk() call to host.
    void get_logits(std::vector<float> & out, int tok_idx = 0) const;

    // Argmax over last forward_trunk()'s logits for token index `tok_idx` (0..T-1).
    int32_t argmax_trunk(int tok_idx = 0);

    // Generate `n_tokens` greedily without MTP (T=1 baseline).
    std::vector<int32_t> generate_greedy_t1(int32_t first_token, int n_tokens, double & out_ms);

    // Generate `n_tokens` greedily with NextN MTP speculative decoding (n_draft = 1..3).
    // 100% lossless exact greedy equivalence to T=1!
    std::vector<int32_t> generate_greedy_mtp(int32_t first_token, int n_tokens, int n_draft, MtpStats & out_stats);

    // Full streaming generation with multi-turn prefix KV reuse, greedy or lossless stochastic MTP sampling,
    // stop-token checking, and cancellation. `on_token(tok)` returns false to stop generation early (e.g. stop string or disconnect).
    // images: one entry per run of image placeholder tokens in prompt_tokens (see PromptImage); needs
    // EngineOptions::enable_images.
    GenerateResult generate_stream(
        const std::vector<int32_t> & prompt_tokens,
        int max_tokens,
        int n_draft,
        const SamplingParams & sp,
        const std::vector<int32_t> & stop_tokens,
        const std::function<bool(int32_t)> & on_token,
        const std::atomic<bool> * cancel_flag = nullptr,
        const std::vector<PromptImage> * images = nullptr);

    // Image placeholder token (<|image_pad|>) of the model, -1 if the GGUF has none.
    int32_t image_token_id() const { return image_token_id_; }
    bool images_enabled() const { return d_rope_tab_.ptr != nullptr; }

    // Enable/disable hipGraph capture for the resident trunk layers (T=1..4)
    void set_use_hip_graph(bool enable);
    bool use_hip_graph() const { return use_hip_graph_; }

    // Set artificial starting position (for 256K long-context synthetic KV benchmarking!)
    void set_synthetic_context_len(int ctx_len);

    int pos() const { return pos_; }
    // Tokens behind the KV cache (prompt + generated); only valid as a cache if pos() == token_history().size().
    const std::vector<int32_t> & token_history() const { return token_history_; }
    const ModelConfig & config() const { return gguf_.config(); }
    const EngineStats & stats() const { return stats_; }
    void set_profile(bool enable) { profile_enabled_ = enable; prof_ = {}; }
    const ProfileBreakdown & profile() const { return prof_; }

    // Per-kernel GPU timing (also enabled by env QWEN4_KPROF=1 at load): forces eager dispatch (no hipGraph),
    // records a hipEvent after every kernel launch and accumulates GPU time per (phase, kernel tag).
    // Eager dispatch adds host launch gaps, so absolute step times are higher than with hipGraph; use it for the split.
    void set_kernel_profile(bool enable);
    bool kernel_profile() const { return kp_.on; }
    void reset_kernel_profile();
    void print_kernel_profile() const;

private:
    struct LayerWeights {
        bool is_recurrent = true;
        bool is_ple       = false;
        bool moe_resident = false; // true = GPU VRAM, false = pinned RAM + LRU cache

        // Hyper-Connections
        DeviceBuffer hc_attn_norm;        // F32 [8192]
        DeviceBuffer hc_attn_down_inject; // Q8_0 (trunk) or Q5_K (blk.40) [8192, 260]
        DeviceBuffer hc_attn_up;          // Q6_K (trunk) or Q5_K (blk.40) [256, 8192]
        GgmlType     hc_down_type = GgmlType::Q8_0;
        GgmlType     hc_up_type   = GgmlType::Q6_K;

        DeviceBuffer hc_ffn_norm;         // F32 [8192]
        DeviceBuffer hc_ffn_down_inject;
        DeviceBuffer hc_ffn_up;

        // GDN (30 layers)
        DeviceBuffer attn_qkv_gate;       // Q5_K [2048, 12288]
        DeviceBuffer ssm_conv1d;          // F32 [4, 8192]
        DeviceBuffer ssm_dt;              // F32 [32]
        DeviceBuffer ssm_a;               // F32 [32]
        DeviceBuffer ssm_beta_alpha;      // Q8_0 [2048, 64]
        DeviceBuffer ssm_norm;            // F32 [128]
        DeviceBuffer ssm_out;             // Q8_0 [4096, 2048]

        // QSA (10 trunk + blk.40)
        DeviceBuffer attn_q;              // Q8_0 / Q5_K [2048, 8192]
        DeviceBuffer attn_k;              // Q8_0 / Q5_K [2048, 512]
        DeviceBuffer attn_v;              // Q8_0 / Q5_K [2048, 512]
        DeviceBuffer attn_output;         // Q8_0 / Q5_K [4096, 2048]
        GgmlType     attn_type = GgmlType::Q8_0;
        DeviceBuffer attn_q_norm;         // F32 [256]
        DeviceBuffer attn_k_norm;         // F32 [256]
        DeviceBuffer idx_q_proj;          // BF16 [2048, 512]
        DeviceBuffer idx_k_proj;          // BF16 [2048, 128]
        DeviceBuffer idx_q_norm;          // F32 [128]
        DeviceBuffer idx_k_norm;          // F32 [128]

        // Layer-1 PLE
        DeviceBuffer ple_key;             // BF16 [2048, 8192]
        DeviceBuffer ple_value;           // BF16 [2048, 2048]
        DeviceBuffer ple_norm_key;        // F32 [8192]
        DeviceBuffer ple_norm_query;      // F32 [8192]
        DeviceBuffer ple_norm_conv;       // F32 [8192]
        DeviceBuffer ple_conv1d;          // F16 [4, 8192]

        // MoE Router + Shared Expert
        DeviceBuffer ffn_gate_inp;        // F32 [2048, 256]
        DeviceBuffer ffn_gate_inp_shexp;  // F32 [2048]
        DeviceBuffer ffn_gate_shexp;      // Q8_0 / Q5_K [2048, 512]
        DeviceBuffer ffn_up_shexp;        // Q8_0 / Q5_K [2048, 512]
        DeviceBuffer ffn_down_shexp;      // Q8_0 / Q5_K [512, 2048]
        GgmlType     shexp_type = GgmlType::Q8_0;

        // MoE Experts: EITHER GPU resident OR pinned host backing
        DeviceBuffer ffn_gate_exps_gpu;
        DeviceBuffer ffn_up_exps_gpu;
        DeviceBuffer ffn_down_exps_gpu;
        PinnedBuffer ffn_gate_exps_host;
        PinnedBuffer ffn_up_exps_host;
        PinnedBuffer ffn_down_exps_host;
        GgmlType     moe_gate_type = GgmlType::IQ4_XS;
        GgmlType     moe_down_type = GgmlType::Q4_K;
    };

    struct MtpExtraWeights {
        DeviceBuffer enorm;        // F32 [2048]
        DeviceBuffer hnorm;        // F32 [8192]
        DeviceBuffer eh_proj;      // Q5_K [4096, 2048]
        DeviceBuffer hc_head_norm; // F32 [8192]
        DeviceBuffer hc_head_down; // Q5_K [8192, 256]
        DeviceBuffer hc_head_up;   // Q5_K [256, 8192]
    };

    struct GdnState {
        DeviceBuffer conv_state; // [3, 8192] F32
        DeviceBuffer ssm_state;  // [32, 128, 128] F32
        DeviceBuffer conv_snaps; // [3, 3, 8192] F32 (for zero-replay T=2..4 MTP rollback!)
        DeviceBuffer ssm_snaps;  // [3, 32, 128, 128] F32
    };

    struct QsaCache {
        DeviceBuffer k_cache;    // [2, max_ctx, 8 blocks] Q4_0 or Q8_0
        DeviceBuffer v_cache;    // [2, max_ctx, 8 blocks] Q4_0 or Q8_0
        DeviceBuffer k_raw_ring; // [16, 128] FP16
        DeviceBuffer k_pooled;   // [max_ctx/4, 128] FP16
    };

    // GPU MoE LRU Cache for non-resident layers
    struct MoeLruCache {
        int n_slots = 0;
        size_t gate_exp_bytes = 0;
        size_t up_exp_bytes   = 0;
        size_t down_exp_bytes = 0;

        DeviceBuffer d_gate_pool;
        DeviceBuffer d_up_pool;
        DeviceBuffer d_down_pool;

        // Per-slot owner: (layer, expert) or (-1, -1)
        std::vector<int16_t> slot_layer;
        std::vector<int16_t> slot_expert;
        std::vector<uint64_t> slot_stamp;
        uint64_t clock_tick = 1;

        // Direct lookup: layer [0..39] x expert [0..255] -> slot index or -1
        int32_t lookup[40][256];

        void init(int slots);
        void reset();
        void invalidate_range(int start_slot, int count);
        int  find_or_evict(int layer, int expert, bool & was_hit);
    };

    // Internal helpers
    void upload_tensor(const std::string & name, DeviceBuffer & dst, GgmlType * out_type = nullptr);
    void load_tensor_pinned(const std::string & name, PinnedBuffer & dst);
    void gather_token_embd_cpu(const int32_t * tokens, int T, float * dst);
    void gather_ple_embd_cpu(const int32_t * tokens, int T, int pos0, float * dst);

    void run_hc_mix(
        const float * d_res_hc,
        const DeviceBuffer & w_norm, const DeviceBuffer & w_down, GgmlType down_type,
        const DeviceBuffer & w_up, GgmlType up_type,
        bool has_inject, int T, bool norm_done = false);
    // Fused HC mixer (hc_fused_ok): consumes the pending post-combine, writes d_hc_fin_[fin_idx] + d_cur_f32_/q8_.
    void run_hc_mix_fused(const DeviceBuffer & w_norm, const DeviceBuffer & w_down, const DeviceBuffer & w_up,
                          int T, int fin_idx);
    void hc_flush_pending(int T);
    // attn_norm_done: the previous layer already produced this layer's attention pre-mix norm (fused post-combine).
    // next_attn_norm: fuse this layer's final post-combine with the next layer's attention pre-mix norm.
    void run_layer(int il, int pos0, int T, bool is_mtp_layer = false,
                   const int32_t * d_pos0 = nullptr, bool save_snaps = false,
                   bool attn_norm_done = false, const DeviceBuffer * next_attn_norm = nullptr);
    void run_layer_pre_router(int il, int pos0, int T, const int32_t * d_pos0, bool save_snaps,
                              bool copy_router_d2h = true, bool attn_norm_done = false);
    // Resident-layer loop helper: next layer's attention norm if the fused post-combine can produce it.
    const DeviceBuffer * fused_next_attn_norm(int il, int n_res) const {
        return (fuse_ && il + 1 < n_res && !layers_[il + 1].is_ple) ? &layers_[il + 1].hc_attn_norm : nullptr;
    }
    void run_layer_shexp(int il, int T);
    void run_layer_post_moe(int il, int T);
    void run_cached_moe_dma(int il, int T);
    void run_cached_moe(int il, int T, bool router_already_copied = false);
    void prefetch_moe_layer_async(int il, int buf_idx);
    void prefill_mtp_chunk(int pos0, int chunk);
    // token >= 0: host token id; token < 0: chained (GPU table only) = previous step's argmax in d_mtp_tok_.
    // sync_result = false: don't wait for / return the argmax (stochastic drafts sample on the host anyway).
    int32_t run_mtp_draft_step(int32_t token, const float * d_h_in, int pos_mtp, float * d_h_out,
                               bool compute_logits = true, bool sync_result = true, int32_t * d_tok_copy = nullptr);
    // Greedy draft chain of k tokens starting from d_h_mtp_a_ (one host sync for the whole chain with the GPU table).
    void run_mtp_draft_chain_greedy(int32_t first_token, int k, int pos_mtp0, int32_t * out_tokens);
    // Same chain without any host sync: d_verify_tok_[0] = first_token, d_verify_tok_[1..k] = the drafts.
    void run_mtp_draft_chain_dev(int32_t first_token, int k, int pos_mtp0);
    bool gpu_decode_inputs() const { return gpu_ple_ && gpu_tok_embd_ && zero_copy_upload_ && use_hip_graph_ && !kp_.on; }
    void restore_recurrent_snapshot(int snap_idx);
    void invalidate_graphs();

    GgufModelFile gguf_;
    EngineOptions opts_;
    EngineStats   stats_;
    hipStream_t   stream_     = nullptr;
    hipStream_t   dma_stream_ = nullptr;
    hipEvent_t    ev_router_  = nullptr;
    hipEvent_t    ev_dma_     = nullptr;
    hipEvent_t    ev_prefill_start_  = nullptr;
    hipEvent_t    ev_prefill_dma_[2] = {};
    hipEvent_t    ev_prefill_use_[2] = {};

    // Host pointers for embeddings (zero VRAM cost!). By default they point into RAM copies (host_embd_ram_);
    // QWEN4_HOST_EMBD=mmap keeps the old behaviour of pointing into the mmap'd GGUF (page faults on the model drive).
    const BlockQ5_K   * h_tok_embd_   = nullptr;
    const BlockIQ4_NL * h_ple_embd_   = nullptr;
    std::vector<std::unique_ptr<uint8_t[]>> host_embd_ram_;

    // Global head weights
    DeviceBuffer d_out_hc_norm_; // F32 [8192]
    DeviceBuffer d_out_hc_down_; // Q8_0 [8192, 256]
    DeviceBuffer d_out_hc_up_;   // Q8_0 [256, 8192]
    DeviceBuffer d_output_w_;    // Q6_K [2048, 248320]
    // IC draft head = the first draft_vocab_size rows of output.weight (a contiguous prefix: aliased, no copy).
    const BlockQ6_K * draft_head_w_ = nullptr;
    // Prompt-aware extra draft rows: [n_draft_extra_] Q6_K rows gathered from output.weight + their token ids.
    int          n_draft_extra_ = 0;
    DeviceBuffer d_draft_extra_w_;
    DeviceBuffer d_draft_extra_ids_;
    PinnedBuffer h_draft_extra_ids_pin_;
    std::vector<int32_t>  draft_extra_ids_;          // current ids on the device (host copy)
    std::vector<uint32_t> draft_extra_cnt_, draft_extra_last_; // per-token scratch for update_draft_extra
    bool         draft_extra_recent_ = false;        // QWEN4_DRAFT_EXTRA_POLICY=recent: most recent instead of most frequent
    void update_draft_extra(const std::vector<int32_t> & prompt_tokens);
    // GPU copy of token_embd (Q5_K, 333 MiB) for the MTP draft chain (QWEN4_GPU_TOKEMBD=0 disables it)
    DeviceBuffer d_tok_embd_;
    DeviceBuffer d_mtp_tok_;     // [1] int32_t: draft input token / draft argmax output (chained)
    PinnedBuffer h_mtp_tok_pin_; // [16] H2D ring + [16] draft results
    bool         gpu_tok_embd_ = false;
    uint32_t     mtp_tok_ring_ = 0;
    // GPU PLE gather (QWEN4_GPU_PLE=0: host gather): the host PLE table pinned in place (hipHostRegister) and read
    // by the GPU through its device pointer; with the GPU token table the trunk's inputs need no host round trip.
    bool          gpu_ple_ = false;
    void        * ple_registered_ = nullptr;
    size_t        ple_registered_bytes_ = 0;
    PleGatherArgs ple_args_{};
    DeviceBuffer  d_verify_tok_;  // [kMaxT] int32 trunk input tokens on the device
    DeviceBuffer  d_ple_hist_;    // [2] int32 tokens at pos0-2, pos0-1 (-1 = none)
    uint32_t      small_ring_ = 0;
    bool          check_dev_cycle_ = false;   // QWEN4_CHECK_DEVCYCLE=1: compare the GPU PLE input of every verify
    uint64_t      dev_check_rows_ = 0, dev_check_bad_ = 0;

    std::vector<LayerWeights> layers_; // 40 trunk + 1 optional blk.40 MTP
    MtpExtraWeights           mtp_w_;

    // Persistent States & Caches
    std::vector<GdnState> gdn_states_;      // indexed by layer 0..39 (non-empty for GDN)
    std::vector<QsaCache> qsa_caches_;      // indexed by layer 0..40 (non-empty for QSA)
    DeviceBuffer          d_ple_conv_hist_; // [9, 8192] F32
    DeviceBuffer          d_ple_conv_snaps_;// [3, 9, 8192] F32
    DeviceBuffer          d_pos0_;          // [1] int32_t (for hipGraph dynamic pos0!)
    DeviceBuffer          d_pos0_mtp_;      // [1] int32_t (for blk.40 MTP hipGraph!)
    DeviceBuffer          d_prefill_h_prev_;// [8192] F32 (cross-chunk carryover for MTP prefill!)

    // Captured hipGraphs for all resident trunk layers blk.0..n_res-1 (indexed by T=1..4)
    hipGraphExec_t        resident_graphs_[5] = {};
    bool                  resident_graph_ready_[5] = {};
    // Captured hipGraphs for cached trunk layers blk.n_res..39 (pre-router, shexp, post-MoE)
    hipGraphExec_t        cached_pre_graphs_[40][5]   = {};
    hipGraphExec_t        cached_shexp_graphs_[40][5] = {};
    hipGraphExec_t        cached_post_graphs_[40][5]  = {};
    bool                  cached_graph_ready_[40][5]  = {};
    // Captured hipGraphs for blk.40 MTP draft steps (0: A->B, 1: B->A)
    hipGraphExec_t        mtp_graphs_[2] = {};
    bool                  mtp_graph_ready_[2] = {};

    MoeLruCache moe_cache_;

    // Scratch Activation Buffers (sized for kPrefillT=512 with zero-overhead aliasing, 100% hipGraph-safe!)
    static constexpr int kMaxT = 4;
    static constexpr int kPrefillT = 512;
    static constexpr int kIdxBatch = 64;
    static constexpr int kBulkMoeThreshold = 64; // T >= 64 uses 2-layer double-buffered PCIe DMA + grouped MoE
    static constexpr int kCachedPtrStride  = kBulkMoeThreshold * 8; // 512 slots for T < 64 LRU cache path

    PinnedBuffer h_emb_pin_;       // [kPrefillT, 2048] F32
    PinnedBuffer h_ple_pin_;       // [kPrefillT, 2048] F32
    PinnedBuffer h_router_ids_pin_;// [kCachedPtrStride] int32_t
    PinnedBuffer h_exp_ptrs_pin_;  // 3 * [kCachedPtrStride] void*
    PinnedBuffer h_argmax_pin_;    // [kMaxT] int32_t
    PinnedBuffer h_small_pin_;     // [16] int32_t: pos0 staging for the zero-copy upload

    // Zero-copy uploads (QWEN4_ZERO_COPY=0 falls back to hipMemcpyAsync H2D)
    bool zero_copy_upload_ = true;
    bool spec_argmax_ = true;      // stochastic MTP: argmax drafts + sample-and-compare (QWEN4_SPEC_SAMPLE=draft: old)
    bool cands_zero_copy_ = true;  // logit candidates -> host by one zero-copy kernel + one sync (QWEN4_CANDS_ZC=0: old)
    // Decode-loop waits: a kernel writes a sequence number into pinned memory and the host spins on it
    // QWEN4_SPIN_WAIT=1 (opt-in: measured no faster than hipStreamSynchronize on 2026-12-09, burns a core).
    bool spin_wait_ = false;
    // Windows HIP holds launches back until a sync / query: flush (hipStreamQuery) right after the decode loop's
    // first launches so the GPU starts while the host still submits. QWEN4_EAGER_FLUSH bitmask, default 0:
    // 1 = after the draft chain, 2 = after the trunk graph launch (2 measured slower: split submissions).
    int eager_flush_ = 0;
    void flush_stream(int point) { if (eager_flush_ & point) (void)hipStreamQuery(stream_); }
    PinnedBuffer h_flag_pin_;      // [16] uint32: spin-wait flag
    uint32_t flag_seq_ = 0;
    void wait_stream();
    std::map<const void *, void *> host_dev_ptrs_;
    const void * dev_ptr(const PinnedBuffer & b) {
        auto it = host_dev_ptrs_.find(b.ptr);
        if (it != host_dev_ptrs_.end()) return it->second;
        void * d = nullptr;
        HIP_CHECK(hipHostGetDevicePointer(&d, b.ptr, 0));
        host_dev_ptrs_[b.ptr] = d;
        return d;
    }

    // Shared scratch pools for mutually-exclusive large [kPrefillT, 8192/12288] intermediates (saves 96 MiB!)
    DeviceBuffer d_pool_a_;        // [kPrefillT, 12288] F32 -> qkvz / q_full / ple_key / hc_gate / mtp_h_in
    DeviceBuffer d_pool_b_;        // [kPrefillT, 8192]  F32 -> qkv_conv / (q_rot + q_gate) / mtp_hnorm

    DeviceBuffer d_emb_;           // [kPrefillT, 2048] F32
    DeviceBuffer d_ple_emb_;       // [kPrefillT, 2048] F32
    DeviceBuffer d_res_hc_;        // [kPrefillT, 8192] F32
    DeviceBuffer d_h_nextn_;       // [kPrefillT, 8192] F32 (trunk residual before final head)
    DeviceBuffer d_h_mtp_a_;       // [8192] F32
    DeviceBuffer d_h_mtp_b_;       // [8192] F32
    DeviceBuffer d_mtp_enorm_;     // [kPrefillT, 2048] F32
    DeviceBuffer d_mtp_eh_q8_;     // [kPrefillT * 4 * 128] BlockQ8_1

    DeviceBuffer d_hc_xn_f32_;     // [kPrefillT, 8192] F32
    DeviceBuffer d_hc_xn_q8_;      // [kPrefillT, 256] BlockQ8_1
    DeviceBuffer d_hc_lo_inj_;     // [kPrefillT, 260] F32
    DeviceBuffer d_hc_lo_q8_;      // [kPrefillT, 8] BlockQ8_1 (for Q8_0 / Q5_K hc_up!)
    DeviceBuffer d_hc_fin_[2];     // [kMaxT, 264] F32 fused HC mixer output (attn = 0, ffn = 1: ping-pong)
    // Inject logits of the most recent HC mixer (old path: d_hc_lo_inj_ stride 260, fused path: d_hc_fin_ stride 264).
    const float * hc_inj_ = nullptr;
    int hc_inj_stride_ = 260;
    // Fused path: post-combine res += branch_out * 2 sigmoid(inject) not applied yet (inject in this fin buffer);
    // the next fused mixer applies it, every other consumer of d_res_hc_ must call hc_flush_pending() first.
    const float * hc_pend_fin_ = nullptr;
    DeviceBuffer d_cur_f32_;       // [kPrefillT, 2048] F32
    DeviceBuffer d_cur_q8_;        // [kPrefillT, 64] BlockQ8_1
    DeviceBuffer d_branch_out_;    // [kPrefillT, 2048] F32

    // GDN / QSA / PLE scratch (big tensors alias d_pool_a_ & d_pool_b_!)
    DeviceBuffer d_ba_;            // [kPrefillT, 64] F32
    DeviceBuffer d_attn_out_q8_;   // [kPrefillT, 128] BlockQ8_1 (4096 floats)

    DeviceBuffer d_k_in_;          // [kPrefillT, 512] F32
    DeviceBuffer d_v_in_;          // [kPrefillT, 512] F32
    DeviceBuffer d_idx_q_;         // [kPrefillT, 512] F32
    DeviceBuffer d_idx_k_;         // [kPrefillT, 128] F32
    DeviceBuffer d_idx_scores_;    // [kIdxBatch, max_ctx/4 + 64] uint16_t FP16
    DeviceBuffer d_idx_sel_;       // [kPrefillT, 512] int32_t

    DeviceBuffer d_ple_val_;       // [kPrefillT, 2048] F32

    // Aliased view helpers (fixed addresses -> 100% hipGraph-safe!)
    float * ptr_qkvz()      { return d_pool_a_.as<float>(); }
    float * ptr_q_full()    { return d_pool_a_.as<float>(); }
    float * ptr_ple_key()   { return d_pool_a_.as<float>(); }
    float * ptr_hc_gate()   { return d_pool_a_.as<float>(); }
    float * ptr_mtp_h_in()  { return d_pool_a_.as<float>(); }
    float * ptr_qkv_conv()  { return d_pool_b_.as<float>(); }
    float * ptr_q_rot()     { return d_pool_b_.as<float>(); }
    float * ptr_q_gate()    { return d_pool_b_.as<float>() + (size_t)kPrefillT * 4096; }
    float * ptr_mtp_hnorm() { return d_pool_b_.as<float>(); }

    // MoE scratch
    DeviceBuffer d_router_logits_; // [kPrefillT, 256] F32
    DeviceBuffer d_router_ids_;    // [kPrefillT, 8] int32_t
    DeviceBuffer d_router_ews_;    // [kPrefillT, 8] F32
    DeviceBuffer d_shexp_gate_;    // [kPrefillT] F32 shared-expert gate logit (fused router)

    // Kernel fusions (QWEN4_FUSE=0 disables): post-combine + next norm, router logits + top-8 (+ shexp gate logit),
    // shexp gate applied inside the MoE down kernel.
    bool fuse_ = true;          // post-combine + norm   (QWEN4_FUSE bit 1)
    bool fuse_router_ = true;   // router logits + top-8 (QWEN4_FUSE bit 2)
    bool fuse_gate_ = true;     // shexp gate in MoE down (QWEN4_FUSE bit 4, needs bit 2)
    bool moe_dedup_ = false;    // QWEN4_MOE_DEDUP=1: expert-dedup gate/up kernel for T=2..4 (old default)
    bool fuse_hc_ = true;       // 2-kernel HC mixer for T <= 4 (QWEN4_FUSE bit 8)
    int  hc_fuse_tmax_ = kMaxT; // QWEN4_HC_TMAX: largest T that uses the fused HC mixer (diagnostics)
    bool hc_defer_ = true;      // QWEN4_HC_DEFER=0: apply post-combines at once instead of in the next mixer
    bool hc_fused_ok(const LayerWeights & L, int T) const {
        return fuse_hc_ && T <= hc_fuse_tmax_ &&
               L.hc_down_type == GgmlType::Q8_0 && L.hc_up_type == GgmlType::Q6_K;
    }
    bool shexp_gate_fused(const LayerWeights & L, int T) const {
        return fuse_router_ && fuse_gate_ && L.moe_resident && L.moe_gate_type == GgmlType::IQ4_XS && T <= 4;
    }
    DeviceBuffer d_shexp_mid_f32_; // [kMaxT, 512] F32
    DeviceBuffer d_shexp_mid_q8_;  // [kPrefillT, 16] BlockQ8_1
    DeviceBuffer d_shexp_out_;     // [kPrefillT, 2048] F32
    DeviceBuffer d_moe_act_q8_;    // [kPrefillT * 8, 16] BlockQ8_1
    DeviceBuffer d_exp_ptrs_;      // 3 * [kCachedPtrStride] void*
    DeviceBuffer d_exp_counts_;    // [256] int32_t (GPU MoE prefill grouping)
    DeviceBuffer d_exp_offsets_;   // [256] int32_t
    DeviceBuffer d_grouped_slots_; // [kPrefillT * 8] int32_t

    // Output logits, argmax & stochastic candidate filter buffers
    static constexpr int kMaxCands = 4096;
    DeviceBuffer d_logits_;        // [kMaxT, 248320] F32
    DeviceBuffer d_argmax_id_;     // [kMaxT] int32_t
    DeviceBuffer d_max_val_;       // [kMaxT] float
    DeviceBuffer d_cands_;         // [kMaxT, kMaxCands] LogitCandidate
    DeviceBuffer d_cand_cnts_;     // [kMaxT] uint32_t
    PinnedBuffer h_max_val_pin_;   // [kMaxT] float
    PinnedBuffer h_cands_pin_;     // [kMaxT, kMaxCands] LogitCandidate
    PinnedBuffer h_cand_cnts_pin_; // [kMaxT] uint32_t

    // Helper: prefill a slice of tokens starting at current pos_ (emb_rows: see forward_trunk, N entries)
    void prefill_range(const int32_t * tokens, int N, const float * const * emb_rows = nullptr);

    // Sequence state
    int pos_ = 0;
    int mtp_pos_ = 0;
    std::vector<int32_t> token_history_;

    // Images (EngineOptions::enable_images). M-RoPE position of every KV slot on the device ([max_ctx] int4 =
    // t, h, w, 0; read by the RoPE kernels by slot). Text tokens get t = h = w = slot - rope_delta_ (an image of
    // nx * ny tokens advances the position by only max(nx, ny), llama.cpp / Qwen3-VL). The slots >= the last image
    // always hold the text continuation, so decode never has to write the table; rope_tab_dirty_ = first slot that
    // differs from the identity (INT32_MAX: none).
    int32_t      image_token_id_ = -1;
    DeviceBuffer d_rope_tab_;
    int          rope_delta_ = 0;
    int          rope_tab_dirty_ = INT32_MAX;
    // Images in token_history_: first slot and hash, in order (KV reuse compares the hashes).
    std::vector<int>      hist_img_start_;
    std::vector<uint64_t> hist_img_hash_;
    // Writes rope table entries `explicit_pos` (t, h, w) for slots [from, from + n) and the text continuation with
    // rope_delta_ for all later slots.
    void write_rope_tab(int from, const std::vector<int32_t> & explicit_pos);
    bool use_hip_graph_ = false;
    bool profile_enabled_ = false;
    ProfileBreakdown prof_;

    struct KernelProfiler {
        struct Acc { double ms = 0.0; uint64_t calls = 0; };
        bool on = false;
        bool active = false;                 // between kp_begin and kp_end
        static constexpr size_t kSlots = 8192;
        std::string phase;
        DeviceBuffer d_ts;                   // [kSlots] uint64 GPU wall-clock stamps
        PinnedBuffer h_ts;
        int ts_khz = 100000;
        std::vector<const char *> tag;
        size_t n = 0;
        std::map<std::string, std::map<std::string, Acc>> acc; // phase -> tag -> GPU time
        std::map<std::string, Acc> steps;                       // phase -> total GPU time of the step
    };
    KernelProfiler kp_;
    void kp_begin(const std::string & phase);
    void kp_mark(const char * tag) { if (kp_.active) kp_mark_impl(tag); }
    void kp_mark_impl(const char * tag);
    void kp_end();

    // Decode-cycle timeline (QWEN4_CYCLE_PROF=1): a GPU wall-clock stamp + the host time at fixed points of every
    // generate_stream cycle; per request a summary (medians) goes to stderr. Ids: see CycleStamp in engine.cpp.
    struct CycleProfiler {
        bool on = false;
        bool active = false;                 // inside the decode loop of generate_stream
        static constexpr size_t kSlots = 32768;
        DeviceBuffer d_ts;
        PinnedBuffer h_ts;
        int ts_khz = 100000;
        std::vector<uint8_t> id;
        std::vector<double> host_ms;
        size_t n = 0;
        // host-side sampling costs: candidate rows read back, overflow rows (full-row fallback), candidates,
        // ms in the wait for the readback, in copying candidates, in building distributions + sampling
        uint64_t rows = 0, overflow = 0, cands = 0;
        double wait_ms = 0.0, raw_ms = 0.0, dist_ms = 0.0;
    };
    CycleProfiler cp_;
    void cp_stamp(int id);
    void cp_report();
};

} // namespace qwen4
