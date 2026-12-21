#include "qwen4/engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <random>
#include <string>
#include <utility>
#include <stdexcept>

namespace qwen4 {

namespace {

inline float fp16_to_f32_host(uint16_t h) {
    uint32_t s = (h >> 15) & 1u;
    uint32_t e = (h >> 10) & 31u;
    uint32_t m = h & 1023u;
    if (e == 0) return (m == 0) ? (s ? -0.0f : 0.0f) : std::ldexp((s ? -1.0f : 1.0f) * (float)m, -24);
    if (e == 31) return 0.0f;
    uint32_t f = (s << 31) | ((e + 112) << 23) | (m << 13);
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

inline void get_scale_min_k4_host(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

void dequant_q5_k_row_host(const BlockQ5_K * blk, float * out, int n) {
    const int nb = n / 256;
    for (int b = 0; b < nb; ++b) {
        const float d = fp16_to_f32_host(blk[b].d);
        const float dmin = fp16_to_f32_host(blk[b].dmin);
        const uint8_t * ql = blk[b].qs;
        const uint8_t * qh = blk[b].qh;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4_host(is + 0, blk[b].scales, sc, m);
            const float d1 = d * sc, m1 = dmin * m;
            get_scale_min_k4_host(is + 1, blk[b].scales, sc, m);
            const float d2 = d * sc, m2 = dmin * m;
            for (int l = 0; l < 32; ++l) {
                out[b * 256 + j + l]      = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
                out[b * 256 + j + 32 + l] = d2 * ((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - m2;
            }
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

void dequant_iq4_nl_row_host(const BlockIQ4_NL * blk, float * out, int n) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        const float d = fp16_to_f32_host(blk[b].d);
        for (int j = 0; j < 16; ++j) {
            out[b * 32 + j]      = d * (float)KVALUES_IQ4NL[blk[b].qs[j] & 0xF];
            out[b * 32 + 16 + j] = d * (float)KVALUES_IQ4NL[blk[b].qs[j] >> 4];
        }
    }
}

std::string blk_name(int il, const char * suffix) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "blk.%d.%s", il, suffix);
    return std::string(buf);
}

void launch_gemv_auto(
    GgmlType t, const void * W, const BlockQ8_1 * x_q8, float * y,
    int M, int K, int T, float scale_const, hipStream_t stream)
{
    switch (t) {
        case GgmlType::Q8_0:
            launch_gemv_q8_0(static_cast<const BlockQ8_0 *>(W), x_q8, y, M, K, T, scale_const, stream);
            break;
        case GgmlType::Q5_K:
            launch_gemv_q5_k(static_cast<const BlockQ5_K *>(W), x_q8, y, M, K, T, scale_const, stream);
            break;
        case GgmlType::Q6_K:
            launch_gemv_q6_k(static_cast<const BlockQ6_K *>(W), x_q8, y, M, K, T, scale_const, stream);
            break;
        default:
            throw std::runtime_error(std::string("launch_gemv_auto: unsupported type ") + ggml_type_info(t).name);
    }
}

} // namespace

// ============================================================================
// GPU MoE LRU Cache
// ============================================================================

void Qwen4Engine::MoeLruCache::init(int slots) {
    n_slots = slots;
    gate_exp_bytes = (size_t)512 * (2048 / 256) * sizeof(BlockIQ4_XS); // 557,056 B
    up_exp_bytes   = gate_exp_bytes;
    down_exp_bytes = (size_t)2048 * (512 / 256) * sizeof(BlockQ4_K);   // 589,824 B

    if (slots > 0) {
        d_gate_pool.alloc((size_t)slots * gate_exp_bytes);
        d_up_pool.alloc((size_t)slots * up_exp_bytes);
        d_down_pool.alloc((size_t)slots * down_exp_bytes);
    }
    slot_layer.assign(slots, -1);
    slot_expert.assign(slots, -1);
    slot_stamp.assign(slots, 0);
    reset();
}

void Qwen4Engine::MoeLruCache::reset() {
    std::fill(slot_layer.begin(), slot_layer.end(), (int16_t)-1);
    std::fill(slot_expert.begin(), slot_expert.end(), (int16_t)-1);
    std::fill(slot_stamp.begin(), slot_stamp.end(), (uint64_t)0);
    std::memset(lookup, -1, sizeof(lookup));
    clock_tick = 1;
}

void Qwen4Engine::MoeLruCache::invalidate_range(int start_slot, int count) {
    const int end_slot = std::min(n_slots, start_slot + count);
    for (int s = std::max(0, start_slot); s < end_slot; ++s) {
        if (slot_layer[s] >= 0) {
            lookup[slot_layer[s]][slot_expert[s]] = -1;
            slot_layer[s]  = -1;
            slot_expert[s] = -1;
        }
        slot_stamp[s] = 0;
    }
}

int Qwen4Engine::MoeLruCache::find_or_evict(int layer, int expert, bool & was_hit) {
    int32_t s = lookup[layer][expert];
    if (s >= 0) {
        was_hit = true;
        slot_stamp[s] = ++clock_tick;
        return s;
    }
    was_hit = false;
    // Find oldest (or empty) slot
    int best = 0;
    uint64_t best_ts = slot_stamp[0];
    for (int i = 1; i < n_slots; ++i) {
        if (slot_stamp[i] < best_ts) {
            best_ts = slot_stamp[i];
            best = i;
            if (best_ts == 0) break;
        }
    }
    if (slot_layer[best] >= 0) {
        lookup[slot_layer[best]][slot_expert[best]] = -1;
    }
    slot_layer[best]  = (int16_t)layer;
    slot_expert[best] = (int16_t)expert;
    slot_stamp[best]  = ++clock_tick;
    lookup[layer][expert] = best;
    return best;
}

// ============================================================================
// Lifecycle & Safe VRAM-Guarded Model Loader
// ============================================================================

Qwen4Engine::~Qwen4Engine() {
    invalidate_graphs();
    if (ev_router_)        { (void)hipEventDestroy(ev_router_);        ev_router_        = nullptr; }
    if (ev_dma_)           { (void)hipEventDestroy(ev_dma_);           ev_dma_           = nullptr; }
    if (ev_prefill_start_) { (void)hipEventDestroy(ev_prefill_start_); ev_prefill_start_ = nullptr; }
    for (int i = 0; i < 2; ++i) {
        if (ev_prefill_dma_[i]) { (void)hipEventDestroy(ev_prefill_dma_[i]); ev_prefill_dma_[i] = nullptr; }
        if (ev_prefill_use_[i]) { (void)hipEventDestroy(ev_prefill_use_[i]); ev_prefill_use_[i] = nullptr; }
    }
    if (dma_stream_) { (void)hipStreamDestroy(dma_stream_); dma_stream_ = nullptr; }
    if (stream_) {
        (void)hipStreamSynchronize(stream_);
        (void)hipStreamDestroy(stream_);
        stream_ = nullptr;
    }
    // host_embd_ram_ (the registered memory) is freed after this body, so unregister here, after the last sync
    if (ple_registered_) {
        (void)hipHostUnregister(ple_registered_);
        add_pinned_host_bytes(-(long long)ple_registered_bytes_);
        ple_registered_ = nullptr;
        ple_registered_bytes_ = 0;
    }
}

void Qwen4Engine::set_use_hip_graph(bool enable) {
    if (use_hip_graph_ != enable) {
        use_hip_graph_ = enable;
        if (!enable) invalidate_graphs();
    }
}

void Qwen4Engine::invalidate_graphs() {
    for (int t = 0; t <= 4; ++t) {
        if (resident_graphs_[t]) {
            (void)hipGraphExecDestroy(resident_graphs_[t]);
            resident_graphs_[t] = nullptr;
        }
        resident_graph_ready_[t] = false;
        for (int il = 0; il < 40; ++il) {
            if (cached_pre_graphs_[il][t]) {
                (void)hipGraphExecDestroy(cached_pre_graphs_[il][t]);
                cached_pre_graphs_[il][t] = nullptr;
            }
            if (cached_shexp_graphs_[il][t]) {
                (void)hipGraphExecDestroy(cached_shexp_graphs_[il][t]);
                cached_shexp_graphs_[il][t] = nullptr;
            }
            if (cached_post_graphs_[il][t]) {
                (void)hipGraphExecDestroy(cached_post_graphs_[il][t]);
                cached_post_graphs_[il][t] = nullptr;
            }
            cached_graph_ready_[il][t] = false;
        }
    }
    for (int m = 0; m < 2; ++m) {
        if (mtp_graphs_[m]) {
            (void)hipGraphExecDestroy(mtp_graphs_[m]);
            mtp_graphs_[m] = nullptr;
        }
        mtp_graph_ready_[m] = false;
    }
}

namespace {
// Load-time accounting for the [Qwen4Engine] load time line.
double g_upload_s     = 0.0;
size_t g_upload_bytes = 0;

// Weight upload through two pinned staging buffers: file reads (ReadFile/pread) into one buffer overlap with the
// async H2D copy of the other. hipMemcpy straight from the file mapping (pageable, file-backed) runs at only
// ~190 MB/s with the Windows HIP runtime even when the file is in the OS cache.
struct UploadStager {
    static constexpr size_t kChunk = 64ull << 20; // 64 MiB
    void *     buf[2] = {};
    hipEvent_t ev[2]  = {};
    bool       used[2] = {};
    int        next   = 0;

    bool ready() const { return buf[0] != nullptr; }
    void init() {
        for (int i = 0; i < 2; ++i) {
            HIP_CHECK(hipHostMalloc(&buf[i], kChunk, hipHostMallocDefault));
            add_pinned_host_bytes((long long)kChunk);
            HIP_CHECK(hipEventCreateWithFlags(&ev[i], hipEventDisableTiming));
            used[i] = false;
        }
        next = 0;
    }
    void release(hipStream_t s) {
        if (!ready()) return;
        HIP_CHECK(hipStreamSynchronize(s));
        for (int i = 0; i < 2; ++i) {
            (void)hipEventDestroy(ev[i]);
            (void)hipHostFree(buf[i]);
            add_pinned_host_bytes(-(long long)kChunk);
            buf[i] = nullptr; ev[i] = nullptr;
        }
    }
    void upload(const GgufModelFile & gguf, const GgufTensorInfo & info, void * dst, hipStream_t s) {
        for (size_t off = 0; off < info.nbytes; off += kChunk) {
            const size_t n = std::min(kChunk, info.nbytes - off);
            const int b = next; next ^= 1;
            if (used[b]) HIP_CHECK(hipEventSynchronize(ev[b])); // previous copy out of this buffer finished
            gguf.read_tensor_range(info, off, n, buf[b]);
            HIP_CHECK(hipMemcpyAsync(static_cast<uint8_t *>(dst) + off, buf[b], n, hipMemcpyHostToDevice, s));
            HIP_CHECK(hipEventRecord(ev[b], s));
            used[b] = true;
        }
    }
};
UploadStager g_stager;
}

void Qwen4Engine::upload_tensor(const std::string & name, DeviceBuffer & dst, GgmlType * out_type) {
    const auto & info = gguf_.require_tensor(name);
    if (out_type) *out_type = info.type;
    dst.alloc(info.nbytes);
    const auto t0 = std::chrono::steady_clock::now();
    if (g_stager.ready()) {
        g_stager.upload(gguf_, info, dst.ptr, stream_);
    } else {
        HIP_CHECK(hipMemcpy(dst.ptr, gguf_.tensor_data(info), info.nbytes, hipMemcpyHostToDevice));
    }
    g_upload_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    g_upload_bytes += info.nbytes;
}

void Qwen4Engine::load_tensor_pinned(const std::string & name, PinnedBuffer & dst) {
    const auto & info = gguf_.require_tensor(name);
    dst.alloc(info.nbytes);
    std::memcpy(dst.ptr, gguf_.tensor_data(info), info.nbytes);
}

void Qwen4Engine::load(const std::string & first_shard_path, const EngineOptions & opts) {
    opts_ = opts;
    const auto load_t0 = std::chrono::steady_clock::now();
    g_upload_s = 0.0;
    g_upload_bytes = 0;
    VramGuard::assert_safe_idle(0);

    HIP_CHECK(hipStreamCreate(&stream_));
    HIP_CHECK(hipStreamCreateWithFlags(&dma_stream_, hipStreamNonBlocking));
    if (!(std::getenv("QWEN4_STAGED_UPLOAD") && std::getenv("QWEN4_STAGED_UPLOAD")[0] == '0')) {
        g_stager.init(); // released (after a stream sync) at the end of load()
    }
    HIP_CHECK(hipEventCreateWithFlags(&ev_router_, hipEventDisableTiming));
    HIP_CHECK(hipEventCreateWithFlags(&ev_dma_,    hipEventDisableTiming));
    HIP_CHECK(hipEventCreateWithFlags(&ev_prefill_start_, hipEventDisableTiming));
    for (int i = 0; i < 2; ++i) {
        HIP_CHECK(hipEventCreateWithFlags(&ev_prefill_dma_[i], hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&ev_prefill_use_[i], hipEventDisableTiming));
    }
    init_attn_gdn_scratch();
    init_argmax_scratch();
    gguf_.open(first_shard_path);

    const auto & cfg = gguf_.config();
    const int n_trunk = (int)cfg.n_layer_main(); // 40
    const bool has_mtp = opts_.enable_mtp && (cfg.n_layer_nextn > 0) &&
                         (gguf_.find_tensor("blk.40.nextn.eh_proj.weight") != nullptr);
    const int n_total_layers = has_mtp ? (n_trunk + 1) : n_trunk;

    // 1. Host-resident embeddings (0 MiB VRAM!). They are gathered at random rows for every token, so by default they
    //    are read once into RAM (sequential reads) instead of being served by page faults from the model drive.
    if (const char * kp = std::getenv("QWEN4_KPROF"); kp && kp[0] == '1') kp_.on = true;
    if (const char * cp = std::getenv("QWEN4_CYCLE_PROF"); cp && cp[0] == '1') cp_.on = true;
    const char * embd_mode = std::getenv("QWEN4_HOST_EMBD");
    const bool embd_in_ram = !(embd_mode && std::string(embd_mode) == "mmap");
    size_t embd_ram_bytes = 0;
    const auto embd_t0 = std::chrono::steady_clock::now();
    auto host_tensor = [&](const GgufTensorInfo & info) -> const void * {
        if (!embd_in_ram) return gguf_.tensor_data(info);
        host_embd_ram_.emplace_back(new uint8_t[info.nbytes]);
        gguf_.read_tensor(info, host_embd_ram_.back().get());
        embd_ram_bytes += info.nbytes;
        return host_embd_ram_.back().get();
    };

    const auto & tok_info = gguf_.require_tensor("token_embd.weight");
    if (tok_info.type != GgmlType::Q5_K) throw std::runtime_error("Expected token_embd.weight to be Q5_K");
    h_tok_embd_ = reinterpret_cast<const BlockQ5_K *>(host_tensor(tok_info));

    const auto * ple_info = gguf_.find_tensor("per_layer_token_embd.weight");
    if (ple_info) {
        if (ple_info->type != GgmlType::IQ4_NL) throw std::runtime_error("Expected per_layer_token_embd.weight to be IQ4_NL");
        h_ple_embd_ = reinterpret_cast<const BlockIQ4_NL *>(host_tensor(*ple_info));
    }
    if (embd_in_ram) {
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - embd_t0).count();
        std::printf("[engine] host embeddings (token_embd + PLE) loaded into RAM: %.2f GiB in %.1f s (%.0f MB/s)\n",
                    embd_ram_bytes / 1073741824.0, s, embd_ram_bytes / 1048576.0 / std::max(s, 1e-3));
    } else {
        std::printf("[engine] host embeddings served from mmap (QWEN4_HOST_EMBD=mmap)\n");
    }

    // 2. Upload global head weights + 32K Infinity-Cache draft LM head
    upload_tensor("output_hc_norm.weight", d_out_hc_norm_);
    upload_tensor("output_hc_down.weight", d_out_hc_down_);
    upload_tensor("output_hc_up.weight",   d_out_hc_up_);
    upload_tensor("output.weight",         d_output_w_);

    if (has_mtp && opts_.use_ic_draft_head) {
        // Rows 0..dv-1 of output.weight are contiguous -> alias them (the former copy cost 82.6 MiB VRAM).
        const int dv = std::min((int)cfg.n_vocab, opts_.draft_vocab_size);
        draft_head_w_ = d_output_w_.as<BlockQ6_K>();
        n_draft_extra_ = std::max(0, std::min(opts_.draft_extra, (int)cfg.n_vocab - dv));
        if (const char * e = std::getenv("QWEN4_DRAFT_EXTRA")) n_draft_extra_ = std::max(0, std::min(std::atoi(e), (int)cfg.n_vocab - dv));
        if (const char * e = std::getenv("QWEN4_DRAFT_EXTRA_POLICY")) draft_extra_recent_ = std::strcmp(e, "recent") == 0;
        if (n_draft_extra_ > 0) {
            // Start with ids 0..n-1 (valid rows; duplicates of in-vocabulary tokens map to themselves).
            const size_t row_bytes = (size_t)(cfg.n_embd / 256) * sizeof(BlockQ6_K);
            d_draft_extra_w_.alloc((size_t)n_draft_extra_ * row_bytes);
            HIP_CHECK(hipMemcpy(d_draft_extra_w_.ptr, d_output_w_.ptr, (size_t)n_draft_extra_ * row_bytes,
                                hipMemcpyDeviceToDevice));
            draft_extra_ids_.resize(n_draft_extra_);
            for (int i = 0; i < n_draft_extra_; ++i) draft_extra_ids_[i] = i;
            d_draft_extra_ids_.alloc((size_t)n_draft_extra_ * sizeof(int32_t));
            HIP_CHECK(hipMemcpy(d_draft_extra_ids_.ptr, draft_extra_ids_.data(), (size_t)n_draft_extra_ * sizeof(int32_t),
                                hipMemcpyHostToDevice));
            h_draft_extra_ids_pin_.alloc((size_t)n_draft_extra_ * sizeof(int32_t));
            draft_extra_cnt_.assign(cfg.n_vocab, 0);
            draft_extra_last_.assign(cfg.n_vocab, 0);
        }
    }
    // GPU token_embd for the MTP draft chain (embedding gather without a host round trip).
    {
        const char * te = std::getenv("QWEN4_GPU_TOKEMBD");
        gpu_tok_embd_ = has_mtp && !(te && te[0] == '0');
        if (gpu_tok_embd_) {
            GgmlType te_type = GgmlType::Q5_K;
            upload_tensor("token_embd.weight", d_tok_embd_, &te_type);
            if (te_type != GgmlType::Q5_K) throw std::runtime_error("Expected token_embd.weight to be Q5_K");
            d_mtp_tok_.alloc(sizeof(int32_t));
            h_mtp_tok_pin_.alloc(48 * sizeof(int32_t));
        }
    }
    // GPU PLE gather: pin the RAM copy of the PLE table in place and let the GPU read its rows (16 x 72 bytes per
    // token) over PCIe. Needs the RAM copy (not the mmap) and the GPU token table.
    {
        const char * gp = std::getenv("QWEN4_GPU_PLE");
        const char * cd = std::getenv("QWEN4_CHECK_DEVCYCLE");
        check_dev_cycle_ = cd && cd[0] == '1';
        const bool want = gpu_tok_embd_ && embd_in_ram && h_ple_embd_ && ple_info && !(gp && gp[0] == '0');
        if (want) {
            const auto & pm = gguf_.ple();
            const auto rt0 = std::chrono::steady_clock::now();
            void * hp = const_cast<BlockIQ4_NL *>(h_ple_embd_);
            hipError_t e = hipHostRegister(hp, ple_info->nbytes, hipHostRegisterMapped);
            void * dp = nullptr;
            if (e == hipSuccess) e = hipHostGetDevicePointer(&dp, hp, 0);
            const bool shape_ok = pm.head_dim == 128 && pm.n_heads <= 16 && pm.ngram_size <= 4 &&
                                  pm.layer_multipliers.size() >= pm.ngram_size &&
                                  pm.head_vocab_sizes.size() >= pm.n_heads && pm.head_offsets.size() >= pm.n_heads &&
                                  pm.n_heads * pm.head_dim == cfg.n_embd;
            if (e == hipSuccess && dp && shape_ok) {
                ple_registered_ = hp;
                ple_registered_bytes_ = ple_info->nbytes;
                add_pinned_host_bytes((long long)ple_info->nbytes);
                gpu_ple_ = true;
                ple_args_.table      = static_cast<const uint8_t *>(dp);
                ple_args_.out_stride = (int)cfg.n_embd;
                ple_args_.n_gram     = (int)pm.ngram_size;
                ple_args_.per_gram   = (int)pm.heads_per_ngram;
                ple_args_.eos        = (int64_t)pm.eos_token_id;
                for (uint32_t j = 0; j < pm.ngram_size; ++j) ple_args_.mult[j] = pm.layer_multipliers[j];
                for (uint32_t h = 0; h < pm.n_heads; ++h) {
                    ple_args_.head_vocab[h] = pm.head_vocab_sizes[h];
                    ple_args_.head_off[h]   = pm.head_offsets[h];
                }
                d_verify_tok_.alloc(kMaxT * sizeof(int32_t));
                d_ple_hist_.alloc(4 * sizeof(int32_t));
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - rt0).count();
                std::printf("[engine] PLE table pinned for GPU gather (%.2f GiB, %.1f s)\n",
                            ple_info->nbytes / 1073741824.0, s);
            } else {
                if (e == hipSuccess && dp) (void)hipHostUnregister(hp);
                std::printf("[engine] GPU PLE gather unavailable (%s) -> host gather\n",
                            e != hipSuccess ? hipGetErrorString(e) : "unexpected PLE shape");
            }
        }
    }

    // 3. Upload all DENSE weights for all layers (blk.0..39 + optional blk.40)
    layers_.resize(n_total_layers);
    gdn_states_.resize(n_trunk);
    qsa_caches_.resize(n_total_layers);

    for (int il = 0; il < n_total_layers; ++il) {
        auto & L = layers_[il];
        L.is_recurrent = (il < n_trunk) ? cfg.is_recurrent[il] : false;
        L.is_ple       = (il == (int)gguf_.ple().layer_idx) && (h_ple_embd_ != nullptr);

        upload_tensor(blk_name(il, "hc_attn_norm.weight"),        L.hc_attn_norm);
        upload_tensor(blk_name(il, "hc_attn_down_inject.weight"), L.hc_attn_down_inject, &L.hc_down_type);
        upload_tensor(blk_name(il, "hc_attn_up.weight"),          L.hc_attn_up,          &L.hc_up_type);

        upload_tensor(blk_name(il, "hc_ffn_norm.weight"),         L.hc_ffn_norm);
        {
            GgmlType ffn_down_type = L.hc_down_type, ffn_up_type = L.hc_up_type;
            upload_tensor(blk_name(il, "hc_ffn_down_inject.weight"),  L.hc_ffn_down_inject, &ffn_down_type);
            upload_tensor(blk_name(il, "hc_ffn_up.weight"),           L.hc_ffn_up,          &ffn_up_type);
            if (ffn_down_type != L.hc_down_type || ffn_up_type != L.hc_up_type)
                throw std::runtime_error("blk." + std::to_string(il) + ": hc_ffn and hc_attn weight types differ");
        }

        if (L.is_recurrent) {
            upload_tensor(blk_name(il, "attn_qkv_gate.weight"),   L.attn_qkv_gate);
            upload_tensor(blk_name(il, "ssm_conv1d.weight"),      L.ssm_conv1d);
            upload_tensor(blk_name(il, "ssm_dt.bias"),            L.ssm_dt);
            upload_tensor(blk_name(il, "ssm_a"),                  L.ssm_a);
            upload_tensor(blk_name(il, "ssm_beta_alpha.weight"),  L.ssm_beta_alpha);
            upload_tensor(blk_name(il, "ssm_norm.weight"),        L.ssm_norm);
            upload_tensor(blk_name(il, "ssm_out.weight"),         L.ssm_out);
        } else {
            upload_tensor(blk_name(il, "attn_q.weight"),          L.attn_q, &L.attn_type);
            upload_tensor(blk_name(il, "attn_k.weight"),          L.attn_k);
            upload_tensor(blk_name(il, "attn_v.weight"),          L.attn_v);
            upload_tensor(blk_name(il, "attn_output.weight"),     L.attn_output);
            upload_tensor(blk_name(il, "attn_q_norm.weight"),     L.attn_q_norm);
            upload_tensor(blk_name(il, "attn_k_norm.weight"),     L.attn_k_norm);
            upload_tensor(blk_name(il, "indexer.q_proj.weight"),  L.idx_q_proj);
            upload_tensor(blk_name(il, "indexer.k_proj.weight"),  L.idx_k_proj);
            upload_tensor(blk_name(il, "indexer.q_norm.weight"),  L.idx_q_norm);
            upload_tensor(blk_name(il, "indexer.k_norm.weight"),  L.idx_k_norm);
        }

        if (L.is_ple) {
            upload_tensor(blk_name(il, "ple_key.weight"),        L.ple_key);
            upload_tensor(blk_name(il, "ple_value.weight"),      L.ple_value);
            upload_tensor(blk_name(il, "ple_norm_key.weight"),   L.ple_norm_key);
            upload_tensor(blk_name(il, "ple_norm_query.weight"), L.ple_norm_query);
            upload_tensor(blk_name(il, "ple_norm_conv.weight"),  L.ple_norm_conv);
            upload_tensor(blk_name(il, "ple_conv1d.weight"),     L.ple_conv1d);
        }

        upload_tensor(blk_name(il, "ffn_gate_inp.weight"),       L.ffn_gate_inp);
        upload_tensor(blk_name(il, "ffn_gate_inp_shexp.weight"), L.ffn_gate_inp_shexp);
        upload_tensor(blk_name(il, "ffn_gate_shexp.weight"),     L.ffn_gate_shexp, &L.shexp_type);
        upload_tensor(blk_name(il, "ffn_up_shexp.weight"),       L.ffn_up_shexp);
        upload_tensor(blk_name(il, "ffn_down_shexp.weight"),     L.ffn_down_shexp);
    }

    if (has_mtp) {
        const int il = n_trunk;
        upload_tensor(blk_name(il, "nextn.enorm.weight"),        mtp_w_.enorm);
        upload_tensor(blk_name(il, "nextn.hnorm.weight"),        mtp_w_.hnorm);
        upload_tensor(blk_name(il, "nextn.eh_proj.weight"),      mtp_w_.eh_proj);
        upload_tensor(blk_name(il, "nextn.hc_head_norm.weight"), mtp_w_.hc_head_norm);
        upload_tensor(blk_name(il, "nextn.hc_head_down.weight"), mtp_w_.hc_head_down);
        upload_tensor(blk_name(il, "nextn.hc_head_up.weight"),   mtp_w_.hc_head_up);
        // blk.40 MoE experts are always GPU-resident (part of 566 MiB MTP head!)
        auto & Lm = layers_[il];
        Lm.moe_resident = true;
        upload_tensor(blk_name(il, "ffn_gate_exps.weight"), Lm.ffn_gate_exps_gpu, &Lm.moe_gate_type);
        upload_tensor(blk_name(il, "ffn_up_exps.weight"),   Lm.ffn_up_exps_gpu);
        upload_tensor(blk_name(il, "ffn_down_exps.weight"), Lm.ffn_down_exps_gpu, &Lm.moe_down_type);
    }

    // 4. Allocate Persistent States (GDN + zero-replay T=2..4 snapshots, PLE + snaps, QSA KV + Indexer)
    for (int il = 0; il < n_trunk; ++il) {
        if (layers_[il].is_recurrent) {
            gdn_states_[il].conv_state.alloc(3 * 8192 * sizeof(float));
            gdn_states_[il].ssm_state.alloc((size_t)32 * 128 * 128 * sizeof(float));
            if (has_mtp) {
                gdn_states_[il].conv_snaps.alloc((size_t)3 * 3 * 8192 * sizeof(float));
                gdn_states_[il].ssm_snaps.alloc((size_t)3 * 32 * 128 * 128 * sizeof(float));
            }
        }
    }
    d_ple_conv_hist_.alloc(9 * 8192 * sizeof(float));
    if (has_mtp) {
        d_ple_conv_snaps_.alloc((size_t)3 * 9 * 8192 * sizeof(float));
    }
    d_pos0_.alloc(sizeof(int32_t));
    d_pos0_mtp_.alloc(sizeof(int32_t));
    d_prefill_h_prev_.alloc(8192 * sizeof(float));

    // Images: M-RoPE position table (see write_rope_tab). The RoPE kernels hard-code Qwen4's interleaved sections.
    image_token_id_ = gguf_.ple().image_token_id != 0 ? (int32_t)gguf_.ple().image_token_id : -1;
    if (opts_.enable_images) {
        const auto & rs = cfg.rope_sections;
        if (image_token_id_ < 0 || rs[0] != 11 || rs[1] != 11 || rs[2] != 10 || rs[3] != 0) {
            std::printf("[Qwen4Engine] images disabled: the GGUF has no image token or other M-RoPE sections "
                        "(%u, %u, %u, %u)\n", rs[0], rs[1], rs[2], rs[3]);
        } else {
            d_rope_tab_.alloc((size_t)opts_.max_ctx * 4 * sizeof(int32_t));
            rope_delta_ = 0;
            rope_tab_dirty_ = 0;           // uninitialised: write_rope_tab(0, {}) fills the identity
            write_rope_tab(0, {});
            std::printf("[Qwen4Engine] images enabled: M-RoPE position table %.1f MiB, image token %d\n",
                        d_rope_tab_.bytes / 1048576.0, image_token_id_);
        }
    }

    const size_t kv_blk_sz = (opts_.kv_type == KvQuantType::Q4_0) ? sizeof(BlockQ4_0) : sizeof(BlockQ8_0);
    const size_t kv_layer_bytes = (size_t)2 * opts_.max_ctx * 8 * kv_blk_sz;
    const size_t pool_layer_bytes = (size_t)(opts_.max_ctx / 4) * 128 * sizeof(uint16_t);
    for (int il = 0; il < n_total_layers; ++il) {
        if (!layers_[il].is_recurrent) {
            qsa_caches_[il].k_cache.alloc(kv_layer_bytes);
            qsa_caches_[il].v_cache.alloc(kv_layer_bytes);
            qsa_caches_[il].k_raw_ring.alloc(16 * 128 * sizeof(uint16_t));
            qsa_caches_[il].k_pooled.alloc(pool_layer_bytes);
        }
    }

    // 5. Allocate Scratch Buffers (sized for kPrefillT=512 with zero-overhead aliasing, hipGraph-safe for T=1..4!)
    h_emb_pin_.alloc(kPrefillT * 2048 * sizeof(float));
    h_ple_pin_.alloc(kPrefillT * 2048 * sizeof(float));
    h_router_ids_pin_.alloc(kCachedPtrStride * sizeof(int32_t));
    h_exp_ptrs_pin_.alloc(3 * kCachedPtrStride * sizeof(void *));
    h_argmax_pin_.alloc(kMaxT * sizeof(int32_t));
    h_small_pin_.alloc(16 * sizeof(int32_t));
    {
        const char * zc = std::getenv("QWEN4_ZERO_COPY");
        zero_copy_upload_ = !(zc && zc[0] == '0');
        // Stochastic MTP: argmax drafts + "sample the target and compare" (default) or sampled drafts with
        // rejection sampling (QWEN4_SPEC_SAMPLE=draft, the old path). Candidates go to the host by one
        // zero-copy kernel + one sync (QWEN4_CANDS_ZC=0: SDMA copies, 1 + T round trips).
        const char * ss = std::getenv("QWEN4_SPEC_SAMPLE");
        spec_argmax_ = !(ss && std::strcmp(ss, "draft") == 0);
        const char * cz = std::getenv("QWEN4_CANDS_ZC");
        cands_zero_copy_ = !(cz && cz[0] == '0');
        const char * sw = std::getenv("QWEN4_SPIN_WAIT");
        spin_wait_ = sw && sw[0] == '1';   // no gain measured (2026-12-09), burns a core: opt-in
        const char * ef = std::getenv("QWEN4_EAGER_FLUSH");
        eager_flush_ = ef ? std::atoi(ef) : 0;
        h_flag_pin_.alloc(16 * sizeof(uint32_t));
        std::memset(h_flag_pin_.ptr, 0, 16 * sizeof(uint32_t));
    }

    d_pool_a_.alloc((size_t)kPrefillT * 12288 * sizeof(float));
    d_pool_b_.alloc((size_t)kPrefillT * 8192  * sizeof(float));

    d_emb_.alloc(kPrefillT * 2048 * sizeof(float));
    d_ple_emb_.alloc(kPrefillT * 2048 * sizeof(float));
    d_res_hc_.alloc(kPrefillT * 8192 * sizeof(float));
    d_h_nextn_.alloc(kPrefillT * 8192 * sizeof(float));
    d_h_mtp_a_.alloc(8192 * sizeof(float));
    d_h_mtp_b_.alloc(8192 * sizeof(float));
    d_mtp_enorm_.alloc(kPrefillT * 2048 * sizeof(float));
    d_mtp_eh_q8_.alloc((size_t)kPrefillT * 4 * (4096 / 32) * sizeof(BlockQ8_1));

    d_hc_xn_f32_.alloc(kPrefillT * 8192 * sizeof(float));
    d_hc_xn_q8_.alloc(kPrefillT * (8192 / 32) * sizeof(BlockQ8_1));
    d_hc_lo_inj_.alloc(kPrefillT * 260 * sizeof(float));
    d_hc_lo_q8_.alloc(kPrefillT * (256 / 32) * sizeof(BlockQ8_1));
    d_hc_fin_[0].alloc(kMaxT * 264 * sizeof(float));
    d_hc_fin_[1].alloc(kMaxT * 264 * sizeof(float));
    hc_inj_ = d_hc_lo_inj_.as<float>();
    d_cur_f32_.alloc(kPrefillT * 2048 * sizeof(float));
    d_cur_q8_.alloc(kPrefillT * (2048 / 32) * sizeof(BlockQ8_1));
    d_branch_out_.alloc(kPrefillT * 2048 * sizeof(float));

    d_ba_.alloc(kPrefillT * 64 * sizeof(float));
    d_attn_out_q8_.alloc(kPrefillT * (4096 / 32) * sizeof(BlockQ8_1));

    d_k_in_.alloc(kPrefillT * 512 * sizeof(float));
    d_v_in_.alloc(kPrefillT * 512 * sizeof(float));
    d_idx_q_.alloc(kPrefillT * 512 * sizeof(float));
    d_idx_k_.alloc(kPrefillT * 128 * sizeof(float));
    d_idx_scores_.alloc((size_t)kIdxBatch * ((opts_.max_ctx / 4) + 64) * sizeof(uint16_t));
    d_idx_sel_.alloc(kPrefillT * 512 * sizeof(int32_t));

    d_ple_val_.alloc(kPrefillT * 2048 * sizeof(float));

    d_router_logits_.alloc(kPrefillT * 256 * sizeof(float));
    d_router_ids_.alloc(kPrefillT * 8 * sizeof(int32_t));
    d_router_ews_.alloc(kPrefillT * 8 * sizeof(float));
    d_shexp_gate_.alloc(kPrefillT * sizeof(float));
    {
        const char * fz = std::getenv("QWEN4_FUSE");
        const int mask = fz ? std::atoi(fz) : 15;
        fuse_        = (mask & 1) != 0;
        fuse_router_ = (mask & 2) != 0;
        fuse_gate_   = (mask & 4) != 0;
        fuse_hc_     = (mask & 8) != 0;
        if (const char * e = std::getenv("QWEN4_HC_TMAX")) hc_fuse_tmax_ = std::max(0, std::min(std::atoi(e), (int)kMaxT));
        if (const char * e = std::getenv("QWEN4_HC_DEFER")) hc_defer_ = e[0] != '0';
        const char * dd = std::getenv("QWEN4_MOE_DEDUP");
        moe_dedup_ = dd && dd[0] == '1';
    }
    d_shexp_mid_f32_.alloc(kMaxT * 512 * sizeof(float));
    d_shexp_mid_q8_.alloc(kPrefillT * (512 / 32) * sizeof(BlockQ8_1));
    d_shexp_out_.alloc(kPrefillT * 2048 * sizeof(float));
    d_moe_act_q8_.alloc(kPrefillT * 8 * (512 / 32) * sizeof(BlockQ8_1));
    d_exp_ptrs_.alloc(3 * kCachedPtrStride * sizeof(void *));
    d_exp_counts_.alloc(256 * sizeof(int32_t));
    d_exp_offsets_.alloc(256 * sizeof(int32_t));
    d_grouped_slots_.alloc(kPrefillT * 8 * sizeof(int32_t));

    d_logits_.alloc((size_t)kMaxT * cfg.n_vocab * sizeof(float));
    d_argmax_id_.alloc(kMaxT * sizeof(int32_t));
    d_max_val_.alloc(kMaxT * sizeof(float));
    d_cands_.alloc((size_t)kMaxT * kMaxCands * sizeof(LogitCandidate));
    d_cand_cnts_.alloc(kMaxT * sizeof(uint32_t));
    h_max_val_pin_.alloc(kMaxT * sizeof(float));
    h_cands_pin_.alloc((size_t)kMaxT * kMaxCands * sizeof(LogitCandidate));
    h_cand_cnts_pin_.alloc(kMaxT * sizeof(uint32_t));

    // 6. Query live VramGuard remaining budget for Trunk MoE Experts + GPU MoE LRU Cache!
    const size_t rem_bytes = VramGuard::safe_budget_bytes(opts_.vram_margin_mib, 0);
    const size_t rem_mib   = rem_bytes >> 20;
    const size_t moe_layer_bytes =
        gguf_.require_tensor("blk.0.ffn_gate_exps.weight").nbytes +
        gguf_.require_tensor("blk.0.ffn_up_exps.weight").nbytes +
        gguf_.require_tensor("blk.0.ffn_down_exps.weight").nbytes; // 436,207,616 B = 416.0 MiB
    const size_t moe_layer_mib = (moe_layer_bytes + (1ULL << 20) - 1) >> 20;

    int n_res = 0;
    if (opts_.force_resident_moe >= 0) {
        n_res = std::min(n_trunk, opts_.force_resident_moe);
    } else if (rem_mib >= (size_t)n_trunk * moe_layer_mib) {
        n_res = n_trunk;
    } else {
        // Reserve >= 1890 MiB for GPU MoE LRU cache (keeps 28/40 res @ 64K + 24/40 res w/ 1380+ slots @ 256K!)
        const size_t min_cache_mib = 1890;
        if (rem_mib > min_cache_mib) {
            n_res = std::min(n_trunk, (int)((rem_mib - min_cache_mib) / moe_layer_mib));
        }
    }

    for (int il = 0; il < n_trunk; ++il) {
        auto & L = layers_[il];
        if (il < n_res) {
            L.moe_resident = true;
            upload_tensor(blk_name(il, "ffn_gate_exps.weight"), L.ffn_gate_exps_gpu, &L.moe_gate_type);
            upload_tensor(blk_name(il, "ffn_up_exps.weight"),   L.ffn_up_exps_gpu);
            upload_tensor(blk_name(il, "ffn_down_exps.weight"), L.ffn_down_exps_gpu, &L.moe_down_type);
        } else {
            L.moe_resident = false;
            L.moe_gate_type = gguf_.require_tensor(blk_name(il, "ffn_gate_exps.weight")).type;
            L.moe_down_type = gguf_.require_tensor(blk_name(il, "ffn_down_exps.weight")).type;
            load_tensor_pinned(blk_name(il, "ffn_gate_exps.weight"), L.ffn_gate_exps_host);
            load_tensor_pinned(blk_name(il, "ffn_up_exps.weight"),   L.ffn_up_exps_host);
            load_tensor_pinned(blk_name(il, "ffn_down_exps.weight"), L.ffn_down_exps_host);
        }
    }

    // Allocate GPU MoE LRU Cache using remaining safe VRAM!
    int cache_slots = 0;
    if (n_res < n_trunk) {
        const size_t post_rem = VramGuard::safe_budget_bytes(opts_.vram_margin_mib, 0);
        const size_t slot_bytes = (size_t)512 * (2048 / 256) * sizeof(BlockIQ4_XS) * 2
                                + (size_t)2048 * (512 / 256) * sizeof(BlockQ4_K); // 1,703,936 B
        const int max_needed_slots = (n_trunk - n_res) * (int)cfg.n_expert;
        cache_slots = std::min(max_needed_slots, (int)(post_rem / slot_bytes));
        cache_slots = std::max(cache_slots, 32); // minimum 32 slots for T=4*8
        moe_cache_.init(cache_slots);
    }

    reset_kv_and_state();

    const auto vs = VramGuard::query(0);
    stats_.n_resident_moe_layers = n_res;
    stats_.n_cached_moe_layers   = n_trunk - n_res;
    stats_.moe_cache_slots       = cache_slots;
    stats_.sysfs_vram_used_mib   = vs.sysfs_used_mib;
    stats_.vram_allocated_mib    = vs.total_mib - vs.hip_free_mib;

    char ic_buf[32];
    if (has_mtp && opts_.use_ic_draft_head) {
        std::snprintf(ic_buf, sizeof(ic_buf), "%dK+%d", opts_.draft_vocab_size / 1024, n_draft_extra_);
    } else {
        std::snprintf(ic_buf, sizeof(ic_buf), "248K");
    }
    g_stager.release(stream_);
    {
        const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count();
        std::printf("[Qwen4Engine] load time %.1f s | weights H2D %.2f GiB in %.1f s (%.0f MB/s)\n", total_s,
                    g_upload_bytes / 1073741824.0, g_upload_s, g_upload_bytes / 1048576.0 / std::max(g_upload_s, 1e-3));
    }
    std::printf(
        "[Qwen4Engine] Loaded: ctx=%d kv=%s mtp=%s ic_head=%s | resident_moe=%d/%d cached_moe=%d (cache=%d slots = %.0f MiB) | sysfs_vram=%zu/%zu MiB\n",
        opts_.max_ctx,
        opts_.kv_type == KvQuantType::Q4_0 ? "Q4_0" : "Q8_0",
        has_mtp ? "ON" : "OFF",
        ic_buf,
        n_res, n_trunk, n_trunk - n_res, cache_slots,
        (double)cache_slots * 1.625,
        vs.sysfs_used_mib, vs.total_mib);

    // Self-check of the GPU embedding gather against the CPU dequant (QWEN4_CHECK_TOKEMBD=1).
    if (const char * ck = std::getenv("QWEN4_CHECK_TOKEMBD"); gpu_tok_embd_ && ck && ck[0] == '1') {
        const int H = (int)cfg.n_embd;
        const int32_t ids[8] = {0, 1, 13, 198, 11751, 49151, 151643, (int32_t)cfg.n_vocab - 1};
        std::vector<float> cpu((size_t)8 * H), gpu((size_t)8 * H);
        gather_token_embd_cpu(ids, 8, cpu.data());
        DeviceBuffer d_ids, d_out;
        d_ids.alloc(sizeof(ids));
        d_out.alloc(gpu.size() * sizeof(float));
        HIP_CHECK(hipMemcpy(d_ids.ptr, ids, sizeof(ids), hipMemcpyHostToDevice));
        launch_get_rows_q5_k(d_tok_embd_.as<BlockQ5_K>(), d_ids.as<int32_t>(), d_out.as<float>(), H, 8, stream_);
        HIP_CHECK(hipStreamSynchronize(stream_));
        HIP_CHECK(hipMemcpy(gpu.data(), d_out.ptr, gpu.size() * sizeof(float), hipMemcpyDeviceToHost));
        double max_diff = 0.0, max_abs = 0.0;
        for (size_t i = 0; i < cpu.size(); ++i) {
            max_diff = std::max(max_diff, (double)std::fabs(cpu[i] - gpu[i]));
            max_abs  = std::max(max_abs, (double)std::fabs(cpu[i]));
        }
        std::printf("[Qwen4Engine] token_embd GPU gather check: max |cpu-gpu| = %.3g (max |x| = %.3g) -> %s\n",
                    max_diff, max_abs, max_diff <= 1e-6 * std::max(1.0, max_abs) ? "OK" : "MISMATCH");
    }
    // Self-check of the GPU PLE gather against the host gather (QWEN4_CHECK_PLE=1): random token windows with
    // history (incl. EOS cuts and an empty history), must be bit-identical.
    if (const char * ck = std::getenv("QWEN4_CHECK_PLE"); gpu_ple_ && ck && ck[0] == '1') {
        const int H = (int)cfg.n_embd;
        const int T = kMaxT;
        std::mt19937 rng(7);
        const int32_t eos = (int32_t)gguf_.ple().eos_token_id;
        std::vector<float> cpu((size_t)T * H), gpu((size_t)T * H);
        DeviceBuffer d_tok, d_hist, d_out;
        d_tok.alloc(T * sizeof(int32_t));
        d_hist.alloc(2 * sizeof(int32_t));
        d_out.alloc(gpu.size() * sizeof(float));
        size_t bad = 0, total = 0;
        const auto saved_hist = token_history_;
        for (int trial = 0; trial < 64; ++trial) {
            int32_t toks[kMaxT];
            for (int t = 0; t < T; ++t) toks[t] = (rng() % 7 == 0) ? eos : (int32_t)(rng() % cfg.n_vocab);
            token_history_.clear();
            const int pos0 = trial % 4;   // 0..3 history tokens
            for (int t = 0; t < pos0; ++t) token_history_.push_back((rng() % 5 == 0) ? eos : (int32_t)(rng() % cfg.n_vocab));
            int32_t hist[2] = {pos0 >= 2 ? token_history_[pos0 - 2] : -1, pos0 >= 1 ? token_history_[pos0 - 1] : -1};
            gather_ple_embd_cpu(toks, T, pos0, cpu.data());
            HIP_CHECK(hipMemcpy(d_tok.ptr, toks, sizeof(toks), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_hist.ptr, hist, sizeof(hist), hipMemcpyHostToDevice));
            PleGatherArgs a = ple_args_;
            a.tokens = d_tok.as<int32_t>();
            a.hist   = d_hist.as<int32_t>();
            a.out    = d_out.as<float>();
            launch_ple_gather(a, (int)gguf_.ple().n_heads, T, stream_);
            HIP_CHECK(hipStreamSynchronize(stream_));
            HIP_CHECK(hipMemcpy(gpu.data(), d_out.ptr, gpu.size() * sizeof(float), hipMemcpyDeviceToHost));
            for (size_t i = 0; i < cpu.size(); ++i) bad += std::memcmp(&cpu[i], &gpu[i], sizeof(float)) != 0;
            total += cpu.size();
        }
        token_history_ = saved_hist;
        std::printf("[Qwen4Engine] PLE GPU gather check: %zu of %zu values differ -> %s\n", bad, total,
                    bad == 0 ? "OK" : "MISMATCH");
    }
}

void Qwen4Engine::reset_kv_and_state() {
    pos_ = 0;
    mtp_pos_ = 0;
    token_history_.clear();
    stats_.moe_cache_hits = 0;
    stats_.moe_cache_misses = 0;

    for (auto & s : gdn_states_) {
        if (s.conv_state.ptr) HIP_CHECK(hipMemsetAsync(s.conv_state.ptr, 0, s.conv_state.bytes, stream_));
        if (s.ssm_state.ptr)  HIP_CHECK(hipMemsetAsync(s.ssm_state.ptr,  0, s.ssm_state.bytes,  stream_));
    }
    if (d_ple_conv_hist_.ptr) {
        HIP_CHECK(hipMemsetAsync(d_ple_conv_hist_.ptr, 0, d_ple_conv_hist_.bytes, stream_));
    }
    for (auto & q : qsa_caches_) {
        if (q.k_raw_ring.ptr) HIP_CHECK(hipMemsetAsync(q.k_raw_ring.ptr, 0, q.k_raw_ring.bytes, stream_));
    }
    hist_img_start_.clear();
    hist_img_hash_.clear();
    if (d_rope_tab_.ptr && (rope_delta_ != 0 || rope_tab_dirty_ != INT32_MAX)) {
        rope_delta_ = 0;
        write_rope_tab(std::min(rope_tab_dirty_, opts_.max_ctx), {});   // back to the identity (text only)
    }
    HIP_CHECK(hipStreamSynchronize(stream_));
}

void Qwen4Engine::write_rope_tab(int from, const std::vector<int32_t> & explicit_pos) {
    if (!d_rope_tab_.ptr) throw std::runtime_error("write_rope_tab: images are not enabled");
    const int n_exp = (int)(explicit_pos.size() / 3);
    if (from < 0 || from + n_exp > opts_.max_ctx) throw std::runtime_error("write_rope_tab: slot range");
    if (from >= opts_.max_ctx) return;
    std::vector<int32_t> tab((size_t)(opts_.max_ctx - from) * 4);
    for (int i = 0; i < n_exp; ++i) {
        tab[(size_t)i * 4 + 0] = explicit_pos[(size_t)i * 3 + 0];
        tab[(size_t)i * 4 + 1] = explicit_pos[(size_t)i * 3 + 1];
        tab[(size_t)i * 4 + 2] = explicit_pos[(size_t)i * 3 + 2];
    }
    for (int s = from + n_exp; s < opts_.max_ctx; ++s) {
        const int32_t p = s - rope_delta_;
        int32_t * e = &tab[(size_t)(s - from) * 4];
        e[0] = e[1] = e[2] = p;
    }
    // The kernels of earlier calls may still read the table: write it in stream order.
    HIP_CHECK(hipMemcpyAsync(d_rope_tab_.as<int32_t>() + (size_t)from * 4, tab.data(), tab.size() * sizeof(int32_t),
                             hipMemcpyHostToDevice, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));
    rope_tab_dirty_ = (n_exp > 0 || rope_delta_ != 0) ? std::min(rope_tab_dirty_, from)
                                                      : (from <= rope_tab_dirty_ ? INT32_MAX : rope_tab_dirty_);
}

void Qwen4Engine::set_synthetic_context_len(int ctx_len) {
    if (ctx_len < 0 || ctx_len >= opts_.max_ctx - 1024) {
        throw std::runtime_error("set_synthetic_context_len out of range");
    }
    // Zero-init KV and pooled keys up to ctx_len so QSA indexer & sparse FA scan full ctx_len!
    for (auto & q : qsa_caches_) {
        if (q.k_cache.ptr)  HIP_CHECK(hipMemsetAsync(q.k_cache.ptr,  0, q.k_cache.bytes,  stream_));
        if (q.v_cache.ptr)  HIP_CHECK(hipMemsetAsync(q.v_cache.ptr,  0, q.v_cache.bytes,  stream_));
        if (q.k_pooled.ptr) HIP_CHECK(hipMemsetAsync(q.k_pooled.ptr, 0, q.k_pooled.bytes, stream_));
    }
    HIP_CHECK(hipStreamSynchronize(stream_));
    pos_ = ctx_len;
    mtp_pos_ = ctx_len;
    token_history_.assign(ctx_len, (int32_t)gguf_.ple().eos_token_id);
}

void Qwen4Engine::restore_recurrent_snapshot(int snap_idx) {
    // Zero-replay O(1) D2D restore of GDN + PLE state from token index `snap_idx` (0..2) -> ~85 us total!
    for (size_t il = 0; il < gdn_states_.size(); ++il) {
        auto & gs = gdn_states_[il];
        if (gs.ssm_state.ptr && gs.ssm_snaps.ptr) {
            HIP_CHECK(hipMemcpyAsync(
                gs.conv_state.ptr,
                gs.conv_snaps.as<float>() + (size_t)snap_idx * 3 * 8192,
                gs.conv_state.bytes, hipMemcpyDeviceToDevice, stream_));
            HIP_CHECK(hipMemcpyAsync(
                gs.ssm_state.ptr,
                gs.ssm_snaps.as<float>() + (size_t)snap_idx * 32 * 128 * 128,
                gs.ssm_state.bytes, hipMemcpyDeviceToDevice, stream_));
        }
    }
    if (d_ple_conv_snaps_.ptr) {
        HIP_CHECK(hipMemcpyAsync(
            d_ple_conv_hist_.ptr,
            d_ple_conv_snaps_.as<float>() + (size_t)snap_idx * 9 * 8192,
            d_ple_conv_hist_.bytes, hipMemcpyDeviceToDevice, stream_));
    }
}

// ============================================================================
// CPU Embedding & PLE N-Gram Hash Gather (Zero VRAM!)
// ============================================================================

void Qwen4Engine::gather_token_embd_cpu(const int32_t * tokens, int T, float * dst) {
    const int H = (int)gguf_.config().n_embd; // 2048
    const int nb = H / 256;
    for (int t = 0; t < T; ++t) {
        const int32_t tok = tokens[t];
        dequant_q5_k_row_host(h_tok_embd_ + (size_t)tok * nb, dst + (size_t)t * H, H);
    }
}

void Qwen4Engine::gather_ple_embd_cpu(const int32_t * tokens, int T, int pos0, float * dst) {
    if (!h_ple_embd_) return;
    const auto & ple = gguf_.ple();
    const int n_gram   = (int)ple.ngram_size;       // 3
    const int n_heads  = (int)ple.n_heads;          // 16
    const int per_gram = (int)ple.heads_per_ngram;  // 8
    const int head_dim = (int)ple.head_dim;         // 128
    const int nb_head  = head_dim / 32;             // 4 BlockIQ4_NL
    const int64_t eos  = (int64_t)ple.eos_token_id; // 248044

    for (int i = 0; i < T; ++i) {
        int64_t ctx[8];
        ctx[0] = tokens[i];
        bool cut = false;
        for (int s = 1; s < n_gram; ++s) {
            int64_t pred = -1;
            if (!cut) {
                if (i - s >= 0) {
                    pred = tokens[i - s];
                } else {
                    const int hist_idx = pos0 + i - s;
                    if (hist_idx >= 0 && hist_idx < (int)token_history_.size()) {
                        pred = token_history_[hist_idx];
                    }
                }
            }
            cut = cut || pred < 0 || pred == eos;
            ctx[s] = cut ? eos : pred;
        }

        float * out_tok = dst + (size_t)i * (n_heads * head_dim);
        for (int n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t)ctx[0] * ple.layer_multipliers[0];
            for (int j = 1; j < n; ++j) {
                mixed ^= (uint64_t)ctx[j] * ple.layer_multipliers[j];
            }
            const int base = (n - 2) * per_gram;
            for (int g = 0; g < per_gram; ++g) {
                const int h_i = base + g;
                const uint32_t row = (uint32_t)(mixed % ple.head_vocab_sizes[h_i] + ple.head_offsets[h_i]);
                dequant_iq4_nl_row_host(h_ple_embd_ + (size_t)row * nb_head,
                                        out_tok + h_i * head_dim, head_dim);
            }
        }
    }
}

// ============================================================================
// Per-kernel GPU profiler (QWEN4_KPROF=1)
// ============================================================================

void Qwen4Engine::set_kernel_profile(bool enable) {
    kp_.on = enable;
    kp_.active = false;
}

void Qwen4Engine::reset_kernel_profile() {
    kp_.acc.clear();
    kp_.steps.clear();
}

void Qwen4Engine::kp_begin(const std::string & phase) {
    if (!kp_.on) return;
    kp_.phase  = phase;
    kp_.n      = 0;
    kp_.active = true;
    kp_mark_impl("<begin>");
}

// hipEvents are not usable for this on Windows HIP (not recorded inside graphs, erratic eager timestamps), so a
// 1-thread kernel writes the GPU wall clock (100 MHz) into a slot after every kernel. Each stamp adds ~2 us of
// dispatch to the measured interval (engine-hip/microbench/ts_kernel_timing.hip).
void Qwen4Engine::kp_mark_impl(const char * tag) {
    if (kp_.d_ts.ptr == nullptr) {
        kp_.d_ts.alloc(KernelProfiler::kSlots * sizeof(uint64_t));
        kp_.h_ts.alloc(KernelProfiler::kSlots * sizeof(uint64_t));
        kp_.tag.assign(KernelProfiler::kSlots, nullptr);
        int khz = 0;
        HIP_CHECK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0));
        kp_.ts_khz = khz > 0 ? khz : 100000;
    }
    if (kp_.n >= KernelProfiler::kSlots) return;
    launch_timestamp(kp_.d_ts.as<uint64_t>() + kp_.n, stream_);
    kp_.tag[kp_.n++] = tag;
}

void Qwen4Engine::kp_end() {
    if (!kp_.active) return;
    kp_.active = false;
    HIP_CHECK(hipMemcpyAsync(kp_.h_ts.ptr, kp_.d_ts.ptr, kp_.n * sizeof(uint64_t), hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));
    const uint64_t * ts = kp_.h_ts.as<uint64_t>();
    auto & tags = kp_.acc[kp_.phase];
    double total = 0.0;
    for (size_t i = 1; i < kp_.n; ++i) {
        const double ms = (double)(ts[i] - ts[i - 1]) / (double)kp_.ts_khz;
        auto & a = tags[kp_.tag[i]];
        a.ms += ms;
        a.calls++;
        total += ms;
    }
    auto & st = kp_.steps[kp_.phase];
    st.ms += total;
    st.calls++;
}

// ============================================================================
// Decode-cycle timeline (QWEN4_CYCLE_PROF=1)
// ============================================================================
namespace {
enum CycleStamp : int {
    kCycStart = 0,      // host: cycle begins (before the first draft launch)
    kCycDraftDone,      // after the draft step(s) were submitted (per draft step)
    kCycDraftCands,     // after the draft candidate / argmax kernel (per draft step)
    kCycTrunkGraph,     // forward_trunk: right before the trunk graph launch (inputs uploaded)
    kCycTrunkDone,      // forward_trunk returned (graph + head submitted)
    kCycTargetCands,    // after the target candidate / argmax kernel
    kCycReadback,       // after the zero-copy readback kernels (candidates / argmax + drafts -> pinned host memory)
    kCycHostDecided,    // host: acceptance done, before the commit copies / snapshot restore
    kCycCount
};
const char * const kCycNames[kCycCount] = {"start", "draft", "draft_cands", "trunk_graph", "trunk_done",
                                           "target_cands", "readback", "host_decided"};
} // namespace

void Qwen4Engine::cp_stamp(int id) {
    if (!cp_.active) return;
    if (cp_.d_ts.ptr == nullptr) {
        cp_.d_ts.alloc(CycleProfiler::kSlots * sizeof(uint64_t));
        cp_.h_ts.alloc(CycleProfiler::kSlots * sizeof(uint64_t));
        cp_.id.assign(CycleProfiler::kSlots, 0);
        cp_.host_ms.assign(CycleProfiler::kSlots, 0.0);
        int khz = 0;
        HIP_CHECK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0));
        cp_.ts_khz = khz > 0 ? khz : 100000;
    }
    if (cp_.n >= CycleProfiler::kSlots) return;
    launch_timestamp(cp_.d_ts.as<uint64_t>() + cp_.n, stream_);
    cp_.id[cp_.n] = (uint8_t)id;
    cp_.host_ms[cp_.n] = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    cp_.n++;
}

// Per cycle (start .. next start), GPU clock: segment i = stamp(i) - previous stamp; host clock: same for the issue
// times. Segments named after the stamp that ends them, e.g. "trunk_done" = trunk graph + LM head on the GPU.
void Qwen4Engine::cp_report() {
    if (cp_.n < 2) { cp_.n = 0; return; }
    HIP_CHECK(hipStreamSynchronize(stream_));
    HIP_CHECK(hipMemcpy(cp_.h_ts.ptr, cp_.d_ts.ptr, cp_.n * sizeof(uint64_t), hipMemcpyDeviceToHost));
    const uint64_t * ts = cp_.h_ts.as<uint64_t>();
    std::vector<double> gpu[kCycCount], host[kCycCount], gtot, htot;
    std::vector<double> g_acc(kCycCount, 0.0), h_acc(kCycCount, 0.0);
    size_t c0 = SIZE_MAX;
    for (size_t i = 0; i < cp_.n; ++i) {
        if (cp_.id[i] == kCycStart) {
            if (c0 != SIZE_MAX) {
                g_acc[kCycStart] = (double)(ts[i] - ts[i - 1]) / cp_.ts_khz;          // tail: last stamp -> next start
                h_acc[kCycStart] = cp_.host_ms[i] - cp_.host_ms[i - 1];
                for (int k = 0; k < kCycCount; ++k) { gpu[k].push_back(g_acc[k]); host[k].push_back(h_acc[k]); }
                gtot.push_back((double)(ts[i] - ts[c0]) / cp_.ts_khz);
                htot.push_back(cp_.host_ms[i] - cp_.host_ms[c0]);
            }
            c0 = i;
            std::fill(g_acc.begin(), g_acc.end(), 0.0);
            std::fill(h_acc.begin(), h_acc.end(), 0.0);
            continue;
        }
        if (c0 == SIZE_MAX) continue;
        g_acc[cp_.id[i]] += (double)(ts[i] - ts[i - 1]) / cp_.ts_khz;
        h_acc[cp_.id[i]] += cp_.host_ms[i] - cp_.host_ms[i - 1];
    }
    cp_.n = 0;
    if (gtot.empty()) return;
    if (cp_.rows) {
        std::fprintf(stderr, "[cycprof] candidate rows %llu: overflow %llu (%.1f %%), mean %.0f candidates; per cycle: "
                             "readback wait %.3f ms, copy %.3f ms, dists+sample %.3f ms\n",
                     (unsigned long long)cp_.rows, (unsigned long long)cp_.overflow,
                     100.0 * cp_.overflow / cp_.rows, (double)cp_.cands / cp_.rows,
                     cp_.wait_ms / gtot.size(), cp_.raw_ms / gtot.size(), cp_.dist_ms / gtot.size());
    }
    cp_.rows = cp_.overflow = cp_.cands = 0;
    cp_.wait_ms = cp_.raw_ms = cp_.dist_ms = 0.0;
    auto med = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    auto mean = [](const std::vector<double> & v) {
        double s = 0.0;
        for (double x : v) s += x;
        return s / (double)v.size();
    };
    std::fprintf(stderr, "[cycprof] %zu cycles; ms per cycle (GPU clock / host issue clock), median | mean\n", gtot.size());
    std::fprintf(stderr, "[cycprof]   %-13s %7.3f | %7.3f   host %7.3f | %7.3f\n", "TOTAL",
                 med(gtot), mean(gtot), med(htot), mean(htot));
    for (int k = 1; k < kCycCount; ++k) {
        std::fprintf(stderr, "[cycprof]   %-13s %7.3f | %7.3f   host %7.3f | %7.3f\n", kCycNames[k],
                     med(gpu[k]), mean(gpu[k]), med(host[k]), mean(host[k]));
    }
    std::fprintf(stderr, "[cycprof]   %-13s %7.3f | %7.3f   host %7.3f | %7.3f   (commit + restore + next submit)\n",
                 "tail", med(gpu[kCycStart]), mean(gpu[kCycStart]), med(host[kCycStart]), mean(host[kCycStart]));
    std::fflush(stderr);
}

void Qwen4Engine::print_kernel_profile() const {
    for (const auto & [phase, tags] : kp_.acc) {
        const auto it = kp_.steps.find(phase);
        if (it == kp_.steps.end() || it->second.calls == 0) continue;
        const double steps   = (double)it->second.calls;
        const double step_us = 1000.0 * it->second.ms / steps;
        uint64_t launches = 0;
        for (const auto & kv : tags) launches += kv.second.calls;
        std::printf("\n[kprof] %s: %llu steps, %.1f us/step GPU (eager), %.1f events/step\n",
                    phase.c_str(), (unsigned long long)it->second.calls, step_us, (double)launches / steps);
        std::vector<std::pair<std::string, KernelProfiler::Acc>> rows(tags.begin(), tags.end());
        std::sort(rows.begin(), rows.end(), [](const auto & a, const auto & b) { return a.second.ms > b.second.ms; });
        std::printf("  %-26s %9s %10s %9s %6s\n", "tag", "calls/st", "us/step", "us/call", "%");
        for (const auto & [tag, a] : rows) {
            const double us = 1000.0 * a.ms / steps;
            std::printf("  %-26s %9.1f %10.1f %9.2f %5.1f%%\n", tag.c_str(), (double)a.calls / steps, us,
                        1000.0 * a.ms / (double)a.calls, 100.0 * us / step_us);
        }
        std::map<std::string, double> groups;
        for (const auto & [tag, a] : rows) groups[tag.substr(0, tag.find('.'))] += 1000.0 * a.ms / steps;
        std::printf("  groups:");
        for (const auto & [g, us] : groups) std::printf("  %s %.0f us (%.0f%%)", g.c_str(), us, 100.0 * us / step_us);
        std::printf("\n");
    }
}

// ============================================================================
// Forward Building Blocks
// ============================================================================

void Qwen4Engine::run_hc_mix(
    const float * d_res_hc,
    const DeviceBuffer & w_norm, const DeviceBuffer & w_down, GgmlType down_type,
    const DeviceBuffer & w_up, GgmlType up_type,
    bool has_inject, int T, bool norm_done)
{
    const auto & cfg = gguf_.config();
    const int H  = (int)cfg.n_embd;      // 2048
    const int C  = (int)cfg.hc_count;    // 4
    const int HC = H * C;                // 8192
    const int LR = (int)cfg.hc_lowrank;  // 256
    const int M_down = has_inject ? (LR + C) : LR;
    if (hc_pend_fin_) throw std::logic_error("run_hc_mix: pending fused HC post-combine");
    if (has_inject) {
        hc_inj_ = d_hc_lo_inj_.as<float>();
        hc_inj_stride_ = M_down;
    }

    // 1. Grouped RMSNorm over 4 streams -> xn_f32 [T, 8192] & xn_q8 [T, 256]
    //    (norm_done: already produced by launch_hc_post_combine_rmsnorm_q8)
    if (!norm_done) {
        launch_rmsnorm_q8_1(d_res_hc, w_norm.as<float>(),
                            d_hc_xn_f32_.as<float>(), d_hc_xn_q8_.as<BlockQ8_1>(),
                            H, C, T, cfg.rms_norm_eps, H, stream_);
        kp_mark("hcmix.norm");
    }

    // 2. lo_inject = (W_down @ xn_q8) * (1 / 4)
    launch_gemv_auto(down_type, w_down.ptr, d_hc_xn_q8_.as<BlockQ8_1>(),
                     d_hc_lo_inj_.as<float>(), M_down, HC, T, 0.25f, stream_);
    kp_mark("hcmix.down_gemv");

    // 3. gate = W_up @ silu(lo)
    if (up_type == GgmlType::Q6_K) {
        launch_gemv_q6_k_shortk256(w_up.as<BlockQ6_K>(), d_hc_lo_inj_.as<float>(),
                                   ptr_hc_gate(), HC, T, M_down, true, stream_);
        kp_mark("hcmix.up_gemv");
    } else {
        launch_quantize_q8_1(d_hc_lo_inj_.as<float>(), d_hc_lo_q8_.as<BlockQ8_1>(),
                             LR, T, stream_, M_down, true);
        kp_mark("hcmix.up_quant");
        launch_gemv_auto(up_type, w_up.ptr, d_hc_lo_q8_.as<BlockQ8_1>(),
                         ptr_hc_gate(), HC, LR, T, 1.0f, stream_);
        kp_mark("hcmix.up_gemv");
    }

    // 4. mixed = 0.25 * sum_c xn[c] * sigmoid(gate[c]) -> d_cur_f32_ & d_cur_q8_
    launch_hc_pre_gated(d_hc_xn_f32_.as<float>(), ptr_hc_gate(),
                        d_cur_f32_.as<float>(), d_cur_q8_.as<BlockQ8_1>(),
                        H, C, T, stream_);
    kp_mark("hcmix.pre_gated");
}

void Qwen4Engine::run_hc_mix_fused(const DeviceBuffer & w_norm, const DeviceBuffer & w_down, const DeviceBuffer & w_up,
                                   int T, int fin_idx) {
    const auto & cfg = gguf_.config();
    const int H  = (int)cfg.n_embd;
    const int C  = (int)cfg.hc_count;
    const int LR = (int)cfg.hc_lowrank;
    float * fin = d_hc_fin_[fin_idx].as<float>();
    const float * fin_prev = hc_pend_fin_;
    if (fin_prev == fin) throw std::logic_error("run_hc_mix_fused: pending inject aliases the output buffer");
    const float * bo = fin_prev ? d_branch_out_.as<float>() : nullptr;
    launch_hc_mix_down_fused(d_res_hc_.as<float>(), bo, fin_prev, w_norm.as<float>(), w_down.as<BlockQ8_0>(),
                             H, C, LR, T, stream_);
    kp_mark("hcmix.fused_down");
    launch_hc_mix_up_fused(d_res_hc_.as<float>(), bo, fin_prev, w_norm.as<float>(), w_up.as<BlockQ6_K>(),
                           fin, d_cur_f32_.as<float>(), d_cur_q8_.as<BlockQ8_1>(), H, C, LR, T, cfg.rms_norm_eps, stream_);
    kp_mark("hcmix.fused_up");
    hc_pend_fin_ = nullptr;
    hc_inj_ = fin;
    hc_inj_stride_ = LR + 2 * C;
}

void Qwen4Engine::hc_flush_pending(int T) {
    if (!hc_pend_fin_) return;
    const auto & cfg = gguf_.config();
    const int LR = (int)cfg.hc_lowrank;
    launch_hc_post_combine(d_res_hc_.as<float>(), d_branch_out_.as<float>(), hc_pend_fin_, LR + 2 * (int)cfg.hc_count, LR,
                           (int)cfg.n_embd, (int)cfg.hc_count, T, stream_);
    kp_mark("hc.post_combine");
    hc_pend_fin_ = nullptr;
}

void Qwen4Engine::run_cached_moe_dma(int il, int T) {
    const auto & L = layers_[il];
    const int n_used = (int)gguf_.config().n_expert_used; // 8
    const int total_slots = T * n_used;

    // Wait ONLY on the router D2H event (GPU is simultaneously busy executing Shared Expert on stream_!)
    HIP_CHECK(hipEventSynchronize(ev_router_));

    const int32_t * ids = h_router_ids_pin_.as<int32_t>();
    void ** h_ptrs = h_exp_ptrs_pin_.as<void *>();
    void ** h_g = h_ptrs + 0 * kCachedPtrStride;
    void ** h_u = h_ptrs + 1 * kCachedPtrStride;
    void ** h_d = h_ptrs + 2 * kCachedPtrStride;

    const auto * host_g_base = L.ffn_gate_exps_host.as<uint8_t>();
    const auto * host_u_base = L.ffn_up_exps_host.as<uint8_t>();
    const auto * host_d_base = L.ffn_down_exps_host.as<uint8_t>();
    auto * cache_g_base = moe_cache_.d_gate_pool.as<uint8_t>();
    auto * cache_u_base = moe_cache_.d_up_pool.as<uint8_t>();
    auto * cache_d_base = moe_cache_.d_down_pool.as<uint8_t>();

    bool any_dma = false;
    for (int s = 0; s < total_slots; ++s) {
        const int exp_id = ids[s];
        bool hit = false;
        const int cslot = moe_cache_.find_or_evict(il, exp_id, hit);
        uint8_t * dst_g = cache_g_base + (size_t)cslot * moe_cache_.gate_exp_bytes;
        uint8_t * dst_u = cache_u_base + (size_t)cslot * moe_cache_.up_exp_bytes;
        uint8_t * dst_d = cache_d_base + (size_t)cslot * moe_cache_.down_exp_bytes;
        if (hit) {
            stats_.moe_cache_hits++;
        } else {
            stats_.moe_cache_misses++;
            any_dma = true;
            HIP_CHECK(hipMemcpyAsync(dst_g, host_g_base + (size_t)exp_id * moe_cache_.gate_exp_bytes,
                                     moe_cache_.gate_exp_bytes, hipMemcpyHostToDevice, dma_stream_));
            HIP_CHECK(hipMemcpyAsync(dst_u, host_u_base + (size_t)exp_id * moe_cache_.up_exp_bytes,
                                     moe_cache_.up_exp_bytes, hipMemcpyHostToDevice, dma_stream_));
            HIP_CHECK(hipMemcpyAsync(dst_d, host_d_base + (size_t)exp_id * moe_cache_.down_exp_bytes,
                                     moe_cache_.down_exp_bytes, hipMemcpyHostToDevice, dma_stream_));
        }
        h_g[s] = dst_g;
        h_u[s] = dst_u;
        h_d[s] = dst_d;
    }

    if (any_dma) {
        HIP_CHECK(hipMemcpyAsync(d_exp_ptrs_.ptr, h_exp_ptrs_pin_.ptr,
                                 3 * kCachedPtrStride * sizeof(void *), hipMemcpyHostToDevice, dma_stream_));
        HIP_CHECK(hipEventRecord(ev_dma_, dma_stream_));
        HIP_CHECK(hipStreamWaitEvent(stream_, ev_dma_, 0));
    } else {
        // Zero cache misses in this layer: bypass dma_stream_ cross-stream barrier completely!
        HIP_CHECK(hipMemcpyAsync(d_exp_ptrs_.ptr, h_exp_ptrs_pin_.ptr,
                                 3 * kCachedPtrStride * sizeof(void *), hipMemcpyHostToDevice, stream_));
    }
}

void Qwen4Engine::prefetch_moe_layer_async(int il, int buf_idx) {
    const auto & L = layers_[il];
    const size_t slot_off = (size_t)buf_idx * 256;
    const size_t g_bytes  = (size_t)256 * moe_cache_.gate_exp_bytes;
    const size_t u_bytes  = (size_t)256 * moe_cache_.up_exp_bytes;
    const size_t d_bytes  = (size_t)256 * moe_cache_.down_exp_bytes;

    HIP_CHECK(hipMemcpyAsync(
        moe_cache_.d_gate_pool.as<uint8_t>() + slot_off * moe_cache_.gate_exp_bytes,
        L.ffn_gate_exps_host.ptr, g_bytes, hipMemcpyHostToDevice, dma_stream_));
    HIP_CHECK(hipMemcpyAsync(
        moe_cache_.d_up_pool.as<uint8_t>() + slot_off * moe_cache_.up_exp_bytes,
        L.ffn_up_exps_host.ptr, u_bytes, hipMemcpyHostToDevice, dma_stream_));
    HIP_CHECK(hipMemcpyAsync(
        moe_cache_.d_down_pool.as<uint8_t>() + slot_off * moe_cache_.down_exp_bytes,
        L.ffn_down_exps_host.ptr, d_bytes, hipMemcpyHostToDevice, dma_stream_));
    HIP_CHECK(hipEventRecord(ev_prefill_dma_[buf_idx], dma_stream_));
}

void Qwen4Engine::run_cached_moe(int il, int T, bool router_already_copied) {
    const int n_used = (int)gguf_.config().n_expert_used;
    if (!router_already_copied) {
        HIP_CHECK(hipMemcpyAsync(h_router_ids_pin_.ptr, d_router_ids_.ptr,
                                 (size_t)T * n_used * sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipEventRecord(ev_router_, stream_));
    }
    run_cached_moe_dma(il, T);

    const auto * d_g = d_exp_ptrs_.as<const BlockIQ4_XS *>() + 0 * kCachedPtrStride;
    const auto * d_u = d_exp_ptrs_.as<const BlockIQ4_XS *>() + 1 * kCachedPtrStride;
    const auto * d_d = d_exp_ptrs_.as<const BlockQ4_K *>()   + 2 * kCachedPtrStride;

    launch_moe_iq4_xs_swiglu_q8_ptrs(d_g, d_u, d_cur_q8_.as<BlockQ8_1>(),
                                     d_moe_act_q8_.as<BlockQ8_1>(), 512, 2048, n_used, T, stream_);
    launch_moe_q4_k_down_reduce_ptrs(d_d, d_moe_act_q8_.as<BlockQ8_1>(),
                                     d_router_ews_.as<float>(), d_shexp_out_.as<float>(),
                                     d_branch_out_.as<float>(), 2048, 512, n_used, T, stream_);
}

void Qwen4Engine::run_layer_pre_router(int il, int pos0, int T, const int32_t * d_pos0, bool save_snaps,
                                       bool copy_router_d2h, bool attn_norm_done) {
    const auto & cfg = gguf_.config();
    const auto & L   = layers_[il];
    const int H = (int)cfg.n_embd;      // 2048
    const int C = (int)cfg.hc_count;    // 4
    const int LR = (int)cfg.hc_lowrank; // 256
    const int top_k_blocks = (int)(cfg.idx_top_k / 4); // 512
    const bool hcf = hc_fused_ok(L, T);           // fused HC mixers (ffn always, attn unless PLE layer)
    const bool hcf_attn = hcf && !L.is_ple;
    if (!hcf_attn) hc_flush_pending(T);          // the PLE inject and the old mixer read d_res_hc_

    // 0. Layer-1 PLE N-gram Engram injection (BEFORE hc_attn_mix!)
    if (L.is_ple) {
        launch_gemv_bf16(L.ple_key.as<uint16_t>(),   d_ple_emb_.as<float>(), ptr_ple_key(), 8192, H, T, stream_);
        kp_mark("ple.key_gemv");
        launch_gemv_bf16(L.ple_value.as<uint16_t>(), d_ple_emb_.as<float>(), d_ple_val_.as<float>(), H,    H, T, stream_);
        kp_mark("ple.value_gemv");
        launch_ple_inject(ptr_ple_key(), d_ple_val_.as<float>(),
                          L.ple_norm_key.as<float>(), L.ple_norm_query.as<float>(), L.ple_norm_conv.as<float>(),
                          L.ple_conv1d.as<uint16_t>(), d_ple_conv_hist_.as<float>(), d_res_hc_.as<float>(),
                          T, cfg.rms_norm_eps, stream_,
                          (save_snaps && T > 1) ? d_ple_conv_snaps_.as<float>() : nullptr);
        kp_mark("ple.inject");
    }

    // 1. Attention HC Pre-Mix
    if (attn_norm_done && L.is_ple) throw std::runtime_error("run_layer_pre_router: PLE layer can't take a pre-computed norm");
    if (hcf_attn) {
        // attn_norm_done is irrelevant here: the previous layer deferred its post-combine (hc_pend_fin_) instead
        run_hc_mix_fused(L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, T, 0);
    } else {
        run_hc_mix(d_res_hc_.as<float>(),
                   L.hc_attn_norm, L.hc_attn_down_inject, L.hc_down_type,
                   L.hc_attn_up, L.hc_up_type, true, T, attn_norm_done);
    }

    // 2. Token Mixer: GDN (30 layers) or QSA + Lightning Indexer (10 trunk + blk.40)
    if (L.is_recurrent) {
        launch_gemv_q5_k(L.attn_qkv_gate.as<BlockQ5_K>(), d_cur_q8_.as<BlockQ8_1>(),
                         ptr_qkvz(), 12288, H, T, 1.0f, stream_);
        kp_mark("gdn.qkvz_gemv");
        launch_gemv_q8_0(L.ssm_beta_alpha.as<BlockQ8_0>(), d_cur_q8_.as<BlockQ8_1>(),
                         d_ba_.as<float>(), 64, H, T, 1.0f, stream_);
        kp_mark("gdn.ba_gemv");
        launch_gdn_conv1d_silu_l2(ptr_qkvz(), gdn_states_[il].conv_state.as<float>(),
                                  L.ssm_conv1d.as<float>(), ptr_qkv_conv(), T, cfg.rms_norm_eps, stream_,
                                  (save_snaps && T > 1) ? gdn_states_[il].conv_snaps.as<float>() : nullptr);
        kp_mark("gdn.conv");
        launch_gdn_delta_step_norm_gate(ptr_qkv_conv(), ptr_qkvz(), d_ba_.as<float>(),
                                        L.ssm_dt.as<float>(), L.ssm_a.as<float>(), L.ssm_norm.as<float>(),
                                        gdn_states_[il].ssm_state.as<float>(), d_attn_out_q8_.as<BlockQ8_1>(),
                                        T, cfg.rms_norm_eps, stream_,
                                        (save_snaps && T > 1) ? gdn_states_[il].ssm_snaps.as<float>() : nullptr);
        kp_mark("gdn.delta_step");
        launch_gemv_q8_0(L.ssm_out.as<BlockQ8_0>(), d_attn_out_q8_.as<BlockQ8_1>(),
                         d_branch_out_.as<float>(), H, 4096, T, 1.0f, stream_);
        kp_mark("gdn.out_gemv");
    } else {
        auto & qc = qsa_caches_[il];
        launch_gemv_bf16(L.idx_k_proj.as<uint16_t>(), d_cur_f32_.as<float>(), d_idx_k_.as<float>(), 128, H, T, stream_);
        kp_mark("qsa.idx_k_gemv");
        launch_gemv_bf16(L.idx_q_proj.as<uint16_t>(), d_cur_f32_.as<float>(), d_idx_q_.as<float>(), 512, H, T, stream_);
        kp_mark("qsa.idx_q_gemv");
        if (T <= kIdxBatch) {
            launch_qsa_indexer_update_and_select(
                d_idx_k_.as<float>(), d_idx_q_.as<float>(),
                L.idx_k_norm.as<float>(), L.idx_q_norm.as<float>(),
                qc.k_raw_ring.as<uint16_t>(), qc.k_pooled.as<uint16_t>(),
                d_idx_scores_.as<float>(), d_idx_sel_.as<int32_t>(),
                pos0, T, top_k_blocks, cfg.rope_freq_base, cfg.rms_norm_eps, stream_,
                d_pos0, d_pos0 ? opts_.max_ctx : 0, d_rope_tab_.as<int32_t>());
            kp_mark("qsa.indexer");
        } else {
            for (int sub = 0; sub < T; sub += kIdxBatch) {
                const int st = std::min(kIdxBatch, T - sub);
                launch_qsa_indexer_update_and_select(
                    d_idx_k_.as<float>() + (size_t)sub * 128,
                    d_idx_q_.as<float>() + (size_t)sub * 512,
                    L.idx_k_norm.as<float>(), L.idx_q_norm.as<float>(),
                    qc.k_raw_ring.as<uint16_t>(), qc.k_pooled.as<uint16_t>(),
                    d_idx_scores_.as<float>(),
                    d_idx_sel_.as<int32_t>() + (size_t)sub * top_k_blocks,
                    pos0 + sub, st, top_k_blocks, cfg.rope_freq_base, cfg.rms_norm_eps, stream_,
                    nullptr, 0, d_rope_tab_.as<int32_t>());
                kp_mark("qsa.indexer");
            }
        }

        launch_gemv_auto(L.attn_type, L.attn_q.ptr, d_cur_q8_.as<BlockQ8_1>(), ptr_q_full(), 8192, H, T, 1.0f, stream_);
        kp_mark("qsa.q_gemv");
        launch_gemv_auto(L.attn_type, L.attn_k.ptr, d_cur_q8_.as<BlockQ8_1>(), d_k_in_.as<float>(),   512,  H, T, 1.0f, stream_);
        kp_mark("qsa.k_gemv");
        launch_gemv_auto(L.attn_type, L.attn_v.ptr, d_cur_q8_.as<BlockQ8_1>(), d_v_in_.as<float>(),   512,  H, T, 1.0f, stream_);
        kp_mark("qsa.v_gemv");

        launch_qsa_qkv_prep_store(
            ptr_q_full(), d_k_in_.as<float>(), d_v_in_.as<float>(),
            L.attn_q_norm.as<float>(), L.attn_k_norm.as<float>(),
            ptr_q_rot(), ptr_q_gate(),
            qc.k_cache.ptr, qc.v_cache.ptr, opts_.kv_type,
            pos0, T, opts_.max_ctx, cfg.rope_freq_base, cfg.rms_norm_eps, stream_, d_pos0, d_rope_tab_.as<int32_t>());
        kp_mark("qsa.qkv_prep");

        launch_qsa_sparse_flash_attn_gate_q8(
            ptr_q_rot(), ptr_q_gate(),
            qc.k_cache.ptr, qc.v_cache.ptr, opts_.kv_type,
            d_idx_sel_.as<int32_t>(), d_attn_out_q8_.as<BlockQ8_1>(),
            pos0, T, opts_.max_ctx, top_k_blocks, stream_, d_pos0);
        kp_mark("qsa.attn");

        launch_gemv_auto(L.attn_type, L.attn_output.ptr, d_attn_out_q8_.as<BlockQ8_1>(),
                         d_branch_out_.as<float>(), H, 4096, T, 1.0f, stream_);
        kp_mark("qsa.out_gemv");
    }

    // 3. + 4. Attention HC Post-Combine + FFN HC Pre-Mix
    if (hcf) {
        if (hcf_attn && hc_defer_) {
            hc_pend_fin_ = hc_inj_; // attn post-combine is applied inside the fused FFN mixer
        } else {                // PLE layer: old attn mixer -> plain post-combine
            launch_hc_post_combine(d_res_hc_.as<float>(), d_branch_out_.as<float>(),
                                   hc_inj_, hc_inj_stride_, LR, H, C, T, stream_);
            kp_mark("hc.post_combine");
        }
        run_hc_mix_fused(L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, T, 1);
    } else {
        if (fuse_) {
            launch_hc_post_combine_rmsnorm_q8(d_res_hc_.as<float>(), d_branch_out_.as<float>(),
                                              hc_inj_, hc_inj_stride_, LR,
                                              L.hc_ffn_norm.as<float>(), d_hc_xn_f32_.as<float>(), d_hc_xn_q8_.as<BlockQ8_1>(),
                                              H, C, T, cfg.rms_norm_eps, stream_);
            kp_mark("hc.post_combine_norm");
        } else {
            launch_hc_post_combine(d_res_hc_.as<float>(), d_branch_out_.as<float>(),
                                   hc_inj_, hc_inj_stride_, LR, H, C, T, stream_);
            kp_mark("hc.post_combine");
        }
        run_hc_mix(d_res_hc_.as<float>(),
                   L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_down_type,
                   L.hc_ffn_up, L.hc_up_type, true, T, /*norm_done=*/fuse_);
    }

    // 5. Launch MoE Router FIRST so non-resident layers overlap router D2H + LRU + PCIe DMA with Shared Expert!
    if (fuse_router_ && T <= 4) { // prefill (T > 4): the 2-kernel router is faster
        const bool gate_fused = shexp_gate_fused(L, T);
        launch_moe_router_fused(L.ffn_gate_inp.as<float>(), d_cur_f32_.as<float>(),
                                d_router_logits_.as<float>(), d_router_ids_.as<int32_t>(), d_router_ews_.as<float>(),
                                gate_fused ? L.ffn_gate_inp_shexp.as<float>() : nullptr,
                                gate_fused ? d_shexp_gate_.as<float>() : nullptr,
                                H, (int)cfg.n_expert, T, stream_);
    } else {
        launch_moe_router_topk8(L.ffn_gate_inp.as<float>(), d_cur_f32_.as<float>(),
                                d_router_logits_.as<float>(), d_router_ids_.as<int32_t>(),
                                d_router_ews_.as<float>(), H, (int)cfg.n_expert, T, stream_);
    }
    kp_mark("moe.router");
    if (!L.moe_resident && copy_router_d2h) {
        HIP_CHECK(hipMemcpyAsync(h_router_ids_pin_.ptr, d_router_ids_.ptr,
                                 (size_t)T * cfg.n_expert_used * sizeof(int32_t),
                                 hipMemcpyDeviceToHost, stream_));
    }
}

void Qwen4Engine::run_layer_shexp(int il, int T) {
    const auto & cfg = gguf_.config();
    const auto & L   = layers_[il];
    const int H = (int)cfg.n_embd;

    if (L.shexp_type == GgmlType::Q8_0) {
        launch_gemv_q8_0_swiglu(L.ffn_gate_shexp.as<BlockQ8_0>(), L.ffn_up_shexp.as<BlockQ8_0>(),
                                d_cur_q8_.as<BlockQ8_1>(), nullptr,
                                d_shexp_mid_q8_.as<BlockQ8_1>(), 512, H, T, stream_);
        kp_mark("shexp.gate_up");
    } else {
        launch_gemv_q5_k_swiglu(L.ffn_gate_shexp.as<BlockQ5_K>(), L.ffn_up_shexp.as<BlockQ5_K>(),
                                d_cur_q8_.as<BlockQ8_1>(), nullptr,
                                d_shexp_mid_q8_.as<BlockQ8_1>(), 512, H, T, stream_);
        kp_mark("shexp.gate_up");
    }
    launch_gemv_auto(L.shexp_type, L.ffn_down_shexp.ptr, d_shexp_mid_q8_.as<BlockQ8_1>(),
                     d_shexp_out_.as<float>(), H, 512, T, 1.0f, stream_);
    kp_mark("shexp.down_gemv");
    if (!shexp_gate_fused(L, T)) { // fused: the MoE down kernel applies sigmoid(gate logit from the router)
        launch_shexp_gate_scale(L.ffn_gate_inp_shexp.as<float>(), d_cur_f32_.as<float>(),
                                d_shexp_out_.as<float>(), H, T, stream_);
        kp_mark("shexp.gate_scale");
    }
}

void Qwen4Engine::run_layer_post_moe(int il, int T) {
    const auto & cfg = gguf_.config();
    const int H  = (int)cfg.n_embd;
    const int C  = (int)cfg.hc_count;
    const int LR = (int)cfg.hc_lowrank;
    const int n_used = (int)cfg.n_expert_used;
    const auto * d_g = d_exp_ptrs_.as<const BlockIQ4_XS *>() + 0 * kCachedPtrStride;
    const auto * d_u = d_exp_ptrs_.as<const BlockIQ4_XS *>() + 1 * kCachedPtrStride;
    const auto * d_d = d_exp_ptrs_.as<const BlockQ4_K *>()   + 2 * kCachedPtrStride;

    launch_moe_iq4_xs_swiglu_q8_ptrs(d_g, d_u, d_cur_q8_.as<BlockQ8_1>(),
                                     d_moe_act_q8_.as<BlockQ8_1>(), 512, H, n_used, T, stream_);
    launch_moe_q4_k_down_reduce_ptrs(d_d, d_moe_act_q8_.as<BlockQ8_1>(),
                                     d_router_ews_.as<float>(), d_shexp_out_.as<float>(),
                                     d_branch_out_.as<float>(), H, 512, n_used, T, stream_);
    launch_hc_post_combine(d_res_hc_.as<float>(), d_branch_out_.as<float>(),
                           hc_inj_, hc_inj_stride_, LR, H, C, T, stream_);
}

void Qwen4Engine::run_layer(int il, int pos0, int T, bool /*is_mtp_layer*/,
                            const int32_t * d_pos0, bool save_snaps,
                            bool attn_norm_done, const DeviceBuffer * next_attn_norm) {
    const auto & cfg = gguf_.config();
    const auto & L   = layers_[il];
    const int H  = (int)cfg.n_embd;
    const int C  = (int)cfg.hc_count;
    const int LR = (int)cfg.hc_lowrank;

    run_layer_pre_router(il, pos0, T, d_pos0, save_snaps, true, attn_norm_done);
    if (!L.moe_resident) {
        HIP_CHECK(hipEventRecord(ev_router_, stream_));
    }
    run_layer_shexp(il, T);

    if (L.moe_resident) {
        if (L.moe_gate_type == GgmlType::IQ4_XS) {
            if (T > 4) {
                launch_moe_prefill_grouped(
                    L.ffn_gate_exps_gpu.as<BlockIQ4_XS>(), L.ffn_up_exps_gpu.as<BlockIQ4_XS>(),
                    L.ffn_down_exps_gpu.as<BlockQ4_K>(),
                    d_cur_q8_.as<BlockQ8_1>(), d_router_ids_.as<int32_t>(), d_router_ews_.as<float>(),
                    d_shexp_out_.as<float>(), d_moe_act_q8_.as<BlockQ8_1>(), d_branch_out_.as<float>(),
                    d_exp_counts_.as<int32_t>(), d_exp_offsets_.as<int32_t>(), d_grouped_slots_.as<int32_t>(),
                    512, H, (int)cfg.n_expert, (int)cfg.n_expert_used, T, stream_);
                kp_mark("moe.prefill_grouped");
            } else {
                if (T > 1 && moe_dedup_) {
                    launch_moe_iq4_xs_swiglu_q8_dedup(
                        L.ffn_gate_exps_gpu.as<BlockIQ4_XS>(), L.ffn_up_exps_gpu.as<BlockIQ4_XS>(),
                        d_cur_q8_.as<BlockQ8_1>(), d_router_ids_.as<int32_t>(),
                        d_moe_act_q8_.as<BlockQ8_1>(), 512, H, (int)cfg.n_expert_used, T, stream_);
                    kp_mark("moe.gate_up");
                } else {
                    // T=1..4: per-(token, expert) kernel (register-LUT v2 is faster than the dedup kernel)
                    launch_moe_iq4_xs_swiglu_q8(
                        L.ffn_gate_exps_gpu.as<BlockIQ4_XS>(), L.ffn_up_exps_gpu.as<BlockIQ4_XS>(),
                        d_cur_q8_.as<BlockQ8_1>(), d_router_ids_.as<int32_t>(),
                        d_moe_act_q8_.as<BlockQ8_1>(), 512, H, (int)cfg.n_expert_used, T, stream_);
                    kp_mark("moe.gate_up");
                }
                launch_moe_q4_k_down_reduce(
                    L.ffn_down_exps_gpu.as<BlockQ4_K>(), d_moe_act_q8_.as<BlockQ8_1>(),
                    d_router_ids_.as<int32_t>(), d_router_ews_.as<float>(),
                    d_shexp_out_.as<float>(), d_branch_out_.as<float>(),
                    H, 512, (int)cfg.n_expert_used, T, stream_,
                    shexp_gate_fused(L, T) ? d_shexp_gate_.as<float>() : nullptr);
                kp_mark("moe.down");
            }
        } else {
            launch_moe_q5_k_swiglu_q8(
                L.ffn_gate_exps_gpu.as<BlockQ5_K>(), L.ffn_up_exps_gpu.as<BlockQ5_K>(),
                d_cur_q8_.as<BlockQ8_1>(), d_router_ids_.as<int32_t>(),
                d_moe_act_q8_.as<BlockQ8_1>(), 512, H, (int)cfg.n_expert_used, T, stream_);
            kp_mark("moe.gate_up");
            launch_moe_q5_k_down_reduce(
                L.ffn_down_exps_gpu.as<BlockQ5_K>(), d_moe_act_q8_.as<BlockQ8_1>(),
                d_router_ids_.as<int32_t>(), d_router_ews_.as<float>(),
                d_shexp_out_.as<float>(), d_branch_out_.as<float>(),
                H, 512, (int)cfg.n_expert_used, T, stream_);
            kp_mark("moe.down");
        }
        // next_attn_norm is always &layers_[il + 1].hc_attn_norm (resident loop, next layer not PLE)
        if (hc_defer_ && next_attn_norm && il + 1 < (int)layers_.size() && hc_fused_ok(L, T) && hc_fused_ok(layers_[il + 1], T)) {
            hc_pend_fin_ = hc_inj_; // deferred: the next layer's fused attn mixer applies this post-combine
        } else if (next_attn_norm) {
            launch_hc_post_combine_rmsnorm_q8(d_res_hc_.as<float>(), d_branch_out_.as<float>(),
                                              hc_inj_, hc_inj_stride_, LR,
                                              next_attn_norm->as<float>(), d_hc_xn_f32_.as<float>(), d_hc_xn_q8_.as<BlockQ8_1>(),
                                              H, C, T, cfg.rms_norm_eps, stream_);
            kp_mark("hc.post_combine_norm");
        } else {
            launch_hc_post_combine(d_res_hc_.as<float>(), d_branch_out_.as<float>(),
                                   hc_inj_, hc_inj_stride_, LR, H, C, T, stream_);
            kp_mark("hc.post_combine");
        }
    } else {
        if (next_attn_norm) throw std::runtime_error("run_layer: fused next norm needs a resident MoE layer");
        run_cached_moe_dma(il, T);
        run_layer_post_moe(il, T);
    }
}

// ============================================================================
// Public Forward & Generation APIs
// ============================================================================

void Qwen4Engine::forward_trunk(const int32_t * tokens, int T, bool compute_logits, bool logits_last_only,
                                const int32_t * d_tokens, const float * const * emb_rows) {
    if (T < 1 || T > kPrefillT) throw std::runtime_error("forward_trunk: T out of range");
    const auto & cfg = gguf_.config();
    const int n_trunk = (int)cfg.n_layer_main();
    const int n_res   = stats_.n_resident_moe_layers;
    const int H = (int)cfg.n_embd;
    const int C = (int)cfg.hc_count;
    const int pos0 = pos_;
    const bool allow_graph  = use_hip_graph_ && (T <= kMaxT) && !kp_.on;
    const bool save_snaps   = (T > 1) && (T <= kMaxT) && (layers_.size() > (size_t)n_trunk);
    const bool use_bulk_moe = (T >= kBulkMoeThreshold) && (n_res < n_trunk) && (moe_cache_.n_slots >= 512);

    auto now_ms = []() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };

    const bool dev_inputs = d_tokens != nullptr && T <= kMaxT && gpu_decode_inputs() && emb_rows == nullptr;
    double t_c0 = profile_enabled_ ? now_ms() : 0.0;
    if (dev_inputs) {
        // Tokens are on the device (e.g. MTP drafts): token_embd rows and PLE rows are gathered on the GPU, only
        // pos0 and the two tokens before it come from the host (ring slot, no host sync: every decode cycle syncs
        // at least once before the slot comes round again).
        kp_begin("trunk T=" + std::to_string(T));
        int32_t * slot = h_small_pin_.as<int32_t>() + 4 * (small_ring_++ & 3);
        auto hist = [&](int idx) { return (idx >= 0 && idx < (int)token_history_.size()) ? token_history_[idx] : -1; };
        slot[0] = pos0;
        slot[1] = hist(pos0 - 2);
        slot[2] = hist(pos0 - 1);
        const int32_t * slot_dev = static_cast<const int32_t *>(dev_ptr(h_small_pin_)) + (slot - h_small_pin_.as<int32_t>());
        const void * src[2] = {slot_dev, slot_dev + 1};
        void * dst[2]       = {d_pos0_.ptr, d_ple_hist_.ptr};
        const size_t nb[2]  = {sizeof(int32_t), 2 * sizeof(int32_t)};
        launch_copy_from_host(src, dst, nb, 2, stream_);
        launch_get_rows_q5_k(d_tok_embd_.as<BlockQ5_K>(), d_tokens, d_emb_.as<float>(), H, T, stream_);
        PleGatherArgs a = ple_args_;
        a.tokens = d_tokens;
        a.hist   = d_ple_hist_.as<int32_t>();
        a.out    = d_ple_emb_.as<float>();
        launch_ple_gather(a, (int)gguf_.ple().n_heads, T, stream_);
    } else {
    // 1. CPU embedding & PLE gather into pinned memory -> race-free H2D
    HIP_CHECK(hipStreamSynchronize(stream_));
    gather_token_embd_cpu(tokens, T, h_emb_pin_.as<float>());
    if (emb_rows) {
        for (int t = 0; t < T; ++t) {
            if (emb_rows[t]) std::memcpy(h_emb_pin_.as<float>() + (size_t)t * H, emb_rows[t], (size_t)H * sizeof(float));
        }
    }
    gather_ple_embd_cpu(tokens, T, pos0, h_ple_pin_.as<float>());

    kp_begin("trunk T=" + std::to_string(T));
    if (T <= kMaxT && zero_copy_upload_) {
        // Decode / verify: one zero-copy kernel uploads embeddings, PLE rows and pos0 (SDMA H2D costs 110-200 us each).
        h_small_pin_.as<int32_t>()[0] = pos0;
        const void * src[3] = {dev_ptr(h_emb_pin_), dev_ptr(h_small_pin_), dev_ptr(h_ple_pin_)};
        void * dst[3]       = {d_emb_.ptr, d_pos0_.ptr, d_ple_emb_.ptr};
        const size_t nb[3]  = {(size_t)T * H * sizeof(float), sizeof(int32_t), (size_t)T * H * sizeof(float)};
        launch_copy_from_host(src, dst, nb, h_ple_embd_ ? 3 : 2, stream_);
    } else {
        HIP_CHECK(hipMemcpyAsync(d_emb_.ptr, h_emb_pin_.ptr, (size_t)T * H * sizeof(float), hipMemcpyHostToDevice, stream_));
        if (h_ple_embd_) {
            HIP_CHECK(hipMemcpyAsync(d_ple_emb_.ptr, h_ple_pin_.ptr, (size_t)T * H * sizeof(float), hipMemcpyHostToDevice, stream_));
        }
        if (allow_graph) {
            HIP_CHECK(hipMemcpyAsync(d_pos0_.ptr, &pos0, sizeof(int32_t), hipMemcpyHostToDevice, stream_));
        }
    }
    }
    kp_mark("copy.h2d_emb");
    if (profile_enabled_) prof_.cpu_gather_ms += now_ms() - t_c0;

    // For bulk prefill (T >= 32), start double-buffered full-layer PCIe DMA of the first 2 non-resident
    // layers NOW so they transfer 100% FOR FREE while the GPU executes blk.0..n_res-1!
    if (use_bulk_moe) {
        HIP_CHECK(hipEventRecord(ev_prefill_start_, stream_));
        HIP_CHECK(hipStreamWaitEvent(dma_stream_, ev_prefill_start_, 0));
        prefetch_moe_layer_async(n_res, 0);
        if (n_res + 1 < n_trunk) {
            prefetch_moe_layer_async(n_res + 1, 1);
        }
    }

    // 2. Run ALL resident trunk layers (blk.0 .. n_res-1) via captured hipGraph OR eager dispatch!
    double t_r0 = profile_enabled_ ? now_ms() : 0.0;
    if (allow_graph && n_res > 0) {
        if (!resident_graph_ready_[T]) {
            HIP_CHECK(hipStreamSynchronize(stream_));
            hipGraph_t g = nullptr;
            HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal));
            launch_hc_init(d_emb_.as<float>(), d_res_hc_.as<float>(), H, C, T, stream_);
            for (int il = 0; il < n_res; ++il) {
                run_layer(il, 0, T, false, d_pos0_.as<int32_t>(), save_snaps,
                          il > 0 && fused_next_attn_norm(il - 1, n_res) != nullptr, fused_next_attn_norm(il, n_res));
            }
            HIP_CHECK(hipStreamEndCapture(stream_, &g));
            HIP_CHECK(hipGraphInstantiate(&resident_graphs_[T], g, nullptr, nullptr, 0));
            HIP_CHECK(hipGraphDestroy(g));
            resident_graph_ready_[T] = true;
        }
        cp_stamp(kCycTrunkGraph);
        HIP_CHECK(hipGraphLaunch(resident_graphs_[T], stream_));
        if (dev_inputs) flush_stream(2);
    } else {
        launch_hc_init(d_emb_.as<float>(), d_res_hc_.as<float>(), H, C, T, stream_);
        kp_mark("hc.init");
        for (int il = 0; il < n_res; ++il) {
            run_layer(il, pos0, T, false, nullptr, save_snaps,
                      il > 0 && fused_next_attn_norm(il - 1, n_res) != nullptr, fused_next_attn_norm(il, n_res));
        }
    }
    if (profile_enabled_) {
        HIP_CHECK(hipStreamSynchronize(stream_));
        prof_.resident_ms += now_ms() - t_r0;
    }

    // 3. Run remaining non-resident MoE layers (blk.n_res .. 39):
    //    - T >= 32: 2-layer double-buffered whole-layer PCIe DMA + expert-grouped GPU MoE (zero CPU stalls!)
    //    - T <  32: GPU LRU cache with per-expert async DMA (preserves hot decode cache for small turns!)
    double t_m0 = profile_enabled_ ? now_ms() : 0.0;
    if (use_bulk_moe) {
        const int LR = (int)cfg.hc_lowrank;
        for (int il = n_res; il < n_trunk; ++il) {
            const int buf = (il - n_res) & 1;
            run_layer_pre_router(il, pos0, T, nullptr, false, /*copy_router_d2h=*/false);
            run_layer_shexp(il, T);

            HIP_CHECK(hipStreamWaitEvent(stream_, ev_prefill_dma_[buf], 0));

            const size_t slot_off = (size_t)buf * 256;
            const auto * d_g = reinterpret_cast<const BlockIQ4_XS *>(
                moe_cache_.d_gate_pool.as<uint8_t>() + slot_off * moe_cache_.gate_exp_bytes);
            const auto * d_u = reinterpret_cast<const BlockIQ4_XS *>(
                moe_cache_.d_up_pool.as<uint8_t>()   + slot_off * moe_cache_.up_exp_bytes);
            const auto * d_d = reinterpret_cast<const BlockQ4_K *>(
                moe_cache_.d_down_pool.as<uint8_t>() + slot_off * moe_cache_.down_exp_bytes);

            launch_moe_prefill_grouped(
                d_g, d_u, d_d,
                d_cur_q8_.as<BlockQ8_1>(), d_router_ids_.as<int32_t>(), d_router_ews_.as<float>(),
                d_shexp_out_.as<float>(), d_moe_act_q8_.as<BlockQ8_1>(), d_branch_out_.as<float>(),
                d_exp_counts_.as<int32_t>(), d_exp_offsets_.as<int32_t>(), d_grouped_slots_.as<int32_t>(),
                512, H, (int)cfg.n_expert, (int)cfg.n_expert_used, T, stream_);

            launch_hc_post_combine(d_res_hc_.as<float>(), d_branch_out_.as<float>(),
                                   hc_inj_, hc_inj_stride_, LR, H, C, T, stream_);

            if (il + 2 < n_trunk) {
                HIP_CHECK(hipEventRecord(ev_prefill_use_[buf], stream_));
                HIP_CHECK(hipStreamWaitEvent(dma_stream_, ev_prefill_use_[buf], 0));
                prefetch_moe_layer_async(il + 2, buf);
            }
        }
        // Invalidate slots 0..511 overwritten by bulk prefill so decode LRU starts cleanly
        moe_cache_.invalidate_range(0, 512);
    } else {
        for (int il = n_res; il < n_trunk; ++il) {
            if (allow_graph) {
                if (!cached_graph_ready_[il][T]) {
                    HIP_CHECK(hipStreamSynchronize(stream_));
                    hipGraph_t g_pre = nullptr, g_sh = nullptr, g_post = nullptr;

                    HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal));
                    run_layer_pre_router(il, 0, T, d_pos0_.as<int32_t>(), save_snaps);
                    HIP_CHECK(hipStreamEndCapture(stream_, &g_pre));
                    HIP_CHECK(hipGraphInstantiate(&cached_pre_graphs_[il][T], g_pre, nullptr, nullptr, 0));
                    HIP_CHECK(hipGraphDestroy(g_pre));

                    HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal));
                    run_layer_shexp(il, T);
                    HIP_CHECK(hipStreamEndCapture(stream_, &g_sh));
                    HIP_CHECK(hipGraphInstantiate(&cached_shexp_graphs_[il][T], g_sh, nullptr, nullptr, 0));
                    HIP_CHECK(hipGraphDestroy(g_sh));

                    HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal));
                    run_layer_post_moe(il, T);
                    HIP_CHECK(hipStreamEndCapture(stream_, &g_post));
                    HIP_CHECK(hipGraphInstantiate(&cached_post_graphs_[il][T], g_post, nullptr, nullptr, 0));
                    HIP_CHECK(hipGraphDestroy(g_post));

                    cached_graph_ready_[il][T] = true;
                }
                HIP_CHECK(hipGraphLaunch(cached_pre_graphs_[il][T], stream_));
                HIP_CHECK(hipEventRecord(ev_router_, stream_));
                HIP_CHECK(hipGraphLaunch(cached_shexp_graphs_[il][T], stream_));
                run_cached_moe_dma(il, T);
                HIP_CHECK(hipGraphLaunch(cached_post_graphs_[il][T], stream_));
            } else {
                run_layer(il, pos0, T, false, nullptr, save_snaps);
            }
        }
    }
    if (profile_enabled_) {
        HIP_CHECK(hipStreamSynchronize(stream_));
        prof_.cached_ms += now_ms() - t_m0;
    }

    // 4. Save trunk residual for MTP head before final mixer
    hc_flush_pending(T);
    HIP_CHECK(hipMemcpyAsync(d_h_nextn_.ptr, d_res_hc_.ptr, (size_t)T * 8192 * sizeof(float),
                             hipMemcpyDeviceToDevice, stream_));
    kp_mark("copy.h_nextn");

    // 5. Final Head Mixer (output_hc_norm/down/up) + Full 248K LM Head
    if (compute_logits) {
        double t_h0 = profile_enabled_ ? now_ms() : 0.0;
        if (logits_last_only || T > kMaxT) {
            run_hc_mix(d_res_hc_.as<float>() + (size_t)(T - 1) * 8192,
                       d_out_hc_norm_, d_out_hc_down_, GgmlType::Q8_0,
                       d_out_hc_up_, GgmlType::Q8_0, false, 1);
            launch_gemv_q6_k(d_output_w_.as<BlockQ6_K>(), d_cur_q8_.as<BlockQ8_1>(),
                             d_logits_.as<float>(), (int)cfg.n_vocab, H, 1, 1.0f, stream_);
            kp_mark("head.lm_head");
        } else {
            run_hc_mix(d_res_hc_.as<float>(),
                       d_out_hc_norm_, d_out_hc_down_, GgmlType::Q8_0,
                       d_out_hc_up_, GgmlType::Q8_0, false, T);
            launch_gemv_q6_k(d_output_w_.as<BlockQ6_K>(), d_cur_q8_.as<BlockQ8_1>(),
                             d_logits_.as<float>(), (int)cfg.n_vocab, H, T, 1.0f, stream_);
            kp_mark("head.lm_head");
        }
        if (profile_enabled_) {
            HIP_CHECK(hipStreamSynchronize(stream_));
            prof_.head_ms += now_ms() - t_h0;
        }
    }
    if (profile_enabled_) prof_.trunk_calls++;
    kp_end();

    pos_ += T;
    for (int t = 0; t < T; ++t) token_history_.push_back(tokens[t]);
}

void Qwen4Engine::prefill_mtp_chunk(int pos0, int chunk) {
    const auto & cfg = gguf_.config();
    const int il = (int)cfg.n_layer_main(); // 40
    const int H  = (int)cfg.n_embd;         // 2048
    const int C  = (int)cfg.hc_count;       // 4

    // Pair (h_{p-1}, x_p) at contiguous MTP cell (p - 1) for every p >= 1!
    // d_emb_[0..chunk-1] and d_h_nextn_[0..chunk-1] are ALREADY on GPU from forward_trunk!
    const int skip0 = (pos0 == 0) ? 1 : 0;
    const int M = chunk - skip0;
    if (M > 0) {
        const float * d_e_ptr = d_emb_.as<float>() + (size_t)skip0 * H;
        const float * d_h_ptr = nullptr;
        if (skip0 == 1) {
            // pos0 == 0: for t=1..chunk-1, h_{p-1} is d_h_nextn_[0..M-1] (already contiguous!)
            d_h_ptr = d_h_nextn_.as<float>();
        } else {
            // pos0 >= 1: assemble [d_prefill_h_prev_, d_h_nextn_[0..M-2]] into ptr_mtp_h_in()
            HIP_CHECK(hipMemcpyAsync(ptr_mtp_h_in(), d_prefill_h_prev_.ptr,
                                     8192 * sizeof(float), hipMemcpyDeviceToDevice, stream_));
            if (M > 1) {
                HIP_CHECK(hipMemcpyAsync(ptr_mtp_h_in() + 8192, d_h_nextn_.ptr,
                                         (size_t)(M - 1) * 8192 * sizeof(float), hipMemcpyDeviceToDevice, stream_));
            }
            d_h_ptr = ptr_mtp_h_in();
        }
        const int pos_mtp0 = pos0 + skip0 - 1;
        launch_rmsnorm_q8_1(d_e_ptr, mtp_w_.enorm.as<float>(),
                            d_mtp_enorm_.as<float>(), nullptr, H, 1, M, cfg.rms_norm_eps, 0, stream_);
        launch_rmsnorm_q8_1(d_h_ptr, mtp_w_.hnorm.as<float>(),
                            ptr_mtp_hnorm(), nullptr, H, C, M, cfg.rms_norm_eps, H, stream_);
        launch_mtp_eh_concat_q8(d_mtp_enorm_.as<float>(), ptr_mtp_hnorm(),
                                d_mtp_eh_q8_.as<BlockQ8_1>(), H, C, M, stream_);
        launch_gemv_q5_k(mtp_w_.eh_proj.as<BlockQ5_K>(), d_mtp_eh_q8_.as<BlockQ8_1>(),
                         d_res_hc_.as<float>(), H, 2 * H, C * M, 1.0f, stream_);
        run_layer(il, pos_mtp0, M, true, nullptr, false);
    }

    // Carry over last hidden state of this chunk for next chunk (or first generated token!)
    HIP_CHECK(hipMemcpyAsync(d_prefill_h_prev_.ptr,
                             d_h_nextn_.as<float>() + (size_t)(chunk - 1) * 8192,
                             8192 * sizeof(float), hipMemcpyDeviceToDevice, stream_));
}

void Qwen4Engine::prefill_range(const int32_t * tokens, int N, const float * const * emb_rows) {
    const auto & cfg = gguf_.config();
    const bool has_mtp = (layers_.size() > cfg.n_layer_main());
    const bool can_bulk = (stats_.n_resident_moe_layers == (int)cfg.n_layer_main()) || (moe_cache_.n_slots >= 512);
    const int max_chunk = can_bulk ? kPrefillT : std::max(1, std::min(kBulkMoeThreshold - 1, moe_cache_.n_slots / 8));

    int off = 0;
    while (off < N) {
        const int chunk = std::min(max_chunk, N - off);
        const bool is_last = (off + chunk == N);
        const int pos0 = pos_;
        forward_trunk(tokens + off, chunk, is_last, /*logits_last_only=*/true, nullptr,
                      emb_rows ? emb_rows + off : nullptr);

        // Keep blk.40 MTP KV cache warm with the FULL prompt history in ONE batched GPU pass!
        if (has_mtp) {
            prefill_mtp_chunk(pos0, chunk);
        }
        off += chunk;
    }
    HIP_CHECK(hipStreamSynchronize(stream_));
}

void Qwen4Engine::prefill(const std::vector<int32_t> & prompt_tokens) {
    prefill_range(prompt_tokens.data(), (int)prompt_tokens.size());
}

void Qwen4Engine::get_logits(std::vector<float> & out, int tok_idx) const {
    const size_t V = gguf_.config().n_vocab;
    out.resize(V);
    HIP_CHECK(hipStreamSynchronize(stream_));
    HIP_CHECK(hipMemcpy(out.data(), d_logits_.as<float>() + (size_t)tok_idx * V,
                        V * sizeof(float), hipMemcpyDeviceToHost));
}

int32_t Qwen4Engine::argmax_trunk(int tok_idx) {
    const int V = (int)gguf_.config().n_vocab;
    kp_begin("argmax T=1");
    launch_argmax_f32(d_logits_.as<float>() + (size_t)tok_idx * V,
                      d_argmax_id_.as<int32_t>(), nullptr, V, stream_);
    kp_mark("head.argmax");
    kp_end();
    HIP_CHECK(hipMemcpyAsync(h_argmax_pin_.ptr, d_argmax_id_.ptr, sizeof(int32_t),
                             hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));
    return h_argmax_pin_.as<int32_t>()[0];
}

int32_t Qwen4Engine::run_mtp_draft_step(int32_t token, const float * d_h_in, int pos_mtp,
                                        float * d_h_out, bool compute_logits, bool sync_result,
                                        int32_t * d_tok_copy) {
    const auto & cfg = gguf_.config();
    const int il = (int)cfg.n_layer_main(); // 40
    const int H  = (int)cfg.n_embd;         // 2048
    const int C  = (int)cfg.hc_count;       // 4

    // 1. Token embedding.
    //    GPU table (default): no host sync. `token` >= 0 is uploaded into d_mtp_tok_ (4 bytes, pinned ring slot);
    //    token < 0 means "chained": use the argmax the previous draft step left in d_mtp_tok_.
    //    CPU fallback (QWEN4_GPU_TOKEMBD=0): sync, gather on the CPU, H2D the 2048 floats.
    if (gpu_tok_embd_) {
        // Ring slot pair {token, pos} in pinned memory, uploaded by one zero-copy kernel (no host sync needed:
        // 16 slot pairs and every MTP cycle syncs at least once).
        int32_t * slot = h_mtp_tok_pin_.as<int32_t>() + 2 * (mtp_tok_ring_++ & 15);
        slot[0] = token;
        slot[1] = pos_mtp;
        const int32_t * slot_dev = static_cast<const int32_t *>(dev_ptr(h_mtp_tok_pin_)) + (slot - h_mtp_tok_pin_.as<int32_t>());
        if (token >= 0) {
            const void * src[3] = {slot_dev, slot_dev + 1, slot_dev};
            void * dst[3]       = {d_mtp_tok_.ptr, d_pos0_mtp_.ptr, d_tok_copy};
            const size_t nb[3]  = {sizeof(int32_t), sizeof(int32_t), sizeof(int32_t)};
            launch_copy_from_host(src, dst, nb, d_tok_copy ? 3 : 2, stream_);
        } else {
            const void * src[1] = {slot_dev + 1};
            void * dst[1]       = {d_pos0_mtp_.ptr};
            const size_t nb[1]  = {sizeof(int32_t)};
            launch_copy_from_host(src, dst, nb, 1, stream_);
        }
        kp_begin(compute_logits ? "mtp_draft" : "mtp_update");
    } else {
        if (token < 0) throw std::runtime_error("run_mtp_draft_step: chained draft needs the GPU token table");
        HIP_CHECK(hipStreamSynchronize(stream_));
        gather_token_embd_cpu(&token, 1, h_emb_pin_.as<float>());
        kp_begin(compute_logits ? "mtp_draft" : "mtp_update");
        HIP_CHECK(hipMemcpyAsync(d_emb_.ptr, h_emb_pin_.ptr, H * sizeof(float), hipMemcpyHostToDevice, stream_));
        kp_mark("copy.h2d_emb");
    }
    int32_t * d_tok_out = gpu_tok_embd_ ? d_mtp_tok_.as<int32_t>() : d_argmax_id_.as<int32_t>();

    // Check if we can run the captured blk.40 hipGraph (A->B = slot 0, B->A = slot 1)!
    int gslot = -1;
    if (use_hip_graph_ && compute_logits && !kp_.on) {
        if (d_h_in == d_h_mtp_a_.as<float>() && d_h_out == d_h_mtp_b_.as<float>()) gslot = 0;
        else if (d_h_in == d_h_mtp_b_.as<float>() && d_h_out == d_h_mtp_a_.as<float>()) gslot = 1;
    }

    auto emit_mtp_body = [&](const int32_t * d_pos_ptr) {
        if (gpu_tok_embd_) {
            launch_get_rows_q5_k(d_tok_embd_.as<BlockQ5_K>(), d_mtp_tok_.as<int32_t>(), d_emb_.as<float>(), H, 1, stream_);
            kp_mark("mtp.get_rows");
        }
        launch_rmsnorm_q8_1(d_emb_.as<float>(), mtp_w_.enorm.as<float>(),
                            d_mtp_enorm_.as<float>(), nullptr, H, 1, 1, cfg.rms_norm_eps, 0, stream_);
        kp_mark("mtp.enorm");
        launch_rmsnorm_q8_1(d_h_in, mtp_w_.hnorm.as<float>(),
                            ptr_mtp_hnorm(), nullptr, H, C, 1, cfg.rms_norm_eps, H, stream_);
        kp_mark("mtp.hnorm");
        launch_mtp_eh_concat_q8(d_mtp_enorm_.as<float>(), ptr_mtp_hnorm(),
                                d_mtp_eh_q8_.as<BlockQ8_1>(), H, C, 1, stream_);
        kp_mark("mtp.concat");
        launch_gemv_q5_k(mtp_w_.eh_proj.as<BlockQ5_K>(), d_mtp_eh_q8_.as<BlockQ8_1>(),
                         d_res_hc_.as<float>(), H, 2 * H, C, 1.0f, stream_);
        kp_mark("mtp.eh_proj");
        run_layer(il, pos_mtp, 1, true, d_pos_ptr, false);
        if (d_h_out) {
            HIP_CHECK(hipMemcpyAsync(d_h_out, d_res_hc_.ptr, 8192 * sizeof(float),
                                     hipMemcpyDeviceToDevice, stream_));
            kp_mark("copy.mtp_h_out");
        }
        if (compute_logits) {
            run_hc_mix(d_res_hc_.as<float>(),
                       mtp_w_.hc_head_norm, mtp_w_.hc_head_down, GgmlType::Q5_K,
                       mtp_w_.hc_head_up, GgmlType::Q5_K, false, 1);
            const bool use_ic = opts_.use_ic_draft_head && draft_head_w_ != nullptr;
            const int V = use_ic ? std::min((int)cfg.n_vocab, opts_.draft_vocab_size) : (int)cfg.n_vocab;
            const BlockQ6_K * w_head = use_ic ? draft_head_w_ : d_output_w_.as<BlockQ6_K>();
            launch_gemv_q6_k(w_head, d_cur_q8_.as<BlockQ8_1>(), d_logits_.as<float>(), V, H, 1, 1.0f, stream_);
            kp_mark("mtp.draft_head");
            if (use_ic && n_draft_extra_ > 0) {
                // Prompt-aware extra rows -> logits[V .. V+n); the argmax maps those columns back to token ids.
                launch_gemv_q6_k(d_draft_extra_w_.as<BlockQ6_K>(), d_cur_q8_.as<BlockQ8_1>(), d_logits_.as<float>() + V,
                                 n_draft_extra_, H, 1, 1.0f, stream_);
                kp_mark("mtp.draft_extra");
                launch_argmax_mapped_f32(d_logits_.as<float>(), d_tok_out, V + n_draft_extra_,
                                         d_draft_extra_ids_.as<int32_t>(), V, stream_);
            } else {
                launch_argmax_f32(d_logits_.as<float>(), d_tok_out, nullptr, V, stream_);
            }
            kp_mark("mtp.argmax");
        }
    };

    if (gslot >= 0) {
        if (!gpu_tok_embd_) {
            HIP_CHECK(hipMemcpyAsync(d_pos0_mtp_.ptr, &pos_mtp, sizeof(int32_t), hipMemcpyHostToDevice, stream_));
        }
        if (!mtp_graph_ready_[gslot]) {
            HIP_CHECK(hipStreamSynchronize(stream_));
            hipGraph_t g = nullptr;
            HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeGlobal));
            emit_mtp_body(d_pos0_mtp_.as<int32_t>());
            HIP_CHECK(hipStreamEndCapture(stream_, &g));
            HIP_CHECK(hipGraphInstantiate(&mtp_graphs_[gslot], g, nullptr, nullptr, 0));
            HIP_CHECK(hipGraphDestroy(g));
            mtp_graph_ready_[gslot] = true;
        }
        HIP_CHECK(hipGraphLaunch(mtp_graphs_[gslot], stream_));
    } else {
        emit_mtp_body(nullptr);
        if (!compute_logits) { kp_end(); return 0; }
    }
    kp_end();
    if (!sync_result) return -1;

    HIP_CHECK(hipMemcpyAsync(h_argmax_pin_.ptr, d_tok_out, sizeof(int32_t),
                             hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));
    return h_argmax_pin_.as<int32_t>()[0];
}

void Qwen4Engine::run_mtp_draft_chain_greedy(int32_t first_token, int k, int pos_mtp0, int32_t * out_tokens) {
    float * h_in  = d_h_mtp_a_.as<float>();
    float * h_out = d_h_mtp_b_.as<float>();
    if (!gpu_tok_embd_) {
        int32_t tok = first_token;
        for (int d = 0; d < k; ++d) {
            tok = run_mtp_draft_step(tok, h_in, pos_mtp0 + d, h_out, true);
            out_tokens[d] = tok;
            std::swap(h_in, h_out);
        }
        return;
    }
    // Whole chain on the GPU: each step reads the previous step's argmax from d_mtp_tok_; one host sync at the end.
    int32_t * h_out_toks = h_mtp_tok_pin_.as<int32_t>() + 32;
    for (int d = 0; d < k; ++d) {
        (void)run_mtp_draft_step(d == 0 ? first_token : -1, h_in, pos_mtp0 + d, h_out, true, /*sync_result=*/false);
        HIP_CHECK(hipMemcpyAsync(h_out_toks + d, d_mtp_tok_.ptr, sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
        std::swap(h_in, h_out);
    }
    HIP_CHECK(hipStreamSynchronize(stream_));
    for (int d = 0; d < k; ++d) out_tokens[d] = h_out_toks[d];
}

// Wait until all work queued on stream_ is done. Spin variant: a 1-thread kernel stores a fresh sequence number
// into pinned memory; hipStreamQuery submits the queued work (Windows HIP holds launches back until a query /
// sync), then the host spins on the flag; the final hipStreamSynchronize returns at once and keeps HIP's own
// completion bookkeeping (and error reporting) intact.
void Qwen4Engine::wait_stream() {
    if (!spin_wait_) {
        HIP_CHECK(hipStreamSynchronize(stream_));
        return;
    }
    const uint32_t seq = ++flag_seq_;
    launch_signal_host(static_cast<uint32_t *>(const_cast<void *>(dev_ptr(h_flag_pin_))), seq, stream_);
    (void)hipStreamQuery(stream_);
    volatile const uint32_t * f = h_flag_pin_.as<uint32_t>();
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 1; *f != seq; ++i) {
        _mm_pause();
        // never spin forever (a failed kernel would never write the flag): after 2 s let the sync report it
        if ((i & 0xFFFF) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(2)) break;
    }
    HIP_CHECK(hipStreamSynchronize(stream_));
}

void Qwen4Engine::run_mtp_draft_chain_dev(int32_t first_token, int k, int pos_mtp0) {
    float * h_in  = d_h_mtp_a_.as<float>();
    float * h_out = d_h_mtp_b_.as<float>();
    for (int d = 0; d < k; ++d) {
        (void)run_mtp_draft_step(d == 0 ? first_token : -1, h_in, pos_mtp0 + d, h_out, true, /*sync_result=*/false,
                                 d == 0 ? d_verify_tok_.as<int32_t>() : nullptr);
        const void * src[1] = {d_mtp_tok_.ptr};
        void * dst[1]       = {d_verify_tok_.as<int32_t>() + d + 1};
        const size_t nb[1]  = {sizeof(int32_t)};
        launch_copy_from_host(src, dst, nb, 1, stream_);   // device -> device: draft d -> verify column d + 1
        std::swap(h_in, h_out);
    }
}

std::vector<int32_t> Qwen4Engine::generate_greedy_t1(int32_t first_token, int n_tokens, double & out_ms) {
    std::vector<int32_t> out;
    out.reserve(n_tokens);
    int32_t cur = first_token;

    HIP_CHECK(hipStreamSynchronize(stream_));
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_tokens; ++i) {
        out.push_back(cur);
        if (i + 1 == n_tokens) break;
        forward_trunk(&cur, 1, true);
        cur = argmax_trunk(0);
    }
    HIP_CHECK(hipStreamSynchronize(stream_));
    auto t1 = std::chrono::steady_clock::now();
    out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
}

std::vector<int32_t> Qwen4Engine::generate_greedy_mtp(
    int32_t first_token, int n_tokens, int n_draft, MtpStats & out_stats)
{
    if (layers_.size() <= gguf_.config().n_layer_main()) {
        throw std::runtime_error("generate_greedy_mtp called but MTP blk.40 is not loaded");
    }
    n_draft = std::max(1, std::min(3, n_draft));
    out_stats = {};

    std::vector<int32_t> out;
    out.reserve(n_tokens);
    out.push_back(first_token);
    if (n_tokens <= 1) return out;

    HIP_CHECK(hipStreamSynchronize(stream_));
    auto t0 = std::chrono::steady_clock::now();

    // Update blk.40 KV cell (pos_-1) with (h_{pos-1}, first_token) if prefill happened!
    if (pos_ >= 1) {
        (void)run_mtp_draft_step(first_token, d_prefill_h_prev_.as<float>(), pos_ - 1, nullptr, false);
    }

    // Seed trunk with first_token -> produces cur_tok & trunk hidden state d_h_nextn_[0]
    forward_trunk(&first_token, 1, true);
    int32_t cur_tok = argmax_trunk(0);
    HIP_CHECK(hipMemcpyAsync(d_h_mtp_a_.ptr, d_h_nextn_.ptr, 8192 * sizeof(float),
                             hipMemcpyDeviceToDevice, stream_));
    out.push_back(cur_tok);
    out_stats.total_tokens = 1;

    int32_t verify_buf[4];
    int32_t target_argmax[4];

    while ((int)out.size() < n_tokens) {
        const int rem = n_tokens - (int)out.size();
        const int k_draft = std::min(n_draft, rem);

        // 1. Draft `k_draft` tokens using blk.40 + 32K Infinity-Cache Head!
        //    At trunk pos = pos_, MTP cell (pos_ - 1) pairs (h_{pos_-1}, cur_tok)!
        verify_buf[0] = cur_tok;
        const int d_pos0 = pos_ - 1;

        {
            auto td0 = std::chrono::steady_clock::now();
            run_mtp_draft_chain_greedy(verify_buf[0], k_draft, d_pos0, verify_buf + 1);
            if (profile_enabled_) {
                prof_.mtp_draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                prof_.mtp_calls += k_draft;
            }
        }
        out_stats.draft_proposed += k_draft;

        // 2. Single batched trunk verify pass (T = k_draft + 1) WITH per-token GDN+PLE snapshots!
        const int T = k_draft + 1;
        const int saved_pos = pos_;
        const size_t saved_hist = token_history_.size();
        forward_trunk(verify_buf, T, true);
        out_stats.verify_calls++;

        // Argmax all T logit rows on GPU and copy T ints to host in one shot!
        const int V = (int)gguf_.config().n_vocab;
        kp_begin("verify_argmax T=" + std::to_string(T));
        launch_argmax_rows_f32(d_logits_.as<float>(), V, T, d_argmax_id_.as<int32_t>(), stream_);
        kp_mark("head.argmax");
        kp_end();
        HIP_CHECK(hipMemcpyAsync(h_argmax_pin_.ptr, d_argmax_id_.ptr,
                                 (size_t)T * sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
        std::memcpy(target_argmax, h_argmax_pin_.ptr, (size_t)T * sizeof(int32_t));

        // 3. Exact greedy acceptance check (100% lossless!)
        int n_acc = 0;
        while (n_acc < k_draft && target_argmax[n_acc] == verify_buf[n_acc + 1]) {
            out_stats.acc_by_slot[n_acc]++;
            n_acc++;
        }
        out_stats.draft_accepted += n_acc;

        for (int a = 0; a < n_acc && (int)out.size() < n_tokens; ++a) {
            out.push_back(verify_buf[a + 1]);
            out_stats.total_tokens++;
        }
        cur_tok = target_argmax[n_acc];
        if ((int)out.size() < n_tokens) {
            out.push_back(cur_tok);
            out_stats.total_tokens++;
        }

        // 4. Save trunk hidden state at index `n_acc` (corresponding to last committed token!)
        HIP_CHECK(hipMemcpyAsync(d_h_mtp_a_.ptr, d_h_nextn_.as<float>() + (size_t)n_acc * 8192,
                                 8192 * sizeof(float), hipMemcpyDeviceToDevice, stream_));

        // 5. ZERO-REPLAY O(1) rollback when n_acc < k_draft (~85 us D2D snapshot restore instead of 14 ms replay!)
        if (n_acc < k_draft) {
            restore_recurrent_snapshot(n_acc);
            pos_ = saved_pos + n_acc + 1;
            token_history_.resize(saved_hist + n_acc + 1);
        }
    }

    HIP_CHECK(hipStreamSynchronize(stream_));
    auto t1 = std::chrono::steady_clock::now();
    out_stats.decode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
}

namespace {

struct SparseDist {
    std::vector<std::pair<int32_t, float>> probs; // sorted by prob descending, sums to 1.0

    float prob_of(int32_t id) const {
        for (const auto & kv : probs) {
            if (kv.first == id) return kv.second;
        }
        return 0.0f;
    }

    int32_t sample(std::mt19937_64 & rng) const {
        if (probs.empty()) return 0;
        if (probs.size() == 1) return probs[0].first;
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        float r = ud(rng);
        float cum = 0.0f;
        for (const auto & kv : probs) {
            cum += kv.second;
            if (r <= cum) return kv.first;
        }
        return probs.back().first;
    }
};

SparseDist build_dist_from_cands(
    std::vector<LogitCandidate> & cands,
    const SamplingParams & sp,
    const std::vector<uint8_t> & seen_mask)
{
    SparseDist out;
    if (cands.empty()) return out;

    const bool has_rep  = (sp.repeat_penalty != 1.0f);
    const bool has_pres = (sp.presence_penalty != 0.0f);
    if (has_rep || has_pres) {
        for (auto & c : cands) {
            if ((size_t)c.id < seen_mask.size() && seen_mask[c.id]) {
                if (has_rep) {
                    c.logit = (c.logit > 0.0f) ? (c.logit / sp.repeat_penalty) : (c.logit * sp.repeat_penalty);
                }
                if (has_pres) {
                    c.logit -= sp.presence_penalty;
                }
            }
        }
    }

    // Greedy after penalties
    if (sp.temp <= 0.0f) {
        auto best = std::max_element(cands.begin(), cands.end(),
                                     [](const auto & a, const auto & b) { return a.logit < b.logit; });
        out.probs.emplace_back(best->id, 1.0f);
        return out;
    }

    // Top-K partial sort
    size_t k = cands.size();
    if (sp.top_k > 0 && (size_t)sp.top_k < k) {
        k = (size_t)sp.top_k;
        std::partial_sort(cands.begin(), cands.begin() + k, cands.end(),
                          [](const auto & a, const auto & b) { return a.logit > b.logit; });
        cands.resize(k);
    } else {
        std::sort(cands.begin(), cands.end(),
                  [](const auto & a, const auto & b) { return a.logit > b.logit; });
    }

    const float inv_t = 1.0f / sp.temp;
    const float max_l = cands[0].logit;
    double sum = 0.0;
    out.probs.resize(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) {
        float p = std::exp((cands[i].logit - max_l) * inv_t);
        out.probs[i] = {cands[i].id, p};
        sum += p;
    }
    if (sum <= 0.0) {
        out.probs.assign(1, {cands[0].id, 1.0f});
        return out;
    }
    const float inv_sum = (float)(1.0 / sum);
    for (auto & kv : out.probs) kv.second *= inv_sum;

    // Min-P filter
    if (sp.min_p > 0.0f && out.probs.size() > 1) {
        const float cutoff = sp.min_p * out.probs[0].second;
        size_t keep = 1;
        while (keep < out.probs.size() && out.probs[keep].second >= cutoff) ++keep;
        out.probs.resize(keep);
    }

    // Top-P (nucleus) filter
    if (sp.top_p > 0.0f && sp.top_p < 1.0f && out.probs.size() > 1) {
        float cum = 0.0f;
        size_t keep = 0;
        for (; keep < out.probs.size(); ++keep) {
            cum += out.probs[keep].second;
            if (cum >= sp.top_p && keep + 1 >= 1) {
                ++keep;
                break;
            }
        }
        out.probs.resize(std::max<size_t>(1, keep));
    }

    // Renormalize
    double rsum = 0.0;
    for (const auto & kv : out.probs) rsum += kv.second;
    if (rsum > 0.0) {
        const float inv_r = (float)(1.0 / rsum);
        for (auto & kv : out.probs) kv.second *= inv_r;
    }
    return out;
}

int32_t sample_residual(const SparseDist & p, const SparseDist & q, std::mt19937_64 & rng) {
    std::vector<std::pair<int32_t, float>> diff;
    diff.reserve(p.probs.size());
    double sum = 0.0;
    for (const auto & kv : p.probs) {
        float r = kv.second - q.prob_of(kv.first);
        if (r > 0.0f) {
            diff.emplace_back(kv.first, r);
            sum += r;
        }
    }
    if (sum <= 0.0 || diff.empty()) return p.sample(rng);
    std::uniform_real_distribution<float> ud(0.0f, (float)sum);
    float u = ud(rng);
    float cum = 0.0f;
    for (const auto & kv : diff) {
        cum += kv.second;
        if (u <= cum) return kv.first;
    }
    return diff.back().first;
}

} // namespace

// Prompt-aware draft vocabulary: the up to n_draft_extra_ token ids >= draft vocab that occur most often in the prompt
// (ties: more recent; QWEN4_DRAFT_EXTRA_POLICY=recent: most recent) go into the extra draft rows. Free slots keep
// in-vocabulary ids (their rows duplicate columns < V and map to the same token). Stream-ordered: a zero-copy kernel
// uploads the ids, a gather kernel copies the rows; nothing is done if the set did not change.
void Qwen4Engine::update_draft_extra(const std::vector<int32_t> & prompt) {
    if (n_draft_extra_ <= 0 || draft_head_w_ == nullptr) return;
    const auto & cfg = gguf_.config();
    const int V  = (int)cfg.n_vocab;
    const int dv = std::min(V, opts_.draft_vocab_size);
    std::vector<int32_t> seen;
    for (size_t i = 0; i < prompt.size(); ++i) {
        const int32_t t = prompt[i];
        if (t < dv || t >= V || t == image_token_id_) continue;   // image placeholders are never generated
        if (draft_extra_cnt_[t]++ == 0) seen.push_back(t);
        draft_extra_last_[t] = (uint32_t)i;
    }
    const size_t k = std::min(seen.size(), (size_t)n_draft_extra_);
    const bool recent = draft_extra_recent_;
    std::partial_sort(seen.begin(), seen.begin() + k, seen.end(), [&](int32_t a, int32_t b) {
        if (!recent && draft_extra_cnt_[a] != draft_extra_cnt_[b]) return draft_extra_cnt_[a] > draft_extra_cnt_[b];
        return draft_extra_last_[a] > draft_extra_last_[b];
    });
    std::vector<int32_t> ids(seen.begin(), seen.begin() + k);
    for (int32_t t : seen) { draft_extra_cnt_[t] = 0; draft_extra_last_[t] = 0; }
    std::sort(ids.begin(), ids.end());
    for (int32_t i = 0; (int)ids.size() < n_draft_extra_; ++i) ids.push_back(i);
    if (ids == draft_extra_ids_) return;

    const size_t row_bytes = (size_t)(cfg.n_embd / 256) * sizeof(BlockQ6_K);
    std::memcpy(h_draft_extra_ids_pin_.ptr, ids.data(), ids.size() * sizeof(int32_t));
    const void * src[1] = {dev_ptr(h_draft_extra_ids_pin_)};
    void * dst[1]       = {d_draft_extra_ids_.ptr};
    const size_t nb[1]  = {ids.size() * sizeof(int32_t)};
    launch_copy_from_host(src, dst, nb, 1, stream_);
    launch_gather_rows(d_output_w_.ptr, d_draft_extra_w_.ptr, d_draft_extra_ids_.as<int32_t>(), n_draft_extra_, row_bytes, stream_);
    draft_extra_ids_.swap(ids);
}

GenerateResult Qwen4Engine::generate_stream(
    const std::vector<int32_t> & prompt_tokens,
    int max_tokens,
    int n_draft,
    const SamplingParams & sp,
    const std::vector<int32_t> & stop_tokens,
    const std::function<bool(int32_t)> & on_token,
    const std::atomic<bool> * cancel_flag,
    const std::vector<PromptImage> * images)
{
    GenerateResult res;
    if (prompt_tokens.empty()) return res;

    const auto & cfg = gguf_.config();
    const int V_full = (int)cfg.n_vocab;
    const bool has_mtp = (layers_.size() > cfg.n_layer_main());
    const bool use_ic  = opts_.use_ic_draft_head && draft_head_w_ != nullptr;
    const int V_draft  = use_ic ? std::min(V_full, opts_.draft_vocab_size) : V_full;
    const bool pure_greedy = (sp.temp <= 0.0f) && (sp.presence_penalty == 0.0f) && (sp.repeat_penalty == 1.0f);

    if ((int)prompt_tokens.size() >= opts_.max_ctx - 8) {
        throw std::runtime_error("Prompt length exceeds engine max_ctx");
    }

    // Images: run k of image placeholder tokens in the prompt <-> (*images)[k].
    struct ImgRun { int start, n; };
    std::vector<ImgRun> img_runs;
    if (image_token_id_ >= 0) {
        const int P0 = (int)prompt_tokens.size();
        for (int i = 0; i < P0;) {
            if (prompt_tokens[i] != image_token_id_) { ++i; continue; }
            int j = i;
            while (j < P0 && prompt_tokens[j] == image_token_id_) ++j;
            img_runs.push_back({i, j - i});
            i = j;
        }
    }
    const size_t n_img_given = images ? images->size() : 0;
    if (!img_runs.empty() || n_img_given > 0) {
        if (!d_rope_tab_.ptr) throw std::runtime_error("image input is not enabled in this server (no vision projector)");
        if (img_runs.size() != n_img_given) {
            throw std::runtime_error("prompt has " + std::to_string(img_runs.size()) + " image token runs but " +
                                     std::to_string(n_img_given) + " images");
        }
        for (size_t k = 0; k < img_runs.size(); ++k) {
            const auto & im = (*images)[k];
            if (im.nx <= 0 || im.ny <= 0 || im.nx * im.ny != img_runs[k].n || !im.embed) {
                throw std::runtime_error("image " + std::to_string(k) + ": " + std::to_string(img_runs[k].n) +
                                         " placeholder tokens do not match its grid " + std::to_string(im.nx) + "x" +
                                         std::to_string(im.ny));
            }
        }
    }
    res.n_images = (int)img_runs.size();

    if (has_mtp && n_draft > 0) update_draft_extra(prompt_tokens);

    auto is_stop = [&](int32_t id) {
        for (int32_t s : stop_tokens) if (s == id) return true;
        return false;
    };
    auto is_cancelled = [&]() {
        return cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed);
    };

    std::mt19937_64 rng(sp.seed != 0 ? sp.seed : std::random_device{}());
    std::uniform_real_distribution<float> ud01(0.0f, 1.0f);

    // Track seen tokens for presence/repeat penalties
    std::vector<uint8_t> seen_mask;
    const bool need_seen = (sp.presence_penalty != 0.0f || sp.repeat_penalty != 1.0f);
    if (need_seen) {
        seen_mask.assign((size_t)V_full, 0);
        for (int32_t t : prompt_tokens) {
            if (t >= 0 && t < V_full) seen_mask[t] = 1;
        }
    }

    // Helper: raw (id, logit) candidates of T rows of d_logits_ (all logits within `margin` of the row max) via the
    // GPU candidate filter; the full row on overflow (rare flat distributions).
    std::vector<float> host_full_fallback;
    std::vector<LogitCandidate> raw_cands[kMaxT];
    // Device-side drafts (run_mtp_draft_chain_dev) come back with the next sync: k ints -> h_mtp_tok_pin_[32..].
    int dev_drafts_k = 0;
    auto queue_draft_readback = [&]() {
        if (dev_drafts_k <= 0) return;
        const void * src[1] = {d_verify_tok_.as<int32_t>() + 1};
        void * dst[1]       = {static_cast<int32_t *>(const_cast<void *>(dev_ptr(h_mtp_tok_pin_))) + 32};
        const size_t nb[1]  = {(size_t)dev_drafts_k * sizeof(int32_t)};
        launch_copy_from_host(src, dst, nb, 1, stream_);
    };
    auto extract_raw = [&](int T_rows, int V_dim, int stamp_id) {
        const float margin = std::max(18.0f, 16.0f * std::max(sp.temp, 1.0f) + std::fabs(sp.presence_penalty) + 2.0f);
        launch_logit_candidates_f32(d_logits_.as<float>(), V_dim, T_rows, margin, kMaxCands,
                                    d_argmax_id_.as<int32_t>(), d_max_val_.as<float>(),
                                    d_cands_.as<LogitCandidate>(), d_cand_cnts_.as<uint32_t>(), stream_);
        cp_stamp(stamp_id);
        if (cands_zero_copy_) {
            launch_cands_to_host(d_cands_.as<LogitCandidate>(), d_cand_cnts_.as<uint32_t>(),
                                 static_cast<LogitCandidate *>(const_cast<void *>(dev_ptr(h_cands_pin_))),
                                 static_cast<uint32_t *>(const_cast<void *>(dev_ptr(h_cand_cnts_pin_))),
                                 T_rows, kMaxCands, stream_);
        } else {
            HIP_CHECK(hipMemcpyAsync(h_cand_cnts_pin_.ptr, d_cand_cnts_.ptr,
                                     (size_t)T_rows * sizeof(uint32_t), hipMemcpyDeviceToHost, stream_));
        }
        queue_draft_readback();
        if (stamp_id == kCycTargetCands) cp_stamp(kCycReadback);
        const auto tw0 = std::chrono::steady_clock::now();
        wait_stream();
        const auto tw1 = std::chrono::steady_clock::now();
        const uint32_t * cnts = h_cand_cnts_pin_.as<uint32_t>();
        for (int t = 0; t < T_rows; ++t) {
            const LogitCandidate * hc = h_cands_pin_.as<LogitCandidate>() + (size_t)t * kMaxCands;
            if (cnts[t] > 0 && (int)cnts[t] <= kMaxCands) {
                if (!cands_zero_copy_) {
                    HIP_CHECK(hipMemcpy(const_cast<LogitCandidate *>(hc),
                                        d_cands_.as<LogitCandidate>() + (size_t)t * kMaxCands,
                                        (size_t)cnts[t] * sizeof(LogitCandidate), hipMemcpyDeviceToHost));
                }
                raw_cands[t].assign(hc, hc + cnts[t]);
            } else {
                host_full_fallback.resize((size_t)V_dim);
                HIP_CHECK(hipMemcpy(host_full_fallback.data(),
                                    d_logits_.as<float>() + (size_t)t * V_dim,
                                    (size_t)V_dim * sizeof(float), hipMemcpyDeviceToHost));
                raw_cands[t].resize((size_t)V_dim);
                for (int i = 0; i < V_dim; ++i) raw_cands[t][i] = {i, host_full_fallback[i]};
            }
        }
        if (cp_.active) {
            const auto tw2 = std::chrono::steady_clock::now();
            cp_.wait_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
            cp_.raw_ms  += std::chrono::duration<double, std::milli>(tw2 - tw1).count();
            for (int t = 0; t < T_rows; ++t) {
                cp_.rows++;
                cp_.cands += cnts[t];
                cp_.overflow += (cnts[t] == 0 || (int)cnts[t] > kMaxCands);
            }
        }
    };
    // SparseDist for T rows (penalties use seen_mask as it is now).
    auto extract_dists = [&](int T_rows, int V_dim, SparseDist * out_dists, int stamp_id) {
        extract_raw(T_rows, V_dim, stamp_id);
        for (int t = 0; t < T_rows; ++t) out_dists[t] = build_dist_from_cands(raw_cands[t], sp, seen_mask);
    };

    // 1. Multi-turn prefix KV reuse (exact match on token_history_ with strict extension!)
    int n_reused = 0;
    const int P = (int)prompt_tokens.size();
    // Longest common prefix with the cached history (logged by the server: how much a rewindable cache could reuse).
    int n_common = 0;
    if (pos_ > 0 && pos_ == (int)token_history_.size()) {
        const int lim = std::min(pos_, P);
        while (n_common < lim && token_history_[n_common] == prompt_tokens[n_common]) ++n_common;
    }
    // The placeholder tokens of all images are equal: the cached prefix ends at the first image that differs.
    for (size_t k = 0; k < hist_img_start_.size(); ++k) {
        const int s = hist_img_start_[k];
        if (s >= n_common) break;
        const bool same = k < img_runs.size() && img_runs[k].start == s && (*images)[k].hash == hist_img_hash_[k];
        if (!same) { n_common = s; break; }
    }
    res.n_cached_before = (pos_ == (int)token_history_.size()) ? pos_ : 0;
    res.n_prompt_common = n_common;
    if (pos_ > 0 && pos_ == (int)token_history_.size() && P > pos_ && n_common == pos_) n_reused = pos_;

    // Encode the images that are not in the KV cache (vision encoder, before the prefill timer).
    size_t k_new = 0;
    while (k_new < img_runs.size() && img_runs[k_new].start < n_reused) ++k_new;
    const int H_emb = (int)cfg.n_embd;
    std::vector<std::vector<float>> img_rows(img_runs.size() - k_new);
    if (k_new < img_runs.size()) {
        const auto ti0 = std::chrono::steady_clock::now();
        for (size_t k = k_new; k < img_runs.size(); ++k) {
            auto & rows = img_rows[k - k_new];
            (*images)[k].embed(rows);
            if (rows.size() != (size_t)img_runs[k].n * H_emb) {
                throw std::runtime_error("image " + std::to_string(k) + ": the encoder returned " +
                                         std::to_string(rows.size()) + " floats, expected " +
                                         std::to_string((size_t)img_runs[k].n * H_emb));
            }
        }
        res.n_images_encoded = (int)(img_runs.size() - k_new);
        res.image_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
    }

    auto tp0 = std::chrono::steady_clock::now();
    if (n_reused == 0) {
        reset_kv_and_state();
    }
    const int n_to_prefill = P - n_reused;
    std::vector<const float *> row_ptrs;
    if (k_new < img_runs.size()) {
        // M-RoPE positions from the first new image on (prompt index == KV slot): text t = h = w = r, image token
        // (row, col) of an nx x ny grid (r, r + row, r + col), then r += max(nx, ny) (llama.cpp mtmd / Qwen3-VL).
        row_ptrs.assign((size_t)n_to_prefill, nullptr);
        const int first = img_runs[k_new].start;
        std::vector<int32_t> pos3;
        pos3.reserve((size_t)(P - first) * 3);
        int r = first - rope_delta_;
        size_t k = k_new;
        for (int i = first; i < P;) {
            if (k < img_runs.size() && i == img_runs[k].start) {
                const auto & im = (*images)[k];
                const float * rows = img_rows[k - k_new].data();
                for (int t = 0; t < img_runs[k].n; ++t) {
                    pos3.push_back(r);
                    pos3.push_back(r + t / im.nx);
                    pos3.push_back(r + t % im.nx);
                    row_ptrs[(size_t)(i + t - n_reused)] = rows + (size_t)t * H_emb;
                }
                r += std::max(im.nx, im.ny);
                i += img_runs[k].n;
                ++k;
            } else {
                pos3.push_back(r); pos3.push_back(r); pos3.push_back(r);
                ++r;
                ++i;
            }
        }
        rope_delta_ = P - r;    // slot P continues at position r
        write_rope_tab(first, pos3);
    }
    prefill_range(prompt_tokens.data() + n_reused, n_to_prefill, row_ptrs.empty() ? nullptr : row_ptrs.data());
    for (size_t k = k_new; k < img_runs.size(); ++k) {
        hist_img_start_.push_back(img_runs[k].start);
        hist_img_hash_.push_back((*images)[k].hash);
    }
    auto tp1 = std::chrono::steady_clock::now();

    res.n_prompt_total  = P;
    res.n_prompt_reused = n_reused;
    res.prefill_ms      = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

    if (max_tokens <= 0 || is_cancelled()) return res;

    // Sample first generated token from the last prompt token's logits (always placed in d_logits_[0] by prefill_range)!
    auto td0 = std::chrono::steady_clock::now();
    const int last_row = 0;
    int32_t cur_tok = 0;
    if (pure_greedy) {
        cur_tok = argmax_trunk(last_row);
    } else {
        // Run candidate extraction on row `last_row` only
        SparseDist d0;
        const float margin = std::max(18.0f, 16.0f * std::max(sp.temp, 1.0f) + std::fabs(sp.presence_penalty) + 2.0f);
        launch_logit_candidates_f32(d_logits_.as<float>() + (size_t)last_row * V_full, V_full, 1, margin, kMaxCands,
                                    d_argmax_id_.as<int32_t>(), d_max_val_.as<float>(),
                                    d_cands_.as<LogitCandidate>(), d_cand_cnts_.as<uint32_t>(), stream_);
        HIP_CHECK(hipMemcpyAsync(h_cand_cnts_pin_.ptr, d_cand_cnts_.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
        const uint32_t cnt = h_cand_cnts_pin_.as<uint32_t>()[0];
        std::vector<LogitCandidate> cands;
        if (cnt > 0 && (int)cnt <= kMaxCands) {
            HIP_CHECK(hipMemcpy(h_cands_pin_.ptr, d_cands_.ptr, (size_t)cnt * sizeof(LogitCandidate), hipMemcpyDeviceToHost));
            cands.assign(h_cands_pin_.as<LogitCandidate>(), h_cands_pin_.as<LogitCandidate>() + cnt);
        } else {
            host_full_fallback.resize((size_t)V_full);
            HIP_CHECK(hipMemcpy(host_full_fallback.data(), d_logits_.as<float>() + (size_t)last_row * V_full,
                                (size_t)V_full * sizeof(float), hipMemcpyDeviceToHost));
            cands.resize((size_t)V_full);
            for (int i = 0; i < V_full; ++i) cands[i] = {i, host_full_fallback[i]};
        }
        d0 = build_dist_from_cands(cands, sp, seen_mask);
        cur_tok = d0.sample(rng);
    }

    auto emit_tok = [&](int32_t tok) -> bool {
        if (is_stop(tok)) {
            res.finish_reason = "stop";
            return false;
        }
        res.tokens.push_back(tok);
        res.n_gen++;
        res.mtp.total_tokens++;
        if (need_seen && tok >= 0 && tok < V_full) seen_mask[tok] = 1;
        if (on_token && !on_token(tok)) {
            res.finish_reason = "stop";
            return false;
        }
        if (res.n_gen >= max_tokens) {
            res.finish_reason = "length";
            return false;
        }
        return true;
    };

    if (!emit_tok(cur_tok)) {
        res.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        return res;
    }

    // Seed d_h_mtp_a_ with h_{pos_ - 1} (already stored in d_prefill_h_prev_ by prefill_range!)
    if (has_mtp) {
        HIP_CHECK(hipMemcpyAsync(d_h_mtp_a_.ptr, d_prefill_h_prev_.ptr, 8192 * sizeof(float),
                                 hipMemcpyDeviceToDevice, stream_));
    }

    const bool use_mtp = has_mtp && (n_draft > 0);
    const int max_draft = std::max(0, std::min(3, n_draft));

    int32_t verify_buf[4];
    int32_t target_argmax[4];
    SparseDist draft_dists[4];
    SparseDist target_dists[4];

    cp_.active = cp_.on;
    cp_.n = 0;
    while (res.n_gen < max_tokens && !is_cancelled()) {
        if (pos_ + 4 >= opts_.max_ctx) {
            res.finish_reason = "length";
            break;
        }

        if (!use_mtp) {
            // Standard T=1 decode
            forward_trunk(&cur_tok, 1, true);
            if (has_mtp) {
                HIP_CHECK(hipMemcpyAsync(d_prefill_h_prev_.ptr, d_h_nextn_.ptr, 8192 * sizeof(float),
                                         hipMemcpyDeviceToDevice, stream_));
            }
            if (pure_greedy) {
                cur_tok = argmax_trunk(0);
            } else {
                extract_dists(1, V_full, target_dists, kCycTargetCands);
                cur_tok = target_dists[0].sample(rng);
            }
            if (!emit_tok(cur_tok)) break;
            continue;
        }

        // MTP Speculative Decode (n_draft = 1..3)
        cp_stamp(kCycStart);
        const int rem_toks = max_tokens - res.n_gen;
        const int k_draft  = std::min(max_draft, rem_toks);

        verify_buf[0] = cur_tok;
        const int d_pos0 = pos_ - 1;

        const bool dev_cycle = (pure_greedy || spec_argmax_) && gpu_decode_inputs();
        dev_drafts_k = 0;
        if (dev_cycle) {
            // Argmax drafts stay on the GPU and feed the verify pass directly (GPU token table + GPU PLE gather):
            // no host round trip until the verify results come back.
            run_mtp_draft_chain_dev(verify_buf[0], k_draft, d_pos0);
            flush_stream(1);   // the GPU runs the drafts while the host submits the trunk graph
            for (int d = 0; d < k_draft; ++d) verify_buf[d + 1] = -1;   // known after the next sync
            dev_drafts_k = k_draft;
            cp_stamp(kCycDraftDone);
        } else if (pure_greedy || spec_argmax_) {
            // Argmax drafts, whole chain on the GPU (one sync). Under sampling the trunk's own samples decide.
            run_mtp_draft_chain_greedy(verify_buf[0], k_draft, d_pos0, verify_buf + 1);
            cp_stamp(kCycDraftDone);
        } else {
            // Stochastic drafts are sampled on the host from the draft candidates; the draft step itself
            // doesn't wait for its argmax (extract_dists syncs once).
            float * h_in  = d_h_mtp_a_.as<float>();
            float * h_out = d_h_mtp_b_.as<float>();
            for (int d = 0; d < k_draft; ++d) {
                (void)run_mtp_draft_step(verify_buf[d], h_in, d_pos0 + d, h_out, true, /*sync_result=*/false);
                cp_stamp(kCycDraftDone);
                extract_dists(1, V_draft, &draft_dists[d], kCycDraftCands);
                verify_buf[d + 1] = draft_dists[d].sample(rng);
                std::swap(h_in, h_out);
            }
        }
        res.mtp.draft_proposed += k_draft;

        const int T = k_draft + 1;
        const int saved_pos  = pos_;
        const size_t saved_hist = token_history_.size();
        forward_trunk(verify_buf, T, true, false, dev_cycle ? d_verify_tok_.as<int32_t>() : nullptr);
        cp_stamp(kCycTrunkDone);
        res.mtp.verify_calls++;
        // After the sync that ends the verify: the drafts are on the host, fix the placeholders.
        auto fetch_drafts = [&]() {
            if (dev_drafts_k <= 0) return;
            const int32_t * hd = h_mtp_tok_pin_.as<int32_t>() + 32;
            for (int d = 0; d < dev_drafts_k; ++d) {
                verify_buf[d + 1] = hd[d];
                token_history_[saved_hist + 1 + d] = hd[d];
            }
            if (check_dev_cycle_) {
                // the verify's PLE input (GPU gather of the device tokens) must equal the host gather of the
                // tokens now known on the host, with the committed history before them
                const int H = (int)gguf_.config().n_embd;
                std::vector<float> g((size_t)T * H), c((size_t)T * H);
                HIP_CHECK(hipStreamSynchronize(stream_));
                HIP_CHECK(hipMemcpy(g.data(), d_ple_emb_.ptr, g.size() * sizeof(float), hipMemcpyDeviceToHost));
                gather_ple_embd_cpu(verify_buf, T, saved_pos, c.data());
                dev_check_rows_ += T;
                if (std::memcmp(g.data(), c.data(), g.size() * sizeof(float)) != 0) {
                    dev_check_bad_++;
                    std::fprintf(stderr, "[devcycle] PLE MISMATCH at pos %d (T=%d), %llu bad cycles, %llu rows checked\n",
                                 saved_pos, T, (unsigned long long)dev_check_bad_, (unsigned long long)dev_check_rows_);
                }
            }
        };

        int n_acc = 0;
        int32_t bonus_tok = 0;

        if (pure_greedy) {
            launch_argmax_rows_f32(d_logits_.as<float>(), V_full, T, d_argmax_id_.as<int32_t>(), stream_);
            cp_stamp(kCycTargetCands);
            if (dev_cycle) {
                const void * src[1] = {d_argmax_id_.ptr};
                void * dst[1]       = {const_cast<void *>(dev_ptr(h_argmax_pin_))};
                const size_t nb[1]  = {(size_t)T * sizeof(int32_t)};
                launch_copy_from_host(src, dst, nb, 1, stream_);
                queue_draft_readback();
                cp_stamp(kCycReadback);
            } else {
                HIP_CHECK(hipMemcpyAsync(h_argmax_pin_.ptr, d_argmax_id_.ptr,
                                         (size_t)T * sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
            }
            wait_stream();
            std::memcpy(target_argmax, h_argmax_pin_.ptr, (size_t)T * sizeof(int32_t));
            fetch_drafts();

            while (n_acc < k_draft && target_argmax[n_acc] == verify_buf[n_acc + 1]) {
                res.mtp.acc_by_slot[n_acc]++;
                n_acc++;
            }
            bonus_tok = target_argmax[n_acc];
        } else if (spec_argmax_) {
            // Sample the target at each column in order with the request's RNG and keep going while the sample
            // equals the draft: every produced token is a plain sample of the target, so the output has exactly
            // the distribution (and RNG use) of non-speculative decoding. Row d's penalties see the accepted
            // drafts before it.
            extract_raw(T, V_full, kCycTargetCands);
            fetch_drafts();
            bonus_tok = -1;
            const auto td_0 = std::chrono::steady_clock::now();
            for (int d = 0; d <= k_draft; ++d) {
                const SparseDist pd = build_dist_from_cands(raw_cands[d], sp, seen_mask);
                const int32_t y = pd.sample(rng);
                if (d < k_draft && y == verify_buf[d + 1]) {
                    res.mtp.acc_by_slot[n_acc]++;
                    n_acc++;
                    if (need_seen && y >= 0 && y < V_full) seen_mask[y] = 1;
                    continue;
                }
                bonus_tok = y;
                break;
            }
            if (cp_.active) {
                cp_.dist_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td_0).count();
            }
        } else {
            extract_dists(T, V_full, target_dists, kCycTargetCands);
            bool rejected = false;
            for (int d = 0; d < k_draft; ++d) {
                const int32_t cand = verify_buf[d + 1];
                const float p_val = target_dists[d].prob_of(cand);
                const float q_val = draft_dists[d].prob_of(cand);
                if (q_val > 0.0f && ud01(rng) * q_val <= p_val) {
                    res.mtp.acc_by_slot[n_acc]++;
                    n_acc++;
                } else {
                    bonus_tok = sample_residual(target_dists[d], draft_dists[d], rng);
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                bonus_tok = target_dists[k_draft].sample(rng);
            }
        }
        res.mtp.draft_accepted += n_acc;
        if (n_draft_extra_ > 0 && use_ic) {
            for (int d = 0; d < k_draft; ++d) {
                if (verify_buf[d + 1] < V_draft) continue;   // drafted from the prompt-aware extra rows
                res.mtp.draft_extra_proposed++;
                if (d < n_acc) res.mtp.draft_extra_accepted++;
            }
        }
        cp_stamp(kCycHostDecided);

        // Emit accepted draft tokens + bonus token one by one (stopping immediately on EOS / stop / cancel!)
        bool keep_going = true;
        int committed_idx = n_acc; // index inside [0..T-1] of last trunk-processed token to retain
        for (int a = 0; a < n_acc; ++a) {
            if (!emit_tok(verify_buf[a + 1])) {
                // Stopped at verify_buf[a+1]: retain trunk state up through verify_buf[a] (index a)!
                committed_idx = a;
                keep_going = false;
                break;
            }
        }
        if (keep_going) {
            cur_tok = bonus_tok;
            if (!emit_tok(cur_tok)) {
                keep_going = false;
            }
        }

        // Save trunk hidden state at `committed_idx` (and mirror to d_prefill_h_prev_ for next-turn reuse!)
        HIP_CHECK(hipMemcpyAsync(d_h_mtp_a_.ptr, d_h_nextn_.as<float>() + (size_t)committed_idx * 8192,
                                 8192 * sizeof(float), hipMemcpyDeviceToDevice, stream_));
        HIP_CHECK(hipMemcpyAsync(d_prefill_h_prev_.ptr, d_h_mtp_a_.ptr,
                                 8192 * sizeof(float), hipMemcpyDeviceToDevice, stream_));

        if (committed_idx < k_draft) {
            restore_recurrent_snapshot(committed_idx);
            pos_ = saved_pos + committed_idx + 1;
            token_history_.resize(saved_hist + committed_idx + 1);
        }

        if (!keep_going) break;
    }

    HIP_CHECK(hipStreamSynchronize(stream_));
    res.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    res.mtp.decode_ms = res.decode_ms;
    if (check_dev_cycle_) {
        std::fprintf(stderr, "[devcycle] PLE check: %llu rows checked, %llu bad cycles -> %s\n",
                     (unsigned long long)dev_check_rows_, (unsigned long long)dev_check_bad_,
                     dev_check_bad_ == 0 ? "OK" : "MISMATCH");
    }
    if (cp_.active) {
        cp_stamp(kCycStart);   // closes the last cycle
        cp_.active = false;
        cp_report();
    }
    return res;
}

} // namespace qwen4
