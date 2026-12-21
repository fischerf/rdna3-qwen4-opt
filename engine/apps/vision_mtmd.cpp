#include "vision_mtmd.hpp"

// llama.cpp public headers (b13502): declarations only, every function is resolved at runtime.
#include "mtmd.h"
#include "mtmd-helper.h"
#include "llama.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <unordered_map>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace fs = std::filesystem;

namespace qwen4 {

namespace {

#ifdef _WIN32
using LibHandle = HMODULE;
LibHandle lib_open(const fs::path & p) {
    // The library's own folder first for its dependencies (ggml.dll, ggml-base.dll, libomp.dll ...), then the
    // exe folder (VC++ runtime of the package) and System32.
    return LoadLibraryExW(p.wstring().c_str(), nullptr,
                          LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
}
void * lib_sym(LibHandle h, const char * name) { return reinterpret_cast<void *>(GetProcAddress(h, name)); }
void lib_close(LibHandle h) { if (h) FreeLibrary(h); }
std::string lib_error() { return "error " + std::to_string((unsigned long)GetLastError()); }
const char * kLibPrefix = "";
const char * kLibSuffix = ".dll";
#else
using LibHandle = void *;
LibHandle lib_open(const fs::path & p) { return dlopen(p.c_str(), RTLD_NOW | RTLD_GLOBAL); }
void * lib_sym(LibHandle h, const char * name) { return dlsym(h, name); }
void lib_close(LibHandle h) { if (h) dlclose(h); }
std::string lib_error() { const char * e = dlerror(); return e ? e : "unknown error"; }
const char * kLibPrefix = "lib";
const char * kLibSuffix = ".so";
#endif

uint64_t hash_bytes(const std::string & s) {
    // FNV-1a 64 with the length mixed in (identity of an image for the KV cache and the embedding cache)
    uint64_t h = 1469598103934665603ULL ^ (uint64_t)s.size();
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    h ^= h >> 29; h *= 0xbf58476d1ce4e5b9ULL; h ^= h >> 32;
    return h;
}

// ggml_backend_load() registers a backend again on every call: each library is registered once per process
// (the libraries are never unloaded, see ~Impl), also when the encoder is re-created (GPU -> CPU fallback).
std::mutex g_reg_mu;
std::set<std::string> g_registered;

std::string lower(std::string s) {
    for (auto & c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

} // namespace

struct VisionEncoder::Impl {
    Options opts;
    std::vector<LibHandle> libs;
    llama_model * vocab_model = nullptr;
    mtmd_context * ctx = nullptr;
    int n_embd = 0;
    std::string cpu_backend;
    ggml_backend_dev_t gpu = nullptr;   // device of the encoder, nullptr = CPU
    std::string gpu_desc;
    mutable std::mutex mu;

    struct Entry {
        mtmd_input_chunk * chunk = nullptr;
        Image img;
        std::vector<float> rows;      // empty until encoded
        uint64_t last_use = 0;
    };
    std::unordered_map<uint64_t, Entry> cache;
    uint64_t tick = 0;
    Stats st;

#define QV_FN(name) decltype(&::name) name = nullptr;
    QV_FN(ggml_backend_load)
    QV_FN(ggml_backend_reg_count)
    QV_FN(ggml_backend_dev_count)
    QV_FN(ggml_backend_dev_get)
    QV_FN(ggml_backend_dev_get_props)
    QV_FN(llama_backend_init)
    QV_FN(llama_log_set)
    QV_FN(llama_model_default_params)
    QV_FN(llama_model_load_from_file)
    QV_FN(llama_model_free)
    QV_FN(gguf_init_from_file)
    QV_FN(gguf_find_key)
    QV_FN(gguf_get_kv_type)
    QV_FN(gguf_get_val_u32)
    QV_FN(gguf_free)
    QV_FN(mtmd_helper_log_set)
    QV_FN(mtmd_context_params_default)
    QV_FN(mtmd_init_from_file)
    QV_FN(mtmd_free)
    QV_FN(mtmd_support_vision)
    QV_FN(mtmd_decode_use_mrope)
    QV_FN(mtmd_default_marker)
    QV_FN(mtmd_input_chunks_init)
    QV_FN(mtmd_input_chunks_size)
    QV_FN(mtmd_input_chunks_get)
    QV_FN(mtmd_input_chunks_free)
    QV_FN(mtmd_input_chunk_get_type)
    QV_FN(mtmd_input_chunk_get_n_tokens)
    QV_FN(mtmd_input_chunk_get_tokens_image)
    QV_FN(mtmd_input_chunk_copy)
    QV_FN(mtmd_input_chunk_free)
    QV_FN(mtmd_image_tokens_get_decoder_pos)
    QV_FN(mtmd_tokenize)
    QV_FN(mtmd_encode_chunk)
    QV_FN(mtmd_get_output_embd)
    QV_FN(mtmd_bitmap_free)
    QV_FN(mtmd_bitmap_get_nx)
    QV_FN(mtmd_bitmap_get_ny)
    QV_FN(mtmd_helper_bitmap_init_from_buf)
    QV_FN(mtmd_helper_init_opt_default)
    QV_FN(mtmd_helper_video_free)
#undef QV_FN

    ~Impl() {
        for (auto & kv : cache) if (kv.second.chunk && mtmd_input_chunk_free) mtmd_input_chunk_free(kv.second.chunk);
        cache.clear();
        if (ctx && mtmd_free) mtmd_free(ctx);
        if (vocab_model && llama_model_free) llama_model_free(vocab_model);
        // the libraries stay loaded: ggml keeps global state (backend registry, thread pools) until process exit
    }

    static void log_cb(enum ggml_log_level level, const char * text, void * user) {
        const auto * self = static_cast<const Impl *>(user);
        if (self->opts.verbose || level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
            std::fputs(text, stderr);
        }
    }

    void evict_locked() {
        size_t bytes = 0;
        for (auto & kv : cache) bytes += kv.second.rows.size() * sizeof(float);
        const size_t limit = opts.cache_mib << 20;
        while ((bytes > limit || cache.size() > 64) && !cache.empty()) {
            auto victim = cache.begin();
            for (auto it = cache.begin(); it != cache.end(); ++it) {
                if (it->second.last_use < victim->second.last_use) victim = it;
            }
            bytes -= victim->second.rows.size() * sizeof(float);
            if (victim->second.chunk) mtmd_input_chunk_free(victim->second.chunk);
            cache.erase(victim);
        }
    }
};

VisionEncoder::VisionEncoder() = default;
VisionEncoder::~VisionEncoder() = default;

bool VisionEncoder::ok() const { return p_ && p_->ctx != nullptr; }
bool VisionEncoder::on_gpu() const { return ok() && p_->gpu != nullptr; }
void VisionEncoder::reset() { p_.reset(); }
int VisionEncoder::n_embd() const { return p_ ? p_->n_embd : 0; }

std::string VisionEncoder::describe() const {
    if (!ok()) return "vision: off";
    const std::string where = p_->gpu ? "on the GPU (" + p_->gpu_desc + ")"
                                      : "on the CPU (" + p_->cpu_backend + ", " + std::to_string(p_->opts.n_threads) + " threads)";
    return "vision: " + fs::path(p_->opts.mmproj).filename().string() + " " + where + ", max " +
           (p_->opts.image_max_tokens > 0 ? std::to_string(p_->opts.image_max_tokens) : std::string("default")) +
           " tokens per image" + (p_->opts.use_gpu && !p_->gpu ? " (GPU requested, not usable: " + p_->gpu_desc + ")" : "");
}

VisionEncoder::Stats VisionEncoder::stats() const {
    if (!p_) return {};
    std::lock_guard<std::mutex> lk(p_->mu);
    return p_->st;
}

bool VisionEncoder::init(const Options & opts_in, std::string & err) {
    auto p = std::make_unique<Impl>();
    p->opts = opts_in;
    if (p->opts.n_threads <= 0) p->opts.n_threads = std::max(1u, std::thread::hardware_concurrency() / 2);

    const fs::path dir = fs::absolute(fs::path(p->opts.lib_dir));
    auto lib_path = [&](const char * base) { return dir / (std::string(kLibPrefix) + base + kLibSuffix); };
    if (!fs::exists(lib_path("mtmd"))) {
        err = "mtmd library not found in " + dir.string() + " (llama.cpp release folder, see --vision-lib)";
        return false;
    }

    // 1. Libraries (first: they must stay loaded while the CPU variants are probed below; an unload + reload of
    //    ggml-base trips its terminate-handler check, GGML_ASSERT(prev != ggml_uncaught_exception)).
    for (const char * base : {"ggml-base", "ggml", "llama", "mtmd"}) {
        LibHandle h = lib_open(lib_path(base));
        if (!h) {
            err = "cannot load " + lib_path(base).string() + " (" + lib_error() + ")";
            return false;
        }
        p->libs.push_back(h);
    }

    // 2. CPU backend: the best ggml-cpu-* variant for this CPU by its own score (what ggml_backend_load_all does),
    //    loaded explicitly so that nothing loads the GPU backends of the release (Vulkan): the encoder needs no VRAM.
    using score_fn_t = int (*)();
    fs::path best;
    int best_score = 0;
    std::error_code ec;
    for (const auto & e : fs::directory_iterator(dir, ec)) {
        const std::string fn = e.path().filename().string();
        const std::string pre = std::string(kLibPrefix) + "ggml-cpu";
        if (fn.rfind(pre, 0) != 0 || e.path().extension().string() != kLibSuffix) continue;
        LibHandle h = lib_open(e.path());
        if (!h) continue;
        auto score = reinterpret_cast<score_fn_t>(lib_sym(h, "ggml_backend_score"));
        const int s = score ? score() : 0;
        if (s > best_score) { best_score = s; best = e.path(); }
        lib_close(h);
    }
    if (best.empty()) {
        err = "no usable ggml-cpu backend in " + dir.string();
        return false;
    }
    p->cpu_backend = best.stem().string();

    // 3. Symbols.
    auto resolve = [&](auto & fn, const char * name) -> bool {
        for (LibHandle h : p->libs) {
            if (void * s = lib_sym(h, name)) { fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(s); return true; }
        }
        err = std::string("symbol ") + name + " not found (llama.cpp release must be b13502-compatible)";
        return false;
    };
#define QV_RESOLVE(name) if (!resolve(p->name, #name)) return false;
    QV_RESOLVE(ggml_backend_load)
    QV_RESOLVE(ggml_backend_dev_count)
    QV_RESOLVE(ggml_backend_dev_get)
    QV_RESOLVE(ggml_backend_dev_get_props)
    QV_RESOLVE(ggml_backend_reg_count)
    QV_RESOLVE(llama_backend_init)
    QV_RESOLVE(llama_log_set)
    QV_RESOLVE(llama_model_default_params)
    QV_RESOLVE(llama_model_load_from_file)
    QV_RESOLVE(llama_model_free)
    QV_RESOLVE(gguf_init_from_file)
    QV_RESOLVE(gguf_find_key)
    QV_RESOLVE(gguf_get_kv_type)
    QV_RESOLVE(gguf_get_val_u32)
    QV_RESOLVE(gguf_free)
    QV_RESOLVE(mtmd_helper_log_set)
    QV_RESOLVE(mtmd_context_params_default)
    QV_RESOLVE(mtmd_init_from_file)
    QV_RESOLVE(mtmd_free)
    QV_RESOLVE(mtmd_support_vision)
    QV_RESOLVE(mtmd_decode_use_mrope)
    QV_RESOLVE(mtmd_default_marker)
    QV_RESOLVE(mtmd_input_chunks_init)
    QV_RESOLVE(mtmd_input_chunks_size)
    QV_RESOLVE(mtmd_input_chunks_get)
    QV_RESOLVE(mtmd_input_chunks_free)
    QV_RESOLVE(mtmd_input_chunk_get_type)
    QV_RESOLVE(mtmd_input_chunk_get_n_tokens)
    QV_RESOLVE(mtmd_input_chunk_get_tokens_image)
    QV_RESOLVE(mtmd_input_chunk_copy)
    QV_RESOLVE(mtmd_input_chunk_free)
    QV_RESOLVE(mtmd_image_tokens_get_decoder_pos)
    QV_RESOLVE(mtmd_tokenize)
    QV_RESOLVE(mtmd_encode_chunk)
    QV_RESOLVE(mtmd_get_output_embd)
    QV_RESOLVE(mtmd_bitmap_free)
    QV_RESOLVE(mtmd_bitmap_get_nx)
    QV_RESOLVE(mtmd_bitmap_get_ny)
    QV_RESOLVE(mtmd_helper_bitmap_init_from_buf)
    QV_RESOLVE(mtmd_helper_init_opt_default)
    QV_RESOLVE(mtmd_helper_video_free)
#undef QV_RESOLVE

    p->llama_log_set(&Impl::log_cb, p.get());
    p->mtmd_helper_log_set(&Impl::log_cb, p.get());
    auto register_once = [&](const fs::path & lib) -> bool {
        std::lock_guard<std::mutex> lk(g_reg_mu);
        const std::string key = lower(lib.string());
        if (g_registered.count(key)) return true;
        if (!p->ggml_backend_load(lib.string().c_str())) return false;
        g_registered.insert(key);
        return true;
    };
    if (!register_once(best)) {
        err = "cannot register the CPU backend " + best.string();
        return false;
    }
    // GPU: the release's Vulkan backend; the device = the engine's GPU by PCI bus id, else the discrete GPU with the
    // most memory. Any failure here leaves the encoder on the CPU (gpu_desc says why).
    if (p->opts.use_gpu) {
        const fs::path vk = lib_path("ggml-vulkan");
        if (!fs::exists(vk) || !register_once(vk)) {
            p->gpu_desc = "no " + vk.filename().string();
        } else {
            const std::string want = lower(p->opts.gpu_pci_id);
            ggml_backend_dev_t by_id = nullptr, by_mem = nullptr;
            size_t best_mem = 0;
            std::string id_desc, mem_desc;
            for (size_t i = 0; i < p->ggml_backend_dev_count(); ++i) {
                ggml_backend_dev_t d = p->ggml_backend_dev_get(i);
                ggml_backend_dev_props pr{};
                p->ggml_backend_dev_get_props(d, &pr);
                if (pr.type != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
                const std::string desc = std::string(pr.name ? pr.name : "?") + " " + (pr.description ? pr.description : "");
                if (!want.empty() && pr.device_id && lower(pr.device_id) == want) { by_id = d; id_desc = desc; }
                if (pr.memory_total > best_mem) { best_mem = pr.memory_total; by_mem = d; mem_desc = desc; }
            }
            p->gpu = by_id ? by_id : by_mem;
            p->gpu_desc = by_id ? id_desc : by_mem ? mem_desc : "no Vulkan GPU";
        }
    }
    p->llama_backend_init();   // a backend is registered: does not load the others

    // 3. Vocabulary of the LLM (mtmd tokenizes its <|vision_start|> / <|vision_end|> markers and takes the M-RoPE
    //    position layout from the model's rope type).
    llama_model_params mp = p->llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    p->vocab_model = p->llama_model_load_from_file(p->opts.text_model.c_str(), mp);
    if (!p->vocab_model) {
        err = "cannot load the vocabulary of " + p->opts.text_model;
        return false;
    }
    // Width of the projector output = LLM input width. llama_model_n_embd_inp() is 0 for a vocab-only model and mtmd has
    // no getter, so it comes from the projector's metadata.
    {
        gguf_init_params gp{true, nullptr};
        gguf_context * g = p->gguf_init_from_file(p->opts.mmproj.c_str(), gp);
        if (!g) {
            err = "cannot read " + p->opts.mmproj;
            return false;
        }
        const int64_t k = p->gguf_find_key(g, "clip.vision.projection_dim");
        if (k >= 0 && p->gguf_get_kv_type(g, k) == GGUF_TYPE_UINT32) p->n_embd = (int)p->gguf_get_val_u32(g, k);
        p->gguf_free(g);
        if (p->n_embd <= 0) {
            err = p->opts.mmproj + ": no clip.vision.projection_dim";
            return false;
        }
    }

    // 4. Projector.
    mtmd_context_params cp = p->mtmd_context_params_default();
    cp.use_gpu = p->gpu != nullptr;
    cp.device = p->gpu;
    cp.n_threads = p->opts.n_threads;
    cp.print_timings = p->opts.verbose;
    cp.warmup = p->gpu != nullptr;              // GPU: allocates the compute buffers now (the caller checks the VRAM
                                                //      afterwards); CPU: a warmup encode would cost seconds at every start
    if (p->opts.image_min_tokens > 0) cp.image_min_tokens = p->opts.image_min_tokens;
    if (p->opts.image_max_tokens > 0) cp.image_max_tokens = p->opts.image_max_tokens;
    p->ctx = p->mtmd_init_from_file(p->opts.mmproj.c_str(), p->vocab_model, cp);
    if (!p->ctx) {
        err = "cannot load the vision projector " + p->opts.mmproj;
        return false;
    }
    if (!p->mtmd_support_vision(p->ctx)) {
        err = p->opts.mmproj + " has no vision encoder";
        return false;
    }
    if (!p->mtmd_decode_use_mrope(p->ctx)) {
        err = "the projector does not use M-RoPE positions (not a Qwen-VL projector?)";
        return false;
    }
    p_ = std::move(p);
    return true;
}

VisionEncoder::Image VisionEncoder::prepare(const std::string & bytes) {
    if (!ok()) throw std::runtime_error("vision encoder not loaded");
    Impl & p = *p_;
    const uint64_t h = hash_bytes(bytes);
    std::lock_guard<std::mutex> lk(p.mu);
    auto it = p.cache.find(h);
    if (it != p.cache.end()) {
        it->second.last_use = ++p.tick;
        p.st.cache_hits++;
        return it->second.img;
    }

    mtmd_helper_bitmap_wrapper bw = p.mtmd_helper_bitmap_init_from_buf(
        p.ctx, reinterpret_cast<const unsigned char *>(bytes.data()), bytes.size(), false, p.mtmd_helper_init_opt_default());
    if (bw.video_ctx) p.mtmd_helper_video_free(bw.video_ctx);
    if (!bw.bitmap) throw std::runtime_error("cannot decode the image (supported: png, jpg, gif, bmp, tga, pnm)");

    Image img;
    img.hash = h;
    img.width = (int)p.mtmd_bitmap_get_nx(bw.bitmap);
    img.height = (int)p.mtmd_bitmap_get_ny(bw.bitmap);

    mtmd_input_chunks * chunks = p.mtmd_input_chunks_init();
    const char * marker = p.mtmd_default_marker();
    mtmd_input_text txt{marker, std::strlen(marker), false, true};
    const mtmd_bitmap * bmps[1] = {bw.bitmap};
    const int32_t rc = p.mtmd_tokenize(p.ctx, chunks, &txt, bmps, 1);
    p.mtmd_bitmap_free(bw.bitmap);
    mtmd_input_chunk * img_chunk = nullptr;
    if (rc == 0) {
        for (size_t i = 0; i < p.mtmd_input_chunks_size(chunks); ++i) {
            const mtmd_input_chunk * c = p.mtmd_input_chunks_get(chunks, i);
            if (p.mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                img_chunk = p.mtmd_input_chunk_copy(c);
                break;
            }
        }
    }
    p.mtmd_input_chunks_free(chunks);
    if (rc != 0 || !img_chunk) throw std::runtime_error("image preprocessing failed (mtmd_tokenize " + std::to_string(rc) + ")");

    const size_t n = p.mtmd_input_chunk_get_n_tokens(img_chunk);
    const mtmd_image_tokens * it_img = p.mtmd_input_chunk_get_tokens_image(img_chunk);
    const mtmd_decoder_pos last = p.mtmd_image_tokens_get_decoder_pos(it_img, 0, n - 1);
    img.nx = (int)last.x + 1;
    img.ny = (int)last.y + 1;
    if (n == 0 || (size_t)img.nx * img.ny != n) {
        p.mtmd_input_chunk_free(img_chunk);
        throw std::runtime_error("unexpected image token layout (" + std::to_string(n) + " tokens, grid " +
                                 std::to_string(img.nx) + "x" + std::to_string(img.ny) + ")");
    }

    Impl::Entry e;
    e.chunk = img_chunk;
    e.img = img;
    e.last_use = ++p.tick;
    p.cache.emplace(h, std::move(e));
    p.st.prepared++;
    p.evict_locked();
    return img;
}

void VisionEncoder::embed(uint64_t hash, std::vector<float> & out) {
    if (!ok()) throw std::runtime_error("vision encoder not loaded");
    Impl & p = *p_;
    std::lock_guard<std::mutex> lk(p.mu);
    auto it = p.cache.find(hash);
    if (it == p.cache.end()) throw std::runtime_error("image not prepared (evicted from the cache?)");
    Impl::Entry & e = it->second;
    e.last_use = ++p.tick;
    if (e.rows.empty()) {
        const auto t0 = std::chrono::steady_clock::now();
        if (p.mtmd_encode_chunk(p.ctx, e.chunk) != 0) throw std::runtime_error("vision encoder failed");
        const float * emb = p.mtmd_get_output_embd(p.ctx);
        const size_t n = (size_t)e.img.nx * e.img.ny * p.n_embd;
        e.rows.assign(emb, emb + n);
        p.st.encoded++;
        p.st.encode_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    } else {
        p.st.cache_hits++;
    }
    out = e.rows;
    p.evict_locked();
}

std::string decode_image_url(const std::string & url) {
    std::string b64;
    if (url.rfind("data:", 0) == 0) {
        const size_t comma = url.find(',');
        if (comma == std::string::npos || url.compare(0, comma, "data:") == 0 ||
            url.substr(0, comma).find(";base64") == std::string::npos) {
            throw std::runtime_error("image_url: only base64 data URLs are supported (data:image/...;base64,...)");
        }
        b64 = url.substr(comma + 1);
    } else if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0 || url.rfind("file:", 0) == 0) {
        throw std::runtime_error("image_url: remote and file URLs are not supported, send the image as a base64 data URL");
    } else {
        b64 = url;
    }
    static const auto table = [] {
        std::vector<int> t(256, -1);
        const char * a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) t[(unsigned char)a[i]] = i;
        t['-'] = 62; t['_'] = 63;   // base64url
        return t;
    }();
    std::string out;
    out.reserve(b64.size() * 3 / 4);
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char c : b64) {
        if (c == '=' || c == '\r' || c == '\n' || c == ' ' || c == '\t') continue;
        const int v = table[c];
        if (v < 0) throw std::runtime_error("image_url: invalid base64 data");
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) { bits -= 8; out.push_back((char)((acc >> bits) & 0xFF)); }
    }
    if (out.empty()) throw std::runtime_error("image_url: empty image");
    return out;
}

} // namespace qwen4
