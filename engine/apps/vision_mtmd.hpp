#pragma once

// Vision encoder for the server: llama.cpp's mtmd library (qwen3vl merger projector, the model's mmproj-*.gguf),
// loaded at runtime from a llama.cpp release folder (mtmd, llama, ggml, ggml-base and the ggml-cpu-* backends;
// release b13502, see third_party/llama.cpp/README.md). Runs on the CPU (no VRAM) or, with use_gpu, on the GPU through
// the release's ggml-vulkan backend (the Vulkan device with the engine's PCI bus id).
//
// prepare() decodes and preprocesses an image (smart resize to the merged-patch grid, cached by content hash);
// embed() runs the ViT + merger and returns one n_embd row per image token (cached as well).

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace qwen4 {

class VisionEncoder {
public:
    struct Options {
        std::string mmproj;            // mmproj-*.gguf (vision projector)
        std::string text_model;        // the LLM GGUF (shard 1): only its vocabulary is loaded (mtmd needs it)
        std::string lib_dir;           // folder with mtmd / llama / ggml DLLs
        int  n_threads        = 0;     // 0 = physical cores (hardware threads / 2)
        int  image_min_tokens = 0;     // 0 = model default
        int  image_max_tokens = 0;     // 0 = model default (46 x 46 for qwen3vl)
        size_t cache_mib      = 512;   // embeddings kept for re-use (multi-turn requests resend their images)
        bool verbose          = false; // llama.cpp log output (otherwise warnings and errors only)
        bool use_gpu          = false; // encoder on the GPU (ggml-vulkan.dll), else the CPU
        std::string gpu_pci_id;        // PCI bus id of the GPU to use ("0000:03:00.0"); empty = the GPU with the most memory
    };
    struct Image {
        uint64_t hash = 0;
        int nx = 0, ny = 0;            // merged-patch grid (columns, rows): nx * ny image tokens
        int width = 0, height = 0;     // decoded image size
    };

    VisionEncoder();
    ~VisionEncoder();
    VisionEncoder(const VisionEncoder &) = delete;
    VisionEncoder & operator=(const VisionEncoder &) = delete;

    // Loads the libraries, the vocabulary and the projector. Returns false with a message on failure.
    bool init(const Options & opts, std::string & err);
    bool ok() const;
    bool on_gpu() const;               // true = the encoder runs on the GPU
    void reset();                      // unloads the projector (frees its memory; the libraries stay loaded)
    int  n_embd() const;
    std::string describe() const;      // one line for the log

    // Decodes + preprocesses an encoded image file (png, jpg, gif, bmp, ...). Throws on failure. Thread-safe.
    Image prepare(const std::string & file_bytes);
    // nx * ny * n_embd floats for an image returned by prepare() (encodes it unless cached). Throws. Thread-safe.
    void embed(uint64_t hash, std::vector<float> & out);

    struct Stats { uint64_t prepared = 0, encoded = 0, cache_hits = 0; double encode_ms = 0.0; };
    Stats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// Image bytes from an OpenAI image_url: "data:<mime>;base64,<data>" (or plain base64). Throws otherwise.
std::string decode_image_url(const std::string & url);

} // namespace qwen4
