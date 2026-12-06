#pragma once

#include "qwen4/types.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

struct GgufTensorInfo {
    std::string name;
    uint32_t    n_dims     = 0;
    uint64_t    ne[4]      = {1, 1, 1, 1};
    GgmlType    type       = GgmlType::F32;
    uint64_t    data_offs  = 0; // absolute byte offset inside its shard file
    size_t      nbytes     = 0;
    int         shard_idx  = 0;
};

struct GgufShard {
    std::string path;
#ifdef _WIN32
    void *      file_handle = nullptr; // HANDLE from CreateFileW
    void *      map_handle  = nullptr; // HANDLE from CreateFileMappingW
#else
    int         fd         = -1;
#endif
    void *      mmap_base  = nullptr;
    size_t      file_size  = 0;
    uint64_t    data_start = 0;
};

// Zero-dependency multi-shard GGUF v3 parser + mmap reader for Qwen4-35B-A3B.
class GgufModelFile {
public:
    GgufModelFile() = default;
    ~GgufModelFile();

    GgufModelFile(const GgufModelFile &) = delete;
    GgufModelFile & operator=(const GgufModelFile &) = delete;

    // Opens shard 1 (and automatically discovers sibling -0000N-of-000NN.gguf shards).
    void open(const std::string & first_shard_path);
    void close();

    const ModelConfig & config() const { return cfg_; }
    const std::unordered_map<std::string, GgufTensorInfo> & tensors() const { return tensors_; }
    const GgufTensorInfo * find_tensor(const std::string & name) const;
    const GgufTensorInfo & require_tensor(const std::string & name) const;

    // Direct pointer into mmap'd shard (for zero-copy reading or hipMemcpy to VRAM/pinned RAM).
    const void * tensor_data(const GgufTensorInfo & info) const;

    // Reads a tensor's bytes into dst with large sequential file reads (not through the mapping), so a cold
    // table on a slow drive is loaded at full sequential speed instead of by random page faults.
    void read_tensor(const GgufTensorInfo & info, void * dst) const;
    // Same for the byte range [offset, offset + len) of a tensor.
    void read_tensor_range(const GgufTensorInfo & info, size_t offset, size_t len, void * dst) const;

    // PLE n-gram hash constants (read from GGUF KV)
    struct PleMeta {
        uint32_t layer_idx      = 1;
        uint32_t ngram_size     = 3;
        uint32_t heads_per_ngram= 8;
        uint32_t n_heads        = 16;
        uint32_t head_dim       = 128;
        uint32_t conv_kernel    = 4;
        uint32_t eos_token_id   = 0;
        uint32_t image_token_id = 0;
        std::vector<uint64_t> layer_multipliers;
        std::vector<uint32_t> head_offsets;
        std::vector<uint32_t> head_vocab_sizes;
    };
    const PleMeta & ple() const { return ple_; }

    size_t num_shards() const { return shards_.size(); }

private:
    void parse_shard(int shard_idx, const std::string & path);

    ModelConfig cfg_;
    PleMeta     ple_;
    std::vector<GgufShard> shards_;
    std::unordered_map<std::string, GgufTensorInfo> tensors_;
};

} // namespace qwen4
