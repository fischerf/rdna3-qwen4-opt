// KV-cache quality check: next-token distributions of one engine configuration vs a stored reference run.
//
// Feeds one long text through the trunk, prefilling up to each depth in --depths and then scoring --n-eval
// consecutive positions with T=1 (bit-deterministic) forward passes. Pass 1 (--save) stores the reference log-probs,
// pass 2 (--base) compares: KL divergence(ref || test), top-1 agreement, perplexity of the real next token.
//
//   test_kv_kld --text corpus.txt --kv q8_0 --save ref.bin           (reference, e.g. Q8_0 KV)
//   test_kv_kld --text corpus.txt --kv q8_0 --base ref.bin           (noise floor: batched prefill is not deterministic)
//   test_kv_kld --text corpus.txt --kv q4_0 --base ref.bin           (configuration under test)
//
// Reference format: per position the next token, the argmax and all log-probs > kKeepLogProb (id + float); the
// remaining probability mass is stored as one tail value, so the KL divergence is exact up to that lumped tail.
#include "qwen4/engine.hpp"
#include "qwen4/model_path.hpp"
#include "qwen4/tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr float    kKeepLogProb = -25.0f;  // p < 1.4e-11 goes into the tail
constexpr uint32_t kMagic       = 0x444C4B31; // "1KLD"

struct Seg {
    int depth = 0;
    std::vector<double> kld;
    std::vector<double> nll_ref, nll_test;
    int top1_same = 0;
};

double log_sum_exp(const std::vector<float> & l) {
    float m = -INFINITY;
    for (float v : l) m = std::max(m, v);
    double s = 0.0;
    for (float v : l) s += std::exp((double)v - m);
    return m + std::log(s);
}

int argmax_of(const std::vector<float> & l) {
    return (int)(std::max_element(l.begin(), l.end()) - l.begin());
}

double pct(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t i = std::min(v.size() - 1, (size_t)(q * (double)(v.size() - 1) + 0.5));
    return v[i];
}

double mean(const std::vector<double> & v) {
    double s = 0.0;
    for (double x : v) s += x;
    return v.empty() ? 0.0 : s / (double)v.size();
}

template <class T> void wr(std::ofstream & f, const T & v) { f.write(reinterpret_cast<const char *>(&v), sizeof(T)); }
template <class T> void rd(std::ifstream & f, T & v) {
    f.read(reinterpret_cast<char *>(&v), sizeof(T));
    if (!f) throw std::runtime_error("reference file truncated");
}

std::vector<int> parse_list(const std::string & s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) if (!item.empty()) out.push_back(std::atoi(item.c_str()));
    return out;
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path = qwen4::default_model_path();
    std::string text_path, save_path, base_path;
    std::vector<int> depths = {4096, 32768, 65536, 122880};
    int n_eval = 256;
    qwen4::EngineOptions opts;
    opts.max_ctx           = 131072;
    opts.kv_type           = qwen4::KvQuantType::Q4_0;
    opts.enable_mtp        = true;
    opts.use_ic_draft_head = true;
    opts.draft_vocab_size  = 49152;
    opts.vram_margin_mib   = 1024;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char * name) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", name); std::exit(2); }
            return argv[++i];
        };
        if (a == "--model") model_path = need("--model");
        else if (a == "--text") text_path = need("--text");
        else if (a == "--save") save_path = need("--save");
        else if (a == "--base") base_path = need("--base");
        else if (a == "--ctx") opts.max_ctx = std::atoi(need("--ctx").c_str());
        else if (a == "--kv") opts.kv_type = (need("--kv") == "q8_0") ? qwen4::KvQuantType::Q8_0 : qwen4::KvQuantType::Q4_0;
        else if (a == "--depths") depths = parse_list(need("--depths"));
        else if (a == "--n-eval") n_eval = std::atoi(need("--n-eval").c_str());
        else if (a == "--vram-margin") opts.vram_margin_mib = (size_t)std::atoi(need("--vram-margin").c_str());
        else {
            std::fprintf(stderr,
                "usage: test_kv_kld --text <file> (--save <ref.bin> | --base <ref.bin>) [--kv q4_0|q8_0]\n"
                "                   [--depths 4096,32768,65536,122880] [--n-eval 256] [--ctx 131072] [--model <gguf>]\n");
            return 2;
        }
    }
    if (text_path.empty() || (save_path.empty() == base_path.empty())) {
        std::fprintf(stderr, "need --text and exactly one of --save / --base\n");
        return 2;
    }
    if (depths.empty() || !std::is_sorted(depths.begin(), depths.end())) {
        std::fprintf(stderr, "--depths must be ascending\n");
        return 2;
    }
    for (size_t i = 1; i < depths.size(); ++i) {
        if (depths[i] < depths[i - 1] + n_eval) { std::fprintf(stderr, "depths closer than --n-eval\n"); return 2; }
    }
    const int need_tokens = depths.back() + n_eval + 1;
    if (need_tokens > opts.max_ctx) { std::fprintf(stderr, "last depth + n_eval exceeds --ctx\n"); return 2; }

    std::ifstream tf(text_path, std::ios::binary);
    if (!tf) { std::fprintf(stderr, "cannot read %s\n", text_path.c_str()); return 2; }
    const std::string text((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());

    qwen4::Qwen4Tokenizer tok;
    tok.load_from_gguf(model_path);
    std::vector<int32_t> tokens = tok.encode(text, false);
    std::printf("text: %zu bytes -> %zu tokens (need %d)\n", text.size(), tokens.size(), need_tokens);
    if ((int)tokens.size() < need_tokens) { std::fprintf(stderr, "text too short\n"); return 2; }

    qwen4::Qwen4Engine engine;
    engine.load(model_path, opts);
    engine.set_use_hip_graph(true);

    const bool saving = !save_path.empty();
    std::ofstream out;
    std::ifstream in;
    if (saving) {
        out.open(save_path, std::ios::binary);
        if (!out) { std::fprintf(stderr, "cannot write %s\n", save_path.c_str()); return 2; }
        wr(out, kMagic);
        wr(out, (int32_t)depths.size());
        wr(out, (int32_t)n_eval);
        for (int d : depths) wr(out, (int32_t)d);
    } else {
        in.open(base_path, std::ios::binary);
        if (!in) { std::fprintf(stderr, "cannot read %s\n", base_path.c_str()); return 2; }
        uint32_t magic; int32_t nd, ne;
        rd(in, magic); rd(in, nd); rd(in, ne);
        if (magic != kMagic || nd != (int32_t)depths.size() || ne != n_eval) {
            std::fprintf(stderr, "reference file does not match (--depths / --n-eval)\n");
            return 2;
        }
        for (int d : depths) {
            int32_t rd_d; rd(in, rd_d);
            if (rd_d != d) { std::fprintf(stderr, "reference depths differ\n"); return 2; }
        }
    }

    std::vector<Seg> segs;
    std::vector<float> logits;
    std::vector<float> lp_keep;
    std::vector<int32_t> id_keep;
    int pos = 0;
    const auto t0 = std::chrono::steady_clock::now();

    for (int d : depths) {
        if (d > pos) {
            std::vector<int32_t> chunk(tokens.begin() + pos, tokens.begin() + d);
            engine.prefill(chunk);
            pos = d;
        }
        Seg seg;
        seg.depth = d;
        for (int k = 0; k < n_eval; ++k) {
            const int32_t cur  = tokens[d + k];
            const int32_t next = tokens[d + k + 1];
            engine.forward_trunk(&cur, 1, /*compute_logits=*/true, /*logits_last_only=*/false);
            engine.get_logits(logits, 0);
            const double lse = log_sum_exp(logits);
            const int am = argmax_of(logits);
            const double nll = lse - (double)logits[next];

            if (saving) {
                id_keep.clear(); lp_keep.clear();
                double kept = 0.0;
                for (size_t v = 0; v < logits.size(); ++v) {
                    const double lp = (double)logits[v] - lse;
                    if (lp > kKeepLogProb) { id_keep.push_back((int32_t)v); lp_keep.push_back((float)lp); kept += std::exp(lp); }
                }
                const double tail = std::max(0.0, 1.0 - kept);
                wr(out, (int32_t)next); wr(out, (int32_t)am); wr(out, tail); wr(out, (int32_t)id_keep.size());
                out.write(reinterpret_cast<const char *>(id_keep.data()), id_keep.size() * sizeof(int32_t));
                out.write(reinterpret_cast<const char *>(lp_keep.data()), lp_keep.size() * sizeof(float));
                seg.nll_ref.push_back(nll);
            } else {
                int32_t rnext, ram, n; double tail_ref;
                rd(in, rnext); rd(in, ram); rd(in, tail_ref); rd(in, n);
                if (rnext != next) { std::fprintf(stderr, "token stream differs from the reference\n"); return 1; }
                id_keep.resize(n); lp_keep.resize(n);
                in.read(reinterpret_cast<char *>(id_keep.data()), (std::streamsize)n * sizeof(int32_t));
                in.read(reinterpret_cast<char *>(lp_keep.data()), (std::streamsize)n * sizeof(float));
                if (!in) throw std::runtime_error("reference file truncated");
                double kl = 0.0, p_test_kept = 0.0, lp_ref_next = NAN;
                for (int j = 0; j < n; ++j) {
                    const double lp_r = lp_keep[j];
                    const double lp_t = (double)logits[id_keep[j]] - lse;
                    kl += std::exp(lp_r) * (lp_r - lp_t);
                    p_test_kept += std::exp(lp_t);
                    if (id_keep[j] == next) lp_ref_next = lp_r;
                }
                const double tail_test = std::max(1e-300, 1.0 - p_test_kept);
                if (tail_ref > 0.0) kl += tail_ref * (std::log(tail_ref) - std::log(tail_test));
                seg.kld.push_back(std::max(0.0, kl));
                seg.nll_ref.push_back(std::isnan(lp_ref_next) ? -kKeepLogProb : -lp_ref_next);
                seg.nll_test.push_back(nll);
                if (am == ram) ++seg.top1_same;
            }
        }
        pos = d + n_eval;
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("depth %6d done (%.0f s)\n", d, el);
        std::fflush(stdout);
        segs.push_back(std::move(seg));
    }

    std::printf("\nkv=%s ctx=%d n_eval=%d text=%s %s=%s\n",
                opts.kv_type == qwen4::KvQuantType::Q4_0 ? "q4_0" : "q8_0", opts.max_ctx, n_eval, text_path.c_str(),
                saving ? "saved" : "reference", saving ? save_path.c_str() : base_path.c_str());
    if (saving) {
        std::printf("%8s %10s\n", "depth", "ppl");
        for (const auto & s : segs) std::printf("%8d %10.4f\n", s.depth, std::exp(mean(s.nll_ref)));
        return 0;
    }
    std::printf("%8s %12s %12s %12s %12s %8s %10s %10s\n",
                "depth", "KLD mean", "KLD median", "KLD p99", "KLD max", "top1 %", "ppl ref", "ppl test");
    std::vector<double> all_kld, all_ref, all_test;
    int all_same = 0;
    for (const auto & s : segs) {
        std::printf("%8d %12.6f %12.6f %12.6f %12.6f %8.2f %10.4f %10.4f\n", s.depth, mean(s.kld), pct(s.kld, 0.5),
                    pct(s.kld, 0.99), pct(s.kld, 1.0), 100.0 * s.top1_same / (double)s.kld.size(),
                    std::exp(mean(s.nll_ref)), std::exp(mean(s.nll_test)));
        all_kld.insert(all_kld.end(), s.kld.begin(), s.kld.end());
        all_ref.insert(all_ref.end(), s.nll_ref.begin(), s.nll_ref.end());
        all_test.insert(all_test.end(), s.nll_test.begin(), s.nll_test.end());
        all_same += s.top1_same;
    }
    std::printf("%8s %12.6f %12.6f %12.6f %12.6f %8.2f %10.4f %10.4f\n", "all", mean(all_kld), pct(all_kld, 0.5),
                pct(all_kld, 0.99), pct(all_kld, 1.0), 100.0 * all_same / (double)all_kld.size(),
                std::exp(mean(all_ref)), std::exp(mean(all_test)));
    return 0;
}
