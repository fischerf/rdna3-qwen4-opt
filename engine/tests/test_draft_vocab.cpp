// CPU-only simulation of the MTP draft vocabulary: how many generated tokens can the draft head propose at all?
//
// The draft head scores only the first --draft-vocab token ids (49152). A "prompt-aware" draft vocabulary adds up to
// --extra token ids >= draft-vocab that occur in the request's prompt. This tool replays a token stream as a series of
// requests (prompt = everything before position p, generation = the next --gen tokens) and counts the generated tokens
// that are outside the static draft vocabulary and how many of them the prompt-derived extra set would cover.
//
//   test_draft_vocab --text corpus.txt [--draft-vocab 49152] [--extra 1024] [--gen 512] [--min-prompt 4096]
#include "qwen4/model_path.hpp"
#include "qwen4/tokenizer.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

int main(int argc, char ** argv) {
    std::string model_path = qwen4::default_model_path(), text_path;
    int dv = 49152, n_extra = 1024, gen = 512, min_prompt = 4096;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--model") model_path = argv[i + 1];
        else if (a == "--text") text_path = argv[i + 1];
        else if (a == "--draft-vocab") dv = std::atoi(argv[i + 1]);
        else if (a == "--extra") n_extra = std::atoi(argv[i + 1]);
        else if (a == "--gen") gen = std::atoi(argv[i + 1]);
        else if (a == "--min-prompt") min_prompt = std::atoi(argv[i + 1]);
    }
    if (text_path.empty()) { std::fprintf(stderr, "need --text\n"); return 2; }
    std::ifstream tf(text_path, std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
    qwen4::Qwen4Tokenizer tok;
    tok.load_from_gguf(model_path);
    const std::vector<int32_t> t = tok.encode(text, false);
    std::printf("%zu tokens, draft vocab %d, extra %d, gen %d\n", t.size(), dv, n_extra, gen);

    // Incremental per-prompt statistics of out-of-vocabulary ids: count + last position.
    std::unordered_map<int32_t, std::pair<int, int>> oov; // id -> (count, last pos)
    long long n_gen = 0, n_oov = 0, hit_freq = 0, hit_recent = 0, hit_all = 0, distinct_sum = 0, n_req = 0;
    int pos = 0;
    for (int p = min_prompt; p + gen <= (int)t.size(); p += gen) {
        for (; pos < p; ++pos) if (t[pos] >= dv) { auto & e = oov[t[pos]]; e.first++; e.second = pos; }
        // Candidate extra sets from the prompt t[0..p): top by frequency (ties: more recent) and most recent.
        std::vector<std::pair<int32_t, std::pair<int, int>>> c(oov.begin(), oov.end());
        std::vector<std::pair<int32_t, std::pair<int, int>>> r = c;
        auto by_freq = [](const auto & x, const auto & y) {
            return x.second.first != y.second.first ? x.second.first > y.second.first : x.second.second > y.second.second; };
        auto by_rec = [](const auto & x, const auto & y) { return x.second.second > y.second.second; };
        const size_t k = std::min(c.size(), (size_t)n_extra);
        std::partial_sort(c.begin(), c.begin() + k, c.end(), by_freq);
        std::partial_sort(r.begin(), r.begin() + k, r.end(), by_rec);
        std::unordered_set<int32_t> sf, sr;
        for (size_t i = 0; i < k; ++i) { sf.insert(c[i].first); sr.insert(r[i].first); }
        for (int g = p; g < p + gen; ++g) {
            ++n_gen;
            if (t[g] < dv) continue;
            ++n_oov;
            if (sf.count(t[g])) ++hit_freq;
            if (sr.count(t[g])) ++hit_recent;
            if (oov.count(t[g])) ++hit_all;
        }
        distinct_sum += (long long)oov.size();
        ++n_req;
    }
    std::printf("requests %lld, generated tokens %lld\n", n_req, n_gen);
    std::printf("outside draft vocab: %lld (%.2f %%)\n", n_oov, 100.0 * n_oov / n_gen);
    std::printf("covered by prompt tokens: all distinct %.1f %% | top-%d by frequency %.1f %% | %d most recent %.1f %%\n",
                100.0 * hit_all / std::max(1LL, n_oov), n_extra, 100.0 * hit_freq / std::max(1LL, n_oov), n_extra,
                100.0 * hit_recent / std::max(1LL, n_oov));
    std::printf("=> draftable tokens: static %.2f %% -> frequency %.2f %% / recent %.2f %%; avg distinct OOV ids per prompt %.0f\n",
                100.0 * (n_gen - n_oov) / n_gen, 100.0 * (n_gen - n_oov + hit_freq) / n_gen,
                100.0 * (n_gen - n_oov + hit_recent) / n_gen, (double)distinct_sum / std::max(1LL, n_req));
    return 0;
}
