#include "qwen4/model_path.hpp"
#include "qwen4/tokenizer.hpp"

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

int main() {
    const std::string model = qwen4::default_model_path();
    auto t0 = std::chrono::steady_clock::now();
    qwen4::Qwen4Tokenizer tok;
    tok.load_from_gguf(model);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("Loaded Qwen4Tokenizer: vocab=%zu in %.1f ms | eos=%d im_start=%d im_end=%d think=(%d,%d)\n",
                tok.vocab_size(), ms, tok.eos_id(), tok.im_start_id(), tok.im_end_id(),
                tok.think_start(), tok.think_end());

    struct Case {
        const char * name;
        std::string  text;
        bool         parse_special;
        std::vector<int32_t> expected; // exact llama-tokenize reference!
    };

    std::vector<Case> cases = {
        {
            "ChatML Python",
            "<|im_start|>user\nWrite a clean Python implementation of merge_sort(arr) with type hints and docstring.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
            true,
            {248045, 846, 198, 7734, 264, 4101, 12654, 7873, 314, 10562, 17885, 10620, 8, 440, 913,
             29642, 321, 4479, 889, 13, 248046, 198, 248045, 74455, 198, 248068, 198, 248069, 198}
        },
        {
            "Code merge_sort",
            "def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) // 2\n",
            false,
            {727, 10562, 17885, 10620, 1590, 198, 262, 413, 2343, 10620, 8, 2564, 220, 16, 25, 198,
             285, 460, 2796, 198, 262, 4937, 283, 2343, 10620, 8, 434, 220, 17, 198}
        },
        {
            "Simple France",
            "The capital of France is",
            false,
            {}
        },
        {
            "UTF-8 + Contractions + Digits",
            "It's 2026! Let's test 🚀 emojis, café, and 中文 text.",
            false,
            {2064, 579, 220, 17, 15, 17, 21, 0, 6558, 579, 1228, 10838, 248, 222, 95637, 11, 50203, 11, 321, 220, 99986, 1414, 13}
        }
    };

    bool ok = true;
    for (const auto & c : cases) {
        auto ids = tok.encode(c.text, c.parse_special);
        std::string rt = tok.decode(ids, false);
        bool match_rt = (rt == c.text);
        bool match_exp = c.expected.empty() || (ids == c.expected);
        std::printf("%-30s | n_tok=%zu | roundtrip=%s | ref_exact=%s\n",
                    c.name, ids.size(), match_rt ? "OK" : "FAIL",
                    c.expected.empty() ? "N/A" : (match_exp ? "EXACT" : "DIFF"));
        if (!match_exp) {
            std::printf("  GOT:");
            for (int32_t x : ids) std::printf(" %d", x);
            std::printf("\n  EXP:");
            for (int32_t x : c.expected) std::printf(" %d", x);
            std::printf("\n");
            ok = false;
        }
        if (!match_rt) {
            std::printf("  RT FAIL: got=[%s]\n", rt.c_str());
            ok = false;
        }
    }

    // Streaming UTF-8 check on a 4-byte emoji split byte-by-byte
    qwen4::Utf8StreamBuffer sb;
    std::string emoji = "🚀";
    std::string acc;
    for (size_t i = 0; i < emoji.size(); ++i) {
        std::string piece = sb.push(emoji.substr(i, 1));
        if (i + 1 < emoji.size() && !piece.empty()) { ok = false; std::printf("UTF8 stream emitted early!\n"); }
        acc += piece;
    }
    acc += sb.flush();
    if (acc != emoji) { ok = false; std::printf("UTF8 stream mismatch!\n"); }
    else std::printf("Utf8StreamBuffer split-emoji   | OK\n");

    return ok ? 0 : 1;
}
