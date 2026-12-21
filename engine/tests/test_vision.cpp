// Vision encoder check without the GPU: loads llama.cpp mtmd (CPU) + the projector, encodes images, prints the grid,
// the timings and embedding statistics; --dump writes the rows (float32, nx * ny * n_embd) for comparisons.
//   test_vision --mmproj <mmproj.gguf> -m <model shard 1> --vision-lib <llama.cpp dir> [--threads N]
//               [--max-tokens N] [--gpu] [--dump out.bin] image1 [image2 ...]
#include "vision_mtmd.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <iterator>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    qwen4::VisionEncoder::Options o;
    o.image_max_tokens = 1024;
    std::string dump;
    std::vector<std::string> images;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--mmproj") o.mmproj = next();
        else if (a == "-m" || a == "--model") o.text_model = next();
        else if (a == "--vision-lib") o.lib_dir = next();
        else if (a == "--threads") o.n_threads = std::atoi(next().c_str());
        else if (a == "--max-tokens") o.image_max_tokens = std::atoi(next().c_str());
        else if (a == "--min-tokens") o.image_min_tokens = std::atoi(next().c_str());
        else if (a == "--dump") dump = next();
        else if (a == "-v") o.verbose = true;
        else if (a == "--gpu") o.use_gpu = true;
        else images.push_back(a);
    }
    if (o.mmproj.empty() || o.text_model.empty() || o.lib_dir.empty() || images.empty()) {
        std::fprintf(stderr, "usage: test_vision --mmproj <f> -m <model> --vision-lib <dir> [--threads N] [--max-tokens N] [--dump f] images...\n");
        return 2;
    }
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

    qwen4::VisionEncoder v;
    std::string err;
    const auto t0 = clk::now();
    if (!v.init(o, err)) { std::printf("INIT FAILED: %s\n", err.c_str()); return 1; }
    std::printf("init %.0f ms: %s, n_embd %d\n", ms(t0, clk::now()), v.describe().c_str(), v.n_embd());

    std::ofstream out;
    if (!dump.empty()) out.open(dump, std::ios::binary);
    bool ok = true;
    for (const auto & path : images) {
        std::ifstream f(path, std::ios::binary);
        const std::string bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (bytes.empty()) { std::printf("%s: cannot read\n", path.c_str()); ok = false; continue; }
        try {
            const auto a = clk::now();
            const auto img = v.prepare(bytes);
            const auto b = clk::now();
            std::vector<float> rows;
            v.embed(img.hash, rows);
            if (rows.size() != (size_t)img.nx * img.ny * v.n_embd() || rows.empty()) throw std::runtime_error("embedding has " + std::to_string(rows.size()) + " floats");
            const auto c = clk::now();
            std::vector<float> again;
            v.embed(img.hash, again);   // cached
            const auto d = clk::now();
            double sum = 0, sq = 0;
            size_t bad = 0;
            for (float x : rows) { if (!std::isfinite(x)) ++bad; sum += x; sq += (double)x * x; }
            const double n = (double)rows.size();
            std::printf("%s: %dx%d px -> grid %dx%d = %d tokens | prepare %.0f ms, encode %.0f ms, cached %.1f ms | "
                        "mean %.4f rms %.4f nonfinite %zu | row0 %.4f %.4f %.4f %.4f\n",
                        path.c_str(), img.width, img.height, img.nx, img.ny, img.nx * img.ny, ms(a, b), ms(b, c), ms(c, d),
                        sum / n, std::sqrt(sq / n), bad, rows[0], rows[1], rows[2], rows[3]);
            if (rows.size() != (size_t)img.nx * img.ny * v.n_embd() || bad > 0 || again != rows) ok = false;
            if (out) out.write(reinterpret_cast<const char *>(rows.data()), (std::streamsize)(rows.size() * sizeof(float)));
        } catch (const std::exception & e) {
            std::printf("%s: ERROR %s\n", path.c_str(), e.what());
            ok = false;
        }
    }
    try {
        (void)qwen4::decode_image_url("data:image/png;base64,iVBORw0KGgo=");
        (void)qwen4::decode_image_url("https://example.com/a.png");
        std::printf("decode_image_url: remote URL not rejected\n");
        ok = false;
    } catch (const std::exception &) {}
    std::printf("%s\n", ok ? "VISION OK" : "VISION FAILED");
    return ok ? 0 : 1;
}
