#pragma once

#include <cstdlib>
#include <string>

namespace qwen4 {

// Default model path for apps/tests: $QWEN4_MODEL if set, else the original Linux location.
// (Apps still accept --model / argv[1]; this only replaces the hard-coded fallback.)
inline std::string default_model_path() {
    if (const char * p = std::getenv("QWEN4_MODEL"); p && *p) return p;
    return "/home/nick/Documents/Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
}

} // namespace qwen4
