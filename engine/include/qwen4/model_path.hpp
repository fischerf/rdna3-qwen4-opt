#pragma once

#include <cstdlib>
#include <string>

namespace qwen4 {

// Default model path for apps/tests: $QWEN4_MODEL if set, else a fallback.
// (Apps still accept --model / argv[1]; this only replaces the hard-coded fallback.)
// Windows: relative "models\" folder (no machine-specific path in distributed binaries);
// Linux: the original upstream location.
inline std::string default_model_path() {
    if (const char * p = std::getenv("QWEN4_MODEL"); p && *p) return p;
#ifdef _WIN32
    return "models\\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
#else
    return "/home/nick/Documents/Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
#endif
}

} // namespace qwen4
