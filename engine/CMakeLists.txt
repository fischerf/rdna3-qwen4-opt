cmake_minimum_required(VERSION 3.24)
set(CMAKE_HIP_ARCHITECTURES "gfx1100" CACHE STRING "Target RDNA3 GPU" FORCE)
project(qwen4_hip LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(HIP REQUIRED)
find_package(Threads REQUIRED)

if(WIN32)
    # Native Windows build with the AMD HIP SDK clang (GNU driver, MSVC ABI).
    # httplib requires Windows 10+ headers; NOMINMAX keeps <windows.h> from breaking std::min/max.
    add_compile_definitions(NOMINMAX _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
endif()
# Strip the build machine's source path from __FILE__ / debug info (error messages show engine/src/... instead).
add_compile_options(-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}/=engine/)

add_library(qwen4_core STATIC
    src/gguf.cpp
    src/vram_guard.cpp
    src/tokenizer.cpp
)
target_include_directories(qwen4_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(qwen4_core PUBLIC hip::host Threads::Threads)
target_compile_options(qwen4_core PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)

add_library(qwen4_kernels STATIC
    src/kernels_quant.hip
    src/kernels_fused.hip
    src/kernels_attn_gdn.hip
)
set_source_files_properties(src/kernels_quant.hip src/kernels_fused.hip src/kernels_attn_gdn.hip PROPERTIES LANGUAGE HIP)
target_include_directories(qwen4_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(qwen4_kernels PUBLIC qwen4_core PRIVATE hip::device)
target_compile_options(qwen4_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3 --offload-arch=gfx1100 -ffast-math -munsafe-fp-atomics>
)

# Milestone 0 smoke test: real GGUF loader + RX 7900 XT VRAM guard + hipGraph check
add_executable(test_gguf_vram tests/test_gguf_vram.hip)
set_source_files_properties(tests/test_gguf_vram.hip PROPERTIES LANGUAGE HIP)
target_link_libraries(test_gguf_vram PRIVATE qwen4_core hip::device)
target_compile_options(test_gguf_vram PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3 --offload-arch=gfx1100 -ffast-math -munsafe-fp-atomics>
)

# Milestone 1 kernel accuracy + RDNA3 bandwidth benchmark suite (on real Qwen4 UD-IQ4_XS weights!)
add_executable(test_kernels tests/test_kernels.hip)
set_source_files_properties(tests/test_kernels.hip PROPERTIES LANGUAGE HIP)
target_link_libraries(test_kernels PRIVATE qwen4_kernels hip::device)
target_compile_options(test_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3 --offload-arch=gfx1100 -ffast-math -munsafe-fp-atomics>
)

add_executable(test_attn_gdn tests/test_attn_gdn.hip)
set_source_files_properties(tests/test_attn_gdn.hip PROPERTIES LANGUAGE HIP)
target_link_libraries(test_attn_gdn PRIVATE qwen4_kernels hip::device)
target_compile_options(test_attn_gdn PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3 --offload-arch=gfx1100 -ffast-math -munsafe-fp-atomics>
)

add_library(qwen4_engine STATIC
    src/engine.cpp
)
target_include_directories(qwen4_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(qwen4_engine PUBLIC qwen4_kernels qwen4_core hip::host)
target_compile_options(qwen4_engine PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)

add_executable(test_parity tests/test_parity.hip)
set_source_files_properties(tests/test_parity.hip PROPERTIES LANGUAGE HIP)
target_link_libraries(test_parity PRIVATE qwen4_engine hip::device)
target_compile_options(test_parity PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3 --offload-arch=gfx1100 -ffast-math -munsafe-fp-atomics>
)

# KV-cache quality: KL divergence of next-token distributions vs a stored reference run (e.g. Q4_0 vs Q8_0 KV)
add_executable(test_kv_kld tests/test_kv_kld.cpp)
target_link_libraries(test_kv_kld PRIVATE qwen4_engine)
target_compile_options(test_kv_kld PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)

add_executable(qwen4_hip_bench apps/qwen4_hip_bench.cpp)
target_link_libraries(qwen4_hip_bench PRIVATE qwen4_engine)
target_compile_options(qwen4_hip_bench PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)

add_executable(qwen4_hip_server
    apps/qwen4_hip_server.cpp
    apps/vision_mtmd.cpp
    third_party/httplib.cpp
)
# third_party/llama.cpp: llama.cpp public headers (declarations only; mtmd/llama/ggml are loaded at runtime)
target_include_directories(qwen4_hip_server PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party
                                                    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp)
target_link_libraries(qwen4_hip_server PRIVATE qwen4_engine Threads::Threads)
if(WIN32)
    target_link_libraries(qwen4_hip_server PRIVATE ws2_32)
else()
    target_link_libraries(qwen4_hip_server PRIVATE ${CMAKE_DL_LIBS})
endif()
target_compile_options(qwen4_hip_server PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)

# Vision encoder (llama.cpp mtmd on the CPU, loaded at runtime): no GPU needed
add_executable(test_vision tests/test_vision.cpp apps/vision_mtmd.cpp)
target_include_directories(test_vision PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/apps ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp)
if(NOT WIN32)
    target_link_libraries(test_vision PRIVATE ${CMAKE_DL_LIBS})
endif()

add_executable(test_tokenizer tests/test_tokenizer.cpp)
target_link_libraries(test_tokenizer PRIVATE qwen4_core)
target_compile_options(test_tokenizer PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)

add_executable(test_draft_vocab tests/test_draft_vocab.cpp)
target_link_libraries(test_draft_vocab PRIVATE qwen4_core)
target_compile_options(test_draft_vocab PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)

enable_testing()
add_test(NAME tokenizer_unit COMMAND test_tokenizer)
add_test(NAME gguf_vram_smoke COMMAND test_gguf_vram)
add_test(NAME kernels_unit_bench COMMAND test_kernels)
add_test(NAME attn_gdn_ple_unit COMMAND test_attn_gdn)
