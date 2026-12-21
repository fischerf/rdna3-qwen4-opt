# rdna3-qwen4-opt

> **Fork note (branch `windows-port`):** adds a native Windows build with the AMD HIP SDK and further decode
> optimisations on top of [Theblackcat98/rdna3-qwen4-opt](https://github.com/Theblackcat98/rdna3-qwen4-opt).
> See [Native Windows build](#native-windows-build-branch-windows-port) below; the Windows package with tray app is
> [fischerf/qwen4-hip-engine](https://github.com/fischerf/qwen4-hip-engine).

RDNA3 (`gfx1100`, AMD Radeon RX 7900 XT 20 GiB) optimization suite for **`Qwen4-35B-A3B`** (`qwen4exp`, `UD-IQ4_XS`):
1. **Phases 0–3 (`patches/0001`–`0006`)**: Mesa RADV Vulkan kernel fusions, multi-token MTP verify fusions, and `llama_moe_cache` / `fit.cpp` patches for `llama.cpp`.
2. **Phase 4 (`engine/`)**: Standalone **bespoke C++20/HIP (`gfx1100`) inference engine** reading local multi-shard `UD-IQ4_XS` GGUF files directly — Wave32 `sudot4` quantized kernels, 16-lanes/superblock `Q5_K`/`Q4_K`, full `hipGraph` capture (resident + cached layers + `blk.40` MTP), 48K Infinity-Cache draft LM head, GPU MoE LRU cache (`94–97%` hit), zero-replay O(1) MTP rollback, and exact 2-pass FP16 256K Lightning Indexer + Sparse Flash Attention.

## Results Summary (`Qwen4-35B-A3B UD-IQ4_XS` on RX 7900 XT 20 GiB Display GPU)

| Stage / Engine / Profile | Code (`t=0` / `t=0.6`) | Prose (`t=0` / `t=0.6`) | Peak VRAM | vs Stock HIP |
|---|---:|---:|---:|---:|
| Phase 0 Stock `llama.cpp` HIP (`ROCm0`, `64K q8_0`) | — / `59.69` | — / `55.76` | 19,395 MiB | `1.00×` |
| Phase 0 Stock `llama.cpp` Vulkan (`64K q4_0`) | — / `76.04` | — / `74.82` | 19,111 MiB | `+27.4% / +34.2%` |
| Pre-Phase-3 Vulkan MTP3 (`64K q4_0`, `mc=1024`) | `28.39` / — | `24.31` / — | 18,547 MiB | `-52.4% / -56.4%` |
| Phase 3 Patched `llama.cpp` Vulkan `64K q4_0` Non-MTP | `99.42` / `97.01` | `100.19` / `92.34` | 18,922 MiB | `+66.6% / +79.7%` |
| Phase 3 Patched `llama.cpp` Vulkan `64K q4_0` MTP2 | `142.48` / `136.08` | `108.88` / `95.90` | 19,120 MiB | `+138.7% / +95.3%` |
| Phase 3 Patched `llama.cpp` Vulkan `256K q8_0` MTP3 (`ctx=0`) | `113.99` / `113.26` | `92.02` / `92.03` | 19,127 MiB | `+91.0% / +65.0%` |
| **Phase 4 Bespoke HIP Engine `64K Q4_0` MTP2 (`1792 MiB` free)** | **`152.70`** / — | **`141.98`** / — | **18,692 MiB** | **`+155.8% / +154.6%` (`2.56×`)** |
| **Phase 4 Bespoke HIP Engine `64K Q4_0` MTP2 (`1536 MiB` free)** | **`154.59`** / — | **`133.36`** / — | **18,947 MiB** | **`+159.0%` (`2.59×`)** |
| **Phase 4 Bespoke HIP Engine `256K Q4_0` MTP2 (`synth_ctx=0`)** | **`144.50`** / — | **`136.39`** / — | **18,695 MiB** | **`+142.1% / +144.6%` (`+27–48%` vs Vulkan 256K)** |
| **Phase 4 Bespoke HIP Engine `256K Q4_0` MTP2 (`250K` POPULATED!)** | **`116.66`** / — | **`95.13`** / — | **18,695 MiB** | **True 250K KV populated (`112.84 t/s` ChatML)** |
| **Phase 4 Bespoke HIP Engine `256K Q8_0` MTP2 (`0` / `250K` KV)** | **`127.45`** / **`106.17`** | **`102.17`** / **`99.26`** | **18,707 MiB** | **`+11.8%` vs Vulkan 256K `q8_0`** |

- **Fast RDNA3 WMMA Chunked Prefill (`pp` / TTFT)**: **`1,412.9 t/s`** (`512` tok) / **`1,382.9 t/s`** (`1,024` tok, `0.74 s` TTFT) / **`1,299.9 t/s`** (`4,096` tok) at `64K` and **`1,285.2 / 1,267.7 / 1,204.9 t/s`** at `256K` (`~10–11×` faster than the original `T=4` prefill!) via hardware `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` dense & expert-grouped MoE kernels, 2-layer double-buffered `dma_stream_` PCIe streaming for non-resident MoE layers, and single-pass batched `blk.40` MTP KV warmup.
- **Zero desktop crashes** across 100+ runs on a single display-attached RX 7900 XT (`VramGuard` enforces `>= 1.5–1.77 GiB` live physical free VRAM via `sysfs`).
- **100% verified**: `test_gguf_vram`, `test_kernels`, `test_attn_gdn`, and `test_parity` (100% exact greedy token parity `T=1` vs `MTP-3`) ALL PASS; `llama.cpp` `test-backend-ops` **640/640 PASS**.

## Building & Running the Bespoke HIP Engine & OpenAI Server (`engine/`)

```bash
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j "$(nproc)"

# Unit tests & end-to-end T=1 vs MTP parity check
./engine/build/test_tokenizer
./engine/build/test_gguf_vram
./engine/build/test_kernels
./engine/build/test_attn_gdn
./engine/build/test_parity

# OpenAI-compatible HTTP/SSE server (64K Q4_0 MTP-2, port 8080, 1.77 GiB VRAM free)
./engine/build/qwen4_hip_server \
  -m /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --alias qwen4-35b-a3b -c 65536 --kv q4_0 --mtp 2 --draft-vocab 49152 \
  --vram-margin 1792 --reasoning on --reasoning-preserve --host 0.0.0.0 --port 8080

# 256K long-context OpenAI server (144.5 t/s empty, 116.7 t/s at FULL 250K populated KV!)
./engine/build/qwen4_hip_server \
  -m /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --alias qwen4-35b-a3b-256k -c 262144 --kv q4_0 --mtp 2 --draft-vocab 49152 \
  --vram-margin 1792 --reasoning on --reasoning-preserve --host 0.0.0.0 --port 8080

# Raw throughput benchmarks (64K & 256K empty / 250K populated)
./engine/build/qwen4_hip_bench --ctx 65536  --kv q4_0 --mtp 2 --draft-vocab 49152 --graph 1 --workload all
./engine/build/qwen4_hip_bench --ctx 262144 --synth-ctx 250000 --kv q4_0 --mtp 2 --draft-vocab 49152 --graph 1 --workload all
```

### Native Windows build (branch `windows-port`)

Builds with the **AMD HIP SDK for Windows** (tested: 7.2.3, its clang 21) – no WSL, no ROCm-on-Linux.
Needs: HIP SDK (`HIP_PATH`, default `C:\Program Files\AMD\ROCm`), **Visual Studio 2019/2022 or Build Tools with the
C++ workload + Windows SDK** (clang uses the MSVC headers/libs; it finds them on its own, no developer prompt needed),
**CMake ≥ 3.24** and **Ninja** on `PATH`. Runtime needs only the AMD driver (`amdhip64_7.dll`) and the VC++ runtime.

```powershell
$hip = 'C:/Program Files/AMD/ROCm'   # = %HIP_PATH% with forward slashes, no trailing slash
cmake -S engine -B engine/build-win -G Ninja -DCMAKE_BUILD_TYPE=Release `
  "-DCMAKE_C_COMPILER=$hip/bin/clang.exe" "-DCMAKE_CXX_COMPILER=$hip/bin/clang++.exe" `
  "-DCMAKE_HIP_COMPILER=$hip/bin/clang++.exe" "-DCMAKE_PREFIX_PATH=$hip" -DHIP_PLATFORM=amd
cmake --build engine/build-win

# tests: point them at the model (shard 1), then run engine\build-win\test_*.exe
$env:QWEN4_MODEL = 'C:\Models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf'
engine\build-win\test_kernels.exe
engine\build-win\test_parity.exe

# server (the engine uses HIP device 0: with an AMD iGPU present, select the dGPU, e.g. HIP_VISIBLE_DEVICES=1)
engine\build-win\qwen4_hip_server.exe -m $env:QWEN4_MODEL --alias qwen4-35b-a3b -c 131072 --kv q4_0 --mtp 1 --port 8085
```

Ready-made Windows package (server + tray app with dashboard, launchers, self-test/benchmark), build scripts and
measurements: [fischerf/qwen4-hip-engine](https://github.com/fischerf/qwen4-hip-engine), which uses this branch as a submodule.

### `qwen4_hip_server` Features
- **OpenAI API**: `GET /health`, `GET /v1/models`, `GET /props`, `GET /metrics`, `POST /v1/chat/completions` (SSE `stream: true` & sync), `POST /v1/completions`, `POST /tokenize`, `POST /detokenize`.
- **Native Qwen4 Tool Calling**: Matches Qwen4's GGUF `chat_template` (`# Tools` XML block, `tool_choice`, `tool_call_id` reordering, `<tool_call><function=...><parameter=...>` XML + JSON fallback parser with JSON-schema type coercion for int/number/bool/array/object) emitting standard OpenAI `tool_calls` in both sync and SSE streaming (`finish_reason: "tool_calls"`).
- **Zero-dependency GGUF BPE Tokenizer**: 100% token-for-token parity with `llama-tokenize` (`qwen4` pre-tokenizer, `ignore_merges=true`, anti-injection control-token isolation, streaming UTF-8 multi-byte buffer).
- **Lossless Greedy & Stochastic MTP Sampling**: GPU `launch_logit_candidates_f32` fast filter (`~18 µs`) + exact Leviathan speculative rejection sampling (`temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `repeat_penalty`, `seed`), unlimited default output up to `max_ctx`.
- **Qwen4 Thinking Mode**: Splits `<think>...</think>` into `reasoning_content` + `content` (toggleable via `--reasoning on|off`, `reasoning_effort`, or `chat_template_kwargs.enable_thinking`), plus multi-turn prefix KV reuse and live `VramGuard`.
- **Image input** (`windows-port`): `--mmproj <mmproj-F16.gguf>` + `--vision-lib <llama.cpp release folder>` loads llama.cpp's `mtmd` vision encoder at runtime (`apps/vision_mtmd.cpp`; headers of release b13502 in `third_party/llama.cpp/`, MIT). `--vision-device cpu|gpu`: CPU (no VRAM) or Vulkan on the engine's GPU when the VRAM left after loading holds it (else the CPU). Base64 `image_url` content parts; image tokens get Qwen's interleaved M-RoPE positions (t, row, column) through a per-slot position table (`d_rope_tab_`, identity for text = unchanged output), PLE uses `<|image_pad|>`, embeddings and KV reuse are keyed by image content. Test: `test_vision`.

## Patch Series (Base: `llama.cpp` `e339c7d3`)

| Patch | Summary |
|---|---|
| [`patches/0001-vk-hc-post-short-rmsnorm-scale-mulmat-scale.patch`](patches/0001-vk-hc-post-short-rmsnorm-scale-mulmat-scale.patch) | Fuse `HC_POST_GATE_SHORT`, `RMS_NORM_SCALE`, and `MUL_MAT_SCALE` (`-300` dispatches/tok). |
| [`patches/0002-vk-fused-gate-up-swiglu.patch`](patches/0002-vk-fused-gate-up-swiglu.patch) | Fuse `MUL_MAT_ID_SWIGLU` (MoE) + `MUL_MAT_SWIGLU` (shared experts), reading `q8_1` activations once (`-80` dispatches/tok). |
| [`patches/0003-vk-unary-mul-add-rmsnorm-submit-ramp.patch`](patches/0003-vk-unary-mul-add-rmsnorm-submit-ramp.patch) | Protect `UNARY+MUL` during reorder (`-40`), fuse `SIGMOID_MUL_ADD` (`-40`) + `ADD_SOFTPLUS_MUL` (`-30`), register-cached hybrid Wave64 `RMS_NORM`, and adaptive `nodes_per_submit` ramp (`100→800`). |
| [`patches/0004-vk-shortk-vec-q4k-q6k-silu-mm-fast-opt.patch`](patches/0004-vk-shortk-vec-q4k-q6k-silu-mm-fast-opt.patch) | Vectorized `Q4_K`/`Q6_K` `f32_f32` dot products, Wave64 clustered-subgroup `Q6_K` `shortk2` + fused `SILU_MUL_MAT` (`hc_up + SILU`: `673 → 373.5 µs/tok`), coalesced `Q8_0`/`IQ4_XS` scale loads, and zero-per-node-alloc `ggml_vk_graph_optimize`. |
| [`patches/0005-vk-multi-token-fusions-batched-mul-mat-id.patch`](patches/0005-vk-multi-token-fusions-batched-mul-mat-id.patch) | Batched single-dispatch `MUL_MAT_ID` (`nei0 * nei1` on `WorkGroupID.y`) + enable `MUL_MAT_ID_SWIGLU`, `MUL_MAT_ID_MUL`, `MUL_MAT_SWIGLU` (`NUM_COLS=1..4`), `SILU_MUL_MAT` `Q6_K` `shortk2` (`NUM_COLS=1..4`), and `MUL_MAT_SCALE` for multi-token MTP verify (`-36%` GPU verify time). |
| [`patches/0006-fit-moe-cache-pin-nextn-skip-partial-moe-async-staging.patch`](patches/0006-fit-moe-cache-pin-nextn-skip-partial-moe-async-staging.patch) | Pin active NextN/MTP layers (`blk.40`) on GPU ahead of trunk spill in `common/fit.cpp`, skip uncacheable partial-MoE CPU splits when `--moe-cache-mib > 0`, and use pinned host `slot_map` + async pinned staging buffer in `llama_moe_cache`. |

## Applying & Building

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout -b rdna3-qwen4-opt e339c7d3
git am /path/to/rdna3-qwen4-opt/patches/000*.patch

cmake -B build-vulkan -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-vulkan --target llama-server test-backend-ops -j "$(nproc)"
```

## Recommended Launch Command (64K MTP2 — `136–142 t/s` code, `96–109 t/s` prose)

```bash
./build-vulkan/bin/llama-server \
  -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  -t 8 -tb 16 --device Vulkan0 --gpu-layers auto --fit on --fit-target 1280 \
  --moe-cache-mib 3072 --load-mode none \
  -c 65536 -fa on -b 2048 -ub 512 -np 1 \
  --cache-type-k q4_0 --cache-type-v q4_0 \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.0 \
  --spec-draft-type-k q4_0 --spec-draft-type-v q4_0 --spec-draft-n-ubatch 64 \
  --jinja --reasoning-preserve --cache-prompt --metrics --slots
```

## Reports, Benchmarks & Roadmap
- [Complete Engineering Journey (Crash Forensics → Phases 0–3 → Phase 4 Bespoke HIP Engine & Server)](docs/journey.md)
- [TODO Roadmap: 150+ t/s @ Populated 256K & 250+ t/s Paths](docs/TODO-150tps-256k.md)
- [Phase 4 Bespoke C++20/HIP RDNA3 Engine Report](results/phase4-hip-engine-report.md)
- [Phase 0 Baseline & Profiling Report](results/phase0-report.md)
- [Phase 1 & 2 Optimization Report](results/phase1-2-report.md)
- [Phase 3 MTP & MoE Cache/Fit Report](results/phase3-report.md)
- [Hardware & Driver Snapshot](docs/hardware-snapshot.md)
- [Safe VRAM-Guarded Benchmark Harness](scripts/bench_phase0.py)

## Safety Notes (RX 7900 XT as Display GPU)
- Always use `--fit on` with `--fit-target >= 1280` (Vulkan) or `>= 2048` (HIP) when the desktop monitor is attached to the RX 7900 XT, and never pass `-ot` alongside `--fit on` (which disables `--fit` and can trigger `amdgpu` `-ENOMEM` framebuffer pin crashes).
