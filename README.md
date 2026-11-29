# llama-cpp-pascal-patches (`master` @ `16f090f92`)

81-patch performance stack for [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) targeting NVIDIA Tesla P100 (`GP100`, `sm_60`), rebased onto `master` (`16f090f92c0e2ac6dfddcaf93589a9b158c598c7`) at exact context (`patch -p1 -F0`, zero fuzz, zero offset) with bug fixes for `mmvq-f16.cu`, `mmvq-p100-body.cu`, `p60-mega-x.cu`, Windows MSVC builds, and multi-arch (`60;86`) CUDA builds.

Not a fork: one `.patch` file per change, applied in numeric order with zero fuzz. Unofficial, unaffiliated with the llama.cpp project, MIT. The P60 block (52-89) is a port and retune of [Mrinohk/qwen36-p100-patches](https://github.com/Mrinohk/qwen36-p100-patches) and [qr0n/p100-llama-cpp](https://github.com/qr0n/p100-llama-cpp) work for the same cards; **90-92** are adopted from [junkgpulab/llama.cpp-p100](https://github.com/junkgpulab/llama.cpp-p100).

> [!WARNING]
> Pre-release. `16f090f92` is an untagged `master` commit (2 past `b12836`, 6 past `b12832`), and the hardware gates in [RELEASING.md](RELEASING.md) §4 (`test-backend-ops` per op vs stock, `llama-bench`, `det-logits.sh`) have **not** been run on this set yet. Measured results for the previous release are in [docs/results.md](docs/results.md).

## Quick Start

```bash
# Dry-run check (clones llama.cpp @ 16f090f92 and verifies 81/81 patches apply cleanly at -F0)
./scripts/patch-llama.sh --check

# Apply and build for Tesla P100 (sm_60)
./scripts/patch-llama.sh --build

# Apply and build for multi-arch (e.g. P100 + Ampere)
./scripts/patch-llama.sh --build --arch "60;86"
```

---

## Summary of Changes

### 1. Rebase onto `llama.cpp` `master` (`v1.1.0` / `171527522` -> `16f090f92`)

All **81 patches** (`01` through `94`) were ported 1-commit-per-patch onto `16f090f92c0e2ac6dfddcaf93589a9b158c598c7` and re-cut so every hunk applies with zero offset:

- **CUDA Fusion Extraction (`#33087`, `b671865c7`)**:
  - Upstream extracted `ggml_cuda_can_fuse`, `ggml_cuda_try_fuse`, and `ggml_cuda_fusion_add_alloc_deps` from `ggml-cuda.cu` into `ggml/src/ggml-cuda/fusion.cu` and `fusion.cuh`.
  - Retargeted all fusion and persistent-layer-half hunks across **25 patches** (`18`, `19`, `20`, `23`, `24`, `25`, `27`, `54`, `56`, `57`, `63`, `64`, `66`, `67`, `69`, `70`, `78`, `80`, `82`, `83`, `85`, `86`, `87`, `88`, `89`) to `fusion.cu` / `fusion.cuh`.
  - Exported `GGML_CUDA_FUSE_DEFERRED`, `allow_defer` in `ggml_cuda_try_fuse`, and `ggml_cuda_compute_forward` across `fusion.cuh` / `ggml-cuda.cu`, and added required headers (`convert.cuh`, `<map>`, `<mutex>`) to `fusion.cu`.
- **`BF16` Activation (`src1`) & 12-Argument `quantize_row_q8_1_cuda` (`#32533`, `09c141064`)**:
  - Updated `10-mmvq-q8-1-activation-cache.patch`, `35-mmvq-q6k-staged.patch`, `55-p60-q8-1-cache-views.patch`, and `90-mmvq-p100-body.patch` (`ggml_cuda_mul_mat_vec_q_p100`) to accept `GGML_TYPE_F32 || GGML_TYPE_BF16` for `src1`, pass `(src1->data, src1->type, ...)` to the 12-argument `quantize_row_q8_1_cuda`, and key `q8_1` activation caches and view hits on `src1->type`.
- **Indexed FlashAttention Bias (`#33063`, `2a335259c`)**:
  - Updated `31-fattn-f16-kv-chunk.patch` to pass `fattn_indexed_bias{}` in chunked launches, disable KV-chunk splitting when indexed bias is active (`!has_bias`), and pass `fattn_indexed_bias{}` to `fattn_normalize` in `flash_attn_merge_kv_chunk`.
  - Guarded `65-p60-mtp-verify-flash-attn.patch` against `dst->src[5] != nullptr || ggml_flash_attn_ext_has_indexed_bias(dst)`.
- **Weight Scale Refactor & `bool` Matmul Dispatch (`#28898`, `a38695013`)**:
  - Ported `15-mtp-draft-vocab.patch` from removed `output_s` to `w_scales.get(output) != nullptr || w_scales.get_input(output) != nullptr`.
  - Updated `ggml_cuda_mul_mat` / `ggml_cuda_mul_mat_id` return paths (`return false;`) and added a `!scale_fold` guard in `36-mmvq-non-cont-rows.patch` and `71-p60-moe-gemm.patch`.
- **In-Place Recurrent / Conv State Views (`#28841`, `7b74cb92d`)**:
  - Updated `87-p60-gdn-half-v080-gather.patch` (`p60_try_mega_gdn`, `p60-mega.cu`, `p60-mega-t.cu`) with `p60_gdn_bind_state` so persistent GDN layer halves support both direct in-place `VIEW` state reads (`cs_ids == nullptr`) and snapshot `GET_ROWS` gathers, while routing step-0 non-in-place state gathers through `prerun`.
- **Multi-Dimensional Non-Contiguous `CONCAT` (`caea914e9`)**:
  - Updated `04-concat-non-cont-flat.patch` around upstream's `ne2` / `ne3` loops in `concat.cu`, keeping the flat 1-launch kernel gated to `ne2 == 1 && ne3 == 1`.
- **Pinned Commit Fetch (`scripts/patch-llama.sh`)**:
  - Anchored `PINNED_REF="master"`, `PINNED_COMMIT="16f090f92"`, and `PINNED_SHA="16f090f92c0e2ac6dfddcaf93589a9b158c598c7"`, automatically fetching `PINNED_SHA` when `master` advances upstream while preserving the `--commit` mismatch guard.

---

### 2. Bug Fixes & Build Portability (`91` & `94`)

- **CUDA Graph Capture & Buffer Lifecycle (`90-mmvq-p100-body.patch`, `91-mmvq-f16-verify.patch`)**:
  - Increments `ctx.mmvq_q8_1_epoch++` whenever `ctx.mmvq_f16_buf` is (re)allocated so `ggml_cuda_graph_update_required` invalidates any captured CUDA graph holding the freed pointer, and checks `ctx.mmvq_f16_buf != nullptr` on cache hits.
  - Guards `cudaFree` / `cudaMalloc` against active CUDA stream capture (`cudaStreamIsCapturing`): `mmvq_f16_prepare` declines and falls back to the integer path, and `ggml_cuda_mul_mat_vec_q_p100` falls back to `ctx.pool(dev)`.
  - Frees `mmvq_q8_1_ptr[i]` in `~ggml_backend_cuda_context()` to avoid VRAM leaks on context teardown, and caches `getenv("GGML_CUDA_MMVQ_P100_BODY")` in `ggml_cuda_mmvq_p100_body_enabled()`.
- **Per-Context Activation Cache (`91-mmvq-f16-verify.patch`, `ggml_backend_cuda_context::mmvq_f16_*`)**:
  - Replaced the unsynchronized global `std::unordered_map<const ggml_backend_cuda_context *, mmvq_f16_cache>` with cache fields owned by `ggml_backend_cuda_context` and freed in its destructor. This removes the map's cross-thread rehash race and stale context-pointer reuse, and (unlike a per-device array) keeps two contexts on one GPU (target + draft, several server models) from freeing each other's buffer underneath a captured CUDA graph.
- **`Q4_K` (16-Byte) & `IQ4_XS` (8-Byte) Alignment Guards (`91-mmvq-f16-verify.patch`, `mmvq_f16_gen_launch`)**:
  - Added `((uintptr_t) W & 15) == 0` and `((uintptr_t) W & 7) == 0` checks (plus `W2` when `glu` is set) before dispatching to `mmvq_f16_q4_K_launch` (`LDG.E.128`) and `mmvq_f16_iq4_launch<GGML_TYPE_IQ4_XS>` (`LDG.E.64`), falling back cleanly to `mmvq_f16_gen` if unaligned.
- **Padded Verify Trailing-Column Zeroing (`91-mmvq-f16-verify.patch`, `ggml_cuda_mmvq_f16_try`)**:
  - Zeroes unwritten columns `[ncols, dst->ne[1])` when `ncols < dst->ne[1]` so early return from `ggml_cuda_mul_mat_vec_q_p100` never leaves stale compute-buffer data in padded verify slots.
- **Architecture & Tensor Shape Guards (`91-mmvq-f16-verify.patch`, `mmvq_f16_shape_ok`)**:
  - Restricted `cc` from `cc < GGML_CUDA_CC_VOLTA` (which unintentionally matched `sm_61` P40 / GTX 1080 Ti) to `cc == GGML_CUDA_CC_PASCAL` (`sm_60`), and added `dst->ne[2] == 1 && dst->ne[3] == 1 && (dst->nb[1] % sizeof(float)) == 0`.
- **16-Byte Shared-Memory Staging Tail Bounds Fix (`91-mmvq-f16-verify.patch`, `mmvq_f16_ld_stg`)**:
  - Added a safe tail loader used across all 5 shared-memory staging loops (`mmvq_f16_q6_K`, `mmvq_f16_gen`, `mmvq_f16_k23`, `mmvq_f16_iq2`, `mmvq_f16_mx`) so the final row/window never issues an out-of-bounds 16-byte `__ldg` past the end of `src0` when `(m + valid_bytes) % 16 != 0`.
- **Dead Template Instantiation & Warning Cleanup (`91-mmvq-f16-verify.patch`, `mmvq_f16_k23_var`, `mmvq_f16_32_launch`)**:
  - Converted `g_k23_var` (`K23_VAR`) and `mmvq_f16_32_launch` `rpw`/`nwt` dispatch to `if constexpr`, eliminating ~600 dead kernel instantiations, and removed the unused `W_` variable that triggered NVCC warning `#550-D`.
- **Windows MSVC & Multi-Arch (`60;86`) CUDA Build Fixes (`94-windows-msvc-build.patch`)**:
  - Replaced local `constexpr` variables inside generic lambdas with `using ... = decltype(...)` type aliases in `mmvq-f16.cu` and GCC-only `__attribute__((unused))` / `__attribute__((used))` with standard C++17 `[[maybe_unused]]` in `p60-mega-x.cu` for MSVC host compiler compatibility.
  - Removed `#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 600` preprocessor guards (and their dead `#else` branches) in P100-only `mmvq-p100-body.cu`, which expanded to `600, 860` under `-DCMAKE_CUDA_ARCHITECTURES="60;86"` and broke multi-arch compilation.

---

## Verification Status

- **Clean-room apply (`./scripts/patch-llama.sh --check`)**: `81 / 81` patches applied (`60` files touched), `0` failed, `0` shifted hunks, wrong-commit guard verified. The script now also rejects any patch carrying `.orig` / `.rej` / `~` backup-file sections (the first cut of this rebase leaked ~13k lines of `.orig` copies into `88`-`92`, which created 4 stray files and inflated the count to 64).
- **Tree identity (`diff -qr`)**: Byte-identical (`0` diffs) between clean-room patched `16f090f92` and the 81-commit rebase stack, with no `.orig` / `.rej` files in either tree.
- **CUDA & host compilation**:
  - All touched CUDA (`sm_60`) and C++ translation units + representative `fattn` / `mmq` template instances compiled cleanly under `nvcc` 12.0 + `g++`.
  - Multi-arch `60;86` CUDA compilation verified on `mmvq-p100-body.cu`, `mmvq-f16.cu`, `p60-mega-x.cu`, and `fusion.cu`.
  - The per-context cache change to `91` (`common.cuh`, `ggml-cuda.cu`, `mmvq-f16.cu`) was made after these builds and has **not** been recompiled with `nvcc` yet.
  - `g++ -std=c++17 -fsyntax-only` passed on all 7 modified host C++ translation units.
- **Knob & identifier sweeps (`benchmarks/knob-sweep.sh`)**: `81 / 82` environment knobs and `1,017 / 1,018` `llama_*` / `ggml_*` / `GGML_*` identifiers resolve in the patched tree (sole expected intra-set removal: `GGML_CUDA_P60_MEGA_GRAPHS`, introduced in `85` and removed in `86`).

Further documentation: [docs/patches.md](docs/patches.md), [docs/results.md](docs/results.md), [CONTRIBUTING.md](CONTRIBUTING.md), [RELEASING.md](RELEASING.md).
