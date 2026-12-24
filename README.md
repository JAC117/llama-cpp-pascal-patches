# llama-cpp-pascal-patches (`master` @ `d5805a310`)

84-patch performance stack for [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) targeting NVIDIA Tesla P100 (`GP100`, `sm_60`), rebased onto `master` (`d5805a310531ead22814f7be4c148252bb0bcb4b`) at exact context (`patch -p1 -F0`, zero fuzz, zero offset). The CUDA build at this ref is **still in progress**; patches `01`-`94` compiled for `sm_60` and `60;86` with CUDA 12.8 at the previous pin, `00c5b836c` (see Verification Status).

Not a fork: one `.patch` file per change, applied in numeric order with zero fuzz. Unofficial, unaffiliated with the llama.cpp project, MIT. The P60 block (52-89) is a port and retune of [Mrinohk/qwen36-p100-patches](https://github.com/Mrinohk/qwen36-p100-patches) and [qr0n/p100-llama-cpp](https://github.com/qr0n/p100-llama-cpp) work for the same cards; **90-92** are adopted from [junkgpulab/llama.cpp-p100](https://github.com/junkgpulab/llama.cpp-p100).

> [!WARNING]
> Pre-release. `d5805a310` is an untagged `master` commit (315 past `v1.2.0`). The set applies cleanly at this ref, but its full build there is **not finished** (see Verification Status), and it was rebased on a machine without a GPU: the hardware gates in [RELEASING.md](RELEASING.md) §4 (`test-backend-ops` per op vs stock, `llama-bench`, `det-logits.sh`, the KLD gate) have **not** been run on it. Measured results for the previous release are in [docs/results.md](docs/results.md).

## Quick Start

```bash
# Dry-run check (clones llama.cpp @ d5805a310 and verifies 84/84 patches apply cleanly at -F0)
./scripts/patch-llama.sh --check

# Apply and build for Tesla P100 (sm_60)
./scripts/patch-llama.sh --build

# Apply and build for multi-arch (e.g. P100 + Ampere)
./scripts/patch-llama.sh --build --arch "60;86"
```

---

## Summary of Changes

### 1. Rebase onto `llama.cpp` `master` (`7a7142b20` -> `3e09b6332` -> `00c5b836c` -> `d5805a310`)

692 upstream commits, 91 of them in `ggml-cuda`, taken in three steps: first to `3e09b6332`, then the 32 commits after it to `00c5b836c` and the 114 after that to `d5805a310` (see the last bullets). Against the first ref the old set applied cleanly for only 13 of 80 patches (161 of 595 hunks rejected), and a 3-way cherry-pick of each patch still conflicted in 35. All 80 are carried; none was retired. Every patch was re-cut from a one-commit-per-patch branch, so each applies at zero fuzz and zero offset at its position.

- **`common.cuh` split (`#34725`, `ca230f755`)**: `ggml_backend_cuda_context`, `cu_get_error_str` and `struct ggml_cuda_graph` now live in `common-context.cuh`, `ggml_cuda_dp4a` in `common-math.cuh`, `warp_reduce_*` in `common-reduce.cuh`, `fastdiv` in `common-fastdiv.cuh`. The struct members of 10, 24, 25, 52, 53, 57, 63, 77, 85, 86, 90 and 91 moved to `common-context.cuh`, 01's `vmad` path to `common-math.cuh`, and the files the set creates (`mmvq-p60.cuh`, `p60-mega.cuh`, `p60-mt.cuh`, `p60-mega-x.cuh`, `mmvq-f16.cuh`, `mmvq-f16-sm60.cuh`, `mmvq-p100-body.cuh`) include the split headers instead of `common.cuh`.
- **Matmul dispatch moved to `mm.cu` (`#34513`, `6b6061a68`)**: `ggml_cuda_mul_mat`, `ggml_cuda_mul_mat_id` and the cuBLAS paths left `ggml-cuda.cu`. 35 (mmid batch cap), 36 (MMVQ column chunks), 51 (cuBLAS algo on Pascal) and 71 (P60 expert GEMM) were re-targeted there; 51 now reads the compute capability from `ctx.device`, since the moved function has no `cc` in scope.
- **`test-backend-ops` split (`#35075`, `ef5421c58`)**: the `test_p60_*` cases of 52, 53 and 54 run the whole graph, so they now live in `tests/test-backend-ops/fusion.cpp`.
- **q8_1 rows from RMS_NORM (`#34122`, `8d406b03c`)**: MMVQ first asks for the q8_1 rows its producer already wrote; 10's activation cache runs only when that misses. 19's opt-in pre-add fusion and upstream's q8_1 output share `rms_norm_f32` and are asserted exclusive. 52's P60 norm hook runs before upstream's converter, and then no q8_1 rows are published, so MMVQ quantizes as before (55 covers that case).
- **GDN prologue and conv-state fusion (`#33868`, `4f9c6e7bf`) and BF16 GDN (`#34215`, `3f4c934b9`)**: upstream now folds `SIGMOID(beta)`, the q/k norms and the gate into `gated_delta_net`, which overlaps **23**. Its match starts at the q `RMS_NORM`, ahead of 23's `SIGMOID` node, so upstream's fusion wins whenever it applies and 23 only folds beta when it does not. 23 is a retirement candidate pending P100 measurements. 23, 24 and 72 were merged into the kernel, which is now templated on the q/k/v type; 72's chunked prefill kernel is F32-only and never takes a prologue launch. **57** keeps its own conv-state plan, which upstream's `ssm_conv_state_f32` overlaps, because 63 and 83 build on that plan.
- **Small-k MMVQ (`#33019`, `8142a9c76`)**: 09 keeps `small_k` as a warp count and takes upstream's `<=` trigger. Upstream's separate gate-read loop now also runs for 09's 1- and 2-warp variants on `sm_60`. Output is bit-identical (same accumulation order) and throughput is unmeasured.
- **Scheduler (`#34398` `2ce91a907`, `#33256` `759d43c1e`)**: 21's lazy reset relies on unused hash entries being `(-1, NULL, false)`, which upstream's grow-in-place now establishes by construction. 33's weight prefetch and 47's split-input counter were ported to the per-split host weight copies; before the port, 33 compared against a copy the split no longer uses and would never have fired.
- **Draft/target compute-buffer sharing (`#34202`, `d316259b1`) and the MoE-cache borrow (`#33473`, `f8b2ea0be`)**: 22's main-scheduler path also checks `ggml_backend_sched_can_reuse`. Decode slots now switch off when the MoE cache borrows the compute buffer, because the borrowed banks are graph tensors that only keep their contents at one address in the main scheduler's buffer.
- **BF16 results and TQ1_0/TQ2_0 in MMVQ (`#33024`, `#33381`, `#31512`)**: the P60 and `sm_60` MMVQ shortcuts all decline a BF16 result. 90's adopted body handles only an F32 result, F32 biases and its own types, so a new `ggml_cuda_mmvq_p100_body_supports` predicate sends everything else to `mmvq.cu`.
- **Skipped MoE slots (`#33618`, `d27064223`)**: `ggml_cuda_launch_mm_ids_helper` now zeroes the output of slots whose expert id is `-1` and lists them before expert 0. 71's P60 expert GEMM passes its output to the helper and offsets its expert bounds by the skipped count.
- **Tile flash attention reads q4_0 / q8_0 K/V (`#31234`, `fe1563f36`)**: on `sm_60` those caches no longer go through an F16 conversion buffer, so **31**'s chunked conversion no longer applies to its measured case (q4_0 KV). It still bounds the buffer for the other quantized KV types. 31 was hand-ported to upstream's compiled `launch_fattn_mask_to_KV_max` wrapper.
- **`3e09b6332` -> `00c5b836c`**: 77 of 80 patches carried over with a clean 3-way merge (34 re-cut for shifted context). **09** was re-ported onto upstream's single-launch MMVQ dispatch (`#35142`, `60623daf3`): `small_k` stays a warp count and the 1- and 2-warp kernels are launched explicitly. **19** keeps its pre-add template parameter on the kernel that now has `__launch_bounds__(block_size, 1)` (`#34667`, `f8de65784`). **22**'s slot guard sits after upstream's new MoE-cache warmup (`#35301`, `cf11ccf42`), which fills the cache's own buffers, not the compute buffer. The new small-K matmul path (`#35314`, `223a76a1f`) only takes K <= 8 and never meets the P60 matvecs.
- **`00c5b836c` -> `d5805a310`**: 71 of 84 patches are unchanged apart from line numbers and hashes; 13 were ported. None was retired.
  - **MMVQ groups (`#34307`, `e251ff1fd`)**: upstream now launches consecutive `MUL_MAT`s on one `src1` together, on Volta and later only, so the P100 keeps running 10 and the P60 paths. It moved the `small_k` choice into `mmvq_flags_ncols_dst_1` and the q8_1 rows into `mmvq_get_src1_q8_1`. **09** now returns its warp count from that function, and a group launch gets the same 0/1 flag as the ungrouped one. **10**'s activation cache and **55**'s view hit moved into the shared helper, so groups in a `60;86` build use the cache too. **29** and **30** fill their shared-memory tables before the group's row offset; **18**, **35**, **58** and **63** were re-anchored.
  - **BF16 GDN fusions (`#34787`, `127699c61`)**: the prologue now takes BF16, so **23** and **24** dropped the F32 condition from its assert. **57**'s declaration sits next to a `ggml_cuda_ssm_conv_state` that is now a template.
  - **Conv-state fusion for prompt batches (`#34386`, `cbaade73f`)**: upstream's fusion no longer stops at 32 tokens. **57** only takes up to 8 new tokens. **27**'s deferred gather cannot meet it, because upstream fuses only when the state is read in place.
- **Pinned Commit Fetch (`scripts/patch-llama.sh`)**: `PINNED_COMMIT="d5805a310"`, `PINNED_SHA="d5805a310531ead22814f7be4c148252bb0bcb4b"`.

<details>
<summary>Earlier rebase: <code>16f090f92</code> -&gt; <code>7a7142b20</code></summary>

All **80 surviving patches** (`01` through `94`, with `04` retired) apply cleanly on `7a7142b20f012d06e9a351e3ab0bc9b6553b9475` at exact context (`-F0`, `0` shifted hunks):

- **Retired `04-concat-non-cont-flat.patch` (`#33389`, `ff37ac728`)**:
  - Upstream added a flat 1D `concat_non_cont_flat` kernel for small-`ne[0]` non-contiguous `CONCAT` (`<= CUDA_CONCAT_BLOCK_SIZE / 2`), covering the delta-net conv-state shapes `04` targeted and reducing the stack from 81 to **80 patches**.
- **Pascal DP4A MMVQ Tuning (`#25479`, `509468d5a`)**:
  - Upstream added `MMVQ_PARAMETERS_PASCAL_DP4A` in `mmvq.cu`; re-anchored `02-mmvq-rows-per-block-sm60.patch` and `09-mmvq-nwarps-small-k-sm60.patch`, keeping `09`'s `small_k` warp override scoped to `MMVQ_PARAMETERS_GENERIC` (`sm_60`) while preserving `MMVQ_PARAMETERS_PASCAL_DP4A` (`ncols_dst == 1`).
- **Sentence Transformers Dense Output Spans (`#33280`, `808d1fed5`)**:
  - Updated `22-decode-sched-slots.patch` to use `sched_active()` in `llama_context::output_embd_spans` and route `t_embd_span` in the encode/decode output-extraction branches.
- **Batched Contiguous `CONCAT` (`#33463`, `c59af87cb`)**:
  - Re-anchored `27-fuse-concat-gather.patch` around upstream's extracted `concat_cont_cuda<T>` helper and `dim == 3` contiguous branch in `concat.cu`.
- **Few-Row MMQ Signature (`#32610`, `94f17f659`)**:
  - Updated `35-mmvq-mmid-batch-cap.patch` context for the added `dst` parameter in `ggml_cuda_should_use_mmq_few(src0, src1, ids, dst, cc)`.
- **FlashAttention Bias / Sinks API Cleanup (`#33178`, `aa631e031`)**:
  - Updated `77-p60-exact-verify-mode.patch` in `src/llama-graph.cpp` from `bias_table` / `ggml_flash_attn_ext_add_sinks` to `bias == nullptr`, `ggml_flash_attn_ext_set_bias(cur, bias, bias_idxs)`, and `ggml_flash_attn_ext_set_sinks(cur, sinks)`.
- **Pinned Commit Fetch (`scripts/patch-llama.sh`)**:
  - Anchored `PINNED_REF="master"`, `PINNED_COMMIT="7a7142b20"`, and `PINNED_SHA="7a7142b20f012d06e9a351e3ab0bc9b6553b9475"`, automatically fetching `PINNED_SHA` when `master` advances upstream while preserving the `--commit` mismatch guard.

</details>

<details>
<summary>Earlier rebase: <code>v1.1.0</code> / <code>171527522</code> -&gt; <code>16f090f92</code></summary>

- **CUDA Fusion Extraction (`#33087`, `b671865c7`)**:
  - Upstream extracted `ggml_cuda_can_fuse`, `ggml_cuda_try_fuse`, and `ggml_cuda_fusion_add_alloc_deps` from `ggml-cuda.cu` into `ggml/src/ggml-cuda/fusion.cu` and `fusion.cuh`.
  - Retargeted all fusion and persistent-layer-half hunks across **25 patches** (`18`, `19`, `20`, `23`, `24`, `25`, `27`, `54`, `56`, `57`, `63`, `64`, `66`, `67`, `69`, `70`, `78`, `80`, `82`, `83`, `85`, `86`, `87`, `88`, `89`) to `fusion.cu` / `fusion.cuh`.
  - Exported `GGML_CUDA_FUSE_DEFERRED`, `allow_defer` in `ggml_cuda_try_fuse`, and `ggml_cuda_compute_forward` across `fusion.cuh` / `ggml-cuda.cu`, and added required headers (`convert.cuh`, `<map>`, `<mutex>`) to `fusion.cu`.
- **`BF16` Activation (`src1`) & 12-Argument `quantize_row_q8_1_cuda` (`#32533`, `09c141064`)**:
  - Updated `10-mmvq-q8-1-activation-cache.patch`, `35-mmvq-mmid-batch-cap.patch`, `55-p60-q8-1-from-fused-norm.patch`, and `90-mmvq-p100-body.patch` (`ggml_cuda_mul_mat_vec_q_p100`) to accept `GGML_TYPE_F32 || GGML_TYPE_BF16` for `src1`, pass `(src1->data, src1->type, ...)` to the 12-argument `quantize_row_q8_1_cuda`, and key `q8_1` activation caches and view hits on `src1->type`.
- **Indexed FlashAttention Bias (`#33063`, `2a335259c`)**:
  - Updated `31-fattn-f16-kv-chunk.patch` to pass `fattn_indexed_bias{}` in chunked launches, disable KV-chunk splitting when indexed bias is active (`!has_bias`), and pass `fattn_indexed_bias{}` to `fattn_normalize` in `flash_attn_merge_kv_chunk`.
  - Guarded `65-p60-mtp-verify-output-fattn.patch` against `dst->src[5] != nullptr || ggml_flash_attn_ext_has_indexed_bias(dst)`.
- **Weight Scale Refactor & `bool` Matmul Dispatch (`#28898`, `a38695013`)**:
  - Ported `15-mtp-draft-vocab.patch` from removed `output_s` to `w_scales.get(output) != nullptr || w_scales.get_input(output) != nullptr`.
  - Updated `ggml_cuda_mul_mat` / `ggml_cuda_mul_mat_id` return paths (`return false;`) and added a `!scale_fold` guard in `36-mmvq-chunk-large-batch.patch` and `71-p60-moe-expert-gemm-prefill.patch`.
- **In-Place Recurrent / Conv State Views (`#28841`, `7b74cb92d`)**:
  - Updated `87-p60-gdn-half-v080-gather.patch` (`p60_try_mega_gdn`, `p60-mega.cu`, `p60-mega-t.cu`) with `p60_gdn_bind_state` so persistent GDN layer halves support both direct in-place `VIEW` state reads (`cs_ids == nullptr`) and snapshot `GET_ROWS` gathers, while routing step-0 non-in-place state gathers through `prerun`.

</details>

---

### 2. qwen4exp Patches (`95`-`97`, `99`)

Added on top of the re-pinned set and re-cut at exact context at `00c5b836c`. They were contributed with no measurements, and here they were applied and checked by identifier sweep only, **not compiled**.

**Retired `98-cuda-fuse-hc-post-sigmoid` (same day it was added).** It fused `SIGMOID -> SCALE -> DSV4_HC_POST` (identity comb) into one kernel, but upstream at `00c5b836c` already fuses that chain in `ggml_cuda_try_fuse` through `dsv4_hc_post<has_comb, /*gated=*/true>`, which also covers a non-identity comb, BF16 and every architecture. Once 98's gate was corrected to match `op_sigmoid` + SCALE, the two computed the same result; 98's only remaining difference (gate computed once per row, float4 stores) was never measured. With it removed, qwen4exp's `hc_combine` runs through upstream's fusion. Nothing else in the set referenced it, and 99 was re-cut (only its `index` line changed).

- **`95-qwen4exp-hc-fold-merged`** (`model`): extends 42's opt-in hyper-connection fold (`LLAMA_QWEN4EXP_HC_FOLD=1`) to the merged `hc_*_down_inject` weights and the MTP head's `hc_head_down`, skips weights a model does not have, and drops the runtime `1/hc` scale on a merged weight that was pre-scaled.
- **`96-p60-qwen4exp-gdn`** (`sm_60`): a persistent single-token GDN layer half for qwen4exp. Its input is the HC-mixed (already normalised) activation, it uses merged Q8_0 `qkv+z` and `beta+alpha` weights and a sigmoid output gate, and it writes the half's output without the residual add. Off with `GGML_CUDA_P60_QWEN4_GDN=0` (or `GGML_CUDA_P60_GDN_HALF=0`).
- **`97-p60-qwen4exp-moe`** (`sm_60`): the matching persistent single-token MoE half. IQ4_XS, Q4_K or Q5_K expert gate/up and down, Q8_0 shared expert, no norm, no residual add. Off with `GGML_CUDA_P60_QWEN4_MOE=0`.
- **`99-p60-qwen4exp-megat`** (`sm_60`): extends 96 and 97 to 1-6 tokens (MTP verify), including rollback snapshots, through the multi-token kernels in `p60-mega-t.cu`, and routes `GGML_CUDA_P60_INVAR` through them instead of refusing it. Multi-token MoE takes Q4_K or Q5_K gate/up and Q5_K or Q6_K down. Honours `GGML_CUDA_P60_MEGAT=0`.

---

### 3. Bugs Found and Fixed in This Rebase

These were in the published `7a7142b20` set. Most only show up when a patch is compiled at its own position or on a path the measured configuration does not take.

- **Leaked merge-conflict markers (`57`, cleaned up in `63`/`67`/`83`)**: 57 added `<<<<<<< HEAD` / `=======` / `>>>>>>>` lines and a stray `static int ggml_cuda_try_fuse(...) {` to `fusion.cu` and the context struct; 63 and 83 deleted them again. The full set compiled, but every prefix from 57 to 82 did not. 57 is now clean, and 63, 67 and 83 no longer carry those lines; the full tree is byte-identical to before.
- **`72` passed undefined `s_ids` / `s_row`** to its chunked GDN kernel until 83 rewrote the call. 72 now uses the gather interface the final tree uses, so it compiles at its own position.
- **Decode slots and the MoE cache (`22`)**: with the cache borrowing the compute buffer, a slot graph would carry an unfilled copy of the expert banks while the cache believed them filled. Slots now switch off in that case. 22's two slot log lines also printed a literal `\n`.
- **Exact mode reused graphs through decode slots (`77`)**: `GGML_CUDA_P60_EXACT` disables graph reuse because its graphs depend on the token positions, but a decode-slot hit (22, on by default for up to 4 tokens) was still reuse. Exact mode now rebuilds the slot's graph. 77's diff also merged two closing braces onto one line.
- **Deprecated API**: 31 and 65 called `ggml_flash_attn_ext_has_indexed_bias`, now deprecated in favour of `ggml_flash_attn_ext_bias_is_indexed`.
- **Multi-arch warning (`49`)**: `GGML_CUDA_AR_SPIN_BACKOFF_CYCLES` was a file-scope constant used only by the pre-Volta branch, so every Volta+ pass of a `60;86` build warned `#177-D`. It is now local to that branch.

---

### 4. Earlier Bug Fixes & Build Portability (`91` & `94`)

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

Run on a CPU-only machine with CUDA 12.8 (no GPU). The apply, tree identity and knob results are for `d5805a310`. **The build, link, syntax and test-group results are still those of `00c5b836c`**; the `d5805a310` builds are running and are not confirmed yet.

- **Clean-room apply (`./scripts/patch-llama.sh --check`)**: `84 / 84` patches applied (`63` files touched), `0` failed, `0` shifted hunks.
- **Patches `95`-`97`, `99`**: apply-tested, tree identity, identifier sweep (every helper, field and op they use exists, and their calls match the `p60-mega-t.cu` entry points) and knob sweep only. **Not compiled** - the build, link and test results below are for `01`-`94`.
- **Tree identity**: the tree produced by applying the patch files to a fresh clone is byte-identical to the one-commit-per-patch branch they were cut from, and that is the tree being compiled at `d5805a310`.
- **CUDA build, `sm_60`**: `ggml-cuda` compiles with no errors and no warnings; every target of the project (107 binaries, including `llama-server`, `llama-cli`, `llama-bench`, `llama-perplexity`, `test-backend-ops`) builds and links (against the toolkit's `libcuda` stub, since there is no driver).
- **CUDA build, `60;86`**: `ggml-cuda` compiles with no errors and no warnings, so 94's multi-arch fix still holds.
- **Host syntax check**: every non-CUDA source the set touches (`common/sampling.cpp`, `ggml-backend.cpp`, `llama.cpp`, `llama-context.cpp`, `llama-graph.cpp`, `llama-model.cpp`, `llama-sampler.cpp`, `models/qwen35.cpp`, `models/qwen35moe.cpp`, `models/qwen4exp.cpp`, `tests/test-backend-ops/fusion.cpp`) passes `g++ -fsyntax-only -std=c++17`.
- **Test groups (`test-backend-ops --check-groups`)**: all 34,801 cases are registered from the file of their group, including the moved `test_p60_*` cases.
- **Knob sweep (`./benchmarks/knob-sweep.sh`)**: `77 / 78` environment knobs read in the patched tree (sole expected intra-set removal: `GGML_CUDA_P60_MEGA_GRAPHS`, introduced in `85` and removed in `86`).
- **Not run (needs a P100)**: `test-backend-ops` per op against stock, `llama-bench`, `benchmarks/det-logits.sh`, `benchmarks/kld-gate.sh`, `benchmarks/mtp-ab.sh`. Until they are, treat the throughput numbers in [docs/results.md](docs/results.md) as belonging to the previous ref. The open questions for that run: whether 23 still fires on Qwen3.5/3.6 now that upstream's GDN prologue exists, what upstream's gate-split loop does to 09's 1- and 2-warp variants, and how P100 prefill compares between upstream's GDN prologue kernel and 72's chunked kernel.

Further documentation: [docs/patches.md](docs/patches.md), [docs/results.md](docs/results.md), [CONTRIBUTING.md](CONTRIBUTING.md), [RELEASING.md](RELEASING.md).
