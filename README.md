Summary of Fixes Applied

CUDA Graph Use-After-Free Fix (mmvq_f16_prepare, L3040–L3045): Increments ctx.mmvq_q8_1_epoch++ whenever cache.buf is (re)allocated so ggml_cuda_graph_update_required invalidates any captured CUDA graph holding the freed pointer, and checks cache.buf != nullptr on cache hits.

Thread-Safe Per-Device Activation Cache (mmvq_f16_caches, L2860–L2880): Replaced the unsynchronized global std::unordered_map<const ggml_backend_cuda_context *, mmvq_f16_cache> with a fixed-size per-device array mmvq_f16_caches[GGML_CUDA_MAX_DEVICES] indexed by ctx.device, eliminating multi-GPU unordered_map data races and stale context pointer reuse.

Q4_K (16-Byte) & IQ4_XS (8-Byte) Alignment Guards (mmvq_f16_gen_launch, L2786–L2798): Added ((uintptr_t) W & 15) == 0 / ((uintptr_t) W & 7) == 0 checks (plus W2 when glu is set) before dispatching to mmvq_f16_q4_K_launch (LDG.E.128) and mmvq_f16_iq4_launch<GGML_TYPE_IQ4_XS> (LDG.E.64), falling back cleanly to mmvq_f16_gen if unaligned.

Padded Verify Trailing-Column Zeroing (ggml_cuda_mmvq_f16_try, L3074–L3082): Zeroes unwritten columns [ncols, dst->ne[1]) when ncols < dst->ne[1] so early return from ggml_cuda_mul_mat_vec_q_p100 never leaves stale compute-buffer data in padded verify slots.

Architecture & Tensor Shape Guards (mmvq_f16_shape_ok, L3010–L3015): Restricted cc from cc < GGML_CUDA_CC_VOLTA (which unintentionally matched sm_61 P40/GTX 1080 Ti) to cc == GGML_CUDA_CC_PASCAL (sm_60), and added dst->ne[2] == 1 && dst->ne[3] == 1 && (dst->nb[1] % sizeof(float)) == 0.

16-Byte Shared-Memory Staging Tail Bounds Fix (mmvq_f16_ld_stg, L228–L241): Added a safe tail loader used across all 5 shared-memory staging loops (mmvq_f16_q6_K, mmvq_f16_gen, mmvq_f16_k23, mmvq_f16_iq2, mmvq_f16_mx) so the final row/window never issues an out-of-bounds 16-byte __ldg past the end of src0 when (m + valid_bytes) % 16 != 0.

Dead Template Instantiation & Warning Cleanup (mmvq_f16_k23_var, mmvq_f16_32_launch, L1238–L1278, L1472–L1487): Converted g_k23_var (K23_VAR) and mmvq_f16_32_launch rpw/nwt dispatch to if constexpr, eliminating ~600 dead kernel instantiations, and removed the unused W_ variable that triggered NVCC warning #550-D.
