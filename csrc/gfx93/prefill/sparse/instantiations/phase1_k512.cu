#include "../phase1.h"
#define SOFTMAX_PK_RESCALE 1
#include "../phase1.cuh"
#undef SOFTMAX_PK_RESCALE

namespace gfx93::fwd {

struct DecodeVectorMask640 : KernelTemplate_B_H_64<512, false, false, true, true> {
    static __device__ __forceinline__ void devfunc(const SparseAttnFwdParams& params) {
        KernelTemplate_B_H_64<512, false, false, true, true>::devfunc<false, false, false, 640, true>(params);
    }
};

void run_fwd_phase1_decode_vector_mask_640(const SparseAttnFwdParams& params) {
    constexpr size_t shared_bytes = 16384 + 4096;
    sparse_attn_fwd_kernel<DecodeVectorMask640><<<dim3(1, params.s_q, params.split_b),
        DecodeVectorMask640::NUM_THREADS, shared_bytes, params.stream>>>(params);
    KU_CHECK_KERNEL_LAUNCH();
}

struct CachedIndices1152 : KernelTemplate_B_H_64<512, false, false, true, true> {
    static __device__ __forceinline__ void devfunc(const SparseAttnFwdParams& params) {
        KernelTemplate_B_H_64<512, false, false, true, true>::devfunc<true>(params);
    }
};

void run_fwd_phase1_cached_1152(const SparseAttnFwdParams& params) {
    constexpr size_t smem_size = 16384 + 1152 * sizeof(int);
    sparse_attn_fwd_kernel<CachedIndices1152><<<dim3(1, params.s_q), CachedIndices1152::NUM_THREADS, smem_size, params.stream>>>(params);
    KU_CHECK_KERNEL_LAUNCH();
}

struct PrefillIndices1152 : KernelTemplate_B_H_64<512, false, false, true, true> {
    static __device__ __forceinline__ void devfunc(const SparseAttnFwdParams& params) {
        KernelTemplate_B_H_64<512, false, false, true, true>::devfunc<true, true>(params);
    }
};

struct PrefillTileMask1152 : KernelTemplate_B_H_64<512, false, false, true, true> {
    static __device__ __forceinline__ void devfunc(const SparseAttnFwdParams& params) {
        KernelTemplate_B_H_64<512, false, false, true, true>::devfunc<true, true, true>(params);
    }
};

template<int StaticTopK>
struct PrefillTileMaskStatic : KernelTemplate_B_H_64<512, false, false, true, true, false, false, false, true> {
    static __device__ __forceinline__ void devfunc(const SparseAttnFwdParams& params) {
        KernelTemplate_B_H_64<512, false, false, true, true, false, false, false, true>::devfunc<true, true, true, StaticTopK>(params);
    }
};

void run_fwd_phase1_prefill_640(const SparseAttnFwdParams& params) {
    constexpr size_t shared_bytes = 16384 + (640 + 10) * sizeof(int);
    sparse_attn_fwd_kernel<PrefillTileMaskStatic<640>><<<dim3(1, params.s_q), PrefillTileMaskStatic<640>::NUM_THREADS, shared_bytes, params.stream>>>(params);
    KU_CHECK_KERNEL_LAUNCH();
}

void run_fwd_phase1_prefill_1152(const SparseAttnFwdParams& params) {
    constexpr size_t shared_bytes = 16384 + (1152 + 18) * sizeof(int);
    sparse_attn_fwd_kernel<PrefillTileMask1152><<<dim3(1, params.s_q), PrefillTileMask1152::NUM_THREADS, shared_bytes, params.stream>>>(params);
    KU_CHECK_KERNEL_LAUNCH();
}

void run_fwd_phase1_prefill_2176(const SparseAttnFwdParams& params) {
    constexpr size_t shared_bytes = 16384 + (2176 + 34) * sizeof(int);
    sparse_attn_fwd_kernel<PrefillTileMaskStatic<2176>><<<dim3(1, params.s_q), PrefillTileMaskStatic<2176>::NUM_THREADS, shared_bytes, params.stream>>>(params);
    KU_CHECK_KERNEL_LAUNCH();
}

// NOTE (intlsy): We instantiate run_fwd_phase1_kernel in two .cu files as functions with HAVE_TOPK_LENGTH
// = true / false respectively, to compile them in parallel.
template void run_fwd_phase1_kernel<512, false>(const SparseAttnFwdParams& params);
template void run_fwd_phase1_c_load_kernel<512, false>(const SparseAttnFwdParams& params);
template void run_fwd_phase1_splitkv_kernel<512, false>(const SparseAttnFwdParams& params);

}
