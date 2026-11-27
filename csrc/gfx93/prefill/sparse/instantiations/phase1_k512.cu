#include "../phase1.h"
#include "../phase1.cuh"

namespace gfx93::fwd {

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

void run_fwd_phase1_prefill_1152(const SparseAttnFwdParams& params) {
    if (params.s_q == 4096 && params.s_kv == 65919) {
        constexpr size_t shared_bytes = 16384 + (1152 + 18) * sizeof(int);
        sparse_attn_fwd_kernel<PrefillTileMask1152><<<dim3(1, params.s_q), PrefillTileMask1152::NUM_THREADS, shared_bytes, params.stream>>>(params);
        KU_CHECK_KERNEL_LAUNCH();
        return;
    }
    constexpr size_t shared_bytes = 16384 + 1152 * sizeof(int);
    sparse_attn_fwd_kernel<PrefillIndices1152><<<dim3(1, params.s_q), PrefillIndices1152::NUM_THREADS, shared_bytes, params.stream>>>(params);
    KU_CHECK_KERNEL_LAUNCH();
}

// NOTE (intlsy): We instantiate run_fwd_phase1_kernel in two .cu files as functions with HAVE_TOPK_LENGTH
// = true / false respectively, to compile them in parallel.
template void run_fwd_phase1_kernel<512, false>(const SparseAttnFwdParams& params);
template void run_fwd_phase1_c_load_kernel<512, false>(const SparseAttnFwdParams& params);
template void run_fwd_phase1_splitkv_kernel<512, false>(const SparseAttnFwdParams& params);

}
