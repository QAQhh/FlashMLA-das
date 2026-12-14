#pragma once

#include "../../../params.h"

namespace gfx93::fwd {

void run_fwd_phase1_prefill_640(const SparseAttnFwdParams& params);
void run_fwd_phase1_prefill_1152(const SparseAttnFwdParams& params);
void run_fwd_phase1_prefill_2176(const SparseAttnFwdParams& params);
void run_fwd_phase1_cached_1152(const SparseAttnFwdParams& params);
void run_fwd_phase1_decode_vector_mask_640(const SparseAttnFwdParams& params);

template<int D_QK, bool HAVE_TOPK_LENGTH>
void run_fwd_phase1_kernel(const SparseAttnFwdParams& params);

template<int D_QK, bool HAVE_TOPK_LENGTH>
void run_fwd_phase1_c_load_kernel(const SparseAttnFwdParams& params);

template<int D_QK, bool HAVE_TOPK_LENGTH>
void run_fwd_phase1_splitkv_kernel(const SparseAttnFwdParams& params);

}
