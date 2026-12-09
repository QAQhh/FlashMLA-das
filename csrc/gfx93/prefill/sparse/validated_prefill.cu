#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#define SOFTMAX_PK_RESCALE 1
#include "gfx93/prefill/sparse/phase1.cuh"
#undef SOFTMAX_PK_RESCALE

namespace {

__global__ void validate_full_rows(const int* ix,const int* length,int* flags,int skv){
    const int row=blockIdx.x;
    if(length[row]!=2048){if(threadIdx.x==0)flags[row]=0;return;}
    bool invalid=false;
    #pragma unroll
    for(int j=threadIdx.x;j<2048;j+=256){int v=ix[row*2048+j];invalid |= v<0 || v>=skv;}
    const int bad=__syncthreads_count(invalid);
    if(threadIdx.x==0)flags[row]=bad==0;
}
__global__ __launch_bounds__(256,1) void sparse_attn_fwd_kernel_merge_rows(SparseAttnFwdParams p,const int* flags){
#if defined(__gfx936__)
    const int row=int(gridDim.y)-1-int(blockIdx.y);
    if(flags[row])
        gfx93::fwd::KernelTemplate_B_H_64<576,false,true,false,false,false,false,true,true>::devfunc(p);
    else
        gfx93::fwd::KernelTemplate_B_H_64<576,true,true,false,false,false,false,false,true>::devfunc(p);
#endif
}
std::vector<torch::Tensor> run(torch::Tensor q, torch::Tensor kv, torch::Tensor indices,
                               torch::Tensor lengths, float scale) {
    const c10::cuda::CUDAGuard guard(q.device());
    TORCH_CHECK(q.is_cuda() && q.is_contiguous() && q.scalar_type()==at::kBFloat16);
    TORCH_CHECK(q.dim()==3 && (q.size(1)==64 || q.size(1)==128) && q.size(2)==576);
    TORCH_CHECK(kv.device()==q.device() && kv.scalar_type()==at::kBFloat16 && kv.is_contiguous() && kv.dim()==3 && kv.size(1)==1 && kv.size(2)==576);
    TORCH_CHECK(indices.device()==q.device() && indices.scalar_type()==at::kInt && indices.is_contiguous() && indices.numel()==q.size(0)*2048);
    TORCH_CHECK(lengths.device()==q.device() && lengths.scalar_type()==at::kInt && lengths.is_contiguous() && lengths.numel()==q.size(0));
    TORCH_CHECK(q.size(1)==128 && q.size(0)>0,"validated prefill requires nonempty H128 queries");
    TORCH_CHECK(indices.dim()==3 && indices.size(0)==q.size(0) && indices.size(1)==1 && indices.size(2)==2048 && lengths.dim()==1);
    hipDeviceProp_t properties{};
    TORCH_CHECK(hipGetDeviceProperties(&properties,q.get_device())==hipSuccess && std::string(properties.gcnArchName).rfind("gfx936",0)==0,"validated prefill requires gfx936");
    auto out=torch::empty({q.size(0),q.size(1),512},q.options());
    auto lse=torch::empty({q.size(0),q.size(1)},q.options().dtype(at::kFloat));
    auto max_logits=torch::empty_like(lse);
    SparseAttnFwdParams p{};
    p.s_q=q.size(0);p.s_kv=kv.size(0);p.h_q=q.size(1);p.h_kv=1;p.d_qk=576;p.d_v=512;p.topk=2048;
    p.sm_scale=scale;p.sm_scale_div_log2=float(scale)*float(M_LOG2E);
    p.q=reinterpret_cast<hytlass::bfloat16_t*>(q.data_ptr());p.kv=reinterpret_cast<hytlass::bfloat16_t*>(kv.data_ptr());
    p.indices=indices.data_ptr<int>();p.topk_length=lengths.data_ptr<int>();
    p.stride_q_s_q=q.stride(0);p.stride_q_h_q=q.stride(1);p.stride_kv_s_kv=kv.stride(0);p.stride_kv_h_kv=576;
    p.stride_indices_s_q=2048;p.stride_indices_h_kv=2048;
    p.out=reinterpret_cast<hytlass::bfloat16_t*>(out.data_ptr());p.lse=lse.data_ptr<float>();p.max_logits=max_logits.data_ptr<float>();p.stream=at::cuda::getCurrentHIPStream();
    {
        auto flags=torch::empty({q.size(0)},lengths.options());
        validate_full_rows<<<p.s_q,256,0,p.stream>>>(p.indices,p.topk_length,flags.data_ptr<int>(),p.s_kv);
        dim3 grid((p.h_q+63)/64,p.s_q,1);
        sparse_attn_fwd_kernel_merge_rows<<<grid,256,20480,p.stream>>>(p,flags.data_ptr<int>());
        TORCH_CHECK(hipGetLastError()==hipSuccess,"MLA prefill launches failed");
    }
    return {out,max_logits,lse};
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("forward",&run);}

namespace gfx93::fwd {
template <bool Mask, bool CLoad, bool Reverse>
struct SparsePacked1152Block {
    using Core = KernelTemplate_B_H_64<512, false, false, true, true, false, CLoad, false, Reverse>;
    static constexpr int NUM_THREADS = Core::NUM_THREADS;
    static __device__ __forceinline__ void devfunc(const SparseAttnFwdParams& p) {
        Core::template devfunc<true, true, Mask>(p);
    }
};

template <bool Mask, bool CLoad, bool Reverse>
static void run_sparse_packed_1152(const SparseAttnFwdParams& p) {
    using S = SparsePacked1152Block<Mask, CLoad, Reverse>;
    constexpr int bytes = 16384 + (1152 + (Mask ? 18 : 0)) * 4;
    hipLaunchKernelGGL((sparse_attn_fwd_kernel<S>), dim3(1, p.s_q), dim3(256), bytes, p.stream, p);
}

extern "C" __attribute__((visibility("default"))) int flash_mla_sparse_prefill_1152(
    const SparseAttnFwdParams* p, int mode) {
    if (!p || p->h_q != 64 || p->h_kv != 1 || p->topk != 1152 || !p->attn_sink || p->topk_length) {
        return 1;
    }
    if (mode != 2) return 1;
    run_sparse_packed_1152<false, false, true>(*p);
    return static_cast<int>(hipGetLastError());
}
}  // namespace gfx93::fwd
