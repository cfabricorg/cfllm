#ifndef CFLLM_HIP_WAVE_H
#define CFLLM_HIP_WAVE_H
// Use 32-lane subgroups on both wave32 and wave64. All shuffles stay
// within the current subgroup, including a partially occupied last block.
#define CFLLM_HIP_KERNELS
#define cf_cuda_thread() threadIdx.x
#define cf_cuda_lane() (threadIdx.x%32)
#define __cf_tid() (blockIdx.x*blockDim.x+threadIdx.x)
#define cf_cuda_shuffle_xor(v,i) __shfl_xor((v),(i),32)
#define cf_cuda_barrier() __syncthreads()
#define cf_cuda_uint_as_float(u) __uint_as_float(u)
#define cf_cuda_from_bf16(u) __uint_as_float((unsigned)(u)<<16)
#define cf_cuda_from_f16(u) ((float)__builtin_bit_cast(_Float16,(unsigned short)(u)))
#define cf_cuda_rsqrt(v) rsqrtf(v)
#define cf_cuda_exp2(v) exp2f(v)

static __device__ inline float cf_cuda_warp_sum(float x) {
    for (int i=16;i;i/=2) x+=cf_cuda_shuffle_xor(x,i);
    return x;
}
static __device__ inline float cf_cuda_warp_max(float x) {
    for (int i=16;i;i/=2) {
        float y=cf_cuda_shuffle_xor(x,i);
        x=x>y ? x : y;
    }
    return x;
}

#include "cuda/linear.c"
#include "cuda/kvattend.c"
#include "cuda/wideattend.c"
#include "cuda/ffstage.c"
#include "cuda/peaks.c"
#define GG_GRID __global__
#define ggproject hip_q4
#include "cuda/ggproject.c"
#undef ggproject
#undef DOT
#undef BLOCK_BYTES
#define GG_Q5
#define ggproject hip_q5
#include "cuda/ggproject.c"
#undef GG_Q5
#undef ggproject
#undef DOT
#undef BLOCK_BYTES
#define GG_Q6
#define ggproject hip_q6
#include "cuda/ggproject.c"
#undef GG_Q6
#undef ggproject
#undef DOT
#undef BLOCK_BYTES
#define STORY_FN static __device__
#define STORY_GRID __global__
#include "cuda/stories.c"
#endif
