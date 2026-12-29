#ifndef CFLLM_HIP_KERNELS
#include "cf_cuda.h"
#define FF_GRID
#else
#define FF_GRID __global__
#endif

// Ops 0/1 normalize a row with FP32/BF16 weights. Ops 2/3 apply
// SiLU/GELU and multiply by the up projection in a single pass.
FF_GRID void ffstage(const float *x,const float *extra,float *out,unsigned width,
                     unsigned n,unsigned op,float eps) {
    unsigned i=__cf_tid();
    if (op>=2) {
        if (i>=n*width) return;
        float a=x[i],z=a;
        if (op==3) z=1.5957691216f*a*(1.0f+0.044715f*a*a);
        out[i]=(a/(1.0f+cf_cuda_exp2(-1.44269504089f*z)))*extra[i];
        return;
    }
    unsigned row=i/32;
    if (row>=n) return;
    x+=row*width;
    out+=row*width;
    float sum=0;
    for (unsigned j=cf_cuda_lane();j<width;j+=32) sum+=x[j]*x[j];
    float scale=cf_cuda_rsqrt(cf_cuda_warp_sum(sum)/width+eps);
    for (unsigned j=cf_cuda_lane();j<width;j+=32) {
        float w=op ? cf_cuda_from_bf16(((const unsigned short *)extra)[j]) : extra[j];
        out[j]=(x[j]*scale)*w;
    }
}
#undef FF_GRID
