#ifndef CFLLM_HIP_KERNELS
#include "cf_cuda.h"
#define KV_GRID
#else
#define KV_GRID __global__
#endif

// One warp per causal query head. Both models have 4096 query channels
// and eight KV heads. GPT-OSS has 64-channel heads with attention sinks,
// Qwen3 has 128-channel heads. Keep the online softmax in registers.
KV_GRID void kvattend(const float *query,const float *keys,const float *values,float *out,
                       const float *sinks,unsigned pos,unsigned n,unsigned window) {
    unsigned lane=cf_cuda_lane(),warp=__cf_tid()/32;
    unsigned heads=sinks ? 64 : 32, d=sinks ? 64 : 128;
    unsigned row=warp/heads,h=warp%heads;
    if (row>=n) return;
    unsigned end=pos+row+1,first=window && end>window ? end-window : 0;
    unsigned offset=(h/(heads/8))*d+lane;
    query+=warp*d+lane;
    out+=warp*d+lane;
    float q0=query[0],q1=query[32],q2=0,q3=0;
    if (!sinks) { q2=query[64]; q3=query[96]; }
    float high=sinks ? sinks[h] : -1e30f,mass=sinks ? 1 : 0;
    float a=0,b=0,c=0,e=0;
    for (unsigned i=first;i<end;i++) {
        const float *k=keys+i*(8*d)+offset;
        const float *v=values+i*(8*d)+offset;
        float dot=q0*k[0]+q1*k[32];
        if (!sinks) dot+=q2*k[64]+q3*k[96];
        float score=cf_cuda_warp_sum(dot)*(sinks ? 0.125f : 0.08838834764831845f);
        float next=score>high ? score : high;
        float old=cf_cuda_exp2((high-next)*1.44269504089f);
        float weight=cf_cuda_exp2((score-next)*1.44269504089f);
        high=next;
        mass=mass*old+weight;
        a=a*old+weight*v[0];
        b=b*old+weight*v[32];
        if (!sinks) {
            c=c*old+weight*v[64];
            e=e*old+weight*v[96];
        }
    }
    out[0]=a/mass;
    out[32]=b/mass;
    if (!sinks) { out[64]=c/mass; out[96]=e/mass; }
}
#undef KV_GRID
