#ifndef CFLLM_HIP_KERNELS
#include "cf_cuda.h"
#define KV_GRID
#else
#define KV_GRID __global__
#endif

#ifdef KV_PART
// Each warp owns one range of a Qwen3 head. Range boundaries depend
// only on the visible prefix. Extra ranges in a multi-row launch emit
// zero mass, so a replayed row uses the same reduction as a single.
void kvpart(const float *query,const float *keys,const float *values,float *out,
            unsigned pos,unsigned n,unsigned parts,unsigned span) {
    unsigned lane=cf_cuda_lane(),warp=__cf_tid()/32;
    unsigned part=warp/(32*n);
    warp%=32*n;
    unsigned row=warp/32,h=warp%32;
    unsigned end=pos+row+1,count=(end+span-1)/span;
    if (count>parts) count=parts;
    unsigned first=part*end/count;
    end=part<count ? (part+1)*end/count : first;
    unsigned offset=(h/4)*128+lane;
    const unsigned d=128;
    const float *sinks=0;
    out+=(warp*parts+part)*(d+2);
#else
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
    out+=warp*d+lane;
#endif
    query+=warp*d+lane;
    float q0=query[0],q1=query[32],q2=0,q3=0;
    if (!sinks) { q2=query[64]; q3=query[96]; }
    float high=sinks ? sinks[h] : -1e30f,mass=sinks ? 1 : 0;
    float a=0,b=0,c=0,e=0;
#define KV_FETCH(j) \
        const float *k##j=keys+(i+j)*(8*d)+offset; \
        const float *vp##j=values+(i+j)*(8*d)+offset; \
        float v0##j=vp##j[0],v1##j=vp##j[32],v2##j=0,v3##j=0; \
        float dot##j=q0*k##j[0]+q1*k##j[32]; \
        if (!sinks) { \
            dot##j+=q2*k##j[64]+q3*k##j[96]; \
            v2##j=vp##j[64]; \
            v3##j=vp##j[96]; \
        }
#define KV_UPDATE(j) \
        { \
            float score=cf_cuda_warp_sum(dot##j)*(sinks ? 0.125f : 0.08838834764831845f); \
            float next=score>high ? score : high; \
            float old=cf_cuda_exp2((high-next)*1.44269504089f); \
            float weight=cf_cuda_exp2((score-next)*1.44269504089f); \
            high=next; \
            mass=mass*old+weight; \
            a=a*old+weight*v0##j; \
            b=b*old+weight*v1##j; \
            if (!sinks) { \
                c=c*old+weight*v2##j; \
                e=e*old+weight*v3##j; \
            } \
        }
    unsigned i=first;
#ifndef CFLLM_HIP_KERNELS
    // A single query has only 32 or 64 warps. Issue independent key and
    // value loads before the dependent softmax steps, in the same order
    // as the scalar tail so prompt and decode round identically.
#define KV_SIXTEEN(op) op(0) op(1) op(2) op(3) op(4) op(5) op(6) op(7) \
                       op(8) op(9) op(10) op(11) op(12) op(13) op(14) op(15)
    for (;i+16<=end;i+=16) {
        KV_SIXTEEN(KV_FETCH)
        KV_SIXTEEN(KV_UPDATE)
    }
#undef KV_SIXTEEN
#endif
    for (;i<end;i++) {
        KV_FETCH(0)
        KV_UPDATE(0)
    }
#undef KV_FETCH
#undef KV_UPDATE
#ifdef KV_PART
    if (!lane) { out[d]=high; out[d+1]=mass; }
    out[lane]=a;
    out[lane+32]=b;
    out[lane+64]=c;
    out[lane+96]=e;
#else
    out[0]=a/mass;
    out[32]=b/mass;
    if (!sinks) { out[64]=c/mass; out[96]=e/mass; }
#endif
}
#undef KV_GRID
