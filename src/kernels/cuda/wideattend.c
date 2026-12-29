#ifndef CFLLM_HIP_KERNELS
#include "cf_cuda.h"
#define WIDE_GRID
#else
#define WIDE_GRID __global__
#endif
#include "attention.h"

// Qwen4 uses a gated 256-wide query and optionally indexed KV. Gemma 4
// uses unscaled 256-wide local or 512-wide global query heads.
WIDE_GRID void wideattend(const float *query,const float *keys,const float *values,
                          float *out,const int *selected,unsigned pos,unsigned n,unsigned stride) {
    unsigned lane=cf_cuda_lane(),warp=__cf_tid()/32;
    unsigned qwen=stride==512,local=stride==4096;
    unsigned heads=qwen ? 16 : 32,width=stride==2048 ? 512 : 256;
    unsigned row=warp/heads,h=warp%heads;
    if (row>=n) return;
    unsigned end=pos+row+1,start=local && end>1024 ? end-1024 : 0;
    if (selected) {
        selected+=row*ATTENTION_STRIDE;
        if ((unsigned)selected[0]<end) end=selected[0];
        else selected=0;
    }
    query+=warp*(qwen ? 512 : width)+lane;
    out+=warp*width+lane;
    unsigned offset=(h/(local ? 2 : 8))*width+lane;
    float high=-3.4e38f,mass=0;
#define DECL(I) float q##I=query[32*I],v##I=0
#define EXTRA(I) float q##I=0,v##I=0; if (width==512) q##I=query[32*I]
    DECL(0); DECL(1); DECL(2); DECL(3); DECL(4); DECL(5); DECL(6); DECL(7);
    EXTRA(8); EXTRA(9); EXTRA(10); EXTRA(11); EXTRA(12); EXTRA(13); EXTRA(14); EXTRA(15);
#undef DECL
#undef EXTRA
    for (unsigned i=start;i<end;i++) {
        unsigned t=selected ? selected[i+1] : local ? (i&2047) : i;
        const float *k=keys+t*stride+offset,*v=values+t*stride+offset;
#define TERM(I) (q##I*k[32*I])
        float sum=TERM(0)+TERM(1)+TERM(2)+TERM(3)+TERM(4)+TERM(5)+TERM(6)+TERM(7);
        if (width==512) sum+=TERM(8)+TERM(9)+TERM(10)+TERM(11)+TERM(12)+TERM(13)+TERM(14)+TERM(15);
#undef TERM
        float score=cf_cuda_warp_sum(sum)*(qwen ? 0.0625f : 1.0f);
        float next=high>score ? high : score;
        float old=cf_cuda_exp2((high-next)*1.44269504089f);
        float weight=cf_cuda_exp2((score-next)*1.44269504089f);
        mass=mass*old+weight;
        high=next;
#define ACC(I) v##I=v##I*old+weight*v[32*I]
        ACC(0); ACC(1); ACC(2); ACC(3); ACC(4); ACC(5); ACC(6); ACC(7);
        if (width==512) {
            ACC(8); ACC(9); ACC(10); ACC(11); ACC(12); ACC(13); ACC(14); ACC(15);
        }
#undef ACC
    }
#define STORE(I) out[32*I]=v##I/mass
#define GATE(I) out[32*I]/=1.0f+cf_cuda_exp2(-1.44269504089f*query[256+32*I])
    STORE(0); STORE(1); STORE(2); STORE(3); STORE(4); STORE(5); STORE(6); STORE(7);
    if (width==512) {
        STORE(8); STORE(9); STORE(10); STORE(11); STORE(12); STORE(13); STORE(14); STORE(15);
    }
    if (qwen) {
        GATE(0); GATE(1); GATE(2); GATE(3); GATE(4); GATE(5); GATE(6); GATE(7);
    }
#undef STORE
#undef GATE
}
#undef WIDE_GRID
