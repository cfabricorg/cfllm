#include "cf_cuda.h"

// One warp per 32 output channels. Merge independent spans in the
// global softmax frame, then apply the optional Qwen3.5 output gate.
void fmerge(const float *partial,const float *q,float *y,unsigned parts,
            unsigned heads,unsigned d,unsigned step) {
    unsigned id=__cf_tid(),h=id/d,j=id%d;
    if (h>=heads) return;
    const float *p=partial+h*parts*(d+2);
    float peak=-1e30f;
    for (unsigned i=cf_cuda_lane();i<parts;i+=32) {
        float a=p[i*(d+2)+d];
        if (a>peak) peak=a;
    }
    peak=cf_cuda_warp_max(peak);
    float mass=0,sum=0;
    // Expose eight independent span loads, retaining the FP32 reduction order.
#define MERGE_AT(offset) { const float *row=p+(offset)*(d+2); \
        float weight=cf_cuda_exp2((row[d]-peak)*1.44269504f); \
        mass+=row[d+1]*weight; sum+=row[j]*weight; }
    for (;parts>=8;parts-=8) {
        MERGE_AT(0) MERGE_AT(1) MERGE_AT(2) MERGE_AT(3)
        MERGE_AT(4) MERGE_AT(5) MERGE_AT(6) MERGE_AT(7)
        p+=8*(d+2);
    }
    for (;parts;parts--) { MERGE_AT(0) p+=d+2; }
#undef MERGE_AT
    float v=sum/mass;
    if (step>d) v/=1+cf_cuda_exp2(-1.44269504f*q[h*step+d+j]);
    y[id]=v;
}
