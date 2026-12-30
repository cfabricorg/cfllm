#include "cf_cuda.h"

// Each warp loads a row once and shares it across the whole block.
void bdmemory(const float *qkv,const float *memory,const float *weight,float *out,unsigned n) {
    unsigned row=__cf_tid()/32, lane=cf_cuda_lane(), h=row/128;
    const float *m=memory+row*128+lane;
    float a=m[0], b=m[32], c=m[64], d=m[96];
    for (unsigned t=0;t<n;t++) {
        const float *q=qkv+t*8192+(h/2)*128+lane;
        float s=cf_cuda_warp_sum(q[0]*a+q[32]*b+q[64]*c+q[96]*d);
        if (!lane) out[t*4096+row]+=s*weight[t*32+h];
    }
}
