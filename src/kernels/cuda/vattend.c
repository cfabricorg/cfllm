#include "cf_cuda.h"

// Vision attention is bidirectional over a complete 24 by 24 grid.
void vattend(const float *qkv,float *out) {
    unsigned lane=cf_cuda_lane(),warp=__cf_tid()/32;
    const float *q=qkv+warp/12*4608+warp%12*128+lane;
    const float *k=qkv+1536+warp%12*128+lane;
    float a=0,b=0,c=0,d=0,peak=-1e30f,mass=0;
    for (unsigned j=0;j<576;j++) {
        float score=cf_cuda_warp_sum(q[0]*k[0]+q[32]*k[32]+q[64]*k[64]+q[96]*k[96])*0.08838834765f;
        float high=score>peak ? score : peak;
        float f=cf_cuda_exp2((peak-high)*1.44269504f),g=cf_cuda_exp2((score-high)*1.44269504f);
        a=f*a+g*k[1536]; b=f*b+g*k[1568];
        c=f*c+g*k[1600]; d=f*d+g*k[1632];
        mass=mass*f+g;
        peak=high;
        k+=4608;
    }
    out+=warp*128+lane;
    out[0]=a/mass; out[32]=b/mass; out[64]=c/mass; out[96]=d/mass;
}
