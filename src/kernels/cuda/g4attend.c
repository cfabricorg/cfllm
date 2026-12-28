#include "scratch.h"

// One block per query head, one warp per visible score. The cache holds
// at most one sliding window. Both head sizes use unscaled dot products.
void g4attend(const float *q,const float *k,const float *v,float *out,
              unsigned pos,unsigned width,unsigned kv) {
    unsigned head=cf_cuda_block(), tid=cf_cuda_thread(), lane=cf_cuda_lane();
    unsigned visible=pos+head/32+1, offset=(head%32)*(kv/width)/32*width;
    q+=head*width;
    k+=offset;
    v+=offset;
    float *s=SHARED_FLOATS(1024);
    for (unsigned t=tid/32;t<visible;t+=8) {
        float dot=0;
        for (unsigned j=lane;j<width;j+=32) dot+=q[j]*k[t*kv+j];
        dot=cf_cuda_warp_sum(dot);
        if (!lane) s[t]=dot;
    }
    cf_cuda_barrier();
    // Every warp reduces the same row, then owns a disjoint set of channels.
    float peak=-3.4e38f;
    for (unsigned t=lane;t<visible;t+=32) if (s[t]>peak) peak=s[t];
    peak=cf_cuda_warp_max(peak);
    cf_cuda_barrier();
    for (unsigned t=tid;t<visible;t+=256) s[t]=cf_cuda_exp2((s[t]-peak)*1.44269504f);
    cf_cuda_barrier();
    float mass=0;
    for (unsigned t=lane;t<visible;t+=32) mass+=s[t];
    mass=cf_cuda_warp_sum(mass);
    for (unsigned j=tid;j<width;j+=256) {
        float sum=0;
        for (unsigned t=0;t<visible;t++) sum+=s[t]*v[t*kv+j];
        out[head*width+j]=sum/mass;
    }
}
