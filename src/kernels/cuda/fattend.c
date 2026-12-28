#include "cf_cuda.h"

// A full warp owns a head and scans the visible FP16 cache once. For
// latent attention the 512 keys are also values, with 64 extra rotary keys.
void fattend(const float *q,const float *rotary,const unsigned short *cache,float *y,
             unsigned visible,unsigned heads,unsigned kv,unsigned d,unsigned step,float scale) {
    unsigned lane=cf_cuda_lane(),h=__cf_tid()/32;
    if (h>=heads) return;
    unsigned stride=rotary ? 576 : 2*kv*d;
    q+=h*step;
    y+=h*d;
    if (!rotary) cache+=h/(heads/kv)*d;
    float peak=-1e30f,mass=0;
    float sums[16],values[16];
    for (unsigned i=0;i<d/32;i++) sums[i]=0;
    for (unsigned t=0;t<visible;t++) {
        const unsigned short *k=cache+(unsigned long)t*stride;
        float z=0;
        for (unsigned i=0;i<d/32;i++) {
            unsigned j=i*32+lane;
            float key=cf_cuda_from_f16(k[j]);
            z+=q[j]*key;
            values[i]=rotary ? key : cf_cuda_from_f16(k[kv*d+j]);
        }
        if (rotary) {
            z+=rotary[h*256+192+lane]*cf_cuda_from_f16(k[512+lane]);
            z+=rotary[h*256+224+lane]*cf_cuda_from_f16(k[544+lane]);
        }
        z=cf_cuda_warp_sum(z)*scale;
        float high=z>peak ? z : peak;
        float old=cf_cuda_exp2((peak-high)*1.44269504f);
        float weight=cf_cuda_exp2((z-high)*1.44269504f);
        mass=mass*old+weight;
        peak=high;
        for (unsigned i=0;i<d/32;i++) sums[i]=sums[i]*old+weight*values[i];
    }
    for (unsigned i=0;i<d/32;i++) {
        unsigned j=i*32+lane;
        float v=sums[i]/mass;
        if (step>d) v/=1+cf_cuda_exp2(-1.44269504f*q[d+j]);
        y[j]=v;
    }
}
