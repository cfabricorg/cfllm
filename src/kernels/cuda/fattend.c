#include "cf_cuda.h"

// A full warp owns a head or one contiguous span of a head. For
// latent attention the 512 keys are also values, with 64 extra rotary keys.
void fattend(const float *q,const float *rotary,const unsigned short *cache,float *y,
             unsigned visible,unsigned heads,unsigned kv,unsigned d,unsigned step,float scale,
             unsigned parts) {
    unsigned lane=cf_cuda_lane(),warp=__cf_tid()/32,h=warp/parts;
    if (h>=heads) return;
    unsigned stride=rotary ? 576 : 2*kv*d;
    q+=h*step;
    unsigned part=warp%parts;
    unsigned first=visible*part/parts,end=visible*(part+1)/parts;
    y+=parts==1 ? h*d : warp*(d+2);
    if (!rotary) cache+=h/(heads/kv)*d;
    float peak=-1e30f,mass=0;
    // Constant indices keep the 16 accumulators and values in registers.
    // The width guards are uniform across the entire launch.
#define CHANNELS(F) F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7) \
                    F(8) F(9) F(10) F(11) F(12) F(13) F(14) F(15)
#define DECLARE(i) float sum##i=0,val##i=0;
    CHANNELS(DECLARE)
    for (unsigned t=first;t<end;t++) {
        const unsigned short *k=cache+(unsigned long)t*stride;
        float z=0;
#define KEY(i) if (d>i*32) { \
            unsigned j=i*32+lane; \
            float key=cf_cuda_from_f16(k[j]); \
            z+=q[j]*key; \
            val##i=rotary ? key : cf_cuda_from_f16(k[kv*d+j]); \
        }
        CHANNELS(KEY)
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
#define UPDATE(i) if (d>i*32) sum##i=sum##i*old+weight*val##i;
        CHANNELS(UPDATE)
    }
    if (parts>1 && !lane) { y[d]=peak; y[d+1]=mass; }
#define STORE(i) if (d>i*32) { \
        unsigned j=i*32+lane; \
        float v=sum##i; \
        if (parts==1) { \
            v/=mass; \
            if (step>d) v/=1+cf_cuda_exp2(-1.44269504f*q[d+j]); \
        } \
        y[j]=v; \
    }
    CHANNELS(STORE)
}
