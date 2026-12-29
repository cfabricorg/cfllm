#include "cf_cuda.h"

// A full warp owns a head or one contiguous span of a head. For
// latent attention the 512 keys are also values, with 64 extra rotary keys.
void fattend(const float *q,const float *rotary,const unsigned short *cache,float *y,
             unsigned visible,unsigned heads,unsigned kv,unsigned d,unsigned step,float scale,
             unsigned parts) {
#ifdef FLASH_MLA
    // Twenty queries share the same 576 half-precision values. Schedule them together
    // on each span so adjacent warps reuse its cache lines.
    unsigned lane=cf_cuda_lane(),warp=__cf_tid()/32,h=warp%20;
    unsigned part=warp/20;
    if (part>=parts) return;
    unsigned first=visible*part/parts,end=visible*(part+1)/parts;
    d=512; step=512;
    q+=h*512;
    y+=parts==1 ? h*512 : (h*parts+part)*514;
    unsigned stride=576;
#else
    unsigned lane=cf_cuda_lane(),warp=__cf_tid()/32,h=warp/parts;
    if (h>=heads) return;
    unsigned stride=rotary ? 576 : 2*kv*d;
    q+=h*step;
    unsigned part=warp%parts;
    unsigned first=visible*part/parts,end=visible*(part+1)/parts;
    y+=parts==1 ? h*d : warp*(d+2);
    if (!rotary) cache+=h/(heads/kv)*d;
#endif
    float peak=-1e30f,mass=0;
    // Constant indices keep the 16 accumulators and values in registers.
    // The width guards are uniform across the entire launch.
#define CHANNELS(F) F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7) \
                    F(8) F(9) F(10) F(11) F(12) F(13) F(14) F(15)
#define DECLARE(i) float sum##i=0,val##i=0;
    CHANNELS(DECLARE)
#ifdef FLASH_MLA
#define QUERY(i) float query##i=q[i*32+lane];
    CHANNELS(QUERY)
    float r0=rotary[h*256+192+lane],r1=rotary[h*256+224+lane];
#endif
    for (unsigned t=first;t<end;t++) {
        const unsigned short *k=cache+(unsigned long)t*stride;
        float z=0;
#ifdef FLASH_MLA
        // fstore lays each lane's next four channels side by side.
        // Keep the original accumulation order and 16 FP32 registers.
        const unsigned long long *groups=(const unsigned long long *)k+lane;
#define LOAD_FOUR(i,j,k,l,n) { unsigned long long v=groups[32*n]; \
        val##i=cf_cuda_from_f16(v); val##j=cf_cuda_from_f16(v>>16); \
        val##k=cf_cuda_from_f16(v>>32); val##l=cf_cuda_from_f16(v>>48); \
        z+=query##i*val##i; z+=query##j*val##j; z+=query##k*val##k; z+=query##l*val##l; }
        LOAD_FOUR(0,1,2,3,0) LOAD_FOUR(4,5,6,7,1)
        LOAD_FOUR(8,9,10,11,2) LOAD_FOUR(12,13,14,15,3)
        unsigned r=((const unsigned *)k)[256+lane];
        z+=r0*cf_cuda_from_f16(r);
        z+=r1*cf_cuda_from_f16(r>>16);
#else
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
#endif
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
