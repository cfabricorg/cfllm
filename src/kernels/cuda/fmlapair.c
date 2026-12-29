#include "cf_cuda.h"

// GLM has 20 heads over a single latent cache. A warp keeps the query,
// score and value sum for two heads, reading each key/value only once.
// Each warp emits two independent partials for fmerge.
void fmlapair(const float *q,const float *rotary,const unsigned short *cache,float *y,
             unsigned visible,float scale,unsigned parts) {
    unsigned lane=cf_cuda_lane(),warp=__cf_tid()/32,h=(warp%10)*2;
    unsigned part=warp/10;
    if (part>=parts) return;
    unsigned first=visible*part/parts,end=visible*(part+1)/parts;
    q+=h*512;
    y+=(h*parts+part)*514;
    float *second=y+514*parts;
    float peak=-1e30f,mass=0,bpeak=-1e30f,bmass=0;
#define CHANNELS(F) F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7) \
                    F(8) F(9) F(10) F(11) F(12) F(13) F(14) F(15)
#define DECLARE(i) float sum##i=0,bsum##i=0,val##i=0,query##i=q[i*32+lane],bquery##i=q[512+i*32+lane];
    CHANNELS(DECLARE)
    rotary+=h*256+192+lane;
    float r0=rotary[0],r1=rotary[32],br0=rotary[256],br1=rotary[288];
    for (unsigned t=first;t<end;t++) {
        const unsigned short *k=cache+(unsigned long)t*576;
        float z=0,bz=0;
        const unsigned long long *groups=(const unsigned long long *)k+lane;
#define LOAD_FOUR(i,j,k,l,n) { unsigned long long v=groups[32*n]; \
        val##i=cf_cuda_from_f16(v); val##j=cf_cuda_from_f16(v>>16); \
        val##k=cf_cuda_from_f16(v>>32); val##l=cf_cuda_from_f16(v>>48); \
        z+=query##i*val##i; z+=query##j*val##j; z+=query##k*val##k; z+=query##l*val##l; \
        bz+=bquery##i*val##i; bz+=bquery##j*val##j; bz+=bquery##k*val##k; bz+=bquery##l*val##l; }
        LOAD_FOUR(0,1,2,3,0) LOAD_FOUR(4,5,6,7,1)
        LOAD_FOUR(8,9,10,11,2) LOAD_FOUR(12,13,14,15,3)
        unsigned r=((const unsigned *)k)[256+lane];
        z+=r0*cf_cuda_from_f16(r);
        z+=r1*cf_cuda_from_f16(r>>16);
        bz+=br0*cf_cuda_from_f16(r);
        bz+=br1*cf_cuda_from_f16(r>>16);
        z=cf_cuda_warp_sum(z)*scale;
        bz=cf_cuda_warp_sum(bz)*scale;
        float high=z>peak ? z : peak;
        float old=cf_cuda_exp2((peak-high)*1.44269504f);
        float weight=cf_cuda_exp2((z-high)*1.44269504f);
        mass=mass*old+weight;
        peak=high;
        float bhigh=bz>bpeak ? bz : bpeak;
        float bold=cf_cuda_exp2((bpeak-bhigh)*1.44269504f);
        float bweight=cf_cuda_exp2((bz-bhigh)*1.44269504f);
        bmass=bmass*bold+bweight;
        bpeak=bhigh;
#define UPDATE(i) sum##i=sum##i*old+weight*val##i; bsum##i=bsum##i*bold+bweight*val##i;
        CHANNELS(UPDATE)
    }
    if (!lane) { y[512]=peak; y[513]=mass; second[512]=bpeak; second[513]=bmass; }
#define STORE(i) y[i*32+lane]=sum##i; second[i*32+lane]=bsum##i;
    CHANNELS(STORE)
}
