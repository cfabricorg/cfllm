#include "cf_cuda.h"

// Match CFabric's ARM64 cf_qscore for the shorter sparse prefixes.
// Each half warp owns two heads. The sixteen lanes correspond to four
// NEON accumulators, combined left to right and then twice with FADDP.
#define DOT(HEAD, SUM) do { \
    const float *p=query+(HEAD)*128; \
    float v=0; \
    v+=p[0]*k0; v+=p[16]*k1; v+=p[32]*k2; v+=p[48]*k3; \
    v+=p[64]*k4; v+=p[80]*k5; v+=p[96]*k6; v+=p[112]*k7; \
    float s=v+cf_cuda_shuffle_xor(v,4); \
    s+=cf_cuda_shuffle_xor(v,8); \
    s+=cf_cuda_shuffle_xor(v,12); \
    s+=cf_cuda_shuffle_xor(s,1); \
    s+=cf_cuda_shuffle_xor(s,2); \
    SUM=s>0 ? s : 0; \
} while (0)

void qscore16(const float *queries,const float *keys,float *scores,
              unsigned stride,const unsigned *limits,unsigned n,unsigned groups) {
    unsigned group=__cf_tid()/32;
    if (group>=groups) return;
    unsigned lane=cf_cuda_lane();
    const float *key=keys+group*128+lane%16;
    float k0=key[0], k1=key[16], k2=key[32], k3=key[48];
    float k4=key[64], k5=key[80], k6=key[96], k7=key[112];
    for (unsigned r=0; r<n; r++) {
        if (group>=limits[r]) continue;
        const float *query=queries+r*512+(lane/16)*256+lane%16;
        float a,b;
        DOT(0,a);
        DOT(1,b);
        float c=cf_cuda_shuffle_xor(a,16);
        float d=cf_cuda_shuffle_xor(b,16);
        if (!lane) scores[r*stride+group]=a+b+c+d;
    }
}
