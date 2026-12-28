#include "cf_cuda.h"

// One warp keeps a complete 128-channel key in registers while the
// consecutive queries are scored. Match cf_qscore's FP32 reduction tree.
#define DOT(HEAD, SUM) do { \
    const float *p=query+(HEAD)*128; \
    float v=0; \
    v+=p[0]*k0; v+=p[32]*k1; v+=p[64]*k2; v+=p[96]*k3; \
    SUM=cf_cuda_warp_sum(v); \
} while (0)

void qscoretile(const float *queries,const float *keys,float *scores,
                unsigned stride,const unsigned *limits,unsigned n,unsigned groups) {
    unsigned group=__cf_tid()/32;
    if (group>=groups) return;
    unsigned lane=cf_cuda_lane();
    const float *key=keys+group*128+lane;
    float k0=key[0], k1=key[32], k2=key[64], k3=key[96];
    for (unsigned r=0; r<n; r++) {
        if (group>=limits[r]) continue;
        const float *query=queries+r*512+lane;
        float a,b,c,d;
        DOT(0,a);
        DOT(1,b);
        DOT(2,c);
        DOT(3,d);
        if (!lane)
            scores[r*stride+group]=(a>0 ? a : 0)+(b>0 ? b : 0)+(c>0 ? c : 0)+(d>0 ? d : 0);
    }
}
