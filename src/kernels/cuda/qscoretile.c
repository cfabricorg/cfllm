#include "cf_cuda.h"
#include "qscore.h"

// Use all 32 lanes for each head, matching cf_qscore's FP32 tree.
#define REDUCE(V,SUM) SUM=cf_cuda_warp_sum(V)
#define POS(X) ((X)>0 ? (X) : 0)
#define STORE(I) do { \
    if (!lane && g##I<end) \
        scores[r*stride+g##I]=POS(a##I)+POS(b##I)+POS(c##I)+POS(d##I); \
} while (0)

void qscoretile(const float *queries,const float *keys,float *scores,
                unsigned stride,const unsigned *limits,unsigned n,unsigned groups) {
    unsigned group=__cf_tid()/32*4;
    unsigned lane=cf_cuda_lane();
    unsigned start=cf_cuda_block()*(cf_cuda_block_size()/32)*4;
    LOAD_KEY(0); LOAD_KEY(1); LOAD_KEY(2); LOAD_KEY(3);
    for (unsigned r=0; r<n; r++) {
        unsigned end=limits[r];
        if (start>=end) continue;
        const float *query=queries+r*512+lane;
        float a0,b0,c0,d0,a1,b1,c1,d1,a2,b2,c2,d2,a3,b3,c3,d3;
        DOT(0,a0,a1,a2,a3);
        DOT(1,b0,b1,b2,b3);
        DOT(2,c0,c1,c2,c3);
        DOT(3,d0,d1,d2,d3);
        STORE(0); STORE(1); STORE(2); STORE(3);
    }
}
