#include "cf_cuda.h"
#define QSCORE_HALF_WARP
#include "qscore.h"

// Match CFabric's ARM64 cf_qscore for the shorter sparse prefixes.
// Each half warp owns two heads. The sixteen lanes correspond to four
// NEON accumulators, combined left to right and then twice with FADDP.
#define REDUCE(V,SUM) do { \
    float s=V+cf_cuda_shuffle_xor(V,4); \
    s+=cf_cuda_shuffle_xor(V,8); \
    s+=cf_cuda_shuffle_xor(V,12); \
    s+=cf_cuda_shuffle_xor(s,1); \
    s+=cf_cuda_shuffle_xor(s,2); \
    SUM=s>0 ? s : 0; \
} while (0)
#define STORE(I) do { \
    float c=cf_cuda_shuffle_xor(a##I,16), d=cf_cuda_shuffle_xor(b##I,16); \
    if (!lane && g##I<end) scores[r*stride+g##I]=a##I+b##I+c+d; \
} while (0)

void qscore16(const float *queries,const float *keys,float *scores,
              unsigned stride,const unsigned *limits,unsigned n,unsigned groups) {
    unsigned group=__cf_tid()/32*4;
    unsigned lane=cf_cuda_lane();
    unsigned start=cf_cuda_block()*(cf_cuda_block_size()/32)*4;
    LOAD_KEY(0); LOAD_KEY(1); LOAD_KEY(2); LOAD_KEY(3);
    for (unsigned r=0; r<n; r++) {
        unsigned end=limits[r];
        if (start>=end) continue;
        const float *query=queries+r*512+(lane/16)*256+lane%16;
        float a0,b0,a1,b1,a2,b2,a3,b3;
        DOT(0,a0,a1,a2,a3);
        DOT(1,b0,b1,b2,b3);
        STORE(0); STORE(1); STORE(2); STORE(3);
    }
}
