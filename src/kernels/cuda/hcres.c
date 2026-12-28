#include "scratch.h"
#include <math.h>

// One block updates one of the four 2048-channel residual streams.
// Keep the ARM64 eight-lane accumulation and pairwise reduction order.
#define SQUARE(I) { float v=s[i+(I)*8]; sum+=v*v; }
void hcres(float *x,const float *block,const float *scales,
           const unsigned short *norm,float *normalized) {
    unsigned row=cf_cuda_block();
    unsigned lane=cf_cuda_thread();
    float *s=SHARED_FLOATS(2048+8);
    float scale=scales[row];
    block+=(row/4)*2048;
    norm+=(row%4)*2048;
    x+=row*2048;
    normalized+=row*2048;
    for (unsigned i=lane; i<2048; i+=256) {
        float v=x[i]+scale*block[i];
        x[i]=v;
        s[i]=v;
    }
    cf_cuda_barrier();
    if (lane<8) {
        float sum=0;
        for (unsigned i=lane; i<2048; i+=128) {
            SQUARE(0); SQUARE(1); SQUARE(2); SQUARE(3);
            SQUARE(4); SQUARE(5); SQUARE(6); SQUARE(7);
            SQUARE(8); SQUARE(9); SQUARE(10); SQUARE(11);
            SQUARE(12); SQUARE(13); SQUARE(14); SQUARE(15);
        }
        s[2048+lane]=sum;
    }
    cf_cuda_barrier();
    if (!lane) {
        float a=s[2048]+s[2052], b=s[2049]+s[2053];
        float c=s[2050]+s[2054], d=s[2051]+s[2055];
        s[2048]=1.0f/sqrtf(((a+b)+(c+d))/2048.0f+1e-6f);
    }
    cf_cuda_barrier();
    float inv=s[2048];
    for (unsigned i=lane; i<2048; i+=256) {
        float z=s[i]*inv;
        normalized[i]=z+z*cf_cuda_from_bf16(norm[i]);
    }
}
