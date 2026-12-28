#include "scratch.h"
#include <math.h>

// One block per token. Match cf_energy on ARM64, including its eight
// independent sums and the order of the horizontal reduction.
#define SQUARE(I) { float v=s[i+(I)*8]; sum+=v*v; }
void draftnorm(const float *x,const float *scale,float *out) {
    unsigned row=cf_cuda_block(), lane=cf_cuda_thread();
    float *s=SHARED_FLOATS(2048+8);
    x+=row*2048;
    out+=row*2048;
    for (unsigned i=lane; i<2048; i+=256) s[i]=x[i];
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
        s[2048]=1.0/sqrt(((a+b)+(c+d))/2048.0f+1e-6);
    }
    cf_cuda_barrier();
    float inv=s[2048];
    for (unsigned i=lane; i<2048; i+=256) out[i]=s[i]*inv*scale[i];
}
