#include "scratch.h"

// One block per token. All output rows share its absmax and signed A8
// vector. Adding 1.5 * 2^23 rounds to nearest even in this range.
void fquant(const float *x,signed char *q,float *scales,unsigned cols) {
    unsigned lane=cf_cuda_thread(),row=cf_cuda_block();
    float *tmp=SHARED_FLOATS(8);
    x+=row*cols;
    q+=row*cols;
    float peak=1e-5f;
    for (unsigned j=lane;j<cols;j+=256) {
        float a=x[j];
        if (a<0) a=-a;
        if (a>peak) peak=a;
    }
    peak=cf_cuda_warp_max(peak);
    if (!(lane%32)) tmp[lane/32]=peak;
    cf_cuda_barrier();
    peak=cf_cuda_warp_max(tmp[lane%8]);
    float factor=127.f/peak;
    if (!lane) scales[row]=1.f/factor;
    for (unsigned j=lane;j<cols;j+=256) {
        float v=x[j]*factor;
        q[j]=(int)((v+12582912.f)-12582912.f);
    }
}
