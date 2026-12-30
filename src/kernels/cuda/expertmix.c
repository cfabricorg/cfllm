#include "cf_cuda.h"

// One channel per thread. Preserve router rank order and FP32 accumulation.
// The last term belongs to the always-active shared expert.
void expertmix(const float *rows,const float *weights,
               const float *gate,float *out,const unsigned *widths) {
    unsigned i=__cf_tid();
    unsigned t=i/2048;
    const float *p=rows+t*16384+i%2048;
    unsigned keep=(widths[t/8]>>((t%8)*4))&15;
    float sum=0;
    for (unsigned j=0; j<keep; j++) sum+=weights[t*8+j]*p[j*2048];
    out[i]=sum+gate[t]*out[i];
}
