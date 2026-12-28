#include "cf_cuda.h"

// One thread owns one output channel. The upstream projection writes four
// contiguous heads per token. Keep the four-term FP32 accumulation order.
void hcmix(const float *x,const float *gates,float *out) {
    unsigned i=__cf_tid();
    unsigned base=(i/2048)*8192+i%2048;
    float sum=0;
    for (unsigned j=0; j<8192; j+=2048)
        sum+=x[base+j]/(1.0f+cf_cuda_exp2(-1.44269504f*gates[base+j]));
    out[i]=sum*0.25f;
}
