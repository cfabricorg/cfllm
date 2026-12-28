#include "cf_cuda.h"

// One thread per channel and token. Both taps read the unfiltered
// input, so the destination must be separate. Groups of 16 channels
// share the two deltas. The output filter adds directly to the residual.
void draftconv(const float *x,const float *base,const float *coeff,float *out,unsigned add) {
    unsigned i=__cf_tid();
    unsigned j=i%2048;
    unsigned k=i/2048*512+j/16;
    float v=(base[j]+coeff[k])*x[i];
    if (i>=2048) v+=(base[2048+j]+coeff[128+k])*x[i-2048];
    if (add) v=out[i]+v;
    out[i]=v;
}
