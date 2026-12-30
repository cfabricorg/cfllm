#include "cf_cuda.h"

// Three causal taps from the clean ring and up to three lookahead taps.
// The draft never writes to the convolution history.
void bdconv(const float *raw,const float *history,const float *w,float *out,unsigned n) {
    unsigned i=__cf_tid(), c=i%8192, t=i/8192;
    float x=raw[i]*w[c+24576];
    for (unsigned k=1;k<=3;k++) {
        float a=t>=k ? raw[i-k*8192] : history[3*c+3+t-k];
        x+=a*w[c+(3-k)*8192];
        if (t+k<n) x+=raw[i+k*8192]*w[c+(3+k)*8192];
    }
    out[i]=x/(1.0f+cf_cuda_exp2(-1.44269504f*x));
}
