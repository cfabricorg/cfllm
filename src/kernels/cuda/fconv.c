#include "cf_cuda.h"

// Three FP32 samples per channel. A new sequence never reads old state.
void fconv(float *x,const float *w,const float *history,unsigned pos,unsigned channels,float *next) {
    unsigned i=__cf_tid();
    if (i>=channels) return;
    const float *p=history+3*i;
    float a=pos ? p[0] : 0,b=pos ? p[1] : 0,c=pos ? p[2] : 0,d=x[i];
    w+=4*i;
    float y=a*w[0]+b*w[1]+c*w[2]+d*w[3];
    next+=3*i;
    next[0]=b; next[1]=c; next[2]=d;
    x[i]=y/(1+cf_cuda_exp2(-1.44269504f*y));
}
