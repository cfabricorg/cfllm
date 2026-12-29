#include "cf_cuda.h"

void frope(float *x,const float *angles,unsigned half,unsigned count,unsigned step,unsigned adjacent,unsigned per_token) {
    unsigned i=__cf_tid(),j=i%half;
    if (i>=count*half) return;
    x+=i/half*step;
    if (per_token) angles+=i/(half*per_token)*(2*half);
    unsigned a=adjacent ? j*2 : j,b=a+(adjacent ? 1 : half);
    float u=x[a],v=x[b],c=angles[j],s=angles[half+j];
    x[a]=u*c-v*s;
    x[b]=u*s+v*c;
}
