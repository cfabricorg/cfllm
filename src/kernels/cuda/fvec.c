#include "cf_cuda.h"

// Independent pointwise operations on contiguous FP32 rows.
void fvec(float *x,const float *y,unsigned width,unsigned op,const float *prob,unsigned count,unsigned shared) {
    unsigned i=__cf_tid();
    if (i>=width) return;
    // Replicate one activation row per selected expert before the
    // grouped gate and up projections. "shared" holds the input width.
    if (op==4) x[i]=y[i/(count*shared)*shared+i%shared];
    else if (op==5) {
        float a=x[i];
        x[i]=a>0 ? (a*a)*y[i] : 0;
    } else if (op==3) x[i]=y[i];
    else if (!op) x[i]+=y[i];
    else if (op==1) {
        float a=x[i];
        x[i]=a/(1+cf_cuda_exp2(-1.44269504f*a))*y[i];
    } else {
        float sum=0;
        for (unsigned k=0;k<count;k++) sum+=prob[k]*y[k*width+i];
        x[i]=sum+(shared ? x[i] : 0);
    }
}
