#include "cf_cuda.h"

// A single lane owns selection so first-index ties, probability summation
// and bias-only selection have the same ordering as the CPU reference.
void froute(float *scores,const float *bias,int *ids,float *prob,unsigned n,unsigned count) {
    if (__cf_tid()) return;
    float high=scores[0];
    for (unsigned j=1;j<n;j++) if (scores[j]>high) high=scores[j];
    for (unsigned j=0;j<n;j++) {
        float z=scores[j];
        scores[j]=bias ? 1/(1+cf_cuda_exp2(-1.44269504f*z)) : cf_cuda_exp2((z-high)*1.44269504f);
    }
    float sum=0;
    for (unsigned i=0;i<count;i++) {
        int best=-1;
        float top=0;
        for (unsigned j=0;j<n;j++) {
            if (scores[j]<0) continue;
            float v=scores[j]+(bias ? bias[j] : 0);
            if (best<0 || v>top) { best=j; top=v; }
        }
        ids[i]=best;
        prob[i]=scores[best];
        scores[best]=-1;
        sum+=prob[i];
    }
    for (unsigned i=0;i<count;i++) prob[i]=prob[i]/sum*(bias ? 1.8f : 1);
}
