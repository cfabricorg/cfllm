#include "cf_cuda.h"

void gate(float *out,const float *z,const float *norm,unsigned stride) {
    unsigned head=__cf_tid()/32;
    unsigned lane=cf_cuda_lane();
    float ss=0;
    for (unsigned i=lane; i<128; i+=32) {
        float x=out[head*128+i];
        ss+=x*x;
    }
    float scale=cf_cuda_rsqrt(cf_cuda_warp_sum(ss)/128.0f+1e-6f);
    for (unsigned i=lane; i<128; i+=32) {
        unsigned j=head*128+i;
        out[j]=out[j]*scale*norm[i]/(1.0f+cf_cuda_exp2(-1.44269504f*z[(head/32)*stride+j%4096]));
    }
}
