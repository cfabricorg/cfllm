#include "cf_cuda.h"

// One warp updates one value row of the Gated DeltaNet state.
// qkv contains 16 query, 16 key and 32 value heads with 128 channels.
void delta(const float *qkv, float *state, const float *decay, const float *beta, float *out,
           const float *previous, float *updates) {
    unsigned row=__cf_tid()/32;
    unsigned h=row/128;
    unsigned lane=cf_cuda_lane();
    unsigned base=(h/2)*128;
    float qq=0, kk=0, pred=0;
    for (unsigned i=lane; i<128; i+=32) {
        float q=qkv[base+i];
        float k=qkv[base+i+2048];
        qq+=q*q;
        kk+=k*k;
        pred+=previous[row*128+i]*k;
    }
    float ks=cf_cuda_rsqrt(cf_cuda_warp_sum(kk)+1e-6f);
    float qs=cf_cuda_rsqrt((cf_cuda_warp_sum(qq)+1e-6f)*128.0f);
    float update=(qkv[4096+row]-decay[h]*cf_cuda_warp_sum(pred)*ks)*beta[h]*ks;
    if (updates && !lane) updates[row]=update;
    float sum=0;
    for (unsigned i=lane; i<128; i+=32) {
        unsigned j=row*128+i;
        float v=previous[j]*decay[h]+update*qkv[base+i+2048];
        state[j]=v;
        sum+=v*qkv[base+i];
    }
    sum=cf_cuda_warp_sum(sum);
    if (!lane) out[row]=sum*qs;
}
