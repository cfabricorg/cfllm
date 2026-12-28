#include "cf_cuda.h"
#include "replay.h"

// One warp owns a value row. Each lane keeps four matrix entries live for
// the whole tile. Retain the single-step accumulation order for replay.
void delta(const float *packed, float *state, const float *decay, const float *beta,
           float *out, unsigned count, float *steps,unsigned stride) {
    unsigned row=__cf_tid()/32;
    unsigned h=row/128;
    unsigned lane=cf_cuda_lane();
    float *s=state+row*128+lane;
    float a=s[0], b=s[32], c=s[64], d=s[96];
    for (unsigned t=0; t<count; t++) {
        const float *qkv=packed+t*stride;
        const float *q=qkv+(h/2)*128+lane;
        const float *k=q+2048;
        float q0=q[0], q1=q[32], q2=q[64], q3=q[96];
        float k0=k[0], k1=k[32], k2=k[64], k3=k[96];
        float qq=q0*q0+q1*q1+q2*q2+q3*q3;
        float kk=k0*k0+k1*k1+k2*k2+k3*k3;
        float pred=a*k0+b*k1+c*k2+d*k3;
        float ks=cf_cuda_rsqrt(cf_cuda_warp_sum(kk)+1e-6f);
        float qs=cf_cuda_rsqrt((cf_cuda_warp_sum(qq)+1e-6f)*128.0f);
        float r=decay[t*32+h];
        float update=(qkv[4096+row]-r*cf_cuda_warp_sum(pred)*ks)*beta[t*32+h]*ks;
        a=a*r+update*k0;
        b=b*r+update*k1;
        c=c*r+update*k2;
        d=d*r+update*k3;
        float sum=cf_cuda_warp_sum(a*q0+b*q1+c*q2+d*q3);
        if (!lane) {
            out[t*4096+row]=sum*qs;
            if (steps && t) {
                float *step=steps+(t-1)*STEP_FLOATS;
                step[UPDATE_OFFSET+row]=update;
                // The first value row of each head records its shared decay.
                if (row%128==0) step[DECAY_OFFSET+h]=r;
            }
        }
        // Verification commits the anchor. Subsequent rows are speculative.
        if (steps ? !t : t+1==count) {
            s[0]=a;
            s[32]=b;
            s[64]=c;
            s[96]=d;
        }
    }
}
