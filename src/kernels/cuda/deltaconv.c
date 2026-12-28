#include "cf_cuda.h"
#include "replay.h"

// Each thread owns the three previous FP32 samples of one channel.
// Consume the mapped [8192,4] BF16 filter once per tile. The CUDA SiLU
// uses the same FP32 exp2 approximation as the other activation kernels.
void deltaconv(float *packed,const unsigned short *filter,float *history,
               unsigned n,float *steps,unsigned stride) {
    unsigned i=__cf_tid();
    const unsigned short *w=filter+4*i;
    float w0=cf_cuda_from_bf16(w[0]), w1=cf_cuda_from_bf16(w[1]);
    float w2=cf_cuda_from_bf16(w[2]), w3=cf_cuda_from_bf16(w[3]);
    float *p=history+3*i;
    float a=p[0], b=p[1], c=p[2];
    for (unsigned t=0; t<n; t++) {
        unsigned j=t*stride+i;
        float raw=packed[j];
        float v=a*w0+b*w1+c*w2+raw*w3;
        float y=v/(1.0f+cf_cuda_exp2(-1.44269504f*v));
        packed[j]=y;
        a=b;
        b=c;
        c=raw;
        if (steps && t) {
            float *step=steps+(t-1)*STEP_FLOATS;
            step[RAW_OFFSET+i]=raw;
            if (i>=2048 && i<4096) step[KEY_OFFSET+i-2048]=y;
        } else if (steps || t+1==n) {
            p[0]=a;
            p[1]=b;
            p[2]=c;
        }
    }
}
