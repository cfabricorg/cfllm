#include "cf_cuda.h"

// One warp computes one output. Stage 1 evaluates all eight gate and up
// projections. Stage 2 applies SiLU(gate)*up and projects each expert down.
void experts(const unsigned char **weights, const unsigned char **scales,
             const float *factors, const float *fp4, const float *fp8,
             const float *x, float *out, unsigned down) {
    unsigned lane=cf_cuda_lane();
    unsigned idx=__cf_tid()/32;
    unsigned rows=down ? 2048 : 512;
    unsigned cols=down ? 512 : 2048;
    unsigned matrix=idx/rows;
    unsigned row=idx%rows;
    const unsigned char *w=weights[matrix];
    const unsigned char *s=scales[matrix];
    float sum=0;
    for (unsigned j=lane; j<cols/2; j+=32) {
        unsigned b=w[row*(cols/2)+j];
        float scale=fp8[s[row*(cols/16)+j/8]];
        unsigned col=2*j;
        float a=x[col];
        float c=x[col+1];
        if (down) {
            unsigned base=matrix*1024+col;
            float g0=x[base];
            float g1=x[base+1];
            a=g0*x[base+512]/(1.0f+cf_cuda_exp2(-1.44269504f*g0));
            c=g1*x[base+513]/(1.0f+cf_cuda_exp2(-1.44269504f*g1));
        }
        sum+=scale*(fp4[b&15]*a+fp4[b>>4]*c);
    }
    sum=cf_cuda_warp_sum(sum);
    if (!lane) out[idx]=sum*factors[matrix];
}
