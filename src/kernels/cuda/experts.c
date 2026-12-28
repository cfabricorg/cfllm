#include "cf_cuda.h"

// One warp computes one activation. Gate and up reuse the same four inputs.
// Down reads the 512 activated values once per output row.
void experts(const unsigned short **weights, const unsigned char **scales,
             const float *factors, const float *fp4, const float *fp8,
             const float *x, float *out, unsigned down) {
    unsigned lane=cf_cuda_lane();
    unsigned idx=__cf_tid()/32;
    unsigned rows=down ? 2048 : 512;
    unsigned cols=down ? 512 : 2048;
    unsigned expert=idx/rows;
    unsigned m=down ? expert : expert*2;
    unsigned base=(idx%rows)*(cols/4);
    unsigned offset=down ? expert*512 : (expert/8)*2048;
    float a=0, b=0;
    for (unsigned j=lane; j<cols/4; j+=32) {
        unsigned p=base+j;
        unsigned col=offset+4*j;
        float x0=x[col], x1=x[col+1], x2=x[col+2], x3=x[col+3];
        unsigned u=weights[m][p];
        float s=fp8[scales[m][p/4]];
        a+=s*((fp4[u&15]*x0+fp4[(u>>4)&15]*x1)+(fp4[(u>>8)&15]*x2+fp4[u>>12]*x3));
        if (!down) {
            unsigned v=weights[m+1][p];
            float t=fp8[scales[m+1][p/4]];
            b+=t*((fp4[v&15]*x0+fp4[(v>>4)&15]*x1)+(fp4[(v>>8)&15]*x2+fp4[v>>12]*x3));
        }
    }
    a=cf_cuda_warp_sum(a)*factors[m];
    if (!down) {
        b=cf_cuda_warp_sum(b)*factors[m+1];
        a=a*b/(1.0f+cf_cuda_exp2(-1.44269504f*a));
    }
    if (!lane) out[idx]=a;
}
