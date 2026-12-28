#include "cf_cuda.h"

// One warp per output column. Each lane loads eight weights once for
// four contiguous activation rows. Preserve the scalar decode reduction tree.
#define ACCUM(A,B,C,D,E,F,G,H) \
    A+=w0*x[col]; B+=w1*x[col+1]; C+=w2*x[col+64]; D+=w3*x[col+65]; \
    E+=w4*x[col+128]; F+=w5*x[col+129]; G+=w6*x[col+192]; H+=w7*x[col+193]
#define REDUCE(A,B,C,D,E,F,G,H) cf_cuda_warp_sum(((A+B)+(C+D))+((E+F)+(G+H)))

void prefill(const unsigned *w, const float *x, float *y, unsigned rows, unsigned cols) {
    unsigned lane=cf_cuda_lane();
    unsigned row=__cf_tid()/32;
    if (row>=rows) return;
    float a0=0,b0=0,c0=0,d0=0,e0=0,f0=0,g0=0,h0=0;
    float a1=0,b1=0,c1=0,d1=0,e1=0,f1=0,g1=0,h1=0;
    float a2=0,b2=0,c2=0,d2=0,e2=0,f2=0,g2=0,h2=0;
    float a3=0,b3=0,c3=0,d3=0,e3=0,f3=0,g3=0,h3=0;
    unsigned base=row*(cols/2);
    for (unsigned j=lane; j<cols/2; j+=128) {
        unsigned lo=w[base+j], hi=w[base+j+32];
        unsigned u=w[base+j+64], v=w[base+j+96];
        float w0=cf_cuda_from_bf16(lo&65535), w1=cf_cuda_from_bf16(lo>>16);
        float w2=cf_cuda_from_bf16(hi&65535), w3=cf_cuda_from_bf16(hi>>16);
        float w4=cf_cuda_from_bf16(u&65535), w5=cf_cuda_from_bf16(u>>16);
        float w6=cf_cuda_from_bf16(v&65535), w7=cf_cuda_from_bf16(v>>16);
        unsigned col=2*j;
        ACCUM(a0,b0,c0,d0,e0,f0,g0,h0);
        col+=cols;
        ACCUM(a1,b1,c1,d1,e1,f1,g1,h1);
        col+=cols;
        ACCUM(a2,b2,c2,d2,e2,f2,g2,h2);
        col+=cols;
        ACCUM(a3,b3,c3,d3,e3,f3,g3,h3);
    }
    float r0=REDUCE(a0,b0,c0,d0,e0,f0,g0,h0);
    float r1=REDUCE(a1,b1,c1,d1,e1,f1,g1,h1);
    float r2=REDUCE(a2,b2,c2,d2,e2,f2,g2,h2);
    float r3=REDUCE(a3,b3,c3,d3,e3,f3,g3,h3);
    if (!lane) {
        y[row]=r0;
        y[row+rows]=r1;
        y[row+rows*2]=r2;
        y[row+rows*3]=r3;
    }
}
