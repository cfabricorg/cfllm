#include "cf_cuda.h"

// One warp per row. Read 4 aligned BF16 pairs per lane for each 256 columns.
// Independent FP32 accumulators let memory reads overlap arithmetic.
void bf16(const unsigned *w, const float *x, float *y, unsigned rows, unsigned cols) {
    unsigned lane=cf_cuda_lane();
    unsigned row=__cf_tid()/32;
    if (row>=rows) return;
    float a=0, b=0, c=0, d=0, e=0, f=0, g=0, h=0;
    unsigned base=row*(cols/2);
    for (unsigned j=lane; j<cols/2; j+=128) {
        unsigned lo=w[base+j];
        unsigned hi=w[base+j+32];
        unsigned u=w[base+j+64];
        unsigned v=w[base+j+96];
        a+=cf_cuda_from_bf16(lo&65535)*x[2*j];
        b+=cf_cuda_from_bf16(lo>>16)*x[2*j+1];
        c+=cf_cuda_from_bf16(hi&65535)*x[2*j+64];
        d+=cf_cuda_from_bf16(hi>>16)*x[2*j+65];
        e+=cf_cuda_from_bf16(u&65535)*x[2*j+128];
        f+=cf_cuda_from_bf16(u>>16)*x[2*j+129];
        g+=cf_cuda_from_bf16(v&65535)*x[2*j+192];
        h+=cf_cuda_from_bf16(v>>16)*x[2*j+193];
    }
    float sum=cf_cuda_warp_sum(((a+b)+(c+d))+((e+f)+(g+h)));
    if (!lane) y[row]=sum;
}
