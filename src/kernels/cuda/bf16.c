#include "cf_cuda.h"
#include "projection.h"

// One warp per row. Read 4 aligned BF16 pairs per lane for each 256 columns.
// Independent FP32 accumulators let memory reads overlap arithmetic.
void bf16(const unsigned *w, const float *x, float *y, unsigned rows, unsigned cols) {
    unsigned lane=cf_cuda_lane();
    unsigned row=__cf_tid()/32;
    if (row>=rows) return;
    SELECT_PROJECTION();
    float a=0, b=0, c=0, d=0, e=0, f=0, g=0, h=0;
    w+=row*(cols/2);
    for (unsigned j=lane; j<cols/2; j+=128) {
        const unsigned *q=w+j;
        const float *p=x+2*j;
        unsigned lo=q[0], hi=q[32];
        unsigned u=q[64], v=q[96];
        a+=cf_cuda_from_bf16(lo&65535)*p[0];
        b+=cf_cuda_from_bf16(lo>>16)*p[1];
        c+=cf_cuda_from_bf16(hi&65535)*p[64];
        d+=cf_cuda_from_bf16(hi>>16)*p[65];
        e+=cf_cuda_from_bf16(u&65535)*p[128];
        f+=cf_cuda_from_bf16(u>>16)*p[129];
        g+=cf_cuda_from_bf16(v&65535)*p[192];
        h+=cf_cuda_from_bf16(v>>16)*p[193];
    }
    float sum=cf_cuda_warp_sum(((a+b)+(c+d))+((e+f)+(g+h)));
    if (!lane) y[row]=sum;
}
