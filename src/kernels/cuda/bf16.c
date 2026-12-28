#include "cf_cuda.h"

// One warp per output row. Every lane reads adjacent BF16 weights.
void bf16(const unsigned short *w, const float *x, float *y, unsigned rows, unsigned cols) {
    unsigned lane=cf_cuda_lane();
    unsigned row=__cf_tid()/32;
    if (row>=rows) return;
    float sum=0;
    for (unsigned j=lane; j<cols; j+=32)
        sum+=cf_cuda_from_bf16(w[row*cols+j])*x[j];
    sum=cf_cuda_warp_sum(sum);
    if (!lane) y[row]=sum;
}
