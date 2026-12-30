#include "cf_cuda.h"

// Pair four consecutive codes per lane. A warp consumes 64 columns in
// four MMA steps, with each lane reusing the same 16-column scale.
// Store a second tile for the rounding residual. This preserves most
// FP32 input precision at the cost of a second MMA per weight fragment.
void nvpack(const float *x,unsigned *out,unsigned cols,unsigned n,unsigned bf16) {
    unsigned id=__cf_tid(), t=id/128, i=id%128;
    unsigned lane=(i/2)%32;
#ifdef DIFF_INPUT
    unsigned tile=cf_cuda_block_y();
    unsigned row=tile*16+lane/4+(i%2)*8;
    unsigned col=t/4*64+(lane%4)*16+(t%4)*4+(i/64)*2;
    id+=tile*8*cols;
#else
    unsigned row=t/(cols/16)*16+lane/4+(i%2)*8;
    unsigned col=t%(cols/16)/4*64+(lane%4)*16+(t%4)*4+(i/64)*2;
#endif
    unsigned lo=id+((n+15)/16)*8*cols;
    if (row<n) {
        x+=row*cols+col;
        if (bf16) {
            unsigned high=cf_cuda_pack_bf16(x[0],x[1]);
            out[id]=high;
            out[lo]=cf_cuda_pack_bf16(x[0]-cf_cuda_from_bf16(high),x[1]-cf_cuda_from_bf16(high>>16));
        } else {
            unsigned high=cf_cuda_pack_f16(x[0],x[1]);
            out[id]=high;
            out[lo]=cf_cuda_pack_f16(x[0]-cf_cuda_from_f16(high),x[1]-cf_cuda_from_f16(high>>16));
        }
    } else {
        out[id]=0;
        out[lo]=0;
    }
}
