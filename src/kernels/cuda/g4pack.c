#include "cf_cuda.h"

// Pack A once for all output rows. Each 16x16 tile has four planes
// of 32 half pairs in the exact order consumed by mma.m16n8k16.
void g4pack(const float *x,unsigned *out,unsigned cols,unsigned n) {
    unsigned id=__cf_tid(), t=id/128, i=id%128;
    unsigned row=t/(cols/16)*16+(i/4)%16;
    unsigned col=t%(cols/16)*16+(i/64)*8+2*(i%4);
    x+=row*cols+col;
    out[id]=row<n ? cf_cuda_pack_f16(x[0],x[1]) : 0;
}
