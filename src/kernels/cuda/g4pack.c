#include "cf_cuda.h"

// Each 16x16 A tile has two 16x8 halves. Put each lane's two half
// pairs (eight rows apart) together for one aligned load per half.
void g4pack(const float *x,unsigned *out,unsigned cols,unsigned n) {
    unsigned id=__cf_tid(), t=id/128, i=id%128;
    unsigned lane=(i/2)%32;
    unsigned row=t/(cols/16)*16+lane/4+(i%2)*8;
    unsigned col=t%(cols/16)*16+(i/64)*8+2*(lane%4);
    if (row<n) {
        x+=row*cols+col;
        out[id]=cf_cuda_pack_f16(x[0],x[1]);
    } else out[id]=0;
}
