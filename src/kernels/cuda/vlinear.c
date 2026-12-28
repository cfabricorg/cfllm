#include "cf_cuda.h"

// One m16n8 tile per warp, processing eight patches and 16 output
// channels. The projector directory guarantees complete tiles.
void vlinear(const unsigned *weight,const float *x,float *y,const float *bias,
             unsigned rows,unsigned cols) {
    unsigned lane=cf_cuda_lane(),warp=__cf_tid()/32;
    unsigned row=(warp%(rows/16))*16+lane/4,patch=warp/(rows/16)*8;
    const unsigned *a=weight+row*(cols/2)+lane%4;
    x+=(patch+lane/4)*cols+2*(lane%4);
    cf_cuda_mma_zero();
    for (unsigned j=0;j<cols;j+=16) {
        unsigned long lo=a[0]|((unsigned long)a[4*cols]<<32);
        unsigned long hi=a[4]|((unsigned long)a[4*cols+4]<<32);
        unsigned long in=cf_cuda_pack_f16(x[0],x[1])|((unsigned long)cf_cuda_pack_f16(x[8],x[9])<<32);
        cf_cuda_mma_accum_f16(lo,hi,in);
        a+=8; x+=16;
    }
    y+=(patch+2*(lane%4))*rows+row;
    float b=bias ? bias[row] : 0,c=bias ? bias[row+8] : 0;
    y[0]=cf_cuda_mma_read(0)+b;
    y[rows]=cf_cuda_mma_read(1)+b;
    y[8]=cf_cuda_mma_read(2)+c;
    y[rows+8]=cf_cuda_mma_read(3)+c;
}
