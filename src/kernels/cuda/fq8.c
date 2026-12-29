#include "cf_cuda.h"

// One warp per row. Hoist the group and byte strides out of the signed
// dot loop. All rows contain whole 32-element blocks, including width 192.
void fq8(const unsigned char *w,const float *x,float *y,unsigned rows,unsigned cols,
         unsigned n,const int *ids,unsigned step) {
    unsigned lane=cf_cuda_lane(),warp=__cf_tid()/32;
    if (warp>=rows*n) return;
    unsigned group=n==1 ? 0 : rows==512 ? warp/512 : rows==256 ? warp/256 : warp/rows;
    unsigned row=ids ? ids[group]*rows+(warp-group*rows) : warp;
    const unsigned char *p=w+row*(cols/32*34);
    x+=step*group+lane;
    float sum=0;
#define SIGNED_BYTE(v) (cf_cuda_uint_as_float(0x4b000000u|((v)^128))-8388736.0f)
    // Expose independent scale and value loads without changing the
    // reduction order. The 192-wide K projection has a two-block tail.
    unsigned j=0;
    for (;j+128<=cols;j+=128) {
#define GROUP(i) sum+=cf_cuda_from_f16(*(const unsigned short *)(p+34*i))* \
                     SIGNED_BYTE(p[34*i+2+lane])*x[j+32*i]
        GROUP(0); GROUP(1); GROUP(2); GROUP(3);
#undef GROUP
        p+=136;
    }
    for (;j<cols;j+=32) {
        float d=cf_cuda_from_f16(*(const unsigned short *)p);
        sum+=d*SIGNED_BYTE(p[2+lane])*x[j];
        p+=34;
    }
    sum=cf_cuda_warp_sum(sum);
    if (!lane) y[warp]=sum;
}
