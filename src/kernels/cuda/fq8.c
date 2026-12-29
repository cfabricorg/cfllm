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
    // K and V in GLM have six and sixteen groups. Expose all
    // independent loads for those heads, keeping the FP32 sum order.
#define GROUP(i) sum+=cf_cuda_from_f16(*(const unsigned short *)(p+34*(i)))* \
                     SIGNED_BYTE(p[34*(i)+2+lane])*x[32*(i)]
#define EIGHT(i) GROUP(i+0); GROUP(i+1); GROUP(i+2); GROUP(i+3); \
                 GROUP(i+4); GROUP(i+5); GROUP(i+6); GROUP(i+7)
    if (cols==192) {
        GROUP(0); GROUP(1); GROUP(2); GROUP(3); GROUP(4); GROUP(5);
    } else if (cols==512) {
        EIGHT(0); EIGHT(8);
    } else {
        unsigned j=0;
        for (;j+256<=cols;j+=256) {
            EIGHT(0);
            p+=272; x+=256;
        }
        for (;j<cols;j+=32) {
            GROUP(0);
            p+=34; x+=32;
        }
    }
#undef EIGHT
#undef GROUP
    sum=cf_cuda_warp_sum(sum);
    if (!lane) y[warp]=sum;
}
