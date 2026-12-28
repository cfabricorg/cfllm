#include "cf_cuda.h"

// One warp per row. Hoist the group and byte strides out of the signed
// dot loop. All rows contain whole 32-element blocks, including width 192.
void fq8(const unsigned char *w,const float *x,float *y,unsigned rows,unsigned cols,
         unsigned n,const int *ids,unsigned step) {
    unsigned lane=cf_cuda_lane(),warp=__cf_tid()/32;
    if (warp>=rows*n) return;
    unsigned group=warp/rows;
    unsigned row=(ids ? ids[group] : group)*rows+warp%rows;
    const unsigned char *p=w+row*(cols/32*34);
    x+=step*group+lane;
    float sum=0;
    for (unsigned j=0;j<cols;j+=32) {
        float d=cf_cuda_from_f16(*(const unsigned short *)p);
        sum+=d*((const signed char *)p)[2+lane]*x[j];
        p+=34;
    }
    sum=cf_cuda_warp_sum(sum);
    if (!lane) y[warp]=sum;
}
