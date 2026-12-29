#include "cf_cuda.h"
#include "../ggml.h"

// One warp per packed row. A slice is a head or a selected expert and
// stays in the checkpoint's original orientation. Step counts FP32 inputs.
void fproject(const unsigned char *w,const float *x,float *y,unsigned type,
              unsigned rows,unsigned cols,unsigned stride,unsigned step,unsigned count,const int *ids) {
    unsigned lane=cf_cuda_lane(),warp=__cf_tid()/32;
    if (warp>=rows*count) return;
    // A small FP32 router has too few rows to hide dependent loads.
    // Unroll independent loads while preserving each lane's sum order.
    if (type==GG_F32 && count==1 && !ids && cols%512==0) {
        const float *p=(const float *)w+warp*cols+lane;
        float dot=0;
        for (unsigned j=lane;j<cols;j+=512) {
#define TERM(i) dot+=p[32*i]*x[j+32*i];
            TERM(0) TERM(1) TERM(2) TERM(3) TERM(4) TERM(5) TERM(6) TERM(7)
            TERM(8) TERM(9) TERM(10) TERM(11) TERM(12) TERM(13) TERM(14) TERM(15)
#undef TERM
            p+=512;
        }
        dot=cf_cuda_warp_sum(dot);
        if (!lane) y[warp]=dot;
        return;
    }
    unsigned group=warp/rows,slice=ids ? ids[group] : group;
    w+=((unsigned long)slice*rows+warp%rows)*stride;
    x+=step*group;
    float sum=0;
    for (unsigned j=lane;j<cols;j+=32) {
        float v;
        if (type==GG_F32) v=((const float *)w)[j];
        else if (type==GG_F16) v=cf_cuda_from_f16(((const unsigned short *)w)[j]);
        else if (type==GG_BF16) v=cf_cuda_from_bf16(((const unsigned short *)w)[j]);
        else { // Q5_0
            const unsigned char *p=w+(j/32)*22;
            unsigned hi=(p[2+lane/8]>>(lane%8))&1,lo=(p[6+lane%16]>>(lane/16*4))&15;
            float code=cf_cuda_uint_as_float(0x4b000000u|lo|(hi<<4))-8388624.0f;
            v=cf_cuda_from_f16(*(const unsigned short *)p)*code;
        }
        sum+=x[j]*v;
    }
    sum=cf_cuda_warp_sum(sum);
    if (!lane) y[warp]=sum;
}
