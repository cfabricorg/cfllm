#include "cf_cuda.h"

// One warp projects four positions through the same Q8_0 row. The GLM
// K expansion uses only the first 192 of the 256 channels in each head.
void fbq8(const unsigned char *w,const float *x,float *out,unsigned rows,unsigned cols,
          unsigned heads,unsigned step) {
    unsigned lane=cf_cuda_lane(),warp=__cf_tid()/32;
    unsigned width=heads*rows;
    if (warp>=width) return;
    unsigned h=heads==1 ? 0 : rows==512 ? warp/512 : warp/rows;
    const unsigned char *p=w+warp*(cols/32*34);
    x+=h*step+lane;
    unsigned span=heads*step;
    float a=0,b=0,c=0,d=0;
#define GROUP(i) { \
    float code=cf_cuda_uint_as_float(0x4b000000u|(p[34*i+2+lane]^128))-8388736.0f; \
    float v=cf_cuda_from_f16(*(const unsigned short *)(p+34*i))*code; \
    a+=v*x[32*i]; b+=v*x[span+32*i]; c+=v*x[2*span+32*i]; d+=v*x[3*span+32*i]; \
}
    unsigned j=0;
    for (;j+128<=cols;j+=128) {
        GROUP(0) GROUP(1) GROUP(2) GROUP(3)
        p+=136; x+=128;
    }
    for (;j<cols;j+=32) {
        GROUP(0)
        p+=34; x+=32;
    }
#undef GROUP
    a=cf_cuda_warp_sum(a); b=cf_cuda_warp_sum(b);
    c=cf_cuda_warp_sum(c); d=cf_cuda_warp_sum(d);
    if (!lane) {
        out[warp]=a; out[warp+width]=b;
        out[warp+2*width]=c; out[warp+3*width]=d;
    }
}
