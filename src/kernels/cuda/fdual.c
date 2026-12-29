#include "cf_cuda.h"
#include "q4dot.h"

// Adjacent Q4_K rows in the same expert read identical activation pairs.
// One warp accumulates two independent outputs with the same FP32 order
// as fsq4. The rows and columns are multiples of 8 and 256 respectively.
static inline float q4row(const unsigned char *block,unsigned lane,
                          unsigned long long x0,unsigned long long x1,
                          unsigned long long x2,unsigned long long x3) {
    unsigned g=lane/8*2;
    return q4dot(block,g,block+4+g%4,((const unsigned *)(block+16))[lane],x0,x1,x2,x3);
}

void fdual(const unsigned char *w,const float *x,float *y,unsigned rows,unsigned cols,
           unsigned n,const int *ids,unsigned step) {
    unsigned lane=cf_cuda_lane(),i=__cf_tid()/32*2;
    unsigned slot=n==1 ? 0 : rows==1536 ? i/1536 : i/2048;
    unsigned row=ids ? ids[slot]*rows+(i-slot*rows) : i;
    unsigned stride=cols/256*144;
    const unsigned char *block=w+row*stride;
    x+=slot*step+lane/8*64+4*(lane%8);
    float a=0,b=0;
    for (unsigned j=0;j<cols;j+=256) {
        unsigned long long x0=cf_cuda_load_f32x2(x),x1=cf_cuda_load_f32x2(x+2);
        unsigned long long x2=cf_cuda_load_f32x2(x+32),x3=cf_cuda_load_f32x2(x+34);
        a+=q4row(block,lane,x0,x1,x2,x3);
        b+=q4row(block+stride,lane,x0,x1,x2,x3);
        x+=256; block+=144;
    }
    a=cf_cuda_warp_sum(a); b=cf_cuda_warp_sum(b);
    if (!lane) { y[i]=a; y[i+1]=b; }
}
