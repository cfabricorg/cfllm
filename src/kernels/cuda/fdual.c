#include "cf_cuda.h"
#include "q4dot.h"

static inline float q4row(const unsigned char *block,unsigned lane,
                          unsigned long long x0,unsigned long long x1,
                          unsigned long long x2,unsigned long long x3) {
    unsigned g=lane/8*2;
    return q4dot(block,g,block+4+g%4,((const unsigned *)(block+16))[lane],x0,x1,x2,x3);
}

// Two Q4_K rows use the same four activation pairs per block. Keep
// both FP32 sums independent until the warp reductions.
#define STEP(i,first,second) { \
        const float *p=x+256*(i); \
        unsigned long long x0=cf_cuda_load_f32x2(p),x1=cf_cuda_load_f32x2(p+2); \
        unsigned long long x2=cf_cuda_load_f32x2(p+32),x3=cf_cuda_load_f32x2(p+34); \
        a+=q4row((first)+144*(i),lane,x0,x1,x2,x3); \
        b+=q4row((second)+144*(i),lane,x0,x1,x2,x3); }
#define FOUR(i,u,v) STEP(i,u,v) STEP(i+1,u,v) STEP(i+2,u,v) STEP(i+3,u,v)

#ifdef FLASH_GLU
// GLM routes four experts per token. Match gate and up rows for each
// selection and emit only the activated product for the down projection.
void fdual(const unsigned char *gate,const unsigned char *up,const float *x,float *y,const int *ids) {
    unsigned lane=cf_cuda_lane(),i=__cf_tid()/32,slot=i/1536;
    unsigned row=ids[slot]*1536+(i-slot*1536);
    gate+=row*(8*144); up+=row*(8*144);
    x+=slot/4*2048+lane/8*64+4*(lane%8);
    float a=0,b=0;
    FOUR(0,gate,up) FOUR(4,gate,up)
    a=cf_cuda_warp_sum(a); b=cf_cuda_warp_sum(b);
    if (!lane) y[i]=a/(1+cf_cuda_exp2(-1.44269504f*a))*b;
}
#else
// The general path pairs adjacent output rows within one matrix.
// The rows and columns are multiples of 8 and 256 respectively.
void fdual(const unsigned char *w,const float *x,float *y,unsigned rows,unsigned cols,
           unsigned n,const int *ids,unsigned step) {
    unsigned lane=cf_cuda_lane(),i=__cf_tid()/32*2;
    unsigned slot=n==1 ? 0 : rows==1536 ? i/1536 : i/2048;
    unsigned row=ids ? ids[slot]*rows+(i-slot*rows) : i;
    unsigned stride=cols/256*144;
    const unsigned char *block=w+row*stride;
    x+=slot*step+lane/8*64+4*(lane%8);
    float a=0,b=0;
    unsigned left=cols/256;
    for (;left>=4;left-=4) {
        FOUR(0,block,block+stride)
        x+=256*4; block+=144*4;
    }
    for (;left;left--) {
        STEP(0,block,block+stride)
        x+=256; block+=144;
    }
    a=cf_cuda_warp_sum(a); b=cf_cuda_warp_sum(b);
    if (!lane) { y[i]=a; y[i+1]=b; }
}
#endif
