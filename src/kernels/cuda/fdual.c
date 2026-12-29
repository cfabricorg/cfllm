#include "cf_cuda.h"

// Adjacent Q4_K rows in the same expert read identical activation pairs.
// One warp accumulates two independent outputs with the same FP32 order
// as fsq4. The rows and columns are multiples of 8 and 256 respectively.
#define CODE(a) (cf_cuda_uint_as_float(0x4b000000u|(a))-8388608.0f)
#define TWO(v,a,b) (cf_cuda_uint_as_float((v)>>32)*(b)+cf_cuda_uint_as_float(v)*(a))

static inline float q4dot(const unsigned char *block,unsigned lane,
                          unsigned long long x0,unsigned long long x1,
                          unsigned long long x2,unsigned long long x3) {
    unsigned g=lane/8*2;
    const unsigned char *s=block+4+g%4;
    unsigned a=*(const unsigned short *)s,b=*(const unsigned short *)(s+4),z=*(const unsigned short *)(s+8);
    unsigned scales=g<4 ? a&0x3f3f : (z&0x0f0f)|((a&0xc0c0)>>2);
    unsigned mins=g<4 ? b&0x3f3f : ((z>>4)&0x0f0f)|((b&0xc0c0)>>2);
    unsigned pair=*(const unsigned *)block;
    float d=cf_cuda_from_f16(pair),dm=-cf_cuda_from_f16(pair>>16);
    float r0=d*CODE(scales&255),r1=d*CODE(scales>>8);
    float m0=dm*CODE(mins&255),m1=dm*CODE(mins>>8);
    unsigned q=((const unsigned *)(block+16))[lane];
    float w0=r0*CODE(q&15)+m0,w1=r0*CODE((q>>8)&15)+m0;
    float w2=r0*CODE((q>>16)&15)+m0,w3=r0*CODE((q>>24)&15)+m0;
    float w4=r1*CODE((q>>4)&15)+m1,w5=r1*CODE((q>>12)&15)+m1;
    float w6=r1*CODE((q>>20)&15)+m1,w7=r1*CODE(q>>28)+m1;
    return TWO(x0,w0,w1)+TWO(x1,w2,w3)+TWO(x2,w4,w5)+TWO(x3,w6,w7);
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
        a+=q4dot(block,lane,x0,x1,x2,x3);
        b+=q4dot(block+stride,lane,x0,x1,x2,x3);
        x+=256; block+=144;
    }
    a=cf_cuda_warp_sum(a); b=cf_cuda_warp_sum(b);
    if (!lane) { y[i]=a; y[i+1]=b; }
}
