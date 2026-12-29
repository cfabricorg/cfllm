#include "cf_cuda.h"
#include "q4dot.h"

// One warp per dense decode row. Only the Q6_K halfwords are aligned.
#ifdef GG_Q6
#define BYTES 210
static inline float q6dot(const unsigned char *block,const float *p,unsigned lane) {
    unsigned half=lane/16, i=lane%16*2;
    const unsigned char *lo=block+64*half+i;
    unsigned l0=*(const unsigned short *)lo, l1=*(const unsigned short *)(lo+32);
    unsigned hi=*(const unsigned short *)(block+128+32*half+i);
    const unsigned char *s=block+192+8*half+i/16;
    float d=cf_cuda_from_f16(*(const unsigned short *)(block+208));
    float r0=d*(CODE(s[0]^128)-128),r1=d*(CODE(s[2]^128)-128);
    float r2=d*(CODE(s[4]^128)-128),r3=d*(CODE(s[6]^128)-128);
#define Q6(L,S,H) (CODE((((L)>>(S))&15)|(((hi>>(H))&3)<<4))-32)
    float w0=r0*Q6(l0,0,0), w1=r0*Q6(l0,8,8);
    float w2=r1*Q6(l1,0,2), w3=r1*Q6(l1,8,10);
    float w4=r2*Q6(l0,4,4), w5=r2*Q6(l0,12,12);
    float w6=r3*Q6(l1,4,6), w7=r3*Q6(l1,12,14);
    unsigned long long x0=cf_cuda_load_f32x2(p),x1=cf_cuda_load_f32x2(p+32);
    unsigned long long x2=cf_cuda_load_f32x2(p+64),x3=cf_cuda_load_f32x2(p+96);
    return TWO(x0,w0,w1)+TWO(x1,w2,w3)+TWO(x2,w4,w5)+TWO(x3,w6,w7);
}
#else
#define BYTES 144
static inline float project4(const unsigned char *block,const float *p,unsigned g,
                            const unsigned char *s,const unsigned *codes) {
    unsigned long long x0=cf_cuda_load_f32x2(p),x1=cf_cuda_load_f32x2(p+2);
    unsigned long long x2=cf_cuda_load_f32x2(p+32),x3=cf_cuda_load_f32x2(p+34);
    return q4dot(block,g,s,*codes,x0,x1,x2,x3);
}
#endif

void g4mv(const unsigned char *weights,const float *x,float *y,unsigned rows,unsigned cols) {
    unsigned row=__cf_tid()/32,lane=cf_cuda_lane();
    if (row>=rows) return;
    unsigned left=cols/256;
    const unsigned char *block=weights+row*(left*BYTES);
#ifdef GG_Q6
    x+=128*(lane/16)+2*(lane%16);
#define STEP(i) a+=q6dot(block+(i)*BYTES,x+(i)*256,lane)
#define ADVANCE(n) block+=(n)*BYTES; x+=(n)*256
#else
    unsigned g=lane/8*2;
    x+=32*g+4*(lane%8);
    const unsigned char *s=block+4+g%4;
    const unsigned *codes=(const unsigned *)(block+16)+lane;
#define STEP(i) a+=project4(block+(i)*BYTES,x+(i)*256,g,s+(i)*BYTES,codes+(i)*(BYTES/4))
#define ADVANCE(n) block+=(n)*BYTES; x+=(n)*256; s+=(n)*BYTES; codes+=(n)*(BYTES/4)
#endif
    // 5376 and 21504 columns are 21 and 84 K blocks. Expose seven
    // independent loads at a time without reassociating the FP32 sum.
    float a=0;
    for (;left>=7;left-=7) {
        STEP(0); STEP(1); STEP(2); STEP(3); STEP(4); STEP(5); STEP(6);
        ADVANCE(7);
    }
    for (;left;left--) {
        STEP(0);
        ADVANCE(1);
    }
    a=cf_cuda_warp_sum(a);
    if (!lane) y[row]=a;
}
