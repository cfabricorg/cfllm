#ifndef CFLLM_HIP_KERNELS
#include "cf_cuda.h"
#define GG_GRID
#endif

// Every K-block code fits in the low bits of a binary32 significand.
// Biasing by 2^23 then subtracting it is exact and avoids 64-bit integer
// conversions in the generated PTX.
#ifdef CFLLM_HIP_KERNELS
#define GG_CODE(x) ((float)(x))
#else
#define GG_CODE(x) (cf_cuda_uint_as_float(0x4b000000u|(x))-8388608.0f)
#endif

// One warp per weight row and group of up to four input rows. A lane
// expands eight of the 256 values in each block directly into registers.
// Inputs and outputs are contiguous FP32. Every row has whole K blocks.
#ifdef GG_Q6
#define BLOCK_BYTES 210
#define DOT(p) (((p)[0]*w0+(p)[1]*w1)+((p)[32]*w2+(p)[33]*w3)+ \
                ((p)[64]*w4+(p)[65]*w5)+((p)[96]*w6+(p)[97]*w7))
#else
#ifdef GG_Q5
#define BLOCK_BYTES 176
#else
#define BLOCK_BYTES 144
#endif
#define DOT(p) (((p)[0]*w0+(p)[1]*w1)+((p)[2]*w2+(p)[3]*w3)+ \
                ((p)[32]*w4+(p)[33]*w5)+((p)[34]*w6+(p)[35]*w7))
#endif

GG_GRID void ggproject(const unsigned char *weights,const float *x,float *y,
               unsigned rows,unsigned cols,unsigned n
#ifdef GG_SLICED
               ,const int *ids,unsigned step
#endif
               ) {
    unsigned lane=cf_cuda_lane(), warp=__cf_tid()/32;
#ifdef GG_SLICED
    // Single-token MoE. Independent warps choose the packed expert
    // slice on device and retain the original top-k output order.
    if (warp>=rows*n) return;
    unsigned slot=n==1 ? 0 : rows==1536 ? warp/1536 : rows==2048 ? warp/2048 : warp/rows;
    unsigned row=ids ? ids[slot]*rows+(warp-slot*rows) : warp;
    x+=slot*step;
    y+=warp;
    unsigned count=1;
#elif defined(GG_FOUR)
    if (warp>=rows || n!=4) return;
    unsigned count=4,row=warp;
    y+=warp;
#else
    unsigned groups=(n+3)/4, row=warp/groups;
    if (row>=rows) return;
    unsigned first=(warp%groups)*4;
    x+=first*cols;
    y+=first*rows+row;
    unsigned count=n-first;
#endif
    const unsigned char *block=weights+row*(cols/256*BLOCK_BYTES);
    float a=0,b=0,c=0,d=0;
    for (unsigned j=0;j<cols;j+=256) {
#ifdef GG_Q6
        // Q6_K is only two-byte aligned. Four 32-column planes share
        // the high bits. A pair of adjacent columns shares a signed scale.
        unsigned half=lane/16, i=lane%16*2;
        const unsigned char *lo=block+64*half+i;
        unsigned l0=*(const unsigned short *)lo, l1=*(const unsigned short *)(lo+32);
        unsigned hi=*(const unsigned short *)(block+128+32*half+i);
        const unsigned char *s=block+192+8*half+i/16;
        float scale=cf_cuda_from_f16(*(const unsigned short *)(block+208));
        float r0=scale*(GG_CODE(s[0]^128)-128),r1=scale*(GG_CODE(s[2]^128)-128);
        float r2=scale*(GG_CODE(s[4]^128)-128),r3=scale*(GG_CODE(s[6]^128)-128);
#define Q6(L,S,H) (GG_CODE((((L)>>(S))&15) | ((((hi)>>(H))&3)<<4))-32)
        float w0=r0*Q6(l0,0,0), w1=r0*Q6(l0,8,8);
        float w2=r1*Q6(l1,0,2), w3=r1*Q6(l1,8,10);
        float w4=r2*Q6(l0,4,4), w5=r2*Q6(l0,12,12);
        float w6=r3*Q6(l1,4,6), w7=r3*Q6(l1,12,14);
        const float *p=x+j+128*half+i;
#else
        // Each eight-lane group consumes two sets of 32 nibbles.
        unsigned g=lane/8*2;
        const unsigned char *s=block+4;
        unsigned sa=*(const unsigned short *)(s+(g%4));
        unsigned sb=*(const unsigned short *)(s+(g%4)+4);
        unsigned both=*(const unsigned short *)(s+(g%4)+8);
        unsigned scales=g<4 ? sa&0x3f3f : (both&0x0f0f) | ((sa&0xc0c0)>>2);
        unsigned mins=g<4 ? sb&0x3f3f : ((both>>4)&0x0f0f) | ((sb&0xc0c0)>>2);
        unsigned pair=*(const unsigned *)block;
        float scale=cf_cuda_from_f16(pair);
        float min=cf_cuda_from_f16(pair>>16);
        float r0=scale*GG_CODE(scales&255), r1=scale*GG_CODE(scales>>8);
        // All products have at most 11 + 6 + 5 significant bits. Fold
        // the negative minimum into FMA without another rounding.
        float m0=-min*GG_CODE(mins&255), m1=-min*GG_CODE(mins>>8);
#ifdef GG_Q5
        unsigned q=((const unsigned *)(block+48))[lane];
        unsigned hi=((const unsigned *)(block+16))[lane%8]>>g;
        unsigned l=(q&0x0f0f0f0f)|((hi&0x01010101)<<4);
        unsigned h=((q>>4)&0x0f0f0f0f)|((hi&0x02020202)<<3);
        float w0=r0*GG_CODE(l&31)+m0, w1=r0*GG_CODE((l>>8)&31)+m0;
        float w2=r0*GG_CODE((l>>16)&31)+m0, w3=r0*GG_CODE(l>>24)+m0;
        float w4=r1*GG_CODE(h&31)+m1, w5=r1*GG_CODE((h>>8)&31)+m1;
        float w6=r1*GG_CODE((h>>16)&31)+m1, w7=r1*GG_CODE(h>>24)+m1;
#else
        unsigned q=((const unsigned *)(block+16))[lane];
        float w0=r0*GG_CODE(q&15)+m0, w1=r0*GG_CODE((q>>8)&15)+m0;
        float w2=r0*GG_CODE((q>>16)&15)+m0, w3=r0*GG_CODE((q>>24)&15)+m0;
        float w4=r1*GG_CODE((q>>4)&15)+m1, w5=r1*GG_CODE((q>>12)&15)+m1;
        float w6=r1*GG_CODE((q>>20)&15)+m1, w7=r1*GG_CODE(q>>28)+m1;
#endif
        const float *p=x+j+32*g+4*(lane%8);
#endif
#if defined(GG_SLICED) || defined(GG_FOUR)
        // Every pair starts at an even channel in these K blocks.
#ifdef GG_Q6
#define STEP 32
#define PAIR_STRIDE 64
#else
#define STEP 2
#define PAIR_STRIDE 32
#endif
// Round the odd product first, matching the scalar pair's FMA.
#define TWO(u,r,s) (cf_cuda_uint_as_float((u)>>32)*s+cf_cuda_uint_as_float(u)*r)
#define ACCUMULATE(acc,idx) { \
        const float *v=p+(idx)*cols; \
        unsigned long long p0=cf_cuda_load_f32x2(v),p1=cf_cuda_load_f32x2(v+STEP); \
        unsigned long long p2=cf_cuda_load_f32x2(v+PAIR_STRIDE),p3=cf_cuda_load_f32x2(v+PAIR_STRIDE+STEP); \
        acc+=TWO(p0,w0,w1)+TWO(p1,w2,w3)+TWO(p2,w4,w5)+TWO(p3,w6,w7); }
        ACCUMULATE(a,0)
#ifdef GG_FOUR
        ACCUMULATE(b,1)
        ACCUMULATE(c,2)
        ACCUMULATE(d,3)
#endif
#undef ACCUMULATE
#undef TWO
#undef STEP
#undef PAIR_STRIDE
#else
        a+=DOT(p);
        if (count>1) b+=DOT(p+cols);
        if (count>2) c+=DOT(p+2*cols);
        if (count>3) d+=DOT(p+3*cols);
#endif
        block+=BLOCK_BYTES;
    }
    a=cf_cuda_warp_sum(a);
    if (count>1) b=cf_cuda_warp_sum(b);
    if (count>2) c=cf_cuda_warp_sum(c);
    if (count>3) d=cf_cuda_warp_sum(d);
    if (!lane) {
        y[0]=a;
        if (count>1) y[rows]=b;
        if (count>2) y[2*rows]=c;
        if (count>3) y[3*rows]=d;
    }
}
#undef GG_CODE
