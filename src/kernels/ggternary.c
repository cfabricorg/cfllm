// I2_S maps 32 packed bytes to four groups of 32 signed coefficients.
// Each coefficient is the two-bit code minus one. For SDOT, subtract
// the sum of input activations once per row instead of unbiasing every
// unpacked vector. Integer accumulation and the final FP32 scale match
// the scalar path for both single requests and four-row verification.
#include "ggdot.h"
#if defined(CFLLM_NEON) && (defined(__ARM_FEATURE_DOTPROD) || defined(__linux__))
#include <arm_neon.h>
#ifndef __ARM_FEATURE_DOTPROD
#include <sys/auxv.h>
#include <asm/hwcap.h>
#ifdef __clang__
#define DOT_TARGET __attribute__((target("dotprod")))
#else
#define DOT_TARGET __attribute__((target("arch=armv8.2-a+dotprod")))
#endif
#else
#define DOT_TARGET
#endif

static inline DOT_TARGET int32x4_t add_block(int32x4_t acc,const signed char *q,
                                              int8x16_t a,int8x16_t b,int8x16_t c,int8x16_t d) {
    acc=vdotq_s32(acc,a,vld1q_s8(q));
    acc=vdotq_s32(acc,b,vld1q_s8(q+32));
    acc=vdotq_s32(acc,c,vld1q_s8(q+64));
    return vdotq_s32(acc,d,vld1q_s8(q+96));
}

static inline DOT_TARGET void project(const unsigned char *data,const signed char *q,
        float *out,const float *scale,int cols,int rows,int nrows,int count) {
    int bias[4]={0};
    for (int t=0;t<count;t++)
        for (int j=0;j<cols;j+=16) bias[t]+=vaddlvq_s8(vld1q_s8(q+t*cols+j));
    const uint8x16_t mask=vdupq_n_u8(3);
    for (int i=0;i<nrows;i++) {
        int32x4_t sums[4]={0};
        for (int j=0;j<cols;j+=128,data+=32) {
            for (int k=0;k<32;k+=16) {
                uint8x16_t w=vld1q_u8(data+k);
                int8x16_t a=vreinterpretq_s8_u8(vshrq_n_u8(w,6));
                int8x16_t b=vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(w,4),mask));
                int8x16_t c=vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(w,2),mask));
                int8x16_t d=vreinterpretq_s8_u8(vandq_u8(w,mask));
                for (int t=0;t<count;t++)
                    sums[t]=add_block(sums[t],q+t*cols+j+k,a,b,c,d);
            }
        }
        for (int t=0;t<count;t++) out[t*rows+i]=(vaddvq_s32(sums[t])-bias[t])*scale[t];
    }
}

// Specialize both widths before entering the row loop. The compiler
// can keep the four independent dot products in vector registers.
static DOT_TARGET void dot_rows(const unsigned char *data,const signed char *q,
        float *out,const float *scale,int cols,int rows,int nrows,int count) {
    if (count==1) project(data,q,out,scale,cols,rows,nrows,1);
    else project(data,q,out,scale,cols,rows,nrows,4);
}
#endif

void gg_ternary(const unsigned char *data,const signed char *q,float *out,const float *scale,
                int cols,int rows,int nrows,int count) {
#if defined(CFLLM_NEON) && (defined(__ARM_FEATURE_DOTPROD) || defined(__linux__))
#ifndef __ARM_FEATURE_DOTPROD
    if (getauxval(AT_HWCAP)&HWCAP_ASIMDDP)
#endif
    {
        dot_rows(data,q,out,scale,cols,rows,nrows,count);
        return;
    }
#endif
    for (int i=0;i<nrows;i++) {
        int sum[4]={0};
        for (int j=0;j<cols;j+=128,data+=32) {
            for (int k=0;k<32;k++) {
                int bits=data[k];
                int a=(bits>>6)-1,b=((bits>>4)&3)-1,c=((bits>>2)&3)-1,d=(bits&3)-1;
#define DOT(t) { const signed char *p=q+t*cols+j+k; sum[t]+=a*p[0]+b*p[32]+c*p[64]+d*p[96]; }
                DOT(0)
                if (count==4) { DOT(1) DOT(2) DOT(3) }
#undef DOT
            }
        }
        for (int t=0;t<count;t++) out[t*rows+i]=sum[t]*scale[t];
    }
}
