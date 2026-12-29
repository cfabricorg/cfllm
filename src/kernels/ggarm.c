// Arm NEON routines with portable fallbacks. Keep the floating point
// reductions in CFabric so vectorizing weight conversion leaves the
// order of arithmetic in attention and the vocabulary head unchanged.
#include "ggdot.h"
#ifdef CFLLM_NEON
#include <arm_neon.h>
#endif

int gg_neon_expand(const unsigned char *src, float *out, int width, int bf16) {
#ifdef CFLLM_NEON
    if (width%8) return 0;
    for (int i=0;i<width;i+=8,src+=16) {
        uint16x8_t w=vreinterpretq_u16_u8(vld1q_u8(src));
        if (bf16) {
            vst1q_f32(out+i,vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(w),16)));
            vst1q_f32(out+i+4,vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(w),16)));
        } else {
            float16x8_t h=vreinterpretq_f16_u16(w);
            vst1q_f32(out+i,vcvt_f32_f16(vget_low_f16(h)));
            vst1q_f32(out+i+4,vcvt_f32_f16(vget_high_f16(h)));
        }
    }
    return 1;
#else
    (void)src; (void)out; (void)width; (void)bf16; return 0;
#endif
}

// I2_S maps 32 packed bytes to four groups of 32 signed coefficients.
// Each coefficient is the two-bit code minus one. For SDOT, subtract
// the sum of input activations once per row instead of unbiasing every
// unpacked vector. Integer accumulation and the final FP32 scale match
// the scalar path for both single requests and four-row verification.
#if defined(CFLLM_NEON) && (defined(__ARM_FEATURE_DOTPROD) || defined(__linux__))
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

// Reuse four weight rows across four tokens and each activation across
// four outputs. The caller handles the last rows and tokens with Chapel.
int gg_neon_project4(const float *w,const float *x,float *y,int rows,int cols,int stride,int n) {
#ifdef CFLLM_NEON
    if (rows<4 || n<4) return 0;
    for (int j=0;j+4<=rows;j+=4,w+=4*cols) for (int t=0;t+4<=n;t+=4) {
        float32x4_t a[4]={0},b[4]={0},c[4]={0},d[4]={0};
        const float *p=x+t*cols;
        for (int i=0;i+4<=cols;i+=4) {
            float32x4_t u=vld1q_f32(w+i),v=vld1q_f32(w+i+cols);
            float32x4_t z=vld1q_f32(w+i+2*cols),r=vld1q_f32(w+i+3*cols);
            for (int k=0;k<4;k++) {
                float32x4_t value=vld1q_f32(p+i+k*cols);
                a[k]=vfmaq_f32(a[k],value,u);
                b[k]=vfmaq_f32(b[k],value,v);
                c[k]=vfmaq_f32(c[k],value,z);
                d[k]=vfmaq_f32(d[k],value,r);
            }
        }
        for (int k=0;k<4;k++) {
            float *out=y+(t+k)*stride+j;
            vst1q_f32(out,vpaddq_f32(vpaddq_f32(a[k],b[k]),vpaddq_f32(c[k],d[k])));
            for (int i=cols/4*4;i<cols;i++)
                for (int l=0;l<4;l++) out[l]+=p[k*cols+i]*w[l*cols+i];
        }
    }
    return 1;
#else
    (void)w; (void)x; (void)y; (void)rows; (void)cols; (void)stride; (void)n;
    return 0;
#endif
}
