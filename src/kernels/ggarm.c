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
#ifdef CFLLM_NEON
static inline void tile4(const float *w,const float *p,float *y,int cols,int xstride,int stride,int add) {
    float32x4_t a[4]={0},b[4]={0},c[4]={0},d[4]={0};
    for (int i=0;i+4<=cols;i+=4) {
        float32x4_t u=vld1q_f32(w+i),v=vld1q_f32(w+i+cols);
        float32x4_t z=vld1q_f32(w+i+2*cols),r=vld1q_f32(w+i+3*cols);
        for (int k=0;k<4;k++) {
            float32x4_t value=vld1q_f32(p+i+k*xstride);
            a[k]=vfmaq_f32(a[k],value,u);
            b[k]=vfmaq_f32(b[k],value,v);
            c[k]=vfmaq_f32(c[k],value,z);
            d[k]=vfmaq_f32(d[k],value,r);
        }
    }
    for (int k=0;k<4;k++) {
        float *out=y+k*stride;
        float32x4_t sum=vpaddq_f32(vpaddq_f32(a[k],b[k]),vpaddq_f32(c[k],d[k]));
        if (add) sum=vaddq_f32(sum,vld1q_f32(out));
        vst1q_f32(out,sum);
        for (int i=cols/4*4;i<cols;i++)
            for (int l=0;l<4;l++) out[l]+=p[k*xstride+i]*w[l*cols+i];
    }
}
#endif

int gg_neon_project4(const float *w,const float *x,float *y,int rows,int cols,int stride,int n) {
#ifdef CFLLM_NEON
    if (rows<4 || n<4) return 0;
    for (int j=0;j+4<=rows;j+=4,w+=4*cols) for (int t=0;t+4<=n;t+=4) {
        tile4(w,x+(long)t*cols,y+(long)t*stride+j,cols,cols,stride,0);
    }
    return 1;
#else
    (void)w; (void)x; (void)y; (void)rows; (void)cols; (void)stride; (void)n;
    return 0;
#endif
}

// GGUF decode. Apply block scales in FP32, keeping activations
// unquantized and accumulating four independent groups of four lanes.
#ifdef CFLLM_NEON
#include "ggml.h"
static inline float32x4_t scaled_dot(float32x4_t sum,int32x4_t q,const float *x,float d,float m) {
    float32x4_t w=vsubq_f32(vmulq_n_f32(vcvtq_f32_s32(q),d),vdupq_n_f32(m));
    return vfmaq_f32(sum,w,vld1q_f32(x));
}

static inline void dot16(float32x4_t *s,int8x16_t q,const float *x,float d,float m) {
    int16x8_t a=vmovl_s8(vget_low_s8(q)),b=vmovl_high_s8(q);
    s[0]=scaled_dot(s[0],vmovl_s16(vget_low_s16(a)),x,d,m);
    s[1]=scaled_dot(s[1],vmovl_high_s16(a),x+4,d,m);
    s[2]=scaled_dot(s[2],vmovl_s16(vget_low_s16(b)),x+8,d,m);
    s[3]=scaled_dot(s[3],vmovl_high_s16(b),x+12,d,m);
}
#endif

int gg_neon_q4_dot(const unsigned char *p,int type,const float *x,int cols,float *out) {
#ifdef CFLLM_NEON
    float32x4_t s[4]={0};
    if (type==GG_Q8_0 && !(cols%32)) {
        for (int i=0;i<cols;i+=32,p+=34) {
            float d=gg_half(p);
            dot16(s,vreinterpretq_s8_u8(vld1q_u8(p+2)),x+i,d,0);
            dot16(s,vreinterpretq_s8_u8(vld1q_u8(p+18)),x+i+16,d,0);
        }
    } else if (type==GG_Q6_K && !(cols%256)) {
        for (int i=0;i<cols;i+=256,p+=210) {
            float d=gg_half(p+208);
            const signed char *sc=(const signed char *)(p+192);
            // Each high byte contributes two bits to four codes,
            // separated by 32 columns in the unpacked row.
            for (int g=0;g<4;g++) {
                int offset=64*(g/2)+16*(g%2);
                uint8x16_t a=vld1q_u8(p+offset),b=vld1q_u8(p+offset+32);
                uint8x16_t high=vld1q_u8(p+128+16*g);
                for (int k=0;k<4;k++) {
                    uint8x16_t lo=k&1 ? b : a;
                    lo=k<2 ? vandq_u8(lo,vdupq_n_u8(15)) : vshrq_n_u8(lo,4);
                    uint8x16_t hi=vandq_u8(vshlq_u8(high,vdupq_n_s8(4-2*k)),vdupq_n_u8(48));
                    int8x16_t q=vreinterpretq_s8_u8(vsubq_u8(vorrq_u8(lo,hi),vdupq_n_u8(32)));
                    int group=8*(g/2)+g%2+2*k;
                    dot16(s,q,x+i+16*group,d*sc[group],0);
                }
            }
        }
    } else if (type==GG_Q3_K && !(cols%256)) {
        for (int i=0;i<cols;i+=256,p+=110) {
            float d=gg_half(p+108);
            for (int g=0;g<16;g++) {
                int lane=16*(g%2);
                uint8x16_t v=vld1q_u8(p+32+32*(g/8)+lane);
                v=vandq_u8(vshlq_u8(v,vdupq_n_s8(-2*((g/2)%4))),vdupq_n_u8(3));
                uint8x16_t h=vtstq_u8(vld1q_u8(p+lane),vdupq_n_u8(1u<<(g/2)));
                v=vsubq_u8(v,vbicq_u8(vdupq_n_u8(4),h));
                dot16(s,vreinterpretq_s8_u8(v),x+i+16*g,d*gg_q3_scale(p,g),0);
            }
        }
    } else if ((type==GG_Q4_K || type==GG_Q5_K) && !(cols%256)) {
        int high=type==GG_Q5_K;
        for (int i=0;i<cols;i+=256,p+=high ? 176 : 144) {
            const unsigned char *sc=p+4,*q=p+16+32*high;
            float d=gg_half(p),m=gg_half(p+2);
            for (int g=0;g<8;g++) {
                int scale=g<4 ? sc[g]&63 : (sc[g+4]&15) | ((sc[g-4]>>6)<<4);
                int min=g<4 ? sc[g+4]&63 : (sc[g+4]>>4) | ((sc[g]>>6)<<4);
                for (int j=0;j<32;j+=16) {
                    uint8x16_t v=vld1q_u8(q+32*(g/2)+j);
                    v=g&1 ? vshrq_n_u8(v,4) : vandq_u8(v,vdupq_n_u8(15));
                    if (high) {
                        uint8x16_t h=vtstq_u8(vld1q_u8(p+16+j),vdupq_n_u8(1u<<g));
                        v=vorrq_u8(v,vandq_u8(h,vdupq_n_u8(16)));
                    }
                    dot16(s,vreinterpretq_s8_u8(v),x+i+32*g+j,d*scale,m*min);
                }
            }
        }
    } else return 0;
    *out=vaddvq_f32(vaddq_f32(vaddq_f32(s[0],s[1]),vaddq_f32(s[2],s[3])));
    return 1;
#else
    (void)p; (void)type; (void)x; (void)cols; (void)out;
    return 0;
#endif
}

// Keep four unpacked K blocks private to this lane. Stream all tokens
// through them before moving to the next 256 columns. No transpose or
// shared scratch is needed, even inside a parallel expert job.
int gg_neon_gemm_supported(int type,int cols) {
#ifdef CFLLM_NEON
    return (type==GG_Q4_K || type==GG_Q6_K) && cols>0 && cols%256==0;
#else
    (void)type; (void)cols; return 0;
#endif
}

void gg_neon_gemm_rows(GgGemm *g,int lane,int lanes) {
#ifdef CFLLM_NEON
    float w[4*256];
    int tiles=(g->rows+3)/4,bytes=gg_row_bytes(g->type,256);
    int end=tiles*(lane+1)/lanes;
    for (int r=4*(tiles*lane/lanes);r<4*end;r+=4) {
        int nr=g->rows-r<4 ? g->rows-r : 4;
        for (int j=0;j<g->cols;j+=256) {
            for (int i=0;i<nr;i++)
                gg_unpack(g->W+(long)(r+i)*g->wstride+(long)(j/256)*bytes,g->type,w+i*256,256);
            int t=0;
            if (nr==4) {
                for (;t+4<=g->nt;t+=4)
                    tile4(w,g->X+(long)t*g->cols+j,g->Y+(long)t*g->rows+r,256,g->cols,g->rows,j!=0);
            }
            for (;t<g->nt;t++) {
                const float *x=g->X+(long)t*g->cols+j;
                for (int i=0;i<nr;i++) {
                    float32x4_t sum=vdupq_n_f32(0);
                    for (int k=0;k<256;k+=4)
                        sum=vfmaq_f32(sum,vld1q_f32(w+i*256+k),vld1q_f32(x+k));
                    float *dst=g->Y+(long)t*g->rows+r+i;
                    *dst=(j ? *dst : 0)+vaddvq_f32(sum);
                }
            }
        }
    }
#else
    (void)g; (void)lane; (void)lanes;
#endif
}
