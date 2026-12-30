// AVX2/FMA fused dequantize-and-dot kernels for packed GGML rows.
//
// This translation unit is compiled by the host C compiler on x86_64
// (see the Makefile rule for build/ggavx.o) because it needs intrinsics
// and per-function target attributes; CFabric's linker accepts the
// resulting object. Everywhere else (and whenever CFabric compiles
// this file from source, e.g. arm64 macOS) it falls back to stubs that
// report AVX2 unavailable, and ggdot.c runs its portable scalar loops.
//
// The arithmetic mirrors gg_unpack() in ggml.c: per K-block group the
// packed nibbles are expanded in registers, scaled by the group's
// dequantization scale/min, and fused-multiply-added into the dot
// product. No FP32 row is materialized.

#include "ggml.h"
#include "ggdot.h"
#include <math.h>

// Portable fallback mirroring cf_delta_head() arithmetic. Each head owns
// a private 128x128 state block, so one fused call replaces 32 separate
// Chapel dispatches per layer.
static void delta_head_scalar(const float *q,const float *k,const float *v,
                              const float *z,const float *w,float *state,
                              float *y,float decay,float beta) {
    const int width=128;
    float qq=0.0f,kk=0.0f;
    for (int i=0;i<width;i++) { qq+=q[i]*q[i]; kk+=k[i]*k[i]; }
    float qs=1.0f/sqrtf((qq+1e-6f)*width);
    float ks=1.0f/sqrtf(kk+1e-6f);
    for (int j=0;j<width;j++) {
        const float *row=state+j*width;
        float pred=0.0f;
        for (int i=0;i<width;i++) pred+=row[i]*k[i];
        float delta=(v[j]-decay*pred*ks)*beta*ks;
        float *dst=state+j*width;
        float value=0.0f;
        for (int i=0;i<width;i++) {
            float s=decay*dst[i]+delta*k[i];
            dst[i]=s;
            value+=s*q[i];
        }
        y[j]=value*qs;
    }
    float ss=0.0f;
    for (int j=0;j<width;j++) ss+=y[j]*y[j];
    float scale=1.0f/sqrtf(ss/width+1e-6f);
    for (int j=0;j<width;j++) y[j]=y[j]*scale*w[j]/(1.0f+expf(-z[j]));
}

static void delta_layer_scalar(float *packed,const float *gate,const float *norm,
                               float *memory,float *outputs,const float *alphas,
                               const float *betas,int heads_gguf) {
    for (int h=0;h<32;h++) {
        const float *q=packed+(heads_gguf ? h%16 : h/2)*128;
        delta_head_scalar(q,q+2048,packed+4096+h*128,gate+h*128,norm,
                          memory+h*16384,outputs+h*128,alphas[h],betas[h]);
    }
}

static void attend_f32_scalar(const float *q,const float *keys,const float *values,
                              float *scores,float *y,int visible,int width,int stride,
                              int first,int capacity) {
    if (visible<=0) {
        for (int j=0;j<width;j++) y[j]=0.0f;
        return;
    }
    long limit=(long)capacity*stride;
    long start=(long)(first % capacity)*stride;
    long off=start;
    float peak=-1e30f;
    for (int t=0;t<visible;t++) {
        const float *k=keys+off;
        float dot=0;
        for (int j=0;j<width;j++) dot+=q[j]*k[j];
        scores[t]=dot;
        if (dot>peak) peak=dot;
        off+=stride; if (off==limit) off=0;
    }
    // Consume each value row contiguously, wrapping once per token.
    // Keep the original accumulation order within each output channel.
    float mass=0;
    off=start;
    for (int t=0;t<visible;t++) {
        float w=expf(scores[t]-peak);
        scores[t]=w;
        mass+=w;
        const float *v=values+off;
        if (!t) {
            for (int j=0;j<width;j++) y[j]=w*v[j];
        } else {
            for (int j=0;j<width;j++) y[j]+=w*v[j];
        }
        off+=stride; if (off==limit) off=0;
    }
    for (int j=0;j<width;j++) y[j]/=mass;
}

static void attend_row_scalar(const float *qbase,int qstep,int g,int d,
                              const unsigned short *key16,const unsigned short *val16,
                              float scale,float *peak,float *mass,float *y,int ystride) {
    float key[256],val[256];
#ifdef __aarch64__
    if (!gg_neon_expand((const unsigned char *)key16,key,d,0) ||
        !gg_neon_expand((const unsigned char *)val16,val,d,0))
#endif
    {
        for (int i=0;i<d;i++) {
            key[i]=gg_half((const unsigned char *)(key16+i));
            val[i]=gg_half((const unsigned char *)(val16+i));
        }
    }
    for (int k=0;k<g;k++) {
        const float *q=qbase+(long)k*qstep;
        float *yk=y+(long)k*ystride;
        float z=0;
        for (int j=0;j<d;j++) z+=q[j]*key[j];
        z*=scale;
        float pk=peak[k];
        if (z>pk) {
            float old=expf(pk-z);
            mass[k]=mass[k]*old+1.0f;
            peak[k]=z;
            for (int j=0;j<d;j++) yk[j]=yk[j]*old+val[j];
        } else {
            float w=expf(z-pk);
            mass[k]+=w;
            for (int j=0;j<d;j++) yk[j]+=w*val[j];
        }
    }
}

#if defined(__x86_64__) && !defined(__CFABRIC__) && (defined(__GNUC__) || defined(__clang__))

#include <immintrin.h>
#include <stdlib.h>
#include <string.h>

int gg_avx2_available(void) {
    // Direct cpuid probe instead of __builtin_cpu_supports: the latter
    // references libgcc's __cpu_model, which CFabric-linked binaries do
    // not carry. AVX2 needs OSXSAVE + AVX + xgetbv XMM/YMM state; FMA is
    // leaf 1 ECX bit 12.
    static int cached=-1;
    if (cached<0) {
        unsigned eax,ebx,ecx,edx;
        __asm__ volatile("cpuid" : "=a"(eax),"=b"(ebx),"=c"(ecx),"=d"(edx)
                         : "a"(1u),"c"(0u));
        int ok=((ecx>>27)&1u) && ((ecx>>28)&1u) && ((ecx>>12)&1u);
        if (ok) {
            unsigned lo,hi;
            __asm__ volatile("xgetbv" : "=a"(lo),"=d"(hi) : "c"(0u));
            ok=(lo&6u)==6u;
        }
        if (ok) {
            __asm__ volatile("cpuid" : "=a"(eax),"=b"(ebx),"=c"(ecx),"=d"(edx)
                             : "a"(7u),"c"(0u));
            ok=(ebx>>5)&1u;  // AVX2
        }
        cached=ok ? 1 : 0;
    }
    return cached;
}

static float half(const unsigned char *src) {
    unsigned h=src[0]+256u*src[1],e=(h>>10)&31,m=h&1023;
    if (!e) return (h&32768 ? -0x1p-24f : 0x1p-24f)*m;
    union { unsigned u; float f; } v;
    v.u=((h&32768)<<16) | ((e==31 ? 255 : e+112)<<23) | (m<<13);
    return v.f;
}

__attribute__((target("avx2,fma")))
static float hsum256(__m256 v) {
    __m128 lo=_mm256_castps256_ps128(v), hi=_mm256_extractf128_ps(v,1);
    __m128 s=_mm_add_ps(lo,hi);
    s=_mm_hadd_ps(s,s);
    s=_mm_hadd_ps(s,s);
    return _mm_cvtss_f32(s);
}

// 16 packed bytes -> two FP32 vectors of 8 (values still masked/shifted
// by the caller in epi16 form before this conversion).
__attribute__((target("avx2,fma")))
static void cvt16ps(__m256i w, __m256 *lo, __m256 *hi) {
    *lo=_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(w)));
    *hi=_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(w,1)));
}

__attribute__((target("avx2,fma")))
float gg_avx2_dot_q4k(const unsigned char *src, const float *x, int cols) {
    __m256 acc0=_mm256_setzero_ps(), acc1=_mm256_setzero_ps();
    const __m256i fmask=_mm256_set1_epi16(0xF);
    const unsigned char *p=src;
    for (int i=0;i<cols;i+=256,p+=144,x+=256) {
        float scale=half(p),min=half(p+2);
        const unsigned char *s=p+4;
        for (int g=0;g<8;g++) {
            int a=g<4 ? s[g]&63 : (s[g+4]&15) | ((s[g-4]>>6)<<4);
            int b=g<4 ? s[g+4]&63 : (s[g+4]>>4) | ((s[g]>>6)<<4);
            __m256 dv=_mm256_set1_ps(scale*a);
            __m256 ov=_mm256_set1_ps(min*b);
            const unsigned char *q=p+16+32*(g/2);
            int shift=(g%2)*4;
            const float *xg=x+g*32;
            for (int h=0;h<2;h++) {
                __m256i w=_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(q+h*16)));
                if (shift) w=_mm256_srli_epi16(w,shift);
                w=_mm256_and_si256(w,fmask);
                __m256 vlo,vhi;
                cvt16ps(w,&vlo,&vhi);
                __m256 wlo=_mm256_sub_ps(_mm256_mul_ps(vlo,dv),ov);
                __m256 whi=_mm256_sub_ps(_mm256_mul_ps(vhi,dv),ov);
                acc0=_mm256_fmadd_ps(wlo,_mm256_loadu_ps(xg+h*16),acc0);
                acc1=_mm256_fmadd_ps(whi,_mm256_loadu_ps(xg+h*16+8),acc1);
            }
        }
    }
    return hsum256(_mm256_add_ps(acc0,acc1));
}

__attribute__((target("avx2,fma")))
float gg_avx2_dot_q6k(const unsigned char *src, const float *x, int cols) {
    __m256 acc0=_mm256_setzero_ps(), acc1=_mm256_setzero_ps();
    const __m256i fmask=_mm256_set1_epi16(0xF), hmask=_mm256_set1_epi16(0x3);
    const unsigned char *p=src;
    for (int i=0;i<cols;i+=256,p+=210,x+=256) {
        float scale=half(p+208);
        const signed char *s=(const signed char *)(p+192);
        for (int g=0;g<16;g++) {
            __m256 dv=_mm256_set1_ps(scale*s[g]);
            __m256 off32=_mm256_set1_ps(scale*s[g]*32.0f);
            const unsigned char *lo=p+64*(g/8)+16*(g%4);
            const unsigned char *hi=p+128+32*(g/8)+16*(g%2);
            int ls=4*((g/4)%2), hs=2*((g/2)%4);
            __m256i wlo=_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)lo));
            __m256i whi=_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)hi));
            if (ls) wlo=_mm256_srli_epi16(wlo,ls);
            if (hs) whi=_mm256_srli_epi16(whi,hs);
            __m256i w=_mm256_or_si256(_mm256_and_si256(wlo,fmask),
                                      _mm256_slli_epi16(_mm256_and_si256(whi,hmask),4));
            __m256 vlo,vhi;
            cvt16ps(w,&vlo,&vhi);
            const float *xg=x+g*16;
            acc0=_mm256_fmadd_ps(_mm256_sub_ps(_mm256_mul_ps(vlo,dv),off32),
                                 _mm256_loadu_ps(xg),acc0);
            acc1=_mm256_fmadd_ps(_mm256_sub_ps(_mm256_mul_ps(vhi,dv),off32),
                                 _mm256_loadu_ps(xg+8),acc1);
        }
    }
    return hsum256(_mm256_add_ps(acc0,acc1));
}

static const float iq4_xs_levels[16]={
    -127.0f,-104.0f,-83.0f,-65.0f,-49.0f,-35.0f,-22.0f,-10.0f,
    1.0f,13.0f,25.0f,38.0f,53.0f,69.0f,89.0f,113.0f
};

__attribute__((target("avx2,fma"),always_inline))
static inline __m256 iq4_xs_lookup(__m256i idx,__m256 t0,__m256 t1) {
    __m256i low=_mm256_and_si256(idx,_mm256_set1_epi32(7));
    __m256 a=_mm256_permutevar8x32_ps(t0,low);
    __m256 b=_mm256_permutevar8x32_ps(t1,low);
    __m256i high=_mm256_cmpgt_epi32(_mm256_srli_epi32(idx,3),_mm256_setzero_si256());
    return _mm256_blendv_ps(a,b,_mm256_castsi256_ps(high));
}

__attribute__((target("avx2,fma")))
float gg_avx2_dot_iq4_xs(const unsigned char *src, const float *x, int cols) {
    __m256 acc0=_mm256_setzero_ps(),acc1=_mm256_setzero_ps();
    __m256 t0=_mm256_loadu_ps(iq4_xs_levels);
    __m256 t1=_mm256_loadu_ps(iq4_xs_levels+8);
    const __m128i mask15=_mm_set1_epi8(15);
    const unsigned char *p=src;
    for (int i=0;i<cols;i+=256,p+=136,x+=256) {
        float d=half(p);
        for (int g=0;g<8;g++) {
            int lo=(p[4+g/2]>>(4*(g%2)))&15;
            int hi=(p[2+g/4]>>(2*(g%4)))&3;
            __m256 scale=_mm256_set1_ps(d*(float)(lo+16*hi-32));
            __m128i bytes=_mm_loadu_si128((const __m128i *)(p+8+16*g));
            __m128i low=_mm_and_si128(bytes,mask15);
            __m128i high=_mm_and_si128(_mm_srli_epi16(bytes,4),mask15);
            const float *xg=x+32*g;
            __m256i idx0=_mm256_cvtepu8_epi32(low);
            __m256i idx1=_mm256_cvtepu8_epi32(_mm_srli_si128(low,8));
            __m256 v0=iq4_xs_lookup(idx0,t0,t1);
            __m256 v1=iq4_xs_lookup(idx1,t0,t1);
            __m256 h0=iq4_xs_lookup(_mm256_cvtepu8_epi32(high),t0,t1);
            __m256 h1=iq4_xs_lookup(_mm256_cvtepu8_epi32(_mm_srli_si128(high,8)),t0,t1);
            acc0=_mm256_fmadd_ps(_mm256_mul_ps(v0,scale),_mm256_loadu_ps(xg),acc0);
            acc1=_mm256_fmadd_ps(_mm256_mul_ps(v1,scale),_mm256_loadu_ps(xg+8),acc1);
            acc0=_mm256_fmadd_ps(_mm256_mul_ps(h0,scale),_mm256_loadu_ps(xg+16),acc0);
            acc1=_mm256_fmadd_ps(_mm256_mul_ps(h1,scale),_mm256_loadu_ps(xg+24),acc1);
        }
    }
    return hsum256(_mm256_add_ps(acc0,acc1));
}

__attribute__((target("avx2,fma")))
float gg_avx2_dot_q8_0(const unsigned char *src, const float *x, int cols) {
    __m256 acc0=_mm256_setzero_ps(), acc1=_mm256_setzero_ps();
    const unsigned char *p=src;
    for (int i=0;i<cols;i+=32,p+=34,x+=32) {
        __m256 sv=_mm256_set1_ps(half(p));
        __m256 vlo,vhi;
        cvt16ps(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(p+2))),&vlo,&vhi);
        acc0=_mm256_fmadd_ps(_mm256_mul_ps(vlo,sv),_mm256_loadu_ps(x),acc0);
        acc1=_mm256_fmadd_ps(_mm256_mul_ps(vhi,sv),_mm256_loadu_ps(x+8),acc1);
        cvt16ps(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(p+18))),&vlo,&vhi);
        acc0=_mm256_fmadd_ps(_mm256_mul_ps(vlo,sv),_mm256_loadu_ps(x+16),acc0);
        acc1=_mm256_fmadd_ps(_mm256_mul_ps(vhi,sv),_mm256_loadu_ps(x+24),acc1);
    }
    return hsum256(_mm256_add_ps(acc0,acc1));
}

__attribute__((target("avx2,fma")))
float gg_avx2_dot_q4_01(const unsigned char *src, const float *x, int cols, int affine) {
    __m256 acc0=_mm256_setzero_ps(), acc1=_mm256_setzero_ps();
    const __m256i fmask=_mm256_set1_epi16(0xF);
    int stride=affine ? 20 : 18;
    const unsigned char *p=src;
    for (int i=0;i<cols;i+=32,p+=stride,x+=32) {
        float sc=half(p);
        __m256 sv=_mm256_set1_ps(sc);
        // Non-affine Q4_0 stores nibbles biased by 8 (see gg_unpack).
        __m256 mv=_mm256_set1_ps(affine ? half(p+2) : -8.0f*sc);
        const unsigned char *q=p+2+2*affine;
        __m256i w=_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)q));
        __m256i wlo=_mm256_and_si256(w,fmask);
        __m256i whi=_mm256_and_si256(_mm256_srli_epi16(w,4),fmask);
        __m256 vlo,vhi;
        cvt16ps(wlo,&vlo,&vhi);
        acc0=_mm256_fmadd_ps(_mm256_fmadd_ps(vlo,sv,mv),_mm256_loadu_ps(x),acc0);
        acc1=_mm256_fmadd_ps(_mm256_fmadd_ps(vhi,sv,mv),_mm256_loadu_ps(x+8),acc1);
        cvt16ps(whi,&vlo,&vhi);
        acc0=_mm256_fmadd_ps(_mm256_fmadd_ps(vlo,sv,mv),_mm256_loadu_ps(x+16),acc0);
        acc1=_mm256_fmadd_ps(_mm256_fmadd_ps(vhi,sv,mv),_mm256_loadu_ps(x+24),acc1);
    }
    return hsum256(_mm256_add_ps(acc0,acc1));
}

__attribute__((target("avx2,fma")))
void gg_avx2_dot4_q4k(const unsigned char *src, const float *x, int cols, float out[4]) {
    __m256 acc[4][2];
    for (int t=0;t<4;t++) acc[t][0]=acc[t][1]=_mm256_setzero_ps();
    const __m256i fmask=_mm256_set1_epi16(0xF);
    const unsigned char *p=src;
    for (int i=0;i<cols;i+=256,p+=144,x+=256) {
        float scale=half(p),min=half(p+2);
        const unsigned char *s=p+4;
        for (int g=0;g<8;g++) {
            int a=g<4 ? s[g]&63 : (s[g+4]&15) | ((s[g-4]>>6)<<4);
            int b=g<4 ? s[g+4]&63 : (s[g+4]>>4) | ((s[g]>>6)<<4);
            __m256 dv=_mm256_set1_ps(scale*a);
            __m256 ov=_mm256_set1_ps(min*b);
            const unsigned char *q=p+16+32*(g/2);
            int shift=(g%2)*4;
            for (int h=0;h<2;h++) {
                __m256i w=_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(q+h*16)));
                if (shift) w=_mm256_srli_epi16(w,shift);
                w=_mm256_and_si256(w,fmask);
                __m256 vlo,vhi;
                cvt16ps(w,&vlo,&vhi);
                __m256 wlo=_mm256_sub_ps(_mm256_mul_ps(vlo,dv),ov);
                __m256 whi=_mm256_sub_ps(_mm256_mul_ps(vhi,dv),ov);
                const float *xg=x+g*32+h*16;
                for (int t=0;t<4;t++) {
                    const float *xt=xg+(long)t*cols;
                    acc[t][0]=_mm256_fmadd_ps(wlo,_mm256_loadu_ps(xt),acc[t][0]);
                    acc[t][1]=_mm256_fmadd_ps(whi,_mm256_loadu_ps(xt+8),acc[t][1]);
                }
            }
        }
    }
    for (int t=0;t<4;t++) out[t]=hsum256(_mm256_add_ps(acc[t][0],acc[t][1]));
}

__attribute__((target("avx2,fma")))
void gg_avx2_dot4_q6k(const unsigned char *src, const float *x, int cols, float out[4]) {
    __m256 acc[4][2];
    for (int t=0;t<4;t++) acc[t][0]=acc[t][1]=_mm256_setzero_ps();
    const __m256i fmask=_mm256_set1_epi16(0xF), hmask=_mm256_set1_epi16(0x3);
    const unsigned char *p=src;
    for (int i=0;i<cols;i+=256,p+=210,x+=256) {
        float scale=half(p+208);
        const signed char *s=(const signed char *)(p+192);
        for (int g=0;g<16;g++) {
            __m256 dv=_mm256_set1_ps(scale*s[g]);
            __m256 off32=_mm256_set1_ps(scale*s[g]*32.0f);
            const unsigned char *lo=p+64*(g/8)+16*(g%4);
            const unsigned char *hi=p+128+32*(g/8)+16*(g%2);
            int ls=4*((g/4)%2), hs=2*((g/2)%4);
            __m256i wlo=_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)lo));
            __m256i whi=_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)hi));
            if (ls) wlo=_mm256_srli_epi16(wlo,ls);
            if (hs) whi=_mm256_srli_epi16(whi,hs);
            __m256i w=_mm256_or_si256(_mm256_and_si256(wlo,fmask),
                                      _mm256_slli_epi16(_mm256_and_si256(whi,hmask),4));
            __m256 vlo,vhi;
            cvt16ps(w,&vlo,&vhi);
            __m256 wlo_ps=_mm256_sub_ps(_mm256_mul_ps(vlo,dv),off32);
            __m256 whi_ps=_mm256_sub_ps(_mm256_mul_ps(vhi,dv),off32);
            const float *xg=x+g*16;
            for (int t=0;t<4;t++) {
                const float *xt=xg+(long)t*cols;
                acc[t][0]=_mm256_fmadd_ps(wlo_ps,_mm256_loadu_ps(xt),acc[t][0]);
                acc[t][1]=_mm256_fmadd_ps(whi_ps,_mm256_loadu_ps(xt+8),acc[t][1]);
            }
        }
    }
    for (int t=0;t<4;t++) out[t]=hsum256(_mm256_add_ps(acc[t][0],acc[t][1]));
}

__attribute__((target("avx2,f16c")))
static int f16c_available(void) {
    unsigned eax,ebx,ecx,edx;
    __asm__ volatile("cpuid" : "=a"(eax),"=b"(ebx),"=c"(ecx),"=d"(edx) : "a"(1u),"c"(0u));
    return ((ecx>>29)&1u) && gg_avx2_available();
}

__attribute__((target("avx2,f16c")))
int gg_f16_expand(const unsigned char *src, float *out, int width, int bf16) {
    static int cached=-1;
    if (cached<0) cached=f16c_available() ? 1 : 0;
    if (!cached) return 0;
    int i=0;
    for (;i+8<=width;i+=8,src+=16) {
        if (bf16) {
            __m256i w=_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)src));
            _mm256_storeu_ps(out+i,_mm256_castsi256_ps(_mm256_slli_epi32(w,16)));
        } else {
            _mm256_storeu_ps(out+i,_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)src)));
        }
    }
    for (;i<width;i++,src+=2) {
        if (bf16) {
            union { unsigned u; float f; } v;
            v.u=((unsigned)src[0]<<16)|((unsigned)src[1]<<24);
            out[i]=v.f;
        } else out[i]=half(src);
    }
    return 1;
}

__attribute__((target("avx2,f16c")))
int gg_f16_pack(const float *src, unsigned short *dst, int n) {
    static int cached=-1;
    if (cached<0) cached=f16c_available() ? 1 : 0;
    if (!cached) return 0;
    int i=0;
    for (;i+8<=n;i+=8,src+=8,dst+=8)
        _mm_storeu_si128((__m128i *)dst,_mm256_cvtps_ph(_mm256_loadu_ps(src),_MM_FROUND_TO_NEAREST_INT));
    for (;i<n;i++,src++,dst++) {
        union { float f; unsigned u; } v;
        v.f=*src;
        unsigned sign=(v.u>>16)&32768,u=v.u&0x7fffffff;
        if (u>=0x47800000) *dst=(unsigned short)(sign|(u>0x7f800000 ? 0x7e00 : 0x7c00));
        else if (u<0x33000000) *dst=(unsigned short)sign;
        else if (u<0x38800000) {
            unsigned shift=126-(u>>23),mant=(u&0x7fffff)|0x800000;
            *dst=(unsigned short)(sign|((mant+((1u<<(shift-1))-1)+((mant>>shift)&1))>>shift));
        } else *dst=(unsigned short)(sign|((u-0x38000000+4095+((u>>13)&1))>>13));
    }
    return 1;
}

__attribute__((target("avx2,fma")))
float gg_f32_dot(const float *a, const float *b, int n) {
    if (!gg_avx2_available()) {
        float s=0.0f;
        for (int i=0;i<n;i++) s+=a[i]*b[i];
        return s;
    }
    __m256 s0=_mm256_setzero_ps(),s1=_mm256_setzero_ps();
    __m256 s2=_mm256_setzero_ps(),s3=_mm256_setzero_ps();
    int i=0;
    for (;i+32<=n;i+=32) {
        s0=_mm256_fmadd_ps(_mm256_loadu_ps(a+i),_mm256_loadu_ps(b+i),s0);
        s1=_mm256_fmadd_ps(_mm256_loadu_ps(a+i+8),_mm256_loadu_ps(b+i+8),s1);
        s2=_mm256_fmadd_ps(_mm256_loadu_ps(a+i+16),_mm256_loadu_ps(b+i+16),s2);
        s3=_mm256_fmadd_ps(_mm256_loadu_ps(a+i+24),_mm256_loadu_ps(b+i+24),s3);
    }
    for (;i+8<=n;i+=8)
        s0=_mm256_fmadd_ps(_mm256_loadu_ps(a+i),_mm256_loadu_ps(b+i),s0);
    float s=hsum256(_mm256_add_ps(_mm256_add_ps(s0,s1),_mm256_add_ps(s2,s3)));
    for (;i<n;i++) s+=a[i]*b[i];
    return s;
}

__attribute__((target("avx2,fma")))
void gg_fmadd_into(float *y, const float *x, float sy, float w, int n) {
    if (!gg_avx2_available()) {
        for (int i=0;i<n;i++) y[i]=y[i]*sy+w*x[i];
        return;
    }
    __m256 sv=_mm256_set1_ps(sy),wv=_mm256_set1_ps(w);
    int i=0;
    for (;i+8<=n;i+=8)
        _mm256_storeu_ps(y+i,_mm256_fmadd_ps(_mm256_loadu_ps(x+i),wv,
            _mm256_mul_ps(_mm256_loadu_ps(y+i),sv)));
    for (;i<n;i++) y[i]=y[i]*sy+w*x[i];
}

__attribute__((target("avx2,fma")))
void gg_axpy(float *y, const float *x, float w, int n) {
    if (!gg_avx2_available()) {
        for (int i=0;i<n;i++) y[i]+=w*x[i];
        return;
    }
    __m256 wv=_mm256_set1_ps(w);
    int i=0;
    for (;i+8<=n;i+=8)
        _mm256_storeu_ps(y+i,_mm256_fmadd_ps(_mm256_loadu_ps(x+i),wv,_mm256_loadu_ps(y+i)));
    for (;i<n;i++) y[i]+=w*x[i];
}

__attribute__((target("avx2,fma,f16c")))
static void attend_row_f16(const float *qbase,int qstep,int g,int d,
                           const unsigned short *key16,const unsigned short *val16,
                           float scale,float *peak,float *mass,float *y,int ystride) {
    float key[256],val[256],z[16],wv[16];
    int fresh[16];
    int i=0;
    for (;i+8<=d;i+=8) {
        _mm256_storeu_ps(key+i,_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(key16+i))));
        _mm256_storeu_ps(val+i,_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(val16+i))));
    }
    for (;i<d;i++) {
        key[i]=half((const unsigned char *)(key16+i));
        val[i]=half((const unsigned char *)(val16+i));
    }
    // Phase 1: all scores (pure vector, no libm call in between).
    for (int k=0;k<g;k++) {
        const float *q=qbase+(long)k*qstep;
        __m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0;
        int j=0;
        for (;j+32<=d;j+=32) {
            s0=_mm256_fmadd_ps(_mm256_loadu_ps(q+j),_mm256_loadu_ps(key+j),s0);
            s1=_mm256_fmadd_ps(_mm256_loadu_ps(q+j+8),_mm256_loadu_ps(key+j+8),s1);
            s2=_mm256_fmadd_ps(_mm256_loadu_ps(q+j+16),_mm256_loadu_ps(key+j+16),s2);
            s3=_mm256_fmadd_ps(_mm256_loadu_ps(q+j+24),_mm256_loadu_ps(key+j+24),s3);
        }
        for (;j+8<=d;j+=8)
            s0=_mm256_fmadd_ps(_mm256_loadu_ps(q+j),_mm256_loadu_ps(key+j),s0);
        float v=hsum256(_mm256_add_ps(_mm256_add_ps(s0,s1),_mm256_add_ps(s2,s3)));
        for (;j<d;j++) v+=q[j]*key[j];
        z[k]=v*scale;
    }
    // Phase 2: softmax scalars and expf calls.
    for (int k=0;k<g;k++) {
        float pk=peak[k];
        if (z[k]>pk) {
            float old=expf(pk-z[k]);
            mass[k]=mass[k]*old+1.0f;
            peak[k]=z[k];
            wv[k]=old;
            fresh[k]=1;
        } else {
            float w=expf(z[k]-pk);
            mass[k]+=w;
            wv[k]=w;
            fresh[k]=0;
        }
    }
    // Phase 3: vector update of all heads without calls.
    for (int k=0;k<g;k++) {
        float *yk=y+(long)k*ystride;
        int t=0;
        if (fresh[k]) {
            __m256 sv=_mm256_set1_ps(wv[k]);
            for (;t+8<=d;t+=8)
                _mm256_storeu_ps(yk+t,_mm256_fmadd_ps(_mm256_loadu_ps(yk+t),sv,_mm256_loadu_ps(val+t)));
            for (;t<d;t++) yk[t]=yk[t]*wv[k]+val[t];
        } else {
            __m256 wv_=_mm256_set1_ps(wv[k]);
            for (;t+8<=d;t+=8)
                _mm256_storeu_ps(yk+t,_mm256_fmadd_ps(_mm256_loadu_ps(val+t),wv_,_mm256_loadu_ps(yk+t)));
            for (;t<d;t++) yk[t]+=wv[k]*val[t];
        }
    }
}

void gg_attend_row(const float *qbase,int qstep,int g,int d,
                   const unsigned short *key16,const unsigned short *val16,
                   float scale,float *peak,float *mass,float *y,int ystride) {
    static int cached=0;
    int v=__atomic_load_n(&cached,__ATOMIC_RELAXED);
    if (!v) {
        v=f16c_available() ? 1 : 2;
        __atomic_store_n(&cached,v,__ATOMIC_RELAXED);
    }
    if (v==1)
        attend_row_f16(qbase,qstep,g,d,key16,val16,scale,peak,mass,y,ystride);
    else
        attend_row_scalar(qbase,qstep,g,d,key16,val16,scale,peak,mass,y,ystride);
}

__attribute__((target("avx2,fma")))
static void attend_f32_avx2(const float *q,const float *keys,const float *values,
                            float *scores,float *y,int visible,int width,int stride,
                            int first,int capacity) {
    long limit=(long)capacity*stride;
    long start=(long)(first % capacity)*stride;
    long off=start;
    float peak=-1e30f;
    for (int t=0;t<visible;t++) {
        const float *k=keys+off;
        __m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0;
        int j=0;
        for (;j+32<=width;j+=32) {
            s0=_mm256_fmadd_ps(_mm256_loadu_ps(q+j),_mm256_loadu_ps(k+j),s0);
            s1=_mm256_fmadd_ps(_mm256_loadu_ps(q+j+8),_mm256_loadu_ps(k+j+8),s1);
            s2=_mm256_fmadd_ps(_mm256_loadu_ps(q+j+16),_mm256_loadu_ps(k+j+16),s2);
            s3=_mm256_fmadd_ps(_mm256_loadu_ps(q+j+24),_mm256_loadu_ps(k+j+24),s3);
        }
        for (;j+8<=width;j+=8)
            s0=_mm256_fmadd_ps(_mm256_loadu_ps(q+j),_mm256_loadu_ps(k+j),s0);
        float dot=hsum256(_mm256_add_ps(_mm256_add_ps(s0,s1),_mm256_add_ps(s2,s3)));
        for (;j<width;j++) dot+=q[j]*k[j];
        scores[t]=dot;
        if (dot>peak) peak=dot;
        off+=stride; if (off==limit) off=0;
    }
    if (visible<=0) {
        for (int j=0;j<width;j++) y[j]=0.0f;
        return;
    }
    float mass=0;
    for (int t=0;t<visible;t++) {
        float w=expf(scores[t]-peak);
        scores[t]=w;
        mass+=w;
    }
    int j0=0;
    for (;j0+64<=width;j0+=64) {
        off=start;
        float w0=scores[0];
        const float *v0=values+off+j0;
        __m256 w0v=_mm256_set1_ps(w0);
        __m256 a0=_mm256_mul_ps(w0v,_mm256_loadu_ps(v0));
        __m256 a1=_mm256_mul_ps(w0v,_mm256_loadu_ps(v0+8));
        __m256 a2=_mm256_mul_ps(w0v,_mm256_loadu_ps(v0+16));
        __m256 a3=_mm256_mul_ps(w0v,_mm256_loadu_ps(v0+24));
        __m256 a4=_mm256_mul_ps(w0v,_mm256_loadu_ps(v0+32));
        __m256 a5=_mm256_mul_ps(w0v,_mm256_loadu_ps(v0+40));
        __m256 a6=_mm256_mul_ps(w0v,_mm256_loadu_ps(v0+48));
        __m256 a7=_mm256_mul_ps(w0v,_mm256_loadu_ps(v0+56));
        for (int t=1;t<visible;t++) {
            off+=stride; if (off==limit) off=0;
            __m256 wv=_mm256_set1_ps(scores[t]);
            const float *vp=values+off+j0;
            a0=_mm256_fmadd_ps(_mm256_loadu_ps(vp),wv,a0);
            a1=_mm256_fmadd_ps(_mm256_loadu_ps(vp+8),wv,a1);
            a2=_mm256_fmadd_ps(_mm256_loadu_ps(vp+16),wv,a2);
            a3=_mm256_fmadd_ps(_mm256_loadu_ps(vp+24),wv,a3);
            a4=_mm256_fmadd_ps(_mm256_loadu_ps(vp+32),wv,a4);
            a5=_mm256_fmadd_ps(_mm256_loadu_ps(vp+40),wv,a5);
            a6=_mm256_fmadd_ps(_mm256_loadu_ps(vp+48),wv,a6);
            a7=_mm256_fmadd_ps(_mm256_loadu_ps(vp+56),wv,a7);
        }
        __m256 mv=_mm256_set1_ps(mass);
        _mm256_storeu_ps(y+j0,_mm256_div_ps(a0,mv));
        _mm256_storeu_ps(y+j0+8,_mm256_div_ps(a1,mv));
        _mm256_storeu_ps(y+j0+16,_mm256_div_ps(a2,mv));
        _mm256_storeu_ps(y+j0+24,_mm256_div_ps(a3,mv));
        _mm256_storeu_ps(y+j0+32,_mm256_div_ps(a4,mv));
        _mm256_storeu_ps(y+j0+40,_mm256_div_ps(a5,mv));
        _mm256_storeu_ps(y+j0+48,_mm256_div_ps(a6,mv));
        _mm256_storeu_ps(y+j0+56,_mm256_div_ps(a7,mv));
    }
    for (;j0<width;j0++) {
        off=start;
        float acc=scores[0]*values[off+j0];
        for (int t=1;t<visible;t++) {
            off+=stride; if (off==limit) off=0;
            acc+=scores[t]*values[off+j0];
        }
        y[j0]=acc/mass;
    }
}

void gg_attend_f32(const float *q,const float *keys,const float *values,
                   float *scores,float *y,int visible,int width,int stride,
                   int first,int capacity) {
    if (gg_avx2_available())
        attend_f32_avx2(q,keys,values,scores,y,visible,width,stride,first,capacity);
    else
        attend_f32_scalar(q,keys,values,scores,y,visible,width,stride,first,capacity);
}

void gg_prefetch(const void *p) {
    _mm_prefetch((const char *)p,_MM_HINT_T0);
}

// ---------------------------------------------------------------------------
// Batched packed-weight GEMM for prompt prefill.
//
// Y[t*rows+r] = sum_j dequantised(W[r][j]) * X[t*cols+j]
//
// The per-row dot kernels above dequantise each packed block once per
// group of eight activations and are fine for decode, but a prompt chunk
// streams every weight matrix once for up to 256 positions, so the
// dequantisation is repeated far more often than the arithmetic it feeds.
// Here each packed weight is expanded exactly once, into a small
// L1-resident panel, and the reduction is a register-blocked FMA loop.
//
// Layout note: the accumulators live in registers across the whole
// reduction block and the internal result is kept as [rows][tokens] so
// every store is contiguous. One transpose at the end produces the
// caller's [tokens][rows] layout. Getting this wrong (a large
// accumulator that is read and written per microkernel call) measured
// slower than the per-row kernels, so the structure is deliberate.
// ---------------------------------------------------------------------------

enum { GG_MR=12, GG_NV=2, GG_KC=512 };  // 12 rows x 32 tokens per register tile

__attribute__((target("avx512f,avx512bw,avx512dq")))
static void gg_dequant_q4k_block(const unsigned char *W,long wstride,int r0,int mr,
                                 int jc,int kc,float *out) {
    const __m512i nmask=_mm512_set1_epi16(0x0F0F);
    for (int m=0;m<mr;m++) {
        const unsigned char *pb=W+(long)(r0+m)*wstride+(long)(jc/256)*144;
        float *ob=out+(long)m*kc;
        for (int i=0;i<kc;i+=256,pb+=144,ob+=256) {
            float scale=half(pb),min=half(pb+2);
            const unsigned char *s=pb+4;
            for (int g=0;g<8;g++) {
                int a=g<4 ? s[g]&63 : (s[g+4]&15) | ((s[g-4]>>6)<<4);
                int b=g<4 ? s[g+4]&63 : (s[g+4]>>4) | ((s[g]>>6)<<4);
                __m512 dv=_mm512_set1_ps(scale*a), ov=_mm512_set1_ps(min*b);
                const unsigned char *q=pb+16+32*(g/2);
                int sh=(g%2)*4;
                __m512i w=_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)q));
                if (sh) w=_mm512_and_si512(_mm512_srli_epi16(w,4),nmask);
                else    w=_mm512_and_si512(w,nmask);
                __m512 lo=_mm512_sub_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(w))),dv),ov);
                __m512 hi=_mm512_sub_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(w,1))),dv),ov);
                _mm512_storeu_ps(ob+g*32,lo);
                _mm512_storeu_ps(ob+g*32+16,hi);
            }
        }
    }
}

// Q6_K superblock (210 bytes per 256 values): 128 low-nibble bytes, 64
// high-bit bytes, 16 signed scales, one FP16 block scale. Mirrors
// q6_block() in ggml.c, which is the scalar reference.
__attribute__((target("avx512f,avx512bw,avx512dq")))
static void gg_dequant_q6k_block(const unsigned char *W,long wstride,int r0,int mr,
                                 int jc,int kc,float *out) {
    const __m512i mask15=_mm512_set1_epi32(15);
    const __m512i c3=_mm512_set1_epi32(3),c12=_mm512_set1_epi32(12);
    const __m512i c48=_mm512_set1_epi32(48),c192=_mm512_set1_epi32(192);
    const __m512i k32=_mm512_set1_epi32(32);
    for (int m=0;m<mr;m++) {
        const unsigned char *pb=W+(long)(r0+m)*wstride+(long)(jc/256)*210;
        float *ob=out+(long)m*kc;
        for (int i=0;i<kc;i+=256,pb+=210,ob+=256) {
            float scale=half(pb+208);
            const signed char *sc=(const signed char *)(pb+192);
            for (int g=0;g<4;g++) {
                const unsigned char *lo=pb+64*(g/2)+16*(g%2);
                const unsigned char *hi=pb+128+16*g;
                const signed char *s=sc+8*(g/2)+g%2;
                float *y=ob+128*(g/2)+16*(g%2);
                __m512 d0=_mm512_set1_ps(scale*s[0]);
                __m512 d1=_mm512_set1_ps(scale*s[2]);
                __m512 d2=_mm512_set1_ps(scale*s[4]);
                __m512 d3=_mm512_set1_ps(scale*s[6]);
                __m512i a=_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)lo));
                __m512i b=_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(lo+32)));
                __m512i c=_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)hi));
                __m512i v0=_mm512_sub_epi32(_mm512_or_si512(_mm512_and_si512(a,mask15),
                    _mm512_slli_epi32(_mm512_and_si512(c,c3),4)),k32);
                __m512i v1=_mm512_sub_epi32(_mm512_or_si512(_mm512_and_si512(b,mask15),
                    _mm512_slli_epi32(_mm512_and_si512(c,c12),2)),k32);
                __m512i v2=_mm512_sub_epi32(_mm512_or_si512(_mm512_srli_epi32(a,4),
                    _mm512_and_si512(c,c48)),k32);
                __m512i v3=_mm512_sub_epi32(_mm512_or_si512(_mm512_srli_epi32(b,4),
                    _mm512_srli_epi32(_mm512_and_si512(c,c192),2)),k32);
                _mm512_storeu_ps(y,_mm512_mul_ps(d0,_mm512_cvtepi32_ps(v0)));
                _mm512_storeu_ps(y+32,_mm512_mul_ps(d1,_mm512_cvtepi32_ps(v1)));
                _mm512_storeu_ps(y+64,_mm512_mul_ps(d2,_mm512_cvtepi32_ps(v2)));
                _mm512_storeu_ps(y+96,_mm512_mul_ps(d3,_mm512_cvtepi32_ps(v3)));
            }
        }
    }
}

// Register tiles of MR rows by GG_NV*16 tokens, accumulated over kc.
// Both dimensions are compile-time constants on purpose: with a runtime
// bound the accumulator array is spilled to the stack and the kernel runs
// several times slower. Real row counts are rarely multiples of 12, so
// every smaller height is generated too and a block is decomposed into
// these. An earlier version sent the remainder to a scalar loop, which
// cost roughly 85x more per element than the vector path and turned a
// 2.5x kernel win into an end-to-end regression.
//
// `fresh` is set on the first column block: the result is stored
// outright, so Yt never needs to be zeroed between calls.
#define GG_MKERNEL(MR) \
__attribute__((target("avx512f,avx512bw,avx512dq"))) \
static void gg_micro_##MR##x32(const float *Apack,const float *Bp,float *Yt, \
                                int kc,int nt,int r0,int t0,int fresh) { \
    __m512 a[MR][GG_NV]; \
    for (int m=0;m<MR;m++) for (int v=0;v<GG_NV;v++) a[m][v]=_mm512_setzero_ps(); \
    for (int j=0;j<kc;j++) { \
        const float *bp=Bp+(long)j*nt+t0; \
        __m512 x[GG_NV]; \
        for (int v=0;v<GG_NV;v++) x[v]=_mm512_loadu_ps(bp+v*16); \
        for (int m=0;m<MR;m++) { \
            __m512 w=_mm512_set1_ps(Apack[(long)m*kc+j]); \
            for (int v=0;v<GG_NV;v++) a[m][v]=_mm512_fmadd_ps(w,x[v],a[m][v]); \
        } \
    } \
    for (int m=0;m<MR;m++) { \
        float *dst=Yt+(long)(r0+m)*nt+t0; \
        for (int v=0;v<GG_NV;v++) { \
            if (fresh) _mm512_storeu_ps(dst+v*16,a[m][v]); \
            else _mm512_storeu_ps(dst+v*16,_mm512_add_ps(_mm512_loadu_ps(dst+v*16),a[m][v])); \
        } \
    } \
}

GG_MKERNEL(12)
GG_MKERNEL(8)
GG_MKERNEL(4)
GG_MKERNEL(2)
GG_MKERNEL(1)

typedef void (*GgMk)(const float*,const float*,float*,int,int,int,int,int);
// Largest tile height that fits the remaining rows.
static GgMk gg_pick(int mr,int *take) {
    if (mr>=12) { *take=12; return gg_micro_12x32; }
    if (mr>=8)  { *take=8;  return gg_micro_8x32;  }
    if (mr>=4)  { *take=4;  return gg_micro_4x32;  }
    if (mr>=2)  { *take=2;  return gg_micro_2x32;  }
    *take=1; return gg_micro_1x32;
}

// Dequantised weight panel, one slice per lane. Plain statics rather than
// _Thread_local on purpose: this file is linked by CFabric, whose linker
// does not accept thread-local relocations. It is safe because the lane
// pool is synchronous - every lane is inside gg_gemm_rows until the
// dispatch returns, so no other projection can be using this buffer.
enum { GG_MAX_LANES=16 };
static float *gg_apack;
static long gg_apack_cap;

static int gg_reserve(float **p,long *cap,long need) {
    if (*cap>=need) return 1;
    free(*p);
    *p=malloc((size_t)need*sizeof(float));
    *cap=*p ? need : 0;
    return *p!=NULL;
}

// Correct path for a partial token block. Only reachable when the caller
// asks for fewer than 32 activations; gg_gemm_begin pads the tile up to a
// multiple of 32, so this is a safety net rather than a hot path.
__attribute__((target("avx512f,avx512bw,avx512dq")))
static void gg_tail_block(const float *Apack,const float *Bp,float *Yt,
                          int mr,int kc,int nt,int r0,int t0,int tb,int fresh) {
    for (int m=0;m<mr;m++) {
        float *dst=Yt+(long)(r0+m)*nt+t0;
        for (int q=0;q<tb;q++) {
            float sum=0;
            for (int j=0;j<kc;j++) sum+=Apack[(long)m*kc+j]*Bp[(long)j*nt+t0+q];
            dst[q]=fresh ? sum : dst[q]+sum;
        }
    }
}


// ---------------------------------------------------------------------------
// Integer path: packed Q4_K/Q6_K weights x 8-bit activations.
//
// The FP32 kernel spends every dot on FMA at the core's FP32 rate. Here
// the weight nibbles stay packed and activations are quantised once per
// projection into 8-bit blocks, so the dot product is integer: vpdpbusd
// multiplies 64 unsigned weight bytes by 64 signed activation bytes per
// instruction (4 MACs per 32-bit lane).
//
// Activations are laid out for the kernel rather than the caller: a
// 16-token tile and a 4-column group form one 64-byte vector, lane t
// holding token t's four activation bytes. A weight 4-byte group is
// broadcast into all 16 lanes, so one vpdpbusd produces a dot of the
// same four weight columns against 16 tokens at once. Weight bytes are
// unpacked once per (row, 256-column block) into a small L1 panel and
// reused across every token tile.
//
// Per 256-column block each row also has group scales/mins (Q4_K: 8
// groups of 32; Q6_K: 16 groups of 16), applied in int32 before the
// block scale (float) is folded into the float output accumulator.
// ---------------------------------------------------------------------------

int gg_avx512_available(void);

// CPUID leaf 7: ECX[11] = AVX512_VNNI, EBX[31] = AVX512VL.
static int gg_avx512_vnni_available(void) {
    static int cached=-1;
    if (cached>=0) return cached;
    cached=0;
    if (!gg_avx512_available()) return 0;
    unsigned eax,ebx,ecx,edx;
    __asm__ volatile("cpuid" : "=a"(eax),"=b"(ebx),"=c"(ecx),"=d"(edx)
                     : "a"(7u),"c"(0u));
    if (((ecx>>11)&1u) && ((ebx>>31)&1u)) cached=1;
    return cached;
}

static int gg_reserve_b(void **p,long *cap,long bytes) {
    if (*cap>=bytes) return 1;
    free(*p);
    *p=malloc((size_t)bytes);
    *cap=*p ? bytes : 0;
    return *p!=NULL;
}

enum { GG_IT=16, GG_IR=4 };

// Quantise X [nt][cols] into the tiled int8 layout. Tasks are
// (token tile, 256-column block). For type Q4_K the per-token group sums
// are over 32 columns (8 groups); for Q6_K over 16 columns (16 groups).
// Q4_K keeps signed activation bytes and multiplies them against unsigned
// nibbles. Q6_K shifts its bytes by +128 so the unsigned activation can be
// fed as the first VNNI operand against signed weights (value - 32); the
// constant offset becomes a per-row correction in gg_int_rows().
__attribute__((target("avx512f,avx512bw,avx512dq")))
static void gg_quant_q8_rows(void *arg,int lane,int lanes) {
    GgGemm *g=arg;
    int cols=g->cols,nb=g->nb,ntt=g->ntt,nt=g->nt_real;
    const float *X=g->X;
    signed char *q8=g->ws->q8;
    float *qd=g->ws->qd;
    int *qs=g->ws->qs;
    int isq6=g->type==GG_Q6_K;
    int tasks=ntt*nb;
    signed char tmp[16*256];
    for (int task=lane;task<tasks;task+=lanes) {
        int tt=task/nb,b=task%nb;
        int bcol=b*256;
        signed char *qt=q8+(long)task*4096;
        float *dtout=qd+(long)task*16;
        int *st=qs+(long)task*256;
        for (int ti=0;ti<16;ti++) {
            int t=tt*16+ti;
            signed char *row=tmp+ti*256;
            if (t>=nt) {
                memset(row,0,256);
                dtout[ti]=0.0f;
                for (int gg=0;gg<16;gg++) st[gg*16+ti]=0;
                continue;
            }
            const float *xp=X+(long)t*cols+bcol;
            __m512 mx=_mm512_setzero_ps();
            for (int j=0;j<256;j+=16) {
                __m512 v=_mm512_loadu_ps(xp+j);
                mx=_mm512_max_ps(mx,_mm512_andnot_ps(_mm512_set1_ps(-0.0f),v));
            }
            float amax=_mm512_reduce_max_ps(mx);
            float d=amax/127.0f;
            float inv=amax>0.0f ? 127.0f/amax : 0.0f;
            dtout[ti]=d;
            __m512 vinv=_mm512_set1_ps(inv);
            for (int j=0;j<256;j+=16) {
                __m512 v=_mm512_mul_ps(_mm512_loadu_ps(xp+j),vinv);
                __m128i b8=_mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(v));
                _mm_storeu_si128((__m128i *)(row+j),b8);
            }
            if (!isq6) {
                for (int gg=0;gg<8;gg++) {
                    int s=0;
                    for (int j=0;j<32;j++) s+=row[gg*32+j];
                    st[gg*16+ti]=s;
                }
            } else {
                for (int gg=0;gg<16;gg++) {
                    int s=0;
                    for (int j=0;j<16;j++) s+=row[gg*16+j];
                    st[gg*16+ti]=s;
                }
            }
        }
        // Transpose 16x256 bytes into 64 steps of (16 tokens x 4 columns).
        __m512i idx=_mm512_setr_epi32(0,256,512,768,1024,1280,1536,1792,
                                      2048,2304,2560,2816,3072,3328,3584,3840);
        for (int s=0;s<64;s++) {
            __m512i v=_mm512_i32gather_epi32(idx,tmp+s*4,1);
            if (isq6) v=_mm512_add_epi8(v,_mm512_set1_epi8((char)0x80));
            _mm512_storeu_si512((void *)(qt+(long)s*64),v);
        }
    }
}

static int gg_hsum16_u8(__m128i v) {
    __m128i sad=_mm_sad_epu8(v,_mm_setzero_si128());
    return (int)(_mm_cvtsi128_si64(sad)+_mm_cvtsi128_si64(_mm_srli_si128(sad,8)));
}

// Unpack a Q4_K 256-value block into linear unsigned nibbles (0..15),
// the 8 group scales/mins (0..63) and the FP16 block scales.
__attribute__((target("avx2")))
static void gg_unpack_q4k_256(const unsigned char *p,unsigned char *out,
                              int *sc,int *mn,float *dw,float *dm) {
    const unsigned char *s=p+4;
    for (int g=0;g<8;g++) {
        sc[g]=g<4 ? s[g]&63 : (s[g+4]&15) | ((s[g-4]>>6)<<4);
        mn[g]=g<4 ? s[g+4]&63 : (s[g+4]>>4) | ((s[g]>>6)<<4);
    }
    *dw=half(p);
    *dm=half(p+2);
    const __m256i mask=_mm256_set1_epi8(0x0F);
    for (int g=0;g<8;g++) {
        const unsigned char *q=p+16+32*(g/2);
        __m256i v=_mm256_loadu_si256((const __m256i *)q);
        if (g&1) v=_mm256_srli_epi16(v,4);
        v=_mm256_and_si256(v,mask);
        _mm256_storeu_si256((__m256i *)(out+g*32),v);
    }
}

// Unpack a Q6_K 256-value block into signed weights (6-bit minus 32),
// the 16 signed per-16 group scales, group sums of the signed weights
// and the FP16 block scale. The group sums let the caller remove the
// +128 activation bias with one scalar correction per row and block.
static void gg_unpack_q6k_256(const unsigned char *p,unsigned char *out,
                              int *sc,int *sumw,float *dw) {
    const signed char *ps=(const signed char *)(p+192);
    for (int i=0;i<16;i++) sc[i]=ps[i];
    *dw=half(p+208);
    for (int g=0;g<4;g++) {
        const unsigned char *lo=p+64*(g/2)+16*(g%2);
        const unsigned char *hi=p+128+16*g;
        const __m128i m0F=_mm_set1_epi8((char)0x0F), m03=_mm_set1_epi8(0x03);
        const __m128i m0C=_mm_set1_epi8(0x0C), m30=_mm_set1_epi8(0x30);
        const __m128i mC0=_mm_set1_epi8((char)0xC0);
        __m128i a=_mm_loadu_si128((const __m128i *)lo);
        __m128i b=_mm_loadu_si128((const __m128i *)(lo+32));
        __m128i c=_mm_loadu_si128((const __m128i *)hi);
        __m128i a4=_mm_and_si128(_mm_srli_epi16(a,4),m0F);
        __m128i b4=_mm_and_si128(_mm_srli_epi16(b,4),m0F);
        const __m128i m30hi=_mm_set1_epi8(0x30);
        __m128i v0=_mm_or_si128(_mm_and_si128(a,m0F),
                      _mm_and_si128(_mm_slli_epi16(_mm_and_si128(c,m03),4),m30hi));
        __m128i v1=_mm_or_si128(_mm_and_si128(b,m0F),
                      _mm_and_si128(_mm_slli_epi16(_mm_and_si128(c,m0C),2),m30hi));
        __m128i v2=_mm_or_si128(a4,_mm_and_si128(c,m30));
        __m128i v3=_mm_or_si128(b4,_mm_srli_epi16(_mm_and_si128(c,mC0),2));
        int q0=8*(g/2)+(g%2);
        sumw[q0]=gg_hsum16_u8(v0)-32*16;
        sumw[q0+2]=gg_hsum16_u8(v1)-32*16;
        sumw[q0+4]=gg_hsum16_u8(v2)-32*16;
        sumw[q0+6]=gg_hsum16_u8(v3)-32*16;
        const __m128i bias=_mm_set1_epi8(32);
        v0=_mm_sub_epi8(v0,bias); v1=_mm_sub_epi8(v1,bias);
        v2=_mm_sub_epi8(v2,bias); v3=_mm_sub_epi8(v3,bias);
        _mm_storeu_si128((__m128i *)(out+q0*16),v0);
        _mm_storeu_si128((__m128i *)(out+(q0+2)*16),v1);
        _mm_storeu_si128((__m128i *)(out+(q0+4)*16),v2);
        _mm_storeu_si128((__m128i *)(out+(q0+6)*16),v3);
    }
}

// Batched integer GEMM for Q4_K and Q6_K. Each lane claims row blocks
// of four and reuses their unpacked weights across pairs of 16-token
// tiles. The K dimension is 64 steps of 4 columns, transposed so one
// 64-byte activation vector holds 16 tokens x 4 columns; a broadcast
// 32-bit weight word is expanded across the same 16 token lanes.
// Q4_K accumulates both the scale and min terms in int32. Q6_K uses
// signed weights (vpbroadcastd with {1to16}) and one scaled sum plus a
// scalar bias correction per row, so it needs no group-sum accumulator.
#define GG_INT_STORE6(RR,VV) do { \
    __m512i ai=_mm512_add_epi32(A##RR##VV,_mm512_set1_epi32(corrint[RR])); \
    __m512 v=_mm512_mul_ps(_mm512_cvtepi32_ps(ai), \
                _mm512_mul_ps(_mm512_set1_ps(dw[RR]),dtv##VV)); \
    float *dst=Yt+(long)(r0+RR)*ntp+(long)(tt+VV)*16; \
    if (b==0) _mm512_storeu_ps(dst,v); \
    else _mm512_storeu_ps(dst,_mm512_add_ps(_mm512_loadu_ps(dst),v)); \
} while(0)

#define GG_INT_STORE4(RR,VV) do { \
    __m512 dtv=dtv##VV; \
    __m512 d=_mm512_mul_ps(_mm512_set1_ps(dw[RR]),dtv); \
    __m512 v=_mm512_mul_ps(_mm512_cvtepi32_ps(s##RR##VV),d); \
    __m512 off=_mm512_mul_ps(_mm512_cvtepi32_ps(m##RR##VV), \
                             _mm512_mul_ps(_mm512_set1_ps(dm[RR]),dtv)); \
    v=_mm512_sub_ps(v,off); \
    float *dst=Yt+(long)(r0+RR)*ntp+(long)(tt+VV)*16; \
    if (b==0) _mm512_storeu_ps(dst,v); \
    else _mm512_storeu_ps(dst,_mm512_add_ps(_mm512_loadu_ps(dst),v)); \
} while(0)

__attribute__((target("avx512f,avx512vnni,avx512vl")))
static void gg_int_rows(void *arg,int lane,int lanes) {
    GgGemm *g=arg;
    int rows=g->rows,nb=g->nb,ntt=g->ntt,ntp=g->nt;
    (void)lanes;
    if (lane<0 || lane>=GG_MAX_LANES) return;
    int isq6=g->type==GG_Q6_K;
    int nbytes=isq6 ? 210 : 144;
    const signed char *q8=g->ws->q8;
    const float *qd=g->ws->qd;
    const int *qs=g->ws->qs;
    float *Yt=g->Yt;
    int blocks=(rows+GG_IR-1)/GG_IR;
    union { unsigned char b[256]; int i[64]; } __attribute__((aligned(64))) panel[GG_IR];
    int __attribute__((aligned(64))) sc[GG_IR][16],mn[GG_IR][16],sumw[GG_IR][16];
    float __attribute__((aligned(64))) dw[GG_IR],dm[GG_IR];
    int corrint[GG_IR];
    for (;;) {
        int blk=__atomic_fetch_add(&g->next_block,1,__ATOMIC_RELAXED);
        if (blk>=blocks) break;
        int r0=blk*GG_IR;
        int R=rows-r0<GG_IR ? rows-r0 : GG_IR;
        for (int b=0;b<nb;b++) {
            for (int r=0;r<GG_IR;r++) {
                if (r<R) {
                    const unsigned char *wp=g->W+(long)(r0+r)*g->wstride+(long)b*nbytes;
                    if (isq6) gg_unpack_q6k_256(wp,panel[r].b,sc[r],sumw[r],&dw[r]);
                    else gg_unpack_q4k_256(wp,panel[r].b,sc[r],mn[r],&dw[r],&dm[r]);
                } else {
                    memset(panel[r].b,0,256);
                    for (int gg=0;gg<16;gg++) { sc[r][gg]=mn[r][gg]=sumw[r][gg]=0; }
                    dw[r]=dm[r]=0.0f;
                }
            }
            if (isq6) {
                for (int r=0;r<GG_IR;r++) {
                    int wc=0;
                    for (int gg=0;gg<16;gg++) wc+=sc[r][gg]*sumw[r][gg];
                    corrint[r]=-128*wc;
                }
                for (int tt=0;tt<ntt;tt+=2) {
                    int I0=tt*nb+b,I1=(tt+1)*nb+b;
                    const signed char *qb0=q8+(long)I0*4096;
                    const signed char *qb1=q8+(long)I1*4096;
                    const float *dv0=qd+(long)I0*16;
                    const float *dv1=qd+(long)I1*16;
                    __m512i a00,a01,a10,a11,a20,a21,a30,a31;
                    __m512i A00=_mm512_setzero_si512(),A01=A00,A10=A00,A11=A00;
                    __m512i A20=A00,A21=A00,A30=A00,A31=A00;
                    for (int grp=0;grp<16;grp++) {
                        a00=a01=a10=a11=a20=a21=a30=a31=_mm512_setzero_si512();
                        for (int s=0;s<4;s++) {
                            int step=grp*4+s;
                            __m512i act0=_mm512_loadu_si512((const void *)(qb0+(long)step*64));
                            __m512i act1=_mm512_loadu_si512((const void *)(qb1+(long)step*64));
                            __m512i w0=_mm512_set1_epi32(panel[0].i[step]);
                            a00=_mm512_dpbusd_epi32(a00,act0,w0);
                            a01=_mm512_dpbusd_epi32(a01,act1,w0);
                            __m512i w1=_mm512_set1_epi32(panel[1].i[step]);
                            a10=_mm512_dpbusd_epi32(a10,act0,w1);
                            a11=_mm512_dpbusd_epi32(a11,act1,w1);
                            __m512i w2=_mm512_set1_epi32(panel[2].i[step]);
                            a20=_mm512_dpbusd_epi32(a20,act0,w2);
                            a21=_mm512_dpbusd_epi32(a21,act1,w2);
                            __m512i w3=_mm512_set1_epi32(panel[3].i[step]);
                            a30=_mm512_dpbusd_epi32(a30,act0,w3);
                            a31=_mm512_dpbusd_epi32(a31,act1,w3);
                        }
                        __m512i sr0=_mm512_set1_epi32(sc[0][grp]);
                        __m512i sr1=_mm512_set1_epi32(sc[1][grp]);
                        __m512i sr2=_mm512_set1_epi32(sc[2][grp]);
                        __m512i sr3=_mm512_set1_epi32(sc[3][grp]);
                        A00=_mm512_add_epi32(A00,_mm512_mullo_epi32(a00,sr0));
                        A01=_mm512_add_epi32(A01,_mm512_mullo_epi32(a01,sr0));
                        A10=_mm512_add_epi32(A10,_mm512_mullo_epi32(a10,sr1));
                        A11=_mm512_add_epi32(A11,_mm512_mullo_epi32(a11,sr1));
                        A20=_mm512_add_epi32(A20,_mm512_mullo_epi32(a20,sr2));
                        A21=_mm512_add_epi32(A21,_mm512_mullo_epi32(a21,sr2));
                        A30=_mm512_add_epi32(A30,_mm512_mullo_epi32(a30,sr3));
                        A31=_mm512_add_epi32(A31,_mm512_mullo_epi32(a31,sr3));
                    }
                    __m512 dtv0=_mm512_loadu_ps(dv0),dtv1=_mm512_loadu_ps(dv1);
                    if (R>0) { GG_INT_STORE6(0,0); GG_INT_STORE6(0,1); }
                    if (R>1) { GG_INT_STORE6(1,0); GG_INT_STORE6(1,1); }
                    if (R>2) { GG_INT_STORE6(2,0); GG_INT_STORE6(2,1); }
                    if (R>3) { GG_INT_STORE6(3,0); GG_INT_STORE6(3,1); }
                }
            } else {
                for (int tt=0;tt<ntt;tt+=2) {
                    int I0=tt*nb+b,I1=(tt+1)*nb+b;
                    const signed char *qb0=q8+(long)I0*4096;
                    const signed char *qb1=q8+(long)I1*4096;
                    const int *sv0=qs+(long)I0*256;
                    const int *sv1=qs+(long)I1*256;
                    const float *dv0=qd+(long)I0*16;
                    const float *dv1=qd+(long)I1*16;
                    __m512i a00,a01,a10,a11,a20,a21,a30,a31;
                    __m512i s00=_mm512_setzero_si512(),s01=s00,s10=s00,s11=s00;
                    __m512i s20=s00,s21=s00,s30=s00,s31=s00;
                    __m512i m00=s00,m01=s00,m10=s00,m11=s00;
                    __m512i m20=s00,m21=s00,m30=s00,m31=s00;
                    for (int grp=0;grp<8;grp++) {
                        a00=a01=a10=a11=a20=a21=a30=a31=_mm512_setzero_si512();
                        for (int s=0;s<8;s++) {
                            int step=grp*8+s;
                            __m512i act0=_mm512_loadu_si512((const void *)(qb0+(long)step*64));
                            __m512i act1=_mm512_loadu_si512((const void *)(qb1+(long)step*64));
                            __m512i w0=_mm512_set1_epi32(panel[0].i[step]);
                            a00=_mm512_dpbusd_epi32(a00,w0,act0);
                            a01=_mm512_dpbusd_epi32(a01,w0,act1);
                            __m512i w1=_mm512_set1_epi32(panel[1].i[step]);
                            a10=_mm512_dpbusd_epi32(a10,w1,act0);
                            a11=_mm512_dpbusd_epi32(a11,w1,act1);
                            __m512i w2=_mm512_set1_epi32(panel[2].i[step]);
                            a20=_mm512_dpbusd_epi32(a20,w2,act0);
                            a21=_mm512_dpbusd_epi32(a21,w2,act1);
                            __m512i w3=_mm512_set1_epi32(panel[3].i[step]);
                            a30=_mm512_dpbusd_epi32(a30,w3,act0);
                            a31=_mm512_dpbusd_epi32(a31,w3,act1);
                        }
                        __m512i svec0=_mm512_loadu_si512((const void *)(sv0+grp*16));
                        __m512i svec1=_mm512_loadu_si512((const void *)(sv1+grp*16));
                        __m512i sr0=_mm512_set1_epi32(sc[0][grp]);
                        __m512i sr1=_mm512_set1_epi32(sc[1][grp]);
                        __m512i sr2=_mm512_set1_epi32(sc[2][grp]);
                        __m512i sr3=_mm512_set1_epi32(sc[3][grp]);
                        s00=_mm512_add_epi32(s00,_mm512_mullo_epi32(a00,sr0));
                        s01=_mm512_add_epi32(s01,_mm512_mullo_epi32(a01,sr0));
                        s10=_mm512_add_epi32(s10,_mm512_mullo_epi32(a10,sr1));
                        s11=_mm512_add_epi32(s11,_mm512_mullo_epi32(a11,sr1));
                        s20=_mm512_add_epi32(s20,_mm512_mullo_epi32(a20,sr2));
                        s21=_mm512_add_epi32(s21,_mm512_mullo_epi32(a21,sr2));
                        s30=_mm512_add_epi32(s30,_mm512_mullo_epi32(a30,sr3));
                        s31=_mm512_add_epi32(s31,_mm512_mullo_epi32(a31,sr3));
                        __m512i nr0=_mm512_set1_epi32(mn[0][grp]);
                        __m512i nr1=_mm512_set1_epi32(mn[1][grp]);
                        __m512i nr2=_mm512_set1_epi32(mn[2][grp]);
                        __m512i nr3=_mm512_set1_epi32(mn[3][grp]);
                        m00=_mm512_add_epi32(m00,_mm512_mullo_epi32(svec0,nr0));
                        m01=_mm512_add_epi32(m01,_mm512_mullo_epi32(svec1,nr0));
                        m10=_mm512_add_epi32(m10,_mm512_mullo_epi32(svec0,nr1));
                        m11=_mm512_add_epi32(m11,_mm512_mullo_epi32(svec1,nr1));
                        m20=_mm512_add_epi32(m20,_mm512_mullo_epi32(svec0,nr2));
                        m21=_mm512_add_epi32(m21,_mm512_mullo_epi32(svec1,nr2));
                        m30=_mm512_add_epi32(m30,_mm512_mullo_epi32(svec0,nr3));
                        m31=_mm512_add_epi32(m31,_mm512_mullo_epi32(svec1,nr3));
                    }
                    __m512 dtv0=_mm512_loadu_ps(dv0),dtv1=_mm512_loadu_ps(dv1);
                    if (R>0) { GG_INT_STORE4(0,0); GG_INT_STORE4(0,1); }
                    if (R>1) { GG_INT_STORE4(1,0); GG_INT_STORE4(1,1); }
                    if (R>2) { GG_INT_STORE4(2,0); GG_INT_STORE4(2,1); }
                    if (R>3) { GG_INT_STORE4(3,0); GG_INT_STORE4(3,1); }
                }
            }
        }
    }
}
#undef GG_INT_STORE6
#undef GG_INT_STORE4

int gg_avx512_gemm_supported(int type,int cols) {
    return (type==GG_Q4_K || type==GG_Q6_K) && cols>0 && cols%256==0;
}

int gg_avx512_gemm_begin(GgGemm *g,GgScratch *ws,int type,const unsigned char *W,long wstride,
                        int rows,int cols,const float *X,int nt,float *Y) {
    g->type=type; g->rows=rows; g->cols=cols;
    g->W=W; g->wstride=wstride; g->X=X; g->Y=Y;
    g->Xt=NULL; g->Yt=NULL; g->ws=ws; g->active=0; g->nt_real=nt;
    g->int8=0; g->ntt=0; g->nb=0;
    if (!gg_avx512_gemm_supported(type,cols) || rows<1 || nt<1 || !ws) return 0;
    int ntp=(nt+GG_NV*16-1)&~(GG_NV*16-1);
    if (gg_avx512_vnni_available() && (type==GG_Q4_K || type==GG_Q6_K)) {
        int nb=cols/256,ntt=ntp/16;
        if (!gg_reserve(&ws->yt,&ws->yt_cap,(long)rows*ntp)) return 0;
        if (!gg_reserve_b((void **)&ws->q8,&ws->q8_cap,(long)ntp*cols)) return 0;
        if (!gg_reserve_b((void **)&ws->qd,&ws->qd_cap,(long)ntt*nb*16*sizeof(float))) return 0;
        if (!gg_reserve_b((void **)&ws->qs,&ws->qs_cap,(long)ntt*nb*256*sizeof(int))) return 0;
        g->Yt=ws->yt; g->Xt=NULL; g->nt=ntp; g->active=1;
        g->int8=1; g->nb=nb; g->ntt=ntt; g->next_block=0;
        return 1;
    }
    if (!gg_reserve(&gg_apack,&gg_apack_cap,(long)GG_MAX_LANES*GG_MR*GG_KC)) return 0;
    // Pad the token tile up to a multiple of the register tile width so
    // the hot loop never needs a partial block. The padded columns are
    // zeroed by pack_rows and never read back by scatter_rows.
    if (!gg_reserve(&ws->xt,&ws->xt_cap,(long)cols*ntp)) return 0;
    if (!gg_reserve(&ws->yt,&ws->yt_cap,(long)rows*ntp)) return 0;
    g->Xt=ws->xt; g->Yt=ws->yt; g->nt=ntp; g->active=1;
    g->next_block=0;
    return 1;
}

// X [nt][cols] -> Xt [cols][ntp], parallel over 32x32 tiles. The padded
// token columns [nt,ntp) are zeroed. Doing this on the lane pool instead
// of the caller thread keeps a multi-megabyte transpose off the critical
// path.
void gg_avx512_gemm_pack_rows(void *arg,int lane,int lanes) {
    GgGemm *g=arg;
    if (g->int8) { gg_quant_q8_rows(arg,lane,lanes); return; }
    const float *X=g->X;
    float *Xt=g->Xt;
    int cols=g->cols,nt=g->nt_real,ntp=g->nt;
    int jb=(cols+31)/32,tb=(nt+31)/32,tasks=jb*tb;
    for (int idx=lane;idx<tasks;idx+=lanes) {
        int bb=idx/jb,cb=idx%jb;
        int t0=bb*32,t1=t0+32<nt ? t0+32 : nt;
        int j0=cb*32,j1=j0+32<cols ? j0+32 : cols;
        int len=j1-j0;
        for (int jj=0;jj<len;jj++) {
            float *dst=Xt+(long)(j0+jj)*ntp+t0;
            const float *src=X+(long)t0*cols+j0+jj;
            for (int t=t0;t<t1;t++) dst[t-t0]=src[(long)(t-t0)*cols];
        }
    }
    for (int j=lane;j<cols;j+=lanes)
        for (int t=nt;t<ntp;t++) Xt[(long)j*ntp+t]=0.0f;
}

void gg_avx512_gemm_rows(void *arg,int lane,int lanes) {
    GgGemm *g=arg;
    if (g->int8) { gg_int_rows(arg,lane,lanes); return; }
    int rows=g->rows,cols=g->cols,nt=g->nt;
    if (lane<0 || lane>=GG_MAX_LANES) return;
    if (!gg_apack) return;
    float *apack=gg_apack+(long)lane*GG_MR*GG_KC;
    const float *Xt=g->Xt;
    float *Yt=g->Yt;
    const int TB=GG_NV*16;
    // Row blocks are claimed from one atomic counter rather than split
    // statically. A lane that is preempted or shares a core leaves the
    // others working instead of waiting for its fixed slice, which was
    // ~20% of prefill in pool wait time.
    int blocks=(rows+GG_MR-1)/GG_MR;
    for (;;) {
        int blk=__atomic_fetch_add(&g->next_block,1,__ATOMIC_RELAXED);
        if (blk>=blocks) break;
        int r0=blk*GG_MR,mr=rows-r0<GG_MR ? rows-r0 : GG_MR;
        for (int jc=0;jc<cols;jc+=GG_KC) {
            int kc=cols-jc<GG_KC ? cols-jc : GG_KC;
            // Xt is stored [column][token], which is exactly the panel layout
            // the microkernel reads; no per-lane copy is needed.
            const float *bp=Xt+(long)jc*nt;
            int fresh=jc==0;
            if (g->type==GG_Q6_K)
                gg_dequant_q6k_block(g->W,g->wstride,r0,mr,jc,kc,apack);
            else
                gg_dequant_q4k_block(g->W,g->wstride,r0,mr,jc,kc,apack);
            // Decompose the block into register tiles of 12/8/4/2/1 rows.
            int done=0;
            while (done<mr) {
                int take;
                GgMk mk=gg_pick(mr-done,&take);
                int t0=0;
                for (;t0+TB<=nt;t0+=TB)
                    mk(apack+(long)done*kc,bp,Yt,kc,nt,r0+done,t0,fresh);
                if (t0<nt)
                    gg_tail_block(apack+(long)done*kc,bp,Yt,take,kc,nt,r0+done,t0,nt-t0,fresh);
                done+=take;
            }
        }
    }
    (void)lanes;
}

// Yt [rows][ntp] -> Y [nt][rows], parallel over 32x32 tiles.
void gg_avx512_gemm_scatter_rows(void *arg,int lane,int lanes) {
    GgGemm *g=arg;
    int rows=g->rows,nt=g->nt_real,ntp=g->nt;
    const float *Yt=g->Yt;
    float *Y=g->Y;
    int rb=(rows+31)/32,tb=(nt+31)/32,tasks=rb*tb;
    for (int idx=lane;idx<tasks;idx+=lanes) {
        int rblock=idx/tb,tblock=idx%tb;
        int r0=rblock*32,r1=r0+32<rows ? r0+32 : rows;
        int t0=tblock*32,t1=t0+32<nt ? t0+32 : nt;
        int len=t1-t0;
        for (int tt=0;tt<len;tt++) {
            float *dst=Y+(long)(t0+tt)*rows+r0;
            for (int r=r0;r<r1;r++) dst[r-r0]=Yt[(long)r*ntp+t0+tt];
        }
    }
}

void gg_avx512_gemm_end(GgGemm *g) { g->active=0; }

void gg_avx512_gemm_release(GgScratch *ws) {
    if (!ws) return;
    free(ws->xt);
    free(ws->yt);
    free(ws->q8);
    free(ws->qd);
    free(ws->qs);
    ws->xt=NULL; ws->yt=NULL;
    ws->q8=NULL; ws->qd=NULL; ws->qs=NULL;
    ws->xt_cap=0; ws->yt_cap=0;
    ws->q8_cap=0; ws->qd_cap=0; ws->qs_cap=0;
}
int gg_avx512_available(void) {
    static int cached=-1;
    if (cached>=0) return cached;
    unsigned eax,ebx,ecx,edx;
    __asm__ volatile("cpuid" : "=a"(eax),"=b"(ebx),"=c"(ecx),"=d"(edx) : "a"(1u),"c"(0u));
    int ok=((ecx>>27)&1u) && ((ecx>>28)&1u);
    if (ok) {
        unsigned lo,hi;
        __asm__ volatile("xgetbv" : "=a"(lo),"=d"(hi) : "c"(0u));
        ok=(lo&0xe6u)==0xe6u;  // SSE+AVX+opmask+ZMM state
    }
    if (ok) {
        __asm__ volatile("cpuid" : "=a"(eax),"=b"(ebx),"=c"(ecx),"=d"(edx) : "a"(7u),"c"(0u));
        ok=((ebx>>16)&1u) && ((ebx>>30)&1u) && ((ebx>>17)&1u);  // AVX512F + BW + DQ
    }
    cached=ok ? 1 : 0;
    return cached;
}

__attribute__((target("avx512f,avx512bw,avx512dq")))
static float hsum512_ps(__m512 v) {
    __m256 s=_mm256_add_ps(_mm512_castps512_ps256(v),_mm512_extractf32x8_ps(v,1));
    return hsum256(s);
}

// Eight activations per packed row. AVX2 spills its 16 registers
// beyond four activations; AVX-512's 32 hold them comfortably:
// sixteen zmm accumulators (lo/hi per activation) plus the two
// dequantized weight vectors and widening temporaries.
__attribute__((target("avx512f,avx512bw,avx512dq")))
void gg_avx512_dot8_q4k(const unsigned char *src, const float *x, int cols, float out[8]) {
    __m512 acc[8][2];
    for (int t=0;t<8;t++) acc[t][0]=acc[t][1]=_mm512_setzero_ps();
    const __m512i nmask=_mm512_set1_epi16(0x0F0F);
    const unsigned char *p=src;
    for (int i=0;i<cols;i+=256,p+=144,x+=256) {
        float scale=half(p),min=half(p+2);
        const unsigned char *s=p+4;
        for (int g=0;g<8;g++) {
            int a=g<4 ? s[g]&63 : (s[g+4]&15) | ((s[g-4]>>6)<<4);
            int b=g<4 ? s[g+4]&63 : (s[g+4]>>4) | ((s[g]>>6)<<4);
            __m512 dv=_mm512_set1_ps(scale*a);
            __m512 ov=_mm512_set1_ps(min*b);
            const unsigned char *q=p+16+32*(g/2);
            int shift=(g%2)*4;
            __m512i w=_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)q));
            if (shift) w=_mm512_and_si512(_mm512_srli_epi16(w,4),nmask);
            else w=_mm512_and_si512(w,nmask);
            __m512 wlo=_mm512_sub_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(w))),dv),ov);
            __m512 whi=_mm512_sub_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(w,1))),dv),ov);
            const float *xg=x+g*32;
            #pragma GCC unroll 8
            for (int t=0;t<8;t++) {
                const float *xt=xg+(long)t*cols;
                acc[t][0]=_mm512_fmadd_ps(wlo,_mm512_loadu_ps(xt),acc[t][0]);
                acc[t][1]=_mm512_fmadd_ps(whi,_mm512_loadu_ps(xt+16),acc[t][1]);
            }
        }
    }
    for (int t=0;t<8;t++) out[t]=hsum512_ps(_mm512_add_ps(acc[t][0],acc[t][1]));
}

__attribute__((target("avx512f,avx512bw,avx512dq")))
void gg_avx512_dot8_q6k(const unsigned char *src, const float *x, int cols, float out[8]) {
    __m512 acc[8];
    for (int t=0;t<8;t++) acc[t]=_mm512_setzero_ps();
    const __m256i fmask=_mm256_set1_epi16(0xF), hmask=_mm256_set1_epi16(0x3);
    const unsigned char *p=src;
    for (int i=0;i<cols;i+=256,p+=210,x+=256) {
        float scale=half(p+208);
        const signed char *s=(const signed char *)(p+192);
        for (int g=0;g<16;g++) {
            __m512 dv=_mm512_set1_ps(scale*s[g]);
            __m512 off32=_mm512_set1_ps(scale*s[g]*32.0f);
            const unsigned char *lo=p+64*(g/8)+16*(g%4);
            const unsigned char *hi=p+128+32*(g/8)+16*(g%2);
            int ls=4*((g/4)%2), hs=2*((g/2)%4);
            __m256i wlo=_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)lo));
            __m256i whi=_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)hi));
            if (ls) wlo=_mm256_srli_epi16(wlo,ls);
            if (hs) whi=_mm256_srli_epi16(whi,hs);
            __m256i w=_mm256_or_si256(_mm256_and_si256(wlo,fmask),
                                      _mm256_slli_epi16(_mm256_and_si256(whi,hmask),4));
            __m512 wps=_mm512_sub_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(w)),dv),off32);
            const float *xg=x+g*16;
            #pragma GCC unroll 8
            for (int t=0;t<8;t++) {
                const float *xt=xg+(long)t*cols;
                acc[t]=_mm512_fmadd_ps(wps,_mm512_loadu_ps(xt),acc[t]);
            }
        }
    }
    for (int t=0;t<8;t++) out[t]=hsum512_ps(acc[t]);
}

__attribute__((target("avx2,fma")))
static void delta_head_avx2(const float *q,const float *k,const float *v,
                            const float *z,const float *w,float *state,
                            float *y,float decay,float beta) {
    const int width=128;
    __m256 qacc0=_mm256_setzero_ps(),qacc1=_mm256_setzero_ps();
    __m256 kacc0=_mm256_setzero_ps(),kacc1=_mm256_setzero_ps();
    for (int i=0;i<width;i+=16) {
        __m256 qa=_mm256_loadu_ps(q+i),qb=_mm256_loadu_ps(q+i+8);
        __m256 ka=_mm256_loadu_ps(k+i),kb=_mm256_loadu_ps(k+i+8);
        qacc0=_mm256_fmadd_ps(qa,qa,qacc0);
        qacc1=_mm256_fmadd_ps(qb,qb,qacc1);
        kacc0=_mm256_fmadd_ps(ka,ka,kacc0);
        kacc1=_mm256_fmadd_ps(kb,kb,kacc1);
    }
    float qq=hsum256(_mm256_add_ps(qacc0,qacc1));
    float kk=hsum256(_mm256_add_ps(kacc0,kacc1));
    float qs=1.0f/sqrtf((qq+1e-6f)*width);
    float ks=1.0f/sqrtf(kk+1e-6f);
    __m256 dk=_mm256_set1_ps(decay);
    for (int j=0;j<width;j++) {
        const float *row=state+j*width;
        __m256 p0=_mm256_setzero_ps(),p1=_mm256_setzero_ps();
        for (int i=0;i<width;i+=16) {
            p0=_mm256_fmadd_ps(_mm256_loadu_ps(row+i),_mm256_loadu_ps(k+i),p0);
            p1=_mm256_fmadd_ps(_mm256_loadu_ps(row+i+8),_mm256_loadu_ps(k+i+8),p1);
        }
        float pred=hsum256(_mm256_add_ps(p0,p1));
        float delta=(v[j]-decay*pred*ks)*beta*ks;
        __m256 dv=_mm256_set1_ps(delta);
        float *dst=state+j*width;
        __m256 v0=_mm256_setzero_ps(),v1=_mm256_setzero_ps();
        for (int i=0;i<width;i+=16) {
            __m256 sa=_mm256_loadu_ps(dst+i), sb=_mm256_loadu_ps(dst+i+8);
            __m256 na=_mm256_fmadd_ps(sa,dk,_mm256_mul_ps(dv,_mm256_loadu_ps(k+i)));
            __m256 nb=_mm256_fmadd_ps(sb,dk,_mm256_mul_ps(dv,_mm256_loadu_ps(k+i+8)));
            _mm256_storeu_ps(dst+i,na);
            _mm256_storeu_ps(dst+i+8,nb);
            v0=_mm256_fmadd_ps(na,_mm256_loadu_ps(q+i),v0);
            v1=_mm256_fmadd_ps(nb,_mm256_loadu_ps(q+i+8),v1);
        }
        y[j]=hsum256(_mm256_add_ps(v0,v1))*qs;
    }
    __m256 s0=_mm256_setzero_ps(),s1=_mm256_setzero_ps();
    for (int j=0;j<width;j+=16) {
        __m256 ya=_mm256_loadu_ps(y+j),yb=_mm256_loadu_ps(y+j+8);
        s0=_mm256_fmadd_ps(ya,ya,s0);
        s1=_mm256_fmadd_ps(yb,yb,s1);
    }
    float ss=hsum256(_mm256_add_ps(s0,s1));
    float scale=1.0f/sqrtf(ss/width+1e-6f);
    for (int j=0;j<width;j++) y[j]=y[j]*scale*w[j]/(1.0f+expf(-z[j]));
}

void gg_delta_layer(float *packed,const float *gate,const float *norm,
                    float *memory,float *outputs,const float *alphas,
                    const float *betas,int heads_gguf) {
    if (!gg_avx2_available()) {
        delta_layer_scalar(packed,gate,norm,memory,outputs,alphas,betas,heads_gguf);
        return;
    }
    for (int h=0;h<32;h++) {
        const float *q=packed+(heads_gguf ? h%16 : h/2)*128;
        delta_head_avx2(q,q+2048,packed+4096+h*128,gate+h*128,norm,
                        memory+h*16384,outputs+h*128,alphas[h],betas[h]);
    }
}

#else

int gg_avx2_available(void) { return 0; }
int gg_avx512_available(void) { return 0; }
void gg_avx512_dot8_q4k(const unsigned char *src, const float *x, int cols, float out[8]) {
    (void)src; (void)x; (void)cols; for (int t=0;t<8;t++) out[t]=0.0f;
}
void gg_avx512_dot8_q6k(const unsigned char *src, const float *x, int cols, float out[8]) {
    (void)src; (void)x; (void)cols; for (int t=0;t<8;t++) out[t]=0.0f;
}
void gg_prefetch(const void *p) { (void)p; }
int gg_avx512_gemm_supported(int type,int cols) { (void)type; (void)cols; return 0; }
int gg_avx512_gemm_begin(GgGemm *g,GgScratch *ws,int type,const unsigned char *W,long wstride,
                        int rows,int cols,const float *X,int nt,float *Y) {
    (void)g; (void)ws; (void)type; (void)W; (void)wstride;
    (void)rows; (void)cols; (void)X; (void)nt; (void)Y;
    return 0;
}
void gg_avx512_gemm_pack_rows(void *arg,int lane,int lanes) { (void)arg; (void)lane; (void)lanes; }
void gg_avx512_gemm_rows(void *arg,int lane,int lanes) { (void)arg; (void)lane; (void)lanes; }
void gg_avx512_gemm_scatter_rows(void *arg,int lane,int lanes) { (void)arg; (void)lane; (void)lanes; }
void gg_avx512_gemm_end(GgGemm *g) { (void)g; }
void gg_avx512_gemm_release(GgScratch *ws) { (void)ws; }
int gg_f16_pack(const float *src, unsigned short *dst, int n) {
    (void)src; (void)dst; (void)n; return 0;
}
float gg_f32_dot(const float *a, const float *b, int n) {
    float s=0.0f;
    for (int i=0;i<n;i++) s+=a[i]*b[i];
    return s;
}
void gg_fmadd_into(float *y, const float *x, float sy, float w, int n) {
    for (int i=0;i<n;i++) y[i]=y[i]*sy+w*x[i];
}
void gg_axpy(float *y, const float *x, float w, int n) {
    for (int i=0;i<n;i++) y[i]+=w*x[i];
}
void gg_delta_layer(float *packed,const float *gate,const float *norm,
                    float *memory,float *outputs,const float *alphas,
                    const float *betas,int heads_gguf) {
    delta_layer_scalar(packed,gate,norm,memory,outputs,alphas,betas,heads_gguf);
}
void gg_attend_f32(const float *q,const float *keys,const float *values,
                   float *scores,float *y,int visible,int width,int stride,
                   int first,int capacity) {
    attend_f32_scalar(q,keys,values,scores,y,visible,width,stride,first,capacity);
}
void gg_attend_row(const float *qbase,int qstep,int g,int d,
                   const unsigned short *key16,const unsigned short *val16,
                   float scale,float *peak,float *mass,float *y,int ystride) {
    attend_row_scalar(qbase,qstep,g,d,key16,val16,scale,peak,mass,y,ystride);
}
int gg_f16_expand(const unsigned char *src, float *out, int width, int bf16) {
    return gg_neon_expand(src,out,width,bf16);
}
float gg_avx2_dot_q4k(const unsigned char *src, const float *x, int cols) {
    (void)src; (void)x; (void)cols; return 0.0f;
}
float gg_avx2_dot_q6k(const unsigned char *src, const float *x, int cols) {
    (void)src; (void)x; (void)cols; return 0.0f;
}
float gg_avx2_dot_iq4_xs(const unsigned char *src, const float *x, int cols) {
    (void)src; (void)x; (void)cols; return 0.0f;
}
float gg_avx2_dot_q8_0(const unsigned char *src, const float *x, int cols) {
    (void)src; (void)x; (void)cols; return 0.0f;
}
float gg_avx2_dot_q4_01(const unsigned char *src, const float *x, int cols, int affine) {
    (void)src; (void)x; (void)cols; (void)affine; return 0.0f;
}
void gg_avx2_dot4_q4k(const unsigned char *src, const float *x, int cols, float out[4]) {
    (void)src; (void)x; (void)cols; (void)out;
}
void gg_avx2_dot4_q6k(const unsigned char *src, const float *x, int cols, float out[4]) {
    (void)src; (void)x; (void)cols; (void)out;
}

#endif
