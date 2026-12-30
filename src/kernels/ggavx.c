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

int gg_avx512_gemm_supported(int type,int cols) {
    return (type==GG_Q4_K || type==GG_Q6_K) && cols>0 && cols%256==0;
}

int gg_avx512_gemm_begin(GgGemm *g,GgScratch *ws,int type,const unsigned char *W,long wstride,
                        int rows,int cols,const float *X,int nt,float *Y) {
    g->type=type; g->rows=rows; g->cols=cols;
    g->W=W; g->wstride=wstride; g->X=X; g->Y=Y;
    g->Xt=NULL; g->Yt=NULL; g->ws=ws; g->active=0; g->nt_real=nt;
    if (!gg_avx512_gemm_supported(type,cols) || rows<1 || nt<1 || !ws) return 0;
    if (!gg_reserve(&gg_apack,&gg_apack_cap,(long)GG_MAX_LANES*GG_MR*GG_KC)) return 0;
    // Pad the token tile up to a multiple of the register tile width so
    // the hot loop never needs a partial block. The padded columns are
    // zeroed by pack_rows and never read back by scatter_rows.
    int ntp=(nt+GG_NV*16-1)&~(GG_NV*16-1);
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
    ws->xt=NULL; ws->yt=NULL;
    ws->xt_cap=0; ws->yt_cap=0;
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
int gg_f16_expand(const unsigned char *src, float *out, int width, int bf16) {
    return gg_neon_expand(src,out,width,bf16);
}
float gg_avx2_dot_q4k(const unsigned char *src, const float *x, int cols) {
    (void)src; (void)x; (void)cols; return 0.0f;
}
float gg_avx2_dot_q6k(const unsigned char *src, const float *x, int cols) {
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
