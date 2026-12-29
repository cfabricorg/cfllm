// AVX2/FMA fused dequantize-and-dot kernels for packed GGML rows.
//
// The host compiler handles x86 intrinsics and Arm NEON expansion.
// CFabric can also compile this file directly for scalar fallbacks.
//
// The arithmetic mirrors gg_unpack() in ggml.c: per K-block group the
// packed nibbles are expanded in registers, scaled by the group's
// dequantization scale/min, and fused-multiply-added into the dot
// product. No FP32 row is materialized.

#include "ggml.h"

#if defined(__x86_64__) && !defined(__CFABRIC__) && (defined(__GNUC__) || defined(__clang__))

#include <immintrin.h>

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

#ifdef CFLLM_NEON
#include <arm_neon.h>
#endif

int gg_avx2_available(void) { return 0; }
int gg_avx512_available(void) { return 0; }
void gg_avx512_dot8_q4k(const unsigned char *src, const float *x, int cols, float out[8]) {
    (void)src; (void)x; (void)cols; for (int t=0;t<8;t++) out[t]=0.0f;
}
void gg_avx512_dot8_q6k(const unsigned char *src, const float *x, int cols, float out[8]) {
    (void)src; (void)x; (void)cols; for (int t=0;t<8;t++) out[t]=0.0f;
}
void gg_prefetch(const void *p) { (void)p; }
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
