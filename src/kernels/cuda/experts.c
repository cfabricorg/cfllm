#include "cf_cuda.h"

// Round the odd product first so CFabric fuses the even product as
// in the lookup kernel. The second row reuses the four decoded weights.
#define DOT4(V) ((cf_cuda_from_f16((V)>>16)*x1+cf_cuda_from_f16(V)*x0)+\
                 (cf_cuda_from_f16((V)>>48)*x3+cf_cuda_from_f16((V)>>32)*x2))
#define LOAD(P) do { \
    unsigned long long l=cf_cuda_load_f32x2(P), h=cf_cuda_load_f32x2((P)+2); \
    x0=cf_cuda_uint_as_float(l); x1=cf_cuda_uint_as_float(l>>32); \
    x2=cf_cuda_uint_as_float(h); x3=cf_cuda_uint_as_float(h>>32); \
} while (0)

// A warp consumes 128 columns per stripe. Four stripes cover the entire
// down row or a quarter of a gate/up row.
#define STRIPE(I,PAIR) do { \
    unsigned j=(I); \
    const float *p=x+4*j; \
    float x0,x1,x2,x3; \
    if (unaligned) { x0=p[0]; x1=p[1]; x2=p[2]; x3=p[3]; } \
    else LOAD(p); \
    unsigned long long u=cf_cuda_unpack_e2m1x4(wa[j]); \
    float s=fp8[sa[j/4]]; \
    a+=s*DOT4(u); \
    unsigned long long v=0; \
    float t=0; \
    if (!down) { \
        v=cf_cuda_unpack_e2m1x4(wb[j]); \
        t=fp8[sb[j/4]]; \
        b+=t*DOT4(v); \
    } \
    if (PAIR) { \
        LOAD(second+4*j); \
        c+=s*DOT4(u); \
        if (!down) d+=t*DOT4(v); \
    } \
} while (0)
#define FOUR(I,PAIR) do { \
    STRIPE(I,PAIR); STRIPE(I+32,PAIR); \
    STRIPE(I+64,PAIR); STRIPE(I+96,PAIR); \
} while (0)
#ifdef EXPERT_DOWN
#define PROJECT(PAIR) FOUR(lane,PAIR)
#else
#define PROJECT(PAIR) for (unsigned i=lane; i<512; i+=128) FOUR(i,PAIR)
#endif
#define OUTPUT(A,B,IDX) do { \
    A=cf_cuda_warp_sum(A)*factors[m]; \
    if (!down) { \
        B=cf_cuda_warp_sum(B)*factors[m+1]; \
        A=A*B/(1.0f+cf_cuda_exp2(-1.44269504f*A)); \
    } \
    if (!lane) out[IDX]=A; \
} while (0)

void experts(const unsigned short **weights, const unsigned char **scales,
             const float *factors, const float *fp8, const float *x, float *out,
#ifdef EXPERT_PAIR
             const unsigned short *pairs) {
#else
             unsigned widths) {
#endif
#ifdef EXPERT_DOWN
    const unsigned down=1;
#else
    const unsigned down=0;
#endif
    unsigned lane=cf_cuda_lane();
    unsigned idx=__cf_tid()/32;
    unsigned expert=down ? idx/2048 : idx/512;
    const float *second=x;
    float a=0, b=0, c=0, d=0;
#ifdef EXPERT_PAIR
    unsigned slots=pairs[expert];
    expert=slots&255;
    unsigned mate=slots>>8;
    unsigned width=down ? 2048 : 512;
    unsigned channel=idx%width;
    idx=expert*width+channel;
    const unsigned unaligned=0;
#else
    unsigned keep=(widths>>((expert/8)*4))&15;
    if (expert%8>=keep) return;
    unsigned unaligned=!down && ((unsigned long)x&7);
#endif
    unsigned m=down ? expert : expert*2;
    unsigned base=down ? (idx%2048)*128 : (idx%512)*512;
    const unsigned short *wa=weights[m]+base, *wb=wa;
    const unsigned char *sa=scales[m]+base/4, *sb=sa;
    if (!down) {
        wb=weights[m+1]+base;
        sb=scales[m+1]+base/4;
    }
    x+=down ? expert*512 : (expert/8)*2048;
#ifdef EXPERT_PAIR
    if (mate) {
        mate--;
        second+=down ? mate*512 : (mate/8)*2048;
        PROJECT(1);
        OUTPUT(c,d,mate*width+channel);
    } else
#endif
    {
        PROJECT(0);
    }
    OUTPUT(a,b,idx);
}
