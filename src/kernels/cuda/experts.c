#include "cf_cuda.h"

// Round the odd product first so CFabric fuses the even product as
// in the lookup kernel. All rows of a group reuse the decoded weights.
#define DOT4(V) ((cf_cuda_from_f16((V)>>16)*x1+cf_cuda_from_f16(V)*x0)+\
                 (cf_cuda_from_f16((V)>>48)*x3+cf_cuda_from_f16((V)>>32)*x2))
#define LOAD(P) do { \
    unsigned long long l=cf_cuda_load_f32x2(P), h=cf_cuda_load_f32x2((P)+2); \
    x0=cf_cuda_uint_as_float(l); x1=cf_cuda_uint_as_float(l>>32); \
    x2=cf_cuda_uint_as_float(h); x3=cf_cuda_uint_as_float(h>>32); \
} while (0)

// A warp consumes 128 columns per stripe. Four stripes cover the entire
// down row or a quarter of a gate/up row. Each activation serves two
// dot products, either gate and up or two neighboring down channels.
#define STRIPE(I,ROWS) do { \
    unsigned j=(I); \
    const float *p=x+4*j; \
    float x0,x1,x2,x3; \
    if (unaligned) { x0=p[0]; x1=p[1]; x2=p[2]; x3=p[3]; } \
    else LOAD(p); \
    unsigned long long u=cf_cuda_unpack_e2m1x4(wa[j]); \
    float s=fp8[sa[j/4]]; \
    a+=s*DOT4(u); \
    unsigned long long v=cf_cuda_unpack_e2m1x4(wb[j]); \
    float t=fp8[sb[j/4]]; \
    b+=t*DOT4(v); \
    if ((ROWS)>1) { \
        LOAD(second+4*j); \
        c+=s*DOT4(u); \
        d+=t*DOT4(v); \
    } \
    if ((ROWS)>2) { \
        LOAD(third+4*j); \
        e+=s*DOT4(u); \
        f+=t*DOT4(v); \
    } \
    if ((ROWS)>3) { \
        LOAD(fourth+4*j); \
        g+=s*DOT4(u); \
        hsum+=t*DOT4(v); \
    } \
} while (0)
// Unroll four stripes for one token, two for a pair and one for
// larger groups. Visit columns in the same order in every case.
#define FOUR(I) do { \
    STRIPE(I,1); STRIPE(I+32,1); \
    STRIPE(I+64,1); STRIPE(I+96,1); \
} while (0)
#ifdef EXPERT_DOWN
#define PROJECT_ONE() FOUR(lane)
#define ROW_WORDS 128
#else
#define PROJECT_ONE() for (unsigned i=lane; i<512; i+=128) FOUR(i)
#define ROW_WORDS 512
#endif
#define PROJECT_MANY(ROWS) for (unsigned i=lane; i<ROW_WORDS; i+=32) STRIPE(i,ROWS)
#define OUTPUT(A,B,IDX) do { \
    A=cf_cuda_warp_sum(A)*factors[m]; \
    B=cf_cuda_warp_sum(B)*factors[down ? m : m+1]; \
    if (down) { if (!lane) out[(IDX)+1]=B; } \
    else A=A*B/(1.0f+cf_cuda_exp2(-1.44269504f*A)); \
    if (!lane) out[IDX]=A; \
} while (0)

void experts(const unsigned short **weights, const unsigned char **scales,
             const float *factors, const float *fp8, const float *x, float *out,
#ifdef EXPERT_GROUP
             const unsigned *routes) {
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
    if (down) idx*=2;
    unsigned expert=down ? idx/2048 : idx/512;
    const float *second=x,*third=x,*fourth=x;
    float a=0, b=0, c=0, d=0, e=0, f=0, g=0, hsum=0;
#ifdef EXPERT_GROUP
    unsigned slots=routes[expert];
    expert=slots&255;
    unsigned slot2=(slots>>8)&255, slot3=(slots>>16)&255, slot4=slots>>24;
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
    const unsigned short *wa=weights[m]+base;
    const unsigned char *sa=scales[m]+base/4;
    const unsigned short *wb=down ? wa+ROW_WORDS : weights[m+1]+base;
    const unsigned char *sb=down ? sa+ROW_WORDS/4 : scales[m+1]+base/4;
    x+=down ? expert*512 : (expert/8)*2048;
#ifdef EXPERT_GROUP
    if (slot2) {
        slot2--;
        second+=down ? slot2*512 : (slot2/8)*2048;
        if (slot3) {
            slot3--;
            third+=down ? slot3*512 : (slot3/8)*2048;
            if (slot4) {
                slot4--;
                fourth+=down ? slot4*512 : (slot4/8)*2048;
                PROJECT_MANY(4);
                OUTPUT(g,hsum,slot4*width+channel);
            } else {
                PROJECT_MANY(3);
            }
            OUTPUT(e,f,slot3*width+channel);
        } else {
            for (unsigned i=lane; i<ROW_WORDS; i+=64) {
                STRIPE(i,2);
                STRIPE(i+32,2);
            }
        }
        OUTPUT(c,d,slot2*width+channel);
    } else
#endif
    {
        PROJECT_ONE();
    }
    OUTPUT(a,b,idx);
}
