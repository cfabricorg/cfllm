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

#ifdef EXPERT_NATIVE
// E4M3 scale bytes 127..255 are invalid, as in the portable table.
static inline float decode_scale(unsigned v) {
    return cf_cuda_from_e4m3(v<127 ? v : 127);
}
#define SCALE(I) decode_scale(I)
#else
#define SCALE(I) fp8[I]
#endif

// The grouped down grid has enough warps to compute four adjacent
// channels at once. Each row of the group reuses the same decoded
// weights, and each set of four activations feeds both channel pairs.
#if defined(EXPERT_GROUP) && defined(EXPERT_DOWN)
#define DOWN_CHANNELS 4
#define SECOND_PAIR(CODE) CODE
#else
#define DOWN_CHANNELS 2
#define SECOND_PAIR(CODE)
#endif

// On Thor use a uniform loop bound for both projections. Only the
// longer gate/up rows benefit from pointer-width offsets.
#if defined(EXPERT_NATIVE) && !defined(EXPERT_DOWN)
typedef unsigned long StripeIndex;
#else
typedef unsigned StripeIndex;
#endif
#ifdef EXPERT_NATIVE
#define FIRST_STRIPE 0
#define STRIPE_AT(I) (lane+(I))
#else
#define FIRST_STRIPE lane
#define STRIPE_AT(I) (I)
#endif

// A warp consumes 128 columns per stripe. Four stripes cover the entire
// down row or a quarter of a gate/up row.
#define STRIPE(I,ROWS) do { \
    StripeIndex j=(I); \
    const float *p=x+4*j; \
    float x0,x1,x2,x3; \
    if (unaligned) { x0=p[0]; x1=p[1]; x2=p[2]; x3=p[3]; } \
    else LOAD(p); \
    unsigned long long u=cf_cuda_unpack_e2m1x4(wa[j]); \
    float s=SCALE(sa[j/4]); \
    a+=s*DOT4(u); \
    unsigned long long v=cf_cuda_unpack_e2m1x4(wb[j]); \
    float t=SCALE(sb[j/4]); \
    b+=t*DOT4(v); \
    SECOND_PAIR( \
        unsigned long long u2=cf_cuda_unpack_e2m1x4(wa[j+2*ROW_WORDS]); \
        float s2=SCALE(sa[j/4+ROW_WORDS/2]); \
        a2+=s2*DOT4(u2); \
        unsigned long long v2=cf_cuda_unpack_e2m1x4(wb[j+2*ROW_WORDS]); \
        float t2=SCALE(sb[j/4+ROW_WORDS/2]); \
        b2+=t2*DOT4(v2); \
    ) \
    if ((ROWS)>1) { \
        LOAD(second+4*j); \
        c+=s*DOT4(u); \
        d+=t*DOT4(v); \
        SECOND_PAIR(c2+=s2*DOT4(u2); d2+=t2*DOT4(v2);) \
    } \
    if ((ROWS)>2) { \
        LOAD(third+4*j); \
        e+=s*DOT4(u); \
        f+=t*DOT4(v); \
        SECOND_PAIR(e2+=s2*DOT4(u2); f2+=t2*DOT4(v2);) \
    } \
    if ((ROWS)>3) { \
        LOAD(fourth+4*j); \
        g+=s*DOT4(u); \
        hsum+=t*DOT4(v); \
        SECOND_PAIR(g2+=s2*DOT4(u2); hsum2+=t2*DOT4(v2);) \
    } \
} while (0)
// Unroll four stripes for one token, two for a pair and one for
// larger groups. Visit columns in the same order in every case.
#define FOUR(I) do { \
    STRIPE(I,1); STRIPE(I+32,1); \
    STRIPE(I+64,1); STRIPE(I+96,1); \
} while (0)
#ifdef EXPERT_DOWN
#define ROW_WORDS 128
#else
#define ROW_WORDS 512
#endif
// The grouped down loop makes one pass. Keeping the loop lets the
// compiler use the same uniform bounds for all group sizes on Thor.
#if defined(EXPERT_DOWN) && !defined(EXPERT_GROUP)
#define PROJECT_ONE() FOUR(lane)
#else
#define PROJECT_ONE() for (StripeIndex i=FIRST_STRIPE; i<ROW_WORDS; i+=128) FOUR(STRIPE_AT(i))
#endif
#define PROJECT_MANY(ROWS) for (StripeIndex i=FIRST_STRIPE; i<ROW_WORDS; i+=32) STRIPE(STRIPE_AT(i),ROWS)
#if defined(EXPERT_NATIVE) && defined(EXPERT_GROUP) && !defined(EXPERT_DOWN)
// PackedBatch places factors after two pointer arrays. Gate and up
// always start at an even index, so the pair is eight-byte aligned.
#define LOAD_FACTORS() \
    unsigned long long pair=cf_cuda_load_f32x2(factors+m); \
    float gate_factor=cf_cuda_uint_as_float(pair), up_factor=cf_cuda_uint_as_float(pair>>32)
#define FACTOR_A gate_factor
#define FACTOR_B up_factor
#else
#define LOAD_FACTORS()
#define FACTOR_A factors[m]
#define FACTOR_B factors[down ? m : m+1]
#endif
#define OUTPUT(A,B,IDX) do { \
    A=cf_cuda_warp_sum(A)*FACTOR_A; \
    B=cf_cuda_warp_sum(B)*FACTOR_B; \
    if (down) { if (!lane) out[(IDX)+1]=B; } \
    else A=A*B/(1.0f+cf_cuda_exp2(-1.44269504f*A)); \
    if (!lane) out[IDX]=A; \
} while (0)

void experts(const unsigned short **weights, const unsigned char **scales,
             const float *factors, const float *fp8, const float *x, float *out,
#ifdef EXPERT_GROUP
             const unsigned long *routes) {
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
    if (down) idx*=DOWN_CHANNELS;
#if defined(EXPERT_NATIVE) && defined(EXPERT_GROUP) && defined(EXPERT_DOWN)
    // At four channels per warp, each route spans 512 warps. Derive
    // the route from the block so the slot branches are uniform.
    unsigned expert=cf_cuda_block()*(cf_cuda_block_size()/32)/512;
#else
    unsigned expert=down ? idx/2048 : idx/512;
#endif
    const float *second=x,*third=x,*fourth=x;
    float a=0, b=0, c=0, d=0, e=0, f=0, g=0, hsum=0;
#if DOWN_CHANNELS == 4
    float a2=0, b2=0, c2=0, d2=0, e2=0, f2=0, g2=0, hsum2=0;
#endif
#ifdef EXPERT_GROUP
    unsigned long slots=routes[expert];
    expert=slots&65535;
    unsigned slot2=(slots>>16)&65535, slot3=(slots>>32)&65535, slot4=slots>>48;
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
    LOAD_FACTORS();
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
                SECOND_PAIR(OUTPUT(g2,hsum2,slot4*width+channel+2);)
            } else {
                PROJECT_MANY(3);
            }
            OUTPUT(e,f,slot3*width+channel);
            SECOND_PAIR(OUTPUT(e2,f2,slot3*width+channel+2);)
        } else {
            for (StripeIndex i=FIRST_STRIPE; i<ROW_WORDS; i+=64) {
                STRIPE(STRIPE_AT(i),2);
                STRIPE(STRIPE_AT(i)+32,2);
            }
        }
        OUTPUT(c,d,slot2*width+channel);
        SECOND_PAIR(OUTPUT(c2,d2,slot2*width+channel+2);)
    } else
#endif
    {
        PROJECT_ONE();
    }
    OUTPUT(a,b,idx);
    SECOND_PAIR(OUTPUT(a2,b2,idx+2);)
}
