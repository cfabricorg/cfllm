#include "cf_cuda.h"

// A warp consumes 128 columns per stripe. Four stripes cover the entire
// down row or a quarter of a gate/up row. Keep the original accumulation
// order while exposing independent packed weight and scale loads.
#define STRIPE(I) do { \
    unsigned j=(I); \
    const float *p=x+4*j; \
    float x0,x1,x2,x3; \
    if (!down && ((unsigned long)p&7)) { x0=p[0]; x1=p[1]; x2=p[2]; x3=p[3]; } \
    else { \
        unsigned long long l=cf_cuda_load_f32x2(p), h=cf_cuda_load_f32x2(p+2); \
        x0=cf_cuda_uint_as_float(l); x1=cf_cuda_uint_as_float(l>>32); \
        x2=cf_cuda_uint_as_float(h); x3=cf_cuda_uint_as_float(h>>32); \
    } \
    unsigned u=wa[j]; \
    float s=fp8[sa[j/4]]; \
    a+=s*((fp4[u&15]*x0+fp4[(u>>4)&15]*x1)+(fp4[(u>>8)&15]*x2+fp4[u>>12]*x3)); \
    if (!down) { \
        unsigned v=wb[j]; \
        float t=fp8[sb[j/4]]; \
        b+=t*((fp4[v&15]*x0+fp4[(v>>4)&15]*x1)+(fp4[(v>>8)&15]*x2+fp4[v>>12]*x3)); \
    } \
} while (0)

// One warp computes one activation. Gate and up reuse the same four inputs.
// Down reads the 512 activated values once per output row.
void experts(const unsigned short **weights, const unsigned char **scales,
             const float *factors, const float *fp4, const float *fp8,
             const float *x, float *out, unsigned widths) {
#ifdef EXPERT_DOWN
    const unsigned down=1;
#else
    const unsigned down=0;
#endif
    unsigned lane=cf_cuda_lane();
    unsigned idx=__cf_tid()/32;
    unsigned expert=down ? idx/2048 : idx/512;
    unsigned keep=(widths>>((expert/8)*8))&255;
    if (expert%8>=keep) return;
    unsigned m=down ? expert : expert*2;
    unsigned base=down ? (idx%2048)*128 : (idx%512)*512;
    unsigned offset=down ? expert*512 : (expert/8)*2048;
    const unsigned short *wa=weights[m]+base, *wb=wa;
    const unsigned char *sa=scales[m]+base/4, *sb=sa;
    if (!down) {
        wb=weights[m+1]+base;
        sb=scales[m+1]+base/4;
    }
    x+=offset;
    float a=0, b=0;
    // The aligned down input comes from scratch->hidden. Four 128-column
    // stripes cover it exactly. No loop test or second iteration is needed.
#ifdef EXPERT_DOWN
    {
        unsigned i=lane;
#else
    for (unsigned i=lane; i<512; i+=128) {
#endif
        STRIPE(i);
        STRIPE(i+32);
        STRIPE(i+64);
        STRIPE(i+96);
    }
    a=cf_cuda_warp_sum(a)*factors[m];
    if (!down) {
        b=cf_cuda_warp_sum(b)*factors[m+1];
        a=a*b/(1.0f+cf_cuda_exp2(-1.44269504f*a));
    }
    if (!lane) out[idx]=a;
}
