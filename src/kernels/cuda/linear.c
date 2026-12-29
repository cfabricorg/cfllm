// The same row kernel runs as CFabric PTX and as native HIP wave32 code.
// One warp reuses a weight row for up to four input rows. NVFP4 pairs are adjacent. MXFP4 pairs
// straddle the two halves of a 32-element block.
#ifndef CFLLM_HIP_KERNELS
#include "cf_cuda.h"
#define LOCAL static inline
#define GRID
#else
#define LOCAL static __device__ inline
#define GRID __global__
#endif
#include "../linear.h"
#include "ggvalue.h"

LOCAL float fp4_value(unsigned code) {
    unsigned mag=code&7;
    // E2M1 has one subnormal magnitude, 0.5. Form the FP32 sign,
    // biased exponent and high mantissa bit directly for both nibbles.
    unsigned bits=(mag+252-(mag==1))<<22;
    return cf_cuda_uint_as_float(((code&8)<<28)|(mag ? bits : 0));
}

#ifndef CFLLM_HIP_KERNELS
#include "nvfp4.h"
#endif

GRID void linear(const unsigned char *w,const unsigned char *scales,float factor,
                 unsigned rows,unsigned cols,const float *x,float *out,unsigned n,unsigned type) {
    unsigned lane=cf_cuda_lane(), warp=__cf_tid()/32;
    unsigned groups=(n+3)/4, row=warp/groups;
    if (row>=rows) return;
    unsigned first=(warp%groups)*4, count=n-first;
    x+=first*cols;
    out+=first*rows+row;
    float a=0,b=0,c=0,d=0;
#define ACCUMULATE(DOT) do { \
    a+=DOT(x); \
    if (count>1) b+=DOT(x+cols); \
    if (count>2) c+=DOT(x+2*cols); \
    if (count>3) d+=DOT(x+3*cols); \
} while (0)
    if (type==LINEAR_BF16) {
        const unsigned short *p=(const unsigned short *)w+(unsigned long)row*cols;
        // Preserve the per-lane FMA order while overlapping weight
        // loads. A one-row tail needs no tests inside the hot loop.
#define ONE(v) (weight*(v)[index])
#define STRIPE(step) do { \
    unsigned index=j+(step); \
    float weight=cf_cuda_from_bf16(p[index]); \
    ACCUMULATE(ONE); \
} while (0)
#ifndef CFLLM_HIP_KERNELS
#define SINGLE(step) a+=cf_cuda_from_bf16(p[j+(step)])*x[j+(step)]
#define STRIPES(op) \
    op(0); op(32); op(64); op(96); op(128); op(160); op(192); op(224); \
    op(256); op(288); op(320); op(352); op(384); op(416); op(448); op(480)
        if (!(cols%512)) {
            if (count==1) {
                for (unsigned j=lane;j<cols;j+=512) { STRIPES(SINGLE); }
            } else {
                for (unsigned j=lane;j<cols;j+=512) { STRIPES(STRIPE); }
            }
        } else
#undef STRIPES
#undef SINGLE
#endif
        for (unsigned j=lane;j<cols;j+=32) STRIPE(0);
#undef STRIPE
#undef ONE
    } else if (type==LINEAR_NVFP4) {
        w+=row*(cols/2);
        scales+=row*(cols/16);
        for (unsigned j=lane;j<cols/2;j+=32) {
            unsigned pair=w[j], s=scales[j/8];
#ifdef CFLLM_HIP_KERNELS
            unsigned e=s>>3;
            float scale=e ? cf_cuda_uint_as_float(((e+120)<<23)|((s&7)<<20)) : s*(1.0f/512);
            if (s>=127) scale=cf_cuda_uint_as_float(0x7fc00000u);
            float lo=fp4_value(pair),hi=fp4_value(pair>>4);
#define NV(v) (scale*(lo*(v)[2*j]+hi*(v)[2*j+1]))
#else
            float scale=nv_scale(s);
            // E2M1 fits in binary16 exactly. CFabric decodes the pair
            // with byte permutations or the native Blackwell converter.
            unsigned long long v=cf_cuda_unpack_e2m1x4(pair);
            float lo=cf_cuda_from_f16(v),hi=cf_cuda_from_f16(v>>16);
#define NV(v) (scale*nv_pair((v)+2*j,lo,hi))
#endif
            ACCUMULATE(NV);
#undef NV
        }
        a*=factor;
        if (count>1) b*=factor;
        if (count>2) c*=factor;
        if (count>3) d*=factor;
    } else if (type==LINEAR_MXFP4) {
        w+=(unsigned long)row*(cols/32*17);
        for (unsigned j=lane;j<cols/2;j+=32) {
            unsigned block=j/16, k=j%16, at=block*32+k;
            unsigned e=w[block*17], pair=w[block*17+1+k];
            float scale=cf_cuda_uint_as_float(e ? e<<23 : 0x00400000u);
            float lo=fp4_value(pair),hi=fp4_value(pair>>4);
#define MX(v) (scale*(lo*(v)[at]+hi*(v)[at+16]))
            ACCUMULATE(MX);
#undef MX
        }
    } else {
        w+=(unsigned long)row*gg_row_bytes(type,cols);
        for (unsigned j=lane;j<cols;j+=32) {
            float weight=gg_value(w,type,j);
#define GG_TERM(v) (weight*(v)[j])
            ACCUMULATE(GG_TERM);
#undef GG_TERM
        }
    }
#undef ACCUMULATE
    a=cf_cuda_warp_sum(a);
    if (count>1) b=cf_cuda_warp_sum(b);
    if (count>2) c=cf_cuda_warp_sum(c);
    if (count>3) d=cf_cuda_warp_sum(d);
    if (!lane) {
        out[0]=a;
        if (count>1) out[rows]=b;
        if (count>2) out[2*rows]=c;
        if (count>3) out[3*rows]=d;
    }
}
