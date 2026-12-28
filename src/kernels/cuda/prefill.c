#include "cf_cuda.h"
#include "projection.h"

// One warp per output column. Each lane loads eight weights once for
// two to four rows. Compile out missing rows so tails never overread x
// or allocate their accumulators. Preserve the scalar decode reduction tree.
#ifndef PREFILL_ROWS
#define PREFILL_ROWS 4
#endif
#define ACCUM(A,B,C,D,E,F,G,H) \
    A+=w0*p[0]; B+=w1*p[1]; C+=w2*p[64]; D+=w3*p[65]; \
    E+=w4*p[128]; F+=w5*p[129]; G+=w6*p[192]; H+=w7*p[193]
#define PAIR(A,B,I,J,K) do { \
    unsigned long long pair=cf_cuda_load_f32x2(p+(K)); \
    A+=I*cf_cuda_uint_as_float(pair); B+=J*cf_cuda_uint_as_float(pair>>32); \
} while (0)
#define WIDE(A,B,C,D,E,F,G,H) do { \
    PAIR(A,B,w0,w1,0); PAIR(C,D,w2,w3,64); \
    PAIR(E,F,w4,w5,128); PAIR(G,H,w6,w7,192); \
} while (0)
#define REDUCE(A,B,C,D,E,F,G,H) cf_cuda_warp_sum(((A+B)+(C+D))+((E+F)+(G+H)))

#if PREFILL_ROWS >= 3
#define THIRD(OP) p+=cols; OP(a2,b2,c2,d2,e2,f2,g2,h2)
#else
#define THIRD(OP)
#endif
#if PREFILL_ROWS >= 4
#define FOURTH(OP) p+=cols; OP(a3,b3,c3,d3,e3,f3,g3,h3)
#else
#define FOURTH(OP)
#endif
#define PROJECT_ROWS(OP) \
    for (unsigned j=lane; j<cols/2; j+=128) { \
        const unsigned *q=w+j; \
        unsigned lo=q[0], hi=q[32]; \
        unsigned u=q[64], v=q[96]; \
        float w0=cf_cuda_from_bf16(lo&65535), w1=cf_cuda_from_bf16(lo>>16); \
        float w2=cf_cuda_from_bf16(hi&65535), w3=cf_cuda_from_bf16(hi>>16); \
        float w4=cf_cuda_from_bf16(u&65535), w5=cf_cuda_from_bf16(u>>16); \
        float w6=cf_cuda_from_bf16(v&65535), w7=cf_cuda_from_bf16(v>>16); \
        const float *p=x+2*j; \
        OP(a0,b0,c0,d0,e0,f0,g0,h0); \
        p+=cols; \
        OP(a1,b1,c1,d1,e1,f1,g1,h1); \
        THIRD(OP); \
        FOURTH(OP); \
    }

void prefill(const unsigned *w, const float *x, float *y, unsigned rows, unsigned cols) {
    unsigned lane=cf_cuda_lane();
    unsigned row=__cf_tid()/32;
    if (row>=rows) return;
    SELECT_PROJECTION();
    float a0=0,b0=0,c0=0,d0=0,e0=0,f0=0,g0=0,h0=0;
    float a1=0,b1=0,c1=0,d1=0,e1=0,f1=0,g1=0,h1=0;
#if PREFILL_ROWS >= 3
    float a2=0,b2=0,c2=0,d2=0,e2=0,f2=0,g2=0,h2=0;
#endif
#if PREFILL_ROWS >= 4
    float a3=0,b3=0,c3=0,d3=0,e3=0,f3=0,g3=0,h3=0;
#endif
    w+=row*(cols/2);
    // Two adjacent FP32 activations per lane fit one aligned load.
    // Every row has the same alignment. Keep the scalar path for
    // shifted inputs and long rows, where wider loads cost throughput.
    if (cols<=4096 && !((unsigned long)x&7)) {
        PROJECT_ROWS(WIDE)
    } else {
        PROJECT_ROWS(ACCUM)
    }
    float r0=REDUCE(a0,b0,c0,d0,e0,f0,g0,h0);
    float r1=REDUCE(a1,b1,c1,d1,e1,f1,g1,h1);
#if PREFILL_ROWS >= 3
    float r2=REDUCE(a2,b2,c2,d2,e2,f2,g2,h2);
#endif
#if PREFILL_ROWS >= 4
    float r3=REDUCE(a3,b3,c3,d3,e3,f3,g3,h3);
#endif
    if (!lane) {
        y[row]=r0;
        y[row+rows]=r1;
#if PREFILL_ROWS >= 3
        y[row+rows*2]=r2;
#endif
#if PREFILL_ROWS >= 4
        y[row+rows*3]=r3;
#endif
    }
}
