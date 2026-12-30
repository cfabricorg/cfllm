#include "cf_cuda.h"
#include "projection.h"

// One warp per output column. Each lane loads eight weights once for
// two through eight rows. Compile out missing rows so tails never overread x
// or allocate their accumulators. Preserve the scalar decode reduction tree.
#ifndef PREFILL_ROWS
#define PREFILL_ROWS 4
#endif
// Keep the reused input rows hot while streaming packed BF16 weights.
#if defined(CF_CUDA_HAS_LOAD_STREAM_U32) && (PREFILL_ROWS == 4 || PREFILL_ROWS == 8)
#define WEIGHT(Q,I) cf_cuda_load_stream_u32((Q)+(I))
#else
#define WEIGHT(Q,I) (Q)[I]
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
#define ROW2(OP) p+=cols; OP(a2,b2,c2,d2,e2,f2,g2,h2)
#else
#define ROW2(OP)
#endif
#if PREFILL_ROWS >= 4
#define ROW3(OP) p+=cols; OP(a3,b3,c3,d3,e3,f3,g3,h3)
#else
#define ROW3(OP)
#endif
#if PREFILL_ROWS >= 5
#define ROW4(OP) p+=cols; OP(a4,b4,c4,d4,e4,f4,g4,h4)
#else
#define ROW4(OP)
#endif
#if PREFILL_ROWS >= 6
#define ROW5(OP) p+=cols; OP(a5,b5,c5,d5,e5,f5,g5,h5)
#else
#define ROW5(OP)
#endif
#if PREFILL_ROWS >= 7
#define ROW6(OP) p+=cols; OP(a6,b6,c6,d6,e6,f6,g6,h6)
#else
#define ROW6(OP)
#endif
#if PREFILL_ROWS >= 8
#define ROW7(OP) p+=cols; OP(a7,b7,c7,d7,e7,f7,g7,h7)
#else
#define ROW7(OP)
#endif
#define PROJECT_ROWS(OP) \
    for (unsigned j=lane; j<cols/2; j+=128) { \
        const unsigned *q=w+j; \
        unsigned lo=WEIGHT(q,0), hi=WEIGHT(q,32); \
        unsigned u=WEIGHT(q,64), v=WEIGHT(q,96); \
        float w0=cf_cuda_from_bf16(lo&65535), w1=cf_cuda_from_bf16(lo>>16); \
        float w2=cf_cuda_from_bf16(hi&65535), w3=cf_cuda_from_bf16(hi>>16); \
        float w4=cf_cuda_from_bf16(u&65535), w5=cf_cuda_from_bf16(u>>16); \
        float w6=cf_cuda_from_bf16(v&65535), w7=cf_cuda_from_bf16(v>>16); \
        const float *p=x+2*j; \
        OP(a0,b0,c0,d0,e0,f0,g0,h0); \
        p+=cols; \
        OP(a1,b1,c1,d1,e1,f1,g1,h1); \
        ROW2(OP); \
        ROW3(OP); \
        ROW4(OP); ROW5(OP); ROW6(OP); ROW7(OP); \
    }

#ifdef PROMPT_PROJ
#define TILE_ARG ,unsigned n
#else
#define TILE_ARG
#endif

void prefill(const unsigned *w, const float *x, float *y, unsigned rows, unsigned cols TILE_ARG) {
    unsigned lane=cf_cuda_lane();
    unsigned row=__cf_tid()/32;
#ifdef PROMPT_PROJ
    // Interleave eight-row tiles of a strip, including the scalar gate
    // between the router and the two shared expert projections.
    unsigned tiles=(n+7)/8;
    unsigned strip=row/128/tiles;
    unsigned first=(row/128-strip*tiles)*8;
    row=strip*128+row%128;
    // Slide a partial final tile over the preceding one for reads.
    // Only its new rows have a single writer in this tile.
    unsigned skip=first+8>n ? first+8-n : 0;
    first-=skip;
#else
    unsigned skip=0;
#endif
    if (row>=rows) return;
    SELECT_PROJECTION();
#ifdef PROMPT_PROJ
    x+=first*cols;
    y+=first*rows;
#endif
    float a0=0,b0=0,c0=0,d0=0,e0=0,f0=0,g0=0,h0=0;
    float a1=0,b1=0,c1=0,d1=0,e1=0,f1=0,g1=0,h1=0;
#if PREFILL_ROWS >= 3
    float a2=0,b2=0,c2=0,d2=0,e2=0,f2=0,g2=0,h2=0;
#endif
#if PREFILL_ROWS >= 4
    float a3=0,b3=0,c3=0,d3=0,e3=0,f3=0,g3=0,h3=0;
#endif
#if PREFILL_ROWS >= 5
    float a4=0,b4=0,c4=0,d4=0,e4=0,f4=0,g4=0,h4=0;
#endif
#if PREFILL_ROWS >= 6
    float a5=0,b5=0,c5=0,d5=0,e5=0,f5=0,g5=0,h5=0;
#endif
#if PREFILL_ROWS >= 7
    float a6=0,b6=0,c6=0,d6=0,e6=0,f6=0,g6=0,h6=0;
#endif
#if PREFILL_ROWS >= 8
    float a7=0,b7=0,c7=0,d7=0,e7=0,f7=0,g7=0,h7=0;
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
#if PREFILL_ROWS >= 5
    float r4=REDUCE(a4,b4,c4,d4,e4,f4,g4,h4);
#endif
#if PREFILL_ROWS >= 6
    float r5=REDUCE(a5,b5,c5,d5,e5,f5,g5,h5);
#endif
#if PREFILL_ROWS >= 7
    float r6=REDUCE(a6,b6,c6,d6,e6,f6,g6,h6);
#endif
#if PREFILL_ROWS >= 8
    float r7=REDUCE(a7,b7,c7,d7,e7,f7,g7,h7);
#endif
    if (!lane) {
        if (skip<=0) y[row]=r0;
        if (skip<=1) y[row+rows]=r1;
#if PREFILL_ROWS >= 3
        if (skip<=2) y[row+rows*2]=r2;
#endif
#if PREFILL_ROWS >= 4
        if (skip<=3) y[row+rows*3]=r3;
#endif
#if PREFILL_ROWS >= 5
        if (skip<=4) y[row+rows*4]=r4;
#endif
#if PREFILL_ROWS >= 6
        if (skip<=5) y[row+rows*5]=r5;
#endif
#if PREFILL_ROWS >= 7
        if (skip<=6) y[row+rows*6]=r6;
#endif
#if PREFILL_ROWS >= 8
        y[row+rows*7]=r7;
#endif
    }
}
