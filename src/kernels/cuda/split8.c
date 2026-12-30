#include "cf_cuda.h"
#include "projection.h"

// A warp computes two adjacent output channels for four tokens. Keep
// eight FP32 sums per dot, as in bf16.c. Both channels reuse each pair
// of FP32 activations. Each weight pair feeds all four tokens.
#ifdef CF_CUDA_HAS_LOAD_STREAM_U32
#define WEIGHT(P) cf_cuda_load_stream_u32(P)
#else
#define WEIGHT(P) (*(P))
#endif
#define WEIGHTS(K,A,B) \
    unsigned lo##A=WEIGHT(w+j+(K)), hi##A=WEIGHT(w+j+(K)+cols/2); \
    float u##A=cf_cuda_from_bf16(lo##A&65535), u##B=cf_cuda_from_bf16(lo##A>>16); \
    float v##A=cf_cuda_from_bf16(hi##A&65535), v##B=cf_cuda_from_bf16(hi##A>>16)
#define PAIR(I,K,A,B) do { \
    unsigned long long pair=cf_cuda_load_f32x2(p+(K)+cols*(I)); \
    float a=cf_cuda_uint_as_float(pair), b=cf_cuda_uint_as_float(pair>>32); \
    s##I##A+=u##A*a; s##I##B+=u##B*b; \
    t##I##A+=v##A*a; t##I##B+=v##B*b; \
} while (0)
#define PROJECT(I) do { \
    PAIR(I,0,0,1); PAIR(I,64,2,3); \
    PAIR(I,128,4,5); PAIR(I,192,6,7); \
} while (0)
#define SUMS(S) float S##0=0,S##1=0,S##2=0,S##3=0,S##4=0,S##5=0,S##6=0,S##7=0
#define REDUCE(S) cf_cuda_warp_sum(((S##0+S##1)+(S##2+S##3))+((S##4+S##5)+(S##6+S##7)))

#if defined(SPLIT_FOUR)
#define TAIL_ARG
#else
#define TAIL_ARG ,unsigned n
#define SPLIT_TAIL
#endif

void split8(const unsigned *w,const float *x,float *y,unsigned rows,unsigned cols TAIL_ARG) {
    unsigned lane=cf_cuda_lane();
    unsigned warp=__cf_tid()/32;
#ifdef SPLIT_FOUR
    unsigned token=0, row=warp*2;
#elif defined(SPLIT_PROMPT)
    // Visit every four-token window while a 128-channel strip of the
    // weight matrix is hot. Each window has its own output rows.
    unsigned windows=(n+3)/4;
    unsigned strip=warp/64/windows;
    unsigned token=(warp/64-strip*windows)*4;
    // Slide the last window back to the last four live inputs. The
    // preceding window stops its stores where this one begins.
    if (token+4>n) token=n-4;
    unsigned row=strip*128+warp%64*2;
#else
    // Cover the first and last four inputs. For five to seven tokens
    // the two windows overlap, but only the second writes those rows.
    unsigned token=(warp/64%2)*(n-4);
    unsigned row=warp/128*128+warp%64*2;
#endif
    if (row>=rows) return;
    SELECT_PROJECTION();
    x+=token*cols;
    y+=token*rows;
    w+=row*(cols/2);
    SUMS(s0); SUMS(t0); SUMS(s1); SUMS(t1);
    SUMS(s2); SUMS(t2); SUMS(s3); SUMS(t3);
    for (unsigned j=lane; j<cols/2; j+=128) {
        const float *p=x+2*j;
        WEIGHTS(0,0,1); WEIGHTS(32,2,3);
        WEIGHTS(64,4,5); WEIGHTS(96,6,7);
        PROJECT(0); PROJECT(1); PROJECT(2); PROJECT(3);
    }
    float a=REDUCE(s0), b=REDUCE(t0);
    float c=REDUCE(s1), d=REDUCE(t1);
    float e=REDUCE(s2), f=REDUCE(t2);
    float g=REDUCE(s3), h=REDUCE(t3);
    if (!lane) {
        y[row]=a; y[row+1]=b;
#ifdef SPLIT_TAIL
        if (n==token+5) return;
#endif
        y[row+rows]=c; y[row+rows+1]=d;
#ifdef SPLIT_TAIL
        if (n==token+6) return;
#endif
        y[row+2*rows]=e; y[row+2*rows+1]=f;
#ifdef SPLIT_TAIL
        if (n==token+7) return;
#endif
        y[row+3*rows]=g; y[row+3*rows+1]=h;
    }
}
