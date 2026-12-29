#include "hcdown.h"

// One block per output of the 256x8192 down and 4x8192 injection matrices.
// Each warp takes one pair from the original eight BF16 accumulators.
// Joining the four pair sums before shuffling preserves the GEMV tree.
#define ACC(A,B,I) A+=lo*p[I]; B+=hi*p[I+1]
#define PAIR(A,B,I) do { \
    unsigned long long v=cf_cuda_load_f32x2(p+(I)); \
    A+=lo*cf_cuda_uint_as_float(v); B+=hi*cf_cuda_uint_as_float(v>>32); \
} while (0)
#define GROUP(OP,V,I) { \
    float lo=cf_cuda_from_bf16(V&65535), hi=cf_cuda_from_bf16(V>>16); \
    const float *p=base+I; \
    OP(a,b,0); \
    if (n>1) { OP(c,d,8192); } \
    if (n>2) { OP(e,f,16384); } \
    if (n>3) { OP(g,h,24576); } }

#ifdef CF_CUDA_HAS_LOAD_STREAM_U32
#define WEIGHT(I) cf_cuda_load_stream_u32(q+(I))
#else
#define WEIGHT(I) q[I]
#endif
#define PROJECT(OP) \
    for (unsigned j=0; j<4096; j+=512) { \
        const unsigned *q=w+j; \
        const float *base=x+2*j; \
        unsigned v0=WEIGHT(0), v1=WEIGHT(128), v2=WEIGHT(256), v3=WEIGHT(384); \
        GROUP(OP,v0,0); \
        GROUP(OP,v1,256); \
        GROUP(OP,v2,512); \
        GROUP(OP,v3,768); \
    }

void hcdown(const unsigned *down,const unsigned *inject,const float *x,
            float *low,float *scales,unsigned n,unsigned activate) {
    unsigned lane=cf_cuda_lane();
    unsigned row=cf_cuda_block();
    // A second grid segment owns tokens 4..7, including short tails.
    if (row>=260) {
        row-=260;
        n-=4;
        x+=4*8192;
        low+=4*256;
        scales+=4*4;
    }
    unsigned tid=cf_cuda_thread();
    float *s=SHARED_FLOATS(4*128);
    const unsigned *w=down;
    float *out=low;
    unsigned width=256;
    if (row>=256) {
        row-=256;
        w=inject;
        out=scales;
        width=4;
    }
    float a=0,b=0,c=0,d=0,e=0,f=0,g=0,h=0;
    w+=row*4096+tid;
    x+=tid*2;
    // The row stride and every lane offset preserve pair alignment.
    if ((unsigned long)x&7) {
        PROJECT(ACC)
    } else {
        PROJECT(PAIR)
    }
    s[tid]=a+b;
    s[tid+128]=c+d;
    s[tid+256]=e+f;
    s[tid+384]=g+h;
    cf_cuda_barrier();
    unsigned token=tid/32;
    if (token>=n) return;
    STORE_CHANNEL(0,0);
}
