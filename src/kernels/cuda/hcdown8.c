#include "hcdown.h"

// Each aligned FP32 pair feeds two adjacent output channels. At eight
// tokens a block consumes both weight rows once. Shorter tiles use two
// blocks so the extra accumulators don't penalize the tail.
#define PAIR(I) do { \
    unsigned long long v=cf_cuda_load_f32x2(p+(I)*8192); \
    float a=cf_cuda_uint_as_float(v), b=cf_cuda_uint_as_float(v>>32); \
    a0##I+=lo0*a; b0##I+=hi0*b; \
    a1##I+=lo1*a; b1##I+=hi1*b; \
} while (0)
#if defined(HC_FULL) && defined(CF_CUDA_HAS_LOAD_STREAM_U32)
#define WEIGHTS(K) unsigned v0=cf_cuda_load_stream_u32(w+j+(K)), v1=cf_cuda_load_stream_u32(w+j+(K)+4096)
#else
#define WEIGHTS(K) unsigned v0=w[j+(K)], v1=w[j+(K)+4096]
#endif
#ifdef HC_FULL
#define TOKENS() PAIR(0); PAIR(1); PAIR(2); PAIR(3); PAIR(4); PAIR(5); PAIR(6); PAIR(7)
#else
#define TOKENS() do { \
    PAIR(0); \
    if (n>1) PAIR(1); \
    if (n>2) PAIR(2); \
    if (n>3) PAIR(3); \
} while (0)
#endif
#define GROUP(K) do { \
    WEIGHTS(K); \
    float lo0=cf_cuda_from_bf16(v0&65535), hi0=cf_cuda_from_bf16(v0>>16); \
    float lo1=cf_cuda_from_bf16(v1&65535), hi1=cf_cuda_from_bf16(v1>>16); \
    const float *p=x+2*(j+(K)); \
    TOKENS(); \
} while (0)

void hcdown8(const unsigned *down,const unsigned *inject,const float *x,
             float *low,float *scales,unsigned n,unsigned activate) {
    unsigned lane=cf_cuda_lane();
    unsigned row=cf_cuda_block();
#ifdef HC_FULL
    // Cover a pair of output channels across all eight-token tiles.
    unsigned tiles=n/8, channel=row/tiles, tile=row-channel*tiles;
    row=channel;
    x+=tile*8*8192;
    low+=tile*8*256;
    scales+=tile*8*4;
#else
    // The second 130 blocks cover the remaining tokens.
    if (row>=130) {
        row-=130;
        n-=4;
        x+=4*8192;
        low+=4*256;
        scales+=4*4;
    }
#endif
    row*=2;
    unsigned tid=cf_cuda_thread();
#ifdef HC_FULL
    float *s=SHARED_FLOATS(16*128);
#else
    float *s=SHARED_FLOATS(8*128);
#endif
    const unsigned *w=down;
    float *out=low;
    unsigned width=256;
    if (row>=256) {
        row-=256;
        w=inject;
        out=scales;
        width=4;
    }
#ifdef HC_FULL
    float a04=0,b04=0,a05=0,b05=0,a06=0,b06=0,a07=0,b07=0;
#endif
    float a00=0,b00=0,a01=0,b01=0,a02=0,b02=0,a03=0,b03=0;
#ifdef HC_FULL
    float a14=0,b14=0,a15=0,b15=0,a16=0,b16=0,a17=0,b17=0;
#endif
    float a10=0,b10=0,a11=0,b11=0,a12=0,b12=0,a13=0,b13=0;
    w+=row*4096+tid;
    x+=tid*2;
#ifdef HC_FULL
    for (unsigned j=0; j<4096; j+=256) {
        GROUP(0); GROUP(128);
    }
#else
    for (unsigned j=0; j<4096; j+=512) {
        GROUP(0); GROUP(128); GROUP(256); GROUP(384);
    }
#endif
    s[tid]=a00+b00;
    s[tid+128]=a01+b01;
    s[tid+256]=a02+b02;
    s[tid+384]=a03+b03;
    s[tid+512]=a10+b10;
    s[tid+640]=a11+b11;
    s[tid+768]=a12+b12;
    s[tid+896]=a13+b13;
#ifdef HC_FULL
    s[tid+1024]=a04+b04;
    s[tid+1152]=a05+b05;
    s[tid+1280]=a06+b06;
    s[tid+1408]=a07+b07;
    s[tid+1536]=a14+b14;
    s[tid+1664]=a15+b15;
    s[tid+1792]=a16+b16;
    s[tid+1920]=a17+b17;
#endif
    cf_cuda_barrier();
    unsigned token=tid/32;
#ifndef HC_FULL
    if (token>=n) return;
#endif
    STORE_CHANNEL(0,0);
    STORE_CHANNEL(1,0);
#ifdef HC_FULL
    // Keep the scratch base fixed so both halves use shared loads.
    out+=width*4;
    STORE_CHANNEL(0,1024);
    STORE_CHANNEL(1,1024);
#endif
}
