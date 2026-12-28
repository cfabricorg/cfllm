#include "hcdown.h"

// Use each aligned FP32 pair twice. Each block projects four tokens
// onto two adjacent channels of either the down or injection matrix.
#define PAIR(I) do { \
    unsigned long long v=cf_cuda_load_f32x2(p+(I)*8192); \
    float a=cf_cuda_uint_as_float(v), b=cf_cuda_uint_as_float(v>>32); \
    a0##I+=lo0*a; b0##I+=hi0*b; \
    a1##I+=lo1*a; b1##I+=hi1*b; \
} while (0)
#define GROUP(K) do { \
    unsigned v0=w[j+(K)], v1=w[j+(K)+4096]; \
    float lo0=cf_cuda_from_bf16(v0&65535), hi0=cf_cuda_from_bf16(v0>>16); \
    float lo1=cf_cuda_from_bf16(v1&65535), hi1=cf_cuda_from_bf16(v1>>16); \
    const float *p=x+2*(j+(K)); \
    PAIR(0); \
    if (n>1) PAIR(1); \
    if (n>2) PAIR(2); \
    if (n>3) PAIR(3); \
} while (0)

void hcdown8(const unsigned *down,const unsigned *inject,const float *x,
             float *low,float *scales,unsigned n,unsigned activate) {
    unsigned lane=cf_cuda_lane();
    unsigned row=cf_cuda_block();
    // The second 130 blocks cover the remaining tokens.
    if (row>=130) {
        row-=130;
        n-=4;
        x+=4*8192;
        low+=4*256;
        scales+=4*4;
    }
    row*=2;
    unsigned tid=cf_cuda_thread();
    float *s=SHARED_FLOATS(8*128);
    const unsigned *w=down;
    float *out=low;
    unsigned width=256;
    if (row>=256) {
        row-=256;
        w=inject;
        out=scales;
        width=4;
    }
    float a00=0,b00=0,a01=0,b01=0,a02=0,b02=0,a03=0,b03=0;
    float a10=0,b10=0,a11=0,b11=0,a12=0,b12=0,a13=0,b13=0;
    w+=row*4096+tid;
    x+=tid*2;
    for (unsigned j=0; j<4096; j+=512) {
        GROUP(0); GROUP(128); GROUP(256); GROUP(384);
    }
    s[tid]=a00+b00;
    s[tid+128]=a01+b01;
    s[tid+256]=a02+b02;
    s[tid+384]=a03+b03;
    s[tid+512]=a10+b10;
    s[tid+640]=a11+b11;
    s[tid+768]=a12+b12;
    s[tid+896]=a13+b13;
    cf_cuda_barrier();
    unsigned token=tid/32;
    if (token>=n) return;
    STORE_CHANNEL(0);
    STORE_CHANNEL(1);
}
