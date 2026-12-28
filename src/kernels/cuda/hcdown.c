#include "cf_cuda.h"

// One block per output of the 256x8192 down and 4x8192 injection matrices.
// Each warp takes one pair from the original eight BF16 accumulators.
// Joining the four pair sums before shuffling preserves the GEMV tree.
#define ACC(A,B,I) A+=lo*p[I]; B+=hi*p[I+1]
#define GROUP(V,I) { \
    float lo=cf_cuda_from_bf16(V&65535), hi=cf_cuda_from_bf16(V>>16); \
    const float *p=base+I; \
    ACC(a,b,0); \
    if (n>1) { ACC(c,d,8192); } \
    if (n>2) { ACC(e,f,16384); } \
    if (n>3) { ACC(g,h,24576); } }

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
    float *s=cf_cuda_shared();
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
    for (unsigned j=0; j<4096; j+=512) {
        const unsigned *q=w+j;
        const float *base=x+2*j;
        unsigned v0=q[0], v1=q[128], v2=q[256], v3=q[384];
        GROUP(v0,0);
        GROUP(v1,256);
        GROUP(v2,512);
        GROUP(v3,768);
    }
    s[tid]=a+b;
    s[tid+128]=c+d;
    s[tid+256]=e+f;
    s[tid+384]=g+h;
    cf_cuda_barrier();
    unsigned token=tid/32;
    if (token>=n) return;
    unsigned i=token*128+lane;
    float sum=cf_cuda_warp_sum((s[i]+s[i+32])+(s[i+64]+s[i+96]));
    if (!lane) {
        // Only the low projection feeds SiLU. Injection is always linear.
        if (activate && width==256) {
            float z=sum*0.25f;
            sum=z/(1.0f+cf_cuda_exp2(-1.44269504f*z));
        }
        out[row+token*width]=sum;
    }
}
