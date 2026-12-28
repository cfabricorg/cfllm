#include "scratch.h"
#include <math.h>

// Each block owns a 256-wide Q or K head. Query gates occupy the
// following 256 words and must pass through unchanged.
#define SQUARE(I) { float v=s[lane+(I)*8]; sum+=v*v; }
void qrope(float *queries,float *keys,const unsigned short *qn,const unsigned short *kn,
           const float *cosine,const float *sine,unsigned start,unsigned slots) {
    unsigned head=cf_cuda_block(), lane=cf_cuda_thread();
    unsigned row=head/18, h=head%18;
    float *x=h<16 ? queries+row*8192+h*512 : keys+row*512+(h-16)*256;
    const unsigned short *norm=h<16 ? qn : kn;
    float *s=SHARED_FLOATS(256+8);
    s[lane]=x[lane];
    s[lane+128]=x[lane+128];
    cf_cuda_barrier();
    // Match the eight ARM64 accumulators and horizontal reduction tree.
    if (lane<8) {
        float sum=0;
        for (unsigned i=0; i<32; i+=8) {
            SQUARE(i); SQUARE(i+1); SQUARE(i+2); SQUARE(i+3);
            SQUARE(i+4); SQUARE(i+5); SQUARE(i+6); SQUARE(i+7);
        }
        s[256+lane]=sum;
    }
    cf_cuda_barrier();
    if (!lane) {
        float a=s[256]+s[260], b=s[257]+s[261], c=s[258]+s[262], d=s[259]+s[263];
        s[256]=1.0f/sqrtf(((a+b)+(c+d))/256.0f+1e-6f);
    }
    cf_cuda_barrier();
    unsigned i=lane+32*(lane/32);
    float a=s[i]*s[256], b=s[i+32]*s[256];
    a+=a*cf_cuda_from_bf16(norm[i]);
    b+=b*cf_cuda_from_bf16(norm[i+32]);
    if (lane<32) {
        unsigned j=(start+row)%slots*32+lane;
        float c=cosine[j], t=sine[j];
        x[i]=a*c-b*t;
        x[i+32]=a*t+b*c;
    } else {
        x[i]=a;
        x[i+32]=b;
    }
}
