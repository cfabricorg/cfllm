#include "cf_cuda.h"

// One warp per head, with Q and K sharing a launch. Both head counts
// are powers of two. Use the same angle row for both groups.
void diffrope(float *q,float *k,const float *qn,const float *kn,
              const float *angles,unsigned n,unsigned bf16) {
    unsigned lane=cf_cuda_lane(),row=__cf_tid()/32;
    int key=row>=16*n;
    if (key) row-=16*n;
    float *out=key ? k : q;
    const float *src=key ? kn : qn;
    float *x=out+row*128+lane;
    float a=x[0],b=x[32],c=x[64],d=x[96];
    float f=cf_cuda_rsqrt(cf_cuda_warp_sum((a*a+b*b)+(c*c+d*d))/128+1e-6f);
    const unsigned short *w=(const unsigned short *)src+lane;
    if (bf16) {
        a=a*f*cf_cuda_from_bf16(w[0]); b=b*f*cf_cuda_from_bf16(w[32]);
        c=c*f*cf_cuda_from_bf16(w[64]); d=d*f*cf_cuda_from_bf16(w[96]);
    } else {
        src+=lane;
        a=a*f*src[0]; b=b*f*src[32]; c=c*f*src[64]; d=d*f*src[96];
    }
    angles+=(key ? row/8 : row/16)*128+lane;
    x[0]=a*angles[0]-c*angles[64]; x[64]=c*angles[0]+a*angles[64];
    x[32]=b*angles[32]-d*angles[96]; x[96]=d*angles[32]+b*angles[96];
}
