#include "scratch.h"

// Exactly one block per 1024-channel row. Hold the four input values
// per lane across the shared reduction instead of reading x twice.
void diffnorm(const float *x,const float *w,float *out,unsigned bf16) {
    unsigned lane=cf_cuda_lane(),t=cf_cuda_thread(),base=cf_cuda_block()*1024+t;
    float *shared=SHARED_FLOATS(8);
    float a=x[base],b=x[base+256],c=x[base+512],d=x[base+768];
    float sum=cf_cuda_warp_sum((a*a+b*b)+(c*c+d*d));
    if (!lane) shared[t/32]=sum;
    cf_cuda_barrier();
    sum=cf_cuda_warp_sum(lane<8 ? shared[lane] : 0);
    float f=cf_cuda_rsqrt(sum/1024+1e-6f);
#define WRITE(i,u) out[base+i]=u*f*(bf16 ? cf_cuda_from_bf16(((const unsigned short *)w)[t+i]) : w[t+i])
    WRITE(0,a); WRITE(256,b); WRITE(512,c); WRITE(768,d);
}
