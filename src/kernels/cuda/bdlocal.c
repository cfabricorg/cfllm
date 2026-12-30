#include "cf_cuda.h"

// One warp per query and value head. The last softmax entry is the
// clean memory, scaled for the current number of slots. Keep its weight
// and the query normalization together for the subsequent matrix read.
void bdlocal(const float *qkv,const float *cal,float *out,float *weight,unsigned n,float *scales) {
    unsigned w=__cf_tid()/32, h=w%32, lane=cf_cuda_lane();
    // Packed QKV can still be in flight on return to the CPU. Consume
    // the raw mixer gates here, in stream order, before the next residual.
    if (scales && !lane && w<4*n)
        scales[w]=2.0f/(1.0f+cf_cuda_exp2(-0.36067376f*scales[w]));
    unsigned base=(h/2)*128+lane;
    const float *q=qkv+(w/32)*8192+base;
    float q0=q[0], q1=q[32], q2=q[64], q3=q[96];
    float qs=cf_cuda_rsqrt(cf_cuda_warp_sum(q0*q0+q1*q1+q2*q2+q3*q3)+1e-6f);
    float hist=cal[h], high=hist, sum=1;
    float y0=0,y1=0,y2=0,y3=0;
    for (unsigned t=0;t<n;t++) {
        const float *k=qkv+t*8192+2048+base;
        float a=k[0],b=k[32],c=k[64],d=k[96];
        float ks=cf_cuda_rsqrt(cf_cuda_warp_sum(a*a+b*b+c*c+d*d)+1e-6f);
        float score=cf_cuda_warp_sum(a*q0+b*q1+c*q2+d*q3)*ks*qs*cal[h+32];
        float peak=score>high ? score : high;
        float keep=cf_cuda_exp2(1.44269504f*(high-peak));
        float p=cf_cuda_exp2(1.44269504f*(score-peak));
        high=peak;
        sum=sum*keep+p;
        const float *v=qkv+t*8192+4096+h*128+lane;
        y0=y0*keep+p*v[0]; y1=y1*keep+p*v[32];
        y2=y2*keep+p*v[64]; y3=y3*keep+p*v[96];
    }
    float *z=out+w*128+lane;
    z[0]=y0/sum; z[32]=y1/sum; z[64]=y2/sum; z[96]=y3/sum;
    if (!lane) weight[w]=qs*0.08838834765f*cf_cuda_exp2(1.44269504f*(hist-high))/sum;
}
