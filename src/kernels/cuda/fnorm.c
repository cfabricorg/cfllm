#include "scratch.h"

// Exactly 256 threads per row. The barrier permits x and y to alias.
void fnorm(const float *x,const float *w,float *y,unsigned width,unsigned stride,float epsilon) {
    unsigned lane=cf_cuda_thread(),base=cf_cuda_block()*stride;
    float *tmp=SHARED_FLOATS(8);
    float ss=0;
    if (width==2048 || width==768 || width==512) {
#define ACC(i) { float a=x[base+lane+i*256]; ss+=a*a; }
        ACC(0) ACC(1)
        if (width>=768) ACC(2)
        if (width==2048) { ACC(3) ACC(4) ACC(5) ACC(6) ACC(7) }
#undef ACC
    } else for (unsigned i=lane;i<width;i+=256) { float a=x[base+i]; ss+=a*a; }
    ss=cf_cuda_warp_sum(ss);
    if (!(lane%32)) tmp[lane/32]=ss;
    cf_cuda_barrier();
    if (!lane) {
        float total=((tmp[0]+tmp[1])+(tmp[2]+tmp[3]))+((tmp[4]+tmp[5])+(tmp[6]+tmp[7]));
        tmp[0]=cf_cuda_rsqrt(total/width+epsilon);
    }
    cf_cuda_barrier();
    float factor=tmp[0];
    if (width==2048 || width==768 || width==512) {
#define OUT(i) { unsigned j=lane+i*256; y[base+j]=x[base+j]*factor*w[j]; }
        OUT(0) OUT(1)
        if (width>=768) OUT(2)
        if (width==2048) { OUT(3) OUT(4) OUT(5) OUT(6) OUT(7) }
#undef OUT
    } else for (unsigned i=lane;i<width;i+=256) y[base+i]=x[base+i]*factor*w[i];
}
