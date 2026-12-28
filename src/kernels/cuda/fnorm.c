#include "scratch.h"

// Exactly 256 threads per row. The barrier permits x and y to alias.
void fnorm(const float *x,const float *w,float *y,unsigned width,unsigned stride,float epsilon) {
    unsigned lane=cf_cuda_thread(),base=cf_cuda_block()*stride;
    float *tmp=SHARED_FLOATS(8);
    float ss=0;
    for (unsigned i=lane;i<width;i+=256) { float a=x[base+i]; ss+=a*a; }
    ss=cf_cuda_warp_sum(ss);
    if (!(lane%32)) tmp[lane/32]=ss;
    cf_cuda_barrier();
    if (!lane) {
        float total=((tmp[0]+tmp[1])+(tmp[2]+tmp[3]))+((tmp[4]+tmp[5])+(tmp[6]+tmp[7]));
        tmp[0]=cf_cuda_rsqrt(total/width+epsilon);
    }
    cf_cuda_barrier();
    float factor=tmp[0];
    for (unsigned i=lane;i<width;i+=256) y[base+i]=x[base+i]*factor*w[i];
}
