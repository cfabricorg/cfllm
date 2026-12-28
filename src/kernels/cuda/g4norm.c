#include "scratch.h"

// One 256-thread block per row. Optional residual update is applied
// after normalization. The final FFN update also scales the sum.
void g4norm(const float *x,const float *w,float *out,unsigned width,
            unsigned add,const float *scale) {
    unsigned lane=cf_cuda_thread(), row=cf_cuda_block();
    x+=row*width;
    out+=row*width;
    float sum=0;
    for (unsigned i=lane;i<width;i+=256) sum+=x[i]*x[i];
    float *s=SHARED_FLOATS(8);
    sum=cf_cuda_warp_sum(sum);
    if (!(lane%32)) s[lane/32]=sum;
    cf_cuda_barrier();
    if (!lane) {
        float total=((s[0]+s[1])+(s[2]+s[3]))+((s[4]+s[5])+(s[6]+s[7]));
        s[0]=cf_cuda_rsqrt(total/width+1e-6f);
    }
    cf_cuda_barrier();
    float inv=s[0], factor=scale ? scale[0] : 1.0f;
    for (unsigned i=lane;i<width;i+=256) {
        float z=x[i]*inv*w[i];
        out[i]=add ? (out[i]+z)*factor : z;
    }
}
