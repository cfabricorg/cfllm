#include "scratch.h"

// A block owns one query or KV head. For a global head V is the raw K
// projection. Save it before overwriting K with the normalized rotation.
void g4rope(float *q,float *k,float *v,const float *qn,const float *kn,
            const float *angle,unsigned width,unsigned kv) {
    unsigned lane=cf_cuda_thread(), block=cf_cuda_block();
    unsigned heads=kv/width, row=block/(32+heads), h=block%(32+heads);
    unsigned half=width/2;
    float *x=h<32 ? q+(row*32+h)*width : k+row*kv+(h-32)*width;
    const float *norm=h<32 ? qn : kn;
    angle+=row*width;
    float a=x[lane], b=x[lane+half], c=0, d=0;
    if (h>=32) {
        v+=row*kv+(h-32)*width;
        c=width==512 ? a : v[lane];
        d=width==512 ? b : v[lane+half];
    }
    float sx=cf_cuda_warp_sum(a*a+b*b), sv=cf_cuda_warp_sum(c*c+d*d);
    float *s=SHARED_FLOATS(16);
    if (!(lane%32)) { s[lane/32]=sx; s[8+lane/32]=sv; }
    cf_cuda_barrier();
    if (!lane) {
        float sum=0, val=0;
        for (unsigned j=0;j<half/32;j++) { sum+=s[j]; val+=s[8+j]; }
        s[0]=cf_cuda_rsqrt(sum/width+1e-6f);
        s[1]=cf_cuda_rsqrt(val/width+1e-6f);
    }
    cf_cuda_barrier();
    a=a*s[0]*norm[lane];
    b=b*s[0]*norm[lane+half];
    float co=angle[lane], si=angle[lane+half];
    x[lane]=a*co-b*si;
    x[lane+half]=b*co+a*si;
    if (h>=32) { v[lane]=c*s[1]; v[lane+half]=d*s[1]; }
}
