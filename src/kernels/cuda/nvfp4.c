// Full 256-column groups. The single-row kernel has no prompt row
// branches. Each warp still visits the same pairs as the general kernel
// and adds its terms in order, even when processing four rows together.
#include "cf_cuda.h"
#include "nvfp4.h"

void nvfp4(const unsigned char *w,const unsigned char *scales,float factor,
           unsigned rows,unsigned cols,const float *x,float *out,unsigned n) {
    unsigned lane=cf_cuda_lane(),warp=__cf_tid()/32;
#ifdef NV_SINGLE
    unsigned row=warp;
#else
    unsigned groups=(n+3)/4,row=warp/groups;
    unsigned first=(warp%groups)*4,count=n-first;
    x+=first*cols;
    out+=first*rows;
#endif
    if (row>=rows) return;
    w+=row*(cols/2);
    scales+=row*(cols/16);
    out+=row;
    float a=0;
#ifdef NV_SINGLE
#define MORE
#else
    float b=0,c=0,d=0;
#define MORE \
    if (count>1) b+=scale*nv_pair(p+cols,lo,hi); \
    if (count>2) c+=scale*nv_pair(p+2*cols,lo,hi); \
    if (count>3) d+=scale*nv_pair(p+3*cols,lo,hi);
#endif
#define PAIR(J) do { \
    unsigned j=(J); \
    float scale=nv_scale(scales[j/8]); \
    unsigned long long v=cf_cuda_unpack_e2m1x4(w[j]); \
    float lo=cf_cuda_from_f16(v),hi=cf_cuda_from_f16(v>>16); \
    const float *p=x+2*j; \
    a+=scale*nv_pair(p,lo,hi); \
    MORE \
} while (0)
    for (unsigned k=lane;k<cols/2;k+=128) {
        PAIR(k);
        PAIR(k+32);
        PAIR(k+64);
        PAIR(k+96);
    }
#undef PAIR
#undef MORE
    a=cf_cuda_warp_sum(a*factor);
#ifndef NV_SINGLE
    if (count>1) b=cf_cuda_warp_sum(b*factor);
    if (count>2) c=cf_cuda_warp_sum(c*factor);
    if (count>3) d=cf_cuda_warp_sum(d*factor);
#endif
    if (!lane) {
        out[0]=a;
#ifndef NV_SINGLE
        if (count>1) out[rows]=b;
        if (count>2) out[2*rows]=c;
        if (count>3) out[3*rows]=d;
#endif
    }
}
