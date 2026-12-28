#include "cf_cuda.h"

// A still image is repeated in both temporal positions of the 3D filter.
void vpatch(const float *pixels,const unsigned short *w,const unsigned short *other,
            const float *bias,float *x) {
    unsigned lane=cf_cuda_lane(),warp=__cf_tid()/32,channel=warp%1536;
    pixels+=warp/1536*588;
    float sum=0;
    for (unsigned j=lane;j<588;j+=32) {
        unsigned i=channel*588+j;
        sum+=pixels[j]*(cf_cuda_from_f16(w[i])+cf_cuda_from_f16(other[i]));
    }
    sum=cf_cuda_warp_sum(sum);
    if (!lane) x[warp]=sum+bias[channel];
}
