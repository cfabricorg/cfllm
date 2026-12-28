#include "cf_cuda.h"

// One warp per merged patch. The projector uses LayerNorm (including
// centering) and GELU. Approximate erf with the A&S 7.1.26 polynomial.
void vpost(float *x,const float *weight,const float *bias) {
    unsigned lane=cf_cuda_lane();
    x+=__cf_tid()/32*4096;
    float sum=0;
    for (unsigned j=lane;j<4096;j+=32) sum+=x[j];
    float mean=cf_cuda_warp_sum(sum)/4096;
    float var=0;
    for (unsigned j=lane;j<4096;j+=32) { float d=x[j]-mean; var+=d*d; }
    float inv=cf_cuda_rsqrt(cf_cuda_warp_sum(var)/4096+1e-5f);
    for (unsigned j=lane;j<4096;j+=32) {
        float v=(x[j]-mean)*inv*weight[j]+bias[j];
        float a=(v<0 ? -v : v)*0.7071067812f;
        float t=1/(1+0.3275911f*a);
        float z=((((1.061405429f*t-1.453152027f)*t+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t;
        float tail=z*cf_cuda_exp2(-a*a*1.44269504f);
        x[j]=0.5f*v*(v<0 ? tail : 2-tail);
    }
}
