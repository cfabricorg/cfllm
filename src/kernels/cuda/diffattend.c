#include "cf_cuda.h"

// One warp per query head. All rows see the same prefix and active block.
// Online softmax keeps the entire accumulator in four registers per lane.
void diffattend(const float *q,const float *k,const float *v,float *out,unsigned end,unsigned causal_rows) {
    unsigned lane=cf_cuda_lane(),warp=__cf_tid()/32;
    // A causal baseline restricts each prefill row to its own prefix.
    if (causal_rows) end=end-causal_rows+warp/16+1;
    q+=warp*128+lane;
    out+=warp*128+lane;
    k+=warp%16/2*128+lane;
    v+=warp%16/2*128+lane;
    float a=0,b=0,c=0,d=0,peak=-3.4e38f,mass=0;
    for (unsigned j=0;j<end;j++) {
        float s=cf_cuda_warp_sum(q[0]*k[0]+q[32]*k[32]+q[64]*k[64]+q[96]*k[96])*.08838834765f;
        float hi=s>peak ? s : peak;
        float f=cf_cuda_exp2((peak-hi)*1.44269504f),g=cf_cuda_exp2((s-hi)*1.44269504f);
        a=f*a+g*v[0]; b=f*b+g*v[32]; c=f*c+g*v[64]; d=f*d+g*v[96];
        mass=mass*f+g;
        peak=hi;
        k+=1024; v+=1024;
    }
    out[0]=a/mass; out[32]=b/mass; out[64]=c/mass; out[96]=d/mass;
}
