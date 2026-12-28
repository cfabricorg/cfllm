#include "cf_cuda.h"

// One warp owns the 128 state values for one value channel. Q and K are
// shared cyclically across value heads in the Qwen3.5 GGUF layout.
void fdelta(const float *x,const float *ba,const float *dt,const float *a,
            float *state,float *out,unsigned heads,unsigned pos) {
    unsigned row=__cf_tid()/32,h=row/128,lane=cf_cuda_lane();
    if (h>=heads) return;
    const float *q=x+(h%16)*128+lane,*k=q+2048;
    float q0=q[0],q1=q[32],q2=q[64],q3=q[96];
    float k0=k[0],k1=k[32],k2=k[64],k3=k[96];
    float qs=cf_cuda_rsqrt(128*(cf_cuda_warp_sum(q0*q0+q1*q1+q2*q2+q3*q3)+1e-6f));
    float ks=cf_cuda_rsqrt(cf_cuda_warp_sum(k0*k0+k1*k1+k2*k2+k3*k3)+1e-6f);
    float rate=1/(1+cf_cuda_exp2(-1.44269504f*ba[h]));
    float alpha=ba[heads+h]+dt[h];
    float soft=alpha>20 ? alpha : 0.69314718f*cf_cuda_log2(1+cf_cuda_exp2(1.44269504f*alpha));
    float decay=cf_cuda_exp2(1.44269504f*a[h]*soft);
    float *p=state+row*128+lane;
    float u=pos ? p[0]*decay : 0,v=pos ? p[32]*decay : 0;
    float w=pos ? p[64]*decay : 0,z=pos ? p[96]*decay : 0;
    float pred=cf_cuda_warp_sum(u*k0+v*k1+w*k2+z*k3)*ks;
    float delta=(x[4096+row]-pred)*rate*ks;
    u+=delta*k0; v+=delta*k1; w+=delta*k2; z+=delta*k3;
    p[0]=u; p[32]=v; p[64]=w; p[96]=z;
    float result=cf_cuda_warp_sum(u*q0+v*q1+w*q2+z*q3)*qs;
    if (!lane) out[row]=result;
}
