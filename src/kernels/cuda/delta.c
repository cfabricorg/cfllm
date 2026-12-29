#include "cf_cuda.h"
#include "replay.h"

// Four adjacent value rows share a query, key, their norms and a decay.
// Keep four state entries per lane per row, in the same order as replay.
#define LOAD_ROW(I,A,B,C,D) \
    float A=s[128*(I)], B=s[128*(I)+32], C=s[128*(I)+64], D=s[128*(I)+96]

// Save each rank-one update while the coefficients are still live.
#define UPDATE_ROW(I,A,B,C,D) do { \
    float pred=A*k0+B*k1+C*k2+D*k3; \
    float update=(qkv[4096+row+(I)]-r*cf_cuda_warp_sum(pred)*ks)*rate*ks; \
    A=A*r+update*k0; \
    B=B*r+update*k1; \
    C=C*r+update*k2; \
    D=D*r+update*k3; \
    float sum=cf_cuda_warp_sum(A*q0+B*q1+C*q2+D*q3); \
    if (!lane) { \
        out[t*4096+row+(I)]=sum*qs; \
        if (steps) steps[t*STEP_FLOATS+UPDATE_OFFSET+row+(I)]=update; \
    } \
    if (t==commit) { \
        s[128*(I)]=A; \
        s[128*(I)+32]=B; \
        s[128*(I)+64]=C; \
        s[128*(I)+96]=D; \
    } \
} while (0)

void delta(const float *packed, float *state, const float *decay, const float *beta,
           float *out, unsigned count, float *steps,unsigned stride,float *last) {
    unsigned row=__cf_tid()/32*4;
    unsigned h=row/128;
    unsigned lane=cf_cuda_lane();
    float *s=state+row*128+lane;
    LOAD_ROW(0,a0,b0,c0,d0);
    LOAD_ROW(1,a1,b1,c1,d1);
    LOAD_ROW(2,a2,b2,c2,d2);
    LOAD_ROW(3,a3,b3,c3,d3);
    // A wide verification writes the final state to a spare buffer.
    // Narrow tiles commit the anchor and replay from the next row.
    unsigned commit=steps && !last ? 0 : count-1;
    if (last) s=last+row*128+lane;
    for (unsigned t=0; t<count; t++) {
        const float *qkv=packed+t*stride;
        const float *q=qkv+(h/2)*128+lane;
        const float *k=q+2048;
        float q0=q[0], q1=q[32], q2=q[64], q3=q[96];
        float k0=k[0], k1=k[32], k2=k[64], k3=k[96];
        float qq=q0*q0+q1*q1+q2*q2+q3*q3;
        float kk=k0*k0+k1*k1+k2*k2+k3*k3;
        float ks=cf_cuda_rsqrt(cf_cuda_warp_sum(kk)+1e-6f);
        float qs=cf_cuda_rsqrt((cf_cuda_warp_sum(qq)+1e-6f)*128.0f);
        float r=decay[t*32+h], rate=beta[t*32+h];
        UPDATE_ROW(0,a0,b0,c0,d0);
        UPDATE_ROW(1,a1,b1,c1,d1);
        UPDATE_ROW(2,a2,b2,c2,d2);
        UPDATE_ROW(3,a3,b3,c3,d3);
        if (!lane && steps && row%128==0) steps[t*STEP_FLOATS+DECAY_OFFSET+h]=r;
    }
}
