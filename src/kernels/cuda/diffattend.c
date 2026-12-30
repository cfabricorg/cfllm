#include "cf_cuda.h"

// One warp per query head. All rows see the same prefix and active block.
// Online softmax keeps the entire accumulator in four registers per lane.
void diffattend(const float *q,const float *k,const float *v,float *out,
                unsigned end,unsigned causal_rows,unsigned rows,unsigned frozen) {
    unsigned lane=cf_cuda_lane(),warp=__cf_tid()/32;
    // Transpose the eight row and eight KV-head indices in full groups.
    // Nearby warps now read the same K/V lines. Leave the tail in order.
    if (warp/128 < rows/8) {
        unsigned row=(warp/2)%8,kv=(warp/16)%8;
        warp=warp/128*128+row*16+kv*2+warp%2;
    }
    // A causal baseline restricts each prefill row to its own prefix.
    if (causal_rows) end=end-causal_rows+warp/16+1;
    // A joint boundary tile keeps prompt KV identical to separate prefill.
    else if (warp/16<frozen) end=end-rows+frozen;
    q+=warp*128+lane;
    out+=warp*128+lane;
    k+=warp%16/2*128+lane;
    v+=warp%16/2*128+lane;
    float a=0,b=0,c=0,d=0,peak=-3.4e38f,mass=0;

    // Let four independent dot products overlap their warp shuffles.
    // The online updates still see every key in the original order.
    float qa=q[0],qb=q[32],qc=q[64],qd=q[96];
#define SCORE(i) (cf_cuda_warp_sum(qa*k[(i)*1024]+qb*k[(i)*1024+32]+ \
                                   qc*k[(i)*1024+64]+qd*k[(i)*1024+96])*.08838834765f)
#define VALUE(i,s) do { \
    float hi=(s)>peak ? (s) : peak; \
    float f=cf_cuda_exp2((peak-hi)*1.44269504f),g=cf_cuda_exp2(((s)-hi)*1.44269504f); \
    a=f*a+g*v[(i)*1024]; b=f*b+g*v[(i)*1024+32]; \
    c=f*c+g*v[(i)*1024+64]; d=f*d+g*v[(i)*1024+96]; \
    mass=mass*f+g; \
    peak=hi; \
} while(0)
    for (;end>=4;end-=4) {
        float s0=SCORE(0);
        float s1=SCORE(1);
        float s2=SCORE(2);
        float s3=SCORE(3);
        VALUE(0,s0);
        VALUE(1,s1);
        VALUE(2,s2);
        VALUE(3,s3);
        k+=1024*4; v+=1024*4;
    }
    for (;end;end--) {
        float s=SCORE(0);
        VALUE(0,s);
        k+=1024; v+=1024;
    }
    out[0]=a/mass; out[32]=b/mass; out[64]=c/mass; out[96]=d/mass;
}
