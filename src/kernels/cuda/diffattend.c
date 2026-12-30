#include "cf_cuda.h"

// At longer sequence lengths a warp can share each K/V read across
// both query heads. Short tiles need the parallelism of separate warps.
#ifdef DIFF_DUAL
#define HEADS 2
#define EACH(op,i) op(0,i) op(1,i)
#else
#define HEADS 1
#define EACH(op,i) op(0,i)
#endif
// Online softmax keeps the entire accumulator in four registers per lane.
void diffattend(const float *q,const float *k,const float *v,float *out,
                unsigned end,unsigned causal_rows,unsigned rows,unsigned frozen) {
    unsigned lane=cf_cuda_lane(),warp=__cf_tid()/32*HEADS;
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
#define INIT(h,i) \
    float a##h=0,b##h=0,c##h=0,d##h=0,peak##h=-3.4e38f,mass##h=0; \
    float qa##h=q[128*h],qb##h=q[128*h+32],qc##h=q[128*h+64],qd##h=q[128*h+96];
#define SCORE(h,i) \
    float s##h##i=cf_cuda_warp_sum(qa##h*k[(i)*1024]+qb##h*k[(i)*1024+32]+ \
                         qc##h*k[(i)*1024+64]+qd##h*k[(i)*1024+96])*.08838834765f;
#define VALUE(h,i) do { \
    float s=s##h##i,hi=s>peak##h ? s : peak##h; \
    float f=cf_cuda_exp2((peak##h-hi)*1.44269504f),g=cf_cuda_exp2((s-hi)*1.44269504f); \
    a##h=f*a##h+g*v[(i)*1024]; b##h=f*b##h+g*v[(i)*1024+32]; \
    c##h=f*c##h+g*v[(i)*1024+64]; d##h=f*d##h+g*v[(i)*1024+96]; \
    mass##h=mass##h*f+g; \
    peak##h=hi; \
} while(0);
#define STORE(h,i) \
    out[128*h]=a##h/mass##h; out[128*h+32]=b##h/mass##h; \
    out[128*h+64]=c##h/mass##h; out[128*h+96]=d##h/mass##h;
#ifdef DIFF_DUAL
#define KEYS 6
#define MORE(op) EACH(op,4) EACH(op,5)
#else
#define KEYS 4
#define MORE(op)
#endif
    // Overlap multiple dot products, then apply softmax in position order.
    EACH(INIT,0)
    for (;end>=KEYS;end-=KEYS) {
        EACH(SCORE,0) EACH(SCORE,1) EACH(SCORE,2) EACH(SCORE,3) MORE(SCORE)
        EACH(VALUE,0) EACH(VALUE,1) EACH(VALUE,2) EACH(VALUE,3) MORE(VALUE)
        k+=1024*KEYS; v+=1024*KEYS;
    }
    for (;end;end--) {
        EACH(SCORE,0)
        EACH(VALUE,0)
        k+=1024; v+=1024;
    }
    EACH(STORE,0)
}
