#include "cf_cuda.h"

// Two 8-row weight fragments share each high/residual activation load.
// The four accumulator slots cover the quadrants of a 32 x 16 tile.
#define READ(p,j) cf_cuda_load_f32x2((const float *)((p)+(j)))
#if CF_CUDA_MMA_SLOTS >= 4
#define WIDTH 16
#define PAIR(slot0,slot1,p,j,op) do { \
    unsigned long a=READ(p,64*(j)),c=READ(p,64*(j)+32); \
    op##_at(slot0,a,c,b0); op##_at(slot1,a,c,b1); \
} while(0)
#define STEP(j,op) do { \
    unsigned long b0=READ(w,32*(j)),b1=READ(w+2*cols,32*(j)); \
    PAIR(0,2,x,j,op); PAIR(0,2,x+offset,j,op); \
    if (n>16) { \
        PAIR(1,3,x+4*cols,j,op); PAIR(1,3,x+offset+4*cols,j,op); \
    } \
} while(0)
#define STORE(t,s0,s1,a,b) if (token+(t)<n) { \
    out[(t)*rows]=cf_cuda_mma_read_at(s0,a); out[(t)*rows+1]=cf_cuda_mma_read_at(s0,b); \
    out[(t)*rows+8]=cf_cuda_mma_read_at(s1,a); out[(t)*rows+9]=cf_cuda_mma_read_at(s1,b); \
}
#else
#define WIDTH 8
#define STEP(j,op) do { \
    unsigned long b=READ(w,32*(j)); \
    op(READ(x,64*(j)),READ(x,64*(j)+32),b); \
    op(READ(x+offset,64*(j)),READ(x+offset,64*(j)+32),b); \
} while(0)
#define STORE(t,s0,s1,a,b) if (token+(t)<n) { \
    out[(t)*rows]=cf_cuda_mma_read(a); out[(t)*rows+1]=cf_cuda_mma_read(b); \
}
#endif

void diffproject(const unsigned long *w,const unsigned long *x,float *out,
                 unsigned rows,unsigned cols,unsigned n,unsigned bf16,unsigned parts) {
    unsigned lane=cf_cuda_lane(),warp=__cf_tid()/32;
    // Neighboring warps reuse the same activation partition.
    unsigned base=warp%(rows/WIDTH)*WIDTH;
    warp/=rows/WIDTH;
    unsigned tile=warp/parts,part=warp%parts;
    unsigned offset=((n+15)/16)*4*cols;
#if CF_CUDA_MMA_SLOTS >= 4
    tile*=2;
    cf_cuda_mma_zero_at(1);
    cf_cuda_mma_zero_at(2);
    cf_cuda_mma_zero_at(3);
#endif
    cf_cuda_mma_zero();
    w+=(unsigned long)base*cols/4+lane;
    x+=tile*4*cols+lane;
    unsigned span=cols/parts;
    w+=part*span*2;
    x+=part*span*4;
    // The packed Q/K/V and gate/up matrices share the input width.
    // Give each its own eight planes with its original token stride.
    if (parts>1 && (rows==4096 || rows==6144)) {
        rows/=2;
        if (base>=rows) {
            base-=rows;
            out+=parts*n*rows;
            if (rows==2048) {
                rows=1024;
                if (base>=rows) { base-=rows; out+=parts*n*rows; }
            }
        }
    }
    out+=part*rows*n;
    unsigned token=lane/4;
    out+=(16*tile+token)*rows+base+2*(lane%4);
    n-=16*tile;
#define LOOP(op) for (unsigned j=0;j<span;j+=128) { \
    STEP(0,op); STEP(1,op); STEP(2,op); STEP(3,op); \
    STEP(4,op); STEP(5,op); STEP(6,op); STEP(7,op); \
    w+=256; x+=512; \
}
    if (bf16) { LOOP(cf_cuda_mma_accum_bf16) }
    else { LOOP(cf_cuda_mma_accum_f16) }
    STORE(0,0,2,0,1)
    STORE(8,0,2,2,3)
#if CF_CUDA_MMA_SLOTS >= 4
    STORE(16,1,3,0,1)
    STORE(24,1,3,2,3)
#endif
}
