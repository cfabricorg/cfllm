#include "cf_cuda.h"

// Prepacked B fragments and split high/residual A. A warp reuses
// each 8x16 weight tile across up to 32 live sequence positions.
#define READ(p,j) cf_cuda_load_f32x2((const float *)((p)+(j)))
#define A(p,j) READ(p,64*(j)),READ(p,64*(j)+32)
#define STEP(j,op) do { \
    unsigned long b=READ(w,32*(j)); \
    op(A(x,j),b); op(A(x+offset,j),b); \
    SECOND(j,op) \
} while(0)
#if CF_CUDA_MMA_SLOTS >= 2
#define SECOND(j,op) if (n>16) { \
    op##_at(1,A(x+4*cols,j),b); op##_at(1,A(x+offset+4*cols,j),b); \
}
#else
#define SECOND(j,op)
#endif
void diffproject(const unsigned long *w,const unsigned long *x,float *out,
                 unsigned rows,unsigned cols,unsigned n,unsigned bf16,unsigned parts) {
    unsigned lane=cf_cuda_lane(),warp=__cf_tid()/32;
    unsigned part=warp%parts;
    warp/=parts;
    unsigned tile=warp/(rows/8),base=warp%(rows/8)*8;
    unsigned offset=((n+15)/16)*4*cols;
#if CF_CUDA_MMA_SLOTS >= 2
    tile*=2;
    cf_cuda_mma_zero_at(1);
#endif
    cf_cuda_mma_zero();
    w+=(unsigned long)base*cols/4+lane;
    x+=tile*4*cols+lane;
    unsigned span=cols/parts;
    w+=part*span*2;
    x+=part*span*4;
    // The packed Q/K/V and gate/up matrices share the input width.
    // Give each its own eight planes with its original token stride.
    if (rows==4096 || rows==6144) {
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
    if (token<n) { out[0]=cf_cuda_mma_read(0); out[1]=cf_cuda_mma_read(1); }
    if (token+8<n) {
        out[8*rows]=cf_cuda_mma_read(2);
        out[8*rows+1]=cf_cuda_mma_read(3);
    }
#if CF_CUDA_MMA_SLOTS >= 2
    if (token+16<n) {
        out[16*rows]=cf_cuda_mma_read_at(1,0);
        out[16*rows+1]=cf_cuda_mma_read_at(1,1);
    }
    if (token+24<n) {
        out[24*rows]=cf_cuda_mma_read_at(1,2);
        out[24*rows+1]=cf_cuda_mma_read_at(1,3);
    }
#endif
}
