#include "cf_cuda.h"

// Share each activation load across four 8-row Q4 fragments, or two
// dense fragments. Each fragment owns a slot per 16-token tile.
#define READ(p,j) cf_cuda_load_f32x2((const float *)((p)+(j)))
#if CF_CUDA_MMA_SLOTS >= 4
#ifdef DIFF_Q4
#define WIDTH 32
#define EXTRA(s0,s1,op) op##_at(s0+4,a,c,b2); op##_at(s1+4,a,c,b3);
#define MORE(t,s0,s1,a,b) \
    out[(t)*rows+16]=cf_cuda_mma_read_at(s0+4,a); out[(t)*rows+17]=cf_cuda_mma_read_at(s0+4,b); \
    out[(t)*rows+24]=cf_cuda_mma_read_at(s1+4,a); out[(t)*rows+25]=cf_cuda_mma_read_at(s1+4,b);
#else
#define WIDTH 16
#define EXTRA(s0,s1,op)
#define MORE(t,s0,s1,a,b)
#endif
#define PAIR(slot0,slot1,p,j,op) do { \
    unsigned long a=READ(p,64*(j)),c=READ(p,64*(j)+32); \
    op##_at(slot0,a,c,b0); op##_at(slot1,a,c,b1); EXTRA(slot0,slot1,op) \
} while(0)
#ifdef DIFF_SHORT
// Only the first 16 tokens are live. Drop the second MMA bank entirely.
#define ISSUE(j,op) do { \
    PAIR(0,2,x,j,op); PAIR(0,2,x+offset,j,op); \
} while(0)
#else
#define ISSUE(j,op) do { \
    PAIR(0,2,x,j,op); PAIR(0,2,x+offset,j,op); \
    if (n>16) { \
        PAIR(1,3,x+4*cols,j,op); PAIR(1,3,x+offset+4*cols,j,op); \
    } \
} while(0)
#endif
#define STEP(j,op) do { \
    unsigned long b0=READ(w,32*(j)),b1=READ(w+2*cols,32*(j)); \
    ISSUE(j,op); \
} while(0)
#define STORE(t,s0,s1,a,b) if (token+(t)<n) { \
    out[(t)*rows]=cf_cuda_mma_read_at(s0,a); out[(t)*rows+1]=cf_cuda_mma_read_at(s0,b); \
    out[(t)*rows+8]=cf_cuda_mma_read_at(s1,a); out[(t)*rows+9]=cf_cuda_mma_read_at(s1,b); MORE(t,s0,s1,a,b) \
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

#ifdef DIFF_Q4
// The low ten mantissa bits of binary16 encode integers above 1024.
// Subtract 1032 to recover signed Q4_0 values, then apply the original
// half scale once. The result matches FP32 dequantization rounded to FP16.
static inline unsigned long decode(unsigned bits,unsigned scale) {
    unsigned a=cf_cuda_sub_f16x2(0x64006400u|(bits&0x000f000fu),0x64086408u);
    unsigned b=cf_cuda_sub_f16x2(0x64006400u|((bits>>4)&0x000f000fu),0x64086408u);
    return cf_cuda_mul_f16x2(a,scale)|((unsigned long)cf_cuda_mul_f16x2(b,scale)<<32);
}
#define QSTEP(j,shift) do { \
    unsigned long b0=decode(c0>>(shift),s0),b1=decode(c1>>(shift),s1); \
    unsigned long b2=decode(c2>>(shift),s2),b3=decode(c3>>(shift),s3); \
    ISSUE(j,cf_cuda_mma_accum_f16); \
} while(0)
#endif

void diffproject(const unsigned long *w,const unsigned long *x,float *out,
                 unsigned rows,unsigned cols,unsigned n,unsigned bf16,unsigned parts) {
    unsigned lane=cf_cuda_lane(),warp=__cf_tid()/32;
    // Neighboring warps reuse the same activation partition.
#ifdef CF_CUDA_HAS_GRID_YZ
    unsigned base=warp*WIDTH,part=cf_cuda_block_y(),tile=cf_cuda_block_z();
    unsigned span=parts==1 ? cols : cols/8;
#else
    unsigned base=warp%(rows/WIDTH)*WIDTH;
    warp/=rows/WIDTH;
    unsigned tile=warp/parts,part=warp%parts;
    unsigned span=cols/parts;
#endif
    unsigned offset=((n+15)/16)*4*cols;
#if CF_CUDA_MMA_SLOTS >= 4
    tile*=2;
    cf_cuda_mma_zero_at(1);
    cf_cuda_mma_zero_at(2);
    cf_cuda_mma_zero_at(3);
#ifdef DIFF_Q4
    cf_cuda_mma_zero_at(4); cf_cuda_mma_zero_at(5);
    cf_cuda_mma_zero_at(6); cf_cuda_mma_zero_at(7);
#endif
#endif
    cf_cuda_mma_zero();
    x+=tile*4*cols+lane;
#ifdef DIFF_Q4
    w+=((unsigned long)base*cols/2048+part*span/64)*144;
#else
    w+=(unsigned long)base*cols/4+lane;
    w+=part*span*2;
#endif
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
#ifdef DIFF_Q4
    for (unsigned j=0;j<span;j+=64) {
        // Four aligned 256-byte fragments followed by one 128-byte
        // scale row. A lane pair reads all four scales in one load.
        unsigned long scales=READ(w+128,lane/2);
#define LOAD_Q4(r) \
        unsigned long c##r=READ(w+(r)*32,lane); \
        unsigned s##r=((scales>>(16*(r)))&65535u)*65537u
        LOAD_Q4(0); LOAD_Q4(1); LOAD_Q4(2); LOAD_Q4(3);
        QSTEP(0,0); QSTEP(1,8); QSTEP(2,32); QSTEP(3,40);
        w+=144; x+=256;
    }
#else
#define LOOP(op) for (unsigned j=0;j<span;j+=128) { \
    STEP(0,op); STEP(1,op); STEP(2,op); STEP(3,op); \
    STEP(4,op); STEP(5,op); STEP(6,op); STEP(7,op); \
    w+=256; x+=512; \
}
    if (bf16) { LOOP(cf_cuda_mma_accum_bf16) }
    else { LOOP(cf_cuda_mma_accum_f16) }
#endif
    STORE(0,0,2,0,1)
    STORE(8,0,2,2,3)
#if CF_CUDA_MMA_SLOTS >= 4 && !defined(DIFF_SHORT)
    STORE(16,1,3,0,1)
    STORE(24,1,3,2,3)
#endif
}
