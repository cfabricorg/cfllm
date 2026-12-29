// One warp projects one or two 16-row tiles onto eight weight rows. Use
// each weight twice, for the high and residual activation fragments.
// The two products share an FP32 accumulator.
#include "cf_cuda.h"
#include "nvfp4.h"
#define LOAD(p,i) cf_cuda_load_f32x2((const float *)((p)+(i)))
#define FRAG(p) LOAD(p,0), LOAD(p,64)

// E2M1 times a valid positive E4M3 scale fits in binary16 exactly.
#ifndef NV_BF16
static inline unsigned long decode(unsigned short pair,unsigned sc) {
#ifdef NV_NATIVE
    return cf_cuda_scaled_e2m1x4(pair,sc<127 ? sc : 127);
#else
    unsigned long v=cf_cuda_unpack_e2m1x4(pair);
    float s=nv_scale(sc);
    unsigned a=cf_cuda_pack_f16(s*cf_cuda_from_f16(v),s*cf_cuda_from_f16(v>>16));
    unsigned b=cf_cuda_pack_f16(s*cf_cuda_from_f16(v>>32),s*cf_cuda_from_f16(v>>48));
    return a|((unsigned long)b<<32);
#endif
}
#endif

void nvmma(const unsigned char *w,const unsigned char *scales,float factor,
           unsigned rows,unsigned cols,const unsigned *x,float *out,unsigned n) {
    unsigned lane=cf_cuda_lane(),warp=__cf_tid()/32;
    unsigned tile=warp/(rows/8);
#if CF_CUDA_MMA_SLOTS >= 2
    tile*=2;
#endif
    unsigned base=warp%(rows/8)*8;
    unsigned row=base+lane/4,i=lane%4;
    x+=tile*8*cols+2*lane;
    out+=16*tile*rows;
    unsigned offset=((n+15)/16)*8*cols;
    n-=16*tile;
    cf_cuda_mma_zero();
#if CF_CUDA_MMA_SLOTS >= 2
    cf_cuda_mma_zero_at(1);
    // Keep both residual sums independent while sharing each decoded weight.
#define NEXT(J,MMA) do { \
    if (n>16) { \
        MMA##_at(1,FRAG(x+8*cols+128*(J)),fragment); \
        MMA##_at(1,FRAG(x+offset+8*cols+128*(J)),fragment); \
    } \
} while(0)
#else
#define NEXT(J,MMA)
#endif
#define STEP(J,B,MMA) do { \
    unsigned long fragment=(B); \
    MMA(FRAG(x+128*(J)),fragment); \
    MMA(FRAG(x+offset+128*(J)),fragment); \
    NEXT(J,MMA); \
} while(0)
#ifdef DIFF_Q4
    // Each lane reads one half of a 32-value Q4_0 block. Decode
    // nibbles directly into FP16 MMA fragments without expanding W.
    w+=(unsigned long)row*(cols/32*18)+(i/2)*18;
    for (unsigned j=0;j<cols;j+=128) {
#define QGROUP(G) do { \
        const unsigned char *p=w+(G)*36; \
        float scale=cf_cuda_from_f16(*(const unsigned short *)p); \
        const unsigned short *z=(const unsigned short *)(p+2); \
        unsigned shift=(i%2)*4; \
        QSTEP(G,0) QSTEP(G,1) QSTEP(G,2) QSTEP(G,3) \
    } while (0)
#define QVAL(F) (scale*((int)((bits>>(F))&15)-8))
#define QSTEP(G,J) { \
        unsigned bits=(z[(J)*2]|((unsigned)z[(J)*2+1]<<16))>>shift; \
        unsigned lo=cf_cuda_pack_f16(QVAL(0),QVAL(8)); \
        unsigned hi=cf_cuda_pack_f16(QVAL(16),QVAL(24)); \
        STEP(4*(G)+(J),lo|((unsigned long)hi<<32),cf_cuda_mma_accum_f16); \
    }
        QGROUP(0); QGROUP(1);
        w+=72; x+=1024;
    }
#elif defined(NV_BF16)
    const unsigned short *head=(const unsigned short *)w+(unsigned long)row*cols+i*16;
#define HEAD(J) STEP(J,LOAD(head,((J)/4)*64+((J)%4)*4),cf_cuda_mma_accum_bf16)
    for (unsigned j=0;j<cols;j+=128) {
        HEAD(0); HEAD(1); HEAD(2); HEAD(3);
        HEAD(4); HEAD(5); HEAD(6); HEAD(7);
        head+=128; x+=1024;
    }
#undef HEAD
#else
    scales+=row*(cols/16)+i;
    w+=row*(cols/2)+i*8;
#define GROUP(J) do { \
    unsigned long p=LOAD(w,(J)*32); \
    unsigned sc=scales[(J)*4]; \
    STEP(4*(J),  decode(p,sc),    cf_cuda_mma_accum_f16); \
    STEP(4*(J)+1,decode(p>>16,sc),cf_cuda_mma_accum_f16); \
    STEP(4*(J)+2,decode(p>>32,sc),cf_cuda_mma_accum_f16); \
    STEP(4*(J)+3,decode(p>>48,sc),cf_cuda_mma_accum_f16); \
} while(0)
    for (unsigned j=0;j<cols;j+=128) {
        GROUP(0); GROUP(1);
        w+=64; scales+=8; x+=1024;
    }
#undef GROUP
#endif
#undef STEP
    unsigned token=lane/4;
    out+=token*rows+base+2*i;
    if (token<n) {
        out[0]=cf_cuda_mma_read(0)*factor;
        out[1]=cf_cuda_mma_read(1)*factor;
    }
    if (token+8<n) {
        out[8*rows]=cf_cuda_mma_read(2)*factor;
        out[8*rows+1]=cf_cuda_mma_read(3)*factor;
    }
#if CF_CUDA_MMA_SLOTS >= 2
    if (token+16<n) {
        out[16*rows]=cf_cuda_mma_read_at(1,0)*factor;
        out[16*rows+1]=cf_cuda_mma_read_at(1,1)*factor;
    }
    if (token+24<n) {
        out[24*rows]=cf_cuda_mma_read_at(1,2)*factor;
        out[24*rows+1]=cf_cuda_mma_read_at(1,3)*factor;
    }
#endif
}
