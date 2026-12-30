#include "cf_cuda.h"

// Independent 16-by-8 products share one packed BF16 weight fragment.
// Match tiled.chpl's 128 ordered MMA steps and FP32 outputs. Each
// token has 12288 contiguous channels, with Z at channel 8192.
#ifndef PROMPT_ROWS
#define PROMPT_ROWS 24
#endif
#define TWO(OP) OP(0); OP(1)
#define FOUR(OP) TWO(OP); OP(2); OP(3)
#if PROMPT_ROWS == 16
#define TILES(OP) TWO(OP)
#elif PROMPT_ROWS == 24
#define TILES(OP) TWO(OP); OP(2)
#elif PROMPT_ROWS == 32
#define TILES(OP) FOUR(OP)
#elif PROMPT_ROWS == 40
#define TILES(OP) FOUR(OP); OP(4)
#elif PROMPT_ROWS == 48
#define TILES(OP) FOUR(OP); OP(4); OP(5)
#endif
#define ACCUM(T) do { \
    const float *p=x+(T)*8*2048; \
    unsigned long long low=cf_cuda_load_f32x2(p), high=cf_cuda_load_f32x2(p+8); \
    unsigned a=cf_cuda_pack_bf16(cf_cuda_uint_as_float(low),cf_cuda_uint_as_float(low>>32)); \
    unsigned b=cf_cuda_pack_bf16(cf_cuda_uint_as_float(high),cf_cuda_uint_as_float(high>>32)); \
    cf_cuda_mma_accum_bf16_at(T,w01,w23,a|((unsigned long long)b<<32)); \
} while (0)
#define STORE(T) do { \
    float *p=out+(T)*8*12288; \
    p[0]=cf_cuda_mma_read_at(T,0); \
    p[12288]=cf_cuda_mma_read_at(T,1); \
    p[8]=cf_cuda_mma_read_at(T,2); \
    p[12288+8]=cf_cuda_mma_read_at(T,3); \
} while (0)

void promptqkv(const float *x,const unsigned *w,float *out) {
    unsigned lane=cf_cuda_lane(), tile=__cf_tid()/32;
    unsigned g=lane/4, pair=lane%4;
    const float *input=x+g*2048+pair*2;
    const unsigned *packed=w+tile*16384+lane;
    TILES(cf_cuda_mma_zero_at);
    for (unsigned k=0;k<2048;k+=16) {
        x=input+k;
        w=packed+k*8;
        unsigned long long w01=w[0]|((unsigned long long)w[32]<<32);
        unsigned long long w23=w[64]|((unsigned long long)w[96]<<32);
        TILES(ACCUM);
    }
    out+=pair*2*12288+tile*16+g;
    TILES(STORE);
}
