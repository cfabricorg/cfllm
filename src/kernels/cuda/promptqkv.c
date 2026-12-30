#include "cf_cuda.h"

// Three independent 16-by-8 products share one packed BF16 weight
// fragment. Match tiled.chpl's 128 ordered MMA steps and FP32 outputs.
// A full prompt block has 24 rows. The convolution consumes [24,12288]
// with Z starting at column 8192 in every row.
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
    cf_cuda_mma_zero_at(0);
    cf_cuda_mma_zero_at(1);
    cf_cuda_mma_zero_at(2);
    for (unsigned k=0;k<2048;k+=16) {
        x=input+k;
        w=packed+k*8;
        unsigned long long w01=w[0]|((unsigned long long)w[32]<<32);
        unsigned long long w23=w[64]|((unsigned long long)w[96]<<32);
        ACCUM(0);
        ACCUM(1);
        ACCUM(2);
    }
    out+=pair*2*12288+tile*16+g;
    STORE(0);
    STORE(1);
    STORE(2);
}
