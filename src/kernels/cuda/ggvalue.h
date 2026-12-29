#ifndef CFLLM_GG_VALUE_H
#define CFLLM_GG_VALUE_H
#include "../ggml.h"

// Non-K rows have one scale per 32 values. The "_1" formats store
// an extra FP16 minimum. Q5 packs the high bits before the nibbles.
#ifdef CFLLM_HIP_KERNELS
static __device__ inline
#else
static inline
#endif
float gg_value(const unsigned char *w,unsigned type,unsigned j) {
    if (type==GG_F32) return ((const float *)w)[j];
    if (type==GG_F16) return cf_cuda_from_f16(((const unsigned short *)w)[j]);
    if (type==GG_BF16) return cf_cuda_from_bf16(((const unsigned short *)w)[j]);
    unsigned k=j%32;
    if (type==GG_Q8_0) {
        const unsigned char *p=w+(j/32)*34;
        return cf_cuda_from_f16(*(const unsigned short *)p)*(signed char)p[2+k];
    }
    unsigned high=type==GG_Q5_0 || type==GG_Q5_1;
    unsigned affine=type==GG_Q4_1 || type==GG_Q5_1;
    const unsigned char *p=w+(j/32)*(18+4*high+2*affine);
    float scale=cf_cuda_from_f16(*(const unsigned short *)p);
    float min=affine ? cf_cuda_from_f16(*(const unsigned short *)(p+2)) : 0;
    p+=2+2*affine;
    unsigned code=(p[4*high+k%16]>>(k/16*4))&15;
    if (high) code|=((p[k/8]>>(k%8))&1)<<4;
    float value=cf_cuda_uint_as_float(0x4b000000u|code)-8388608.0f;
    if (!affine) value-=high ? 16 : 8;
    return scale*value+min;
}
#endif
