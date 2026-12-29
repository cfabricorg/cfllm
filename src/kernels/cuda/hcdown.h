#ifndef CFLLM_CUDA_HCDOWN_H
#define CFLLM_CUDA_HCDOWN_H

#include "scratch.h"

// Each warp contributed one of the four BF16 pair sums per token.
// Join in GEMV order. Only the low projection feeds SiLU.
#define STORE_CHANNEL(C,OFFSET) do { \
    unsigned i=token*128+lane+(C)*512+(OFFSET); \
    float sum=cf_cuda_warp_sum((s[i]+s[i+32])+(s[i+64]+s[i+96])); \
    if (!lane) { \
        if (activate && width==256) { \
            float z=sum*0.25f; \
            sum=z/(1.0f+cf_cuda_exp2(-1.44269504f*z)); \
        } \
        out[row+(C)+token*width]=sum; \
    } \
} while (0)

#endif
