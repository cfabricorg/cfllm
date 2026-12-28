#ifndef CFLLM_HIP_ABI_H
#define CFLLM_HIP_ABI_H
#include "hip.h"
// CFabric --gpu=gfx1030 grouped projection kernarg. Device addresses
// travel with the dispatch, avoiding a separate argument upload.
typedef struct {
    const void *weights;
    unsigned rows,offset;
} HipMatrix;
typedef struct {
    const float *x;
    float *out;
    unsigned cols,batch,count,input_rows;
    HipMatrix matrix[CUDA_PROJECTIONS];
} HipGroup;
_Static_assert(sizeof(HipGroup)==192,"gfx1030 kernarg layout");
#endif
