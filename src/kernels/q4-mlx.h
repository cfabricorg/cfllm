#ifndef CFLLM_Q4_MLX_H
#define CFLLM_Q4_MLX_H
#include "q4-backend.h"
typedef Q4Backend Q4MLX;
#ifdef __cplusplus
extern "C"
#endif
const Q4MLX *q4_mlx_init(void);

// Optional entry point. Older plugins can still run the separate stages.
typedef struct {
    Q4Matrix output,ffn[2],attn[2],next[4];
    const Q4FeedForward *feed;
    const unsigned short *ffn_norm,*attn_norm;
    int count;
} Q4MLXBlock;
#ifdef __cplusplus
extern "C"
#endif
int q4_mlx_block(const Q4MLXBlock *block,int n,const float *context,float *streams,
                 float *injection,float *mixed,float **projected);
#endif
