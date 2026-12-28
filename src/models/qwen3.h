#ifndef CFLLM_QWEN3_MODEL_H
#define CFLLM_QWEN3_MODEL_H
#include "safetensors.h"

// Fixed Qwen3-8B ModelOpt NVFP4 profile. No tensor aliases or tied head.
enum { Q3_D=4096, Q3_FF=12288, Q3_KV=1024, Q3_HEAD=128, Q3_LAYERS=36,
       Q3_VOCAB=151936, Q3_CONTEXT=40960 };
typedef struct {
    const unsigned char *packed,*scales;
    float factor;
    int rows,cols;
} Q3Linear;

typedef struct {
    Q3Linear q,k,v,o,gate,up,down;
    const unsigned short *input,*post,*qnorm,*knorm;
} Q3Block;

// Every tensor borrows the two read-only mappings until q3_close.
typedef struct {
    TensorFile shards[2];
    const unsigned short *embed,*head,*norm;
    Q3Block layers[Q3_LAYERS];
} Q3Model;

int q3_open(Q3Model *m,const char *dir);
void q3_close(Q3Model *m);
int q3_inspect(const char *dir);
#endif
