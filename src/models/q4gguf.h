#ifndef CFLLM_Q4GGUF_H
#define CFLLM_Q4GGUF_H
#include "gguf.h"

// Sparse weights stay in their original GGML encoding for the process lifetime.
typedef struct {
    long mult[3], offsets[16], sizes[16];
    int (*project)(const void *matrix,const float *x,float *out,int n,int rows,const int *pages);
    int (*embedding)(const void *matrix,int token,float *out);
    int (*row)(long id,float *out);
    int (*expert)(int layer,int id,int part,const float *x,float *out);
} Q4Source;

int q4_bind(const Q4Source *source);
int q4_tensor(int layer,const char *name,const void *data,int rows,int cols,int packed);
int q4_tokenizer(FILE *f,const GgufInfo *info);
int q4_gguf(const char *path,int inspect);
#endif
