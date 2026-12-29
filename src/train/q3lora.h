#ifndef CFLLM_Q3LORA_H
#define CFLLM_Q3LORA_H
#include "../models/qwen3.h"

// Shared base and tokenizer fingerprint used by both local formats.
typedef unsigned long long Q3Id;
Q3Id q3_hash(Q3Id h,const void *ptr,size_t bytes);
Q3Id q3_training_seed(const Q3Model *m);
Q3Id q3_identity(const Q3Model *m,const char *dir);

typedef struct {
    int rank,layers,accum;
    float alpha,lr;
} Q3Options;

int q3_is_qv(const char *path);
// Returns storage owned by the caller. The view borrows its factors.
float *q3_load_qv(const char *path,const Q3Model *m,const char *dir,Q3Lora *view);
int q3_fit_qv(const Q3Model *m,const char *dir,const char *data,const char *output,
              const char *eval,const char *resume,const char *cache,
              int epochs,const Q3Options *options);
int q3_eval_qv(const Q3Model *m,const char *dir,const char *data,const char *path);
#endif
