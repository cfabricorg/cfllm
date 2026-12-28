#ifndef CFLLM_SAFETENSORS_H
#define CFLLM_SAFETENSORS_H
#include "json.h"
typedef struct {
    char *data;
    long size;
    char *header;
    Json json;
    long base, count;
} TensorFile;

typedef struct {
    const char *data;
    long shape[8], bytes;
    int rank;
    char dtype[16];
} Tensor;

void tensor_sparse(const Tensor *t);
void tensor_prefetch(const Tensor *t);
void tensor_warm(const Tensor *t);
int tensor_open(TensorFile *file, const char *path, int index);
void tensor_close(TensorFile *file);
int tensor_at(TensorFile *file, size_t object, Tensor *view);
int tensor_get(TensorFile *file, const char *name, Tensor *view);
long json_integer(Json *json, size_t key);
int qwen4_first_mix(TensorFile *f, long vocab, long token, float *mix, float *injection);
int inspect_qwen4(const char *target, const char *draft, const char *tokenizer, long token);
#endif
