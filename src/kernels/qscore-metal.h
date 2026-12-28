#ifndef CFLLM_QSCORE_METAL_H
#define CFLLM_QSCORE_METAL_H

// One synchronous Qwen4 decoder owns the queue and scratch buffers.
// Resize preserves pooled keys. Passing zero releases the shared storage.
typedef struct {
    float *(*resize)(void **storage,int groups);
    int (*score)(const float *queries,void *storage,float *scores,int groups);
} QMetal;

const QMetal *qscore_metal_init(void);
#endif
