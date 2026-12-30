#ifndef CFLLM_QSCORE_METAL_H
#define CFLLM_QSCORE_METAL_H

// Each Qwen4 worker owns its query and score buffers on the shared queue.
// Resize preserves pooled keys. Passing zero releases the shared storage.
typedef struct {
    float *(*resize)(void **storage,int groups);
    int (*score)(const float *queries,void *storage,float *scores,int groups);
} QMetal;

// Optional symbol so older scoring libraries still work.
typedef int (*QMetalTile)(const float *,void *,float *,int,const int *,int);
int qscore_metal_tile(const float *q,void *storage,float *out,int stride,const int *limits,int n);
const QMetal *qscore_metal_init(void);
#endif
