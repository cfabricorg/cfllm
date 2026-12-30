#ifndef CFLLM_Q4GGUF_H
#define CFLLM_Q4GGUF_H
#include "gguf.h"
#include "../kernels/q4-mlx.h"

// An attention result awaiting its output projection. All pointers
// belong to the current forward pass or the immutable weight mapping.
typedef struct {
    const void *projection,*down,*up,*norm,*next_norm;
    float *context,*streams,*injection,*logits;
    int *best,verify;
    int layer,depth,defer;
    void **states;
    void *attention_cache,*next_cache;
    Q4MLXBlock blocks[4];
    Q4MLXDelta delta[3];
} Q4Pending;

// Sparse weights stay in their original GGML encoding for the process lifetime.
typedef struct {
    int moe_layers;
    long mult[3], offsets[16], sizes[16];
    int (*project)(const void *matrix,const float *x,float *out,int n,int rows,const int *pages);
    int (*mix)(const void *down,const void *up,int ffn,const float *normalized,
               int n,float *out,float *injection,const void **next,int count,float **projected);
    int (*finish)(Q4Pending *pending,int n,const void *down,const void *up,
                  float *mixed,const void **next,int count,float **projected);
    void *(*clone)(void *cache);
    void (*state)(void *cache,float *history,float *memory,int release);
    int (*group)(const void **matrices,int count,const float *x,int n,float **out);
    // Mixed GGML/BF16 Tensor group for the HIP plugin. Negative declination
    // lets the caller keep its per-tensor CPU fallback.
    int (*project_tensors)(const void *const *tensors,int count,const float *x,int n,float **out);
    int (*moe)(int layer,const float *x,int n,const int *ids,const int *widths,
               const float *weights,float *out);
    int (*delta)(void *state,const void *filter,const float *packed,const float *gate,
                 const float *norm,float *out,const float *alphas,const float *betas,
                 int heads_gguf);
    int (*delta_copy)(void *dst,const void *src);
    void (*delta_free)(void *state);
    int (*hc_mix)(const void *down,const void *up,const float *normalized,
                  int n,float *out,float *injection);
    int (*linear_attn)(void *state,const void *filter,const float *norm,
                       const double *slope,const float *dt,
                       const void *const *weights,const float *x,int n,float *out);
    int (*moe_shared)(int layer,const float *x,int n,const int *ids,const int *widths,
                      const float *weights,const void *shared_down,
                      const float *shared_input,const float *shared_logit,float *out);
    int (*embedding)(const void *matrix,int token,float *out);
    int (*row)(long id,float *out);
    int (*expert)(int layer,int id,int part,const float *x,float *out);
    const Q4MLXAttention *attention;
    Q4MLXGreedy greedy,verify;
    Q4MLXBridge bridge;
    int chain_cutoff; // Single-token prefix length, zero without chaining.
} Q4Source;

int q4_bind(const Q4Source *source);
int q4_tensor(int layer,const char *name,const void *data,int rows,int cols,int packed);
int q4_tokenizer(FILE *f,const GgufInfo *info);
int q4_enable_hip(void *lib,int workers,int quiet);
int q4_enable_mlx(void);
int q4_gguf(const char *path,int inspect);
#endif
