#ifndef CFLLM_Q4_MLX_H
#define CFLLM_Q4_MLX_H
#include "q4-backend.h"
typedef Q4Backend Q4MLX;
#ifdef __cplusplus
extern "C"
#endif
const Q4MLX *q4_mlx_init(void);

// Shared host and MLX storage for the two 256-wide KV heads.
// A zero capacity releases storage. Selected lists use ATTENTION_STRIDE.
typedef struct {
    int (*resize)(void **cache,int capacity,float **keys,float **values);
    int (*run)(void *cache,int pos,int n,const float *queries,const int *selected,float *out);
} Q4MLXAttention;
#ifdef __cplusplus
extern "C"
#endif
const Q4MLXAttention *q4_mlx_attention(void);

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

// Each recurrent layer consumes QKV, Z, alpha and beta in that order.
// The host state is imported on first use and on prefix restoration.
typedef struct {
    const unsigned short *filter;
    const float *norm,*dt;
    const double *slope;
    const float *history,*memory;
    void **cache;
} Q4MLXDelta;

#ifdef __cplusplus
extern "C" {
#endif
int q4_mlx_chain(const Q4MLXBlock *blocks,const Q4MLXDelta *delta,int depth,int n,
                 const float *context,float *streams,float *injection,float *mixed,float **projected);
// A null attention output retains a lazy result in the current KV cache.
// Consume it once, before appending more rows to that cache.
int q4_mlx_attention_chain(void *cache,const Q4MLXBlock *blocks,const Q4MLXDelta *delta,
                           int depth,int n,float *streams,float *injection,
                           float *mixed,float **projected);
// Reduce the unrestricted output head before synchronizing with the CPU.
typedef int (*Q4MLXGreedy)(void *,const Q4MLXBlock *,const Q4MLXDelta *,int,int,
                           const float *,float *,float *,int *);
int q4_mlx_greedy(void *cache,const Q4MLXBlock *blocks,const Q4MLXDelta *delta,int depth,
                  int n,const float *context,float *streams,float *injection,int *best);
// Same inputs as greedy, but return one target winner per input row.
int q4_mlx_verify(void *cache,const Q4MLXBlock *blocks,const Q4MLXDelta *delta,int depth,
                  int n,const float *context,float *streams,float *injection,int *best);
// Keep residual streams and gates with the next layer's attention cache.
typedef int (*Q4MLXBridge)(void *,void *,const Q4MLXBlock *,const Q4MLXDelta *,int,int,
                           const float *,float *,float *,float *,float **);
int q4_mlx_bridge(void *src,void *dst,const Q4MLXBlock *blocks,const Q4MLXDelta *delta,int depth,
                  int n,const float *context,float *streams,float *injection,float *mixed,float **projected);
void *q4_mlx_clone(void *cache);
void q4_mlx_state(void *cache,float *history,float *memory,int release);
#ifdef __cplusplus
}
#endif
#endif
