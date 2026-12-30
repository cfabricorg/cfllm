#ifndef CFLLM_Q4_BACKEND_H
#define CFLLM_Q4_BACKEND_H
typedef struct {
    const unsigned char *data;
    int type,rows,cols,banks;
} Q4Matrix;

typedef struct {
    Q4Matrix router,shared_gate,shared[3],experts[3];
} Q4FeedForward;

typedef struct {
    int (*mix)(const Q4Matrix *hc,const Q4FeedForward *ffn,const float *normalized,
               int n,float *out,float *injection,const Q4Matrix *next,int count,float **projected);
    int (*project)(const Q4Matrix *matrices,int count,const float *x,int n,float **out);
    int (*moe)(const Q4Matrix *banks,const float *x,int n,const int *ids,
               const int *widths,const float *weights,float *out);
    // Fused DeltaNet layer with the recurrent state resident on device.
    // state points at the host DeltaState used to key the device copy.
    int (*delta)(void *state,const void *filter,const float *packed,const float *gate,
                 const float *norm,float *out,const float *alphas,const float *betas,
                 int heads_gguf);
    // Copy a resident recurrent state; returns 1 copied, 0 no device state, <0 error.
    int (*delta_copy)(void *dst,const void *src);
    void (*delta_free)(void *state);
    // Fused hyper-connection mixer: down+inject, SiLU, up and stream mix.
    int (*hc_mix)(const Q4Matrix *hc,const float *normalized,int n,
                  float *out,float *injection);
    // Routed experts with a layer index so non-resident layers can stream
    // selected experts through the device cache.
    int (*moe_layer)(int layer,const Q4Matrix *banks,const float *x,int n,
                     const int *ids,const int *widths,const float *weights,float *out);
    // Complete linear-attention block on device: QKV/Z/A/B projections,
    // delta rates, recurrence and output projection.
    int (*linear_attn)(void *state,const Q4Matrix *m,const void *filter,
                       const float *norm,const double *slope,const float *dt,
                       const float *x,int n,float *out);
    // Routed experts plus shared-expert down projection and combine.
    int (*moe_shared)(int layer,const Q4Matrix *banks,const Q4Matrix *shared,
                      const float *x,int n,const int *ids,const int *widths,
                      const float *weights,const float *shared_input,
                      const float *shared_logit,float *out);
} Q4Backend;

// Reserve dense projections first, then whole expert layers in order.
typedef const Q4Backend *(*Q4HipInit)(long dense,const long *bytes,int workers,int *layers);
#endif
