#ifndef CFLLM_QWEN4_H
#define CFLLM_QWEN4_H
#include <stddef.h>

// All sizes and strides count FP32 elements. Buffers must be disjoint.
typedef struct {
    float *data;
    size_t count;
    size_t stride;
} Rows;

int qwen4_norm(Rows x, const float *weights, size_t weight_count, Rows y,
               int rows, int width, int groups, float eps);
int qwen4_silu(Rows x, Rows y, int rows, int width, int hc);
int qwen4_linear(Rows x, Rows weights, Rows y, int rows, int depth, int outputs);
// Caller validates packed [rows,cols/2] and scale [rows,cols/16] spans.
int qwen4_nvfp4(const unsigned char *src, const unsigned char *scales, float factor,
                const float *x, float *out, int rows, int cols);
// Overwrite the consumed gate with SiLU(gate) * up. Both spans hold n floats.
void cf_swiglu(float *gate, const float *up, int n);
// Add the gated PLE value and SiLU of the four-tap convolution to x.
void cf_ple_residual(float *x,const float *input,const float *conv,int n);
// Normalize n FP32 values with n raw BF16 affine weights.
void cf_gemma_bf16(const float *x,const unsigned short *w,float *out,int n,float eps);
float cf_bf16_dot(const float *x, const unsigned short *w, int n);
float cf_energy(const float *x, int n);
// Four 128-element queries and groups contiguous 128-element pooled keys.
void cf_qscore(const float *q,const float *keys,float *scores,int groups);
// Caller supplies tokens >= 1 logits and their maximum. Values starts at
// the selected head of token zero, with 256 floats per head and stride 512.
void cf_attention_values(const float *scores, const float *values, const float *gate,
                         float *y, int tokens, float peak);
void cf_sparse_values(const float *scores, const float *values, const float *gate,
                      float *y, const int *rows, int count, float peak);
void cf_delta_head(const float *, const float *, const float *, const float *,
                   const float *, float *, float *, float, float);
// One row of 16 rotated 128-channel queries over the draft KV ring.
void qwen4_draft_row(int pos,const float *query,const float *keys,
                     const float *values,float *y);
#endif
