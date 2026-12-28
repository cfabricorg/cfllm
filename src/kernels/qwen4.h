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
void cf_delta_head(const float *, const float *, const float *, const float *,
                   const float *, float *, float *, float, float);
#endif
