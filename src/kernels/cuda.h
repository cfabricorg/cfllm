#ifndef CFLLM_CUDA_H
#define CFLLM_CUDA_H
int cuda_start(void);
// Four contiguous FP32 input and output rows with shared BF16 weights.
int cuda_bf16_four(const void *w, const float *x, float *y, int rows, int cols);
int cuda_bf16(const void *w, const float *x, float *y, int rows, int cols);

typedef struct {
    const unsigned char *weights[16], *scales[16];
    float factors[16];
} PackedBatch;

int cuda_experts(PackedBatch *first, PackedBatch *down, const float *x, float *out);
int cuda_delta(float *packed, float *state, float *decay, float *rate,
               float *gate, float *norm, float *out);
#endif
