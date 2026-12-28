#include "qwen4.h"

extern void cf_gemma_group(const float *, const float *, float *, int, float);
extern void cf_hc_silu_row(const float *, float *, int, int);
extern float cf_dot(const float *, const float *, int);

static int fits(Rows a, int rows, int width) {
    if (rows < 0 || width <= 0) return 0;
    if (!rows) return 1;
    if (!a.data || a.stride < (size_t)width || a.count < (size_t)width) return 0;
    return (size_t)(rows - 1) <= (a.count - width) / a.stride;
}

int qwen4_norm(Rows x, const float *weights, size_t weight_count, Rows y,
               int rows, int width, int groups, float eps) {
    if (!fits(x, rows, width) || !fits(y, rows, width) || groups <= 0 ||
        width % groups || !weights || !(eps > 0)) return -1;
    int n = width / groups;
    if (weight_count != (size_t)n && weight_count != (size_t)width) return -1;
    for (int r = 0; r < rows; r++) {
        for (int g = 0; g < groups; g++) {
            int offset = g * n;
            const float *w = weight_count == (size_t)n ? weights : weights + offset;
            cf_gemma_group(x.data + r*x.stride + offset, w, y.data + r*y.stride + offset, n, eps);
        }
    }
    return 0;
}

int qwen4_silu(Rows x, Rows y, int rows, int width, int hc) {
    if (hc <= 0 || !fits(x, rows, width) || !fits(y, rows, width)) return -1;
    for (int r = 0; r < rows; r++)
        cf_hc_silu_row(x.data + r*x.stride, y.data + r*y.stride, width, hc);
    return 0;
}

// Checkpoint layout W[output, input] keeps the reduction contiguous.
int qwen4_linear(Rows x, Rows w, Rows y, int rows, int depth, int outputs) {
    if (!fits(x, rows, depth) || !fits(w, outputs, depth) || !fits(y, rows, outputs)) return -1;
    for (int r = 0; r < rows; r++)
        for (int i = 0; i < outputs; i++)
            y.data[r*y.stride + i] = cf_dot(x.data + r*x.stride, w.data + i*w.stride, depth);
    return 0;
}
