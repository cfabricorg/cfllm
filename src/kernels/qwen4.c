#include "qwen4.h"
#include <math.h>

extern void cf_gemma_group(const float *, const float *, float *, int, float);
extern void cf_hc_silu_row(const float *, float *, int, int);
extern float cf_dot(const float *, const float *, int);

// Keep the packed row mapped. CFabric widens eight BF16 weights at a
// time in the vector loop. Older compilers use the scalar conversion.
#if __has_builtin(__builtin_cfabric_bf16)
#define from_bf16 __builtin_cfabric_bf16
#else
static float from_bf16(unsigned short v) {
    union { unsigned bits; float f; } u;
    u.bits=(unsigned)v<<16;
    return u.f;
}
#endif

float cf_bf16_dot(const float *x, const unsigned short *w, int n) {
    float sum=0;
    for (int i=0; i<n; i++) sum+=x[i]*from_bf16(w[i]);
    return sum;
}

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

int qwen4_nvfp4(const unsigned char *src, const unsigned char *scales, float factor,
                const float *x, float *out, int rows, int cols) {
    if (!src || !scales || !x || !out || rows<1 || cols<16 || cols>2048 || cols%16) return 1;
    if (!(factor>0 && factor<1e30f)) return 1;
    const float fp4[]={0,0.5,1,1.5,2,3,4,6,0,-0.5,-1,-1.5,-2,-3,-4,-6};
    float table[127], row[2048];
    for (int i=0; i<127; i++) {
        int e=i/8;
        table[i]=factor*ldexp((i%8)+(e ? 8 : 0),e ? e-10 : -9);
    }
    for (int r=0; r<rows; r++) {
        for (int j=0; j<cols; j+=16) {
            unsigned sc=*scales++;
            if (sc>126) return 1;
            for (int k=0; k<16; k+=2) {
                unsigned pair=*src++;
                row[j+k]=fp4[pair&15]*table[sc];
                row[j+k+1]=fp4[pair>>4]*table[sc];
            }
        }
        out[r]=cf_dot(x,row,cols);
    }
    return 0;
}
