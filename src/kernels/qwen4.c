#include "qwen4.h"
#include "draft.h"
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

// For |z| <= 1/8 the first omitted SiLU term, 31*z^10/1451520,
// bounds the series error by 2e-14. Allow for FP64 arithmetic as well.
// Test the final residual because cancellation can expose low bits.
void cf_ple_residual(float *x,const float *input,const float *conv,int n) {
    for (int i=0; i<n; i++) {
        double z=conv[i], a=input[i], v=x[i];
        if (fabs(z)<=0.125) {
            double q=z*z;
            double y=z*0.5+q*(0.25+q*(-1.0/48.0+q*(1.0/480.0-q*(17.0/80640.0))));
            double sum=v+(a+y);
            double error=5e-14*(1.0+fabs(a)+fabs(v));
            float lo=sum-error, hi=sum+error;
            if (lo==hi) {
                x[i]=lo;
                continue;
            }
        }
        x[i]=v+(a+z/(1+exp(-z)));
    }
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

void qwen4_draft_row(int pos,const float *query,const float *keys,
                      const float *values,float *y) {
    float scores[DRAFT_WINDOW];
    int start=pos>=DRAFT_WINDOW ? pos+1-DRAFT_WINDOW : 0;
    for (int h=0; h<16; h++) {
        const float *q=query+128*h;
        float *v=y+128*h;
        int offset=h/8*128;
        float peak=-1e30f;
        for (int t=start; t<=pos; t++) {
            scores[t-start]=cf_dot(q,keys+(t%DRAFT_CAPACITY)*256+offset,128)*0.08838834765f;
            if (scores[t-start]>peak) peak=scores[t-start];
        }
        float mass=0;
        for (int j=0; j<128; j++) v[j]=0;
        for (int t=start; t<=pos; t++) {
            float a=exp(scores[t-start]-peak);
            mass+=a;
            const float *row=values+(t%DRAFT_CAPACITY)*256+offset;
            for (int j=0; j<128; j++) v[j]+=a*row[j];
        }
        for (int j=0; j<128; j++) v[j]/=mass;
    }
}
