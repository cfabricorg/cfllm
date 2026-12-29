#ifndef CFLLM_LORA_H
#define CFLLM_LORA_H
#include <math.h>

// Caller checks rows, cols and rank are positive and all offsets fit int.
// Flat weights and gradients contain A[rank,cols] then B[rows,rank].
void cf_lora_add(const float *x,const float *weights,float *z,float *logits,
                 int rows,int cols,int rank);
float cf_softmax_grad(float *logits,float *margin,int rows,int target);
static double cross_entropy(float *logits,int rows,int target) {
    float margin;
    float mass=cf_softmax_grad(logits,&margin,rows,target);
    return margin+log(mass);
}
void cf_lora_backward(const float *x,const float *weights,const float *z,
                      const float *dy,float *grad,int rows,int cols,int rank);
// Rank-eight batch. Pass x and da at the first owned column, dy and db
// at the first owned row. cols and rows are the original matrix strides.
void cf_lora_dz8(const float *b,const float *dy,float *dz,int rows);
void cf_lora_batch8(const float *x,const float *z,const float *dy,const float *dz,
                    float *da,float *db,int rows,int cols,int batch,int height,int width);
void cf_adamw(float *w,float *m,float *v,const float *grad,int n,float scale,
              float lr,float corr1,float corr2,float decay);

// All buffers disjoint, same A/B layout as above. z has rank elements.
// y, dw and dx are accumulators. scale is alpha/rank.
void cf_lora_project(const float *x,const float *w,float *z,float *y,
                     int rows,int cols,int rank,float scale);
void cf_lora_pullback(const float *x,const float *w,const float *dy,float *dw,
                      float *dx,int rows,int cols,int rank,float scale);
#endif
