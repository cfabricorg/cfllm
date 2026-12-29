#ifndef CFLLM_Q3OPS_H
#define CFLLM_Q3OPS_H
// Contiguous FP32 rows, no alignment assumption beyond the scalar type.
// RMS permits the output to overwrite the input (dy for the backward pass).
// RoPE rotates in place. All other pointers refer to disjoint storage.
void cf_q3_rms(const float *x,const unsigned short *w,float *out,int n);
void cf_q3_rms_grad(const float *x,const unsigned short *w,const float *dy,float *dx,int n);
void cf_q3_rope(float *x,const float *angles);
void cf_q3_rope_grad(float *x,const float *angles);
void cf_q3_swiglu_grad(float *gate,float *up,const float *dy,int n);
void cf_q3_axpy(float *y,const float *x,float a,int n);
void cf_q3_axpy4(float *y,const float *x0,const float *x1,const float *x2,
                 const float *x3,const float *a,int n);
// K/V and their gradient views start at the KV head, stride 1024 floats.
// q, dy, out and dq have width 128. p and dp each have visible entries.
void cf_q3_attend(const float *q,const float *k,const float *v,float *p,float *out,int visible);
void cf_q3_attend_grad(const float *q,const float *k,const float *v,const float *dy,
                       float *dq,float *dk,float *dv,float *p,float *dp,int visible);
#endif
