#ifndef CFLLM_LINEAR_H
#define CFLLM_LINEAR_H
// One immutable checkpoint per process. Input [n,cols] and output [n,rows]
// are disjoint contiguous FP32 arrays. Only output is modified. Row-major
// weights and NVFP4 scale rows [rows,cols/16] remain valid until close.
// Packed rows must contain whole blocks. Accumulation is FP32, with a
// 32-lane tree reduction. Non-finite results fail the projection.
enum { LINEAR_Q4_K=12, LINEAR_Q6_K=14, LINEAR_BF16=30, LINEAR_MXFP4=39, LINEAR_NVFP4=40 };
typedef int (*Linear)(int type,const void *weights,const unsigned char *scales,float factor,
                      int rows,int cols,const float *x,float *out,int n);

// The host owns the cache and staging buffers. The driver owns the kernel
// modules. Each operation completes before the caller reuses its arguments.
typedef unsigned long Address;
typedef struct {
    unsigned long available;
    int (*activate)(void);
    int (*alloc)(Address *,unsigned long);
    void (*release)(Address);
    int (*put)(Address,const void *,unsigned long);
    int (*get)(void *,Address,unsigned long);
    int (*launch)(int,Address,Address,float,int,int,Address,Address,int);
} LinearDriver;
int cuda_linear_driver(LinearDriver *driver);
Linear linear_open(int device,int share);
void linear_close(void);
int hip_plugin_present(void);
void *hip_library(void);
#endif
