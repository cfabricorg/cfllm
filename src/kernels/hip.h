#ifndef CFLLM_HIP_H
#define CFLLM_HIP_H
#include <stddef.h>
#include "cuda.h"
#include "linear.h"
// Share the existing projection descriptors. Immutable checkpoint mappings
// live until process exit. Negative means capacity fallback before submission.
typedef int (*HipProject)(int,const float *,const CudaOutput *,int);
#ifdef __cplusplus
extern "C"
#endif
HipProject cfllm_hip_init(void);
int hip_runtime_available(void);
int hip_native_available(void);
// Each projection reads one of up to eight consecutive input rows.
int hip_project_rows(const float *x,int rows,const CudaOutput *ops,int count,const unsigned char *indices);
// Indexed projections use already resident device pointers. Bit i of
// compact selects one BF16 scale per 64 values instead of per 16.
int hip_indexed(const float *x,int rows,const CudaOutput *ops,int count,const unsigned char *indices,unsigned compact);
size_t hip_expert_capacity(void);
int hip_expert_upload(const void *src,size_t bytes,void **device);
int q_offload(HipProject grouped,Linear project,LinearFfn ffn,LinearWide wide);
// Each HIP worker owns its caches and activation buffers.
typedef int (*HipStory)(const float *,int *,float *,int,int,int,int,int,const float *,unsigned long);
#endif
