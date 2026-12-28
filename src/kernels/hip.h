#ifndef CFLLM_HIP_H
#define CFLLM_HIP_H
#include "cuda.h"
// Share the existing projection descriptors. Immutable checkpoint mappings
// live until process exit. Negative means capacity fallback before submission.
typedef int (*HipProject)(int,const float *,const CudaOutput *,int);
HipProject cfllm_hip_init(void);
// Each projection reads one of up to eight consecutive input rows.
int hip_project_rows(const float *x,int rows,const CudaOutput *ops,int count,const unsigned char *indices);
int q_hip(HipProject project);
#endif
