#ifndef CFLLM_HIP_H
#define CFLLM_HIP_H
#include "cuda.h"
// Share the existing projection descriptors. Immutable checkpoint mappings
// live until process exit. Negative means capacity fallback before submission.
typedef int (*HipProject)(int,const float *,const CudaOutput *,int);
int q_hip(HipProject project);
#endif
