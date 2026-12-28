#ifndef CFLLM_CUDA_SCRATCH_H
#define CFLLM_CUDA_SCRATCH_H

#include "cf_cuda.h"

// Each block owns a single scratch array. Older CFabric reserves 16 KiB.
#ifdef CF_CUDA_HAS_SHARED_BYTES
#define SHARED_FLOATS(count) cf_cuda_shared_bytes((count)*sizeof(float))
#else
#define SHARED_FLOATS(count) cf_cuda_shared()
#endif

#endif
