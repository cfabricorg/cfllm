#ifndef CFLLM_G4CUDA_H
#define CFLLM_G4CUDA_H
#include "../models/gemma4.h"
#include "cuda.h"

// The checked GGUF mapping must outlive the sequence. Each forward call
// consumes n contiguous embeddings and angle rows, appends KV at pos and
// scores the final outputs rows (zero, one or n). Multiple outputs are
// greedy only. All borrowed inputs are released on return.
typedef struct G4Cuda G4Cuda;
int cuda_g4_open(const G4Model *m,int cap,int tensor_cores,G4Cuda **result);
int cuda_g4_uses_mma(const G4Cuda *g);
int cuda_g4_forward(G4Cuda *g,int pos,int n,const float *x,const float *local,
                    const float *global,int *best,float *scores,int outputs);
void cuda_g4_close(G4Cuda *g);
#endif
