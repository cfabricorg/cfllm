#ifndef CFLLM_G4CUDA_H
#define CFLLM_G4CUDA_H
#include "../models/gemma4.h"

// The checked GGUF mapping must outlive the sequence. Each forward call
// consumes n contiguous embeddings and angle rows, appends KV at pos and
// optionally scores the last row. All borrowed inputs are released on return.
typedef struct G4Cuda G4Cuda;
G4Cuda *cuda_g4_open(const G4Model *m,int cap);
int cuda_g4_forward(G4Cuda *g,int pos,int n,const float *x,const float *local,
                    const float *global,int *best);
void cuda_g4_close(G4Cuda *g);
#endif
