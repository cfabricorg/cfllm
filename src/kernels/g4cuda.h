#ifndef CFLLM_G4CUDA_H
#define CFLLM_G4CUDA_H
#include "../models/gemma4.h"
#include "cuda.h"

// The checked GGUF mapping must outlive the sequence. Each forward call
// consumes n contiguous embeddings and angle rows, appends KV at pos and
// scores up to G4_BATCH final rows. Batched CUDA can append verified
// draft inputs to the last prompt tile. For sampling, scores
// receives one or n rows valid until the next forward call. Sample only
// the accepted prefix and the first correction.
enum { G4_SAMPLE_ROWS=8, G4_BATCH=2*G4_TILE, G4_WIDE=3*G4_TILE };
typedef struct G4Cuda G4Cuda;
int cuda_g4_open(const G4Model *m,int cap,int tensor_cores,G4Cuda **result);
int cuda_g4_uses_mma(const G4Cuda *g);
int cuda_g4_forward(G4Cuda *g,int pos,int n,const float *x,const float *local,
                    const float *global,int *best,float **scores,int outputs);
// Read the last residual row after a forward pass of n tokens.
int cuda_g4_hidden(G4Cuda *g,int n,float *x);
// Dedicated distillation workers expose normalized FFN branch outputs
// [layer][n][G4_D] in host memory until the next pass.
const float *cuda_g4_features(G4Cuda *g,int pos,int n,const float *x,const float *local,
                              const float *global);
int cuda_g4_profile(G4Cuda *g,float *energy);
void cuda_g4_close(G4Cuda *g);
#endif
