#ifndef CFLLM_G4ASSISTANT_H
#define CFLLM_G4ASSISTANT_H
#include "../kernels/g4cuda.h"
#include "../kernels/cuda/peaks.h"

// Gemma 4 31B multi-token prediction assistant. Three local layers
// followed by one global layer share the target's most recent KV banks.
enum { G4A_D=1024, G4A_FF=8192, G4A_LAYERS=4, G4A_Q=G4_HEADS*256 };
typedef struct {
    unsigned short gate[G4A_FF*G4A_D],up[G4A_FF*G4A_D],down[G4A_D*G4A_FF];
    float input[G4A_D],post[G4A_D],ffn[G4A_D],out[G4A_D],qn[512],scale;
} G4AssistantLayer;
typedef struct {
    unsigned short pre[G4A_D*2*G4_D], post[G4_D*G4A_D], head[G4_VOCAB*G4A_D];
    // Double width for the last layer.
    unsigned short q[(G4A_LAYERS+1)*G4A_Q*G4A_D],o[(G4A_LAYERS+1)*G4A_Q*G4A_D];
    G4AssistantLayer layers[G4A_LAYERS];
    float norm[G4A_D];
} G4Assistant;

int g4_read_assistant(G4Assistant *a,const char *path);
int g4_load_assistant(G4Cuda *g,const char *path);
int cuda_g4_assistant(G4Cuda *g,const G4Assistant *weights);
// Optional per-proposal observation for the online assistant adapter.
// Keep one candidate per existing GPU reduction slice.
typedef struct {
    float x[G4A_D],score[HEAD_PARTS];
    int id[HEAD_PARTS],base;
} G4Prediction;
int cuda_g4_guess(G4Cuda *g,int pos,int hidden,const float *embedding,
                  const float *local,const float *global,int *id,G4Prediction *prediction);
#endif
