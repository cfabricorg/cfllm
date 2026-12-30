#ifndef CFLLM_G4_METAL_H
#define CFLLM_G4_METAL_H
#include "../models/g4assistant.h"

enum { G4_METAL_TILE=24, G4_METAL_OUTPUTS=4 };
typedef struct {
    // Greedy calls request only winners. Sampling needs every vocabulary score.
    int (*forward)(const G4Model *,int,int,float *,const float *,const float *,int,int *,float **);
    void (*close)(void);
    G4Assistant *(*assistant)(void);
    int (*guess)(int,int,const float *,const float *,const float *,int *);
} G4Metal;
const G4Metal *g4_metal_open_v2(const G4Model *,int);
#endif
