#ifndef CFLLM_G4_METAL_H
#define CFLLM_G4_METAL_H
#include "../models/gemma4.h"

enum { G4_METAL_TILE=24, G4_METAL_OUTPUTS=4 };
typedef struct {
    int (*forward)(const G4Model *,int,int,float *,const float *,const float *,int,float **);
    void (*close)(void);
} G4Metal;
const G4Metal *g4_metal_open_v1(const G4Model *,int);
#endif
