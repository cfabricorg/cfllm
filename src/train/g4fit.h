#ifndef CFLLM_G4_FIT_H
#define CFLLM_G4_FIT_H
#include "g4learn.h"

typedef struct {
    double energy[G4_D],cross[G4_D],loss;
} G4Moment;

int g4_fit_prompts(const G4Replay *r,int *validation);
int g4_fit_split(const G4Replay *r,int *validation);
int g4_fit_observe(G4Moment *m,const float *teacher,const float *student,int rows);
// Return 1 for an accepted layer, 0 to keep the original and -1 on error.
int g4_fit_layer(const G4Moment *train,const G4Moment *validation,const float *original,
                 float *tuned,double *loss);
int g4_distill(FILE *out,const G4Model *parent,const G4Model *child,const G4Replay *replay);
#endif
