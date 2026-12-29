#ifndef CFLLM_G4_ADAPT_H
#define CFLLM_G4_ADAPT_H
#include "../models/g4assistant.h"

enum { G4_UPDATES=64 };
typedef struct {
    int prefer,demote;
    float x[G4A_D],step;
} G4Update;
typedef struct {
    G4Prediction pending[G4_TILE];
    G4Update updates[G4_UPDATES];
    int count,next;
} G4Adapter;
int g4_adapt_predict(const G4Adapter *a,G4Prediction *p);
int g4_adapt_update(G4Adapter *a,const G4Prediction *p,int prediction,int target);
#endif
