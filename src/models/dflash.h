#ifndef CFLLM_DFLASH_H
#define CFLLM_DFLASH_H

#include "safetensors.h"
#include "qwen4.h"

enum { DFLASH_STEPS=7, DFLASH_FEATURES=5*2048 };
typedef struct DFlash DFlash;

int dflash_load(const char *dir);
int dflash_enabled(void);
DFlash *dflash_new(void);
void dflash_free(DFlash *d);
float *dflash_taps(DFlash *d);
int dflash_append(DFlash *d);
int dflash_propose(DFlash *d, int anchor, int count, int *ids);

// Borrow the target's validated mappings and projection executor.
int q_shared_weights(Tensor *embedding, Tensor *head);
int q_project(const float *x, Tensor *w, float *y);
int q_step_tapped(QState *s, int token, int sample, float *logits, float *taps);
#endif
