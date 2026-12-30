#ifndef CFLLM_DFLASH_H
#define CFLLM_DFLASH_H

#include "safetensors.h"
#include "qwen4.h"

enum { DFLASH_STEPS=7, DFLASH_FEATURES=5*2048 };
typedef struct DFlash DFlash;

int dflash_load(const char *dir);
int dflash_enabled(void);
DFlash *dflash_new(void);
DFlash *dflash_clone_prefix(const DFlash *src);
void dflash_free(DFlash *d);
// Storage for Q_PROMPT_MAX feature rows. The verifier still uses Q_TILE.
float *dflash_taps(DFlash *d);
// For each prefill tile, append only if the returned tap buffer is non-null.
// end is the next cache snapshot boundary or the full prompt length.
float *dflash_prompt_taps(DFlash *d,int rows,int end);
int dflash_append(DFlash *d,int rows);
// scores borrows Q_TILE contiguous rows of q_output_rows(selection) floats.
// A null selection requests the full vocabulary for standalone draft tests.
// wide recommends verifying the entire block in the first CUDA tile.
int dflash_propose(DFlash *d,const QVocab *selection,int anchor,int count,int *ids,float *scores,int *wide);
const int *q_output_pages(const QVocab *s);
int q_project_head(const QVocab *s,int n,Tensor *head,float *x,float *logits,int *best,float *maxima);
int q_on_cuda(void);
int q_has_tiles(void);

// Borrow the target's validated mappings and projection executor.
int q_shared_weights(Tensor *embedding, Tensor *head);
typedef struct {
    const float *x;
    Tensor *w;
    float *out;
} Projection;

int q_projections(int n,Projection *ops,int count);
// CUDA only. Verify 2..Q_TILE rows starting at a committed anchor.
// Provide disjoint storage for rows predictions, logits and optional taps.
// Only the returned prefix of result is usable. Discard state on error.
int q_verify_tile(QState *s,const int *ids,int rows,float *logits,float *taps,int *result);
// Select from the target logits before committing recurrent state. Stop
// invoking the selector at the first mismatch, including its correction.
typedef int (*QSelect)(void *ctx,int best,const float *scores);
int q_verify_scored(QState *s,const int *ids,int rows,float *logits,float *taps,int *result,QSelect select_row,void *ctx);
// Commit the entire history block or return zero with the prefix unchanged.
// Logits are scratch for Q_TILE rows. The caller rewinds any draws on rejection.
int q_verify_history(QState *s,const int *ids,int rows,float *logits,float *taps,
                     int *result,QSelect select_row,void *ctx);
// CUDA prompt blocks stop at checkpoints. Non-null logits request the
// last row's prediction. Optional taps hold rows FP32 feature vectors.
int q_prompt_enabled(const QState *s);
int q_prompt_rows(int available);
int q_prompt_block(QState *s,const int *ids,int rows,float *taps,float *logits);
// Up to Q_TILE consecutive positions. Optional taps hold n rows of DFLASH_FEATURES.
int q_tile(QState *s,const int *ids,int n,int sample,float *logits,float *taps);
int q_step_tapped(QState *s, int token, int sample, float *logits, float *taps);
#endif
