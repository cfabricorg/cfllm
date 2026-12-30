#ifndef CFLLM_FDECODE_H
#define CFLLM_FDECODE_H
#include "flash.h"
#include "../kernels/flash-metal.h"
#include "../kernels/ggdot.h"

// One request owns its scratch, cache and stream. All row lengths and
// slice counts have been checked against the shape table before entry.
typedef struct {
    float x[8192],h[8192],out[8192],q[16384],k[4096],v[4096];
    float tmp[12288],a[12288],heads[8192];
    float gate[32768],up[32768],experts[32768],scores[128],prob[8];
    int ids[8];
    float logits[FLASH_MAX_VOCAB];
    unsigned short cache[];
} FlashWork;
typedef struct {
    const Flash *model;
    FlashWork *w;
    int pos,cap,sampling,tile,window,head_skip;
    const float *image;
    int image_start;
    float angle[4*256];
    float *angles,*partial;
    // Optional four host logits rows. Borrows pinned scores or partial.
    float *tile_scores;
    // Bank zero lives in the normal cache. The three other banks hold
    // recurrent layers only, with no copies of attention keys or values.
    float *snapshots;
    int bank;
    // Recurrent state at the end of chat history and of the full
    // prompt. The boundary step writes directly to the chosen buffer.
    float *history_state,*prompt_state,*system_state,*save;
    int history_pos,prompt_pos,system_pos;
    // Optional Metal checkpoint inside a shared user or raw prompt.
    float *prefix_state;
    int prefix_pos,prefix_row;
    float *tile_ws;
    long tile_ws_floats;
    // Persistent workspace for the batched projection, reused across
    // calls instead of allocating per projection.
    GgScratch gemm;
    // Per-lane workspaces for expert-parallel routed projections.
    GgScratch egemm[16];
    int parts;
    struct FlashGpu *gpu;
    const FlashMetal *metal;
    void *metal_workspace;
    // Greedy sessions can skip the host logits copy. Tests and scoring
    // callers keep full rows unless they explicitly opt in.
    int metal_pick;
    Linear linear;
    LinearGreedy greedy;
    LinearFfn ffn;
    int failed;
} FlashState;
// Check the model once per prompt before using flash_prompt4.
int flash_can_tile(const FlashState *s);
int flash_prompt4(FlashState *s,const int *tokens);
int flash_metal_prefill(FlashState *s,const int *tokens,int count,int *best,int history_row);
int flash_can_verify(const FlashState *s);
// Copy the normalized input to the vocabulary head immediately after a
// successful prediction. Pass 1 for flash_step or 4 for flash_verify4.
int flash_hidden(FlashState *s,float *out,int rows);
int flash_can_prefill_chunk(const FlashState *s);
int flash_prefill_chunk(FlashState *s,const int *tokens,int n);
int flash_verify4(FlashState *s,const int *tokens,int *best);
void flash_commit4(FlashState *s,int used);
int flash_step(FlashState *s,int token,int *best);
void flash_route(float *scores,const float *bias,int *ids,float *prob,int n,int count);
#endif
