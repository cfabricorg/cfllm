#ifndef CFLLM_FSESSION_H
#define CFLLM_FSESSION_H
#include "fdecode.h"
#include "ftoken.h"
#include "json.h"
#include "../sampling.h"
#include "../speculative.h"

typedef struct {
    Flash model;
    FlashTokens *tokens;
    struct FlashHead *adapter;
    int cap,cuda,workers;
    const FlashMetal *metal;
    Linear linear;
    const char *backend;
    long estimate,snapshots,checkpoint,score_bytes;
    struct FlashPrefix *prefix;
    struct FlashBatch *batch;
} FlashEngine;

typedef struct FlashSession {
    FlashState state;
    FlashEngine *engine;
    float *hidden;
    int *prompt,*history;
    int token,cached,history_end,system_end;
    int greedy_length,greedy_first,greedy_stop,replay;
    float *prompt_scores;
    int scored_length;
    CfLookup lookup;
    int cost[5];
    unsigned seed;
    Sampling sampling;
} FlashSession;

int flash_run(const char *path,const char *user,int limit,int context,int think,long budget,int device,
              const char *image,const char *projector,const Sampling *defaults,const char *adapter);
float *flash_image(FlashEngine *e,const char *path,const char *projector,long budget);
int fs_load(FlashEngine *e,const char *path,int cap,int device,long budget,int workers);
int fs_adapter(FlashEngine *e,const char *path);
void fs_unload(FlashEngine *e);
int fs_allocate(FlashSession *q,FlashEngine *e,int cap,FlashSession *peer);
void fs_free(FlashSession *q);
// Tokenize after standard tool/schema rewriting for both HTTP and training.
int fs_input(FlashSession *q,Json *j,int chat,int think,int cap);
int fs_begin(FlashSession *q,int n,const Sampling *sampling,int client);
// Score rows known to the teacher. With prompt>0 the first row is the
// last prompt position. Otherwise inputs starts with the previous label.
int fs_features(FlashSession *q,int prompt,const int *inputs,int rows,float *hidden,float *logits);
int fs_next(FlashSession *q,int remaining);
int fs_bind(FlashSession *q);
void flash_reply(int client,FlashSession *q,char *body,int chat,int think,const Sampling *defaults,char **answer);
#endif
