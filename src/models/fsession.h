#ifndef CFLLM_FSESSION_H
#define CFLLM_FSESSION_H
#include "fdecode.h"
#include "ftoken.h"
#include "../sampling.h"

typedef struct {
    Flash model;
    FlashTokens *tokens;
    int cap,cuda,workers;
    long estimate;
} FlashEngine;

typedef struct {
    FlashState state;
    FlashEngine *engine;
    int *prompt,*history;
    int token,cached;
    unsigned seed;
    Sampling sampling;
    float *scores;
} FlashSession;

int flash_run(const char *path,const char *user,int limit,int context,int think,long budget,int cuda,
              const char *image,const char *projector,const Sampling *defaults);
float *flash_image(FlashEngine *e,const char *path,const char *projector,long budget);
int fs_load(FlashEngine *e,const char *path,int cap,int cuda,long budget,int workers);
void fs_unload(FlashEngine *e);
int fs_allocate(FlashSession *q,FlashEngine *e,int cap,FlashSession *peer);
void fs_free(FlashSession *q);
int fs_begin(FlashSession *q,int n,const Sampling *sampling,int client);
int fs_next(FlashSession *q);
int fs_bind(FlashSession *q);
void flash_reply(int client,FlashSession *q,char *body,int chat,int think,const Sampling *defaults);
#endif
