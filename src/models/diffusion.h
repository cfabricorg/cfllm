#ifndef CFLLM_DIFFUSION_H
#define CFLLM_DIFFUSION_H
#include "ftoken.h"
#include "safetensors.h"
#include "../train/fhead.h"

enum { DIFF_CONTEXT=2048, DIFF_TILE=256, DIFF_QVOCAB=151936, DIFF_QMASK=151669 };
typedef struct TinyDenoiser TinyDenoiser;
typedef struct DiffCuda DiffCuda;
typedef struct {
    int length,steps,block,seed,raw;
    float temperature,threshold;
} DiffOptions;
typedef struct {
    int id,position;
    float confidence;
} DiffChoice;
// Token identity for complete KV blocks owned by one terminal conversation.
typedef struct {
    int ids[DIFF_CONTEXT],valid,used;
} DiffHistory;
typedef struct Diffusion {
    Flash model;
    FlashTokens *tokens;
    TensorFile file;
    TinyDenoiser *tiny;
    DiffCuda *gpu;
    DiffHistory *history;
    FlashHead *adapter;
    DiffOptions options;
    int mask,vocab,dim,context,blocked,causal;
    float *work,*kv,*hidden,*logits;
    int ids[DIFF_CONTEXT],positions[DIFF_TILE];
    DiffChoice choices[DIFF_TILE];
    double first;
    int generated,passes,client;
    long device_bytes;
} Diffusion;

static inline unsigned diff_random(unsigned *seed) {
    *seed=*seed*1664525u+1013904223u;
    return *seed;
}
static inline float diff_uniform(unsigned *seed) {
    return (diff_random(seed)>>8)*(1.f/16777216);
}

int tiny_open(Diffusion *d);
void tiny_close(TinyDenoiser *m);
void tiny_predict(TinyDenoiser *m,const int *ids,int n,float t,float *hidden);
int tiny_train(const char *text,const char *output,int width,int layers,int length,
               int steps,int batch,unsigned seed,float lr,const char *eval);
void diff_project(const FlashMatrix *w,const float *x,float *y,int n);
int diff_qwen_open(Diffusion *d,const char *path,int cuda);
int diff_qwen_forward(Diffusion *d,int pos,int n,int count);
int diff_cuda_open(Diffusion *d,int cuda);
void diff_cuda_close(DiffCuda *g);
int diff_cuda_forward(Diffusion *d,int pos,int n,int count,int greedy,int frozen);
int diff_ascii(int byte);
int diff_encode(Diffusion *d,const char *text,int *ids,int cap);
int diff_turn(Diffusion *d,const char *role,const char *body,int n);
int diff_score(Diffusion *d,int pos,int n,int count,float time,int greedy);
int diff_tune(Diffusion *d,const char *data,const char *output,int epochs);
typedef int (*DiffEmit)(void *,const char *);
int diff_generate(Diffusion *d,DiffOptions opt,int prefix,int suffix,DiffEmit emit,void *arg);
int diff_listen(Diffusion *d,int port);
void diff_reply(int client,Diffusion *d,char *body,int chat,char **answer);
int diffusion_command(int argc,char **argv);
#endif
