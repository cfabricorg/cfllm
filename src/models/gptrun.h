#ifndef CFLLM_GPTRUN_H
#define CFLLM_GPTRUN_H
#include "../sampling.h"
// One local worker owns the KV prefix and optional learned continuations.
struct CfMemory;
void gpt_learn_begin(struct CfMemory *memory);
void gpt_learn_finish(void);
int gpt_start(const char *path,int device,int context,int rows);
int gpt_begin(const char *input,int chat,int limit,const Sampling *sampling);
int gpt_next(const char **piece);
int gpt_cached(void);
void gpt_finish(void);
void gpt_end(void);
int gpt_run(const char *prompt,int limit,const Sampling *sampling);
#endif
