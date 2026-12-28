#ifndef CFLLM_GPTRUN_H
#define CFLLM_GPTRUN_H
#include "../sampling.h"
// One local worker. A request replaces the previous sequence.
int gpt_start(const char *path,int device,int context,int rows);
int gpt_begin(const char *input,int chat,int limit,const Sampling *sampling);
int gpt_next(const char **piece);
void gpt_end(void);
int gpt_run(const char *prompt,int limit,const Sampling *sampling);
#endif
