#ifndef CFLLM_Q3TUNE_H
#define CFLLM_Q3TUNE_H
#include "../models/qwen3.h"
typedef struct Q3Adapter Q3Adapter;
Q3Adapter *q3_adapter(const char *path,const Q3Model *m,const char *dir);
int q3_apply(const Q3Adapter *a,const float *hidden,float *scores);
int q3_eval(int argc,char **argv);
int q3_tune(int argc,char **argv);
#endif
