#ifndef CFLLM_TRAIN_QWEN3_H
#define CFLLM_TRAIN_QWEN3_H
#include "../models/qchat.h"
#include "chat.h"
typedef int (*Q3Turn)(void *ctx,const QTokens *t,int start,long line,int turn);
int q3_tokenizer(const char *dir);
int q3_prompt(QTokens *t,TrainChat *chat,const char *line);
int q3_history(QTokens *t,QChat *chat,const char *json);
int q3_user(QTokens *t,const char *user);
int q3_dataset(const char *path,Q3Turn emit,void *ctx);
int q3_seed_dataset(const char *path,Q3Turn emit,void *ctx);
int prepare_qwen3(int argc,char **argv);
#endif
