#ifndef CFLLM_TRAIN_CHAT_H
#define CFLLM_TRAIN_CHAT_H
#include "json.h"

enum { TrainSystem, TrainUser, TrainAssistant, TrainTool };
typedef struct {
    int role;
    size_t index,fn;
    char *content,*id;
} TrainMessage;

// String storage belongs to the chat. JSON token indices borrow the input line.
typedef struct {
    Json j;
    TrainMessage *items;
    int count,turns,calls,results;
    size_t tool;
    char *name;
} TrainChat;

int chat_prompt(TrainChat *chat,const char *line);
int train_chat(TrainChat *chat,const char *line);
void train_chat_free(TrainChat *chat);
int distill_chat(int argc,char **argv);
int split_training(int argc,char **argv);
int merge_training(int argc,char **argv);
#endif
