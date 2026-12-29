#ifndef CFLLM_TRAIN_CHAT_H
#define CFLLM_TRAIN_CHAT_H
#include "json.h"

enum { TrainSystem, TrainUser, TrainAssistant, TrainTool };
typedef struct {
    char *name;
    size_t declaration,props;
} TrainFunction;

typedef struct {
    int role;
    const TrainFunction *definition;
    size_t index,fn;
    char *content,*id;
} TrainMessage;

// String storage belongs to the chat. JSON token indices borrow the input line.
typedef struct {
    Json j;
    TrainMessage *items;
    int count,turns,calls,results;
    size_t tools;
    TrainFunction *functions;
    int nfunctions;
} TrainChat;

// Value-token indices in declaration order, 0 to keep the original
// order, or -1 on allocation failure.
enum { TrainFields=32 };
int train_argument_order(Json *j,size_t args,size_t props,size_t *fields);
int chat_prompt(TrainChat *chat,const char *line);
const TrainFunction *train_function(const TrainChat *chat,const char *name);
int train_chat(TrainChat *chat,const char *line);
void train_chat_free(TrainChat *chat);
// The callback borrows the parsed training row and assistant index.
typedef int (*TrainExample)(void *ctx,TrainChat *row,int turn);
int train_examples(const char *path,TrainExample emit,void *ctx);
int distill_chat(int argc,char **argv);
int split_training(int argc,char **argv);
int merge_training(int argc,char **argv);
#endif
