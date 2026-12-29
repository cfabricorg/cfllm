#ifndef CFLLM_LOCAL_H
#define CFLLM_LOCAL_H
#include "models/stories.h"
enum { LOCAL_STORY, LOCAL_QWEN, LOCAL_GPT, LOCAL_GEMMA4, LOCAL_QWEN3, LOCAL_INK, LOCAL_FLASH };
typedef struct {
    Sampling sampling;
    char *prompt;
    int limit, stream, model, usage;
} Request;
typedef struct {
    int model,client;
    void *worker;
    int (*metal)(const char *,struct Guide *);
} LocalScorer;
struct FlashSession;
int local_learn(int model,struct FlashSession *flash,int online,const char *examples);
int local_decision(void *context,const char *prompt,int choices,float *logits);
int parse_ink(char *json,int chat,Request *req);
void ink_reply(int client,char *json,int chat,int context,const Sampling *defaults);
int parse_local(char *json, int chat, Request *req);
const char *local_name(int model);
int send_all(int fd, const char *data, int n);
void fail(int fd, int code, const char *message);
void local_reply(int client, Story *state, char *json, int chat, const Sampling *defaults, int model);
#endif
