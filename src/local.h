#ifndef CFLLM_LOCAL_H
#define CFLLM_LOCAL_H
#include "models/stories.h"
enum { LOCAL_STORY, LOCAL_QWEN, LOCAL_GPT, LOCAL_GEMMA4, LOCAL_QWEN3, LOCAL_INK, LOCAL_FLASH, LOCAL_STRATA, LOCAL_DIFFUSION };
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
typedef struct Console {
    const char *system,*initial;
    int interactive,model,limit,context,thinking;
    Sampling sampling;
    Story *story;
    struct FlashSession *flash;
    struct Diffusion *diffusion;
    int (*metal)(const char *,int,char **);
    int (*prepare_next)(void);
    int (*keep_warm)(int);
    int idle;
} Console;
int console_chat(const Console *c);
int local_learn(int model,struct FlashSession *flash,int online,const char *examples);
int local_decision(void *context,const char *prompt,int choices,float *logits);
int parse_ink(char *json,int chat,Request *req);
void ink_reply(int client,char *json,int chat,int context,const Sampling *defaults,char **answer);
int parse_local(char *json, int chat, Request *req);
const char *local_name(int model);
int send_all(int fd, const char *data, int n);
void fail(int fd, int code, const char *message);
void local_reply(int client, Story *state, char *json, int chat, const Sampling *defaults, int model,char **answer);
#endif
