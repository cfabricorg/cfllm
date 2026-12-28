#ifndef CFLLM_LOCAL_H
#define CFLLM_LOCAL_H
#include "models/stories.h"
typedef struct {
    Sampling sampling;
    char *prompt;
    int limit, stream, qwen, usage;
} Request;
int parse_ink(char *json,int chat,Request *req);
void ink_reply(int client,char *json,int chat,int context);
int parse_local(char *json, int chat, Request *req);
int send_all(int fd, const char *data, int n);
void fail(int fd, int code, const char *message);
void local_reply(int client, Story *state, char *json, int chat, const Sampling *defaults);
#endif
