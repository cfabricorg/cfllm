#ifndef CFLLM_G4CHAT_H
#define CFLLM_G4CHAT_H
#include "gemma4.h"
#include "../guide.h"
#include "json.h"

enum { G4_TOOLS=32, G4_HISTORY=128 };
typedef struct {
    char *name;
    Guide *args;
    size_t fn;
} G4Function;

typedef struct {
    Sampling sampling;
    Json j;
    char *body,*scratch;
    const G4Tokenizer *tokenizer;
    G4Function tools[G4_TOOLS], *named;
    char *history[G4_HISTORY];
    int count,used,none,required,parallel;
    int *ids,*call,cap,n,cached,verified,length,calls,serial,channel;
} G4Chat;

// Initialize to zero and free after each request, including rejected prompts.
int g4_chat_prompt(G4Chat *c,const G4Tokenizer *t,const char *body);
// Render the prefix and assistant label of one validated training turn.
// label indexes messages, including any leading system message.
int g4_chat_example(G4Chat *c,const G4Tokenizer *t,const char *body,int label,int *start);
void g4_chat_free(G4Chat *c);
// Feed model token IDs. Returns 0 for text, 1 for a control or tool token (and an
// owned JSON call on completion), or -1 on invalid output. Never execute it.
int g4_chat_token(G4Chat *c,int token,int http,int stream,char **call);
int g4_chat_complete(const G4Chat *c);
int g4_begin_chat(G4Chat *c,const char *body,int limit);
int g4_next_id(void);
int g4_learn_finish(void);
#endif
