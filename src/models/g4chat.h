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
    Json j;
    char *body;
    const G4Tokenizer *tokenizer;
    G4Function tools[G4_TOOLS], *named;
    char *history[G4_HISTORY];
    int count,used,none,required,parallel;
    int ids[G4_CONTEXT],n,forced;
} G4Chat;

// Initialize to zero and free after each request, including rejected prompts.
int g4_chat_prompt(G4Chat *c,const G4Tokenizer *t,const char *body);
void g4_chat_free(G4Chat *c);
// CLI arguments are objects. HTTP arguments are JSON strings, with indices for SSE.
char *g4_message(G4Chat *c,const int *tokens,int n,int http,int stream,int *calls);
#endif
