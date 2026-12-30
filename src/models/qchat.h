#ifndef CFLLM_QCHAT_H
#define CFLLM_QCHAT_H
#include "qtoken.h"
#include "json.h"

typedef struct {
    Json json;
    size_t tools;
    int thinking, prefix, json_calls, serial;
    // End of the optional first user role marker, before any user text.
    int user_start;
} QChat;

// Borrows body through response generation. Release chat.json with json_free.
const char *q_chat(QChat *chat,QTokens *tokens,const char *body);
// Render a supervised turn up to the end of the selected assistant
// message. The label starts immediately after the generation prefix.
int q_chat_example(QTokens *tokens,const char *body,int turn,int *start);
// Translate one complete generated function body to an OpenAI tool call.
char *q_tool_call(QChat *chat,char *body,long id,int index,int stream);
#endif
