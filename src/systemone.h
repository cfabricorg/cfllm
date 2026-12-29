#ifndef CFLLM_SYSTEMONE_H
#define CFLLM_SYSTEMONE_H
#include "json.h"
// Validate a routed request and the corresponding upstream decision.
int systemone_valid(const Json *j);
int systemone_answers(const Json *request,const Json *response);
// Chat-only upstreams may expose a truncated next-token distribution.
// If it omits candidates, ask for a complete set of ratings instead.
// A NULL result with an advanced index needs the next question. A NULL
// result with unchanged index indicates a failed or incomplete response.
enum { DECISION_LOGPROBS, DECISION_SCHEMA, DECISION_TEXT };
enum { DECISION_QUESTIONS=64, DECISION_OPTIONS=26 };
typedef struct {
    int index,input,output,missing;
    double scores[DECISION_QUESTIONS][DECISION_OPTIONS];
} DecisionChat;
char *systemone_chat_request(const Json *j,const char *model,int mode,int index);
char *systemone_chat_result(const Json *j,const char *model,int mode,const char *response,DecisionChat *state);
// A scorer returns prompt tokens, -1 for context, -2 for inference
// errors or -3 for a vocabulary that cannot encode every candidate.
typedef struct {
    const char *name,*alias,*format;
    void *context;
    int (*score)(void *context,const char *prompt,int count,float *logits);
    void (*finish)(void);
} DecisionBackend;
// A NULL body requests discovery. Otherwise show selects model metadata.
void systemone_reply(int client,const char *body,int length,int show,const DecisionBackend *backend);
#endif
