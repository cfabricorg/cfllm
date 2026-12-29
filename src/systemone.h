#ifndef CFLLM_SYSTEMONE_H
#define CFLLM_SYSTEMONE_H
#include "json.h"
// Validate a routed request and the corresponding upstream decision.
int systemone_valid(const Json *j);
int systemone_answers(const Json *request,const Json *response);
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
