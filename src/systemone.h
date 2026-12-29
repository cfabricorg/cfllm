#ifndef CFLLM_SYSTEMONE_H
#define CFLLM_SYSTEMONE_H
#include "json.h"
// Validate a routed request and the corresponding upstream decision.
int systemone_valid(const Json *j);
int systemone_answers(const Json *request,const Json *response);
// A NULL body requests discovery. Otherwise show selects model metadata.
void systemone_gemma(int client,const char *body,int length,int show);
#endif
