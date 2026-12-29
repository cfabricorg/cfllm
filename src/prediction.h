#ifndef CFLLM_PREDICTION_H
#define CFLLM_PREDICTION_H
#include "speculative.h"
#include "json.h"

// Read an optional chat prediction as plain text in the target tokenizer.
// Never splice it into the prompt, apply a template or accept control IDs.
typedef int (*CfEncodeDraft)(const void *tok,const char *text,int *ids,int cap);
void cf_predict_text(CfCopyDraft *d,int prompt,const Json *parsed,const char *raw,
                     CfEncodeDraft encode,const void *tok,int trace);
#endif
