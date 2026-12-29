#ifndef CFLLM_OUTPUT_H
#define CFLLM_OUTPUT_H
#include <stdio.h>
extern int cli_json;
// Generated tokens can end in a partial UTF-8 sequence. Preserve valid
// characters and replace incomplete bytes so stdout remains valid JSON.
void quote_output(FILE *out,const char *s,size_t n);
#endif
