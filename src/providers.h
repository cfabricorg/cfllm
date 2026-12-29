#ifndef CFLLM_PROVIDERS_H
#define CFLLM_PROVIDERS_H
#include "config.h"
#include "json.h"
int providers_init(void);
int provider_arguments(FILE *out,Json *j,size_t token);
char *provider_local(int port,const char *body,int raw);
void provider_decision(int client,int port,int timeout,const char *body,int length);
void providers_list(int client,const Config *cfg,int metrics);
void providers_request(int client,const Config *cfg,const char *body,int length,int decision);
#endif
