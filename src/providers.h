#ifndef CFLLM_PROVIDERS_H
#define CFLLM_PROVIDERS_H
#include "config.h"
int providers_init(void);
char *provider_completion(int port,const char *body);
void providers_list(int client,const Config *cfg,int metrics);
void providers_chat(int client,const Config *cfg,const char *body,int length);
#endif
