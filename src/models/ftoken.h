#ifndef CFLLM_FTOKEN_H
#define CFLLM_FTOKEN_H
#include "flash.h"
typedef struct FlashTokens FlashTokens;
FlashTokens *ft_open(const Flash *m);
void ft_close(FlashTokens *t);
int ft_prompt(FlashTokens *t,const char *user,int think,int *ids,int cap);
int ft_stop(const FlashTokens *t,int id);
const char *ft_piece(const FlashTokens *t,int id);
#endif
