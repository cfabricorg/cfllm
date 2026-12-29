#ifndef CFLLM_FTOKEN_H
#define CFLLM_FTOKEN_H
#include "flash.h"
typedef struct FlashTokens FlashTokens;
FlashTokens *ft_open(const Flash *m);
void ft_close(FlashTokens *t);
typedef struct { const char *role,*body; } FlashMessage;
int ft_messages(FlashTokens *t,const FlashMessage *messages,int count,int think,int *ids,int cap);
int ft_chat(FlashTokens *t,const FlashMessage *messages,int count,int think,int *ids,int cap,int *history,int *prefix);
int ft_continuation(FlashTokens *t,const char *s,int *ids,int cap);
int ft_raw(FlashTokens *t,const char *prompt,int *ids,int cap);
int ft_think(const FlashTokens *t,int id);
int ft_prompt(FlashTokens *t,const char *user,int think,int *ids,int cap);
int ft_reply_end(const FlashTokens *t);
int ft_stop(const FlashTokens *t,int id);
const char *ft_piece(const FlashTokens *t,int id);
typedef struct { char text[520],held[5]; int stop; } FlashTurn;
const char *ft_reka_turn(FlashTurn *turn,const char *piece);
#endif
