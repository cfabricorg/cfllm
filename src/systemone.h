#ifndef CFLLM_SYSTEMONE_H
#define CFLLM_SYSTEMONE_H
// A NULL body requests discovery. Otherwise show selects model metadata.
void systemone_gemma(int client,const char *body,int length,int show);
#endif
