#ifndef CFLLM_GGUF_H
#define CFLLM_GGUF_H
#include <stdio.h>

enum { GGUF_MAX_STRING=16777216, GGUF_MAX_ARRAY=16000000 };

typedef struct {
    char arch[128];
    unsigned version, alignment;
    long tensors, keys, tokens, vocab, merges, pairs;
} GgufInfo;

typedef struct {
    char name[256];
    unsigned rank, type;
    long dim[4], offset;
} GgufTensor;

// Optional model-specific metadata check. Return 0 to skip the value,
// 1 after consuming it, or -1 on error.
typedef int (*GgufCheck)(FILE *,const char *,unsigned,void *);
int gguf_header(FILE *f,GgufInfo *info,GgufCheck check,void *arg);
int gguf_tensor(FILE *f,unsigned alignment,GgufTensor *t);
long gguf_bytes(const GgufTensor *t);
int gguf_string(FILE *f,char *s,long capacity);
int gguf_probe(const char *path,GgufInfo *info,int directory);
// Quiet directory probe for the offline model inventory.
int gguf_describe(const char *path,GgufInfo *info,char name[256]);
int gguf_magic(const char *path);
int gguf_quantize(const char *path,const char *dest,const char *format);
#endif
