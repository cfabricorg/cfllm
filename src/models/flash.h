#ifndef CFLLM_FLASH_H
#define CFLLM_FLASH_H
#include "gguf.h"

enum { FLASH_GLM, FLASH_V, FLASH_REKA, FLASH_SKY, FLASH_Q3, FLASH_VL,
       FLASH_MOE, FLASH_HYBRID };
typedef struct {
    const char *arch,*name,*pre;
    int family,layers,width,ff,heads,kv,head,rot,vocab,eos;
    float base,eps;
} FlashShape;

// A matrix has slices contiguous in the third dimension. All strides are
// bytes. Vectors are FP32. Every pointer expires at flash_close.
typedef struct {
    const unsigned char *data;
    int type,cols,rows,slices,stride;
} FlashMatrix;
typedef struct {
    FlashMatrix norm,q,k,v,o,qn,kn,qb,kb,vb,qa,ka;
    FlashMatrix ffn,gate,up,down,router,bias,eg,eu,ed,post,postff;
    FlashMatrix conv,dt,decay,beta,alpha,z;
} FlashLayer;
typedef struct {
    const FlashShape *shape;
    GgufInfo info;
    long size;
    void *map;
    int context,hist[31];
    FlashMatrix embed,final,out;
    FlashLayer layer[64];
} Flash;
int flash_candidate(const GgufInfo *info);
int flash_open(Flash *m,const char *path);
void flash_close(Flash *m);
long flash_cache(const FlashShape *s,int context);
int flash_inspect(const char *path,int context);
#endif
