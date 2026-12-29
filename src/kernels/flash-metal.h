#ifndef CFLLM_FLASH_METAL_H
#define CFLLM_FLASH_METAL_H
#include "linear.h"
#include "../models/flash.h"

// One mapped Qwen3.5 checkpoint per process. Workers own separate scratch.
typedef struct {
    Linear project;
    int (*qkv)(const FlashLayer *,const float *,float *,float *,float *,int);
    int (*feed)(const FlashLayer *,const float *,float *,int);
    int (*recurrent)(const FlashLayer *,const float *,float *,const float *,float **,int,int,void *);
    void *(*workspace)(long,void **);
    void (*release)(void *);
    void (*close)(void);
} FlashMetal;
const FlashMetal *flash_metal_open_v2(const Flash *model);
#endif
