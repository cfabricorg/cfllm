#ifndef CFLLM_FLASH_METAL_H
#define CFLLM_FLASH_METAL_H
#include "linear.h"
#include "../models/flash.h"

typedef struct {
    int commands,dispatches,waits,view_locks,timestamps;
    double commit_s,wait_s,gpu_s,gap_s,last_end,view_s;
} FlashMetalStats;

typedef struct {
    const float *history;
    float *next[8];
} FlashMetalState;

// One mapped Qwen3.5 checkpoint per process. Workers own separate scratch.
typedef struct {
    Linear project;
    int (*qkv)(const FlashLayer *,const float *,float *,float *,float *,int);
    int (*feed)(const FlashLayer *,const float *,float *,int);
    int (*recurrent)(const FlashLayer *,const float *,float *,const float *,float **,int,int,void *);
    int (*group)(const FlashLayer *,const FlashLayer *,const FlashMetalState *,
                 float *,float *,float *,float *,const float *,int,int,void *);
    void *(*workspace)(long,void **);
    void (*release)(void *);
    void (*close)(void);
    // Optional per-thread counters. NULL detaches the current sample.
    void (*profile)(FlashMetalStats *);
} FlashMetal;
const FlashMetal *flash_metal_open_v4(const Flash *model);
#endif
