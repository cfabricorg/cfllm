#ifndef CFLLM_FDECODE_H
#define CFLLM_FDECODE_H
#include "flash.h"

// One request owns its scratch, cache and stream. All row lengths and
// slice counts have been checked against the shape table before entry.
typedef struct {
    float x[6144],h[6144],out[6144],q[16384],k[2048],v[2048];
    float tmp[12288],a[12288],heads[8192];
    float gate[27648],up[27648],experts[16384],scores[128],prob[8];
    int ids[8];
    float logits[248320];
    unsigned short cache[];
} FlashWork;
typedef struct {
    const Flash *model;
    FlashWork *w;
    int pos,cap;
    const float *image;
    int image_start;
    float angle[256];
    float *angles,*partial;
    int parts;
    struct FlashGpu *gpu;
} FlashState;
int flash_step(FlashState *s,int token,int *best);
int flash_run(const char *path,const char *user,int limit,int context,int think,long budget,int cuda,
              const char *image,const char *projector);
void flash_route(float *scores,const float *bias,int *ids,float *prob,int n,int count);
#endif
