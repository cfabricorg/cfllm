#ifndef CFLLM_FHEAD_H
#define CFLLM_FHEAD_H
#include "head.h"
#include "../models/flash.h"

// Inference and training share one rank-eight output projection. The
// on-disk state also contains AdamW's first and second moments for resume.
typedef struct FlashHead {
    char format[8];
    int rows,cols,rank,reserved;
    HeadId base,data,epochs,steps,checksum;
    float values[];
} FlashHead;
enum { FHEAD_MAX_EPOCHS=10000 };
FlashHead *fhead_create(const Flash *model);
FlashHead *fhead_read(const char *path,const Flash *model);
int fhead_write(const char *path,FlashHead *h);
void fhead_add(const FlashHead *h,const float *hidden,float *logits);
#endif
