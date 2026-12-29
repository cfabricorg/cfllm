#ifndef CFLLM_FCUDA_H
#define CFLLM_FCUDA_H
#include "../models/fdecode.h"

enum { FPROJECT,FBINARY,FQUANT,FTERNARY,FQ4,FQ5,FQ6,FBQ8,FDUAL,FGLU,FNORM,FROPE,FSTORE,FATTEND,FMLA,FMLAPAIR,FMERGE,FVEC,FROUTE,FPEAKS,FSQ4,FSQ5,FSQ6,FQ8,FCONV,FDELTA,
       VLINEAR,VPATCH,VATTEND,VGRID,VPOST,FKERNELS };
typedef unsigned long FAddr;
static inline int fg_window(const FlashShape *p) {
    return p && p->family==FLASH_GLM ? 8 : 32;
}
// A change of attention kernel needs its own CUDA graph. The position
// argument counts visible keys, including the current position.
static inline int fg_schedule(const FlashShape *p,int visible) {
    if (p && p->family==FLASH_GLM && visible>512) return 2;
    return visible>fg_window(p);
}
int fg_vision(const FlashVision *v,const float *pixels,const float *angles,float *out);
int fg_needs_staging(long weights,long work,int workers);
int fg_open(FlashState *s,long bytes,FlashState *peer);
void fg_snapshots(FlashState *s,long bytes);
int fg_bind(void);
float *fg_scores(FlashState *s);
int fg_read_hidden(FlashState *s,const float *src,float *out,int n);
void fg_close(FlashState *s);
FAddr fg_weight(FlashState *s,const void *ptr);
void fg_launch(FlashState *s,int op,int blocks,int threads,const FAddr *args,int bytes);
void fg_begin(FlashState *s,const float *x);
int fg_drain(FlashState *s);
int fg_prefix(FlashState *s,unsigned short *kv,int cap,int n,long stride,int restore);
int fg_finish(FlashState *s,int *best);
static inline FAddr fg_float(float x) {
    union { float f; unsigned u; } v;
    v.f=x;
    return v.u;
}
#endif
