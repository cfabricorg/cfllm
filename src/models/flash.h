#ifndef CFLLM_FLASH_H
#define CFLLM_FLASH_H
#include "gguf.h"

enum { FLASH_GLM, FLASH_V, FLASH_REKA, FLASH_SKY, FLASH_Q3, FLASH_VL,
       FLASH_MOE, FLASH_HYBRID, FLASH_LLAMA3, FLASH_GEMMA3, FLASH_BITNET, FLASH_FALCON };
// Gemma 3 4B includes 64 additional rows in its tied embedding and head.
enum { FLASH_MAX_VOCAB=262208 };
// The BitNet fork reuses GGML type 36 (otherwise TQ1_0). The layout
// is only meaningful for an identified BitNet or Falcon-E directory.
enum { FLASH_I2_S=36 };
typedef struct {
    const char *arch,*name,*pre;
    int family,layers,width,ff,heads,kv,head,rot,vocab,eos;
    float base,eps;
    int tensors;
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
    FlashMatrix attn_sub,ffn_sub;
    FlashMatrix conv,dt,decay,beta,alpha,z;
} FlashLayer;
typedef struct {
    const FlashShape *shape;
    FlashShape dense;
    GgufInfo info;
    long size;
    void *map;
    int context,hist[42];
    FlashMatrix embed,final,out;
    FlashLayer layer[96];
    FlashMatrix freqs;
    long scores,types;
    int window,period,expert_ff;
    int chatml,think_tags,chat_bos;
    const char *chat;
    float local_base,rope_scale;
    double yarn_gain,yarn_freq[64];
} Flash;
// GLM-4.6V native grid. Patch groups contain four contiguous patches.
enum { FV_SIDE=336, FV_PATCHES=576, FV_TOKENS=144, FV_WIDTH=4096 };
typedef struct {
    const void *norm,*qkv,*out,*ffn,*up,*gate,*down;
} VisionLayer;
typedef struct {
    Flash file;
    float mean[3],std[3];
    const void *patch,*temporal,*bias,*norm,*positions,*post;
    const void *merge,*offset,*fc,*scale,*shift,*up,*gate,*down;
    VisionLayer layer[24];
} FlashVision;
int flash_vision_open(FlashVision *v,const char *path);
int flash_candidate(const GgufInfo *info);
int flash_diffusion_open(Flash *m,const char *path);
int flash_open(Flash *m,const char *path);
void flash_close(Flash *m);
long flash_cache(const FlashShape *s,int context);
int flash_inspect(const char *path,int context);
#endif
