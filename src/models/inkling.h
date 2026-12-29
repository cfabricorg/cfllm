#ifndef CFLLM_INKLING_H
#define CFLLM_INKLING_H
#include <stdint.h>
#include "../sampling.h"
enum { INK_D=2304, INK_F=1152, INK_V=200058 };
// In a local layer a rejected second write must not overwrite the
// oldest visible key of the first row. Global layers never wrap.
static inline int ink_slots(int layer,int context,int paired) {
    return layer%6==5 || context<=1024 ? context : 1024+paired;
}
static inline int ink_first(int layer,int slots,int pos) {
    int window=layer%6==5 || slots<1024 ? slots : 1024;
    return pos<window ? 0 : pos+1-window;
}
// A resumed local query needs 1023 earlier rows and its own new KV.
// Return only the first overwrite of a row visible to that query.
static inline int ink_preserve_slot(int slots,int prefix,int pos) {
    int old=pos-slots;
    if (old<0 || old>=prefix || old<ink_first(0,slots,prefix)) return -1;
    return pos%slots;
}
typedef struct {
    uint32_t mix, mlp_mix, norm[3], q,k,v,gate,rel,sink,out, qclip,rclip,bias;
    uint32_t conv[4], taps[2], mlp_norm, router, correction;
    uint32_t controller[4][3];
} InkLayer;
typedef struct {
    const unsigned char *body,*device;
    int gate,down,split;
} InkExpert;
typedef struct {
    const unsigned char *base,*trunk;
    InkExpert experts[24][128];
} InkPack;
int ink_open(InkPack *pack,const char *path);
void ink_unpack(float *dst,const unsigned char *p,int bits,int count);
void ink_sf4(float *dst,const unsigned char *p,const unsigned char *scales,float outer,int count);
void ink_indexed(unsigned char *dst,const unsigned char *p,int bits,int count,float outer);
float ink_half(unsigned h);
#define INK_BYTES 14348316672L
#define INK_NAME "inkling-2-mini-sq-15-abliterated"
int ink_listen(int port,int context);
int ink_begin(const char *text,int chat);
int ink_cached(void);
int ink_next(const char **piece,int *marker,const Sampling *sampling,int remaining);
typedef struct {
    int device,port,context,limit,threads,raw,inspect;
    const char *tokenizer;
    struct Console *console;
    const int *probe_ids;
    int probe_count,*probe_prompt;
} InkOptions;
int ink_run(const char *path,const char *prompt,const InkOptions *options);
int ink_main(int argc,char **argv);
#endif
