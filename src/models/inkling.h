#ifndef CFLLM_INKLING_H
#define CFLLM_INKLING_H
#include <stdint.h>
enum { INK_D=2304, INK_F=1152, INK_V=200058 };
typedef struct {
    uint32_t mix, mlp_mix, norm[3], q,k,v,gate,rel,sink,out, qclip,rclip,bias;
    uint32_t conv[4], taps[2], mlp_norm, router, correction;
    uint32_t controller[4][3];
} InkLayer;
typedef struct {
    const unsigned char *body;
    int gate,down,split;
} InkExpert;
typedef struct {
    const unsigned char *base,*trunk;
    InkExpert experts[24][128];
} InkPack;
int ink_open(InkPack *pack,const char *path);
void ink_unpack(float *dst,const unsigned char *p,int bits,int count);
void ink_sf4(float *dst,const unsigned char *p,const unsigned char *scales,float outer,int count);
float ink_half(unsigned h);
int ink_main(int argc,char **argv);
#endif
