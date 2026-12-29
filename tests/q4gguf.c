// Exercise GGUF row kernels with nonzero scales, minima and high bits.
#include "../src/kernels/ggml.h"
#include "../src/kernels/ggdot.h"
#include <math.h>
#include <stdio.h>

static int check(int type,int width) {
    unsigned char data[8704];
    float x[8192],row[8192];
    int block=type==GG_Q8_0 ? 32 : 256;
    int stride=gg_row_bytes(type,block);
    for (int i=0;i<width;i++) x[i]=((i*73+9)%137-68)/71.f;
    for (int i=0;i<width/block;i++) {
        unsigned char *p=data+i*stride;
        for (int j=0;j<stride;j++) p[j]=i*61+j*113+27;
        p[1]=0x20+i%8;
        if (type!=GG_Q8_0) p[3]=0x2a-i%5;
    }
    if (gg_unpack(data,type,row,width)) return 1;
    double ref=0;
    for (int i=0;i<width;i++) ref+=(double)x[i]*row[i];
    float dot;
    int neon=gg_neon_q4_dot(data,type,x,width,&dot);
#if defined(__aarch64__) || defined(__arm64__)
    if (!neon) return 1;
#endif
    if (!neon) dot=gg_dot(data,type,x,width);
    if (!isfinite(dot) || fabs(dot-ref)>0.0001*(1+fabs(ref))) {
        fprintf(stderr,"type=%d cols=%d dot=%g reference=%g\n",type,width,dot,ref);
        return 1;
    }
    return 0;
}

int main(void) {
    int types[]={GG_Q4_K,GG_Q5_K,GG_Q8_0};
    for (int i=0;i<3;i++) for (int n=256;n<=8192;n*=2)
        if (check(types[i],n)) return 1;
    puts("Qwen4 GGUF row kernels passed");
    return 0;
}
