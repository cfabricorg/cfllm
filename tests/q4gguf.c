// Exercise GGUF row kernels with nonzero scales, minima and high bits.
#include "../src/kernels/ggml.h"
#include "../src/kernels/ggdot.h"
#include "../src/kernels/qwen4.h"
#include <math.h>
#include <stdio.h>

static int q3_block(void) {
    unsigned char data[110]={0};
    float row[256];
    int scales[]={-32,-31,-30,-29,-12,-11,-10,-9,8,9,10,11,28,29,30,31};
    int values[]={-4,1,-2,3,-1,2,-3,0};
    for (int i=0;i<32;i++) {
        data[i]=0xaa;
        data[32+i]=0xe4;
        data[64+i]=0x1b;
    }
    for (int i=0;i<8;i++) data[96+i]=0x80+17*i;
    for (int i=104;i<108;i++) data[i]=0xe4;
    data[109]=0x38; // FP16 0.5
    if (gg_row_bytes(GG_Q3_K,256)!=110 || gg_row_bytes(GG_Q3_K,255)) return 1;
    if (gg_unpack(data,GG_Q3_K,row,256)) return 1;
    for (int i=0;i<256;i++)
        if (row[i]!=0.5f*scales[i/16]*values[i/32]) return 1;
    return 0;
}

static int check(int type,int width) {
    unsigned char data[8704];
    float x[8192],row[8192];
    int block=type==GG_Q8_0 ? 32 : 256;
    int stride=gg_row_bytes(type,block);
    for (int i=0;i<width;i++) x[i]=((i*73+9)%137-68)/71.f;
    for (int i=0;i<width/block;i++) {
        unsigned char *p=data+i*stride;
        for (int j=0;j<stride;j++) p[j]=i*61+j*113+27;
        if (type==GG_Q3_K) p[109]=0x10;
        if (type==GG_Q6_K) p[209]=0x08+i%4;
        p[1]=0x20+i%8;
        if (type!=GG_Q8_0) p[3]=0x2a-i%5;
    }
    if (gg_unpack(data,type,row,width)) return 1;
    double ref=0;
    for (int i=0;i<width;i++) ref+=(double)x[i]*row[i];
    if (!gg_dot_supported(type,width)) return 1;
    float dispatched=gg_dot(data,type,x,width);
    if (!isfinite(dispatched) || fabs(dispatched-ref)>0.0001*(1+fabs(ref))) return 1;
    float dot;
    int neon=gg_neon_q4_dot(data,type,x,width,&dot);
#if defined(__aarch64__) || defined(__arm64__)
    if (type!=GG_IQ4_XS && !neon) return 1;
#endif
    if (!neon) dot=dispatched;
    if (!isfinite(dot) || fabs(dot-ref)>0.0001*(1+fabs(ref))) {
        fprintf(stderr,"type=%d cols=%d dot=%g reference=%g\n",type,width,dot,ref);
        return 1;
    }
    return 0;
}

// Compare two recurrent updates against the original per-head kernel.
static int delta_layer(int gguf) {
    static float state[32*16384],ref[32*16384];
    float packed[8192],gate[4096],norm[128],alpha[32],beta[32],out[4096],expected[4096];
    for (int i=0;i<32*16384;i++) state[i]=ref[i]=(i%37-18)*0.001f;
    for (int i=0;i<4096;i++) gate[i]=(i%23-11)*0.1f;
    for (int i=0;i<128;i++) norm[i]=1+i*0.002f;
    for (int h=0;h<32;h++) { alpha[h]=0.5f+h*0.01f; beta[h]=0.7f-h*0.01f; }
    for (int t=0;t<2;t++) {
        for (int i=0;i<8192;i++) packed[i]=((i*73+t*17)%137-68)/71.f;
        gg_delta_layer(packed,gate,norm,state,out,alpha,beta,gguf);
        for (int h=0;h<32;h++) {
            float *q=packed+(gguf ? h%16 : h/2)*128;
            cf_delta_head(q,q+2048,packed+4096+h*128,gate+h*128,norm,
                          ref+h*16384,expected+h*128,alpha[h],beta[h]);
        }
        for (int i=0;i<4096;i++)
            if (!isfinite(out[i]) || fabs(out[i]-expected[i])>0.0001) return 1;
        for (int i=0;i<32*16384;i++)
            if (!isfinite(state[i]) || fabs(state[i]-ref[i])>0.00001) return 1;
    }
    return 0;
}

int main(void) {
    if (q3_block() || delta_layer(0) || delta_layer(1)) return 1;
    int types[]={GG_Q3_K,GG_Q4_K,GG_Q5_K,GG_Q6_K,GG_Q8_0,GG_IQ4_XS};
    for (int i=0;i<6;i++) for (int n=256;n<=8192;n*=2)
        if (check(types[i],n)) return 1;
    puts("Qwen4 GGUF row kernels passed");
    return 0;
}
