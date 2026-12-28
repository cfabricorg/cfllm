#include "../src/kernels/ggml.h"
#include "../src/kernels/dense.h"
#include <stdio.h>
#include <math.h>

// Pack known integers in the two layouts. Cover the high scale bits,
// negative groups, a subnormal FP16 block scale and a second block.
static int packed(void) {
    unsigned char q4[288]={0},q6[420]={0};
    float out[512];
    if (gg_row_bytes(GG_Q4_K,512)!=288 || gg_row_bytes(GG_Q6_K,512)!=420 ||
        gg_row_bytes(GG_Q4_K,255) || gg_row_bytes(99,256) || !gg_unpack(q4,GG_F32,out,256) ||
        !gg_unpack(q4,GG_Q4_K,out,257)) return 1;
    q4[1]=0x38; // 0.5
    q4[3]=0x34; // 0.25
    q6[209]=0xbc; // -1
    for (int i=0;i<4;i++) {
        q4[4+i]=(i+1) | (i<<6);
        q4[8+i]=(i+9) | ((3-i)<<6);
        q4[12+i]=(i+3) | ((i+7)<<4);
    }
    for (int i=0;i<16;i++) q6[192+i]=i-8;
    for (int i=0;i<256;i++) {
        q4[16+i/64*32+i%32] |= ((i*3+i/32)%16)<<(i/32%2*4);
        int v=(i*5+i/32)%64;
        q6[i/128*64+i%64] |= (v&15)<<(i/64%2*4);
        q6[128+i/128*32+i%32] |= (v>>4)<<(i/32%4*2);
    }
    q4[144]=1; q4[148]=1; q4[160]=1;
    gg_unpack(q4,GG_Q4_K,out,512);
    if (out[256]!=ldexp(1,-24) || out[511]!=0) return 1;
    int a[]={1,2,3,4,3,20,37,54},b[]={9,10,11,12,55,40,25,10};
    for (int i=0;i<256;i++) {
        int g=i/32;
        if (out[i]!=0.5f*a[g]*((i*3+g)%16)-0.25f*b[g]) return 1;
    }
    gg_unpack(q6,GG_Q6_K,out,512);
    for (int i=0;i<256;i++)
        if (out[i]!=(8-i/16)*((i*5+i/32)%64-32) || out[i+256]!=0) return 1;
    return 0;
}

static int dense(int n) {
    float x[512],w[512],angle[512],y[512],scores[3],kv[3*1024];
    double energy=0;
    for (int i=0;i<n;i++) {
        x[i]=i%11-5;
        w[i]=0.25f*(i%13-6);
        energy+=x[i]*x[i];
        angle[i]=i<n/2 ? 0 : 1;
    }
    cf_rms_row(x,w,y,n,1e-6f);
    for (int i=0;i<n;i++)
        if (!(fabs(y[i]-x[i]*w[i]/sqrt(energy/n+1e-6))<1e-5)) return 1;
    cf_rotate_halves(x,angle,n/2);
    for (int i=0;i<n/2;i++) if (x[i]!=5-(i+n/2)%11 || x[i+n/2]!=i%11-5) return 1;
    cf_geglu(x,w,n);
    for (int i=0;i<n;i++) {
        double z=i<n/2 ? 5-(i+n/2)%11 : (i-n/2)%11-5;
        double ref=w[i]*z*0.5*(1+tanh(0.7978845608*z*(1+0.044715*z*z)));
        if (!(fabs(x[i]-ref)<1e-5)) return 1;
        x[i]=i ? 0 : 1;
        for (int t=0;t<3;t++) kv[t*1024+i]=t==2 ? NAN : 100+t+i%11;
    }
    cf_attend_row(x,kv,kv,scores,y,2,n,1024);
    for (int i=0;i<n;i++)
        if (!(fabs(y[i]-(100+i%11+1/(1+exp(-1))))<2e-5)) return 1;
    return 0;
}

int main(void) {
    if (packed()) { puts("Packed row mismatch"); return 1; }
    if (dense(256) || dense(512)) { puts("Dense kernel mismatch"); return 1; }
    puts("Q4_K, Q6_K and dense FP32 rows passed");
    return 0;
}
