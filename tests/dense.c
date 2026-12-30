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
    unsigned char binary[36]={0,60,0x81,2};
    binary[17]=128; binary[19]=56; binary[20]=1;
    if (gg_row_bytes(GG_Q1_0,256)!=36 || gg_row_bytes(GG_Q1_0,127) ||
        gg_unpack(binary,GG_Q1_0,out,256) || out[0]!=1 || out[1]!=-1 || out[7]!=1 ||
        out[8]!=-1 || out[9]!=1 || out[127]!=1 || out[128]!=0.5f || out[255]!=-0.5f) return 1;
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

static int roundtrip(int type) {
    unsigned char buf[211];
    long end=gg_row_bytes(type,256);
    float x[256],y[256];
    for (int k=0;k<6;k++) {
        for (int i=0;i<256;i++) {
            float v=((i*173)%307-153)*(1+i/32)/2048.0f;
            x[i]=k==0 ? 0 : k==1 ? -1 : k==2 ? 1 : k==3 ? v*0x1p-8f : k==4 ? v : v*1024;
        }
        for (int i=0;i<=end;i++) buf[i]=213;
        if (gg_pack_k(x,type,buf) || buf[end]!=213 || gg_unpack(buf,type,y,256)) return 1;
        double err=0,norm=0;
        for (int i=0;i<256;i++) {
            double diff=x[i]-y[i];
            err+=diff*diff;
            norm+=x[i]*x[i];
        }
        if (!(err<=norm*(type==GG_Q6_K ? 0.0007 : 0.006))) return 1;
    }
    x[255]=NAN;
    return !gg_pack_k(x,type,buf);
}

static int mixed(void) {
    unsigned char q8[204]={0},q5[44]={0},k[352]={0},h[]={0,60,0,188};
    float out[512];
    if (gg_row_bytes(GG_Q8_0,192)!=204 || gg_row_bytes(GG_Q5_0,64)!=44 ||
        gg_row_bytes(GG_Q5_K,512)!=352 || gg_row_bytes(GG_Q8_0,191) ||
        !gg_unpack(q5,GG_Q5_0,out,33) || !gg_unpack(k,GG_Q5_K,out,192)) return 1;
    q8[1]=60; q8[2]=128; q8[33]=127; q8[171]=56; q8[203]=255;
    if (gg_unpack(q8,GG_Q8_0,out,192) || out[0]!=-128 || out[31]!=127 ||
        out[32] || out[191]!=-0.5f) return 1;
    unsigned short bf[192];
    gg_q8_bf16(q8,sizeof(q8),bf);
    if (bf[0]!=0xc300 || bf[31]!=0x42fe || bf[32] || bf[191]!=0xbf00) return 1;
    // Scales 1+4/1024 and 1+12/1024 lie halfway between BF16 values.
    q8[0]=4; q8[2]=1; q8[34]=12; q8[35]=60; q8[36]=1;
    gg_q8_bf16(q8,68,bf);
    if (bf[0]!=0x3f80 || bf[32]!=0x3f82) return 1;
    q5[1]=60; q5[5]=128; q5[21]=240; q5[23]=56;
    if (gg_unpack(q5,GG_Q5_0,out,64) || out[15]!=-16 || out[31]!=15 || out[32]!=-8) return 1;
    k[1]=60; k[4]=1; k[15]=3; k[47]=129; k[48+127]=32;
    if (gg_unpack(k,GG_Q5_K,out,512) || out[31]!=16 || out[63] || out[255]!=54 || out[511]) return 1;
    if (gg_unpack(h,GG_F16,out,2) || out[0]!=1 || out[1]!=-1) return 1;
    h[0]=128; h[1]=63; h[2]=128; h[3]=191;
    return gg_unpack(h,GG_BF16,out,2) || out[0]!=1 || out[1]!=-1;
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
    cf_attend_row(x,kv,kv,scores,y,1,n,1024,3,2);
    if (scores[0]!=101) return 1;
    for (int i=0;i<n;i++) if (y[i]!=kv[1024+i]) return 1;
    // The circular case starts at slot one and wraps before the NaN row.
    for (int wrap=0;wrap<2;wrap++) {
        cf_attend_row(x,kv,kv,scores,y,2,n,1024,wrap ? 3 : 0,wrap ? 2 : 2147483647);
        if (scores[0]!=100+wrap || scores[1]!=101-wrap) return 1;
        for (int i=0;i<n;i++)
            if (!(fabs(y[i]-(100+i%11+1/(1+exp(-1))))<2e-5)) return 1;
    }
    return 0;
}

static int routed(void) {
    float x[40*37],w[40],y[5*37];
    int pos[40];
    for (int i=0;i<40;i++) {
        pos[i]=(17*i+3)%40;
        w[i]=(i%7+1)*0.125f;
        for (int j=0;j<37;j++) x[i*37+j]=(i*37+j)%29-14;
    }
    for (int count=2;count<=8;count+=2) {
        for (int t=0;t<5;t++) for (int k=0;k<count;k+=2) {
            int a=pos[t*count+k],b=pos[t*count+k+1];
            cf_moe_pair(x+a*37,x+b*37,y+t*37,w[a],w[b],37,k==0);
        }
        for (int t=0;t<5;t++) for (int j=0;j<37;j++) {
            float sum=0;
            for (int k=0;k<count;k++) {
                int row=pos[t*count+k];
                sum+=w[row]*x[row*37+j];
            }
            if (y[t*37+j]!=sum) return 1;
        }
    }
    return 0;
}

int main(void) {
    if (routed()) { puts("Routed expert sum mismatch"); return 1; }
    if (packed() || mixed() || roundtrip(GG_Q4_K) || roundtrip(GG_Q6_K)) { puts("Packed row mismatch"); return 1; }
    if (dense(256) || dense(512)) { puts("Dense kernel mismatch"); return 1; }
    puts("GGML mixed quantization and dense FP32 rows passed");
    return 0;
}
