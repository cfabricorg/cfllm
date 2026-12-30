#include "../src/kernels/q4-mlx.h"
extern "C" {
#include "../src/kernels/ggml.h"
}
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sys/mman.h>
#include <unistd.h>

static Q4Matrix matrix(int type,int rows,int cols,int banks) {
    long stride=gg_row_bytes(type,cols);
    long len=stride*rows*banks+getpagesize();
    auto p=(unsigned char *)mmap(nullptr,len,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
    if (p==MAP_FAILED) abort();
    auto data=p+96;
    int block=type==GG_Q8_0 ? 32 : 256;
    int bytes=gg_row_bytes(type,block);
    for (long i=0;i<rows*banks*cols/block;i++) {
        unsigned char *a=data+i*bytes;
        for (int j=0;j<bytes;j++) a[j]=i*23+j*67+55;
        if (type==GG_Q3_K) a[109]=0x08;
        else if (type==GG_Q6_K) a[209]=0x04;
        else a[1]=0x0c;
        if (type==GG_Q4_K || type==GG_Q5_K) a[3]=0x13;
        if (type==GG_BF16) for (int j=1;j<bytes;j+=2) a[j]=0x3c;
    }
    if (type==GG_F32) {
        auto f=(float *)data;
        for (int i=0;i<rows*cols;i++) f[i]=0;
    }
    if (mprotect(p,len,PROT_READ)) abort();
    return {data,type,rows,cols,banks};
}

static float dot(const Q4Matrix& m,int r,const float *x) {
    float w[8192],s=0;
    if (m.type==GG_F32) {
        for (int j=0;j<m.cols;j++) s+=((const float *)m.data)[r*m.cols+j]*x[j];
        return s;
    }
    if (gg_unpack(m.data+r*gg_row_bytes(m.type,m.cols),m.type,w,m.cols)) abort();
    for (int j=0;j<m.cols;j++) s+=w[j]*x[j];
    return s;
}

static void check(float actual,float ref,int type) {
    if (!std::isfinite(actual) || fabs(actual-ref)>0.0001*(1+fabs(ref))) {
        fprintf(stderr,"type %d: %g expected %g\n",type,actual,ref);
        exit(1);
    }
}

// A full mixer with eight selected experts, including the shared FFN.
// Use short hidden rows in the experts to keep the fixture small.
static void mixer(const Q4MLX *api) {
    Q4Matrix hc[]={matrix(GG_Q8_0,260,8192,1),matrix(GG_Q8_0,8192,256,1)};
    Q4FeedForward ff={
        matrix(GG_F32,256,2048,1),matrix(GG_F32,1,2048,1),
        {matrix(GG_Q8_0,32,2048,1),matrix(GG_Q8_0,32,2048,1),matrix(GG_Q8_0,2048,32,1)},
        {matrix(GG_Q3_K,32,2048,10),matrix(GG_Q5_K,32,2048,10),matrix(GG_Q8_0,2048,32,10)}
    };
    float x[2*8192],a[4096],b[4096],inject[8];
    for (int i=0;i<16384;i++) x[i]=((i*71)%57-28)/57.f;
    float projected[64],*ys[]={projected};
    if (api->mix(hc,nullptr,x,2,a,inject,ff.shared,1,ys)) abort();
    for (int i=0;i<64;i++)
        check(projected[i],dot(ff.shared[0],i%32,a+i/32*2048),-3);
    for (int t=0;t<2;t++) {
        float low[256],ref[2048]={};
        for (int i=0;i<256;i++) {
            float z=dot(hc[0],i,x+t*8192)*.25f;
            low[i]=z/(1+expf(-z));
        }
        for (int i=0;i<4;i++) check(inject[4*t+i],dot(hc[0],256+i,x+t*8192),8);
        for (int i=0;i<8192;i++) ref[i%2048]+=.25f*x[t*8192+i]/(1+expf(-dot(hc[1],i,low)));
        for (int i=0;i<2048;i++) check(a[t*2048+i],ref[i],8);
    }
    if (api->mix(hc,&ff,x,2,b,inject,nullptr,0,nullptr)) abort();
    for (int t=0;t<2;t++) {
        float ref[2048]={},mass[8],total=0;
        // The router scores tie, so lower IDs win.
        for (int i=0;i<8;i++) {
            mass[i]=expf(dot(ff.router,i,a+t*2048));
            total+=mass[i];
        }
        for (int i=0;i<=8;i++) {
            const auto *m=i==8 ? ff.shared : ff.experts;
            int id=i==8 ? 0 : i;
            float w=i==8 ? 1/(1+expf(-dot(ff.shared_gate,0,a+t*2048))) : mass[i]/total;
            float h[32];
            for (int j=0;j<32;j++) {
                float g=dot(m[0],id*32+j,a+t*2048);
                h[j]=g/(1+expf(-g))*dot(m[1],id*32+j,a+t*2048);
            }
            for (int j=0;j<2048;j++) ref[j]+=w*dot(m[2],id*2048+j,h);
        }
        for (int i=0;i<2048;i++) check(b[t*2048+i],ref[i],-2);
    }
}

int main() {
    auto api=q4_mlx_init();
    if (!api) return 1;
    float x[4096],a[2048],b[2048],*out[]={a,b};
    for (int i=0;i<4096;i++) x[i]=((i*71)%57-28)/57.f;
    int types[]={GG_Q3_K,GG_Q4_K,GG_Q5_K,GG_Q6_K,GG_Q8_0,GG_IQ4_XS,GG_BF16};
    for (int type:types) {
        Q4Matrix m[]={matrix(type,512,512,1),matrix(GG_Q8_0,32,512,1)};
        for (int n=1;n<=4;n*=2) {
            if (api->project(m,2,x,n,out)) return 1;
            for (int j=0;j<2;j++) for (int i=0;i<n*m[j].rows;i++)
                check(out[j][i],dot(m[j],i%m[j].rows,x+(i/m[j].rows)*512),m[j].type);
        }
    }
    Q4Matrix m[]={matrix(GG_Q4_K,256,512,3),matrix(GG_IQ4_XS,256,512,3),matrix(GG_Q5_K,512,256,3)};
    int ids[16]={2,0,1,0,0,0,0,0,1},widths[]={3,1};
    float mass[16]={.5,.3,.2,0,0,0,0,0,1};
    if (api->moe(m,x,2,ids,widths,mass,a)) return 1;
    for (int t=0;t<2;t++) {
        float ref[512]={};
        for (int k=0;k<widths[t];k++) {
            int id=ids[t*8+k];
            float h[256];
            for (int r=0;r<256;r++) {
                float g=dot(m[0],id*256+r,x+t*512);
                h[r]=g/(1+expf(-g))*dot(m[1],id*256+r,x+t*512);
            }
            for (int r=0;r<512;r++) ref[r]+=mass[t*8+k]*dot(m[2],id*512+r,h);
        }
        for (int r=0;r<512;r++) check(a[t*512+r],ref[r],-1);
    }
    mixer(api);
    puts("MLX GGUF projections, mixers and routed experts passed");
}
