// Run the same projected rows and routed experts in a host wave simulator
// or through the real HIP plugin supplied on the command line.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
extern "C" {
#include "../src/kernels/ggml.h"
}

static float bits(unsigned u) {
    float x;
    memcpy(&x,&u,4);
    return x;
}
#define cf_cuda_uint_as_float(u) bits(u)
#define cf_cuda_from_bf16(u) bits(unsigned(u)<<16)
#define cf_cuda_from_f16(u) gg_half((const unsigned char *)&(u))
#include "../src/kernels/cuda/ggvalue.h"

static int tid,term;
static float sums[16];
static float cf_cuda_warp_sum(float v) { return sums[term++]+=v; }
#define cf_cuda_lane() (tid%32)
#define __cf_tid() tid
#define __global__
#define __device__
#define cf_cuda_exp2(v) exp2f(v)
#define cf_cuda_rsqrt(v) (1.0f/sqrtf(v))
#include "../src/kernels/q4-wave.h"

template<class F> static void simulate(int waves,F run) {
    for (int w=0;w<waves;w++) {
        memset(sums,0,sizeof(sums));
        // Lane zero writes results after all other lanes have contributed.
        for (int i=31;i>=0;i--) {
            tid=32*w+i;
            term=0;
            run();
        }
    }
}

static Q4Matrix matrix(int type,int rows,int cols,int banks,int seed) {
    int block=type==GG_Q8_0 ? 32 : type==GG_BF16 ? 1 : 256;
    int bytes=gg_row_bytes(type,block);
    auto data=new unsigned char[gg_row_bytes(type,cols)*rows*banks];
    unsigned state=seed;
    for (int i=0;i<rows*cols*banks/block;i++) {
        auto p=data+i*bytes;
        for (int j=0;j<bytes;j++) {
            state=state*1664525u+1013904223u;
            p[j]=state>>24;
        }
        if (type==GG_Q3_K) p[109]=0x0c;
        else p[1]=type==GG_BF16 ? 0x3c : 0x08;
    }
    return {data,type,rows,cols,banks};
}

static float dot(Q4Matrix m,int row,const float *x) {
    float w[2048];
    if (gg_unpack(m.data+gg_row_bytes(m.type,m.cols)*row,m.type,w,m.cols)) abort();
    double sum=0;
    for (int i=0;i<m.cols;i++) sum+=double(w[i])*x[i];
    return sum;
}

static void check(float actual,float expected) {
    if (!std::isfinite(actual) || fabs(actual-expected)>0.00002*(1+fabs(expected))) {
        fprintf(stderr,"HIP result %g expected %g\n",actual,expected);
        exit(1);
    }
}

int main(int argc,char **argv) {
    const Q4Backend *api=nullptr;
    if (argc>1) {
        void *lib=dlopen(argv[1],RTLD_NOW);
        if (!lib) { fprintf(stderr,"%s\n",dlerror()); return 1; }
        auto init=(Q4HipInit)dlsym(lib,"cfllm_q4_hip_v3");
        long bytes[40]={3*3*512*880};
        int layers;
        if (!init || !(api=init(1024*1024,bytes,1,&layers)) || layers!=1) return 1;
    }
    float x[8*2048],y[8*2048],a[8*17],b[8*17],c[8*17],*out[]={a,b,c};
    for (int i=0;i<8*2048;i++) x[i]=((i*71)%57-28)/57.f;
    Q4Matrix m[]={matrix(GG_Q3_K,17,2048,1,1),matrix(GG_Q8_0,17,2048,1,2),
                  matrix(GG_BF16,17,2048,1,3)};
    for (int n=1;n<=8;n++) {
        if (api) {
            if (api->project(m,3,x,n,out)) return 1;
        } else {
            simulate(4*((17*((n+3)/4)+3)/4),[&]{q4hip::dense<GG_Q3_K>(m[0],880,x,a,n);});
            simulate(17*((n+3)/4),[&]{q4hip::dense<GG_Q8_0>(m[1],2176,x,b,n);});
            simulate(17*((n+3)/4),[&]{q4hip::dense<GG_BF16>(m[2],4096,x,c,n);});
        }
        for (int j=0;j<3;j++) for (int i=0;i<n*17;i++)
            check(out[j][i],dot(m[j],i%17,x+i/17*2048));
    }
    Q4Matrix banks[]={matrix(GG_Q3_K,512,2048,3,4),matrix(GG_Q3_K,512,2048,3,5),
                      matrix(GG_Q3_K,2048,512,3,6)};
    q4hip::Routes r={{2,0,1,0,0,0,0,0,1},{3,1},{.5f,.3f,.2f,0,0,0,0,0,1}};
    if (api) {
        if (api->moe(banks,x,2,r.ids,r.widths,r.weights,y)) return 1;
    } else {
        float h[16*512];
        simulate(16*512,[&]{q4hip::gate_up<GG_Q3_K>(banks[0].data,banks[1].data,x,h,r);});
        simulate(2*2048,[&]{q4hip::down<GG_Q3_K>(banks[2].data,h,y,r);});
    }
    for (int t=0;t<2;t++) {
        float ref[2048]={};
        for (int k=0;k<r.widths[t];k++) {
            int id=r.ids[8*t+k];
            float h[512];
            for (int i=0;i<512;i++) {
                float g=dot(banks[0],id*512+i,x+t*2048);
                h[i]=g/(1+expf(-g))*dot(banks[1],id*512+i,x+t*2048);
            }
            for (int i=0;i<2048;i++) ref[i]+=r.weights[8*t+k]*dot(banks[2],id*2048+i,h);
        }
        for (int i=0;i<2048;i++) check(y[t*2048+i],ref[i]);
    }
    Q4Matrix xs[]={matrix(GG_IQ4_XS,512,2048,3,7),matrix(GG_IQ4_XS,512,2048,3,8),
                   matrix(GG_IQ4_XS,2048,512,3,9)};
    if (api) {
        if (api->moe(xs,x,2,r.ids,r.widths,r.weights,y)) return 1;
    } else {
        float h[16*512];
        simulate(16*512,[&]{q4hip::gate_up<GG_IQ4_XS>(xs[0].data,xs[1].data,x,h,r);});
        simulate(2*2048,[&]{q4hip::down<GG_IQ4_XS>(xs[2].data,h,y,r);});
    }
    for (int t=0;t<2;t++) {
        float ref[2048]={};
        for (int k=0;k<r.widths[t];k++) {
            int id=r.ids[8*t+k];
            float h[512];
            for (int i=0;i<512;i++) {
                float g=dot(xs[0],id*512+i,x+t*2048);
                h[i]=g/(1+expf(-g))*dot(xs[1],id*512+i,x+t*2048);
            }
            for (int i=0;i<2048;i++) ref[i]+=r.weights[8*t+k]*dot(xs[2],id*2048+i,h);
        }
        for (int i=0;i<2048;i++) check(y[t*2048+i],ref[i]);
    }
    for (auto w:m) delete[] w.data;
    for (auto w:banks) delete[] w.data;
    for (auto w:xs) delete[] w.data;
    puts(api ? "Qwen4 HIP plugin passed" : "Qwen4 HIP wave simulation passed");
}
