#include "../src/kernels/cuda.h"
#include "../src/kernels/qwen4.h"
#include "../src/timing.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern float cf_dot(const float *,const float *,int);

enum { LEN=4099 };
static float query[4*8192], keys[LEN*512], values[LEN*512], ref[4*4096], out[4*4096+2];
static int indices[4*ATTENTION_STRIDE];

static void reference(int n,int sparse) {
    for (int r=0; r<n; r++) {
        int *list=indices+r*ATTENTION_STRIDE;
        for (int h=0; h<16; h++) {
            int base=h/8*256;
            float scores[ATTENTION_STRIDE], peak=-1e30f;
            float *q=query+(r*16+h)*512, *y=ref+(r*16+h)*256;
            for (int i=0; i<list[0]; i++) {
                int row=sparse ? list[i+1] : i;
                scores[i]=cf_dot(q,keys+row*512+base,256)/16;
                if (scores[i]>peak) peak=scores[i];
            }
            if (sparse) cf_sparse_values(scores,values+base,q+256,y,list+1,list[0],peak);
            else cf_attention_values(scores,values+base,q+256,y,list[0],peak);
        }
    }
}

static int gpu(int n) {
    return cuda_attention(n,query,keys,values,LEN,indices,out+1,NULL);
}

static int projected(int n,int bench) {
    static unsigned short w[2048*4096];
    static float gated[4*4096], merged[4*4096], separate[4*2048], queued[4*2048];
    if (n==1) for (int i=0; i<2048*4096; i++) w[i]=0x3c00+(i*37)%1021;
    CudaOutput a={w,separate,2048,4096}, b={w,queued,2048,4096};
    int trials=bench ? 50 : 1;
    double elapsed[2]={0};
    for (int t=0; t<trials; t++) {
        for (int i=0; i<2; i++) {
            int chain=(t+i)%2;
            double start=seconds();
            if (chain) {
                if (cuda_attention(n,query,keys,values,LEN,indices,merged,&b)) return 1;
            } else if (cuda_attention(n,query,keys,values,LEN,indices,gated,NULL) ||
                       cuda_project_group(n,gated,&a,1)) return 1;
            elapsed[chain]+=seconds()-start;
        }
    }
    if (memcmp(merged,gated,n*4096*sizeof(float)) ||
        memcmp(separate,queued,n*2048*sizeof(float))) return 1;
    if (bench) printf("projection rows=%d separate=%.1f us queued=%.1f us\n",
                      n,1e6*elapsed[0]/trials,1e6*elapsed[1]/trials);
    b.cols=2048;
    return !cuda_attention(n,query,keys,values,LEN,indices,merged,&b);
}

static int compare(int n,int tokens,int sparse,int bench) {
    for (int r=0; r<n; r++) {
        int *list=indices+r*ATTENTION_STRIDE;
        list[0]=tokens+r;
        for (int i=0; i<list[0]; i++) list[i+1]=sparse ? (i*37)%(LEN-4) : i;
    }
    out[0]=out[n*4096+1]=-123;
    reference(n,sparse);
    if (gpu(n) || out[0]!=-123 || out[n*4096+1]!=-123) return 1;
    double max=0;
    for (int i=0; i<n*4096; i++) {
        double err=fabs(out[i+1]-ref[i]);
        if (!(err<0.00005)) {
            fprintf(stderr,"mismatch at %d/%d/%d %.9g vs %.9g\n",n,tokens,i,out[i+1],ref[i]);
            return 1;
        }
        if (err>max) max=err;
    }
    if (!bench) return 0;
    int count=1+3000/(n*(tokens+16));
    double start=seconds();
    for (int i=0; i<count; i++) reference(n,sparse);
    double middle=seconds();
    for (int i=0; i<50; i++) if (gpu(n)) return 1;
    double end=seconds();
    printf("rows=%d tokens=%4d %s CPU=%9.1f us CUDA=%8.1f us error=%.3g\n",
           n,tokens,sparse ? "sparse" : "dense ",1e6*(middle-start)/count,1e6*(end-middle)/50,max);
    return 0;
}

static void fill(float *p,int n) {
    for (int i=0; i<n; i++) p[i]=((int)(rand()%2001)-1000)/512.0f;
}

int main(int argc,char **argv) {
    int bench=argc==2 && !strcmp(argv[1],"--bench");
    if (cuda_start()) return 1;
    fill(query,4*8192);
    fill(keys,LEN*512);
    fill(values,LEN*512);
    int lengths[]={1,8,15,16,17,31,32,33,64,128,256,512,1024,2048};
    for (int n=1; n<=4; n++) {
        for (int i=0; i<14; i++)
            if (compare(n,lengths[i],0,bench && (n==1 || n==4))) return 1;
        if (compare(n,2048,1,bench) || projected(n,bench)) return 1;
    }
    indices[0]=ATTENTION_STRIDE;
    if (!gpu(1)) return 1;
    indices[0]=1;
    indices[1]=LEN-1;
    if (!gpu(2) || !gpu(0) || !gpu(5)) return 1;
    puts("CUDA attention agrees with Chapel on dense and sparse rows, splits and causal limits");
    return 0;
}
