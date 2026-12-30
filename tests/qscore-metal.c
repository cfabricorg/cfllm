#include "../src/kernels/qscore-metal.h"
#include "../src/kernels/qwen4.h"
#include "../src/models/qindex.h"
#include <dlfcn.h>
#include <stdio.h>
#include <math.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec+t.tv_nsec*1e-9;
}

static float sample_value(void) {
    static unsigned seed=17;
    seed=1664525*seed+1013904223;
    return ((int)(seed>>24)-128)/128.0f;
}

int main(void) {
    void *lib=dlopen("build/qscore.dylib",RTLD_NOW);
    if (!lib) { fprintf(stderr,"%s\n",dlerror()); return 1; }
    const QMetal *(*init)(void)=dlsym(lib,"qscore_metal_init");
    const QMetal *api=init ? init() : NULL;
    if (!api) { fprintf(stderr,"Metal unavailable\n"); return 1; }
    void *storage=NULL;
    QMetalTile tile=dlsym(lib,"qscore_metal_tile");
    if (!tile) return 1;
    float q[512];
    for (int i=0;i<512;i++) q[i]=sample_value();
    int sizes[]={513,4096,8192,16384,32769,65536,131072,262144};
    int prev=0;
    for (int s=0;s<sizeof(sizes)/sizeof(sizes[0]);s++) {
        int n=sizes[s];
        float *keys=api->resize(&storage,n);
        float *cpu=malloc(n*sizeof(float)), *gpu=malloc(n*sizeof(float));
        if (!keys || !cpu || !gpu || (prev && keys[prev*128-1]!=1)) return 1;
        for (int i=prev*128;i<n*128;i++) keys[i]=sample_value();
        keys[n*128-1]=1;
        prev=n;
        cf_qscore(q,keys,cpu,n);
        if (api->score(q,storage,gpu,n)) return 1;
        for (int i=0;i<n;i++) if (!(fabs(cpu[i]-gpu[i])<0.0001)) {
            fprintf(stderr,"group %d: CPU %f Metal %f\n",i,cpu[i],gpu[i]);
            return 1;
        }
        // Binary fractions keep these rankings exact across reduction orders.
        int a[Q_VISIBLE],b[Q_VISIBLE];
        q_select(n*4,cpu,a);
        q_select(n*4,gpu,b);
        for (int i=0;i<Q_BUDGET;i++) if (a[i]!=b[i]) return 1;
        double start=now();
        for (int i=0;i<10;i++) cf_qscore(q,keys,cpu,n);
        double mid=now();
        for (int i=0;i<10;i++) if (api->score(q,storage,gpu,n)) return 1;
        printf("%d groups: CPU %.1f us, Metal %.1f us\n",n,(mid-start)*1e5,(now()-mid)*1e5);
        // Change the query and a live key without reallocating. Exercise
        // rounded FP32 reductions as well as shared buffer visibility.
        float original=q[0];
        q[0]=0.1234567f;
        keys[0]=3.1415926f;
        cf_qscore(q,keys,cpu,n);
        if (api->score(q,storage,gpu,n)) return 1;
        for (int i=0;i<n;i++) if (!(fabs(cpu[i]-gpu[i])<0.0001)) return 1;
        q[0]=original;
        keys[0]=0;
        float queries[8*512];
        int limits[8];
        float *batch=malloc(8*n*sizeof(float));
        if (!batch) return 1;
        for (int r=0;r<8;r++) {
            limits[r]=n-2+(r+1)/4;
            for (int i=0;i<512;i++) queries[r*512+i]=sample_value();
            batch[(r+1)*n-1]=-1;
        }
        if (tile(queries,storage,batch,n,limits,8)) return 1;
        for (int r=0;r<8;r++) {
            if (api->score(queries+r*512,storage,gpu,limits[r])) return 1;
            for (int i=0;i<limits[r];i++) if (batch[r*n+i]!=gpu[i]) return 1;
            if (limits[r]<n && batch[(r+1)*n-1]!=-1) return 1;
        }
        start=now();
        for (int i=0;i<10;i++) for (int r=0;r<8;r++)
            if (api->score(queries+r*512,storage,gpu,limits[r])) return 1;
        mid=now();
        for (int i=0;i<10;i++) if (tile(queries,storage,batch,n,limits,8)) return 1;
        printf("8 queries: serial %.1f us, batch %.1f us\n",(mid-start)*1e5,(now()-mid)*1e5);
        free(batch);
        free(cpu);
        free(gpu);
    }
    api->resize(&storage,0);
    return storage!=NULL;
}
