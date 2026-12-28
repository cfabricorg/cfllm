// Thor unified memory backend. The NVIDIA driver JITs CFabric-generated PTX.
// Require coherent host page tables before passing any file or stack address.
#include "cuda.h"
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "device.h"
#include <math.h>

static int (*init)(unsigned);
static int (*device_get)(int *,int);
static int (*attribute)(int *,int,int);
static int (*retain)(void **,int);
static int (*current)(void *);
static int (*load)(void **,const void *);
static int (*function)(void **,void *,const char *);
static int (*launch)(void *,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void *,void **,void **);
static int (*sync_gpu)(void);
static int (*error_name)(int,const char **);
static void *prefill;
static void *dense, *experts, *delta, *gate;

static int check(int rc,const char *op) {
    if (!rc) return 0;
    const char *why="unknown";
    error_name(rc,&why);
    fprintf(stderr,"CUDA %s failed (%d, %s)\n",op,rc,why);
    return 1;
}

static int kernel(void **fn,const char *name,const char *ptx) {
    void *module;
    return check(load(&module,ptx),name) || check(function(fn,module,"cf_k_0"),name);
}

static const float fp4[]={0,0.5,1,1.5,2,3,4,6,0,-0.5,-1,-1.5,-2,-3,-4,-6};
static float fp8[256];

#define BIND(target,sym) if (!(target=dlsym(lib,sym))) { fprintf(stderr,"Missing %s\n",sym); return 1; }
static int open_device(void) {
    void *lib=dlopen("libcuda.so.1",RTLD_NOW);
    if (!lib) { fprintf(stderr,"Cannot open NVIDIA driver\n"); return 1; }
    BIND(init,"cuInit")
    BIND(device_get,"cuDeviceGet")
    BIND(attribute,"cuDeviceGetAttribute")
    BIND(retain,"cuDevicePrimaryCtxRetain")
    BIND(current,"cuCtxSetCurrent")
    BIND(load,"cuModuleLoadData")
    BIND(function,"cuModuleGetFunction")
    BIND(launch,"cuLaunchKernel")
    BIND(sync_gpu,"cuCtxSynchronize")
    BIND(error_name,"cuGetErrorName")
    int device, pageable, tables;
    if (check(init(0),"init") || check(device_get(&device,0),"device") ||
        check(attribute(&pageable,88,device),"pageable access") ||
        check(attribute(&tables,100,device),"host page tables")) return 1;
    if (!pageable || !tables) {
        fprintf(stderr,"CUDA backend needs coherent pageable memory with host page tables\n");
        return 1;
    }
    void *ctx;
    // Minimize wakeup latency for short synchronous decode kernels. A
    // previously active primary context keeps its existing scheduling mode.
    int (*schedule)(int,unsigned)=dlsym(lib,"cuDevicePrimaryCtxSetFlags_v2");
    if (schedule) schedule(device,1);
    return check(retain(&ctx,device),"context") || check(current(ctx),"activate");
}


int cuda_start(void) {
    if (open_device()) return 1;
    for (int i=0; i<127; i++) {
        int e=i/8;
        fp8[i]=ldexp((i%8)+(e ? 8 : 0),e ? e-10 : -9);
    }
    unsigned invalid=0x7fc00000u;
    for (int i=127; i<256; i++) memcpy(fp8+i,&invalid,4);
    return kernel(&prefill,"prefill",ptx_prefill) ||
           kernel(&dense,"bf16",ptx_bf16) || kernel(&experts,"experts",ptx_experts) ||
           kernel(&delta,"delta",ptx_delta) || kernel(&gate,"gate",ptx_gate);
}

static int enqueue(void *fn, unsigned long *args,unsigned blocks,unsigned threads) {
    unsigned long globals=0;
    void *params[]={&args,&globals};
    return check(launch(fn,blocks,1,1,threads,1,1,0,NULL,params,NULL),"launch");
}



static int run(void *fn, unsigned long *args,unsigned blocks,unsigned threads) {
    return enqueue(fn,args,blocks,threads) || check(sync_gpu(),"synchronize");
}

static int gemv(void *kernel_fn,const void *w,const float *x,float *y,int rows,int cols) {
    if (rows<=0 || cols<=0 || cols%256 || ((unsigned long)w&3)) {
        fprintf(stderr,"CUDA BF16 requires 4-byte alignment and a multiple of 256 columns\n");
        return 1;
    }
    unsigned long args[]={(unsigned long)w,(unsigned long)x,(unsigned long)y,rows,cols};
    return run(kernel_fn,args,(rows+3)/4,128);
}

int cuda_bf16(const void *w,const float *x,float *y,int rows,int cols) {
    return gemv(dense,w,x,y,rows,cols);
}

int cuda_bf16_four(const void *w,const float *x,float *y,int rows,int cols) {
    return gemv(prefill,w,x,y,rows,cols);
}

int cuda_experts(PackedBatch *first, PackedBatch *down, const float *x, float *out) {
    float intermediate[4096];
    unsigned long a[]={(unsigned long)first->weights,(unsigned long)first->scales,
        (unsigned long)first->factors,(unsigned long)fp4,(unsigned long)fp8,
        (unsigned long)x,(unsigned long)intermediate,0};
    unsigned long b[]={(unsigned long)down->weights,(unsigned long)down->scales,
        (unsigned long)down->factors,(unsigned long)fp4,(unsigned long)fp8,
        (unsigned long)intermediate,(unsigned long)out,1};
    return run(experts,a,1024,128) || run(experts,b,4096,128);
}

int cuda_delta(float *packed, float *state, float *decay, float *rate,
               float *z, float *norm, float *out) {
    unsigned long a[]={(unsigned long)packed,(unsigned long)state,(unsigned long)decay,
                       (unsigned long)rate,(unsigned long)out};
    unsigned long b[]={(unsigned long)out,(unsigned long)z,(unsigned long)norm};
    return run(delta,a,1024,128) || run(gate,b,8,128);
}
