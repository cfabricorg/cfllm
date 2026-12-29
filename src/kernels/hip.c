// Native Chapel HSA object. Use only the HIP module and memory runtime.
#include "hip-abi.h"
#include "hip-cache.h"
#include "gfx1030.h"
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int (*set_device)(int);
static int (*mem_info)(size_t *,size_t *);
static int (*module_load)(void **,const void *);
static int (*module_find)(void **,void *,const char *);
static int (*dispatch)(void *,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void *,void **,void **);
static int (*new_stream)(void **,unsigned);
static int (*drop_stream)(void *);
static int (*wait_stream)(void *);
static int (*device_alloc)(void **,size_t);
static int (*device_free)(void *);
static int (*host_alloc)(void **,size_t,unsigned);
static int (*host_free)(void *);
static int (*copy_sync)(void *,const void *,size_t,int);
static int (*copy_async)(void *,const void *,size_t,int,void *);
static const char *(*error_text)(int);
static void *projection;
static size_t hip_budget,expert_capacity;
static pthread_key_t hip_key;
enum { HIP_INPUTS=8*16384, HIP_OUTPUTS=8*248320, TO_DEVICE=1, TO_HOST=2 };

static int hip_error(int rc,const char *op) {
    if (rc) fprintf(stderr,"HIP %s: %s (%d)\n",op,error_text(rc),rc);
    return rc!=0;
}

static int hip_upload(const void *host,size_t bytes,void **result) {
    if (hip_error(device_alloc(result,bytes),"weight allocation")) return 1;
    if (hip_error(copy_sync(*result,host,bytes,TO_DEVICE),"weight upload")) {
        device_free(*result);
        return 1;
    }
    return 0;
}

typedef struct {
    void *stream;
    float *host,*device;
} HipWorker;

static void hip_release(void *arg) {
    HipWorker *w=arg;
    if (w->stream) drop_stream(w->stream);
    if (w->device) device_free(w->device);
    if (w->host) host_free(w->host);
    free(w);
}

static HipWorker *hip_worker(void) {
    HipWorker *w=pthread_getspecific(hip_key);
    if (w) return w;
    w=calloc(1,sizeof(HipWorker));
    if (!w) return NULL;
    size_t size=(HIP_INPUTS+HIP_OUTPUTS)*sizeof(float);
    if (hip_error(set_device(0),"worker device") ||
        hip_error(new_stream(&w->stream,1),"nonblocking stream") ||
        hip_error(host_alloc((void **)&w->host,size,0),"pinned staging") ||
        hip_error(device_alloc((void **)&w->device,size),"scratch") ||
        pthread_setspecific(hip_key,w)) {
        hip_release(w);
        return NULL;
    }
    return w;
}

static int submit(int n,const float *x,int inputs,const CudaOutput *ops,int count,const unsigned char *indices,int packed,unsigned compact) {
    if (!ops || !x || n<1 || n>8 || count<1 || count>CUDA_PROJECTIONS) return 1;
    int cols=ops[0].cols, total=0, blocks=0;
    if (cols<1 || cols>HIP_INPUTS/inputs) return -1;
    HipGroup group={0};
    group.cols=cols;
    group.batch=packed ? 0 : n;
    group.count=count;
    for (int i=0;i<count;i++) {
        if (indices) {
            if (indices[i]>=inputs) return 1;
            group.input_rows|=(unsigned)indices[i]<<(3*i);
        }
        int rows=ops[i].rows;
        if (!ops[i].weights || !ops[i].out || ops[i].cols!=cols || rows<1) return 1;
        if (rows>(HIP_OUTPUTS-total)/n || (size_t)rows*cols>0x7fffffff) return -1;
        group.matrix[i].rows=rows;
        group.matrix[i].offset=total | (((compact>>i)&1u)<<31);
        total+=n*rows;
        blocks+=(rows+3)/4;
    }
    HipWorker *w=hip_worker();
    if (!w) return 1;
    for (int i=0;i<count;i++) {
        if (packed) {
            group.matrix[i].weights=ops[i].weights;
            continue;
        }
        void *weights;
        size_t size=(size_t)ops[i].rows*cols*2;
        int rc=hip_resident(ops[i].weights,size,hip_budget,&weights,hip_upload);
        if (rc) return rc;
        group.matrix[i].weights=weights;
    }
    group.x=w->device;
    group.out=w->device+HIP_INPUTS;
    float *stage=w->host+HIP_INPUTS;
    size_t bytes=inputs*cols*sizeof(float);
    memcpy(w->host,x,bytes);
    if (hip_error(copy_async(w->device,w->host,bytes,TO_DEVICE,w->stream),"input")) return 1;
    void *params[1]={&group};
    int bad=hip_error(dispatch(projection,blocks,1,1,128,1,1,0,w->stream,params,NULL),"dispatch");
    if (!bad) bad=hip_error(copy_async(stage,group.out,total*sizeof(float),TO_HOST,w->stream),"output");
    if (hip_error(wait_stream(w->stream),"group wait") || bad) return 1;
    for (int i=0;i<count;i++)
        memcpy(ops[i].out,stage+(group.matrix[i].offset&0x7fffffffu),n*ops[i].rows*sizeof(float));
    return 0;
}

static int hip_project(int n,const float *x,const CudaOutput *ops,int count) {
    return submit(n,x,n,ops,count,NULL,0,0);
}

int hip_project_rows(const float *x,int rows,const CudaOutput *ops,int count,const unsigned char *indices) {
    if (!indices || rows<1 || rows>8) return 1;
    return submit(1,x,rows,ops,count,indices,0,0);
}

int hip_indexed(const float *x,int rows,const CudaOutput *ops,int count,const unsigned char *indices,unsigned compact) {
    if (!ops || count<1 || !indices || rows<1 || rows>8 || ops[0].cols%128) return 1;
    return submit(1,x,rows,ops,count,indices,1,compact);
}

size_t hip_expert_capacity(void) { return expert_capacity; }

int hip_expert_upload(const void *src,size_t bytes,void **device) {
    return hip_error(set_device(0),"expert device") || hip_upload(src,bytes,device);
}

static void *hip_runtime(void) {
    static void *lib;
    if (!lib) lib=dlopen("libamdhip64.so",RTLD_NOW);
    if (!lib) lib=dlopen("libamdhip64.so.7",RTLD_NOW);
    if (!lib) lib=dlopen("libamdhip64.so.6",RTLD_NOW);
    return lib;
}

int hip_runtime_available(void) {
    void *lib=hip_runtime();
    int (*devices)(int *)=lib ? dlsym(lib,"hipGetDeviceCount") : NULL;
    int count=0;
    return devices && !devices(&count) && count>0;
}

// Native Inkling and plugin-free Qwen4 need the embedded gfx1030
// module. Check it on the actual device and reuse it during startup.
int hip_native_available(void) {
    return hip_object && hip_runtime_available() && cfllm_hip_init()!=NULL;
}

#define HIP_BIND(fn,name) if (!(fn=dlsym(lib,name))) { fprintf(stderr,"Missing %s\n",name); return NULL; }
HipProject cfllm_hip_init(void) {
    static int ready;
    if (ready) return hip_project;
    if (!hip_object) {
        fprintf(stderr,"Native gfx1030 requires CFabric with indexed projection support. Rebuild CFLLM after updating CFabric.\n");
        return NULL;
    }
    void *lib=hip_runtime();
    if (!lib) { fprintf(stderr,"Cannot load HIP runtime: %s\n",dlerror()); return NULL; }
    HIP_BIND(error_text,"hipGetErrorString")
    HIP_BIND(set_device,"hipSetDevice")
    HIP_BIND(mem_info,"hipMemGetInfo")
    HIP_BIND(module_load,"hipModuleLoadData")
    HIP_BIND(module_find,"hipModuleGetFunction")
    HIP_BIND(dispatch,"hipModuleLaunchKernel")
    HIP_BIND(new_stream,"hipStreamCreateWithFlags")
    HIP_BIND(drop_stream,"hipStreamDestroy")
    HIP_BIND(wait_stream,"hipStreamSynchronize")
    HIP_BIND(device_alloc,"hipMalloc")
    HIP_BIND(device_free,"hipFree")
    HIP_BIND(host_alloc,"hipHostMalloc")
    HIP_BIND(host_free,"hipHostFree")
    HIP_BIND(copy_sync,"hipMemcpy")
    HIP_BIND(copy_async,"hipMemcpyAsync")
    void *module;
    size_t available,total;
    if (hip_error(set_device(0),"device") || hip_error(mem_info(&available,&total),"memory") ||
        hip_error(module_load(&module,hip_object),"load gfx1030") ||
        hip_error(module_find(&projection,module,"cf_k_0"),"projection kernel") ||
        pthread_key_create(&hip_key,hip_release)) return NULL;
    hip_budget=available/4*3;
    // Inkling uses 2.16 GB for dense matrices and the output head.
    // Leave another 384 MiB for scratch, the driver and allocation rounding.
    size_t reserve=2560ULL<<20;
    expert_capacity=available>reserve ? available-reserve : 0;
    ready=1;
    return hip_project;
}
