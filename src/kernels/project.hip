#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include "hip-cache.h"
#include "hip.h"
#include "hip-group.h"

template<bool single>
__global__ void project(HipGroup group,const float *x,float *out,int cols,int n) {
    grouped_grid<single>(group,x,out,cols,n);
}

static bool failed(hipError_t rc) {
    if (rc==hipSuccess) return false;
    fprintf(stderr,"HIP projection: %s\n",hipGetErrorString(rc));
    return true;
}

static size_t budget;

static int upload(const void *host,size_t bytes,void **result) {
    if (failed(hipMalloc(result,bytes))) {
        return -1;
    }
    if (failed(hipMemcpy(*result,host,bytes,hipMemcpyHostToDevice))) {
        failed(hipFree(*result));
        return -2;
    }
    return 0;
}

struct Worker {
    hipStream_t stream=nullptr;
    float *host=nullptr,*device=nullptr;
    static constexpr int inputs=8*16384, outputs=8*248320;
    bool ready() {
        size_t bytes=(inputs+outputs)*sizeof(float);
        if (!stream && failed(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking))) return false;
        if (!host && failed(hipHostMalloc((void **)&host,bytes,0))) return false;
        if (!device && failed(hipMalloc((void **)&device,bytes))) return false;
        return true;
    }
    ~Worker() {
        if (stream) failed(hipStreamDestroy(stream));
        if (device) failed(hipFree(device));
        if (host) failed(hipHostFree(host));
    }
};
static thread_local Worker worker;

static int run(int n,const float *x,const CudaOutput *ops,int count) {
    if (!ops || !x || n<1 || n>8 || count<1 || count>CUDA_PROJECTIONS) return 1;
    int cols=ops[0].cols, total=0;
    if (cols<1 || cols>Worker::inputs/n) return -1;
    for (int i=0;i<count;i++) {
        if (!ops[i].weights || !ops[i].out || ops[i].cols!=cols || ops[i].rows<1) return 1;
        if (ops[i].rows>(Worker::outputs-total)/n) return -1;
        total+=n*ops[i].rows;
    }
    if (!worker.ready()) return 1;
    HipGroup group{};
    for (int i=0;i<count;i++) {
        void *weights;
        size_t size=(size_t)ops[i].rows*cols*2;
        int rc=hip_resident(ops[i].weights,size,budget,&weights,upload);
        if (rc) return rc;
        group.append(weights,ops[i].rows,n);
    }
    hipStream_t stream=worker.stream;
    float *out=worker.device+Worker::inputs, *stage=worker.host+Worker::inputs;
    size_t bytes=n*cols*sizeof(float);
    memcpy(worker.host,x,bytes);
    if (failed(hipMemcpyAsync(worker.device,worker.host,bytes,hipMemcpyHostToDevice,stream))) return 1;
    if (n==1)
        project<true><<<group.blocks,128,0,stream>>>(group,worker.device,out,cols,n);
    else
        project<false><<<group.blocks,128,0,stream>>>(group,worker.device,out,cols,n);
    bool error=failed(hipGetLastError());
    if (!error) error=failed(hipMemcpyAsync(stage,out,total*sizeof(float),hipMemcpyDeviceToHost,stream));
    if (failed(hipStreamSynchronize(stream)) || error) return 1;
    int offset=0;
    for (int i=0;i<count;i++) {
        int len=n*ops[i].rows;
        memcpy(ops[i].out,stage+offset,len*sizeof(float));
        offset+=len;
    }
    return 0;
}

extern "C" HipProject cfllm_hip_init() {
    size_t available,total;
    if (failed(hipSetDevice(0)) || failed(hipMemGetInfo(&available,&total))) return nullptr;
    budget=available/2;
    return run;
}

#include "hip-wave.h"
#include "q4-hip.inc"
#include "../models/formats.h"

static int activate() { return failed(hipSetDevice(0)); }
static int allocate_buffer(Address *addr,unsigned long size) {
    void *p=nullptr;
    if (failed(hipMalloc(&p,size))) return 1;
    *addr=(Address)p;
    return 0;
}
static void release_buffer(Address addr) { failed(hipFree((void *)addr)); }
static int put(Address addr,const void *src,unsigned long size) {
    return failed(hipMemcpy((void *)addr,src,size,hipMemcpyHostToDevice));
}
static int get(void *dst,Address addr,unsigned long size) {
    return failed(hipMemcpy(dst,(void *)addr,size,hipMemcpyDeviceToHost));
}
static int multiply(int type,Address w,Address scales,float factor,int rows,int cols,
                    Address x,Address out,int n) {
    const auto *weights=(const unsigned char *)w;
    int groups=(rows*((n+3)/4)+3)/4;
    if (type==LINEAR_Q4_K)
        hip_q4<<<groups,128>>>(weights,(float *)x,(float *)out,rows,cols,n);
    else if (type==LINEAR_Q5_K)
        hip_q5<<<groups,128>>>(weights,(float *)x,(float *)out,rows,cols,n);
    else if (type==LINEAR_Q6_K)
        hip_q6<<<groups,128>>>(weights,(float *)x,(float *)out,rows,cols,n);
    else
        linear<<<groups,128>>>(weights,(const unsigned char *)scales,factor,
                                    rows,cols,(float *)x,(float *)out,n,type);
    return failed(hipGetLastError());
}
static int attend_tile(Address q,Address k,Address v,Address out,Address sinks,int pos,int n,int window) {
    int warps=n*(sinks ? 64 : 32);
    kvattend<<<warps/4,128>>>((const float *)q,(const float *)k,(const float *)v,
                              (float *)out,(const float *)sinks,pos,n,window);
    return failed(hipGetLastError());
}
static int reduce_head(Address scores,Address winners,int rows) {
    int warps=(rows+HEAD_SLICE-1)/HEAD_SLICE;
    peaks<<<(warps+3)/4,128>>>((const float *)scores,(float *)winners,rows);
    return failed(hipGetLastError());
}
static int ff_stage(Address x,Address extra,Address out,int width,int n,int op,float eps) {
    int threads=n*(op<2 ? 32 : width);
    ffstage<<<(threads+127)/128,128>>>((const float *)x,(const float *)extra,(float *)out,width,n,op,eps);
    return failed(hipGetLastError());
}
static int wide_tile(Address q,Address k,Address v,Address out,Address ids,int pos,int n,int stride) {
    int warps=n*(stride==512 ? 16 : 32);
    wideattend<<<warps/4,128>>>((const float *)q,(const float *)k,(const float *)v,
                               (float *)out,(const int *)ids,pos,n,stride);
    return failed(hipGetLastError());
}
extern "C" int cfllm_hip_linear_v4(LinearDriver *driver) {
    size_t available,total;
    if (failed(hipSetDevice(0)) || failed(hipMemGetInfo(&available,&total))) return 1;
    *driver={available,activate,allocate_buffer,release_buffer,put,get,multiply,attend_tile,reduce_head,ff_stage,wide_tile};
    return 0;
}

struct StoryBuffers {
    float *data=nullptr;
    hipStream_t stream=nullptr;
    void *host=nullptr;
    ~StoryBuffers() {
        if (stream) failed(hipStreamDestroy(stream));
        if (host) failed(hipHostFree(host));
        if (data) failed(hipFree(data));
    }
};
static thread_local StoryBuffers story;
static int run_story(const float *w,int *ids,float *logits,int start,int prompt,int end,int sample,int rows,
                     const float *adapter,unsigned long extra) {
    constexpr int cache=5*512*32;
    constexpr size_t bytes=sizeof(((StoryPack *)0)->data);
    if (!story.data) {
        Address addr;
        if (activate()) return 1;
        if (!story.stream && failed(hipStreamCreateWithFlags(&story.stream,hipStreamNonBlocking))) return 1;
        if (!story.host && failed(hipHostMalloc(&story.host,513*sizeof(int),0))) return 1;
        if (allocate_buffer(&addr,bytes+extra+(2*cache+512)*sizeof(float)+513*sizeof(int))) return 1;
        if (put(addr,w,bytes) || (extra && put(addr+bytes,adapter,extra))) {
            release_buffer(addr);
            return 1;
        }
        story.data=(float *)addr;
    }
    float *factors=story.data+bytes/sizeof(float);
    float *kv=factors+extra/sizeof(float), *scores=kv+2*cache;
    int *tokens=(int *)(scores+512);
    // A worker can read its sampled logits without waiting on other clients.
    size_t input=(prompt-start)*sizeof(int);
    memcpy(story.host,ids+start,input);
    hipStream_t stream=story.stream;
    if (failed(hipMemcpyAsync(tokens+start,story.host,input,hipMemcpyHostToDevice,stream))) return 1;
    stories<<<1,512,0,stream>>>(story.data,kv,kv+cache,scores,tokens,start,prompt,end,sample,rows,
                                extra ? factors : nullptr);
    size_t size=sample ? rows*sizeof(float) : (end-prompt+1)*sizeof(int);
    void *src=sample ? (void *)scores : (void *)(tokens+prompt);
    bool error=failed(hipGetLastError()) ||
               failed(hipMemcpyAsync(story.host,src,size,hipMemcpyDeviceToHost,stream));
    if (failed(hipStreamSynchronize(stream)) || error) return 1;
    memcpy(sample ? (void *)logits : (void *)(ids+prompt),story.host,size);
    return 0;
}
extern "C" HipStory cfllm_hip_stories() {
    return failed(hipSetDevice(0)) ? nullptr : run_story;
}
