#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <mutex>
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

struct Weight {
    const void *host;
    size_t bytes;
    void *device;
};
static Weight cache[2048];
static size_t used, budget;
static int entries;
static std::mutex lock;

// Only cold uploads serialize across workers. Publish after the copy so
// another stream can immediately read the same immutable allocation.
static int resident(const CudaOutput &op,void **result) {
    size_t bytes=(size_t)op.rows*op.cols*2;
    std::lock_guard<std::mutex> guard(lock);
    for (int i=0;i<entries;i++) {
        if (cache[i].host==op.weights && cache[i].bytes==bytes) {
            *result=cache[i].device;
            return 0;
        }
    }
    if (entries==2048 || bytes>budget-used) return -1;
    if (failed(hipMalloc(result,bytes))) return 1;
    if (failed(hipMemcpy(*result,op.weights,bytes,hipMemcpyHostToDevice))) {
        hipFree(*result);
        return 1;
    }
    cache[entries++]={op.weights,bytes,*result};
    used+=bytes;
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
        if (stream) hipStreamDestroy(stream);
        if (device) hipFree(device);
        if (host) hipHostFree(host);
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
        int rc=resident(ops[i],&weights);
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
    budget=available/4*3;
    return run;
}
