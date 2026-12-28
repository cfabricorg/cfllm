#ifndef CFLLM_HIP_CACHE_H
#define CFLLM_HIP_CACHE_H
#include <pthread.h>
#include <stdint.h>

// Checkpoint mappings and device allocations live until process exit.
// A release store publishes the whole immutable span after the upload.
typedef struct {
    const void *host;
    size_t bytes;
    void *device;
} HipWeight;

enum { HIP_CAPACITY=2048, HIP_SLOTS=4096 };
static HipWeight hip_entries[HIP_CAPACITY];
static unsigned hip_table[HIP_SLOTS], hip_count;
static size_t hip_used;
static pthread_mutex_t hip_writer=PTHREAD_MUTEX_INITIALIZER;

static unsigned hip_find(const void *host,size_t bytes,void **result) {
    uint64_t h=(uintptr_t)host ^ bytes;
    h^=h>>16;
    h*=0x9e3779b97f4a7c15ULL;
    unsigned i=h>>52;
    for (;;) {
        unsigned id=__atomic_load_n(&hip_table[i],__ATOMIC_ACQUIRE);
        if (!id) return i;
        HipWeight *w=&hip_entries[id-1];
        if (w->host==host && w->bytes==bytes) {
            *result=w->device;
            return HIP_SLOTS;
        }
        i=(i+1)%HIP_SLOTS;
    }
}

static int hip_resident(const void *host,size_t bytes,size_t budget,void **result,
                        int (*upload)(const void *,size_t,void **)) {
    if (hip_find(host,bytes,result)==HIP_SLOTS) return 0;
    pthread_mutex_lock(&hip_writer);
    unsigned i=hip_find(host,bytes,result);
    int rc=0;
    if (i!=HIP_SLOTS) {
        if (hip_count==HIP_CAPACITY || hip_used>budget || bytes>budget-hip_used) rc=-1;
        else if (upload(host,bytes,result)) rc=1;
        else {
            hip_entries[hip_count++]=(HipWeight){host,bytes,*result};
            hip_used+=bytes;
            __atomic_store_n(&hip_table[i],hip_count,__ATOMIC_RELEASE);
        }
    }
    pthread_mutex_unlock(&hip_writer);
    return rc;
}
#endif
