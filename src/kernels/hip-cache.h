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

// Cold uploads reserve bytes and an entry under the lock. Only another
// request for that exact span must wait for the transfer to finish.
typedef struct HipPending {
    const void *host;
    size_t bytes;
    struct HipPending *next;
} HipPending;
static HipPending *hip_pending;
static unsigned hip_busy,hip_waiters;
static pthread_cond_t hip_published=PTHREAD_COND_INITIALIZER;

static int hip_resident(const void *host,size_t bytes,size_t budget,void **result,
                        int (*upload)(const void *,size_t,void **)) {
    if (hip_find(host,bytes,result)==HIP_SLOTS) return 0;
    pthread_mutex_lock(&hip_writer);
    for (;;) {
        if (hip_find(host,bytes,result)==HIP_SLOTS) {
            pthread_mutex_unlock(&hip_writer);
            return 0;
        }
        HipPending *p=hip_pending;
        while (p && (p->host!=host || p->bytes!=bytes)) p=p->next;
        if (!p) break;
        hip_waiters++;
        pthread_cond_wait(&hip_published,&hip_writer);
        hip_waiters--;
    }
    if (hip_count+hip_busy==HIP_CAPACITY || hip_used>budget || bytes>budget-hip_used) {
        pthread_mutex_unlock(&hip_writer);
        return -1;
    }
    HipPending job={host,bytes,hip_pending};
    hip_pending=&job;
    hip_busy++;
    hip_used+=bytes;
    pthread_mutex_unlock(&hip_writer);

    int failed=upload(host,bytes,result);
    pthread_mutex_lock(&hip_writer);
    HipPending **link=&hip_pending;
    while (*link!=&job) link=&(*link)->next;
    *link=job.next;
    hip_busy--;
    if (failed) hip_used-=bytes;
    else {
        // A different span may have taken the original slot.
        unsigned i=hip_find(host,bytes,result);
        hip_entries[hip_count++]=(HipWeight){host,bytes,*result};
        __atomic_store_n(&hip_table[i],hip_count,__ATOMIC_RELEASE);
    }
    if (hip_waiters) pthread_cond_broadcast(&hip_published);
    pthread_mutex_unlock(&hip_writer);
    return failed ? -1 : 0;
}
#endif
