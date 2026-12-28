#include "../src/kernels/hip-cache.h"
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static int data[2049], uploads, started, release;
static int copy(const void *src,size_t bytes,void **out) {
    __atomic_fetch_add(&uploads,1,__ATOMIC_RELAXED);
    *out=(void *)src;
    return 0;
}
static int fail(const void *src,size_t bytes,void **out) { return 1; }
static int blocked(const void *src,size_t bytes,void **out) {
    __atomic_store_n(&started,1,__ATOMIC_RELEASE);
    while (!__atomic_load_n(&release,__ATOMIC_ACQUIRE)) usleep(1000);
    return copy(src,bytes,out);
}
static void *writer(void *arg) {
    void *p;
    if (hip_resident(data+1,4,8192,&p,blocked)) exit(1);
    return NULL;
}
static void *duplicate(void *arg) {
    void *p;
    if (hip_resident(data+1,4,8192,&p,fail) || p!=data+1) exit(1);
    return NULL;
}
static void *reader(void *arg) {
    for (int i=1;i<=2046;i++) {
        void *p;
        if (hip_resident(data+i,4,16384,&p,copy) || p!=data+i) exit(1);
    }
    return NULL;
}
int main(void) {
    void *p;
    if (hip_resident(data,4,8192,&p,fail)!=1 ||
        hip_resident(data,4,8192,&p,copy) || p!=data ||
        hip_resident(data,8,11,&p,copy)!=-1 ||
        hip_resident(data,8,12,&p,copy) || uploads!=2) return 1;
    pthread_t workers[8];
    alarm(10);
    if (pthread_create(workers,NULL,writer,NULL)) return 1;
    while (!__atomic_load_n(&started,__ATOMIC_ACQUIRE)) usleep(1000);
    if (hip_resident(data,4,8192,&p,fail) || p!=data) return 1;
    if (pthread_create(workers+1,NULL,duplicate,NULL)) return 1;
    // The pending upload already owns four bytes. A different upload
    // must finish before the first writer is released, within budget.
    if (hip_resident(data+2,4,19,&p,copy)!=-1 ||
        hip_resident(data+2,4,20,&p,copy) || p!=data+2) return 1;
    __atomic_store_n(&release,1,__ATOMIC_RELEASE);
    pthread_join(workers[0],NULL);
    pthread_join(workers[1],NULL);
    for (int i=0;i<8;i++) if (pthread_create(workers+i,NULL,reader,NULL)) return 1;
    for (int i=0;i<8;i++) pthread_join(workers[i],NULL);
    alarm(0);
    if (uploads!=2048 || hip_resident(data+2047,4,16384,&p,copy)!=-1) return 1;
    puts("HIP upload contention and capacity checks passed");
    return 0;
}
