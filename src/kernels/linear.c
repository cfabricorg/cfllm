// Device-independent weight cache. Keep hot matrices resident and stream
// uncached matrices in bounded slabs, including heads larger than free VRAM.
#include "linear.h"
#include "ggml.h"
#include "../config.h"
#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { SLAB=32*1024*1024, TILE=32, WIDTH=32768, ROWS=262144, SLOTS=16384 };
typedef struct {
    const void *host;
    const unsigned char *scales;
    Address device;
    long bytes,extra;
} Entry;

static struct {
    LinearDriver driver;
    Entry table[SLOTS];
    unsigned long room;
    int count;
    Address slab,x,y;
    float *tile;
} state;
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;

static const char *hip_path(void) {
    static char path[4096];
    long n=readlink("/proc/self/exe",path,sizeof(path)-32);
    if (n<0) strcpy(path,"build/project.so");
    else {
        path[n]=0;
        strcpy(strrchr(path,'/')+1,"build/project.so");
    }
    return path;
}

int hip_plugin_present(void) {
    const char *plugin=getenv("CFLLM_HIP_LIBRARY");
    return (plugin && *plugin) || !access(hip_path(),F_OK);
}

void *hip_library(void) {
    static void *handle;
    if (handle) return handle;
    const char *plugin=getenv("CFLLM_HIP_LIBRARY");
    handle=dlopen(plugin && *plugin ? plugin : hip_path(),RTLD_NOW);
    if (!handle) fprintf(stderr,"Cannot load HIP backend (make hip): %s\n",dlerror());
    return handle;
}

static int copy_matrix(Address dest,const unsigned char *w,const unsigned char *sc,long bytes,long extra) {
    return state.driver.put(dest,w,bytes) || (extra && state.driver.put(dest+bytes,sc,extra));
}

static int project(int type,const void *weights,const unsigned char *sc,float factor,
                   int rows,int cols,const float *x,float *out,int n) {
    if (!weights || !x || !out || rows<1 || rows>ROWS || cols<1 || cols>WIDTH ||
        n<1 || n>TILE || cols%16 || (type==LINEAR_NVFP4)!=!!sc) return 1;
    int stride,scale=0;
    if (type==LINEAR_NVFP4) {
        if (!isfinite(factor) || factor<=0) return 1;
        stride=cols/2;
        scale=cols/16;
    } else if (type==LINEAR_MXFP4 && !(cols%32)) stride=cols/32*17;
    else if (type==LINEAR_BF16) stride=cols*2;
    else if (type==LINEAR_Q4_K || type==LINEAR_Q6_K) stride=gg_row_bytes(type,cols);
    else return 1;
    if (!stride) return 1;
    long bytes=(long)rows*stride, extra=(long)rows*scale;
    unsigned slot=(((Address)weights>>6)*0x9e3779b97f4a7c15UL >> 50);
    int bad=1;
    // Qwen4 can dispatch experts from several host threads. No caller
    // releases the staging buffers before its device work has completed.
    pthread_mutex_lock(&lock);
    if (state.driver.activate()) goto done;
    Entry *e=state.table+slot;
    while (e->host && (e->host!=weights || e->scales!=sc || e->bytes!=bytes || e->extra!=extra)) {
        slot=(slot+1)%SLOTS;
        e=state.table+slot;
    }
    if (!e->host && state.count<SLOTS*3/4 && bytes+extra<=state.room) {
        Address addr;
        // Free memory can shrink after startup. Keep using the reserved
        // slab if an optional resident allocation can no longer fit.
        if (state.driver.alloc(&addr,bytes+extra)) state.room=0;
        else {
            if (copy_matrix(addr,weights,sc,bytes,extra)) { state.driver.release(addr); goto done; }
            *e=(Entry){weights,sc,addr,bytes,extra};
            state.count++;
            state.room-=bytes+extra;
        }
    }
    if (state.driver.put(state.x,x,n*cols*sizeof(float))) goto done;
    // Resident matrices do not use the upload slab. A single-token
    // vocabulary projection can use the entire output allocation.
    int block=TILE*WIDTH/n;
    if (!e->host && block>SLAB/(stride+scale)) block=SLAB/(stride+scale);
    for (int i=0;i<rows;) {
        int r=rows-i<block ? rows-i : block;
        Address w,s=0;
        if (e->host) {
            w=e->device+(long)i*stride;
            if (sc) s=e->device+bytes+(long)i*scale;
        } else {
            w=state.slab;
            if (sc) s=w+r*stride;
            if (copy_matrix(w,(const unsigned char *)weights+(long)i*stride,
                            sc ? sc+(long)i*scale : NULL,r*stride,r*scale)) goto done;
        }
        float *dst=r==rows || n==1 ? out+i : state.tile;
        if (state.driver.launch(type,w,s,factor,r,cols,state.x,state.y,n) ||
            state.driver.get(dst,state.y,n*r*sizeof(float))) goto done;
        if (dst==state.tile) for (int t=0;t<n;t++)
            memcpy(out+t*rows+i,dst+t*r,r*sizeof(float));
        i+=r;
    }
    bad=0;
done:
    pthread_mutex_unlock(&lock);
    if (bad) return 1;
    for (int i=0;i<rows*n;i++) if (!isfinite(out[i])) {
        fprintf(stderr,"Non-finite GPU projection (type %d)\n",type);
        return 1;
    }
    return 0;
}

void linear_close(void) {
    for (int i=0;i<SLOTS;i++) if (state.table[i].host) state.driver.release(state.table[i].device);
    if (state.slab) state.driver.release(state.slab);
    if (state.x) state.driver.release(state.x);
    if (state.y) state.driver.release(state.y);
    free(state.tile);
    memset(&state,0,sizeof(state));
}

Linear linear_open(int device,int share) {
    LinearDriver *d=&state.driver;
    if (state.slab) return NULL;
    if (device==DEVICE_HIP) {
        void *lib=hip_library();
        if (!lib) return NULL;
        int (*init)(LinearDriver *)=dlsym(lib,"cfllm_hip_linear");
        if (!init || init(d)) {
            fprintf(stderr,"Cannot initialize HIP projections. Rebuild with make hip\n");
            return NULL;
        }
    } else if (device!=DEVICE_CUDA || cuda_linear_driver(d)) return NULL;
    unsigned long size=TILE*WIDTH*sizeof(float);
    state.tile=malloc(size);
    if (!state.tile || d->alloc(&state.slab,SLAB) || d->alloc(&state.x,size) || d->alloc(&state.y,size)) {
        linear_close();
        return NULL;
    }
    // Reserve room for the grouped Qwen4 BF16 cache when sharing the GPU.
    state.room=d->available/(share ? 4 : 2);
    return project;
}
