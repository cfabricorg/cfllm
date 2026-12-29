// Device-independent weight cache. Keep hot matrices resident and stream
// uncached matrices in bounded slabs, including heads larger than free VRAM.
#include "linear.h"
#include "ggml.h"
#include "cuda/peaks.h"
#include "cuda/attention.h"
#include "../config.h"
#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { SLAB=32*1024*1024, TILE=32, WIDTH=32768, ROWS=262208, SLOTS=16384 };
typedef struct {
    const void *host;
    const unsigned char *scales;
    Address device;
    long bytes,extra;
    Address scale_device;
    int borrowed;
} Entry;

typedef struct {
    Address device;
    unsigned long stamp;
    int valid,cap;
} Mirror;

static struct {
    LinearDriver driver;
    Mirror mirror[64];
    unsigned long serial,wide_budget,wide_used;
    Entry table[SLOTS];
    int page;
    unsigned long room;
    int count,cuda;
    Address slab,x,y,z,kv,packed;
    int cap,stride,layers,valid[64],split;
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

void *hip_library(int required) {
    static void *handle;
    if (handle) return handle;
    const char *plugin=getenv("CFLLM_HIP_LIBRARY");
    handle=dlopen(plugin && *plugin ? plugin : hip_path(),RTLD_NOW);
    if (!handle && required) fprintf(stderr,"Cannot load HIP backend (make hip): %s\n",dlerror());
    return handle;
}

static int copy_matrix(Address dest,const unsigned char *w,const unsigned char *sc,long bytes,long extra) {
    return state.driver.put(dest,w,bytes) || (extra && state.driver.put(dest+bytes,sc,extra));
}

// Fault each page in once on the CPU before the first dense GPU read.
extern int getpagesize(void);
static void touch(const volatile unsigned char *p,long bytes) {
    for (long i=0;i<bytes;i+=state.page) (void)p[i];
    if (bytes) (void)p[bytes-1];
}

static Entry *resident(const void *weights,const unsigned char *sc,long bytes,long extra) {
    unsigned slot=(((Address)weights>>6)*0x9e3779b97f4a7c15UL >> 50);
    Entry *e=state.table+slot;
    while (e->host && (e->host!=weights || e->scales!=sc || e->bytes!=bytes || e->extra!=extra)) {
        slot=(slot+1)%SLOTS;
        e=state.table+slot;
    }
    if (e->host || state.count>=SLOTS*3/4) return e;
    if (state.page && !((Address)weights%8)) {
        // Borrow the immutable checkpoint. NVFP4 scales may be in a
        // different file and need their own address.
        touch(weights,bytes);
        touch(sc,extra);
        *e=(Entry){weights,sc,(Address)weights,bytes,extra,(Address)sc,1};
        state.count++;
    } else if (bytes+extra<=state.room) {
        Address addr;
        if (state.driver.alloc(&addr,bytes+extra)) state.room=0;
        else {
            if (copy_matrix(addr,weights,sc,bytes,extra)) { state.driver.release(addr); return NULL; }
            *e=(Entry){weights,sc,addr,bytes,extra,sc ? addr+bytes : 0,0};
            state.count++;
            state.room-=bytes+extra;
        }
    }
    return e;
}

// dX += dY W. Reuse resident forward weights without transposing the
// checkpoint. The full vocabulary gradient fits in the upload slab.
int linear_grad(const LinearWeight *w,int rows,int cols,const float *dy,float *dx,int n) {
    if (!state.cuda || !w || !w->data || !dy || !dx || rows<1 || rows>ROWS || rows%4 ||
        cols<1 || cols>WIDTH || cols%16 || (long)rows*cols>0xffffffffUL ||
        n<1 || n>TILE) return 0;
    int nv=w->type==LINEAR_NVFP4;
    if ((!nv && w->type!=LINEAR_BF16) || nv!=!!w->scales || !(w->factor>0)) return 0;
    int result=-1;
    LinearDriver *d=&state.driver;
    pthread_mutex_lock(&lock);
    if (d->activate()) goto done;
    long cells=(long)rows*cols;
    Entry *e=resident(w->data,w->scales,nv ? cells/2 : cells*2,nv ? cells/16 : 0);
    if (!e) goto done;
    if (!e->host) { result=0; goto done; }
    // A resident matrix leaves the weight upload slab free. Fall back
    // when the complete gradient doesn't fit.
    // Keep independent groups of four positions in flight together.
    size_t size=(size_t)n*rows*sizeof(float);
    if (size>SLAB) { result=0; goto done; }
    if (d->put(state.y,dx,n*cols*sizeof(float)) ||
        d->put(state.slab,dy,size) ||
        cuda_linear_grad(e->device,e->scale_device,w->factor,rows,cols,
                         state.slab,state.y,n)) goto done;
    if (!d->get(dx,state.y,n*cols*sizeof(float))) result=1;
done:
    pthread_mutex_unlock(&lock);
    if (result>0) for (int i=0;i<n*cols;i++) if (!isfinite(dx[i])) return -1;
    return result;
}

// A resident attention block needs one input upload and one host
// synchronization, even when the checkpoint stores three matrices.
int linear_qkv(const LinearWeight *w,int width,int kv,int n,const float *x,float *out) {
    LinearDriver *d=&state.driver;
    if (!d->launch || n<1 || n>TILE || width<1 || width>WIDTH || width%16 ||
        kv<1 || kv>(WIDTH-width)/2 || !w || !x || !out) return 0;
    int result=-1;
    Entry *entries[3];
    pthread_mutex_lock(&lock);
    if (d->activate()) goto done;
    for (int i=0;i<3;i++) {
        if (w[i].type!=LINEAR_NVFP4 || !w[i].data || !w[i].scales || !(w[i].factor>0)) goto done;
        long cells=(long)width*(i ? kv : width);
        entries[i]=resident(w[i].data,w[i].scales,cells/2,cells/16);
        if (!entries[i]) goto done;
        if (!entries[i]->host) { result=0; goto done; }
    }
    if (d->put(state.x,x,n*width*sizeof(float))) goto done;
    Address dst=state.y;
    for (int i=0;i<3;i++) {
        Entry *e=entries[i];
        int rows=i ? kv : width;
        if (d->launch(w[i].type,e->device,e->scale_device,w[i].factor,rows,width,state.x,dst,n)) goto done;
        dst+=n*rows*sizeof(float);
    }
    if (!d->get(out,state.y,dst-state.y)) result=1;
done:
    pthread_mutex_unlock(&lock);
    if (result>0) for (int i=0;i<n*(width+2*kv);i++) if (!isfinite(out[i])) return -1;
    return result;
}

// No scratch pointer escapes the lock. The up projection can overwrite
// the unnormalized input once both branches have read the normalized row.
int linear_ffn(const LinearWeight *w,int width,int hidden,int n,const float *x,
               const void *norm,int bf16,float eps,int gelu,float *out) {
    LinearDriver *d=&state.driver;
    if (!d->stage || n<1 || n>TILE || width<1 || width>WIDTH || hidden<1 ||
        hidden>WIDTH || width%16 || hidden%16) return 0;
    Address data[3],scales[3];
    int strides[3],scale_rows[3];
    int result=-1;
    pthread_mutex_lock(&lock);
    if (d->activate()) goto done;
    for (int i=0;i<3;i++) {
        int rows=i==2 ? width : hidden,cols=i==2 ? hidden : width;
        int nv=w[i].type==LINEAR_NVFP4;
        strides[i]=nv ? cols/2 : gg_row_bytes(w[i].type,cols);
        scale_rows[i]=nv ? cols/16 : 0;
        if (!w[i].data || !strides[i] || nv!=!!w[i].scales || !(w[i].factor>0)) goto done;
        long bytes=(long)rows*strides[i],extra=(long)rows*scale_rows[i];
        Entry *e=resident(w[i].data,w[i].scales,bytes,extra);
        if (!e) goto done;
        // A split projection writes contiguous offsets for one row.
        // Tiled inputs need the scatter path if the weight spans slabs.
        if (!e->host && n>1 && bytes+extra>SLAB) { result=0; goto done; }
        data[i]=e->host ? e->device : 0;
        scales[i]=e->scale_device;
    }
    unsigned long bytes=n*width*sizeof(float);
    if (d->put(norm ? state.z : state.x,x,bytes)) goto done;
    if (norm && (d->put(state.y,norm,width*(bf16 ? 2 : 4)) ||
        d->stage(state.z,state.y,state.x,width,n,bf16,eps))) goto done;
    for (int i=0;i<3;i++) {
        int rows=i==2 ? width : hidden,cols=i==2 ? hidden : width;
        Address src=i==2 ? state.y : state.x;
        Address dst=i==2 ? state.x : i ? state.z : state.y;
        if (i==2 && d->stage(state.y,state.z,state.y,hidden,n,gelu ? 3 : 2,0)) goto done;
        int block=data[i] ? rows : SLAB/(strides[i]+scale_rows[i]);
        for (int start=0;start<rows;start+=block) {
            int r=rows-start<block ? rows-start : block;
            Address matrix=data[i] ? data[i] : state.slab;
            long size=(long)r*strides[i];
            Address sc=data[i] ? scales[i] : scale_rows[i] ? matrix+size : 0;
            if (!data[i] && copy_matrix(matrix,(const unsigned char *)w[i].data+(long)start*strides[i],
                    sc ? w[i].scales+(long)start*scale_rows[i] : NULL,size,(long)r*scale_rows[i])) goto done;
            if (d->launch(w[i].type,matrix,sc,w[i].factor,r,cols,src,dst+start*sizeof(float),n)) goto done;
        }
    }
    if (d->get(out,state.x,bytes)) goto done;
    result=1;
done:
    pthread_mutex_unlock(&lock);
    if (result>0) for (int i=0;i<n*width;i++) if (!isfinite(out[i])) return -1;
    return result;
}

// Each slab may contain only part of the vocabulary. Fold slice maxima
// in ascending token order so ties always choose the first global ID.
static int reduce_rows(int start,int rows,int n,int *best,float *high) {
    int parts=(rows+HEAD_SLICE-1)/HEAD_SLICE,ids=n*parts;
    if (cuda_linear_peaks(state.y,state.z,rows,n) ||
        state.driver.get(state.tile,state.z,2*ids*sizeof(float))) return 1;
    for (int t=0;t<n;t++) {
        for (int j=t*parts;j<(t+1)*parts;j++) {
            float score=state.tile[j];
            if (!isfinite(score) || score>=1e20f) return 1;
            if ((!start && j==t*parts) || score>high[t]) {
                int id=(int)state.tile[ids+j];
                if (id<0 || id>=rows) return 1;
                high[t]=score;
                best[t]=start+id;
            }
        }
    }
    return 0;
}

static int project_rows(int type,const void *weights,const unsigned char *sc,float factor,
                        int rows,int cols,const float *x,float *out,int n,int *best) {
    if (!weights || !x || (!out && !best) || rows<1 || rows>ROWS || cols<1 || cols>WIDTH ||
        n<1 || n>TILE || cols%16 || (type==LINEAR_NVFP4)!=!!sc) return 1;
    int stride,scale=0;
    if (type==LINEAR_NVFP4) {
        if (!isfinite(factor) || factor<=0) return 1;
        stride=cols/2;
        scale=cols/16;
    } else if (type==LINEAR_MXFP4 && !(cols%32)) stride=cols/32*17;
    else stride=gg_row_bytes(type,cols);
    if (!stride) return 1;
    long bytes=(long)rows*stride, extra=(long)rows*scale;
    int bad=1;
    // Qwen4 can dispatch experts from several host threads. No caller
    // releases the staging buffers before its device work has completed.
    pthread_mutex_lock(&lock);
    if (state.driver.activate()) goto done;
    Entry *e=resident(weights,sc,bytes,extra);
    if (!e) goto done;
    // Streaming a large head can require dozens of slabs. Avoid a
    // separate reduction and host synchronization on every upload.
    if (!e->host && best && n>1) { bad=-1; goto done; }
    if (state.driver.put(state.x,x,n*cols*sizeof(float))) goto done;
    // A resident BF16 head can return the full batch in the otherwise
    // idle upload slab. Avoid repacking vocabulary slices on the host.
    // Preserve the MMA tile boundaries and device offset limits.
    float high[TILE];
    int block=TILE*WIDTH/n;
    Address output=state.y;
    if (state.cuda && e->host && !best && type==LINEAR_BF16 &&
        rows>block && !(rows%32) && bytes<=0xffffffffUL &&
        (size_t)n*rows*sizeof(float)<=SLAB) {
        output=state.slab;
        block=rows;
    }
    if (!e->host && block>SLAB/(stride+scale)) block=SLAB/(stride+scale);
    // A slab boundary must not split an MMA block of 32 output rows.
    if (state.packed && block>=32) block-=block%32;
    for (int i=0;i<rows;) {
        int r=rows-i<block ? rows-i : block;
        Address w,s=0;
        if (e->host) {
            w=e->device+(long)i*stride;
            if (sc) s=e->scale_device+(long)i*scale;
        } else {
            w=state.slab;
            if (sc) s=w+r*stride;
            if (copy_matrix(w,(const unsigned char *)weights+(long)i*stride,
                            sc ? sc+(long)i*scale : NULL,r*stride,r*scale)) goto done;
        }
        // For one token keep the full vocabulary in y across slabs.
        Address y=best && n==1 ? state.y+i*sizeof(float) : output;
        if (state.driver.launch(type,w,s,factor,r,cols,state.x,y,n)) goto done;
        if (best && n>1) {
            if (reduce_rows(i,r,n,best,high)) goto done;
        } else if (!best) {
            float *dst=r==rows || n==1 ? out+i : state.tile;
            if (state.driver.get(dst,y,n*r*sizeof(float))) goto done;
            if (dst==state.tile) for (int t=0;t<n;t++)
                memcpy(out+t*rows+i,dst+t*r,r*sizeof(float));
        }
        i+=r;
    }
    if (best && n==1) {
        // The input is dead after the last slab. Reuse its allocation
        // for the slice maxima. Gemma 3 has 64 rows beyond the fixed
        // peaks layout. Process them separately, keeping earlier ties.
        int span=HEAD_PARTS*HEAD_SLICE,ids=HEAD_ROWS*HEAD_PARTS;
        float peak=0;
        for (int start=0;start<rows;start+=span) {
            int count=rows-start<span ? rows-start : span;
            int parts=(count+HEAD_SLICE-1)/HEAD_SLICE;
            if (state.driver.peaks(state.y+start*sizeof(float),state.x,count) ||
                state.driver.get(state.tile,state.x,(ids+parts)*sizeof(float))) goto done;
            for (int i=0;i<parts;i++) {
                float score=state.tile[i];
                if (!isfinite(score) || score>=1e20f) goto done;
                if ((!start && !i) || score>peak) {
                    int id=(int)state.tile[ids+i];
                    if (id<0 || id>=count) goto done;
                    *best=start+id;
                    peak=score;
                }
            }
        }
    }
    bad=0;
done:
    pthread_mutex_unlock(&lock);
    if (bad || best) return bad;
    for (int i=0;i<rows*n;i++) if (!isfinite(out[i])) {
        fprintf(stderr,"Non-finite GPU projection (type %d)\n",type);
        return 1;
    }
    return 0;
}

static int project(int type,const void *weights,const unsigned char *sc,float factor,
                   int rows,int cols,const float *x,float *out,int n) {
    return project_rows(type,weights,sc,factor,rows,cols,x,out,n,NULL);
}

int linear_greedy(int type,const void *weights,int rows,int cols,const float *x,int *best) {
    if (!best || !state.driver.peaks) return 1;
    return project_rows(type,weights,NULL,1,rows,cols,x,NULL,1,best);
}

int linear_greedy_rows(int type,const void *weights,int rows,int cols,const float *x,int *best,int n) {
    if (!state.cuda) return -1;
    if (!best || n<2 || rows>HEAD_PARTS*HEAD_SLICE) return 1;
    return project_rows(type,weights,NULL,1,rows,cols,x,NULL,n,best);
}

// The host and device attention paths can round differently. Persistent
// feature caches need to identify the boundary for the loaded model.
int linear_attention_capacity(void) { return state.cap; }

// A verification tile must choose the same attention arithmetic as each
// individual decode position on either side of the device mirror.
int linear_verify_room(int pos,int room) {
    if (pos<63 && room>63-pos) return 63-pos;
    if (pos<state.cap && room>state.cap-pos) return state.cap-pos;
    return room;
}

// One decoder owns these layers. Mirror a bounded prefix of the host KV
// cache. A rewind invalidates only the suffix, even across a CPU-only tile.
static int attend_tile(int layer,int pos,int n,const float *q,const float *keys,
                       const float *values,float *out,const float *sinks,int window) {
    if (layer<0 || layer>=state.layers || pos<0 || n<1 || n>TILE ||
        state.stride!=(sinks ? 512 : 1024)) return -1;
    int first=state.valid[layer];
    if (first>pos) first=pos;
    state.valid[layer]=first;
    if (pos+n<64 || pos+n>state.cap) return 0;
    LinearDriver *d=&state.driver;
    unsigned long stride=state.stride*sizeof(float),span=stride*state.cap;
    Address k=state.kv+2*layer*span,v=k+span;
    unsigned long offset=first*stride,bytes=(pos+n-first)*stride;
    unsigned long query=n*4096*sizeof(float);
    Address sink=sinks ? state.x+query : 0;
    Address output=state.split ? state.slab : state.y;
    pthread_mutex_lock(&lock);
    int bad=d->activate() || d->put(k+offset,keys+first*state.stride,bytes) ||
        d->put(v+offset,values+first*state.stride,bytes) || d->put(state.x,q,query) ||
        (sinks && d->put(sink,sinks,64*sizeof(float))) ||
        d->attend(state.x,k,v,output,sink,pos,n,window) || d->get(out,output,query);
    pthread_mutex_unlock(&lock);
    if (bad) return -1;
    state.valid[layer]=pos+n;
    return 1;
}

// Projections and attention hold the same lock. Use the inactive
// staging slab for the output and all unnormalized partials.
typedef char KvPartsFit[sizeof(float)*TILE*(4096+32*LINEAR_KV_PARTS*130)<=SLAB ? 1 : -1];
int linear_split_attention(void) {
    if (!state.cuda || !state.kv || state.stride!=1024 || !state.packed) return 1;
    if (!state.split && cuda_linear_split(&state.driver)) return 1;
    state.split=1;
    return 0;
}

LinearAttention linear_attention(int layers,int stride,int context) {
    LinearDriver *d=&state.driver;
    const char *enabled=getenv("CFLLM_GPU_KV");
    if (!d->attend || state.kv || layers<1 || layers>64 || (stride!=512 && stride!=1024) ||
        (enabled && !strcmp(enabled,"0"))) return NULL;
    unsigned long row=2UL*layers*stride*sizeof(float);
    // Budget all layers together. Keep the mirror separate from the
    // immutable weight cache and leave space for the staging buffers.
    unsigned long budget=d->available/16;
    const char *mb=getenv("CFLLM_GPU_KV_MIB");
    if (mb && *mb) {
        char *end;
        unsigned long value=strtoul(mb,&end,10);
        if (*end || value>d->available/(4UL<<20)) return NULL;
        budget=value<<20;
    }
    unsigned long limit=budget/row;
    int cap=context;
    if (limit<cap) cap=limit;
    Address kv;
    if (cap<64 || d->alloc(&kv,row*cap)) return NULL;
    state.kv=kv;
    state.layers=layers;
    state.stride=stride;
    state.cap=cap;
    return attend_tile;
}

// Each layer has one bounded device mirror. A stamp is issued after
// successful completion and belongs to a single host KV instance. Another
// request reusing the device slot forces a refill from its own host cache.
int linear_wide(unsigned long *stamp,int layer,int context,int stride,int pos,int n,
                const float *q,const float *keys,const float *values,const int *selected,float *out) {
    LinearDriver *d=&state.driver;
    int local=stride==4096,qwen=stride==512;
    if (!d->wide || !state.wide_budget || pos<0 || n<1 || n>TILE ||
        layer<0 || layer>=64 || (!local && !qwen && stride!=2048)) return 0;
    int end=pos+n;
    if (end<64 || end>context) { *stamp=0; return 0; }
    unsigned long row=stride*sizeof(float);
    int rc=-1;
    pthread_mutex_lock(&lock);
    Mirror *m=state.mirror+layer;
    if (d->activate()) goto done;
    if (!m->device) {
        unsigned long bytes=state.wide_budget/(qwen ? 11 : 40);
        int cap=local && context>2048 ? 2048 : context;
        if (!local && bytes/(2*row)<cap) cap=bytes/(2*row);
        if (cap<64 || 2*row*cap>state.wide_budget-state.wide_used ||
            d->alloc(&m->device,2*row*cap)) {
            m->device=0;
            rc=0;
            goto done;
        }
        m->cap=cap;
        state.wide_used+=2*row*cap;
    }
    if (!local && end>m->cap) { rc=0; goto done; }
    int first=*stamp && *stamp==m->stamp && m->valid==pos ? pos : 0;
    if (local && end-first>m->cap) first=end-m->cap;
    Address k=m->device,v=k+row*m->cap;
    m->stamp=0;
    while (first<end) {
        int slot=first%m->cap,take=end-first;
        if (take>m->cap-slot) take=m->cap-slot;
        if (d->put(k+slot*row,keys+(long)slot*stride,take*row) ||
            d->put(v+slot*row,values+(long)slot*stride,take*row)) goto done;
        first+=take;
    }
    int channels=stride==2048 ? 16384 : 8192;
    if (d->put(state.x,q,n*channels*sizeof(float)) ||
        (selected && d->put(state.z,selected,n*ATTENTION_STRIDE*sizeof(int))) ||
        d->wide(state.x,k,v,state.y,selected ? state.z : 0,pos,n,stride) ||
        d->get(out,state.y,n*(qwen ? 4096 : channels)*sizeof(float))) goto done;
    m->valid=end;
    *stamp=m->stamp=++state.serial;
    rc=1;
done:
    if (rc<=0) *stamp=0;
    pthread_mutex_unlock(&lock);
    return rc;
}

int linear_tensor_cores(void) {
    LinearDriver *d=&state.driver;
    if (!state.slab || state.packed || d->alloc(&state.packed,TILE*WIDTH*sizeof(float))) return 1;
    if (!cuda_linear_tensor(d,state.packed)) return 0;
    d->release(state.packed);
    state.packed=0;
    return 1;
}

void linear_close(void) {
    if (state.packed) state.driver.release(state.packed);
    for (int i=0;i<64;i++) if (state.mirror[i].device) state.driver.release(state.mirror[i].device);
    if (state.kv) state.driver.release(state.kv);
    for (int i=0;i<SLOTS;i++) {
        Entry *e=state.table+i;
        if (e->host && !e->borrowed) state.driver.release(e->device);
    }
    if (state.slab) state.driver.release(state.slab);
    if (state.x) state.driver.release(state.x);
    if (state.y) state.driver.release(state.y);
    if (state.z) state.driver.release(state.z);
    free(state.tile);
    memset(&state,0,sizeof(state));
}

Linear linear_open(int device,int share) {
    LinearDriver *d=&state.driver;
    if (state.slab) return NULL;
    if (device==DEVICE_HIP) {
        void *lib=hip_library(1);
        if (!lib) return NULL;
        int (*init)(LinearDriver *)=dlsym(lib,"cfllm_hip_linear_v4");
        if (!init || init(d) || !d->peaks) {
            fprintf(stderr,"Cannot initialize HIP projections. Rebuild with make hip\n");
            return NULL;
        }
    } else if (device!=DEVICE_CUDA || cuda_linear_driver(d)) return NULL;
    state.cuda=device==DEVICE_CUDA;
    unsigned long size=TILE*WIDTH*sizeof(float);
    state.tile=malloc(size);
    if (!state.tile || d->alloc(&state.slab,SLAB) || d->alloc(&state.x,size) || d->alloc(&state.y,size) ||
        d->alloc(&state.z,size)) {
        linear_close();
        return NULL;
    }
    // Reserve room for the grouped Qwen4 BF16 cache when sharing the GPU.
    state.room=d->available/(share ? 4 : 2);
    if (device==DEVICE_CUDA && cuda_linear_mapped()) state.page=getpagesize();
    const char *enabled=getenv("CFLLM_GPU_KV");
    if (!enabled || strcmp(enabled,"0")) {
        state.wide_budget=d->available/8;
        const char *mb=getenv("CFLLM_GPU_KV_MIB");
        if (mb && *mb) {
            char *end;
            unsigned long value=strtoul(mb,&end,10);
            state.wide_budget=*end || value>d->available/(4UL<<20) ? 0 : value<<20;
        }
    }
    return project;
}
