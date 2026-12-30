// The NVIDIA driver JITs CFabric-generated PTX on explicit request.
// Qwen4 also requires access to ordinary mapped files and stack addresses.
#include "cuda.h"
#include "cuda/replay.h"
#include "draft.h"
#include <stddef.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "device.h"
#include <math.h>

static int (*ink_send)(unsigned long,const void *,size_t,void *);
static int (*ink_recv)(void *,unsigned long,size_t,void *);
static int (*ink_memory)(size_t *,size_t *);

static int (*init)(unsigned);
static int (*device_get)(int *,int);
static int (*attribute)(int *,int,int);
static int (*retain)(void **,int);
static int (*current)(void *);
static int (*load)(void **,const void *);
static int (*function)(void **,void *,const char *);
static int (*launch)(void *,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void *,void **,void **);
static int (*sync_gpu)(void);
static int (*sync_stream)(void *);
static int (*alloc_device)(unsigned long *,size_t);
static int (*free_device)(unsigned long);
static int (*g4_download)(void *,unsigned long,size_t);
static int (*upload)(unsigned long,const void *,size_t);
static int (*alloc_host)(void **,size_t,unsigned);
static int (*free_host)(void *);
static int (*map_host)(unsigned long *,void *,unsigned);
static unsigned long story_weights, story_adapter;
static void *ctx;
static int blocking_wait;
static int (*stream_attribute)(void *,int,const void *);

void cuda_set_blocking(int enabled) { blocking_wait=enabled; }
// CU_STREAM_PER_THREAD lets each HTTP worker synchronize just its sequence.
#define WORKER_STREAM ((void *)2)
#define CU_MEMHOSTALLOC_DEVICEMAP 2
static int (*error_name)(int,const char **);
static void *qroute;
static void *bdconv,*bdlocal,*bdmemory,*bdmerge;
static void *packer, *tiled, *promptqkv[7], *promptproj, *hctiled, *split4, *split8, *split24, *qrope, *qcopy;
static void *ple, *tiles[9], *hcres, *hcdown, *hcdown8, *hcfull, *hcmix;
static void *experts, *expertdown, *expertgroup, *groupdown, *expertmix, *deltaconv, *delta, *replay, *gate, *story, *story_pair;

static void *peaks, *mtpbank, *qscore, *qscore16, *qscoretile, *attention, *attnmerge, *draft, *draftconv, *draftnorm, *draftrope, *swiglu;
// Each Qwen4 worker drains its own stream before the next chain
// reuses these buffers. The split reduction and the expert batch never
// overlap. Keep their intermediates off the host stack.
#define MAX_SPLITS ((ATTENTION_STRIDE-2+ATTENTION_SPLIT)/ATTENTION_SPLIT)
struct CudaScratch {
    union {
        float partial[8*16*MAX_SPLITS*ATTENTION_PARTIAL];
        // Selection and the shared activation finish before the expert grid.
        struct { float scores[8*256], up[8*512]; } router;
        float routed[EXPERT_BATCH*8*2048];
        struct { float gates[8*8192], normalized[EXPERT_BATCH*8192]; } hc;
        float draft[2][8*6144];
    } work;
    float hidden[EXPERT_BATCH*4096];
    float mixed[8*2048];
    float shared_hidden[8*512], shared_gate[8], route_weights[8*8];
};
static _Thread_local CudaScratch *scratch;

static int check(int rc,const char *op) {
    if (!rc) return 0;
    const char *why="unknown";
    error_name(rc,&why);
    fprintf(stderr,"CUDA %s failed (%d, %s)\n",op,rc,why);
    return 1;
}

static int kernel(void **fn,const char *name,const char *ptx) {
    void *module;
    return check(load(&module,ptx),name) || check(function(fn,module,name),name);
}

#define LOAD_KERNEL(var,symbol) kernel(&var,"cf_" #symbol,ptx_##symbol)

#ifdef CFLLM_TUNED
typedef struct { int rows, cols, batch, threads, scalar; } TileChoice;
#include "qwen4-tuned.h"
static int use_tile_profile;
static void *scalar_tile;

// An offline profile is specific to the measured device and driver.
static int matching_tiles(void *lib,int device) {
    if (getenv("CFLLM_DISABLE_TILE_PROFILE")) return 0;
    int (*uuid)(void *,int)=dlsym(lib,"cuDeviceGetUuid_v2");
    if (!uuid) uuid=dlsym(lib,"cuDeviceGetUuid");
    int (*version)(int *)=dlsym(lib,"cuDriverGetVersion");
    unsigned char id[16];
    int driver;
    if (!uuid || !version || version(&driver) || driver!=TILE_DRIVER || uuid(id,device)) return 0;
    char actual[33];
    for (int i=0;i<16;i++) snprintf(actual+i*2,3,"%02x",id[i]);
    return !strcmp(actual,TILE_UUID);
}
#else
enum { use_tile_profile=0 };
#endif

static float fp8[256];

static int sm110(void) {
    enum { COMPUTE_MAJOR=75, COMPUTE_MINOR=76 };
    int device, major, minor;
    return !device_get(&device,0) && !attribute(&major,COMPUTE_MAJOR,device) &&
           !attribute(&minor,COMPUTE_MINOR,device) && major==11 && minor==0;
}

static int grouped_kernels(void) {
#if defined(CFLLM_PTX_expertgroup110) && defined(CFLLM_PTX_groupdown110)
    // The architecture-specific PTX also needs a driver that accepts
    // PTX 9.0. Fall back independently if either module cannot be JITed.
    if (sm110()) {
        void *module;
        if (!load(&module,ptx_expertgroup110)) {
            if (check(function(&expertgroup,module,"cf_expertgroup110"),"cf_expertgroup110")) return 1;
        } else if (LOAD_KERNEL(expertgroup,expertgroup)) return 1;
        if (!load(&module,ptx_groupdown110))
            return check(function(&groupdown,module,"cf_groupdown110"),"cf_groupdown110");
        return LOAD_KERNEL(groupdown,groupdown);
    }
#endif
    return LOAD_KERNEL(expertgroup,expertgroup) || LOAD_KERNEL(groupdown,groupdown);
}

#define BIND(target,sym) if (!(target=dlsym(lib,sym))) { fprintf(stderr,"Missing %s\n",sym); return 1; }
// Graphs are optional. A packed diffusion session captures device-only
// work on a temporary nonblocking stream and replays on the normal stream.
static void *diff_stream;
static int (*stream_new)(void **,unsigned),(*stream_drop)(void *);
static int (*graph_begin)(void *,unsigned),(*graph_end)(void *,void **);
static int (*graph_build)(void **,void *,unsigned long long);
static int (*graph_drop)(void *),(*graph_free)(void *),(*graph_run)(void *,void *);

static int open_device(int host_weights) {
    void *lib=dlopen("libcuda.so.1",RTLD_NOW);
    if (!lib) { fprintf(stderr,"Cannot open NVIDIA driver\n"); return 1; }
    BIND(init,"cuInit")
    BIND(device_get,"cuDeviceGet")
    BIND(retain,"cuDevicePrimaryCtxRetain")
    BIND(current,"cuCtxSetCurrent")
    BIND(load,"cuModuleLoadData")
    BIND(function,"cuModuleGetFunction")
    BIND(launch,"cuLaunchKernel")
    BIND(sync_gpu,"cuCtxSynchronize")
    stream_new=dlsym(lib,"cuStreamCreate");
    stream_drop=dlsym(lib,"cuStreamDestroy_v2");
    graph_begin=dlsym(lib,"cuStreamBeginCapture_v2");
    graph_end=dlsym(lib,"cuStreamEndCapture");
    graph_build=dlsym(lib,"cuGraphInstantiateWithFlags");
    graph_drop=dlsym(lib,"cuGraphDestroy");
    graph_free=dlsym(lib,"cuGraphExecDestroy");
    graph_run=dlsym(lib,"cuGraphLaunch");
    BIND(sync_stream,"cuStreamSynchronize")
    BIND(error_name,"cuGetErrorName")
    int device;
    if (check(init(0),"init") || check(device_get(&device,0),"device")) return 1;
    BIND(alloc_device,"cuMemAlloc_v2")
    BIND(free_device,"cuMemFree_v2")
    BIND(attribute,"cuDeviceGetAttribute")
#ifdef CFLLM_TUNED
    if (host_weights) {
        use_tile_profile=matching_tiles(lib,device);
        fprintf(stderr,"Qwen4 packed projection profile %s\n",use_tile_profile ? "matched" : "inactive");
    }
#endif
    if (host_weights) {
        int pageable, tables;
        if (check(attribute(&pageable,88,device),"pageable access") ||
            check(attribute(&tables,100,device),"host page tables")) return 1;
        if (!pageable || !tables) return CUDA_NEEDS_STAGING;
    } else {
        BIND(upload,"cuMemcpyHtoD_v2")
        BIND(g4_download,"cuMemcpyDtoH_v2")
        BIND(ink_send,"cuMemcpyHtoDAsync_v2")
        BIND(ink_recv,"cuMemcpyDtoHAsync_v2")
        BIND(ink_memory,"cuMemGetInfo_v2")
        BIND(alloc_host,"cuMemHostAlloc")
        BIND(free_host,"cuMemFreeHost")
        BIND(map_host,"cuMemHostGetDevicePointer_v2")
    }
    // The CUDA primary context fixes the wait policy when first retained.
    enum { SCHED_SPIN=1, SCHED_BLOCKING_SYNC=4 };
    int (*schedule)(int,unsigned)=dlsym(lib,"cuDevicePrimaryCtxSetFlags_v2");
    if (host_weights && blocking_wait<0) stream_attribute=dlsym(lib,"cuStreamSetAttribute");
    if (host_weights && blocking_wait>0) {
        if (!schedule) { fprintf(stderr,"CUDA blocking waits unavailable\n"); return 1; }
        if (check(schedule(device,SCHED_BLOCKING_SYNC),"enable blocking waits")) return 1;
    } else if (host_weights && schedule) schedule(device,SCHED_SPIN);
    return check(retain(&ctx,device),"context") || check(current(ctx),"activate");
}

int cuda_story_start(const float *weights, unsigned long bytes,
                     const float *adapter, unsigned long adapter_bytes,int paired) {
    if (open_device(0) || LOAD_KERNEL(story,stories) ||
        check(alloc_device(&story_weights,bytes+adapter_bytes),"allocate weights")) return 1;
    // A missing optional verifier must not prevent ordinary generation.
    if (!paired || LOAD_KERNEL(story_pair,storypair)) story_pair=NULL;
    story_adapter=adapter ? story_weights+bytes : 0;
    // Publish the model to all worker streams only after the upload finishes.
    if (!check(upload(story_weights,weights,bytes),"upload weights") &&
        (!adapter || !check(upload(story_adapter,adapter,adapter_bytes),"upload Stories adapter")) &&
        !check(sync_gpu(),"finish weight upload")) return 0;
    free_device(story_weights);
    return 1;
}

StoryCuda *cuda_story_open(void) {
    void *host;
    if (check(current(ctx),"activate worker") ||
        check(alloc_host(&host,sizeof(StoryCuda),CU_MEMHOSTALLOC_DEVICEMAP),"allocate mapped arguments")) return NULL;
    StoryCuda *gpu=host;
    size_t span=5*512*32*sizeof(float);
    if (check(map_host(&gpu->address,host,0),"map arguments") ||
        check(alloc_device(&gpu->args[1],2*span),"allocate KV cache")) {
        free_host(host);
        return NULL;
    }
    gpu->paired=story_pair!=NULL;
    gpu->args[0]=story_weights;
    gpu->args[2]=gpu->args[1]+span;
    gpu->args[3]=gpu->address+offsetof(StoryCuda,logits);
    gpu->args[4]=gpu->address+offsetof(StoryCuda,tokens);
    gpu->args[10]=story_adapter;
    return gpu;
}

void cuda_story_close(StoryCuda *gpu) {
    if (!gpu || cuda_story_wait()) return;
    check(free_device(gpu->args[1]),"free KV cache");
    check(free_host(gpu),"free arguments");
}

CudaScratch *cuda_worker_detach(void) {
    CudaScratch *work=scratch;
    scratch=NULL;
    return work;
}

int cuda_worker_start(CudaScratch *reuse) {
    if (scratch) return reuse!=NULL;
    if (check(current(ctx),"activate worker")) return 1;
    if (reuse) scratch=reuse;
    else {
        unsigned long addr;
        if (check(alloc_device(&addr,sizeof(CudaScratch)),"Qwen4 workspace")) return 1;
        scratch=(CudaScratch *)addr;
    }
    return 0;
}

int cuda_staged(void) {
    const char *s=getenv("CFLLM_CUDA_STAGED");
    return s && !strcmp(s,"1");
}

int cuda_start(void) {
    int status=open_device(1);
    if (status) return status;
    if (cuda_worker_start(NULL)) return 1;
    for (int i=0; i<127; i++) {
        int e=i/8;
        fp8[i]=ldexp((i%8)+(e ? 8 : 0),e ? e-10 : -9);
    }
    unsigned invalid=0x7fc00000u;
    for (int i=127; i<256; i++) memcpy(fp8+i,&invalid,4);
    const char *route=getenv("CFLLM_CUDA_ROUTE");
    if (route && !strcmp(route,"1")) {
#ifdef CFLLM_PTX_qroute
        if (LOAD_KERNEL(qroute,qroute)) return 1;
        fprintf(stderr,"Qwen4 CUDA routing enabled (FP32 softmax and shared activation)\n");
#else
        fprintf(stderr,"Qwen4 CUDA routing requires CFabric with cf_cuda_route.h\n");
        return 1;
#endif
    }
    return LOAD_KERNEL(peaks,peaks) ||
           LOAD_KERNEL(qcopy,qcopy) ||
           LOAD_KERNEL(mtpbank,mtpbank) ||
           LOAD_KERNEL(qscore16,qscore16) ||
           LOAD_KERNEL(qscoretile,qscoretile) ||
           LOAD_KERNEL(qscore,qscore) ||
           LOAD_KERNEL(swiglu,swiglu) ||
           LOAD_KERNEL(draft,draft) ||
           LOAD_KERNEL(draftconv,draftconv) ||
           LOAD_KERNEL(draftnorm,draftnorm) || LOAD_KERNEL(draftrope,draftrope) ||
           LOAD_KERNEL(qrope,qrope) || LOAD_KERNEL(attention,attention) ||
           LOAD_KERNEL(attnmerge,attnmerge) ||
           LOAD_KERNEL(tiles[1],bf16) ||
           LOAD_KERNEL(tiles[2],prefill2) ||
           LOAD_KERNEL(tiles[3],prefill3) ||
           LOAD_KERNEL(tiles[4],prefill) ||
           LOAD_KERNEL(tiles[5],prefill5) ||
           LOAD_KERNEL(tiles[6],prefill6) ||
           LOAD_KERNEL(tiles[7],prefill7) ||
           LOAD_KERNEL(tiles[8],prefill8) ||
           LOAD_KERNEL(split4,split4) ||
           LOAD_KERNEL(split8,split8) ||
           LOAD_KERNEL(split24,split24) ||
           LOAD_KERNEL(promptproj,promptproj) ||
           LOAD_KERNEL(ple,ple) ||
           LOAD_KERNEL(hcres,hcres) ||
           LOAD_KERNEL(hcdown,hcdown) ||
           LOAD_KERNEL(hcdown8,hcdown8) ||
           LOAD_KERNEL(hcfull,hcfull) ||
           LOAD_KERNEL(experts,experts) ||
           LOAD_KERNEL(expertdown,expertdown) ||
           grouped_kernels() ||
           LOAD_KERNEL(expertmix,expertmix) ||
           LOAD_KERNEL(deltaconv,deltaconv) ||
           LOAD_KERNEL(delta,delta) || LOAD_KERNEL(replay,replay) ||
           LOAD_KERNEL(gate,gate) || LOAD_KERNEL(hcmix,hcmix);
}

// The driver copies inline PTX parameters at launch. Pointees still
// belong to the stream until the last consumer completes.
static int enqueue_grid(void *fn,void *args,unsigned x,unsigned y,unsigned z,unsigned threads,void *stream) {
    unsigned long globals=0;
    void *params[]={args,&globals};
    return check(launch(fn,x,y,z,threads,1,1,0,stream,params,NULL),"launch");
}

static int enqueue_values(void *fn,void *args,unsigned blocks,unsigned threads,void *stream) {
    return enqueue_grid(fn,args,blocks,1,1,threads,stream);
}

// The pointer ABI copies only the address of the live argument array.
static int enqueue(void *fn,unsigned long *args,unsigned blocks,unsigned threads,void *stream) {
    return enqueue_values(fn,&args,blocks,threads,stream);
}

// Inkling uses explicit VRAM allocations on discrete cards. Keep the
// argument vector, group descriptors and inputs in one pinned transfer.
// The single decoder owns this staging area for the life of the process.
enum { INK_INPUTS=8*3072, INK_OUTPUTS=201024 };
typedef struct {
    unsigned long args[5],groups[4*CUDA_PROJECTIONS];
    float x[INK_INPUTS],y[INK_OUTPUTS];
} InkStage;
static InkStage *ink_host;
static unsigned long ink_device;
static void *ink_kernel;
int cuda_ink_start(void) {
    if (open_device(0) || LOAD_KERNEL(ink_kernel,inkproj)) return 1;
    return check(alloc_host((void **)&ink_host,sizeof(InkStage),0),"Inkling staging") ||
           check(alloc_device(&ink_device,sizeof(InkStage)),"Inkling scratch");
}

size_t cuda_ink_capacity(void) {
    size_t available,total;
    size_t reserve=384ULL<<20;
    if (check(ink_memory(&available,&total),"Inkling free memory")) return 0;
    return available>reserve ? available-reserve : 0;
}

int cuda_ink_upload(const void *src,size_t bytes,void **result) {
    unsigned long device;
    if (check(current(ctx),"Inkling worker") ||
        check(alloc_device(&device,bytes),"Inkling weights")) return 1;
    if (check(upload(device,src,bytes),"Inkling upload") ||
        check(sync_stream(NULL),"Inkling publish")) {
        free_device(device);
        return 1;
    }
    *result=(void *)device;
    return 0;
}

int cuda_ink_project(const float *x,int inputs,const CudaOutput *ops,int count,
                     const unsigned char *indices,int packed,unsigned compact) {
    if (!ink_host || !x || !ops || inputs<1 || inputs>8 || count<1 || count>CUDA_PROJECTIONS) return 1;
    int cols=ops[0].cols,total=0;
    if (cols<128 || cols%128 || cols>INK_INPUTS/inputs) return 1;
    for (int i=0;i<count;i++) {
        unsigned row=indices ? indices[i] : 0;
        if (row>=inputs || !ops[i].weights || !ops[i].out || ops[i].cols!=cols ||
            ops[i].rows<1 || ops[i].rows>INK_OUTPUTS-total) return 1;
        total+=ops[i].rows;
        unsigned long *g=ink_host->groups+4*i;
        g[0]=total;
        g[1]=(unsigned long)ops[i].weights;
        g[2]=row*cols;
        g[3]=packed ? ((compact>>i)&1 ? 34 : 40) : 0;
    }
    unsigned long *a=ink_host->args;
    a[0]=ink_device+offsetof(InkStage,groups);
    a[1]=ink_device+offsetof(InkStage,x);
    a[2]=ink_device+offsetof(InkStage,y);
    a[3]=total;
    a[4]=cols;
    size_t bytes=inputs*cols*sizeof(float);
    memcpy(ink_host->x,x,bytes);
    if (check(ink_send(ink_device,ink_host,offsetof(InkStage,x)+bytes,WORKER_STREAM),"Inkling inputs")) return 1;
    int failed=enqueue(ink_kernel,(unsigned long *)ink_device,(total+3)/4,128,WORKER_STREAM) ||
               check(ink_recv(ink_host->y,a[2],total*sizeof(float),WORKER_STREAM),"Inkling outputs");
    if (check(sync_stream(WORKER_STREAM),"Inkling group") || failed) return 1;
    int offset=0;
    for (int i=0;i<count;i++) {
        memcpy(ops[i].out,ink_host->y+offset,ops[i].rows*sizeof(float));
        offset+=ops[i].rows;
    }
    return 0;
}

int cuda_story_launch(StoryCuda *gpu, int start, int prompt, int end, int sample,int rows,int paired) {
    if (rows<259 || rows>512) return 1;
    if (paired && (!gpu->paired || start<0 || start>510)) return 1;
    gpu->args[5]=start;
    gpu->args[6]=prompt;
    gpu->args[7]=end;
    gpu->args[8]=sample;
    gpu->args[9]=rows;
    return enqueue(paired ? story_pair : story,(unsigned long *)gpu->address,1,512,WORKER_STREAM);
}

int cuda_story_wait(void) {
    return check(sync_stream(WORKER_STREAM),"synchronize Stories");
}

// Poll while this worker has a core to itself. Two consecutive intervals
// with heavy preemption distinguish CPU contention from a gap between
// requests. Block during GPU waits for half a second, then probe again.
static void adapt_wait(void) {
#ifdef __linux__
    static _Thread_local int calls, delayed, disabled;
    static _Thread_local double wall, cpu, until;
    if (disabled || ++calls<32) return;
    calls=0;
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC,&t)) return;
    double now=t.tv_sec+t.tv_nsec*1e-9;
    if (now<until) return;
    // CFabric's Linux headers omit this clock ID.
#ifndef CLOCK_THREAD_CPUTIME_ID
#define CLOCK_THREAD_CPUTIME_ID 3
#endif
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t)) return;
    double used=t.tv_sec+t.tv_nsec*1e-9;
    int busy=wall && !until && used-cpu < .75*(now-wall);
    wall=now;
    cpu=used;
    delayed=busy ? delayed+1 : 0;
    if (!until && delayed<2) return;
    // CUstreamAttrValue is a 64-byte union. Only the synchronization
    // policy of this worker's per-thread stream changes.
    enum { SYNC_POLICY=3, SPIN=2, BLOCKING=4 };
    unsigned long attr[8]={until ? SPIN : BLOCKING};
    if (stream_attribute(WORKER_STREAM,SYNC_POLICY,attr)) disabled=1;
    until=until ? 0 : now+.5;
#endif
}

// CFabric kernels dereference their argument arrays on device. Keep every
// array alive through the stream wait, including after a later launch fails.
static int finish(int failed) {
    if (check(sync_stream(WORKER_STREAM),"synchronize Qwen4") || failed) return 1;
    if (stream_attribute) adapt_wait();
    return 0;
}

static int run(void *fn,unsigned long *args,unsigned blocks,unsigned threads) {
    return finish(enqueue(fn,args,blocks,threads,WORKER_STREAM));
}

void cuda_free_tiles(void *allocation) {
    if (allocation) check(free_device((unsigned long)allocation),"release BF16 tiles");
}

int cuda_pack(const CudaPack *ops,int count,void **allocation) {
    if (!scratch || !ops || count<1 || count>CUDA_PACK_LIMIT || !allocation || *allocation) return 1;
    unsigned long size=0, args[CUDA_PACK_LIMIT][3];
    for (int i=0; i<count; i++) {
        const CudaPack *op=ops+i;
        unsigned long words=(unsigned long)op->rows*op->cols;
        if (!op->src || ((unsigned long)op->src&3) || !op->packed ||
            op->rows<1 || op->rows%64 || op->cols<1 || op->cols%16 ||
            words>0xffffffffUL) return 1;
        size+=words*2;
    }
    if (!packer) {
#ifdef CFLLM_PTX_promptqkv
        if (LOAD_KERNEL(promptqkv[2],prompt16) || LOAD_KERNEL(promptqkv[3],promptqkv)) return 1;
#ifdef CFLLM_PTX_prompt48
        if (LOAD_KERNEL(promptqkv[4],prompt32) || LOAD_KERNEL(promptqkv[5],prompt40) ||
            LOAD_KERNEL(promptqkv[6],prompt48)) return 1;
#endif
#endif
        if (LOAD_KERNEL(tiled,tiled) || LOAD_KERNEL(hctiled,hctiled) || LOAD_KERNEL(packer,pack)) return 1;
#if defined(CFLLM_TUNED) && defined(CFLLM_PTX_tiled_scalar)
        if (use_tile_profile && LOAD_KERNEL(scalar_tile,tiled_scalar)) use_tile_profile=0;
#endif
    }
    unsigned long dest;
    if (check(alloc_device(&dest,size),"allocate BF16 tiles")) return 1;
    // Keep every launch record live through a single stream wait. Publish
    // the views only after the last conversion has completed.
    unsigned long offset=0;
    int failed=0;
    for (int i=0; i<count; i++) {
        const CudaPack *op=ops+i;
        unsigned long words=(unsigned long)op->rows*op->cols;
        args[i][0]=(unsigned long)op->src;
        args[i][1]=dest+offset;
        args[i][2]=op->cols;
        if (enqueue(packer,args[i],words/1024,128,WORKER_STREAM)) { failed=1; break; }
        offset+=words*2;
    }
    if (finish(failed)) { cuda_free_tiles((void *)dest); return 1; }
    for (int i=0; i<count; i++) *ops[i].packed=(void *)args[i][1];
    *allocation=(void *)dest;
    return 0;
}

static int enqueue_tiled(int n,const float *x,const void *packed,float *y,int rows,int cols) {
    unsigned long args[]={(unsigned long)x,(unsigned long)packed,(unsigned long)y,rows,cols,n};
#ifdef CFLLM_TUNED
    if (use_tile_profile) {
        for (int i=0;i<sizeof(tile_choices)/sizeof(tile_choices[0]);i++) {
            const TileChoice *t=tile_choices+i;
            if (t->rows==rows && t->cols==cols && t->batch==n) {
                unsigned blocks=(rows/16*32+t->threads-1)/t->threads;
                return enqueue_values(t->scalar ? scalar_tile : tiled,args,blocks,t->threads,WORKER_STREAM);
            }
        }
    }
#endif
    return enqueue_values(tiled,args,rows/64,128,WORKER_STREAM);
}

static int prompt_rows(int n) {
    return n>EXPERT_ROWS && n<=EXPERT_BATCH;
}

int cuda_prompt_qkvz(int n,const float *x,const void *packed,const void *z,float *qkvz) {
    if (!prompt_rows(n) || n%EXPERT_ROWS || !tiled || !x || !packed || !z || !qkvz || ((unsigned long)x&7) ||
        (((unsigned long)packed|(unsigned long)qkvz)&3) ||
        (unsigned long)z-(unsigned long)packed!=8192UL*2048*2) return 1;
    if (!promptqkv[2]) return enqueue_tiled(n,x,packed,qkvz,12288,2048);
    // Each grid shares the packed weights across two to six tiles.
    // Leave at least two tiles for the next grid, including at 56 rows.
    int limit=promptqkv[6] ? 6 : 3;
    for (int i=0; i<n;) {
        int tiles=(n-i)/EXPERT_ROWS;
        if (tiles==limit+1) tiles=limit-1;
        else if (tiles>limit) tiles=limit;
        void *fn=promptqkv[tiles];
        unsigned long args[]={(unsigned long)(x+i*2048),(unsigned long)packed,(unsigned long)(qkvz+i*12288)};
        if (enqueue_values(fn,args,12288/64,128,WORKER_STREAM)) return finish(1);
        i+=tiles*EXPERT_ROWS;
    }
    return 0;
}

int cuda_mtp_bank(const void *weights,const float *x,float *out,const int *top,int down) {
    if (!weights || ((unsigned long)weights&3) || !x || !out || !top || (down!=0 && down!=1)) return 1;
    for (int i=0; i<8; i++) if (top[i]<0 || top[i]>=256) return 1;
    unsigned long args[]={(unsigned long)weights,(unsigned long)x,(unsigned long)out,(unsigned long)top,down};
    return run(mtpbank,args,down ? 4096 : 2048,128);
}

static int score_tile(void *fn,int n,const float *q,const float *keys,float *scores,int stride,const int *groups) {
    if (!q || !keys || !scores || !groups || n<1 || n>8 || stride<1 || stride>262144) return 1;
    int max=0;
    for (int i=0; i<n; i++) {
        if (groups[i]<1 || groups[i]>stride) return 1;
        if (max<groups[i]) max=groups[i];
    }
    if (n==1 && fn==qscoretile) return cuda_qscore(q,keys,scores,max);
    unsigned long args[]={(unsigned long)q,(unsigned long)keys,(unsigned long)scores,
                          stride,(unsigned long)groups,n,max};
    // Four warps per block, four index keys per warp in both tiled kernels.
    return run(fn,args,(max+15)/16,128);
}

int cuda_qscore_tile(int n,const float *q,const float *keys,float *scores,int stride,const int *groups) {
    return score_tile(qscoretile,n,q,keys,scores,stride,groups);
}

int cuda_qscore16(int n,const float *q,const float *keys,float *scores,int stride,const int *groups) {
    return score_tile(qscore16,n,q,keys,scores,stride,groups);
}

int cuda_qscore(const float *q,const float *keys,float *scores,int groups) {
    if (!q || !keys || !scores || groups<1 || groups>262144) return 1;
    unsigned long args[]={(unsigned long)q,(unsigned long)keys,(unsigned long)scores,groups};
    return run(qscore,args,(groups+3)/4,128);
}

static int pair(void *first,unsigned long *a,int blocks,void *second,unsigned long *b,int next) {
    int failed=enqueue(first,a,blocks,128,WORKER_STREAM);
    if (!failed && second) failed=enqueue(second,b,next,128,WORKER_STREAM);
    return finish(failed);
}

static int valid_dense(const void *w,int rows,int cols) {
    return w && rows>0 && cols>0 && !(cols%256) && !((unsigned long)w&3);
}

static int gemv(void *kernel_fn,const void *w,const float *x,float *y,int rows,int cols) {
    if (!x || !y || !valid_dense(w,rows,cols)) return 1;
    unsigned long args[]={(unsigned long)w,(unsigned long)x,(unsigned long)y,rows,cols};
    return run(kernel_fn,args,(rows+3)/4,128);
}

// The two-channel grid must never straddle a matrix boundary. Each
// 128-output strip uses 64 warps for the first four tokens and, on
// longer tiles, 64 more for the last four. Partial tiles benefit most
// on long reductions such as DeltaNet output and DFlash2 context.
// Large vocabulary projections favor reading each weight only once.
static int enqueue_dense(int n,unsigned long *args,unsigned long boundaries) {
    unsigned rows=args[3];
    if (n>8) {
        if (!prompt_rows(n) || rows>12288) return 1;
        int split=!(boundaries&1) && !(args[1]&7);
        unsigned windows=split ? (n+3)/4 : (n+7)/8;
        unsigned long tile[]={args[0],args[1],args[2],rows,args[4],n};
        unsigned blocks=((rows+127)/128)*(split ? 64 : 32)*windows;
        return enqueue_values(split ? split24 : promptproj,tile,blocks,split ? 64 : 128,WORKER_STREAM);
    }
    if (n>=4 && rows>=64 && rows<=12288 && !(boundaries&1) && !(args[1]&7)) {
        if (n==4) return enqueue_values(split4,args,(rows+3)/4,64,WORKER_STREAM);
        if (n==8 || args[4]>=4096 || (n>=6 && args[4]>=2048)) {
            unsigned long tile[]={args[0],args[1],args[2],rows,args[4],n};
            return enqueue_values(split8,tile,((rows+127)/128)*64,64,WORKER_STREAM);
        }
    }
    return enqueue(tiles[n],args,(rows+3)/4,128,WORKER_STREAM);
}

static int enqueue_projection(int n,const float *x,const CudaOutput *op,unsigned long *a) {
    a[0]=(unsigned long)op->weights;
    a[1]=(unsigned long)x;
    a[2]=(unsigned long)op->out;
    a[3]=op->rows;
    a[4]=op->cols;
    return enqueue_dense(n,a,op->rows);
}

// The GPU already returned the best ID in each 512-token slice. Reuse
// these scores without another grid or a host scan of the full logits.
static void head_hints(const float *scores,int count,int *hints) {
    int rank[HEAD_HINTS];
    int used=head_rank(scores,count,rank,HEAD_HINTS);
    for (int i=0; i<HEAD_HINTS; i++)
        hints[i]=i<used ? (int)scores[HEAD_ROWS*HEAD_PARTS+rank[i]] : -1;
}

int cuda_head(int n,const void *weights,const float *x,int vocab,float *logits,
              int *best,float *maxima,const int *pages,int *hints) {
    if (n<1 || n>HEAD_ROWS || !x || !logits || vocab>HEAD_SLICE*HEAD_PARTS ||
        !valid_dense(weights,vocab,2048)) return 1;
    CudaOutput projection={weights,logits,vocab,2048};
    unsigned long args[5];
    float winners[2*HEAD_ROWS*HEAD_PARTS];
    unsigned long b[]={(unsigned long)logits,(unsigned long)winners,vocab};
    // All descriptors stay live until the peak reduction drains the stream.
    unsigned long selected[]={(unsigned long)weights,(unsigned long)logits,(unsigned long)pages};
    if (pages) {
        args[0]=(unsigned long)selected;
        args[1]=(unsigned long)x;
        args[2]=0;
        args[3]=vocab;
        args[4]=0;
        if (enqueue(tiles[n],args,(vocab+3)/4,128,WORKER_STREAM)) return finish(1);
    } else if (enqueue_projection(n,x,&projection,args)) return finish(1);
    if (run(peaks,b,n*(HEAD_PARTS/4),128)) return 1;
    int count=(vocab+HEAD_SLICE-1)/HEAD_SLICE;
    for (int r=0; r<n; r++) {
        int first=r*HEAD_PARTS, chosen=first;
        for (int i=first; i<first+count; i++) {
            if (!(winners[i]>-1e20f && winners[i]<1e20f)) return 1;
            if (winners[i]>winners[chosen]) chosen=i;
        }
        if (best) best[r]=(int)winners[HEAD_ROWS*HEAD_PARTS+chosen];
        if (maxima) memcpy(maxima+first,winners+first,count*sizeof(float));
        if (hints) head_hints(winners+first,count,hints+r*HEAD_HINTS);
    }
    return 0;
}

static int valid_filter(const CudaDraftFilter *f) {
    return f && f->base && f->coeff && f->residual && valid_dense(f->weights,512,2048);
}

static int enqueue_filter(int n,const CudaDraftFilter *f,const float *x,int add,unsigned long *args) {
    args[0]=(unsigned long)x;
    args[1]=(unsigned long)(f->base+add*4096);
    args[2]=(unsigned long)(f->coeff+add*256);
    args[3]=(unsigned long)(add ? f->residual : scratch->hidden);
    args[4]=add;
    return enqueue(draftconv,args,n*16,128,WORKER_STREAM);
}

static int draft_input(int n,const CudaDraftFilter *f,const float *x,unsigned long *args) {
    CudaOutput coeff={f->weights,f->coeff,512,2048};
    return enqueue_projection(n,x,&coeff,args) || enqueue_filter(n,f,x,0,args+5);
}

typedef struct {
    unsigned long attention[5], projection[5], filter[5];
} DraftAttention;

static int enqueue_draft_attention(int n,int pos,const float *queries,const float *keys,
                                   const float *values,float *out,const CudaOutput *projection,
                                   const CudaDraftFilter *filter,DraftAttention *args) {
    if (!out) out=scratch->hidden;
    unsigned long a[]={(unsigned long)queries,(unsigned long)keys,(unsigned long)values,
                       (unsigned long)out,pos};
    memcpy(args->attention,a,sizeof(a));
    return enqueue(draft,args->attention,n*16,128,WORKER_STREAM) ||
           (projection && enqueue_projection(n,out,projection,args->projection)) ||
           (filter && enqueue_filter(n,filter,projection->out,1,args->filter));
}

int cuda_draft_attention(int n,int pos,const float *queries,const float *keys,
                         const float *values,float *out,const CudaOutput *projection,
                         const CudaDraftFilter *filter) {
    if (n<1 || n>8 || pos<0 || !queries || !keys || !values || (!out && !projection)) return 1;
    if (projection && (!projection->out || projection->cols!=2048 ||
        !valid_dense(projection->weights,projection->rows,2048))) return 1;
    if (filter && (!valid_filter(filter) || !projection || projection->rows!=2048 ||
                   projection->out==filter->residual)) return 1;
    DraftAttention args;
    return finish(enqueue_draft_attention(n,pos,queries,keys,values,out,projection,filter,&args));
}

static int valid_group(int n,const float *x,const CudaOutput *ops,int count) {
    if (!x || !ops || n<1 || (n>8 && !prompt_rows(n)) || count<1 || count>CUDA_PROJECTIONS) return 0;
    unsigned long total=0;
    for (int i=0; i<count; i++) {
        if (ops[i].cols!=ops[0].cols || !ops[i].out ||
            !valid_dense(ops[i].weights,ops[i].rows,ops[i].cols)) return 0;
        if (!(i%4)) total=0;
        total+=ops[i].rows;
        if (total>(n>8 ? 12288UL : 0x7fffffffUL)) return 0;
    }
    return 1;
}

// A grid concatenates up to four matrices. The caller retains the
// argument tables until the last consumer finishes.
enum { GROUPS=(CUDA_PROJECTIONS+3)/4 };
typedef struct {
    unsigned long groups[GROUPS][12], params[GROUPS][5];
} ProjectionBatch;

static int enqueue_group(int n,const float *x,const CudaOutput *ops,int count,ProjectionBatch *batch) {
    for (int first=0; first<count; first+=4) {
        unsigned long *group=batch->groups[first/4];
        unsigned long *a=batch->params[first/4];
        unsigned long end=0;
        for (int j=0; j<4; j++) {
            if (first+j<count) {
                const CudaOutput *op=ops+first+j;
                end+=op->rows;
                group[4+j]=(unsigned long)op->weights;
                group[8+j]=(unsigned long)op->out;
            }
            group[j]=end;
        }
        a[0]=(unsigned long)group;
        a[1]=(unsigned long)x;
        a[2]=0;
        a[3]=end;
        a[4]=ops[0].cols;
        if (enqueue_dense(n,a,group[0]|group[1]|group[2]|group[3])) return 1;
    }
    return 0;
}

typedef struct {
    ProjectionBatch batch;
    unsigned long input[10], activation[3], down[5], output[5];
} DraftMlp;

// Only draft proposals use the PTX exponential. Target scoring and
// acceptance keep their original arithmetic, including host expf.
static int enqueue_draft_mlp(int n,float *x,const void *gate,const void *up,const void *down,
                             const CudaDraftFilter *filter,DraftMlp *args) {
    float *a=scratch->work.draft[0], *b=scratch->work.draft[1];
    CudaOutput ops[]={{gate,a,6144,2048},{up,b,6144,2048}};
    float *rows=filter ? scratch->hidden : x;
    CudaOutput projection={down,rows,2048,6144};
    args->activation[0]=(unsigned long)a;
    args->activation[1]=(unsigned long)b;
    args->activation[2]=n*6144;
    return (filter && draft_input(n,filter,x,args->input)) ||
           enqueue_group(n,rows,ops,2,&args->batch) ||
           enqueue(swiglu,args->activation,n*48,128,WORKER_STREAM) ||
           enqueue_projection(n,a,&projection,args->down) ||
           (filter && enqueue_filter(n,filter,rows,1,args->output));
}

int cuda_draft_mlp(int n,float *x,const void *gate,const void *up,const void *down,
                   const CudaDraftFilter *filter) {
    if (!scratch || n<1 || n>8 || !x || !valid_dense(gate,6144,2048) ||
        !valid_dense(up,6144,2048) || !valid_dense(down,2048,6144) ||
        (filter && !valid_filter(filter))) return 1;
    DraftMlp args;
    return finish(enqueue_draft_mlp(n,x,gate,up,down,filter,&args));
}

// Descriptor memory is read asynchronously. Give every grid its own
// argument space through the final wait, even when a later launch fails.
typedef struct {
    unsigned long input[3], post[3], filter[10], rope[6];
    ProjectionBatch qkv;
    DraftAttention attention;
    DraftMlp mlp;
} DraftLaunch;

static int draft_normalize(int n,const CudaDraftFilter *filter,const float *scale,unsigned long *args) {
    args[0]=(unsigned long)filter->residual;
    args[1]=(unsigned long)scale;
    args[2]=(unsigned long)scratch->mixed;
    return enqueue(draftnorm,args,n,256,WORKER_STREAM);
}

int cuda_draft_context(int n,const float *taps,const void *fc,const float *context,
                       const CudaOutput *kv,const float **norm,const float *cosine,const float *sine) {
    if (!scratch || !taps || !context || !norm || !cosine || !sine ||
        !valid_dense(fc,2048,10240) || !valid_group(n,scratch->hidden,kv,2*DRAFT_LAYERS)) return 1;
    unsigned long views[2*DRAFT_LAYERS];
    for (int i=0;i<DRAFT_LAYERS;i++) {
        if (!norm[i] || kv[2*i].rows!=256 || kv[2*i+1].rows!=256 || kv[2*i].cols!=2048) return 1;
        views[2*i]=(unsigned long)kv[2*i].out;
        views[2*i+1]=(unsigned long)norm[i];
    }
    CudaOutput projection={fc,scratch->hidden,2048,10240};
    unsigned long input[5], scale[]={(unsigned long)scratch->hidden,(unsigned long)context,
                                    (unsigned long)scratch->hidden};
    unsigned long rope[]={0,(unsigned long)views,0,0,(unsigned long)cosine,(unsigned long)sine};
    ProjectionBatch batch;
    return finish(enqueue_projection(n,taps,&projection,input) ||
                  enqueue(draftnorm,scale,n,256,WORKER_STREAM) ||
                  enqueue_group(n,scratch->hidden,kv,2*DRAFT_LAYERS,&batch) ||
                  enqueue(draftrope,rope,n*2*DRAFT_LAYERS,64,WORKER_STREAM));
}

int cuda_draft_layers(int n,int pos,const CudaDraftLayer *layers,
                      const float *cosine,const float *sine,const CudaDraftHead *head) {
    if (!scratch || n<2 || n>8 || pos<0 || !layers || !cosine || !sine ||
        !head || !head->norm || !head->features || !head->logits || !head->peaks ||
        !valid_dense(head->selector,256,2048) || !valid_dense(head->weights,head->vocab,2048) ||
        head->vocab>HEAD_SLICE*HEAD_PARTS) return 1;
    int slot=pos%DRAFT_CAPACITY;
    if (slot+n>DRAFT_CAPACITY) return 1;
    DraftLaunch launch[DRAFT_LAYERS];
    // Queries are consumed before gate/up reuses this workspace. The
    // normalized rows can likewise hold the attention output projection.
    float *q=scratch->work.draft[0], *x=scratch->mixed;
    for (int i=0; i<DRAFT_LAYERS; i++) {
        const CudaDraftLayer *l=layers+i;
        DraftLaunch *a=launch+i;
        if (!l->keys || !l->values || !l->input || !l->post || !l->qnorm || !l->knorm ||
            !valid_filter(&l->attention) || !valid_filter(&l->mlp) ||
            !valid_dense(l->k,256,2048) || !valid_dense(l->v,256,2048) ||
            !valid_dense(l->q,2048,2048) || !valid_dense(l->o,2048,2048) ||
            !valid_dense(l->gate,6144,2048) || !valid_dense(l->up,6144,2048) ||
            !valid_dense(l->down,2048,6144)) return finish(1);
        float *keys=l->keys+slot*256;
        CudaOutput ops[]={{l->k,keys,256,2048},{l->v,l->values+slot*256,256,2048},
                          {l->q,q,2048,2048}};
        CudaOutput out={l->o,x,2048,2048};
        unsigned long rope[]={(unsigned long)q,(unsigned long)keys,(unsigned long)l->qnorm,
                              (unsigned long)l->knorm,(unsigned long)cosine,(unsigned long)sine};
        memcpy(a->rope,rope,sizeof(rope));
        if (draft_normalize(n,&l->attention,l->input,a->input) ||
            draft_input(n,&l->attention,x,a->filter) ||
            enqueue_group(n,scratch->hidden,ops,3,&a->qkv) ||
            enqueue(draftrope,a->rope,n*18,64,WORKER_STREAM) ||
            enqueue_draft_attention(n,pos,q,l->keys,l->values,NULL,&out,&l->attention,&a->attention) ||
            draft_normalize(n,&l->mlp,l->post,a->post) ||
            enqueue_draft_mlp(n,x,l->gate,l->up,l->down,&l->mlp,&a->mlp)) return finish(1);
    }
    // The final residual is ready on this stream. Normalize in place
    // and feed both projections before returning slice peaks to the CPU.
    float *hidden=layers[DRAFT_LAYERS-1].mlp.residual+2048;
    unsigned long norm[]={(unsigned long)hidden,(unsigned long)head->norm,(unsigned long)hidden};
    CudaOutput selector={head->selector,head->features,256,2048};
    unsigned long projection[5];
    if (enqueue(draftnorm,norm,n-1,256,WORKER_STREAM) ||
        enqueue_projection(n-1,hidden,&selector,projection)) return finish(1);
    return cuda_head(n-1,head->weights,hidden,head->vocab,head->logits,
                     NULL,head->peaks,head->pages,NULL);
}

static int enqueue_hcdown(int n,unsigned long *args) {
    // The full grid owns whole tiles. Pass independent by-value
    // pointers to the short grid for the remaining rows.
    unsigned long tail[7];
    if (n>=8 && !(args[2]&7)) {
        if (enqueue_values(hcfull,args,130*(n/8),128,WORKER_STREAM)) return 1;
        int full=n-n%8;
        n-=full;
        if (!n) return 0;
        memcpy(tail,args,sizeof(tail));
        tail[2]+=full*8192*sizeof(float);
        tail[3]+=full*256*sizeof(float);
        tail[4]+=full*4*sizeof(float);
        tail[5]=n;
        args=tail;
    }
    if (n>4 && !(args[2]&7)) {
        return enqueue_values(hcdown8,args,260,128,WORKER_STREAM);
    }
    return enqueue_values(hcdown,args,n>4 ? 520 : 260,128,WORKER_STREAM);
}

// The caller has validated every destination before enqueuing any work.
static int project_group(int n,const float *x,const CudaOutput *ops,int count) {
    if (count==2 && ops[0].cols==8192 && ops[0].rows==256 && ops[1].rows==4) {
        unsigned long a[]={(unsigned long)ops[0].weights,(unsigned long)ops[1].weights,
                           (unsigned long)x,(unsigned long)ops[0].out,(unsigned long)ops[1].out,n,0};
        return finish(enqueue_hcdown(n,a));
    }
    if (count>1) {
        ProjectionBatch batch;
        return finish(enqueue_group(n,x,ops,count,&batch));
    }
    unsigned long args[5];
    if (enqueue_projection(n,x,ops,args)) return finish(1);
    return finish(0);
}

int cuda_project_group(int n,const float *x,const CudaOutput *ops,int count) {
    return n>8 || !valid_group(n,x,ops,count) || project_group(n,x,ops,count);
}

float *cuda_mixed_rows(void) { return scratch->mixed; }

// The projection and four-way reduction share a stream. Only the 2048
// reduced outputs per token are consumed by the CPU.
int cuda_hc_mix(int n,const void *w,const float *low,const float *x,float *out) {
    if (n<1 || n>8 || !low || !x || !out || !valid_dense(w,8192,256)) return 1;
    float *gates=scratch->work.hc.gates;
    CudaOutput projection={w,gates,8192,256};
    unsigned long args[5];
    if (enqueue_projection(n,low,&projection,args)) return finish(1);
    unsigned long b[]={(unsigned long)x,(unsigned long)gates,(unsigned long)out};
    return finish(enqueue_values(hcmix,b,n*16,128,WORKER_STREAM));
}

static int enqueue_mixer(int n,int split,const float *low,const void *packed,
                         const float *x,float *out) {
    if (!split) {
        unsigned long args[]={(unsigned long)low,(unsigned long)packed,
                              (unsigned long)x,(unsigned long)out,n};
        return enqueue_values(hctiled,args,128*((n+7)/8),128,WORKER_STREAM);
    }
    float *gates=scratch->work.hc.gates;
    unsigned long reduce[]={(unsigned long)x,(unsigned long)gates,(unsigned long)out};
    return enqueue_tiled(n,low,packed,gates,8192,256) ||
           enqueue_values(hcmix,reduce,n*16,128,WORKER_STREAM);
}

#ifdef CFLLM_MEASURE_MIXER
int cuda_mixer_trial(int n,int split,const float *low,const void *packed,
                     const float *x,float *out,int repetitions) {
    for (int i=0; i<repetitions; i++)
        if (enqueue_mixer(n,split,low,packed,x,out)) return finish(1);
    return finish(0);
}
#endif

// Keep pointer arguments live until the last consumer drains the stream.
static int route_group(int n,const float *x,const CudaOutput *ops,int percent,CudaRoutes *r) {
    int count=ops[0].rows;
    // The mixer consumes work.hc before the group reuses it for scores
    // and up. Keep batch and activation arguments live through finish().
    ProjectionBatch batch;
    unsigned long select[]={(unsigned long)ops[0].out,(unsigned long)r->ids,
                            (unsigned long)r->weights,(unsigned long)r->widths,
                            n,count,percent,(unsigned long)r->gate};
    unsigned long activate[]={(unsigned long)r->hidden,(unsigned long)ops[3].out,n*512};
    int failed=enqueue_group(n,x,ops,4,&batch);
    if (finish(failed || enqueue_values(qroute,select,(n+3)/4,128,WORKER_STREAM) ||
               enqueue(swiglu,activate,n*4,128,WORKER_STREAM))) return 1;
    for (int t=0; t<n; t++) if (!r->widths[t]) return 1;
    return 0;
}

static int hc_project(int n,const CudaMixer *mix,const CudaOutput *ops,int count,
                      int percent,CudaRoutes *routes) {
    if (n<1 || !mix || (!mix->block && !mix->normalized) || !mix->rows || !mix->scales ||
        !valid_dense(mix->down,256,8192) || !valid_dense(mix->inject,4,8192) ||
        !valid_dense(mix->up,8192,256)) return 1;
    if (n>8 && (!mix->block || !mix->tiled_up ||
                mix->tiled_qkv || routes || count<1 || count>4)) return 1;
    float *rows=mix->rows;
    if (ops || count) {
        if (!valid_group(n,rows,ops,count) || ops[0].cols!=2048) return 1;
    }
    if ((mix->tiled_up || mix->tiled_qkv) && !tiled) return 1;
    if (mix->tiled_qkv || mix->tiled_z || mix->join_qkvz) {
        if (!mix->tiled_qkv || !mix->tiled_z || (count!=4 && count!=2) ||
            ops[0].rows!=8192 || ops[1].rows!=4096) return 1;
        if (mix->join_qkvz &&
            ((unsigned long)mix->tiled_z-(unsigned long)mix->tiled_qkv!=8192UL*2048*2 ||
             ops[1].out!=ops[0].out+8192)) return 1;
    }
    const float *normalized=mix->normalized;
    if (mix->block) {
        if (!mix->residual || !mix->norm || ((unsigned long)mix->norm&1)) return 1;
        // The split attention scratch is idle until after this projection.
        normalized=scratch->work.hc.normalized;
        unsigned long residual[]={(unsigned long)mix->residual,(unsigned long)mix->block,
                                  (unsigned long)mix->scales,(unsigned long)mix->norm,
                                  (unsigned long)normalized};
        if (enqueue_values(hcres,residual,n*4,256,WORKER_STREAM)) return finish(1);
    }
    float *low=scratch->hidden;
    unsigned long down[]={(unsigned long)mix->down,(unsigned long)mix->inject,
                          (unsigned long)normalized,(unsigned long)low,
                          (unsigned long)mix->scales,n,1};
    if (enqueue_hcdown(n,down)) return finish(1);
    // Only the uncompressed up launch borrows its arguments through the wait.
    unsigned long up[5];
    if (mix->tiled_up) {
        int split=0;
#ifdef TILE_SPLIT_MASK
        split=n<=8 && use_tile_profile && (TILE_SPLIT_MASK & (1u<<(n-1)));
#endif
        if (enqueue_mixer(n,split,low,mix->tiled_up,normalized,rows)) return finish(1);
    } else {
        CudaOutput projection={mix->up,scratch->work.hc.gates,8192,256};
        unsigned long reduce[]={(unsigned long)normalized,(unsigned long)projection.out,
                                (unsigned long)rows};
        if (enqueue_projection(n,low,&projection,up) ||
            enqueue_values(hcmix,reduce,n*16,128,WORKER_STREAM)) return finish(1);
    }
    // Consume the same packed matrices for every width including
    // one-token decode. The two 32-row projections remain grouped.
    if (mix->tiled_qkv) {
        // The CPU can compute decay and rate while this same stream
        // produces QKV and Z for the subsequent DeltaNet kernels.
        if (mix->async_qkv && count>2 && project_group(n,rows,ops+2,2)) return 1;
        // Both weights end on a complete tile and share the same K.
        // The convolution and gate kernels consume the joined rows directly.
        int width=mix->join_qkvz ? 12288 : 8192;
        if (enqueue_tiled(n,rows,mix->tiled_qkv,ops[0].out,width,2048) ||
            (!mix->join_qkvz && enqueue_tiled(n,rows,mix->tiled_z,ops[1].out,4096,2048)))
            return finish(1);
        if (mix->async_qkv) return 0;
        ops+=2;
        count-=2;
    }
    if (routes) return route_group(n,rows,ops,percent,routes);
    return count ? project_group(n,rows,ops,count) : finish(0);
}

int cuda_hc_project(int n,const CudaMixer *mix,const CudaOutput *ops,int count) {
    return hc_project(n,mix,ops,count,0,NULL);
}

int cuda_tile_profile(void) { return use_tile_profile; }
int cuda_routing(void) { return qroute!=NULL; }

int cuda_route_project(int n,const CudaMixer *mix,const float *x,const void *router,int count,
                       const void *shared,const void *gate_weights,const void *up,int percent,CudaRoutes *r) {
    if (!qroute || !r || !scratch || percent<0 || percent>100 || count<8 || count>256 ||
        (mix && (mix->rows!=x || mix->tiled_qkv || mix->async_qkv))) return 1;
    r->hidden=scratch->shared_hidden;
    r->gate=scratch->shared_gate;
    r->weights=scratch->route_weights;
    CudaOutput ops[]={{router,scratch->work.router.scores,count,2048},{shared,r->gate,1,2048},
                      {gate_weights,r->hidden,512,2048},{up,scratch->work.router.up,512,2048}};
    if (n>8 || !valid_group(n,x,ops,4)) return 1;
    if (!mix) return route_group(n,x,ops,percent,r);
    return hc_project(n,mix,ops,4,percent,r);
}

int cuda_ple(int n,int start,float *streams,const float *input,float *current,
             float *history,const float *filter) {
    if (n<1 || n>8 || start<0 || start>=9 || !streams || !input || !current ||
        !history || !filter) return 1;
    // Only ambiguous lanes retain the convolution result for host exp().
    // One bit per channel keeps the common path off the CPU.
    unsigned retry[8*256];
    unsigned long args[]={(unsigned long)streams,(unsigned long)input,(unsigned long)current,
                          (unsigned long)history,(unsigned long)filter,(unsigned long)retry,start,n};
    if (run(ple,args,64,128)) return 1;
    for (int j=0; j<n*256; j++) {
        unsigned mask=retry[j];
        while (mask) {
            int i=j*32+__builtin_ctz(mask);
            double z=current[i];
            streams[i]=(double)streams[i]+((double)input[i]+z/(1.0+exp(-z)));
            mask&=mask-1;
        }
    }
    return 0;
}

int cuda_hc_block(int n,const void *down,const void *inject,const void *up,
                  const float *x,float *out,float *scales) {
    CudaMixer mix={down,inject,up,x,out,scales};
    return cuda_hc_project(n,&mix,NULL,0);
}

int cuda_bf16(const void *w,const float *x,float *y,int rows,int cols) {
    return gemv(tiles[1],w,x,y,rows,cols);
}

int cuda_bf16_four(const void *w,const float *x,float *y,int rows,int cols) {
    return gemv(tiles[4],w,x,y,rows,cols);
}

int cuda_experts(int rows, PackedBatch *first, PackedBatch *down, const float *x, float *out) {
    return cuda_expert_mix(rows,first,down,x,out,NULL);
}

int cuda_worker_wait(void) {
    return finish(0);
}

int cuda_copy_delta(DeltaState *dst,const DeltaState *src,int layers) {
    if (!dst || !src || layers<1 || layers>30 || (((unsigned long)dst|(unsigned long)src)&7)) return 1;
    unsigned pairs=layers*sizeof(DeltaState)/8;
    unsigned long args[]={(unsigned long)dst,(unsigned long)src,pairs};
    return enqueue_values(qcopy,args,(pairs+255)/256,256,WORKER_STREAM);
}

// Pack up to four slots per expert. The first is zero-based, subsequent
// 16-bit fields use slot+1 so zero marks the end. Keep the original output slots
// and router reduction order even when a group spans several tokens.
static int group_experts(int rows,const unsigned *widths,const int *ids,unsigned long *routes) {
    unsigned short pending[256]={0};
    int count=0;
    for (int i=0; i<rows; i++) {
        int keep=(widths[i/8]>>((i%8)*4))&15;
        for (int k=0; k<keep; k++) {
            int slot=i*8+k, id=ids[slot];
            if (id<0 || id>=256) return 0;
            if (pending[id]) {
                int index=pending[id]-1;
                unsigned long v=routes[index];
                int shift=(v>>32) ? 48 : (v>>16) ? 32 : 16;
                routes[index]=v|((unsigned long)(slot+1)<<shift);
                if (shift==48) pending[id]=0;
            } else {
                routes[count++]=slot;
                pending[id]=count;
            }
        }
    }
    return count;
}

int cuda_expert_mix(int rows,PackedBatch *first,PackedBatch *down,const float *x,
                    float *out,const ExpertMix *mix) {
    ExpertLaunch local;
    ExpertLaunch *plan=mix && mix->launch ? mix->launch : &local;
    return cuda_expert_plan(rows,x,mix,plan) ||
           cuda_expert_launch(rows,first,down,x,out,mix,plan);
}

int cuda_expert_plan(int rows,const float *x,const ExpertMix *mix,ExpertLaunch *plan) {
    if (rows<1 || rows>EXPERT_BATCH || !x || !plan) return 1;
    int grouped=rows>1 && mix && mix->ids && !((unsigned long)x&7);
    if (rows>EXPERT_ROWS && (!grouped || !prompt_rows(rows))) return 1;
    // Four bits per row. Inactive warps must not touch unbound pointers.
    for (int i=0; i<rows; i+=8) {
        unsigned widths=0x88888888u;
        if (mix && mix->widths) {
            widths=0;
            for (int j=0; j<8 && i+j<rows; j++) {
                int k=mix->widths[i+j];
                if (k!=4 && k!=6 && k!=8) return 1;
                widths|=(unsigned)k<<(j*4);
            }
        }
        plan->widths[i/8]=widths;
    }
    plan->groups=0;
    if (grouped) {
        plan->groups=group_experts(rows,plan->widths,mix->ids,plan->routes);
        if (!plan->groups) return 1;
    }
    return 0;
}

int cuda_expert_launch(int rows,PackedBatch *first,PackedBatch *down,const float *x,
                       float *out,const ExpertMix *mix,ExpertLaunch *slots) {
    if (!slots || rows<1 || (rows>8 && (!prompt_rows(rows) || !slots->groups || !mix)) ||
        (!out && !mix) || (mix && mix->launch && mix->launch!=slots)) return 1;
    if (!out) out=scratch->work.routed;
    unsigned widths=slots->widths[0];
    float *intermediate=scratch->hidden;
    unsigned long a[]={(unsigned long)first->weights,(unsigned long)first->scales,
        (unsigned long)first->factors,(unsigned long)fp8,
        (unsigned long)x,(unsigned long)intermediate,widths};
    unsigned long b[]={(unsigned long)down->weights,(unsigned long)down->scales,
        (unsigned long)down->factors,(unsigned long)fp8,
        (unsigned long)intermediate,(unsigned long)out,widths};
    // Four warps per block. Gate/up emits 512 channels per expert.
    // Down emits 2048 channels, two per warp or four for grouped routes.
    if (!mix) return pair(experts,a,rows*1024,expertdown,b,rows*2048);
    if ((mix->activate && !mix->up) || !mix->hidden || !mix->weights || !mix->gate || !mix->out ||
        !valid_dense(mix->shared_weights,2048,512)) return 1;
    memcpy(slots->down,b,sizeof(b));
    int groups=rows*8;
    int failed;
    void *down_fn=expertdown;
    if (slots->groups) {
        groups=slots->groups;
        a[6]=slots->down[6]=(unsigned long)slots->routes;
        failed=enqueue_values(expertgroup,a,groups*128,128,WORKER_STREAM);
        down_fn=groupdown;
    } else {
        memcpy(slots->first,a,sizeof(a));
        failed=enqueue(experts,slots->first,groups*128,128,WORKER_STREAM);
    }
    unsigned down_blocks=down_fn==groupdown ? 128 : 256;
    if (failed || enqueue(down_fn,slots->down,groups*down_blocks,128,WORKER_STREAM)) return finish(1);
    if (mix->activate) mix->activate(mix->hidden,mix->up,rows*512);
    CudaOutput projection={mix->shared_weights,mix->out,2048,512};
    unsigned long *args=slots->mix;
    args[0]=(unsigned long)out;
    args[1]=(unsigned long)mix->weights;
    args[2]=(unsigned long)mix->gate;
    args[3]=(unsigned long)projection.out;
    args[4]=(unsigned long)slots->widths;
    if (enqueue_projection(rows,mix->hidden,&projection,slots->shared) ||
        enqueue(expertmix,args,rows*16,128,WORKER_STREAM)) return finish(1);
    return mix->launch ? 0 : finish(0);
}

int cuda_qrope(int n,float *queries,float *keys,const void *qn,const void *kn,
               const float *cosine,const float *sine,int pos,int slots,AttentionLaunch *launch) {
    if (n<1 || (n>8 && !prompt_rows(n)) || pos<0 || slots<n || !queries || !keys || !qn || !kn ||
        !cosine || !sine || (((unsigned long)qn|(unsigned long)kn)&1)) return 1;
    unsigned long args[]={(unsigned long)queries,(unsigned long)keys,(unsigned long)qn,
                          (unsigned long)kn,(unsigned long)cosine,(unsigned long)sine,pos,slots};
    if (!launch) return run(qrope,args,n*18,128);
    memcpy(launch->rope,args,sizeof(args));
    if (enqueue(qrope,launch->rope,n*18,128,WORKER_STREAM)) return finish(1);
    return 0;
}

static int valid_projection(const CudaOutput *op) {
    return op && op->out && op->cols==4096 && valid_dense(op->weights,op->rows,op->cols);
}

int cuda_bd_start(void) {
    return LOAD_KERNEL(bdconv,bdconv) || LOAD_KERNEL(bdlocal,bdlocal) ||
           LOAD_KERNEL(bdmemory,bdmemory) || LOAD_KERNEL(bdmerge,bdmerge);
}

int cuda_bd_merge(const void *base,const void *a,const void *b,void *out,int rows,int cols,int rank,int packed) {
    if (!bdmerge || !base || !a || !b || !out || rows<1 || rows>8192 ||
        cols<128 || cols>4096 || cols%128 || (rank==1 ? packed : (rank!=128 || rows%16))) return 1;
    unsigned long args[]={(unsigned long)base,(unsigned long)a,(unsigned long)b,
                          (unsigned long)out,cols,rank,packed};
    return run(bdmerge,args,rows*(cols/128)/(rank==1 ? 1 : 4),128);
}

// The normalized memory read uses the target's gate and output projection.
// All four grids execute on the worker stream before returning to the host.
int cuda_bd_delta(int n,const float *raw,const float *z,const DeltaState *state,
                  const float *filter,const float *cal,const float *norm,float *scales,
                  float *out,const CudaOutput *projection,AttentionLaunch *launch) {
    if (!bdmemory || n<1 || n>8 || !raw || !z || !state || !filter || !cal || !norm ||
        (!out && !projection) || (projection && !valid_projection(projection))) return 1;
    if (!out) out=scratch->hidden;
    float *qkv=scratch->work.partial;
    float *weights=qkv+8192*n;
    unsigned long a[]={(unsigned long)raw,(unsigned long)state->history,(unsigned long)filter,
                       (unsigned long)qkv,n};
    unsigned long b[]={(unsigned long)qkv,(unsigned long)cal,(unsigned long)out,(unsigned long)weights,n,(unsigned long)scales};
    unsigned long c[]={(unsigned long)qkv,(unsigned long)state->memory,(unsigned long)weights,(unsigned long)out,n};
    unsigned long d[]={(unsigned long)out,(unsigned long)z,(unsigned long)norm,4096};
    AttentionLaunch local;
    AttentionLaunch *slots=launch ? launch : &local;
    // The driver reads these arrays through the following routing wait.
    memcpy(slots->first,a,sizeof(a));
    memcpy(slots->first+5,d,sizeof(d));
    memcpy(slots->rope,b,sizeof(b));
    memcpy(slots->second,c,sizeof(c));
    if (enqueue(bdconv,slots->first,64*n,128,WORKER_STREAM) ||
        enqueue(bdlocal,slots->rope,8*n,128,WORKER_STREAM) ||
        enqueue(bdmemory,slots->second,1024,128,WORKER_STREAM) ||
        enqueue(gate,slots->first+5,8*n,128,WORKER_STREAM) ||
        (projection && enqueue_projection(n,out,projection,slots->projection))) return finish(1);
    return launch ? 0 : finish(0);
}

int cuda_delta(int n,float *packed,const void *filter,float *history,float *state,const float *decay,
               const float *rate, const float *z, const float *norm, float *out,
               const DeltaRecord *record,const CudaOutput *projection,AttentionLaunch *launch) {
    if (n<1 || !packed || (!filter)!=(!history) || ((unsigned long)filter&1)) return 1;
    if (n>8 && (!prompt_rows(n) || record || z || out || !projection || projection->rows!=2048)) return 1;
    if (projection && !valid_projection(projection)) return 1;
    if (!out && !projection) return 1;
    if (!out) out=scratch->hidden;
    float *steps=record ? record->steps : NULL;
    DeltaState *last=record ? record->last : NULL;
    if (record && (!steps || (last && !filter))) return 1;
    unsigned qkv_stride=z ? 8192 : 12288;
    unsigned gate_stride=z ? 4096 : 12288;
    if (!z) z=packed+8192;
    unsigned long conv[]={(unsigned long)packed,(unsigned long)filter,(unsigned long)history,n,
                          (unsigned long)steps,qkv_stride,
                          (unsigned long)(last ? last->history : NULL)};
    unsigned long a[]={(unsigned long)packed,(unsigned long)state,(unsigned long)decay,
                       (unsigned long)rate,(unsigned long)out,n,(unsigned long)steps,qkv_stride,
                       (unsigned long)(last ? last->memory : NULL)};
    unsigned long b[]={(unsigned long)out,(unsigned long)z,(unsigned long)norm,gate_stride};
    AttentionLaunch local;
    AttentionLaunch *slots=launch ? launch : &local;
    memcpy(slots->first,a,sizeof(a));
    memcpy(slots->second,b,sizeof(b));
    if ((filter && enqueue_values(deltaconv,conv,64,128,WORKER_STREAM)) ||
        enqueue(delta,slots->first,256,128,WORKER_STREAM) ||
        enqueue(gate,slots->second,8*n,128,WORKER_STREAM)) return finish(1);
    if (projection && enqueue_projection(n,out,projection,slots->projection)) return finish(1);
    return launch ? 0 : finish(0);
}

// Reserve before launching the first layer. No record survives replay or
// rejection, so subsequent requests can reuse the same device allocation.
float *cuda_replay_buffer(int count,int depth) {
    static _Thread_local unsigned long buffer;
    static _Thread_local size_t capacity;
    if (!scratch || count<1 || count>8 || depth<1 || depth>30) return NULL;
    size_t bytes=count*depth*STEP_FLOATS*sizeof(float);
    if (bytes>capacity) {
        if (capacity && check(free_device(buffer),"free replay buffer")) return NULL;
        capacity=0;
        if (check(alloc_device(&buffer,bytes),"allocate replay buffer")) return NULL;
        capacity=bytes;
    }
    return (float *)buffer;
}

int cuda_replay(float *layers,const float *steps,int count,int stride,int depth) {
    if (count<1 || count>7) return 1;
    unsigned long args[]={(unsigned long)layers,(unsigned long)steps,count,stride};
    return run(replay,args,depth*(REPLAY_THREADS/128),128);
}


// Each worker reuses its own stream and bounded split storage.
static int attention_rows(int bidir,int n,const float *queries,const float *keys,const float *values,
                   int length,const int *indices,float *out,const CudaOutput *projection,
                   AttentionLaunch *launch) {
    if (n<1 || !queries || !keys || !values || (!out && !projection) || length<n || length>1048576) return 1;
    if (projection && !valid_projection(projection)) return 1;
    if (n>8 && (bidir || !prompt_rows(n) || !launch || out || projection->rows!=2048)) return 1;
    if (!indices && length>=ATTENTION_STRIDE) return 1;
    // Validate every causal limit before enqueuing the first tile.
    int parts[EXPERT_TILES]={0};
    for (int i=0; i<n; i++) {
        int count=length-n+i+1;
        if (indices) {
            const int *list=indices+i*ATTENTION_STRIDE;
            int limit=bidir ? length : count;
            count=list[0];
            if (count<1 || count>=ATTENTION_STRIDE) return 1;
            for (int t=1; t<=count; t++) if (list[t]<0 || list[t]>=limit) return 1;
        }
        int blocks=(count+ATTENTION_SPLIT-1)/ATTENTION_SPLIT;
        if (blocks>parts[i/8]) parts[i/8]=blocks;
    }
    // Reuse eight-row split scratch in stream order. Keep the merged
    // hidden rows for one output projection over the entire block.
    unsigned long partial=(unsigned long)scratch->work.partial;
    if (!out) out=scratch->hidden;
    AttentionLaunch local;
    AttentionLaunch *slots=launch ? launch : &local;
    for (int i=0; i<n; i+=8) {
        int rows=n-i>8 ? 8 : n-i;
        unsigned long q=(unsigned long)(queries+i*8192);
        unsigned long list=indices ? (unsigned long)(indices+i*ATTENTION_STRIDE) : 0;
        unsigned long a[]={q,(unsigned long)keys,(unsigned long)values,list,partial,parts[i/8],length-n+i+1};
        unsigned long b[]={partial,list,q,(unsigned long)(out+i*4096),parts[i/8],length-n+i+1};
        AttentionLaunch *tile=slots+i/8;
        memcpy(tile->first,a,sizeof(a));
        memcpy(tile->second,b,sizeof(b));
        if (enqueue(attention,tile->first,rows*parts[i/8],128,WORKER_STREAM) ||
            enqueue(attnmerge,tile->second,rows*32,128,WORKER_STREAM)) return finish(1);
    }
    if (projection && enqueue_projection(n,out,projection,slots->projection)) return finish(1);
    return launch ? 0 : finish(0);
}

int cuda_attention(int n,const float *queries,const float *keys,const float *values,
                   int length,const int *indices,float *out,const CudaOutput *projection,
                   AttentionLaunch *launch) {
    return attention_rows(0,n,queries,keys,values,length,indices,out,projection,launch);
}

int cuda_bd_attention(int n,const float *queries,const float *keys,const float *values,
                      int length,const int *indices,const CudaOutput *projection,AttentionLaunch *launch) {
    return !indices || attention_rows(1,n,queries,keys,values,length,indices,NULL,projection,launch);
}

#include "cuda/gemma4.inc"
#include "cuda/flash.inc"

// Synchronous driver for the portable projection path. All kernel parameters,
// weights and activation buffers are device addresses even on discrete GPUs.
#include "linear.h"
static int (*linear_download)(void *,Address,size_t);
static void *linear_fn,*linear_q4,*linear_q5,*linear_q6,*linear_kv,*linear_stage,*linear_wide_fn;
static Address linear_params;
static void *nv_one,*nv_rows;

static int nv_kernels(void) {
#if defined(CFLLM_PTX_nvone110) && defined(CFLLM_PTX_nvrows110)
    // An older driver can reject the architecture-specific PTX.
    void *one,*rows;
    if (sm110() && !load(&one,ptx_nvone110) && !load(&rows,ptx_nvrows110) &&
        !function(&nv_one,one,"cf_nvone110") && !function(&nv_rows,rows,"cf_nvrows110")) return 0;
#endif
    return LOAD_KERNEL(nv_one,nvone) || LOAD_KERNEL(nv_rows,nvrows);
}

static int linear_activate(void) {
    return check(current(ctx),"activate projection context");
}
static int linear_alloc(Address *p,unsigned long size) {
    return check(alloc_device(p,size),"allocate projection buffer");
}
static void linear_release(Address p) { check(free_device(p),"release projection buffer"); }
static int linear_upload(Address p,const void *src,unsigned long size) {
    return check(upload(p,src,size),"upload projection");
}
static int linear_read(void *out,Address p,unsigned long size) {
    return check(linear_download(out,p,size),"download projection");
}
static int linear_launch(int type,Address w,Address s,float factor,int rows,int cols,
                         Address x,Address y,int n) {
    unsigned bits;
    memcpy(&bits,&factor,4);
    Address args[]={w,s,bits,rows,cols,x,y,n,type};
    Address gg[]={w,x,y,rows,cols,n};
    void *fn=linear_fn;
    if (type==LINEAR_NVFP4 && !(cols%256)) fn=n==1 ? nv_one : nv_rows;
    int warps=rows*((n+3)/4);
    if (type==LINEAR_Q4_K || type==LINEAR_Q5_K || type==LINEAR_Q6_K) {
        fn=type==LINEAR_Q4_K ? linear_q4 : type==LINEAR_Q5_K ? linear_q5 : linear_q6;
        if (linear_upload(linear_params,gg,sizeof(gg))) return 1;
        return enqueue(fn,(Address *)linear_params,(warps+3)/4,128,NULL);
    }
    return enqueue_values(fn,args,(warps+3)/4,128,NULL);
}

static void *nv_mma,*nv_pack,*bf_mma,*diff_mma;
static Address nv_scratch;

static int tensor_launch(int type,Address w,Address s,float factor,int rows,int cols,
                         Address x,Address y,int n) {
    int bf16=type==LINEAR_BF16;
    int q4=type==LINEAR_Q4_0 && diff_mma;
    if ((!bf16 && !q4 && type!=LINEAR_NVFP4) || (n<4 && !diff_mma) || rows%32 || cols%128)
        return linear_launch(type,w,s,factor,rows,cols,x,y,n);
    unsigned bits;
    if (bf16) factor=1;
    memcpy(&bits,&factor,4);
    int tiles=(n+15)/16,groups=tiles;
#if CFLLM_MMA_SLOTS >= 2
    groups=(tiles+1)/2;
#endif
    Address pack[]={x,nv_scratch,cols,n,bf16};
    Address args[]={w,s,bits,rows,cols,nv_scratch,y,n};
    return enqueue_values(nv_pack,pack,tiles*(cols/16),128,NULL) ||
        enqueue_values(q4 ? diff_mma : bf16 ? bf_mma : nv_mma,args,groups*(rows/32),128,NULL);
}

int cuda_linear_tensor(LinearDriver *d,Address scratch) {
    if (d->launch!=linear_launch || LOAD_KERNEL(nv_pack,nvpack) || LOAD_KERNEL(bf_mma,bfmma)) return 1;
#if defined(CFLLM_PTX_nvmma110)
    void *module;
    if (!sm110() || load(&module,ptx_nvmma110) || function(&nv_mma,module,"cf_nvmma110"))
#endif
    {
        if (LOAD_KERNEL(nv_mma,nvmma)) return 1;
    }
    nv_scratch=scratch;
    d->launch=tensor_launch;
    return 0;
}

int cuda_linear_grad(Address w,Address sc,float factor,int rows,int cols,Address dy,Address dx,int n) {
    static void *grad;
    if (!grad && LOAD_KERNEL(grad,rowgrad)) return 1;
    unsigned bits;
    memcpy(&bits,&factor,4);
    Address args[]={w,sc,bits,rows,cols,dy,dx,n};
    int threads=(sc ? cols/2 : cols)*((n+3)/4);
    return enqueue_values(grad,args,(threads+127)/128,128,NULL);
}

static int linear_ffstage(Address x,Address extra,Address out,int width,int n,int op,float eps) {
    unsigned bits;
    memcpy(&bits,&eps,4);
    Address args[]={x,extra,out,width,n,op,bits};
    int threads=n*(op<2 ? 32 : width);
    return enqueue_values(linear_stage,args,(threads+127)/128,128,NULL);
}

static int linear_wide_launch(Address q,Address k,Address v,Address out,Address ids,int pos,int n,int stride) {
    Address args[]={q,k,v,out,ids,pos,n,stride};
    int warps=n*(stride==512 ? 16 : 32);
    return enqueue_values(linear_wide_fn,args,warps/4,128,NULL);
}

static int linear_attend(Address q,Address k,Address v,Address out,Address sinks,int pos,int n,int window) {
    Address args[]={q,k,v,out,sinks,pos,n,window};
    int warps=n*(sinks ? 64 : 32);
    return enqueue_values(linear_kv,args,warps/4,128,NULL);
}

static void *kv_parts,*kv_merge;

static int split_attend(Address q,Address k,Address v,Address out,Address sinks,int pos,int n,int window) {
    enum { span=256 };
    if (sinks || window || pos+n<=span) return linear_attend(q,k,v,out,sinks,pos,n,window);
    int parts=(pos+n+span-1)/span;
    if (parts>LINEAR_KV_PARTS) parts=LINEAR_KV_PARTS;
    Address temp=out+4096*n*sizeof(float);
    Address args[]={q,k,v,temp,pos,n,parts,span};
    Address merge[]={temp,q,out,parts,n*32,128,128};
    return linear_upload(linear_params,merge,sizeof(merge)) ||
        enqueue_values(kv_parts,args,n*8*parts,128,NULL) ||
        enqueue(kv_merge,(Address *)linear_params,n*32,128,NULL);
}

int cuda_linear_split(LinearDriver *d) {
    if (d->attend!=linear_attend || LOAD_KERNEL(kv_parts,kvpart) || LOAD_KERNEL(kv_merge,fmerge)) return 1;
    d->attend=split_attend;
    return 0;
}

static int linear_peaks(Address scores,Address winners,int rows) {
    Address args[]={scores,winners,rows};
    int warps=(rows+HEAD_SLICE-1)/HEAD_SLICE;
    return linear_upload(linear_params,args,sizeof(args)) ||
        enqueue(peaks,(Address *)linear_params,(warps+3)/4,128,NULL);
}

// An integrated device with host page tables can read the original
// checkpoint mapping directly. Keep the bounded copy path elsewhere.
int cuda_linear_mapped(void) {
    int device,integrated,pageable,tables;
    return !cuda_staged() && !device_get(&device,0) &&
        !attribute(&integrated,18,device) && integrated &&
        !attribute(&pageable,88,device) && pageable &&
        !attribute(&tables,100,device) && tables;
}

int cuda_linear_peaks(Address scores,Address winners,int rows,int n) {
    static void *fn;
    if (!fn && LOAD_KERNEL(fn,linearpeaks)) return 1;
    Address args[]={scores,winners,rows,n};
    int warps=n*((rows+HEAD_SLICE-1)/HEAD_SLICE);
    return enqueue_values(fn,args,(warps+3)/4,128,NULL);
}

int cuda_linear_driver(LinearDriver *d) {
    if ((!ctx || !upload) && open_device(0)) return 1;
    void *lib=dlopen("libcuda.so.1",RTLD_NOW);
    int (*info)(size_t *,size_t *);
    BIND(info,"cuMemGetInfo_v2")
    BIND(linear_download,"cuMemcpyDtoH_v2")
    size_t available,total;
    if (check(info(&available,&total),"query memory") || nv_kernels() ||
        (!peaks && LOAD_KERNEL(peaks,peaks)) ||
        LOAD_KERNEL(linear_wide_fn,wideattend) || LOAD_KERNEL(linear_stage,ffstage) || LOAD_KERNEL(linear_kv,kvattend) || LOAD_KERNEL(linear_fn,linear) || LOAD_KERNEL(linear_q4,ggq4) ||
        LOAD_KERNEL(linear_q5,ggq5) || LOAD_KERNEL(linear_q6,ggq6) ||
        (!linear_params && linear_alloc(&linear_params,9*sizeof(Address)))) return 1;
    *d=(LinearDriver){available,linear_activate,linear_alloc,linear_release,linear_upload,linear_read,linear_launch,linear_attend,linear_peaks,linear_ffstage,linear_wide_launch};
    return 0;
}

// A diffusion session owns the linear driver and its default stream.
// Only ID and score copies cross the host boundary between iterations.
static void *diff_grid[DIFF_PICK+1],*diff_pack,*diff_project,*diff_norm,*diff_dual;
#ifdef CFLLM_PTX_diffinput
static void *diff_input;
#endif
#ifdef CFLLM_PTX_diffq4
static void *diff_q4,*diff_q4_short;
#endif
int cuda_diff_start(LinearDriver *driver,Address scratch) {
#ifdef CFLLM_PTX_diffinput
    if (LOAD_KERNEL(diff_input,diffinput)) return 1;
#endif
#ifdef CFLLM_PTX_diffq4
    if (LOAD_KERNEL(diff_q4,diffq4) || LOAD_KERNEL(diff_q4_short,diffq4short)) return 1;
#endif
    return cuda_linear_tensor(driver,scratch) || LOAD_KERNEL(diff_mma,diffmma) ||
        LOAD_KERNEL(diff_grid[DIFF_QKV],diffqkv) || LOAD_KERNEL(diff_grid[DIFF_ADD],diffadd) ||
        LOAD_KERNEL(diff_grid[DIFF_GLU],diffglu) || LOAD_KERNEL(diff_norm,diffnorm) ||
        LOAD_KERNEL(diff_pack,diffpack) || LOAD_KERNEL(diff_project,diffproject) ||
        LOAD_KERNEL(diff_grid[DIFF_POINT],diffpoint) || LOAD_KERNEL(diff_grid[DIFF_ATTEND],diffattend) ||
        LOAD_KERNEL(diff_dual,diffdual) || LOAD_KERNEL(diff_grid[DIFF_ROPE],diffrope) || LOAD_KERNEL(diff_grid[DIFF_PICK],diffpick);
}

int cuda_diff_capture(void) {
    if (!stream_new || !stream_drop || !graph_begin || !graph_end || !graph_build ||
        !graph_drop || !graph_free || !graph_run || diff_stream) return 0;
    void *stream;
    if (stream_new(&stream,1)) return 0;
    if (graph_begin(stream,1)) { stream_drop(stream); return 0; }
    diff_stream=stream;
    return 1;
}

void *cuda_diff_finish(int failed) {
    void *graph=NULL,*exec=NULL;
    int rc=graph_end(diff_stream,&graph);
    stream_drop(diff_stream);
    diff_stream=NULL;
    if (!failed && !rc && graph && graph_build(&exec,graph,0)) exec=NULL;
    if (graph) graph_drop(graph);
    return exec;
}

int cuda_diff_replay(void *graph) {
    return check(graph_run(graph,NULL),"replay diffusion layers");
}

void cuda_diff_release(void *graph) {
    if (graph) check(graph_free(graph),"release diffusion graph");
}

int cuda_diff_grid(int op,Address *args,int threads) {
    int width=op==DIFF_PICK ? 256 : 128;
    if (op<0 || op>DIFF_PICK || threads<=0 || threads%width) return 1;
    if (op==DIFF_ATTEND && threads>=64*16*32)
        return enqueue_values(diff_dual,args,threads/(2*width),width,diff_stream);
    return enqueue_values(diff_grid[op],args,threads/width,width,diff_stream);
}

int cuda_diff_wait(void) { return check(sync_stream(NULL),"drain diffusion stream"); }

long cuda_diff_bytes(int rows,int cols,int type) {
#ifdef CFLLM_PTX_diffq4
    if (type==LINEAR_Q4_0) return (long)rows*cols/32*18;
#endif
    return 2L*rows*cols;
}

int cuda_diff_pack(Address w,Address packed,int rows,int cols,int type) {
    Address args[]={w,packed,cols,type};
    int threads=rows*cols/4;
#ifdef CFLLM_PTX_diffq4
    if (type==LINEAR_Q4_0) threads/=4;
#endif
    return enqueue_values(diff_pack,args,threads/256,256,NULL);
}

int cuda_diff_project(Address packed,Address x,Address y,int rows,int cols,int n,int bf16,int parts) {
    if (parts!=1 && parts!=8) return 1;
    Address pack[]={x,nv_scratch,cols,n,bf16};
    Address args[]={packed,nv_scratch,y,rows,cols,n,bf16,parts};
    int tiles=(n+15)/16,groups=tiles,blocks=rows/32;
#if CFLLM_MMA_SLOTS >= 4
    groups=(tiles+1)/2;
    blocks=rows/64;
#endif
    void *fn=diff_project;
    int width=128;
#ifdef CFLLM_PTX_diffq4
    if (!bf16) {
        fn=n<=16 ? diff_q4_short : diff_q4;
        // Two warps per CTA spread the narrow split-K grids over more SMs.
        // Keep four warps for the much wider vocabulary matrix.
        if (parts>1) width=64;
        else blocks/=2;
    }
#endif
#ifdef CFLLM_PTX_diffinput
    return enqueue_grid(diff_input,pack,cols/16,tiles,1,128,diff_stream) ||
        enqueue_grid(fn,args,blocks,parts,groups,width,diff_stream);
#else
    return enqueue_values(nv_pack,pack,tiles*(cols/16),128,diff_stream) ||
        enqueue_values(fn,args,parts*groups*blocks,width,diff_stream);
#endif
}

int cuda_diff_norm(Address x,Address w,Address y,int n,int bf16) {
    Address args[]={x,w,y,bf16};
    return enqueue_values(diff_norm,args,n,256,diff_stream);
}
