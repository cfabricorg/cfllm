#include "../fcuda.h"
#include <pthread.h>
#include <unistd.h>

// One device argument table, updated in stream order. The pinned ring
// keeps up to eight prompt positions in flight without a host fence.
enum { FLASH_QUEUE=8, FLASH_MODES=6, FLASH_PLANS=3*FLASH_MODES, FLASH_LAUNCHES=96*44+8, FLASH_INPUT=4*8192 };
typedef struct {
    float winners[2*HEAD_ROWS*HEAD_PARTS],input[FLASH_INPUT],angle[4*256];
    FAddr args[FLASH_LAUNCHES][12];
} FlashControl;

typedef struct { int op,blocks,threads; } FlashGrid;
typedef struct {
    void *exec;
    int count;
    FlashGrid grid[FLASH_LAUNCHES];
} FlashPlan;

struct FlashGpu {
    FlashControl *host,*device;
    FAddr weights,params;
    int (*put)(FAddr,const void *,size_t,void *);
    int (*get)(void *,FAddr,size_t,void *);
    FlashGrid grid[FLASH_LAUNCHES];
    FlashPlan plan[FLASH_PLANS];
    struct {
        int (*begin)(void *,int);
        int (*end)(void *,void **);
        int (*instantiate)(void **,void *,unsigned long long);
        int (*run)(void *,void *);
        int (*destroy)(void *);
        int (*release)(void *);
    } graph;
    void *fn[FKERNELS];
    int used,bad,borrowed,pending;
    int (*read)(void *,FAddr,size_t);
};

void fg_close(FlashState *s) {
    struct FlashGpu *g=s->gpu;
    if (!g) return;
    if (g->used || g->pending) check(sync_stream(WORKER_STREAM),"drain Flash");
    for (int i=0;i<FLASH_PLANS;i++) if (g->plan[i].exec)
        check(g->graph.release(g->plan[i].exec),"release Flash graph");
    if (s->w) check(free_device((FAddr)s->w),"free Flash workspace");
    if (s->snapshots) check(free_device((FAddr)s->snapshots),"free recurrent snapshots");
    if (g->weights && !g->borrowed) check(free_device(g->weights),"free Flash weights");
    if (g->params) check(free_device(g->params),"free Flash parameters");
    if (g->host) check(free_host(g->host),"free Flash controls");
    free(g);
    s->gpu=NULL;
    s->w=NULL;
    s->snapshots=NULL;
    s->tile_scores=NULL;
}

// Optional, after loading the target. An allocation miss leaves ordinary
// decoding available even on a nearly full device.
void fg_snapshots(FlashState *s,long bytes) {
    FAddr a;
    if (bytes>0 && !alloc_device(&a,bytes)) s->snapshots=(float *)a;
}

int fg_bind(void) { return check(current(ctx),"activate Flash worker"); }

// Pinned output rows follow the control ring. Only the final prompt
// position and generated positions can request these scores.
float *fg_scores(FlashState *s) {
    return (float *)(s->gpu->host+FLASH_QUEUE);
}

// A prediction finishes its stream before the host scores an adapter.
int fg_read_hidden(FlashState *s,const float *src,float *out,int n) {
    return check(s->gpu->read(out,(FAddr)src,n*sizeof(float)),"Flash hidden rows");
}

// Shared page tables still require a CPU fault for each file page.
// Touch disjoint contiguous ranges and join before the first graph.
// No helper, file descriptor or duplicate weight mapping survives load.
typedef struct {
    const volatile unsigned char *data;
    long first,end,page;
} FlashRange;

static void *fg_touch(void *arg) {
    FlashRange *r=arg;
    for (long i=r->first;i<r->end;i+=r->page) (void)r->data[i];
    return NULL;
}

static void fg_prefault(const Flash *m) {
    long page=getpagesize(),pages=(m->size+page-1)/page;
    long cpus=sysconf(_SC_NPROCESSORS_ONLN);
    int lanes=cpus>8 ? 8 : cpus>1 ? cpus : 1;
    while (lanes>1 && m->size/lanes<268435456L) lanes--;
    FlashRange ranges[8];
    pthread_t workers[7];
    int started=0;
    for (int i=0;i<lanes;i++) {
        ranges[i]=(FlashRange){m->map,(pages*i/lanes)*page,(pages*(i+1)/lanes)*page,page};
        if (i+1<lanes && !pthread_create(&workers[started],NULL,fg_touch,&ranges[i])) started++;
        else fg_touch(&ranges[i]);
    }
    for (int i=0;i<started;i++) pthread_join(workers[i],NULL);
}

// Reserve room for every worker before uploading a discrete GPU copy.
// Coherent devices can use the read-only checkpoint mapping directly.
int fg_needs_staging(long weights,long work,int workers) {
    if (open_device(0)) return -1;
    int device,pageable=0,tables=0;
    size_t available,total;
    if (device_get(&device,0) || ink_memory(&available,&total)) return -1;
    if (!attribute(&pageable,88,device) && pageable && !attribute(&tables,100,device) && tables)
        weights=0;
    // Allow room for split attention, launch controls and kernel modules.
    return weights+(work+16L*1024*1024)*workers+64L*1024*1024>available;
}

int fg_open(FlashState *s,long bytes,FlashState *peer) {
    if (!peer && (!ctx || !upload) && open_device(0)) return 1;
    struct FlashGpu *g=calloc(1,sizeof(struct FlashGpu));
    if (!g) return 1;
    s->gpu=g;
    if (peer) {
        memcpy(g->fn,peer->gpu->fn,sizeof(g->fn));
        g->weights=peer->gpu->weights;
        g->borrowed=1;
        g->read=peer->gpu->read;
        g->put=peer->gpu->put;
        g->get=peer->gpu->get;
        g->graph=peer->gpu->graph;
    } else {
        void *lib=dlopen("libcuda.so.1",RTLD_NOW);
        if (!lib) return 1;
        g->put=dlsym(lib,"cuMemcpyHtoDAsync_v2");
        g->get=dlsym(lib,"cuMemcpyDtoHAsync_v2");
        g->read=dlsym(lib,"cuMemcpyDtoH_v2");
        g->graph.begin=dlsym(lib,"cuStreamBeginCapture_v2");
        g->graph.end=dlsym(lib,"cuStreamEndCapture");
        g->graph.instantiate=dlsym(lib,"cuGraphInstantiateWithFlags");
        g->graph.run=dlsym(lib,"cuGraphLaunch");
        g->graph.destroy=dlsym(lib,"cuGraphDestroy");
        g->graph.release=dlsym(lib,"cuGraphExecDestroy");
        if (!g->graph.end || !g->graph.instantiate || !g->graph.run ||
            !g->graph.destroy || !g->graph.release) g->graph.begin=NULL;
        dlclose(lib);
        if (!g->read || !g->put || !g->get) return 1;
        if (!s->model->shape) {
            if (LOAD_KERNEL(g->fn[FNORM],fnorm) || LOAD_KERNEL(g->fn[FVEC],fvec) ||
                LOAD_KERNEL(g->fn[VLINEAR],vlinear) || LOAD_KERNEL(g->fn[VPATCH],vpatch) ||
                LOAD_KERNEL(g->fn[VATTEND],vattend) || LOAD_KERNEL(g->fn[VGRID],vgrid) ||
                LOAD_KERNEL(g->fn[VPOST],vpost)) return 1;
        } else if (LOAD_KERNEL(g->fn[FPROJECT],fproject) || LOAD_KERNEL(g->fn[FBINARY],fbinary) ||
            LOAD_KERNEL(g->fn[FNORM],fnorm) ||
            LOAD_KERNEL(g->fn[FDUAL],fdual) || LOAD_KERNEL(g->fn[FSQ4],fsq4) || LOAD_KERNEL(g->fn[FSQ5],fsq5) ||
            LOAD_KERNEL(g->fn[FSQ6],fsq6) || LOAD_KERNEL(g->fn[FQ8],fq8) ||
            LOAD_KERNEL(g->fn[FROPE],frope) || LOAD_KERNEL(g->fn[FVEC],fvec) ||
            LOAD_KERNEL(g->fn[FSTORE],fstore) || LOAD_KERNEL(g->fn[FATTEND],fattend) ||
            LOAD_KERNEL(g->fn[FMLA],fmla) || LOAD_KERNEL(g->fn[FMERGE],fmerge) ||
            LOAD_KERNEL(g->fn[FROUTE],froute) || LOAD_KERNEL(g->fn[FPEAKS],peaks)) return 1;
        if (s->model->hist[FLASH_I2_S] &&
            (LOAD_KERNEL(g->fn[FQUANT],fquant) || LOAD_KERNEL(g->fn[FTERNARY],fternary))) return 1;
        if (s->model->shape && s->model->shape->family==FLASH_GLM &&
            (LOAD_KERNEL(g->fn[FMLAPAIR],fmlapair) || LOAD_KERNEL(g->fn[FGLU],fglu))) return 1;
        if (s->model->shape &&
            (LOAD_KERNEL(g->fn[FQ4],fq4x4) || LOAD_KERNEL(g->fn[FQ5],fq5x4) ||
             LOAD_KERNEL(g->fn[FQ6],fq6x4) || LOAD_KERNEL(g->fn[FBQ8],fbq8))) return 1;
        if (s->model->shape && s->model->shape->family==FLASH_HYBRID &&
            (LOAD_KERNEL(g->fn[FCONV],fconv) || LOAD_KERNEL(g->fn[FDELTA],fdelta))) return 1;
    }
    void *host;
    FAddr a;
    size_t scores=s->model->shape ? s->model->shape->vocab*sizeof(float) : 0;
    size_t controls=FLASH_QUEUE*sizeof(FlashControl);
    if (scores && s->cap>=4 && !alloc_host(&host,controls+4*scores,CU_MEMHOSTALLOC_DEVICEMAP))
        s->tile_scores=(float *)((FlashControl *)host+FLASH_QUEUE);
    else if (check(alloc_host(&host,controls+scores,CU_MEMHOSTALLOC_DEVICEMAP),"Flash controls")) return 1;
    g->host=host;
    if (check(map_host(&a,host,0),"map Flash controls")) return 1;
    g->device=(FlashControl *)a;
    if (check(alloc_device(&g->params,sizeof(FlashControl)),"Flash parameters")) return 1;
    s->angles=((FlashControl *)g->params)->angle;
    long extra=0;
    if (s->cap>fg_window(s->model->shape)) {
        const FlashShape *p=s->model->shape;
        s->parts=p->family==FLASH_GLM ? (fg_schedule(p,s->cap)==2 ? 32 : 16) : s->cap<128 ? 32 : s->cap<512 ? 64 : 128;
        extra=4L*p->heads*s->parts*(2+(p->family==FLASH_GLM ? 512 : p->head));
    }
    if (s->model->shape && s->cap>=4 && extra<16L*s->model->shape->vocab)
        extra=16L*s->model->shape->vocab;
    if (check(alloc_device(&a,bytes+extra),"Flash workspace")) return 1;
    s->w=(FlashWork *)a;
    s->partial=(float *)(a+bytes);
    if (peer) return 0;
    const Flash *m=s->model;
    int device,pageable=0,tables=0;
    if (check(device_get(&device,0),"Flash device")) return 1;
    if (!attribute(&pageable,88,device) && pageable && !attribute(&tables,100,device) && tables) {
        fg_prefault(m);
        return 0;
    }
    if (check(alloc_device(&g->weights,m->size),"Flash packed weights")) return 1;
    for (long i=0;i<m->size;i+=16777216) {
        long n=m->size-i;
        if (check(upload(g->weights+i,(const char *)m->map+i,n<16777216 ? n : 16777216),"upload Flash")) return 1;
    }
    return check(sync_stream(NULL),"finish Flash weight upload");
}

FAddr fg_weight(FlashState *s,const void *ptr) {
    FAddr base=(FAddr)s->model->map,p=(FAddr)ptr;
    if (s->gpu->weights && p>=base && p-base<(FAddr)s->model->size) return s->gpu->weights+(p-base);
    return p;
}

void fg_launch(FlashState *s,int op,int blocks,int threads,const FAddr *args,int bytes) {
    struct FlashGpu *g=s->gpu;
    if (g->bad) return;
    if (g->used>=FLASH_LAUNCHES || bytes>sizeof(g->host->args[0])) { g->bad=1; return; }
    int i=g->used++;
    memcpy(g->host[g->pending].args[i],args,bytes);
    g->grid[i].op=op;
    g->grid[i].blocks=blocks;
    g->grid[i].threads=threads;
}

void fg_begin(FlashState *s,const float *x) {
    struct FlashGpu *g=s->gpu;
    int rows=s->tile ? 4 : 1;
    int n=rows*s->model->shape->width;
    memcpy(g->host[g->pending].angle,s->angle,rows*s->model->shape->rot*sizeof(float));
    int start=FLASH_INPUT-n;
    memcpy(g->host[g->pending].input+start,x,n*sizeof(float));
    float *dst=s->tile==2 ? s->w->logits : s->w->x;
    FAddr args[]={(FAddr)dst,(FAddr)(((FlashControl *)g->params)->input+start),n,3,0,0,0};
    fg_launch(s,FVEC,(n+255)/256,256,args,sizeof(args));
}

int fg_drain(FlashState *s) {
    struct FlashGpu *g=s->gpu;
    if (!g || !g->pending) return 0;
    g->pending=0;
    return check(sync_stream(WORKER_STREAM),"finish Flash batch");
}

int fg_prefix(FlashState *s,unsigned short *kv,int cap,int n,long stride,int restore) {
    if (fg_drain(s)) return 1;
    for (int l=0;l<s->model->shape->layers;l++) {
        FAddr device=(FAddr)(s->w->cache+l*stride*s->cap);
        unsigned short *host=kv+l*stride*cap;
        size_t bytes=n*stride*sizeof(*kv);
        if (restore ? upload(device,host,bytes) : s->gpu->read(host,device,bytes)) return 1;
    }
    return restore && check(sync_stream(NULL),"restore Flash prefix");
}

// Captured kernels read the same device addresses on every replay.
// The preceding copy supplies the current position, cache offsets and
// inputs. Reuse requires the exact same kernel sequence and dimensions.
static int fg_submit(struct FlashGpu *g,FlashControl *d,FlashPlan *plan) {
    size_t size=g->used*sizeof(FlashGrid);
    if (plan->exec && plan->count==g->used && !memcmp(plan->grid,g->grid,size))
        return check(g->graph.run(plan->exec,WORKER_STREAM),"replay Flash graph");

    enum { CAPTURE_RELAXED=2 };
    int capture=!plan->exec && g->graph.begin && !g->graph.begin(WORKER_STREAM,CAPTURE_RELAXED);
    int bad=0;
    for (int i=0;i<g->used && !bad;i++) {
        FlashGrid *k=g->grid+i;
        bad=enqueue(g->fn[k->op],d->args[i],k->blocks,k->threads,WORKER_STREAM);
    }
    if (!capture) return bad;
    void *graph=NULL;
    int failed=g->graph.end(WORKER_STREAM,&graph);
    if (!bad && !failed) failed=g->graph.instantiate(&plan->exec,graph,0);
    if (graph) check(g->graph.destroy(graph),"destroy Flash graph");
    if (bad) return 1;
    if (failed) {
        plan->exec=NULL;
        g->graph.begin=NULL;
        return fg_submit(g,d,plan);
    }
    memcpy(plan->grid,g->grid,size);
    plan->count=g->used;
    return check(g->graph.run(plan->exec,WORKER_STREAM),"launch Flash graph");
}

int fg_finish(FlashState *s,int *best) {
    struct FlashGpu *g=s->gpu;
    int vocab=best ? s->model->shape->vocab : 0;
    int sample=best && s->sampling;
    int rows=s->tile ? 4 : 1;
    if (best && !sample) {
        FAddr args[]={(FAddr)(s->tile ? s->partial : s->w->logits),(FAddr)g->device->winners,vocab};
        fg_launch(s,FPEAKS,rows*HEAD_PARTS/4,128,args,sizeof(args));
    }
    FlashControl *d=(FlashControl *)g->params;
    FlashControl *h=&g->host[g->pending];
    // Right-align the embeddings so a single step transfers one row only.
    int first=FLASH_INPUT-(s->model->shape ? rows*s->model->shape->width : 0);
    size_t bytes=(char *)(h->args+g->used)-(char *)(h->input+first);
    if (g->bad || check(g->put((FAddr)(d->input+first),h->input+first,bytes,WORKER_STREAM),"Flash arguments")) return 1;
    // Separate short, split and paired attention graphs for each request mode.
    int mode=(s->tile ? 3 : 0)+(sample ? 2 : best ? 1 : 0);
    g->bad=fg_submit(g,d,&g->plan[mode+FLASH_MODES*fg_schedule(s->model->shape,s->pos)]);
    if (sample && !g->bad)
        g->bad=check(g->get(fg_scores(s),(FAddr)(s->tile ? s->partial : s->w->logits),
                            rows*vocab*sizeof(float),WORKER_STREAM),"Flash sampling");
    g->used=0;
    g->pending++;
    // Retain a bounded cancellation interval even when each launch
    // consumes four positions from a long prompt.
    if (!best && !g->bad && g->pending<(s->tile ? FLASH_QUEUE/4 : FLASH_QUEUE)) return 0;
    if (fg_drain(s) || g->bad) return 1;
    if (best && !sample) for (int r=0;r<rows;r++) {
        float *scores=g->host->winners+r*HEAD_PARTS;
        int win=0;
        for (int i=0;i*HEAD_SLICE<vocab;i++) {
            if (!(scores[i]>-1e20f && scores[i]<1e20f)) return 1;
            if (scores[i]>scores[win]) win=i;
        }
        best[r]=(int)scores[HEAD_ROWS*HEAD_PARTS+win];
    }
    return 0;
}

#include "vision.inc"
