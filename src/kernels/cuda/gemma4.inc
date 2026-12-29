// Gemma 4 launch schedule, sharing cuda.c's private driver bindings.
#include "../g4cuda.h"
#include "../ggml.h"
#include "../../models/g4assistant.h"

typedef struct {
    float x[G4_WIDE*G4_D],h[G4_WIDE*G4_D];
    // The output head runs after all layers on this stream. Reuse its
    // storage for wider prompt projections without allocating more VRAM.
    union {
        struct {
            float q[G4_WIDE*G4_HEADS*512],a[G4_WIDE*G4_HEADS*512];
            float gate[G4_WIDE*G4_FF],up[G4_WIDE*G4_FF];
        };
        float logits[G4_BATCH*G4_VOCAB];
    };
    float local[G4_WIDE*256],global[G4_WIDE*512];
    unsigned packed[G4_WIDE*G4_FF/2];
    float cache[];
} G4Work;

// Every enqueued grid reads a distinct record until the tile completes.
// Prefill uses four packs and at most fourteen other grids per layer.
// Global layers skip V. Wide global tiles add two attention grids on
// up to ten layers. Profiling uses short tiles.
// Decode may merge local attention too, but skips all four packs.
// Profiling and distillation each add one grid per layer.
// A mixed prompt and draft can use two head projections. Normalize,
// project the final prompt row, then pack and project the draft rows.
enum { G4_GROUPS=(G4_BATCH+HEAD_ROWS-1)/HEAD_ROWS, G4_GRIDS=20*G4_LAYERS+4+G4_GROUPS };
typedef struct {
    unsigned long args[G4_GRIDS][8];
    float winners[G4_GROUPS*2*HEAD_ROWS*HEAD_PARTS],logits[G4_SAMPLE_ROWS*G4_VOCAB];
} G4Control;

struct G4Cuda {
    const G4Model *m;
    unsigned long weights,energy;
    void *collect;
    G4Control *host,*device;
    float *features,*mapped_features;
    G4Work *work;
    G4Assistant *assistant;
    void *bf,*join;
    float *key[2],*value[2];
    float *partial;
    int pos,cap,used,touched;
    void *pack,*mma4,*mma6,*long4,*long6,*call4,*call6;
    void *q4,*q6,*mv4,*mv6,*norm,*rope,*attend,*merge,*act,*top;
};

void cuda_g4_close(G4Cuda *g) {
    if (!g) return;
    if (g->features) check(free_host(g->features),"free Gemma training features");
    if (g->energy) check(free_device(g->energy),"free Gemma activity");
    if (g->assistant) check(free_device((unsigned long)g->assistant),"free Gemma assistant");
    if (g->work) check(free_device((unsigned long)g->work),"free Gemma workspace");
    if (g->weights) check(free_device(g->weights),"free Gemma weights");
    if (g->host) check(free_host(g->host),"free Gemma arguments");
    free(g);
}

// On shared page tables, resolve first-touch faults on the CPU before
// launching dense reads. Skip unrelated vision tensors and file padding.
extern int getpagesize(void);
static void g4_touch(const G4Matrix *w,long page) {
    const volatile unsigned char *p=w->data;
    long bytes=(long)w->rows*w->stride;
    for (long i=0;i<bytes;i+=page) (void)p[i];
    if (bytes) (void)p[bytes-1];
}

// Limit the amount of pageable file data the driver has to stage in one
// call. The last chunk can end at any byte, including inside a K block.
static int g4_upload(unsigned long dst,const unsigned char *src,size_t bytes) {
    const size_t chunk=32*1024*1024;
    while (bytes) {
        size_t n=bytes<chunk ? bytes : chunk;
        if (check(upload(dst,src,n),"upload Gemma weights")) return 1;
        src+=n;
        dst+=n;
        bytes-=n;
    }
    return check(sync_stream(NULL),"finish Gemma weight upload");
}

static int g4_setup(G4Cuda *g,int tensor_cores) {
    if (open_device(0) || LOAD_KERNEL(g->q4,ggq4) || LOAD_KERNEL(g->q6,ggq6) ||
        LOAD_KERNEL(g->mv4,g4mv4) || LOAD_KERNEL(g->mv6,g4mv6) ||
        LOAD_KERNEL(g->norm,g4norm) || LOAD_KERNEL(g->rope,g4rope) ||
        LOAD_KERNEL(g->attend,g4attend) || LOAD_KERNEL(g->merge,fmerge) || LOAD_KERNEL(g->act,geglu) ||
        LOAD_KERNEL(g->top,peaks)) return 1;
    unsigned long address;
    void *host;
    if (check(alloc_host(&host,sizeof(G4Control),CU_MEMHOSTALLOC_DEVICEMAP),"Gemma arguments")) return 1;
    g->host=host;
    if (check(map_host(&address,host,0),"map Gemma arguments")) return 1;
    g->device=(G4Control *)address;
    const G4Model *m=g->m;
    size_t cache=0;
    for (int i=0;i<G4_LAYERS;i++) cache+=2*g4_span(m->layers+i,g->cap);
    int parts=(g->cap+G4_WINDOW-1)/G4_WINDOW;
    // A single decode row uses up to 256 shorter spans.
    size_t scratch=(G4_TILE*parts<256 ? 256 : G4_TILE*parts)*G4_HEADS*514;
    size_t bytes=sizeof(G4Work)+(cache+scratch)*sizeof(float);
    int rc=alloc_device(&address,bytes);
    if (rc==2) return CUDA_NEEDS_STAGING; // CUDA_ERROR_OUT_OF_MEMORY
    if (check(rc,"allocate Gemma workspace and KV")) return 1;
    g->work=(G4Work *)address;
    g->partial=g->work->cache+cache;

    // Thor shares the host page tables. Otherwise upload the packed GGUF
    // once and translate each checked view by its byte offset in the file.
    int device,pageable=0,tables=0;
    if (check(device_get(&device,0),"Gemma device")) return 1;
    int major=0;
    if (tensor_cores && !attribute(&major,75,device) && major>=8 &&
        (LOAD_KERNEL(g->pack,g4pack) || LOAD_KERNEL(g->mma4,g4mma4) ||
         LOAD_KERNEL(g->mma6,g4mma6))) return 1;
    if (!attribute(&pageable,88,device) && pageable &&
        !attribute(&tables,100,device) && tables) return 0;
    rc=alloc_device(&address,m->size);
    if (rc==2) return CUDA_NEEDS_STAGING;
    if (check(rc,"allocate packed Gemma weights")) return 1;
    g->weights=address;
    return g4_upload(address,m->mapping,m->size);
}

int cuda_g4_uses_mma(const G4Cuda *g) {
    return g && g->pack!=NULL;
}

int cuda_g4_open(const G4Model *m,int cap,int tensor_cores,G4Cuda **result) {
    *result=NULL;
    if (!m || !m->mapping || cap<1 || cap>G4_CONTEXT) return 1;
    if (cuda_staged()) return CUDA_NEEDS_STAGING;
    G4Cuda *g=calloc(1,sizeof(*g));
    if (!g) return 1;
    g->m=m;
    g->cap=cap;
    int rc=g4_setup(g,tensor_cores);
    if (rc) { cuda_g4_close(g); return rc; }
    *result=g;
    return 0;
}

static unsigned long g4_weight(G4Cuda *g,const void *p) {
    if (!p || !g->weights) return (unsigned long)p;
    return g->weights+((const unsigned char *)p-(const unsigned char *)g->m->mapping);
}

static int g4_grid(G4Cuda *g,void *fn,int blocks,int threads,const unsigned long *args,size_t bytes) {
    if (g->used>=G4_GRIDS || bytes>sizeof(g->host->args[0])) return 1;
    int i=g->used++;
    memcpy(g->host->args[i],args,bytes);
    return enqueue(fn,g->device->args[i],blocks,threads,WORKER_STREAM);
}

// Pack once per input. The packed buffer stays valid for all subsequent
// projections of that input until the next g4_input on the same stream.
static const void *g4_input(G4Cuda *g,const float *x,int cols,int n) {
    if (!g->pack || n==1) return x;
    unsigned *packed=g->work->packed;
    unsigned long args[]={(unsigned long)x,(unsigned long)packed,cols,n};
    if (g4_grid(g,g->pack,((n+15)/16)*(cols/16),128,args,sizeof(args))) return NULL;
    return packed;
}

static int g4_project(G4Cuda *g,const G4Matrix *w,const void *x,float *y,int n) {
    if (!x) return 1;
    unsigned long args[]={g4_weight(g,w->data),(unsigned long)x,(unsigned long)y,w->rows,w->cols,n,0,0};
    if (n==1) {
        return g4_grid(g,w->type==GG_Q4_K ? g->mv4 : g->mv6,(w->rows+3)/4,128,args,sizeof(args));
    }
    if (x==g->work->packed) {
        if (n>G4_BATCH) {
            void *fn=w->type==GG_Q4_K ? g->call4 : g->call6;
            return g4_grid(g,fn,w->rows/32,64,args,sizeof(args));
        }
        void *fn=n>G4_TILE ? (w->type==GG_Q4_K ? g->long4 : g->long6) :
                             (w->type==GG_Q4_K ? g->mma4 : g->mma6);
        // Each wide warp reuses one activation fragment for 16 channels.
        // Gemma projections have a whole number of 64-channel blocks.
        int channels=n>G4_TILE ? 64 : 32;
        return g4_grid(g,fn,w->rows/channels,128,args,sizeof(args));
    }
    int warps=w->rows*((n+3)/4);
    return g4_grid(g,w->type==GG_Q4_K ? g->q4 : g->q6,(warps+3)/4,128,args,sizeof(args));
}

static int g4_norm(G4Cuda *g,int n,const float *x,const float *w,float *out,int add,const float *scale) {
    unsigned long args[]={(unsigned long)x,g4_weight(g,w),(unsigned long)out,G4_D,add,g4_weight(g,scale)};
    return g4_grid(g,g->norm,n,256,args,sizeof(args));
}

// Single-token decode has only 32 query heads. Split longer sequences
// across more blocks, then merge partial softmax sums in FP32.
static int g4_parts(int width,int end,int n) {
    if (width==256 && end>G4_WINDOW) end=G4_WINDOW;
    int chunk=n==1 ? 128 : G4_WINDOW;
    int parts=(end+chunk-1)/chunk;
    return parts>256 ? 256 : parts;
}

// Seed the optional device accumulator once. Subsequent calls snapshot
// it only after the request has synchronized its last forward pass.
int cuda_g4_profile(G4Cuda *g,float *energy) {
    size_t bytes=G4_LAYERS*G4_FF*sizeof(float);
    if (g->energy) return check(g4_download(energy,g->energy,bytes),"read Gemma activity");
    return LOAD_KERNEL(g->collect,g4energy) ||
        check(alloc_device(&g->energy,bytes),"allocate Gemma activity") ||
        check(upload(g->energy,energy,bytes),"initialize Gemma activity") ||
        check(sync_stream(NULL),"finish Gemma activity upload");
}

static int g4_energy(G4Cuda *g,const G4Layer *b,int n) {
    unsigned long args[]={(unsigned long)g->work->gate,
        g->energy+(b-g->m->layers)*G4_FF*sizeof(float),b->gate.rows,n};
    return g4_grid(g,g->collect,b->gate.rows/256,256,args,sizeof(args));
}

// Only split global attention needs partial softmax storage. Reuse
// the same 32 rows for each group of a wide batch at long context.
static int g4_attention(G4Cuda *g,float *keys,float *values,int n,int width,int parts) {
    for (int first=0;first<n;) {
        int count=n-first;
        if (parts>1 && count>G4_TILE) count=G4_TILE;
        int offset=first*G4_HEADS*width;
        float *out=g->work->a+offset;
        unsigned long attn[]={(unsigned long)(g->work->q+offset),(unsigned long)keys,
            (unsigned long)values,(unsigned long)(parts>1 ? g->partial : out),g->pos+first,width,count,parts};
        unsigned long merge[]={(unsigned long)g->partial,0,(unsigned long)out,
                               parts,count*G4_HEADS,width,width};
        if (g4_grid(g,g->attend,count*G4_HEADS*parts,256,attn,sizeof(attn)) ||
            (parts>1 && g4_grid(g,g->merge,count*G4_HEADS*width/128,128,merge,sizeof(merge)))) return 1;
        first+=count;
    }
    return 0;
}

static int g4_layer(G4Cuda *g,const G4Layer *b,float *keys,float *values,int n) {
    G4Work *s=g->work;
    int slot=g4_slot(b,g->pos);
    float *k=keys+slot*b->kv,*v=values+slot*b->kv;
    int parts=g4_parts(b->width,g->pos+n,n);
    const float *angle=b->width==256 ? s->local : s->global;
    unsigned long rope[]={(unsigned long)s->q,(unsigned long)k,(unsigned long)v,
        g4_weight(g,b->qnorm),g4_weight(g,b->knorm),(unsigned long)angle,b->width,b->kv};
    unsigned long act[]={(unsigned long)s->gate,(unsigned long)s->up,n*b->gate.rows};
    if (g4_norm(g,n,s->x,b->input,s->h,0,NULL)) return 1;
    const void *input=g4_input(g,s->h,G4_D,n);
    if (g4_project(g,&b->q,input,s->q,n) ||
        g4_project(g,&b->k,input,k,n) ||
        (b->v.data && g4_project(g,&b->v,input,v,n)) ||
        g4_grid(g,g->rope,n*(G4_HEADS+b->kv/b->width),b->width/2,rope,sizeof(rope)) ||
        g4_attention(g,keys,values,n,b->width,parts) ||
        g4_project(g,&b->o,g4_input(g,s->a,b->o.cols,n),s->h,n) ||
        g4_norm(g,n,s->h,b->post,s->x,1,NULL) ||
        g4_norm(g,n,s->x,b->ffn,s->h,0,NULL)) return 1;
    input=g4_input(g,s->h,G4_D,n);
    return g4_project(g,&b->gate,input,s->gate,n) ||
           g4_project(g,&b->up,input,s->up,n) ||
           g4_grid(g,g->act,n*b->gate.rows/256,256,act,sizeof(act)) ||
           (g->energy && g4_energy(g,b,n)) ||
           g4_project(g,&b->down,g4_input(g,s->gate,b->down.cols,n),s->h,n) ||
           (g->mapped_features && g4_norm(g,n,s->h,b->out,
               g->mapped_features+(b-g->m->layers)*n*G4_D,0,NULL)) ||
           g4_norm(g,n,s->h,b->out,s->x,1,b->scale);
}

// peaks has a fixed offset between the score and ID planes. Give each
// group its own two planes so all reductions can finish in one stream.
static int g4_peaks(G4Cuda *g,const float *logits,int rows) {
    for (int i=0;i<rows;i+=HEAD_ROWS) {
        int count=rows-i<HEAD_ROWS ? rows-i : HEAD_ROWS;
        unsigned long args[]={(unsigned long)(logits+i*G4_VOCAB),
            (unsigned long)(g->device->winners+2*i*HEAD_PARTS),G4_VOCAB};
        if (g4_grid(g,g->top,count*HEAD_PARTS/4,128,args,sizeof(args))) return 1;
    }
    return 0;
}

static int g4_winners(const G4Control *host,int *best,int rows) {
    for (int r=0;r<rows;r++) {
        const float *scores=host->winners+(r+r/HEAD_ROWS*HEAD_ROWS)*HEAD_PARTS;
        int chosen=0;
        for (int i=0;i<HEAD_PARTS;i++) {
            if (!(scores[i]>-1e20f && scores[i]<1e20f)) return 1;
            if (scores[i]>scores[chosen]) chosen=i;
        }
        best[r]=(int)scores[HEAD_ROWS*HEAD_PARTS+chosen];
    }
    return 0;
}

#include "g4assistant.inc"

int cuda_g4_forward(G4Cuda *g,int pos,int n,const float *x,const float *local,
                    const float *global,int *best,float **scores,int outputs) {
    if (best ? (outputs<1 || outputs>n) : outputs!=0) return 1;
    int mixed=outputs>1 && outputs<n;
    if (mixed && scores) return 1;
    if (scores && (outputs<1 || outputs>G4_SAMPLE_ROWS)) return 1;
    if (!g || pos<0 || pos>g->pos || n<1 || n>G4_WIDE || n>g->cap-pos ||
        outputs>G4_BATCH || !x || !local || !global) return 1;
    if (n>G4_TILE) {
        if (!g->pack || g->energy) return 1;
        if (n>G4_BATCH && (g->mapped_features ||
            (!g->call4 && LOAD_KERNEL(g->call4,g4call4)) ||
            (!g->call6 && LOAD_KERNEL(g->call6,g4call6)))) return 1;
        if ((!g->long4 && LOAD_KERNEL(g->long4,g4long4)) ||
            (!g->long6 && LOAD_KERNEL(g->long6,g4long6))) return 1;
    }
    if (pos%G4_RING+n>G4_RING) return 1;
    // The host checks both prefix identity and the retained local window before rewinding.
    g->pos=pos;
    G4Work *s=g->work;
    const G4Model *m=g->m;
    int bad=check(upload((unsigned long)s->x,x,n*G4_D*sizeof(float)),"Gemma embeddings") ||
            check(upload((unsigned long)s->local,local,n*256*sizeof(float)),"Gemma local angles") ||
            check(upload((unsigned long)s->global,global,n*512*sizeof(float)),"Gemma global angles");
    if (check(sync_stream(NULL),"finish Gemma inputs") || bad) return 1;
    g->used=0;
    // On the first mapped pass, fault in each layer as the GPU works on
    // earlier ones. Bound the queue so that reading the rest of the file
    // cannot evict the first layers before the GPU even starts on them.
    long page=!g->weights && !g->touched ? getpagesize() : 0;
    float *kv=s->cache;
    for (int i=0;i<G4_LAYERS && !bad;i++) {
        const G4Layer *b=m->layers+i;
        if (page) {
            g4_touch(&b->q,page);
            g4_touch(&b->k,page);
            g4_touch(&b->v,page);
            g4_touch(&b->o,page);
            g4_touch(&b->gate,page);
            g4_touch(&b->up,page);
            g4_touch(&b->down,page);
            if (i && i%4==0 && check(sync_stream(WORKER_STREAM),"synchronize Gemma layers")) return 1;
        }
        long span=g4_span(b,g->cap);
        // The last local and global layers supply the assistant's KV.
        if (g->assistant && i>=G4_LAYERS-2) {
            g->key[b->width==512]=kv;
            g->value[b->width==512]=kv+span;
        }
        bad=g4_layer(g,b,kv,kv+span,n);
        kv+=2*span;
    }
    if (!bad && page) g4_touch(&m->embed,page);
    if (!bad && best) {
        // Preserve the prompt's FP32 greedy prediction. Subsequent
        // rows use the ordinary verification head on the same stream.
        float *logits=scores ? g->device->logits : s->logits;
        int split=mixed ? 1 : 0;
        bad=g4_norm(g,outputs,s->x+(n-outputs)*G4_D,m->norm,s->h,0,NULL) ||
            (mixed && g4_project(g,&m->embed,s->h,logits,1)) ||
            g4_project(g,&m->embed,g4_input(g,s->h+split*G4_D,G4_D,outputs-split),
                       logits+split*G4_VOCAB,outputs-split) ||
            (!scores && g4_peaks(g,s->logits,outputs));
    }
    if (check(sync_stream(WORKER_STREAM),"synchronize Gemma") || bad) return 1;
    if (scores) *scores=g->host->logits;
    else if (best && g4_winners(g->host,best,outputs)) return 1;
    g->touched=1;
    g->pos+=n;
    return 0;
}

int cuda_g4_hidden(G4Cuda *g,int n,float *x) {
    if (!g || n<1 || n>G4_BATCH || !x) return 1;
    return check(g4_download(x,(unsigned long)(g->work->x+(n-1)*G4_D),G4_D*sizeof(float)),
                 "read Gemma final row");
}

const float *cuda_g4_features(G4Cuda *g,int pos,int n,const float *x,const float *local,
                              const float *global) {
    if (!g) return NULL;
    if (!g->mapped_features) {
        int rows=g->pack ? G4_BATCH : G4_TILE;
        size_t bytes=rows*G4_LAYERS*G4_D*sizeof(float);
        unsigned long addr;
        void *host;
        if (check(alloc_host(&host,bytes,CU_MEMHOSTALLOC_DEVICEMAP),"allocate Gemma training features")) return NULL;
        if (check(map_host(&addr,host,0),"map Gemma training features")) {
            check(free_host(host),"free unmapped Gemma training features");
            return NULL;
        }
        g->features=host;
        g->mapped_features=(float *)addr;
    }
    if (cuda_g4_forward(g,pos,n,x,local,global,NULL,NULL,0)) return NULL;
    return g->features;
}
