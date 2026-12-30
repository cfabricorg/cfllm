#include "../experts.h"
// Qwen4-35B-A3B native checkpoint CPU and CUDA decoder.
#include "safetensors.h"
#include "qwen4.h"
#include "overtone.h"
#include "q4gguf.h"
#include "qindex.h"
#include "qroute.h"
#include "dflash.h"
#include "../speculative.h"
#include "../vocab.h"
#include "../kernels/hip.h"
#include "../kernels/ggdot.h"
#include "../kernels/cuda/replay.h"
#include "../kernels/qwen4.h"
#include <stdio.h>
#include <stddef.h>
#include <pthread.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <time.h>

extern void cf_gemma_group(const float *, const float *, float *, int, float);
extern void cf_hc_silu_row(const float *, float *, int, int);
extern void cf_hc_gate_mix(const float *, const float *, float *, int);
extern float cf_dot(const float *, const float *, int);

static void widen(float *out, const char *src, int count) {
    for (int i=0; i<count; i++) {
        union { unsigned bits; float value; } v;
        v.bits=(unsigned)((const unsigned short *)src)[i]<<16;
        out[i]=v.value;
    }
}

// Each request worker dispatches projections to its own CPU lanes.
// The helper threads borrow their owner's queue for the server lifetime.
typedef struct Pool Pool;
typedef struct { Pool *pool; int id; } Lane;
struct Pool {
    pthread_mutex_t lock;
    pthread_cond_t ready, done;
    unsigned generation;
    int requested, lanes, pending;
    ParallelFn task;
    void *data;
    Lane lane[16];
    // Hybrid spin/sleep dispatch state. Workers spin briefly for the next
    // generation before blocking on the condvar, so a burst of dispatches
    // does not pay a futex round trip each time. owner_waiting tells the
    // last worker whether the owner is blocked on done.
    int sleepers,owner_waiting;
};
static _Thread_local Pool pool;
static _Thread_local QPoolStats *pool_stats;

void q_pool_profile(QPoolStats *stats) { pool_stats=stats; }

static double pool_time(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return (double)t.tv_sec+(double)t.tv_nsec*1e-9;
}

static void pause_cpu(void) {
#if defined(__aarch64__)
    __asm__ volatile("yield");
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ volatile("pause");
#endif
}

static void *compute(void *arg) {
    Lane *lane=arg;
    Pool *p=lane->pool;
    unsigned seen=0;
    for (;;) {
        unsigned g=__atomic_load_n(&p->generation,__ATOMIC_ACQUIRE);
        if (g==seen) {
            int spins=60000;
            do {
                pause_cpu();
                g=__atomic_load_n(&p->generation,__ATOMIC_ACQUIRE);
            } while (g==seen && --spins>0);
            if (g==seen) {
                // Sleep, but announce it first and recheck the generation
                // afterwards. Paired with the publisher's store-generation
                // then load-sleepers, one of the two always observes the
                // other, so a wakeup cannot be lost even though the
                // publisher takes no lock on the common path.
                pthread_mutex_lock(&p->lock);
                for (;;) {
                    __atomic_fetch_add(&p->sleepers,1,__ATOMIC_SEQ_CST);
                    g=__atomic_load_n(&p->generation,__ATOMIC_SEQ_CST);
                    if (g!=seen) {
                        __atomic_fetch_sub(&p->sleepers,1,__ATOMIC_SEQ_CST);
                        break;
                    }
                    pthread_cond_wait(&p->ready,&p->lock);
                    __atomic_fetch_sub(&p->sleepers,1,__ATOMIC_SEQ_CST);
                    g=__atomic_load_n(&p->generation,__ATOMIC_SEQ_CST);
                    if (g!=seen) break;
                }
                pthread_mutex_unlock(&p->lock);
            }
        }
        seen=g;
        p->task(p->data,lane->id,p->lanes);
        if (__atomic_fetch_sub(&p->pending,1,__ATOMIC_SEQ_CST)==1) {
            if (__atomic_exchange_n(&p->owner_waiting,0,__ATOMIC_SEQ_CST)) {
                pthread_mutex_lock(&p->lock);
                pthread_cond_signal(&p->done);
                pthread_mutex_unlock(&p->lock);
            }
        }
    }
    return NULL;
}

// A CUDA decoder with prebound experts never dispatches CPU work. Leave
// its pool empty until the owner actually submits a parallel job.
void q_threads(int count) {
    pool.requested=count;
}

static void start_lanes(Pool *p) {
    pthread_mutex_init(&p->lock,NULL);
    pthread_cond_init(&p->ready,NULL);
    pthread_cond_init(&p->done,NULL);
    p->sleepers=0;
    p->owner_waiting=0;
    p->pending=0;
    p->generation=0;
    p->lanes=1;
    while (p->lanes<p->requested && p->lanes<16) {
        pthread_t id;
        Lane *lane=p->lane+p->lanes;
        lane->pool=p;
        lane->id=p->lanes;
        if (pthread_create(&id,NULL,compute,lane)) break;
        p->lanes++;
    }
}

void q_parallel(ParallelFn fn, void *data) {
    Pool *p=&pool;
    if (!p->lanes && p->requested>1) start_lanes(p);
    if (p->lanes<2) { fn(data,0,1); return; }
    QPoolStats *stats=pool_stats;
    double start=stats ? pool_time() : 0;
    if (stats) stats->jobs++;
    p->task=fn;
    p->data=data;
    __atomic_store_n(&p->pending,p->lanes-1,__ATOMIC_RELAXED);
    __atomic_store_n(&p->generation,p->generation+1,__ATOMIC_SEQ_CST);
    // Only workers that actually went to sleep need a condvar wake; the
    // rest see the new generation while spinning. In a compute burst
    // sleepers stays zero and no mutex is taken at all.
    if (__atomic_load_n(&p->sleepers,__ATOMIC_SEQ_CST)>0) {
        double l0=stats ? pool_time() : 0;
        pthread_mutex_lock(&p->lock);
        pthread_cond_broadcast(&p->ready);
        pthread_mutex_unlock(&p->lock);
        if (stats) { stats->locks++; stats->lock_s+=pool_time()-l0; }
    }
    fn(data,0,p->lanes);
    int spins=200000;
    while (__atomic_load_n(&p->pending,__ATOMIC_ACQUIRE)!=0 && --spins>0)
        pause_cpu();
    if (__atomic_load_n(&p->pending,__ATOMIC_ACQUIRE)!=0) {
        // Announce that we are going to block, then recheck under the
        // lock; a worker that drains pending after the announcement
        // signals done, so no wakeup can be lost.
        __atomic_store_n(&p->owner_waiting,1,__ATOMIC_SEQ_CST);
        if (stats) start=pool_time();
        pthread_mutex_lock(&p->lock);
        if (stats) { stats->locks++; stats->lock_s+=pool_time()-start; }
        while (__atomic_load_n(&p->pending,__ATOMIC_SEQ_CST)!=0) {
            if (stats) start=pool_time();
            pthread_cond_wait(&p->done,&p->lock);
            if (stats) {
                stats->waits++;
                stats->wait_s+=pool_time()-start;
            }
        }
        pthread_mutex_unlock(&p->lock);
        __atomic_store_n(&p->owner_waiting,0,__ATOMIC_RELAXED);
    }
}

static void rows(void *data, int lane, int count) {
    Projection *p=data;
    int n=p->w->shape[0], cols=p->w->shape[1];
    const unsigned short *weights=(const unsigned short *)p->w->data;
    for (int i=n*lane/count; i<n*(lane+1)/count; i++)
        p->out[i]=cf_bf16_dot(p->x,weights+(long)i*cols,cols);
}

static const Q4Source *gguf_source;
static int gpu;
static const QMetal *metal;
static QMetalTile metal_tile;
static HipProject hip;
static Linear offload;
static LinearFfn expert_ffn;
static LinearWide wide_attention;
int q_offload(HipProject api,Linear packed,LinearFfn ffn,LinearWide wide) {
    if (packed && !ffn) return 1;
    if ((!api && !packed) || hip || offload || gpu || metal) return 1;
    offload=packed;
    expert_ffn=ffn;
    wide_attention=packed ? wide : NULL;
    hip=api;
    return 0;
}
int q_metal(const QMetal *api,QMetalTile tile) {
    if (!api || gpu || hip || offload) return 1;
    metal=api;
    metal_tile=tile;
    return 0;
}
int q_on_cuda(void) { return gpu; }
const char *q_backend(void) {
    if (gguf_source && gguf_source->group) return gguf_source->mix ? "MLX+CPU" : "HIP+CPU";
    return gpu ? "CUDA" : hip ? "CPU+HIP" : offload ? "CPU+CUDA" : metal ? "CPU+Metal" : "CPU";
}
int q_cuda(void) {
    if (hip || offload || metal) return 1;
    int status=cuda_start();
    if (status) return status;
    gpu=1;
    return q_worker_start(NULL);
}

static int project(const float *x, Tensor *w, float *y) {
    if (gpu) return cuda_bf16(w->data,x,y,w->shape[0],w->shape[1]);
    Projection p={x,w,y};
    if (w->shape[0]*w->shape[1]<500000) rows(&p,0,1);
    else q_parallel(rows,&p);
    return 0;
}

// A tile contains consecutive positions of one sequence. Its projections
// are independent, but each stateful operation consumes rows in time order.
static int project_tile(int n,const float *x,Tensor *w,float *y) {
    if (gguf_source && !strcmp(w->dtype,"GGML"))
        return gguf_source->project(w->data,x,y,n,w->shape[0],NULL);
    if (hip && w->shape[0]*w->shape[1]>=500000) {
        CudaOutput op={w->data,y,w->shape[0],w->shape[1]};
        int rc=hip(n,x,&op,1);
        if (rc>=0) return rc;
    }
    // Oversized grouped HIP calls and discrete CUDA use the same
    // bounded transfers. Keep tiny gate and normalization rows on CPU.
    if (offload && w->shape[0]*w->shape[1]>=500000)
        return offload(LINEAR_BF16,w->data,NULL,1,w->shape[0],w->shape[1],x,y,n);
    if (n==1) return project(x,w,y);
    if (gpu) {
        CudaOutput op={w->data,y,w->shape[0],w->shape[1]};
        return cuda_project_group(n,x,&op,1);
    }
    for (int t=0; t<n; t++)
        if (project(x+t*w->shape[1],w,y+t*w->shape[0])) return 1;
    return 0;
}

static int projections(int n,Projection *ops,int count,const CudaMixer *mixer) {
    CudaOutput targets[CUDA_PROJECTIONS];
    if (n<1 || count<1 || count>CUDA_PROJECTIONS) return 1;
    if (n>DFLASH_STEPS+1 && (!gpu || !mixer || !mixer->block || n>Q_PROMPT_MAX)) return 1;
    const float *x=ops[0].x;
    if (gguf_source && gguf_source->group && count<=4) {
        if (gguf_source->project_tensors && n<=8) {
            const void *tensors[4];
            float *out[4];
            for (int i=0;i<count;i++) {
                if (ops[i].x!=x) return 1;
                tensors[i]=ops[i].w;
                out[i]=ops[i].out;
            }
            int rc=gguf_source->project_tensors(tensors,count,x,n,out);
            if (rc>=0) return rc;
        }
        const void *matrices[4];
        float *out[4];
        int packed=0;
        for (int i=0;i<count;i++) {
            if (ops[i].x!=x) return 1;
            Tensor *w=ops[i].w;
            if (!strcmp(w->dtype,"GGML")) {
                matrices[packed]=w->data;
                out[packed++]=ops[i].out;
            } else if (project_tile(n,x,w,ops[i].out)) return 1;
        }
        return packed && gguf_source->group(matrices,packed,x,n,out);
    }
    for (int i=0; i<count; i++) {
        if (ops[i].x!=x) return 1;
        Tensor *w=ops[i].w;
        if (!gpu && !hip) {
            if (project_tile(n,x,w,ops[i].out)) return 1;
            continue;
        }
        targets[i].weights=w->data;
        targets[i].out=ops[i].out;
        targets[i].rows=w->shape[0];
        targets[i].cols=w->shape[1];
    }
    if (hip) {
        if (mixer) return 1;
        long elements=0;
        for (int i=0;i<count;i++) elements+=(long)targets[i].rows*targets[i].cols;
        if (elements>=500000) {
            int rc=hip(n,x,targets,count);
            if (rc>=0) return rc;
        }
        for (int i=0;i<count;i++)
            if (project_tile(n,x,ops[i].w,ops[i].out)) return 1;
        return 0;
    }
    if (mixer) return mixer->rows!=x || cuda_hc_project(n,mixer,targets,count);
    return gpu && cuda_project_group(n,x,targets,count);
}

int q_projections(int n,Projection *ops,int count) {
    return projections(n,ops,count,NULL);
}

// Keep names after releasing the index header. Each entry must be consumed exactly once.
typedef struct { char *key; int shard, seen, prepared; Tensor tensor; } Entry;
typedef struct {
    Entry *slots;
    unsigned mask;
    char files[64][128];
    int count, tensors;
} Index;

static Entry *lookup(Index *idx, const char *name) {
    unsigned h=0;
    while (*name) h=h*31+(unsigned char)*name++;
    return idx->slots+(h & idx->mask);
}

static Entry *find(Index *idx, const char *name) {
    Entry *e=lookup(idx,name);
    while (e->key && strcmp(e->key,name))
        e=idx->slots+((e-idx->slots+1)&idx->mask);
    return e;
}

static int index_map(Index *idx, Json *j) {
    size_t map=json_get(j,1,"weight_map");
    if (!json_is(j,map,'{')) return 1;
    unsigned capacity=1;
    while (capacity<j->count) capacity*=2;
    idx->mask=capacity-1;
    idx->slots=calloc(capacity,sizeof(Entry));
    if (!idx->slots) return 1;
    for (size_t i=map+1; i<j->tokens[map].next; i+=2) {
        char *name=json_string(j,i), *file=json_string(j,i+1);
        if (!name || !file || !*file || strchr(file,'/') || strlen(file)>=128) {
            free(name); free(file); return 1;
        }
        int k=0;
        while (k<idx->count && strcmp(idx->files[k],file)) k++;
        if (k==64) { free(name); free(file); return 1; }
        if (k==idx->count) strcpy(idx->files[idx->count++],file);
        free(file);
        Entry *e=find(idx,name);
        if (e->key) { free(name); return 1; }
        e->key=name;
        e->shard=k;
        idx->tensors++;
    }
    return !idx->tensors;
}

static int open_in(TensorFile *f, const char *dir, const char *name, int index) {
    char path[1200];
    snprintf(path,sizeof(path),"%s/%s",dir,name);
    return tensor_open(f,path,index);
}


// Only one attention block is in flight on the snapshot worker. Keep
// its inputs live while the CPU prepares the following MLP projections.
typedef struct {
    AttentionLaunch launch;
    union {
        struct { float qkvz[Q_TILE*12288], decay[Q_TILE*32], rate[Q_TILE*32]; } delta;
        struct { float queries[Q_TILE*8192]; int selected[Q_TILE*ATTENTION_STRIDE]; } attention;
    } inputs;
} AttentionWork;

// The forward call owns these buffers across the layer boundary. The
// next attention projections drain the same stream before any slot reuse.
typedef struct {
    ExpertLaunch launch;
    PackedBatch first, down;
    float weights[EXPERT_BATCH*8], hidden[Q_TILE*512], gate[Q_TILE];
} ExpertWork;

typedef struct {
    TensorFile *file; // Standalone shard for inspection, otherwise use the model index.
    int number;
    CudaMixer *mixer;
    float *normalized;
    ExpertWork *queued;
    AttentionWork *attention;
    const int *tokens;
    int position;
    const void *mix_down,*mix_up;
    float *mix_injection;
    Q4Pending *pending;
    BDLayer *bd;
} Layer;

static Index model;

int q4_tensor(int layer,const char *name,const void *data,int rows,int cols,int packed) {
    char key[192];
    if (layer>=0) {
        snprintf(key,sizeof(key),"model.language_model.layers.%d.%s",layer,name);
        name=key;
    }
    if (!model.slots || model.tensors>=2048) return 1;
    Entry *e=find(&model,name);
    if (e->key || !(e->key=strdup(name))) return 1;
    e->seen=1;
    model.tensors++;
    Tensor *t=&e->tensor;
    strcpy(t->dtype,packed ? "GGML" : "BF16");
    t->data=(const char *)data;
    t->bytes=packed ? 0 : 2L*rows*(cols ? cols : 1);
    t->rank=cols ? 2 : 1;
    t->shape[0]=rows;
    t->shape[1]=cols;
    if (cols==4 && strstr(name,"conv1d.weight")) {
        t->rank=3;
        t->shape[1]=1;
        t->shape[2]=4;
    }
    return 0;
}

static TensorFile mappings[64];
static int vocab_size, eos_id, mtp_layers;
// The trained prediction block has its own full attention and BF16 experts.
#define MTP_LAYER (-1)
static struct {
    int enabled;
    int warmed[256];
    Tensor embedding, head, fc_embed, fc_hidden, gate_up, down;
    float embed_norm[2048], hidden_norm[8192];
} mtp;
static int *original;

static int resolve(Layer *layer, const char *name, Tensor *t, int warm) {
    char path[192];
    if (*name=='@') {
        if (layer->number==MTP_LAYER) snprintf(path,sizeof(path),"mtp.layers.0.%s",name+1);
        else snprintf(path,sizeof(path),"model.language_model.layers.%d.%s",layer->number,name+1);
        name=path;
    }
    if (layer->file) return tensor_get(layer->file,name,t);
    Entry *e=find(&model,name);
    if (!e->seen) { fprintf(stderr,"Missing tensor %s\n",name); return 1; }
    // Concurrent first touches may warm the same read-only pages twice.
    if (warm && gpu && e->tensor.bytes>=4096 && !__atomic_load_n(&e->prepared,__ATOMIC_RELAXED) &&
        (strncmp(e->tensor.dtype,"F8_",3) || e->tensor.bytes<=65536)) {
        tensor_warm(&e->tensor);
        __atomic_store_n(&e->prepared,1,__ATOMIC_RELAXED);
    }
    *t=e->tensor;
    return 0;
}

static int get(Layer *layer, const char *name, Tensor *t) {
    return resolve(layer,name,t,1);
}

static int bf16(Layer *f, const char *name, Tensor *t, long rows, long cols) {
    if (get(f,name,t) || (strcmp(t->dtype,"BF16") && !(gguf_source && cols && !strcmp(t->dtype,"GGML"))) ||
        t->rank!=(cols ? 2 : 1) || t->shape[0]!=rows || (cols && t->shape[1]!=cols)) {
        fprintf(stderr,"Unexpected or missing Qwen4 tensor %s\n",name);
        return 1;
    }
    return 0;
}

#define LAYER "@"
#define EMBED "model.language_model.embed_tokens.weight"
#define LINEAR LAYER "linear_attn."
#define MLP LAYER "mlp."

extern void cf_delta_conv(float *, const float *, float *);
extern void cf_hc_add(float *, const float *, const float *);

static int embedding(Layer *f, long vocab, long token, float *x) {
    Tensor emb;
    if (token<0 || token>=vocab || bf16(f,EMBED,&emb,vocab,2048)) return 1;
    if (gguf_source) {
        if (gguf_source->embedding(emb.data,token,x)) return 1;
    } else widen(x,emb.data+token*4096,2048);
    for (int i=1; i<4; i++) memcpy(x+i*2048,x,8192);
    return 0;
}

// Snapshot workers reuse validated views for the lifetime
// of the mapped checkpoint. Inspection shards have independent lifetimes.
typedef struct {
    Tensor w[4];
    const void *packed;
    int ready;
} MixerWeights;

// Slot zero holds MTP, slots 1..40 hold the target layers.
static MixerWeights mixers[41][3];

static int prepare_mixer(Layer *f,const char *block,MixerWeights *m) {
    const char *names[]={"hc_norm","input_mix_weight_down","input_mix_weight_up","block_inject_weight"};
    int rows[]={8192,256,8192,4}, cols[]={0,8192,256,8192};
    for (int i=0; i<(block ? 4 : 3); i++) {
        char name[160];
        if (!block) snprintf(name,sizeof(name),"%s.hyper_connection_mixer.%s.weight",
                             f->number==MTP_LAYER ? "mtp" : "model.language_model",names[i]);
        else snprintf(name,sizeof(name),LAYER "%s_hyper_connection.%s.weight",block,names[i]);
        if (bf16(f,name,m->w+i,rows[i],cols[i])) return 1;
    }
    m->ready=1;
    return 0;
}

static int mix_block(int n,Layer *f,const char *block,float *x,float *mix,float *injection,int ffn) {
    int slot=!block ? 2 : !strcmp(block,"mlp");
    MixerWeights temp;
    MixerWeights *m=f->file ? &temp : &mixers[f->number+1][slot];
    if ((f->file || !m->ready) && prepare_mixer(f,block,m)) return 1;
    Tensor *w=m->w;
    float local[Q_TILE*8192], gates[Q_TILE*8192];
    int chain=gguf_source && gguf_source->mix && block && !slot && f->normalized;
    float *xn=block && (f->mixer || chain) ? f->normalized : local;
    float low[Q_TILE*256], activated[Q_TILE*256];
    const unsigned short *row=(const unsigned short *)w[0].data;
    if (chain && f->pending && f->pending->projection) {
        f->pending->next_norm=row;
    } else if (block && f->mixer && f->mixer->block) {
        f->mixer->norm=row;
        f->mixer->residual=x;
    } else {
        for (int i=0; i<n*8192; i+=2048)
            cf_gemma_bf16(x+i,row+i%8192,xn+i,2048,0.000001f);
    }
    if (chain) {
        f->mix_down=w[1].data;
        f->mix_up=w[2].data;
        f->mix_injection=injection;
        return 0;
    }
    if (block && gguf_source && gguf_source->mix)
        return gguf_source->mix(w[1].data,w[2].data,ffn,xn,n,mix,injection,NULL,0,NULL);
    if (block && gguf_source && gguf_source->hc_mix) {
        int rc=gguf_source->hc_mix(w[1].data,w[2].data,xn,n,mix,injection);
        if (rc>=0) return rc;
    }
    // The target resolves the consumer weights before launching the mixer.
    // Diagnostic, final-head and prediction-layer calls remain standalone.
    if (block && f->mixer) {
        f->mixer->down=w[1].data;
        f->mixer->inject=w[3].data;
        f->mixer->up=w[2].data;
        f->mixer->tiled_up=m->packed;
        f->mixer->tiled_qkv=NULL;
        f->mixer->tiled_z=NULL;
        f->mixer->join_qkvz=0;
        f->mixer->async_qkv=0;
        f->mixer->rows=mix;
        f->mixer->scales=injection;
        return 0;
    }
    if (gpu && block)
        return cuda_hc_block(n,w[1].data,w[3].data,w[2].data,xn,mix,injection);
    Projection ops[]={{xn,w+1,low},{xn,w+3,injection}};
    if (q_projections(n,ops,block ? 2 : 1)) return 1;
    cf_hc_silu_row(low,activated,n*256,4);
    if (gpu) return cuda_hc_mix(n,w[2].data,activated,xn,mix);
    if (project_tile(n,activated,w+2,gates)) return 1;
    for (int t=0; t<n; t++)
        cf_hc_gate_mix(xn+t*8192,gates+t*8192,mix+t*2048,2048);
    return 0;
}

static int mix_streams(int n,Layer *f,const char *block,float *x,float *mix,float *injection) {
    return mix_block(n,f,block,x,mix,injection,-1);
}

int qwen4_first_mix(TensorFile *file, long vocab, long token, float *mix, float *injection) {
    Layer zero={file,0};
    Layer *f=&zero;
    float x[8192];
    return !mix || !injection || embedding(f,vocab,token,x) ||
           mix_streams(1,f,"attn",x,mix,injection);
}

typedef struct {
    Tensor qkv,z,a,b,conv,proj;
    const void *packed_qkv,*packed_z;
    float norm[128], dt[32];
    double slope[32];
    int ready;
} DeltaWeights;

static DeltaWeights recurrent[40];

static int prepare_delta(Layer *f,DeltaWeights *p) {
    Tensor log_a,bias,norm;
    if (bf16(f,LINEAR "in_proj_qkv.weight",&p->qkv,8192,2048) ||
        bf16(f,LINEAR "in_proj_z.weight",&p->z,4096,2048) ||
        bf16(f,LINEAR "in_proj_a.weight",&p->a,32,2048) ||
        bf16(f,LINEAR "in_proj_b.weight",&p->b,32,2048) ||
        bf16(f,LINEAR "A_log",&log_a,32,0) ||
        bf16(f,LINEAR "dt_bias",&bias,32,0) ||
        bf16(f,LINEAR "norm.weight",&norm,128,0) ||
        bf16(f,LINEAR "out_proj.weight",&p->proj,2048,4096) ||
        get(f,LINEAR "conv1d.weight",&p->conv) || strcmp(p->conv.dtype,"BF16") ||
        p->conv.rank!=3 || p->conv.shape[0]!=8192 || p->conv.shape[1]!=1 || p->conv.shape[2]!=4) return 1;
    float log_decay[32];
    widen(p->norm,norm.data,128);
    widen(log_decay,log_a.data,32);
    widen(p->dt,bias.data,32);
    // Keep the original double precision until the final decay rounding.
    for (int h=0; h<32; h++) p->slope[h]=gguf_source ? log_decay[h] : -exp(log_decay[h]);
    p->ready=1;
    return 0;
}

// One allocation per loaded checkpoint. Each of the 40 layers has two
// mixers. The 30 recurrent layers also have QKV and Z projections.
static void *tile_storage;
static int parallel_decoders;

int q_has_tiles(void) { return tile_storage!=NULL; }

int q_prepare_tiles(void) {
    if (!gpu || !model.slots) return 1;
    if (tile_storage) return 0;
    CudaPack ops[CUDA_PACK_LIMIT];
    int count=0;
    for (int i=0; i<40; i++) {
        Layer layer={NULL,i};
        for (int j=0; j<2; j++) {
            MixerWeights *m=&mixers[i+1][j];
            if (prepare_mixer(&layer,j ? "mlp" : "attn",m)) return 1;
            ops[count++]=(CudaPack){m->w[2].data,8192,256,&m->packed};
        }
        if (i%4!=3) {
            DeltaWeights *p=recurrent+i;
            if (prepare_delta(&layer,p)) return 1;
            ops[count++]=(CudaPack){p->qkv.data,8192,2048,&p->packed_qkv};
            ops[count++]=(CudaPack){p->z.data,4096,2048,&p->packed_z};
        }
    }
    return cuda_pack(ops,count,&tile_storage);
}

// Only the indexer still consumes the mixed input on the host. Queue all
// packed consumers with the mixer so the GPU can reuse the same activation.
static int attention_inputs(Layer *l,int n,float *x,Projection *ops,int count) {
    if (!l->mix_down) return projections(n,ops,count,l->mixer);
    if (count<1 || count>4) return 1;
    const void *matrices[4];
    float *out[4];
    int packed=0;
    for (int i=0;i<count;i++) if (!strcmp(ops[i].w->dtype,"GGML")) {
        matrices[packed]=ops[i].w->data;
        out[packed++]=ops[i].out;
    }
    int bad=l->pending && l->pending->projection ?
        gguf_source->finish(l->pending,n,l->mix_down,l->mix_up,x,matrices,packed,out) :
        gguf_source->mix(l->mix_down,l->mix_up,-1,l->normalized,n,x,
                             l->mix_injection,matrices,packed,out);
    l->mix_down=NULL;
    if (bad) return 1;
    for (int i=0;i<count;i++) if (strcmp(ops[i].w->dtype,"GGML") &&
        project_tile(n,x,ops[i].w,ops[i].out)) return 1;
    return 0;
}

// Delay the projection until the next GPU consumer is known. The
// previous normalized input has already been consumed at this point.
static int attention_output(Layer *l,int n,float *context,Tensor *w,float *out) {
    if (!l->pending) return project_tile(n,context,w,out);
    l->pending->projection=w->data;
    memcpy(l->pending->context,context,n*4096*sizeof(float));
    return 0;
}

static void delta_rates(DeltaWeights *p,float *alpha,float *beta,int rows) {
    for (int i=0; i<rows*32; i++) {
        double u=alpha[i]+p->dt[i%32];
        double step=u>20 ? u : log1p(exp(u));
        alpha[i]=exp(p->slope[i%32]*step);
        beta[i]=1.0/(1.0+exp(-beta[i]));
    }
}

static int qwen_linear_attention(int n, Layer *f, DeltaState *state, float *x, float *out,
                            const DeltaRecord *record) {
    DeltaWeights temp;
    DeltaWeights *p=f->file ? &temp : recurrent+f->number;
    if ((f->file || !p->ready) && prepare_delta(f,p)) return 1;
    AttentionWork local;
    AttentionWork *work=f->attention ? f->attention : &local;
    // One stream saves a launch per layer with joined rows. Concurrent
    // streams on Thor run faster with separate QKV and Z grids.
    int joined=f->mixer && p->packed_qkv && !parallel_decoders;
    float *qkv_rows=work->inputs.delta.qkvz;
    float *gates=qkv_rows+(joined ? 8192 : n*8192);
    float *alphas=work->inputs.delta.decay, *betas=work->inputs.delta.rate;
    float outputs[Q_TILE*4096], filter[32768];
    Projection ops[]={{x,&p->qkv,qkv_rows},{x,&p->z,gates},{x,&p->a,alphas},{x,&p->b,betas}};
    if (f->mixer) {
        f->mixer->tiled_qkv=p->packed_qkv;
        f->mixer->tiled_z=p->packed_z;
        f->mixer->join_qkvz=joined;
        f->mixer->async_qkv=p->packed_qkv && f->attention;
    }
    Q4Pending *pending=f->pending;
    if (pending && pending->states) {
        // Queue up to three DeltaNet blocks. The next full-attention
        // layer consumes the chain and brings its Q/K/V back to the CPU.
        if (pending->depth>=3 || !f->mix_down) return 1;
        if (!pending->projection) {
            // At the embedding boundaries the normalized streams are
            // already in the scratch buffer, with no prior projection.
            pending->layer=f->number;
            pending->next_norm=mixers[f->number+1][0].w[0].data;
        }
        int index=f->number-f->number/4;
        Q4MLXDelta *d=pending->delta+pending->depth;
        *d=(Q4MLXDelta){(const unsigned short *)p->conv.data,p->norm,p->dt,p->slope,
                        state->history,state->memory,pending->states+index};
        const void *next[]={p->qkv.data,p->z.data,p->a.data,p->b.data};
        pending->defer=1;
        int bad=gguf_source->finish(pending,n,f->mix_down,f->mix_up,NULL,next,4,NULL);
        pending->defer=0;
        f->mix_down=NULL;
        pending->projection=p->proj.data;
        return bad;
    }
    if (gguf_source && gguf_source->linear_attn && !record && !(pending && pending->states)) {
        const void *weights[5]={&p->qkv,&p->z,&p->a,&p->b,&p->proj};
        int rc=gguf_source->linear_attn(state,p->conv.data,p->norm,p->slope,p->dt,
                                        weights,x,n,out);
        if (rc>=0) return rc;
    }
    if (attention_inputs(f,n,x,ops,4)) return 1;
    delta_rates(p,alphas,betas,n);
    if (gguf_source && gguf_source->delta && !record) {
        for (int t=0; t<n; t++)
            if (gguf_source->delta(state,p->conv.data,qkv_rows+t*8192,gates+t*4096,
                                   p->norm,outputs+t*4096,alphas+t*32,betas+t*32,1)) return 1;
        return attention_output(f,n,outputs,&p->proj,out);
    }
    if (!gpu) widen(filter,p->conv.data,32768);
    for (int t=0; !gpu && t<n; t++) {
        float *packed=qkv_rows+t*8192, *gate=gates+t*4096, *y=outputs+t*4096;
        float *alpha=alphas+t*32, *beta=betas+t*32;
        cf_delta_conv(packed,filter,state->history);
        // GGUF stores the two groups of 16 value heads consecutively.
        gg_delta_layer(packed,gate,p->norm,state->memory,y,alpha,beta,gguf_source!=NULL);
    }
    if (gpu) {
        CudaOutput projection={p->proj.data,out,2048,4096};
        return cuda_delta(n,qkv_rows,p->conv.data,state->history,state->memory,
                          alphas,betas,joined ? NULL : gates,p->norm,NULL,
                          record,&projection,f->attention ? &work->launch : NULL);
    }
    return attention_output(f,n,outputs,&p->proj,out);
}

// Warm up to 24 rows of new bindings at a time. Each cold expert
// contributes three packed matrices and three scale arrays.
enum { EXPERT_VIEWS=24*8*6 };
typedef struct {
    int count;
    Tensor views[EXPERT_VIEWS];
} ExpertReads;

// Each newly bound expert contributes gate, up and down pairs. The
// CUDA dispatcher owns bindings. Workers only read the mapped pages.
static void warm_experts(void *data,int lane,int count) {
    ExpertReads *reads=data;
    for (int i=lane*6; i<reads->count; i+=count*6)
        for (int j=0; j<6; j++) tensor_warm(reads->views+i+j);
}

// NVFP4 uses low nibble first, one E4M3 scale per 16 weights and one
// FP32 scale for the entire matrix. Keep activations in FP32 on the CPU.
static int packed_weights(Layer *f, int id, const char *part, int rows,
                          int cols, PackedBatch *batch, int slot, ExpertReads *reads) {
    char key[160];
    int n=snprintf(key,sizeof(key),MLP "experts.%d.%s_proj.weight",id,part);
    Tensor w,scale,global;
    if (resolve(f,key,&w,0) || strcmp(w.dtype,"U8") || w.rank!=2 ||
        w.shape[0]!=rows || w.shape[1]!=cols/2) return 1;
    strcpy(key+n,"_scale");
    if (resolve(f,key,&scale,0) || strcmp(scale.dtype,"F8_E4M3") || scale.rank!=2 ||
        scale.shape[0]!=rows || scale.shape[1]!=cols/16) return 1;
    strcpy(key+n,"_scale_2");
    if (get(f,key,&global) || strcmp(global.dtype,"F32") || global.rank) return 1;
    float factor;
    memcpy(&factor,global.data,4);
    if (!(factor>0 && factor<1e30f)) return 1;
    if (gpu && ((unsigned long)w.data&1)) return 1;
    if (reads && !f->file) {
        reads->views[reads->count++]=w;
        reads->views[reads->count++]=scale;
        tensor_prefetch(&w);
        tensor_prefetch(&scale);
    }
    batch->weights[slot]=(const unsigned char *)w.data;
    batch->scales[slot]=(const unsigned char *)scale.data;
    batch->factors[slot]=factor;
    return 0;
}

static int packed_projection(Layer *f, int id, const char *part, int rows,
                             int cols, float *x, float *out) {
    if (gguf_source) return gguf_source->expert(f->number,id,*part=='g' ? 0 : *part=='u' ? 1 : 2,x,out);
    PackedBatch batch;
    if (packed_weights(f,id,part,rows,cols,&batch,0,NULL)) return 1;
    if (offload) return offload(LINEAR_NVFP4,batch.weights[0],batch.scales[0],
                                      batch.factors[0],rows,cols,x,out,1);
    return qwen4_nvfp4(batch.weights[0],batch.scales[0],batch.factors[0],x,out,rows,cols);
}

typedef struct {
    Layer *layer;
    int *top;
    float *x;
    float *output;
    int count, bad[8];
} Experts;

static void expert_rows(void *data, int lane, int count) {
    Experts *p=data;
    for (int k=lane; k<p->count; k+=count) {
        float a[512], b[512];
        int id=p->top[k];
        p->bad[k]=1;
        if (packed_projection(p->layer,id,"gate",512,2048,p->x,a) ||
            packed_projection(p->layer,id,"up",512,2048,p->x,b)) continue;
        cf_swiglu(a,b,512);
        p->bad[k]=packed_projection(p->layer,id,"down",2048,512,a,p->output+k*2048);
    }
}

// Shared immutable views live as long as their mapped checkpoint. A cold
// lookup can proceed independently while another worker publishes a view.
enum { VIEW_EMPTY, VIEW_WRITING, VIEW_READY };
typedef struct {
    const unsigned char *weights[3], *scales[3];
    float factors[3];
    int status;
} ExpertView;
static ExpertView experts_by_layer[40][256];

// Layer 1 is the only PLE user. Keep the sparse embedding shards
// borrowed and decode just the bytes selected by each token.
enum { NGRAM_SHARDS=128, SHARD_ROWS=1250028 };
typedef struct {
    long mult[3], offsets[16], sizes[16];
    float decode[256], filter[8192*4];
    Tensor key, value, kn, qn, cn, shard[NGRAM_SHARDS];
    int ready;
} PleWeights;
static PleWeights ple_weights;

typedef struct {
    float queries[Q_PROMPT_MAX*8192], index[Q_PROMPT_MAX*640];
    int selected[Q_PROMPT_MAX*ATTENTION_STRIDE];
    AttentionLaunch launch[Q_PROMPT_MAX/Q_TILE];
} PromptAttention;

// The worker borrows one block at a time. Mixer projections write the
// union on the same stream as the previous reader. They finish before
// the host uses the scores or rebinds any launch slots.
typedef struct {
    float x[Q_PROMPT_MAX*8192], mix[Q_PROMPT_MAX*2048], out[Q_PROMPT_MAX*2048];
    float inject[Q_PROMPT_MAX*4], normalized[Q_TILE*8192];
    union {
        PromptAttention attention;
        struct {
            float qkvz[Q_PROMPT_MAX*12288], decay[Q_PROMPT_MAX*32], rate[Q_PROMPT_MAX*32];
            AttentionLaunch launch;
        } delta;
        struct {
            float scores[Q_PROMPT_MAX*256], hidden[Q_PROMPT_MAX*512], up[Q_PROMPT_MAX*512], gate[Q_PROMPT_MAX];
        } mlp;
    } work;
} PromptWork;

// Only decoder threads need this storage. Keep it out of the TLS block
// allocated for every CPU helper and every driver thread.
struct QWorker {
    PromptWork *prompt;
    AttentionWork attention;
    float saved[Q_TILE-1][8192];
    QState *spare;
    DeltaState *candidate;
    CudaScratch *workspace;
};
static _Thread_local QWorker *decoder;

QWorker *q_worker_detach(void) {
    QWorker *warm=decoder;
    if (warm) warm->workspace=cuda_worker_detach();
    decoder=NULL;
    return warm;
}

int q_worker_start(QWorker *warm) {
    if (!gpu || decoder) return warm!=NULL;
    if (cuda_worker_start(warm ? warm->workspace : NULL)) return 1;
    decoder=warm ? warm : calloc(1,sizeof(QWorker));
    return !decoder;
}

// Every layer in a tile shares the same rotary angles, including the
// compressed key at the start of the preceding (possibly partial) group.
enum { ROTARY_SLOTS=Q_GROUP+Q_PROMPT_MAX };
static _Thread_local float cosine[ROTARY_SLOTS][32], sine[ROTARY_SLOTS][32];
static double frequency[32];
static _Thread_local int rotary_position[ROTARY_SLOTS];

static int cold_expert(Layer *f,int id,int slot,PackedBatch *first,PackedBatch *down,
                       ExpertReads *reads,ExpertView *view) {
    PackedBatch *batch[3]={first,first,down};
    int index[3]={2*slot,2*slot+1,slot};
    if (packed_weights(f,id,"gate",512,2048,first,index[0],reads) ||
        packed_weights(f,id,"up",512,2048,first,index[1],reads) ||
        packed_weights(f,id,"down",2048,512,down,index[2],reads)) return 1;
    // The batch already has valid pointers. Losing the publication
    // race costs no wait and never exposes a partially filled view.
    int empty=VIEW_EMPTY;
    if (!view || !__atomic_compare_exchange_n(&view->status,&empty,VIEW_WRITING,0,
                                              __ATOMIC_RELAXED,__ATOMIC_RELAXED)) return 0;
    for (int j=0; j<3; j++) {
        view->weights[j]=batch[j]->weights[index[j]];
        view->scales[j]=batch[j]->scales[index[j]];
        view->factors[j]=batch[j]->factors[index[j]];
    }
    __atomic_store_n(&view->status,VIEW_READY,__ATOMIC_RELEASE);
    return 0;
}

static int bind_expert(Layer *f,int id,int slot,PackedBatch *first,PackedBatch *down,ExpertReads *reads) {
    ExpertView *view=f->file ? NULL : &experts_by_layer[f->number][id];
    if (!view || __atomic_load_n(&view->status,__ATOMIC_ACQUIRE)!=VIEW_READY)
        return cold_expert(f,id,slot,first,down,reads,view);
    // The hot path needs just the two adjacent gate/up entries and one down entry.
    int pair=2*slot;
    first->weights[pair]=view->weights[0];
    first->weights[pair+1]=view->weights[1];
    first->scales[pair]=view->scales[0];
    first->scales[pair+1]=view->scales[1];
    first->factors[pair]=view->factors[0];
    first->factors[pair+1]=view->factors[1];
    down->weights[slot]=view->weights[2];
    down->scales[slot]=view->scales[2];
    down->factors[slot]=view->factors[2];
    return 0;
}

// Consecutive prompt rows often route to the same expert. Gather them
// once, then scatter back to the original slots before the weighted sum.
static int packed_groups(Layer *f,int n,int count,const int *widths,const int *ids,
                         const float *x,float *output,PackedBatch *first,PackedBatch *down) {
    int head[256],next[Q_TILE*8],active[Q_TILE*8],used=0;
    if (count<1 || count>256) return 1;
    for (int i=0;i<count;i++) head[i]=-1;
    for (int t=0;t<n;t++) for (int j=0;j<widths[t];j++) {
        int slot=t*8+j,id=ids[slot];
        if (id<0 || id>=count) return 1;
        if (head[id]<0) active[used++]=id;
        next[slot]=head[id];
        head[id]=slot;
    }
    float input[Q_TILE*2048],result[Q_TILE*2048],gate[Q_TILE*512],up[Q_TILE*512];
    for (int i=0;i<used;i++) {
        int id=active[i],rows=0;
        if (bind_expert(f,id,0,first,down,NULL)) return 1;
        for (int slot=head[id];slot>=0;slot=next[slot]) {
            if (rows==Q_TILE) return 1;
            memcpy(input+rows++*2048,x+(slot/8)*2048,2048*sizeof(float));
        }
        LinearWeight w[]={{LINEAR_NVFP4,first->weights[0],first->scales[0],first->factors[0]},
                          {LINEAR_NVFP4,first->weights[1],first->scales[1],first->factors[1]},
                          {LINEAR_NVFP4,down->weights[0],down->scales[0],down->factors[0]}};
        int fused=expert_ffn(w,2048,512,rows,input,NULL,0,0,0,result);
        if (fused<0) return 1;
        if (!fused) {
            for (int j=0;j<2;j++)
                if (offload(w[j].type,w[j].data,w[j].scales,w[j].factor,512,2048,
                            input,j ? up : gate,rows)) return 1;
            cf_swiglu(gate,up,rows*512);
            if (offload(w[2].type,w[2].data,w[2].scales,w[2].factor,2048,512,gate,result,rows)) return 1;
        }
        int row=0;
        for (int slot=head[id];slot>=0;slot=next[slot])
            memcpy(output+slot*2048,result+row++*2048,2048*sizeof(float));
    }
    return 0;
}

int q_expert_mass;
ExpertProbe expert_probe;
ExpertPolicy expert_policy;

static int gpu_routed(int n,Layer *f,float *x,float *out,const void *shared,
                      const int *ids,const int *widths,const float *weights,
                      float *hidden,const float *up,const float *gate) {
    PackedBatch local_first,local_down;
    PackedBatch *first=f->queued ? &f->queued->first : &local_first;
    PackedBatch *down=f->queued ? &f->queued->down : &local_down;
    ExpertReads reads;
    reads.count=0;
    ExpertLaunch local;
    ExpertMix mix={weights,hidden,gate,out,shared,widths,up,up ? cf_swiglu : NULL};
    if (f->queued) mix.launch=&f->queued->launch;
    mix.ids=ids;
    ExpertLaunch *plan=mix.launch ? mix.launch : &local;
    if (cuda_expert_plan(n,x,&mix,plan)) return 1;
    // A group decodes each gate/up/down stripe once for up to four
    // tokens. Bind just its leader, including a new leader on hit five.
    if (plan->groups) {
        for (int g=0; g<plan->groups; g++) {
            if (reads.count==EXPERT_VIEWS) {
                q_parallel(warm_experts,&reads);
                reads.count=0;
            }
            int slot=plan->routes[g]&65535;
            if (bind_expert(f,ids[slot],slot,first,down,&reads)) return 1;
        }
    } else {
        for (int t=0; t<n; t++) for (int k=0; k<widths[t]; k++) {
            int slot=t*8+k;
            if (bind_expert(f,ids[slot],slot,first,down,&reads)) return 1;
        }
    }
    if (reads.count>=24) q_parallel(warm_experts,&reads);
    else if (reads.count) warm_experts(&reads,0,1);
    return cuda_expert_launch(n,first,down,x,NULL,&mix,plan);
}

static int routed(int n,Layer *f,int count,float *scores,float *x,float *out,
                  const void *shared,float *hidden,const float *up,const float *gate) {
    PackedBatch first,down;
    int device_moe=gguf_source && gguf_source->moe && f->number<gguf_source->moe_layers;
    int widths[EXPERT_BATCH], ids[EXPERT_BATCH*8];
    float local_weights[Q_TILE*8], output[Q_TILE*8*2048];
    float *weights=f->queued ? f->queued->weights : local_weights;
    if (n>Q_TILE && (!gpu || !f->queued || n>EXPERT_BATCH)) return 1;
    for (int t=0; t<n; t++) {
        int *top=ids+t*8;
        float *row=scores+t*count;
        if (expert_policy.masked[f->number]) {
            for (int i=0;i<count;i++) if (expert_policy.drop[f->number][i]) row[i]=-INFINITY;
        }
        int keep=select_experts(q_expert_mass,count,row,top,weights+t*8);
        if (expert_policy.top && keep>expert_policy.top) {
            keep=expert_policy.top;
            if (normalize_route(weights+t*8,keep)) return 1;
        }
        if (expert_policy.masked[f->number] && keep && !isfinite(row[top[keep-1]])) return 1;
        if (!keep) return 1;
        widths[t]=keep;
        if (expert_probe && f->tokens)
            expert_probe(f->position+t,f->number,f->tokens[t],top,weights+t*8,keep);
        if (f->file) printf("router=%d top_expert=%d ",count,top[0]);
        if (!gpu && !offload && !device_moe) {
            Experts experts;
            experts.count=keep;
            experts.layer=f;
            experts.top=top;
            experts.x=x+t*2048;
            experts.output=output+t*8*2048;
            q_parallel(expert_rows,&experts);
            for (int k=0; k<keep; k++) if (experts.bad[k]) return 1;
        }
    }
    if (device_moe) {
        if (gguf_source->moe_shared && shared && hidden && gate)
            return gguf_source->moe_shared(f->number,x,n,ids,widths,weights,
                                           shared,hidden,gate,out);
        return gguf_source->moe(f->number,x,n,ids,widths,weights,out);
    }
    if (gpu) return gpu_routed(n,f,x,out,shared,ids,widths,weights,hidden,up,gate);
    if (offload && packed_groups(f,n,count,widths,ids,x,output,&first,&down)) return 1;
    memset(out,0,n*2048*sizeof(float));
    for (int t=0; t<n; t++) {
        float *row=out+t*2048;
        for (int k=t*8; k<t*8+widths[t]; k++)
            for (int i=0; i<2048; i++) row[i]+=weights[k]*output[k*2048+i];
    }
    return 0;
}

static void mtp_slice(const Tensor *bank,int id,Tensor *w) {
    *w=*bank;
    w->rank=2;
    w->shape[0]=bank->shape[1];
    w->shape[1]=bank->shape[2];
    w->bytes=bank->bytes/bank->shape[0];
    w->data=bank->data+id*w->bytes;
}

// Only the CUDA dispatcher writes warmed. The two validated banks cover
// 1.5 GiB, but each route consumes at most eight pairs of 4 and 2 MiB.
static void mtp_prepare(const int *top) {
    Tensor pending[16];
    int count=0;
    for (int i=0; i<8; i++) {
        int id=top[i];
        if (__atomic_load_n(&mtp.warmed[id],__ATOMIC_RELAXED)) continue;
        mtp_slice(&mtp.gate_up,id,&pending[count++]);
        mtp_slice(&mtp.down,id,&pending[count++]);
    }
    for (int i=0; i<count; i++) tensor_prefetch(&pending[i]);
    for (int i=0; i<count; i++) tensor_warm(&pending[i]);
    for (int i=0; i<8; i++) __atomic_store_n(&mtp.warmed[top[i]],1,__ATOMIC_RELAXED);
}

static int mtp_project(const Tensor *bank,float *x,float *out,const int *top,int down) {
    if (gpu) return cuda_mtp_bank(bank->data,x,out,top,down);
    for (int i=0; i<8; i++) {
        Tensor w;
        mtp_slice(bank,top[i],&w);
        if (project(x+(down ? i*1024 : 0),&w,out+i*w.shape[0])) return 1;
    }
    return 0;
}

// Use two grids for all eight experts. Keep the CPU activation and
// router-ordered accumulation identical to the separate projections.
static int mtp_routed(float *scores,float *x,float *out) {
    int top[8];
    float weight[8], gate[8*1024], y[8*2048];
    if (select_experts(0,256,scores,top,weight)!=8) return 1;
    if (gpu) mtp_prepare(top);
    if (mtp_project(&mtp.gate_up,x,gate,top,0)) return 1;
    for (int i=0; i<8; i++) cf_swiglu(gate+i*1024,gate+i*1024+512,512);
    if (mtp_project(&mtp.down,gate,y,top,1)) return 1;
    memset(out,0,2048*sizeof(float));
    for (int i=0; i<8; i++)
        for (int j=0; j<2048; j++) out[j]+=weight[i]*y[i*2048+j];
    return 0;
}

static int expert_router(Layer *f, Tensor *router) {
    return get(f,MLP "gate.weight",router) || strcmp(router->dtype,"BF16") ||
           router->rank!=2 || router->shape[0]<8 || router->shape[0]>256 || router->shape[1]!=2048;
}

// Warm target experts in batches before any request can read the views.
// Each CPU lane owns whole layers. Pruned checkpoints have different
// expert counts per layer, so take each count from the validated router.
static int warm_layers(int lane,int count) {
    PackedBatch first,down;
    ExpertReads reads;
    for (int i=lane; i<40; i+=count) {
        Layer f={NULL,i};
        Tensor router;
        if (expert_router(&f,&router)) return 1;
        reads.count=0;
        for (int id=0; id<router.shape[0]; id++) {
            if (expert_policy.drop[i][id]) continue;
            if (bind_expert(&f,id,0,&first,&down,&reads)) return 1;
            if (reads.count==EXPERT_VIEWS) {
                warm_experts(&reads,0,1);
                reads.count=0;
            }
        }
        warm_experts(&reads,0,1);
    }
    return 0;
}

static void *warm_odd_layers(void *result) {
    *(int *)result=warm_layers(1,2);
    return NULL;
}

int q_warm_experts(void) {
    if (!gpu) return 0;
    // Two readers keep NVMe busy without putting every CPU lane into
    // page reclaim. The extra reader has no work once the views are bound.
    pthread_t helper;
    int odd=0;
    if (pool.requested<2 || pthread_create(&helper,NULL,warm_odd_layers,&odd))
        return warm_layers(0,1);
    int even=warm_layers(0,2);
    pthread_join(helper,NULL);
    return even || odd;
}

static int expert_weights(Layer *f,Tensor *w) {
    return expert_router(f,w) ||
        bf16(f,MLP "shared_expert.gate_proj.weight",w+1,512,2048) ||
        bf16(f,MLP "shared_expert.up_proj.weight",w+2,512,2048) ||
        bf16(f,MLP "shared_expert.down_proj.weight",w+3,2048,512) ||
        bf16(f,MLP "shared_expert_gate.weight",w+4,1,2048);
}

static int moe(int n, Layer *f, float *x, float *out) {
    Tensor local_weights[5], *w=f->bd ? f->bd->mlp : local_weights;
    if (expert_weights(f,local_weights)) return 1;
    Tensor router=w[0], gate=w[1], up=w[2], down=w[3], shared=w[4];
    if (gpu && f->mixer && f->number!=MTP_LAYER && !expert_policy.masked[f->number] && cuda_routing()) {
        CudaRoutes r;
        if (cuda_route_project(n,f->mixer,x,router.data,router.shape[0],shared.data,
                               gate.data,up.data,q_expert_mass,&r)) return 1;
        if (expert_policy.top) for (int t=0;t<n;t++) {
            if (r.widths[t]<=expert_policy.top) continue;
            r.widths[t]=expert_policy.top;
            if (normalize_route(r.weights+8*t,r.widths[t])) return 1;
        }
        if (expert_probe && f->tokens) for (int t=0;t<n;t++)
            expert_probe(f->position+t,f->number,f->tokens[t],r.ids+8*t,r.weights+8*t,r.widths[t]);
        return gpu_routed(n,f,x,out,down.data,r.ids,r.widths,r.weights,r.hidden,NULL,r.gate);
    }
    float scores[Q_TILE*256], local[Q_TILE*512], b[Q_TILE*512], gates[Q_TILE];
    float *a=f->queued ? f->queued->hidden : local;
    float *logit=f->queued ? f->queued->gate : gates;
    Projection ops[]={{x,&router,scores},{x,&shared,logit},{x,&gate,a},{x,&up,b}};
    if (projections(n,ops,4,f->mixer)) return 1;
    if (!gpu || f->number==MTP_LAYER) cf_swiglu(a,b,n*512);
    for (int t=0; t<n; t++) logit[t]=1.0/(1.0+exp(-logit[t]));
    if (f->number==MTP_LAYER) {
        if (n!=1 || router.shape[0]!=256 || mtp_routed(scores,x,out)) return 1;
    } else {
        int fused_shared=gguf_source && gguf_source->moe_shared &&
            f->number<gguf_source->moe_layers;
        if (routed(n,f,router.shape[0],scores,x,out,down.data,a,b,logit)) return 1;
        if (gpu || fused_shared) return 0;
    }
    float y[Q_TILE*2048];
    if (project_tile(n,a,&down,y)) return 1;
    for (int t=0; t<n; t++) {
        int base=t*2048;
        float weight=logit[t];
        for (int i=0; i<2048; i++) out[base+i]+=weight*y[base+i];
    }
    return 0;
}

static int first_layer(TensorFile *file, long vocab, long token) {
    Layer zero={file,0};
    Layer *f=&zero;
    float x[8192], mix[2048], injection[4], out[2048];
    if (embedding(f,vocab,token,x) || mix_streams(1,f,"attn",x,mix,injection)) return 1;
    float energy=cf_energy(mix,2048);
    if (!(energy>0 && energy<1e30f)) return 1;
    printf("token=%ld layer=0 attention_input[0]=%.8g squared_norm=%.8g injection[0]=%.8g\n",
           token,(double)mix[0],(double)energy,(double)injection[0]);
    DeltaState *state=calloc(1,sizeof(DeltaState));
    if (!state) return 1;
    int bad=qwen_linear_attention(1,f,state,mix,out,NULL);
    free(state);
    if (bad) return 1;
    cf_hc_add(x,out,injection);
    if (mix_streams(1,f,"mlp",x,mix,injection) || moe(1,f,mix,out)) return 1;
    cf_hc_add(x,out,injection);
    energy=cf_energy(x,8192);
    printf("layer_output_squared_norm=%.8g\n",(double)energy);
    return !(energy>0 && energy<1e30f);
}

static int check_shard(Index *idx, int shard, TensorFile *f, long vocab, long token) {
    Json *j=&f->json;
    for (size_t i=2; i<j->count; i=j->tokens[i+1].next) {
        char *name=json_string(j,i);
        if (!name) return 1;
        int meta=!strcmp(name,"__metadata__");
        Entry *e=find(idx,name);
        free(name);
        if (meta) continue;
        if (!e->key || e->seen || e->shard!=shard || (token<0 && tensor_at(f,i+1,&e->tensor))) return 1;
        if (token<0 && (!strcmp(e->key,EMBED) || strstr(e->key,".ngram_embedding.shard_"))) {
            tensor_sparse(&e->tensor);
            e->prepared=1;
        }
        e->seen=1;
    }
    Entry *emb=find(idx,EMBED);
    if (!emb->key) return 1;
    if (token>=0 && emb->shard==shard) return first_layer(f,vocab,token);
    return 0;
}

static int target_check(const char *dir, long vocab, long token) {
    TensorFile index;
    if (open_in(&index,dir,"model.safetensors.index.json",1)) return 1;
    Json *j=&index.json;
    long total=json_integer(j,json_get(j,json_get(j,1,"metadata"),"total_size"));
    Index idx={0};
    int bad=index_map(&idx,j);
    tensor_close(&index);
    long bytes=0, tensors=0;
    for (int i=0; !bad && i<idx.count; i++) {
        TensorFile shard;
        if (open_in(&shard,dir,idx.files[i],0)) { bad=1; break; }
        bad=check_shard(&idx,i,&shard,vocab,token);
        bytes+=shard.size-shard.base;
        tensors+=shard.count;
        if (token<0 && !bad) {
            mappings[i].data=shard.data;
            mappings[i].size=shard.size;
            shard.data=NULL;
        }
        tensor_close(&shard);
    }
    if (token<0 && !bad && bytes==total && tensors==idx.tensors) {
        memset(experts_by_layer,0,sizeof(experts_by_layer));
        memset(&ple_weights,0,sizeof(ple_weights));
        cuda_free_tiles(tile_storage);
        tile_storage=NULL;
        parallel_decoders=0;
        memset(mixers,0,sizeof(mixers));
        memset(recurrent,0,sizeof(recurrent));
        model=idx;
        return 0;
    }
    if (idx.slots) for (unsigned i=0; i<=idx.mask; i++) free(idx.slots[i].key);
    free(idx.slots);
    if (bad || bytes!=total || tensors!=idx.tensors) {
        fprintf(stderr,"Checkpoint does not match the Qwen4 index or layer layout\n");
        return 1;
    }
    printf("Qwen4 shards=%d tensors=%ld payload=%ld vocab=%ld\n",idx.count,tensors,bytes,vocab);
    return 0;
}

int inspect_qwen4(const char *target, const char *draft, const char *tokenizer, long token) {
    char path[1200];
    snprintf(path,sizeof(path),"%s/tokenizer.json",tokenizer);
    if (access(path,R_OK)) { perror(path); return 1; }
    TensorFile f;
    if (open_in(&f,target,"config.json",1)) return 1;
    Json *j=&f.json;
    size_t text=json_get(j,1,"text_config");
    long vocab=json_integer(j,json_get(j,text,"vocab_size"));
    char *type=json_string(j,json_get(j,text,"model_type"));
    int bad=!type || strcmp(type,"qwen4_moe_text") || token<0 || token>=vocab ||
        json_integer(j,json_get(j,text,"hidden_size"))!=2048 ||
        json_integer(j,json_get(j,text,"num_hidden_layers"))!=40 ||
        json_integer(j,json_get(j,text,"hc_count"))!=4;
    free(type);
    tensor_close(&f);
    if (bad) { fprintf(stderr,"Unsupported Qwen4 configuration or token ID\n"); return 1; }
    if (target_check(target,vocab,token) || open_in(&f,draft,"model.safetensors",0)) return 1;
    Tensor fc;
    Layer draft_layer={&f,0};
    bad=bf16(&draft_layer,"fc.weight",&fc,2048,10240);
    if (!bad) printf("DFlash2 tensors=%ld payload=%ld projection=2048x10240\n",f.count,f.size-f.base);
    tensor_close(&f);
    return bad;
}

int q_context=Q_CONTEXT;

typedef struct {
    float *keys, *values, *index;
    void *metal_index,*mlx_cache;
    unsigned long mirror;
    // Keep the last incomplete group intact even during a speculative tile.
    float raw[Q_GROUP+Q_TILE][128];
    int capacity;
} KV;

static int grow(float **buffer,size_t floats) {
    float *next=realloc(*buffer,floats*sizeof(float));
    if (!next) return 1;
    *buffer=next;
    return 0;
}

static int reserve(KV *kv,int count) {
    if (count<=kv->capacity) return 0;
    int cap=512;
    while (cap<count) cap*=2;
    if (cap>q_context) cap=q_context;
    // A partial grow must never return oversized buffers to the worker.
    kv->capacity=0;
    if (gguf_source && gguf_source->attention) {
        if (gguf_source->attention->resize(&kv->mlx_cache,cap,&kv->keys,&kv->values)) return 1;
    } else if (grow(&kv->keys,cap*512) || grow(&kv->values,cap*512)) return 1;
    if (q_context>Q_VISIBLE) {
        int groups=cap/Q_GROUP;
        if (metal) {
            float *index=metal->resize(&kv->metal_index,groups);
            if (!index) return 1;
            kv->index=index;
        } else if (grow(&kv->index,groups*128)) return 1;
    }
    kv->capacity=cap;
    return 0;
}

typedef struct {
    KV kv;
    int pos, last;
    float hidden[Q_TILE*8192];
} MtpState;

enum { MAX_PAGES=248320/VOCAB_PAGE, DELTA_LAYERS=30 };
struct QVocab {
    int rows, pages[MAX_PAGES];
};

struct QState {
    MtpState *mtp;
    DeltaState *delta;
    void *mlx_delta[DELTA_LAYERS];
    float ple[9][8192];
    int pos, previous[2],greedy_only;
    float final[2048];
    int scored;
    // Prompt hits and recent target predictions belong to this request.
    QVocab output, draft;
    int prompt_hits[MAX_PAGES], recent[MAX_PAGES];
    // Last so a CUDA worker can reset the whole request and keep only
    // the allocations. No key or value is live beyond the new position.
    KV kv[10];
};

int q_mlx_resident(void) {
    return gguf_source && gguf_source->clone && gguf_source->state &&
           !expert_probe && !expert_policy.active && !q_expert_mass;
}

int q_mlx_lookup(void) {
    return q_mlx_resident() && gguf_source->verify && !q_vocab_limit && !q_output_allowed;
}

void q_greedy_only(QState *s,int enabled) { s->greedy_only=enabled; }

int q_vocab(void) { return vocab_size; }
int q_eos(void) { return eos_id; }
int q_vocab_limit, q_draft_vocab_limit;
const unsigned char *q_output_allowed;

static QVocab fixed_pages;

// Compile the page list once before workers start. Only the last physical
// page can be short. Rows stay ordered by their original token IDs.
int q_filter_pages(void) {
    fixed_pages.rows=0;
    int pages=0;
    for (int first=0;first<vocab_size;first+=VOCAB_PAGE) {
        int n=vocab_size-first;
        if (n>VOCAB_PAGE) n=VOCAB_PAGE;
        if (!memchr(q_output_allowed+first,1,n)) continue;
        fixed_pages.pages[pages++]=first/VOCAB_PAGE;
        fixed_pages.rows+=n;
    }
    q_vocab_limit=fixed_pages.rows;
    return !pages;
}

int q_select_vocab(QState *s,const int *ids,int count) {
    s->output.rows=s->draft.rows=0;
    int target=q_vocab_limit && q_vocab_limit<vocab_size ? q_vocab_limit : vocab_size;
    int draft=q_draft_vocab_limit && q_draft_vocab_limit<target ? q_draft_vocab_limit : target;
    if (q_output_allowed) {
        s->output=fixed_pages;
        if (draft>=target) return 0;
    }
    if (draft==vocab_size) return 0;
    int *hits=s->prompt_hits;
    memset(hits,0,sizeof(s->prompt_hits));
    memset(s->recent,0,sizeof(s->recent));
    for (int i=0;i<count;i++) {
        if (ids[i]<0 || ids[i]>=vocab_size) return 1;
        hits[ids[i]/VOCAB_PAGE]++;
    }
    if (!q_output_allowed && target<vocab_size) {
        if (vocab_select(hits,vocab_size,eos_id,target,s->output.pages)) return 1;
        s->output.rows=target;
    }
    if (draft<target) {
        if (vocab_select(hits,vocab_size,eos_id,draft,s->draft.pages)) return 1;
        s->draft.rows=draft;
    }
    return 0;
}

// A slice winner can suggest a useful page even if the draft missed it.
// Prefer repeated prompt pages and the four strongest winners per row.
// Decay the evidence after each tile, including tentative verifier rows.
// This only affects proposals. Target scores and tie order are unchanged.
static int refresh_draft(QState *s,int rows,const int *hints) {
    for (int i=0; i<rows*HEAD_HINTS; i++) {
        if (hints[i]<0) continue;
        s->recent[hints[i]/VOCAB_PAGE]+=i%HEAD_HINTS<4 ? 4 : 1;
    }
    int hits[MAX_PAGES];
    for (int i=0; i<vocab_page_count(vocab_size); i++) {
        hits[i]=s->prompt_hits[i]*5+s->recent[i];
        s->recent[i]/=2;
    }
    return vocab_select(hits,vocab_size,eos_id,s->draft.rows,s->draft.pages);
}

const QVocab *q_target_vocab(const QState *s) {
    return s && s->output.rows ? &s->output : NULL;
}

const QVocab *q_draft_vocab(const QState *s) {
    return s && s->draft.rows ? &s->draft : q_target_vocab(s);
}

const int *q_output_pages(const QVocab *s) { return s ? s->pages : NULL; }
int q_output_rows(const QVocab *s) { return s ? s->rows : vocab_size; }
int q_output_token(const QVocab *s,int row) {
    return s ? vocab_token(s->pages,row) : row;
}

// A worker can exchange an entire verified set of recurrent states with
// a request. Each allocation belongs to exactly one request or worker.
static DeltaState *new_delta(void) {
    DeltaState *state=calloc(DELTA_LAYERS,sizeof(DeltaState));
    if (gpu && state) {
        volatile char *pages=(volatile char *)state;
        for (long i=0; i<DELTA_LAYERS*sizeof(DeltaState); i+=4096) pages[i]=0;
    }
    return state;
}

static QState *allocate_state(int copy_delta) {
    // A CUDA prefix copy fills all 30 recurrent layers before any GPU
    // read, including the first touch of newly allocated pages.
    if (gpu && decoder && decoder->spare) {
        QState *s=decoder->spare;
        decoder->spare=NULL;
        DeltaState *delta=s->delta;
        memset(s,0,offsetof(QState,kv));
        s->delta=delta;
        if (!copy_delta) memset(delta,0,DELTA_LAYERS*sizeof(DeltaState));
        s->previous[0]=s->previous[1]=eos_id;
        return s;
    }
    QState *s=calloc(1,sizeof(QState));
    if (!s) return NULL;
    s->delta=copy_delta ? malloc(DELTA_LAYERS*sizeof(DeltaState)) : new_delta();
    if (!s->delta) { free(s); return NULL; }
    s->previous[0]=s->previous[1]=eos_id;
    return s;
}

// The worker that inherits the startup stream may be waiting in accept.
// Keep the drained host buffers for the first prefix copies, independent
// of which worker gets the connections. Nothing returns to this pool.
static QState *initial[3];
static DeltaState *initial_candidate;
static PromptWork *initial_prompt;

void q_prime_prefixes(void) {
    if (!gpu || !decoder) return;
    initial[0]=decoder->spare;
    decoder->spare=NULL;
    initial[1]=allocate_state(0);
    initial[2]=allocate_state(0);
    initial_candidate=decoder->candidate ? decoder->candidate : new_delta();
    decoder->candidate=NULL;
    initial_prompt=decoder->prompt;
    decoder->prompt=NULL;
}

static void claim_prefix(void) {
    for (int i=0;i<3;i++) {
        if (!__atomic_load_n(initial+i,__ATOMIC_RELAXED)) continue;
        decoder->spare=__atomic_exchange_n(initial+i,NULL,__ATOMIC_RELAXED);
        if (!decoder->spare) continue;
        if (!decoder->candidate) decoder->candidate=__atomic_exchange_n(&initial_candidate,NULL,__ATOMIC_RELAXED);
        if (!decoder->prompt) decoder->prompt=__atomic_exchange_n(&initial_prompt,NULL,__ATOMIC_RELAXED);
        break;
    }
}

QState *q_new(void) { return allocate_state(0); }

static void free_kv(KV *kv) {
    if (kv->mlx_cache) gguf_source->attention->resize(&kv->mlx_cache,0,NULL,NULL);
    else {
        free(kv->keys);
        free(kv->values);
    }
    if (kv->metal_index) metal->resize(&kv->metal_index,0);
    else free(kv->index);
}

// Materialize recurrent buffers only when a host consumer needs them.
static void mlx_states(const QState *src,DeltaState *dst,int release) {
    if (!gguf_source || !gguf_source->state) return;
    for (int i=0;i<DELTA_LAYERS;i++) if (src->mlx_delta[i])
        gguf_source->state(src->mlx_delta[i],dst ? dst[i].history : NULL,
                          dst ? dst[i].memory : NULL,release);
}

int q_position(const QState *s) { return s->pos; }

void q_free(QState *s) {
    if (!s) return;
    mlx_states(s,NULL,1);
    int reuse=gpu && decoder && !decoder->spare;
    for (int i=0; i<10; i++) {
        KV *kv=s->kv+i;
        if (reuse && kv->capacity>0 && kv->capacity<=2048 && !kv->mlx_cache && !kv->metal_index) {
            // Keep at most one dense window per layer. Reset the partial
            // index group and invalidate all rows by resetting pos on use.
            memset(kv->raw,0,sizeof(kv->raw));
            kv->mirror=0;
        } else {
            free_kv(kv);
            if (reuse) memset(kv,0,sizeof(*kv));
        }
    }
    if (s->mtp) {
        free_kv(&s->mtp->kv);
        free(s->mtp);
    }
    if (reuse) decoder->spare=s;
    else {
        if (gguf_source && gguf_source->delta_free && s->delta)
            for (int i=0;i<DELTA_LAYERS;i++) gguf_source->delta_free(s->delta+i);
        free(s->delta);
        free(s);
    }
}

static int copy_kv(KV *dst,const KV *src,int rows) {
    if (!rows) return 0;
    if (reserve(dst,rows)) return 1;
    size_t bytes=rows*512*sizeof(float);
    memcpy(dst->keys,src->keys,bytes);
    memcpy(dst->values,src->values,bytes);
    if (src->index) {
        memcpy(dst->index,src->index,rows/Q_GROUP*128*sizeof(float));
        memcpy(dst->raw,src->raw,sizeof(dst->raw));
    }
    return 0;
}

// Copy only committed rows. The last MTP tile needs the next request's
// first uncached ID, so retain its four target streams and no shifted IDs.
QState *q_clone_prefix(const QState *src,int with_mtp) {
    if (with_mtp && (!src->mtp || src->mtp->pos+Q_TILE!=src->pos)) return NULL;
    if (gpu && decoder && !decoder->spare) claim_prefix();
    int reuse=gpu && decoder && decoder->spare;
    QState *dst=allocate_state(gpu);
    if (!dst) return NULL;
    // Let the GPU copy a resident recurrent buffer alongside the host
    // KV copy. First-touch fresh pages on the CPU to avoid GPU faults.
    if (reuse) {
        if (cuda_copy_delta(dst->delta,src->delta,DELTA_LAYERS)) { q_free(dst); return NULL; }
    } else for (int i=0;i<DELTA_LAYERS;i++) {
        if (!src->mlx_delta[i]) {
            memcpy(dst->delta+i,src->delta+i,sizeof(DeltaState));
        } else {
            if (gguf_source->clone) dst->mlx_delta[i]=gguf_source->clone(src->mlx_delta[i]);
            if (!dst->mlx_delta[i])
                gguf_source->state(src->mlx_delta[i],dst->delta[i].history,dst->delta[i].memory,0);
        }
        if (gguf_source && gguf_source->delta_copy &&
            gguf_source->delta_copy(dst->delta+i,src->delta+i)<0) {
            q_free(dst);
            return NULL;
        }
    }
    memcpy(dst->ple,src->ple,sizeof(dst->ple));
    memcpy(dst->previous,src->previous,sizeof(dst->previous));
    dst->pos=src->pos;
    if (q_has_prediction(src)) {
        memcpy(dst->final,src->final,sizeof(dst->final));
        dst->scored=src->pos;
    }
    int failed=0;
    for (int i=0; i<10 && !failed; i++) failed=copy_kv(&dst->kv[i],&src->kv[i],src->pos);
    if ((reuse && cuda_worker_wait()) || failed) { q_free(dst); return NULL; }
    if (with_mtp) {
        dst->mtp=calloc(1,sizeof(MtpState));
        if (!dst->mtp || copy_kv(&dst->mtp->kv,&src->mtp->kv,src->mtp->pos)) {
            q_free(dst);
            return NULL;
        }
        dst->mtp->pos=src->mtp->pos;
        memcpy(dst->mtp->hidden,src->mtp->hidden,sizeof(dst->mtp->hidden));
    }
    return dst;
}

int q4_bind(const Q4Source *source) {
    gguf_source=source;
    vocab_size=248320;
    eos_id=248044;
    for (int i=0;i<32;i++) frequency[i]=pow(10000000.0,-i/32.0);
    model.mask=4095;
    model.slots=calloc(model.mask+1,sizeof(Entry));
    return !model.slots;
}

int q_load(const char *dir) {
    TensorFile f;
    if (open_in(&f,dir,"config.json",1)) return 1;
    Json *j=&f.json;
    size_t text=json_get(j,1,"text_config");
    long vocab=json_integer(j,json_get(j,text,"vocab_size"));
    long eos=json_integer(j,json_get(j,text,"eos_token_id"));
    mtp_layers=json_integer(j,json_get(j,text,"mtp_num_hidden_layers"));
    char *type=json_string(j,json_get(j,text,"model_type"));
    int bad=!type || strcmp(type,"qwen4_moe_text") ||
        json_integer(j,json_get(j,text,"num_hidden_layers"))!=40 ||
        json_integer(j,json_get(j,text,"hidden_size"))!=2048 ||
        json_integer(j,json_get(j,text,"hc_count"))!=4 ||
        json_integer(j,json_get(j,text,"max_position_embeddings"))<q_context ||
        json_integer(j,json_get(j,text,"indexer_budget"))!=Q_BUDGET ||
        json_integer(j,json_get(j,text,"indexer_compress_ratio"))!=Q_GROUP ||
        json_integer(j,json_get(j,text,"indexer_head_dim"))!=128 ||
        json_integer(j,json_get(j,text,"indexer_n_heads"))!=4 ||
        json_integer(j,json_get(j,text,"indexer_kv_heads"))!=1 ||
        vocab<=0 || vocab>248320 || eos<=0 || eos+2>=vocab;
    free(type);
    tensor_close(&f);
    if (bad) return 1;
    eos_id=eos;
    vocab_size=vocab;
    if (vocab!=248320) {
        if (open_in(&f,dir,"decn.json",1)) return 1;
        size_t ids=json_get(j,1,"new_to_old");
        original=calloc(vocab,sizeof(int));
        if (!original) return 1;
        int n=0;
        for (size_t i=json_first(j,ids); i; i=json_next(j,ids,i)) {
            long id=json_integer(j,i);
            if (n>=vocab || id<0 || id>=248320 || (n && id<=original[n-1])) break;
            original[n++]=id;
        }
        tensor_close(&f);
        if (n!=vocab) return 1;
    }
    for (int i=0; i<32; i++) frequency[i]=pow(10000000.0,-i/32.0);
    return target_check(dir,vocab,-1);
}

static int rotary_slot(int pos) {
    int slot=pos%ROTARY_SLOTS;
    if (rotary_position[slot]!=pos+1) {
        for (int i=0; i<32; i++) {
            double angle=pos*frequency[i];
            cosine[slot][i]=cos(angle);
            sine[slot][i]=sin(angle);
        }
        rotary_position[slot]=pos+1;
    }
    return slot;
}

static void rope_norm(float *dst, float *src, float *weight, int pos,int width) {
    int slot=rotary_slot(pos);
    cf_gemma_group(src,weight,dst,width,1e-6f);
    for (int i=0; i<32; i++) {
        float c=cosine[slot][i], s=sine[slot][i];
        float a=dst[i], b=dst[i+32];
        dst[i]=a*c-b*s;
        dst[i+32]=a*s+b*c;
    }
}

#define ATTN LAYER "self_attn."
// Pool raw keys before normalization. The rotary position of a complete
// group is that of its first token. Never inspect a future tile row.
static void pool_key(KV *kv,const float *key,float *knorm,int pos) {
    int ring=Q_GROUP+Q_TILE;
    memcpy(kv->raw[pos%ring],key,128*sizeof(float));
    int tokens=pos+1;
    if (!(tokens%Q_GROUP)) {
        int start=tokens-Q_GROUP;
        float pooled[128];
        for (int j=0; j<128; j++) {
            float sum=0;
            for (int i=0; i<Q_GROUP; i++) sum+=kv->raw[(start+i)%ring][j];
            pooled[j]=sum/Q_GROUP;
        }
        rope_norm(kv->index+start/Q_GROUP*128,pooled,knorm,start,128);
    }
}

// Only one attention layer at a time consumes scores. Reuse up to 8 MiB
// of host scratch across all layers and requests on the snapshot worker.
static _Thread_local float *index_scores;
static _Thread_local int score_capacity;

static int select_rows(KV *kv,float *index,float *norm,int pos,int n,int *selected,int query_pos) {
    float q[Q_TILE*512];
    int limits[Q_TILE];
    int stride=(pos+n)/Q_GROUP;
    int first=n;
    for (int r=0; r<n; r++) {
        limits[r]=(pos+r+1)/Q_GROUP;
        if (n>1 && metal_tile && limits[r]>=16384 && first==n) first=r;
#ifdef __aarch64__
        if (gpu && pos+r+1>Q_VISIBLE && first==n) first=r;
#else
        if (gpu && limits[r]>=16384 && first==n) first=r;
#endif
    }
    int batch=n>1 && !gpu && (!metal || metal_tile);
    int needed=(batch ? n : first<n ? n-first : 1)*stride;
    if (needed>score_capacity) {
        int cap=1024;
        while (cap<needed) cap*=2;
        if (grow(&index_scores,cap)) return 1;
        score_capacity=cap;
    }
    for (int r=0; r<n; r++) {
        int *list=selected+r*ATTENTION_STRIDE;
        int tokens=pos+r+1;
        if (tokens<=Q_VISIBLE) {
            list[0]=tokens;
            if (gpu) for (int i=0; i<tokens; i++) list[i+1]=i;
            continue;
        }
        float *query=q+r*512;
        for (int h=0; h<512; h+=128) rope_norm(query+h,index+r*640+h,norm,query_pos+r,128);
        if (batch || r>=first) continue;
        if (metal && limits[r]>=16384) {
            if (metal->score(query,kv->metal_index,index_scores,limits[r])) return 1;
        } else cf_qscore(query,kv->index,index_scores,limits[r]);
        list[0]=q_select(tokens,index_scores,list+1);
    }
    if (batch) {
        if (first<n && metal_tile(q+first*512,kv->metal_index,index_scores+first*stride,
                                  stride,limits+first,n-first)) return 1;
        int begin=pos<Q_VISIBLE ? Q_VISIBLE-pos : 0;
        QIndexTile tile={q,kv->index,index_scores,selected,pos,begin,first,n,stride,ATTENTION_STRIDE};
        if (begin+1<n) q_parallel(q_index_rows,&tile);
        else q_index_rows(&tile,0,1);
        return 0;
    }
    // Retain the original reduction tree on both sides of 65536 tokens.
    // Split only a tile spanning this boundary. Each row has its own limit.
    int wide=first;
    while (wide<n && limits[wide]<16384) wide++;
    if (wide>first && cuda_qscore16(wide-first,q+first*512,kv->index,index_scores,stride,limits+first)) return 1;
    if (wide<n && cuda_qscore_tile(n-wide,q+wide*512,kv->index,
                                  index_scores+(wide-first)*stride,stride,limits+wide)) return 1;
    for (int r=first; r<n; r++) {
        int *list=selected+r*ATTENTION_STRIDE;
        list[0]=q_select(pos+r+1,index_scores+(r-first)*stride,list+1);
#if defined(CFLLM_TEST) && defined(__aarch64__)
        // Near ties can change the selected groups even within a tiny
        // float tolerance. Check the original scores on real prefixes.
        if (r<wide) {
            float *cpu=malloc(limits[r]*sizeof(float));
            if (!cpu) return 1;
            cf_qscore(q+r*512,kv->index,cpu,limits[r]);
            int mismatch=memcmp(cpu,index_scores+(r-first)*stride,limits[r]*sizeof(float));
            free(cpu);
            if (mismatch) {
                fprintf(stderr,"ARM64 score mismatch at position %d\n",pos+r);
                return 1;
            }
        }
#endif
    }
    return 0;
}

static int attention(int n, Layer *l, KV *kv, int pos, float *x, float *out) {
    if (n>Q_TILE && (!gpu || !l->attention || l->bd || !decoder || !decoder->prompt ||
                     n>Q_PROMPT_MAX)) return 1;
    if (reserve(kv,pos+n)) return 1;
    PromptAttention *prompt=n>Q_TILE ? &decoder->prompt->work.attention : NULL;
    float local_index[Q_TILE*640], ik[128], iq[128];
    float *index=prompt ? prompt->index : local_index;
    // Only pooled keys survive a dense tile or an MTP KV-only append.
    // The last 128 rows of the packed index projection produce these keys.
    int search=out && pos+n>Q_VISIBLE;
    int stride=search ? 640 : 128;
    Tensor proj,ink,inq;
    if (kv->index) {
        if (bf16(l,ATTN "indexer.index_qk_proj.weight",&proj,640,2048) ||
            bf16(l,ATTN "indexer.k_layernorm.weight",&ink,128,0) ||
            bf16(l,ATTN "indexer.q_layernorm.weight",&inq,128,0)) return 1;
        widen(ik,ink.data,128);
        if (search) widen(iq,inq.data,128);
        else {
            proj.data+=512*2048*2;
            proj.shape[0]=128;
            proj.bytes=128*2048*2;
        }
    }
    Tensor q,k,v,o,qn,kn;
    if (bf16(l,ATTN "q_proj.weight",&q,8192,2048) ||
        bf16(l,ATTN "k_proj.weight",&k,512,2048) ||
        bf16(l,ATTN "v_proj.weight",&v,512,2048) ||
        bf16(l,ATTN "o_proj.weight",&o,2048,4096) ||
        bf16(l,ATTN "q_norm.weight",&qn,256,0) ||
        bf16(l,ATTN "k_norm.weight",&kn,256,0)) return 1;
    AttentionWork local;
    if (l->bd) {
        Tensor *a=l->bd->attn;
        q=a[0]; k=a[1]; v=a[2]; o=a[3];
    }
    AttentionWork *work=l->attention ? l->attention : &local;
    AttentionLaunch *launch=prompt ? prompt->launch : &work->launch;
    float *queries=prompt ? prompt->queries : work->inputs.attention.queries;
    float local_keys[Q_TILE*512], knorm[256], qnorm[256], y[Q_TILE*4096];
    // The last prompt layer has no queries. Borrow their storage for raw keys.
    float *all_keys=prompt && !out ? prompt->queries : local_keys;
    // The persistent ARM64 CUDA path rotates keys directly in the KV cache.
    int device_rope=l->attention && out;
    float *tile_keys=device_rope ? kv->keys+pos*512 : all_keys;
    Projection ops[]={{x,&q,queries},{x,&k,tile_keys},{x,&v,kv->values+pos*512},{x,&proj,index}};
    // MTP prefill only needs the keys and values used by future proposals.
    int first=out ? 0 : 1;
    int defer=kv->mlx_cache && l->pending && gguf_source->chain_cutoff;
    int cutoff=defer && n==1 ? gguf_source->chain_cutoff : 512;
    int on_metal=kv->mlx_cache && n*(pos+n)>=cutoff;
    if (out && on_metal && defer && gguf_source->bridge && l->pending->projection && l->mix_down)
        l->pending->next_cache=kv->mlx_cache;
    if (attention_inputs(l,n,x,ops+first,(kv->index ? 4 : 3)-first)) return 1;
    // Overlap normalization with the independent host index update.
    if (device_rope) {
        for (int r=0; r<n; r++) rotary_slot(pos+r);
        if (cuda_qrope(n,queries,tile_keys,qn.data,kn.data,cosine[0],sine[0],
                       pos,ROTARY_SLOTS,launch)) return 1;
    }
    int *selected=prompt ? prompt->selected : work->inputs.attention.selected;
    if (!l->bd && kv->index) for (int r=0; r<n; r++)
        pool_key(kv,index+(r+1)*stride-128,ik,pos+r);
    if (l->bd) {
        // Keep only completed index groups. The active block is always
        // visible, including future slots. Do not pool any draft keys.
        if (search) {
            for (int r=0;r<n;r++) {
                int *list=selected+r*ATTENTION_STRIDE;
                if (pos>Q_VISIBLE) {
                    if (select_rows(kv,index+r*640,iq,pos-1,1,list,pos+r)) return 1;
                    if (list[0]>Q_VISIBLE-n) list[0]=Q_VISIBLE-n;
                } else {
                    list[0]=Q_VISIBLE-n;
                    for (int t=0;t<list[0];t++) list[t+1]=t;
                }
                for (int t=0;t<n;t++) list[++list[0]]=pos+t;
            }
        } else for (int r=0;r<n;r++) {
            int *list=selected+r*ATTENTION_STRIDE;
            list[0]=pos+n;
            for (int t=0;t<pos+n;t++) list[t+1]=t;
        }
    } else if (search) {
        for (int i=0; i<n; i+=Q_TILE) {
            int rows=n-i>Q_TILE ? Q_TILE : n-i;
            if (select_rows(kv,index+i*640,iq,pos+i,rows,selected+i*ATTENTION_STRIDE,pos+i)) return 1;
        }
    }
    if (!device_rope) {
        widen(knorm,kn.data,256);
        if (out) widen(qnorm,qn.data,256);
        for (int r=0; r<n; r++) {
            float *query_gate=queries+r*8192, *keys=all_keys+r*512;
            int now=pos+r;
            for (int h=0; h<512; h+=256)
                rope_norm(kv->keys+now*512+h,keys+h,knorm,now,256);
            if (!out) continue;
            for (int h=0;h<16;h++) {
                float query[256];
                rope_norm(query,query_gate+h*512,qnorm,now,256);
                memcpy(query_gate+h*512,query,sizeof(query));
            }
        }
    }
    if (!out) { kv->mirror=0; return 0; }
    if (gpu) {
        CudaOutput projection={o.data,out,2048,4096};
        if (l->bd) return cuda_bd_attention(n,queries,kv->keys,kv->values,pos+n,selected,&projection,l->attention ? &work->launch : NULL);
        return cuda_attention(n,queries,kv->keys,kv->values,pos+n,search ? selected : NULL,
                              NULL,&projection,l->attention ? launch : NULL);
    }
    // A short prefix costs less on CPU than a synchronous Metal launch.
    // The host and GPU read the same storage on either side of the cutoff.
    // A chained decode avoids the synchronous readback, so it pays
    // to move attention to Metal earlier than a standalone evaluation.
    if (on_metal) {
        if (gguf_source->attention->run(kv->mlx_cache,pos,n,queries,search ? selected : NULL,
                                        defer ? NULL : y)) return 1;
        if (defer) {
            l->pending->projection=o.data;
            l->pending->attention_cache=kv->mlx_cache;
            return 0;
        }
        return attention_output(l,n,y,&o,out);
    }
    int handled=wide_attention ? wide_attention(&kv->mirror,l->number/4,q_context,512,
                    pos,n,queries,kv->keys,kv->values,search ? selected : NULL,y) : 0;
    if (handled<0) return 1;
    if (!handled) for (int r=0;r<n;r++) {
        int now=pos+r,*list=selected+r*ATTENTION_STRIDE,*rows=list+1;
        int count=search ? list[0] : now+1,sparse=count<now+1;
        for (int h=0;h<16;h++) {
            int base=h/8*256;
            float scores[Q_VISIBLE],high=-1e30f;
            float *query=queries+r*8192+h*512,*gate=query+256;
            for (int t=0;t<count;t++) {
                int row=sparse ? rows[t] : t;
                scores[t]=cf_dot(query,kv->keys+row*512+base,256)/16;
                if (scores[t]>high) high=scores[t];
            }
            float *dst=y+r*4096+h*256;
            if (sparse) cf_sparse_values(scores,kv->values+base,gate,dst,rows,count,high);
            else cf_attention_values(scores,kv->values+base,gate,dst,count,high);
        }
    }
    return attention_output(l,n,y,&o,out);
}

#define PLE LAYER "ple."
#define NGRAM PLE "ple_embedding."
static int table_ids(Layer *l, const char *name, long *values, int n) {
    Tensor t;
    if (get(l,name,&t) || strcmp(t.dtype,"I64") || t.rank!=1 || t.shape[0]!=n) return 1;
    memcpy(values,t.data,n*8);
    return 0;
}

static int prepare_ple(Layer *l,PleWeights *p) {
    Tensor t,conv;
    if (gguf_source) {
        memcpy(p->mult,gguf_source->mult,sizeof(p->mult));
        memcpy(p->offsets,gguf_source->offsets,sizeof(p->offsets));
        memcpy(p->sizes,gguf_source->sizes,sizeof(p->sizes));
    } else if (table_ids(l,NGRAM "layer_multipliers",p->mult,3) ||
        table_ids(l,NGRAM "ngram_heads_offsets",p->offsets,16) ||
        table_ids(l,NGRAM "ngram_heads_vocab_sizes",p->sizes,16) ||
        get(l,NGRAM "ngram_embedding.weight_scale",&t) ||
        strcmp(t.dtype,"F32") || t.bytes!=4) return 1;
    if (bf16(l,PLE "key_proj.weight",&p->key,8192,2048) ||
        bf16(l,PLE "value_proj.weight",&p->value,2048,2048) ||
        bf16(l,PLE "norm_key.weight",&p->kn,8192,0) ||
        bf16(l,PLE "norm_query.weight",&p->qn,8192,0) ||
        bf16(l,PLE "norm_conv.weight",&p->cn,8192,0) ||
        get(l,PLE "conv1d.weight",&conv) || strcmp(conv.dtype,"BF16") ||
        conv.bytes!=8192*4*2) return 1;
    for (int h=0; h<16; h++)
        if (p->sizes[h]<=0 || p->offsets[h]<0 ||
            p->sizes[h]>NGRAM_SHARDS*SHARD_ROWS-p->offsets[h]) return 1;
    widen(p->filter,conv.data,8192*4);
    if (gguf_source) {
        p->ready=1;
        return 0;
    }
    // Publish immutable views before starting the decoders. Resolve only
    // metadata here so the sparse tables stay demand paged.
    for (int i=0; i<NGRAM_SHARDS; i++) {
        char key[160];
        Tensor *shard=p->shard+i;
        snprintf(key,sizeof(key),NGRAM "ngram_embedding.shard_%d.weight",i);
        if (resolve(l,key,shard,0) || strcmp(shard->dtype,"F8_E4M3") ||
            shard->rank!=2 || shard->shape[1]!=128) return 1;
    }
    float scale;
    memcpy(&scale,t.data,4);
    for (int u=0; u<127; u++) {
        int e=u>>3;
        double v=ldexp((u&7)+(e?8:0),e?e-10:-9);
        p->decode[u]=scale*v;
        p->decode[u+128]=-scale*v;
    }
    p->ready=1;
    return 0;
}

static int ngram(const PleWeights *p,int token,int previous,int older,float *out) {
    int ids[]={token,previous,older};
    if (ids[1]==eos_id) ids[2]=eos_id;
    unsigned long term[3];
    for (int i=0; i<3; i++)
        term[i]=(unsigned long)p->mult[i]*(original ? original[ids[i]] : ids[i]);
    long hash=term[0]^term[1];
    for (int h=0; h<16; h++) {
        if (h==8) hash^=term[2];
        long id=hash%p->sizes[h];
        if (id<0) id+=p->sizes[h];
        id+=p->offsets[h];
        if (gguf_source) {
            if (gguf_source->row(id,out+h*128)) return 1;
            continue;
        }
        const Tensor *shard=p->shard+id/SHARD_ROWS;
        long row=id%SHARD_ROWS;
        if (row>=shard->shape[0]) return 1;
        if (!out) {
            Tensor view={.data=shard->data+row*128,.bytes=128};
            tensor_prefetch(&view);
            continue;
        }
        const unsigned char *data=(const unsigned char *)shard->data+row*128;
        for (int j=0; j<128; j++) {
            int u=data[j];
            if ((u&127)==127) return 1;
            out[h*128+j]=p->decode[u];
        }
    }
    return 0;
}

// Each target token needs sixteen sparse 128-byte rows at layer one.
// Queue their reads together before layer zero. Only ple() commits IDs.
static void prefetch_ple(const QState *s,const int *ids,int rows) {
    if (!gpu || gguf_source || !ple_weights.ready) return;
    int previous=s->previous[0],older=s->previous[1];
    for (int i=0;i<rows;i++) {
        if (ngram(&ple_weights,ids[i],previous,older,NULL)) return;
        older=previous;
        previous=ids[i];
    }
}

// Compute the whole row before updating the ring. Keeping exp out of
// the convolution loop leaves its inputs read-only and its sums in FP32.
static void ple_convolve(const float *filter,const float *oldest,const float *middle,
                         const float *recent,const float *current,float *out) {
    for (int i=0; i<2048; i++) {
        float z=filter[i*4+3]*current[i];
        z+=oldest[i]*filter[i*4];
        z+=middle[i]*filter[i*4+1];
        z+=recent[i]*filter[i*4+2];
        out[i]=z;
    }
}

// Only the three-token hash and nine-slot convolution are causal.
// Project the entire input tile between these two ordered passes.
static int ple(Layer *l,QState *s,const int *ids,int n,float *streams) {
    PleWeights *p=&ple_weights;
    if (!p->ready && prepare_ple(l,p)) return 1;
    float input[Q_TILE*2048], keys[Q_TILE*8192], values[Q_TILE*2048];
    for (int r=0; r<n; r++) {
        if (ngram(p,ids[r],s->previous[0],s->previous[1],input+r*2048)) return 1;
        s->previous[1]=s->previous[0];
        s->previous[0]=ids[r];
    }
    Projection ops[]={{input,&p->key,keys},{input,&p->value,values}};
    if (q_projections(n,ops,2)) return 1;
    if (l->bd) memset(values+2048,0,(n-1)*2048*sizeof(float));
    // The next mixer has not used its normalized rows yet. Keep gated
    // values there and replace each consumed key row with its normalized input.
    float *tile=gpu && n>1 ? l->normalized : NULL;
    int start=s->pos%9;
    for (int r=0; r<n; r++) {
        int slot=s->pos%9;
        // Dilation three selects the same history rows for every channel.
        // Replace the oldest entry only after consuming its product.
        float *oldest=s->ple[slot];
        const float *middle=s->ple[(slot+3)%9], *recent=s->ple[(slot+6)%9];
        const float *v=values+r*2048;
        float *x=streams+r*8192;
        for (int h=0; h<8192; h+=2048) {
            float a[2048], b[2048];
            const float *filter=p->filter+h*4;
            cf_gemma_bf16(keys+r*8192+h,(const unsigned short *)p->kn.data+h,a,2048,1e-6f);
            cf_gemma_bf16(x+h,(const unsigned short *)p->qn.data+h,b,2048,1e-6f);
            double d=cf_dot(a,b,2048)/sqrt(2048.0);
            double mag=sqrt(fmax(fabs(d),1e-6));
            float gate=1.0/(1+exp(d<0 ? mag : -mag));
            float *gated=tile ? tile+r*8192+h : a;
            float *current=tile ? keys+r*8192+h : b;
            for (int i=0; i<2048; i++) gated[i]=gate*v[i];
            cf_gemma_bf16(gated,(const unsigned short *)p->cn.data+h,current,2048,1e-6f);
            if (tile) continue;
            // The normalized key has already contributed to the gate.
            // Reuse its input row until all four history taps are read.
            float *dots=keys+r*8192+h;
            ple_convolve(filter,oldest+h,middle+h,recent+h,b,dots);
            memcpy(oldest+h,b,sizeof(b));
            cf_ple_residual(x+h,a,dots,2048);
        }
        s->pos++;
    }
    if (tile) return cuda_ple(n,start,streams,tile,keys,s->ple[0],p->filter);
    return 0;
}

int q_shared_weights(Tensor *embedding, Tensor *head) {
    Layer layer={NULL,0};
    return bf16(&layer,EMBED,embedding,vocab_size,2048) ||
           bf16(&layer,"lm_head.weight",head,vocab_size,2048);
}

static int mtp_bank(Layer *l,const char *name,Tensor *w,int rows,int cols) {
    return resolve(l,name,w,0) || strcmp(w->dtype,"BF16") || w->rank!=3 ||
        w->shape[0]!=256 || w->shape[1]!=rows || w->shape[2]!=cols;
}

int q_mtp_load(void) {
    Layer l={NULL,MTP_LAYER};
    Tensor en,hn;
    if (mtp_layers!=1 || q_shared_weights(&mtp.embedding,&mtp.head) ||
        bf16(&l,"mtp.pre_fc_norm_embedding.weight",&en,2048,0) ||
        bf16(&l,"mtp.pre_fc_norm_hidden.weight",&hn,8192,0) ||
        bf16(&l,"mtp.fc_embedding.weight",&mtp.fc_embed,2048,2048) ||
        bf16(&l,"mtp.fc_hidden.weight",&mtp.fc_hidden,2048,2048) ||
        mtp_bank(&l,MLP "experts.gate_up_proj",&mtp.gate_up,1024,2048) ||
        mtp_bank(&l,MLP "experts.down_proj",&mtp.down,2048,512)) return 1;
    widen(mtp.embed_norm,en.data,2048);
    widen(mtp.hidden_norm,hn.data,8192);
    mtp.enabled=1;
    return 0;
}

// Resolve lazy shared views once before launching parallel decoders.
// Packed mixer and recurrent views already point into the shared tiles.
int q_prepare_workers(void) {
    for (int i=mtp.enabled ? MTP_LAYER : 0;i<40;i++) {
        Layer l={NULL,i};
        MixerWeights *m=mixers[i+1];
        if ((!m[0].ready && prepare_mixer(&l,"attn",m)) ||
            (!m[1].ready && prepare_mixer(&l,"mlp",m+1))) return 1;
        if ((i==MTP_LAYER || i==39) && prepare_mixer(&l,NULL,m+2)) return 1;
        if (i>=0 && i%4!=3 && !recurrent[i].ready && prepare_delta(&l,recurrent+i)) return 1;
        if (i==1 && prepare_ple(&l,&ple_weights)) return 1;
    }
    parallel_decoders=1;
    return 0;
}

int q_mtp_enabled(void) { return mtp.enabled; }

int q_mtp_start(QState *s) {
    if (!mtp.enabled || !s || s->pos || s->mtp) return 1;
    s->mtp=calloc(1,sizeof(MtpState));
    return !s->mtp;
}

// At position t the shared hidden projection consumes four target streams
// and adds the projected embedding of token t+1 to each branch.
static int mtp_input(int n,const int *ids,float *hidden,float *x,float *mix,float *inject) {
    Layer l={NULL,MTP_LAYER};
    float embedding[Q_TILE*2048], z[Q_TILE*2048], norm[8192], row[2048];
    for (int i=0; i<n; i++) {
        if (ids[i]<0 || ids[i]>=vocab_size) return 1;
        widen(row,mtp.embedding.data+ids[i]*4096L,2048);
        cf_gemma_group(row,mtp.embed_norm,embedding+i*2048,2048,1e-6f);
    }
    if (project_tile(n,embedding,&mtp.fc_embed,z)) return 1;
    for (int i=0; i<n; i++) {
        cf_gemma_group(hidden+i*8192,mtp.hidden_norm,norm,8192,1e-6f);
        float *dst=x+i*8192;
        if (project_tile(4,norm,&mtp.fc_hidden,dst)) return 1;
        for (int j=0; j<8192; j++) dst[j]+=z[i*2048+j%2048];
    }
    return mix_streams(n,&l,"attn",x,mix,inject);
}

// Fill only causal KV rows. Use the verified target streams to advance
// through the accepted token and save the last row for the next proposal.
int q_mtp_append(QState *s,const int *next,int rows) {
    MtpState *d=s->mtp;
    if (!d || rows<0 || rows>Q_TILE || d->pos+rows>s->pos) return 1;
    d->last=rows;
    if (!rows) return 0;
    Layer l={NULL,MTP_LAYER};
    float x[Q_TILE*8192], mix[Q_TILE*2048], inject[Q_TILE*4];
    if (mtp_input(rows,next,d->hidden,x,mix,inject) ||
        attention(rows,&l,&d->kv,d->pos,mix,NULL)) return 1;
    d->pos+=rows;
    return 0;
}

typedef struct {
    const QVocab *vocab;
    const unsigned short *weights;
    const float *x;
    float *out;
} SelectedHead;

static void selected_rows(void *data,int lane,int count) {
    SelectedHead *h=data;
    int n=h->vocab->rows;
    for (int i=n*lane/count;i<n*(lane+1)/count;i++) {
        int id=vocab_token(h->vocab->pages,i);
        h->out[i]=cf_bf16_dot(h->x,h->weights+(long)id*2048,2048);
    }
}

static int select_head(const QVocab *s,int n,float *logits,int *best) {
    int rows=q_output_rows(s);
    if (!best) return 0;
    for (int r=0; r<n; r++) {
        float *scores=logits+r*rows;
        int id=-1;
        for (int i=0; i<rows; i++) {
            if (!(scores[i]>-1e20f && scores[i]<1e20f)) return 1;
            if (q_output_allowed && !q_output_allowed[q_output_token(s,i)]) {
                scores[i]=-INFINITY;
                continue;
            }
            if (id<0 || scores[i]>scores[id]) id=i;
        }
        if (id<0) return 1;
        best[r]=q_output_token(s,id);
    }
    return 0;
}

int q_project_head(const QVocab *s,int n,Tensor *head,float *x,float *logits,int *best,float *maxima) {
    int rows=q_output_rows(s);
    const int *pages=s ? s->pages : NULL;
    if (gpu) {
        if (cuda_head(n,head->data,x,rows,logits,best,maxima,pages,NULL)) return 1;
        if (!q_output_allowed || !best) {
            if (pages && best) for (int r=0;r<n;r++) best[r]=vocab_token(pages,best[r]);
            return 0;
        }
    } else if (gguf_source && !strcmp(head->dtype,"GGML")) {
        if (gguf_source->project(head->data,x,logits,n,rows,pages)) return 1;
    } else if (pages) {
        for (int r=0;r<n;r++) {
            SelectedHead h={s,(const unsigned short *)head->data,x+r*2048,logits+r*rows};
            q_parallel(selected_rows,&h);
        }
    } else if (project_tile(n,x,head,logits)) return 1;
    return select_head(s,n,logits,best);
}

// One trained next-token prediction per tile. The first input is known,
// so its KV row is committed whether the proposal matches or not.
int q_mtp_propose(QState *s,int anchor,int *guess,float *logits) {
    MtpState *d=s->mtp;
    if (!d || d->last>=Q_TILE || d->pos+1!=s->pos) return 1;
    Layer l={NULL,MTP_LAYER};
    float x[8192], mix[2048], inject[4], out[2048];
    float *prev=d->hidden+d->last*8192;
    if (mtp_input(1,&anchor,prev,x,mix,inject) ||
        attention(1,&l,&d->kv,d->pos,mix,out)) return 1;
    cf_hc_add(x,out,inject);
    if (mix_streams(1,&l,"mlp",x,mix,inject) || moe(1,&l,mix,out)) return 1;
    cf_hc_add(x,out,inject);
    if (mix_streams(1,&l,NULL,x,mix,NULL) || q_project_head(q_target_vocab(s),1,&mtp.head,mix,logits,guess,NULL)) return 1;
    d->pos++;
    return 0;
}

// The PLE convolution, final head and MTP consume the residual on CPU.
// Otherwise fold the update into the next mixer's CUDA chain.
static void residual(int n,CudaMixer *next,float *x,float *out,float *injection) {
#ifdef __aarch64__
    if (next) {
        for (int i=0; i<n*4; i++)
            injection[i]=2.0f/(1.0f+expf(-injection[i]*0.25f));
        next->block=out;
        return;
    }
#endif
    for (int r=0; r<n; r++) cf_hc_add(x+r*8192,out+r*2048,injection+r*4);
}

#include "overtone.inc"

#if Q_PROMPT_MAX != EXPERT_BATCH || Q_TILE != EXPERT_ROWS
#error "CUDA prompt and routed expert capacities must agree"
#endif

int q_prompt_enabled(const QState *s) {
#ifdef __aarch64__
    return s && gpu && decoder && tile_storage && !s->mtp && !gguf_source && !expert_probe &&
           !expert_policy.active && !cuda_routing() && !cuda_tile_profile();
#else
    return 0;
#endif
}

int q_prompt_rows(int available) {
    if (available<Q_PROMPT_MIN) return 0;
    if (available>Q_PROMPT_MAX) available=Q_PROMPT_MAX;
    return available;
}

static int prompt_delta(Layer *l,PromptWork *w,DeltaState *state,int rows) {
    DeltaWeights *p=recurrent+l->number;
    float *alpha=w->work.delta.decay, *beta=w->work.delta.rate;
    float *qkvz=w->work.delta.qkvz;
    // Only the two host-normalized layers reuse an eight-row input buffer.
    int step=l->number>1 ? rows : Q_TILE;
    for (int r=0; r<rows; r+=step) {
        float *input=w->mix+r*2048;
        l->mixer->block=l->number>1 ? w->out : NULL;
        Projection ops[]={{input,&p->a,alpha+r*32},{input,&p->b,beta+r*32}};
        int n=rows-r<step ? rows-r : step;
        if (mix_streams(n,l,"attn",w->x+r*8192,input,w->inject+r*4) ||
            projections(n,ops,2,l->mixer)) return 1;
    }
    // QKV and Z are adjacent in the packed allocation. Each [12288]
    // row feeds the causal convolution and gate in increasing time order.
    int padded=(rows+Q_TILE-1)/Q_TILE*Q_TILE;
    if (cuda_prompt_qkvz(padded,w->mix,p->packed_qkv,p->packed_z,qkvz)) return 1;
    delta_rates(p,alpha,beta,rows);
    CudaOutput projection={p->proj.data,w->out,2048,4096};
    return cuda_delta(rows,qkvz,p->conv.data,state->history,state->memory,
                      alpha,beta,NULL,p->norm,NULL,NULL,&projection,&w->work.delta.launch);
}

static int prompt_experts(Layer *l,PromptWork *w,int rows) {
    Tensor weights[5];
    if (expert_weights(l,weights)) return 1;
    int count=weights[0].shape[0];
    float *scores=w->work.mlp.scores, *gate=w->work.mlp.gate;
    float *hidden=w->work.mlp.hidden, *up=w->work.mlp.up;
    l->mixer->block=w->out;
    Projection ops[]={{w->mix,weights,scores},{w->mix,weights+4,gate},
                      {w->mix,weights+1,hidden},{w->mix,weights+2,up}};
    if (mix_streams(rows,l,"mlp",w->x,w->mix,w->inject) ||
        projections(rows,ops,4,l->mixer)) return 1;
    for (int t=0;t<rows;t++) gate[t]=1.0/(1.0+exp(-gate[t]));
    return routed(rows,l,count,scores,w->mix,w->out,weights[3].data,hidden,up,gate);
}

// Interior blocks need only the last layer's keys and values. The last
// block also computes a prediction without a separate trip through all layers.
static int prompt_forward(QState *s,const int *ids,int rows,float *taps,int score) {
    if (!q_prompt_enabled(s) || !ids || rows<Q_PROMPT_MIN || rows>Q_PROMPT_MAX || s->pos>q_context-rows) return -1;
    if (!decoder->prompt) decoder->prompt=malloc(sizeof(PromptWork));
    PromptWork *w=decoder->prompt;
    if (!w) return -1;
    CudaMixer mixer={NULL,NULL,NULL,w->normalized};
    ExpertWork next;
    Layer l={NULL,0,&mixer,w->normalized,&next,&decoder->attention};
    int start=s->pos;
    // Only the packed QKVZ projection reads a complete last tile. Its
    // private padding stays zero. All stateful work uses the live count.
    if (rows%Q_TILE) memset(w->mix+rows*2048,0,(Q_TILE-rows%Q_TILE)*2048*sizeof(float));
    for (int r=0; r<rows; r++)
        if (embedding(&l,vocab_size,ids[r],w->x+r*8192)) return -1;
    prefetch_ple(s,ids,rows);
    // A later tile in this block must never grow KV under queued readers.
    for (int i=0; i<10; i++) if (reserve(s->kv+i,start+rows)) return -1;
    for (int i=0; i<40; i++) {
        l.number=i;
        if (i==1) {
            // The first expert layer feeds PLE on the host. PLE advances
            // s->pos once per row. All attention layers use start directly.
            if (cuda_worker_wait()) return -1;
            residual(rows,NULL,w->x,w->out,w->inject);
            for (int r=0;r<rows;r+=Q_TILE)
                if (ple(&l,s,ids+r,rows-r<Q_TILE ? rows-r : Q_TILE,w->x+r*8192)) return -1;
        }
        if (i%4==3) {
            mixer.block=w->out;
            if (mix_streams(rows,&l,"attn",w->x,w->mix,w->inject) ||
                attention(rows,&l,s->kv+i/4,start,w->mix,i==39 && !score ? NULL : w->out)) goto fail;
            if (i==39 && !score) return 0;
        } else if (prompt_delta(&l,w,s->delta+(i-i/4),rows)) goto fail;
        if (taps && i>=20 && i<=36 && i%4==0)
            for (int r=0;r<rows;r++)
                memcpy(taps+r*DFLASH_FEATURES+(i-20)/4*2048,w->mix+r*2048,2048*sizeof(float));
        residual(rows,&mixer,w->x,w->out,w->inject);
        if (prompt_experts(&l,w,rows)) goto fail;
        if (i==39) return cuda_worker_wait() ? -1 : 0;
        if (i) residual(rows,&mixer,w->x,w->out,w->inject);
    }
fail:
    cuda_worker_wait();
    return -1;
}

int q_prompt_block(QState *s,const int *ids,int rows,float *taps,float *logits) {
    if (prompt_forward(s,ids,rows,taps,logits!=NULL)<0) return -1;
    if (!logits) return 0;
    PromptWork *w=decoder->prompt;
    Layer l={NULL,39};
    int last=rows-1;
    float *x=w->x+last*8192;
    residual(1,NULL,x,w->out+last*2048,w->inject+last*4);
    if (mix_streams(1,&l,NULL,x,s->final,NULL)) return -1;
    s->scored=s->pos;
    return q_rescore(s,logits,taps || overtone.width);
}

static int target_head(QState *s,int rows,Tensor *head,float *mix,float *logits,int *best,int draft) {
    if (gpu && draft && !s->output.rows && s->draft.rows) {
        int hints[Q_TILE*HEAD_HINTS];
        if (cuda_head(rows,head->data,mix,vocab_size,logits,best,NULL,NULL,hints) ||
            refresh_draft(s,rows,hints)) return -1;
    } else if (q_project_head(q_target_vocab(s),rows,head,mix,logits,best,NULL)) return -1;
    return best[rows-1];
}

// A long continuation from this prompt can share the prompt projections.
// Run in a private state until every input agrees with the live target.
// The head still consumes at most Q_TILE rows of logits at a time.
int q_verify_history(QState *s,const int *ids,int rows,float *logits,float *taps,
                     int *result,QSelect select_row,void *ctx) {
    if (!ids || !logits || !taps || !result || !q_prompt_enabled(s) ||
        rows<Q_PROMPT_MIN || rows>Q_PROMPT_MAX || s->pos>q_context-rows) return -1;
    for (int i=0;i<rows;i++) if (ids[i]<0 || ids[i]>=vocab_size) return -1;
    // Reserve before borrowing the live KV allocations. The trial only
    // appends past pos. PLE and the partial index rings live inside QState.
    for (int i=0;i<10;i++) if (reserve(s->kv+i,s->pos+rows)) return -1;
    if (!decoder->candidate) decoder->candidate=new_delta();
    if (!decoder->candidate) return 0;
    QState *trial=malloc(sizeof(*trial));
    if (!trial) return 0;
    if (cuda_copy_delta(decoder->candidate,s->delta,DELTA_LAYERS)) goto fail;
    memcpy(trial,s,sizeof(*trial));
    trial->delta=decoder->candidate;
    if (cuda_worker_wait()) goto fail;
    Layer l={NULL,39};
    Tensor head;
    if (bf16(&l,"lm_head.weight",&head,vocab_size,2048) ||
        prompt_forward(trial,ids,rows,taps,1)<0) goto fail;
    PromptWork *w=decoder->prompt;
    residual(rows,NULL,w->x,w->out,w->inject);
    for (int r=0;r<rows;r+=Q_TILE) {
        int n=rows-r<Q_TILE ? rows-r : Q_TILE;
        if (mix_streams(n,&l,NULL,w->x+r*8192,w->mix,NULL) ||
            target_head(trial,n,&head,w->mix,logits,result+r,1)<0) goto fail;
        int width=q_output_rows(q_target_vocab(trial));
        for (int i=r;i<r+n;i++) {
            if (select_row) result[i]=select_row(ctx,result[i],logits+(i-r)*width);
            if (result[i]<0) goto fail;
            if (i+1<rows && (result[i]==eos_id || result[i]==eos_id+2 || result[i]!=ids[i+1])) {
                free(trial);
                return 0;
            }
        }
    }
    decoder->candidate=s->delta;
    memcpy(s,trial,sizeof(*s));
    free(trial);
    return rows;
fail:
    free(trial);
    return -1;
}

int q_has_prediction(const QState *s) {
    return gpu && s && s->pos && s->scored==s->pos;
}

int q_rescore(QState *s,float *logits,int draft) {
    Layer layer={NULL,39};
    Tensor head;
    int best;
    if (!q_has_prediction(s) || !logits ||
        bf16(&layer,"lm_head.weight",&head,vocab_size,2048)) return -1;
    return target_head(s,1,&head,s->final,logits,&best,draft);
}

static int forward(QState *s,const int *ids,int n,int sample,float *logits,float *taps,
                   int *predictions,const DeltaRecord *trial) {
    if (!s || !ids || n<1 || n>Q_TILE || s->pos>q_context-n || (sample && !logits)) return -1;
    float normalized[Q_TILE*8192];
    CudaMixer mixer={NULL,NULL,NULL,normalized,NULL,NULL};
    Layer layer={NULL,0,gpu ? &mixer : NULL,normalized};
    layer.tokens=ids;
    layer.position=s->pos;
    ExpertWork next;
#ifdef __aarch64__
    if (gpu && s->pos) layer.attention=&decoder->attention;
#endif
    float x[Q_TILE*8192], mix[Q_TILE*2048], injection[Q_TILE*4], out[Q_TILE*2048];
    for (int r=0; r<n; r++)
        if (embedding(&layer,vocab_size,ids[r],x+r*8192)) return -1;
    prefetch_ple(s,ids,n);
    int winner=-1;
    Q4Pending pending={0};
    if (gguf_source && gguf_source->finish && !expert_probe && !expert_policy.active &&
        !q_expert_mass && !taps && !trial) {
        pending.streams=x;
        pending.context=normalized;
        pending.injection=injection;
        if (gguf_source->state) pending.states=s->mlx_delta;
        layer.pending=&pending;
    } else if (gguf_source && gguf_source->state) {
        mlx_states(s,s->delta,1);
        memset(s->mlx_delta,0,sizeof(s->mlx_delta));
    }
    int linear=0;
    int start=s->pos;
    for (int i=0; i<40; i++) {
        layer.number=i;
        if (i==1 && ple(&layer,s,ids,n,x)) return -1;
        int tap=taps && i>=20 && i<=36 && i%4==0;
        float *input=gpu && !tap ? cuda_mixed_rows() : mix;
        if (mix_streams(n,&layer,"attn",x,input,injection)) goto fail;
        if (i%4==3) {
            if (attention(n,&layer,s->kv+i/4,start,input,out)) goto fail;
        } else {
            DeltaRecord record;
            if (trial) {
                record.steps=trial->steps+linear*n*STEP_FLOATS;
                record.last=trial->last ? trial->last+linear : NULL;
            }
            if (qwen_linear_attention(n,&layer,s->delta+linear,input,out,trial ? &record : NULL)) goto fail;
            linear++;
        }
        // Only the five draft taps need host-visible attention inputs.
        if (tap) for (int r=0; r<n; r++)
            memcpy(taps+r*DFLASH_FEATURES+(i-20)/4*2048,input+r*2048,2048*sizeof(float));
        if (layer.pending) {
            MixerWeights *m=&mixers[i+1][1];
            if (!m->ready && prepare_mixer(&layer,"mlp",m)) goto fail;
            pending.layer=i;
            pending.norm=m->w[0].data;
            pending.down=m->w[1].data;
            pending.up=m->w[2].data;
            // Attach the full output head to the final layer. Page filters
            // and explicit vocabulary limits still use the host selector.
            if (i==39 && sample && pending.states && !q_target_vocab(s)) {
                MixerWeights *last=&mixers[i+1][2];
                Tensor output;
                if ((!last->ready && prepare_mixer(&layer,NULL,last)) ||
                    bf16(&layer,"lm_head.weight",&output,vocab_size,2048)) goto fail;
                pending.next_norm=last->w[0].data;
                pending.logits=logits;
                if (s->greedy_only && gguf_source->greedy && !q_output_allowed)
                    pending.best=predictions ? predictions : &winner;
                pending.verify=predictions!=NULL;
                const void *next_head[]={output.data};
                if (gguf_source->finish(&pending,n,last->w[1].data,last->w[2].data,
                                        NULL,next_head,1,&pending.logits)) goto fail;
            } else if ((i==0 || i==39) &&
                gguf_source->finish(&pending,n,NULL,NULL,NULL,NULL,0,NULL)) goto fail;
            continue;
        }
        residual(n,layer.mixer,x,out,injection);
        input=gpu ? cuda_mixed_rows() : mix;
        // CPU prepares the next layer while the GPU finishes this one.
        // PLE and the final head need the result on the host immediately.
#ifdef __aarch64__
        // Avoid overlapping the initial checkpoint faults or a new KV
        // allocation with an outstanding launch on pageable host memory.
        int reuse=start>0 && (i%4!=2 || s->kv[(i+1)/4].capacity>=start+n);
        layer.queued=gpu && reuse && i>0 && i<39 ? &next : NULL;
#endif
        // Keep routing on the GPU unless a policy or probe needs host scores.
        if (gguf_source && gguf_source->mix && !expert_probe && !expert_policy.active && !q_expert_mass) {
            if (mix_block(n,&layer,"mlp",x,out,injection,i)) goto fail;
        } else if (mix_streams(n,&layer,"mlp",x,input,injection) || moe(n,&layer,input,out)) goto fail;
        mixer.block=NULL;
        residual(n,i==0 || i==39 ? NULL : layer.mixer,x,out,injection);
    }
    if (s->mtp) memcpy(s->mtp->hidden,x,n*8192*sizeof(float));
    if (!sample) return 0;
    Tensor head;
    int rows=trial ? n : 1;
    int single, *best=predictions ? predictions : &single;
    if (pending.best) return pending.best[0];
    if (pending.logits)
        return select_head(NULL,1,logits,best) ? -1 : best[0];
    if (mix_streams(rows,&layer,NULL,x+(n-rows)*8192,mix,NULL) ||
        bf16(&layer,"lm_head.weight",&head,vocab_size,2048)) return -1;
    if (gpu && !trial) {
        memcpy(s->final,mix,sizeof(s->final));
        s->scored=s->pos;
    }
    return target_head(s,rows,&head,mix,logits,best,taps || overtone.width);
fail:
    // Validation or KV growth can fail before the first consumer launches.
    if (layer.queued || layer.attention) cuda_worker_wait();
    return -1;
}

int q_tile(QState *s,const int *ids,int n,int sample,float *logits,float *taps) {
    return forward(s,ids,n,sample,logits,taps,NULL,NULL);
}

// A speculative tile appends KV rows but leaves the committed portion
// untouched, including the incomplete group in the Q_GROUP+Q_TILE ring.
// Retain the immutable MLX arrays and the small PLE ring until acceptance.
static int verify_mlx(QState *s,const int *ids,int rows,float *logits,int *result) {
    void *saved[DELTA_LAYERS]={0};
    int used=-1,start=s->pos;
    int previous[]={s->previous[0],s->previous[1]};
    float (*ring)[8192]=malloc(rows*sizeof(*ring));
    if (!ring) return -1;
    for (int i=0;i<rows;i++) memcpy(ring[i],s->ple[(start+i)%9],sizeof(*ring));
    for (int i=0;i<DELTA_LAYERS;i++) {
        if (!s->mlx_delta[i] || !(saved[i]=gguf_source->clone(s->mlx_delta[i]))) goto done;
    }
    if (forward(s,ids,rows,1,logits,NULL,result,NULL)<0) goto done;
    used=cf_verified_rows(ids+1,result,rows,eos_id,eos_id+2);
    if (used<rows) {
        mlx_states(s,NULL,1);
        memcpy(s->mlx_delta,saved,sizeof(saved));
        memset(saved,0,sizeof(saved));
        for (int i=0;i<rows;i++) memcpy(s->ple[(start+i)%9],ring[i],sizeof(*ring));
        memcpy(s->previous,previous,sizeof(previous));
        s->pos=start;
        // Rebuild only committed state, skipping the vocabulary head.
        if (forward(s,ids,used,0,NULL,NULL,NULL,NULL)<0) used=-1;
    }
done:
    for (int i=0;i<DELTA_LAYERS;i++) if (saved[i]) gguf_source->state(saved[i],NULL,NULL,1);
    free(ring);
    return used;
}

// The first input is an already emitted anchor. Every verification
// commits at least this row, even on a first-token rejection.
int q_verify_scored(QState *s,const int *ids,int rows,float *logits,float *taps,
                    int *result,QSelect select_row,void *ctx) {
    if (rows<2 || rows>Q_TILE) return -1;
    // Prompt lookup needs verification without a DFlash feature buffer.
    if (!s || !ids || !logits || !result || s->pos>q_context-rows) return -1;
    for (int i=0; i<rows; i++) if (ids[i]<0 || ids[i]>=vocab_size) return -1;
    if (!gpu) {
        if (!s->greedy_only || taps || !q_mlx_lookup() || q_target_vocab(s)) return -1;
        return verify_mlx(s,ids,rows,logits,result);
    }
    // Only the PLE ring needs a host snapshot. Each CUDA worker
    // produces and consumes the speculative recurrent updates on device.
    float (*saved)[8192]=decoder->saved;
    float *trial=cuda_replay_buffer(rows,DELTA_LAYERS);
    if (!trial) return -1;
    int start=s->pos, previous=s->previous[0];
    for (int i=1; i<rows; i++)
        memcpy(saved[i-1],s->ple[(start+i)%9],sizeof(saved[0]));
    // A wide DFlash tile often commits every row. Keep its final state
    // separate from the live prefix so a complete match needs no replay.
    // On short tiles or allocation failure, commit the anchor in place.
    if (rows>4 && !decoder->candidate) decoder->candidate=new_delta();
    DeltaRecord record={trial,rows>4 ? decoder->candidate : NULL};
    if (forward(s,ids,rows,1,logits,taps,result,&record)<0) return -1;
    if (select_row) {
        int width=q_output_rows(q_target_vocab(s));
        for (int i=0;i<rows;i++) {
            result[i]=select_row(ctx,result[i],logits+i*width);
            if (result[i]<0) return -1;
            if (result[i]==eos_id || result[i]==eos_id+2 || i+1==rows || result[i]!=ids[i+1]) break;
        }
    }
    int used=cf_verified_rows(ids+1,result,rows,eos_id,eos_id+2);
    // KV entries past pos are unreachable and overwritten on the next append.
    for (int i=used; i<rows; i++)
        memcpy(s->ple[(start+i)%9],saved[i-1],sizeof(saved[0]));
    s->pos=start+used;
    s->previous[0]=ids[used-1];
    s->previous[1]=used>1 ? ids[used-2] : previous;
    if (record.last && used==rows) {
        DeltaState *old=s->delta;
        s->delta=decoder->candidate;
        decoder->candidate=old;
    } else {
        // The separate destination left the original state unchanged.
        int committed=record.last ? 0 : 1;
        if (used>committed && cuda_replay(s->delta[0].history,trial+committed*STEP_FLOATS,
                                    used-committed,rows*STEP_FLOATS,DELTA_LAYERS)) return -1;
    }
    return used;
}

int q_verify_tile(QState *s,const int *ids,int rows,float *logits,float *taps,int *result) {
    return q_verify_scored(s,ids,rows,logits,taps,result,NULL,NULL);
}

int q_step(QState *s,int token,int sample,float *logits) {
    return q_tile(s,&token,1,sample,logits,NULL);
}

int q_step_tapped(QState *s,int token,int sample,float *logits,float *taps) {
    return q_tile(s,&token,1,sample,logits,taps);
}

int q_prefill(QState *s,const int *ids,int n,float *logits) {
    if (!s || !ids || n<1 || n>q_context-s->pos || !logits) return -1;
    for (int i=0; i<n; i++) if (ids[i]<0 || ids[i]>=vocab_size) return -1;
    while (n>Q_TILE) {
        int rows=q_prompt_enabled(s) ? q_prompt_rows(n) : Q_TILE;
        if (rows==n) return q_prompt_block(s,ids,rows,NULL,logits);
        if ((rows>Q_TILE ? q_prompt_block(s,ids,rows,NULL,NULL) : q_tile(s,ids,rows,0,NULL,NULL))<0) return -1;
        ids+=rows;
        n-=rows;
    }
    return q_tile(s,ids,n,1,logits,NULL);
}

#ifdef CFLLM_TEST
int q_same_state(const QState *a,const QState *b) {
    mlx_states(a,a->delta,0);
    mlx_states(b,b->delta,0);
    if (a->pos!=b->pos || memcmp(a->previous,b->previous,sizeof(a->previous)) ||
        memcmp(a->delta,b->delta,DELTA_LAYERS*sizeof(DeltaState)) || memcmp(a->ple,b->ple,sizeof(a->ple))) return 0;
    for (int i=0; i<10; i++) {
        size_t bytes=a->pos*512*sizeof(float);
        if (!bytes) continue;
        if (q_context>Q_VISIBLE) {
            size_t groups=a->pos/Q_GROUP;
            if (groups && memcmp(a->kv[i].index,b->kv[i].index,groups*128*sizeof(float))) return 0;
            for (int t=groups*Q_GROUP; t<a->pos; t++) {
                int r=t%(Q_GROUP+Q_TILE);
                if (memcmp(a->kv[i].raw[r],b->kv[i].raw[r],128*sizeof(float))) return 0;
            }
        }
        if (memcmp(a->kv[i].keys,b->kv[i].keys,bytes) ||
            memcmp(a->kv[i].values,b->kv[i].values,bytes)) return 0;
    }
    return 1;
}
#endif
