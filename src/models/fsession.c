#include "../experts.h"
#include "fsession.h"
#include "../train/fhead.h"
#include "../kernels/fcuda.h"
#include "../guide.h"
#include "../speculative.h"
#include "../timing.h"
#include "../config.h"
#include "qwen4.h"
#include <math.h>
#include <dlfcn.h>
#include <poll.h>
#include <pthread.h>
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// Admit one row at a time from each active HTTP worker. Only the oldest
// pending worker dispatches. A matrix mismatch stays queued for its own
// turn so independently advancing conversations never block on a barrier.
enum { BATCH_ROWS=32, BATCH_FLOATS=BATCH_ROWS*32768 };
typedef struct BatchRow {
    const LinearWeight *w;
    const float *x;
    const void *norm;
    float *out;
    int width,rows,hidden,gelu;
    float eps;
    int done,rc;
    struct BatchRow *next;
} BatchRow;

typedef struct FlashBatch {
    pthread_mutex_t lock;
    pthread_cond_t changed;
    Linear project;
    BatchRow *first;
    int busy,active;
    float x[BATCH_FLOATS],out[BATCH_FLOATS];
} FlashBatch;

static _Thread_local FlashBatch *bound_batch;

static int same_operation(const BatchRow *a,const BatchRow *b) {
    if (a->width!=b->width || a->rows!=b->rows || a->hidden!=b->hidden ||
        a->norm!=b->norm || a->eps!=b->eps || a->gelu!=b->gelu) return 0;
    for (int i=0;i<(a->hidden ? 3 : 1);i++) {
        const LinearWeight *x=a->w+i,*y=b->w+i;
        if (x->data!=y->data || x->type!=y->type || x->scales!=y->scales || x->factor!=y->factor) return 0;
    }
    return 1;
}

static int dispatch(FlashBatch *b,BatchRow *row) {
    if (!b || row->width<1 || row->width>32768 || row->rows<1 || row->rows>BATCH_FLOATS)
        return row->hidden ? -1 : 1;
    pthread_mutex_lock(&b->lock);
    BatchRow **tail=&b->first;
    while (*tail) tail=&(*tail)->next;
    *tail=row;
    pthread_cond_broadcast(&b->changed);
    while (!row->done && (b->busy || b->first!=row))
        pthread_cond_wait(&b->changed,&b->lock);
    if (!row->done) {
        b->busy=1;
        // Never delay an isolated request. With peers in flight, allow
        // a short window for rows arriving from host normalization.
        if (b->active>1 && !row->next) {
            struct timespec until;
            clock_gettime(CLOCK_REALTIME,&until);
            until.tv_nsec+=50000;
            if (until.tv_nsec>=1000000000) { until.tv_nsec-=1000000000; until.tv_sec++; }
            pthread_cond_timedwait(&b->changed,&b->lock,&until);
        }
        BatchRow *group[BATCH_ROWS];
        int n=0,limit=BATCH_FLOATS/row->rows;
        if (limit>BATCH_ROWS) limit=BATCH_ROWS;
        BatchRow **link=&b->first;
        while (*link && n<limit) {
            BatchRow *p=*link;
            if (p==row || same_operation(row,p)) {
                group[n++]=p;
                *link=p->next;
            } else link=&p->next;
        }
        pthread_mutex_unlock(&b->lock);
        if (n>1) for (int i=0;i<n;i++)
            memcpy(b->x+i*row->width,group[i]->x,row->width*sizeof(float));
        const float *x=n>1 ? b->x : row->x;
        float *out=n>1 ? b->out : row->out;
        const LinearWeight *w=row->w;
        int rc=row->hidden ?
            linear_ffn(w,row->width,row->hidden,n,x,row->norm,0,row->eps,row->gelu,out) :
            b->project(w->type,w->data,w->scales,w->factor,row->rows,row->width,x,out,n);
        if (n>1 && rc==(row->hidden ? 1 : 0)) for (int i=0;i<n;i++)
            memcpy(group[i]->out,out+i*row->rows,row->rows*sizeof(float));
        pthread_mutex_lock(&b->lock);
        for (int i=0;i<n;i++) { group[i]->rc=rc; group[i]->done=1; }
        b->busy=0;
        pthread_cond_broadcast(&b->changed);
    }
    pthread_mutex_unlock(&b->lock);
    return row->rc;
}

static int batch_project(int type,const void *data,const unsigned char *scales,float factor,
                         int rows,int cols,const float *x,float *out,int n) {
    if (n!=1) return bound_batch->project(type,data,scales,factor,rows,cols,x,out,n);
    LinearWeight w={type,data,scales,factor};
    BatchRow row={.w=&w,.x=x,.out=out,.width=cols,.rows=rows};
    return dispatch(bound_batch,&row);
}

static int batch_ffn(const LinearWeight *w,int width,int hidden,int n,const float *x,
                     const void *norm,int bf16,float eps,int gelu,float *out) {
    if (n!=1) return linear_ffn(w,width,hidden,n,x,norm,bf16,eps,gelu,out);
    if (bf16) return 0;
    BatchRow row={.w=w,.x=x,.norm=norm,.out=out,.width=width,.rows=width,
                  .hidden=hidden,.gelu=gelu,.eps=eps};
    return dispatch(bound_batch,&row);
}

static void active(FlashSession *q,int delta) {
    FlashBatch *b=q->engine->batch;
    if (!b) return;
    pthread_mutex_lock(&b->lock);
    b->active+=delta;
    pthread_mutex_unlock(&b->lock);
}

// One immutable snapshot between publications. Only prompt positions are
// shared. Recurrent state cannot be restored by copying a KV prefix.
typedef struct FlashPrefix {
    pthread_mutex_t lock;
    int cap,count,ids[256];
    unsigned short kv[];
} FlashPrefix;

static int prefix_copy(FlashSession *q,int n,int restore) {
    FlashPrefix *p=q->engine->prefix;
    FlashState *s=&q->state;
    const FlashShape *shape=s->model->shape;
    long stride=shape->family==FLASH_GLM ? 576 : 2*shape->kv*shape->head;
    if (s->gpu) return fg_prefix(s,p->kv,p->cap,n,stride,restore);
    for (int l=0;l<shape->layers;l++) {
        unsigned short *shared=p->kv+l*stride*p->cap;
        unsigned short *local=s->w->cache+l*stride*s->cap;
        memcpy(restore ? local : shared,restore ? shared : local,n*stride*sizeof(*local));
    }
    return 0;
}

static int prefix_restore(FlashSession *q,int local,int limit) {
    FlashPrefix *p=q->engine->prefix;
    if (!p || q->state.image || local>=limit || local>=p->cap) return local;
    pthread_mutex_lock(&p->lock);
    int matched=0;
    while (matched<limit && matched<p->count && p->ids[matched]==q->prompt[matched]) matched++;
    if (matched>local) {
        if (prefix_copy(q,matched,1)) local=-1;
        else {
            memcpy(q->history,p->ids,matched*sizeof(int));
            local=matched;
        }
    }
    pthread_mutex_unlock(&p->lock);
    return local;
}

static void prefix_publish(FlashSession *q,int n) {
    FlashPrefix *p=q->engine->prefix;
    if (!p || q->state.image) return;
    if (n>p->cap) n=p->cap;
    pthread_mutex_lock(&p->lock);
    if (p->count<n || memcmp(p->ids,q->prompt,n*sizeof(int))) {
        p->count=0;
        if (!prefix_copy(q,n,0)) {
            memcpy(p->ids,q->prompt,n*sizeof(int));
            p->count=n;
        }
    }
    pthread_mutex_unlock(&p->lock);
}

int fs_adapter(FlashEngine *e,const char *path) {
    if (!path) return 0;
    e->adapter=fhead_read(path,&e->model);
    return !e->adapter;
}

void fs_unload(FlashEngine *e) {
    free(e->adapter);
    e->adapter=NULL;
    if (e->batch) {
        pthread_mutex_destroy(&e->batch->lock);
        pthread_cond_destroy(&e->batch->changed);
        free(e->batch);
        e->batch=NULL;
        bound_batch=NULL;
    }
    if (e->prefix) {
        pthread_mutex_destroy(&e->prefix->lock);
        free(e->prefix);
        e->prefix=NULL;
    }
    if (e->metal) e->metal->close();
    e->metal=NULL;
    if (e->linear) linear_close();
    e->linear=NULL;
    ft_close(e->tokens);
    flash_close(&e->model);
    e->tokens=NULL;
}

int fs_load(FlashEngine *e,const char *path,int cap,int device,long budget,int workers) {
    memset(e,0,sizeof(*e));
    Flash *m=&e->model;
    if (flash_open(m,path)) return 1;
    e->cap=cap ? cap : m->context<8192 ? m->context : 8192;
    const char *staged=getenv("CFLLM_CUDA_STAGED");
    // The CUDA graph keeps router IDs in device scratch. Offline probes
    // use staged projections so IDs are available before the next layer.
    e->cuda=!expert_probe && !expert_policy.active && device==DEVICE_CUDA && m->shape->family!=FLASH_GEMMA3 && !(staged && !strcmp(staged,"1"));
    e->backend=e->cuda ? "CUDA" : device==DEVICE_CUDA ? "staged CUDA" :
        device==DEVICE_HIP ? "HIP" : "CPU";
    e->workers=workers;
    if (e->cap>m->context || e->cap<1 || workers<1 || workers>64) {
        fprintf(stderr,"Invalid Flash context or workers (maximum context %d)\n",m->context);
        goto fail;
    }
    long cache=flash_cache(m->shape,e->cap);
    // The four GB reserve includes one row workspace, tokenizer, driver,
    // thread stacks and the OS. Charge each additional worker separately.
    long extra=sizeof(FlashWork)+8L*e->cap+16L*m->shape->vocab+33554432L;
    e->estimate=m->size+cache*workers+4000000000L+(workers-1)*extra;
    if (!budget) budget=32000000000L;
    if (e->estimate>budget) {
        fprintf(stderr,"Flash estimated %ld bytes exceeds budget %ld (weights %ld, cache %ld x %d, reserve 4000000000)\n",
                e->estimate,budget,m->size,cache,workers);
        goto fail;
    }
    if (e->cuda) {
        int stage=fg_needs_staging(m->size,cache+sizeof(FlashWork),workers);
        if (stage<0) goto fail;
        if (stage) { e->cuda=0; e->backend="staged CUDA"; }
    }
    if (!e->cuda && (device==DEVICE_HIP || device==DEVICE_CUDA)) {
        e->linear=linear_open(device,0);
        if (!e->linear) goto fail;
    }
    if (device==DEVICE_METAL || device==DEVICE_AUTO) {
        if (m->shape->family==FLASH_HYBRID && m->shape->heads==16) {
            static void *lib;
            if (!lib) lib=dlopen("build/flash-metal.dylib",RTLD_NOW);
            const FlashMetal *(*open_metal)(const Flash *)=lib ? dlsym(lib,"flash_metal_open_v9") : NULL;
            if (open_metal) e->metal=open_metal(m);
        }
        if (e->metal) e->backend="Metal";
        else if (device==DEVICE_METAL) {
            fprintf(stderr,"Flash Metal requires Qwen3.5 4B or 9B in Q8_0, Q4_K or Q6_K and a working Metal build\n");
            goto fail;
        }
        if (device==DEVICE_AUTO && !quiet) fprintf(stderr,"Auto device: %s\n",e->backend);
    }
    const char *disable=getenv("CFLLM_FLASH_NO_DRAFT");
    if (m->shape->family==FLASH_HYBRID && e->cap>=4 && cf_draft_enabled() &&
        !(disable && !strcmp(disable,"1"))) {
        long bytes=3*flash_cache(m->shape,0);
        if (budget-e->estimate>=workers*bytes &&
            (!e->cuda || !fg_needs_staging(m->size,cache+sizeof(FlashWork)+bytes,workers))) {
            e->snapshots=bytes;
            e->estimate+=workers*bytes;
        }
    }
    // Prioritize conversation history over exact repeats. Never evict
    // resident weights or verification scratch to make room for either.
    if (m->shape->family==FLASH_HYBRID) {
        long bytes=flash_cache(m->shape,0);
        // An optional third Metal bank keeps the leading system messages
        // reusable even when the next user question changes.
        int banks=e->metal ? 3 : 2;
        for (int i=1;i<=banks;i++) {
            long work=cache+sizeof(FlashWork)+e->snapshots+i*bytes;
            if (budget-e->estimate<workers*bytes || (e->cuda && fg_needs_staging(m->size,work,workers))) break;
            e->checkpoint+=bytes;
            e->estimate+=workers*bytes;
        }
        long scores=m->shape->vocab*sizeof(float);
        if (e->metal && e->checkpoint>=2*bytes && budget-e->estimate>=workers*scores) {
            e->score_bytes=scores;
            e->estimate+=workers*scores;
        }
        if (e->metal && e->cap>=2*FLASH_METAL_ROWS && e->checkpoint==3*bytes &&
            budget-e->estimate>=workers*bytes) {
            e->checkpoint+=bytes;
            e->estimate+=workers*bytes;
        }
    }
    if (workers>1 && e->linear && budget-e->estimate>=(long)sizeof(FlashBatch)) {
        FlashBatch *b=calloc(1,sizeof(*b));
        if (!b || pthread_mutex_init(&b->lock,NULL)) { free(b); goto fail; }
        if (pthread_cond_init(&b->changed,NULL)) {
            pthread_mutex_destroy(&b->lock);
            free(b);
            goto fail;
        }
        b->project=e->linear;
        e->batch=b;
        e->estimate+=sizeof(*b);
    }
    if (workers>1 && m->shape->family!=FLASH_HYBRID) {
        long spare=budget-e->estimate-sizeof(FlashPrefix);
        if (spare>64L*1024*1024) spare=64L*1024*1024;
        long row=flash_cache(m->shape,1);
        int slots=spare>0 ? spare/row : 0;
        if (slots>256) slots=256;
        if (slots>e->cap) slots=e->cap;
        if (slots>0) {
            long bytes=sizeof(FlashPrefix)+row*slots;
            FlashPrefix *p=calloc(1,bytes);
            if (p && !pthread_mutex_init(&p->lock,NULL)) {
                p->cap=slots;
                e->prefix=p;
                e->estimate+=bytes;
            } else free(p);
        }
    }
    e->tokens=ft_open(m);
    if (e->tokens) return 0;
fail:
    fs_unload(e);
    return 1;
}

void fs_free(FlashSession *q) {
    free(q->state.tile_ws);
    q->state.tile_ws=NULL;
    q->state.tile_ws_floats=0;
    gg_gemm_release(&q->state.gemm);
    for (int i=0;i<16;i++) gg_gemm_release(&q->state.egemm[i]);
    if (q->state.gpu) fg_close(&q->state);
    else {
        free(q->state.partial);
        if (q->state.metal_workspace) q->state.metal->release(q->state.metal_workspace);
        else {
            free(q->state.snapshots);
            free(q->state.w);
        }
    }
    free(q->prompt);
    free(q->prompt_scores);
    free(q->hidden);
    free(q->history);
    memset(q,0,sizeof(*q));
}

static void checkpoints(FlashState *s,long offset,long bytes) {
    if (!bytes) return;
    long bank=flash_cache(s->model->shape,0);
    s->history_state=(float *)((char *)s->w+offset);
    if (bytes>bank) s->prompt_state=(float *)((char *)s->w+offset+bank);
    if (bytes>2*bank) s->system_state=(float *)((char *)s->w+offset+2*bank);
    if (bytes>3*bank) s->prefix_state=(float *)((char *)s->w+offset+3*bank);
}

int fs_allocate(FlashSession *q,FlashEngine *e,int cap,FlashSession *peer) {
    memset(q,0,sizeof(*q));
    if (cap<1 || cap>e->cap) return 1;
    q->engine=e;
    FlashState *s=&q->state;
    s->model=&e->model;
    s->linear=e->linear;
    if (s->linear) s->greedy=linear_greedy;
    if (s->linear) s->ffn=linear_ffn;
    if (e->metal) {
        s->metal=e->metal;
        s->metal_pick=1;
        s->linear=e->metal->project;
    }
    if (e->batch) {
        s->linear=batch_project;
        s->ffn=batch_ffn;
    }
    // A staged linear backend can run the F16 head. I2_S projections
    // use the host packed dot and need the model-specific activation.
    if (s->model->hist[FLASH_I2_S]) s->ffn=NULL;
    s->cap=cap;
    long bytes=sizeof(FlashWork)+flash_cache(e->model.shape,cap);
    q->prompt=malloc(cap*sizeof(int));
    q->history=malloc(cap*sizeof(int));
    if (e->adapter) q->hidden=malloc(4*e->model.shape->width*sizeof(float));
    if (q->prompt && q->history && (!e->adapter || q->hidden)) {
        if (e->cuda) {
            if (!fg_open(s,bytes+e->checkpoint,peer ? &peer->state : NULL)) {
                checkpoints(s,bytes,e->checkpoint);
                if (cap>=4 && e->snapshots) fg_snapshots(s,e->snapshots);
                return 0;
            }
        } else {
            long base=bytes+e->checkpoint;
            if (s->metal) s->w=s->metal->workspace(base+(cap>=4 ? e->snapshots : 0),&s->metal_workspace);
            if (!s->w) s->w=calloc(1,base);
            if (!s->w) { fs_free(q); return 1; }
            checkpoints(s,bytes,e->checkpoint);
            // Optional host tile. Allocation failure keeps ordinary decoding.
            if (cap>=4 && (s->model->shape->family!=FLASH_HYBRID || e->snapshots)) {
                int scores=4*s->model->shape->vocab;
                s->partial=malloc((scores>FLASH_MAX_VOCAB ? scores : FLASH_MAX_VOCAB)*sizeof(float));
                if (s->partial) s->tile_scores=s->partial;
                else s->partial=malloc(FLASH_MAX_VOCAB*sizeof(float));
                if (s->partial && e->snapshots)
                    s->snapshots=s->metal_workspace ? (float *)((char *)s->w+base) : malloc(e->snapshots);
            }
            return 0;
        }
    }
    fs_free(q);
    return 1;
}

int fs_bind(FlashSession *q) {
    bound_batch=q->engine->batch;
    if (q->state.gpu) return fg_bind();
    long cpus=sysconf(_SC_NPROCESSORS_ONLN)/q->engine->workers;
    q_threads(cpus>16 ? 16 : cpus>0 ? cpus : 1);
    return 0;
}

int fs_input(FlashSession *q,Json *j,int chat,int think,int cap) {
    FlashTokens *t=q->engine->tokens;
    q->history_end=q->system_end=0;
    if (cap<1) return -1;
    if (!chat) {
        char *raw=json_string(j,json_get(j,1,"prompt"));
        if (!raw) return -1;
        int n=ft_raw(t,raw,q->prompt,cap);
        free(raw);
        return n;
    }
    size_t list=json_get(j,1,"messages");
    if (!json_is(j,list,'[')) return -1;
    FlashMessage *messages=calloc(1024,sizeof(FlashMessage));
    if (!messages) return -1;
    int n=-1,count=0;
    for (size_t i=json_first(j,list);i;i=json_next(j,list,i)) {
        if (count==1024) goto done;
        FlashMessage *m=messages+count++;
        m->role=json_string(j,json_get(j,i,"role"));
        m->body=json_string(j,json_get(j,i,"content"));
        if (!m->role || !m->body) goto done;
    }
    n=ft_chat(t,messages,count,think,q->prompt,cap,&q->history_end,&q->system_end);
done:
    for (int i=0;i<count;i++) { free((void *)messages[i].role); free((void *)messages[i].body); }
    free(messages);
    return n;
}

static const char *piece(void *t,int id,size_t *len) {
    const char *p=ft_piece(t,id);
    // Empty control strings must not satisfy a constrained JSON step.
    if (!*p) p="\xff";
    *len=strlen(p);
    return p;
}

static int sample_target(FlashSession *q,const float *scores) {
    FlashState *s=&q->state;
    int vocab=s->model->shape->vocab;
    if (s->gpu || q->engine->adapter) for (int i=0;i<vocab;i++)
        if (!isfinite(scores[i])) return -1;
    return sample_row(&q->sampling,&q->seed,scores,vocab,piece,q->engine->tokens);
}

static int sample_prompt(FlashSession *q) {
    FlashState *s=&q->state;
    float *scores=s->gpu ? fg_scores(s) : s->w->logits;
    if (q->engine->adapter) {
        if (flash_hidden(s,q->hidden,1)) return 1;
        fhead_add(q->engine->adapter,q->hidden,scores);
    }
    q->token=sample_target(q,scores);
    return q->token<0;
}

static int advance(FlashSession *q,int token,int predict) {
    FlashState *s=&q->state;
    if (s->pos>=s->cap) return 1;
    q->history[s->pos]=token;
    if (flash_step(s,token,predict ? &q->token : NULL)) return 1;
    if (!predict || !s->sampling) return 0;
    return sample_prompt(q);
}

// Retain the first greedy prediction or unsampled scores with the prompt KV.
// Generated positions never overwrite the prompt. Any other prefill
// invalidates the prediction before it can modify the KV or history.
static int prefill(FlashSession *q,int n,const Sampling *sampling,int client,int capture) {
    FlashState *s=&q->state;
    if (n<1 || n>s->cap) return 1;
    q->sampling=*sampling;
    s->sampling=capture || q->engine->adapter || output_allowed || sampling->guide ||
                (sampling->temperature && sampling->top_k!=1);
    q->seed=sampling->seed<0 ? 1 : sampling->seed;
    int hybrid=s->model->shape->family==FLASH_HYBRID;
    int history=s->history_state && !s->image ? q->history_end : 0;
    int system=s->system_state && !capture && q->system_end<history ? q->system_end : 0;
    // With one bank, raw prompts can still use it for the final state.
    if (!history && s->history_state && !s->prompt_state && !s->image) history=n;
    int reusable=!s->sampling && !s->image && (!hybrid || s->prompt_state || history==n);
    int resample=s->sampling && q->engine->score_bytes && !capture && !s->image &&
                 !q->engine->adapter && !output_allowed && !sampling->guide;
    const char *disable=getenv("CFLLM_FLASH_NO_DRAFT");
    int verify=!(disable && !strcmp(disable,"1")) && flash_can_verify(s) &&
               (!s->image || n>=s->image_start+FV_TOKENS);
    cf_lookup_init_scored(&q->lookup,sampling,verify ? 4 : 0);
    memset(q->cost,0,sizeof(q->cost));
    const char *trace=getenv("CFLLM_FLASH_TRACE");
    if (trace && !strcmp(trace,"1")) q->lookup.trace=1;
    if (((reusable && n==q->greedy_length) || (resample && n==q->scored_length)) && n<=s->pos &&
        !memcmp(q->history,q->prompt,n*sizeof(int))) {
        q->cached=n;
        if (resample) {
            s->pos=n;
            q->token=sample_target(q,q->prompt_scores);
            return q->token<0;
        }
        // A completed greedy reply is already in history[n..pos).
        // Keep the live recurrent state there for the next turn.
        if (q->greedy_stop>=0 && n<s->pos) q->replay=n+1;
        else s->pos=n;
        q->token=q->greedy_first;
        return 0;
    }
    q->greedy_length=0;
    q->scored_length=0;
    q->greedy_stop=-1;
    q->replay=0;
    int i=0;
    while (i<n-1 && i<s->pos && q->history[i]==q->prompt[i]) i++;
    int matched=i;
    // A KV-only rewind is invalid for a recurrent model. Either continue
    // at its live position, restore the exact prompt boundary or restart.
    if (hybrid && i<s->pos) {
        if (s->prompt_pos && s->prompt_pos<=i) i=s->prompt_pos;
        else if (s->history_pos && s->history_pos<=i) i=s->history_pos;
        else i=s->system_pos<=i ? s->system_pos : 0;
        if (s->prefix_pos>i && s->prefix_pos<=matched) i=s->prefix_pos;
    }
    if (i<s->prompt_pos) s->prompt_pos=0;
    if (i<s->history_pos) s->history_pos=0;
    if (i<s->system_pos) s->system_pos=0;
    if (i<s->prefix_pos) s->prefix_pos=0;
    // Keep one tile before the end of long prompts on the first pass.
    // Once two requests diverge, refine the checkpoint to their actual
    // shared tokens. Never replace the chat history or system boundary.
    int prefix=0;
    if (s->prefix_state && !capture && !s->image) {
        int end=history ? history : n;
        if (matched>i && matched>=system+8 && matched<end) prefix=matched;
        else if (!s->prefix_pos && n-system>=2*FLASH_METAL_ROWS && n-FLASH_METAL_ROWS<end)
            prefix=n-FLASH_METAL_ROWS;
    }
    i=prefix_restore(q,i,n-1);
    if (i<0) { s->pos=0; return 1; }
    s->pos=q->cached=i;
    int tile=n-i>4 && flash_can_tile(s);
    // CPU prefill tiles: dense_verify() already implements the
    // four-position path for CPU (used by speculative decode); prompt
    // ingestion used single steps, re-reading every weight matrix per
    // token. Tiles never cover the final token (n-i>4 guard), so the
    // head projection is skipped for them. GLM/hybrid keep singles:
    // their CPU tile forms are not yet batched.
    int cpu_tile=!s->gpu && verify && !tile &&
        s->model->shape->family!=FLASH_GLM && s->model->shape->family!=FLASH_HYBRID;
    int chunk_ok=flash_can_prefill_chunk(s);
    while (i<n) {
        struct pollfd fd={client,0,0};
        if (client>=0 && poll(&fd,1,0)>0 && (fd.revents&(POLLHUP|POLLERR))) return fg_drain(s) ? 1 : 2;
        // Preserve the last position for prediction. A tile never
        // crosses a CUDA attention schedule change, even on prefix hits.
        int end=i<history ? history : n;
        if (chunk_ok && end-i>1) {
            int cnt=end-i-1;
            if (cnt>256) cnt=256;
            if (!s->gpu ||
                fg_schedule(s->model->shape,i+1)==fg_schedule(s->model->shape,i+cnt)) {
                memcpy(q->history+i,q->prompt+i,cnt*sizeof(int));
                if (flash_prefill_chunk(s,q->prompt+i,cnt)) { fg_drain(s); s->pos=0; return 1; }
                i+=cnt;
                continue;
            }
        }
        if (s->metal && n-i>=2) {
            int rows=s->metal_workspace ? FLASH_METAL_ROWS : 8;
            int count=n-i<rows ? n-i : rows;
            int history_row=i<history && history<i+count ? history-i : 0;
            if (i<system && system<=i+count) s->system_pos=system;
            memcpy(q->history+i,q->prompt+i,count*sizeof(int));
            if (i+count==history) s->save=s->history_state;
            else if (i+count==n) s->save=s->prompt_state;
            int last=i+count==n;
            s->prefix_row=i<prefix && prefix<=i+count ? prefix-i : 0;
            int bad=flash_metal_prefill(s,q->prompt+i,count,last ? &q->token : NULL,history_row);
            if (s->prefix_row) s->prefix_pos=prefix;
            s->prefix_row=0;
            s->save=NULL;
            if (bad || (last && s->sampling && sample_prompt(q))) {
                s->pos=s->prompt_pos=s->history_pos=s->system_pos=s->prefix_pos=0;
                return 1;
            }
            i+=count;
            if (history_row || i==history) s->history_pos=history;
            if (i==n && s->prompt_state) s->prompt_pos=i;
            continue;
        }
        if ((tile || cpu_tile) && end-i>4 &&
            (!s->gpu || fg_schedule(s->model->shape,i+1)==fg_schedule(s->model->shape,i+4))) {
            memcpy(q->history+i,q->prompt+i,4*sizeof(int));
            if (tile) {
                if (flash_prompt4(s,q->prompt+i)) { fg_drain(s); s->pos=0; return 1; }
            } else {
                int best[4];
                s->head_skip=1;
                int rc=flash_verify4(s,q->prompt+i,best);
                s->head_skip=0;
                if (rc) { fg_drain(s); s->pos=0; return 1; }
            }
            i+=4;
        } else {
            if (i+1==history) s->save=s->history_state;
            else if (i+1==n && !s->image) s->save=s->prompt_state;
            int failed=advance(q,q->prompt[i],i==n-1);
            s->save=NULL;
            if (failed) { fg_drain(s); s->pos=s->prompt_pos=s->history_pos=s->system_pos=s->prefix_pos=0; return 1; }
            i++;
            if (i==history) s->history_pos=i;
            if (i==n && s->prompt_state && !s->image) s->prompt_pos=i;
        }
    }
    if (reusable) {
        q->greedy_length=n;
        q->greedy_first=q->token;
    } else if (resample && s->prompt_pos==n) {
        // Decode overwrites the workspace. Keep only the prompt row,
        // so new seeds and sampling parameters still take effect.
        if (!q->prompt_scores) q->prompt_scores=malloc(q->engine->score_bytes);
        if (q->prompt_scores) {
            memcpy(q->prompt_scores,s->w->logits,q->engine->score_bytes);
            q->scored_length=n;
        }
    }
    prefix_publish(q,n);
    return 0;
}

// Feed known assistant tokens through the same causal state used by chat.
// A fresh prompt predicts the first label. Continuation batches start by
// consuming the final known token from the preceding batch.
int fs_features(FlashSession *q,int prompt,const int *inputs,int rows,float *hidden,float *logits) {
    FlashState *s=&q->state;
    const FlashShape *p=s->model->shape;
    if (q->engine->adapter || rows<1 || prompt<0 || prompt>s->cap ||
        rows>s->cap-(prompt ? prompt-1 : s->pos)) return 1;
    if (prompt) {
        Sampling greedy={0};
        if (prefill(q,prompt,&greedy,-1,1) || flash_hidden(s,hidden,1)) return 1;
        memcpy(logits,s->gpu ? fg_scores(s) : s->w->logits,p->vocab*sizeof(float));
        hidden+=p->width;
        logits+=p->vocab;
        rows--;
    } else if (!s->sampling || !s->pos) return 1;
    while (rows) {
        int best[4],pos=s->pos;
        int tile=rows>=4 && flash_can_verify(s) &&
            (!s->gpu || fg_schedule(p,pos+1)==fg_schedule(p,pos+4));
        int n=tile ? 4 : 1;
        memcpy(q->history+pos,inputs,n*sizeof(int));
        if (tile) {
            if (flash_verify4(s,inputs,best)) return 1;
            flash_commit4(s,4);
        } else if (flash_step(s,*inputs,best)) return 1;
        if (flash_hidden(s,hidden,n)) return 1;
        const float *scores=tile ? s->tile_scores : s->gpu ? fg_scores(s) : s->w->logits;
        memcpy(logits,scores,n*p->vocab*sizeof(float));
        inputs+=n;
        hidden+=n*p->width;
        logits+=n*p->vocab;
        rows-=n;
    }
    return 0;
}

int fs_begin(FlashSession *q,int n,const Sampling *sampling,int client) {
    active(q,1);
    int rc=prefill(q,n,sampling,client,0);
    active(q,-1);
    return rc;
}

// Include the committed token in lookup history. Prompt and learned
// guesses both require target verification of the causal prefix.
static int next_verified(FlashSession *q,int remaining) {
    FlashState *s=&q->state;
    CfLookup *d=&q->lookup;
    int id=cf_lookup_take(d);
    if (id>=0) { q->token=id; return 0; }
    int start=s->pos;
    const FlashShape *p=s->model->shape;
    if (remaining<4 || start>s->cap-4 ||
        (s->gpu && fg_schedule(p,start+1)!=fg_schedule(p,start+4)))
        return advance(q,q->token,1);
    q->history[start]=q->token;
    // Image placeholders share an ID but carry different embeddings.
    // Only the text following the image can supply draft candidates.
    int offset=s->image ? s->image_start+FV_TOKENS : 0;
    double begin=seconds();
    int rows=cf_lookup_plan(d,q->history+offset,start+1-offset,4,p->vocab,p->eos,-1);
    for (int i=1;rows==4 && i<4;i++)
        if (ft_stop(q->engine->tokens,d->ids[i])) rows=1;
    if (rows!=4) {
        if (advance(q,q->token,1)) return 1;
        cf_draft_delay(q->cost,1,1,(int)((seconds()-begin)*1e6));
        return 0;
    }
    if (flash_verify4(s,d->ids,d->ready)) return 1;
    if (q->engine->adapter && flash_hidden(s,q->hidden,4)) return 1;
    // Sample exactly the same rows as single-token decoding. The first
    // correction is live, but all subsequent rows have the wrong prefix.
    if (s->sampling) for (int i=0;i<4;i++) {
        float *scores=s->tile_scores+i*p->vocab;
        if (q->engine->adapter) fhead_add(q->engine->adapter,q->hidden+i*p->width,scores);
        int token=sample_target(q,scores);
        if (token<0) return 1;
        d->ready[i]=token;
        if (i==3 || token!=d->ids[i+1]) break;
    }
    int used=cf_lookup_commit(d,4,p->eos,-1);
    memcpy(q->history+start,d->ids,used*sizeof(int));
    flash_commit4(s,used);
    q->token=cf_lookup_take(d);
    // Include target sampling and rollback, but exclude streaming time.
    // Give a fully matched tile a second chance after a cold graph launch.
    double elapsed=seconds()-begin;
    int prior=q->cost[4];
    int wait=cf_draft_delay(q->cost,4,used,(int)(elapsed*1e6));
    if ((used<4 || prior>0) && wait>d->delay) d->delay=wait;
    if (d->trace)
        fprintf(stderr,"%s lookup position=%d proposed=3 matched=%d verify_ms=%.3f backoff=%d source=%s\n",
                p->family==FLASH_GLM ? "GLM" : p->name,start,used-1,elapsed*1000,d->delay,
                d->learned ? "learned" : "prompt");
    return 0;
}

int fs_next(FlashSession *q,int remaining) {
    if (q->replay) {
        q->token=q->replay<q->state.pos ? q->history[q->replay++] : q->greedy_stop;
        return 0;
    }
    active(q,1);
    int rc=q->lookup.width ? next_verified(q,remaining) : advance(q,q->token,1);
    active(q,-1);
    if (!rc) {
        if (q->state.metal && q->greedy_length && q->lookup.cursor==q->lookup.available &&
            ft_stop(q->engine->tokens,q->token))
            q->greedy_stop=q->token;
        return 0;
    }
    q->state.pos=0;
    return 1;
}
