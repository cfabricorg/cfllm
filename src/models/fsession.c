#include "fsession.h"
#include "../kernels/fcuda.h"
#include "../guide.h"
#include "../config.h"
#include "qwen4.h"
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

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

void fs_unload(FlashEngine *e) {
    if (e->prefix) {
        pthread_mutex_destroy(&e->prefix->lock);
        free(e->prefix);
        e->prefix=NULL;
    }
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
    e->cap=cap ? cap : 8192;
    const char *staged=getenv("CFLLM_CUDA_STAGED");
    e->cuda=device==DEVICE_CUDA && m->shape->family!=FLASH_GEMMA3 && !(staged && !strcmp(staged,"1"));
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
    long extra=sizeof(FlashWork)+8L*e->cap+4L*m->shape->vocab+33554432L;
    e->estimate=m->size+cache*workers+4000000000L+(workers-1)*extra;
    if (!budget) budget=32000000000L;
    if (e->estimate>budget) {
        fprintf(stderr,"Flash estimated %ld bytes exceeds budget %ld (weights %ld, cache %ld x %d, reserve 4000000000)\n",
                e->estimate,budget,m->size,cache,workers);
        goto fail;
    }
    if (!e->cuda && (device==DEVICE_HIP || device==DEVICE_CUDA)) {
        e->linear=linear_open(device,0);
        if (!e->linear) goto fail;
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
    if (q->state.gpu) fg_close(&q->state);
    else free(q->state.w);
    free(q->prompt);
    free(q->history);
    memset(q,0,sizeof(*q));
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
    s->cap=cap;
    long bytes=sizeof(FlashWork)+flash_cache(e->model.shape,cap);
    q->prompt=malloc(cap*sizeof(int));
    q->history=malloc(cap*sizeof(int));
    if (q->prompt && q->history) {
        if (e->cuda) {
            if (!fg_open(s,bytes,peer ? &peer->state : NULL)) return 0;
        } else if ((s->w=calloc(1,bytes))) return 0;
    }
    fs_free(q);
    return 1;
}

int fs_bind(FlashSession *q) {
    if (q->state.gpu) return fg_bind();
    long cpus=sysconf(_SC_NPROCESSORS_ONLN)/q->engine->workers;
    q_threads(cpus>16 ? 16 : cpus>0 ? cpus : 1);
    return 0;
}

static const char *piece(void *t,int id,size_t *len) {
    const char *p=ft_piece(t,id);
    // Empty control strings must not satisfy a constrained JSON step.
    if (!*p) p="\xff";
    *len=strlen(p);
    return p;
}

static int advance(FlashSession *q,int token,int predict) {
    FlashState *s=&q->state;
    if (s->pos>=s->cap) return 1;
    q->history[s->pos]=token;
    if (flash_step(s,token,predict ? &q->token : NULL)) return 1;
    if (!predict || !s->sampling) return 0;
    float *scores=s->gpu ? fg_scores(s) : s->w->logits;
    if (s->gpu) for (int i=0;i<s->model->shape->vocab;i++)
        if (!isfinite(scores[i])) return 1;
    q->token=sample_row(&q->sampling,&q->seed,scores,s->model->shape->vocab,piece,q->engine->tokens);
    return q->token<0;
}

// At least the final prompt token is replayed to obtain fresh logits.
// Recurrent layers may continue a prefix but cannot roll back their state.
int fs_begin(FlashSession *q,int n,const Sampling *sampling,int client) {
    FlashState *s=&q->state;
    if (n<1 || n>s->cap) return 1;
    q->sampling=*sampling;
    s->sampling=sampling->guide || (sampling->temperature && sampling->top_k!=1);
    q->seed=sampling->seed<0 ? 1 : sampling->seed;
    int i=0;
    while (i<n-1 && i<s->pos && q->history[i]==q->prompt[i]) i++;
    if (s->model->shape->family==FLASH_HYBRID && i<s->pos) i=0;
    i=prefix_restore(q,i,n-1);
    if (i<0) { s->pos=0; return 1; }
    s->pos=q->cached=i;
    int tile=n-i>4 && flash_can_tile(s);
    while (i<n) {
        struct pollfd fd={client,0,0};
        if (client>=0 && poll(&fd,1,0)>0 && (fd.revents&(POLLHUP|POLLERR))) return fg_drain(s) ? 1 : 2;
        // Preserve the last position for prediction. A tile never
        // crosses the switch to split attention, including on prefix hits.
        if (tile && n-i>4 && (i<=4 || i>=8)) {
            memcpy(q->history+i,q->prompt+i,4*sizeof(int));
            if (flash_prompt4(s,q->prompt+i)) { fg_drain(s); s->pos=0; return 1; }
            i+=4;
        } else {
            if (advance(q,q->prompt[i],i==n-1)) { fg_drain(s); s->pos=0; return 1; }
            i++;
        }
    }
    prefix_publish(q,n);
    return 0;
}

int fs_next(FlashSession *q) {
    if (!advance(q,q->token,1)) return 0;
    q->state.pos=0;
    return 1;
}
