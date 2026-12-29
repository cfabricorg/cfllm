// Train the output adapter of a frozen Flash GGUF. Teacher messages
// always pass through the student's own chat template and tokenizer.
#include "ftune.h"
#include "fhead.h"
#include "chat.h"
#include "../cli.h"
#include "../config.h"
#include "../guide.h"
#include "../pull.h"
#include "../models/fsession.h"
#include "../models/qwen4.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct Example {
    struct Example *next;
    int prompt,history,n,call;
    int ids[];
} Example;

typedef struct {
    FlashSession *session;
    Example *first,*last;
    long rows,turns,calls,results,targets;
    HeadId identity;
    float *cache;
    int ready;
} Dataset;

static void release(Dataset *d) {
    while (d->first) {
        Example *e=d->first;
        d->first=e->next;
        free(e);
    }
    free(d->cache);
}

// Pass only the history preceding this assistant turn. The same gateway
// transformation handles schema instructions and previous tool results.
static char *history(TrainChat *row,int turn) {
    char *text=NULL;
    size_t size;
    FILE *f=open_memstream(&text,&size);
    if (!f) return NULL;
    fputs("{\"messages\":[",f);
    for (int i=0;i<turn;i++) {
        if (i) fputc(',',f);
        json_raw(f,&row->j,row->items[i].index);
    }
    fputc(']',f);
    if (row->tools) {
        fputs(",\"tools\":",f);
        json_raw(f,&row->j,row->tools);
    }
    fputc('}',f);
    if (fclose(f)) { free(text); return NULL; }
    return text;
}

static char *target(TrainChat *row,int turn,Guide *g) {
    const TrainMessage *m=row->items+turn;
    if (!g) return m->fn ? NULL : strdup(m->content);
    Json *j=&row->j;
    char *text=NULL;
    size_t size;
    FILE *f=open_memstream(&text,&size);
    if (!f) return NULL;
    int bad=0;
    if (m->fn) {
        size_t args=json_get(j,m->fn,"arguments"),fields[TrainFields];
        int n=train_argument_order(j,args,m->definition->props,fields);
        bad=n<0 || *m->content;
        fputc('{',f);
        json_quote(f,m->definition->name);
        fputc(':',f);
        if (!n) json_raw(f,j,args);
        else {
            fputc('{',f);
            for (int i=0;i<n;i++) {
                if (i) fputc(',',f);
                json_raw(f,j,fields[i]-1);
                fputc(':',f);
                json_raw(f,j,fields[i]);
            }
            fputc('}',f);
        }
    } else {
        fputs("{\"$answer\":",f);
        json_quote(f,m->content);
    }
    fputc('}',f);
    if (fclose(f) || bad || !guide_feed(g,text,size) || !guide_done(g)) {
        free(text);
        return NULL;
    }
    return text;
}

static int collect(void *ctx,TrainChat *row,int turn) {
    Dataset *d=ctx;
    FlashSession *q=d->session;
    FlashTokens *tokens=q->engine->tokens;
    char *body=history(row,turn),*answer=NULL;
    Guide *g=NULL;
    Json j;
    int cap=q->state.cap,bad=1;
    if (!body || guide_prepare(&g,&body,0,GUIDE_STANDARD) || !json_parse(&j,body)) goto done;
    int start=fs_input(q,&j,1,0,cap);
    json_free(&j);
    if (start<1 || start>=cap || !(answer=target(row,turn,g))) goto done;
    int n=ft_continuation(tokens,answer,q->prompt+start,cap-start);
    if (n<1) goto done;
    for (int i=0;i<n;i++) if (ft_stop(tokens,q->prompt[start+i])) goto done;
    // The guide stops immediately on a complete JSON object. Plain
    // answers instead supervise the model-specific end-of-turn token.
    if (!g) {
        if (start+n>=cap) goto done;
        q->prompt[start+n++]=ft_reply_end(tokens);
    }
    size_t bytes=(start+n)*sizeof(int);
    Example *e=malloc(sizeof(*e)+bytes);
    if (!e) goto done;
    e->next=NULL;
    e->prompt=start;
    e->history=q->history_end;
    e->n=n;
    e->call=row->items[turn].fn!=0;
    memcpy(e->ids,q->prompt,bytes);
    if (d->last) d->last->next=e;
    else d->first=e;
    d->last=e;
    d->identity=head_hash(d->identity,&start,sizeof(int));
    d->identity=head_hash(d->identity,&n,sizeof(int));
    d->identity=head_hash(d->identity,e->ids,bytes);
    if (turn==row->count-1) { d->rows++; d->results+=row->results; }
    d->turns++;
    d->calls+=e->call;
    d->targets+=n;
    bad=0;
done:
    free(body);
    free(answer);
    guide_free(g);
    if (bad) fprintf(stderr,"Cannot encode Flash assistant turn %d with the student template and context\n",turn);
    return bad;
}

typedef struct {
    HeadBatch batch;
    int labels[HEAD_BATCH],ends[HEAD_BATCH];
    float *tile;
    long remaining;
} Work;

typedef struct {
    long exact,calls;
    int matched;
    double loss;
} Metrics;

// Cache at most 512 MiB of frozen activations and logits across both
// splits. Larger splits reuse one tile and recompute it on each pass.
static int dataset(Dataset *d,Work *w,FlashSession *q,const char *path,int cache) {
    d->session=q;
    const char *backend=q->engine->backend;
    d->identity=head_hash(HEAD_SEED,backend,strlen(backend));
    if (train_examples(path,collect,d) || !d->targets) return 1;
    long stride=(w->batch.rows+w->batch.cols)*sizeof(float);
    if (cache && d->targets<=w->remaining/stride) {
        long size=d->targets*stride;
        d->cache=malloc(size);
        if (d->cache) w->remaining-=size;
    }
    return 0;
}

static int allocate(Work *w,FlashHead *h,int train) {
    HeadBatch *b=&w->batch;
    int params=(h->cols+h->rows)*HEAD_RANK;
    b->rows=h->rows;
    b->cols=h->cols;
    b->labels=w->labels;
    b->weights=h->values;
    b->m=h->values+params;
    b->v=h->values+2*params;
    b->scores=malloc(HEAD_BATCH*h->rows*sizeof(float));
    b->grad=train ? calloc(params,sizeof(float)) : NULL;
    w->tile=malloc(HEAD_BATCH*(h->cols+h->rows)*sizeof(float));
    w->remaining=512L*1024*1024;
    return !b->scores || (train && !b->grad) || !w->tile;
}

static int update(Work *w,Metrics *metrics,FlashHead *h,int train) {
    HeadBatch *b=&w->batch;
    if (head_batch(b,train ? ++h->steps : 0,!train)) return 1;
    if (train) return 0;
    for (int i=0;i<b->n;i++) {
        metrics->loss+=b->loss[i];
        metrics->matched&=b->match[i];
        if (w->ends[i]) {
            metrics->exact+=metrics->matched;
            if (w->ends[i]==2) metrics->calls+=metrics->matched;
            metrics->matched=1;
        }
    }
    return 0;
}

static int pass(Dataset *d,Work *w,FlashHead *h,int train,Metrics *metrics) {
    HeadBatch *b=&w->batch;
    FlashSession *q=d->session;
    if (!train) *metrics=(Metrics){.matched=1};
    b->n=0;
    long at=0;
    for (Example *e=d->first;e;e=e->next) {
        if (!d->ready) {
            memcpy(q->prompt,e->ids,e->prompt*sizeof(int));
            q->history_end=e->history;
        }
        const int *labels=e->ids+e->prompt;
        for (int i=0;i<e->n;) {
            int n=HEAD_BATCH-b->n;
            if (n>e->n-i) n=e->n-i;
            long offset=d->cache ? at : b->n;
            float *x=d->cache ? d->cache : w->tile;
            float *y=x+(d->cache ? d->targets : HEAD_BATCH)*b->cols;
            if (!b->n) {
                b->hidden=x+offset*b->cols;
                b->frozen=y+offset*b->rows;
            }
            if (!d->ready && fs_features(q,i ? 0 : e->prompt,labels+(i ? i-1 : 0),n,
                                          x+offset*b->cols,y+offset*b->rows)) return 1;
            memcpy(w->labels+b->n,labels+i,n*sizeof(int));
            memset(w->ends+b->n,0,n*sizeof(int));
            i+=n;
            at+=n;
            b->n+=n;
            if (i==e->n) w->ends[b->n-1]=1+e->call;
            if (b->n==HEAD_BATCH || at==d->targets) {
                if (update(w,metrics,h,train)) return 1;
                b->n=0;
            }
        }
    }
    d->ready=d->cache!=NULL;
    if (!train && d->targets) metrics->loss/=d->targets;
    return 0;
}

static void counts(const Dataset *d) {
    printf("\"rows\":%ld,\"turns\":%ld,\"calls\":%ld,\"results\":%ld,\"targets\":%ld",
           d->rows,d->turns,d->calls,d->results,d->targets);
}

static int fit(Dataset *train,Dataset *eval,Work *w,FlashHead *h,int epochs,const char *path) {
    if (h->epochs+epochs>FHEAD_MAX_EPOCHS || (h->epochs &&
        (h->data!=train->identity || h->steps!=h->epochs*((train->targets+HEAD_BATCH-1)/HEAD_BATCH)))) {
        fprintf(stderr,"Resume requires the same examples, order and backend within the epoch limit\n");
        return 1;
    }
    h->data=train->identity;
    Metrics initial,baseline,final,held;
    if (pass(train,w,h,0,&initial) || pass(eval,w,h,0,&baseline)) return 1;
    for (int i=0;i<epochs;i++) {
        if (pass(train,w,h,1,NULL)) return 1;
        h->epochs++;
    }
    if (pass(train,w,h,0,&final) || pass(eval,w,h,0,&held) || fhead_write(path,h)) return 1;
    printf("{\"model\":\"flash\",\"module\":\"lm_head\",\"rank\":%d,",HEAD_RANK);
    counts(train);
    printf(",\"epochs\":%llu,\"steps\":%llu,\"initial_loss\":%.8f,\"train_loss\":%.8f,"
           "\"exact_turns\":%ld,\"exact_call_turns\":%ld",
           h->epochs,h->steps,initial.loss,final.loss,final.exact,final.calls);
    if (eval->targets)
        printf(",\"eval_targets\":%ld,\"initial_eval_loss\":%.8f,\"eval_loss\":%.8f,"
               "\"eval_turns\":%ld,\"eval_calls\":%ld,\"eval_exact_turns\":%ld,\"eval_exact_call_turns\":%ld",
               eval->targets,baseline.loss,held.loss,eval->turns,eval->calls,held.exact,held.calls);
    puts("}");
    return ferror(stdout);
}

static int evaluate(Dataset *d,Work *w,FlashHead *h,int adapted) {
    Metrics base,test;
    // A null adapter has a zero B projection. For a supplied checkpoint
    // use a zero projection for the base pass.
    float *weights=w->batch.weights;
    if (adapted) {
        w->batch.weights=calloc((h->rows+h->cols)*HEAD_RANK,sizeof(float));
        if (!w->batch.weights) return 1;
    }
    int bad=pass(d,w,h,0,&base);
    if (adapted) { free(w->batch.weights); w->batch.weights=weights; }
    if (bad || (adapted && pass(d,w,h,0,&test))) return 1;
    putchar('{');
    counts(d);
    printf(",\"base\":{\"loss\":%.8f,\"exact_turns\":%ld,\"exact_call_turns\":%ld}",
           base.loss,base.exact,base.calls);
    if (adapted)
        printf(",\"adapter\":{\"loss\":%.8f,\"exact_turns\":%ld,\"exact_call_turns\":%ld}",
               test.loss,test.exact,test.calls);
    puts("}");
    return ferror(stdout);
}

int flash_tune(int argc,char **argv,int train) {
    const char *adapter=NULL,*eval=NULL;
    int first=train ? 6 : 5,epochs=0,threads=0,device=-1;
    if (argc<first) goto usage;
    for (int i=first;i<argc;) {
        const char *option=argv[i++];
        if (!strcmp(option,"--cuda") && device<0) { device=DEVICE_CUDA; continue; }
        if (!strcmp(option,"--cpu") && device<0) { device=DEVICE_CPU; continue; }
        if (i==argc) goto usage;
        const char *v=argv[i++];
        if (!*v) goto usage;
        if (train && !strcmp(option,"--eval") && !eval) eval=v;
        else if (!strcmp(option,train ? "--resume" : "--adapter") && !adapter) adapter=v;
        else {
            if (strlen(v)>5 || strspn(v,"0123456789")!=strlen(v) || atoi(v)<1) goto usage;
            if (train && !strcmp(option,"--epochs") && !epochs && atoi(v)<=FHEAD_MAX_EPOCHS) epochs=atoi(v);
            else if (!strcmp(option,"--threads") && !threads && atoi(v)<=16) threads=atoi(v);
            else goto usage;
        }
    }
    if (train && !access(argv[5],F_OK)) {
        fprintf(stderr,"Adapter output already exists\n");
        return 1;
    }
    char cache[1024];
    const char *path=model_path(argv[3],cache);
    FlashEngine engine;
    FlashSession session={0};
    FlashHead *head=NULL;
    Dataset data={0},held={0};
    Work w={0};
    int bad=1;
    if (!path || fs_load(&engine,path,0,device<0 ? DEVICE_CPU : device,0,1)) return 1;
    if (fs_allocate(&session,&engine,engine.cap,NULL) || fs_bind(&session)) goto done;
    q_threads(threads ? threads : cli_auto_threads(16,1));
    head=adapter ? fhead_read(adapter,&engine.model) : fhead_create(&engine.model);
    if (!head || allocate(&w,head,train) || dataset(&data,&w,&session,argv[4],train || adapter) ||
        (eval && dataset(&held,&w,&session,eval,1))) goto done;
    bad=train ? fit(&data,&held,&w,head,epochs ? epochs : 1,argv[5]) : evaluate(&data,&w,head,adapter!=NULL);
done:
    release(&data);
    release(&held);
    free(w.batch.scores);
    free(w.batch.grad);
    free(w.tile);
    free(head);
    fs_free(&session);
    fs_unload(&engine);
    return bad;
usage:
    return cli_usage(train ? "tune" : "eval");
}
