// FP32 rank-eight LoRA on the untied Qwen3 output projection.
// Frozen hidden rows are sufficient statistics for this specific objective.
#include "../cli.h"
#include "q3tune.h"
#include "../config.h"
#include "q3lora.h"
#include "qwen3.h"
#include "lora.h"
#include "../models/qwen4.h"
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { Rank=8, Params=(Q3_D+Q3_VOCAB)*Rank, MaxEpochs=10000, CachedBatches=64 };
typedef Q3Id Id;
struct Q3Adapter {
    char format[8];
    Id base,data,epochs,steps;
    int rows,cols,rank,reserved;
    float w[Params],m[Params],v[Params];
    Id checksum;
};

static const Id seed=14695981039346656037ULL;
static inline Id hash_byte(Id h,unsigned char byte) {
    return (h^byte)*1099511628211ULL;
}

Id q3_hash(Id h,const void *ptr,size_t bytes) {
    const unsigned char *p=ptr;
    for (size_t i=0;i<bytes;i++) h=hash_byte(h,p[i]);
    return h;
}

// Compatibility fingerprints, independent of lane count. Include the
// complete mapped bytes and all three tokenizer inputs in fixed order.
typedef struct { const Q3Model *m; Id sums[32]; } Identity;
static void digest(void *ctx,int lane,int lanes) {
    Identity *d=ctx;
    for (int i=lane;i<32;i+=lanes) {
        const TensorFile *f=d->m->shards+i/16;
        long lo=f->size*(i%16)/16,hi=f->size*(i%16+1)/16;
        // Interleave two independent chunks from the same shard. Keep
        // their original boundaries, order and any extra byte at the end.
        if (i%16+lanes<16) {
            long next=f->size*(i%16+lanes)/16,end=f->size*(i%16+lanes+1)/16;
            long n=f->size/16;
            Id a=seed,b=seed;
            for (long j=0;j<n;j++) {
                a=hash_byte(a,f->data[lo+j]);
                b=hash_byte(b,f->data[next+j]);
            }
            d->sums[i]=q3_hash(a,f->data+lo+n,hi-lo-n);
            i+=lanes;
            d->sums[i]=q3_hash(b,f->data+next+n,end-next-n);
        } else d->sums[i]=q3_hash(seed,f->data+lo,hi-lo);
    }
}

Id q3_identity(const Q3Model *m,const char *dir) {
    Identity d={m};
    q_parallel(digest,&d);
    Id h=q3_hash(seed,d.sums,sizeof(d.sums));
    const char *names[]={"vocab.json","merges.txt","tokenizer_config.json"};
    for (int i=0;i<3;i++) {
        char path[1200],buf[65536];
        snprintf(path,sizeof(path),"%s/%s",dir,names[i]);
        FILE *f=fopen(path,"rb");
        if (!f) return 0;
        size_t n;
        while ((n=fread(buf,1,sizeof(buf),f))) h=q3_hash(h,buf,n);
        int bad=ferror(f);
        fclose(f);
        if (bad) return 0;
    }
    return h;
}

static int valid(const Q3Adapter *a) {
    if (memcmp(a->format,"CFQ3OUT1",8) || a->rows!=Q3_VOCAB || a->cols!=Q3_D ||
        a->rank!=Rank || !a->base || !a->epochs || a->epochs>MaxEpochs || a->steps<a->epochs) return 0;
    for (int i=0;i<Params;i++)
        if (!isfinite(a->w[i]) || !isfinite(a->m[i]) || !isfinite(a->v[i]) || a->v[i]<0) return 0;
    return 1;
}

static Id checksum(const Q3Adapter *a) {
    return q3_hash(seed,a,sizeof(*a)-sizeof(Id));
}

Q3Adapter *q3_adapter(const char *path,const Q3Model *m,const char *dir) {
    FILE *f=fopen(path,"rb");
    if (!f) { perror(path); return NULL; }
    Q3Adapter *a=malloc(sizeof(*a));
    int bad=!a || fread(a,sizeof(*a),1,f)!=1 || fgetc(f)!=EOF || ferror(f) ||
        !valid(a) || checksum(a)!=a->checksum || a->base!=q3_identity(m,dir);
    fclose(f);
    if (bad) {
        fprintf(stderr,"Invalid or incompatible Qwen3 output adapter: %s\n",path);
        free(a);
        return NULL;
    }
    return a;
}

static int save(const char *path,Q3Adapter *a) {
    if (!valid(a)) return 1;
    a->checksum=checksum(a);
    FILE *f=fopen(path,"wbx");
    if (!f) { perror(path); return 1; }
    int bad=fwrite(a,sizeof(*a),1,f)!=1;
    if (fclose(f) || bad) { remove(path); return 1; }
    return 0;
}

int q3_apply(const Q3Adapter *a,const float *hidden,float *scores) {
    float z[Rank];
    cf_lora_add(hidden,a->w,z,scores,Q3_VOCAB,Q3_D,Rank);
    for (int i=0;i<Q3_VOCAB;i++) if (!isfinite(scores[i])) return 1;
    return 0;
}

typedef struct Batch Batch;
struct Batch {
    Batch *next;
    float *scores;
    int n,labels[Q3_TILE],end[Q3_TILE];
    float hidden[Q3_TILE*Q3_D];
};

typedef struct {
    Batch *first,*last;
    long rows,turns,calls,results,targets,batches;
    Id data;
    Q3State *s;
    int previous[Q3_CONTEXT],length,previous_call;
    int pending,ids[Q3_TILE],positions[Q3_TILE],labels[Q3_TILE],ends[Q3_TILE];
} Samples;

static void release(Samples *d) {
    while (d->first) {
        Batch *b=d->first;
        d->first=b->next;
        free(b->scores);
        free(b);
    }
}

// Accumulate short turns into one decoder tile, preserving the original
// supervised row order, optimizer batches and checkpoint fingerprints.
static int flush_features(Samples *d) {
    if (!d->pending) return 0;
    const float *h=q3_forward_packed(d->s,d->ids,d->positions,d->pending);
    if (!h) return 1;
    for (int i=0;i<d->pending;i++) {
        if (d->labels[i]<0) continue;
        Batch *b=d->last;
        if (!b || b->n==Q3_TILE) {
            b=calloc(1,sizeof(Batch));
            if (!b) return 1;
            if (d->last) d->last->next=b;
            else d->first=b;
            d->last=b;
            d->batches++;
        }
        memcpy(b->hidden+b->n*Q3_D,h+i*Q3_D,sizeof(float)*Q3_D);
        b->labels[b->n]=d->labels[i];
        b->end[b->n++]=d->ends[i];
        d->targets++;
    }
    d->pending=0;
    return 0;
}

// positions [start-1,count-2] predict the supervised tokens [start,count).
// A history can be reformatted between turns. Reuse verified token IDs only.
static int collect(void *ctx,const QTokens *t,int start,long line,int turn) {
    Samples *d=ctx;
    if (start<1 || start>=t->count) return 1;
    if (turn==1) d->rows++;
    d->turns++;
    d->data=q3_hash(d->data,&start,sizeof(start));
    d->data=q3_hash(d->data,&t->count,sizeof(t->count));
    d->data=q3_hash(d->data,t->ids,t->count*sizeof(int));
    int call=0,pos=0;
    for (int i=start;i<t->count;i++) if (t->ids[i]==q_control(Q_CALL)) call=1;
    d->calls+=call;
    if (turn>1 && d->previous_call) d->results++;
    d->previous_call=call;
    while (pos<start-1 && pos<d->length && d->previous[pos]==t->ids[pos]) pos++;
    for (;pos<t->count-1;pos++) {
        int i=d->pending++;
        d->ids[i]=t->ids[pos];
        d->positions[i]=pos;
        d->labels[i]=pos+1>=start ? t->ids[pos+1] : -1;
        d->ends[i]=pos+2==t->count ? 1+call : 0;
        if ((d->pending==Q3_TILE || d->positions[0]+d->pending==Q3_CONTEXT) &&
            flush_features(d)) return 1;
    }
    d->length=pos;
    memcpy(d->previous,t->ids,pos*sizeof(int));
    return 0;
}

// A resumed optimizer must see the same projection reduction order.
// Keep existing CPU identities. Device choice is independent at inference.
Q3Id q3_training_seed(const Q3Model *m) {
    return m->tensor_cores ? q3_hash(seed,"cuda-mma",8) :
           m->linear ? q3_hash(seed,"cuda",4) : seed;
}

static int features(Samples *d,const Q3Model *m,const char *path) {
    d->data=q3_training_seed(m);
    d->s=q3_state(m,Q3_CONTEXT);
    int bad=!d->s || q3_dataset(path,collect,d) || flush_features(d);
    q3_free(d->s);
    d->s=NULL;
    return bad || !d->targets;
}

typedef struct {
    float grad[Params],scores[Q3_TILE*Q3_VOCAB],z[Q3_TILE*Rank],dz[Q3_TILE*Rank];
    double loss[Q3_TILE];
    int match[Q3_TILE];
} Work;
typedef struct { long exact,calls; } Metrics;

typedef struct {
    const Q3Adapter *adapter;
    const Batch *batch;
    Work *work;
    int measure,train;
} HeadPass;

// Each lane owns complete vocabulary rows. Reuse the temporary logit
// tile for gradients and leave any cached frozen scores untouched.
static void score_rows(void *arg,int lane,int lanes) {
    HeadPass *job=arg;
    const Batch *b=job->batch;
    Work *w=job->work;
    for (int i=lane;i<b->n;i+=lanes) {
        float *y=w->scores+i*Q3_VOCAB;
        if (b->scores) memcpy(y,b->scores+i*Q3_VOCAB,sizeof(float)*Q3_VOCAB);
        cf_lora_add(b->hidden+i*Q3_D,job->adapter->w,w->z+i*Rank,y,Q3_VOCAB,Q3_D,Rank);
        if (job->measure) {
            int best=0;
            for (int k=1;k<Q3_VOCAB;k++) if (y[k]>y[best]) best=k;
            w->match[i]=best==b->labels[i];
        }
        w->loss[i]=cross_entropy(y,Q3_VOCAB,b->labels[i]);
        if (job->train) cf_lora_dz8(job->adapter->w+Rank*Q3_D,y,w->dz+i*Rank,Q3_VOCAB);
    }
}

static void head_gradient(void *arg,int lane,int lanes) {
    HeadPass *job=arg;
    Work *w=job->work;
    int row=Q3_VOCAB*lane/lanes,col=Q3_D*lane/lanes;
    int height=Q3_VOCAB*(lane+1)/lanes-row,width=Q3_D*(lane+1)/lanes-col;
    cf_lora_batch8(job->batch->hidden+col,w->z,w->scores+row,w->dz,
                   w->grad+col,w->grad+(Q3_D+row)*Rank,Q3_VOCAB,Q3_D,job->batch->n,height,width);
}

typedef struct {
    Q3Adapter *a;
    float *grad;
    float scale,corr1,corr2;
} Adam;

static void adam_slice(void *arg,int lane,int lanes) {
    Adam *job=arg;
    Q3Adapter *a=job->a;
    int start=Params*lane/lanes,n=Params*(lane+1)/lanes-start;
    cf_adamw(a->w+start,a->m+start,a->v+start,job->grad+start,n,job->scale,0.001f,
             job->corr1,job->corr2,0.01f);
    memset(job->grad+start,0,sizeof(float)*n);
}

static void update(Q3Adapter *a,float *grad,int n) {
    double sum=0;
    for (int i=0;i<Params;i++) sum+=(double)grad[i]*grad[i];
    double norm=sqrt(sum);
    a->steps++;
    Adam job={a,grad,1.0/(norm>n ? norm : n),
              1.0/(1-pow(0.9,a->steps)),1.0/(1-pow(0.999,a->steps))};
    q_parallel(adam_slice,&job);
}

// Cap the optional frozen-logit cache. Larger datasets recompute the
// remaining head tiles each pass instead of retaining a vocabulary per label.
static double pass(Q3Adapter *a,const Q3Model *m,Samples *d,Work *w,int train,Metrics *metrics) {
    double loss=0;
    int match=1;
    long index=0;
    for (Batch *b=d->first;b;b=b->next,index++) {
        if (!b->scores) {
            if (index<CachedBatches) b->scores=malloc(sizeof(float)*b->n*Q3_VOCAB);
            if (q3_head(m,b->hidden,b->scores ? b->scores : w->scores,b->n)) return -1;
        }
        HeadPass job={a,b,w,metrics!=NULL,train};
        if (b->n==1) score_rows(&job,0,1);
        else q_parallel(score_rows,&job);
        // Accumulate in dataset order for deterministic losses and updates.
        for (int i=0;i<b->n;i++) {
            if (metrics && match) match=w->match[i];
            if (metrics && b->end[i]) {
                metrics->exact+=match;
                if (b->end[i]==2) metrics->calls+=match;
                match=1;
            }
            loss+=w->loss[i];
        }
        if (!isfinite(loss)) return -1;
        if (train) {
            q_parallel(head_gradient,&job);
            update(a,w->grad,b->n);
        }
    }
    if (!d->targets) return 0.0;
    return loss/d->targets;
}

static int fit(Q3Adapter *a,const Q3Model *m,Samples *d,Samples *eval,int epochs,const char *path) {
    Work *w=calloc(1,sizeof(Work));
    if (!w) return 1;
    Metrics exact={0},held={0};
    double initial=pass(a,m,d,w,0,NULL),baseline=pass(a,m,eval,w,0,NULL);
    int bad=initial<0 || baseline<0;
    for (int i=0;!bad && i<epochs;i++) {
        bad=pass(a,m,d,w,1,NULL)<0;
        a->epochs++;
    }
    if (bad) { free(w); return 1; }
    double final=pass(a,m,d,w,0,&exact);
    double test=pass(a,m,eval,w,0,&held);
    free(w);
    if (!isfinite(final) || !isfinite(test) || final<0 || test<0 || save(path,a)) return 1;
    printf("{\"model\":\"qwen3-8b\",\"module\":\"lm_head\",\"rank\":%d,\"rows\":%ld,"
           "\"turns\":%ld,\"calls\":%ld,\"results\":%ld,\"targets\":%ld,\"epochs\":%llu,\"steps\":%llu,"
           "\"initial_loss\":%.8f,\"train_loss\":%.8f,\"exact_turns\":%ld,\"exact_call_turns\":%ld",
           Rank,d->rows,d->turns,d->calls,d->results,d->targets,a->epochs,a->steps,initial,final,exact.exact,exact.calls);
    if (eval->targets)
        printf(",\"eval_targets\":%ld,\"initial_eval_loss\":%.8f,\"eval_loss\":%.8f,"
               "\"eval_turns\":%ld,\"eval_calls\":%ld,\"eval_exact_turns\":%ld,\"eval_exact_call_turns\":%ld",
               eval->targets,baseline,test,eval->turns,eval->calls,held.exact,held.calls);
    puts("}");
    return ferror(stdout);
}

int q3_tune(int argc,char **argv) {
    const char *resume=NULL,*eval=NULL,*module=NULL,*cache=NULL;
    Q3Options options={0};
    int threads=0,epochs=0,cuda=0,tensor_cores=0;
    if (argc<6) goto usage;
    for (int i=6;i<argc;) {
        const char *key=argv[i++];
        if (!strcmp(key,"--cuda") && !cuda) { cuda=1; continue; }
        if (!strcmp(key,"--tensor-cores") && !tensor_cores) { tensor_cores=1; continue; }
        if (i>=argc) goto usage;
        const char *v=argv[i++];
        if (!strcmp(key,"--resume") && !resume) resume=v;
        else if (!strcmp(key,"--eval") && !eval) eval=v;
        else if (!strcmp(key,"--prefix-cache") && !cache) cache=v;
        else if (!strcmp(key,"--lora") && !module && (!strcmp(v,"qv") || !strcmp(v,"head"))) module=v;
        else if (!strcmp(key,"--lr") || !strcmp(key,"--alpha")) {
            float *out=!strcmp(key,"--lr") ? &options.lr : &options.alpha;
            char *end=NULL;
            if (*out || !*v || strspn(v,"0123456789.eE+-")!=strlen(v)) goto usage;
            *out=strtod(v,&end);
            if (*end || !isfinite(*out) || *out<=0) goto usage;
        }
        else {
            if (strlen(v)>5 || strspn(v,"0123456789")!=strlen(v) || atoi(v)<1) goto usage;
            if (!strcmp(key,"--epochs") && !epochs) epochs=atoi(v);
            else if (!strcmp(key,"--threads") && !threads) threads=atoi(v);
            else if (!strcmp(key,"--rank") && !options.rank) options.rank=atoi(v);
            else if (!strcmp(key,"--layers") && !options.layers) options.layers=atoi(v);
            else if (!strcmp(key,"--accum") && !options.accum) options.accum=atoi(v);
            else goto usage;
        }
    }
    if (threads>16 || epochs>MaxEpochs || (eval && !strcmp(eval,"-") && !strcmp(argv[4],"-"))) goto usage;
    if (tensor_cores && !cuda) goto usage;
    int qv=module ? !strcmp(module,"qv") : q3_is_qv(resume);
    if (cache && (!qv || !*cache || !strcmp(cache,"-") || !strcmp(cache,argv[5]))) goto usage;
    if (!qv && (options.rank || options.layers || options.lr || options.alpha || options.accum)) goto usage;
    if (!access(argv[5],F_OK)) { fprintf(stderr,"Use a new Qwen3 adapter path\n"); return 1; }
    if (!epochs) epochs=1;
    q_threads(threads ? threads : 8);
    Q3Model m;
    if (q3_tokenizer(argv[3]) || q3_open(&m,argv[3])) return 1;
    if (cuda && q3_enable_gpu(&m,DEVICE_CUDA,tensor_cores)) { q3_close(&m); return 1; }
    if (qv) {
        int rc=q3_fit_qv(&m,argv[3],argv[4],argv[5],eval,resume,cache,epochs,&options);
        if (cuda) linear_close();
        q3_close(&m);
        return rc;
    }
    Q3Adapter *a=resume ? q3_adapter(resume,&m,argv[3]) : calloc(1,sizeof(Q3Adapter));
    Samples *train=calloc(1,sizeof(Samples)),*held=calloc(1,sizeof(Samples));
    int bad=1;
    if (!a || !train || !held || a->epochs+epochs>MaxEpochs) goto done;
    if (!resume) {
        memcpy(a->format,"CFQ3OUT1",8);
        a->rows=Q3_VOCAB;
        a->cols=Q3_D;
        a->rank=Rank;
        a->base=q3_identity(&m,argv[3]);
        if (!a->base) goto done;
        unsigned rng=42;
        for (int i=0;i<Q3_D*Rank;i++) {
            rng=rng*1664525u+1013904223u;
            a->w[i]=((int)(rng>>16)-32768)/2097152.0f;
        }
    }
    if (features(train,&m,argv[4])) goto done;
    if (resume && (a->data!=train->data || a->steps!=a->epochs*train->batches)) {
        fprintf(stderr,"Incompatible training tokens, masks, device or step count\n");
        goto done;
    }
    a->data=train->data;
    if (eval && features(held,&m,eval)) goto done;
    bad=fit(a,&m,train,held,epochs,argv[5]);
done:
    if (train) release(train);
    if (held) release(held);
    free(train);
    free(held);
    free(a);
    if (cuda) linear_close();
    q3_close(&m);
    if (bad) fprintf(stderr,"Qwen3 tuning failed\n");
    return bad;
usage:
    return cli_usage("tune");
}

// Q/V evaluation reruns the affected layers. Only head adapters share all
// frozen features. Neither path performs optimizer steps or writes files.
int q3_eval(int argc,char **argv) {
    int threads=0,cuda=0,tensor_cores=0;
    const char *path=NULL;
    if (argc<5 || strcmp(argv[2],"qwen3")) goto usage;
    for (int i=5;i<argc;) {
        const char *key=argv[i++];
        if (!strcmp(key,"--cuda") && !cuda) { cuda=1; continue; }
        if (!strcmp(key,"--tensor-cores") && !tensor_cores) { tensor_cores=1; continue; }
        if (i>=argc) goto usage;
        const char *v=argv[i++];
        if (!strcmp(key,"--adapter") && !path) path=v;
        else if (!strcmp(key,"--threads") && !threads && strlen(v)<=2 &&
                 strspn(v,"0123456789")==strlen(v) && atoi(v)>0 && atoi(v)<=16) threads=atoi(v);
        else goto usage;
    }
    if (tensor_cores && !cuda) goto usage;
    q_threads(threads ? threads : 8);
    Q3Model m;
    if (q3_tokenizer(argv[3]) || q3_open(&m,argv[3])) return 1;
    if (cuda && q3_enable_gpu(&m,DEVICE_CUDA,tensor_cores)) { q3_close(&m); return 1; }
    if (q3_is_qv(path)) {
        int rc=q3_eval_qv(&m,argv[3],argv[4],path);
        if (cuda) linear_close();
        q3_close(&m);
        return rc;
    }
    Q3Adapter *base=calloc(1,sizeof(Q3Adapter));
    Q3Adapter *a=path ? q3_adapter(path,&m,argv[3]) : NULL;
    Samples *d=calloc(1,sizeof(Samples));
    Work *w=calloc(1,sizeof(Work));
    int bad=1;
    if (!base || (path && !a) || !d || !w || features(d,&m,argv[4])) goto done;
    Metrics raw={0},adapted={0};
    double initial=pass(base,&m,d,w,0,&raw);
    double final=0.0;
    if (a) final=pass(a,&m,d,w,0,&adapted);
    if (!isfinite(initial) || !isfinite(final) || initial<0 || final<0) goto done;
    printf("{\"rows\":%ld,\"turns\":%ld,\"calls\":%ld,\"results\":%ld,\"targets\":%ld,",
           d->rows,d->turns,d->calls,d->results,d->targets);
    printf("\"base\":{\"loss\":%.8f,\"exact_turns\":%ld,\"exact_call_turns\":%ld}",
           initial,raw.exact,raw.calls);
    if (a) printf(",\"adapter\":{\"loss\":%.8f,\"exact_turns\":%ld,\"exact_call_turns\":%ld}",
                   final,adapted.exact,adapted.calls);
    puts("}");
    bad=fflush(stdout) || ferror(stdout);
done:
    if (d) release(d);
    free(d);
    free(base);
    free(a);
    free(w);
    if (cuda) linear_close();
    q3_close(&m);
    return bad;
usage:
    return cli_usage("eval");
}
