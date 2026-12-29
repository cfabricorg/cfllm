// Q/V LoRA on the local Qwen3 NVFP4 decoder. Only the factors and their
// AdamW moments are trainable. All logits are recomputed after each update.
#include "q3lora.h"
#include "qwen3.h"
#include "lora.h"
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <sys/stat.h>
#include <unistd.h>
extern int link(const char *,const char *);

enum { MaxEpochs=10000, MaxAccum=65536, PrefixBytes=512*1024*1024 };
static const Q3Id seed=14695981039346656037ULL;

typedef struct {
    char format[8];
    Q3Id base,data,epochs,steps;
    Q3Options opt;
    int count;
} Header;

typedef struct {
    Header h;
    float *w; // [parameters, first moments, second moments]
} Adapter;

static int valid_options(const Q3Options *o) {
    return o->rank>0 && o->rank<=Q3_MAX_RANK && o->layers>0 && o->layers<=Q3_LAYERS &&
           o->accum>0 && o->accum<=MaxAccum && isfinite(o->lr) && o->lr>0 && o->lr<=1 &&
           isfinite(o->alpha) && o->alpha>0 && o->alpha<=65536 && o->alpha/o->rank>0;
}

static int valid_header(const Header *h) {
    return !memcmp(h->format,"CFQ3QVA1",8) && valid_options(&h->opt) &&
           h->count==h->opt.layers*h->opt.rank*Q3_PAIR && h->base && h->epochs &&
           h->epochs<=MaxEpochs && h->steps>=h->epochs;
}

static int finite_state(const Adapter *a) {
    int n=a->h.count;
    for (int i=0;i<3*n;i++)
        if (!isfinite(a->w[i]) || (i>=2*n && a->w[i]<0)) return 0;
    return 1;
}

static Q3Id checksum(const Adapter *a) {
    Q3Id h=q3_hash(seed,&a->h,sizeof(Header));
    return q3_hash(h,a->w,3*a->h.count*sizeof(float));
}

int q3_is_qv(const char *path) {
    if (!path) return 0;
    FILE *f=fopen(path,"rb");
    if (!f) return 0;
    char tag[8];
    int match=fread(tag,1,8,f)==8 && !memcmp(tag,"CFQ3QVA1",8);
    fclose(f);
    return match;
}

static int restore(Adapter *a,const char *path,const Q3Model *m,const char *dir) {
    FILE *f=fopen(path,"rb");
    if (!f) { perror(path); return 1; }
    int bad=fread(&a->h,sizeof(a->h),1,f)!=1 || !valid_header(&a->h);
    if (!bad) {
        size_t bytes=3*a->h.count*sizeof(float);
        Q3Id sum=0;
        a->w=malloc(bytes);
        bad=!a->w || fread(a->w,1,bytes,f)!=bytes || fread(&sum,sizeof(sum),1,f)!=1 ||
            fgetc(f)!=EOF || ferror(f) || checksum(a)!=sum || !finite_state(a) ||
            a->h.base!=q3_identity(m,dir);
    }
    fclose(f);
    if (bad) {
        fprintf(stderr,"Invalid or incompatible Qwen3 Q/V adapter: %s\n",path);
        free(a->w);
        a->w=NULL;
    }
    return bad;
}

static int save(const Adapter *a,const char *path) {
    if (!valid_header(&a->h) || !finite_state(a)) return 1;
    Q3Id sum=checksum(a);
    FILE *f=fopen(path,"wbx");
    if (!f) { perror(path); return 1; }
    size_t bytes=3*a->h.count*sizeof(float);
    int bad=fwrite(&a->h,sizeof(a->h),1,f)!=1 || fwrite(a->w,1,bytes,f)!=bytes ||
        fwrite(&sum,sizeof(sum),1,f)!=1;
    if (fclose(f) || bad) { remove(path); return 1; }
    return 0;
}

static void bind(const Adapter *a,Q3Lora *view) {
    view->weights=a->w;
    view->rank=a->h.opt.rank;
    view->first=Q3_LAYERS-a->h.opt.layers;
    view->scale=a->h.opt.alpha/view->rank;
}

float *q3_load_qv(const char *path,const Q3Model *m,const char *dir,Q3Lora *view) {
    Adapter a={0};
    if (restore(&a,path,m,dir)) return NULL;
    bind(&a,view);
    return a.w;
}

static int compatible(const Q3Options *o,const Q3Options *saved) {
    return (!o->rank || o->rank==saved->rank) && (!o->layers || o->layers==saved->layers) &&
           (!o->accum || o->accum==saved->accum) && (!o->alpha || o->alpha==saved->alpha) &&
           (!o->lr || o->lr==saved->lr);
}

static int initialize(Adapter *a,const Q3Model *m,const char *dir,const char *resume,const Q3Options *o) {
    if (resume) {
        if (restore(a,resume,m,dir)) return 1;
        if (!compatible(o,&a->h.opt)) {
            fprintf(stderr,"Resume requires the saved Q/V hyperparameters\n");
            return 1;
        }
        return 0;
    }
    Q3Options *v=&a->h.opt;
    *v=*o;
    if (!v->rank) v->rank=8;
    if (!v->layers) v->layers=Q3_LAYERS;
    if (!v->accum) v->accum=1;
    if (!v->alpha) v->alpha=v->rank;
    if (!v->lr) v->lr=0.0002f;
    if (!valid_options(v)) { fprintf(stderr,"Invalid Q/V hyperparameters\n"); return 1; }
    memcpy(a->h.format,"CFQ3QVA1",8);
    a->h.base=q3_identity(m,dir);
    a->h.count=v->layers*v->rank*Q3_PAIR;
    a->w=calloc(3*a->h.count,sizeof(float));
    if (!a->h.base || !a->w) return 1;
    // Uniform A in [-1/sqrt(D),1/sqrt(D)). B starts at zero.
    unsigned rng=42;
    for (int layer=0;layer<v->layers;layer++) {
        float *w=a->w+layer*v->rank*Q3_PAIR;
        for (int j=0;j<2;j++) {
            float *matrix=w+j*2*v->rank*Q3_D;
            for (int i=0;i<v->rank*Q3_D;i++) {
                rng=rng*1664525u+1013904223u;
                matrix[i]=((int)(rng>>16)-32768)/2097152.0f;
            }
        }
    }
    return 0;
}

typedef struct Turn Turn;
struct Turn {
    int *ids,start,count,call;
    float *prefix;
    Turn *next;
};

typedef struct {
    Turn *first,*last;
    long rows,turns,calls,results,targets;
    Q3Id data;
} Dataset;

static void release(Dataset *d) {
    while (d->first) {
        Turn *t=d->first;
        d->first=t->next;
        free(t->ids);
        free(t->prefix);
        free(t);
    }
}

static int collect(void *ctx,const QTokens *tokens,int start,long line,int turn) {
    Dataset *d=ctx;
    int count=tokens->count;
    if (start<1 || start>=count || count>Q3_CONTEXT) return 1;
    Turn *t=calloc(1,sizeof(Turn));
    if (!t) return 1;
    t->ids=malloc(count*sizeof(int));
    if (!t->ids) { free(t); return 1; }
    memcpy(t->ids,tokens->ids,count*sizeof(int));
    t->count=count;
    t->start=start;
    for (int i=start;i<count;i++) if (t->ids[i]==q_control(Q_CALL)) t->call=1;
    if (turn==1) d->rows++;
    else if (d->last && d->last->call) d->results++;
    d->turns++;
    d->calls+=t->call;
    d->targets+=count-start;
    d->data=q3_hash(d->data,&start,sizeof(start));
    d->data=q3_hash(d->data,&count,sizeof(count));
    d->data=q3_hash(d->data,t->ids,count*sizeof(int));
    if (d->last) d->last->next=t;
    else d->first=t;
    d->last=t;
    return 0;
}

static int dataset(Dataset *d,const Q3Model *m,const char *path) {
    d->data=q3_training_seed(m);
    return q3_dataset(path,collect,d) || !d->targets;
}

// Cache only inputs to the first trainable block. Consecutive turns can
// share most of their history, but the formatter may change earlier calls.
// Give each dataset its own cache budget.
static void reserve_prefix(Dataset *d,int *longest) {
    size_t cached=0;
    for (Turn *t=d->first;t;t=t->next) {
        int length=t->count-1;
        size_t bytes=sizeof(float)*length*Q3_D;
        if (bytes>PrefixBytes-cached) continue;
        t->prefix=malloc(bytes);
        if (!t->prefix) continue;
        cached+=bytes;
        if (length>*longest) *longest=length;
    }
}

static int build_prefix(const Q3Model *m,int first,int longest,Dataset *d,Dataset *held) {
    Q3State *s=q3_state(m,longest);
    if (!s) return 1;
    Turn *prev=NULL;
    int bad=0,intact=0;
    Dataset *sets[]={d,held};
    for (int i=0;i<2 && sets[i] && !bad;i++) {
        int boundary=i==1;
        for (Turn *t=sets[i]->first;t && !bad;t=t->next) {
            if (!t->prefix) continue;
            int n=0;
            while (prev && n<t->count-1 && n<prev->count-1 && t->ids[n]==prev->ids[n]) n++;
            // Standalone evaluation starts with full tiles at position zero.
            // Reuse only matching complete tiles from the first sequence
            // that survived every rewind, preserving its projection batches.
            if (!prev) intact=t->count-1;
            else if (n<intact) intact=n;
            if (boundary) {
                n=intact/Q3_TILE*Q3_TILE;
                boundary=0;
            }
            if (n) memcpy(t->prefix,prev->prefix,sizeof(float)*n*Q3_D);
            bad=q3_rewind(s,n) || q3_prefix(s,t->ids,t->count-1,first,t->prefix);
            prev=t;
        }
    }
    q3_free(s);
    return bad;
}

// Derived FP32 inputs only. The dataset fingerprints include token IDs,
// target boundaries and projection mode. Rank and AdamW settings have no
// effect until the first trainable layer.
typedef struct {
    char format[8];
    Q3Id base,train,eval;
    int first,kv;
} PrefixKey;

static int prefix_io(FILE *f,int write_cache,const PrefixKey *key,Dataset *train,Dataset *held) {
    PrefixKey header;
    if (write_cache) {
        if (fwrite(key,sizeof(*key),1,f)!=1) return 1;
    } else if (fread(&header,sizeof(header),1,f)!=1 || memcmp(&header,key,sizeof(header))) return 1;
    Q3Id sum=q3_hash(seed,key,sizeof(*key));
    Dataset *sets[]={train,held};
    for (int i=0;i<2 && sets[i];i++) {
        for (Turn *t=sets[i]->first;t;t=t->next) {
            // Derive every size from the current dataset and cache budget.
            // Include skipped turns so a different allocation plan fails.
            int n=t->prefix ? t->count-1 : 0;
            sum=q3_hash(sum,&n,sizeof(n));
            if (!n) continue;
            size_t bytes=sizeof(float)*n*Q3_D;
            if (write_cache) {
                if (fwrite(t->prefix,bytes,1,f)!=1) return 1;
            } else if (fread(t->prefix,bytes,1,f)!=1) return 1;
            sum=q3_hash(sum,t->prefix,bytes);
        }
    }
    if (write_cache) return fwrite(&sum,sizeof(sum),1,f)!=1;
    Q3Id stored;
    return fread(&stored,sizeof(stored),1,f)!=1 || stored!=sum || fgetc(f)!=EOF || ferror(f);
}

// Publish private activations only after a complete write. Never replace
// an existing file, including another training process's completed cache.
static int save_prefix(const char *path,const PrefixKey *key,Dataset *train,Dataset *held) {
    char tmp[4096];
    int n=snprintf(tmp,sizeof(tmp),"%s.XXXXXX",path);
    if (n<0 || (size_t)n>=sizeof(tmp)) return 1;
    int fd=mkstemp(tmp);
    if (fd<0) return 1;
    FILE *f=fdopen(fd,"wb");
    int bad=!f || prefix_io(f,1,key,train,held);
    if (!f) close(fd);
    else if (fclose(f)) bad=1;
    if (!bad && link(tmp,path)) bad=1;
    unlink(tmp);
    return bad;
}

static int cache_prefix(const Q3Model *m,const Adapter *a,Dataset *d,Dataset *held,const char *path) {
    int first=Q3_LAYERS-a->h.opt.layers;
    int longest=0;
    if (first) {
        reserve_prefix(d,&longest);
        if (held) reserve_prefix(held,&longest);
    }
    if (!path) return longest && build_prefix(m,first,longest,d,held);
    if (!longest) {
        fprintf(stderr,"--prefix-cache needs frozen layers and at least one cacheable turn\n");
        return 1;
    }
    int kv=m->attend ? linear_attention_capacity() : 0;
    PrefixKey key={"CFQ3PF01",a->h.base,d->data,held ? held->data : 0,first,kv<longest ? kv : longest};
    struct stat st;
    if (!lstat(path,&st)) {
        FILE *f=S_ISREG(st.st_mode) ? fopen(path,"rb") : NULL;
        int bad=!f || prefix_io(f,0,&key,d,held);
        if (f && fclose(f)) bad=1;
        if (bad) fprintf(stderr,"Invalid or incompatible Qwen3 prefix cache: %s\n",path);
        else fprintf(stderr,"Reused Qwen3 prefix cache: %s\n",path);
        return bad;
    }
    if (errno!=ENOENT) { perror(path); return 1; }
    if (build_prefix(m,first,longest,d,held)) return 1;
    if (save_prefix(path,&key,d,held)) {
        fprintf(stderr,"Cannot save Qwen3 prefix cache: %s\n",path);
        return 1;
    }
    fprintf(stderr,"Saved Qwen3 prefix cache: %s\n",path);
    return 0;
}

static int update(Adapter *a,float *grad,long labels) {
    int n=a->h.count;
    double sum=0;
    for (int i=0;i<n;i++) sum+=(double)grad[i]*grad[i];
    if (!isfinite(sum) || labels<=0) return 1;
    double norm=sqrt(sum);
    double divisor=labels;
    if (norm>divisor) divisor=norm;
    a->h.steps++;
    cf_adamw(a->w,a->w+n,a->w+2*n,grad,n,1.0/divisor,a->h.opt.lr,
             1.0/(1-pow(0.9,a->h.steps)),1.0/(1-pow(0.999,a->h.steps)),0.01f);
    memset(grad,0,sizeof(float)*n);
    return !finite_state(a);
}

typedef struct {
    double loss;
    long exact,calls;
} Score;

// Each turn is an independent causal sequence. Accumulate sums until a
// complete turn boundary, then divide once by the actual target count.
static int pass(const Q3Model *m,Adapter *a,Dataset *d,float *grad,int base,Score *score) {
    Q3Lora view;
    bind(a,&view);
    if (base) view.weights=NULL;
    long labels=0;
    int pending=0;
    for (Turn *t=d->first;t;t=t->next) {
        double loss=0;
        int exact=0;
        if (q3_objective(m,&view,t->ids,t->count,t->start,t->prefix,grad,&loss,&exact)) return 1;
        if (score) {
            score->loss+=loss;
            score->exact+=exact;
            score->calls+=exact && t->call;
        }
        if (grad) {
            labels+=t->count-t->start;
            if (++pending==a->h.opt.accum || !t->next) {
                if (update(a,grad,labels)) return 1;
                pending=0;
                labels=0;
            }
        }
    }
    if (score && d->targets) {
        score->loss/=d->targets;
        if (!isfinite(score->loss)) return 1;
    }
    return 0;
}

static void counts(const Dataset *d) {
    printf("\"rows\":%ld,\"turns\":%ld,\"calls\":%ld,\"results\":%ld,\"targets\":%ld",
           d->rows,d->turns,d->calls,d->results,d->targets);
}

int q3_fit_qv(const Q3Model *m,const char *dir,const char *data,const char *output,
              const char *eval,const char *resume,const char *cache,
              int epochs,const Q3Options *options) {
    Adapter a={0};
    Dataset d={0},held={0};
    Score before={0},after={0},baseline={0},test={0};
    float *grad=NULL;
    int bad=1;
    if (initialize(&a,m,dir,resume,options) || a.h.epochs+epochs>MaxEpochs ||
        dataset(&d,m,data) || (eval && dataset(&held,m,eval))) goto done;
    const Q3Options *o=&a.h.opt;
    Q3Id batches=(d.turns+o->accum-1)/o->accum;
    if (resume && (a.h.data!=d.data || a.h.steps!=a.h.epochs*batches)) {
        fprintf(stderr,"Incompatible training tokens, masks or step count\n");
        goto done;
    }
    a.h.data=d.data;
    grad=calloc(a.h.count,sizeof(float));
    if (!grad || cache_prefix(m,&a,&d,&held,cache) ||
        pass(m,&a,&held,NULL,0,&baseline)) goto done;
    // With only one update per epoch the first backward pass observes
    // every turn at the initial weights. Avoid a redundant forward pass.
    if (batches>1 && pass(m,&a,&d,NULL,0,&before)) goto done;
    for (int i=0;i<epochs;i++) {
        Score *initial=i==0 && batches==1 ? &before : NULL;
        if (pass(m,&a,&d,grad,0,initial)) goto done;
        a.h.epochs++;
    }
    if (pass(m,&a,&d,NULL,0,&after) || pass(m,&a,&held,NULL,0,&test) || save(&a,output)) goto done;
    printf("{\"model\":\"qwen3-8b\",\"module\":\"qv\",\"rank\":%d,\"layers\":%d,\"parameters\":%d,"
           "\"alpha\":%.9g,\"lr\":%.9g,\"accum\":%d,",o->rank,o->layers,a.h.count,o->alpha,o->lr,o->accum);
    counts(&d);
    printf(",\"epochs\":%llu,\"steps\":%llu,\"initial_loss\":%.8f,\"train_loss\":%.8f,"
           "\"exact_turns\":%ld,\"exact_call_turns\":%ld",
           a.h.epochs,a.h.steps,before.loss,after.loss,after.exact,after.calls);
    if (eval) printf(",\"eval_targets\":%ld,\"initial_eval_loss\":%.8f,\"eval_loss\":%.8f,"
                     "\"eval_turns\":%ld,\"eval_calls\":%ld,\"eval_exact_turns\":%ld,\"eval_exact_call_turns\":%ld",
                     held.targets,baseline.loss,test.loss,held.turns,held.calls,test.exact,test.calls);
    puts("}");
    bad=fflush(stdout) || ferror(stdout);
done:
    free(grad);
    release(&d);
    release(&held);
    free(a.w);
    if (bad) fprintf(stderr,"Qwen3 Q/V tuning failed\n");
    return bad;
}

int q3_eval_qv(const Q3Model *m,const char *dir,const char *data,const char *path) {
    Adapter a={0};
    Dataset d={0};
    Score base={0},adapted={0};
    int bad=1;
    if (restore(&a,path,m,dir) || dataset(&d,m,data) || cache_prefix(m,&a,&d,NULL,NULL) ||
        pass(m,&a,&d,NULL,1,&base) ||
        pass(m,&a,&d,NULL,0,&adapted)) goto done;
    putchar('{');
    counts(&d);
    printf(",\"base\":{\"loss\":%.8f,\"exact_turns\":%ld,\"exact_call_turns\":%ld},"
           "\"adapter\":{\"loss\":%.8f,\"exact_turns\":%ld,\"exact_call_turns\":%ld}}\n",
           base.loss,base.exact,base.calls,adapted.loss,adapted.exact,adapted.calls);
    bad=fflush(stdout) || ferror(stdout);
done:
    release(&d);
    free(a.w);
    return bad;
}
