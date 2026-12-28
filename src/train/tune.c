// CPU reference trainer. Only the output projection changes, so teacher
// features and base logits are identical across epochs.
#include "tune.h"
#include "lora.h"
#include "../config.h"
#include "../models/stories.h"
#include "json.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { Batch=32, MaxEpochs=10000 };
typedef struct {
    float x[64], logits[512];
    int target;
} Example;

typedef struct {
    Example *items;
    size_t count,capacity,rows;
    unsigned long long identity;
} Dataset;

typedef struct {
    char format[8];
    unsigned long long model,data,steps,epochs;
    float w[STORY_PARAMS], m[STORY_PARAMS], v[STORY_PARAMS];
} Checkpoint;

static int valid(const Checkpoint *c) {
    if (memcmp(c->format,"CFSTORY1",8) || c->model!=stories_identity() ||
        !c->epochs || c->epochs>MaxEpochs || c->steps<c->epochs) return 0;
    for (int i=0;i<STORY_PARAMS;i++)
        if (!isfinite(c->w[i]) || !isfinite(c->m[i]) ||
            !isfinite(c->v[i]) || c->v[i]<0) return 0;
    return 1;
}

static int load(const char *path,Checkpoint *c) {
    FILE *f=fopen(path,"rb");
    if (!f) { perror(path); return 1; }
    int bad=fread(c,sizeof(*c),1,f)!=1 || fgetc(f)!=EOF || ferror(f) || !valid(c);
    fclose(f);
    if (bad) fprintf(stderr,"Invalid or incompatible Stories adapter: %s\n",path);
    return bad;
}

int load_story_adapter(const char *path) {
    static Checkpoint c;
    if (load(path,&c)) return 1;
    stories_adapter(c.w);
    return 0;
}

static int save(const char *path,const Checkpoint *c) {
    if (!valid(c)) { fprintf(stderr,"Invalid optimizer state\n"); return 1; }
    FILE *f=fopen(path,"wbx");
    if (!f) { perror(path); return 1; }
    int bad=fwrite(c,sizeof(*c),1,f)!=1;
    if (fclose(f) || bad) {
        remove(path);
        fprintf(stderr,"Cannot write %s\n",path);
        return 1;
    }
    return 0;
}

static int empty_list(Json *j,size_t object,const char *name) {
    size_t key=json_get(j,object,name);
    return !key || (json_is(j,key,'[') && !json_first(j,key));
}

static char *message(Json *j,size_t index,const char *role) {
    char *name=json_string(j,json_get(j,index,"role"));
    int ok=name && !strcmp(name,role) && empty_list(j,index,"tool_calls");
    free(name);
    if (!ok) return NULL;
    char *s=json_string(j,json_get(j,index,"content"));
    if (s && !s[strspn(s," \r\n\t")]) { free(s); return NULL; }
    return s;
}

static int pair_tokens(Story *s,const char *line,int *first) {
    Json j;
    if (!json_parse(&j,line)) return -1;
    size_t msgs=json_get(&j,1,"messages");
    size_t u=json_first(&j,msgs), a=u ? json_next(&j,msgs,u) : 0;
    int n=-1;
    if (a && !json_next(&j,msgs,a) && empty_list(&j,1,"tools")) {
        char *user=message(&j,u,"user"), *answer=message(&j,a,"assistant");
        if (user && answer) n=stories_pair(s,user,answer,first);
        free(user);
        free(answer);
    }
    json_free(&j);
    return n;
}

static int append(Dataset *d,Story *s,const char *line) {
    int first=0;
    int n=pair_tokens(s,line,&first);
    if (n<0) return 1;
    if (d->count+n-first>d->capacity) {
        size_t cap=d->capacity ? 2*d->capacity : 512;
        if (cap>(size_t)-1/sizeof(Example)) return 1;
        Example *p=realloc(d->items,cap*sizeof(Example));
        if (!p) return 1;
        d->items=p;
        d->capacity=cap;
    }
    d->rows++;
    d->identity=(d->identity^first)*1099511628211ULL;
    for (int i=0;i<n;i++) d->identity=(d->identity^s->tokens[i])*1099511628211ULL;
    for (int pos=0;pos+1<n;pos++) {
        int score=pos+1>=first;
        stories_teacher(s,pos,score);
        if (!score) continue;
        Example *e=d->items+d->count++;
        memcpy(e->x,s->scratch+64,sizeof(e->x));
        memcpy(e->logits,s->scratch+600,sizeof(e->logits));
        e->target=s->tokens[pos+1];
    }
    return 0;
}

static int dataset(Dataset *d,const char *path) {
    FILE *f=!strcmp(path,"-") ? stdin : fopen(path,"rb");
    if (!f) { perror(path); return 1; }
    Story *s=calloc(1,sizeof(Story));
    int bad=!s;
    char line[65536];
    size_t number=0;
    d->identity=14695981039346656037ULL;
    while (!bad) {
        size_t len=0;
        int ch;
        while ((ch=fgetc(f))!=EOF && ch!='\n') {
            if (!ch || len+1==sizeof(line)) { bad=1; break; }
            line[len++]=ch;
        }
        number++;
        line[len]=0;
        if (bad || (len && append(d,s,line))) {
            fprintf(stderr,"%s:%zu: expected a user/assistant text pair fitting 512 tokens\n",path,number);
            bad=1;
        }
        if (ch==EOF) break;
    }
    if (ferror(f) || !d->count) { fprintf(stderr,"Empty or unreadable dataset: %s\n",path); bad=1; }
    if (f!=stdin) fclose(f);
    free(s);
    return bad;
}

static void update(Checkpoint *c,float *grad,int n) {
    double sum=0;
    for (int i=0;i<STORY_PARAMS;i++) sum+=(double)grad[i]*grad[i];
    // Clip the mean gradient at unit norm.
    double norm=sqrt(sum);
    float scale=1.0/(norm>n ? norm : n);
    c->steps++;
    cf_adamw(c->w,c->m,c->v,grad,STORY_PARAMS,scale,0.01f,
             1.0/(1-pow(0.9,c->steps)),1.0/(1-pow(0.999,c->steps)),0.01f);
    memset(grad,0,STORY_PARAMS*sizeof(float));
}

static double pass(Checkpoint *c,const Dataset *d,int train) {
    float grad[STORY_PARAMS]={0}, y[512], z[STORY_RANK];
    double loss=0;
    int batch=0;
    for (size_t i=0;i<d->count;i++) {
        const Example *e=d->items+i;
        memcpy(y,e->logits,sizeof(y));
        cf_lora_add(e->x,c->w,z,y,512,64,STORY_RANK);
        loss+=cross_entropy(y,512,e->target);
        if (train) {
            cf_lora_backward(e->x,c->w,z,y,grad,512,64,STORY_RANK);
            if (++batch==Batch || i+1==d->count) {
                update(c,grad,batch);
                batch=0;
            }
        }
    }
    return loss/d->count;
}

static int fit(Checkpoint *c,Dataset *train,Dataset *eval,const char *resume,int epochs,const char *out) {
    if (resume) {
        if (load(resume,c)) return 1;
        if (c->data!=train->identity || c->steps!=c->epochs*((train->count+Batch-1)/Batch) ||
            c->epochs+epochs>MaxEpochs) {
            fprintf(stderr,"Incompatible training data, steps or epoch count\n");
            return 1;
        }
    } else {
        memcpy(c->format,"CFSTORY1",8);
        c->model=stories_identity();
        c->data=train->identity;
        unsigned seed=42;
        for (int i=0;i<64*STORY_RANK;i++) {
            seed=1664525u*seed+1013904223u;
            c->w[i]=((int)(seed>>16)-32768)/262144.0f;
        }
    }
    double initial=pass(c,train,0);
    for (int e=0;e<epochs;e++) {
        double loss=pass(c,train,1);
        if (!isfinite(loss)) { fprintf(stderr,"Non-finite training loss\n"); return 1; }
        c->epochs++;
    }
    double final=pass(c,train,0);
    double held=eval->count ? pass(c,eval,0) : 0;
    if (!isfinite(initial) || !isfinite(final) || !isfinite(held)) {
        fprintf(stderr,"Non-finite loss\n");
        return 1;
    }
    if (save(out,c)) return 1;
    printf("{\"rows\":%zu,\"targets\":%zu,\"epochs\":%llu,\"steps\":%llu,"
           "\"initial_loss\":%.8f,\"train_loss\":%.8f",train->rows,train->count,c->epochs,c->steps,initial,final);
    if (eval->count) printf(",\"eval_targets\":%zu,\"eval_loss\":%.8f",eval->count,held);
    puts("}");
    return 0;
}

int tune(int argc,char **argv) {
    Config cfg={0};
    const char *resume=NULL,*eval_path=NULL;
    int epochs=0;
    if (argc<5) goto usage;
    for (int i=5;i<argc;i+=2) {
        if (i+1>=argc) goto usage;
        const char *v=argv[i+1];
        if (!strcmp(argv[i],"--resume") && !resume) resume=v;
        else if (!strcmp(argv[i],"--eval") && !eval_path) eval_path=v;
        else if (!strcmp(argv[i],"--epochs") && !epochs) {
            if (strlen(v)>5 || strspn(v,"0123456789")!=strlen(v) ||
                (epochs=atoi(v))<1 || epochs>MaxEpochs) goto usage;
        } else goto usage;
    }
    if (read_config(argv[2],&cfg) || cfg.count || cfg.gptoss || cfg.snapshot ||
        cfg.device!=DEVICE_CPU || stories_load(cfg.weights,cfg.tokenizer)) {
        fprintf(stderr,"tune requires a local CPU Stories profile\n");
        return 1;
    }
    Dataset train={0},eval={0};
    Checkpoint c={0};
    int bad=dataset(&train,argv[3]) || (eval_path && dataset(&eval,eval_path)) ||
            fit(&c,&train,&eval,resume,epochs ? epochs : 1,argv[4]);
    free(train.items);
    free(eval.items);
    return bad;
usage:
    fprintf(stderr,"cfllm tune PROFILE TRAIN.jsonl NEW_ADAPTER [--epochs N] [--eval FILE] [--resume FILE]\n");
    return 1;
}
