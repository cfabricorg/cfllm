// CPU reference trainer. Only the output projection changes, so teacher
// features and base logits are identical across epochs.
#include "tune.h"
#include "reader.h"
#include "lora.h"
#include "../config.h"
#include "../models/stories.h"
#include "chat.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { Batch=32, MaxEpochs=10000 };
enum { Body, AnswerEnd, CallEnd };
typedef struct {
    size_t turns,calls;
} Exact;

typedef struct {
    float x[64], logits[512];
    int target,end;
} Example;

typedef struct {
    Example *items;
    size_t count,capacity,rows,turns,calls,results;
    int measure,max;
    size_t tokens;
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

// The tiny reference model has no native chat template. Keep plain pairs
// byte-compatible and expose exactly the same prompts used by the trainer.
static int append_turn(Dataset *d,Story *s,const char *prompt,const char *target,int ending) {
    if (!d) {
        fputs("{\"messages\":[{\"role\":\"user\",\"content\":",stdout);
        json_quote(stdout,prompt);
        fputs("},{\"role\":\"assistant\",\"content\":",stdout);
        json_quote(stdout,target);
        puts("}]}");
        return ferror(stdout);
    }
    int first=0;
    int n=stories_pair(s,prompt,target,&first);
    if (n<0) return 1;
    if (d->measure) {
        d->turns++;
        d->count+=n-first;
        d->tokens+=n;
        if (d->max<n) d->max=n;
        return 0;
    }
    if (d->count+n-first>d->capacity) {
        size_t cap=d->capacity ? 2*d->capacity : 512;
        if (cap>(size_t)-1/sizeof(Example)) return 1;
        Example *p=realloc(d->items,cap*sizeof(Example));
        if (!p) return 1;
        d->items=p;
        d->capacity=cap;
    }
    d->turns++;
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
        e->end=pos+2==n ? ending : Body;
    }
    return 0;
}

static int render(Dataset *d,Story *s,TrainChat *c) {
    if (c->count==2 && !c->tools)
        return append_turn(d,s,c->items[0].content,c->items[1].content,AnswerEnd);
    char *text=NULL;
    size_t len=0;
    FILE *f=open_memstream(&text,&len);
    if (!f) return 1;
    int bad=0;
    for (int i=0;i<c->nfunctions;i++) fprintf(f,"F:%s\n",c->functions[i].name);
    for (int i=0;i<c->count && !bad;i++) {
        TrainMessage *m=c->items+i;
        fputc("SUAT"[m->role],f);
        fputc(':',f);
        if (m->role!=TrainAssistant) {
            fprintf(f,"%s\n",m->content);
            continue;
        }
        if (fflush(f)) { bad=1; break; }
        size_t start=len;
        fputs(m->content,f);
        if (m->fn) {
            if (*m->content) fputc('\n',f);
            fputs("{\"name\":",f);
            json_quote(f,m->definition->name);
            fputs(",\"arguments\":",f);
            if (!json_sorted(f,&c->j,json_get(&c->j,m->fn,"arguments"))) { bad=1; break; }
            fputc('}',f);
        }
        if (fflush(f) || ferror(f) || !text || len<=start) { bad=1; break; }
        // open_memstream can move on a write. Borrow only until the next write.
        char *prompt=malloc(start+1);
        if (!prompt) { bad=1; break; }
        memcpy(prompt,text,start);
        prompt[start]=0;
        bad=append_turn(d,s,prompt,text+start,m->fn ? CallEnd : AnswerEnd);
        free(prompt);
        fputc('\n',f);
    }
    if (fclose(f)) bad=1;
    free(text);
    return bad;
}

static int append(Dataset *d,Story *s,const char *line) {
    TrainChat c={0};
    int bad=train_chat(&c,line) || render(d,s,&c);
    if (!bad && d) {
        d->rows++;
        d->calls+=c.calls;
        d->results+=c.results;
    }
    train_chat_free(&c);
    return bad;
}

static int dataset(Dataset *d,const char *path) {
    FILE *f=!strcmp(path,"-") ? stdin : fopen(path,"rb");
    if (!f) { perror(path); return 1; }
    Story *s=d ? calloc(1,sizeof(Story)) : NULL;
    int bad=d && !s,any=0;
    char line[65536];
    long number=0;
    if (d) d->identity=14695981039346656037ULL;
    while (!bad) {
        int rc=training_line(f,line,sizeof(line),&number);
        if (!rc) break;
        if (rc<0 || append(d,s,line)) {
            fprintf(stderr,"%s:%ld: invalid conversation or turn exceeds 512 prediction positions\n",path,number);
            bad=1;
        }
        any=1;
    }
    if (ferror(f) || !any) { fprintf(stderr,"Empty or unreadable dataset: %s\n",path); bad=1; }
    if (f!=stdin) fclose(f);
    free(s);
    return bad;
}

static int story_profile(const char *path) {
    Config cfg={0};
    if (read_config(path,&cfg) || cfg.profile || cfg.count || cfg.gptoss || cfg.snapshot ||
        cfg.device!=DEVICE_CPU || stories_load(cfg.weights,cfg.tokenizer)) {
        fprintf(stderr,"Expected a local CPU Stories profile\n");
        return 1;
    }
    return 0;
}

int prepare_stories(const char *path,const char *profile) {
    if (!profile) return dataset(NULL,path) || fflush(stdout) || ferror(stdout);
    Dataset stats={0};
    stats.measure=1;
    if (story_profile(profile) || dataset(&stats,path)) return 1;
    printf("{\"rows\":%zu,\"turns\":%zu,\"tokens\":%zu,\"targets\":%zu,\"max_tokens\":%d}\n",
           stats.rows,stats.turns,stats.tokens,stats.count,stats.max);
    return fflush(stdout) || ferror(stdout);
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

static double pass(Checkpoint *c,const Dataset *d,int train,Exact *exact) {
    float grad[STORY_PARAMS]={0}, y[512], z[STORY_RANK];
    double loss=0;
    int batch=0,match=1;
    for (size_t i=0;i<d->count;i++) {
        const Example *e=d->items+i;
        memcpy(y,e->logits,sizeof(y));
        cf_lora_add(e->x,c->w,z,y,512,64,STORY_RANK);
        // The teacher prefix equals greedy generation until its first miss.
        // Count only entire matching turns, including the EOS prediction.
        if (exact) {
            if (match) {
                int best=0;
                for (int k=1;k<512;k++) if (y[k]>y[best]) best=k;
                match=best==e->target;
            }
            if (e->end) {
                exact->turns+=match;
                if (e->end==CallEnd) exact->calls+=match;
                match=1;
            }
        }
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
    Exact fitted={0},held_out={0};
    double initial=pass(c,train,0,NULL);
    double baseline=eval->count ? pass(c,eval,0,NULL) : 0;
    for (int e=0;e<epochs;e++) {
        double loss=pass(c,train,1,NULL);
        if (!isfinite(loss)) { fprintf(stderr,"Non-finite training loss\n"); return 1; }
        c->epochs++;
    }
    double final=pass(c,train,0,&fitted);
    double held=eval->count ? pass(c,eval,0,&held_out) : 0;
    if (!isfinite(initial) || !isfinite(baseline) || !isfinite(final) || !isfinite(held)) {
        fprintf(stderr,"Non-finite loss\n");
        return 1;
    }
    if (save(out,c)) return 1;
    printf("{\"rows\":%zu,\"targets\":%zu,\"epochs\":%llu,\"steps\":%llu,"
           "\"initial_loss\":%.8f,\"train_loss\":%.8f",train->rows,train->count,c->epochs,c->steps,initial,final);
    printf(",\"turns\":%zu,\"calls\":%zu,\"results\":%zu",train->turns,train->calls,train->results);
    printf(",\"exact_turns\":%zu,\"exact_call_turns\":%zu",fitted.turns,fitted.calls);
    if (eval->count)
        printf(",\"eval_targets\":%zu,\"eval_loss\":%.8f,\"initial_eval_loss\":%.8f,"
               "\"eval_turns\":%zu,\"eval_calls\":%zu,\"eval_exact_turns\":%zu,\"eval_exact_call_turns\":%zu",
               eval->count,held,baseline,eval->turns,eval->calls,held_out.turns,held_out.calls);
    puts("}");
    return 0;
}

int tune(int argc,char **argv) {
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
    if (story_profile(argv[2])) return 1;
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
