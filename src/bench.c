// Cold local trials run in fresh processes. HTTP trials measure resident
// workers. Compare greedy answers before including a trial in the summary.
#include "cli.h"
#include "providers.h"
#include "timing.h"
#include "train/reader.h"
#include "digest.h"
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

typedef struct {
    BenchStats stats;
    int prompt;
    double wall;
    char hash[65];
} Result;

typedef struct {
    char *body,*expect,*prefix;
    int raw,limit,tool;
    Result result;
    char reference[65];
    int tokens;
} Case;

// Reserve the start of the capture for counters. Only the child owns
// model globals, caches and device state. Hash the exact remaining stdout.
static int local(int argc,char **argv,int off,Result *r) {
    FILE *out=tmpfile();
    if (!out) { perror("tmpfile"); return 1; }
    fflush(NULL);
    double start=seconds();
    pid_t pid=fork();
    if (!pid) {
        bench_stats=&r->stats;
        quiet=1;
        if (dup2(fileno(out),1)<0 || fseek(stdout,sizeof(*bench_stats),SEEK_SET) ||
            (off>=0 && setenv("CFLLM_NO_DRAFT",off ? "1" : "0",1))) _exit(1);
        int bad=inference(argc,argv);
        if (fflush(stdout) || ferror(stdout) || bad || fseek(stdout,0,SEEK_SET) ||
            !fwrite(bench_stats,sizeof(*bench_stats),1,stdout) || fflush(stdout)) _exit(1);
        _exit(0);
    }
    int status;
    pid_t w=-1;
    if (pid>0) {
        do w=waitpid(pid,&status,0); while (w<0 && errno==EINTR);
    }
    r->wall=seconds()-start;
    rewind(out);
    int bad=pid<0 || w!=pid || !WIFEXITED(status) || WEXITSTATUS(status) ||
        !fread(&r->stats,sizeof(r->stats),1,out) || sha_stream(out,r->hash,0);
    if (bad && !fseek(out,sizeof(r->stats),SEEK_SET)) {
        char line[1024];
        while (fgets(line,sizeof(line),out)) fputs(line,stderr);
    }
    r->prompt=r->stats.timing.prompt_n;
    fclose(out);
    return bad;
}

static double number(Json *j,size_t object,const char *name) {
    size_t i=json_get(j,object,name);
    if (!i) return 0;
    char *end;
    double v=strtod(j->text+j->tokens[i].start,&end);
    return end==j->text+j->tokens[i].end && isfinite(v) && v>=0 ? v : 0;
}

static int count(Json *j,size_t object,const char *name) {
    double v=number(j,object,name);
    return v<=2147483647 && (int)v==v ? (int)v : 0;
}

static char *discover(int port) {
    char *data=provider_local(port,NULL,0),*model=NULL;
    Json j;
    if (data && json_parse(&j,data)) {
        size_t first=json_first(&j,json_get(&j,1,"data"));
        model=json_string(&j,json_get(&j,first,"id"));
        json_free(&j);
    }
    free(data);
    return model;
}

// A case supplies a prompt or a chat request. The runner owns model,
// sampling and budget so all compared endpoints get the same request.
static int request(Case *c,const char *model,const char *prompt,int tokens,int raw,Json *j) {
    size_t req=j ? json_get(j,1,"request") : 0;
    char *input=j ? json_string(j,json_get(j,1,"prompt")) : NULL;
    if (j) {
        prompt=input;
        if (json_get(j,1,"limit")) tokens=count(j,1,"limit");
        c->expect=json_string(j,json_get(j,1,"expect"));
        c->tool=c->expect && json_get(j,req,"tools");
        c->prefix=json_string(j,json_get(j,1,"prefix"));
        if ((json_get(j,1,"prefix") && !c->prefix) || (json_get(j,1,"expect") && !c->expect) ||
            (json_get(j,1,"prompt") && !input)) tokens=0;
    }
    c->raw=raw;
    c->limit=tokens;
    int bad=!tokens || tokens>1048576 || (req ? prompt!=NULL : !prompt);
    if (req && (raw || !json_is(j,req,'{') || !json_is(j,json_get(j,req,"messages"),'[') ||
        json_get(j,req,"model") || json_get(j,req,"temperature") || json_get(j,req,"stream") ||
        json_get(j,req,"max_tokens") || json_get(j,req,"max_completion_tokens"))) bad=1;
    size_t len=0;
    FILE *f=bad ? NULL : open_memstream(&c->body,&len);
    if (!f) { free(input); return 1; }
    fputs("{\"model\":",f);
    json_quote(f,model);
    fprintf(f,",\"temperature\":0,\"stream\":false,\"max_tokens\":%d,",tokens);
    if (req) {
        JsonToken t=j->tokens[req];
        fwrite(j->text+t.start+1,1,t.end-t.start-1,f);
    } else {
        fputs(raw ? "\"prompt\":" : "\"messages\":[{\"role\":\"user\",\"content\":",f);
        json_quote(f,prompt);
        fputs(raw ? "}" : "}]}",f);
    }
    bad=ferror(f);
    if (fclose(f)) bad=1;
    free(input);
    return bad;
}

static int remote(int port,Case *c) {
    Result *r=&c->result;
    double start=seconds();
    char *data=provider_local(port,c->body,c->raw);
    r->wall=seconds()-start;
    Json j;
    if (!data || !json_parse(&j,data)) { free(data); return 1; }
    size_t usage=json_get(&j,1,"usage"),timing=json_get(&j,1,"timings");
    size_t details=json_get(&j,usage,"completion_tokens_details");
    size_t choices=json_get(&j,1,"choices"),choice=json_first(&j,choices);
    size_t message=json_get(&j,choice,"message"),calls=json_get(&j,message,"tool_calls");
    char *answer=json_string(&j,c->raw ? json_get(&j,choice,"text") : json_get(&j,message,"content"));
    size_t call=json_first(&j,calls);
    if (call) {
        // Generated call IDs vary between requests. Compare the function and arguments.
        size_t fn=json_get(&j,call,"function");
        char *name=json_string(&j,json_get(&j,fn,"name"));
        free(answer);
        answer=NULL;
        size_t len=0;
        FILE *f=name && *name && !json_next(&j,calls,call) ? open_memstream(&answer,&len) : NULL;
        if (f) {
            fputs(name,f);
            int bad=provider_arguments(f,&j,json_get(&j,fn,"arguments"));
            if (fclose(f) || bad) { free(answer); answer=NULL; }
        }
        free(name);
    }
    BenchStats *s=&r->stats;
    r->prompt=count(&j,usage,"prompt_tokens");
    s->generated=count(&j,usage,"completion_tokens");
    s->accepted=count(&j,details,"accepted_prediction_tokens");
    int rejected=count(&j,details,"rejected_prediction_tokens");
    if (rejected<=2147483647-s->accepted) s->proposed=s->accepted+rejected;
    GenerationTiming *t=&s->timing;
    t->prompt_n=count(&j,timing,"prompt_n");
    t->predicted_n=count(&j,timing,"predicted_n");
    t->prompt_ms=number(&j,timing,"prompt_ms");
    t->predicted_ms=number(&j,timing,"predicted_ms");
    t->predicted_per_second=number(&j,timing,"predicted_per_second");
    if (!t->predicted_per_second && t->predicted_ms)
        t->predicted_per_second=1000.0*(t->predicted_n ? t->predicted_n : s->generated)/t->predicted_ms;
    int bad=!choice || json_next(&j,choices,choice) || json_get(&j,1,"error") ||
        (c->tool && !call) || !answer || !*answer || !s->generated || s->generated>c->limit ||
        s->accepted>s->generated || s->accepted>s->proposed || !isfinite(t->predicted_per_second) ||
        count(&j,details,"cached_tokens") || (c->expect && strcmp(c->expect,answer)) ||
        (c->prefix && (s->generated!=c->limit || strncmp(c->prefix,answer,strlen(answer))));
    if (!bad) sha_text(answer,r->hash);
    free(answer);
    json_free(&j);
    free(data);
    return bad;
}

typedef struct {
    int port,n,next,bad;
    Case *cases;
    pthread_mutex_t lock;
} Work;

static void *worker(void *arg) {
    Work *w=arg;
    for (;;) {
        pthread_mutex_lock(&w->lock);
        int i=w->bad ? w->n : w->next++;
        pthread_mutex_unlock(&w->lock);
        if (i>=w->n) break;
        if (remote(w->port,w->cases+i)) {
            fprintf(stderr,"Invalid or failed response on port %d, case %d\n",w->port,i+1);
            pthread_mutex_lock(&w->lock);
            w->bad=1;
            pthread_mutex_unlock(&w->lock);
        }
    }
    return NULL;
}

static int serve(int port,Case *cases,int n,int jobs) {
    Work work={.port=port,.n=n,.cases=cases};
    pthread_t threads[MAX_WORKERS];
    if (pthread_mutex_init(&work.lock,NULL)) return 1;
    int i=0;
    while (i+1<jobs && i+1<n && !pthread_create(&threads[i],NULL,worker,&work)) i++;
    worker(&work);
    for (int j=0;j<i;j++) pthread_join(threads[j],NULL);
    pthread_mutex_destroy(&work.lock);
    return work.bad || (i+1<jobs && i+1<n);
}

static int order(const void *a,const void *b) {
    double x=*(const double *)a,y=*(const double *)b;
    return x>y ? 1 : x<y ? -1 : 0;
}

static double median(double *v,int n) {
    qsort(v,n,sizeof(double),order);
    return (v[n/2]+v[(n-1)/2])/2;
}

static double report(Result *r,int round,int index,int port,const char *mode) {
    BenchStats *s=&r->stats;
    GenerationTiming *t=&s->timing;
    double elapsed=t->prompt_ms+t->predicted_ms;
    double overall=elapsed ? s->generated*1000.0/elapsed : 0.0;
    printf("{\"round\":%d,\"case\":%d,\"port\":%d,\"mode\":\"%s\",\"tokens\":%d,\"prompt\":%d,"
           "\"wall_s\":%.9f,\"wall_tok_s\":%.4f,\"prompt_ms\":%.4f,\"prompt_n\":%d,"
           "\"decode_tokens\":%d,\"decode_tok_s\":%.4f,\"including_prompt_tok_s\":%.4f,"
           "\"load_s\":%.6f,\"estimate\":%ld,\"sha256\":\"%s\",\"proposed\":%d,\"accepted\":%d",
           round,index,port,mode,s->generated,r->prompt,r->wall,s->generated/r->wall,
           t->prompt_ms,t->prompt_n,t->predicted_n,t->predicted_per_second,
           overall,s->load_s,s->estimate,r->hash,s->proposed,s->accepted);
    for (int i=1;i<=BENCH_ROWS;i++) {
        Verification *v=s->widths+i;
        if (v->calls) printf(",\"width_%d\":{\"calls\":%d,\"useful\":%d,\"accepted\":%d,\"rejected\":%d,"
                             "\"skipped\":%d,\"us\":%.1f}",i,v->calls,v->useful,v->useful-v->calls,
                             i*v->calls-v->useful,v->skipped,v->us);
    }
    puts("}");
    fflush(stdout);
    return overall;
}

enum { MAX_CASES=256, MAX_ROUNDS=1000, MAX_PORTS=8 };
typedef struct {
    int port;
    long tokens;
    double elapsed,wall[MAX_ROUNDS],decode[MAX_ROUNDS],overall[MAX_ROUNDS],aggregate[MAX_ROUNDS];
} Series;

static int positive(const char *arg,int max) {
    char *end;
    long n=strtol(arg,&end,10);
    return n>0 && n<=max && !*end ? n : 0;
}

int benchmark(int argc,char **argv) {
    int jobs=0,repeat=0,tokens=0,compare=0,require=0,warm=0,raw=0,ports=0;
    const char *path=NULL,*model=NULL,*prompt=NULL;
    char *discovered=NULL;
    Series *series=calloc(MAX_PORTS,sizeof(Series));
    Case *cases=calloc(MAX_CASES,sizeof(Case));
    if (!series || !cases) { free(series); free(cases); return 1; }
    char limit[16],*args[64]={argv[0]};
    int ac=1,n=0,bad=1;
    for (int i=2;i<argc;i++) {
        char *a=argv[i];
        if (model) {
            if (prompt) goto usage;
            prompt=a;
        } else if (*a!='-') model=a;
        else if (!strcmp(a,"--compare-draft") && !compare) compare=1;
        else if (!strcmp(a,"--require-draft") && !require) require=1;
        else if (!strcmp(a,"--warmup") && !warm) warm=1;
        else if (!strcmp(a,"--raw") && !raw) raw=1;
        else if (!strcmp(a,"--cases") && !path && i+1<argc) path=argv[++i];
        else if ((!strcmp(a,"--repeat") || !strcmp(a,"-p") || !strcmp(a,"-j") || !strcmp(a,"-n")) && i+1<argc) {
            char *v=argv[++i];
            if (!strcmp(a,"-p") && ports<MAX_PORTS) {
                int port=positive(v,65535);
                if (!port) goto usage;
                for (int k=0;k<ports;k++) if (series[k].port==port) goto usage;
                series[ports++].port=port;
            } else if (!strcmp(a,"-j") && !jobs && (jobs=positive(v,MAX_WORKERS))) continue;
            else if (!strcmp(a,"-n") && !tokens && (tokens=positive(v,1048576))) continue;
            else if (!strcmp(a,"--repeat") && !repeat && (repeat=positive(v,MAX_ROUNDS))) continue;
            else goto usage;
        } else {
            if (ac>54) goto usage;
            args[ac++]=a;
            if (!strcmp(a,"-c") || !strcmp(a,"--context") || !strcmp(a,"--vocab") ||
                !strcmp(a,"--drop-experts") || !strcmp(a,"--drop-caps") || !strcmp(a,"--expert-top") ||
                !strcmp(a,"--draft-vocab") || !strcmp(a,"--expert-mass") || !strcmp(a,"--adapter") ||
                !strcmp(a,"--memory-bytes") || !strcmp(a,"--image") || !strcmp(a,"--mmproj") ||
                !strcmp(a,"--learn-from") || !strcmp(a,"--effort") || !strcmp(a,"--max-reasoning-tokens")) {
                if (++i==argc) goto usage;
                args[ac++]=argv[i];
            }
        }
    }
    if (!repeat) repeat=1;
    if (!tokens) tokens=48;
    if (!prompt && !path) prompt="List the integers from 1 to 50, separated by commas. No other words.";
    if (ports) {
        if (ac>1 || compare || require || (prompt && path)) goto usage;
        if (providers_init()) { fprintf(stderr,"Cannot initialize libcurl\n"); goto done; }
        if (!model) model=discovered=discover(series[0].port);
        if (!model || !*model) { fprintf(stderr,"Specify a model or serve /v1/models\n"); goto done; }
        if (!jobs) jobs=1;
        if (path) {
            FILE *f=fopen(path,"rb");
            if (!f) { perror(path); goto done; }
            size_t cap=3*1024*1024;
            char *line=malloc(cap);
            if (!line) { fclose(f); goto done; }
            long row=0;
            int rc;
            while ((rc=training_line(f,line,cap,&row))>0) {
                Json j;
                if (n==MAX_CASES || !json_parse(&j,line)) break;
                int failed=request(cases+n,model,NULL,tokens,raw,&j);
                json_free(&j);
                if (failed) break;
                n++;
            }
            free(line);
            fclose(f);
            if (rc || !n) { fprintf(stderr,"Invalid benchmark cases at line %ld\n",row); goto done; }
        } else {
            for (;n<jobs;n++) if (request(cases+n,model,prompt,tokens,raw,NULL)) goto done;
        }
    } else {
        if (!model || path || jobs || raw || !strcmp(prompt,"--chat") || !strcmp(prompt,"--chat-stream")) goto usage;
        snprintf(limit,sizeof(limit),"%d",tokens);
        args[ac++]="-n";
        args[ac++]=limit;
        args[ac++]="run";
        args[ac++]=(char *)model;
        args[ac++]=(char *)prompt;
        n=1;
        if (require) compare=1;
    }
    int modes=ports ? ports : compare+1;
    long proposals=0;
    for (int trial=-warm;trial<repeat;trial++) for (int k=0;k<modes;k++) {
        int m=(trial+warm)%2 ? modes-1-k : k;
        Series *s=series+m;
        int off=compare && !m;
        const char *mode=ports ? "server" : off ? "off" : "auto";
        for (int i=0;i<n;i++) memset(&cases[i].result,0,sizeof(Result));
        double start=seconds();
        if (ports ? serve(s->port,cases,n,jobs) : local(ac,args,compare ? off : -1,&cases->result)) {
            fprintf(stderr,"Benchmark failed in %s mode\n",mode);
            goto done;
        }
        double elapsed=seconds()-start,decode=0,wall=0,overall=0;
        long total=0;
        for (int i=0;i<n;i++) {
            Case *c=cases+i;
            Result *r=&c->result;
            if (!c->reference[0]) {
                strcpy(c->reference,r->hash);
                c->tokens=r->stats.generated;
            }
            if (!r->stats.generated || r->wall<=0 || (off && r->stats.proposed) ||
                c->tokens!=r->stats.generated || strcmp(c->reference,r->hash)) {
                fprintf(stderr,"Empty or changed output, token count or invalid drafts in case %d\n",i+1);
                goto done;
            }
            if (trial<0) continue;
            proposals+=r->stats.proposed;
            total+=r->stats.generated;
            decode+=r->stats.timing.predicted_per_second;
            wall+=r->wall;
            overall+=report(r,trial+1,i+1,s->port,mode);
        }
        if (trial>=0) {
            s->tokens+=total;
            s->elapsed+=elapsed;
            s->aggregate[trial]=total/elapsed;
            s->wall[trial]=wall/n;
            s->overall[trial]=overall/n;
            s->decode[trial]=decode/n;
        }
    }
    if (require && !proposals) { fprintf(stderr,"No draft proposals on this input and backend\n"); goto done; }
    for (int i=0;i<modes;i++) {
        Series *s=series+i;
        printf("{\"summary\":true,\"mode\":\"%s\",\"port\":%d,\"matching_output\":true,\"tokens\":%ld,"
               "\"aggregate_tok_s\":%.4f,\"median_aggregate_tok_s\":%.4f,\"median_wall_s\":%.9f,\"median_decode_tok_s\":%.4f,\"median_including_prompt_tok_s\":%.4f}\n",
               ports ? "server" : compare && !i ? "off" : "auto",s->port,s->tokens,s->tokens/s->elapsed,
               median(s->aggregate,repeat),median(s->wall,repeat),median(s->decode,repeat),median(s->overall,repeat));
    }
    bad=0;
    goto done;
usage:
    cli_usage("bench");
done:
    for (int i=0;i<MAX_CASES;i++) {
        free(cases[i].body);
        free(cases[i].expect);
        free(cases[i].prefix);
    }
    free(series);
    free(cases);
    free(discovered);
    return bad;
}
