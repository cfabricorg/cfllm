#include "../vocabulary.h"
// Local Qwen3 inference. The caller handles all function execution.
#include "../cli.h"
#include "../local.h"
#include "qwen3.h"
#include "../config.h"
#include "../guide.h"
#include <time.h>
#include "../timing.h"
#include "../prediction.h"
#include "qwen4.h"
#include "../train/qwen3.h"
#include "../train/q3tune.h"
#include "../train/q3lora.h"
#include "../train/reader.h"
#include <stdlib.h>
#include <string.h>

static int trailing_input(FILE *f) {
    int ch;
    while ((ch=fgetc(f))!=EOF) if (!ch || !strchr(" \t\r\n",ch)) return 1;
    return ferror(f);
}

static int message(FILE *out,TrainChat *chat,char *text) {
    char *start=strstr(text,"<tool_call>");
    if (!start) {
        if (!text[strspn(text," \r\n\t")] || strstr(text,"</tool_call>")) return 1;
        fputs("{\"role\":\"assistant\",\"content\":",out);
        json_quote(out,text);
        fputs("}\n",out);
        return 0;
    }
    char *body=start+strlen("<tool_call>");
    char *end=strstr(body,"</tool_call>");
    if (!chat->tools || !end) return 1;
    char *tail=end+strlen("</tool_call>");
    if (tail[strspn(tail," \r\n\t")]) return 1;
    *end=0;
    if (start>text && start[-1]=='\n') start--;
    *start=0;
    Json j;
    if (!json_parse(&j,body)) return 1;
    char *name=json_string(&j,json_get(&j,1,"name"));
    size_t args=json_get(&j,1,"arguments");
    int bad=!train_function(chat,name) || !json_is(&j,args,'{');
    if (!bad) {
        char id[48];
        int seq=0,used;
        do {
            snprintf(id,sizeof(id),"call_%d",++seq);
            used=0;
            for (int i=0;i<chat->count;i++)
                if (chat->items[i].id && !strcmp(chat->items[i].id,id)) used=1;
        } while (used);
        fputs("{\"role\":\"assistant\",\"content\":",out);
        json_quote(out,text);
        fprintf(out,",\"tool_calls\":[{\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":",id);
        json_quote(out,name);
        fputs(",\"arguments\":",out);
        bad=!json_sorted(out,&j,args);
        fputs("}}]}\n",out);
    }
    free(name);
    json_free(&j);
    return bad;
}

static int reply(TrainChat *chat,char *text) {
    char *data=NULL;
    size_t size=0;
    FILE *out=open_memstream(&data,&size);
    if (!out) return 1;
    int bad=message(out,chat,text) || ferror(out);
    if (fclose(out) || !size || !data) bad=1;
    if (!bad && fwrite(data,1,size,stdout)!=size) bad=1;
    free(data);
    return bad;
}

// Both the JSONL CLI and the single HTTP worker keep one decoder. Only
// token IDs in the common prefix can be reused after a tool observation.
static struct {
    Q3Model model;
    Q3State *state;
    Q3Adapter *adapter;
    Q3Lora view;
    float *qv,*scores;
    int ids[Q3_CONTEXT],count,previous,cached,verified;
    CfLookup lookup;
    CfMemory *memory;
    const char *examples;
    int remaining;
    const float *hidden;
    Sampling sampling;
    unsigned rng;
} decoder;

int q3_enable_gpu(Q3Model *m,int device,int tensor_cores) {
    m->linear=linear_open(device,0);
    if (!m->linear) return 1;
    if (tensor_cores && (device!=DEVICE_CUDA || linear_tensor_cores())) {
        fprintf(stderr,"Cannot enable Qwen3 CUDA Tensor Cores\n");
        linear_close();
        m->linear=NULL;
        return 1;
    }
    m->tensor_cores=tensor_cores;
    m->ffn=linear_ffn;
    m->qkv=linear_qkv;
    m->grad=linear_grad;
    m->attend=linear_attention(Q3_LAYERS,Q3_KV,Q3_CONTEXT);
    if (!quiet) fprintf(stderr,"Qwen3 %s NVFP4 and BF16 projections on device 0%s\n",
                         device==DEVICE_HIP ? "HIP" : "CUDA",
                         tensor_cores ? " with split-input Tensor Cores" : "");
    return 0;
}

int q3_learn(const char *setting,const char *examples) {
    int online=setting && *setting;
    if (!online && !examples) return 0;
    if (online && strcmp(setting,":memory:")) {
        fprintf(stderr,"File replay requires Gemma 4. Use --learn for Qwen3 memory only.\n");
        return 1;
    }
    if (examples && (!*examples || !strcmp(examples,"-"))) {
        fprintf(stderr,"--learn-from requires a JSONL file\n");
        return 1;
    }
    decoder.examples=examples;
    decoder.memory=cf_memory_open(online);
    return !decoder.memory;
}

// The training reader renders assistant text and tool syntax with the
// student tokenizer. Teacher token IDs never enter the student history.
static int seed_turn(void *ctx,const QTokens *t,int start,long line,int turn) {
    if (start<1 || start>=t->count) return 1;
    cf_memory_seed(ctx,t->ids,start,t->count-start);
    return 0;
}

void q3_learn_finish(void) { cf_lookup_finish(&decoder.lookup); }

int q3_start(const char *dir,int device,int threads,const char *path,int tensor_cores) {
    Q3Model *m=&decoder.model;
    if (q3_tokenizer(dir)) return 1;
    if (decoder.examples && q3_seed_dataset(decoder.examples,seed_turn,decoder.memory)) {
        fprintf(stderr,"Cannot load Qwen3 draft examples from %s\n",decoder.examples);
        return 1;
    }
    if (q3_open(m,dir)) return 1;
    q_threads(threads);
    int rows=decoder.memory ? Q3_TILE : 1;
    decoder.scores=malloc(sizeof(float)*Q3_VOCAB*rows);
    if (!decoder.scores) return 1;
    if (path) {
        if (q3_is_qv(path)) decoder.qv=q3_load_qv(path,m,dir,&decoder.view);
        else decoder.adapter=q3_adapter(path,m,dir);
        if (!decoder.adapter && !decoder.qv) return 1;
    }
    if (device>DEVICE_CPU && q3_enable_gpu(m,device,tensor_cores)) return 1;
    return tensor_cores && m->attend && linear_split_attention();
}

static const char *q3_piece(void *unused,int row,size_t *len) {
    if (row>=151643) return NULL;
    const char *s=q_piece(row);
    *len=strlen(s);
    return s;
}

static int select_row(const float *hidden,float *scores) {
    if (decoder.adapter && q3_apply(decoder.adapter,hidden,scores)) return -1;
    return sample_row(&decoder.sampling,&decoder.rng,scores,Q3_VOCAB,q3_piece,NULL);
}

static int q3_predict(const float *hidden) {
    int best;
    if (!output_allowed && decoder.model.linear && !decoder.adapter && !decoder.sampling.guide &&
        (!decoder.sampling.temperature || decoder.sampling.top_k==1)) {
        if (linear_greedy(LINEAR_BF16,decoder.model.head,Q3_VOCAB,Q3_D,hidden,&best)) return -1;
    } else {
        if (q3_head(&decoder.model,hidden,decoder.scores,1)) return -1;
        best=select_row(hidden,decoder.scores);
    }
    return best;
}

// Learned batches are greedy and unconstrained. Each lane can apply the
// output adapter and select a token without sharing a sampler or scratch.
// Commit in order so errors beyond the first correction stay irrelevant.
typedef struct { const float *hidden; int rows; } ScoreRows;

static void score_rows(void *arg,int lane,int lanes) {
    ScoreRows *job=arg;
    for (int i=lane;i<job->rows;i+=lanes) {
        float *y=decoder.scores+i*Q3_VOCAB;
        int best=0;
        if (decoder.adapter && q3_apply(decoder.adapter,job->hidden+i*Q3_D,y)) best=-1;
        else for (int j=1;j<Q3_VOCAB;j++) if (y[j]>y[best]) best=j;
        decoder.lookup.ready[i]=best;
    }
}

static int verify_rows(int start,const float *hidden,int rows) {
    CfLookup *d=&decoder.lookup;
    const int *ids=d->ids;
    // Amortize the 1.24 GB BF16 projection over a strong learned run
    // or a long verbatim span of the source file in this request.
    // Only the prefix through the first target correction can commit.
    int batch=!output_allowed && ((d->learned && rows>=4) || (d->memory && rows>CF_LOOKUP_ROWS));
    int reduced=-1;
    if (batch && decoder.model.linear && !decoder.adapter)
        reduced=linear_greedy_rows(LINEAR_BF16,decoder.model.head,Q3_VOCAB,Q3_D,hidden,d->ready,rows);
    if (reduced>0) return -1;
    if (reduced<0 && batch) {
        if (q3_head(&decoder.model,hidden,decoder.scores,rows)) return -1;
        ScoreRows job={hidden,rows};
        q_parallel(score_rows,&job);
    }
    for (int i=0;reduced<0 && i<rows;i++) {
        if (!batch) d->ready[i]=q3_predict(hidden+i*Q3_D);
        if (d->ready[i]<0) return -1;
        if (i+1<rows && d->ready[i]!=ids[i+1]) break;
    }
    int used=cf_lookup_commit(d,rows,151643,151645);
    if (q3_rewind(decoder.state,start+used)) return -1;
    memcpy(decoder.ids+start,ids,used*sizeof(int));
    decoder.count=start+used;
    if (d->trace) fprintf(stderr,"Qwen3 lookup position=%d proposed=%d matched=%d source=%s\n",
                          start,rows-1,used-1,d->learned ? "learned" : "prompt");
    return used;
}

static int prefill(const QTokens *t,int capacity,int limit,const Sampling *sampling,
                   const Json *chat,const char *raw) {
    if (!decoder.state) {
        decoder.state=q3_state(&decoder.model,capacity);
        if (!decoder.state || (decoder.qv && q3_attach(decoder.state,&decoder.view))) return -2;
    }
    // Always run the last prompt position to recover its hidden row.
    int pos=0;
    while (pos<decoder.count && pos<t->count-1 && t->ids[pos]==decoder.ids[pos]) pos++;
    if (q3_rewind(decoder.state,pos)) return -2;
    decoder.cached=decoder.count=pos;
    decoder.previous=-1;
    decoder.remaining=limit;
    cf_lookup_init_scored(&decoder.lookup,sampling,Q3_TILE);
    cf_lookup_begin(&decoder.lookup,decoder.memory,t->ids,t->count);
    if (decoder.lookup.memory) {
        // A long suffix can identify unchanged code even on the first
        // request. The proposer still truncates short or ambiguous matches.
        decoder.lookup.prompt_width=Q3_TILE;
        CfToolFormat tool={q_control(Q_CALL),q_control(Q_CALL_END),q_literal,NULL,q_code_part};
        cf_lookup_copy(&decoder.lookup,t->ids,t->count,&tool);
        cf_predict_text(&decoder.lookup.copy,t->count,chat,raw,q_encode_draft,NULL,decoder.lookup.trace);
    }
    decoder.sampling=*sampling;
    decoder.rng=sampling->seed<0 ? (unsigned)time(NULL) : (unsigned)sampling->seed;
    decoder.verified=0;
    while (pos<t->count) {
        int n=t->count-pos,rows=1;
        if (n>Q3_TILE) n=Q3_TILE;
        memcpy(decoder.ids+pos,t->ids+pos,n*sizeof(int));
        // Use the last prompt token as the anchor. Extra rows must fit
        // in this tile and use the same attention backend as decoding.
        CfLookup *d=&decoder.lookup;
        if (d->memory && n<=Q3_TILE-3 && limit>=4) {
            int room=Q3_TILE-n+1;
            if (room>limit) room=limit;
            if (decoder.model.attend) room=linear_verify_room(t->count-1,room);
            int plan=cf_lookup_plan(d,t->ids,t->count,room,Q3_VOCAB,151643,151645);
            if (d->learned && plan>=4) {
                rows=plan;
                memcpy(decoder.ids+t->count,d->ids+1,(rows-1)*sizeof(int));
            }
        }
        const float *batch=q3_forward(decoder.state,decoder.ids+pos,n+rows-1);
        if (!batch) return -2;
        decoder.hidden=batch+(n-1)*Q3_D;
        pos+=n;
        decoder.count=pos;
        if (rows>1) {
            decoder.verified=verify_rows(pos-1,decoder.hidden,rows);
            if (decoder.verified<0) return -2;
        }
    }
    return t->count;
}

int q3_cached(void) { return decoder.cached; }
int q3_verified(void) { return decoder.verified; }

int q3_begin(QChat *chat,const char *json,int limit,const Sampling *sampling) {
    QTokens t={0};
    if (q_tokens(&t,Q3_CONTEXT)) return -2;
    int bad=q3_history(&t,chat,json) || limit<1 || t.count>Q3_CONTEXT-limit+1;
    int prompt=bad ? -1 : prefill(&t,Q3_CONTEXT,limit,sampling,chat ? &chat->json : NULL,json);
    q_tokens_free(&t);
    return prompt;
}

static int q3_advance(void) {
    CfLookup *d=&decoder.lookup;
    int start=decoder.count,room=decoder.remaining;
    if (decoder.model.attend) room=linear_verify_room(start,room);
    decoder.ids[start]=decoder.previous;
    int rows=cf_lookup_plan(d,decoder.ids,start+1,room,Q3_VOCAB,151643,151645);
    const int *ids=rows>1 ? d->ids : &decoder.previous;
    const float *hidden=q3_forward(decoder.state,ids,rows);
    if (!hidden) return -1;
    if (rows==1) {
        decoder.count++;
        return q3_predict(hidden);
    }
    if (verify_rows(start,hidden,rows)<0) return -1;
    return cf_lookup_take(d);
}

int q3_next(const char **piece) {
    if (!decoder.remaining) return 0;
    int best=cf_lookup_take(&decoder.lookup);
    if (best<0) best=decoder.previous<0 ? q3_predict(decoder.hidden) : q3_advance();
    if (best<0) return -1;
    decoder.remaining--;
    if (best==151643 || best==151645) return 0;
    cf_lookup_emit(&decoder.lookup,best);
    decoder.previous=best;
    *piece=q_piece(best);
    return best+1; // Reserve zero for end of sequence.
}

static int decode(const QTokens *t,int limit,TrainChat *chat,int reuse) {
    Sampling greedy={0};
    double start=seconds(),first=0;
    int generated=0;
    if (prefill(t,reuse ? Q3_CONTEXT : t->count+limit-1,limit,&greedy,chat ? &chat->j : NULL,NULL)<0) return 1;
    char *text=NULL;
    size_t size=0;
    FILE *f=chat ? open_memstream(&text,&size) : stdout;
    int bad=!f,stop=0;
    for (int i=0;i<limit && !bad;i++) {
        const char *piece;
        int rc=q3_next(&piece);
        if (!rc) { stop=1; break; }
        if (!generated++) first=seconds();
        if (rc<0 || fputs(piece,f)<0 || (!chat && fflush(f))) bad=1;
    }
    if (chat) {
        if (f && fclose(f)) bad=1;
        if (!bad && (!stop || !text || reply(chat,text))) {
            fprintf(stderr,"Incomplete or invalid Qwen3 assistant message\n");
            bad=1;
        }
    } else if (!bad) putchar('\n');
    free(text);
    if (bad || fflush(stdout) || ferror(stdout)) return 1;
    bench_verified(t->count,q3_cached(),generated,q3_verified(),start,first,seconds());
    if (stop) q3_learn_finish();
    return 0;
}

int q3_generate(const char *dir,const char *input,int device,int limit,int threads,
                const char *path,int raw,int json,int tensor_cores) {
    if (limit<1 || limit>Q3_CONTEXT || threads<1 || threads>16) {
        fprintf(stderr,"Invalid Qwen3 token limit or thread count\n");
        return 1;
    }
    QTokens t={0};
    FILE *in=NULL;
    if (json) {
        in=!strcmp(input,"-") ? stdin : fopen(input,"rb");
        if (!in) { perror(input); return 1; }
    }
    char line[65536];
    long number=0;
    int bad=q3_start(dir,device,threads,path,tensor_cores) || q_tokens(&t,Q3_CONTEXT);
    while (!bad) {
        TrainChat chat={0};
        if (json) {
            int rc=training_line(in,line,sizeof(line),&number);
            if (!rc && decoder.state) break;
            bad=rc!=1 || (json==1 && trailing_input(in)) || q3_prompt(&t,&chat,line);
        } else bad=raw ? q_text(&t,input) : q3_user(&t,input);
        if (bad || !t.count || t.count>Q3_CONTEXT-limit+1) {
            fprintf(stderr,"Invalid Qwen3 prompt or context limit exceeded at request line %ld\n",number);
            bad=1;
        } else bad=decode(&t,limit,json ? &chat : NULL,json==2);
        train_chat_free(&chat);
        if (json!=2) break;
    }
    if (in && in!=stdin) fclose(in);
    cf_memory_close(decoder.memory);
    q3_free(decoder.state);
    free(decoder.qv);
    free(decoder.scores);
    free(decoder.adapter);
    if (decoder.model.linear) linear_close();
    q3_close(&decoder.model);
    q_tokens_free(&t);
    return bad;
}

int q3_run(int argc,char **argv) {
    int chat=!strcmp(argv[1],"chat");
    int limit=chat ? 512 : 128,threads=0,raw=0,json=0,device=-1,tensor_cores=-1,automatic=0;
    const char *path=NULL,*learn=NULL,*examples=NULL,*system=NULL,*selection=NULL;
    const char *initial=chat ? NULL : argv[argc-1];
    if (argc<5 && !chat) goto usage;
    int end=chat ? argc : argc-1;
    for (int i=4;i<end;i++) {
        if (!strcmp(argv[i],"-q")) quiet=1;
        else if (i+1<end && !selection && !strcmp(argv[i],"--vocab")) selection=argv[++i];
        else if (i+1<end && !system && !strcmp(argv[i],"--system")) system=argv[++i];
        else if (i+1<end && !examples && !strcmp(argv[i],"--learn-from")) examples=argv[++i];
        else if (!learn && !strcmp(argv[i],"--learn")) learn=":memory:";
        else if (!learn && !strcmp(argv[i],"--no-learn")) learn="";
        else if (!learn && !strncmp(argv[i],"--learn=",8) && argv[i][8]) learn=argv[i]+8;
        else if (tensor_cores<0 && !strcmp(argv[i],"--tensor-cores")) tensor_cores=1;
        else if (tensor_cores<0 && !strcmp(argv[i],"--no-tensor-cores")) tensor_cores=0;
        else if (!automatic && !strcmp(argv[i],"--auto")) automatic=1;
        else if (device<0 && !strcmp(argv[i],"--cuda")) device=DEVICE_CUDA;
        else if (device<0 && !strcmp(argv[i],"--hip")) device=DEVICE_HIP;
        else if (device<0 && !strcmp(argv[i],"--cpu")) device=DEVICE_CPU;
        else if (!strcmp(argv[i],"--raw") && !raw && !json) raw=1;
        else if (!strcmp(argv[i],"--chat") && !raw && !json) json=1;
        else if (!strcmp(argv[i],"--chat-stream") && !raw && !json) json=2;
        else if (i+1<end && !strcmp(argv[i],"--adapter") && !path) path=argv[++i];
        else if (i+1<end && (!strcmp(argv[i],"-n") || !strcmp(argv[i],"--threads"))) {
            int length=!strcmp(argv[i],"-n");
            const char *v=argv[++i];
            if (strlen(v)>5 || strspn(v,"0123456789")!=strlen(v) || atoi(v)<1) goto usage;
            if (length) limit=atoi(v);
            else threads=atoi(v);
        } else if (chat && !initial && argv[i][0]!='-') initial=argv[i];
        else goto usage;
    }
    if ((chat || system) && (raw || json)) goto usage;
    if (threads>16 || limit>Q3_CONTEXT) goto usage;
    if (learn && !*learn && examples) goto usage;
    if (automatic && device<0) device=cli_auto_device(LOCAL_QWEN3,1);
    if (!threads) threads=automatic ? cli_auto_threads(8,1) : 8;
    if (tensor_cores==1 && device!=DEVICE_CUDA) {
        fprintf(stderr,"Qwen3 Tensor Cores require CUDA\n");
        return 1;
    }
    if (selection && vocabulary_filter(argv[3],selection,0)) return 1;
    if (q3_learn(learn,examples)) return 1;
    if (chat || (system && *system)) {
        if (q3_start(argv[3],device,threads,path,tensor_cores==1)) return 1;
        Console c={.interactive=chat,.initial=initial,.system=system,.model=LOCAL_QWEN3,.limit=limit};
        return console_chat(&c);
    }
    return q3_generate(argv[3],argv[argc-1],device,limit,threads,path,raw,json,tensor_cores==1);
usage:
    return cli_usage(argv[1]);
}
