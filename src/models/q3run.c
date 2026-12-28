// Local greedy Qwen3 inference. The caller handles all function execution.
#include "qwen3.h"
#include "../config.h"
#include "../timing.h"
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
    if (!chat->name || !end) return 1;
    char *tail=end+strlen("</tool_call>");
    if (tail[strspn(tail," \r\n\t")]) return 1;
    *end=0;
    if (start>text && start[-1]=='\n') start--;
    *start=0;
    Json j;
    if (!json_parse(&j,body)) return 1;
    char *name=json_string(&j,json_get(&j,1,"name"));
    size_t args=json_get(&j,1,"arguments");
    int bad=!name || strcmp(name,chat->name) || !json_is(&j,args,'{');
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

typedef struct {
    Q3State *state;
    int ids[Q3_CONTEXT],count;
} Session;

static int decode(Session *session,const Q3Model *m,const QTokens *t,int limit,TrainChat *chat,const Q3Adapter *adapter) {
    Q3State *s=session->state;
    // History can be re-rendered after a tool call. Match actual token IDs,
    // and always run the last prompt position to recover its hidden row.
    int pos=0;
    while (pos<session->count && pos<t->count-1 && t->ids[pos]==session->ids[pos]) pos++;
    if (q3_rewind(s,pos)) return 1;
    memcpy(session->ids+pos,t->ids+pos,(t->count-pos)*sizeof(int));
    session->count=t->count;
    float *scores=malloc(sizeof(float)*Q3_VOCAB);
    char *text=NULL;
    size_t size=0;
    FILE *f=chat ? open_memstream(&text,&size) : stdout;
    int bad=!scores || !f,stop=0;
    const float *h=NULL;
    for (int i=pos;i<t->count && !bad;) {
        int n=t->count-i;
        if (n>Q3_TILE) n=Q3_TILE;
        const float *batch=q3_forward(s,t->ids+i,n);
        if (!batch) { bad=1; break; }
        h=batch+(n-1)*Q3_D;
        i+=n;
    }
    for (int i=0;i<limit && !bad;i++) {
        if (q3_head(m,h,scores,1) || (adapter && q3_apply(adapter,h,scores))) { bad=1; break; }
        int best=0;
        for (int k=1;k<Q3_VOCAB;k++) if (scores[k]>scores[best]) best=k;
        if (best==151643 || best==151645) { stop=1; break; }
        if (fputs(q_piece(best),f)<0 || (!chat && fflush(f))) { bad=1; break; }
        if (i+1<limit) {
            h=q3_forward(s,&best,1);
            if (!h) bad=1;
            else session->ids[session->count++]=best;
        }
    }
    if (chat) {
        if (f && fclose(f)) bad=1;
        if (!bad && (!stop || !text || reply(chat,text))) {
            fprintf(stderr,"Incomplete or invalid Qwen3 assistant message\n");
            bad=1;
        }
    } else if (!bad) putchar('\n');
    free(text);
    free(scores);
    return bad || fflush(stdout) || ferror(stdout);
}

int q3_generate(const char *dir,const char *input,int device,int limit,int threads,
                const char *path,int raw,int json) {
    if (limit<1 || limit>Q3_CONTEXT || threads<1 || threads>16) {
        fprintf(stderr,"Invalid Qwen3 token limit or thread count\n");
        return 1;
    }
    if (q3_tokenizer(dir)) return 1;
    QTokens t={0};
    FILE *in=NULL;
    if (json) {
        in=!strcmp(input,"-") ? stdin : fopen(input,"rb");
        if (!in) { perror(input); return 1; }
    }
    char line[65536];
    long number=0;
    Q3Model m={0};
    Session session={0};
    q_threads(threads);
    int bad=q_tokens(&t,Q3_CONTEXT) || q3_open(&m,dir);
    Q3Adapter *adapter=NULL;
    Q3Lora view={0};
    float *qv=NULL;
    if (!bad && path) {
        if (q3_is_qv(path)) qv=q3_load_qv(path,&m,dir,&view);
        else adapter=q3_adapter(path,&m,dir);
        if (!adapter && !qv) bad=1;
    }
    if (!bad && device>DEVICE_CPU) {
        m.linear=linear_open(device,0);
        if (!m.linear) bad=1;
        else if (!quiet) fprintf(stderr,"Qwen3 %s NVFP4 and BF16 projections on device 0\n",
                     device==DEVICE_HIP ? "HIP" : "CUDA");
    }
    while (!bad) {
        TrainChat chat={0};
        if (json) {
            int rc=training_line(in,line,sizeof(line),&number);
            if (!rc && session.state) break;
            bad=rc!=1 || (json==1 && trailing_input(in)) || q3_prompt(&t,&chat,line);
        } else bad=raw ? q_text(&t,input) : q3_user(&t,input);
        if (bad || !t.count || t.count>Q3_CONTEXT-limit+1) {
            fprintf(stderr,"Invalid Qwen3 prompt or context limit exceeded at request line %ld\n",number);
            bad=1;
        } else {
            if (!session.state) {
                session.state=q3_state(&m,json==2 ? Q3_CONTEXT : t.count+limit-1);
                bad=!session.state || (qv && q3_attach(session.state,&view));
            }
            if (!bad) bad=decode(&session,&m,&t,limit,json ? &chat : NULL,adapter);
        }
        train_chat_free(&chat);
        if (json!=2) break;
    }
    if (in && in!=stdin) fclose(in);
    q3_free(session.state);
    free(qv);
    free(adapter);
    if (m.linear) linear_close();
    q3_close(&m);
    q_tokens_free(&t);
    return bad;
}

int q3_run(int argc,char **argv) {
    int limit=128,threads=8,raw=0,json=0,device=-1;
    const char *path=NULL;
    if (argc<5) goto usage;
    for (int i=4;i<argc-1;i++) {
        if (!strcmp(argv[i],"-q")) quiet=1;
        else if (device<0 && !strcmp(argv[i],"--cuda")) device=DEVICE_CUDA;
        else if (device<0 && !strcmp(argv[i],"--hip")) device=DEVICE_HIP;
        else if (device<0 && !strcmp(argv[i],"--cpu")) device=DEVICE_CPU;
        else if (!strcmp(argv[i],"--raw") && !raw && !json) raw=1;
        else if (!strcmp(argv[i],"--chat") && !raw && !json) json=1;
        else if (!strcmp(argv[i],"--chat-stream") && !raw && !json) json=2;
        else if (i+2<argc && !strcmp(argv[i],"--adapter") && !path) path=argv[++i];
        else if (i+2<argc && (!strcmp(argv[i],"-n") || !strcmp(argv[i],"--threads"))) {
            int length=!strcmp(argv[i],"-n");
            const char *v=argv[++i];
            if (strlen(v)>5 || strspn(v,"0123456789")!=strlen(v) || atoi(v)<1) goto usage;
            if (length) limit=atoi(v);
            else threads=atoi(v);
        } else goto usage;
    }
    if (threads>16 || limit>Q3_CONTEXT) goto usage;
    return q3_generate(argv[3],argv[argc-1],device,limit,threads,path,raw,json);
usage:
    fprintf(stderr,"cfllm run qwen3 MODEL_DIR [--cpu|--cuda|--hip] [-q] [--adapter FILE] [--threads N] [-n COUNT] [--raw TEXT | --chat FILE | --chat-stream FILE | USER]\n");
    return 1;
}
