// Local greedy Qwen3 inference. The caller handles all function execution.
#include "qwen3.h"
#include "qwen4.h"
#include "../train/qwen3.h"
#include "../train/q3tune.h"
#include "../train/reader.h"
#include <stdlib.h>
#include <string.h>

static int prompt(QTokens *t,TrainChat *chat,const char *path,char *line) {
    FILE *f=!strcmp(path,"-") ? stdin : fopen(path,"rb");
    if (!f) { perror(path); return 1; }
    long number=0;
    int bad=training_line(f,line,65536,&number)!=1;
    int ch;
    while ((ch=fgetc(f))!=EOF) if (!strchr(" \t\r\n",ch) || !ch) { bad=1; break; }
    if (ferror(f)) bad=1;
    if (f!=stdin) fclose(f);
    return bad || q3_prompt(t,chat,line);
}

static int message(TrainChat *chat,char *text) {
    char *start=strstr(text,"<tool_call>");
    if (!start) {
        if (!text[strspn(text," \r\n\t")] || strstr(text,"</tool_call>")) return 1;
        fputs("{\"role\":\"assistant\",\"content\":",stdout);
        json_quote(stdout,text);
        puts("}");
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
        fputs("{\"role\":\"assistant\",\"content\":",stdout);
        json_quote(stdout,text);
        printf(",\"tool_calls\":[{\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":",id);
        json_quote(stdout,name);
        fputs(",\"arguments\":",stdout);
        bad=!json_sorted(stdout,&j,args);
        puts("}}]}");
    }
    free(name);
    json_free(&j);
    return bad;
}

static int decode(const Q3Model *m,const QTokens *t,int limit,TrainChat *chat,const Q3Adapter *adapter) {
    Q3State *s=q3_state(m,t->count+limit-1);
    float *scores=malloc(sizeof(float)*Q3_VOCAB);
    char *text=NULL;
    size_t size=0;
    FILE *f=chat ? open_memstream(&text,&size) : stdout;
    int bad=!s || !scores || !f,stop=0;
    const float *h=NULL;
    for (int i=0;i<t->count && !bad;) {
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
        if (i+1<limit && !(h=q3_forward(s,&best,1))) bad=1;
    }
    if (chat) {
        if (f && fclose(f)) bad=1;
        if (!bad && (!stop || !text || message(chat,text))) {
            fprintf(stderr,"Incomplete or invalid Qwen3 assistant message\n");
            bad=1;
        }
    } else if (!bad) putchar('\n');
    free(text);
    free(scores);
    q3_free(s);
    return bad || fflush(stdout) || ferror(stdout);
}

int q3_run(int argc,char **argv) {
    int limit=128,threads=8,raw=0,json=0;
    const char *path=NULL;
    if (argc<5) goto usage;
    for (int i=4;i<argc-1;i++) {
        if (!strcmp(argv[i],"--raw") && !raw && !json) raw=1;
        else if (!strcmp(argv[i],"--chat") && !raw && !json) json=1;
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
    if (q3_tokenizer(argv[3])) return 1;
    const char *input=argv[argc-1];
    QTokens t={0};
    TrainChat chat={0};
    char line[65536];
    int bad=q_tokens(&t,Q3_CONTEXT);
    if (!bad) bad=json ? prompt(&t,&chat,input,line) : raw ? q_text(&t,input) : q3_user(&t,input);
    if (bad || !t.count || t.count>Q3_CONTEXT-limit+1) {
        fprintf(stderr,"Invalid Qwen3 prompt or context limit exceeded\n");
        bad=1;
    } else {
        Q3Model m;
        q_threads(threads);
        bad=q3_open(&m,argv[3]);
        Q3Adapter *adapter=path && !bad ? q3_adapter(path,&m,argv[3]) : NULL;
        if (!bad) bad=(path && !adapter) || decode(&m,&t,limit,json ? &chat : NULL,adapter);
        free(adapter);
        q3_close(&m);
    }
    q_tokens_free(&t);
    train_chat_free(&chat);
    return bad;
usage:
    fprintf(stderr,"cfllm run qwen3 MODEL_DIR [--adapter FILE] [--threads N] [-n COUNT] [--raw TEXT | --chat FILE | USER]\n");
    return 1;
}
