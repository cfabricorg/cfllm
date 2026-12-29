// Qwen3 non-thinking supervised turns. A completed assistant message has
// a different template when it becomes history after a tool observation.
#include "qwen3.h"
#include "reader.h"
#include "../models/qtoken.h"
#include "chat.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { Invalid, Letter, Number, Space, Line, Other };

// Native subset of the Qwen3 Split pattern. Reject unclassified scalars
// instead of silently assigning a different token boundary.
static int category(const char *s,int *width) {
    unsigned c=(unsigned char)*s;
    *width=1;
    if (c<128) {
        if (c=='\r' || c=='\n') return Line;
        if (c==' ' || c=='\t' || c=='\v' || c=='\f') return Space;
        if (c>='0' && c<='9') return Number;
        return (c>='A' && c<='Z') || (c>='a' && c<='z') ? Letter : Other;
    }
    if (c<194 || c>244) return Invalid;
    int n=c<224 ? 2 : c<240 ? 3 : 4;
    c&=127>>n;
    for (int i=1;i<n;i++) {
        unsigned b=(unsigned char)s[i];
        if ((b&192)!=128) return Invalid;
        c=(c<<6)+(b&63);
    }
    if ((n==3 && c<2048) || (n==4 && c<65536)) return Invalid;
    *width=n;
    if (c==0x85 || c==0xa0 || (c>=0x2000 && c<=0x200a) ||
        c==0x2028 || c==0x2029 || c==0x202f || c==0x205f) return Space;
    if (c==0xb2 || c==0xb3 || c==0xb9 || (c>=0xbc && c<=0xbe)) return Number;
    if (c==0xaa || c==0xb5 || c==0xba || (c>=0xc0 && c<=0x2af && c!=0xd7 && c!=0xf7) ||
        (c>=0x4e00 && c<=0x9fff)) return Letter;
    if (c<256 || (c>=0x2000 && c<=0x206f) || (c>=0x2500 && c<=0x27ff) ||
        (c>=0x1f300 && c<=0x1f64f)) return Other;
    return Invalid;
}

static int split(const char *s,int len) {
    if (*s=='\'' && len>1) {
        int a=s[1]|32, b=len>2 ? s[2]|32 : 0;
        if (a=='s' || a=='t' || a=='m' || a=='d') return 2;
        if (((a=='r' || a=='v') && b=='e') || (a=='l' && b=='l')) return 3;
    }
    int w;
    int first=category(s,&w);
    if (!first) return 0;
    if (first==Number) return w;
    int next=0;
    if (first!=Letter && first!=Line && w<len) {
        int width;
        next=category(s+w,&width);
    }
    int i=w;
    if (first==Letter || next==Letter) {
        while (i<len && category(s+i,&w)==Letter) i+=w;
    } else if (first==Other || (*s==' ' && next==Other)) {
        while (i<len && category(s+i,&w)==Other) i+=w;
        while (i<len && (s[i]=='\r' || s[i]=='\n')) i++;
    } else {
        int last=0, line=first==Line ? i : 0;
        while (i<len) {
            int kind=category(s+i,&w);
            if (kind!=Space && kind!=Line) break;
            last=i;
            i+=w;
            if (kind==Line) line=i;
        }
        if (line) return line;
        if (i<len && last) return last;
    }
    return i;
}

// Match the tokenizer's JSON separators while preserving object key order.
static int dump(FILE *f,Json *j,size_t token) {
    int object=json_is(j,token,'{');
    if (!object && !json_is(j,token,'[')) {
        if (json_is(j,token,'"')) {
            char *s=json_string(j,token);
            if (!s) return 1;
            json_quote(f,s);
            free(s);
        } else json_raw(f,j,token);
        return 0;
    }
    fputc(object ? '{' : '[',f);
    for (size_t i=token+1;i<j->tokens[token].next;i=j->tokens[i].next) {
        if (i!=token+1) fputs(", ",f);
        if (object) {
            if (dump(f,j,i++)) return 1;
            fputs(": ",f);
        }
        if (dump(f,j,i)) return 1;
    }
    fputc(object ? '}' : ']',f);
    return 0;
}

static int finish_text(QTokens *t,FILE *f,char **text,int bad) {
    int failed=ferror(f);
    if (fclose(f) || failed || !*text || bad || q_text(t,*text)) bad=1;
    free(*text);
    return bad;
}

static int end(QTokens *t) {
    return q_special(t,Q_END) || q_text(t,"\n");
}

static int system_turn(QTokens *t,Json *j,const char *content,size_t tool) {
    if (!content && !tool) return 0;
    if (q_special(t,Q_START)) return 1;
    char *text=NULL;
    size_t len;
    FILE *f=open_memstream(&text,&len);
    if (!f) return 1;
    fputs("system\n",f);
    if (content) fputs(content,f);
    int bad=0;
    if (tool) {
        if (content) fputs("\n\n",f);
        fputs("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
              "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",f);
        if (json_is(j,tool,'[')) {
            for (size_t i=json_first(j,tool);i && !bad;i=json_next(j,tool,i)) {
                if (i!=json_first(j,tool)) fputc('\n',f);
                bad=dump(f,j,i);
            }
        } else bad=dump(f,j,tool);
        fputs("\n</tools>\n\nFor each function call, return a json object with function name and arguments within ",f);
    }
    if (finish_text(t,f,&text,bad)) return 1;
    if (tool && (q_special(t,Q_CALL) || q_special(t,Q_CALL_END) ||
        q_text(t," XML tags:\n") || q_special(t,Q_CALL) ||
        q_text(t,"\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n") ||
        q_special(t,Q_CALL_END))) return 1;
    return end(t);
}

static int response(QTokens *t,int id) {
    if (t->count>=t->capacity) return 1;
    t->ids[t->count++]=id;
    return 0;
}

// Whitespace touching the body participates in BPE merges (e.g. ".\n").
static int body(QTokens *t,const char *prefix,const char *content,const char *suffix) {
    size_t n=strlen(prefix)+strlen(content)+strlen(suffix)+1;
    char *text=malloc(n);
    if (!text) return 1;
    snprintf(text,n,"%s%s%s",prefix,content,suffix);
    int bad=q_text(t,text);
    free(text);
    return bad;
}

static int observation(QTokens *t,const char *content,int tool) {
    if (q_special(t,Q_START)) return 1;
    if (tool) {
        if (q_text(t,"user\n") || response(t,151665) ||
            body(t,"\n",content,"\n") || response(t,151666)) return 1;
    } else if (body(t,"user\n",content,"")) return 1;
    return end(t);
}

static int generation(QTokens *t) {
    return q_special(t,Q_START) || q_text(t,"assistant\n") ||
        q_special(t,Q_THINK) || q_text(t,"\n\n") || q_special(t,Q_THINK_END) || q_text(t,"\n\n");
}

// The teacher can alphabetize keys while the student follows the
// declaration. Only reorder a seed draft when every argument maps
// exactly once. Keep training labels and chat history in file order.
static int draft_arguments(FILE *f,Json *j,size_t args,size_t props) {
    if (!json_is(j,props,'{')) return dump(f,j,args);
    size_t fields[32],count=0,n=0;
    for (size_t i=args+1;i<j->tokens[args].next;i=j->tokens[i+1].next) count++;
    if (count<2 || count>32) return dump(f,j,args);
    for (size_t i=props+1;i<j->tokens[props].next;i=j->tokens[i+1].next) {
        char *key=json_string(j,i);
        if (!key) return 1;
        size_t value=json_get(j,args,key);
        free(key);
        if (!value) continue;
        for (size_t k=0;k<n;k++) if (fields[k]==value) return dump(f,j,args);
        fields[n++]=value;
    }
    if (n!=count) return dump(f,j,args);
    fputc('{',f);
    for (size_t i=0;i<n;i++) {
        if (i) fputs(", ",f);
        if (dump(f,j,fields[i]-1)) return 1;
        fputs(": ",f);
        if (dump(f,j,fields[i])) return 1;
    }
    fputc('}',f);
    return 0;
}

static int call_body(QTokens *t,Json *j,size_t fn,size_t props) {
    if (q_special(t,Q_CALL)) return 1;
    char *text=NULL;
    size_t len;
    FILE *f=open_memstream(&text,&len);
    if (!f) return 1;
    fputs("\n{\"name\": ",f);
    int bad=dump(f,j,json_get(j,fn,"name"));
    fputs(", \"arguments\": ",f);
    size_t args=json_get(j,fn,"arguments");
    if (json_is(j,args,'"')) {
        char *raw=json_string(j,args);
        Json obj={0};
        bad|=!raw || !json_parse(&obj,raw) || !json_is(&obj,1,'{') || dump(f,&obj,1);
        json_free(&obj);
        free(raw);
    } else bad|=!json_is(j,args,'{') || draft_arguments(f,j,args,props);
    fputs("}\n",f);
    if (finish_text(t,f,&text,bad) || q_special(t,Q_CALL_END)) return 1;
    return 0;
}

static int assistant(QTokens *t,Json *j,const char *content,size_t fn,int *start,size_t props) {
    if (start ? generation(t) : q_special(t,Q_START)) return 1;
    if (start) {
        *start=t->count;
        content+=strspn(content,"\n");
    }
    if (body(t,start ? "" : "assistant\n",content,fn && *content ? "\n" : "")) return 1;
    if (fn && json_is(j,fn,'[')) {
        for (size_t call=json_first(j,fn);call;call=json_next(j,fn,call)) {
            if (call_body(t,j,json_get(j,call,"function"),0)) return 1;
            if (json_next(j,fn,call) && q_text(t,"\n")) return 1;
        }
    } else if (fn && call_body(t,j,fn,props)) return 1;
    // A teacher emits a stop token. The template inserts the following
    // newline only when rendering history for the next turn.
    if (start && json_is(j,json_get(j,1,"stop_at_eos"),'t')) return q_special(t,Q_END);
    return end(t);
}

typedef struct {
    int emit,max;
    long rows,turns,tokens,targets;
} Stats;

static void ids(const QTokens *t) {
    printf("\"input_ids\":[");
    for (int i=0;i<t->count;i++) printf("%s%d",i ? "," : "",t->ids[i]);
    puts("]}");
}

static int record(void *ctx,const QTokens *t,int start,long line,int turn) {
    Stats *s=ctx;
    if (turn==1) s->rows++;
    s->turns++;
    s->tokens+=t->count;
    s->targets+=t->count-start;
    if (t->count>s->max) s->max=t->count;
    if (s->emit) {
        printf("{\"line\":%ld,\"turn\":%d,\"target_start\":%d,",line,turn,start);
        ids(t);
    }
    return ferror(stdout);
}

// When emit is NULL, all assistant turns are history and the final
// observation needs a generation prefix. Never render a reference answer.
static int conversation(Q3Turn emit,void *ctx,QTokens *t,TrainChat *c,long line,int drafts) {
    size_t props=0;
    if (drafts && c->tool) {
        size_t fn=json_get(&c->j,c->tool,"function");
        props=json_get(&c->j,json_get(&c->j,fn,"parameters"),"properties");
    }
    t->count=0;
    int system=c->items[0].role==TrainSystem,turn=0;
    if (system_turn(t,&c->j,system ? c->items[0].content : NULL,c->tool)) return 1;
    for (int i=system;i<c->count;i++) {
        TrainMessage *m=c->items+i;
        if (m->role!=TrainAssistant) {
            if (observation(t,m->content,m->role==TrainTool)) return 1;
            continue;
        }
        if (emit) {
            int prefix=t->count,start=0;
            if (assistant(t,&c->j,m->content,m->fn,&start,props) || emit(ctx,t,start,line,++turn)) return 1;
            t->count=prefix;
        }
        if (i+1<c->count && assistant(t,&c->j,m->content,m->fn,NULL,0)) return 1;
    }
    return emit ? 0 : generation(t);
}

int q3_prompt(QTokens *t,TrainChat *chat,const char *line) {
    return chat_prompt(chat,line) || conversation(NULL,NULL,t,chat,0,0);
}

// Use the trained tool template for automatic calls. Named and strict
// requests have already been converted to text by the schema filter.
static int text_turn(QTokens *t,const char *role,const char *content) {
    if (!strcmp(role,"user")) return observation(t,content,0);
    if (!strcmp(role,"assistant")) return assistant(t,NULL,content,0,NULL,0);
    return system_turn(t,NULL,content,0);
}

static int role_is(Json *j,size_t msg,const char *role) {
    char *value=json_string(j,json_get(j,msg,"role"));
    int ok=value && !strcmp(value,role);
    free(value);
    return ok;
}

int q3_history(QTokens *t,QChat *chat,const char *json) {
    if (!chat || !strstr(json,"\"tools\"")) return q_history(t,json,text_turn) || generation(t);
    Json *j=&chat->json;
    if (!json_parse(j,json)) return 1;
    chat->tools=json_get(j,1,"tools");
    if (!json_first(j,chat->tools)) return q_history(t,json,text_turn) || generation(t);
    chat->json_calls=1;
    chat->serial=json_is(j,json_get(j,1,"parallel_tool_calls"),'f');
    size_t messages=json_get(j,1,"messages"),i=json_first(j,messages);
    char *system=NULL;
    if (role_is(j,i,"system") || role_is(j,i,"developer")) {
        system=json_string(j,json_get(j,i,"content"));
        if (!system) return 1;
        i=json_next(j,messages,i);
    }
    int bad=system_turn(t,j,system,chat->tools),last=0;
    free(system);
    // The gateway has already matched tool_call_id values and put
    // results in call order. Consecutive responses share one user turn.
    int pending=0,group=0;
    for (;i && !bad;i=json_next(j,messages,i)) {
        size_t calls=json_get(j,i,"tool_calls"),call=json_first(j,calls);
        if (calls && !json_is(j,calls,'[')) { bad=1; break; }
        size_t c=json_get(j,i,"content");
        char *text=json_string(j,c);
        last=0;
        if (pending) {
            bad=!role_is(j,i,"tool") || call || !text ||
                (group ? q_text(t,"\n") : q_special(t,Q_START) || q_text(t,"user\n")) ||
                response(t,151665) || body(t,"\n",text,"\n") || response(t,151666);
            group=1;
            if (!--pending) {
                if (!bad) bad=end(t);
                group=0;
                last=1;
            }
        } else if (role_is(j,i,"user")) {
            bad=call || !text || observation(t,text,0);
            last=1;
        } else if (role_is(j,i,"assistant")) {
            for (size_t k=call;k;k=json_next(j,calls,k)) pending++;
            if (call && (!c || json_is(j,c,'n'))) text=strdup("");
            bad=!text || assistant(t,j,text,call ? calls : 0,NULL,0);
        } else bad=1;
        free(text);
    }
    return bad || !last || generation(t);
}

int q3_user(QTokens *t,const char *user) {
    return !*user || observation(t,user,0) || generation(t);
}

int q3_tokenizer(const char *dir) {
    if (strlen(dir)>1024 || qtoken_load_split(dir,151936,151643,split) ||
        strcmp(q_piece(151665),"<tool_response>") || strcmp(q_piece(151666),"</tool_response>")) {
        fprintf(stderr,"Expected a Qwen3 vocabulary and merges in %s\n",dir);
        return 1;
    }
    return 0;
}

static int dataset(const char *path,Q3Turn emit,void *ctx,int drafts) {
    FILE *f=!strcmp(path,"-") ? stdin : fopen(path,"rb");
    if (!f) { perror(path); return 1; }
    QTokens t;
    int bad=q_tokens(&t,40960),any=0;
    char line[65536];
    long number=0;
    while (!bad) {
        int rc=training_line(f,line,sizeof(line),&number);
        if (!rc) break;
        if (rc<0) { bad=1; break; }
        TrainChat c={0};
        if (emit) bad=train_chat(&c,line) || conversation(emit,ctx,&t,&c,number,drafts);
        else {
            bad=q3_prompt(&t,&c,line);
            if (!bad) { putchar('{'); ids(&t); }
        }
        train_chat_free(&c);
        any=1;
    }
    bad=bad || !any || ferror(f);
    if (bad) fprintf(stderr,"%s:%ld: failed to process Qwen3 conversation\n",path,number);
    if (f!=stdin) fclose(f);
    q_tokens_free(&t);
    return bad;
}

int q3_dataset(const char *path,Q3Turn emit,void *ctx) {
    return dataset(path,emit,ctx,0);
}

int q3_seed_dataset(const char *path,Q3Turn emit,void *ctx) {
    return dataset(path,emit,ctx,1);
}

int prepare_qwen3(int argc,char **argv) {
    int prompt=argc==6 && !strcmp(argv[5],"--prompt");
    if ((argc!=5 && argc!=6) || strcmp(argv[2],"qwen3") ||
        (argc==6 && !prompt && strcmp(argv[5],"--tokens"))) {
        fprintf(stderr,"cfllm prepare qwen3 TOKENIZER_DIR INPUT.jsonl [--tokens|--prompt]\n");
        return 1;
    }
    if (q3_tokenizer(argv[3])) return 1;
    Stats stats={0};
    stats.emit=argc==6;
    int bad=q3_dataset(argv[4],prompt ? NULL : record,&stats);
    if (!bad && !stats.emit)
        printf("{\"rows\":%ld,\"turns\":%ld,\"tokens\":%ld,\"targets\":%ld,\"max_tokens\":%d}\n",
               stats.rows,stats.turns,stats.tokens,stats.targets,stats.max);
    return bad || fflush(stdout) || ferror(stdout);
}
