// Qwen3 non-thinking supervised turns. A completed assistant message has
// a different template when it becomes history after a tool observation.
#include "qwen3.h"
#include "reader.h"
#include "../models/qtoken.h"
#include "json.h"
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

static int equal(Json *j,size_t token,const char *value) {
    char *s=json_string(j,token);
    int ok=s && !strcmp(s,value);
    free(s);
    return ok;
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
        bad=dump(f,j,tool);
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

static int assistant(QTokens *t,Json *j,const char *content,size_t fn,int *start) {
    if (q_special(t,Q_START)) return 1;
    if (start) {
        if (q_text(t,"assistant\n") || q_special(t,Q_THINK) || q_text(t,"\n\n") || q_special(t,Q_THINK_END) ||
            q_text(t,"\n\n")) return 1;
        *start=t->count;
        content+=strspn(content,"\n");
    }
    if (body(t,start ? "" : "assistant\n",content,fn && *content ? "\n" : "")) return 1;
    if (fn) {
        if (q_special(t,Q_CALL)) return 1;
        char *text=NULL;
        size_t len;
        FILE *f=open_memstream(&text,&len);
        if (!f) return 1;
        fputs("\n{\"name\": ",f);
        int bad=dump(f,j,json_get(j,fn,"name"));
        fputs(", \"arguments\": ",f);
        bad|=dump(f,j,json_get(j,fn,"arguments"));
        fputs("}\n",f);
        if (finish_text(t,f,&text,bad) || q_special(t,Q_CALL_END)) return 1;
    }
    return end(t);
}

typedef struct {
    int emit,max;
    long rows,turns,tokens,targets;
} Stats;

static void record(Stats *s,const QTokens *t,int start,long line,int turn) {
    s->turns++;
    s->tokens+=t->count;
    s->targets+=t->count-start;
    if (t->count>s->max) s->max=t->count;
    if (s->emit) {
        printf("{\"line\":%ld,\"turn\":%d,\"target_start\":%d,\"input_ids\":[",line,turn,start);
        for (int i=0;i<t->count;i++) printf("%s%d",i ? "," : "",t->ids[i]);
        puts("]}");
    }
}

static int single(Json *j,size_t obj,const char *name,size_t *first) {
    size_t array=json_get(j,obj,name);
    *first=json_first(j,array);
    return (array && !json_is(j,array,'[')) || (*first && json_next(j,array,*first));
}

static int conversation(Stats *stats,QTokens *t,Json *j,long line) {
    size_t msgs=json_get(j,1,"messages"), msg=json_first(j,msgs), tool=0;
    if (!msg || single(j,1,"tools",&tool)) return 1;
    char *tool_name=NULL, *pending=NULL, *content=NULL;
    int bad=1;
    if (tool) {
        if (!equal(j,json_get(j,tool,"type"),"function")) return 1;
        tool_name=json_string(j,json_get(j,json_get(j,tool,"function"),"name"));
        if (!tool_name || !*tool_name) goto done;
    }
    t->count=0;
    if (equal(j,json_get(j,msg,"role"),"system")) {
        size_t calls;
        content=json_string(j,json_get(j,msg,"content"));
        if (!content || single(j,msg,"tool_calls",&calls) || calls) goto done;
        msg=json_next(j,msgs,msg);
    }
    if (system_turn(t,j,content,tool)) goto done;
    int turn=0, reply=0;
    for (;msg;msg=json_next(j,msgs,msg)) {
        size_t role=json_get(j,msg,"role"),call=0;
        free(content);
        content=json_string(j,json_get(j,msg,"content"));
        if (!content || single(j,msg,"tool_calls",&call) || json_get(j,msg,"reasoning_content")) goto done;
        if (!reply) {
            if (call || !*content || !equal(j,role,pending ? "tool" : "user")) goto done;
            if (pending && !equal(j,json_get(j,msg,"tool_call_id"),pending)) goto done;
            if (observation(t,content,pending!=NULL)) goto done;
            free(pending);
            pending=NULL;
            reply=1;
            continue;
        }
        if (!equal(j,role,"assistant") || (!call && !content[strspn(content," \t\r\n")])) goto done;
        size_t fn=0;
        if (call) {
            fn=json_get(j,call,"function");
            pending=json_string(j,json_get(j,call,"id"));
            if (!pending || !*pending || !tool_name || !equal(j,json_get(j,call,"type"),"function") ||
                !equal(j,json_get(j,fn,"name"),tool_name) || !json_is(j,json_get(j,fn,"arguments"),'{')) goto done;
        }
        int prefix=t->count,start=0;
        if (assistant(t,j,content,fn,&start)) goto done;
        record(stats,t,start,line,++turn);
        t->count=prefix;
        if (json_next(j,msgs,msg) && assistant(t,j,content,fn,NULL)) goto done;
        reply=0;
    }
    bad=!turn || reply;
done:
    free(pending);
    free(content);
    free(tool_name);
    return bad;
}

int prepare_qwen3(int argc,char **argv) {
    if ((argc!=5 && argc!=6) || strcmp(argv[2],"qwen3") || (argc==6 && strcmp(argv[5],"--tokens"))) {
        fprintf(stderr,"cfllm prepare qwen3 TOKENIZER_DIR INPUT.jsonl [--tokens]\n");
        return 1;
    }
    if (strlen(argv[3])>1024 || qtoken_load_split(argv[3],151936,151643,split) ||
        strcmp(q_piece(151665),"<tool_response>") || strcmp(q_piece(151666),"</tool_response>")) {
        fprintf(stderr,"Expected a Qwen3 vocabulary and merges in %s\n",argv[3]);
        return 1;
    }
    FILE *f=!strcmp(argv[4],"-") ? stdin : fopen(argv[4],"rb");
    if (!f) { perror(argv[4]); return 1; }
    Stats stats={0};
    stats.emit=argc==6;
    QTokens t;
    int bad=q_tokens(&t,40960);
    char line[65536];
    long number=0;
    while (!bad) {
        int rc=training_line(f,line,sizeof(line),&number);
        if (!rc) break;
        if (rc<0) { bad=1; break; }
        Json j;
        bad=!json_parse(&j,line) || conversation(&stats,&t,&j,number);
        json_free(&j);
        stats.rows++;
    }
    bad=bad || !stats.rows || ferror(f);
    if (bad) fprintf(stderr,"%s:%ld: invalid or unsupported Qwen3 training data\n",argv[4],number);
    if (f!=stdin) fclose(f);
    q_tokens_free(&t);
    if (!bad && !stats.emit)
        printf("{\"rows\":%ld,\"turns\":%ld,\"tokens\":%ld,\"targets\":%ld,\"max_tokens\":%d}\n",
               stats.rows,stats.turns,stats.tokens,stats.targets,stats.max);
    return bad || fflush(stdout) || ferror(stdout);
}
