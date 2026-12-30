// Qwen4 chat rendering and Qwen3/Qwen4 call decoding. Only trusted template delimiters become control IDs.
#include "qchat.h"
#include "../guide.h"
#include <stdlib.h>
#include <string.h>

extern int cf_effort(int thinking,int level);

static int equal(Json *j,size_t token,const char *value) {
    char *s=json_string(j,token);
    int ok=s && !strcmp(s,value);
    free(s);
    return ok;
}

static int flag(Json *j,size_t object,const char *key,int *setting) {
    size_t i=json_get(j,object,key);
    if (!i) return 0;
    int value=json_is(j,i,'t');
    if (!value && !json_is(j,i,'f')) return 1;
    if (*setting>=0 && *setting!=value) return 1;
    *setting=value;
    return 0;
}

static int effort(Json *j) {
    size_t kw=json_get(j,1,"chat_template_kwargs");
    int thinking=-1;
    if ((kw && !json_is(j,kw,'{')) || flag(j,kw,"enable_thinking",&thinking) ||
        flag(j,1,"enable_thinking",&thinking)) return -1;
    size_t e=json_get(j,1,"reasoning_effort");
    if (!e && thinking<0) return 1; // Preserve the local non-thinking default.
    if (!e) return cf_effort(thinking,0);
    if (equal(j,e,"none") || equal(j,e,"off")) return cf_effort(thinking,1);
    if (equal(j,e,"low")) return cf_effort(thinking,2);
    if (equal(j,e,"high")) return cf_effort(thinking,3);
    if (equal(j,e,"xhigh")) return cf_effort(thinking,4);
    return -1;
}

static int valid_name(const char *s) {
    return s && *s && !strpbrk(s,"<>\r\n\t ");
}

static int write_string(FILE *f,Json *j,size_t token) {
    char *s=json_string(j,token);
    if (!s) return 1;
    fputs(s,f);
    free(s);
    return 0;
}

static char *content(Json *j,size_t token) {
    if (json_is(j,token,'"')) return json_string(j,token);
    if (!json_is(j,token,'[')) return NULL;
    char *s=NULL;
    size_t len;
    FILE *f=open_memstream(&s,&len);
    if (!f) return NULL;
    int bad=0;
    for (size_t p=json_first(j,token); p; p=json_next(j,token,p)) {
        if (json_is(j,p,'{') && equal(j,json_get(j,p,"type"),"text")) {
            if (write_string(f,j,json_get(j,p,"text"))) bad=1;
        } else if (write_string(f,j,p)) bad=1;
        if (bad) break;
    }
    if (fclose(f) || bad) { free(s); return NULL; }
    return s;
}

static char *trim(char *s) {
    s+=strspn(s," \t\r\n");
    size_t n=strlen(s);
    while (n && strchr(" \t\r\n",s[n-1])) s[--n]=0;
    return s;
}

// Generate only the template's fixed tool delimiters as special tokens.
// Tool descriptions, parameters, and results always use ordinary BPE.
static int definitions(QChat *chat,QTokens *t) {
    Json *j=&chat->json;
    char *s=NULL;
    size_t len;
    FILE *f=open_memstream(&s,&len);
    if (!f) return 1;
    fputs("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
          "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",f);
    int bad=0;
    for (size_t i=json_first(j,chat->tools); i; i=json_next(j,chat->tools,i)) {
        size_t fn=json_get(j,i,"function");
        char *name=json_string(j,json_get(j,fn,"name"));
        bad=!valid_name(name) || !equal(j,json_get(j,i,"type"),"function");
        free(name);
        if (bad) break;
        json_raw(f,j,i);
        fputc('\n',f);
    }
    fputs("</tools>\n\nIf you choose to call a function, use exactly this format:\n",f);
    if (fclose(f) || bad) { free(s); return 1; }
    bad=q_text(t,s);
    free(s);
    return bad || q_special(t,Q_CALL) ||
        q_text(t,"\n<function={function-name}>\n<parameter={parameter-name}>\n"
                 "{parameter-value}\n</parameter>\n</function>\n") || q_special(t,Q_CALL_END);
}

static int arguments(FILE *f,Json *j,size_t object) {
    if (!json_is(j,object,'{')) return 1;
    for (size_t i=object+1; i<j->tokens[object].next; i=j->tokens[i+1].next) {
        char *key=json_string(j,i);
        if (!valid_name(key)) { free(key); return 1; }
        fprintf(f,"<parameter=%s>\n",key);
        free(key);
        if (json_is(j,i+1,'"')) {
            if (write_string(f,j,i+1)) return 1;
        } else json_raw(f,j,i+1);
        fputs("\n</parameter>\n",f);
    }
    return 0;
}

static int previous_call(Json *j,size_t call,QTokens *t) {
    size_t fn=json_get(j,call,"function"), args=json_get(j,fn,"arguments");
    char *name=json_string(j,json_get(j,fn,"name"));
    if (!valid_name(name)) { free(name); return 1; }
    char *s=NULL;
    size_t len;
    FILE *f=open_memstream(&s,&len);
    if (!f) { free(name); return 1; }
    fprintf(f,"\n<function=%s>\n",name);
    free(name);
    int bad=0;
    if (json_is(j,args,'"')) {
        Json obj;
        char *a=json_string(j,args);
        if (!guide_parse_args(&obj,&a,1)) bad=1;
        else {
            bad=arguments(f,&obj,1);
            json_free(&obj);
        }
        free(a);
    } else if (args) bad=arguments(f,j,args);
    fputs("</function>\n",f);
    if (fclose(f) || bad) { free(s); return 1; }
    bad=q_special(t,Q_CALL) || q_text(t,s) || q_special(t,Q_CALL_END);
    free(s);
    return bad;
}

static int message(Json *j,size_t msg,QTokens *t,int *last,int *start,QChat *leading) {
    size_t r=json_get(j,msg,"role"), c=json_get(j,msg,"content");
    size_t calls=json_get(j,msg,"tool_calls");
    int assistant=equal(j,r,"assistant"), tool=equal(j,r,"tool");
    int user=equal(j,r,"user");
    if (!user && !assistant && !tool && !equal(j,r,"system") && !equal(j,r,"developer")) return 1;
    if (start && (!assistant || !*last)) return 1;
    if (calls && (!assistant || !json_is(j,calls,'['))) return 1;
    if (q_special(t,Q_START)) return 1;
    if (assistant) {
        if (q_text(t,"assistant\n") || q_special(t,Q_THINK)) return 1;
        size_t reason=json_get(j,msg,"reasoning_content");
        if (!reason) reason=json_get(j,msg,"reasoning");
        if (reason && !json_is(j,reason,'n')) {
            if (start) return 1;
            char *s=content(j,reason);
            int bad=!s || q_text(t,trim(s));
            free(s);
            if (bad) return 1;
        }
        if (q_special(t,Q_THINK_END)) return 1;
        if (start) *start=t->count;
    } else if (q_text(t,user ? "user\n" : tool ? "tool\n" : "system\n")) return 1;
    if (leading && user) leading->user_start=t->count;
    if (!assistant || !json_first(j,calls) || (c && !json_is(j,c,'n'))) {
        char *s=content(j,c);
        int bad=!s || q_text(t,assistant ? trim(s) : s);
        free(s);
        if (bad) return 1;
    }
    for (size_t i=json_first(j,calls); i; i=json_next(j,calls,i))
        if (previous_call(j,i,t)) return 1;
    if (start) return t->count<=*start;
    *last=user || tool;
    if ((tool && q_text(t,"\n")) || q_special(t,Q_END) || q_text(t,"\n")) return 1;
    if (leading && !user && !assistant && !tool) leading->prefix=t->count;
    return 0;
}

static const char *render(QChat *chat,QTokens *t,const char *body,int target,int *start) {
    Json *j=&chat->json;
    if (!json_parse(j,body)) return "Invalid chat JSON";
    int level=effort(j);
    if (level<0) return "Unsupported or conflicting Qwen4 reasoning settings";
    chat->thinking=level>1;
    chat->serial=json_is(j,json_get(j,1,"parallel_tool_calls"),'f');
    size_t tools=json_get(j,1,"tools"), choice=json_get(j,1,"tool_choice");
    if (tools && !json_is(j,tools,'[')) return "Expected an array of function tools";
    if (choice && !equal(j,choice,"auto") && !equal(j,choice,"none"))
        return "Supported tool_choice values are auto and none";
    chat->tools=json_first(j,tools) && !equal(j,choice,"none") ? tools : 0;
    const char *names[]={"","off","low","high","xhigh"};
    char system[80];
    snprintf(system,sizeof(system),"system\nReasoning effort is set to %s.",names[level]);
    if (q_special(t,Q_START) || q_text(t,system) ||
        (chat->tools && definitions(chat,t)) || q_special(t,Q_END) || q_text(t,"\n"))
        return "Invalid function definitions";
    chat->prefix=t->count;
    chat->user_start=0;
    size_t messages=json_get(j,1,"messages");
    int last=0,turn=0;
    for (size_t i=json_first(j,messages); i; i=json_next(j,messages,i),turn++) {
        int label=turn==target;
        // Never extend a shared header across a previous user turn.
        QChat *leading=!chat->tools && t->count==chat->prefix ? chat : NULL;
        if (message(j,i,t,&last,label ? start : NULL,leading)) return "Invalid text message";
        if (label) return chat->thinking ? "Expected a non-thinking example" : NULL;
    }
    if (start) return "Missing assistant example";
    if (!last) return "Expected chat messages ending with a user or tool result";
    if (q_special(t,Q_START) || q_text(t,"assistant\n") || q_special(t,Q_THINK) ||
        (!chat->thinking && q_special(t,Q_THINK_END))) return "Chat exceeds configured context";
    return NULL;
}

const char *q_chat(QChat *chat,QTokens *t,const char *body) {
    return render(chat,t,body,-1,NULL);
}

int q_chat_example(QTokens *t,const char *body,int turn,int *start) {
    if (!start || turn<1) return 1;
    QChat chat={0};
    const char *error=render(&chat,t,body,turn,start);
    json_free(&chat.json);
    return error!=NULL;
}

// A tool call becomes actionable only after the closing control token and
// a match against the functions advertised on this request.
static size_t lookup_function(QChat *chat,const char *name) {
    Json *j=&chat->json;
    for (size_t i=json_first(j,chat->tools); i; i=json_next(j,chat->tools,i)) {
        size_t fn=json_get(j,i,"function");
        if (equal(j,json_get(j,fn,"name"),name)) return fn;
    }
    return 0;
}

static char *tag(char **p,const char *prefix) {
    *p+=strspn(*p," \r\t\n");
    if (strncmp(*p,prefix,strlen(prefix))) return NULL;
    char *start=*p+strlen(prefix);
    char *end=strchr(start,'>');
    if (!end) return NULL;
    *end=0;
    *p=end+1;
    return valid_name(start) ? start : NULL;
}

static int read_args(FILE *f,Json *j,size_t fn,char *p) {
    size_t schema=json_get(j,fn,"parameters");
    size_t props=json_get(j,schema,"properties");
    int count=0;
    fputc('{',f);
    for (;;) {
        p+=strspn(p," \r\t\n");
        if (!strncmp(p,"</function>",11)) {
            fputc('}',f);
            return *trim(p+11)!=0;
        }
        char *key=tag(&p,"<parameter=");
        if (!key) return 1;
        char *end=strstr(p,"</parameter>");
        if (!end) return 1;
        char *value=p;
        p=end+12;
        *end=0;
        if (*value=='\n') value++;
        if (end>value && end[-1]=='\n') end[-1]=0;
        if (count++) fputc(',',f);
        json_quote(f,key);
        fputc(':',f);
        size_t type=json_get(j,json_get(j,props,key),"type");
        if (equal(j,type,"integer") || equal(j,type,"number") || equal(j,type,"boolean") ||
            equal(j,type,"array") || equal(j,type,"object")) {
            Json obj={0};
            char *decoded=strdup(value);
            if (!guide_parse_args(&obj,&decoded,1)) { free(decoded); return 1; }
            int valid=json_sorted(f,&obj,1);
            json_free(&obj);
            free(decoded);
            if (!valid) return 1;
        } else json_quote(f,value);
    }
}

static char *serialize_call(const char *name,const char *args,long id,int index,int stream) {
    char *call=NULL;
    size_t len;
    FILE *f=open_memstream(&call,&len);
    if (f) {
        fputc('{',f);
        if (stream) fprintf(f,"\"index\":%d,",index);
        fprintf(f,"\"id\":\"call_%ld_%d\",\"type\":\"function\",\"function\":{\"name\":",id,index);
        json_quote(f,name);
        fputs(",\"arguments\":",f);
        json_quote(f,args);
        fputs("}}",f);
        if (fclose(f)) { free(call); call=NULL; }
    }
    return call;
}

// Qwen3 places a JSON object between its two tool-call control tokens.
// Reject unknown functions, incomplete argument objects and duplicate keys.
static char *json_call(QChat *chat,const char *body,long id,int index,int stream) {
    Json j={0},inner={0};
    char *source=strdup(body),*decoded=NULL;
    if (!guide_parse_args(&j,&source,0)) { free(source); return NULL; }
    char *name=json_string(&j,json_get(&j,1,"name"));
    size_t fn=name ? lookup_function(chat,name) : 0;
    size_t args=json_get(&j,1,"arguments");
    char *call=NULL,*text=NULL;
    int fields=0;
    if (json_is(&j,1,'{')) for (size_t i=2;i<j.tokens[1].next;i=j.tokens[i+1].next) fields++;
    Json *values=&j;
    if (json_is(&j,args,'"')) {
        decoded=json_string(&j,args);
        values=&inner;
        args=guide_parse_args(&inner,&decoded,0) ? 1 : 0;
    }
    if (fields==2 && fn && args && json_is(values,args,'{')) {
        size_t n;
        FILE *f=open_memstream(&text,&n);
        if (f) {
            int ok=json_sorted(f,values,args);
            if (!fclose(f) && ok && guide_accepts_tool(&chat->json,fn,text))
                call=serialize_call(name,text,id,index,stream);
        }
    }
    free(text);
    free(name);
    json_free(&j);
    if (values==&inner && args) json_free(&inner);
    free(decoded);
    free(source);
    return call;
}

char *q_tool_call(QChat *chat,char *body,long id,int index,int stream) {
    if (chat->json_calls) return json_call(chat,body,id,index,stream);
    char *name=tag(&body,"<function=");
    if (!name) return NULL;
    size_t fn=lookup_function(chat,name);
    if (!fn) return NULL;
    size_t len;
    char *args=NULL;
    FILE *f=open_memstream(&args,&len);
    if (!f) return NULL;
    int bad=read_args(f,&chat->json,fn,body);
    if (fclose(f) || bad) { free(args); return NULL; }
    char *call=guide_accepts_tool(&chat->json,fn,args) ?
        serialize_call(name,args,id,index,stream) : NULL;
    free(args);
    return call;
}
