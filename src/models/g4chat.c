// The Gemma 4 instruction template uses control tokens around declarations,
// string literals, calls and results. Never scan ordinary text for markers.
#include "g4chat.h"
#include <stdlib.h>
#include <string.h>

static int equal(Json *j,size_t i,const char *word) {
    char *v=json_string(j,i);
    int ok=v && !strcmp(v,word);
    free(v);
    return ok;
}

// Sorting also rejects duplicate keys, including escaped spellings.
static char *canonical(Json *j,size_t i) {
    char *data=NULL;
    size_t size=0;
    FILE *f=open_memstream(&data,&size);
    if (!f) return NULL;
    int bad=!json_sorted(f,j,i);
    if (fclose(f) || bad) { free(data); return NULL; }
    return data;
}

static int identifier(const char *s) {
    return s && *s && strlen(s)<=128 &&
           !s[strspn(s,"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")];
}

static G4Function *lookup(G4Chat *c,const char *name) {
    if (name) for (int i=0;i<c->count;i++)
        if (!strcmp(c->tools[i].name,name)) return c->tools+i;
    return NULL;
}

void g4_chat_free(G4Chat *c) {
    for (int i=0;i<c->count;i++) {
        free(c->tools[i].name);
        guide_free(c->tools[i].args);
    }
    for (int i=0;i<c->used;i++) free(c->history[i]);
    json_free(&c->j);
    free(c->body);
    free(c->scratch);
    free(c->ids);
    free(c->call);
}

static int functions(G4Chat *c) {
    Json *j=&c->j;
    size_t tools=json_get(j,1,"tools"),choice=json_get(j,1,"tool_choice");
    size_t parallel=json_get(j,1,"parallel_tool_calls");
    if (tools && !json_is(j,tools,'[')) return 1;
    if (parallel && !json_is(j,parallel,'t') && !json_is(j,parallel,'f')) return 1;
    c->parallel=!json_is(j,parallel,'f');
    for (size_t i=json_first(j,tools);i;i=json_next(j,tools,i)) {
        if (c->count==G4_TOOLS || !equal(j,json_get(j,i,"type"),"function")) return 1;
        size_t fn=json_get(j,i,"function"),p=json_get(j,fn,"parameters");
        char *name=json_string(j,json_get(j,fn,"name"));
        if (!identifier(name) || lookup(c,name)) { free(name); return 1; }
        G4Function *tool=&c->tools[c->count++];
        tool->name=name;
        tool->fn=fn;
        char *schema=p ? canonical(j,p) : NULL;
        if (p && !schema) return 1;
        tool->args=guide_parameters(schema);
        free(schema);
        if (!tool->args) return 1;
    }
    if (!choice || equal(j,choice,"auto")) return 0;
    if (equal(j,choice,"none")) { c->none=1; return 0; }
    if (!c->count) return 1;
    c->required=1;
    if (equal(j,choice,"required")) return 0;
    if (!equal(j,json_get(j,choice,"type"),"function")) return 1;
    char *name=json_string(j,json_get(j,json_get(j,choice,"function"),"name"));
    c->named=lookup(c,name);
    free(name);
    return !c->named;
}

// Merge BPE across adjacent pieces of template text, never across control IDs.
typedef struct {
    G4Chat *c;
    size_t len,capacity;
    int bad;
} Prompt;

static void put(Prompt *p,const char *s) {
    if (!s || p->bad) { p->bad=1; return; }
    size_t n=strlen(s);
    if (n>G4_BYTES-p->len) { p->bad=1; return; }
    if (!n) return;
    if (p->len+n>p->capacity) {
        size_t cap=2*(p->len+n)+256;
        if (cap>G4_BYTES) cap=G4_BYTES;
        char *buf=realloc(p->c->scratch,cap);
        if (!buf) { p->bad=1; return; }
        p->c->scratch=buf;
        p->capacity=cap;
    }
    memcpy(p->c->scratch+p->len,s,n);
    p->len+=n;
}

static void mark(Prompt *p,int token) {
    G4Chat *c=p->c;
    if (p->bad) return;
    if (p->len) {
        int n=g4_text(c->tokenizer,c->scratch,p->len,c->ids+c->n,c->cap-c->n);
        if (n<0) { p->bad=1; return; }
        c->n+=n;
        p->len=0;
    }
    if (token<0) return;
    if (c->n>=c->cap) { p->bad=1; return; }
    c->ids[c->n++]=token;
}

static void quoted(Prompt *p,const char *s) {
    mark(p,G4_QUOTE);
    put(p,s);
    mark(p,G4_QUOTE);
}

static void string_field(Prompt *p,Json *j,size_t i,int upper) {
    char *s=json_string(j,i);
    if (upper && s) for (int k=0;s[k];k++)
        if (s[k]>='a' && s[k]<='z') s[k]-=32;
    quoted(p,s);
    free(s);
}

static void key(Prompt *p,Json *j,size_t i) {
    char *s=json_string(j,i);
    if (!identifier(s)) p->bad=1;
    put(p,s);
    put(p,":");
    free(s);
}

static void value(Prompt *p,Json *j,size_t i) {
    if (!i || p->bad) { p->bad=1; return; }
    if (json_is(j,i,'"')) string_field(p,j,i,0);
    else if (json_is(j,i,'{')) {
        put(p,"{");
        for (size_t k=i+1;k<j->tokens[i].next;k=j->tokens[k+1].next) {
            if (k!=i+1) put(p,",");
            key(p,j,k);
            value(p,j,k+1);
        }
        put(p,"}");
    } else if (json_is(j,i,'[')) {
        put(p,"[");
        for (size_t k=json_first(j,i);k;k=json_next(j,i,k)) {
            if (k!=i+1) put(p,",");
            value(p,j,k);
        }
        put(p,"]");
    } else {
        char *v=canonical(j,i);
        put(p,v);
        free(v);
    }
}

// Gemma uses uppercase types, unquoted property names and a fixed field order.
static void schema(Prompt *p,size_t i,int root) {
    Json *j=&p->c->j;
    size_t type=json_get(j,i,"type"),props=json_get(j,i,"properties");
    size_t desc=json_get(j,i,"description"),items=json_get(j,i,"items");
    size_t values=json_get(j,i,"enum"),req=json_get(j,i,"required");
    put(p,"{");
    if (desc && !root) { put(p,"description:"); string_field(p,j,desc,0); put(p,","); }
    if (values) { put(p,"enum:"); value(p,j,values); put(p,","); }
    if (items) { put(p,"items:"); schema(p,items,0); put(p,","); }
    if (props && (props+1<j->tokens[props].next || !root)) {
        put(p,"properties:{");
        for (size_t k=props+1;k<j->tokens[props].next;k=j->tokens[k+1].next) {
            if (k!=props+1) put(p,",");
            key(p,j,k);
            schema(p,k+1,0);
        }
        put(p,"},");
    }
    if (json_first(j,req)) { put(p,"required:"); value(p,j,req); put(p,","); }
    put(p,"type:");
    if (type) string_field(p,j,type,1);
    else if (root || props) quoted(p,"OBJECT");
    else if (items) quoted(p,"ARRAY");
    else p->bad=1;
    put(p,"}");
}

static void declaration(Prompt *p,G4Function *tool) {
    Json *j=&p->c->j;
    size_t desc=json_get(j,tool->fn,"description"),params=json_get(j,tool->fn,"parameters");
    mark(p,G4_TOOL);
    put(p,"declaration:");
    put(p,tool->name);
    put(p,"{description:");
    if (desc) string_field(p,j,desc,0);
    else quoted(p,"");
    if (params) { put(p,",parameters:"); schema(p,params,1); }
    put(p,"}");
    mark(p,G4_END_TOOL);
}

// PMAI sends file contents and end-of-file notices as separate text parts.
static char *message_text(Json *j,size_t i) {
    if (!json_is(j,i,'[')) return json_string(j,i);
    char *text=NULL;
    size_t size=0;
    FILE *f=open_memstream(&text,&size);
    if (!f) return NULL;
    int bad=0;
    for (size_t k=json_first(j,i);k;k=json_next(j,i,k)) {
        char *part=json_string(j,json_get(j,k,"text"));
        if (!part || !equal(j,json_get(j,k,"type"),"text")) { free(part); bad=1; break; }
        if (k!=i+1) fputc('\n',f);
        fputs(part,f);
        free(part);
    }
    if (fclose(f) || bad) { free(text); return NULL; }
    return text;
}

static void content(Prompt *p,Json *j,size_t i,int optional) {
    if (optional && (!i || json_is(j,i,'n'))) return;
    char *text=message_text(j,i);
    if (!text) { p->bad=1; return; }
    const char *spaces=" \t\n\r";
    char *s=text+strspn(text,spaces);
    size_t n=strlen(s);
    while (n && strchr(spaces,s[n-1])) s[--n]=0;
    if (!n && !optional) p->bad=1;
    put(p,s);
    free(text);
}

static int used(G4Chat *c,const char *id) {
    for (int i=0;i<c->used;i++) if (!strcmp(id,c->history[i])) return i;
    return -1;
}

static int previous_call(Prompt *p,size_t call,size_t *pending) {
    G4Chat *c=p->c;
    Json *j=&c->j;
    if (c->used==G4_HISTORY || !equal(j,json_get(j,call,"type"),"function")) return 1;
    char *id=json_string(j,json_get(j,call,"id"));
    if (!id || !*id || used(c,id)>=0) { free(id); return 1; }
    c->history[c->used++]=id;
    size_t fn=json_get(j,call,"function"),args=json_get(j,fn,"arguments");
    // Clients may retire tools between turns. History still needs a
    // valid function name and matching results, but grants no new calls.
    *pending=json_get(j,fn,"name");
    char *name=json_string(j,*pending);
    if (!identifier(name)) { free(name); return 1; }
    G4Function *tool=lookup(c,name);
    // Accept both the CLI's object and OpenAI's serialized JSON arguments.
    char *raw=json_is(j,args,'"') ? json_string(j,args) : canonical(j,args);
    Json a={0};
    char *data=guide_parse_args(&a,&raw,1) ? canonical(&a,1) : NULL;
    int bad=!data || !json_is(&a,1,'{') || (tool && !guide_accepts(tool->args,data));
    if (!bad) {
        mark(p,G4_CALL);
        put(p,"call:");
        put(p,name);
        value(p,&a,1);
        mark(p,G4_END_CALL);
    }
    free(name);
    json_free(&a);
    free(raw);
    free(data);
    return bad || p->bad;
}

static int history(Prompt *p,size_t msgs,size_t *current) {
    G4Chat *c=p->c;
    Json *j=&c->j;
    size_t msg=*current,calls=json_get(j,msg,"tool_calls");
    size_t pending[G4_TOOLS],results[G4_TOOLS]={0};
    int n=0,base=c->used;
    if (calls && !json_is(j,calls,'[')) return -1;
    for (size_t i=json_first(j,calls);i;i=json_next(j,calls,i)) {
        if (n==G4_TOOLS || previous_call(p,i,&pending[n])) return -1;
        n++;
    }
    for (int i=0;i<n;i++) {
        size_t item=json_next(j,msgs,*current);
        if (!item || !equal(j,json_get(j,item,"role"),"tool")) return -1;
        char *id=json_string(j,json_get(j,item,"tool_call_id"));
        int k=id ? used(c,id)-base : -1;
        free(id);
        if (k<0 || k>=n || results[k]) return -1;
        results[k]=item;
        *current=item;
    }
    // The template identifies responses by name. Preserve call order
    // when several calls to the same function finish out of order.
    for (int k=0;k<n;k++) {
        size_t item=results[k];
        mark(p,G4_RESPONSE);
        put(p,"response:");
        char *name=json_string(j,pending[k]);
        put(p,name);
        free(name);
        put(p,"{value:");
        char *result=message_text(j,json_get(j,item,"content"));
        quoted(p,result);
        free(result);
        put(p,"}");
        mark(p,G4_END_RESPONSE);
    }
    content(p,j,json_get(j,msg,"content"),n!=0);
    return n;
}

static int render(G4Chat *c,const G4Tokenizer *t,const char *body,int label,int *start) {
    Json raw;
    if (!json_parse(&raw,body)) return 1;
    c->body=canonical(&raw,1);
    json_free(&raw);
    Json *j=&c->j;
    if (!c->body || !json_parse(j,c->body) || functions(c)) return 1;
    if (!c->cap) c->cap=G4_DEFAULT;
    if (c->cap<1 || c->cap>G4_CONTEXT) return 1;
    c->ids=malloc(c->cap*sizeof(int));
    c->call=malloc(c->cap*sizeof(int));
    if (!c->ids || !c->call) return 1;
    c->tokenizer=t;
    Prompt p={.c=c};
    size_t msgs=json_get(j,1,"messages"),i=json_first(j,msgs);
    size_t answer=0;
    if (start) {
        answer=i;
        for (int k=0;k<label && answer;k++) answer=json_next(j,msgs,answer);
        if (!answer || !equal(j,json_get(j,answer,"role"),"assistant") || c->required) return 1;
    }
    size_t role=json_get(j,i,"role");
    int system=equal(j,role,"system") || equal(j,role,"developer");
    mark(&p,2);
    if (system || (c->count && !c->none)) {
        mark(&p,105);
        put(&p,"system\n");
        if (system) {
            content(&p,j,json_get(j,i,"content"),1);
            i=json_next(j,msgs,i);
        }
        for (int k=0;k<c->count && !c->none;k++)
            if (!c->named || c->named==c->tools+k) declaration(&p,c->tools+k);
        mark(&p,106);
        mark(&p,107);
    }
    enum { USER, MODEL, AFTER_TOOL };
    int next=USER;
    for (;i && i!=answer && !p.bad;i=json_next(j,msgs,i)) {
        role=json_get(j,i,"role");
        if (next==USER) {
            if (!equal(j,role,"user") || json_first(j,json_get(j,i,"tool_calls"))) return 1;
            mark(&p,105);
            put(&p,"user\n");
            content(&p,j,json_get(j,i,"content"),0);
            next=MODEL;
        } else {
            if (!equal(j,role,"assistant")) return 1;
            if (next==MODEL) { mark(&p,105); put(&p,"model\n"); }
            int n=history(&p,msgs,&i);
            if (n<0) return 1;
            if (n) { next=AFTER_TOOL; continue; }
            next=USER;
        }
        mark(&p,106);
        mark(&p,107);
    }
    if (next==USER || p.bad || i!=answer) return 1;
    if (next==MODEL) {
        mark(&p,105);
        put(&p,"model\n");
        mark(&p,100);
        put(&p,"thought\n");
        mark(&p,101);
    }
    mark(&p,-1);
    if (start) {
        // The prefix must match a fresh request exactly. Only the typed
        // tool_calls field can introduce function control tokens.
        *start=c->n;
        size_t calls=json_get(j,answer,"tool_calls"),call=json_first(j,calls);
        content(&p,j,json_get(j,answer,"content"),call!=0);
        if (call) {
            size_t name;
            if (c->none || json_next(j,calls,call) || previous_call(&p,call,&name)) return 1;
        }
        mark(&p,-1);
        return p.bad || c->n<=*start;
    }
    if (c->required) {
        int start=c->n;
        mark(&p,G4_CALL);
        if (c->named || c->count==1) {
            put(&p,"call:");
            put(&p,c->named ? c->named->name : c->tools[0].name);
            put(&p,"{");
            mark(&p,-1);
        }
        c->length=c->n-start;
        memcpy(c->call,c->ids+start,c->length*sizeof(int));
    }
    return p.bad || c->n>=c->cap;
}

int g4_chat_prompt(G4Chat *c,const G4Tokenizer *t,const char *body) {
    return render(c,t,body,0,NULL);
}

int g4_chat_example(G4Chat *c,const G4Tokenizer *t,const char *body,int label,int *start) {
    return !start || label<1 || render(c,t,body,label,start);
}

// Decode a span between control tokens. Preserve literal spaces and UTF-8,
// including strings split across arbitrary byte fallback tokens.
static char *span(G4Chat *c,int start,int end) {
    char *data=NULL;
    size_t size=0;
    FILE *f=open_memstream(&data,&size);
    if (!f) return NULL;
    int bad=0;
    for (int i=start;i<end;i++)
        if (c->call[i]<107 || g4_write(c->tokenizer,c->call[i],f)) { bad=1; break; }
    if (fclose(f) || bad || !data || strlen(data)!=size) { free(data); return NULL; }
    return data;
}

// Outside Gemma string delimiters only the object keys differ from JSON.
// The JSON parser checks nesting, numbers, literals and trailing input.
static int unquoted(FILE *out,const char *s) {
    while (*s) {
        size_t n=strspn(s,"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-");
        if (n) {
            const char *tail=s+n;
            tail+=strspn(tail," \t\r\n");
            if (*tail==':') fprintf(out,"\"%.*s\"",(int)n,s);
            else fwrite(s,1,n,out);
            s+=n;
        } else {
            if (*s=='"' || *s=='\\') return 1;
            fputc(*s++,out);
        }
    }
    return ferror(out);
}

static char *arguments(G4Chat *c,G4Function **selected) {
    char *data=NULL;
    size_t size=0;
    FILE *f=open_memstream(&data,&size);
    if (!f) return NULL;
    int bad=0,quoted=0;
    for (int i=1;i<=c->length && !bad;) {
        int start=i;
        while (i<c->length && c->call[i]!=G4_QUOTE) i++;
        char *s=span(c,start,i);
        if (!s) { bad=1; break; }
        if (start==1) {
            char *brace=strchr(s,'{');
            if (strncmp(s,"call:",5) || !brace || brace<s+5) bad=1;
            else {
                *brace=0;
                G4Function *tool=lookup(c,s+5);
                *brace='{';
                if (!tool || (c->named && c->named!=tool)) bad=1;
                else {
                    *selected=tool;
                    bad=unquoted(f,brace);
                }
            }
        } else if (quoted) json_quote(f,s);
        else bad=unquoted(f,s);
        free(s);
        if (i==c->length) break;
        quoted=!quoted;
        i++;
    }
    if (fclose(f) || bad || quoted || !data) { free(data); return NULL; }
    Json j;
    char *args=NULL;
    if (guide_parse_args(&j,&data,0)) {
        args=canonical(&j,1);
        json_free(&j);
    }
    free(data);
    if (!args || !*selected || !guide_accepts((*selected)->args,args)) {
        free(args);
        return NULL;
    }
    return args;
}

static char *serialize_call(G4Chat *c,int http,int stream) {
    G4Function *tool=NULL;
    char *args=arguments(c,&tool);
    if (!args) return NULL;
    char id[32];
    do { snprintf(id,sizeof(id),"call_%d",++c->serial); } while (used(c,id)>=0);
    char *data=NULL;
    size_t size=0;
    FILE *out=open_memstream(&data,&size);
    if (out) {
        fputc('{',out);
        if (stream) fprintf(out,"\"index\":%d,",c->calls);
        fprintf(out,"\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":",id);
        json_quote(out,tool->name);
        fputs(",\"arguments\":",out);
        if (http) json_quote(out,args);
        else fputs(args,out);
        fputs("}}",out);
        if (fclose(out)) { free(data); data=NULL; }
    }
    free(args);
    return data;
}

int g4_chat_token(G4Chat *c,int token,int http,int stream,char **call) {
    *call=NULL;
    // After a tool response the model supplies its own channel markers.
    // Keep channel contents out of both visible text and actionable calls.
    if (c->channel) {
        if (token==101) c->channel=0;
        return 1;
    }
    if (!c->length && token==100) { c->channel=1; return 1; }
    if (!c->length) {
        if (token>=107 && token<G4_VOCAB) return 0;
        if (token!=G4_CALL || c->none || !c->count || c->calls>=G4_TOOLS ||
            (!c->parallel && c->calls)) return -1;
    } else if (token==G4_END_CALL) {
        *call=serialize_call(c,http,stream);
        if (!*call) return -1;
        c->length=0;
        c->calls++;
        return 1;
    } else if (token!=G4_QUOTE && (token<107 || token>=G4_VOCAB)) return -1;
    if (c->length==c->cap) return -1;
    c->call[c->length++]=token;
    return 1;
}

int g4_chat_complete(const G4Chat *c) {
    return !c->channel && !c->length && (!c->required || c->calls);
}
