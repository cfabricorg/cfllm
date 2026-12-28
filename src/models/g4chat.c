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
    char text[8193];
    size_t len;
    int bad;
} Prompt;

static void put(Prompt *p,const char *s) {
    if (!s || strlen(s)>=sizeof(p->text)-p->len) { p->bad=1; return; }
    size_t n=strlen(s);
    memcpy(p->text+p->len,s,n);
    p->len+=n;
}

static void mark(Prompt *p,int token) {
    G4Chat *c=p->c;
    if (p->bad) return;
    if (p->len) {
        int n=g4_text(c->tokenizer,p->text,p->len,c->ids+c->n,G4_CONTEXT-c->n);
        if (n<0) { p->bad=1; return; }
        c->n+=n;
        p->len=0;
    }
    if (token<0) return;
    if (c->n>=G4_CONTEXT) { p->bad=1; return; }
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

static void content(Prompt *p,Json *j,size_t i,int optional) {
    if (optional && (!i || json_is(j,i,'n'))) return;
    char *text=json_string(j,i);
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

static int previous_call(Prompt *p,size_t call,G4Function **pending) {
    G4Chat *c=p->c;
    Json *j=&c->j;
    if (c->used==G4_HISTORY || !equal(j,json_get(j,call,"type"),"function")) return 1;
    char *id=json_string(j,json_get(j,call,"id"));
    if (!id || !*id || used(c,id)>=0) { free(id); return 1; }
    c->history[c->used++]=id;
    size_t fn=json_get(j,call,"function"),args=json_get(j,fn,"arguments");
    char *name=json_string(j,json_get(j,fn,"name"));
    G4Function *tool=lookup(c,name);
    free(name);
    if (!tool) return 1;
    *pending=tool;
    // Accept both the CLI's object and OpenAI's serialized JSON arguments.
    char *raw=json_is(j,args,'"') ? json_string(j,args) : canonical(j,args);
    Json a={0};
    char *data=raw && json_parse(&a,raw) ? canonical(&a,1) : NULL;
    int bad=!guide_accepts(tool->args,data);
    if (!bad) {
        mark(p,G4_CALL);
        put(p,"call:");
        put(p,tool->name);
        value(p,&a,1);
        mark(p,G4_END_CALL);
    }
    json_free(&a);
    free(raw);
    free(data);
    return bad || p->bad;
}

static int history(Prompt *p,size_t msgs,size_t *current) {
    G4Chat *c=p->c;
    Json *j=&c->j;
    size_t msg=*current,calls=json_get(j,msg,"tool_calls");
    G4Function *pending[G4_TOOLS];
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
        if (k<0 || k>=n || !pending[k]) return -1;
        mark(p,G4_RESPONSE);
        put(p,"response:");
        put(p,pending[k]->name);
        put(p,"{value:");
        string_field(p,j,json_get(j,item,"content"),0);
        put(p,"}");
        mark(p,G4_END_RESPONSE);
        pending[k]=NULL;
        *current=item;
    }
    content(p,j,json_get(j,msg,"content"),n!=0);
    return n;
}

int g4_chat_prompt(G4Chat *c,const G4Tokenizer *t,const char *body) {
    Json raw;
    if (!json_parse(&raw,body)) return 1;
    c->body=canonical(&raw,1);
    json_free(&raw);
    Json *j=&c->j;
    if (!c->body || !json_parse(j,c->body) || functions(c)) return 1;
    c->tokenizer=t;
    Prompt p={.c=c};
    size_t msgs=json_get(j,1,"messages"),i=json_first(j,msgs);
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
    for (;i && !p.bad;i=json_next(j,msgs,i)) {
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
    if (next==USER || p.bad) return 1;
    if (next==MODEL) {
        mark(&p,105);
        put(&p,"model\n");
        mark(&p,100);
        put(&p,"thought\n");
        mark(&p,101);
    }
    mark(&p,-1);
    if (c->required) {
        int start=c->n;
        mark(&p,G4_CALL);
        if (c->named || c->count==1) {
            put(&p,"call:");
            put(&p,c->named ? c->named->name : c->tools[0].name);
            put(&p,"{");
            mark(&p,-1);
        }
        c->forced=c->n-start;
    }
    return p.bad || c->n>=G4_CONTEXT;
}
