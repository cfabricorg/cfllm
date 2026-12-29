// One sequential function call per turn. Both renderers consume this parser.
#include "chat.h"
#include "reader.h"
#include <stdlib.h>
#include <string.h>

static int equal(Json *j,size_t token,const char *value) {
    char *s=json_string(j,token);
    int ok=s && !strcmp(s,value);
    free(s);
    return ok;
}

static int blank(const char *s) {
    return !s || !s[strspn(s," \t\r\n")];
}

static int single(Json *j,size_t obj,const char *key,size_t *first) {
    size_t array=json_get(j,obj,key);
    *first=json_first(j,array);
    return (array && !json_is(j,array,'[')) || (*first && json_next(j,array,*first));
}

// Do not drop undeclared fields or repeat a value from a duplicate
// property. Large calls and partial matches retain their original order.
int train_argument_order(Json *j,size_t args,size_t props,size_t *fields) {
    if (!json_is(j,args,'{')) return 0;
    if (!json_is(j,props,'{')) return 0;
    size_t count=0,n=0;
    for (size_t i=args+1;i<j->tokens[args].next;i=j->tokens[i+1].next) count++;
    if (count<2 || count>TrainFields) return 0;
    for (size_t i=props+1;i<j->tokens[props].next;i=j->tokens[i+1].next) {
        char *key=json_string(j,i);
        if (!key) return -1;
        size_t value=json_get(j,args,key);
        free(key);
        if (!value) continue;
        for (size_t k=0;k<n;k++) if (fields[k]==value) return 0;
        fields[n++]=value;
    }
    return n==count ? (int)n : 0;
}

static int arguments(Json *j,size_t tool,size_t args) {
    if (!json_is(j,args,'{')) return 1;
    size_t schema=json_get(j,json_get(j,tool,"function"),"parameters");
    size_t required=json_get(j,schema,"required"),props=json_get(j,schema,"properties");
    if (required && !json_is(j,required,'[')) return 1;
    for (size_t i=json_first(j,required);i;i=json_next(j,required,i)) {
        char *key=json_string(j,i);
        if (!key) return 1;
        size_t value=json_get(j,args,key), prop=json_get(j,props,key);
        free(key);
        if (!value) return 1;
        if (equal(j,json_get(j,prop,"type"),"string")) {
            char *text=json_string(j,value);
            int bad=blank(text);
            free(text);
            if (bad) return 1;
        }
    }
    return 0;
}

void train_chat_free(TrainChat *c) {
    for (int i=0;i<c->count;i++) {
        free(c->items[i].content);
        free(c->items[i].id);
    }
    free(c->items);
    for (int i=0;i<c->nfunctions;i++) free(c->functions[i].name);
    free(c->functions);
    json_free(&c->j);
}

const TrainFunction *train_function(const TrainChat *c,const char *name) {
    if (!name) return NULL;
    for (int i=0;i<c->nfunctions;i++)
        if (!strcmp(c->functions[i].name,name)) return c->functions+i;
    return NULL;
}

// Keep the declaration order used by the live chat template. Validate
// each call against its own schema, including calls later in a trace.
static int declarations(TrainChat *c) {
    Json *j=&c->j;
    size_t tools=json_get(j,1,"tools");
    if (tools && !json_is(j,tools,'[')) return 1;
    int count=0;
    for (size_t i=json_first(j,tools);i;i=json_next(j,tools,i)) count++;
    if (!count) return 0;
    c->tools=tools;
    c->functions=calloc(count,sizeof(TrainFunction));
    if (!c->functions) return 1;
    for (size_t i=json_first(j,tools);i;i=json_next(j,tools,i)) {
        size_t fn=json_get(j,i,"function");
        char *name=json_string(j,json_get(j,fn,"name"));
        if (blank(name) || !equal(j,json_get(j,i,"type"),"function") || train_function(c,name)) {
            free(name);
            return 1;
        }
        size_t props=json_get(j,json_get(j,fn,"parameters"),"properties");
        c->functions[c->nfunctions++]=(TrainFunction){name,i,props};
    }
    return 0;
}

static int parse_chat(TrainChat *c,const char *line,int prompt) {
    Json *j=&c->j;
    if (!json_parse(j,line) || declarations(c)) return 1;
    size_t stop=json_get(j,1,"stop_at_eos");
    if (stop && !json_is(j,stop,'t') && !json_is(j,stop,'f')) return 1;
    size_t msgs=json_get(j,1,"messages");
    int n=0;
    for (size_t i=json_first(j,msgs);i;i=json_next(j,msgs,i)) n++;
    if (!n || !(c->items=calloc(n,sizeof(TrainMessage)))) return 1;
    int next=TrainUser;
    for (size_t i=json_first(j,msgs);i;i=json_next(j,msgs,i)) {
        TrainMessage *m=c->items+c->count++;
        size_t role=json_get(j,i,"role"),id=json_get(j,i,"tool_call_id"),call=0;
        m->index=i;
        m->content=json_string(j,json_get(j,i,"content"));
        if (!m->content || single(j,i,"tool_calls",&call) || json_get(j,i,"reasoning_content")) return 1;
        m->role=c->count==1 && equal(j,role,"system") ? TrainSystem : next;
        const char *roles[]={"system","user","assistant","tool"};
        if (!equal(j,role,roles[m->role]) || (!call && blank(m->content))) return 1;
        if (call && m->role!=TrainAssistant) return 1;
        if (m->role!=TrainTool && id && !equal(j,id,"")) return 1;
        if (m->role==TrainSystem) continue;
        if (m->role==TrainTool) {
            if (!equal(j,id,m[-1].id)) return 1;
            c->results++;
        }
        if (m->role!=TrainAssistant) {
            next=TrainAssistant;
            continue;
        }
        c->turns++;
        next=TrainUser;
        if (!call) continue;
        m->fn=json_get(j,call,"function");
        m->id=json_string(j,json_get(j,call,"id"));
        char *name=json_string(j,json_get(j,m->fn,"name"));
        m->definition=train_function(c,name);
        free(name);
        if (blank(m->id) || !m->definition || !equal(j,json_get(j,call,"type"),"function") ||
            arguments(j,m->definition->declaration,json_get(j,m->fn,"arguments"))) return 1;
        for (int k=0;k<c->count-1;k++)
            if (c->items[k].id && !strcmp(m->id,c->items[k].id)) return 1;
        c->calls++;
        next=TrainTool;
    }
    if (prompt) return next!=TrainAssistant;
    // A standalone tool-selection label has no observation.
    return !c->turns || next==TrainAssistant || (next==TrainTool && c->turns!=1);
}

// Read all rows before startup succeeds. A malformed record must not
// silently leave a worker using a partial set of reviewed examples.
int train_examples(const char *path,TrainExample emit,void *ctx) {
    FILE *f=fopen(path,"rb");
    if (!f) { perror(path); return 1; }
    long number=0;
    char line[65536];
    int bad=0,any=0;
    while (!bad) {
        int rc=training_line(f,line,sizeof(line),&number);
        if (!rc) break;
        if (rc<0) { bad=1; break; }
        TrainChat row={0};
        bad=train_chat(&row,line);
        for (int i=0;!bad && i<row.count;i++) {
            if (row.items[i].role!=TrainAssistant) continue;
            bad=emit(ctx,&row,i);
            any=1;
        }
        train_chat_free(&row);
    }
    if (fclose(f) || !any) bad=1;
    if (bad) fprintf(stderr,"Cannot import draft examples from %s at line %ld\n",path,number);
    return bad;
}

int train_chat(TrainChat *c,const char *line) { return parse_chat(c,line,0); }
int chat_prompt(TrainChat *c,const char *line) { return parse_chat(c,line,1); }

static int field(Json *j,size_t obj,const char *key,const char *fallback) {
    size_t v=json_get(j,obj,key);
    if (!v) return fputs(fallback,stdout)<0;
    return !json_sorted(stdout,j,v);
}

static int write_chat(TrainChat *c) {
    Json *j=&c->j;
    fputs("{\"messages\":[",stdout);
    for (int k=0;k<c->count;k++) {
        size_t i=c->items[k].index;
        if (k) putchar(',');
        fputs("{\"content\":",stdout);
        json_quote(stdout,c->items[k].content);
        fputs(",\"name\":",stdout);
        if (field(j,i,"name","\"\"")) return 1;
        fputs(",\"role\":",stdout);
        json_raw(stdout,j,json_get(j,i,"role"));
        fputs(",\"tool_call_id\":",stdout);
        if (field(j,i,"tool_call_id","\"\"")) return 1;
        fputs(",\"tool_calls\":",stdout);
        if (field(j,i,"tool_calls","[]")) return 1;
        putchar('}');
    }
    fputs("],\"tools\":",stdout);
    if (field(j,1,"tools","[]")) return 1;
    if (json_is(j,json_get(j,1,"stop_at_eos"),'t')) fputs(",\"stop_at_eos\":true",stdout);
    puts("}");
    return ferror(stdout);
}

int merge_training(int argc,char **argv) {
    long rows=0,turns=0,calls=0,results=0;
    if (argc<3) { fprintf(stderr,"cfllm merge INPUT.jsonl ...\n"); return 1; }
    for (int i=2;i<argc;i++) {
        FILE *f=!strcmp(argv[i],"-") ? stdin : fopen(argv[i],"rb");
        if (!f) { perror(argv[i]); return 1; }
        long number=0;
        char line[65536];
        int rc;
        while ((rc=training_line(f,line,sizeof(line),&number))>0) {
            TrainChat c={0};
            int bad=train_chat(&c,line) || write_chat(&c);
            rows++;
            turns+=c.turns;
            calls+=c.calls;
            results+=c.results;
            train_chat_free(&c);
            if (bad) { rc=-1; break; }
        }
        if (f!=stdin) fclose(f);
        if (rc<0) { fprintf(stderr,"%s:%ld: cannot merge training row\n",argv[i],number); return 1; }
    }
    if (!rows || fflush(stdout) || ferror(stdout)) return 1;
    fprintf(stderr,"{\"rows\":%ld,\"turns\":%ld,\"calls\":%ld,\"results\":%ld}\n",rows,turns,calls,results);
    return 0;
}
