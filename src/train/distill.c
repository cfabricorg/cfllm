// Sequence-level distillation. Keep teacher token IDs and reasoning out of
// the student dataset. The student's own chat template and tokenizer run later.
#include "chat.h"
#include "reader.h"
#include "../providers.h"
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
extern int link(const char *,const char *);

static int equal(Json *j,size_t obj,const char *key,const char *value) {
    char *text=json_string(j,json_get(j,obj,key));
    int same=text && !strcmp(text,value);
    free(text);
    return same;
}

// Do not accept conflicting roles, finish reasons or tool arguments. The
// canonical writer also checks escaped duplicate keys in nested objects.
static int ambiguous(Json *j) {
    char *data=NULL;
    size_t size;
    FILE *f=open_memstream(&data,&size);
    if (!f) return 1;
    int bad=!json_sorted(f,j,1);
    if (fclose(f)) bad=1;
    free(data);
    return bad;
}

// Copy only fields that the student's chat renderer will see. Never promote
// client-provided assistant history into training labels.
static int prompt(FILE *out,TrainChat *c,int close_array) {
    fputs("{\"messages\":[",out);
    for (int i=0;i<c->count;i++) {
        if (i) fputc(',',out);
        fprintf(out,"{\"role\":\"%s\",\"content\":",c->items[i].role==TrainSystem ? "system" : "user");
        json_quote(out,c->items[i].content);
        fputc('}',out);
    }
    if (close_array) fputc(']',out);
    return ferror(out);
}

static int tools(FILE *out,TrainChat *c) {
    if (!c->tool) return 0;
    fputs(",\"tools\":[",out);
    // The input has passed ambiguous(). Preserve declaration order in
    // both the teacher request and the student's tokenized prompt.
    json_raw(out,&c->j,c->tool);
    fputc(']',out);
    return ferror(out);
}

static char *request(TrainChat *c,const char *model,int limit) {
    char *body=NULL;
    size_t bytes;
    FILE *f=open_memstream(&body,&bytes);
    if (!f) return NULL;
    int bad=prompt(f,c,1) || tools(f,c);
    fprintf(f,",\"temperature\":0,\"stream\":false,\"max_tokens\":%d,\"model\":",limit);
    json_quote(f,model);
    fputc('}',f);
    if (fclose(f) || bad) { free(body); return NULL; }
    return body;
}

// Chat completions normally encode function arguments as a JSON string.
// Both native student trainers consume an object and validate the schema.
static int function_call(FILE *out,Json *j,size_t call) {
    size_t fn=json_get(j,call,"function"),args=json_get(j,fn,"arguments");
    if (!equal(j,call,"type","function")) return 1;
    fputs(",\"tool_calls\":[{\"id\":",out);
    json_raw(out,j,json_get(j,call,"id"));
    fputs(",\"type\":\"function\",\"function\":{\"name\":",out);
    json_raw(out,j,json_get(j,fn,"name"));
    fputs(",\"arguments\":",out);
    int bad;
    if (json_is(j,args,'"')) {
        Json obj={0};
        char *data=json_string(j,args);
        bad=!data || !json_parse(&obj,data) || !json_is(&obj,1,'{') || !json_sorted(out,&obj,1);
        json_free(&obj);
        free(data);
    } else bad=!json_is(j,args,'{') || !json_sorted(out,j,args);
    fputs("}}]",out);
    return bad || ferror(out);
}

static int answer(FILE *f,Json *j) {
    size_t choices=json_get(j,1,"choices"),choice=json_first(j,choices);
    if (!choice || json_next(j,choices,choice) || json_get(j,1,"error") || ambiguous(j)) return 1;
    size_t msg=json_get(j,choice,"message"),text=json_get(j,msg,"content");
    size_t calls=json_get(j,msg,"tool_calls"),call=json_first(j,calls);
    size_t old=json_get(j,msg,"function_call");
    if (!equal(j,msg,"role","assistant") || (old && !json_is(j,old,'n')) ||
        (calls && !json_is(j,calls,'[') && !json_is(j,calls,'n')) || (call && json_next(j,calls,call)) ||
        !equal(j,choice,"finish_reason",call ? "tool_calls" : "stop")) return 1;
    size_t refusal=json_get(j,msg,"refusal");
    if (refusal && !json_is(j,refusal,'n')) return 1;
    fputs(",{\"role\":\"assistant\",\"content\":",f);
    if (call && (!text || json_is(j,text,'n'))) fputs("\"\"",f);
    else if (json_is(j,text,'"')) json_raw(f,j,text);
    else return 1;
    if (call && function_call(f,j,call)) return 1;
    fputs("}]",f);
    return ferror(f);
}

// Serializers may sort an object's keys. Align the supervised label
// with the declaration the student sees. The input row and arguments
// have already been checked and nested values remain byte-for-byte intact.
static int emit_label(FILE *out,TrainChat *c,const char *row) {
    Json *j=&c->j;
    size_t fn=c->items[c->count-1].fn;
    size_t args=json_get(j,fn,"arguments");
    size_t tool=json_get(j,c->tool,"function");
    size_t props=json_get(j,json_get(j,tool,"parameters"),"properties");
    size_t fields[TrainFields];
    int n=train_argument_order(j,args,props,fields);
    if (n<0) return 1;
    if (n) {
        size_t first=j->tokens[args].start+1;
        if (fwrite(row,1,first,out)!=first) return 1;
        for (int i=0;i<n;i++) {
            if (i) fputc(',',out);
            json_raw(out,j,fields[i]-1);
            fputc(':',out);
            json_raw(out,j,fields[i]);
        }
        row+=j->tokens[args].end-1;
    }
    return fprintf(out,"%s\n",row)<0 || ferror(out);
}

static int example(FILE *out,TrainChat *c,const char *reply) {
    Json j;
    if (!json_parse(&j,reply)) return 1;
    char *row=NULL;
    size_t bytes;
    FILE *f=open_memstream(&row,&bytes);
    int bad=!f || prompt(f,c,0) || answer(f,&j) ||
            tools(f,c) || fputs(",\"stop_at_eos\":true}",f)<0;
    json_free(&j);
    if (f && fclose(f)) bad=1;
    TrainChat check={0};
    bad=bad || !row || bytes>=65536 || train_chat(&check,row) || emit_label(out,&check,row);
    train_chat_free(&check);
    free(row);
    return bad;
}

static int collect(FILE *in,FILE *out,const char *model,int port,int limit,long *rows) {
    char line[65536];
    long number=0;
    int rc;
    while ((rc=training_line(in,line,sizeof(line),&number))>0) {
        TrainChat c={0};
        int bad=chat_prompt(&c,line) || c.turns || ambiguous(&c.j);
        char *body=bad ? NULL : request(&c,model,limit);
        char *reply=body ? provider_completion(port,body) : NULL;
        bad=!reply || example(out,&c,reply);
        if (bad) fprintf(stderr,"Line %ld: %s\n",number,!body ?
            "expected one user prompt, optional system message and at most one function" :
            "need one complete assistant reply or valid tool call (check -n and the teacher)");
        free(reply);
        free(body);
        train_chat_free(&c);
        if (bad) return 1;
        (*rows)++;
    }
    if (rc<0) fprintf(stderr,"Invalid or oversized prompt at line %ld\n",number);
    else if (!*rows) fprintf(stderr,"No prompts to distill\n");
    return rc<0 || !*rows;
}

int distill_chat(int argc,char **argv) {
    int port=0,limit=0;
    if (argc<5 || !*argv[2] || !*argv[4] || !strcmp(argv[4],"-")) goto usage;
    for (int i=5;i<argc;i+=2) {
        int *dest=!strcmp(argv[i],"-p") ? &port : !strcmp(argv[i],"-n") ? &limit : NULL;
        const char *s=argv[i+1];
        if (!dest || *dest || !s || !*s || strlen(s)>6 || strspn(s,"0123456789")!=strlen(s) ||
            !(*dest=atoi(s)) || port>65535 || limit>262144) goto usage;
    }
    if (providers_init()) { fprintf(stderr,"Cannot initialize libcurl for teacher requests\n"); return 1; }
    FILE *in=!strcmp(argv[3],"-") ? stdin : fopen(argv[3],"rb");
    if (!in) { perror(argv[3]); return 1; }
    // No partial batches or replacements. Publish only validated private data.
    const char *path=argv[4];
    char tmp[4096];
    struct stat st;
    int n=snprintf(tmp,sizeof(tmp),"%s.XXXXXX",path);
    if (!lstat(path,&st) || errno!=ENOENT || n<0 || (size_t)n>=sizeof(tmp)) {
        fprintf(stderr,"Choose a new file for the teacher replies\n");
        if (in!=stdin) fclose(in);
        return 1;
    }
    int fd=mkstemp(tmp);
    FILE *out=fd<0 ? NULL : fdopen(fd,"wb");
    long rows=0;
    int bad=!out || collect(in,out,argv[2],port ? port : 8181,limit ? limit : 256,&rows);
    if (in!=stdin) fclose(in);
    if (!out) {
        perror(path);
        if (fd>=0) close(fd);
    } else if (fclose(out)) { perror(path); bad=1; }
    if (!bad && link(tmp,path)) { perror(path); bad=1; }
    if (fd>=0) unlink(tmp);
    if (!bad) printf("{\"rows\":%ld}\n",rows);
    return bad;
usage:
    fprintf(stderr,"Usage: cfllm distill MODEL PROMPTS.jsonl NEW.jsonl [-p PORT] [-n COUNT]\n");
    return 1;
}
