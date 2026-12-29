// Sequence-level distillation. Keep teacher token IDs and reasoning out of
// the student dataset. The student's own chat template and tokenizer run later.
#include "../cli.h"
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

// Additional repository instructions go only to the teacher. Preserve
// the original shorter system and user messages in the student data.
static int prompt(FILE *out,TrainChat *c,int teacher,const char *extra) {
    const char *system=c->items[0].role==TrainSystem ? c->items[0].content : NULL;
    char *joined=NULL;
    if (system && extra) {
        size_t bytes=strlen(system)+strlen(extra)+3;
        joined=malloc(bytes);
        if (!joined) return 1;
        snprintf(joined,bytes,"%s\n\n%s",system,extra);
    }
    fputs("{\"messages\":[",out);
    if (system || extra) {
        fputs("{\"role\":\"system\",\"content\":",out);
        json_quote(out,joined ? joined : system ? system : extra);
        fputs("},",out);
    }
    free(joined);
    fputs("{\"role\":\"user\",\"content\":",out);
    json_quote(out,c->items[c->count-1].content);
    fputc('}',out);
    if (teacher) fputc(']',out);
    return ferror(out);
}

static int tools(FILE *out,TrainChat *c) {
    if (!c->tools) return 0;
    fputs(",\"tools\":",out);
    // The input has passed ambiguous(). Preserve declaration order in
    // both the teacher request and the student's tokenized prompt.
    json_raw(out,&c->j,c->tools);
    return ferror(out);
}

static char *request(TrainChat *c,const char *model,int limit,const char *extra) {
    char *body=NULL;
    size_t bytes;
    FILE *f=open_memstream(&body,&bytes);
    if (!f) return NULL;
    int bad=prompt(f,c,1,extra) || tools(f,c);
    fprintf(f,",\"temperature\":0,\"stream\":false,\"max_tokens\":%d,\"model\":",limit);
    json_quote(f,model);
    fputc('}',f);
    if (fclose(f) || bad) { free(body); return NULL; }
    return body;
}

static int function_call(FILE *out,Json *j,size_t call) {
    size_t fn=json_get(j,call,"function"),args=json_get(j,fn,"arguments");
    if (!equal(j,call,"type","function")) return 1;
    fputs(",\"tool_calls\":[{\"id\":",out);
    json_raw(out,j,json_get(j,call,"id"));
    fputs(",\"type\":\"function\",\"function\":{\"name\":",out);
    json_raw(out,j,json_get(j,fn,"name"));
    fputs(",\"arguments\":",out);
    int bad=provider_arguments(out,j,args);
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
    const TrainMessage *m=c->items+c->count-1;
    size_t args=json_get(j,m->fn,"arguments");
    size_t props=m->definition ? m->definition->props : 0;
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
    int bad=!f || prompt(f,c,0,NULL) || answer(f,&j) ||
            tools(f,c) || fputs(",\"stop_at_eos\":true}",f)<0;
    json_free(&j);
    if (f && fclose(f)) bad=1;
    TrainChat check={0};
    bad=bad || !row || bytes>=65536 || train_chat(&check,row) || emit_label(out,&check,row);
    train_chat_free(&check);
    free(row);
    return bad;
}

static int collect(FILE *in,FILE *out,const char *model,int port,int limit,long *rows,const char *extra) {
    char line[65536];
    long number=0;
    int rc;
    while ((rc=training_line(in,line,sizeof(line),&number))>0) {
        TrainChat c={0};
        int bad=chat_prompt(&c,line) || c.turns || ambiguous(&c.j);
        char *body=bad ? NULL : request(&c,model,limit,extra);
        char *reply=body ? provider_local(port,body,0) : NULL;
        bad=!reply || example(out,&c,reply);
        if (bad) fprintf(stderr,"Line %ld: %s\n",number,!body ?
            "expected one user prompt, optional system message and distinct function names" :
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

static int instructions(const char *path,char *text,size_t cap) {
    FILE *f=fopen(path,"rb");
    if (!f) { perror(path); return 1; }
    size_t n=fread(text,1,cap,f);
    int bad=ferror(f) || n==cap || memchr(text,0,n)!=NULL;
    if (fclose(f) || bad) return 1;
    while (n && (text[n-1]=='\n' || text[n-1]=='\r')) n--;
    text[n]=0;
    return strspn(text," \t\n\r")==n;
}

int distill_chat(int argc,char **argv) {
    const char *context=NULL;
    char text[65536];
    int port=0,limit=0;
    if (argc<5 || !*argv[2] || !*argv[4] || !strcmp(argv[4],"-")) goto usage;
    for (int i=5;i<argc;i+=2) {
        if (!strcmp(argv[i],"--teacher-system")) {
            if (context || !argv[i+1] || !*argv[i+1] || !strcmp(argv[i+1],"-")) goto usage;
            context=argv[i+1];
            continue;
        }
        int *dest=!strcmp(argv[i],"-p") ? &port : !strcmp(argv[i],"-n") ? &limit : NULL;
        const char *s=argv[i+1];
        if (!dest || *dest || !s || !*s || strlen(s)>6 || strspn(s,"0123456789")!=strlen(s) ||
            !(*dest=atoi(s)) || port>65535 || limit>262144) goto usage;
    }
    if (context && instructions(context,text,sizeof(text))) {
        fprintf(stderr,"Expected a nonempty teacher system text file of at most 65535 bytes\n");
        return 1;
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
    int bad=!out || collect(in,out,argv[2],port ? port : 8181,limit ? limit : 256,&rows,context ? text : NULL);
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
    return cli_usage("distill");
}
