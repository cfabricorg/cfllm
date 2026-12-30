// One model per process. Keep only completed user/assistant pairs in memory.
#include "local.h"
#include "output.h"
#include "timing.h"
#include "models/fsession.h"
#include "models/diffusion.h"
#include "json.h"
#include <stdio.h>
#include <poll.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    char *user,*answer;
} Turn;

static void message(FILE *out,const char *role,const char *text) {
    fprintf(out,"{\"role\":\"%s\",\"content\":",role);
    json_quote(out,text);
    fputc('}',out);
}

// For completion models continue the prose across turns.
// All chat tokenizers take structured messages and insert their own controls.
static char *request(const Console *c,const char *system,Turn *history,int count,const char *user) {
    char *body=NULL,*story=NULL;
    size_t size;
    FILE *f=open_memstream(&body,&size);
    if (!f) return NULL;
    fprintf(f,"{\"model\":\"%s\",\"max_tokens\":%d,",local_name(c->model),c->limit);
    int bad=0;
    if (c->story || (c->diffusion && c->diffusion->tiny)) {
        size_t length;
        FILE *s=open_memstream(&story,&length);
        if (!s) { fclose(f); free(body); return NULL; }
        if (*system) fprintf(s,"%s\n",system);
        for (int i=0;i<count;i++) fprintf(s,"%s%s\n",history[i].user,history[i].answer);
        fputs(user,s);
        bad=ferror(s);
        if (fclose(s)) bad=1;
        fputs("\"prompt\":",f);
        if (!bad) json_quote(f,story);
        free(story);
    } else {
        fputs("\"messages\":[",f);
        if (*system) {
            message(f,"system",system);
            fputc(',',f);
        }
        for (int i=0;i<count;i++) {
            message(f,"user",history[i].user);
            fputc(',',f);
            message(f,"assistant",history[i].answer);
            fputc(',',f);
        }
        message(f,"user",user);
        fputc(']',f);
    }
    fputc('}',f);
    bad|=ferror(f);
    if (fclose(f) || bad) { free(body); return NULL; }
    return body;
}

static char *respond(const Console *c,char *body) {
    char *answer=NULL;
    if (c->diffusion) diff_reply(-1,c->diffusion,body,!c->diffusion->tiny,&answer);
    else if (c->metal) {
        int rc=c->metal(body,c->limit,&answer);
        if (rc && rc!=422) fprintf(stderr,rc==400 ? "Invalid GPT-OSS chat or context exceeded\n" : "Metal decode failed\n");
    } else if (c->flash) flash_reply(-1,c->flash,body,1,c->thinking,&c->sampling,&answer);
    else if (c->model==LOCAL_INK) ink_reply(-1,body,1,c->context,&c->sampling,&answer);
    else local_reply(-1,c->story,body,!c->story,&c->sampling,c->model,&answer);
    return answer;
}

static void clear(Turn *history,int count) {
    for (int i=0;i<count;i++) {
        free(history[i].user);
        free(history[i].answer);
    }
}

static void write_timings(FILE *out,const BenchStats *s,double elapsed) {
    const GenerationTiming *t=&s->timing;
    const char *draft=s->mtp ? "mtp" : s->dflash ? "dflash2" : s->proposed ? "other" : "none";
    fprintf(out,",\"timings\":{\"prompt_n\":%d,\"cached_n\":%d,\"generated\":%d,"
            "\"predicted_n\":%d,\"prompt_ms\":%.6f,\"predicted_ms\":%.6f,"
            "\"predicted_per_second\":%.6f,\"wall_ms\":%.6f,"
            "\"draft\":\"%s\",\"proposed\":%d,\"accepted\":%d}",
            t->prompt_n,s->cached,s->generated,t->predicted_n,t->prompt_ms,t->predicted_ms,
            t->predicted_per_second,elapsed*1000,draft,s->proposed,s->accepted);
}

int console_chat(const Console *c) {
    int tty=c->interactive && isatty(0);
    int count=0,capacity=0,rc=0;
    Turn *history=NULL;
    char *line=NULL,*system=strdup(c->system ? c->system : "");
    size_t size=0;
    const char *initial=c->initial;
    if (!system) return 1;
    FILE *out=NULL;
    if (cli_json && c->interactive) {
        // Decoders also stream partial pieces to stdout. Only publish
        // complete turns to the original descriptor in JSON mode.
        out=fdopen(dup(1),"w");
        if (!out || !freopen("/dev/null","w",stdout)) { free(system); return 1; }
    }
    if (tty) fprintf(stderr,"Type /help for commands or /bye to exit.\n");
    for (;;) {
        const char *user=initial;
        initial=NULL;
        if (!user) {
            if (!c->interactive) break;
            if (tty) { fputs(">>> ",stderr); fflush(stderr); }
            if (tty && c->prepare_next) {
                struct pollfd input={0,POLLIN,0};
                while (count && poll(&input,1,0)==0 && c->prepare_next()) {}
                while (c->keep_warm && c->keep_warm(c->idle) && poll(&input,1,500)==0) {}
            }
            long n=getline(&line,&size,stdin);
            if (n<0) {
                if (tty) fputc('\n',stderr);
                if (!feof(stdin)) { perror("Reading chat input"); rc=1; }
                break;
            }
            if (memchr(line,0,n)) { fprintf(stderr,"NUL in chat input\n"); rc=1; break; }
            while (n && (line[n-1]=='\n' || line[n-1]=='\r')) line[--n]=0;
            if (!line[strspn(line," \t")]) continue;
            if (!strcmp(line,"/bye") || !strcmp(line,"/exit") || !strcmp(line,"/quit")) break;
            if (!strcmp(line,"/help")) {
                fputs("/clear        Start over with the same system prompt\n"
                      "/system TEXT  Change the system prompt and start over\n"
                      "/system       Remove the system prompt and start over\n"
                      "/bye          Exit (or press Ctrl-D)\n",stderr);
                continue;
            }
            int change=!strcmp(line,"/system") || !strncmp(line,"/system ",8);
            if (change || !strcmp(line,"/clear")) {
                if (change) {
                    free(system);
                    system=strdup(line[7] ? line+8 : "");
                    if (!system) { rc=1; break; }
                }
                clear(history,count);
                if (c->diffusion && c->diffusion->history) c->diffusion->history->valid=0;
                count=0;
                if (tty) fputs("Started a new conversation.\n",stderr);
                continue;
            }
            user=line;
        }
        char *body=request(c,system,history,count,user);
        if (!body) { rc=1; break; }
        if (bench_stats) memset(bench_stats,0,sizeof(*bench_stats));
        double start=bench_stats ? seconds() : 0;
        char *answer=respond(c,body);
        double elapsed=bench_stats ? seconds()-start : 0;
        free(body);
        if (!answer) {
            if (!c->metal) fprintf(stderr,tty ? "Turn failed. Try a shorter prompt or /clear to reset the conversation.\n" :
                                "Generation failed.\n");
            if (!tty || ferror(stdout)) { rc=1; break; }
            continue;
        }
        if (out) {
            fputs("{\"role\":\"assistant\",\"content\":",out);
            quote_output(out,answer,strlen(answer));
            if (bench_stats) write_timings(out,bench_stats,elapsed);
            fputs("}\n",out);
            if (fflush(out) || ferror(out)) { free(answer); rc=1; break; }
        }
        if (!c->interactive) { free(answer); break; }
        if (count==capacity) {
            capacity=capacity ? 2*capacity : 8;
            Turn *p=realloc(history,capacity*sizeof(Turn));
            if (!p) { free(answer); rc=1; break; }
            history=p;
        }
        history[count]=(Turn){strdup(user),answer};
        if (!history[count++].user) { rc=1; break; }
    }
    clear(history,count);
    if (out) fclose(out);
    free(history);
    free(system);
    free(line);
    return rc;
}
