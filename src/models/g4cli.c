// One assistant object per request. A caller can append it and any tool
// results to the next full history without restarting the decoder.
#include "g4chat.h"
#include "g4profile.h"
#include "../timing.h"
#include "../train/reader.h"
#include <stdlib.h>
#include <string.h>

static int answer(const char *body,int limit) {
    G4Chat c={0};
    char *text=NULL,*calls[G4_TOOLS]={0};
    size_t bytes=0;
    int bad=1,stop=0,n=0;
    double start=seconds();
    int prompt=g4_begin_chat(&c,body,limit);
    if (prompt<1) {
        fprintf(stderr,prompt==-2 ? "Gemma 4 evaluation failed\n" :
                "Invalid Gemma 4 chat, function schema or context limit exceeded\n");
        goto done;
    }
    FILE *f=open_memstream(&text,&bytes);
    if (!f) goto done;
    while (n<limit) {
        int token=g4_next_id();
        if (token<=0) { stop=token==0; break; }
        n++;
        char *call=NULL;
        int kind=g4_chat_token(&c,token,0,0,&call);
        if (kind<0 || (!kind && g4_write(c.tokenizer,token,f))) break;
        if (call) calls[c.calls-1]=call;
    }
    if (fclose(f) || !text || bytes!=strlen(text) || !stop ||
        !g4_chat_complete(&c) || (!c.calls && !text[strspn(text," \t\r\n")])) {
        fprintf(stderr,"Incomplete or invalid Gemma 4 assistant message%s\n",
                n==limit ? " (increase -n)" : "");
        goto done;
    }
    fputs("{\"role\":\"assistant\",\"content\":",stdout);
    json_quote(stdout,text);
    if (c.calls) {
        fputs(",\"tool_calls\":[",stdout);
        for (int i=0;i<c.calls;i++) {
            if (i) putchar(',');
            fputs(calls[i],stdout);
        }
        putchar(']');
    }
    puts("}");
    bad=fflush(stdout) || ferror(stdout);
    report_rate("Gemma 4 chat including prompt",start,n);
done:
    if (!bad) bad=g4_learn_finish();
    if (prompt>0) g4_profile_flush();
    for (int i=0;i<c.calls;i++) free(calls[i]);
    free(text);
    g4_chat_free(&c);
    return bad;
}

int g4_chat_cli(const char *path,const char *input,int limit,int device,int stream,int cap) {
    if (limit<1 || limit>=cap) return 1;
    FILE *in=!strcmp(input,"-") ? stdin : fopen(input,"rb");
    if (!in) { perror(input); return 1; }
    char *line=malloc(G4_BYTES+1);
    if (!line) { if (in!=stdin) fclose(in); return 1; }
    long number=0;
    int bad=0,started=0;
    for (;;) {
        if (stream) {
            int rc=training_line(in,line,(G4_BYTES+1),&number);
            if (!rc && started) break;
            if (rc!=1) { bad=1; break; }
        } else {
            size_t n=fread(line,1,(G4_BYTES+1),in);
            if (!n || n==(G4_BYTES+1) || ferror(in) || memchr(line,0,n)) { bad=1; break; }
            line[n]=0;
        }
        if (!started && g4_start(path,device,cap)) { bad=1; break; }
        started=1;
        bad=answer(line,limit);
        if (bad || !stream) break;
    }
    if (bad) fprintf(stderr,"Gemma 4 chat request failed at line %ld\n",number ? number : 1);
    free(line);
    if (in!=stdin) fclose(in);
    return bad;
}
