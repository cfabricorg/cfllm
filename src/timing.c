#include "timing.h"
#include <stdio.h>
#include <time.h>

int quiet;

double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return (double)t.tv_sec + (double)t.tv_nsec*1e-9;
}

void report_rate(const char *source, double start, int count) {
    if (quiet) return;
    double elapsed=seconds()-start;
    if (elapsed>0)
        fprintf(stderr,"%s: %d generated tokens in %.4f s (%.2f tok/s)\n",
                source,count,elapsed,count/elapsed);
}

// Use the same decode interval as chat --json --timings. The overall
// output rate also pays for prompt processing and the first token.
void report_chat_rates(const char *source,const GenerationTiming *t,int cached,
                       double start,int count) {
    if (quiet) return;
    double elapsed=seconds()-start;
    if (elapsed<=0) return;
    char decode[64]="n/a";
    if (t->predicted_ms>0)
        snprintf(decode,sizeof(decode),"%.2f tok/s",t->predicted_per_second);
    fprintf(stderr,"%s: %d new prompt tokens, %d cached, decode %s, output %.2f tok/s (%d)\n",
            source,t->prompt_n,cached,decode,count/elapsed,count);
}

#include "json.h"
#include <stdlib.h>
#include <string.h>

// Inspect bounded JSON lines without changing the forwarded response.
// Count only reported usage. One SSE event can carry multiple tokens.
static void usage_line(Usage *u) {
    u->line[u->used]=0;
    char *s=u->line;
    if (!strncmp(s,"data:",5)) s+=5;
    if (!strstr(s,"\"usage\"")) return;
    Json j;
    if (!json_parse(&j,s)) return;
    size_t root=json_get(&j,1,"response");
    size_t usage=json_get(&j,root ? root : 1,"usage");
    size_t token=json_get(&j,usage,"completion_tokens");
    if (!token) token=json_get(&j,usage,"output_tokens");
    if (token) {
        char *end;
        long value=strtol(s+j.tokens[token].start,&end,10);
        if (end==s+j.tokens[token].end && value>=0 && value<=2147483647)
            u->generated=(int)value;
    }
    json_free(&j);
}

void observe_usage(Usage *u, const char *data, int n) {
    while (n>0) {
        const char *end=memchr(data,'\n',n);
        int len=end ? end-data : n;
        if (u->used>=0 && len<sizeof(u->line)-u->used) {
            memcpy(u->line+u->used,data,len);
            u->used+=len;
        } else u->used=-1;
        if (!end) break;
        if (u->used>0) usage_line(u);
        u->used=0;
        data+=len+1;
        n-=len+1;
    }
}
