// One entry is one real router decision. A tiled decoder can visit
// several positions in one layer before advancing to the next layer.
#include "expert_reports.h"
#include "output.h"
#include <math.h>
#include <stdlib.h>

void expert_record(ExpertLog *log,int position,int layer,int token,const int *ids,const float *weights,int count) {
    if (log->bad) return;
    if (layer<0 || layer>=EXPERT_LAYERS || position<0 || position>=EXPERT_CONTEXT ||
        count<1 || count>EXPERT_K || count>log->width[layer] ||
        token<0 || token>=log->vocab->size || !log->vocab->words[token].spelling ||
        (log->visits[position] && log->tokens[position]!=token)) goto fail;
    if (log->count==log->capacity) {
        int n=log->capacity ? 2*log->capacity : 1024;
        if (n>EXPERT_CONTEXT*EXPERT_LAYERS) goto fail;
        ExpertRoute *p=realloc(log->routes,n*sizeof(*p));
        if (!p) goto fail;
        log->routes=p;
        log->capacity=n;
    }
    ExpertRoute *r=log->routes+log->count;
    double sum=0;
    for (int i=0;i<count;i++) {
        if (ids[i]<0 || ids[i]>=log->width[layer] || weights[i]<0 || !isfinite(weights[i])) goto fail;
        for (int j=0;j<i;j++) if (ids[j]==ids[i]) goto fail;
        r->ids[i]=ids[i];
        sum+=weights[i];
    }
    if (!(sum>0)) goto fail;
    // Inkling and GLM scale the whole routed block. Report each expert's
    // fraction of that block while retaining the router's selection order.
    for (int i=0;i<count;i++) r->weights[i]=weights[i]/sum;
    r->position=position;
    r->visit=log->visits[position]++;
    r->layer=layer;
    r->count=count;
    log->tokens[position]=token;
    if (position>=log->positions) log->positions=position+1;
    log->count++;
    return;
fail:
    log->bad=1;
}

static int chronological(const void *a,const void *b) {
    const ExpertRoute *x=a,*y=b;
    return x->position!=y->position ? x->position-y->position : x->visit-y->visit;
}

// Keep absolute positions even when only one phase is requested.
int expert_window(ExpertLog *log) {
    if (log->bad || log->prompt<1 || log->positions<log->prompt ||
        log->positions>log->prompt+log->generate) return 1;
    for (int i=0;i<log->positions;i++) if (!log->visits[i]) return 1;
    if (log->phase!=PHASE_ALL) {
        int n=0;
        for (int i=0;i<log->count;i++) {
            int prompt=log->routes[i].position<log->prompt;
            if (prompt==(log->phase==PHASE_PROMPT)) log->routes[n++]=log->routes[i];
        }
        log->count=n;
    }
    return 0;
}

void expert_header(const ExpertLog *log) {
    const char *phase=log->phase==PHASE_PROMPT ? "prompt" : log->phase==PHASE_DECODE ? "decode" : "all";
    if (cli_json) {
        printf("{\"top_k\":%d,\"expert_mass\":%d,\"phase\":\"%s\",\"positions\":%d,\"prompt_tokens\":%d,"
               "\"generated_tokens\":%d,\"generated\":[",log->k,log->mass,phase,log->positions,log->prompt,
               log->positions-log->prompt);
    } else if (log->generate) {
        printf("Prompt %d   Generated %d   Phase %s\n",log->prompt,log->positions-log->prompt,phase);
    }
    for (int i=log->prompt;i<log->positions;i++) {
        int id=log->tokens[i];
        if (cli_json) printf("%s{\"id\":%d,\"text\":",i==log->prompt ? "" : ",",id);
        else printf("%d=",id);
        print_word(log->vocab->words+id);
        if (cli_json) putchar('}');
        else putchar((i-log->prompt)%8==7 || i==log->positions-1 ? '\n' : ' ');
    }
    if (cli_json) fputs("],",stdout);
}

static int matches(const ExpertRoute *r,const ExpertFilter *f) {
    if (f->layer>=0 && f->layer!=r->layer) return 0;
    if (f->expert<0) return 1;
    for (int i=0;i<r->count;i++) if (r->ids[i]==f->expert) return 1;
    return 0;
}

int expert_timeline(ExpertLog *log,const ExpertFilter *f) {
    qsort(log->routes,log->count,sizeof(ExpertRoute),chronological);
    int matched=0,shown=0;
    for (int i=0;i<log->count;i++) matched+=matches(log->routes+i,f);
    expert_header(log);
    if (cli_json) printf("\"matched\":%d,\"routes\":[",matched);
    else puts("PHASE    POS VISIT LAYER   TOKEN  EXPERT (ROUTED %) IN RANK ORDER");
    for (int i=0;i<log->count && (!f->limit || shown<f->limit);i++) {
        const ExpertRoute *r=log->routes+i;
        if (!matches(r,f)) continue;
        int token=log->tokens[r->position];
        const char *phase=r->position<log->prompt ? "prompt" : "decode";
        const Word *w=log->vocab->words+token;
        if (cli_json) {
            printf("%s{\"position\":%d,\"phase\":\"%s\",\"visit\":%d,\"layer\":%d,\"token\":%d,\"text\":",
                   shown ? "," : "",r->position,phase,r->visit,r->layer,token);
            print_word(w);
            printf(",\"group\":\"%s\",\"selected\":%s,\"experts\":[",word_group(w->group),w->selected ? "true" : "false");
        } else printf("%-6s %5d %5d %5d %7d ",phase,r->position,r->visit,r->layer,token);
        for (int j=0;j<r->count;j++) {
            if (cli_json) printf("%s{\"id\":%d,\"weight\":%.9g}",j ? "," : "",r->ids[j],r->weights[j]);
            else printf(" %3d(%4.1f)",r->ids[j],100.0*r->weights[j]);
        }
        if (cli_json) fputs("]}",stdout);
        else { fputs("  ",stdout); print_word(w); putchar('\n'); }
        shown++;
    }
    if (cli_json) puts("]}");
    else printf("Showing %d of %d routes at %d input positions\n",shown,matched,log->positions);
    return ferror(stdout);
}
