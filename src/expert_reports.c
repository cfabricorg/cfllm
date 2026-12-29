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
    if (cli_json) printf("{\"top_k\":%d,\"positions\":%d,\"matched\":%d,\"routes\":[",log->k,log->positions,matched);
    else puts("  POS VISIT LAYER   TOKEN  EXPERT (ROUTED %) IN RANK ORDER");
    for (int i=0;i<log->count && (!f->limit || shown<f->limit);i++) {
        const ExpertRoute *r=log->routes+i;
        if (!matches(r,f)) continue;
        int token=log->tokens[r->position];
        const Word *w=log->vocab->words+token;
        if (cli_json) {
            printf("%s{\"position\":%d,\"visit\":%d,\"layer\":%d,\"token\":%d,\"text\":",
                   shown ? "," : "",r->position,r->visit,r->layer,token);
            print_word(w);
            printf(",\"group\":\"%s\",\"selected\":%s,\"experts\":[",word_group(w->group),w->selected ? "true" : "false");
        } else printf("%5d %5d %5d %7d ",r->position,r->visit,r->layer,token);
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
