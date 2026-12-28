#include "qgenerate.h"
#include "qtoken.h"
#include "../timing.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

typedef struct { float score; int id; double mass; } Choice;

static int descending(const void *a,const void *b) {
    const Choice *x=a, *y=b;
    if (x->score==y->score) return x->id-y->id;
    return x->score>y->score ? -1 : 1;
}

static int choose(QGeneration *g,int best) {
    if (best<0 || !g->sampling.temperature || g->sampling.top_k==1) return best;
    int count=q_vocab();
    Choice *c=malloc(count*sizeof(Choice));
    if (!c) return -1;
    for (int i=0; i<count; i++) {
        c[i].id=i;
        c[i].score=g->scores[i];
    }
    qsort(c,count,sizeof(Choice),descending);
    if (g->sampling.top_k) count=g->sampling.top_k;
    double mass=0;
    for (int i=0; i<count; i++) {
        mass+=exp((c[i].score-c[0].score)/g->sampling.temperature);
        c[i].mass=mass;
    }
    while (count>1 && c[count-2].mass>=mass*g->sampling.top_p) count--;
    g->rng=g->rng*1664525u+1013904223u;
    double draw=(double)g->rng/4294967296.0*c[count-1].mass;
    int i=0;
    while (i+1<count && c[i].mass<=draw) i++;
    int token=c[i].id;
    free(c);
    return token;
}

void q_end(QGeneration *g) {
    q_free(g->state);
    free(g->scores);
}

int q_begin(QGeneration *g, const char *prompt, int chat, const Sampling *sampling) {
    g->start=seconds();
    g->generated=0;
    int ids[Q_CONTEXT];
    int n=q_encode(prompt,chat,ids);
    if (n<=0) return -1;
    g->state=q_new();
    g->scores=malloc(q_vocab()*sizeof(float));
    if (!g->state || !g->scores) { q_end(g); return -2; }
    g->sampling=*sampling;
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    g->rng=sampling->seed<0 ? (unsigned)t.tv_nsec : (unsigned)sampling->seed;
    for (int i=0; i<n; i++) {
        g->next=q_step(g->state,ids[i],i+1==n,g->scores);
        if (g->next<0) { q_end(g); return -2; }
    }
    g->prompt=n;
    g->pos=n;
    g->first=g->last=seconds();
    return n;
}

int q_next(QGeneration *g,const char **piece) {
    if (g->pos>Q_CONTEXT) return 0;
    int best=g->next;
    if (best<0) best=q_step(g->state,-best-1,1,g->scores);
    int id=choose(g,best);
    if (id<0) return -1;
    if (id==q_eos() || id==q_eos()+2) return 0;
    g->last=seconds();
    if (!g->generated) g->first=g->last;
    g->generated++;
    *piece=q_piece(id);
    g->next=-id-1;
    g->pos++;
    return 1;
}

// The final prefill step predicts token one. Decode spans the subsequent
// generated tokens only. Include stop detection in the end-to-end rate.
void q_report(QGeneration *g,const char *label) {
    if (quiet) return;
    double elapsed=seconds()-g->start;
    double prefill=g->first-g->start;
    const char *backend=q_backend();
    char decode[64]="n/a";
    if (g->generated>1 && g->last>g->first)
        snprintf(decode,sizeof(decode),"%.2f tok/s",(g->generated-1)/(g->last-g->first));
    if (elapsed>0 && prefill>0)
        fprintf(stderr,"%s (%s): prefill %.2f tok/s (%d), decode %s, output %.2f tok/s (%d)\n",
                label,backend,g->prompt/prefill,g->prompt,decode,g->generated/elapsed,g->generated);
}

int q_run(const char *prompt,int limit,const Sampling *sampling) {
    QGeneration g;
    int n=q_begin(&g,prompt,0,sampling);
    if (n<0) {
        fprintf(stderr,"%s\n",n==-1 ? "Expected a nonempty prompt of at most 512 tokens" : "Qwen4 prefill failed");
        return 1;
    }
    printf("%s",prompt);
    int generated=0, rc=0;
    const char *piece;
    while (generated<limit && (rc=q_next(&g,&piece))>0) {
        printf("%s",piece);
        fflush(stdout);
        generated++;
    }
    printf("\n");
    fflush(stdout);
    q_report(&g,"prompt");
    q_end(&g);
    if (rc<0) fprintf(stderr,"Qwen4 decode failed\n");
    return rc<0;
}
