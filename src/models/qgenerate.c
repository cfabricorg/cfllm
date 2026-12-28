#include "qgenerate.h"
#include "qtoken.h"
#include "qtopk.h"
#include "../timing.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

static int choose(QGeneration *g,int best) {
    if (best<0 || !g->sampling.temperature || g->sampling.top_k==1) return best;
    int vocab=q_vocab(), count=g->sampling.top_k;
    if (!count || count>vocab) count=vocab;
    Choice local[512];
    Choice *c=count<=512 ? local : malloc(count*sizeof(Choice));
    if (!c) return -1;
    top_choices(c,g->scores,vocab,count);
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
    if (c!=local) free(c);
    return token;
}

void q_end(QGeneration *g) {
    dflash_free(g->draft);
    q_free(g->state);
    free(g->scores);
}

int q_begin(QGeneration *g, const char *prompt, int chat, int limit, const Sampling *sampling) {
    g->start=seconds();
    g->generated=0;
    g->limit=limit;
    g->width=g->cursor=g->proposals=g->hits=g->corrections=g->bonuses=g->blocks=0;
    g->draft_time=g->verify_time=0;
    g->queued=g->delivered=g->tiles=0;
    int ids[Q_CONTEXT];
    int n=q_encode(prompt,chat,ids);
    if (n<=0) return -1;
    g->state=q_new();
    int speculate=dflash_enabled() && limit>1 && n<Q_CONTEXT &&
                  (!sampling->temperature || sampling->top_k==1);
    g->batch=speculate && !strcmp(q_backend(),"CUDA");
    g->scores=malloc((g->batch ? Q_TILE : 1)*q_vocab()*sizeof(float));
    g->draft=speculate ? dflash_new() : NULL;
    if (!g->state || !g->scores || (speculate && !g->draft)) { q_end(g); return -2; }
    g->sampling=*sampling;
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    g->rng=sampling->seed<0 ? (unsigned)t.tv_nsec : (unsigned)sampling->seed;
    if (g->draft) {
        float *taps=dflash_taps(g->draft);
        for (int i=0; i<n; i+=Q_TILE) {
            int rows=n-i<Q_TILE ? n-i : Q_TILE;
            g->next=q_tile(g->state,ids+i,rows,i+rows==n,g->scores,taps);
            if (g->next<0 || dflash_append(g->draft,rows)) { q_end(g); return -2; }
        }
    } else {
        g->next=q_prefill(g->state,ids,n,g->scores);
        if (g->next<0) { q_end(g); return -2; }
    }
    g->prompt=n;
    g->pos=n;
    g->first=g->last=seconds();
    return n;
}

// A full tile checks three candidate inputs after the committed anchor.
// The fourth prediction either verifies the next candidate or is a bonus.
// Drain only target-selected IDs and never stage beyond the request budget.
static int verify_next(QGeneration *g,int anchor) {
    if (g->delivered<g->queued) return g->ready[g->delivered++];
    int remaining=g->limit-g->generated;
    if (remaining>Q_CONTEXT+1-g->pos) remaining=Q_CONTEXT+1-g->pos;
    if (!g->width) {
        int count=remaining<DFLASH_STEPS ? remaining : DFLASH_STEPS;
        double start=seconds();
        if (dflash_propose(g->draft,anchor,count,g->guesses)) return -1;
        g->draft_time+=seconds()-start;
        g->width=count;
        g->cursor=0;
        g->blocks++;
        g->proposals+=count;
    }
    double start=seconds();
    float *taps=dflash_taps(g->draft);
    int n=1;
    if (g->batch && remaining>=Q_TILE && g->width-g->cursor>=Q_TILE-1) {
        int ids[Q_TILE];
        ids[0]=anchor;
        for (int i=1; i<Q_TILE; i++) ids[i]=g->guesses[g->cursor+i-1];
        n=q_verify_four(g->state,ids,g->scores,taps,g->ready);
        if (n<1) return -1;
        g->tiles++;
    } else {
        g->ready[0]=q_step_tapped(g->state,anchor,1,g->scores,taps);
        if (g->ready[0]<0) return -1;
    }
    g->verify_time+=seconds()-start;
    int last=g->ready[n-1];
    if (n<remaining && last!=q_eos() && last!=q_eos()+2) {
        start=seconds();
        if (dflash_append(g->draft,n)) return -1;
        g->draft_time+=seconds()-start;
    }
    for (int i=0; i<n; i++) {
        int id=g->ready[i];
        if (id==q_eos() || id==q_eos()+2) break;
        if (g->cursor==g->width) {
            g->bonuses++;
            g->width=0;
        } else if (id==g->guesses[g->cursor]) {
            g->cursor++;
            g->hits++;
        } else {
            g->corrections++;
            g->width=0;
        }
    }
    g->queued=n;
    g->delivered=1;
    return g->ready[0];
}

int q_next(QGeneration *g,const char **piece) {
    if (g->pos>Q_CONTEXT || g->generated>=g->limit) return 0;
    int best=g->next;
    if (best<0) best=g->draft ? verify_next(g,-best-1) : q_step(g->state,-best-1,1,g->scores);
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
    if (g->draft)
        fprintf(stderr,"DFlash2 blocks=%d proposed=%d accepted=%d corrections=%d bonus=%d tiles=%d draft=%.1f ms verify=%.1f ms\n",
                g->blocks,g->proposals,g->hits,g->corrections,g->bonuses,g->tiles,
                g->draft_time*1000,g->verify_time*1000);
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
    int n=q_begin(&g,prompt,0,limit,sampling);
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
