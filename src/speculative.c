#include "speculative.h"
#include "train/continuation.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int enabled(const char *name) {
    const char *value=getenv(name);
    return value && !strcmp(value,"1");
}

int cf_draft_enabled(void) { return !enabled("CFLLM_NO_DRAFT"); }
int cf_draft_trace(void) { return enabled("CFLLM_DRAFT_TRACE"); }

void cf_lookup_init(CfLookup *d,const Sampling *sampling,int width) {
    if (sampling->temperature && sampling->top_k!=1) width=0;
    cf_lookup_init_scored(d,sampling,width);
}

void cf_lookup_init_scored(CfLookup *d,const Sampling *sampling,int width) {
    memset(d,0,sizeof(*d));
    if (width<2 || sampling->guide || !cf_draft_enabled()) return;
    d->width=width>CF_LEARN_ROWS ? CF_LEARN_ROWS : width;
    d->prompt_width=width>CF_LOOKUP_ROWS ? CF_LOOKUP_ROWS : width;
    d->sampled=sampling->temperature && sampling->top_k!=1;
    d->trace=cf_draft_trace();
}

struct CfMemory {
    CfContinuations model;
    CfExample pending;
    int online,dirty;
};

CfMemory *cf_memory_open(int online) {
    CfMemory *m=calloc(1,sizeof(CfMemory));
    if (m) m->online=online;
    return m;
}

void cf_memory_seed(CfMemory *m,const int *ids,int prompt,int generated) {
    cf_replay_append(&m->model.replay,ids,prompt,generated);
    m->dirty=1;
}

void cf_memory_close(CfMemory *m) { free(m); }

void cf_lookup_begin(CfLookup *d,CfMemory *m,const int *ids,int prompt) {
    d->memory=NULL;
    d->copy.count=0;
    // A sampler can verify prompt guesses without contributing random
    // alternatives to the deterministic cross-request learner.
    if (!m || !d->width || d->sampled || !ids || prompt<1) return;
    // A training file may be much longer than the replay window. Build
    // the suffix index only for records that survive until a lookup.
    if (m->dirty) {
        cf_continuations_fit(&m->model);
        m->dirty=0;
    }
    d->memory=m;
    if (!m->online) return;
    CfExample *e=&m->pending;
    e->n=e->prompt=prompt<CF_PREFIX ? prompt : CF_PREFIX;
    memcpy(e->ids,ids+prompt-e->prompt,e->n*sizeof(int));
}

void cf_lookup_emit(CfLookup *d,int id) {
    if (!d->memory || !d->memory->online || id<0) return;
    CfExample *e=&d->memory->pending;
    if (e->n<CF_SEQUENCE) e->ids[e->n++]=id;
}

void cf_lookup_finish(CfLookup *d) {
    if (!d->memory) return;
    CfExample *e=&d->memory->pending;
    if (d->memory->online) cf_memory_seed(d->memory,e->ids,e->prompt,e->n-e->prompt);
    d->memory=NULL;
}

// Require one unambiguous token-aligned occurrence in a complete call.
// The surrounding syntax stays unchanged. A new value may use more or
// fewer tokens than the original, even for one word in the prompt.
static int substitute(const CfToolFormat *f,const int *before,int n,const int *after,int m,
                      const int *reply,int length,int *out) {
    if (!length || reply[0]!=f->begin) return 0;
    int end=1;
    while (end<length && reply[end]!=f->end) end++;
    if (end>=length || end>=CF_TOOL_TOKENS) return 0;
    int tmp[CF_LEARN_ROWS];
    int width=f->literal(f->tokenizer,before,n,tmp,CF_LEARN_ROWS);
    if (width<1 || width>CF_LEARN_ROWS) return 0;
    int at=0;
    for (int j=1;j+width<=end;j++) {
        if (memcmp(reply+j,tmp,width*sizeof(int))) continue;
        if (at) return 0;
        at=j;
    }
    if (!at) return 0;
    int size=f->literal(f->tokenizer,after,m,tmp,CF_LEARN_ROWS);
    if (size<1 || size>CF_LEARN_ROWS || end+1-width+size>CF_TOOL_TOKENS) return 0;
    memcpy(out,reply,at*sizeof(int));
    memcpy(out+at,tmp,size*sizeof(int));
    memcpy(out+at+size,reply+at+width,(end+1-at-width)*sizeof(int));
    return end+1-width+size;
}

// A copied value needs two different examples of the same operation.
// An exact match or any disagreement leaves normal suffix lookup in charge.
// The candidate is request-local and never bypasses target verification.
void cf_tool_copy(CfToolDraft *d,const CfReplay *r,const int *ids,int prompt,
                  const CfToolFormat *format,int trace) {
    d->count=0;
    if (!r || r->count<2 || !ids || prompt<17) return;
    int window=prompt<CF_PREFIX ? prompt : CF_PREFIX;
    ids+=prompt-window;
    int count=0,distinct=0,length=0;
    const int *first=NULL;
    for (int i=0;i<r->count;i++) {
        const CfExample *e=r->examples+i;
        int span[4],candidate[CF_TOOL_TOKENS];
        int match=cf_copy_span(e->ids,e->prompt,ids,window,span);
        if (match<0) return;
        if (!match) continue;
        const int *value=e->ids+span[0];
        int n=substitute(format,value,span[1],ids+span[2],span[3],
                         e->ids+e->prompt,e->n-e->prompt,candidate);
        if (!n) return;
        if (!first) {
            memcpy(d->ids,candidate,n*sizeof(int));
            first=value;
            length=span[1];
            count=n;
        } else {
            if (n!=count || memcmp(d->ids,candidate,n*sizeof(int))) return;
            if (span[1]!=length || memcmp(first,value,length*sizeof(int))) distinct=1;
        }
    }
    if (distinct) {
        d->start=prompt;
        d->count=count;
        if (trace) fprintf(stderr,"Drafting %d tokens with a value copied from the prompt\n",count);
    }
}

void cf_lookup_copy(CfLookup *d,const int *ids,int prompt,const CfToolFormat *format) {
    if (d->memory) cf_tool_copy(&d->copy,&d->memory->model.replay,ids,prompt,format,d->trace);
}

int cf_tool_extend(const CfToolDraft *d,const int *history,int n,int *out,int room) {
    int used=n-d->start;
    if (room<1 || used<0 || used>=d->count ||
        memcmp(d->ids,history+d->start,used*sizeof(int))) return 0;
    int count=d->count-used;
    if (count>room) count=room;
    memcpy(out,d->ids+used,count*sizeof(int));
    return count;
}

// Extend a private suffix. Never overwrite live history or expose an
// observed token without first scoring the proposed row on the target.
static int learned_draft(CfLookup *d,const int *history,int n,int room) {
    int copied=cf_tool_extend(&d->copy,history,n,d->ids+1,room-1);
    if (copied) return copied;
    int ids[CF_PREFIX+CF_LEARN_ROWS];
    int prefix=n<CF_PREFIX ? n : CF_PREFIX;
    memcpy(ids,history+n-prefix,prefix*sizeof(int));
    int count=0;
    while (count+1<room) {
        int id=cf_continuations_predict(&d->memory->model,ids+prefix+count,prefix+count);
        if (id<0) break;
        ids[prefix+count]=id;
        d->ids[++count]=id;
    }
    return count;
}

int cf_lookup_plan(CfLookup *d,const int *history,int n,int room,int vocab,int stop,int alt) {
    d->learned=0;
    if (d->delay) { d->delay--; return 1; }
    if (room>d->width) room=d->width;
    if (room<2 || n<4 || !history || d->cursor<d->available) return 1;
    d->ids[0]=history[n-1];
    int guesses=d->memory ? learned_draft(d,history,n,room) : 0;
    if (guesses) d->learned=1;
    else {
        // The proposer signals weak suffix matches by returning a single ID.
        // Ask at full width before trimming a confident run to the final slots.
        int width=d->prompt_width;
        guesses=gpt_draft(history,n,d->ids+1,width-1);
        if (guesses==1 && width>2) return 1;
        if (guesses>=room) guesses=room-1;
    }
    for (int i=1;i<=guesses;i++) {
        int id=d->ids[i];
        if (id<0 || id>=vocab || id==stop || id==alt) return i;
    }
    return guesses+1;
}

int cf_lookup_commit(CfLookup *d,int rows,int stop,int alt) {
    d->cursor=0;
    d->available=cf_verified_rows(d->ids+1,d->ready,rows,stop,alt);
    if (2*d->available<=rows) d->delay=8;
    return d->available;
}

int greedy_step(const int *draft, int count, const int *target, int target_count,
                int remaining, int eos, GreedyStep *step) {
    if (!step || !target || count < 0 || target_count <= count ||
        remaining <= 0 || (count && !draft)) return -1;
    int rows = count < remaining ? count+1 : remaining;
    int emitted = cf_verified_rows(draft, target, rows, eos, eos);
    int accepted = emitted-1;
    if (accepted < count && draft[accepted] == target[accepted]) accepted++;
    step->accepted = accepted;
    step->discard = count - accepted;
    step->emit = emitted;
    step->finished = emitted == remaining || target[emitted-1] == eos;
    return 0;
}
