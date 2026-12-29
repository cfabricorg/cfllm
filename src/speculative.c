#include "speculative.h"
#include "timing.h"
#include "train/continuation.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

BenchStats *bench_stats;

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
    d->prompt=prompt;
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

typedef struct {
    int start,width,size,ids[CF_LEARN_ROWS];
} Edit;

// Find one token-aligned occurrence in the original call. A unit or
// enum can appear capitalized in prose but lowercase in the argument.
// Only mirror that spelling when it matches the observed call.
static int find_edit(Edit *e,const CfToolFormat *f,const int *stored,const int *live,
                     const int *span,const int *reply,int end,int whole) {
    int tmp[CF_LEARN_ROWS];
    for (int lower=0;lower<=1;lower++) {
        int n=f->literal(f->tokenizer,stored+span[0],span[1],tmp,CF_LEARN_ROWS,lower);
        if (n<1 || n>CF_LEARN_ROWS) return 0;
        int at=0;
        for (int j=1;j+n<=end;j++) {
            if (memcmp(reply+j,tmp,n*sizeof(int))) continue;
            // A rename can include the whole old name inside the new
            // identifier. Only a separate argument is a complete match.
            if (whole && ((f->word(f->tokenizer,reply[j-1]) && f->word(f->tokenizer,reply[j])==1) ||
                          (j+n<end && f->word(f->tokenizer,reply[j+n])==1))) continue;
            if (at) return 0;
            at=j;
        }
        if (!at) continue;
        e->start=at;
        e->width=n;
        e->size=f->literal(f->tokenizer,live+span[2],span[3],e->ids,CF_LEARN_ROWS,lower);
        return e->size>=1 && e->size<=CF_LEARN_ROWS;
    }
    return 0;
}

// A tool may order its arguments differently from the prompt. Locate
// every edit before writing anything so one replacement can never
// become another field's input. Reject overlapping and oversized edits.
static int substitute(const CfToolFormat *f,const CfExample *e,const int *live,
                      const int *spans,int fields,int *out,int whole) {
    const int *reply=e->ids+e->prompt;
    int length=e->n-e->prompt;
    if (!length || reply[0]!=f->begin) return 0;
    int end=1;
    while (end<length && reply[end]!=f->end) end++;
    if (end>=length || end>=CF_TOOL_TOKENS) return 0;
    Edit edits[CF_TOOL_EDITS];
    int total=end+1;
    for (int i=0;i<fields;i++) {
        Edit next={0};
        if (!find_edit(&next,f,e->ids,live,spans+4*i,reply,end,whole)) return 0;
        total+=next.size-next.width;
        int j=i;
        while (j>0 && edits[j-1].start>next.start) {
            edits[j]=edits[j-1];
            j--;
        }
        edits[j]=next;
    }
    if (total>CF_TOOL_TOKENS) return 0;
    for (int i=1;i<fields;i++)
        if (edits[i-1].start+edits[i-1].width>edits[i].start) return 0;
    int src=0,dst=0;
    for (int i=0;i<fields;i++) {
        const Edit *a=edits+i;
        int n=a->start-src;
        memcpy(out+dst,reply+src,n*sizeof(int));
        memcpy(out+dst+n,a->ids,a->size*sizeof(int));
        src=a->start+a->width;
        dst+=n+a->size;
    }
    memcpy(out+dst,reply+src,(end+1-src)*sizeof(int));
    return total;
}

// A copied call needs two different examples of the same operation.
// An exact match or any disagreement leaves normal suffix lookup in charge.
// The candidate is request-local and never bypasses target verification.
static void copy_fields(CfToolDraft *d,const CfReplay *r,const int *ids,int prompt,
                        const CfToolFormat *format,int trace,int whole) {
    int window=prompt<CF_PREFIX ? prompt : CF_PREFIX;
    ids+=prompt-window;
    int count=0,distinct=0,first_fields=0,first_spans[4*CF_TOOL_EDITS];
    const int *first=NULL;
    int left[CF_PREFIX],right[CF_PREFIX];
    if (whole) for (int i=0;i<window;i++) right[i]=format->word(format->tokenizer,ids[i]);
    for (int i=0;i<r->count;i++) {
        const CfExample *e=r->examples+i;
        int spans[4*CF_TOOL_EDITS],candidate[CF_TOOL_TOKENS];
        int fields;
        if (whole) {
            for (int k=0;k<e->prompt;k++) left[k]=format->word(format->tokenizer,e->ids[k]);
            fields=cf_code_spans(e->ids,left,e->prompt,ids,right,window,spans,CF_TOOL_EDITS);
        } else fields=cf_copy_spans(e->ids,e->prompt,ids,window,spans,CF_TOOL_EDITS);
        if (fields<0) return;
        if (!fields) continue;
        int n=substitute(format,e,ids,spans,fields,candidate,whole);
        if (!n) return;
        if (!first) {
            memcpy(d->ids,candidate,n*sizeof(int));
            first=e->ids;
            first_fields=fields;
            memcpy(first_spans,spans,4*fields*sizeof(int));
            count=n;
        } else {
            if (n!=count || memcmp(d->ids,candidate,n*sizeof(int))) return;
            if (fields!=first_fields) distinct=1;
            for (int j=0;!distinct && j<4*fields;j+=4) {
                int width=spans[j+1];
                if (width!=first_spans[j+1] ||
                    memcmp(first+first_spans[j],e->ids+spans[j],width*sizeof(int))) distinct=1;
            }
        }
    }
    if (distinct) {
        d->start=prompt;
        d->count=count;
        if (trace) fprintf(stderr,"Drafting %d tokens with %s copied from the prompt\n",count,
                           first_fields>1 ? "several values" : "a value");
    }
}

void cf_tool_copy(CfToolDraft *d,const CfReplay *r,const int *ids,int prompt,
                  const CfToolFormat *format,int trace) {
    d->count=0;
    if (!r || r->count<2 || !ids || prompt<17) return;
    if (format->word) copy_fields(d,r,ids,prompt,format,trace,1);
    if (!d->count) copy_fields(d,r,ids,prompt,format,trace,0);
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
    int delayed=d->delay>0;
    if (delayed) d->delay--;
    if (room>d->width) room=d->width;
    if (room<2 || n<4 || !history || d->cursor<d->available) return 1;
    d->ids[0]=history[n-1];
    int guesses=d->memory && !delayed ? learned_draft(d,history,n,room) : 0;
    if (guesses) d->learned=1;
    // A verified edit can invalidate a long draft in its first few
    // positions. Rejoin unchanged source without waiting out that delay.
    // Four-row Flash windows can retain just the suffix of the prompt.
    if (!guesses && d->memory && d->width>=8)
        guesses=cf_source_draft(history,d->prompt,n,d->ids+1,room-1);
    if (!guesses) {
        if (delayed) return 1;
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
    bench_verify(bench_stats,rows-1,rows,d->available,0);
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
