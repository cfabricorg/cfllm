#include "qgenerate.h"
#include "../guide.h"
#include "../speculative.h"
#include "qchat.h"
#include "../timing.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include <poll.h>

// Full target tiles amortize prompt projections. Split speculation so a
// rejection can skip the second half of a seven-token draft.
#define VERIFY_ROWS 4

// Prefill supplies token one. Reserve a full verification tile
// including the possible target bonus before paying for the draft.
int q_can_speculate(const Sampling *sampling,int limit,int room) {
    int minimum=q_mtp_enabled() ? 2 : (q_on_cuda() ? VERIFY_ROWS : 1);
    // CUDA can sample the target rows in order and stop at the first
    // mismatch. The drafter never consumes the request's random stream.
    int sampled_dflash=q_on_cuda() && !q_mtp_enabled() && !q_overtone_width();
    return cf_draft_enabled() && !sampling->guide && limit>minimum && room>=minimum &&
           (sampled_dflash || !sampling->temperature || sampling->top_k==1);
}

static const char *guided_piece(void *state,int row,size_t *len) {
    int id=q_output_token(q_target_vocab(state),row);
    if (id==q_eos() || id==q_eos()+2) return NULL;
    for (int i=0;i<Q_CONTROLS;i++) if (id==q_control(i)) return NULL;
    const char *piece=q_piece(id);
    *len=strlen(piece);
    return piece;
}

static int choose(void *ctx,int best,const float *scores) {
    QGeneration *g=ctx;
    if (best<0 || (!g->sampling.guide && (!g->sampling.temperature || g->sampling.top_k==1))) return best;
    int row=sample_row(&g->sampling,&g->rng,scores,q_output_rows(q_target_vocab(g->state)),guided_piece,g->state);
    return row<0 ? -1 : q_output_token(q_target_vocab(g->state),row);
}

void q_end(QGeneration *g) {
    dflash_free(g->draft);
    q_free(g->state);
    free(g->scores);
    free(g->history);
}

static int lookup_disabled;
void q_disable_lookup(void) { lookup_disabled=1; }

// Keep separate bounded checkpoints so editing a message does not evict
// a costly tool template. Workers never share mutable decoder state.
enum { PREFIX_MIN=128, PREFIX_LIMIT=8192, PROMPTS=3 };
typedef struct {
    QState *state;
    DFlash *draft;
    int ids[PREFIX_LIMIT],count;
    unsigned long used;
} Prefix;
// Published before the worker threads start. Always clone this state.
static Prefix header;
static _Thread_local Prefix tools,conversation[PROMPTS],reply;
static _Thread_local unsigned long sequence;
static _Thread_local int reply_prompt;

static int sampled(const Sampling *s) {
    return s->temperature && s->top_k!=1;
}

static int same_sample(const Sampling *a,const Sampling *b) {
    return a->seed>=0 && a->seed==b->seed && a->temperature==b->temperature &&
           a->top_k==b->top_k && a->top_p==b->top_p;
}

// Keep proposals independent of the much larger recurrent checkpoints.
// A hit here saves drafting only. The prompt still needs its own prefill.
enum { RECENT_PROMPTS=32 };
typedef struct {
    CfCopyDraft greedy,sampled;
    Sampling sampler;
    int count,ids[];
} PromptDraft;
static _Thread_local PromptDraft *recent[RECENT_PROMPTS];

static PromptDraft *prompt_draft(const int *ids,int count,int create) {
    int i=0;
    for (;i<RECENT_PROMPTS && recent[i];i++) {
        PromptDraft *d=recent[i];
        if (d->count==count && !memcmp(d->ids,ids,count*sizeof(int))) {
            if (i) {
                memmove(recent+1,recent,i*sizeof(*recent));
                recent[0]=d;
            }
            return d;
        }
    }
    if (!create) return NULL;
    PromptDraft *d=calloc(1,sizeof(*d)+count*sizeof(int));
    if (!d) return NULL;
    d->count=count;
    memcpy(d->ids,ids,count*sizeof(int));
    if (i==RECENT_PROMPTS) {
        i--;
        free(recent[i]);
    }
    memmove(recent+1,recent,i*sizeof(*recent));
    return recent[0]=d;
}

static void remember_draft(const QGeneration *g,int count) {
    if (!g->draft || g->sampling.guide) return;
    int random=sampled(&g->sampling);
    if (random && g->sampling.seed<0) return;
    PromptDraft *p=prompt_draft(g->history,g->prompt,1);
    if (!p) return;
    CfCopyDraft *d=random ? &p->sampled : &p->greedy;
    if (random && !same_sample(&g->sampling,&p->sampler)) d->count=0;
    if (random) p->sampler=g->sampling;
    // A shorter identical retry preserves the rest of the longer draft.
    if (count>CF_COPY_TOKENS) count=CF_COPY_TOKENS;
    const int *ids=g->history+g->prompt;
    if (count<d->count && !memcmp(d->ids,ids,count*sizeof(int))) return;
    d->start=g->prompt;
    d->count=count;
    memcpy(d->ids,ids,count*sizeof(int));
}

// Move a finished decoder into the next turn on this worker. Keep the
// prompt checkpoint intact if the client edits or retokenizes the answer.
void q_retain_reply(QGeneration *g) {
    if (!g->retain) return;
    // At a length stop the last emitted token is still an unprocessed
    // anchor. At EOS all emitted tokens have entered the target.
    int n=q_position(g->state);
    if (n<=g->prompt || n>g->pos || n>PREFIX_LIMIT) return;
    remember_draft(g,n-g->prompt);
    // Serial fallback still produced committed IDs, but its draft
    // window stopped advancing. Never hand that state to the next turn.
    if (g->fallback) return;
    reply.state=g->state;
    reply.draft=g->draft;
    reply.count=n;
    reply_prompt=g->prompt;
    memcpy(reply.ids,g->history,n*sizeof(int));
    g->state=NULL;
    g->draft=NULL;
}

static int matches(const QGeneration *g,const Prefix *p,const int *ids,int n,int draft) {
    return p->count && p->count<=n && (!draft || p->draft) &&
        (p->count<n || (g->retain && q_has_prediction(p->state))) &&
        !memcmp(p->ids,ids,p->count*sizeof(int));
}

static int restore(QGeneration *g,Prefix *p,int draft,int advance) {
    // When the worker will replace this checkpoint with a longer one,
    // take ownership instead of copying the entire KV prefix twice.
    if (advance>p->count && !g->mtp && draft==!!p->draft &&
        ((q_on_cuda() && !q_mtp_enabled()) || (!draft && q_mlx_resident()))) {
        int count=p->count;
        g->state=p->state;
        g->draft=p->draft;
        p->state=NULL;
        p->draft=NULL;
        p->count=0;
        return count;
    }
    QState *state=q_clone_prefix(p->state,g->mtp);
    if (!state) return 0;
    if (draft) {
        g->draft=dflash_clone_prefix(p->draft);
        if (!g->draft) { q_free(state); return 0; }
    }
    g->state=state;
    return p->count;
}

// Prefer the longest matching conversation, including across edits to
// the last answer. Keep at most two large checkpoints and preserve the
// last one across a run of short questions.
static Prefix *prompt_slot(QGeneration *g,const int *ids,int n,int prefix,int draft,int edge,int slots) {
    Prefix *match=NULL;
    for (int i=0;!g->cached && i<slots;i++) {
        Prefix *p=conversation+i;
        if (p->count>prefix && (!match || p->count>match->count) && matches(g,p,ids,n,draft))
            match=p;
    }
    if (match) {
        g->cached=restore(g,match,draft,edge);
        match->used=++sequence;
        if (g->cached>=edge) return match;
    }

    Prefix *oldest=NULL,*same=NULL;
    int count=0;
    for (int i=0;i<slots;i++) {
        Prefix *p=conversation+i;
        if (!p->count) oldest=p;
        else if (!oldest || (oldest->count && p->used<oldest->used)) oldest=p;
        if (p->count && (p->count>=PREFIX_MIN)==(edge>=PREFIX_MIN)) {
            if (!same || p->used<same->used) same=p;
            count++;
        }
    }
    Prefix *slot=count>=2 ? same : oldest;
    slot->used=++sequence;
    return slot;
}

static void snapshot(Prefix *p,const QGeneration *g,const int *ids,int n) {
    q_free(p->state);
    dflash_free(p->draft);
    p->state=q_clone_prefix(g->state,g->mtp);
    p->draft=p->state && g->draft ? dflash_clone_prefix(g->draft) : NULL;
    p->count=p->state ? n : 0;
    if (p->count) memcpy(p->ids,ids,n*sizeof(int));
}

// Warm a complete prompt block and exercise the real draft and verifier.
// Only the template through the first user role marker is shared.
int q_warm_header(void) {
    QChat chat={0};
    QTokens t={0};
    if (q_tokens(&t,q_context)) { q_tokens_free(&t); return 1; }
    const char *error=q_chat(&chat,&t,"{\"messages\":[{\"role\":\"user\",\"content\":\"\"}]}");
    int n=chat.user_start;
    json_free(&chat.json);
    QGeneration g;
    Sampling greedy={0};
    int bad=error || n<1 || n>PREFIX_LIMIT || q_begin(&g,t.ids,n,0,Q_TILE+1,&greedy,-1)<0;
    if (!bad) {
        snapshot(&header,&g,t.ids,n);
        const char *piece;
        int rc=q_next(&g,&piece);
        if (rc>0) rc=q_next(&g,&piece);
        bad=rc<0;
        q_end(&g);
        if (!bad) q_prime_prefixes();
    }
    q_tokens_free(&t);
    return bad;
}

int q_begin(QGeneration *g,const int *ids,int n,int prefix,int limit,const Sampling *sampling,int client) {
    if (n<1 || n>q_context) return -1;
    g->start=seconds();
    g->generated=0;
    g->limit=limit;
    g->width=g->cursor=g->proposals=g->hits=g->corrections=g->bonuses=g->blocks=0;
    g->draft_time=g->verify_time=g->serial_time=0;
    g->tile_tokens=g->fallback=g->serial=g->copies=0;
    g->queued=g->delivered=g->tiles=0;
    int speculate=(dflash_enabled() || q_mtp_enabled() || q_overtone_width()) && q_can_speculate(sampling,limit,q_context-n);
    g->mtp=speculate && q_mtp_enabled();
    g->overtone=speculate ? q_overtone_width() : 0;
    int draft=speculate && !g->mtp && !g->overtone;
    // CUDA can re-project a completed prompt with this request's
    // vocabulary. MTP still needs an aligned, shifted input boundary.
    g->retain=prefix && q_on_cuda() && !q_mtp_enabled() && !g->overtone;
    int cache=prefix!=0;
    if (!cache && client>=0 && n>128 && q_mlx_resident()) {
        const char *raw=getenv("CFLLM_Q4_MLX_CACHE_RAW");
        cache=raw && !strcmp(raw,"1");
    }
    int edge=cache ? (n-1)/Q_TILE*Q_TILE : 0;
    if (edge>PREFIX_LIMIT) edge=PREFIX_LIMIT;
    prefix-=prefix%Q_TILE;
    // The standard Exuo header fills two tiles. Let it occupy an idle
    // template slot without evicting long instructions or tool definitions.
    int small=client>=0 && g->retain && tools.count<PREFIX_MIN;
    if (prefix<(small ? 2*Q_TILE : PREFIX_MIN) || prefix>PREFIX_LIMIT || prefix>=n) prefix=0;
    if (g->retain && n<=PREFIX_LIMIT && prefix<PREFIX_MIN) edge=n;
    else if (edge<prefix+2*Q_TILE) edge=0;
    else if (g->retain && n<=PREFIX_LIMIT) edge=n;
    g->state=NULL;
    g->draft=NULL;
    g->cached=g->retain && draft==!!reply.draft && matches(g,&reply,ids,n,draft) ?
        restore(g,&reply,draft,n) : 0;
    // A retry can use the previous turn's committed inputs as guesses.
    // The IDs remain valid until this worker retains its next reply.
    int retry=draft && g->retain && reply_prompt==n && reply.count>n &&
        !memcmp(reply.ids,ids,n*sizeof(int)) ? reply.count-n : 0;
    if (reply.count) {
        q_free(reply.state);
        dflash_free(reply.draft);
        reply.state=NULL;
        reply.draft=NULL;
        reply.count=0;
    }
    int slots=client>=0 && g->retain ? PROMPTS : 1;
    Prefix *prompt=edge ? prompt_slot(g,ids,n,prefix,draft,edge,slots) : NULL;
    if (!g->cached && prefix && tools.count==prefix && matches(g,&tools,ids,n,draft))
        g->cached=restore(g,&tools,draft,0);
    if (!g->cached && prefix && header.count==prefix && matches(g,&header,ids,n,draft))
        g->cached=restore(g,&header,draft,0);
    if (!g->state) g->state=q_new();
    if (draft && !g->draft) g->draft=dflash_new();
    g->batch=speculate && q_on_cuda();
    int width=q_vocab_limit ? q_vocab_limit : q_vocab();
    int mlx_lookup=q_mlx_lookup() && (!sampling->temperature || sampling->top_k==1);
    int lookup=limit>2 && q_context-n>=2 &&
               (speculate ? q_on_cuda() && !g->mtp : !lookup_disabled && (q_on_cuda() || mlx_lookup));
    cf_lookup_init_scored(&g->lookup,sampling,lookup ? Q_TILE : 0);
    CfCopyDraft *copy=&g->lookup.copy;
    if (retry) {
        copy->start=n;
        copy->count=retry<CF_COPY_TOKENS ? retry : CF_COPY_TOKENS;
        memcpy(copy->ids,reply.ids+n,copy->count*sizeof(int));
    }
    // Reserve larger passes for a proposal with the same sampler.
    // Other matches still get the usual short, interruptible verifier.
    g->long_copy=0;
    PromptDraft *prior=draft && g->retain && n<PREFIX_LIMIT ? prompt_draft(ids,n,0) : NULL;
    if (prior) {
        int seeded=prior->sampled.count && same_sample(sampling,&prior->sampler);
        CfCopyDraft *saved=seeded ? &prior->sampled : &prior->greedy;
        g->long_copy=saved->count && (seeded || !sampled(sampling));
        if (g->long_copy || (!copy->count && saved->count)) *copy=*saved;
    }
    g->history=NULL;
    g->retain=g->retain && n<PREFIX_LIMIT;
    if (g->lookup.width || g->retain) {
        int size=limit>q_context-n ? q_context : n+limit;
        g->history=malloc(size*sizeof(int));
        if (g->history) memcpy(g->history,ids,n*sizeof(int));
        else g->lookup.width=g->retain=0;
    }
    g->scores=malloc((speculate || g->lookup.width ? Q_TILE : 1)*width*sizeof(float));
    if (!g->state || !g->scores || (draft && !g->draft)) {
        q_end(g);
        return -2;
    }
    if (q_select_vocab(g->state,ids,n)) {
        q_end(g);
        return -2;
    }
    if (g->mtp && (g->cached ? q_mtp_append(g->state,ids+g->cached-Q_TILE+1,Q_TILE)
                             : q_mtp_start(g->state))) {
        q_end(g);
        return -2;
    }
    q_greedy_only(g->state,!sampling->guide && (!sampling->temperature || sampling->top_k==1));
    g->sampling=*sampling;
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    g->rng=sampling->seed<0 ? (unsigned)t.tv_nsec : (unsigned)sampling->seed;
    if (g->cached==n) {
        g->next=q_rescore(g->state,g->scores,draft);
        if (g->next<0) { q_end(g); return -2; }
    }
    for (int i=g->cached; i<n;) {
        struct pollfd fd={client,0,0};
        if (client>=0 && poll(&fd,1,0)>0 && (fd.revents&(POLLHUP|POLLERR))) {
            q_end(g);
            return -3;
        }
        // Start full tiles at the first new token, even if the previous
        // answer ended mid-tile. Stop at each checkpoint to preserve
        // its complete draft window.
        int end=i<prefix ? prefix : i<edge ? edge : n;
        int rows=end-i<Q_TILE ? end-i : Q_TILE;
        if (end-i>=Q_PROMPT_MIN && q_prompt_enabled(g->state))
            rows=q_prompt_rows(end-i);
        float *taps=dflash_prompt_taps(g->draft,rows,end);
        g->next=rows>Q_TILE ? q_prompt_block(g->state,ids+i,rows,taps,i+rows==n ? g->scores : NULL) :
            q_tile(g->state,ids+i,rows,i+rows==n,g->scores,taps);
        if (g->next<0 || (taps && dflash_append(g->draft,rows))) {
            q_end(g);
            return -2;
        }
        if (i+rows==prefix) snapshot(&tools,g,ids,prefix);
        if (i+rows==edge) snapshot(prompt,g,ids,edge);
        // MTP input t consumes ID t+1. Cache before crossing the boundary.
        if (g->mtp && q_mtp_append(g->state,ids+i+1,rows-(i+rows==n))) {
            q_end(g);
            return -2;
        }
        i+=rows;
    }
    g->prompt=n;
    g->pos=n;
    g->first=g->last=seconds();
    return n;
}

// A failed copy costs a full verifier tile. For the cheap DFlash2
// drafter only skip the network for continuations already seen verbatim.
// OVERTONE also benefits from Chapel's extrapolation of regular sequences.
static int copy_block(QGeneration *g,int remaining) {
    if (!g->history) return 0;
    // An earlier answer is only useful as long as every emitted ID
    // matches. Include the anchor in the comparison and reserve a bonus.
    int need=remaining<Q_TILE ? remaining-1 : Q_TILE-1;
    CfCopyDraft *copy=&g->lookup.copy;
    if (g->draft && copy->count &&
        cf_copy_extend(copy,g->history,g->pos,g->lookup.ids+1,need)==need) return 1;
    if (cf_lookup_plan(&g->lookup,g->history,g->pos,Q_TILE,
                                      q_vocab(),q_eos(),q_eos()+2)!=Q_TILE) return 0;
    if (g->overtone) return 1;
    for (int i=g->pos-Q_TILE;i>=0 && i>=g->pos-4096;i--)
        if (g->history[i]==g->lookup.ids[0] &&
            !memcmp(g->history+i,g->lookup.ids,Q_TILE*sizeof(int))) return 1;
    return 0;
}

// Save a trip through the layers only when at least two tiles agree
// with an earlier reply so far. Recheck every ID before publishing any.
static int history_block(QGeneration *g,int anchor,int remaining) {
    CfCopyDraft *copy=&g->lookup.copy;
    if (!g->long_copy || !g->history || !copy->count || remaining<2*Q_TILE ||
        !q_prompt_enabled(g->state)) return 0;
    int ids[Q_HISTORY_ROWS]={anchor};
    int room=remaining<Q_HISTORY_ROWS ? remaining : Q_HISTORY_ROWS;
    int rows=1+cf_copy_extend(copy,g->history,g->pos,ids+1,room-1);
    if (rows<2*Q_TILE) return 0;
    double start=seconds();
    unsigned rng=g->rng;
    QSelect select_row=sampled(&g->sampling) ? choose : NULL;
    int n=q_verify_history(g->state,ids,rows,g->scores,dflash_taps(g->draft),g->ready,select_row,g);
    g->verify_time+=seconds()-start;
    if (n<=0) {
        // No trial rows were committed. Retry from the same random draw.
        g->rng=rng;
        copy->count=0;
        return n;
    }
    start=seconds();
    if (dflash_append(g->draft,n)) return -1;
    g->draft_time+=seconds()-start;
    g->blocks++;
    g->copies++;
    g->hits+=n-1;
    g->proposals+=n-1;
    if (g->ready[n-1]!=q_eos() && g->ready[n-1]!=q_eos()+2) g->bonuses++;
    g->tiles++;
    q_verify_fallback(0,g->tiles,n,&g->tile_tokens);
    return n;
}

// A fresh, confident draft can use up to eight rows.
// Otherwise verify up to four at a time and skip the tail on rejection.
// Drain only target-selected IDs and never stage beyond the request budget.
static int verify_next(QGeneration *g,int anchor) {
    if (g->delivered<g->queued) return g->ready[g->delivered++];
    int remaining=g->limit-g->generated;
    if (remaining>q_context+1-g->pos) remaining=q_context+1-g->pos;
    // Entry still requires a full DFlash tile on CUDA. Once the draft
    // cache is live, even one guess plus its target bonus can share a pass.
    // A full OVERTONE preview costs more than one target step on Thor.
    // With only two tokens left, even a perfect guess cannot pay for it.
    int minimum=g->overtone ? 3 : (g->batch || g->mtp ? 2 : 1);
    if (g->fallback || remaining<minimum || (g->overtone && q_context+1-g->pos<g->overtone)) {
        double start=seconds();
        float *taps=g->retain && !g->fallback ? dflash_taps(g->draft) : NULL;
        int id=q_step_tapped(g->state,anchor,1,g->scores,taps);
        if (id>=0 && taps && dflash_append(g->draft,1)) g->retain=0;
        g->serial_time+=seconds()-start;
        g->serial++;
        return choose(g,id,g->scores);
    }
    int verified=history_block(g,anchor,remaining);
    if (verified<0) return -1;
    if (verified) {
        g->queued=verified;
        g->delivered=1;
        return g->ready[0];
    }
    int wide=0,copy=0;
    if (!g->width) {
        double start=seconds();
        int count=1;
        // A full-width Chapel match comes from a long repeated suffix
        // or a regular sequence. Keep exactly the same verifier, including
        // DFlash feature taps, so a failed copy can resume neural drafting.
        copy=copy_block(g,remaining);
        if (copy) {
            count=remaining<Q_TILE ? remaining-1 : Q_TILE-1;
            memcpy(g->guesses,g->lookup.ids+1,count*sizeof(int));
            g->copies++;
            wide=1;
        } else if (g->overtone) {
            if (q_overtone_propose(g->state,anchor,g->guesses,g->scores)) return -1;
            count=g->overtone-1;
            if (count>=remaining) count=remaining-1;
            wide=1;
        } else if (g->mtp) {
            if (q_mtp_propose(g->state,anchor,g->guesses,g->scores)) return -1;
        } else {
            count=remaining-(g->batch ? 1 : 0);
            if (count>DFLASH_STEPS) count=DFLASH_STEPS;
            if (dflash_propose(g->draft,q_draft_vocab(g->state),anchor,count,g->guesses,g->scores,&wide)) return -1;
        }
        g->draft_time+=seconds()-start;
        g->width=count;
        g->cursor=0;
        g->blocks++;
        g->proposals+=count;
    }
    double start=seconds();
    float *taps=dflash_taps(g->draft);
    int n=1;
    if (g->batch && remaining>1 && g->cursor<g->width) {
        int rows=g->width-g->cursor+1;
        if (!wide && rows>VERIFY_ROWS) rows=VERIFY_ROWS;
        if (rows>remaining) rows=remaining;
        int ids[Q_TILE];
        ids[0]=anchor;
        for (int i=1; i<rows; i++) ids[i]=g->guesses[g->cursor+i-1];
        QSelect select_row=sampled(&g->sampling) ? choose : NULL;
        n=q_verify_scored(g->state,ids,rows,g->scores,taps,g->ready,select_row,g);
        if (n<1) return -1;
        g->tiles++;
        if (copy && 2*n<=rows) g->lookup.delay=8;
        // Drain all committed IDs before switching to the same target state.
        g->fallback=!g->overtone && q_verify_fallback(g->mtp,g->tiles,n,&g->tile_tokens);
    } else {
        int best=q_step_tapped(g->state,anchor,1,g->scores,taps);
        g->ready[0]=choose(g,best,g->scores);
        if (g->ready[0]<0) return -1;
    }
    g->verify_time+=seconds()-start;
    int last=g->ready[n-1];
    int more=remaining-n>=minimum && last!=q_eos() && last!=q_eos()+2;
    if (!g->fallback && (more || g->retain)) {
        start=seconds();
        if (g->mtp) {
            if (q_mtp_append(g->state,g->ready,n-1)) return -1;
        } else if (g->draft && dflash_append(g->draft,n)) {
            if (more) return -1;
            g->retain=0;
        }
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
    // A short pass can match even the next unverified guess. With
    // packed DFlash, refresh the suffix from the newly committed target
    // features instead of checking the less reliable end of the old draft.
    if (g->mtp || (g->batch && g->draft && q_has_tiles())) g->width=0;
    g->queued=n;
    g->delivered=1;
    return g->ready[0];
}

static int lookup_next(QGeneration *g,int anchor) {
    CfLookup *d=&g->lookup;
    int ready=cf_lookup_take(d);
    if (ready>=0) return ready;
    int start=g->pos-1,room=g->limit-g->generated;
    if (room>q_context-start) room=q_context-start;
    int rows=cf_lookup_plan(d,g->history,g->pos,room,q_vocab(),q_eos(),q_eos()+2);
    if (rows==1) {
        int best=q_step(g->state,anchor,1,g->scores);
        return choose(g,best,g->scores);
    }
    // The target handles rollback of recurrent state as well as KV.
    int used=q_verify_scored(g->state,d->ids,rows,g->scores,NULL,d->ready,choose,g);
    if (used<1) return -1;
    if (cf_lookup_commit(d,rows,q_eos(),q_eos()+2)!=used) return -1;
    if (d->trace) fprintf(stderr,"Qwen4 lookup position=%d proposed=%d matched=%d source=%s\n",
                          start,rows-1,used-1,d->learned ? "learned" : "prompt");
    return cf_lookup_take(d);
}

int q_next(QGeneration *g,const char **piece) {
    if (g->pos>q_context || g->generated>=g->limit) return 0;
    int best=g->next,id;
    // Both verifiers already selected each queued ID, including any
    // correction or bonus. Only prefill and direct steps need a draw here.
    if (best<0 && g->lookup.width && !g->batch) {
        id=lookup_next(g,-best-1);
    } else if (best<0 && (g->draft || g->mtp || g->overtone)) {
        id=verify_next(g,-best-1);
    } else {
        if (best<0) best=q_step(g->state,-best-1,1,g->scores);
        id=choose(g,best,g->scores);
    }
    if (id<0) return -1;
    if (id==q_eos() || id==q_eos()+2) return 0;
    g->last=seconds();
    if (!g->generated) g->first=g->last;
    g->generated++;
    g->token=id;
    cf_lookup_emit(&g->lookup,id);
    *piece=q_piece(id);
    g->next=-id-1;
    if (g->history && g->pos<q_context) g->history[g->pos]=id;
    g->pos++;
    return 1;
}

// The final prefill step predicts token one. Decode spans the subsequent
// generated tokens only. Include stop detection in the end-to-end rate.
void q_report(QGeneration *g,const char *label) {
    if (quiet) return;
    double elapsed=seconds()-g->start;
    const char *method=g->overtone ? "OVERTONE" : g->mtp ? "MTP" : "DFlash2";
    if (g->draft || g->mtp || g->overtone)
        fprintf(stderr,"%s blocks=%d proposed=%d accepted=%d corrections=%d bonus=%d tiles=%d draft=%.1f ms verify=%.1f ms\n",
                method,g->blocks,g->proposals,g->hits,g->corrections,g->bonuses,g->tiles,
                g->draft_time*1000,g->verify_time*1000);
    if (g->copies) fprintf(stderr,"%s used %d history blocks\n",method,g->copies);
    if (g->serial)
        fprintf(stderr,"%s %s: %d target steps in %.1f ms\n",method,
                g->fallback ? "low acceptance" : "tail",g->serial,g->serial_time*1000);
    if (g->cached) fprintf(stderr,"reused %d prompt tokens\n",g->cached);
    double prefill=g->first-g->start;
    const char *backend=q_backend();
    char decode[64]="n/a";
    if (g->generated>1 && g->last>g->first)
        snprintf(decode,sizeof(decode),"%.2f tok/s",(g->generated-1)/(g->last-g->first));
    if (elapsed>0 && prefill>0)
        fprintf(stderr,"%s (%s): prefill %.2f tok/s (%d), decode %s, output %.2f tok/s (%d)\n",
                label,backend,(g->prompt-g->cached)/prefill,g->prompt-g->cached,decode,g->generated/elapsed,g->generated);
}

int q_run(const char *prompt,int limit,const Sampling *sampling) {
    QGeneration g;
    QTokens t;
    int n=-1;
    if (!q_tokens(&t,q_context) && !q_text(&t,prompt))
        n=q_begin(&g,t.ids,t.count,0,limit,sampling,-1);
    q_tokens_free(&t);
    if (n<0) {
        if (n==-1) fprintf(stderr,"Expected a nonempty prompt of at most %d tokens\n",q_context);
        else fprintf(stderr,"Qwen4 prefill failed\n");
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
    bench_tokens(g.prompt-g.cached,generated,g.start,g.first,g.last);
    if (bench_stats) {
        bench_stats->proposed+=g.proposals;
        bench_stats->accepted+=g.hits;
    }
    q_report(&g,"prompt");
    q_end(&g);
    if (rc<0) fprintf(stderr,"Qwen4 decode failed\n");
    return rc<0;
}
