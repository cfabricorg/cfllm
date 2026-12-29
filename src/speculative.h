#ifndef CFLLM_SPECULATIVE_H
#define CFLLM_SPECULATIVE_H
#include "sampling.h"
#include "train/continuation.h"

// Each request owns its guesses and target predictions. Backends own KV
// storage and must rewind to start + committed before another target call.
// Prompt-only matches can be weak. Allow a full tile only for
// learned continuations or an unambiguous source span.
enum { CF_LOOKUP_ROWS=8, CF_LEARN_ROWS=32, CF_TOOL_TOKENS=128, CF_COPY_TOKENS=1024, CF_TOOL_EDITS=3 };
typedef struct {
    // Consume longer predictions in independently verified tiles.
    int start,count,ids[CF_COPY_TOKENS];
} CfCopyDraft;

typedef struct {
    int begin,end;
    // Convert a short prompt span to literal tokens inside a call.
    int (*literal)(const void *tokenizer,const int *ids,int n,int *out,int capacity,int lower);
    const void *tokenizer;
    int (*word)(const void *tokenizer,int id);
} CfToolFormat;

// Only model text pieces can form source identifiers and paths. Keep
// punctuation, template markers and control tokens as delimiters.
static inline int cf_code_part(const char *p) {
    int leading=*p==' ';
    p+=leading;
    if (!*p) return 0;
    for (;*p;p++) {
        unsigned char c=*p;
        if ((c<'a' || c>'z') && (c<'A' || c>'Z') && (c<'0' || c>'9') &&
            c!='_' && c!='.' && c!='/' && c!='-') return 0;
    }
    return leading ? 2 : 1;
}

typedef struct CfMemory CfMemory;
typedef struct {
    CfMemory *memory;
    int width,prompt_width,prompt,trace,delay,available,cursor,learned,sampled;
    int ids[CF_LEARN_ROWS],ready[CF_LEARN_ROWS];
    CfCopyDraft copy;
} CfLookup;

int cf_draft_enabled(void);
int cf_draft_trace(void);
void cf_lookup_init(CfLookup *d,const Sampling *sampling,int width);
// For verifiers that can sample each target row in order and stop at
// the first mismatch without consuming RNG draws for discarded rows.
void cf_lookup_init_scored(CfLookup *d,const Sampling *sampling,int width);
// One private memory per sequential decoder. Staged output is discarded
// on the next begin unless the caller confirms successful delivery.
// An offline memory proposes from imported examples only. It never
// copies a live request into the pending training record.
CfMemory *cf_memory_open(int online);
void cf_memory_seed(CfMemory *m,const int *ids,int prompt,int generated);
void cf_memory_close(CfMemory *m);
void cf_lookup_begin(CfLookup *d,CfMemory *m,const int *ids,int prompt);
// Up to capacity edits, four integers per edit (old and new start and length).
int cf_source_draft(const int *ids,int prompt,int n,int *draft,int room);
int cf_code_spans(const int *stored,const int *left,int n,const int *live,const int *right,int m,
                  int *spans,int capacity);
int cf_copy_spans(const int *stored,int n,const int *live,int m,int *spans,int capacity);
void cf_tool_copy(CfCopyDraft *d,const CfReplay *r,const int *ids,int prompt,
                  const CfToolFormat *format,int trace);
int cf_copy_extend(const CfCopyDraft *d,const int *history,int n,int *out,int room);
void cf_lookup_copy(CfLookup *d,const int *ids,int prompt,const CfToolFormat *format);
void cf_lookup_emit(CfLookup *d,int id);
void cf_lookup_finish(CfLookup *d);
// history[n-1] is the last delivered token. Room includes the anchor.
int cf_lookup_plan(CfLookup *d,const int *history,int n,int room,int vocab,int stop,int alt);
// Only target IDs up through the first correction or bonus are visible.
int cf_lookup_commit(CfLookup *d,int rows,int stop,int alt);
static inline int cf_lookup_take(CfLookup *d) {
    return d->cursor<d->available ? d->ready[d->cursor++] : -1;
}

// Borrow rows-1 guesses (without the anchor) and rows target predictions.
// Return the number of usable target rows, including any correction.
int cf_verified_rows(const int *draft,const int *target,int rows,int stop,int alternate);

// Bounded prompt lookup. history includes the anchor, draft excludes it.
int gpt_draft(const int *history,int n,int *draft,int capacity);

// A zero window requests a brief return to ordinary generation.
int cf_fit_prefix(const int *a,int n,const int *b,int m,int tile);
int cf_g4_batch(int pos,int remaining,int tile,int window);
int cf_g4_prefix(int same,int previous,int prompt,int tile,int ring);
int cf_g4_window(int width,int rows,int used);
int cf_g4_rows(const int *ids,int proposals,int room,int vocab);

// Count all committed target IDs, including corrections and bonuses.
// On Thor, keep packed DFlash2 at 1.5 committed tokens per tile.
// Marginal starts can recover before the next eight-tile check.
static inline int q_verify_fallback(int mtp,int packed,int tiles,int used,int *committed) {
    int window=4, limit=mtp ? 5 : 10;
    if (!mtp && packed) {
        window=8;
        limit=11;
    }
    *committed+=used;
    if (tiles%window) return 0;
    int stop=*committed<=limit;
    *committed=0;
    return stop;
}

// cost[1..max_rows] starts at zero. Delay only this width, in tokens.
int cf_draft_delay(int *cost,int rows,int useful,int micros);

typedef struct {
    int accepted;   // Draft positions whose staged state can be retained.
    int discard;    // Remaining staged positions to roll back.
    int emit;       // Publish target[0..<emit], including any correction.
    int finished;   // EOS or exhausted output budget.
} GreedyStep;

// target[0..count] contains target-selected token IDs, including the bonus.
// Only valid for greedy selection after applying the same masks and penalties.
// A correction or bonus token has no staged KV and becomes the next input.
int greedy_step(const int *draft, int count, const int *target, int target_count,
                int remaining, int eos, GreedyStep *step);
#endif
