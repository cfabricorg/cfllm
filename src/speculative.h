#ifndef CFLLM_SPECULATIVE_H
#define CFLLM_SPECULATIVE_H

// Borrow rows-1 guesses (without the anchor) and rows target predictions.
// Return the number of usable target rows, including any correction.
int cf_verified_rows(const int *draft,const int *target,int rows,int stop,int alternate);

// Count all committed target IDs, including corrections and bonuses.
// Packed DFlash2 costs about 1.6 serial steps per tile on Thor. Give it
// eight tiles so a difficult opening can recover before disabling drafts.
static inline int q_verify_fallback(int mtp,int packed,int tiles,int used,int *committed) {
    int window=4, limit=mtp ? 5 : 10;
    if (!mtp && packed) {
        window=8;
        limit=13;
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
