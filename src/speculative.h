#ifndef CFLLM_SPECULATIVE_H
#define CFLLM_SPECULATIVE_H

// Borrow rows-1 guesses (without the anchor) and rows target predictions.
// Return the number of usable target rows, including any correction.
int cf_verified_rows(const int *draft,const int *target,int rows,int stop,int alternate);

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
