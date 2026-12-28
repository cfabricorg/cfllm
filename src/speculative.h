#ifndef CFLLM_SPECULATIVE_H
#define CFLLM_SPECULATIVE_H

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
