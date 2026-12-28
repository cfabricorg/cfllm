#include "speculative.h"
extern int cf_matching_prefix(const int *, const int *, int, int);

int greedy_step(const int *draft, int count, const int *target, int target_count,
                int remaining, int eos, GreedyStep *step) {
    if (!step || !target || count < 0 || target_count <= count ||
        remaining <= 0 || (count && !draft)) return -1;
    int limit = count < remaining ? count : remaining;
    int accepted = cf_matching_prefix(draft, target, limit, eos);
    int emitted = accepted;
    if (accepted < remaining && (!accepted || target[accepted-1] != eos)) emitted++;
    step->accepted = accepted;
    step->discard = count - accepted;
    step->emit = emitted;
    step->finished = emitted == remaining || target[emitted-1] == eos;
    return 0;
}
