#include "speculative.h"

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
