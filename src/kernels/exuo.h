#ifndef CFLLM_EXUO_H
#define CFLLM_EXUO_H
// In-place [rows,8], nonnegative weights. Negative IDs denote padding.
void cf_budget_experts(float *weights, int *ids, int rows, float percent);
// Unique slots. Scores [rows,7,16], tokens [rows,7], IDs [slots,7,16].
// Set cached=0 to omit IDs and tokens. A positive row cost overrides thresholds.
void cf_dflash_width(const float *scores, const int *ids, const int *tokens,
                     const int *slots, const float *temps, int *widths,
                     int rows, int cached, float greedy, float sampled, float cost);
#endif
