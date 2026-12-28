#ifndef CFLLM_EXUO_H
#define CFLLM_EXUO_H
#include <stddef.h>
// In-place [rows,8], nonnegative weights. Negative IDs denote padding.
void cf_budget_experts(float *weights, int *ids, int rows, float percent);
// Unique slots. Scores [rows,7,16], tokens [rows,7], IDs [slots,7,16].
// Set cached=0 to omit IDs and tokens. A positive row cost overrides thresholds.
void cf_dflash_width(const float *scores, const int *ids, const int *tokens,
                     const int *slots, const float *temps, int *widths,
                     int rows, int cached, float greedy, float sampled, float cost);

// Only a match through the fourth prediction would need a second target
// pass. Estimate survival from the corrected top 16 scores at each step.
// Packed target projections make eight rows cheaper relative to four.
// The threshold affects scheduling only. The target checks every ID.
static inline int cf_dflash_wide(const float *corrected,int packed) {
    int slot=0,width=0;
    float temp=0;
    cf_dflash_width(corrected,NULL,NULL,&slot,&temp,&width,1,0,packed ? 0.3f : 0.6f,0,0);
    return width>4;
}
#endif
