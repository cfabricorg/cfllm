#ifndef CFLLM_ATTENTION_H
#define CFLLM_ATTENTION_H
// One row per query. Each offset selects both 256-wide KV heads at that
// time step. A split stores a 256-wide weighted sum, peak and mass.
#define ATTENTION_STRIDE 2052
#define ATTENTION_SPLIT 16
#define ATTENTION_PARTIAL 264
#endif
