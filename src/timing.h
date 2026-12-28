#ifndef CFLLM_TIMING_H
#define CFLLM_TIMING_H
extern int quiet;
double seconds(void);
void report_rate(const char *source, double start, int count);

// Prefill predicts token one. A resumed decode starts at the end of the
// replay instead. Count only newly predicted tokens in the decode rate.
typedef struct {
    int prompt_n, predicted_n;
    double prompt_ms, predicted_ms, predicted_per_second;
} GenerationTiming;

static inline void generation_timing(GenerationTiming *t,int prompt,int cached,
        int generated,int replay,double start,double first,double last) {
    int skip=replay ? replay : 1;
    t->prompt_n=prompt-cached;
    t->predicted_n=generated>skip ? generated-skip : 0;
    t->prompt_ms=first>start ? (first-start)*1000 : 0;
    t->predicted_ms=t->predicted_n && last>first ? (last-first)*1000 : 0;
    t->predicted_per_second=t->predicted_ms>0 ? t->predicted_n*1000.0/t->predicted_ms : 0;
}

typedef struct {
    char line[65536];
    int used, generated;
} Usage;
void observe_usage(Usage *u, const char *data, int n);
#endif
