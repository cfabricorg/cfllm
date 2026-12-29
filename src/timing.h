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

void report_chat_rates(const char *source,const GenerationTiming *t,int cached,
                       double start,int count);

static inline void generation_timing(GenerationTiming *t,int prompt,int cached,
        int generated,int replay,double start,double first,double last) {
    int skip=replay ? replay : 1;
    t->prompt_n=prompt-cached;
    t->predicted_n=generated>skip ? generated-skip : 0;
    t->prompt_ms=first>start ? (first-start)*1000 : 0;
    t->predicted_ms=t->predicted_n && last>first ? (last-first)*1000 : 0;
    t->predicted_per_second=t->predicted_ms>0 ? t->predicted_n*1000.0/t->predicted_ms : 0;
}

// Only isolated benchmarks and the single interactive chat loop collect
// these counters. Concurrent server workers leave the pointer unset.
typedef struct {
    int calls,useful,skipped;
    double us;
} Verification;
enum { BENCH_ROWS=64 };
typedef struct {
    GenerationTiming timing;
    int generated,proposed,accepted;
    double load_s;
    long estimate;
    Verification widths[BENCH_ROWS+1];
    int cached,mtp,dflash;
} BenchStats;
extern BenchStats *bench_stats;

static inline void bench_verify(BenchStats *s,int offered,int rows,int used,double us) {
    if (!s || rows<1 || used<1) return;
    s->proposed+=rows-1;
    s->accepted+=used-1;
    if (rows>BENCH_ROWS) return;
    Verification *v=s->widths+rows;
    v->calls++;
    v->useful+=used;
    v->skipped+=offered+1-rows;
    v->us+=us;
}

static inline void bench_verified(int prompt,int cached,int generated,int verified,
                                  double start,double first,double last) {
    if (!bench_stats) return;
    bench_stats->generated=generated;
    generation_timing(&bench_stats->timing,prompt,cached,generated,verified,start,first,last);
}

static inline void bench_tokens(int prompt,int generated,double start,double first,double last) {
    bench_verified(prompt,0,generated,0,start,first,last);
}

typedef struct {
    char line[65536];
    int used, generated;
} Usage;
void observe_usage(Usage *u, const char *data, int n);
#endif
