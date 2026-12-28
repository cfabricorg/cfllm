#ifndef CFLLM_TIMING_H
#define CFLLM_TIMING_H
extern int quiet;
double seconds(void);
void report_rate(const char *source, double start, int count);
typedef struct {
    char line[65536];
    int used, generated;
} Usage;
void observe_usage(Usage *u, const char *data, int n);
#endif
