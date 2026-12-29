#ifndef CFLLM_EXPERT_REPORTS_H
#define CFLLM_EXPERT_REPORTS_H
#include "vocabulary.h"

enum { EXPERT_CONTEXT=8192, EXPERT_LAYERS=256, EXPERT_WIDTH=256, EXPERT_K=8 };
typedef struct {
    int position,visit,layer,count;
    unsigned char ids[EXPERT_K];
    float weights[EXPERT_K];
} ExpertRoute;

typedef struct {
    const Vocabulary *vocab;
    const int *width;
    int k,positions,visits[EXPERT_CONTEXT],tokens[EXPERT_CONTEXT];
    ExpertRoute *routes;
    int count,capacity,bad;
} ExpertLog;

typedef struct { int layer,expert,limit; } ExpertFilter;

void expert_record(ExpertLog *log,int position,int layer,int token,const int *ids,const float *weights,int count);
int expert_timeline(ExpertLog *log,const ExpertFilter *filter);
#endif
