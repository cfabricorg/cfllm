#ifndef CFLLM_EXPERT_REPORTS_H
#define CFLLM_EXPERT_REPORTS_H
#include "vocabulary.h"

enum { EXPERT_CONTEXT=8192, EXPERT_LAYERS=256, EXPERT_WIDTH=256, EXPERT_K=8 };
enum { PHASE_ALL, PHASE_PROMPT, PHASE_DECODE };
typedef struct {
    int position,visit,layer,count;
    unsigned char ids[EXPERT_K];
    float weights[EXPERT_K];
} ExpertRoute;

typedef struct {
    const Vocabulary *vocab;
    const int *width;
    int k,positions,visits[EXPERT_CONTEXT],tokens[EXPERT_CONTEXT];
    int prompt,generate,phase,mass;
    const char *capability;
    int focused,synthetic,brief,chat,prefix,calls;
    ExpertRoute *routes;
    int count,capacity,bad;
} ExpertLog;

enum { VOCABULARY, TIMELINE, USAGE, PAIRS, TRANSITIONS, EXPERT_REPORT };
enum { BY_HITS, BY_OVERLAP, BY_LIFT };
typedef struct { int layer,expert,limit,minimum,sort; } ExpertFilter;

void expert_record(ExpertLog *log,int position,int layer,int token,const int *ids,const float *weights,int count);
int expert_window(ExpertLog *log);
void expert_header(const ExpertLog *log);
int expert_render(ExpertLog *log,const ExpertFilter *filter,int view);
#endif
