#ifndef CFLLM_QINDEX_H
#define CFLLM_QINDEX_H
#include "qtopk.h"

// One key summarizes four consecutive tokens. Keep the uncompressed causal
// tail as well as the best 512 whole groups, shared by all attention heads.
enum { Q_GROUP=4, Q_BUDGET=2048, Q_VISIBLE=Q_BUDGET+Q_GROUP-1 };
static int q_select(int tokens,const float *scores,int *rows) {
    int groups=tokens/Q_GROUP;
    Choice best[Q_BUDGET/Q_GROUP];
    top_choices(best,scores,groups,Q_BUDGET/Q_GROUP);
    for (int i=0; i<Q_BUDGET; i++) rows[i]=best[i/Q_GROUP].id*Q_GROUP+i%Q_GROUP;
    int count=Q_BUDGET;
    for (int i=groups*Q_GROUP; i<tokens; i++) rows[count++]=i;
    return count;
}
#endif
