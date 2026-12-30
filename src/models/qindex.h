#ifndef CFLLM_QINDEX_H
#define CFLLM_QINDEX_H
#include "qtopk.h"
#include "../kernels/qwen4.h"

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

// Rows before 'ready' still need Chapel scoring. Later rows already
// have scores from Metal. Each lane owns its own score and output rows.
typedef struct {
    const float *queries,*keys;
    float *scores;
    int *selected;
    int pos,begin,ready,end,stride,pitch;
} QIndexTile;

static void q_index_rows(void *data,int lane,int lanes) {
    QIndexTile *tile=data;
    for (int r=tile->begin+lane;r<tile->end;r+=lanes) {
        float *scores=tile->scores+r*tile->stride;
        int *list=tile->selected+r*tile->pitch;
        int tokens=tile->pos+r+1;
        if (r<tile->ready) cf_qscore(tile->queries+r*512,tile->keys,scores,tokens/Q_GROUP);
        list[0]=q_select(tokens,scores,list+1);
    }
}
#endif
