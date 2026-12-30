#ifndef CFLLM_QINDEX_H
#define CFLLM_QINDEX_H
#include "qtopk.h"
#include "../kernels/qwen4.h"
#include <string.h>

// One key summarizes four consecutive tokens. Keep the uncompressed causal
// tail as well as the best 512 whole groups, shared by all attention heads.
enum { Q_GROUP=4, Q_BUDGET=2048, Q_VISIBLE=Q_BUDGET+Q_GROUP-1 };

// The index sums four rectified dot products. Nonnegative FP32 bit
// patterns sort like their values. Stable byte passes starting in group
// order keep the earliest group first on ties, including at the cutoff.
// Keep the 52 KiB scratch in its own frame. Inlining the four passes
// into the caller spills the scatter loop's indices on ARM64.
enum { Q_RADIX_GROUPS=4096 };
static __attribute__((noinline)) int q_rank_groups(int groups,const float *scores,int *rows) {
    int a[Q_RADIX_GROUPS],b[Q_RADIX_GROUPS];
    int *src=a,*dst=b;
    int counts[4][256]={0};
    unsigned keys[Q_RADIX_GROUPS];
    memcpy(keys,scores,groups*sizeof(float));
    for (int i=0;i<groups;i++) {
        unsigned key=keys[i];
        if (key>>31) return 0;
        counts[0][key&255]++;
        counts[1][(key>>8)&255]++;
        counts[2][(key>>16)&255]++;
        counts[3][key>>24]++;
        src[i]=i;
    }
    for (int shift=0;shift<32;shift+=8) {
        int *offsets=counts[shift/8];
        int start=0;
        for (int i=255;i>=0;i--) {
            int count=offsets[i];
            offsets[i]=start;
            start+=count;
        }
        for (int i=0;i<groups;i++) {
            int id=src[i];
            unsigned key=keys[id];
            dst[offsets[(key>>shift)&255]++]=id;
        }
        int *tmp=src;
        src=dst;
        dst=tmp;
    }
    for (int i=0;i<Q_BUDGET/Q_GROUP;i++) {
        int base=src[i]*Q_GROUP;
        for (int j=0;j<Q_GROUP;j++) rows[i*Q_GROUP+j]=base+j;
    }
    return 1;
}

static int q_select(int tokens,const float *scores,int *rows) {
    int groups=tokens/Q_GROUP;
    if (groups>Q_RADIX_GROUPS || !q_rank_groups(groups,scores,rows)) {
        Choice best[Q_BUDGET/Q_GROUP];
        top_choices(best,scores,groups,Q_BUDGET/Q_GROUP);
        for (int i=0;i<Q_BUDGET/Q_GROUP;i++) {
            int base=best[i].id*Q_GROUP;
            for (int j=0;j<Q_GROUP;j++) rows[i*Q_GROUP+j]=base+j;
        }
    }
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
