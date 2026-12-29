#ifndef CFLLM_QROUTE_H
#define CFLLM_QROUTE_H
#include <math.h>

static inline void insert_expert(float *ranked,int *top,float score,int i,int j) {
    while (j>0 && score>ranked[j-1]) {
        top[j]=top[j-1];
        ranked[j]=ranked[j-1];
        j--;
    }
    top[j]=i;
    ranked[j]=score;
}

static inline int normalize_route(float *weights,int count) {
    double sum=0;
    for (int j=0;j<count;j++) sum+=weights[j];
    if (!(sum>0) || !isfinite(sum)) return 1;
    for (int j=0;j<count;j++) weights[j]/=sum;
    return 0;
}

// Caller validates 8..256 scores. Ties favor lower IDs. Zero percent
// preserves the full top eight. Otherwise keep the smallest even prefix
// of at least four covering the requested fraction of their softmax mass.
// Only the returned prefix of top and weights may be consumed.
static int select_experts(int percent,int count,const float *scores,int *top,float *weights) {
    // Keep the eight scores in rank order to avoid reloading them through
    // the ID array on every comparison and again during normalization.
    float ranked[8];
    for (int i=0; i<8; i++) insert_expert(ranked,top,scores[i],i,i);
    // Strict improvement preserves earlier IDs at the eighth-place tie.
    float cutoff=ranked[7];
    for (int i=8; i<count; i++) {
        float score=scores[i];
        if (!(score>cutoff)) continue;
        insert_expert(ranked,top,score,i,7);
        cutoff=ranked[7];
    }
    if (!isfinite(ranked[0])) return 0;
    double mass[8], sum=1, four=0, six=0;
    mass[0]=1;
    for (int k=1; k<8; k++) {
        mass[k]=exp(ranked[k]-ranked[0]);
        sum+=mass[k];
        if (k==3) four=sum;
        if (k==5) six=sum;
    }
    if (!(sum>=1.0 && sum<=8.0)) return 0;
    int keep=8;
    if (percent) {
        double need=sum*percent/100.0;
        if (four>=need) { keep=4; sum=four; }
        else if (six>=need) { keep=6; sum=six; }
    }
    for (int k=0; k<keep; k++) weights[k]=mass[k]/sum;
    return keep;
}

#endif
