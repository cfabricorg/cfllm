#ifndef CFLLM_QROUTE_H
#define CFLLM_QROUTE_H
#include <math.h>

// Caller validates 8..256 scores. Ties favor lower IDs. Zero percent
// preserves the full top eight. Otherwise keep the smallest even prefix
// of at least four covering the requested fraction of their softmax mass.
// Only the returned prefix of top and weights may be consumed.
static int select_experts(int percent,int count,const float *scores,int *top,float *weights) {
    for (int i=0; i<count; i++) {
        int j=i<8 ? i : 8;
        while (j>0 && scores[i]>scores[top[j-1]]) {
            if (j<8) top[j]=top[j-1];
            j--;
        }
        if (j<8) top[j]=i;
    }
    double mass[8], sum=0, four=0, six=0;
    for (int k=0; k<8; k++) {
        mass[k]=exp(scores[top[k]]-scores[top[0]]);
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
