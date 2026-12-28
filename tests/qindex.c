#include "../src/models/qindex.h"
#include "../src/models/qwen4.h"
#include "../src/kernels/qwen4.h"
#include <stdio.h>
#include <math.h>

static int selection(int tokens) {
    int groups=tokens/Q_GROUP;
    float *keys=calloc(groups*128,sizeof(float)), *scores=malloc(groups*sizeof(float));
    int rows[Q_VISIBLE+1];
    float q[512]={0};
    q[0]=1;
    q[128]=-9;
    q[256]=2;
    q[384]=3;
    if (!keys || !scores) return 1;
    // The highest 512 groups are at the end. Include every incomplete tail.
    for (int i=0; i<groups; i++) keys[i*128]=i;
    rows[Q_VISIBLE]=-1;
    cf_qscore(q,keys,scores,groups);
    int count=q_select(tokens,scores,rows);
    if (count!=Q_BUDGET+tokens%Q_GROUP || rows[Q_VISIBLE]!=-1) return 1;
    for (int i=0; i<groups; i++) if (scores[i]!=i*6) return 1;
    for (int i=0; i<Q_BUDGET; i++)
        if (rows[i]!=(groups-1-i/Q_GROUP)*Q_GROUP+i%Q_GROUP) return 1;
    for (int i=Q_BUDGET; i<count; i++)
        if (rows[i]!=groups*Q_GROUP+i-Q_BUDGET) return 1;
    free(keys);
    free(scores);
    return 0;
}

int main(void) {
    for (int i=0; i<4; i++)
        if (selection(2052+i) || selection(Q_CONTEXT-i) || selection(Q_MAX_CONTEXT-i)) return 1;
    int rows[]={3,0,2};
    float scores[]={0,0,0}, gate[256]={0}, out[256], values[4*512];
    for (int i=0; i<4*512; i++) values[i]=i;
    cf_sparse_values(scores,values+256,gate,out,rows,3,0);
    for (int j=0; j<256; j++) if (fabs(out[j]-((5*512.0/3+256+j)/2))>0.0001) return 2;
    puts("Qwen4 compressed index selection, causal tails and sparse values passed through 1M positions");
    return 0;
}
