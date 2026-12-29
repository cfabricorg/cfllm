#include "../src/models/qtopk.h"
#include "../src/models/qroute.h"
#include <stdio.h>

// Equal scores put four winners exactly on the 50 percent boundary
// and six on the 75 percent boundary. Ties must favor the lower ID.
static int router(void) {
    float x[10]={0}, weights[8];
    int ids[8];
    int percent[]={0,50,51,75,76,99}, expected[]={8,4,6,6,8,8};
    for (int i=0; i<6; i++) {
        int n=select_experts(percent[i],10,x,ids,weights);
        if (n!=expected[i]) return 1;
        for (int j=0; j<n; j++)
            if (ids[j]!=j || weights[j]!=1.0f/n) return 1;
    }
    x[9]=INFINITY;
    if (select_experts(0,10,x,ids,weights)!=0) return 1;
    x[9]=0;
    x[0]=x[2]=-INFINITY;
    if (select_experts(0,10,x,ids,weights)!=8 || normalize_route(weights,4)) return 1;
    for (int j=0;j<4;j++) if (ids[j]!=(j ? j+2 : 1) || weights[j]!=0.25f) return 1;
    x[0]=x[2]=0;
    x[9]=x[7]=x[6]=x[5]=12;
    if (select_experts(82,10,x,ids,weights)!=4 || ids[0]!=5 || ids[3]!=9) return 1;
    x[2]=x[3]=12;
    if (select_experts(82,10,x,ids,weights)!=6 || ids[0]!=2 || ids[5]!=9) return 1;
    return select_experts(0,10,x,ids,weights)!=8;
}

int main(void) {
    if (router()) { puts("Qwen4 router mass or order mismatch"); return 1; }
    enum { N=4099 };
    float scores[N];
    Choice sorted[N], top[N];
    int widths[]={1,2,20,511,512,N-1,N};
    unsigned rng=123;
    for (int mode=0; mode<4; mode++) {
        for (int i=0; i<N; i++) {
            rng=rng*1664525u+1013904223u;
            scores[i]=mode==0 ? 1 : mode==1 ? i : mode==2 ? -i : (int)(rng%101)-50;
            sorted[i].score=scores[i];
            sorted[i].id=i;
            sorted[i].mass=0;
        }
        // Match a full sort at every router width, including tied cutoffs.
        for (int n=8; n<=256; n++) {
            Choice rank[256];
            int ids[8];
            float weights[8];
            for (int i=0; i<n; i++) rank[i]=sorted[i];
            qsort(rank,n,sizeof(Choice),descending);
            if (select_experts(0,n,scores,ids,weights)!=8) return 1;
            double sum=0;
            for (int i=0; i<8; i++) {
                if (ids[i]!=rank[i].id) return 1;
                sum+=exp(rank[i].score-rank[0].score);
            }
            for (int i=0; i<8; i++)
                if (weights[i]!=(float)(exp(rank[i].score-rank[0].score)/sum)) return 1;
        }
        qsort(sorted,N,sizeof(Choice),descending);
        for (int j=0; j<7; j++) {
            int k=widths[j];
            top_choices(top,scores,N,k);
            for (int i=0; i<k; i++) {
                if (top[i].id!=sorted[i].id || top[i].score!=sorted[i].score) {
                    fprintf(stderr,"top-k mismatch mode=%d k=%d rank=%d\n",mode,k,i);
                    return 1;
                }
            }
        }
    }
    puts("Qwen4 top-k matches full sorting including tied scores");
    return 0;
}
