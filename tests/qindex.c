#include "../src/models/qindex.h"
#include "../src/models/qwen4.h"
#include "../src/kernels/qwen4.h"
#include <stdio.h>
#include <math.h>

static int ranked_groups(void) {
    // Compare every selected row against a full sort, including ties
    // across the cutoff, adjacent floats and the last partial group.
    enum { N=4097 };
    float scores[N];
    Choice sorted[N];
    int rows[Q_VISIBLE+1],sizes[]={512,513,701,1324,4095,4096,4097};
    unsigned rng=123;
    for (int mode=0;mode<5;mode++) {
        for (int i=0;i<N;i++) {
            rng=rng*1664525u+1013904223u;
            scores[i]=mode==0 ? (i%2 ? -0.0f : 0.0f) :
                      mode==1 ? rng%9 : mode==2 ? 1.0f+(rng%8192)*0x1p-23f :
                      mode==3 ? (int)(rng%37)-18 : (rng>>8)*1e-5f;
        }
        for (int s=0;s<sizeof(sizes)/sizeof(sizes[0]);s++) {
            int n=sizes[s],tail=s%Q_GROUP;
            for (int i=0;i<n;i++) sorted[i]=(Choice){scores[i],i,0};
            qsort(sorted,n,sizeof(Choice),descending);
            rows[Q_BUDGET+tail]=-1;
            if (q_select(n*Q_GROUP+tail,scores,rows)!=Q_BUDGET+tail ||
                rows[Q_BUDGET+tail]!=-1) return 1;
            for (int i=0;i<Q_BUDGET;i++)
                if (rows[i]!=sorted[i/Q_GROUP].id*Q_GROUP+i%Q_GROUP) return 1;
            for (int i=0;i<tail;i++) if (rows[Q_BUDGET+i]!=n*Q_GROUP+i) return 1;
        }
    }
    return 0;
}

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

static int tile_selection(void) {
    enum { stride=515, pitch=Q_VISIBLE+1, pos=Q_VISIBLE-2 };
    float q[8*512]={0},keys[stride*128]={0},scores[8*stride]={0},ref[stride];
    int selected[8*pitch]={0},expected[Q_VISIBLE];
    for (int i=0;i<stride;i++) keys[i*128]=i%73-36;
    for (int r=0;r<8;r++) {
        q[r*512]=r%2 ? 1 : -1;
        if (r>=5) cf_qscore(q+r*512,keys,scores+r*stride,(pos+r+1)/4);
    }
    QIndexTile tile={q,keys,scores,selected,pos,2,5,8,stride,pitch};
    for (int lane=0;lane<3;lane++) q_index_rows(&tile,lane,3);
    for (int r=0;r<8;r++) {
        int *list=selected+r*pitch;
        if (r<2) { if (list[0]) return 1; continue; }
        cf_qscore(q+r*512,keys,ref,(pos+r+1)/4);
        int count=q_select(pos+r+1,ref,expected);
        if (list[0]!=count) return 1;
        for (int i=0;i<count;i++) if (list[i+1]!=expected[i]) return 1;
    }
    return 0;
}

int main(void) {
    if (ranked_groups() || tile_selection()) return 1;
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
