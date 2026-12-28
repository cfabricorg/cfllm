#include "../src/models/qtopk.h"
#include <stdio.h>

int main(void) {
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
