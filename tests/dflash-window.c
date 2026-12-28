// Feed identical synthetic target features into a full draft ring and a
// windowed ring. Exercise a cached prefix, wraparound and a partial tile.
#include "../src/models/dflash.h"
#include "../src/kernels/draft.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int compare(DFlash *a,DFlash *b,float *x,float *y) {
    int first[DFLASH_STEPS],second[DFLASH_STEPS],wide_a,wide_b;
    if (dflash_propose(a,NULL,42,DFLASH_STEPS,first,x,&wide_a) ||
        dflash_propose(b,NULL,42,DFLASH_STEPS,second,y,&wide_b)) return 1;
    return wide_a!=wide_b || memcmp(first,second,sizeof(first)) ||
           memcmp(x,y,Q_TILE*q_vocab()*sizeof(float));
}

int main(int argc,char **argv) {
    if (argc!=3 || q_load(argv[1]) || q_cuda() || dflash_load(argv[2])) return 1;
    DFlash *a=dflash_new(), *b=dflash_new();
    float *x=calloc(Q_TILE*q_vocab(),sizeof(float));
    float *y=calloc(Q_TILE*q_vocab(),sizeof(float));
    if (!a || !b || !x || !y) return 1;
    int prefix=DRAFT_WINDOW+64, end=prefix+DRAFT_WINDOW+23, skipped=0;
    for (int i=0; i<end; i+=Q_TILE) {
        int rows=end-i<Q_TILE ? end-i : Q_TILE;
        float *all=dflash_taps(a);
        float *live=dflash_prompt_taps(b,rows,i<prefix ? prefix : end);
        for (int j=0; j<rows*DFLASH_FEATURES; j++) all[j]=((j+i)%113-56)*0.03125f;
        if (dflash_append(a,rows)) return 1;
        if (!live) skipped+=rows;
        else {
            memcpy(live,all,rows*DFLASH_FEATURES*sizeof(float));
            if (dflash_append(b,rows)) return 1;
        }
        if (i+rows==prefix) {
            DFlash *copy=dflash_clone_prefix(b);
            if (!copy || compare(a,b,x,y)) return 1;
            dflash_free(b);
            b=copy;
        }
    }
    if (skipped!=80 || compare(a,b,x,y)) return 1;
    dflash_free(a);
    dflash_free(b);
    free(x);
    free(y);
    puts("DFlash2 window, prefix clone and draft logits match full evaluation");
    return 0;
}
