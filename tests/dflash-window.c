// Feed identical synthetic target features into a full draft ring and a
// windowed ring. Exercise a cached prefix, wraparound and a partial tile.
#include "../src/models/dflash.h"
#include "../src/kernels/draft.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int dflash_host_filters;
int dflash_same_block(const DFlash *a,const DFlash *b,int rows);

static int compare(DFlash *a,DFlash *b,float *x,float *y) {
    int first[DFLASH_STEPS],second[DFLASH_STEPS],wide_a,wide_b;
    for (int n=1; n<=DFLASH_STEPS; n++) {
        dflash_host_filters=1;
        if (dflash_propose(a,NULL,42,n,first,x,&wide_a)) return 1;
        dflash_host_filters=0;
        if (dflash_propose(b,NULL,42,n,second,y,&wide_b)) return 1;
        if (!dflash_same_block(a,b,n+1) || wide_a!=wide_b || memcmp(first,second,n*sizeof(int)) ||
            memcmp(x,y,n*q_vocab()*sizeof(float))) {
            fprintf(stderr,"DFlash2 host and device blocks differ for %d proposals\n",n);
            return 1;
        }
    }
    return 0;
}

int main(int argc,char **argv) {
    if (argc!=3 || q_load(argv[1]) || q_cuda() || dflash_load(argv[2])) return 1;
    DFlash *a=dflash_new(), *b=dflash_new();
    float *x=calloc(Q_TILE*q_vocab(),sizeof(float));
    float *y=calloc(Q_TILE*q_vocab(),sizeof(float));
    if (!a || !b || !x || !y) return 1;
    if (compare(a,b,x,y)) return 1;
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
        if (i+rows==128 || i+rows==DRAFT_WINDOW) {
            DFlash *shorter=dflash_clone_prefix(a);
            if (!shorter || compare(a,shorter,x,y)) return 1;
            dflash_free(shorter);
        }
        if (i+rows==DRAFT_WINDOW) {
            // Start the proposals three slots before wrap. The filter
            // must still use the previous token across the ring boundary.
            DFlash *left=dflash_clone_prefix(a), *right=dflash_clone_prefix(a);
            if (!left || !right) return 1;
            memcpy(dflash_taps(left),all,5*DFLASH_FEATURES*sizeof(float));
            memcpy(dflash_taps(right),all,5*DFLASH_FEATURES*sizeof(float));
            if (dflash_append(left,5) || dflash_append(right,5) ||
                compare(left,right,x,y)) return 1;
            dflash_free(left);
            dflash_free(right);
        }
        if (i+rows==prefix) {
            DFlash *copy=dflash_clone_prefix(b);
            if (!copy || compare(a,copy,x,y)) return 1;
            dflash_free(b);
            b=copy;
        }
    }
    if (skipped!=80 || compare(a,b,x,y)) return 1;
    dflash_free(a);
    dflash_free(b);
    free(x);
    free(y);
    puts("DFlash2 proposal state, logits, ring wrap and prefix clones match the host path");
    return 0;
}
