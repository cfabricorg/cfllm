#include "../src/models/dflash.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int q_same_state(const QState *a,const QState *b);

// Force rejection in each of the three guesses. Reuse the same sequence
// across rounds so stale KV tails and wrapped PLE slots affect later logits.
int main(int argc,char **argv) {
    if (argc!=2 || q_load(argv[1]) || q_cuda()) return 1;
    QState *serial=q_new(), *batch=q_new();
    int vocab=q_vocab();
    float *scores=malloc(vocab*sizeof(float));
    float *block=malloc(Q_TILE*vocab*sizeof(float));
    float taps[Q_TILE*DFLASH_FEATURES], ref[Q_TILE*DFLASH_FEATURES];
    if (!serial || !batch || !scores || !block) return 1;
    int bad[]={1,-1,2,3}, result[Q_TILE];
    if (q_verify_tile(batch,bad,1,block,taps,result)>=0 ||
        q_verify_tile(batch,bad,Q_TILE+1,block,taps,result)>=0 ||
        q_verify_tile(batch,bad,Q_TILE,block,taps,result)>=0 || !q_same_state(serial,batch)) return 1;
    for (int rows=Q_TILE; rows>=2; rows--) for (int used=1; used<=rows; used++) {
        int ids[]={791,6864,315,9822}, expected[Q_TILE];
        for (int r=0; r<used; r++) {
            int best=q_step_tapped(serial,ids[r],1,scores,ref+r*DFLASH_FEATURES);
            if (best<0 || best==q_eos() || best==q_eos()+2) return 1;
            expected[r]=best;
            if (r+1<used) ids[r+1]=best;
            else if (used<rows) ids[used]=(best+1)%vocab;
        }
        if (rows<Q_TILE) {
            ids[rows]=-1;
            block[rows*vocab]=taps[rows*DFLASH_FEATURES]=123;
        }
        int got=q_verify_tile(batch,ids,rows,block,taps,result);
        if (rows<Q_TILE && (block[rows*vocab]!=123 || taps[rows*DFLASH_FEATURES]!=123)) return 1;
        if (got!=used || memcmp(result,expected,used*sizeof(int)) ||
            memcmp(taps,ref,used*DFLASH_FEATURES*sizeof(float)) ||
            memcmp(scores,block+(used-1)*vocab,vocab*sizeof(float)) ||
            !q_same_state(serial,batch)) {
            fprintf(stderr,"State or prediction mismatch after %d rows (got %d)\n",used,got);
            return 1;
        }
    }
    puts("Verified all commit lengths for 2..4 rows, recurrent and convolution state, live KV, PLE, logits and taps");
    q_free(serial);
    q_free(batch);
    free(scores);
    free(block);
    return 0;
}
