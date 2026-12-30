#include "../src/models/dflash.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int q_same_state(const QState *a,const QState *b);

// A target-only comparison cannot detect a stale MTP row. Compare every
// draft logit against serial prefill, including after a forced rejection.
static int mtp_case(QState *prefix,int *ids,float *ref,float *block) {
    QState *serial=q_new(), *batch=q_clone_prefix(prefix,1);
    if (!serial || !batch || q_mtp_start(serial)) return 1;
    if (q_mtp_append(batch,ids+1,8)) return 1;
    for (int i=0; i<10; i++) {
        if (q_step(serial,ids[i],0,NULL)<0 ||
            q_mtp_append(serial,ids+i+1,i<9)) return 1;
    }
    if (q_tile(batch,ids+8,2,0,NULL,NULL)<0 || q_mtp_append(batch,ids+9,1)) return 1;
    int anchor=791;
    int lengths[]={1,2,1,2,0};
    for (int r=0; r<5; r++) {
        int a,b;
        if (!q_same_state(serial,batch) || q_mtp_propose(serial,anchor,&a,ref) ||
            q_mtp_propose(batch,anchor,&b,block) || a!=b ||
            memcmp(ref,block,q_vocab()*sizeof(float))) {
            fprintf(stderr,"MTP prefix or prediction mismatch in round %d\n",r);
            return 1;
        }
        int n=lengths[r];
        if (!n) break;
        int first=q_step(serial,anchor,1,ref);
        if (first<0 || first==q_eos() || first==q_eos()+2 ||
            q_mtp_append(serial,&first,n-1)) return 1;
        int input[]={anchor,n==1 ? (first+1)%q_vocab() : first}, result[2];
        int last=first;
        if (n==2) {
            last=q_step(serial,first,1,ref);
            if (last<0 || q_mtp_append(serial,NULL,0)) return 1;
        }
        if (q_verify_tile(batch,input,2,block,NULL,result)!=n ||
            first!=result[0] || last!=result[n-1] ||
            memcmp(ref,block+(n-1)*q_vocab(),q_vocab()*sizeof(float)) ||
            q_mtp_append(batch,result,n-1)) return 1;
        anchor=last;
    }
    q_free(serial);
    q_free(batch);
    return 0;
}

static int mtp_verify(void) {
    int ids[]={791,6864,315,9822,23,123,271,584,915,215};
    QState *prefix=q_new();
    float *scores=malloc(3*q_vocab()*sizeof(float));
    if (!prefix || !scores || q_mtp_load() || q_mtp_start(prefix) ||
        q_tile(prefix,ids,8,0,NULL,NULL)<0) return 1;
    if (mtp_case(prefix,ids,scores,scores+q_vocab())) return 1;
    // Vary the very first ID beyond the snapshot, which shifts into row 7.
    ids[8]=1042;
    if (mtp_case(prefix,ids,scores,scores+q_vocab())) return 1;
    free(scores);
    q_free(prefix);
    puts("MTP cached and serial logits match across boundary changes, rejections and bonuses");
    return 0;
}

// Deliberately choose a non-argmax token. One selector call corresponds
// to one RNG draw, including the first correction or the final bonus.
typedef struct { int calls; float *base; } Picks;
static int select_test(void *ctx,int best,const float *scores) {
    Picks *p=ctx;
    if (scores!=p->base+p->calls*q_vocab()) return -1;
    p->calls++;
    int id=(best+7)%q_vocab();
    return id==q_eos() || id==q_eos()+2 ? 42 : id;
}

// Reject after the first head tile. Neither a rejected suffix nor the
// wrapped convolution and index rings may affect the next attempt.
static int history_case(QState *batch,QState *serial,float *scores,float *block) {
    enum { ROWS=2*Q_TILE+1 };
    int ids[ROWS]={791}, result[ROWS], expected[ROWS];
    float taps[ROWS*DFLASH_FEATURES], ref[ROWS*DFLASH_FEATURES];
    QState *prefix=q_clone_prefix(batch,0);
    if (!prefix) return 1;
    for (int r=0;r<ROWS;r++) {
        int id=q_step_tapped(serial,ids[r],1,scores,ref+r*DFLASH_FEATURES);
        if (id<0 || id==q_eos() || id==q_eos()+2) return 1;
        expected[r]=id;
        if (r+1<ROWS) ids[r+1]=id;
    }
    ids[ROWS-1]=(ids[ROWS-1]+1)%q_vocab();
    if (q_verify_history(batch,ids,ROWS,block,taps,result,NULL,NULL)!=0 || !q_same_state(batch,prefix)) return 1;
    q_free(prefix);
    ids[ROWS-1]=expected[ROWS-2];
    if (q_verify_history(batch,ids,ROWS,block,taps,result,NULL,NULL)!=ROWS ||
        memcmp(result,expected,sizeof(result)) || memcmp(ref,taps,sizeof(ref)) ||
        memcmp(block,scores,q_vocab()*sizeof(float)) || !q_same_state(serial,batch)) return 1;
    puts("Long history rejection and full commit match serial state, predictions and taps");
    return 0;
}

static int verify(void);

static void *verify_worker(void *warm) {
    if (q_worker_start(warm) || verify()) return NULL;
    return q_worker_detach();
}

int main(int argc,char **argv) {
    int mtp=argc==3 && !strcmp(argv[2],"--mtp");
    int tiled=argc==3 && !strcmp(argv[2],"--tensor-cores");
    if ((!mtp && !tiled && argc!=2) || q_load(argv[1]) || q_cuda()) return 1;
    if (mtp) return mtp_verify();
    if (!tiled) return verify();

    // Warm up on the startup thread. Run the entire Tensor Core check on
    // the serving thread with the same decoder and a new per-thread stream.
    if (q_prepare_tiles()) return 1;
    QState *s=q_new();
    if (!s || q_step(s,42,0,NULL)<0) return 1;
    q_free(s);
    QWorker *warm=q_worker_detach();
    pthread_t id;
    void *returned=NULL;
    if (!warm || q_worker_detach() || pthread_create(&id,NULL,verify_worker,warm)) return 1;
    return pthread_join(id,&returned) || returned!=warm;
}

// Force rejection in each of the seven guesses. Reuse the same sequence
// across rounds so stale KV tails and wrapped PLE slots affect later logits.
static int verify(void) {
    QState *serial=q_new(), *batch=q_new();
    int vocab=q_vocab();
    float *scores=malloc(Q_TILE*vocab*sizeof(float));
    float *block=malloc(Q_TILE*vocab*sizeof(float));
    float taps[Q_TILE*DFLASH_FEATURES], ref[Q_TILE*DFLASH_FEATURES];
    if (!serial || !batch || !scores || !block) return 1;
    int bad[Q_TILE]={1,-1,2,3}, result[Q_TILE];
    if (q_verify_tile(batch,bad,1,block,taps,result)>=0 ||
        q_verify_tile(batch,bad,Q_TILE+1,block,taps,result)>=0 ||
        q_verify_tile(batch,bad,Q_TILE,block,taps,result)>=0 || !q_same_state(serial,batch)) return 1;
    // Grow the worker replay buffer twice, then reuse it with smaller
    // strides. Check rejection and full acceptance at every width.
    const int widths[]={2,4,8,7,6,5,3};
    for (int i=0; i<Q_TILE-1; i++) for (int used=1; used<=widths[i]; used++) {
        int rows=widths[i];
        int ids[]={791,6864,315,9822,23,123,271,584}, expected[Q_TILE];
        int scored=(used<rows && used%2) || (rows==7 && used==rows);
        Picks serial_picks={0,scores},batch_picks={0,block};
        for (int r=0; r<used; r++) {
            int best=q_step_tapped(serial,ids[r],1,scores+r*vocab,ref+r*DFLASH_FEATURES);
            if (best>=0 && scored) best=select_test(&serial_picks,best,scores+r*vocab);
            if (best<0 || best==q_eos() || best==q_eos()+2) return 1;
            expected[r]=best;
            if (r+1<used) ids[r+1]=best;
            else if (used<rows) ids[used]=(best+1)%vocab;
        }
        if (rows<Q_TILE) {
            ids[rows]=-1;
            block[rows*vocab]=taps[rows*DFLASH_FEATURES]=123;
        }
        // Sampled DFlash needs the committed features even on a correction.
        // Prompt lookup uses the same selector without a feature buffer.
        int features=!scored || used>1 || rows==2;
        int got=scored ? q_verify_scored(batch,ids,rows,block,features ? taps : NULL,result,select_test,&batch_picks)
                       : q_verify_tile(batch,ids,rows,block,taps,result);
        if (scored && batch_picks.calls!=used) return 1;
        if (rows<Q_TILE && (block[rows*vocab]!=123 || taps[rows*DFLASH_FEATURES]!=123)) return 1;
        if (got!=used || memcmp(result,expected,used*sizeof(int)) ||
            (features && memcmp(taps,ref,used*DFLASH_FEATURES*sizeof(float))) ||
            memcmp(scores,block,used*vocab*sizeof(float)) ||
            !q_same_state(serial,batch)) {
            fprintf(stderr,"State or prediction mismatch after %d rows (got %d)\n",used,got);
            return 1;
        }
        // A full wide commit exchanges buffers with the worker. A cloned
        // prefix must stay independent when the next trial reuses scratch.
        if (rows==Q_TILE && used==rows) {
            QState *copy=q_clone_prefix(batch,0);
            if (!copy || !q_same_state(serial,copy)) return 1;
            q_free(batch);
            batch=copy;
        }
    }
    if (q_prompt_enabled(batch) && history_case(batch,serial,scores,block)) return 1;
    puts("Verified all commit lengths for 2..8 rows, recurrent and convolution state, live KV, PLE, logits and taps");
    q_free(serial);
    q_free(batch);
    // Reuse a dirty decoder, then allocate an independent, fresh reference.
    // Both must start empty and agree after writing the first new KV row.
    batch=q_new();
    serial=q_new();
    if (!batch || !serial || batch==serial || !q_same_state(serial,batch) ||
        q_target_vocab(batch) || q_draft_vocab(batch)) return 1;
    int fresh=q_step(serial,42,1,scores);
    if (fresh<0 || q_step(batch,42,1,block)!=fresh ||
        memcmp(scores,block,vocab*sizeof(float)) || !q_same_state(serial,batch)) return 1;
    q_free(serial);
    q_free(batch);
    free(scores);
    free(block);
    return 0;
}
