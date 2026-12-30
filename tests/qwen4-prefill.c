#include "../src/models/dflash.h"
#include "../src/timing.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int q_same_state(const QState *a,const QState *b);

static int compare(QState *serial,QState *batch,const int *ids,int n,float *a,float *b) {
    float ref[Q_TILE*DFLASH_FEATURES], taps[Q_TILE*DFLASH_FEATURES];
    double start=seconds();
    int best=-1;
    for (int i=0; i<n; i++) {
        best=q_step_tapped(serial,ids[i],i==n-1,a,n<=Q_TILE ? ref+i*DFLASH_FEATURES : NULL);
        if (best<0) return 1;
    }
    double mid=seconds();
    int got=n<=Q_TILE ? q_tile(batch,ids,n,1,b,taps) : q_prefill(batch,ids,n,b);
    double end=seconds();
    if ((n<=Q_TILE && memcmp(ref,taps,n*DFLASH_FEATURES*sizeof(float))) ||
        got!=best || memcmp(a,b,q_vocab()*sizeof(float)) || !q_same_state(serial,batch)) {
        fprintf(stderr,"prefill mismatch for %d tokens, best %d vs %d\n",n,best,got);
        return 1;
    }
    if (q_on_cuda()) {
        QState *copy=q_clone_prefix(batch,0);
        if (!copy || !q_has_prediction(copy)) return 1;
        memset(b,0,q_vocab()*sizeof(float));
        if (q_rescore(copy,b,0)!=best || memcmp(a,b,q_vocab()*sizeof(float)) ||
            !q_same_state(copy,batch) || q_step(copy,ids[0],0,NULL)<0 ||
            q_has_prediction(copy) || q_rescore(copy,b,0)>=0) return 1;
        q_free(copy);
    }
    printf("%s %d prompt tokens, serial %.2f tok/s, batched %.2f tok/s, identical logits and state\n",
           q_backend(),n,n/(mid-start),n/(end-mid));
    return 0;
}

// Compare the wide schedule against ordinary eight-row calls including
// every draft feature. Then check every logit after a partial tile.
static int prompt(QState *s,const int *ids,int rows,float *a,float *b) {
    QState *ref=q_clone_prefix(s,0);
    float *expected=malloc(rows*DFLASH_FEATURES*sizeof(float));
    float *got=malloc(rows*DFLASH_FEATURES*sizeof(float));
    if (!ref || !expected || !got || !q_prompt_enabled(s)) return 1;
    int tokens[Q_PROMPT_MAX];
    for (int i=0;i<rows;i++) tokens[i]=ids[i%16];
    // A follow-up can start at any position. Compare with the old
    // schedule that split at the next absolute eight-token boundary.
    int best=-1;
    for (int i=0;i<rows;) {
        int n=Q_TILE-q_position(ref)%Q_TILE;
        if (n>rows-i) n=rows-i;
        best=q_tile(ref,tokens+i,n,i+n==rows,a,expected+i*DFLASH_FEATURES);
        if (best<0) return 1;
        i+=n;
    }
    if (q_prompt_block(s,tokens,rows,got,b)!=best || !q_same_state(ref,s) ||
        memcmp(a,b,q_vocab()*sizeof(float)) || !q_has_prediction(s) ||
        memcmp(expected,got,rows*DFLASH_FEATURES*sizeof(float)) ||
        q_tile(ref,ids,3,1,a,NULL)<0 || q_tile(s,ids,3,1,b,NULL)<0 ||
        memcmp(a,b,q_vocab()*sizeof(float)) || !q_same_state(ref,s)) {
        fprintf(stderr,"wide prompt mismatch at %d tokens\n",q_position(s));
        return 1;
    }
    printf("%d prompt rows, identical state, draft features and continuation logits\n",rows);
    q_free(ref);
    free(expected);
    free(got);
    return 0;
}

int main(int argc,char **argv) {
    if (argc<2 || q_load(argv[1])) return 1;
    if (argc>2) {
        if (strcmp(argv[2],"--cuda") || q_cuda()) return 1;
        if (argc>=4 && !strcmp(argv[3],"--tensor-cores") && q_prepare_tiles()) return 1;
        q_threads(4);
    } else q_threads(8);
    QState *serial=q_new(), *batch=q_new();
    float *a=malloc(q_vocab()*sizeof(float)), *b=malloc(q_vocab()*sizeof(float));
    if (!serial || !batch || !a || !b) return 1;
    int ids[]={791,6864,315,9822,374,12395,13,198,785,220,17,10,17,28,19,13};
    if (argc>=4 && !strcmp(argv[argc-1],"--boundary")) {
        // A complete dense prefix, then three dense queries followed by
        // five sparse queries. The serial path changes layout mid-tile.
        for (int i=0; i<2048; i+=Q_TILE) {
            // Cross into sparse attention in a five-row tail, then
            // repeat with a full block from the same dense prefix.
            if (i==2016 && q_prompt_enabled(serial)) {
                int lengths[]={2048-i+5,Q_PROMPT_MAX};
                for (int j=0;j<2;j++) {
                    QState *early=q_clone_prefix(serial,0);
                    if (!early || prompt(early,ids,lengths[j],a,b)) return 1;
                    q_free(early);
                }
            }
            if (q_tile(serial,ids+(i/8%2)*8,Q_TILE,0,NULL,NULL)<0) return 1;
        }
        q_free(batch);
        batch=q_clone_prefix(serial,0);
        if (batch && q_prompt_enabled(serial)) {
            if (prompt(serial,ids,Q_PROMPT_MAX,a,b)) return 1;
            q_free(serial);
            serial=q_clone_prefix(batch,0);
        }
        if (!serial || !batch || compare(serial,batch,ids,8,a,b) ||
            compare(serial,batch,ids+8,8,a,b)) return 1;
        puts("Dense to sparse transition and following tile agree with serial");
        free(a);
        free(b);
        q_free(serial);
        q_free(batch);
        return 0;
    }
    int bad[]={1,-1};
    if (q_prefill(batch,bad,2,b)>=0 || q_prefill(batch,ids,0,b)>=0 ||
        q_prefill(batch,ids,Q_CONTEXT+1,b)>=0 || !q_same_state(serial,batch)) return 1;
    ids[7]=q_eos();
    // An eight-row tile ends with EOS. The next tile crosses the PLE ring
    // and must reset the second n-gram predecessor exactly as serial does.
    int sizes[]={4,5,2,3,1,8,7,16,16,16};
    for (int i=0; i<(argc>2 ? 10 : 5); i++)
        if (compare(serial,batch,ids,sizes[i],a,b)) return 1;
    if (q_prompt_enabled(batch)) {
        if (q_prompt_rows(Q_PROMPT_MIN-1) || q_prompt_rows(Q_PROMPT_MAX+Q_TILE)!=Q_PROMPT_MAX ||
            q_prompt_block(batch,ids,Q_PROMPT_MIN-1,NULL,NULL)>=0 ||
            q_prompt_block(batch,ids,Q_PROMPT_MAX+Q_TILE,NULL,NULL)>=0 ||
            !q_same_state(serial,batch)) return 1;
        int longer[Q_PROMPT_MIN+1];
        for (int i=0;i<=Q_PROMPT_MIN;i++) longer[i]=ids[i%16];
        if (compare(serial,batch,longer,Q_PROMPT_MIN+1,a,b)) return 1;
        for (int n=Q_PROMPT_MIN; n<=Q_PROMPT_MAX; n+=n<2*Q_TILE ? 1 : Q_TILE)
            if (q_prompt_rows(n)!=n || prompt(batch,ids,n,a,b)) return 1;
        q_expert_mass=82;
        if (prompt(batch,ids,Q_PROMPT_MAX-1,a,b) || prompt(batch,ids,Q_PROMPT_MAX,a,b)) return 1;
        int long_ids[Q_PROMPT_MAX+11];
        for (int i=0;i<Q_PROMPT_MAX+11;i++) long_ids[i]=ids[i%16];
        QState *ref=q_clone_prefix(batch,0);
        if (!ref) return 1;
        for (int i=0;i<Q_PROMPT_MAX;i+=Q_TILE)
            if (q_tile(ref,long_ids+i,Q_TILE,0,NULL,NULL)<0) return 1;
        if (q_prefill(ref,long_ids+Q_PROMPT_MAX,11,a)<0 ||
            q_prefill(batch,long_ids,Q_PROMPT_MAX+11,b)<0 ||
            memcmp(a,b,q_vocab()*sizeof(float)) || !q_same_state(ref,batch)) return 1;
        q_free(ref);
    }
    // Both a fresh clone and one reusing a dirty CUDA decoder must be
    // complete on return. Advance just the first copy before recycling it.
    QState *copy=q_clone_prefix(serial,0);
    if (!copy || !q_same_state(serial,copy) || q_step(copy,ids[0],0,NULL)<0) return 1;
    q_free(copy);
    copy=q_clone_prefix(serial,0);
    if (!copy || !q_same_state(serial,copy)) return 1;
    q_free(copy);
    // Reusing a dirty decoder at position zero must produce exactly
    // the same state and output as a fresh decoder.
    QState *reused=q_new(), *fresh=q_new();
    if (!reused || !fresh || q_has_prediction(reused) ||
        compare(fresh,reused,ids,5,a,b)) return 1;
    q_free(reused);
    q_free(fresh);
    free(a);
    free(b);
    q_free(serial);
    q_free(batch);
    return 0;
}
