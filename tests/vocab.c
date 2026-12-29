// Use the real CPU head with small synthetic weights. No checkpoint or GPU.
#include "../src/models/qwen4.c"
#include "../src/kernels/cuda/projection.h"

// Check the address calculation shared by the CUDA one- and multi-row kernels.
static int check_address(unsigned row,const unsigned short *weights,float *out,
                         const int *pages,int expected) {
    unsigned long descriptor[]={(unsigned long)weights,(unsigned long)out,(unsigned long)pages};
    const unsigned *w=(const unsigned *)descriptor;
    float *y=NULL;
    unsigned cols=0, rows=0;
    SELECT_PROJECTION();
    return cols!=2048 || y!=out ||
        w+row*(cols/2)!=(const unsigned *)weights+expected*1024;
}

int main(void) {
    if (vocab_budget(1000000,201088)!=201088 || vocab_budget(32768,512)!=512 ||
        vocab_budget(32769,201088)!=32768 || vocab_budget(4095,201088) ||
        vocab_budget(258,512) || vocab_budget(259,512)!=259) return 1;
    // Include a high prompt page and a short control page. Token 7000
    // wins the full projection but must not be sampled from the compact one.
    vocab_size=8203;
    eos_id=8192;
    int prompt[]={6001,7,6001,8193};
    QState *s=q_new();
    unsigned short *weights=calloc(vocab_size*2048,2);
    float x[Q_TILE*2048]={0};
    float *full=malloc(Q_TILE*vocab_size*sizeof(float));
    float *small=malloc(Q_TILE*vocab_size*sizeof(float));
    if (!weights || !s || !full || !small) return 1;
    Tensor head={0};
    head.data=(const char *)weights;
    head.shape[0]=vocab_size;
    head.shape[1]=2048;
    weights[6001*2048]=0x4000;
    weights[7000*2048]=0x4080;
    weights[8202*2048]=0xbf80;
    x[0]=1;
    x[2048]=-1;
    x[6144]=2;
    int best[Q_TILE];
    if (q_project_head(q_target_vocab(s),Q_TILE,&head,x,full,best,NULL) || best[0]!=7000 || best[1]!=8202) return 1;
    // Compare the serial head above with the first dispatch on a new
    // worker. Configuring the worker alone must not start any helpers.
    q_threads(2);
    if (pool.lanes) return 1;
    q_vocab_limit=vocab_budget(4300,vocab_size);
    int n=q_vocab_limit;
    if (n!=4235 || q_select_vocab(s,prompt,4) || q_output_rows(q_target_vocab(s))!=n ||
        q_project_head(q_target_vocab(s),Q_TILE,&head,x,small,best,NULL) ||
        pool.lanes!=2 || best[0]!=6001 || best[1]!=8202 || best[2]!=0 || best[3]!=6001) return 1;
    int prev=-1;
    for (int i=0;i<n;i++) {
        int id=q_output_token(q_target_vocab(s),i);
        if (id<=prev || id>=vocab_size || check_address(i,weights,small,s->output.pages,id)) return 1;
        for (int r=0;r<Q_TILE;r++)
            if (small[r*n+i]!=full[r*vocab_size+id]) return 1;
        prev=id;
    }
    if (q_draft_vocab(s)!=q_target_vocab(s)) return 1;
    q_draft_vocab_limit=n;
    q_vocab_limit=0;
    if (q_select_vocab(s,prompt,4) || q_target_vocab(s) ||
        q_output_rows(q_draft_vocab(s))!=n ||
        q_project_head(q_draft_vocab(s),Q_TILE,&head,x,small,best,NULL) ||
        best[0]!=6001 || best[1]!=8202 ||
        q_project_head(q_target_vocab(s),Q_TILE,&head,x,full,best,NULL) ||
        best[0]!=7000 || best[1]!=8202) return 1;
    // A previous target peak makes an unseen page available for the
    // next draft. Keep the high prompt page and the short control page.
    int hints[HEAD_HINTS];
    for (int i=0;i<HEAD_HINTS;i++) hints[i]=i ? -1 : 7000;
    if (refresh_draft(s,1,hints) || q_target_vocab(s) || s->draft.rows!=n ||
        q_project_head(q_draft_vocab(s),Q_TILE,&head,x,small,best,NULL) ||
        best[0]!=7000 || best[1]!=8202) return 1;
    int found=0;
    for (int i=0;i<n;i++) if (q_output_token(q_draft_vocab(s),i)==6001) found++;
    if (found!=1 || s->recent[7000/VOCAB_PAGE]!=2) return 1;
    // Reusing the worker must discard all evidence from the last request.
    if (q_select_vocab(s,prompt,4) || s->recent[7000/VOCAB_PAGE] ||
        q_project_head(q_draft_vocab(s),Q_TILE,&head,x,small,best,NULL) ||
        best[0]!=6001) return 1;
    // A changed suffix must rebuild the draft pages even on a prefix hit.
    prompt[0]=7000;
    q_vocab_limit=vocab_budget(5600,vocab_size);
    if (q_select_vocab(s,prompt,4) || q_output_rows(q_target_vocab(s))!=q_vocab_limit ||
        q_output_rows(q_draft_vocab(s))!=n ||
        q_project_head(q_draft_vocab(s),Q_TILE,&head,x,small,best,NULL) ||
        best[0]!=7000) return 1;
    q_draft_vocab_limit=vocab_size;
    if (q_select_vocab(s,prompt,4) || q_draft_vocab(s)!=q_target_vocab(s)) return 1;
    // The full-row winner is in the same page as an allowed ID. Check
    // both exact masking and the final short page against full logits.
    unsigned char filter[8203]={0};
    filter[6001]=filter[7001]=filter[8202]=1;
    q_output_allowed=filter;
    if (q_filter_pages() || q_select_vocab(s,prompt,4) || q_vocab_limit!=267 ||
        q_project_head(q_target_vocab(s),Q_TILE,&head,x,small,best,NULL) ||
        best[0]!=6001 || best[1]!=8202 || best[2]!=6001) return 1;
    for (int i=0;i<267;i++) {
        int id=q_output_token(q_target_vocab(s),i);
        if (small[i]!=(filter[id] ? full[id] : -INFINITY)) return 1;
    }
    q_free(s);
    free(weights);
    free(full);
    free(small);
    puts("Vocabulary limits, compact CPU logits, original IDs and CUDA page offsets passed");
    return 0;
}
