// Learn next-token proposals from target output. Each decoder owns a
// separate index because model vocabularies and token IDs can differ.
#include "continuation.h"
#include <string.h>

enum { ORDER=8 };

static unsigned bucket(const int *end) {
    unsigned h=0;
    for (int i=-ORDER;i<0;i++) h=h*16777619u+(unsigned)end[i];
    return (h^(h>>16))%CF_BUCKETS;
}

// Reindex the bounded window on eviction so old observations expire
// completely and reloads reproduce exactly the same predictions.
void cf_continuations_fit(CfContinuations *l) {
    const CfReplay *r=&l->replay;
    memset(l->head,0,sizeof(l->head));
    for (int i=0;i<r->count;i++) {
        const CfExample *e=r->examples+i;
        for (int j=e->prompt<ORDER ? ORDER : e->prompt;j<e->n;j++) {
            int k=i*CF_SEQUENCE+j;
            unsigned h=bucket(e->ids+j);
            l->link[k]=l->head[h];
            l->head[h]=k;
        }
    }
}

void cf_replay_append(CfReplay *r,const int *ids,int prompt,int generated) {
    if (!r || !ids || prompt<1 || generated<1) return;
    CfExample *e=r->examples+r->next;
    memset(e,0,sizeof(*e));
    e->prompt=prompt<CF_PREFIX ? prompt : CF_PREFIX;
    e->n=generated<CF_SEQUENCE-e->prompt ? e->prompt+generated : CF_SEQUENCE;
    memcpy(e->ids,ids+(prompt-e->prompt),e->n*sizeof(int));
    r->next=(r->next+1)%CF_EXAMPLES;
    if (r->count<CF_EXAMPLES) r->count++;
}

void cf_continuations_save(CfContinuations *l,const int *ids,int prompt,int generated) {
    if (!l) return;
    cf_replay_append(&l->replay,ids,prompt,generated);
    cf_continuations_fit(l);
}

// Predict only when the empirical distribution at the longest matching
// suffix is unanimous. Bound the work on repetitive punctuation.
int cf_continuations_predict(const CfContinuations *l,const int *end,int n) {
    if (n<ORDER) return -1;
    int longest=ORDER-1,id=-1,visits=0;
    for (int k=l->head[bucket(end)];k;k=l->link[k]) {
        if (++visits>128) return -1;
        const CfExample *e=l->replay.examples+k/CF_SEQUENCE;
        int j=k%CF_SEQUENCE;
        int length=0;
        while (length<j && length<n && length<CF_PREFIX &&
               end[-length-1]==e->ids[j-length-1]) length++;
        if (length>longest) { id=e->ids[j]; longest=length; }
        else if (length==longest && id!=e->ids[j]) id=-1;
    }
    return id;
}
