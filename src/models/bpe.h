#ifndef CFLLM_BPE_H
#define CFLLM_BPE_H
#include <stdlib.h>
#include <string.h>

// GGUF stores an ordered list of pairs. Multiple splits may yield the
// same token. Snapshots that rank by token ID leave rank at zero.
typedef struct { int a,b,id,rank; } Pair;
static int bpe_rank(const Pair *p) { return p->rank ? p->rank : p->id; }

#ifndef MASK
#define MASK 524287
#endif
static unsigned bpe_slot(const Pair *pairs,int a,int b) {
    unsigned i=((unsigned)a*2654435761u+(unsigned)b*7919u)&MASK;
    while (pairs[i].id && (pairs[i].a!=a || pairs[i].b!=b)) i=(i+1)&MASK;
    return i;
}

static Pair *bpe_pair(Pair *pairs,int a,int b) {
    return pairs+bpe_slot(pairs,a,b);
}

// For long spans, a merge can change only its two neighboring pairs.
// Positions never move. Rank ties prefer the leftmost surviving position.
typedef struct { int id,prev,next; } ByteNode;
typedef struct { int rank,left; } Merge;

static int earlier(Merge *a,Merge *b) {
    return a->rank<b->rank || (a->rank==b->rank && a->left<b->left);
}

static void candidate(const Pair *pairs,Merge *heap,int *count,ByteNode *nodes,int i) {
    if (i<0 || nodes[i].next<0) return;
    int rank=bpe_rank(pairs+bpe_slot(pairs,nodes[i].id,nodes[nodes[i].next].id));
    if (!rank) return;
    Merge m={rank,i};
    int j=(*count)++;
    while (j && earlier(&m,&heap[(j-1)/2])) {
        heap[j]=heap[(j-1)/2];
        j=(j-1)/2;
    }
    heap[j]=m;
}

// Input is either a byte string with a byte-to-token map, or already
// tokenized Unicode symbols (s == NULL).
static int long_span(const Pair *pairs,const int *ids,const char *s,int len,int *out,int cap) {
    if (len>512L*cap) return -1;
    ByteNode *nodes=malloc(len*sizeof(ByteNode));
    // At most len-1 initial pairs, plus one net entry per merge.
    Merge *heap=malloc(2*len*sizeof(Merge));
    if (!nodes || !heap) { free(nodes); free(heap); return -2; }
    int count=0;
    for (int i=0; i<len; i++) {
        nodes[i].id=s ? ids[(unsigned char)s[i]] : ids[i];
        nodes[i].prev=i-1;
        nodes[i].next=i+1<len ? i+1 : -1;
        candidate(pairs,heap,&count,nodes,i-1);
    }
    int live=len;
    while (count) {
        Merge m=heap[0], tail=heap[--count];
        int i=0;
        while (2*i+1<count) {
            int k=2*i+1;
            if (k+1<count && earlier(heap+k+1,heap+k)) k++;
            if (!earlier(heap+k,&tail)) break;
            heap[i]=heap[k];
            i=k;
        }
        heap[i]=tail;
        int a=m.left, b=nodes[a].next;
        if (b<0) continue;
        const Pair *p=pairs+bpe_slot(pairs,nodes[a].id,nodes[b].id);
        if (bpe_rank(p)!=m.rank) continue;
        nodes[a].id=p->id;
        int next=nodes[b].next;
        nodes[a].next=next;
        nodes[b].next=-1;
        if (next>=0) nodes[next].prev=a;
        live--;
        candidate(pairs,heap,&count,nodes,nodes[a].prev);
        candidate(pairs,heap,&count,nodes,a);
    }
    int n=0;
    if (live<=cap) for (int i=0; i>=0; i=nodes[i].next) out[n++]=nodes[i].id;
    free(heap);
    free(nodes);
    return live<=cap ? n : -1;
}

static int bpe_encode(Pair *pairs,const int *byte_ids,const char *s,int len,int *out,int cap) {
    if (len>256) return long_span(pairs,byte_ids,s,len,out,cap);
    int ids[256];
    for (int i=0; i<len; i++) ids[i]=byte_ids[(unsigned char)s[i]];
    while (len>1) {
        int rank=2147483647, best=-1;
        for (int i=0; i<len-1; i++) {
            int id=bpe_rank(bpe_pair(pairs,ids[i],ids[i+1]));
            if (id && id<rank) { best=i; rank=id; }
        }
        if (best<0) break;
        ids[best]=bpe_pair(pairs,ids[best],ids[best+1])->id;
        len--;
        memmove(ids+best+1,ids+best+2,(len-best-1)*sizeof(int));
    }
    if (len>cap) return -1;
    memcpy(out,ids,len*sizeof(int));
    return len;
}

#endif
