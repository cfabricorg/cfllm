#ifndef CFLLM_QTOPK_H
#define CFLLM_QTOPK_H
#include <stdlib.h>

typedef struct { float score; int id; double mass; } Choice;

static int descending(const void *a,const void *b) {
    const Choice *x=a, *y=b;
    if (x->score==y->score) return x->id-y->id;
    return x->score>y->score ? -1 : 1;
}

// The root is the worst retained token. Break ties in favor of smaller IDs.
static void sift(Choice *heap,int n,int i) {
    Choice item=heap[i];
    while (2*i+1<n) {
        int child=2*i+1;
        if (child+1<n && descending(heap+child,heap+child+1)<0) child++;
        if (descending(&item,heap+child)>=0) break;
        heap[i]=heap[child];
        i=child;
    }
    heap[i]=item;
}

// Input scores are finite. The caller supplies space for 1 <= k <= n.
static void top_choices(Choice *c,const float *scores,int n,int k) {
    for (int i=0; i<k; i++) {
        c[i].score=scores[i];
        c[i].id=i;
        c[i].mass=0;
    }
    if (k<n) {
        for (int i=k/2; i>0; i--) sift(c,k,i-1);
        for (int i=k; i<n; i++) {
            // Equal scores always have a later ID than the current root.
            if (scores[i]<=c[0].score) continue;
            c[0].score=scores[i];
            c[0].id=i;
            sift(c,k,0);
        }
    }
    qsort(c,k,sizeof(Choice),descending);
}
#endif
