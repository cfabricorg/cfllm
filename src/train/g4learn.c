// Online variable-order next-token model. Count only target continuations.
// Unseen or ambiguous contexts hand control back to the CUDA assistant.
#include "g4learn.h"
#include "../models/g4snapshot.h"
#include <errno.h>
#include <stdlib.h>
#include <string.h>

enum { ORDER=8, BUCKETS=65536 };
struct G4Learn {
    G4Replay replay;
    G4Writer writer;
    int head[BUCKETS],link[G4_EXAMPLES*G4_SEQUENCE];
};

static int read_replay(G4Replay *r,const G4Model *m,const char *path,int create) {
    if (m->size<4096) return 1;
    unsigned char sample[32];
    g4_checkpoint_sample(m,sample);
    FILE *f=path ? fopen(path,"rb") : NULL;
    if (!f) {
        if (!create || (path && errno!=ENOENT)) return 1;
        memset(r,0,sizeof(*r));
        memcpy(r->magic,"CF4DATA1",8);
        memcpy(r->sample,sample,32);
        return 0;
    }
    int ok=fread(r,sizeof(*r),1,f)==1 && fgetc(f)==EOF && !ferror(f);
    fclose(f);
    if (!ok || memcmp(r->magic,"CF4DATA1",8) || memcmp(r->sample,sample,32) ||
        r->count<1 || r->count>G4_EXAMPLES || r->next<0 || r->next>=G4_EXAMPLES ||
        (r->count<G4_EXAMPLES && r->next!=r->count)) return 1;
    for (int i=0;i<r->count;i++) {
        const G4Example *e=r->examples+i;
        if (e->prompt<1 || e->prompt>G4_PREFIX || e->n<=e->prompt || e->n>G4_SEQUENCE) return 1;
        for (int j=0;j<e->n;j++) if (e->ids[j]<0 || e->ids[j]>=G4_VOCAB) return 1;
    }
    return 0;
}

int g4_replay_read(G4Replay *r,const G4Model *m,const char *path) {
    return read_replay(r,m,path,0);
}

static unsigned bucket(const int *end) {
    unsigned h=0;
    for (int i=-ORDER;i<0;i++) h=h*16777619u+(unsigned)end[i];
    return (h^(h>>16))%BUCKETS;
}

// Reindex the bounded window on eviction so old observations expire
// completely and reloads reproduce exactly the same predictions.
static void fit(G4Learn *l) {
    const G4Replay *r=&l->replay;
    memset(l->head,0,sizeof(l->head));
    for (int i=0;i<r->count;i++) {
        const G4Example *e=r->examples+i;
        for (int j=e->prompt<ORDER ? ORDER : e->prompt;j<e->n;j++) {
            int k=i*G4_SEQUENCE+j;
            unsigned h=bucket(e->ids+j);
            l->link[k]=l->head[h];
            l->head[h]=k;
        }
    }
}

G4Learn *g4_learn_open(const G4Model *m,const char *path) {
    G4Learn *l=calloc(1,sizeof(*l));
    if (!l) return NULL;
    if (!strcmp(path,":memory:")) path=NULL;
    if ((path && g4_writer_open(&l->writer,path)) || read_replay(&l->replay,m,path,1)) {
        fprintf(stderr,"Cannot use Gemma learning data. Check model, file and writer lock.\n");
        g4_learn_close(l);
        return NULL;
    }
    fit(l);
    return l;
}

void g4_learn_close(G4Learn *l) {
    if (!l) return;
    g4_writer_close(&l->writer);
    free(l);
}

int g4_learn_save(G4Learn *l,const int *ids,int prompt,int generated) {
    if (!l || prompt<1 || generated<1) return 0;
    G4Replay *r=&l->replay;
    G4Example *e=r->examples+r->next;
    memset(e,0,sizeof(*e));
    e->prompt=prompt<G4_PREFIX ? prompt : G4_PREFIX;
    e->n=generated<G4_SEQUENCE-e->prompt ? e->prompt+generated : G4_SEQUENCE;
    memcpy(e->ids,ids+(prompt-e->prompt),e->n*sizeof(int));
    r->next=(r->next+1)%G4_EXAMPLES;
    if (r->count<G4_EXAMPLES) r->count++;
    fit(l);
    return l->writer.path && g4_snapshot_store(&l->writer,r,sizeof(*r));
}

// Predict only when the empirical distribution at the longest matching
// suffix is unanimous. Bound the work on repetitive punctuation.
static int predict(const G4Learn *l,const int *end,int n) {
    if (n<ORDER) return -1;
    int longest=ORDER-1,id=-1,visits=0;
    for (int k=l->head[bucket(end)];k;k=l->link[k]) {
        if (++visits>128) return -1;
        const G4Example *e=l->replay.examples+k/G4_SEQUENCE;
        int j=k%G4_SEQUENCE;
        int length=0;
        while (length<j && length<n && length<G4_PREFIX &&
               end[-length-1]==e->ids[j-length-1]) length++;
        if (length>longest) { id=e->ids[j]; longest=length; }
        else if (length==longest && id!=e->ids[j]) id=-1;
    }
    return id;
}

int g4_learn_draft(const G4Learn *l,int *ids,int n,int room) {
    int count=0;
    while (count<room) {
        int id=predict(l,ids+n+count,n+count);
        if (id<=1 || id==50 || id==106) break;
        ids[n+count++]=id;
    }
    return count;
}
