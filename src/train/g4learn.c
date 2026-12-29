#include "g4learn.h"
#include "../models/g4snapshot.h"
#include <errno.h>
#include <stdlib.h>
#include <string.h>

struct G4Learn {
    CfContinuations history;
    G4Writer writer;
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

G4Learn *g4_learn_open(const G4Model *m,const char *path) {
    G4Learn *l=calloc(1,sizeof(*l));
    if (!l) return NULL;
    if (!strcmp(path,":memory:")) path=NULL;
    if ((path && g4_writer_open(&l->writer,path)) || read_replay(&l->history.replay,m,path,1)) {
        fprintf(stderr,"Cannot use Gemma learning data. Check model, file and writer lock.\n");
        g4_learn_close(l);
        return NULL;
    }
    cf_continuations_fit(&l->history);
    return l;
}

void g4_learn_close(G4Learn *l) {
    if (!l) return;
    g4_writer_close(&l->writer);
    free(l);
}

const G4Replay *g4_learn_examples(const G4Learn *l) { return &l->history.replay; }

int g4_learn_save(G4Learn *l,const int *ids,int prompt,int generated) {
    if (!l || prompt<1 || generated<1) return 0;
    cf_continuations_save(&l->history,ids,prompt,generated);
    G4Replay *r=&l->history.replay;
    return l->writer.path && g4_snapshot_store(&l->writer,r,sizeof(*r));
}

int g4_learn_draft(const G4Learn *l,int *ids,int n,int room) {
    int count=0;
    while (count<room) {
        int id=cf_continuations_predict(&l->history,ids+n+count,n+count);
        if (id<=1 || id==50 || id==106) break;
        ids[n+count++]=id;
    }
    return count;
}
