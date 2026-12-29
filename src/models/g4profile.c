#include "g4profile.h"
#include "g4snapshot.h"
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static G4Writer writer;

void g4_profile_free(G4Profile *p) {
    g4_writer_close(&writer);
    free(p);
}

G4Profile *g4_profile_read(const G4Model *m,const char *path,int create) {
    if (!path || !*path || strlen(path)>4000 || m->size<4096 || writer.path) return NULL;
    G4Profile *p=calloc(1,sizeof(*p));
    if (!p) return NULL;
    if (create && g4_writer_open(&writer,path)) goto bad;
    unsigned char sample[32];
    g4_checkpoint_sample(m,sample);
    FILE *f=fopen(path,"rb");
    if (f) {
        int ok=fread(p,sizeof(*p),1,f)==1 && fgetc(f)==EOF && !ferror(f);
        fclose(f);
        if (!ok || memcmp(p->magic,"CF4STAT1",8) || p->bytes!=m->size ||
            p->layers!=G4_LAYERS || p->width!=m->layers[0].gate.rows ||
            p->rows<=0 || p->rows>LONG_MAX-G4_CONTEXT || memcmp(p->sample,sample,32)) goto bad;
        for (int l=0;l<G4_LAYERS;l++) for (int j=0;j<p->width;j++) {
            float v=p->energy[l][j];
            if (v<0 || !isfinite(v)) goto bad;
        }
    } else {
        if (!create || errno!=ENOENT) goto bad;
        memcpy(p->magic,"CF4STAT1",8);
        p->bytes=m->size;
        p->layers=G4_LAYERS;
        p->width=m->layers[0].gate.rows;
        memcpy(p->sample,sample,32);
    }
    return p;
bad:
    fprintf(stderr,"Cannot use Gemma profile %s. Check checkpoint, contents and writer lock.\n",path);
    g4_profile_free(p);
    return NULL;
}

int g4_profile_store(const G4Profile *p) {
    if (!p || !p->rows || !writer.path) return 0;
    if (g4_snapshot_store(&writer,p,sizeof(*p))) return 1;
    fprintf(stderr,"Gemma activity: %ld evaluated rows in %s\n",p->rows,writer.path);
    return 0;
}
