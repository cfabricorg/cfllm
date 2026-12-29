#include "g4profile.h"
#include "sha256.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <unistd.h>

// Gemma has one local worker. Keep the writer lock across all requests
// and replace the snapshot atomically so a builder can run concurrently.
static int writer=-1;
static const char *destination;

void g4_profile_free(G4Profile *p) {
    if (writer>=0) close(writer);
    writer=-1;
    destination=NULL;
    free(p);
}

G4Profile *g4_profile_read(const G4Model *m,const char *path,int create) {
    if (!path || !*path || strlen(path)>4000 || m->size<4096 || writer>=0) return NULL;
    G4Profile *p=calloc(1,sizeof(*p));
    if (!p) return NULL;
    if (create) {
        char lock[4096];
        snprintf(lock,sizeof(lock),"%s.lock",path);
        writer=open(lock,O_CREAT|O_RDWR|O_NOFOLLOW,0600);
        if (writer<0 || flock(writer,LOCK_EX|LOCK_NB)) goto bad;
        destination=path;
    }
    // A sampled checkpoint identifier avoids a second multi-GB startup scan.
    CfPkgSha256 hash;
    unsigned char sample[32];
    cfpkg_sha256_init(&hash);
    for (long i=0;i<1024;i++)
        cfpkg_sha256_update(&hash,(const char *)m->mapping+(m->size-4096)/1023*i,4096);
    cfpkg_sha256_final(&hash,sample);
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
    if (!p || !p->rows || !destination) return 0;
    char tmp[4096];
    snprintf(tmp,sizeof(tmp),"%s.%ld.tmp",destination,(long)getpid());
    int fd=open(tmp,O_CREAT|O_EXCL|O_WRONLY,0600);
    if (fd<0) return 1;
    long pos=0;
    while (pos<sizeof(*p)) {
        long n=write(fd,(const char *)p+pos,sizeof(*p)-pos);
        if (n<0 && errno==EINTR) continue;
        if (n<=0) break;
        pos+=n;
    }
    if (close(fd) || pos!=sizeof(*p) || rename(tmp,destination)) {
        unlink(tmp);
        return 1;
    }
    fprintf(stderr,"Gemma activity: %ld evaluated rows in %s\n",p->rows,destination);
    return 0;
}
