#include "g4snapshot.h"
#include "sha256.h"
#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <sys/file.h>
#include <unistd.h>

void g4_writer_close(G4Writer *w) {
    if (w->path) close(w->fd);
    w->path=NULL;
}

int g4_writer_open(G4Writer *w,const char *path) {
    if (w->path || !path || !*path || strlen(path)>4000) return 1;
    char lock[4096];
    snprintf(lock,sizeof(lock),"%s.lock",path);
    int fd=open(lock,O_CREAT|O_RDWR|O_NOFOLLOW,0600);
    if (fd<0) return 1;
    if (flock(fd,LOCK_EX|LOCK_NB)) { close(fd); return 1; }
    w->fd=fd;
    w->path=path;
    return 0;
}

void g4_checkpoint_sample(const G4Model *m,unsigned char *sample) {
    // A sampled checkpoint identifier avoids a second multi-GB startup scan.
    CfPkgSha256 hash;
    cfpkg_sha256_init(&hash);
    for (long i=0;i<1024;i++)
        cfpkg_sha256_update(&hash,(const char *)m->mapping+(m->size-4096)/1023*i,4096);
    cfpkg_sha256_final(&hash,sample);
}

int g4_snapshot_store(const G4Writer *w,const void *data,long size) {
    if (!w->path) return 1;
    char tmp[4096];
    snprintf(tmp,sizeof(tmp),"%s.%ld.tmp",w->path,(long)getpid());
    int fd=open(tmp,O_CREAT|O_EXCL|O_WRONLY,0600);
    if (fd<0) return 1;
    long pos=0;
    while (pos<size) {
        long n=write(fd,(const char *)data+pos,size-pos);
        if (n<0 && errno==EINTR) continue;
        if (n<=0) break;
        pos+=n;
    }
    if (close(fd) || pos!=size || rename(tmp,w->path)) {
        unlink(tmp);
        return 1;
    }
    return 0;
}
