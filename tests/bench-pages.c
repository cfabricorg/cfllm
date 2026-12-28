// Linux only. Evict just the disposable fixture, never a user's checkpoint.
#include "../src/models/safetensors.h"
#include "../src/timing.h"
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

extern int mkstemp(char *);
extern int posix_fadvise(int,long,long,int);
extern int fsync(int);
#ifndef POSIX_FADV_DONTNEED
#define POSIX_FADV_DONTNEED 4
#endif

#define SIZE (128*1024*1024)
static int sample(int fd,int experts,int advice) {
    if (posix_fadvise(fd,0,SIZE,POSIX_FADV_DONTNEED)) return 1;
    Tensor file={0};
    file.data=mmap(NULL,SIZE,PROT_READ,MAP_PRIVATE,fd,0);
    if (file.data==MAP_FAILED) return 1;
    file.bytes=SIZE;
    double start=seconds();
    if (experts) {
        // Four rows, eight experts, three projections. Scatter the 96
        // weight/scale pairs among 192 slots with gaps between pairs.
        Tensor views[192];
        for (int i=0; i<96; i++) {
            views[2*i].data=file.data+(i*137%192)*655360+256;
            views[2*i].bytes=524288;
            views[2*i+1].data=views[2*i].data+524288;
            views[2*i+1].bytes=65536;
        }
        if (advice) for (int i=0; i<192; i++) tensor_prefetch(views+i);
        for (int i=0; i<192; i++) tensor_warm(views+i);
    } else {
        if (advice) tensor_sparse(&file);
        for (int i=0; i<256; i++) {
            int row=i*137%256;
            const unsigned char *p=(const unsigned char *)file.data+row*524288+16384;
            for (int j=0; j<128; j++) if (p[j]!=row) return 1;
        }
    }
    printf("%s %s %.2f ms\n",experts ? "experts" : "rows",
           advice ? "advised" : "default",(seconds()-start)*1000);
    return munmap(file.data,SIZE);
}

int main(void) {
    char path[]="build/weights-XXXXXX";
    int fd=mkstemp(path);
    if (fd<0 || unlink(path)) return 1;
    static unsigned char block[65536];
    for (int i=0; i<SIZE/65536; i++) {
        for (int j=0; j<128; j++) block[16384+j]=i/8;
        if (write(fd,block,65536)!=65536) return 1;
    }
    if (fsync(fd)) return 1;
    for (int mode=0; mode<2; mode++)
        for (int i=0; i<4; i++)
            if (sample(fd,mode,i==1 || i==2)) return 1;
    return close(fd);
}
