#include "inkling.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

// Layout fingerprints only. Full checkpoint SHA-256 is checked at download.
static unsigned fingerprint(const unsigned char *p,int n) {
    unsigned h=2166136261u;
    for (int i=0;i<n;i++) h=(h^p[i])*16777619u;
    return h;
}

int ink_open(InkPack *pack,const char *path) {
    const size_t size=14348316672ULL;
    FILE *f=fopen(path,"rb");
    if (!f) { perror(path); return 1; }
    if (fseek(f,0,SEEK_END) || ftell(f)!=size) { fclose(f); return 1; }
    const unsigned char *p=mmap(NULL,size,PROT_READ,MAP_PRIVATE,fileno(f),0);
    fclose(f);
    if (p==MAP_FAILED) return 1;
    const unsigned char *dir=p+0x357381000ULL;
    if (fingerprint(p,4096)!=0x44bbd455u ||
        fingerprint(p+size-12288,10738)!=0xa668578fu ||
        fingerprint(dir,98304)!=0x61f6e678u) goto bad;
    memset(pack,0,sizeof(*pack));
    pack->base=p;
    pack->trunk=p+4096;
    for (int i=0;i<3072;i++) {
        const unsigned char *e=dir+i*32;
        int id=e[0],g=e[2],d=e[3];
        uint64_t off;
        uint32_t len,split;
        memcpy(&off,e+8,8);
        memcpy(&len,e+16,4);
        memcpy(&split,e+20,4);
        if (id>=128 || e[1] || off>12279889920ULL || len>12279889920ULL-off) goto bad;
        InkExpert *w=&pack->experts[i/128][id];
        if (w->body || !((g==15 && d==15) || (g>=3 && g<=5 && d>=3 && d<=5))) goto bad;
        unsigned gu=g==15 ? 16+2304*2304*9/16 : 2304+2304*9*(6+32*g);
        unsigned dn=d==15 ? 2304*1152*9/16 : 1152*9*(6+32*d);
        if (split!=gu || len<gu+dn) goto bad;
        w->gate=g;
        w->down=d;
        w->split=split;
        w->body=p+0x7b47d000+off;
    }
    return 0;
bad:
    munmap((void *)p,size);
    return 1;
}

float ink_half(unsigned h) {
    unsigned exp=(h>>10)&31;
    union { unsigned u; float f; } x;
    x.u=((h&32768)<<16)|((exp==31 ? 255 : exp+112)<<23)|((h&1023)<<13);
    if (!exp) return (h&32768 ? -1.f : 1.f)*(h&1023)/16777216.f;
    return x.f;
}

// S_K has 256 values per block. S3 uses a two-bit low plane, S4..6
// use nibbles. The high bits follow the entire low plane.
void ink_unpack(float *dst,const unsigned char *p,int bits,int count) {
    int lo=bits==3 ? 2 : 4;
    int hi=bits-lo;
    for (int start=0;start<count;start+=256,p+=6+32*bits) {
        float base=ink_half(p[0]+256*p[1])/255.f;
        for (int i=0;i<256;i++) {
            int q=(p[6+i*lo/8]>>(i*lo%8))&((1<<lo)-1);
            if (hi) q|=((p[6+32*lo+i*hi/8]>>(i*hi%8))&((1<<hi)-1))<<lo;
            dst[start+i]=(q+.5f-(1<<(bits-1)))*(base*p[2+i/64]);
        }
    }
}

void ink_sf4(float *dst,const unsigned char *p,const unsigned char *scales,float outer,int count) {
    static const float levels[8]={0,.5f,1,1.5f,2,3,4,6};
    for (int j=0;j<count;j+=16) {
        int b=scales[j/16],exp=(b>>3)&15;
        float scale=(b&128 ? -outer : outer)*(exp ? ((8+(b&7))<<(exp-1)) : b&7)/512.f;
        for (int i=j;i<j+16;i++) {
            int q=p[i/2]>>((i&1)*4);
            dst[i]=levels[q&7]*(q&8 ? -scale : scale);
        }
    }
}
