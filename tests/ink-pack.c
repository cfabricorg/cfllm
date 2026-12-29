#include "../src/models/inkling.h"
#include <stdio.h>
#include <string.h>

static int rejected_tail(void) {
    int kv[1025];
    int slots=ink_slots(0,4096,1);
    if (slots!=1025 || ink_slots(5,4096,1)!=4096 || ink_slots(0,4096,0)!=1024 ||
        ink_slots(0,128,1)!=128 || ink_first(5,4096,2048)) return 1;
    for (int pos=0;pos<4095;pos++) {
        kv[pos%slots]=pos;
        // Force rejection at every offset, including ring wrap.
        kv[(pos+1)%slots]=-1;
        int first=ink_first(0,slots,pos);
        if (first!=(pos<1024 ? 0 : pos-1023)) return 1;
        for (int t=first;t<=pos;t++) if (kv[t%slots]!=t) return 1;
    }
    return 0;
}

// Let continuations lap the ring twice. A rejected second write
// may touch the first row that must be restored on the next request.
static int checkpoint_rows(void) {
    int edges[]={1,17,1023,1024,1025,2049,3071};
    for (int paired=0;paired<2;paired++) for (int e=0;e<7;e++) {
        int n=edges[e],slots=ink_slots(0,8192,paired),kv[1025],saved[1025];
        for (int i=0;i<slots;i++) kv[i]=saved[i]=-1;
        for (int i=0;i<n;i++) kv[i%slots]=i;
        for (int i=n;i<n+2*slots;i++) for (int j=i;j<=i+paired;j++) {
            int k=ink_preserve_slot(slots,n,j);
            if (k>=0 && saved[k]<0) saved[k]=kv[k];
            kv[j%slots]=j==i ? i : -1;
        }
        for (int i=ink_first(0,slots,n);i<n;i++)
            if (saved[i%slots]!=i) return 1;
    }
    return 0;
}

int main(int argc,char **argv) {
    if (rejected_tail() || checkpoint_rows()) return 1;
    float out[256];
    for (int bits=3;bits<=6;bits++) {
        unsigned char buf[198]={0,60,255,255,255,255};
        int lo=bits==3 ? 2 : 4, hi=bits-lo;
        for (int i=0;i<256;i++) {
            buf[6+i*lo/8]|=(i&((1<<lo)-1))<<(i*lo%8);
            if (hi) buf[6+32*lo+i*hi/8]|=((i>>lo)&((1<<hi)-1))<<(i*hi%8);
        }
        ink_unpack(out,buf,bits,256);
        for (int i=0;i<256;i++) if (out[i]!=(i%(1<<bits))+.5f-(1<<(bits-1))) return 1;
    }
    unsigned char fp[8]={0xa7,0x91},s[1]={56};
    ink_sf4(out,fp,s,2,16);
    if (out[0]!=12 || out[1]!=-2 || out[2]!=1 || out[3]!=-1 || ink_half(0xbc00)!=-1) return 1;
    InkPack pack;
    if (argc>1 && ink_open(&pack,argv[1])) return 2;
    puts("SQ15 bit planes and SF4 scales passed");
    return 0;
}
