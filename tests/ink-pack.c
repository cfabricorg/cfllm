#include "../src/models/inkling.h"
#include <stdio.h>
#include <string.h>
int main(int argc,char **argv) {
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
