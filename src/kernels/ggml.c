// GGML K quantization. Expand one borrowed row into private FP32 scratch
// for reuse by every input in the prompt tile.
#include "ggml.h"

long gg_row_bytes(int type,int width) {
    if (width<=0) return 0;
    if (type==GG_F32) return width*4L;
    if (type==GG_F16) return width*2L;
    if (width%256) return 0;
    return (width/256)*(type==GG_Q4_K ? 144 : type==GG_Q6_K ? 210 : 0);
}

static float half(const unsigned char *src) {
    unsigned h=src[0]+256u*src[1],e=(h>>10)&31,m=h&1023;
    if (!e) return (h&32768 ? -0x1p-24f : 0x1p-24f)*m;
    union { unsigned u; float f; } v;
    v.u=((h&32768)<<16) | ((e==31 ? 255 : e+112)<<23) | (m<<13);
    return v.f;
}

static void q4_block(const unsigned char *p,float *out) {
    float scale=half(p),min=half(p+2);
    const unsigned char *s=p+4;
    for (int g=0;g<8;g++) {
        // Eight 6-bit scales and minima share twelve bytes. The last
        // four groups borrow the high two bits of the first eight bytes.
        int a=g<4 ? s[g]&63 : (s[g+4]&15) | ((s[g-4]>>6)<<4);
        int b=g<4 ? s[g+4]&63 : (s[g+4]>>4) | ((s[g]>>6)<<4);
        float d=scale*a,offset=min*b;
        const unsigned char *q=p+16+32*(g/2);
        int shift=(g%2)*4;
        for (int j=0;j<32;j++) out[g*32+j]=d*((q[j]>>shift)&15)-offset;
    }
}

static void q6_block(const unsigned char *p,float *out) {
    float scale=half(p+208);
    const signed char *s=(const signed char *)(p+192);
    for (int g=0;g<16;g++) {
        // Four planes of 32 share the same high-bit bytes.
        const unsigned char *lo=p+64*(g/8)+16*(g%4);
        const unsigned char *hi=p+128+32*(g/8)+16*(g%2);
        int low_shift=4*((g/4)%2),high_shift=2*((g/2)%4);
        float d=scale*s[g];
        for (int j=0;j<16;j++) {
            int v=((lo[j]>>low_shift)&15) | (((hi[j]>>high_shift)&3)<<4);
            out[g*16+j]=d*(v-32);
        }
    }
}

int gg_unpack(const unsigned char *src,int type,float *out,int width) {
    if ((type!=GG_Q4_K && type!=GG_Q6_K) || width<=0 || width%256) return 1;
    for (int i=0;i<width;i+=256) {
        if (type==GG_Q4_K) { q4_block(src,out+i); src+=144; }
        else { q6_block(src,out+i); src+=210; }
    }
    return 0;
}
