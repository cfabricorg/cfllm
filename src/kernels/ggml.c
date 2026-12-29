// GGML K quantization. Expand one borrowed row into private FP32 scratch
// for reuse by every input in the prompt tile.
#include "ggml.h"

static float half(const unsigned char *src) {
    unsigned h=src[0]+256u*src[1],e=(h>>10)&31,m=h&1023;
    if (!e) return (h&32768 ? -0x1p-24f : 0x1p-24f)*m;
    union { unsigned u; float f; } v;
    v.u=((h&32768)<<16) | ((e==31 ? 255 : e+112)<<23) | (m<<13);
    return v.f;
}

static void q45_block(const unsigned char *p,float *out,int high) {
    float scale=half(p),min=half(p+2);
    const unsigned char *s=p+4;
    for (int g=0;g<8;g++) {
        // Eight 6-bit scales and minima share twelve bytes. The last
        // four groups borrow the high two bits of the first eight bytes.
        int a=g<4 ? s[g]&63 : (s[g+4]&15) | ((s[g-4]>>6)<<4);
        int b=g<4 ? s[g+4]&63 : (s[g+4]>>4) | ((s[g]>>6)<<4);
        float d=scale*a,offset=min*b;
        const unsigned char *q=p+16+high*32+32*(g/2);
        int shift=(g%2)*4;
        for (int j=0;j<32;j++) {
            int v=(q[j]>>shift)&15;
            if (high) v|=((p[16+j]>>g)&1)<<4;
            out[g*32+j]=d*v-offset;
        }
    }
}

static void q6_block(const unsigned char *p,float *out) {
    float scale=half(p+208);
    // Each high byte completes four weights spaced 32 columns apart.
    // Decode those together so both packed nibbles and all four pairs
    // of high bits are consumed without reloading or variable shifts.
    for (int g=0;g<4;g++) {
        const unsigned char *lo=p+64*(g/2)+16*(g%2),*hi=p+128+16*g;
        const signed char *s=(const signed char *)(p+192)+8*(g/2)+g%2;
        float *y=out+128*(g/2)+16*(g%2);
        float d0=scale*s[0],d1=scale*s[2],d2=scale*s[4],d3=scale*s[6];
        for (int j=0;j<16;j++) {
            int a=lo[j],b=lo[32+j],c=hi[j];
            y[j]=d0*(((a&15)|((c&3)<<4))-32);
            y[j+32]=d1*(((b&15)|((c&12)<<2))-32);
            y[j+64]=d2*(((a>>4)|(c&48))-32);
            y[j+96]=d3*(((b>>4)|((c&192)>>2))-32);
        }
    }
}

int gg_unpack(const unsigned char *src,int type,float *out,int width) {
    if (!src || !out || !gg_row_bytes(type,width) || type==GG_F32) return 1;
    if (type==GG_F16 || type==GG_BF16) {
        for (int i=0;i<width;i++,src+=2) {
            union { unsigned u; float f; } v;
            v.u=((unsigned)src[0]<<16)|((unsigned)src[1]<<24);
            out[i]=type==GG_F16 ? half(src) : v.f;
        }
    } else if (type==GG_IQ4_NL || type==GG_IQ4_XS) {
        int xs=type==GG_IQ4_XS;
        for (int i=0;i<width;i+=32) {
            int g=xs ? (i/32)%8 : 0;
            const unsigned char *p=src+(xs ? i/256*136 : i/32*18);
            float scale=half(p);
            if (xs) {
                int lo=(p[4+g/2]>>(4*(g%2)))&15;
                int hi=(p[2+g/4]>>(2*(g%4)))&3;
                scale*=lo+16*hi-32;
            }
            p+=(xs ? 8 : 2)+16*g;
            for (int j=0;j<16;j++) {
                out[i+j]=scale*iq4_level(p[j]&15);
                out[i+16+j]=scale*iq4_level(p[j]>>4);
            }
        }
    } else if (type<=GG_Q8_0) {
        int high=type==GG_Q5_0 || type==GG_Q5_1;
        int affine=type==GG_Q4_1 || type==GG_Q5_1;
        int stride=gg_row_bytes(type,32);
        for (int i=0;i<width;i+=32,src+=stride) {
            float scale=half(src),min=affine ? half(src+2) : 0;
            const unsigned char *p=src+2+2*affine;
            for (int j=0;j<32;j++) {
                int v;
                if (type==GG_Q8_0) v=(signed char)p[j];
                else {
                    v=(p[4*high+j%16]>>(j/16*4))&15;
                    if (high) v|=((p[j/8]>>(j%8))&1)<<4;
                    if (!affine) v-=high ? 16 : 8;
                }
                out[i+j]=scale*v+min;
            }
        }
    } else {
        for (int i=0;i<width;i+=256) {
            if (type==GG_Q6_K) { q6_block(src,out+i); src+=210; }
            else { q45_block(src,out+i,type==GG_Q5_K); src+=type==GG_Q5_K ? 176 : 144; }
        }
    }
    return 0;
}
