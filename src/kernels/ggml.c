// GGML K quantization. Expand one borrowed row into private FP32 scratch
// for reuse by every input in the prompt tile.
#include "ggml.h"

static void q45_block(const unsigned char *p,float *out,int high) {
    float scale=gg_half(p),min=gg_half(p+2);
    const unsigned char *s=p+4;
    const unsigned char *q=p+16+32*high;
    for (int g=0;g<8;g+=2) {
        // Each byte holds two nibbles from consecutive 32-value groups.
        // Six-bit scales and minima share twelve bytes. The last four
        // groups borrow the high two bits of the first eight bytes.
        int a=g<4 ? s[g]&63 : (s[g+4]&15) | ((s[g-4]>>6)<<4);
        int b=g<4 ? s[g+4]&63 : (s[g+4]>>4) | ((s[g]>>6)<<4);
        int c=g<4 ? s[g+1]&63 : (s[g+5]&15) | ((s[g-3]>>6)<<4);
        int e=g<4 ? s[g+5]&63 : (s[g+5]>>4) | ((s[g+1]>>6)<<4);
        float d0=scale*a,m0=min*b,d1=scale*c,m1=min*e;
        if (high) {
            for (int j=0;j<32;j++) {
                int v=q[j],h=p[16+j]>>g;
                out[j]=d0*((v&15)|((h&1)<<4))-m0;
                out[j+32]=d1*((v>>4)|((h&2)<<3))-m1;
            }
        } else {
            // The full Q4_K codebook takes half as many multiplies.
            float lo[16],hi[16];
            for (int j=0;j<16;j++) {
                lo[j]=d0*j-m0;
                hi[j]=d1*j-m1;
            }
            for (int j=0;j<32;j++) {
                int v=q[j];
                out[j]=lo[v&15];
                out[j+32]=hi[v>>4];
            }
        }
        q+=32;
        out+=64;
    }
}

static void q6_block(const unsigned char *p,float *out) {
    float scale=gg_half(p+208);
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
            out[i]=type==GG_F16 ? gg_half(src) : v.f;
        }
    } else if (type==GG_Q3_K) {
        for (int i=0;i<width;i+=256,src+=110) {
            float d=gg_half(src+108);
            for (int g=0;g<16;g++) {
                float scale=d*gg_q3_scale(src,g);
                for (int j=16*g;j<16*g+16;j++) out[i+j]=scale*gg_q3_value(src,j);
            }
        }
    } else if (type==GG_Q1_0) {
        for (int i=0;i<width;i+=128,src+=18) {
            float scale=gg_half(src);
            for (int j=0;j<128;j++)
                out[i+j]=src[2+j/8]&(1u<<(j%8)) ? scale : -scale;
        }
    } else if (type==GG_IQ4_NL || type==GG_IQ4_XS) {
        int xs=type==GG_IQ4_XS;
        for (int i=0;i<width;i+=32) {
            int g=xs ? (i/32)%8 : 0;
            const unsigned char *p=src+(xs ? i/256*136 : i/32*18);
            float scale=gg_half(p);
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
            float scale=gg_half(src),min=affine ? gg_half(src+2) : 0;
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
