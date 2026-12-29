// Fit the GGML K-block formats used by the native CUDA projections.
// The input is one decoded block. The encoder always recomputes the
// integer codes with the scales as stored, including FP16 rounding.
#include "ggml.h"
#include <string.h>

static int nearest(float x,int lo,int hi) {
    if (x<=lo) return lo;
    if (x>=hi) return hi;
    return (int)(x+(x<0 ? -0.5f : 0.5f));
}

// Nonnegative IEEE binary16, including subnormal scales. Return the
// rounded FP32 value so the encoder and decoder use exactly the same unit.
static float unit(unsigned char *dst,float x) {
    if (x>65504) return -1;
    union { float f; unsigned u; } v;
    unsigned h;
    if (x<0x1p-14f) {
        v.f=x+0x1p-1f;
        h=v.u-0x3f000000u;
        if (x>0 && !h) h=1;
        v.f=h*0x1p-24f;
    } else {
        v.f=x;
        v.u=(v.u+4095+((v.u>>13)&1))&0xffffe000u;
        h=(v.u>>13)-(112u<<10);
    }
    dst[0]=h;
    dst[1]=h>>8;
    return v.f;
}

static int pack4(const float *x,unsigned char *dst) {
    float steps[8],mins[8],big=0,offset=0;
    for (int g=0;g<8;g++) {
        const float *p=x+32*g;
        float lo=0,hi=0;
        for (int i=0;i<32;i++) {
            if (p[i]<lo) lo=p[i];
            if (p[i]>hi) hi=p[i];
        }
        float d=(hi-lo)/15,m=-lo;
        // Refit slope and intercept for the nearest codes. A constant
        // group or a positive intercept retains the zero-anchored fit.
        for (int pass=0;pass<2 && d>=0x1p-32f;pass++) {
            float sum=0,cross=0,inv=1/d;
            int codes=0,squares=0;
            for (int i=0;i<32;i++) {
                int q=nearest((p[i]+m)*inv,0,15);
                codes+=q;
                squares+=q*q;
                sum+=p[i];
                cross+=q*p[i];
            }
            int det=32*squares-codes*codes;
            if (!det) break;
            float next=(32*cross-codes*sum)/det;
            float bias=(codes*next-sum)/32;
            if (!(next>0 && bias>=0)) break;
            d=next;
            m=bias;
        }
        steps[g]=d;
        mins[g]=m;
        if (d>big) big=d;
        if (m>offset) offset=m;
    }
    float ds=unit(dst,big/63),dm=unit(dst+2,offset/63);
    if (ds<0 || dm<0) return 1;
    unsigned char *s=dst+4;
    for (int g=0;g<8;g++) {
        int a=ds ? nearest(steps[g]/ds,0,63) : 0;
        int b=dm ? nearest(mins[g]/dm,0,63) : 0;
        if (g<4) { s[g]=a; s[g+4]=b; }
        else {
            s[g-4]|=(a>>4)<<6;
            s[g]|=(b>>4)<<6;
            s[g+4]=(a&15)|((b&15)<<4);
        }
        unsigned char *q=dst+16+32*(g/2);
        float inv=a ? 1/(ds*a) : 0;
        for (int j=0;j<32;j++) {
            int v=nearest((x[32*g+j]+dm*b)*inv,0,15);
            if (g%2) q[j]|=v<<4;
            else q[j]=v;
        }
    }
    return 0;
}

static int pack6(const float *x,unsigned char *dst) {
    float steps[16],big=0;
    for (int g=0;g<16;g++) {
        float peak=0;
        for (int j=0;j<16;j++) {
            float v=x[16*g+j];
            if (v*v>peak*peak) peak=v;
        }
        // Orient the larger extreme towards the extra negative code.
        steps[g]=-peak/32;
        float mag=steps[g]<0 ? -steps[g] : steps[g];
        if (mag>big) big=mag;
    }
    float ds=unit(dst+208,big/127);
    if (ds<0) return 1;
    memset(dst,0,192);
    for (int g=0;g<16;g++) {
        int a=ds ? nearest(steps[g]/ds,-128,127) : 0;
        dst[192+g]=a;
        float inv=a ? 1/(ds*a) : 0;
        unsigned char *lo=dst+64*(g/8)+16*(g%4);
        unsigned char *hi=dst+128+32*(g/8)+16*(g%2);
        for (int j=0;j<16;j++) {
            int v=nearest(x[16*g+j]*inv,-32,31)+32;
            lo[j]|=(v&15)<<(4*((g/4)%2));
            hi[j]|=(v>>4)<<(2*((g/2)%4));
        }
    }
    return 0;
}

int gg_pack_k(const float *x,int type,unsigned char *dst) {
    // Includes non-finite inputs and values beyond either format's range.
    for (int i=0;i<256;i++) if (!(x[i]>=-3e8f && x[i]<=3e8f)) return 1;
    if (type==GG_Q4_K) return pack4(x,dst);
    if (type==GG_Q6_K) return pack6(x,dst);
    return 1;
}
