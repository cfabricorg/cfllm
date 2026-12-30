// Fused packed-row dot products. Semantics mirror gg_unpack() in
// ggml.c exactly (same scale/dequantization arithmetic per element);
// only the FP32 materialization and the separate dot pass are fused
// away. Written in portable C99 so CFabric can compile it everywhere;
// ggavx.c supplies wider kernels on hosts that support them.
#include "ggdot.h"
#include "ggml.h"
#include <stddef.h>

// Implemented in ggavx.c (host-compiled AVX2/FMA on x86_64, stubs elsewhere).
extern int gg_avx2_available(void);
extern float gg_avx2_dot_q4k(const unsigned char *src, const float *x, int cols);
extern float gg_avx2_dot_q6k(const unsigned char *src, const float *x, int cols);
extern float gg_avx2_dot_q8_0(const unsigned char *src, const float *x, int cols);
extern float gg_avx2_dot_iq4_xs(const unsigned char *src, const float *x, int cols);
extern float gg_avx2_dot_q4_01(const unsigned char *src, const float *x, int cols, int affine);
extern void gg_avx2_dot4_q4k(const unsigned char *src, const float *x, int cols, float out[4]);
extern void gg_avx2_dot4_q6k(const unsigned char *src, const float *x, int cols, float out[4]);

static float half(const unsigned char *src) {
    unsigned h=src[0]+256u*src[1],e=(h>>10)&31,m=h&1023;
    if (!e) return (h&32768 ? -0x1p-24f : 0x1p-24f)*m;
    union { unsigned u; float f; } v;
    v.u=((h&32768)<<16) | ((e==31 ? 255 : e+112)<<23) | (m<<13);
    return v.f;
}

// Match the pairwise sums in the CUDA kernel. Each table covers four
// input values and every possible sign nibble in the Q1_0 byte stream.
void gg_q1_table(const float *x,int cols,float *table) {
    for (int j=0;j<cols;j+=4,x+=4,table+=16) {
        float a=x[0]+x[1],b=x[0]-x[1],c=x[2]+x[3],d=x[2]-x[3];
#define FOUR(i,y) table[i]=-a+(y); table[i+1]=b+(y); table[i+2]=-b+(y); table[i+3]=a+(y);
        FOUR(0,-c) FOUR(4,d) FOUR(8,-d) FOUR(12,c)
#undef FOUR
    }
}

float gg_q1_dot(const unsigned char *p,int cols,const float *table) {
    float sum=0;
    for (int j=0;j<cols;j+=128,p+=18,table+=512) {
#define PAIR(i) (table[32*(i)+(p[2+i]&15)]+table[32*(i)+16+(p[2+i]>>4)])
#define EIGHT(i) ((PAIR(i)+PAIR(i+1))+(PAIR(i+2)+PAIR(i+3)))
        float a=EIGHT(0)+EIGHT(4),b=EIGHT(8)+EIGHT(12);
        sum+=half(p)*(a+b);
#undef EIGHT
#undef PAIR
    }
    return sum;
}

static float dot_q45k(const unsigned char *p, const float *x, int cols, int high) {
    float acc=0.0f;
    for (int i=0;i<cols;i+=256,p+=high ? 176 : 144,x+=256) {
        float scale=half(p),min=half(p+2);
        const unsigned char *s=p+4;
        for (int g=0;g<8;g++) {
            int a=g<4 ? s[g]&63 : (s[g+4]&15) | ((s[g-4]>>6)<<4);
            int b=g<4 ? s[g+4]&63 : (s[g+4]>>4) | ((s[g]>>6)<<4);
            float d=scale*a,offset=min*b;
            const unsigned char *q=p+16+high*32+32*(g/2);
            int shift=(g%2)*4;
            const float *xg=x+g*32;
            for (int j=0;j<32;j++) {
                int v=(q[j]>>shift)&15;
                if (high) v|=((p[16+j]>>g)&1)<<4;
                acc+=xg[j]*(d*v-offset);
            }
        }
    }
    return acc;
}

static float dot_q6k(const unsigned char *p, const float *x, int cols) {
    float acc=0.0f;
    for (int i=0;i<cols;i+=256,p+=210,x+=256) {
        float scale=half(p+208);
        const signed char *s=(const signed char *)(p+192);
        for (int g=0;g<16;g++) {
            const unsigned char *lo=p+64*(g/8)+16*(g%4);
            const unsigned char *hi=p+128+32*(g/8)+16*(g%2);
            int low_shift=4*((g/4)%2),high_shift=2*((g/2)%4);
            float d=scale*s[g];
            const float *xg=x+g*16;
            for (int j=0;j<16;j++) {
                int v=((lo[j]>>low_shift)&15) | (((hi[j]>>high_shift)&3)<<4);
                acc+=xg[j]*(d*(v-32));
            }
        }
    }
    return acc;
}

static float dot_iq4_xs(const unsigned char *p, const float *x, int cols) {
    float acc=0.0f;
    for (int i=0;i<cols;i+=256,p+=136,x+=256) {
        float d=half(p);
        for (int g=0;g<8;g++) {
            int lo=(p[4+g/2]>>(4*(g%2)))&15;
            int hi=(p[2+g/4]>>(2*(g%4)))&3;
            float scale=d*(lo+16*hi-32);
            const unsigned char *q=p+8+16*g;
            const float *xg=x+32*g;
            for (int j=0;j<16;j++) {
                acc+=scale*iq4_level(q[j]&15)*xg[j];
                acc+=scale*iq4_level(q[j]>>4)*xg[j+16];
            }
        }
    }
    return acc;
}

static float dot_q8_0(const unsigned char *p, const float *x, int cols) {
    float acc=0.0f;
    for (int i=0;i<cols;i+=32,p+=34,x+=32) {
        float scale=half(p);
        const signed char *q=(const signed char *)(p+2);
        float sacc=0.0f;
        for (int j=0;j<32;j++) sacc+=x[j]*q[j];
        acc+=scale*sacc;
    }
    return acc;
}

static float dot_q4_q5(const unsigned char *p, const float *x, int cols, int type) {
    int high=type==GG_Q5_0 || type==GG_Q5_1;
    int affine=type==GG_Q4_1 || type==GG_Q5_1;
    int stride=type==GG_Q4_0 ? 18 : type==GG_Q4_1 ? 20 : type==GG_Q5_0 ? 22 : 24;
    float acc=0.0f;
    for (int i=0;i<cols;i+=32,p+=stride,x+=32) {
        float scale=half(p),min=affine ? half(p+2) : 0.0f;
        const unsigned char *q=p+2+2*affine;
        for (int j=0;j<32;j++) {
            int v=(q[4*high+j%16]>>(j/16*4))&15;
            if (high) v|=((q[j/8]>>(j%8))&1)<<4;
            if (!affine) v-=high ? 16 : 8;
            acc+=x[j]*(scale*v+min);
        }
    }
    return acc;
}

int gg_dot_supported(int type, int cols) {
    if (cols<=0) return 0;
    if (type==GG_Q3_K || type==GG_Q4_K || type==GG_Q5_K || type==GG_Q6_K ||
        type==GG_IQ4_XS) return cols%256==0;
    if (type==GG_Q8_0 || type==GG_Q4_0 || type==GG_Q4_1 ||
        type==GG_Q5_0 || type==GG_Q5_1) return cols%32==0;
    return 0;
}

float gg_dot(const unsigned char *src, int type, const float *x, int cols) {
#ifdef __aarch64__
    float dot;
    if (gg_neon_q4_dot(src,type,x,cols,&dot)) return dot;
#endif
    if (type==GG_Q3_K) {
        float sum=0;
        for (int i=0;i<cols;i+=256,src+=110) {
            float d=gg_half(src+108);
            for (int g=0;g<16;g++) {
                float scale=d*gg_q3_scale(src,g);
                for (int j=16*g;j<16*g+16;j++) sum+=scale*gg_q3_value(src,j)*x[i+j];
            }
        }
        return sum;
    }
    if (gg_avx2_available()) {
        if (type==GG_Q4_K) return gg_avx2_dot_q4k(src,x,cols);
        if (type==GG_Q6_K) return gg_avx2_dot_q6k(src,x,cols);
        if (type==GG_Q8_0) return gg_avx2_dot_q8_0(src,x,cols);
        if (type==GG_IQ4_XS) return gg_avx2_dot_iq4_xs(src,x,cols);
        if (type==GG_Q4_0) return gg_avx2_dot_q4_01(src,x,cols,0);
        if (type==GG_Q4_1) return gg_avx2_dot_q4_01(src,x,cols,1);
    }
    if (type==GG_Q4_K) return dot_q45k(src,x,cols,0);
    if (type==GG_Q5_K) return dot_q45k(src,x,cols,1);
    if (type==GG_Q6_K) return dot_q6k(src,x,cols);
    if (type==GG_Q8_0) return dot_q8_0(src,x,cols);
    if (type==GG_IQ4_XS) return dot_iq4_xs(src,x,cols);
    return dot_q4_q5(src,x,cols,type);
}

extern int gg_avx512_available(void);
extern void gg_avx512_dot8_q4k(const unsigned char *src, const float *x, int cols, float out[8]);
extern void gg_avx512_dot8_q6k(const unsigned char *src, const float *x, int cols, float out[8]);

void gg_dot8(const unsigned char *src, int type, const float *x, int cols, float out[8]) {
    if (gg_avx512_available()) {
        if (type==GG_Q4_K) { gg_avx512_dot8_q4k(src,x,cols,out); return; }
        if (type==GG_Q6_K) { gg_avx512_dot8_q6k(src,x,cols,out); return; }
    }
    gg_dot4(src,type,x,cols,out);
    gg_dot4(src,type,x+(long)4*cols,cols,out+4);
}

void gg_dot4(const unsigned char *src, int type, const float *x, int cols, float out[4]) {
    if (gg_avx2_available()) {
        if (type==GG_Q4_K) { gg_avx2_dot4_q4k(src,x,cols,out); return; }
        if (type==GG_Q6_K) { gg_avx2_dot4_q6k(src,x,cols,out); return; }
    }
    for (int t=0;t<4;t++) out[t]=gg_dot(src,type,x+(long)t*cols,cols);
}

// Batched packed-weight projection. The public entry points live here and
// dispatch to AVX-512 or NEON. Without either implementation the
// caller keeps using the per-row dot kernels, which stay the portable
// path and the correctness reference.
extern int gg_avx512_gemm_supported(int type,int cols);
extern int gg_avx512_gemm_begin(GgGemm *g,GgScratch *ws,int type,const unsigned char *W,long wstride,
                                int rows,int cols,const float *X,int nt,float *Y);
extern void gg_avx512_gemm_pack_rows(void *arg,int lane,int lanes);
extern void gg_avx512_gemm_rows(void *arg,int lane,int lanes);
extern void gg_avx512_gemm_scatter_rows(void *arg,int lane,int lanes);
extern void gg_avx512_gemm_end(GgGemm *g);
extern void gg_avx512_gemm_release(GgScratch *ws);

int gg_gemm_supported(int type,int cols) {
    return gg_avx512_available() ? gg_avx512_gemm_supported(type,cols) : gg_neon_gemm_supported(type,cols);
}

int gg_gemm_begin(GgGemm *g,GgScratch *ws,int type,const unsigned char *W,long wstride,
                   int rows,int cols,const float *X,int nt,float *Y) {
    g->active=0; g->Xt=NULL; g->Yt=NULL;
    if (!gg_avx512_available()) {
        if (!gg_neon_gemm_supported(type,cols) || rows<=0 || nt<=0) return 0;
        g->type=type; g->rows=rows; g->cols=cols; g->nt=g->nt_real=nt;
        g->W=W; g->wstride=wstride; g->X=X; g->Y=Y; g->ws=ws;
        g->int8=0; g->ntt=0; g->nb=0; g->next_block=0; g->active=1;
        return 1;
    }
    return gg_avx512_gemm_begin(g,ws,type,W,wstride,rows,cols,X,nt,Y);
}

void gg_gemm_pack_rows(void *arg,int lane,int lanes) {
    if (gg_avx512_available()) gg_avx512_gemm_pack_rows(arg,lane,lanes);
}

void gg_gemm_rows(void *arg,int lane,int lanes) {
    if (gg_avx512_available()) gg_avx512_gemm_rows(arg,lane,lanes);
    else gg_neon_gemm_rows(arg,lane,lanes);
}

void gg_gemm_scatter_rows(void *arg,int lane,int lanes) {
    if (gg_avx512_available()) gg_avx512_gemm_scatter_rows(arg,lane,lanes);
}

void gg_gemm_end(GgGemm *g) {
    if (g->active && g->Yt) gg_avx512_gemm_end(g);
    g->active=0;
}

void gg_gemm_release(GgScratch *ws) {
    if (ws) gg_avx512_gemm_release(ws);
}
