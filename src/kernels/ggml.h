#ifndef CFLLM_GGML_H
#define CFLLM_GGML_H
enum { GG_F32=0, GG_F16=1, GG_Q4_0=2, GG_Q4_1=3, GG_Q5_0=6, GG_Q5_1=7, GG_Q8_0=8, GG_Q3_K=11, GG_Q4_K=12, GG_Q5_K=13, GG_Q6_K=14, GG_IQ4_NL=20, GG_IQ4_XS=23, GG_BF16=30, GG_Q1_0=41 };
// Width in elements. K blocks hold 256 values, including the last block.
#ifdef CFLLM_HIP_KERNELS
static __host__ __device__ inline
#else
static inline
#endif
long gg_row_bytes(int type,int width) {
    if (width<=0) return 0;
    if (type==GG_Q1_0) return width%128 ? 0 : width/128*18L;
    if (type==GG_IQ4_NL) return width%32 ? 0 : width/32*18L;
    if (type==GG_IQ4_XS) return width%256 ? 0 : width/256*136L;
    if (type==GG_F32) return width*4L;
    if (type==GG_Q4_0 || type==GG_Q4_1 || type==GG_Q5_0 || type==GG_Q5_1 || type==GG_Q8_0) {
        long bytes=type==GG_Q4_0 ? 18 : type==GG_Q4_1 ? 20 : type==GG_Q5_0 ? 22 : type==GG_Q5_1 ? 24 : 34;
        return width%32 ? 0 : width/32*bytes;
    }
    if (type==GG_F16 || type==GG_BF16) return width*2L;
    if (width%256) return 0;
    if (type==GG_Q3_K) return width/256*110L;
    return (width/256)*(type==GG_Q4_K ? 144L : type==GG_Q5_K ? 176L : type==GG_Q6_K ? 210 : 0);
}

// GGML nonlinear nibble levels. Express as constants so both GPU
// compilers can inline this without a device-global lookup table.
#ifdef CFLLM_HIP_KERNELS
static __device__ inline
#else
static inline
#endif
float iq4_level(unsigned i) {
    if (i<4) return i==0 ? -127.f : i==1 ? -104.f : i==2 ? -83.f : -65.f;
    if (i<8) return i==4 ? -49.f : i==5 ? -35.f : i==6 ? -22.f : -10.f;
    if (i<12) return i==8 ? 1.f : i==9 ? 13.f : i==10 ? 25.f : 38.f;
    return i==12 ? 53.f : i==13 ? 69.f : i==14 ? 89.f : 113.f;
}

// Q3_K stores 32 mask bytes, 64 packed low bytes, 16 six-bit
// scales and an FP16 multiplier. Each scale covers 16 values.
#ifdef CFLLM_HIP_KERNELS
static __device__ inline
#else
static inline
#endif
int gg_q3_scale(const unsigned char *p,int g) {
    int lo=(p[96+g%8]>>(4*(g/8)))&15;
    int hi=(p[104+g%4]>>(2*(g/4)))&3;
    return lo+16*hi-32;
}

#ifdef CFLLM_HIP_KERNELS
static __device__ inline
#else
static inline
#endif
int gg_q3_value(const unsigned char *p,int j) {
    int g=j/32;
    int lo=(p[32+j/128*32+j%32]>>(2*(g%4)))&3;
    return lo-((p[j%32]&(1<<g)) ? 0 : 4);
}

#ifndef CFLLM_HIP_KERNELS
static inline float gg_half(const unsigned char *src) {
    unsigned h=src[0]+256u*src[1],e=(h>>10)&31,m=h&1023;
    if (!e) return (h&32768 ? -0x1p-24f : 0x1p-24f)*m;
    union { unsigned u; float f; } v;
    v.u=((h&32768)<<16) | ((e==31 ? 255 : e+112)<<23) | (m<<13);
    return v.f;
}

// Expand whole 34-byte Q8_0 blocks into 32 BF16 values each.
static inline void gg_q8_bf16(const unsigned char *src,long bytes,unsigned short *dst) {
    for (long i=0;i<bytes;i+=34) {
        float scale=gg_half(src+i);
        for (int j=0;j<32;j++) {
            union { float f; unsigned u; } v;
            v.f=scale*(signed char)src[i+2+j];
            // Round to nearest BF16, ties to even.
            *dst++=(v.u+0x7fff+((v.u>>16)&1))>>16;
        }
    }
}

#endif
int gg_unpack(const unsigned char *src,int type,float *out,int width);
// Encode exactly 256 values into one Q4_K or Q6_K block.
int gg_pack_k(const float *x,int type,unsigned char *dst);
#endif
