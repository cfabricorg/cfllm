#ifndef CFLLM_GGML_H
#define CFLLM_GGML_H
enum { GG_F32=0, GG_F16=1, GG_Q4_0=2, GG_Q4_1=3, GG_Q5_0=6, GG_Q5_1=7, GG_Q8_0=8, GG_Q4_K=12, GG_Q5_K=13, GG_Q6_K=14, GG_BF16=30 };
// Width in elements. K blocks hold 256 values, including the last block.
#ifdef CFLLM_HIP_KERNELS
static __device__ inline
#else
static inline
#endif
long gg_row_bytes(int type,int width) {
    if (width<=0) return 0;
    if (type==GG_F32) return width*4L;
    if (type==GG_Q4_0 || type==GG_Q4_1 || type==GG_Q5_0 || type==GG_Q5_1 || type==GG_Q8_0) {
        long bytes=type==GG_Q4_0 ? 18 : type==GG_Q4_1 ? 20 : type==GG_Q5_0 ? 22 : type==GG_Q5_1 ? 24 : 34;
        return width%32 ? 0 : width/32*bytes;
    }
    if (type==GG_F16 || type==GG_BF16) return width*2L;
    if (width%256) return 0;
    return (width/256)*(type==GG_Q4_K ? 144L : type==GG_Q5_K ? 176L : type==GG_Q6_K ? 210 : 0);
}

int gg_unpack(const unsigned char *src,int type,float *out,int width);
#endif
