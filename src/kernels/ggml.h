#ifndef CFLLM_GGML_H
#define CFLLM_GGML_H
enum { GG_F32=0, GG_F16=1, GG_Q5_0=6, GG_Q8_0=8, GG_Q4_K=12, GG_Q5_K=13, GG_Q6_K=14, GG_BF16=30 };
// Width in elements. K blocks hold 256 values, including the last block.
static inline long gg_row_bytes(int type,int width) {
    if (width<=0) return 0;
    if (type==GG_F32) return width*4L;
    if (type==GG_Q8_0 || type==GG_Q5_0) return width%32 ? 0 : width/32*(type==GG_Q8_0 ? 34L : 22L);
    if (type==GG_F16 || type==GG_BF16) return width*2L;
    if (width%256) return 0;
    return (width/256)*(type==GG_Q4_K ? 144L : type==GG_Q5_K ? 176L : type==GG_Q6_K ? 210 : 0);
}

int gg_unpack(const unsigned char *src,int type,float *out,int width);
#endif
