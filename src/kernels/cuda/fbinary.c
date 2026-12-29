#include "cf_cuda.h"

// One warp consumes a 128-sign block at a time. XOR the sign into
// four adjacent floats before multiplying their sum by the block scale.
// A tile reuses both the four signs and the scale across four tokens.
void fbinary(const unsigned char *w,const float *x,float *out,unsigned rows,unsigned cols,unsigned tile) {
    unsigned lane=cf_cuda_lane(),row=__cf_tid()/32;
    if (row>=rows) return;
    w+=row*(cols/128*18);
    float a=0,b=0,c=0,d=0;
    for (unsigned j=4*lane;j<cols;j+=128) {
        unsigned bits=(~w[2+lane/2])>>(lane%2*4);
        unsigned s0=bits<<31,s1=(bits&2)<<30,s2=(bits&4)<<29,s3=(bits&8)<<28;
        float scale=cf_cuda_from_f16(*(const unsigned short *)w);
#define DOT(v,i) { \
        const float *p=x+j+i*cols; \
        unsigned long long lo=cf_cuda_load_f32x2(p),hi=cf_cuda_load_f32x2(p+2); \
        float u=cf_cuda_uint_as_float((unsigned)lo^s0)+cf_cuda_uint_as_float((unsigned)(lo>>32)^s1); \
        float z=cf_cuda_uint_as_float((unsigned)hi^s2)+cf_cuda_uint_as_float((unsigned)(hi>>32)^s3); \
        v+=(u+z)*scale; }
        DOT(a,0)
        if (tile) { DOT(b,1) DOT(c,2) DOT(d,3) }
#undef DOT
        w+=18;
    }
    a=cf_cuda_warp_sum(a);
    if (!lane) out[row]=a;
    if (tile) {
        b=cf_cuda_warp_sum(b); c=cf_cuda_warp_sum(c); d=cf_cuda_warp_sum(d);
        if (!lane) { out[rows+row]=b; out[2*rows+row]=c; out[3*rows+row]=d; }
    }
}
