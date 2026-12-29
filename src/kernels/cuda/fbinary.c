#include "cf_cuda.h"

// One warp consumes two adjacent Q1_0 rows, each 128 signs at a time.
// The activation loads serve both rows and each lane applies four signs.
void fbinary(const unsigned char *w,const float *x,float *out,unsigned rows,unsigned cols,unsigned tile) {
    unsigned lane=cf_cuda_lane(),row=__cf_tid()/32*(tile ? 1 : 2);
    if (row>=rows) return;
    unsigned stride=cols/128*18;
    w+=row*stride;
    const unsigned char *other=w+(row+1<rows ? stride : 0);
    float a=0,b=0,c=0,d=0;
    for (unsigned j=4*lane;j<cols;j+=128) {
        unsigned bits=(~w[2+lane/2])>>(lane%2*4);
        float scale=cf_cuda_from_f16(*(const unsigned short *)w);
#define LOAD(i) \
        unsigned long long lo=cf_cuda_load_f32x2(x+j+i*cols),hi=cf_cuda_load_f32x2(x+j+i*cols+2);
#define DOT(v) { \
        float u=cf_cuda_uint_as_float((unsigned)lo^(bits<<31))+cf_cuda_uint_as_float((unsigned)(lo>>32)^((bits&2)<<30)); \
        float z=cf_cuda_uint_as_float((unsigned)hi^((bits&4)<<29))+cf_cuda_uint_as_float((unsigned)(hi>>32)^((bits&8)<<28)); \
        v+=(u+z)*scale; }
        LOAD(0) DOT(a)
        if (tile) {
            { LOAD(1) DOT(b) }
            { LOAD(2) DOT(c) }
            { LOAD(3) DOT(d) }
        } else {
            bits=(~other[2+lane/2])>>(lane%2*4);
            scale=cf_cuda_from_f16(*(const unsigned short *)other);
            DOT(b)
            other+=18;
        }
#undef LOAD
#undef DOT
        w+=18;
    }
    a=cf_cuda_warp_sum(a); b=cf_cuda_warp_sum(b);
    if (!lane) out[row]=a;
    if (tile) {
        c=cf_cuda_warp_sum(c); d=cf_cuda_warp_sum(d);
        if (!lane) { out[rows+row]=b; out[2*rows+row]=c; out[3*rows+row]=d; }
    } else if (!lane && row+1<rows) out[row+1]=b;
}
