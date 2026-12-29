#include "cf_cuda.h"
#include "ggvalue.h"

// One warp per packed row. A slice is a head or a selected expert and
// stays in the checkpoint's original orientation. Step counts FP32 inputs.
void fproject(const unsigned char *w,const float *x,float *y,unsigned type,
              unsigned rows,unsigned cols,unsigned stride,unsigned step,unsigned count,const int *ids) {
    unsigned lane=cf_cuda_lane(),warp=__cf_tid()/32;
    // The F16 vocabulary head dominates weight traffic on BitNet. Load
    // four contiguous half weights per lane and reuse them across tokens.
    if (type==GG_F16 && count<=1 && !ids && cols%128==0) {
        if (warp>=rows) return;
        const unsigned *p=(const unsigned *)(w+(unsigned long)warp*stride);
        float a=0,b=0,c=0,d=0;
        for (unsigned j=4*lane;j<cols;j+=128) {
            unsigned lo=p[j/2],hi=p[j/2+1];
            float u=cf_cuda_from_f16(lo),v=cf_cuda_from_f16(lo>>16);
            float z=cf_cuda_from_f16(hi),t=cf_cuda_from_f16(hi>>16);
#define DOT(sum,i) { \
            const float *q=x+i*cols+j; \
            unsigned long long m=cf_cuda_load_f32x2(q),n=cf_cuda_load_f32x2(q+2); \
            sum+=(u*cf_cuda_uint_as_float(m)+v*cf_cuda_uint_as_float(m>>32))+ \
                 (z*cf_cuda_uint_as_float(n)+t*cf_cuda_uint_as_float(n>>32)); }
            DOT(a,0)
            if (!count) { DOT(b,1) DOT(c,2) DOT(d,3) }
#undef DOT
        }
        a=cf_cuda_warp_sum(a);
        if (!lane) y[warp]=a;
        if (!count) {
            b=cf_cuda_warp_sum(b); c=cf_cuda_warp_sum(c); d=cf_cuda_warp_sum(d);
            if (!lane) { y[rows+warp]=b; y[2*rows+warp]=c; y[3*rows+warp]=d; }
        }
        return;
    }
    // A dense verification tile shares one unpack across four positions.
    // A zero slice count distinguishes this from four expert slices.
    if (!count) {
        if (warp>=rows) return;
        w+=(unsigned long)warp*stride;
        float a=0,b=0,c=0,d=0;
        for (unsigned j=lane;j<cols;j+=32) {
            float v=gg_value(w,type,j);
            a+=x[j]*v; b+=x[cols+j]*v;
            c+=x[2*cols+j]*v; d+=x[3*cols+j]*v;
        }
        a=cf_cuda_warp_sum(a); b=cf_cuda_warp_sum(b);
        c=cf_cuda_warp_sum(c); d=cf_cuda_warp_sum(d);
        if (!lane) {
            y[warp]=a; y[rows+warp]=b; y[2*rows+warp]=c; y[3*rows+warp]=d;
        }
        return;
    }
    if (warp>=rows*count) return;
    // A small FP32 router has too few rows to hide dependent loads.
    // Unroll independent loads while preserving each lane's sum order.
    if (type==GG_F32 && count==1 && !ids && cols%512==0) {
        const float *p=(const float *)w+warp*cols+lane;
        float dot=0;
        for (unsigned j=lane;j<cols;j+=512) {
#define TERM(i) dot+=p[32*i]*x[j+32*i];
            TERM(0) TERM(1) TERM(2) TERM(3) TERM(4) TERM(5) TERM(6) TERM(7)
            TERM(8) TERM(9) TERM(10) TERM(11) TERM(12) TERM(13) TERM(14) TERM(15)
#undef TERM
            p+=512;
        }
        dot=cf_cuda_warp_sum(dot);
        if (!lane) y[warp]=dot;
        return;
    }
    unsigned group=warp/rows,slice=ids ? ids[group] : group;
    w+=((unsigned long)slice*rows+warp%rows)*stride;
    x+=step*group;
    float sum=0;
    for (unsigned j=lane;j<cols;j+=32) sum+=x[j]*gg_value(w,type,j);
    sum=cf_cuda_warp_sum(sum);
    if (!lane) y[warp]=sum;
}
