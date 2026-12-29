#include "cf_cuda.h"

// One byte holds four ternary weights at offsets 0,32,64,96.
// Integer partial sums and the warp total are exact for these widths.
void fternary(const unsigned char *w,const signed char *x,const float *scales,float *out,
              unsigned rows,unsigned cols,unsigned tile,const unsigned char *second,float *out2,
              unsigned next,const unsigned char *third,float *out3) {
    unsigned lane=cf_cuda_lane(),row=__cf_tid()/32;
    if (row>=rows) {
        row-=rows;
        if (row<next) { w=second; out=out2; }
        else {
            row-=next;
            if (!third || row>=next) return;
            w=third; out=out3;
        }
        rows=next;
    }
    float scale=*(const float *)(w+rows*(cols/4));
    w+=row*(cols/4)+lane;
    int a=0,b=0,c=0,d=0;
    for (unsigned j=lane;j<cols;j+=128) {
        int bits=*w;
        int u=(bits>>6)-1,v=((bits>>4)&3)-1,z=((bits>>2)&3)-1,t=(bits&3)-1;
#define DOT(sum,i) { const signed char *p=x+j+i*cols; sum+=u*p[0]+v*p[32]+z*p[64]+t*p[96]; }
        DOT(a,0)
        if (tile) { DOT(b,1) DOT(c,2) DOT(d,3) }
#undef DOT
        w+=32;
    }
    float y=cf_cuda_warp_sum(a);
    if (!lane) out[row]=y*(scale*scales[0]);
    if (tile) {
        float f=cf_cuda_warp_sum(b),g=cf_cuda_warp_sum(c),h=cf_cuda_warp_sum(d);
        if (!lane) {
            out[rows+row]=f*(scale*scales[1]);
            out[2*rows+row]=g*(scale*scales[2]);
            out[3*rows+row]=h*(scale*scales[3]);
        }
    }
}
