// Q/V LoRA backward, dX += dY W. Each lane owns one BF16 column
// or an adjacent NVFP4 pair. Walk output rows in the host reduction
// order, sharing every loaded weight across four sequence positions.
#include "cf_cuda.h"
#include "nvfp4.h"

void rowgrad(const unsigned char *w,const unsigned char *scales,float factor,
             unsigned rows,unsigned cols,const float *dy,float *dx,unsigned n) {
    unsigned width=scales ? cols/2 : cols;
    unsigned t=__cf_tid()/width*4,col=__cf_tid()%width;
    if (t>=n) return;
    dy+=t*rows;
    dx+=t*cols+(scales ? 2*col : col);
    unsigned b=t+1<n ? 1 : 0,c=t+2<n ? 2 : 0,d=t+3<n ? 3 : 0;
    float a0=dx[0],b0=dx[b*cols],c0=dx[c*cols],d0=dx[d*cols];
    float a1=0,b1=0,c1=0,d1=0;
    if (!scales) {
        const unsigned short *p=(const unsigned short *)w+col;
#define BF(i) do { \
    float val=cf_cuda_from_bf16(p[(i)*cols]); \
    a0+=dy[i]*val; b0+=dy[b*rows+(i)]*val; \
    c0+=dy[c*rows+(i)]*val; d0+=dy[d*rows+(i)]*val; \
} while (0)
        for (unsigned j=0;j<rows;j+=4) {
            BF(j);
            BF(j+1);
            BF(j+2);
            BF(j+3);
        }
#undef BF
    } else {
        a1=dx[1]; b1=dx[b*cols+1]; c1=dx[c*cols+1]; d1=dx[d*cols+1];
        for (unsigned j=0;j<rows;j++) {
            unsigned k=j*width+col;
            float s=nv_scale(scales[k/8])*factor;
            unsigned long long pair=cf_cuda_unpack_e2m1x4(w[k]);
            float lo=cf_cuda_from_f16(pair)*s,hi=cf_cuda_from_f16(pair>>16)*s;
            float ya=dy[j],yb=dy[b*rows+j],yc=dy[c*rows+j],yd=dy[d*rows+j];
            a0+=ya*lo; b0+=yb*lo; c0+=yc*lo; d0+=yd*lo;
            a1+=ya*hi; b1+=yb*hi; c1+=yc*hi; d1+=yd*hi;
        }
        dx[1]=a1;
        if (b) dx[cols+1]=b1;
        if (c) dx[2*cols+1]=c1;
        if (d) dx[3*cols+1]=d1;
    }
    dx[0]=a0;
    if (b) dx[cols]=b0;
    if (c) dx[2*cols]=c0;
    if (d) dx[3*cols]=d0;
}
