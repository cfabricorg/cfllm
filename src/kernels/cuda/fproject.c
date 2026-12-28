#include "cf_cuda.h"
#include "../ggml.h"

// One warp per packed row. A slice is a head or a selected expert and
// stays in the checkpoint's original orientation. Step counts FP32 inputs.
void fproject(const unsigned char *w,const float *x,float *y,unsigned type,
              unsigned rows,unsigned cols,unsigned stride,unsigned step,unsigned count,const int *ids) {
    unsigned lane=cf_cuda_lane(),warp=__cf_tid()/32;
    if (warp>=rows*count) return;
    unsigned group=warp/rows,slice=ids ? ids[group] : group;
    w+=((unsigned long)slice*rows+warp%rows)*stride;
    x+=step*group;
    float sum=0;
    for (unsigned j=lane;j<cols;j+=32) {
        float v;
        if (type==GG_F32) v=((const float *)w)[j];
        else if (type==GG_F16) v=cf_cuda_from_f16(((const unsigned short *)w)[j]);
        else if (type==GG_BF16) v=cf_cuda_from_bf16(((const unsigned short *)w)[j]);
        else if (type==GG_Q8_0) {
            const unsigned char *p=w+(j/32)*34;
            v=cf_cuda_from_f16(*(const unsigned short *)p)*((const signed char *)p)[2+lane];
        } else if (type==GG_Q5_0) {
            const unsigned char *p=w+(j/32)*22;
            unsigned hi=(p[2+lane/8]>>(lane%8))&1,lo=(p[6+lane%16]>>(lane/16*4))&15;
            v=cf_cuda_from_f16(*(const unsigned short *)p)*((int)(lo+16*hi)-16);
        } else if (type==GG_Q6_K) {
            const unsigned char *p=w+(j/256)*210;
            unsigned g=j%256/32;
            unsigned lo=(p[g/4*64+g%2*32+lane]>>(g/2%2*4))&15;
            unsigned hi=(p[128+g/4*32+lane]>>(g%4*2))&3;
            float d=cf_cuda_from_f16(*(const unsigned short *)(p+208));
            v=d*((const signed char *)p)[192+g*2+lane/16]*((int)(lo+16*hi)-32);
        } else {
            unsigned high=type==GG_Q5_K ? 32 : 0;
            const unsigned char *p=w+(j/256)*(144+high);
            unsigned g=j%256/32;
            const unsigned char *s=p+4;
            int a=g<4 ? s[g]&63 : (s[g+4]&15)|((s[g-4]>>6)<<4);
            int b=g<4 ? s[g+4]&63 : (s[g+4]>>4)|((s[g]>>6)<<4);
            unsigned q=(p[16+high+32*(g/2)+lane]>>(g%2*4))&15;
            if (high) q|=((p[16+lane]>>g)&1)<<4;
            v=cf_cuda_from_f16(*(const unsigned short *)p)*a*q-
              cf_cuda_from_f16(*(const unsigned short *)(p+2))*b;
        }
        sum+=x[j]*v;
    }
    sum=cf_cuda_warp_sum(sum);
    if (!lane) y[warp]=sum;
}
