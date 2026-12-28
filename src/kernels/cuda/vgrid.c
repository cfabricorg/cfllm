#include "cf_cuda.h"

// Map the encoder's four-patch groups to the learned position grid,
// rotate Q and K along both axes, or interleave the four merger inputs.
void vgrid(float *x,const float *table,float *out,unsigned op) {
    unsigned i=__cf_tid(),patch=i/1536,j=i%1536;
    if (!op) {
        unsigned row=(patch/48)*2+(patch/2)%2,col=(patch/4%12)*2+patch%2;
        x[i]+=table[(24*row+col)*1536+j];
    } else if (op==1) {
        unsigned k=j%64;
        float c=table[patch*128+k],s=table[patch*128+64+k];
        float *p=x+patch*4608+(j/64)*128+k;
        float a=p[0],b=p[64];
        p[0]=a*c-b*s;
        p[64]=a*s+b*c;
    } else out[patch/4*6144+4*j+patch%4]=x[i];
}
