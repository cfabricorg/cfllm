#include "cf_cuda.h"

void fstore(unsigned short *dst,const float *k,const float *v,unsigned keys,unsigned stride) {
    unsigned i=__cf_tid();
    if (keys==stride) {
        // GLM has 512 shared key/value channels followed by 64 rotary
        // channels. Interleave four stripes of 32 for one 64-bit load
        // per lane. The final two stripes need one 32-bit load.
        if (i>=stride/2) return;
        unsigned row=i/288,j=i-row*288;
        unsigned a=j<256 ? j/64*128+(j%64)/2+(j%2)*64 : 512+j-256;
        k+=row*576+a;
        ((unsigned *)dst)[i]=cf_cuda_pack_f16(k[0],k[32]);
    } else if (i<stride) dst[i]=cf_cuda_to_f16(i<keys ? k[i] : v[i-keys]);
}
