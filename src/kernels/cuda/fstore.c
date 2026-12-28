#include "cf_cuda.h"

void fstore(unsigned short *dst,const float *k,const float *v,unsigned keys,unsigned stride) {
    unsigned i=__cf_tid();
    if (i<stride) dst[i]=cf_cuda_to_f16(i<keys ? k[i] : v[i-keys]);
}
