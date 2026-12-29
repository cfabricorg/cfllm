#include "cf_cuda.h"

// Eight equal 128-aligned K partitions. Preserve the same binary tree for
// all sequence lengths and keep the reduction independent of launch order.
void diffsum(const float *partial,float *out,unsigned stride) {
    unsigned i=__cf_tid();
    const float *p=partial+i;
    out[i]=((p[0]+p[stride])+(p[2*stride]+p[3*stride]))+
           ((p[4*stride]+p[5*stride])+(p[6*stride]+p[7*stride]));
}
