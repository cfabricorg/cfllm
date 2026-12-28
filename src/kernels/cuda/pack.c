#include "cf_cuda.h"

// K and rows are multiples of 16. One warp converts a 16 by 16
// BF16 tile into two contiguous 16 by 8 planes for warp MMA.
void pack(const unsigned *src,unsigned long long *dst,unsigned cols) {
    unsigned lane=cf_cuda_lane();
    unsigned tile=__cf_tid()/32;
    unsigned row=tile/(cols/16)*16+lane%16;
    unsigned col=tile%(cols/16)*16+lane/16*8;
    src+=(row*cols+col)/2;
    dst+=__cf_tid()*2;
    unsigned long long a=src[0]|((unsigned long long)src[1]<<32);
    unsigned long long b=src[2]|((unsigned long long)src[3]<<32);
    dst[0]=a;
    dst[1]=b;
}
