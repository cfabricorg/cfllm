#include "cf_cuda.h"

// One warp computes a 16 x 8 shadow tile. A is stored [rank, in],
// B is [out, rank]. Gather the transposed A fragment in registers.
// The rank-one shared gate has just one output row.
void bdmerge(const unsigned short *base,const unsigned short *a,const unsigned short *b,
             unsigned short *out,unsigned cols,unsigned rank,unsigned packed) {
    unsigned lane=cf_cuda_lane(), tile=__cf_tid()/32;
    if (rank==1) {
        unsigned i=__cf_tid();
        out[i]=cf_cuda_to_bf16(cf_cuda_from_bf16(base[i])+
            cf_cuda_from_bf16(a[i%cols])*cf_cuda_from_bf16(b[i/cols]));
        return;
    }
    unsigned g=lane/4, pair=lane%4;
    unsigned row=(tile/(cols/8))*16+g, col=tile%(cols/8)*8;
    const unsigned short *u=b+row*128+2*pair;
    const unsigned short *v=a+2*pair*cols+col+g;
    cf_cuda_mma_zero();
    for (unsigned j=0;j<8;j++) {
        unsigned long x=u[0]|((unsigned long)u[1]<<16)|((unsigned long)u[1024]<<32)|((unsigned long)u[1025]<<48);
        unsigned long y=u[8]|((unsigned long)u[9]<<16)|((unsigned long)u[1032]<<32)|((unsigned long)u[1033]<<48);
        unsigned long z=v[0]|((unsigned long)v[cols]<<16)|
                        ((unsigned long)v[8*cols]<<32)|((unsigned long)v[9*cols]<<48);
        cf_cuda_mma_accum_bf16(x,y,z);
        u+=16;
        v+=16*cols;
    }
    unsigned pos=row*cols+col+2*pair;
    // A warp already owns one 16 x 8 plane of the packed Chapel
    // projection. Write it directly, bypassing a second full-size copy.
    unsigned dest=packed ? tile*128+g*8+2*pair : pos;
    out[dest]=cf_cuda_to_bf16(cf_cuda_from_bf16(base[pos])+cf_cuda_mma_read(0));
    out[dest+1]=cf_cuda_to_bf16(cf_cuda_from_bf16(base[pos+1])+cf_cuda_mma_read(1));
    pos+=8*cols;
    dest+=packed ? 64 : 8*cols;
    out[dest]=cf_cuda_to_bf16(cf_cuda_from_bf16(base[pos])+cf_cuda_mma_read(2));
    out[dest+1]=cf_cuda_to_bf16(cf_cuda_from_bf16(base[pos+1])+cf_cuda_mma_read(3));
}
