#include "cf_cuda.h"

// Merge only the low-rank projection shadow. The target stays immutable.
void bdmerge(const unsigned short *base,const unsigned short *a,const unsigned short *b,
             unsigned short *out,unsigned cols,unsigned rank) {
    unsigned i=__cf_tid(), row=i/cols, col=i%cols;
    float acc=0;
    for (unsigned j=0;j<rank;j++)
        acc+=cf_cuda_from_bf16(b[row*rank+j])*cf_cuda_from_bf16(a[j*cols+col]);
    out[i]=cf_cuda_to_bf16(cf_cuda_from_bf16(base[i])+acc);
}
