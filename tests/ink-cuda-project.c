#include "../src/kernels/cuda.h"
#include "../src/models/inkling.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef SIMULATE_CUDA
#include "ink-cuda.c"
#endif
#include "ink-indexed.h"

static int packed(const float *x,int n,const CudaOutput *ops,int count,const unsigned char *indices,unsigned compact) {
    return cuda_ink_project(x,n,ops,count,indices,1,compact);
}

static int dense(int cols) {
    unsigned short *w=malloc(7*cols*sizeof(short));
    float *x=malloc(3*cols*sizeof(float)),out[5][7];
    for (int i=0;i<7*cols;i++) w[i]=0x3f80+((i/cols)%7);
    for (int i=0;i<3*cols;i++) x[i]=1+i/cols;
    void *dev;
    if (cuda_ink_upload(w,7*cols*sizeof(short),&dev)) return 1;
    unsigned char rows[]={0,0,0,1,2};
    CudaOutput ops[5];
    for (int i=0;i<5;i++) ops[i]=(CudaOutput){dev,out[i],7-i,cols};
    if (!cuda_ink_project(x,2,ops,5,rows,0,0) || cuda_ink_project(x,3,ops,5,rows,0,0)) return 1;
    for (int i=0;i<5;i++) for (int r=0;r<7-i;r++)
        if (out[i][r]!=(1+rows[i])*cols*(1+r/128.f)) return 1;
    free(w);
    free(x);
    return 0;
}

int main(void) {
    if (cuda_ink_start() || dense(2304) || dense(3072) ||
        indexed(1152,cuda_ink_upload,packed) || indexed(2304,cuda_ink_upload,packed)) return 1;
#ifdef SIMULATE_CUDA
    if (stage || waits!=4) return 1;
#endif
    puts("Inkling CUDA dense groups, SF4, S3 and S4 passed");
    return 0;
}
