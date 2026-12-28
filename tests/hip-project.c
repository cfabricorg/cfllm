#include "../src/models/inkling.h"
#include "../src/kernels/hip.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static unsigned short bf16(float x) {
    unsigned bits;
    memcpy(&bits,&x,4);
    return bits>>16;
}

static float widen(unsigned short x) {
    unsigned bits=(unsigned)x<<16;
    float y;
    memcpy(&y,&bits,4);
    return y;
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec+1e-9*t.tv_nsec;
}

static int check_shape(HipProject run,int cols,int bench) {
    int rows=bench ? 8192 : 19;
    unsigned short *w=malloc(rows*cols*2), *z=malloc((rows/2)*cols*2);
    float *x=malloc(8*cols*4), *a=malloc((8*rows+1)*4), *b=malloc((8*(rows/2)+1)*4);
    if (!w || !z || !x || !a || !b) return 1;
    for (int i=0;i<rows*cols;i++) w[i]=bf16(sinf(i*0.131f)*0.1f);
    for (int i=0;i<(rows/2)*cols;i++) z[i]=bf16(cosf(i*0.073f)*0.05f);
    CudaOutput ops[]={{w,a,rows,cols},{z,b,rows/2,cols}};
    for (int n=1;n<=8;n++) {
        for (int i=0;i<8*cols;i++) x[i]=cosf(i*0.033f+n);
        a[n*rows]=b[n*(rows/2)]=1234;
        if (run(n,x,ops,2)) return 1;
        for (int i=0;i<2;i++) {
            CudaOutput op=ops[i];
            if (op.out[n*op.rows]!=1234) return 1;
            for (int t=0;t<n;t++) for (int r=0;r<op.rows;r++) {
                double ref=0;
                for (int k=0;k<cols;k++)
                    ref+=(double)x[t*cols+k]*widen(((const unsigned short *)op.weights)[r*cols+k]);
                float got=op.out[t*op.rows+r];
                if (!(fabs(got-ref)<=2e-5+2e-5*fabs(ref))) {
                    fprintf(stderr,"batch %d token %d row %d: %g vs %g\n",n,t,r,got,ref);
                    return 1;
                }
            }
        }
        if (bench) {
            double start=now();
            for (int i=0;i<100;i++) if (run(n,x,ops,2)) return 1;
            double us=(now()-start)*10000;
            printf("batch %d: %.2f us/group, %.2f tokens/s (projection only)\n",n,us,1e6*n/us);
        }
    }
    unsigned char indices[]={7,2};
    if (hip_project_rows(x,7,ops,2,indices)!=1 || hip_project_rows(x,8,ops,2,indices)) return 1;
    for (int i=0;i<2;i++) for (int r=0;r<ops[i].rows;r++) {
        double ref=0;
        for (int k=0;k<cols;k++)
            ref+=x[indices[i]*cols+k]*widen(((const unsigned short *)ops[i].weights)[r*cols+k]);
        if (!(fabs(ops[i].out[r]-ref)<=2e-5+2e-5*fabs(ref))) return 1;
    }
    free(x);
    free(a);
    free(b);
    // Keep mapped weights valid for the process-lifetime device cache.
    return 0;
}

#include "ink-indexed.h"

int main(int argc,char **argv) {
    HipProject run=cfllm_hip_init();
    if (!run) return 1;
    if (argc>1) return check_shape(run,2048,1);
    if (indexed(1152,hip_expert_upload,hip_indexed) || indexed(2304,hip_expert_upload,hip_indexed)) return 1;
    puts("Mixed SF4, S3 and S4 projections passed at both Inkling expert widths");
    int widths[]={1,31,32,33,63,64,65,127,128,129,515};
    for (int i=0;i<sizeof(widths)/sizeof(int);i++)
        if (check_shape(run,widths[i],0)) return 1;
    puts("Grouped BF16 projections passed for batches 1..8 and 11 column counts");
    return 0;
}
