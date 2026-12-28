#include "../src/kernels/cuda.h"
#include <stdio.h>
#include <string.h>
#include <time.h>

static unsigned short w[260*8192];
static float x[4*8192], low[2][4*256], injection[2][4*4];

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return 1e6*t.tv_sec+t.tv_nsec/1000.;
}

// Swapping the independent projections exercises the general dispatcher
// with identical inputs, destinations, and one stream wait for both paths.
static int measure(int fused,int n) {
    CudaOutput ops[2];
    int i=1-fused;
    ops[i].weights=w;
    ops[i].out=low[fused];
    ops[i].rows=256;
    ops[i].cols=8192;
    ops[fused].weights=w+256*8192;
    ops[fused].out=injection[fused];
    ops[fused].rows=4;
    ops[fused].cols=8192;
    return cuda_project_group(n,x,ops,2);
}

int main(void) {
    if (cuda_start()) return 1;
    for (int i=0; i<260*8192; i++) w[i]=0x3c00+(i%721);
    for (int i=0; i<4*8192; i++) x[i]=(i%27-13)*0.03125f;
    puts("rows,trial,grouped_us,fused_us");
    for (int n=2; n<=4; n++) {
        for (int trial=0; trial<=9; trial++) {
            double times[2];
            for (int step=0; step<2; step++) {
                int mode=(trial+step)%2;
                double start=now();
                for (int i=0; i<32; i++) if (measure(mode,n)) return 1;
                times[mode]=(now()-start)/32;
            }
            if (memcmp(low[0],low[1],256*n*sizeof(float)) ||
                memcmp(injection[0],injection[1],4*n*sizeof(float))) return 1;
            if (trial) printf("%d,%d,%.2f,%.2f\n",n,trial,times[0],times[1]);
        }
    }
    return 0;
}
