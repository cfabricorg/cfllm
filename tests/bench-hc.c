#include "../src/kernels/cuda.h"
#include <stdio.h>
#include <time.h>
#include <math.h>

extern void cf_hc_gate_mix(const float *, const float *, float *, int);
static unsigned short w[8192*256];
static float low[4*256], x[4*8192], gates[4*8192], y[2][4*2048];

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return 1e6*t.tv_sec+t.tv_nsec/1000.;
}

static int measure(int mode,int rows) {
    if (mode) return cuda_hc_mix(rows,w,low,x,y[1]);
    if (rows==4) {
        if (cuda_bf16_four(w,low,gates,8192,256)) return 1;
    } else if (cuda_bf16(w,low,gates,8192,256)) return 1;
    for (int r=0; r<rows; r++)
        cf_hc_gate_mix(x+r*8192,gates+r*8192,y[0]+2048*r,2048);
    return 0;
}

int main(void) {
    if (cuda_start()) return 1;
    for (int i=0; i<8192*256; i++) w[i]=0x3c00+(i%721);
    for (int i=0; i<4*8192; i++) x[i]=(i%27-13)*0.03125f;
    for (int i=0; i<4*256; i++) low[i]=(i%37-18)*0.125f;
    puts("rows,trial,cpu_mix_us,cuda_mix_us");
    for (int n=1; n<=4; n+=3) {
        for (int trial=0; trial<=9; trial++) {
            double times[2];
            for (int step=0; step<2; step++) {
                int mode=(trial+step)%2;
                double start=now();
                for (int i=0; i<64; i++) if (measure(mode,n)) return 1;
                times[mode]=(now()-start)/64;
            }
            for (int i=0; i<2048*n; i++)
                if (!(fabs(y[0][i]-y[1][i])<0.00005*(1+fabs(y[0][i])))) return 1;
            if (trial) printf("%d,%d,%.2f,%.2f\n",n,trial,times[0],times[1]);
        }
    }
    return 0;
}
