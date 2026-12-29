#include "../src/kernels/qwen4.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static double micros(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return 1e6*t.tv_sec+t.tv_nsec/1000.;
}

static void reference(float *x,const float *input,const float *conv,int n) {
    for (int i=0; i<n; i++) {
        float z=conv[i];
        x[i]+=input[i]+z/(1+exp(-z));
    }
}

// Use identical input rows for both orders. Force the slow path separately
// with wide activations and residuals cancelling SiLU near the cutoff.
int main(void) {
    float x[2][8*8192], input[8*8192], conv[8*8192];
    const char *names[]={"small","wide","cancel"};
    unsigned seed=12345678;
    puts("case,rows,trial,exp_us,guarded_us");
    for (int mode=0; mode<3; mode++) for (int n=4; n<=8; n+=4) {
        int count=n*8192;
        for (int trial=0; trial<36; trial++) {
            for (int i=0; i<count; i++) {
                seed=1664525*seed+1013904223;
                float z=(int)(seed>>8)-8388608;
                if (mode==1) z=z<0 ? z/4194304-0.25f : z/4194304+0.25f;
                else z/=67108864;
                conv[i]=z;
                input[i]=mode==2 ? 0.0f : (i%37-18)*0.03125f;
                x[0][i]=mode==2 ? -z/(1+exp(-z)) : (i%29-14)*0.125f;
            }
            memcpy(x[1],x[0],count*sizeof(float));
            double us[2];
            for (int pass=0; pass<2; pass++) {
                int m=(trial^pass)&1;
                double start=micros();
                for (int i=0; i<count; i+=2048) {
                    if (m) cf_ple_residual(x[m]+i,input+i,conv+i,2048);
                    else reference(x[m]+i,input+i,conv+i,2048);
                }
                us[m]=micros()-start;
            }
            if (memcmp(x[0],x[1],count*sizeof(float))) {
                fprintf(stderr,"PLE mismatch in %s, %d rows, trial %d\n",names[mode],n,trial);
                return 1;
            }
            printf("%s,%d,%d,%.2f,%.2f\n",names[mode],n,trial,us[0],us[1]);
        }
    }
    return 0;
}
