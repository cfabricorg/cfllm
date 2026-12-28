// Run the old column scan beside the Chapel row scan, with resident inputs.
#include "../src/kernels/qwen4.h"
#include <math.h>
#include <stdio.h>
#include <time.h>

static float logits[512], values[512*512], gate[256], y[2][256];

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec*1e9 + t.tv_nsec;
}

static void columns(float *scores, const float *v, const float *g,
                    float *out, int tokens, float peak) {
    float mass=0;
    for (int t=0; t<tokens; t++) {
        scores[t]=exp(scores[t]-peak);
        mass+=scores[t];
    }
    for (int j=0; j<256; j++) {
        float sum=0;
        for (int t=0; t<tokens; t++) sum+=scores[t]*v[512*t+j];
        out[j]=sum/mass/(1+exp(-g[j]));
    }
}

static double measure(int rows, int tokens, int rounds) {
    // Restore scores once per call outside the timed region for both paths.
    static float scores[1024][512];
    for (int r=0; r<rounds; r++)
        for (int i=0; i<tokens; i++) scores[r][i]=logits[i];
    double start=now();
    for (int r=0; r<rounds; r++) {
        if (rows) cf_attention_values(scores[r],values,gate,y[1],tokens,3);
        else columns(scores[r],values,gate,y[0],tokens,3);
    }
    return (now()-start)/rounds;
}

int main(void) {
    for (int i=0; i<512; i++) logits[i]=3-(i%13)*0.27f;
    for (int i=0; i<256; i++) gate[i]=(i%23-11)*0.0625f;
    for (int i=0; i<512*512; i++) values[i]=(i%53-26)*0.043f;
    int lengths[]={1,17,257,512};
    puts("tokens,trial,columns_ns,rows_ns");
    for (int k=0; k<4; k++) {
        int n=lengths[k], rounds=1024/(1+n/32);
        for (int trial=0; trial<=9; trial++) {
            double sample[2];
            int first=trial%2;
            sample[first]=measure(first,n,rounds);
            sample[1-first]=measure(1-first,n,rounds);
            for (int j=0; j<256; j++)
                if (!(fabs(y[0][j]-y[1][j])<=2e-5*(1+fabs(y[0][j])))) return 1;
            if (trial) printf("%d,%d,%.1f,%.1f\n",n,trial,sample[0],sample[1]);
        }
    }
    return 0;
}
