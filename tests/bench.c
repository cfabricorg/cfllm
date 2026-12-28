#include <stdio.h>
#include <time.h>
#include <math.h>

extern float cf_dot(const float *, const float *, int);
extern void cf_gemma_group(const float *, const float *, float *, int, float);
extern void cf_hc_silu_row(const float *, float *, int, int);
static float x[2048], w[2048], y[2048];

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec*1e9 + t.tv_nsec;
}

static double run(int kernel, int n) {
    int rounds = 4096;
    float sum = 0;
    double start = now();
    for (int j = 0; j < rounds; j++) {
        if (kernel == 0) sum += cf_dot(x,w,n);
        if (kernel == 1) cf_gemma_group(x,w,y,n,1e-6f);
        if (kernel == 2) cf_hc_silu_row(x,y,n,4);
    }
    double elapsed = now() - start;
    if (kernel == 0) y[0] = sum;
    if (!(fabs(y[0]) < 1e30)) return -1;
    return elapsed/rounds;
}

int main(void) {
    for (int i = 0; i < 2048; i++) {
        x[i] = (i%37 - 18)*0.125f;
        w[i] = (i%23 - 11)*0.0625f;
    }
    int sizes[] = {256,512,2048};
    for (int i = 0; i < 3; i++) {
        double samples[3][7];
        int n = sizes[i];
        for (int trial = -1; trial < 7; trial++) {
            for (int k = 0; k < 3; k++) {
                int kernel = (k + trial + 3)%3;
                double t = run(kernel, n);
                if (t <= 0) return 1;
                if (trial >= 0) {
                    int j = trial;
                    while (j > 0 && samples[kernel][j-1] > t) {
                        samples[kernel][j] = samples[kernel][j-1];
                        j--;
                    }
                    samples[kernel][j] = t;
                }
            }
        }
        printf("width %d   dot %.1f ns   Gemma RMSNorm %.1f ns   HC SiLU %.1f ns\n",
               n, samples[0][3], samples[1][3], samples[2][3]);
    }
    return 0;
}
