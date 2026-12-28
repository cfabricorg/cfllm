#include <stdio.h>
#include <math.h>
#include <time.h>
#include "../src/kernels/qwen4.h"

static float input[25000], affine[25000], output[25000];

static int close_enough(float got, double expected) {
    if (fabs(got - expected) <= 0.00002 * (1.0 + fabs(expected))) return 1;
    printf("mismatch %.9g vs %.9g\n", (double)got, expected);
    return 0;
}

static int check(int n, int groups, int shared) {
    int width = n * groups;
    int sx = width + 3, sy = width + 5;
    Rows x = {input, 3*sx, sx}, y = {output, 3*sy, sy};
    for (int i = 0; i < 3*sy; i++) output[i] = 12345;
    if (qwen4_norm(x, affine, shared ? n : width, y, 3, width, groups, 1e-6f)) return 1;
    for (int r = 0; r < 3; r++) {
        for (int g = 0; g < groups; g++) {
            int k = r*sx + g*n;
            double sum = 0;
            for (int i = 0; i < n; i++) sum += (double)input[k+i]*input[k+i];
            for (int i = 0; i < n; i++) {
                double w = affine[shared ? i : g*n+i];
                double expected = input[k+i]*(1.0+w)/sqrt(sum/n+1e-6);
                if (!close_enough(output[r*sy+g*n+i], expected)) return 2;
            }
        }
        for (int i = width; i < sy; i++) if (output[r*sy+i] != 12345) return 3;
    }
    if (qwen4_silu(x, y, 3, width, 4)) return 4;
    for (int r = 0; r < 3; r++) {
        for (int i = 0; i < width; i++) {
            double z = input[r*sx+i]/4.0;
            if (!close_enough(output[r*sy+i], z/(1+exp(-z)))) return 5;
        }
    }
    Rows w = {affine, 3*sx, sx}, out = {output, 9, 3};
    if (qwen4_linear(x,w,out,3,width,3)) return 6;
    for (int r = 0; r < 3; r++) {
        for (int j = 0; j < 3; j++) {
            double sum = 0;
            for (int i = 0; i < width; i++) sum += (double)input[r*sx+i]*affine[j*sx+i];
            if (!close_enough(output[3*r+j], sum)) return 7;
        }
    }
    y.count = width-1;
    if (!qwen4_norm(x,affine,width,y,1,width,groups,1e-6f)) return 8;
    if (!qwen4_silu(x,y,1,width,4)) return 9;
    return 0;
}

int main(void) {
    int sizes[] = {1, 3, 7, 8, 15, 16, 17, 31, 33, 257, 512, 2048};
    for (int i = 0; i < 25000; i++) {
        input[i] = (i%37 - 18)*0.125f;
        affine[i] = (i%23 - 11)*0.0625f;
    }
    for (int i = 0; i < 12; i++) {
        for (int shared = 0; shared < 2; shared++) {
            int rc = check(sizes[i],4,shared);
            if (rc) { printf("failed n=%d shared=%d check=%d\n", sizes[i], shared, rc); return rc; }
        }
    }
    printf("Qwen4 FP32 kernels passed 24 cases\n");
    return 0;
}
