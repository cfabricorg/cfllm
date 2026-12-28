#include <stdio.h>
#include <time.h>

typedef void Projection(float *, float *, float *, long, long, long);
extern Projection c_direct, fab_direct, chapel_direct;
extern Projection c_indexed, fab_indexed, chapel_indexed;
extern Projection c_rows, fab_rows;
static Projection *paths[] = {c_direct, fab_direct, chapel_direct,
                              c_indexed, fab_indexed, chapel_indexed, c_rows, fab_rows};
static const char *names[] = {"c_direct", "fab_direct", "chapel_direct",
                              "c_indexed", "fab_indexed", "chapel_indexed", "c_rows", "fab_rows"};
enum { rows = 32, depth = 1024, cols = 1024, variants = 8, trials = 9 };
static float x[rows * depth], w[depth * cols], y[rows * cols + 2], expected[rows * cols];

static int check(long m, long k, long n) {
    // All products and partial sums fit exactly in FP32.
    for (long r = 0; r < m; ++r) {
        for (long c = 0; c < n; ++c) {
            int sum = 0;
            for (long t = 0; t < k; ++t)
                sum += (int)x[r*k + t] * (int)w[t*n + c];
            expected[r*n + c] = sum;
        }
    }
    for (int p = 0; p < variants; ++p) {
        for (long i = 0; i < m*n + 2; ++i) y[i] = 1234567;
        paths[p](x, w, y + 1, m, k, n);
        if (y[0] != 1234567 || y[m*n+1] != 1234567) return 1;
        for (long i = 0; i < m*n; ++i) {
            if (y[i+1] != expected[i]) {
                printf("%s mismatch at %ld for %ld x %ld x %ld\n", names[p], i, m, k, n);
                return 1;
            }
        }
    }
    return 0;
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1000.0;
}

static int measure(long m, long k, long n, int repeat) {
    double samples[variants][trials];
    if (check(m, k, n)) return 1;
    for (int t = 0; t < trials; ++t) {
        for (int i = 0; i < variants; ++i) {
            int p = (i + t) % variants;
            double begin = now();
            for (int j = 0; j < repeat; ++j) paths[p](x, w, y + 1, m, k, n);
            double us = (now() - begin) / repeat;
            int j = t;
            while (j && samples[p][j-1] > us) {
                samples[p][j] = samples[p][j-1];
                --j;
            }
            samples[p][j] = us;
        }
    }
    printf("%ld x %ld x %ld", m, k, n);
    for (int p = 0; p < variants; ++p)
        printf("  %s %.2f", names[p], samples[p][trials/2]);
    printf("\n");
    return 0;
}

int main(void) {
    for (long i = 0; i < rows * depth; ++i) x[i] = (i % 13) - 6;
    for (long i = 0; i < depth * cols; ++i) w[i] = (i % 17) - 8;
    if (check(0, 7, 8) || check(3, 0, 19) || check(2, 4, 0)) return 1;
    for (int i = 1; i < 34; ++i)
        if (check(3, i, 34-i)) return 1;
    printf("Median wall time in microseconds per projection\n");
    return measure(1, 257, 513, 25) || measure(1, 1024, 1024, 4) ||
           measure(16, 256, 512, 2);
}
