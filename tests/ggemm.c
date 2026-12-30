// Numerical check for the batched packed-weight projection.
//
// build/ggemm-test
//
// gg_gemm() must agree with the per-row gg_dot()/gg_dot8() kernels on
// every shape the decoders actually ask for, including the awkward ones:
// row counts that are not multiples of the register tile height, token
// counts that are not multiples of 32, and single-row / single-token
// tiles. A greedy argmax can survive a wrong kernel, so this compares
// the numbers themselves.
#include <math.h>
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/kernels/ggml.h"
#include "../src/kernels/ggdot.h"

static int failures;

static double micros(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec*1e6+t.tv_nsec/1000.0;
}

// CFabric's frontend does not define RAND_MAX, so use a small
// deterministic generator instead of rand().
static unsigned long rng_state=12345;
static float frand(void) {
    rng_state=rng_state*6364136223846793005UL+1442695040888963407UL;
    return (float)((rng_state>>33)&0x7fffff)/4194304.0f-0.5f;
}

// Reference: exactly what project_n() did before the GEMM existed. Row is
// the outer loop and the token tile the inner one, matching rows().
static void reference(const unsigned char *W,long stride,int rows,int cols,int type,
                      const float *x,int n,float *out) {
    for (int r=0;r<rows;r++) {
        const unsigned char *src=W+(long)r*stride;
        for (int t=0;t<n;) {
            if (n-t>=8) {
                float dots[8];
                gg_dot8(src,type,x+(long)t*cols,cols,dots);
                for (int q=0;q<8;q++) out[(long)(t+q)*rows+r]=dots[q];
                t+=8;
            } else {
                out[(long)t*rows+r]=gg_dot(src,type,x+(long)t*cols,cols);
                t++;
            }
        }
    }
}

// The two paths accumulate in different orders, so compare with a
// tolerance relative to the magnitude of the results rather than an
// absolute one.
// The FP32 path matches to ~1e-4 relative; the quantised int8 activation
// path carries ~1/254 relative error per element, ~1e-3 on a dot product.
static int close_enough(float worst,float scale) {
    float tolerance=gg_neon_gemm_supported(GG_Q4_K,256) ? 1e-4f : 2e-3f;
    return isfinite(worst) && worst<=tolerance*(scale>1.0f?scale:1.0f);
}

static void check_type(int rows,int cols,int n,int type) {
    long stride=gg_row_bytes(type,cols);
    long block=type==GG_Q6_K ? 210 : 144;
    unsigned char *W=malloc((size_t)stride*rows);
    float *w=malloc((size_t)cols*sizeof(float));
    float *X=malloc((size_t)n*cols*sizeof(float));
    float *Y=malloc((size_t)n*rows*sizeof(float));
    float *R=malloc((size_t)n*rows*sizeof(float));
    if (!W||!w||!X||!Y||!R) { printf("rows=%d cols=%d n=%d: alloc failed\n",rows,cols,n); failures++; goto done; }
    // gg_pack_k encodes exactly one 256-value block, so a whole row is
    // packed block by block. Calling it once per row leaves the rest of
    // the row uninitialized and the comparison meaningless.
    for (int r=0;r<rows;r++) {
        for (int j=0;j<cols;j++) w[j]=frand();
        for (int b=0;b<cols/256;b++)
            if (gg_pack_k(w+(long)b*256,type,W+(long)r*stride+(long)b*block)) {
                printf("gg_pack_k failed at row %d block %d\n",r,b);
                failures++;
                goto done;
            }
    }
    for (int i=0;i<n*cols;i++) X[i]=frand();
    memset(Y,0,(size_t)n*rows*sizeof(float));
    GgGemm g;
    GgScratch ws={0};
    if (!gg_gemm_begin(&g,&ws,type,W,stride,rows,cols,X,n,Y)) {
        // Not supported on this host: nothing to compare, and the caller
        // would use the reference path anyway.
        printf("rows=%5d cols=%5d n=%4d: gemm unsupported here, skipped\n",rows,cols,n);
        goto done;
    }
    // Serial: lane 0 with lanes=1 covers every tile.
    double start=micros();
    gg_gemm_pack_rows(&g,0,1);
    gg_gemm_rows(&g,0,1);
    gg_gemm_scatter_rows(&g,0,1);
    gg_gemm_end(&g);
    double elapsed=micros()-start;
    gg_gemm_release(&ws);
    start=micros();
    reference(W,stride,rows,cols,type,X,n,R);
    if (getenv("CF_GGEMM_BENCH"))
        printf("gemm %.1f us vs row dots %.1f us\n",elapsed,micros()-start);
    float worst=0,scale=0;
    long worst_at=0;
    for (long i=0;i<(long)n*rows;i++) {
        float d=fabsf(Y[i]-R[i]);
        if (!isfinite(d) || d>worst) { worst=d; worst_at=i; }
        if (fabsf(R[i])>scale) scale=fabsf(R[i]);
    }
    int bad=!close_enough(worst,scale);
    if (bad) failures++;
    printf("rows=%5d cols=%5d n=%4d %s: max|diff| %.3e %s%s\n",rows,cols,n,
           type==GG_Q6_K?"Q6_K":"Q4_K",worst,bad?"FAIL":"ok",bad?"  (at ":"");
    if (bad) printf("      index %ld: gemm %.7f ref %.7f)\n",worst_at,Y[worst_at],R[worst_at]);
done:
    free(W); free(w); free(X); free(Y); free(R);
}

static void check(int rows,int cols,int n) {
    check_type(rows,cols,n,GG_Q4_K);
    check_type(rows,cols,n,GG_Q6_K);
}

int main(void) {
    rng_state=12345;
    printf("gg_gemm vs per-row kernels\n");
    // Shapes taken from the models this engine runs, plus deliberate
    // ragged sizes around the register tile (12 rows x 32 tokens).
    static const int shapes[][3]={
        {2560,2560,256},{4096,2560,256},{1024,2560,256},{9728,2560,256},
        {768,2048,256},{2048,768,256},{16384,5376,32},{5376,21504,32},
        {1,256,1},{1,256,33},{12,256,32},{11,256,32},{13,256,32},
        {25,512,64},{100,256,17},{7,256,31},{24,256,33},{5,256,7},
    };
    // Bound the scalar reference cost on Arm while keeping every
    // reduction width and token count. Opt into the full row counts.
    int compact=gg_neon_gemm_supported(GG_Q4_K,256) && !getenv("CF_GGEMM_FULL");
    for (unsigned i=0;i<sizeof(shapes)/sizeof(*shapes);i++) {
        int rows=shapes[i][0];
        check(compact && rows>128 ? 32 : rows,shapes[i][1],shapes[i][2]);
    }
    if (gg_neon_gemm_supported(GG_Q4_K,256)) {
        check(129,2048,8);
        check(129,2048,65);
    }
    // Lane split must cover every row exactly once.
    {
        int rows=1000,cols=512,n=64;
        long stride=gg_row_bytes(GG_Q4_K,cols);
        unsigned char *W=malloc((size_t)stride*rows);
        float *w=malloc((size_t)cols*sizeof(float));
        float *X=malloc((size_t)n*cols*sizeof(float));
        float *Y=malloc((size_t)n*rows*sizeof(float));
        float *R=malloc((size_t)n*rows*sizeof(float));
        for (int r=0;r<rows;r++){
            for (int j=0;j<cols;j++)w[j]=frand();
            for (int b=0;b<cols/256;b++)
                if (gg_pack_k(w+(long)b*256,GG_Q4_K,W+(long)r*stride+(long)b*144)) failures++;
        }
        for (int i=0;i<n*cols;i++) X[i]=frand();
        memset(Y,0,(size_t)n*rows*sizeof(float));
        GgGemm g;
        GgScratch ws={0};
        if (gg_gemm_begin(&g,&ws,GG_Q4_K,W,stride,rows,cols,X,n,Y)) {
            for (int lane=0;lane<7;lane++) gg_gemm_pack_rows(&g,lane,7);
            for (int lane=0;lane<7;lane++) gg_gemm_rows(&g,lane,7);
            for (int lane=0;lane<7;lane++) gg_gemm_scatter_rows(&g,lane,7);
            gg_gemm_end(&g);
            gg_gemm_release(&ws);
            reference(W,stride,rows,cols,GG_Q4_K,X,n,R);
            float worst=0,scale=0;
            for (long i=0;i<(long)n*rows;i++){
                float d=fabsf(Y[i]-R[i]);
                if(!isfinite(d) || d>worst)worst=d;
                if(fabsf(R[i])>scale)scale=fabsf(R[i]);
            }
            int bad=!close_enough(worst,scale);
            if (bad) failures++;
            printf("lane split (7 lanes, 1000 rows): max|diff| %.3e %s\n",worst,bad?"FAIL":"ok");
        } else printf("lane split: gemm unsupported here, skipped\n");
        free(W);free(w);free(X);free(Y);free(R);
    }
    printf("%s\n",failures?"FAILURES":"ALL OK");
    return failures?1:0;
}
