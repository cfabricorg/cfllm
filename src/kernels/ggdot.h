#ifndef CFLLM_GGDOT_H
#define CFLLM_GGDOT_H

// Fused dequantize-and-dot for packed GGML rows: computes
// sum(x[i] * dequantized_row[i]) reading the packed row once, without
// materializing the FP32 row that gg_unpack() produces. The AVX2/FMA
// implementations (ggavx.c, host-compiled on x86_64) are used when the
// build host supports them; the scalar path in ggdot.c is the portable
// fallback and correctness reference.
// Sixteen signed sums per four activations, shared by every binary row.
void gg_q1_table(const float *x,int cols,float *table);
float gg_q1_dot(const unsigned char *src,int cols,const float *table);
int gg_dot_supported(int type, int cols);
float gg_dot(const unsigned char *src, int type, const float *x, int cols);
// Dot one packed row against four contiguous activations (the Flash
// prefill tile layout: x holds four rows of cols floats). Dequantizes
// each packed block once for all four products where supported.
void gg_dot4(const unsigned char *src, int type, const float *x, int cols, float out[4]);
// Eight contiguous activations (AVX-512 FP where available, else
// two gg_dot4 groups). Dequantization is shared over all eight.
void gg_dot8(const unsigned char *src, int type, const float *x, int cols, float out[8]);
// Vectorized F16/BF16 row expansion (F16C or Arm NEON where available).
// Returns 1 when handled, 0 when the caller should use gg_unpack().
int gg_f16_expand(const unsigned char *src, float *out, int width, int bf16);
// Compute complete four-by-four tiles. Return zero when unavailable.
int gg_neon_project4(const float *w,const float *x,float *y,int rows,int cols,int stride,int n);
int gg_neon_q4_dot(const unsigned char *p,int type,const float *x,int cols,float *out);
int gg_neon_expand(const unsigned char *src, float *out, int width, int bf16);
// FP32->F16 row pack via F16C (round-to-nearest-even). Returns 1 when
// handled, 0 when the caller should use its scalar conversion.
int gg_f16_pack(const float *src, unsigned short *dst, int n);
// AVX2 FP32 dot product (four accumulators); scalar fallback inside.
float gg_f32_dot(const float *a, const float *b, int n);
// y[i] = y[i]*sy + w*x[i], vectorized where available.
void gg_fmadd_into(float *y, const float *x, float sy, float w, int n);
// Batched packed-weight projection: computes Y[t*rows+r] =
// sum_j dequantised(W[r][j]) * X[t*cols+j] for a tile of nt activations,
// so every packed weight row is dequantised once for the whole tile
// instead of once per activation group. W holds `rows` packed rows of
// `cols` values, `wstride` bytes apart. X is [nt][cols], Y is [nt][rows].
//
// The call sequence is:
//   gg_gemm_begin(&g,&ws,...)   // size the reusable workspace, no copy
//   q_parallel(gg_gemm_pack_rows,&g)     // X -> Xt [cols][nt]
//   q_parallel(gg_gemm_rows,&g)          // dequant + FMA into Yt [rows][nt]
//   q_parallel(gg_gemm_scatter_rows,&g)  // Yt -> Y [nt][rows]
//   gg_gemm_end(&g)
// `ws` is one persistent GgScratch per decoder session; the buffers grow
// to the largest matrix seen and are reused, so a call does not allocate
// or fault tens of megabytes of fresh pages. begin() returns 1 when the
// packed GEMM can handle this matrix, 0 when the caller should keep the
// per-row kernels.
typedef struct {
    float *xt,*yt;
    long xt_cap,yt_cap;
} GgScratch;

typedef struct {
    int type,rows,cols,nt,nt_real;
    const unsigned char *W;
    long wstride;
    const float *X;
    float *Y;
    float *Xt,*Yt;
    GgScratch *ws;
    int active;
    int next_block;  // atomic row-block counter for dynamic stealing
} GgGemm;

int gg_gemm_supported(int type,int cols);
int gg_gemm_begin(GgGemm *g,GgScratch *ws,int type,const unsigned char *W,long wstride,
                   int rows,int cols,const float *X,int nt,float *Y);
// ParallelFn-compatible: arg is the GgGemm*, lanes own disjoint work.
void gg_gemm_pack_rows(void *arg,int lane,int lanes);
void gg_gemm_rows(void *arg,int lane,int lanes);
void gg_gemm_scatter_rows(void *arg,int lane,int lanes);
void gg_gemm_end(GgGemm *g);
void gg_gemm_release(GgScratch *ws);

// Software prefetch of a cache line (no-op where unavailable).
void gg_prefetch(const void *p);

// Ternary rows with cols divisible by 128, and one or four contiguous
// activation vectors. Write nrows entries per vector with stride rows.
void gg_ternary(const unsigned char *data,const signed char *q,float *out,const float *scale,
                int cols,int rows,int nrows,int count);
#endif
