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
// Fused Qwen4 gated-delta layer update for all 32 heads of one token.
// packed/gate/outputs are the token's 8192/4096/4096-float buffers,
// norm holds 128 channels, memory is 32*16384 floats, and alphas/betas
// hold one scalar per head. heads_gguf selects the GGUF head pairing.
void gg_delta_layer(float *packed,const float *gate,const float *norm,
                    float *memory,float *outputs,const float *alphas,
                    const float *betas,int heads_gguf);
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
// y += w*x, vectorized where available (routed-expert accumulation).
void gg_axpy(float *y, const float *x, float w, int n);
// Batched packed-weight projection: computes Y[t*rows+r] =
// sum_j dequantised(W[r][j]) * X[t*cols+j] for a tile of nt activations,
// so every packed weight row is dequantised once for the whole tile
// instead of once per activation group. W holds `rows` packed rows of
// `cols` values, `wstride` bytes apart. X is [nt][cols], Y is [nt][rows].
//
// The call sequence is:
// ARM64 writes Y directly. If Yt is NULL, skip both pack and scatter
// dispatches. Calling those callbacks is also safe in this case.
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
    // Quantised activation tile for the integer path: per token tile of
    // 16, per 256-column block, int8 values packed 16 tokens x 4 columns
    // per 64-byte vector, plus block scales and group sums.
    signed char *q8;
    long q8_cap;
    float *qd;
    long qd_cap;
    int *qs;
    long qs_cap;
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
    int int8;        // 1 when the integer activation path is active
    int ntt;         // token tiles of 16
    int nb;          // 256-column blocks
} GgGemm;

int gg_neon_gemm_supported(int type,int cols);
void gg_neon_gemm_rows(GgGemm *g,int lane,int lanes);
int gg_gemm_supported(int type,int cols);
int gg_gemm_begin(GgGemm *g,GgScratch *ws,int type,const unsigned char *W,long wstride,
                   int rows,int cols,const float *X,int nt,float *Y);
// ParallelFn-compatible: arg is the GgGemm*, lanes own disjoint work.
void gg_gemm_pack_rows(void *arg,int lane,int lanes);
void gg_gemm_rows(void *arg,int lane,int lanes);
void gg_gemm_scatter_rows(void *arg,int lane,int lanes);
void gg_gemm_end(GgGemm *g);
void gg_gemm_release(GgScratch *ws);

// Update one query position against one cached KV row for all query
// heads sharing a KV head: key/val are F16 rows of length d.
void gg_attend_row(const float *qbase,int qstep,int g,int d,
                   const unsigned short *key,const unsigned short *val,
                   float scale,float *peak,float *mass,float *y,int ystride);
// Single query against an FP32 key/value cache, with optional circular
// wrapping (Gemma local-attention ring).
void gg_attend_f32(const float *q,const float *keys,const float *values,
                   float *scores,float *y,int visible,int width,int stride,
                   int first,int capacity);
// Software prefetch of a cache line (no-op where unavailable).
void gg_prefetch(const void *p);

// Ternary rows with cols divisible by 128, and one or four contiguous
// activation vectors. Write nrows entries per vector with stride rows.
void gg_ternary(const unsigned char *data,const signed char *q,float *out,const float *scale,
                int cols,int rows,int nrows,int count);
#endif
