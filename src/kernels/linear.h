#ifndef CFLLM_LINEAR_H
#define CFLLM_LINEAR_H
// One immutable checkpoint per process. Input [n,cols] and output [n,rows]
// are disjoint contiguous FP32 arrays. Only output is modified. Row-major
// weights and NVFP4 scale rows [rows,cols/16] remain valid until close.
// Packed rows must contain whole blocks. Accumulation is FP32, with a
// 32-lane tree reduction by default. Optional CUDA Tensor Cores use
// split FP16/BF16 inputs. Non-finite results fail the projection.
enum { LINEAR_F32=0, LINEAR_F16=1, LINEAR_Q4_0=2, LINEAR_Q4_1=3,
       LINEAR_Q5_0=6, LINEAR_Q5_1=7, LINEAR_Q8_0=8,
       LINEAR_Q4_K=12, LINEAR_Q5_K=13, LINEAR_Q6_K=14, LINEAR_IQ4_NL=20, LINEAR_IQ4_XS=23, LINEAR_BF16=30,
       LINEAR_MXFP4=39, LINEAR_NVFP4=40 };
typedef int (*Linear)(int type,const void *weights,const unsigned char *scales,float factor,
                      int rows,int cols,const float *x,float *out,int n);

// The host owns the cache and staging buffers. The driver owns the kernel
// modules. Each operation completes before the caller reuses its arguments.
typedef unsigned long Address;
typedef struct {
    unsigned long available;
    int (*activate)(void);
    int (*alloc)(Address *,unsigned long);
    void (*release)(Address);
    int (*put)(Address,const void *,unsigned long);
    int (*get)(void *,Address,unsigned long);
    int (*launch)(int,Address,Address,float,int,int,Address,Address,int);
    int (*attend)(Address,Address,Address,Address,Address,int,int,int);
    int (*peaks)(Address,Address,int);
    int (*stage)(Address,Address,Address,int,int,int,float);
    int (*wide)(Address,Address,Address,Address,Address,int,int,int);
} LinearDriver;
typedef int (*LinearWide)(unsigned long *,int,int,int,int,int,const float *,const float *,
                          const float *,const int *,float *);
int linear_wide(unsigned long *stamp,int layer,int context,int stride,int pos,int n,
                const float *q,const float *keys,const float *values,const int *selected,float *out);
typedef struct {
    int type;
    const void *data;
    const unsigned char *scales;
    float factor;
} LinearWeight;
// Accumulate dY [n,rows] times W into dX [n,cols]. A zero result
// requests host computation, a negative result signals an error.
typedef int (*LinearGrad)(const LinearWeight *,int,int,const float *,float *,int);
int linear_grad(const LinearWeight *w,int rows,int cols,const float *dy,float *dx,int n);
int cuda_linear_grad(Address w,Address scales,float factor,int rows,int cols,Address dy,Address dx,int n);
// Three NVFP4 projections share the input and read back Q, K, V in
// consecutive matrices. Returns 0 to use individual staged projections.
typedef int (*LinearQkv)(const LinearWeight *,int,int,int,const float *,float *);
int linear_qkv(const LinearWeight *w,int width,int kv,int n,const float *x,float *out);
// Gate, up and down in order. A zero result requests the slabbed path.
typedef int (*LinearFfn)(const LinearWeight *,int,int,int,const float *,const void *,int,float,int,float *);
int linear_ffn(const LinearWeight *w,int width,int hidden,int n,const float *x,
               const void *norm,int bf16,float eps,int gelu,float *out);
// Returns 1 for a completed tile, 0 for host attention or -1 on failure.
typedef int (*LinearAttention)(int layer,int pos,int n,const float *q,const float *keys,
                               const float *values,float *out,const float *sinks,int window);
LinearAttention linear_attention(int layers,int stride,int context);
int linear_verify_room(int pos,int room);
int linear_attention_capacity(void);
// Split long Qwen3 attention ranges only for fast CUDA inference.
// Training caches and resumable optimizers retain the original order.
enum { LINEAR_KV_PARTS=56 };
int linear_split_attention(void);
int cuda_linear_split(LinearDriver *driver);
// Single-token tied or BF16 head without a logit adapter or schema mask.
typedef int (*LinearGreedy)(int type,const void *weights,int rows,int cols,const float *x,int *best);
int linear_greedy(int type,const void *weights,int rows,int cols,const float *x,int *best);
// Reduce independent greedy rows without copying the full vocabulary.
// Returns -1 for fallback (staged weights or HIP), 0 on success or 1 on error.
int linear_greedy_rows(int type,const void *weights,int rows,int cols,const float *x,int *best,int n);
int cuda_linear_peaks(Address scores,Address winners,int rows,int n);
enum { DIFF_POINT,DIFF_ROPE,DIFF_ATTEND,DIFF_QKV,DIFF_ADD,DIFF_GLU,DIFF_PICK };
int cuda_diff_norm(Address x,Address w,Address y,int n,int bf16);
long cuda_diff_bytes(int rows,int cols,int type);
int cuda_diff_pack(Address w,Address packed,int rows,int cols,int type);
int cuda_diff_project(Address packed,Address x,Address y,int rows,int cols,int n,int bf16,int parts);
int cuda_diff_start(LinearDriver *driver,Address scratch);
int cuda_diff_grid(int op,Address *args,int threads);
int cuda_diff_capture(void);
void *cuda_diff_finish(int failed);
int cuda_diff_replay(void *graph);
void cuda_diff_release(void *graph);
int cuda_diff_wait(void);
int cuda_linear_driver(LinearDriver *driver);
int cuda_linear_mapped(void);
int cuda_linear_tensor(LinearDriver *driver,Address scratch);
Linear linear_open(int device,int share);
// Opt in after linear_open on CUDA and before the first projection.
int linear_tensor_cores(void);
void linear_close(void);
int hip_plugin_present(void);
void *hip_library(int required);
#endif
