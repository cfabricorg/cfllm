#ifndef CFLLM_QWEN3_MODEL_H
#define CFLLM_QWEN3_MODEL_H
#include "safetensors.h"
#include "qchat.h"
#include "../sampling.h"
#include "../kernels/linear.h"

// Fixed Qwen3-8B ModelOpt NVFP4 profile. No tensor aliases or tied head.
enum { Q3_D=4096, Q3_FF=12288, Q3_KV=1024, Q3_HEAD=128, Q3_LAYERS=36,
       Q3_VOCAB=151936, Q3_CONTEXT=40960 };
typedef struct {
    const unsigned char *packed,*scales;
    float factor;
    int rows,cols;
} Q3Linear;

typedef struct {
    Q3Linear q,k,v,o,gate,up,down;
    const unsigned short *input,*post,*qnorm,*knorm;
} Q3Block;

// Every tensor borrows the two read-only mappings until q3_close.
typedef struct {
    TensorFile shards[2];
    const unsigned short *embed,*head,*norm;
    Q3Block layers[Q3_LAYERS];
    Linear linear; // CPU by default. GPU for inference or frozen features.
    LinearAttention attend;
    LinearFfn ffn;
    LinearQkv qkv;
    LinearGrad grad;
    int tensor_cores;
} Q3Model;

int q3_open(Q3Model *m,const char *dir);
void q3_close(Q3Model *m);
int q3_inspect(const char *dir);
int q3_run(int argc,char **argv);
int q3_enable_gpu(Q3Model *m,int device,int tensor_cores);
int q3_start(const char *dir,int device,int threads,const char *path,int tensor_cores);
int q3_learn(const char *setting,const char *examples);
void q3_learn_finish(void);
int q3_cached(void);
int q3_verified(void);
int q3_begin(QChat *chat,const char *json,int limit,const Sampling *sampling);
int q3_next(const char **piece);
int q3_generate(const char *dir,const char *input,int device,int limit,int threads,
                const char *path,int raw,int json,int tensor_cores);

enum { Q3_TILE=32 };
// The last (36-first) blocks, each with Q then V in [A, B] order.
// Borrowed FP32 weights must stay constant until the sequence is reset.
enum { Q3_MAX_RANK=128, Q3_PAIR=3*Q3_D+Q3_KV };
typedef struct {
    const float *weights;
    int rank,first;
    float scale;
} Q3Lora;
typedef struct Q3State Q3State;
Q3State *q3_state(const Q3Model *m,int capacity);
void q3_free(Q3State *s);
int q3_attach(Q3State *s,const Q3Lora *lora);
int q3_rewind(Q3State *s,int length);
void q3_reset(Q3State *s);
// Return n contiguous final-normalized rows [n,Q3_D], borrowed until the
// next call. n is in [1,Q3_TILE]. Only a successful tile advances the cache.
const float *q3_forward(Q3State *s,const int *ids,int n);
// Teacher-forced rows in file order. Each position can continue the last
// row or rewind to any shared prefix. Only the final branch remains in KV.
const float *q3_forward_packed(Q3State *s,const int *ids,const int *positions,int n);
int q3_head(const Q3Model *m,const float *hidden,float *logits,int n);
// Append to an optional cache of x entering layer first, [length,D].
// The caller supplies matching earlier rows after a rewind. Use a separate
// state for this frozen prefix or reset it before full decoder inference.
int q3_prefix(Q3State *s,const int *ids,int length,int first,float *out);
// Single teacher-forced sequence. ids[start..count) contribute to summed
// loss. Pass grad=NULL for evaluation, otherwise accumulate the same layout
// as lora->weights. A NULL prefix starts from embeddings. With a prefix,
// its length must be count-1 and its boundary must match lora->first.
int q3_objective(const Q3Model *m,const Q3Lora *lora,const int *ids,int count,int start,
                 const float *prefix,float *grad,double *loss,int *exact);
#endif
