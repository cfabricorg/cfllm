#ifndef CFLLM_QWEN4_MODEL_H
#define CFLLM_QWEN4_MODEL_H
#include "../kernels/qscore-metal.h"
#define Q_CONTEXT 131072
#define Q_MAX_CONTEXT 1048576
extern int q_context;
extern int q_expert_mass; // 0 selects all eight, otherwise 50..99 percent.
#define Q_TILE 8
// The packed prompt path takes up to twelve tiles including a short tail.
#define Q_PROMPT_MIN (Q_TILE+1)
#define Q_PROMPT_MAX (12*Q_TILE)
typedef struct QState QState;
int q_metal(const QMetal *api,QMetalTile tile);
int q_cuda(void);
// After loading the checkpoint and enabling CUDA, before the first request.
int q_prepare_tiles(void);
const char *q_backend(void);
typedef void (*ParallelFn)(void *,int,int);
// Synchronous CPU pool shared by the Qwen decoders, up to 16 lanes.
void q_parallel(ParallelFn fn,void *data);
void q_threads(int count);
// Caller-side synchronization only. Idle helper threads are excluded.
typedef struct {
    int jobs,locks,waits;
    double lock_s,wait_s;
} QPoolStats;
void q_pool_profile(QPoolStats *stats);
// Prepare immutable views once, then bind private scratch on each decoder.
int q_prepare_workers(void);
// Optional CUDA server warmup. Complete before starting any decoder threads.
int q_warm_experts(void);
void q_prime_prefixes(void);
typedef struct QWorker QWorker;
// Transfer the completed startup workspace to one CUDA serving thread.
QWorker *q_worker_detach(void);
int q_worker_start(QWorker *warm);
int q_load(const char *dir);
int q_overtone_load(const char *dir,int width);
int q_overtone_width(void);
int q_overtone_refiner(const char *path,int width);
int q_overtone_hidden(QState *s,int anchor,float *hidden);
int q_overtone_propose(QState *s,int anchor,int *ids,float *scores);
int q_mtp_load(void);
int q_mtp_enabled(void);
int q_mtp_start(QState *s);
// Pair pre-final target streams with the following token at the same position.
int q_mtp_append(QState *s,const int *next,int rows);
int q_mtp_propose(QState *s,int anchor,int *guess,float *logits);
int q_vocab(void);
extern int q_vocab_limit, q_draft_vocab_limit;
extern const unsigned char *q_output_allowed;
int q_filter_pages(void);
typedef struct QVocab QVocab;
// Borrowed until the next q_select_vocab. NULL means the full vocabulary.
const QVocab *q_target_vocab(const QState *s);
const QVocab *q_draft_vocab(const QState *s);
int q_select_vocab(QState *s,const int *ids,int count);
int q_output_rows(const QVocab *s);
int q_output_token(const QVocab *s,int row);
int q_eos(void);
QState *q_new(void);
int q_position(const QState *s);
// Re-project the last CUDA prompt row after selecting a new vocabulary.
// The caller owns sampling. No target or draft KV rows are appended.
int q_has_prediction(const QState *s);
int q_rescore(QState *s,float *logits,int draft);
void q_greedy_only(QState *state,int enabled);
int q_mlx_resident(void);
int q_mlx_lookup(void);
void q_free(QState *s);
// For MTP, save the final target tile before appending its shifted inputs.
QState *q_clone_prefix(const QState *source,int with_mtp);
// Consecutive IDs for one sequence. Only the last row produces logits.
// Discard the state after any evaluation error.
int q_prefill(QState *s,const int *ids,int n,float *logits);
int q_step(QState *s, int token, int sample, float *logits);
#endif
