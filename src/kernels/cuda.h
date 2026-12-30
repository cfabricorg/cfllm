#ifndef CFLLM_CUDA_H
#define CFLLM_CUDA_H
#include <stddef.h>
#include "cuda/attention.h"
#include "cuda/peaks.h"
#include "cuda/replay.h"
// Set before the first Qwen4 context is retained. Negative selects
// adaptive waiting, zero polls, positive always blocks.
void cuda_set_blocking(int enabled);
// A discrete GPU without shared host page tables can still run the
// projection kernels through explicit copies.
enum { CUDA_NEEDS_STAGING=2 };
int cuda_staged(void);
int cuda_start(void);
typedef struct CudaScratch CudaScratch;
// Move a workspace only after its owner has drained the per-thread stream.
CudaScratch *cuda_worker_detach(void);
int cuda_worker_start(CudaScratch *reuse);
// Pack immutable BF16 matrices once at checkpoint startup. Inputs are
// four-byte aligned. Output views borrow the returned allocation.
enum { CUDA_PACK_LIMIT=140 };
typedef struct {
    const void *src;
    int rows, cols;
    const void **packed;
} CudaPack;
int cuda_pack(const CudaPack *ops,int count,void **allocation);
void cuda_free_tiles(void *allocation);
// Stable slice order. On equal peaks the earlier slice has the lower ID.
static inline int head_rank(const float *scores,int count,int *rank,int limit) {
    int used=0;
    for (int i=0; i<count; i++) {
        int j=used;
        if (j==limit && scores[i]<=scores[rank[j-1]]) continue;
        while (j && scores[i]>scores[rank[j-1]]) {
            if (j<limit) rank[j]=rank[j-1];
            j--;
        }
        rank[j]=i;
        if (used<limit) used++;
    }
    return used;
}

// BF16 [vocab,2048] head on 1..8 rows. Return all logits and optional
// greedy IDs and/or per-slice maxima at HEAD_PARTS stride. Pass NULL for
// the full head or sorted 128-row pages with an optional short final page.
// Winners index the compact logits. The caller maps them back to token IDs.
// Optional hints hold the strongest slice winners in descending score
// order, HEAD_HINTS per row, padded with -1 for small vocabularies.
enum { HEAD_HINTS=20 };
int cuda_head(int n,const void *weights,const float *x,int vocab,float *logits,
              int *best,float *maxima,const int *pages,int *hints);
// Gather eight of 256 BF16 matrices. Gate/up uses [1024,2048] per expert
// and one input. Down uses [2048,512] and eight inputs at stride 1024.
int cuda_mtp_bank(const void *weights,const float *x,float *out,const int *top,int down);
// Same buffers as the Chapel cf_qscore export. One warp per pooled key.
// Score 1..8 queries [n,512] sharing a key prefix. Row r may read
// groups[r] complete keys and writes that many scores at stride floats.
int cuda_qscore_tile(int n,const float *q,const float *keys,float *scores,int stride,const int *groups);
// Same layout with CFabric's ARM64 sixteen-accumulator reduction.
int cuda_qscore16(int n,const float *q,const float *keys,float *scores,int stride,const int *groups);
int cuda_qscore(const float *q,const float *keys,float *scores,int groups);
// Only this control block is mapped into both address spaces. The weights
// and both KV spans stay in device allocations throughout generation.
typedef struct StoryCuda {
    unsigned long args[256], address;
    int tokens[513],paired;
    float logits[2*512];
} StoryCuda;
int cuda_story_start(const float *weights, unsigned long bytes,
                     const float *adapter, unsigned long adapter_bytes,int paired);
StoryCuda *cuda_story_open(void);
int cuda_story_launch(StoryCuda *gpu, int start, int prompt, int end, int sample,int rows,int paired);
int cuda_story_wait(void);
void cuda_story_close(StoryCuda *gpu);
// Five draft layers can append their keys and values together.
#define CUDA_PROJECTIONS 10
// Up to ten projections of the same 1..8 input rows. The caller owns
// each nonoverlapping output until this synchronous call returns.
typedef struct {
    const void *weights;
    float *out;
    int rows, cols;
} CudaOutput;
// Inkling weights are resident device addresses, inputs and outputs are host spans.
int cuda_ink_start(void);
size_t cuda_ink_capacity(void);
int cuda_ink_upload(const void *src,size_t bytes,void **result);
int cuda_ink_project(const float *x,int inputs,const CudaOutput *ops,int count,
                     const unsigned char *indices,int packed,unsigned compact);
// DFlash2 two-tap filters. Project [512,2048] BF16 weights into
// [n,512] FP32 deltas shared by the input and output filters.
// The four FP32 base rows and [n,2048] residual stay live through
// attention. For attention, pair QKV and output with the same filter.
typedef struct {
    const void *weights;
    const float *base;
    float *coeff, *residual;
} CudaDraftFilter;
enum { DRAFT_LAYERS=5 };
typedef struct {
    CudaDraftFilter attention, mlp;
    const void *k, *v, *q, *o, *gate, *up, *down;
    const float *input, *post, *qnorm, *knorm;
    float *keys, *values;
} CudaDraftLayer;
// All five layers share the context projection of target features.
// Accepts 1..8 rows or 16..96 contiguous prompt rows in multiples of eight.
int cuda_draft_context(int n,const float *taps,const void *fc,const float *context,
                       const CudaOutput *kv,const float **norm,const float *cosine,const float *sine);
// Layer outputs, selector projection, and paged vocabulary scoring
// share one stream wait. Skip the anchor when scoring the draft.
typedef struct {
    const float *norm;
    const void *selector,*weights;
    float *features,*logits,*peaks;
    const int *pages;
    int vocab;
} CudaDraftHead;
// One contiguous KV write per layer. Angles start at pos and span n rows.
int cuda_draft_layers(int n,int pos,const CudaDraftLayer *layers,
                      const float *cosine,const float *sine,const CudaDraftHead *head);
// For draft attention, full attention and DeltaNet, pass NULL for out
// with a projection to keep the unprojected values in device memory.
// Causal draft heads [n,16,128], two circular KV heads per position.
// Optionally enqueue the BF16 output projection before returning.
int cuda_draft_attention(int n,int pos,const float *queries,const float *keys,
                         const float *values,float *out,const CudaOutput *projection,
                         const CudaDraftFilter *filter);
// DFlash only. BF16 gate/up [6144,2048] and down [2048,6144].
// With a filter, add to its residual. Otherwise replace x in place.
int cuda_draft_mlp(int n,float *x,const void *gate,const void *up,const void *down,
                   const CudaDraftFilter *filter);
int cuda_project_group(int n,const float *x,const CudaOutput *ops,int count);
// Keep the mixed rows live through their consumers on the single Qwen4
// stream. The next mixer may reuse this device buffer after the last read.
typedef struct {
    const void *down, *inject, *up;
    const float *normalized;
    float *rows, *scales;
    // With block, add the previous output to each residual stream and
    // normalize on device. Read old scales before hcdown replaces them.
    const float *block;
    float *residual;
    const unsigned short *norm;
    // Packed alternatives for the 8192x256 mixer and the two large
    // DeltaNet projections. All other matrices keep FP32 activations.
    const void *tiled_up, *tiled_qkv, *tiled_z;
    // With packed QKV and Z, return after the two small projections
    // are ready on the host. Rows and both large outputs remain in use.
    int async_qkv;
    // Join consecutive QKV and Z weights from one cuda_pack allocation.
    // Outputs point to columns 0 and 8192 of one [n,12288] matrix.
    int join_qkvz;
} CudaMixer;
float *cuda_mixed_rows(void);
// Apply the causal PLE convolution to n rows of 8192 channels. Consume
// current as scratch and update streams and the nine history rows in place.
int cuda_ple(int n,int start,float *streams,const float *input,float *current,
             float *history,const float *filter);
// Also accepts 16..96 prompt rows in multiples of eight with a packed
// residual mixer and up to four projections. Wait once for all tiles.
int cuda_hc_project(int n,const CudaMixer *mix,const CudaOutput *ops,int count);
// A non-null launch queues attention or DeltaNet through projection.
// Its slots and all GPU inputs/outputs must live to the next synchronous
// worker call. Explicitly drain on validation failure before that call.
typedef struct {
    unsigned long rope[8], first[9], second[6], projection[5];
} AttentionLaunch;
int cuda_worker_wait(void);
// Normalize the current Q and K rows in place, then rotate the first
// 32 pairs using a ring of [slots,32] angles. Keys start at this tile.
// Supply at least n slots, including for a wide prompt block.
int cuda_qrope(int n,float *queries,float *keys,const void *qn,const void *kn,
               const float *cosine,const float *sine,int pos,int slots,AttentionLaunch *launch);
// 1..8 consecutive positions, 16 query/gate heads each at stride 512.
// indices holds a count and up to 2051 absolute positions per row.
// NULL selects the dense causal prefix ending at length-n+row (inclusive).
// Optionally project the gated [n,4096] rows before the worker stream waits.
// For blocks of 16..96 prompt rows supply one launch per eight rows,
// a 2048-channel projection and NULL out to keep merged rows on device.
int cuda_attention(int n,const float *queries,const float *keys,const float *values,
                   int length,const int *indices,float *out,const CudaOutput *projection,
                   AttentionLaunch *launch);

// Four contiguous FP32 input and output rows with shared BF16 weights.
int cuda_bf16_four(const void *w, const float *x, float *y, int rows, int cols);
// Gate weights [8192,256], low [n,256], normalized x [n,8192], output [n,2048].
int cuda_hc_block(int n,const void *down,const void *inject,const void *up,
                  const float *x,float *out,float *scales);
int cuda_hc_mix(int n,const void *w,const float *low,const float *x,float *out);
int cuda_bf16(const void *w, const float *x, float *y, int rows, int cols);

// One width mask per eight rows, including in a wide prompt block.
#define EXPERT_ROWS 8
#define EXPERT_TILES 12
#define EXPERT_BATCH (EXPERT_ROWS*EXPERT_TILES)
// Enqueue the packed [8192,2048] and adjacent [4096,2048] matrices
// on n pair-aligned input rows in multiples of eight from 16 to EXPERT_BATCH.
// Keep x and the disjoint FP32 [n,12288] output live until the next wait.
int cuda_prompt_qkvz(int n,const float *x,const void *packed,const void *z,float *qkvz);
typedef struct {
    const unsigned char *weights[EXPERT_BATCH*16], *scales[EXPERT_BATCH*16];
    float factors[EXPERT_BATCH*16];
} PackedBatch;

int cuda_experts(int rows, PackedBatch *first, PackedBatch *down, const float *x, float *out);
// Host slots read by all grids of an in-flight expert layer.
typedef struct {
    unsigned long first[7], down[7], shared[5], mix[5];
    unsigned long routes[EXPERT_BATCH*8];
    unsigned widths[EXPERT_TILES];
    int groups;
} ExpertLaunch;
// The shared branch maps [rows,512] to [rows,2048] with BF16 weights.
// Its output becomes the mixture destination after the last routed read.
// Routing weights have eight entries per row and gate has one.
typedef struct {
    const float *weights;
    float *hidden;
    const float *gate;
    float *out;
    const void *shared_weights;
    const int *widths; // One of 4, 6, 8 per row. NULL keeps all eight.
    // With activate, hidden holds the shared gate projection on entry.
    // The host updates it while CUDA reads x. Neither input may overlap
    // routed scratch and hidden must be disjoint from all routed inputs.
    const float *up;
    void (*activate)(float *,const float *,int);
    // If provided, queue the grids without a host wait. The caller owns
    // these slots, both packed batches, x, hidden, weights, gate and output
    // until the next synchronous CUDA call or explicit cuda_worker_wait.
    ExpertLaunch *launch;
    // Optional host-only route IDs [rows,8]. Equal IDs share the same
    // matrices, scales and factors in all three projections.
    const int *ids;
} ExpertMix;
// Host metadata and borrowed device arrays. Consume these in the next
// expert launch on the same worker, before reusing its route workspace.
typedef struct {
    int ids[EXPERT_ROWS*8], widths[EXPERT_ROWS];
    float *weights, *hidden, *gate;
} CudaRoutes;
int cuda_tile_profile(void);
int cuda_routing(void);
int cuda_route_project(int n,const CudaMixer *mix,const float *x,const void *router,int count,
                       const void *shared,const void *gate,const void *up,int percent,CudaRoutes *result);

// With a mix, NULL scratch keeps the routed outputs on device.
// Build the same route list for binding and launching. For a grouped
// launch only the low 16 bits of each route need a packed weight view.
// The multi-tile prompt path requires grouped routes and aligned inputs.
// Zero groups selects the ordinary 1..8 row path. Keep the inputs fixed
// between planning and launch. The synchronous wrapper does both.
int cuda_expert_plan(int rows,const float *x,const ExpertMix *mix,ExpertLaunch *plan);
int cuda_expert_launch(int rows,PackedBatch *first,PackedBatch *down,const float *x,
                       float *scratch,const ExpertMix *mix,ExpertLaunch *plan);
int cuda_expert_mix(int rows,PackedBatch *first,PackedBatch *down,const float *x,
                    float *scratch,const ExpertMix *mix);
typedef struct {
    float history[HISTORY_FLOATS];
    float memory[MATRIX_FLOATS];
} DeltaState;

// Copy into an existing, resident allocation. Keep both buffers alive
// and disjoint through cuda_worker_wait().
int cuda_copy_delta(DeltaState *dst,const DeltaState *src,int layers);

// Coherent CUDA only. Initialize once before starting workers.
int cuda_bd_start(void);
int cuda_bd_merge(const void *base,const void *a,const void *b,void *out,int rows,int cols,int rank,int packed);
int cuda_bd_delta(int n,const float *raw,const float *z,const DeltaState *state,
                  const float *filter,const float *cal,const float *norm,float *scales,
                  float *out,const CudaOutput *projection,AttentionLaunch *launch);
int cuda_bd_attention(int n,const float *queries,const float *keys,const float *values,
                      int length,const int *indices,const CudaOutput *projection,AttentionLaunch *launch);

// One entry per speculative row, including the anchor. When last is
// non-null, write the final state there and leave the input untouched.
// Otherwise commit the anchor in place.
typedef struct {
    float *steps;
    DeltaState *last;
} DeltaRecord;
// A non-null [8192,4] BF16 filter convolves packed in place using
// [8192,3] FP32 history. Both pointers must be null for prefiltered input.
// With z==NULL, packed holds [n,12288] joint QKV and Z rows. Otherwise
// packed and z are separate [n,8192] and [n,4096] matrices.
// Without a record, commit all 1..8 consecutive rows in place. A full
// prompt in multiples of 24 also supports joined input and a 2048-channel projection
// with device scratch (out==NULL).
// Optionally project the gated rows before the worker stream waits.
int cuda_delta(int n,float *packed,const void *filter,float *history,float *state,const float *decay,
               const float *rate, const float *z, const float *norm, float *out,
               const DeltaRecord *record,const CudaOutput *projection,AttentionLaunch *launch);
// Worker scratch for 1..8 tentative rows per recurrent layer. Borrow until
// the next verification tile. The host must never dereference the pointer.
float *cuda_replay_buffer(int count,int depth);
// Commit a prefix across contiguous DeltaState layers. Stride is in floats.
int cuda_replay(float *layers,const float *steps,int count,int stride,int depth);
#endif
