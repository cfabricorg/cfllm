#ifndef CFLLM_GEMMA4_H
#define CFLLM_GEMMA4_H
#include "gguf.h"

// Dense 31B text decoder. Every sixth layer has global attention, wider
// heads and a shared K/V projection. The others have separate K and V.
enum { G4_D=5376, G4_FF=21504, G4_LAYERS=60, G4_HEADS=32, G4_VOCAB=262144,
       G4_WINDOW=1024, G4_RING=2048, G4_CONTEXT=262144, G4_DEFAULT=8192, G4_BYTES=4194304, G4_TILE=32, G4_PIECE=96,
       G4_CPU_TILE=1024 };
typedef struct {
    const unsigned char *data;
    int type,cols,rows,stride;
} G4Matrix;
typedef struct {
    int width,kv;
    G4Matrix q,k,v,o,gate,up,down;
    const float *input,*qnorm,*knorm,*post,*ffn,*out,*scale;
} G4Layer;
// A second window keeps the start of a prompt tile live while all its
// new KV rows are written. Global layers retain the full sequence.
static inline long g4_span(const G4Layer *b,int cap) {
    return (long)b->kv*(b->width==256 && cap>G4_RING ? G4_RING : cap);
}

static inline int g4_slot(const G4Layer *b,int pos) {
    return b->width==256 ? pos%G4_RING : pos;
}

enum { G4_FIRST_TEXT=107 };
typedef struct G4Tokenizer G4Tokenizer;
typedef struct {
    void *mapping;
    long size;
    G4Matrix embed;
    const float *norm,*freq;
    G4Layer layers[G4_LAYERS];
    G4Tokenizer *tokenizer;
    int staged; // Full CUDA kernels require Q4_K or Q6_K matrices.
} G4Model;

G4Tokenizer *g4_tokenizer(FILE *f,const GgufInfo *info);
void g4_tokenizer_free(G4Tokenizer *t);
// Only the template may insert control IDs. g4_text always encodes literal text.
enum { G4_TOOL=46, G4_END_TOOL, G4_CALL, G4_END_CALL, G4_RESPONSE, G4_END_RESPONSE, G4_QUOTE };
int g4_text(const G4Tokenizer *t,const char *text,size_t len,int *ids,int cap);
int g4_prompt(const G4Tokenizer *t,const char *user,int *ids);
int g4_piece(const G4Tokenizer *t,int id,char *out);
int g4_write(const G4Tokenizer *t,int id,FILE *out);
int g4_inputs(const G4Model *m,const int *ids,int pos,int n,float *x,float *local,float *global);
int g4_compact(const char *path,const char *profile,const char *dest,int width,int block,const char *replay);
int g4_open(G4Model *m,const char *path);
void g4_close(G4Model *m);
int g4_chat_cli(const char *path,const char *input,int limit,int device,int stream,int cap);
// NULL inherits the environment. An empty string explicitly disables replay.
void g4_set_learn(const char *path,const char *examples);
void g4_set_tensor_cores(int enabled);
void g4_set_assistant(const char *path,int required);
int g4_run(const char *path,const char *prompt,int limit,int device,int cap);
// One server worker reuses the weights and workspace across independent prompts.
int g4_start(const char *path,int device,int cap);
// Score single-letter responses A..Z. Return input tokens or a negative error.
int g4_decision(const char *prompt,int choices,float *logits);
int g4_begin(const char *json,int limit);
#endif
