#ifndef CFLLM_GUIDE_H
#define CFLLM_GUIDE_H
#include "sampling.h"
#include "json.h"
#include <stddef.h>

// Optional immutable output mask for models whose logit row is its token ID.
extern const unsigned char *output_allowed;
typedef struct Guide Guide;
enum { GUIDE_STANDARD, GUIDE_QWEN4, GUIDE_QWEN3, GUIDE_INKLING, GUIDE_QWEN4_NO_TOOLS };
// The request owns its decoder until the synchronous generation finishes.
const char *guide_prepare(Guide **out,char **body,int stories,int qwen);
// Native tool syntaxes are validated after conversion to compact JSON.
// A missing schema describes a function taking no arguments.
Guide *guide_parameters(const char *schema);
// Collect the next-token scores of A..Z before sampling or truncation.
// The caller owns logits[count] until the first prediction completes.
Guide *guide_decision(int count,float *logits,float softcap);
int guide_missing_label(const Guide *g);
int guide_accepts(const Guide *g,const char *object);
// Native Qwen calls follow the advertised strictness of the function.
int guide_parse_args(Json *j,char **text,int unwrap);
int guide_accepts_tool(Json *j,size_t function,const char *object);
void guide_free(Guide *g);
int guide_auto_tools(const Guide *g);
int guide_done(const Guide *g);
int guide_feed(Guide *g,const char *data,size_t length);
// Content when *call is zero, otherwise *call serialized objects separated
// by commas for insertion into the response's tool_calls array.
char *guide_result(Guide *g,int stream,int *call);
typedef const char *(*PieceAt)(void *model,int row,size_t *length);
int sample_row(const Sampling *s,unsigned *rng,const float *scores,int rows,PieceAt piece,void *model);
#endif
