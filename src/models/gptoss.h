#ifndef CFLLM_GPTOSS_H
#define CFLLM_GPTOSS_H

enum { GPT_WIDTH=2880, GPT_LAYERS=24, GPT_EXPERTS=32, GPT_TOP=4, GPT_ROW=1530, GPT_VOCAB=201088 };
typedef struct {
    const unsigned char *gate, *up, *down;
    const float *gate_bias, *up_bias, *down_bias;
    const float *router, *router_bias, *norm;
} GptMoe;

typedef struct {
    const unsigned short *q, *k, *v, *out;
    const float *qb, *kb, *vb, *ob, *norm, *sinks;
} GptAttention;

typedef struct {
    void *mapping;
    void *expanded;  // Owned BF16 storage for Q8_0 matrices.
    long tokens_offset;
    const unsigned short *embedding, *output;
    const float *norm;
    GptAttention attn[GPT_LAYERS];
    long size;
    GptMoe layers[GPT_LAYERS];
} GptWeights;

int gpt_open(const char *path, GptWeights *weights);
void gpt_close(GptWeights *weights);
void gpt_route(const GptMoe *m, const float *x, float *norm, int *ids, float *scores);
void gpt_route_selected(const GptMoe *m,const float *x,float *norm,int *ids,float *scores,
                        int top,const unsigned char *drop);
void gpt_moe(const GptMoe *m, const float *x, float *out);
float gpt_dot(const unsigned char *row, const float *x);
#endif
