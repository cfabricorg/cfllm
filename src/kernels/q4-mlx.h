#ifndef CFLLM_Q4_MLX_H
#define CFLLM_Q4_MLX_H
typedef struct {
    const unsigned char *data;
    int type,rows,cols,banks;
} Q4Matrix;

typedef struct {
    Q4Matrix router,shared_gate,shared[3],experts[3];
} Q4FeedForward;

typedef struct {
    int (*mix)(const Q4Matrix *hc,const Q4FeedForward *ffn,const float *normalized,
               int n,float *out,float *injection,const Q4Matrix *next,int count,float **projected);
    int (*project)(const Q4Matrix *matrices,int count,const float *x,int n,float **out);
    int (*moe)(const Q4Matrix *banks,const float *x,int n,const int *ids,
               const int *widths,const float *weights,float *out);
} Q4MLX;

#ifdef __cplusplus
extern "C"
#endif
const Q4MLX *q4_mlx_init(void);
#endif
