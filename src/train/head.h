#ifndef CFLLM_TRAIN_HEAD_H
#define CFLLM_TRAIN_HEAD_H
// Rank-eight adapters store A[8,cols] then B[rows,8]. Each optimizer
// buffer has the same size. A batch supplies 1..32 hidden and logit
// rows and one target token per row. All dimensions fit signed int.
enum { HEAD_RANK=8, HEAD_BATCH=32 };
typedef struct {
    int rows,cols,n;
    const int *labels;
    const float *hidden,*frozen;
    float *scores,*grad,*weights,*m,*v;
    double loss[HEAD_BATCH];
    int match[HEAD_BATCH];
} HeadBatch;

// A null frozen pointer means scores already contains the base logits.
// Step zero measures without an update. Training uses one-based steps
// and zero-initialized gradient storage, cleared again after each step.
int head_batch(HeadBatch *b,unsigned long long step,int measure);
void head_init(float *weights,int cols);
#endif
