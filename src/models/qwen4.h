#ifndef CFLLM_QWEN4_MODEL_H
#define CFLLM_QWEN4_MODEL_H
#define Q_CONTEXT 512
typedef struct QState QState;
int q_cuda(void);
const char *q_backend(void);
void q_threads(int count);
int q_load(const char *dir);
int q_vocab(void);
int q_eos(void);
QState *q_new(void);
void q_free(QState *s);
int q_step(QState *s, int token, int sample, float *logits);
#endif
