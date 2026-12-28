#ifndef CFLLM_QTOKEN_H
#define CFLLM_QTOKEN_H
int qtoken_load(const char *dir, int vocab, int eos);
int q_encode(const char *prompt, int chat, int *out);
const char *q_piece(int token);
#endif
