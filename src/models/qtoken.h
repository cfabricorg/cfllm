#ifndef CFLLM_QTOKEN_H
#define CFLLM_QTOKEN_H
typedef struct {
    int *ids, count, capacity, overflow;
    void *match;
} QTokens;
enum { Q_START, Q_END, Q_THINK, Q_THINK_END, Q_CALL, Q_CALL_END, Q_CONTROLS };
int qtoken_inkling(const char *dir);
int gpt_tokenizer(const void *mapping,long size,long offset);
int qtoken_load(const char *dir, int vocab, int eos);
typedef int (*QSplit)(const char *s,int length);
int qtoken_load_split(const char *dir,int vocab,int eos,QSplit split);
const char *q_piece(int token);
int q_control(int kind);
int q_encode_draft(const void *unused,const char *text,int *ids,int cap);
int q_code_part(const void *unused,int id);
int q_literal(const void *unused,const int *ids,int n,int *out,int capacity,int lower);
int q_tokens(QTokens *t,int capacity);
void q_tokens_free(QTokens *t);
typedef int (*QTurn)(QTokens *,const char *role,const char *content);
int q_history(QTokens *t,const char *body,QTurn turn);
int q_text(QTokens *t,const char *s);
int q_special(QTokens *t,int kind);
#endif
