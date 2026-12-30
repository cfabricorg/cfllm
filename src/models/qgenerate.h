#ifndef CFLLM_QGENERATE_H
#define CFLLM_QGENERATE_H
#include "../sampling.h"
#include "../speculative.h"
#include "qwen4.h"
#include "dflash.h"

// Limit the gap between streamed chunks on a long verified continuation.
enum { Q_HISTORY_ROWS=4*Q_TILE };

typedef struct {
    QState *state;
    DFlash *draft;
    CfLookup lookup;
    int *history;
    int guesses[DFLASH_STEPS], width, cursor, limit;
    int proposals, hits, corrections, bonuses, blocks;
    int mtp, overtone, batch, ready[Q_HISTORY_ROWS], queued, delivered, tiles;
    int tile_tokens, fallback, serial, copies, long_copy;
    double draft_time, verify_time, serial_time;
    float *scores;
    Sampling sampling;
    unsigned rng;
    int pos, next, prompt, generated, cached, token, retain;
    double start, first, last;
} QGeneration;

// Build the read-only chat template once, before starting HTTP workers.
int q_warm_header(void);
void q_disable_lookup(void);
int q_can_speculate(const Sampling *sampling,int limit,int room);
int q_begin(QGeneration *g,const int *ids,int n,int prefix,int limit,const Sampling *sampling,int client);
int q_next(QGeneration *g, const char **piece);
void q_report(QGeneration *g, const char *label);
void q_retain_reply(QGeneration *g);
void q_end(QGeneration *g);
int q_run(const char *prompt, int limit, const Sampling *sampling);
#endif
