#ifndef CFLLM_STORIES_H
#define CFLLM_STORIES_H

#include "../sampling.h"

// One private, reusable workspace per worker. Only initialized KV slots
// up to the current position are read, so resetting a request is constant time.
typedef struct {
    float keys[81920], values[81920], scratch[1112];
    int tokens[3586];
    int position, next;
    Sampling sampling;
    unsigned rng;
    struct StoryCuda *cuda;
    int limit, stream;
    // Inclusive token positions for the request, completed chunk and launch.
    int last, ready, pending;
} Story;

extern int story_vocab;
int stories_load(const char *weights, const char *tokenizer);
int stories_enable_cuda(void);
int stories_begin(Story *s, const char *prompt);
int stories_next(Story *s, char *piece);
#endif
