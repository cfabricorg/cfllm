#ifndef CFLLM_STORIES_H
#define CFLLM_STORIES_H

#include "../speculative.h"
#include "../kernels/hip.h"

// One private, reusable workspace per worker. Only initialized KV slots
// up to the current position are read, so resetting a request is constant time.
typedef struct {
    float keys[81920], values[81920], scratch[256+2*512];
    int tokens[3586];
    int position, next, cached;
    Sampling sampling;
    CfLookup lookup;
    unsigned rng;
    struct StoryCuda *cuda;
    int limit, stream;
    // Inclusive token positions for the request, completed chunk and launch.
    int last, ready, pending;  // pending is -1 while verifying a CUDA pair
} Story;

extern int story_vocab;
int stories_load(const char *weights, const char *tokenizer);
int stories_vocabulary(const char *tokenizer,char words[512][8]);
int stories_enable_cuda(void);
void stories_enable_hip(HipStory run);
int stories_begin(Story *s, const char *prompt);
int stories_next(Story *s, char *piece);

enum { STORY_RANK=8, STORY_PARAMS=(64+512)*STORY_RANK };
// Model and adapter remain immutable for the lifetime of the workers.
unsigned long long stories_identity(void);
void stories_adapter(const float *factors);
int stories_pair(Story *s,const char *user,const char *answer,int *first);
void stories_teacher(Story *s,int position,int score);
#endif
