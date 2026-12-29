// Re-tokenize reviewed JSONL with the local Gemma checkpoint. Only
// assistant turns supply labels, even in a multi-turn tool example.
#include "g4learn.h"
#include "chat.h"
#include "../models/g4chat.h"
#include <stdlib.h>

typedef struct {
    const G4Tokenizer *tokenizer;
    G4Replay *examples;
} Seed;

static int import_turn(void *ctx,TrainChat *row,int turn) {
    Seed *seed=ctx;
    G4Chat chat={.cap=G4_CONTEXT};
    int start;
    int bad=g4_chat_example(&chat,seed->tokenizer,row->j.text,turn,&start);
    if (!bad) cf_replay_append(seed->examples,chat.ids,start,chat.n-start);
    g4_chat_free(&chat);
    return bad;
}

int g4_learn_import(G4Learn *l,const G4Tokenizer *tokenizer,const char *path,int online) {
    Seed seed={tokenizer,calloc(1,sizeof(G4Replay))};
    int bad=!seed.examples || train_examples(path,import_turn,&seed) ||
        g4_learn_seed(l,seed.examples,online);
    free(seed.examples);
    return bad;
}
