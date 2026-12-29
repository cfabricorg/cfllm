#ifndef CFLLM_G4_LEARN_H
#define CFLLM_G4_LEARN_H
#include "../models/gemma4.h"

#include "continuation.h"

enum { G4_EXAMPLES=CF_EXAMPLES, G4_PREFIX=CF_PREFIX, G4_SEQUENCE=CF_SEQUENCE };
typedef CfExample G4Example;
typedef CfReplay G4Replay;
typedef struct G4Learn G4Learn;
G4Learn *g4_learn_open(const G4Model *m,const char *path);
void g4_learn_close(G4Learn *l);
// Seed once at startup. Existing live replay takes precedence over imported
// records. The caller lends a mutable scratch replay for the merge.
int g4_learn_seed(G4Learn *l,G4Replay *examples,int online);
int g4_learn_import(G4Learn *l,const G4Tokenizer *tokenizer,const char *path,int online);
const G4Replay *g4_learn_examples(const G4Learn *l);
int g4_learn_save(G4Learn *l,const int *ids,int prompt,int generated);
// ids includes the committed anchor. Append at most room guesses.
int g4_learn_draft(const G4Learn *l,int *ids,int n,int room);
int g4_replay_load(G4Replay *r,const unsigned char *sample,const char *path,int create);
int g4_replay_read(G4Replay *r,const G4Model *m,const char *path);
#endif
