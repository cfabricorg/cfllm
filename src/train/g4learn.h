#ifndef CFLLM_G4_LEARN_H
#define CFLLM_G4_LEARN_H
#include "../models/gemma4.h"

// Ordered token IDs are sensitive. Only the opt-in learner stores them.
enum { G4_EXAMPLES=64, G4_PREFIX=128, G4_SEQUENCE=512 };
typedef struct {
    int prompt,n;
    int ids[G4_SEQUENCE];
} G4Example;
typedef struct {
    char magic[8];
    unsigned char sample[32];
    int count,next;
    G4Example examples[G4_EXAMPLES];
} G4Replay;
typedef struct G4Learn G4Learn;
G4Learn *g4_learn_open(const G4Model *m,const char *path);
void g4_learn_close(G4Learn *l);
int g4_learn_save(G4Learn *l,const int *ids,int prompt,int generated);
// ids includes the committed anchor. Append at most room guesses.
int g4_learn_draft(const G4Learn *l,int *ids,int n,int room);
int g4_replay_read(G4Replay *r,const G4Model *m,const char *path);
#endif
