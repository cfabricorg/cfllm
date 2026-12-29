#ifndef CFLLM_G4_PROFILE_H
#define CFLLM_G4_PROFILE_H
#include "gemma4.h"

// Fixed little-endian layout. No request strings or ordered token IDs.
typedef struct {
    char magic[8];
    long bytes,rows;
    unsigned width,layers;
    unsigned char sample[32];
    unsigned long tokens[G4_VOCAB];
    float energy[G4_LAYERS][G4_FF];
} G4Profile;

G4Profile *g4_profile_read(const G4Model *m,const char *path,int create);
int g4_profile_store(const G4Profile *p);
void g4_profile_free(G4Profile *p);
void g4_profile_flush(void);
int g4_activity(int argc,char **argv);
#endif
