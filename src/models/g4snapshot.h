#ifndef CFLLM_G4_SNAPSHOT_H
#define CFLLM_G4_SNAPSHOT_H
#include "gemma4.h"

// Each live Gemma snapshot has one writer. Readers see complete revisions.
typedef struct { int fd; const char *path; } G4Writer;
int g4_writer_open(G4Writer *w,const char *path);
void g4_writer_close(G4Writer *w);
int g4_snapshot_store(const G4Writer *w,const void *data,long size);
void g4_checkpoint_sample(const G4Model *m,unsigned char *sample);
#endif
