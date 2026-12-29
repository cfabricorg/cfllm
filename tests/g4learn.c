#include "../src/train/g4learn.h"
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static G4Replay replay,seeds;
static unsigned char page[4096];
static G4Model model;

int main(int argc,char **argv) {
    if (argc!=2) return 1;
    model.size=sizeof(page);
    model.mapping=page;
    const char *path=argv[1];
    G4Learn *l=g4_learn_open(&model,path);
    if (!l || g4_learn_open(&model,path)) return 2;
    int a[32],b[32];
    for (int i=0;i<32;i++) a[i]=100+i;
    // Prompt tokens must never be used as labels.
    if (g4_learn_save(l,a,12,10) || g4_learn_draft(l,a,11,5)) return 3;
    memcpy(b,a,13*sizeof(int));
    b[16]=-1;
    if (g4_learn_draft(l,b,13,3)!=3 || b[16]!=-1 || memcmp(a,b,16*sizeof(int))) return 4;
    if (g4_replay_read(&replay,&model,path) || replay.count!=1 ||
        replay.examples[0].n!=22 || replay.examples[0].ids[22]) return 5;
    g4_learn_close(l);
    l=g4_learn_open(&model,path);
    b[0]=200;
    if (!l || g4_learn_draft(l,b,13,12)!=9 || memcmp(a+1,b+1,21*sizeof(int))) return 6;
    // Competing continuations cause abstention, longer contexts disambiguate.
    b[16]=222;
    if (g4_learn_save(l,b,12,10) || g4_learn_draft(l,b,13,12)!=9 || b[16]!=222) return 7;
    b[0]=300;
    if (g4_learn_draft(l,b,13,12)!=3) return 8;
    g4_learn_close(l);
    // Distilled guesses are never written back to live replay. Use a
    // different prefix and verify both histories after one online turn.
    int example[32];
    for (int i=0;i<32;i++) example[i]=400+i;
    cf_replay_append(&seeds,example,12,10);
    l=g4_learn_open(&model,path);
    if (g4_learn_seed(l,&seeds,1) || g4_learn_examples(l)->count!=3 ||
        g4_learn_draft(l,example,12,3)!=3 || example[12]!=412 ||
        g4_learn_save(l,a,12,10) || g4_learn_examples(l)->count!=4) return 15;
    g4_learn_close(l);
    if (g4_replay_read(&replay,&model,path) || replay.count!=3 ||
        replay.examples[2].ids[0]!=100 || replay.examples[1].ids[0]!=200) return 16;
    l=g4_learn_open(&model,":memory:");
    if (g4_learn_seed(l,&seeds,0) || g4_learn_save(l,a,12,10) ||
        g4_learn_examples(l)->count!=3) return 17;
    g4_learn_close(l);
    page[0]++;
    if (g4_learn_open(&model,path)) return 9;
    page[0]--;
    if (g4_replay_read(&replay,&model,path)) return 10;
    replay.examples[0].ids[12]=G4_VOCAB;
    FILE *f=fopen(path,"wb");
    if (!f || fwrite(&replay,sizeof(replay),1,f)!=1 || fclose(f) || g4_learn_open(&model,path)) return 11;
    l=g4_learn_open(&model,":memory:");
    if (!l || g4_learn_save(l,a,12,10)) return 12;
    b[13]=50;
    for (int i=0;i<G4_EXAMPLES;i++) if (g4_learn_save(l,b,12,10)) return 13;
    if (g4_learn_draft(l,a,13,5)) return 14;
    g4_learn_close(l);
    puts("Gemma learned drafts, replay, eviction, conflicts and locks passed");
    return 0;
}
