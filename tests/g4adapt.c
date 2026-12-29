#include "../src/train/g4adapt.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static G4Adapter a;
static G4Prediction p;

static int guess(int channel) {
    memset(&p,0,sizeof(p));
    p.x[channel]=2;
    for (int i=0;i<HEAD_PARTS;i++) p.id[i]=i*HEAD_SLICE+7;
    p.score[0]=10;
    p.score[1]=9;
    p.score[2]=6;
    p.base=7;
    return g4_adapt_predict(&a,&p);
}

int main(void) {
    int target=HEAD_SLICE+7;
    if (guess(0)!=7 || p.x[0]!=1) return 1;
    // A non-winner in the target slice has no observed score. Confident
    // misses, a correct answer and framework stop IDs also give no update.
    int ignored[]={target+1,2*HEAD_SLICE+7,7,-1,50,106,G4_VOCAB};
    for (int i=0;i<sizeof(ignored)/sizeof(*ignored);i++)
        if (g4_adapt_update(&a,&p,7,ignored[i])) return 2;
    if (a.count || !g4_adapt_update(&a,&p,7,target)) return 3;
    if (guess(1)!=7) return 4;
    p.x[1]=0;
    p.x[0]=1;
    p.id[1]++;
    // A changed runner-up does not receive a previous correction.
    if (g4_adapt_predict(&a,&p)!=7 || p.score[0]!=10) return 9;
    if (guess(0)!=target || fabs(p.score[1]-p.score[0]-0.5)>1e-6) return 4;
    if (!g4_adapt_update(&a,&p,target,7) || guess(0)!=7) return 5;
    for (int i=0;i<G4_UPDATES+5;i++) {
        int id=guess(2);
        if (!g4_adapt_update(&a,&p,id,id==7 ? target : 7)) return 6;
    }
    if (a.count!=G4_UPDATES || guess(0)!=7) return 7;
    p.x[0]=NAN;
    if (g4_adapt_predict(&a,&p)>=0) return 8;
    puts("Gemma online assistant corrections, transfer and eviction passed");
    return 0;
}
