// Online pairwise margin updates on the frozen assistant's final features.
// The target head is never modified. Store the last few corrections in dual
// form so memory is independent of the full vocabulary size.
#include "g4adapt.h"
#include <math.h>
#include <string.h>

extern float cf_dot(const float *,const float *,int);

int g4_adapt_predict(const G4Adapter *a,G4Prediction *p) {
    float norm=cf_dot(p->x,p->x,G4A_D);
    if (!isfinite(norm) || norm<=0) return -1;
    float scale=1/sqrtf(norm);
    for (int j=0;j<G4A_D;j++) p->x[j]*=scale;
    if (!a->count) return p->base;
    float delta[HEAD_PARTS]={0};
    for (int i=0;i<a->count;i++) {
        const G4Update *u=a->updates+i;
        int plus=u->prefer/HEAD_SLICE,minus=u->demote/HEAD_SLICE;
        // Require the same close competition. Applying only one side of
        // a correction can promote an unrelated third token.
        if (p->id[plus]!=u->prefer || p->id[minus]!=u->demote ||
            (p->base!=u->prefer && p->base!=u->demote)) continue;
        float similarity=cf_dot(p->x,u->x,G4A_D);
        if (similarity<0.9f) continue;
        float square=similarity*similarity;
        float adjustment=u->step*square*square;
        delta[plus]+=adjustment;
        delta[minus]-=adjustment;
    }
    int winner=0;
    for (int i=0;i<HEAD_PARTS;i++) {
        float change=delta[i];
        if (change>2) change=2;
        if (change< -2) change= -2;
        p->score[i]+=change;
        if (p->score[i]>p->score[winner]) winner=i;
    }
    return p->id[winner];
}

int g4_adapt_update(G4Adapter *a,const G4Prediction *p,int prediction,int target) {
    if (target<=1 || target==50 || target==106 || target>=G4_VOCAB ||
        prediction<0 || prediction>=G4_VOCAB || prediction==target) return 0;
    int plus=target/HEAD_SLICE,minus=prediction/HEAD_SLICE;
    if (p->id[plus]!=target || p->id[minus]!=prediction) return 0;
    float gap=p->score[minus]-p->score[plus];
    if (!(gap>=0 && gap<=3)) return 0;
    // Equal and opposite changes close the observed gap plus half a logit.
    G4Update *u=a->updates+a->next;
    u->prefer=target;
    u->demote=prediction;
    u->step=(gap+0.5f)*0.5f;
    memcpy(u->x,p->x,sizeof(u->x));
    a->next=(a->next+1)%G4_UPDATES;
    if (a->count<G4_UPDATES) a->count++;
    return 1;
}
