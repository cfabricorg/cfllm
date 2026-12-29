// Fit the compact post-FFN RMSNorm weights by feature distillation.
// Scaling a weight by (1 + d) makes its branch output y + d*y for
// fixed inputs. The teacher supplies the desired output t.
#include "g4fit.h"
#include <math.h>
#include <string.h>

// Split by prompt so repeated generations cannot appear on both sides.
int g4_fit_prompts(const G4Replay *r,int *validation) {
    int unique=0;
    for (int i=0;i<r->count;i++) {
        const G4Example *e=r->examples+i;
        int j=0;
        for (;j<i;j++) {
            const G4Example *p=r->examples+j;
            if (e->prompt==p->prompt && !memcmp(e->ids,p->ids,e->prompt*sizeof(int))) break;
        }
        validation[i]=j<i ? validation[j] : unique++%5==0;
    }
    return unique;
}

int g4_fit_split(const G4Replay *r,int *validation) {
    return g4_fit_prompts(r,validation)<2;
}

int g4_fit_observe(G4Moment *m,const float *teacher,const float *student,int rows) {
    for (int r=0;r<rows;r++) {
        for (int j=0;j<G4_D;j++) {
            double y=student[r*G4_D+j],error=teacher[r*G4_D+j]-y;
            m->energy[j]+=y*y;
            m->cross[j]+=y*error;
            m->loss+=error*error;
        }
    }
    return !isfinite(m->loss);
}

int g4_fit_layer(const G4Moment *train,const G4Moment *validation,const float *original,
                 float *tuned,double *loss) {
    double energy=0;
    for (int j=0;j<G4_D;j++) energy+=train->energy[j];
    if (!isfinite(energy) || !isfinite(validation->loss)) return -1;
    // Ridge prior at the original weight. Limit amplification on rare
    // features and evaluate the actual rounded FP32 update on other prompts.
    double ridge=0.25*energy/G4_D+1e-20;
    double change=0;
    for (int j=0;j<G4_D;j++) {
        double d=train->cross[j]/(train->energy[j]+ridge);
        if (!isfinite(d)) return -1;
        if (d>0.1) d=0.1;
        if (d< -0.1) d= -0.1;
        tuned[j]=original[j]*(1+d);
        if (!isfinite(tuned[j])) return -1;
        d=original[j] ? (double)tuned[j]/original[j]-1 : 0;
        change+=d*(d*validation->energy[j]-2*validation->cross[j]);
    }
    if (!isfinite(change)) return -1;
    *loss=validation->loss;
    if (change>=0) return 0;
    *loss+=change;
    if (*loss<0) *loss=0;
    return 1;
}
