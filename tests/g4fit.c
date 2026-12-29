#include "../src/train/g4fit.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static G4Moment train,validation;
static G4Replay data;
static float teacher[G4_D],student[G4_D],original[G4_D],tuned[G4_D];

int main(void) {
    int split[G4_EXAMPLES];
    data.count=3;
    for (int i=0;i<3;i++) data.examples[i].prompt=2;
    if (!g4_fit_split(&data,split)) return 1;
    data.examples[1].ids[0]=1;
    if (g4_fit_split(&data,split) || split[0]!=split[2] || split[0]==split[1]) return 2;
    for (int j=0;j<G4_D;j++) {
        original[j]=student[j]=2;
        teacher[j]=2.125f;
    }
    if (g4_fit_observe(&train,teacher,student,1) || g4_fit_observe(&validation,teacher,student,1)) return 3;
    double loss=0;
    if (g4_fit_layer(&train,&validation,original,tuned,&loss)!=1 ||
        fabs(tuned[0]-2.1)>1e-6 || fabs(loss-G4_D*0.025*0.025)>0.001) return 4;
    memset(&validation,0,sizeof(validation));
    if (g4_fit_observe(&validation,student,teacher,1) ||
        g4_fit_layer(&train,&validation,original,tuned,&loss) || loss!=validation.loss) return 5;
    train.cross[0]=100;
    if (g4_fit_layer(&train,&train,original,tuned,&loss)!=1 || fabs(tuned[0]-2.2)>1e-6) return 6;
    teacher[2]=NAN;
    if (!g4_fit_observe(&train,teacher,student,1)) return 7;
    puts("Gemma feature fitting, split, regularization and validation passed");
    return 0;
}
