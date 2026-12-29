// Replay the same teacher-forced tokens through both checkpoints. Fit
// normalized FFN contributions before the residual add and layer scale.
#include "g4fit.h"
#include "../kernels/g4cuda.h"
#include "../speculative.h"
#include <stdlib.h>

typedef struct {
    G4Moment stats[2][G4_LAYERS];
    float x[G4_BATCH*G4_D],local[G4_BATCH*256],global[G4_BATCH*512];
    int tokens[2];
} Fit;

static int observe(Fit *fit,G4Cuda *teacher,G4Cuda *student,const G4Model *parent,
                   const G4Example *e,int split) {
    // Embeddings and rotary frequencies are copied verbatim by compact.
    int wide=cuda_g4_uses_mma(teacher) && cuda_g4_uses_mma(student);
    for (int pos=0;pos<e->n;) {
        int n=e->n-pos;
        if (wide) n=cf_g4_batch(pos,n,G4_TILE,G4_WINDOW);
        else if (n>G4_TILE) n=G4_TILE;
        if (g4_inputs(parent,e->ids+pos,pos,n,fit->x,fit->local,fit->global)) return 1;
        const float *t=cuda_g4_features(teacher,pos,n,fit->x,fit->local,fit->global);
        const float *y=cuda_g4_features(student,pos,n,fit->x,fit->local,fit->global);
        if (!t || !y) return 1;
        for (int l=0;l<G4_LAYERS;l++) {
            int offset=l*n*G4_D;
            if (g4_fit_observe(&fit->stats[split][l],t+offset,y+offset,n)) return 1;
        }
        fit->tokens[split]+=n;
        pos+=n;
    }
    return 0;
}

static int update(FILE *out,const G4Model *child,const Fit *fit) {
    double before=0,after=0;
    int accepted=0;
    float tuned[G4_D];
    for (int l=0;l<G4_LAYERS;l++) {
        const float *weights=child->layers[l].out;
        const G4Moment *validation=&fit->stats[1][l];
        double loss;
        int use=g4_fit_layer(&fit->stats[0][l],validation,weights,tuned,&loss);
        if (use<0) return 1;
        before+=validation->loss;
        after+=loss;
        if (!use) continue;
        long offset=(const char *)weights-(const char *)child->mapping;
        if (fseek(out,offset,SEEK_SET) || fwrite(tuned,sizeof(tuned),1,out)!=1) return 1;
        accepted++;
    }
    fprintf(stderr,"Gemma distillation: %d fit and %d validation tokens, %d/%d layers updated, "
            "validation FFN squared error at frozen inputs %.9g -> %.9g\n",
            fit->tokens[0],fit->tokens[1],accepted,G4_LAYERS,before,after);
    return fflush(out)!=0;
}

int g4_distill(FILE *out,const G4Model *parent,const G4Model *child,const G4Replay *replay) {
    int validation[G4_EXAMPLES];
    if (g4_fit_split(replay,validation)) return 1;
    Fit *fit=calloc(1,sizeof(*fit));
    G4Cuda *teacher=NULL,*student=NULL;
    int bad=!fit || cuda_g4_open(parent,G4_SEQUENCE,1,&teacher) ||
            cuda_g4_open(child,G4_SEQUENCE,1,&student);
    if (bad) fprintf(stderr,"Distillation needs memory for two full CUDA models and short KV caches\n");
    for (int i=0;!bad && i<replay->count;i++)
        bad=observe(fit,teacher,student,parent,replay->examples+i,validation[i]);
    cuda_g4_close(teacher);
    cuda_g4_close(student);
    if (!bad) bad=update(out,child,fit);
    free(fit);
    return bad;
}
