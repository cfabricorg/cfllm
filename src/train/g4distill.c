// Replay the same teacher-forced tokens through both checkpoints. Fit
// normalized FFN contributions before the residual add and layer scale.
#include "g4fit.h"
#include "../kernels/g4cuda.h"
#include "../speculative.h"
#include "../models/qwen4.h"
#include <stdlib.h>
#include <string.h>

typedef struct {
    G4Moment stats[2][G4_LAYERS];
    float x[G4_BATCH*G4_D],local[G4_BATCH*256],global[G4_BATCH*512];
    int tokens[2],capacity;
    float *prefix;
    int reuse[G4_EXAMPLES+1];
} Fit;

// Both models retain the whole sequence in KV. Keep the matching
// normalized features on the host as [layer][teacher/student][row][D].
// Reapply them in token order to the current example's own split.
static void plan(Fit *fit,const G4Replay *replay) {
    for (int i=1;i<replay->count;i++) {
        const G4Example *a=replay->examples+i-1,*b=a+1;
        int n=cf_fit_prefix(a->ids,a->prompt,b->ids,b->prompt,G4_TILE);
        fit->reuse[i]=n;
        if (n>fit->capacity) fit->capacity=n;
    }
    if (!fit->capacity) return;
    fit->prefix=malloc(2*G4_LAYERS*fit->capacity*G4_D*sizeof(float));
    if (!fit->prefix) memset(fit->reuse,0,sizeof(fit->reuse));
}

// One lane owns all statistics and any prefix writes for a layer.
// Both feature planes remain valid until the next GPU pass.
typedef struct {
    G4Moment *stats;
    const float *teacher,*student;
    int rows,stride;
    float *copy;
    int keep,plane;
    int bad[G4_LAYERS];
} Features;

static void layers(void *arg,int lane,int lanes) {
    Features *f=arg;
    for (int l=lane;l<G4_LAYERS;l+=lanes) {
        const float *t=f->teacher+l*f->stride,*y=f->student+l*f->stride;
        if (f->copy) {
            float *dst=f->copy+2*l*f->plane;
            memcpy(dst,t,f->keep*G4_D*sizeof(float));
            memcpy(dst+f->plane,y,f->keep*G4_D*sizeof(float));
        }
        f->bad[l]=g4_fit_observe(f->stats+l,t,y,f->rows);
    }
}

static int accumulate(Features *f) {
    q_parallel(layers,f);
    for (int l=0;l<G4_LAYERS;l++) if (f->bad[l]) return 1;
    return 0;
}

static int observe(Fit *fit,G4Cuda *teacher,G4Cuda *student,const G4Model *parent,
                   const G4Example *e,int split,int i) {
    int reuse=fit->reuse[i],keep=fit->reuse[i+1],stride=fit->capacity*G4_D;
    if (reuse) {
        Features cached={fit->stats[split],fit->prefix,fit->prefix+stride,reuse,2*stride};
        if (accumulate(&cached)) return 1;
        fit->tokens[split]+=reuse;
    }
    // Embeddings and rotary frequencies are copied verbatim by compact.
    int wide=cuda_g4_uses_mma(teacher) && cuda_g4_uses_mma(student);
    for (int pos=reuse;pos<e->n;) {
        int n=e->n-pos;
        if (wide) n=cf_g4_batch(pos,n,G4_TILE,G4_WINDOW);
        else if (n>G4_TILE) n=G4_TILE;
        if (g4_inputs(parent,e->ids+pos,pos,n,fit->x,fit->local,fit->global)) return 1;
        const float *t=cuda_g4_features(teacher,pos,n,fit->x,fit->local,fit->global);
        const float *y=cuda_g4_features(student,pos,n,fit->x,fit->local,fit->global);
        if (!t || !y) return 1;
        Features fresh={fit->stats[split],t,y,n,n*G4_D};
        if (keep>pos) {
            fresh.copy=fit->prefix+pos*G4_D;
            fresh.keep=n<keep-pos ? n : keep-pos;
            fresh.plane=stride;
        }
        if (accumulate(&fresh)) return 1;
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
    if (!bad) plan(fit,replay);
    for (int i=0;!bad && i<replay->count;i++)
        bad=observe(fit,teacher,student,parent,replay->examples+i,validation[i],i);
    cuda_g4_close(teacher);
    cuda_g4_close(student);
    if (!bad) bad=update(out,child,fit);
    if (fit) free(fit->prefix);
    free(fit);
    return bad;
}
