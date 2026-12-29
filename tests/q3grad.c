// Real model check. Only the last tile has a loss. Its attention must still
// propagate to keys and values in the first tile, through two decoder blocks.
#include "../src/models/qwen3.h"
#include "../src/models/qwen4.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { Rank=2, Layers=2, PerLayer=Q3_PAIR*Rank, Count=PerLayer*Layers, N=Q3_TILE+2 };
static float w[Count],grad[Count],prefix[N*Q3_D];
static int ids[N+1];
static Q3Lora a={w,Rank,Q3_LAYERS-Layers,1.5f};

// Exercise the inference API, including its KV reuse, with different
// tile boundaries and a scalar double-precision cross-entropy reference.
static int inference(const Q3Model *m,double expected) {
    Q3State *s=q3_state(m,N);
    float *scores=malloc(2*Q3_VOCAB*sizeof(float));
    int bad=1;
    if (!scores || !s || q3_attach(s,&a) || !q3_forward(s,ids,N-3)) goto done;
    const float *out=q3_forward(s,ids+N-3,3);
    if (!out || q3_head(m,out+Q3_D,scores,2)) goto done;
    double loss=0;
    for (int i=0;i<2;i++) {
        float *row=scores+i*Q3_VOCAB;
        double mass=0,peak=row[0];
        for (int j=1;j<Q3_VOCAB;j++) if (row[j]>peak) peak=row[j];
        for (int j=0;j<Q3_VOCAB;j++) mass+=exp(row[j]-peak);
        loss+=peak-row[ids[N-1+i]]+log(mass);
    }
    printf("Inference loss %.8f\n",loss);
    bad=!(fabs(expected-loss)<0.00001);
done:
    free(scores);
    q3_free(s);
    return bad;
}

static int compare(const Q3Model *m,int lo,int n) {
    double sum=0;
    for (int i=lo;i<lo+n;i++) sum+=(double)grad[i]*grad[i];
    double norm=sqrt(sum);
    if (!isfinite(norm) || norm<1e-6) return 1;
    // Central directional difference, keeping both factors nonzero.
    double step=0.005,loss[2];
    float saved[PerLayer];
    memcpy(saved,w+lo,n*sizeof(float));
    for (int j=0;j<2;j++) {
        for (int i=0;i<n;i++) w[lo+i]=saved[i]+(1-2*j)*step*grad[lo+i]/norm;
        int exact=0;
        if (q3_objective(m,&a,ids,N+1,N-1,prefix,NULL,loss+j,&exact)) return 1;
    }
    memcpy(w+lo,saved,n*sizeof(float));
    double diff=(loss[0]-loss[1])/(2*step);
    printf("factor %d derivative %.7f numerical %.7f\n",lo,norm,diff);
    fflush(stdout);
    return !(fabs(diff-norm)<0.004+0.02*norm);
}

int main(int argc,char **argv) {
    if (argc!=2) return 1;
    q_threads(12);
    Q3Model m;
    if (q3_open(&m,argv[1])) return 1;
    unsigned rng=33;
    for (int i=0;i<Count;i++) {
        rng=1664525u*rng+1013904223u;
        w[i]=((int)(rng>>16)-32768)/2097152.0f;
    }
    for (int i=0;i<N+1;i++) ids[i]=19+(i*17)%90;
    double loss=0;
    int exact=0;
    Q3State *frozen=q3_state(&m,N);
    ids[N-4]++;
    if (!frozen || q3_prefix(frozen,ids,N-1,a.first,prefix) ||
        q3_forward(frozen,ids,1) || !q3_prefix(frozen,ids,N,a.first-1,prefix)) return 1;
    ids[N-4]--;
    if (q3_rewind(frozen,N-4) || q3_prefix(frozen,ids,N,a.first,prefix)) return 1;
    q3_free(frozen);
    if (q3_objective(&m,&a,ids,N+1,N-1,prefix,grad,&loss,&exact)) return 1;
    // Starting at embeddings uses every KV slot and forces tile replay.
    // The frozen-prefix path borrows spare KV slots for the same backward pass.
    static float replay[Count];
    double reference=0;
    int match=0;
    if (q3_objective(&m,&a,ids,N+1,N-1,NULL,replay,&reference,&match) ||
        reference!=loss || match!=exact || memcmp(grad,replay,sizeof(grad))) {
        fprintf(stderr,"Saved and replayed training blocks differ\n");
        return 1;
    }
    printf("Two-block loss %.8f\n",loss);
    fflush(stdout);
    int q=Rank*Q3_D;
    int failed=inference(&m,loss);
    for (int i=0;i<Layers;i++) {
        int base=i*PerLayer;
        failed|=compare(&m,base+i*q,q);
        failed|=compare(&m,base+(3-i)*q,i ? q : Rank*Q3_KV);
    }
    q3_close(&m);
    return failed;
}
