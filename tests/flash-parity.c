// Run the same GLM layers through the CPU and CUDA schedules. This test
// alone fences at layer boundaries to compare intermediate state.
#include "../src/kernels/cuda.c"
#include "../src/models/qwen4.h"

typedef struct {
    float x[2048],prob[4];
    int ids[4];
} Block;
static Block ref[47];
static float max_error,max_prob;
static int swapped;

static float relative(const float *a,const float *b,int n) {
    double sum=0,square=0;
    for (int i=0;i<n;i++) {
        double d=(double)a[i]-b[i];
        sum+=d*d;
        square+=(double)a[i]*a[i];
    }
    return sqrt(sum/(square+1e-20));
}

int flash_observe(FlashState *s,int l) {
    Block *r=ref+l;
    FlashWork *w=s->w;
    if (!s->gpu) {
        memcpy(r->x,w->x,sizeof(r->x));
        if (l) {
            memcpy(r->prob,w->prob,sizeof(r->prob));
            memcpy(r->ids,w->ids,sizeof(r->ids));
        }
        return 0;
    }
    Block g;
    if (fg_finish(s,NULL) || fg_drain(s) ||
        s->gpu->read(g.x,(FAddr)w->x,sizeof(g.x))) return 1;
    float err=relative(r->x,g.x,2048);
    if (!(err<0.001f)) {
        fprintf(stderr,"Residual mismatch at layer %d (relative L2 %.6g)\n",l,err);
        return 1;
    }
    if (err>max_error) max_error=err;
    if (!l) return 0;
    if (s->gpu->read(g.prob,(FAddr)w->prob,sizeof(g.prob)) ||
        s->gpu->read(g.ids,(FAddr)w->ids,sizeof(g.ids))) return 1;
    for (int i=0;i<4;i++) {
        int j=0;
        while (j<4 && r->ids[j]!=g.ids[i]) j++;
        if (j==4) {
            fprintf(stderr,"Expert set mismatch at layer %d, ID %d\n",l,g.ids[i]);
            return 1;
        }
        swapped+=i!=j;
        float delta=fabs(g.prob[i]-r->prob[j]);
        if (!(delta<0.001f)) return 1;
        if (delta>max_prob) max_prob=delta;
    }
    return 0;
}

int main(int argc,char **argv) {
    Flash m;
    if (argc!=2 || flash_open(&m,argv[1])) return 1;
    int bad=1;
    FlashState cpu={0},gpu={0};
    float *scores=NULL;
    if (m.shape->family!=FLASH_GLM) goto done;
    cpu.model=gpu.model=&m;
    cpu.cap=gpu.cap=2;
    long bytes=sizeof(FlashWork)+flash_cache(m.shape,2);
    q_threads(8);
    cpu.w=calloc(1,bytes);
    scores=malloc(m.shape->vocab*sizeof(float));
    if (!cpu.w || !scores || fg_open(&gpu,bytes,NULL)) goto done;
    int prompt[]={154822,154824};
    for (int i=0;i<2;i++) {
        int a,b;
        size_t size=m.shape->vocab*sizeof(float);
        if (flash_step(&cpu,prompt[i],&a) || flash_step(&gpu,prompt[i],&b) ||
            gpu.gpu->read(scores,(FAddr)gpu.w->logits,size)) goto done;
        float logits=relative(cpu.w->logits,scores,m.shape->vocab);
        printf("position %d residual %.6g probability %.6g logits %.6g reordered %d argmax %d/%d\n",
               i,max_error,max_prob,logits,swapped,a,b);
        if (!(logits<0.001f) || a!=b) goto done;
        // Replay the same cache position through the sampling graph.
        // It must deliver exactly the logits used by the greedy graph.
        gpu.pos=i;
        gpu.sampling=1;
        if (flash_step(&gpu,prompt[i],&b) || memcmp(fg_scores(&gpu),scores,size)) goto done;
        gpu.sampling=0;
    }
    bad=0;
done:
    fg_close(&gpu);
    free(cpu.w);
    free(scores);
    flash_close(&m);
    return bad;
}
