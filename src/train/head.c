// Shared CPU optimizer for frozen features from different decoders.
// Keep the vocabulary and hidden dimensions independent of the tokenizer.
#include "head.h"
#include "lora.h"
#include "../models/qwen4.h"
#include <string.h>

static inline HeadId hash_byte(HeadId h,unsigned char byte) {
    return (h^byte)*1099511628211ULL;
}

HeadId head_hash(HeadId h,const void *ptr,size_t bytes) {
    const unsigned char *p=ptr;
    for (size_t i=0;i<bytes;i++) h=hash_byte(h,p[i]);
    return h;
}

// Keep the same 16 boundaries per file on any number of lanes. Interleave
// two independent byte streams where possible. Existing Qwen3 checkpoints
// combine these partial sums in shard order before reading the tokenizer.
typedef struct {
    const unsigned char *data;
    long size;
    HeadId sums[16];
} Shard;

static void digest(void *ctx,int lane,int lanes) {
    Shard *s=ctx;
    for (int i=lane;i<16;i+=lanes) {
        long lo=s->size*i/16,hi=s->size*(i+1)/16;
        if (i+lanes<16) {
            long next=s->size*(i+lanes)/16,end=s->size*(i+lanes+1)/16;
            long n=s->size/16;
            HeadId a=HEAD_SEED,b=HEAD_SEED;
            for (long j=0;j<n;j++) {
                a=hash_byte(a,s->data[lo+j]);
                b=hash_byte(b,s->data[next+j]);
            }
            s->sums[i]=head_hash(a,s->data+lo+n,hi-lo-n);
            i+=lanes;
            s->sums[i]=head_hash(b,s->data+next+n,end-next-n);
        } else s->sums[i]=head_hash(HEAD_SEED,s->data+lo,hi-lo);
    }
}

HeadId head_shard(HeadId h,const unsigned char *data,long size) {
    Shard shard={data,size};
    q_parallel(digest,&shard);
    return head_hash(h,shard.sums,sizeof(shard.sums));
}

typedef struct {
    HeadBatch *b;
    float z[HEAD_BATCH*HEAD_RANK],dz[HEAD_BATCH*HEAD_RANK];
    float scale,corr1,corr2;
    int measure,train;
} HeadPass;

void head_init(float *weights,int cols) {
    unsigned rng=42;
    for (int i=0;i<cols*HEAD_RANK;i++) {
        rng=rng*1664525u+1013904223u;
        weights[i]=((int)(rng>>16)-32768)/2097152.0f;
    }
}

// One lane per example. Only the scratch copy becomes a logit gradient.
static void score_rows(void *arg,int lane,int lanes) {
    HeadPass *job=arg;
    HeadBatch *b=job->b;
    int rows=b->rows,cols=b->cols;
    for (int i=lane;i<b->n;i+=lanes) {
        float *y=b->scores+i*rows;
        if (b->frozen) memcpy(y,b->frozen+i*rows,sizeof(float)*rows);
        cf_lora_add(b->hidden+i*cols,b->weights,job->z+i*HEAD_RANK,y,rows,cols,HEAD_RANK);
        if (job->measure) {
            int best=0;
            for (int k=1;k<rows;k++) if (y[k]>y[best]) best=k;
            b->match[i]=best==b->labels[i];
        }
        b->loss[i]=cross_entropy(y,rows,b->labels[i]);
        if (job->train) cf_lora_dz8(b->weights+HEAD_RANK*cols,y,job->dz+i*HEAD_RANK,rows);
    }
}

// Lanes own disjoint columns of A and rows of B. Each parameter sees
// the same sequence of examples for every worker count.
static void gradient(void *arg,int lane,int lanes) {
    HeadPass *job=arg;
    HeadBatch *b=job->b;
    int row=b->rows*lane/lanes,col=b->cols*lane/lanes;
    int height=b->rows*(lane+1)/lanes-row,width=b->cols*(lane+1)/lanes-col;
    cf_lora_batch8(b->hidden+col,job->z,b->scores+row,job->dz,
                   b->grad+col,b->grad+(b->cols+row)*HEAD_RANK,b->rows,b->cols,b->n,height,width);
}

static void adam_slice(void *arg,int lane,int lanes) {
    HeadPass *job=arg;
    HeadBatch *b=job->b;
    int params=(b->rows+b->cols)*HEAD_RANK;
    int start=params*lane/lanes,n=params*(lane+1)/lanes-start;
    cf_adamw(b->weights+start,b->m+start,b->v+start,b->grad+start,n,job->scale,0.001f,
             job->corr1,job->corr2,0.01f);
    memset(b->grad+start,0,sizeof(float)*n);
}

int head_batch(HeadBatch *b,unsigned long long step,int measure) {
    if (b->n<1 || b->n>HEAD_BATCH || b->rows<1 || b->cols<1) return 1;
    for (int i=0;i<b->n;i++) if (b->labels[i]<0 || b->labels[i]>=b->rows) return 1;
    HeadPass job;
    job.b=b;
    job.train=step!=0;
    job.measure=measure;
    if (b->n==1) score_rows(&job,0,1);
    else q_parallel(score_rows,&job);
    for (int i=0;i<b->n;i++) if (!isfinite(b->loss[i])) return 1;
    if (!step) return 0;
    q_parallel(gradient,&job);
    int params=(b->rows+b->cols)*HEAD_RANK;
    double sum=0;
    for (int i=0;i<params;i++) sum+=(double)b->grad[i]*b->grad[i];
    if (!isfinite(sum)) return 1;
    double norm=sqrt(sum);
    job.scale=1.0/(norm>b->n ? norm : b->n);
    job.corr1=1.0/(1-pow(0.9,step));
    job.corr2=1.0/(1-pow(0.999,step));
    q_parallel(adam_slice,&job);
    return 0;
}
