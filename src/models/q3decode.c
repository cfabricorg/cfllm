// Qwen3-8B CPU reference. Model views are immutable. Each sequence owns
// its KV prefix, rotation table, attention scores and bounded tile scratch.
#include "qwen3.h"
#include "q3ops.h"
#include "../train/lora.h"
#include "qwen4.h"
#include "../kernels/qwen4.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

extern float cf_dot(const float *,const float *,int);

struct Q3State {
    const Q3Model *model;
    Q3Lora lora;
    int pos,cap;
    float *cache,*scores;
    float angles[Q3_TILE*Q3_HEAD],freq[Q3_HEAD/2];
    float x[Q3_TILE*Q3_D],h[Q3_TILE*Q3_D],q[Q3_TILE*Q3_D],a[Q3_TILE*Q3_D];
    float gate[Q3_TILE*Q3_FF],up[Q3_TILE*Q3_FF];
};

void q3_free(Q3State *s) {
    if (!s) return;
    free(s->cache);
    free(s->scores);
    free(s);
}

Q3State *q3_state(const Q3Model *m,int capacity) {
    if (!m || capacity<=0 || capacity>Q3_CONTEXT) return NULL;
    Q3State *s=malloc(sizeof(*s));
    if (!s) return NULL;
    s->model=m;
    memset(&s->lora,0,sizeof(s->lora));
    s->cap=capacity;
    s->pos=0;
    s->cache=malloc(sizeof(float)*capacity*Q3_KV*2*Q3_LAYERS);
    s->scores=malloc(sizeof(float)*capacity*16);
    if (!s->cache || !s->scores) { q3_free(s); return NULL; }
    for (int j=0;j<64;j++) s->freq[j]=pow(1000000.0,-j/64.0);
    return s;
}

int q3_rewind(Q3State *s,int length) {
    if (length<0 || length>s->pos) return 1;
    s->pos=length;
    return 0;
}

void q3_reset(Q3State *s) { s->pos=0; }

int q3_attach(Q3State *s,const Q3Lora *lora) {
    if (!s || s->pos) return 1;
    if (!lora) { memset(&s->lora,0,sizeof(s->lora)); return 0; }
    if (!lora->weights || lora->rank<1 || lora->rank>Q3_MAX_RANK ||
        lora->first<0 || lora->first>=Q3_LAYERS ||
        !isfinite(lora->scale) || lora->scale<=0) return 1;
    s->lora=*lora;
    return 0;
}

static void adapters(Q3State *s,int index,const float *x,float *q,float *v,int n) {
    const Q3Lora *l=&s->lora;
    if (!l->weights || index<l->first) return;
    int rank=l->rank;
    const float *w=l->weights+(index-l->first)*Q3_PAIR*rank;
    float z[Q3_MAX_RANK];
    for (int i=0;i<n;i++) {
        cf_lora_project(x+i*Q3_D,w,z,q+i*Q3_D,Q3_D,Q3_D,rank,l->scale);
        cf_lora_project(x+i*Q3_D,w+2*Q3_D*rank,z,v+i*Q3_KV,Q3_KV,Q3_D,rank,l->scale);
    }
}

typedef struct {
    const Q3Linear *w;
    const unsigned short *head;
    const float *x;
    float *y;
    int n,bad[16];
    float lookup[127*16];
} Job;

static void levels(Job *p) {
    const float fp4[]={0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6};
    for (int i=0;i<127;i++) {
        int e=i/8;
        float scale=p->w->factor*ldexp(i%8+(e ? 8 : 0),e ? e-10 : -9);
        for (int k=0;k<16;k++) p->lookup[16*i+k]=fp4[k]*scale;
    }
}

// NVFP4 low nibble precedes high, 16 values per scale. Both directions
// use exactly the same dequantization. The column slice is group aligned.
static int unpack(const Job *p,int i,int start,int width,float *row) {
    const Q3Linear *w=p->w;
    const unsigned char *src=w->packed+i*(w->cols/2)+start/2;
    const unsigned char *sc=w->scales+i*(w->cols/16)+start/16;
    for (int j=0;j<width;j+=16) {
        unsigned group=*sc++;
        if (group>126) return 1;
        const float *table=p->lookup+16*group;
        for (int k=0;k<16;k+=2) {
            unsigned v=*src++;
            row[j+k]=table[v&15];
            row[j+k+1]=table[v>>4];
        }
    }
    return 0;
}

static void packed_rows(void *arg,int lane,int lanes) {
    Job *p=arg;
    const Q3Linear *w=p->w;
    int cols=w->cols,rows=w->rows;
    float row[Q3_FF];
    for (int i=rows*lane/lanes;i<rows*(lane+1)/lanes;i++) {
        if (unpack(p,i,0,cols,row)) { p->bad[lane]=1; return; }
        for (int r=0;r<p->n;r++) p->y[r*rows+i]=cf_dot(p->x+r*cols,row,cols);
    }
}

static int project(const Q3Linear *w,const float *x,float *y,int n) {
    Job p={w,NULL,x,y,n};
    levels(&p);
    q_parallel(packed_rows,&p);
    for (int i=0;i<16;i++) if (p.bad[i]) return 1;
    return 0;
}

// dx += dy W. Lanes own columns of dx, so the sum over output rows
// preserves its order at every worker count. No transposed weight copy.
static void transpose_rows(void *arg,int lane,int lanes) {
    Job *p=arg;
    int cols=p->w ? p->w->cols : Q3_D;
    int rows=p->w ? p->w->rows : Q3_VOCAB;
    int first=(cols/16*lane/lanes)*16;
    int width=(cols/16*(lane+1)/lanes)*16-first;
    if (!width) return;
    float row[Q3_FF];
    for (int i=0;i<rows;i++) {
        if (p->head) {
            const unsigned short *src=p->head+i*cols+first;
            for (int j=0;j<width;j++) row[j]=__builtin_cfabric_bf16(src[j]);
        } else if (unpack(p,i,first,width,row)) { p->bad[lane]=1; return; }
        for (int r=0;r<p->n;r++) cf_q3_axpy(p->y+r*cols+first,row,p->x[r*rows+i],width);
    }
}

static int transpose(const Q3Linear *w,const unsigned short *head,const float *dy,float *dx,int n) {
    Job p={w,head,dy,dx,n};
    if (w) levels(&p);
    q_parallel(transpose_rows,&p);
    for (int i=0;i<16;i++) if (p.bad[i]) return 1;
    return 0;
}

static void head_rows(void *arg,int lane,int lanes) {
    Job *p=arg;
    for (int i=Q3_VOCAB*lane/lanes;i<Q3_VOCAB*(lane+1)/lanes;i++) {
        const unsigned short *w=p->head+i*Q3_D;
        for (int r=0;r<p->n;r++) {
            float y=cf_bf16_dot(p->x+r*Q3_D,w,Q3_D);
            if (!isfinite(y)) { p->bad[lane]=1; return; }
            p->y[r*Q3_VOCAB+i]=y;
        }
    }
}

int q3_head(const Q3Model *m,const float *hidden,float *logits,int n) {
    if (!m || !hidden || !logits || n<1 || n>Q3_TILE) return 1;
    Job p={NULL,m->head,hidden,logits,n};
    q_parallel(head_rows,&p);
    for (int i=0;i<16;i++) if (p.bad[i]) return 1;
    return 0;
}

typedef struct {
    Q3State *s;
    float *keys,*values;
    int n;
} Attention;

static void attention(void *arg,int lane,int lanes) {
    Attention *a=arg;
    Q3State *s=a->s;
    for (int i=lane;i<a->n*32;i+=lanes) {
        int offset=(i%32)/4*Q3_HEAD;
        cf_q3_attend(s->q+i*Q3_HEAD,a->keys+offset,a->values+offset,
                     s->scores+lane*s->cap,s->a+i*Q3_HEAD,s->pos+i/32+1);
    }
}

static void norm(const float *x,const unsigned short *w,float *out,int n) {
    for (int i=0;i<n;i++) cf_q3_rms(x+i*Q3_D,w,out+i*Q3_D,Q3_D);
}

static void rotate(Q3State *s,float *x,const unsigned short *w,int heads,int n) {
    for (int i=0;i<n*heads;i++) {
        float *row=x+i*Q3_HEAD;
        cf_q3_rms(row,w,row,Q3_HEAD);
        cf_q3_rope(row,s->angles+(i/heads)*Q3_HEAD);
    }
}

// Supply the two raw rows only while replaying a block in reverse.
static int block(Q3State *s,int index,int n,float *raw_q,float *raw_k) {
    const Q3Block *b=s->model->layers+index;
    long span=(long)s->cap*Q3_KV;
    float *keys=s->cache+2*index*span;
    float *k=keys+s->pos*Q3_KV;
    norm(s->x,b->input,s->h,n);
    if (project(&b->q,s->h,s->q,n) || project(&b->k,s->h,k,n) ||
        project(&b->v,s->h,k+span,n)) return 1;
    adapters(s,index,s->h,s->q,k+span,n);
    if (raw_q) {
        memcpy(raw_q,s->q,n*Q3_D*sizeof(float));
        memcpy(raw_k,k,n*Q3_KV*sizeof(float));
    }
    rotate(s,s->q,b->qnorm,32,n);
    rotate(s,k,b->knorm,8,n);
    Attention a={s,keys,keys+span,n};
    q_parallel(attention,&a);
    if (project(&b->o,s->a,s->h,n)) return 1;
    for (int j=0;j<n*Q3_D;j++) s->x[j]+=s->h[j];
    norm(s->x,b->post,s->h,n);
    if (project(&b->gate,s->h,s->gate,n) || project(&b->up,s->h,s->up,n)) return 1;
    if (raw_q) return 0;
    cf_swiglu(s->gate,s->up,n*Q3_FF);
    if (project(&b->down,s->gate,s->h,n)) return 1;
    for (int j=0;j<n*Q3_D;j++) s->x[j]+=s->h[j];
    return 0;
}

static int layer(Q3State *s,int index,int n) {
    return block(s,index,n,NULL,NULL);
}

static void angles(Q3State *s,int n) {
    for (int i=0;i<n;i++) {
        float *a=s->angles+i*Q3_HEAD;
        for (int j=0;j<64;j++) {
            float phase=(s->pos+i)*s->freq[j];
            a[j]=cos(phase);
            a[j+64]=sin(phase);
        }
    }
}

static int embed(Q3State *s,const int *ids,int n) {
    angles(s,n);
    for (int i=0;i<n;i++) {
        if (ids[i]<0 || ids[i]>=Q3_VOCAB) return 1;
        const unsigned short *word=s->model->embed+ids[i]*Q3_D;
        for (int j=0;j<Q3_D;j++) s->x[i*Q3_D+j]=__builtin_cfabric_bf16(word[j]);
    }
    return 0;
}

const float *q3_forward(Q3State *s,const int *ids,int n) {
    if (!s || !ids || n<1 || n>Q3_TILE || n>s->cap-s->pos || embed(s,ids,n)) return NULL;
    for (int i=0;i<Q3_LAYERS;i++) if (layer(s,i,n)) return NULL;
    norm(s->x,s->model->norm,s->h,n);
    for (int i=0;i<n*Q3_D;i++) if (!isfinite(s->h[i])) return NULL;
    s->pos+=n;
    return s->h;
}
