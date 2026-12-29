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
    int pos,cap,depth,fused_layers;
    const int *positions;
    float *cache,*scores;
    float angles[Q3_TILE*Q3_HEAD],freq[Q3_HEAD/2];
    float x[Q3_TILE*Q3_D],h[Q3_TILE*Q3_D],q[Q3_TILE*(Q3_D+2*Q3_KV)],a[Q3_TILE*Q3_D];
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
    s->positions=NULL;
    memset(&s->lora,0,sizeof(s->lora));
    s->cap=capacity;
    s->fused_layers=Q3_LAYERS;
    s->pos=0;
    s->depth=Q3_LAYERS;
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
        if (q) cf_lora_project(x+i*Q3_D,w,z,q+i*Q3_D,Q3_D,Q3_D,rank,l->scale);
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
        // Index eight independent pairs so CFabric can schedule their
        // loads together without a loop-carried source increment.
        const unsigned char *v=src;
        float *d=row+j;
        for (int k=0;k<8;k++) {
            d[2*k]=table[v[k]&15];
            d[2*k+1]=table[v[k]>>4];
        }
        src+=8;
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
    // Strides of 4096 or 12288 floats map all tokens onto very few
    // cache sets. Pack this lane's 32 KiB of gradients once per stripe.
    enum { slice=256 };
    float row[4*slice],local[slice*Q3_TILE];
    for (int col=first;col<first+width;col+=slice) {
        int span=first+width-col;
        if (span>slice) span=slice;
        for (int r=0;r<p->n;r++) memcpy(local+r*slice,p->y+r*cols+col,span*sizeof(float));
        for (int i=0;i<rows;) {
            int take=rows-i>=4 ? 4 : 1;
            for (int k=0;k<take;k++) {
                float *dst=row+k*slice;
                if (p->head) {
                    const unsigned short *src=p->head+(i+k)*cols+col;
                    for (int j=0;j<span;j++) dst[j]=__builtin_cfabric_bf16(src[j]);
                } else if (unpack(p,i+k,col,span,dst)) { p->bad[lane]=1; return; }
            }
            for (int r=0;r<p->n;r++) {
                const float *a=p->x+r*rows+i;
                if (take==4) cf_q3_axpy4(local+r*slice,row,row+slice,row+2*slice,row+3*slice,a,span);
                else cf_q3_axpy(local+r*slice,row,*a,span);
            }
            i+=take;
        }
        for (int r=0;r<p->n;r++) memcpy(p->y+r*cols+col,local+r*slice,span*sizeof(float));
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
    if (m->linear) return m->linear(LINEAR_BF16,m->head,NULL,1,Q3_VOCAB,Q3_D,hidden,logits,n);
    Job p={NULL,m->head,hidden,logits,n};
    q_parallel(head_rows,&p);
    for (int i=0;i<16;i++) if (p.bad[i]) return 1;
    return 0;
}

typedef struct {
    Q3State *s;
    float *keys,*values;
    int n,first,pos;
} Attention;

static void attention(void *arg,int lane,int lanes) {
    Attention *a=arg;
    Q3State *s=a->s;
    for (int i=lane;i<a->n*32;i+=lanes) {
        int offset=(i%32)/4*Q3_HEAD;
        int row=a->first*Q3_D+i*Q3_HEAD;
        cf_q3_attend(s->q+row,a->keys+offset,a->values+offset,
                     s->scores+lane*s->cap,s->a+row,a->pos+i/32+1);
    }
}

static void norm(const float *x,const unsigned short *w,float *out,int n) {
    for (int i=0;i<n;i++) cf_q3_rms(x+i*Q3_D,w,out+i*Q3_D,Q3_D);
}

typedef struct {
    Q3State *s;
    const Q3Block *b;
    float *q,*k;
    int n;
} Rotation;

// Split on whole heads. Both halves of a rotary pair belong to one
// lane and use the angles for that row, including packed sequences.
static void rotate_heads(void *arg,int lane,int lanes) {
    Rotation *r=arg;
    for (int group=0;group<2;group++) {
        float *x=group ? r->k : r->q;
        if (!x) continue;
        int heads=group ? 8 : 32,total=heads*r->n;
        const unsigned short *w=group ? r->b->knorm : r->b->qnorm;
        for (int i=total*lane/lanes;i<total*(lane+1)/lanes;i++) {
            float *row=x+i*Q3_HEAD;
            cf_q3_rms(row,w,row,Q3_HEAD);
            cf_q3_rope(row,r->s->angles+(i/heads)*Q3_HEAD);
        }
    }
}

static void rotate(Q3State *s,const Q3Block *b,float *q,float *k,int n) {
    Rotation r={s,b,q,k,n};
    if (n*((q ? 32 : 0)+(k ? 8 : 0))>=256) q_parallel(rotate_heads,&r);
    else rotate_heads(&r,0,1);
}

static int q3_project(Q3State *s,const Q3Linear *w,const float *x,float *out,int n) {
    if (!s->model->linear) return project(w,x,out,n);
    return s->model->linear(LINEAR_NVFP4,w->packed,w->scales,w->factor,w->rows,w->cols,x,out,n);
}

static LinearWeight q3_weight_view(const Q3Linear *w) {
    return (LinearWeight){LINEAR_NVFP4,w->packed,w->scales,w->factor};
}

// In the final block a fully masked prompt tile feeds later predictions
// only through its keys and values. Keep their original position and
// arithmetic, including the value adapter. No query or FFN result is read.
static int final_prefix(Q3State *s,int n) {
    int index=Q3_LAYERS-1;
    const Q3Block *b=s->model->layers+index;
    long span=(long)s->cap*Q3_KV;
    float *k=s->cache+2*index*span+s->pos*Q3_KV;
    norm(s->x,b->input,s->h,n);
    if (q3_project(s,&b->k,s->h,k,n) || q3_project(s,&b->v,s->h,k+span,n)) return 1;
    adapters(s,index,s->h,NULL,k+span,n);
    rotate(s,b,NULL,k,n);
    return 0;
}

typedef struct {
    Q3State *s;
    const float *dy;
    int n;
} Activation;

static void activate_rows(void *ctx,int lane,int lanes) {
    Activation *a=ctx;
    int first=a->n*lane/lanes,last=a->n*(lane+1)/lanes;
    if (first==last) return;
    int off=first*Q3_FF,width=(last-first)*Q3_FF;
    float *gate=a->s->gate+off,*up=a->s->up+off;
    if (a->dy) cf_q3_swiglu_grad(gate,up,a->dy+off,width);
    else cf_swiglu(gate,up,width);
}

static void activate(Q3State *s,const float *dy,int n) {
    Activation a={s,dy,n};
    if (n>=4) q_parallel(activate_rows,&a);
    else activate_rows(&a,0,1);
}

// Backward needs the raw heads, the residual before the FFN and both
// inputs to SwiGLU. A replay writes only the raw heads to scratch.
typedef struct {
    float *q,*k,*residual,*gate,*up;
} BlockRows;

static int block(Q3State *s,int index,int n,BlockRows *rows) {
    const Q3Block *b=s->model->layers+index;
    long span=(long)s->cap*Q3_KV;
    float *keys=s->cache+2*index*span;
    float *k=keys+s->pos*Q3_KV;
    norm(s->x,b->input,s->h,n);
    int joined=0;
    if (s->model->qkv) {
        LinearWeight weights[]={q3_weight_view(&b->q),q3_weight_view(&b->k),q3_weight_view(&b->v)};
        joined=s->model->qkv(weights,Q3_D,Q3_KV,n,s->h,s->q);
        if (joined<0) return 1;
    }
    if (joined) {
        memcpy(k,s->q+n*Q3_D,n*Q3_KV*sizeof(float));
        memcpy(k+span,s->q+n*(Q3_D+Q3_KV),n*Q3_KV*sizeof(float));
    } else if (q3_project(s,&b->q,s->h,s->q,n) || q3_project(s,&b->k,s->h,k,n) ||
               q3_project(s,&b->v,s->h,k+span,n)) return 1;
    adapters(s,index,s->h,s->q,k+span,n);
    if (rows) {
        memcpy(rows->q,s->q,n*Q3_D*sizeof(float));
        memcpy(rows->k,k,n*Q3_KV*sizeof(float));
    }
    rotate(s,b,s->q,k,n);
    // Projections and the FFN share one weight pass. Attention visits
    // each causal segment separately, in order. A rewind moves its new
    // KV rows to the left only, so later inputs remain intact.
    int fuse=index<s->fused_layers && !rows;
    for (int first=0;first<n;) {
        int pos=s->pos,count=n;
        if (s->positions) {
            pos=s->positions[first];
            count=1;
            while (first+count<n && s->positions[first+count]==pos+count) count++;
            size_t bytes=count*Q3_KV*sizeof(float);
            memmove(keys+pos*Q3_KV,k+first*Q3_KV,bytes);
            memmove(keys+span+pos*Q3_KV,k+span+first*Q3_KV,bytes);
        }
        int handled=s->model->attend && fuse ?
            s->model->attend(index,pos,count,s->q+first*Q3_D,keys,keys+span,s->a+first*Q3_D,NULL,0) : 0;
        if (handled<0) return 1;
        if (!handled) {
            Attention a={s,keys,keys+span,count,first,pos};
            q_parallel(attention,&a);
        }
        first+=count;
    }
    if (q3_project(s,&b->o,s->a,s->h,n)) return 1;
    for (int j=0;j<n*Q3_D;j++) s->x[j]+=s->h[j];
    int fused=0;
    if (s->model->ffn && fuse) {
        LinearWeight weights[]={q3_weight_view(&b->gate),q3_weight_view(&b->up),q3_weight_view(&b->down)};
        fused=s->model->ffn(weights,Q3_D,Q3_FF,n,s->x,b->post,1,1e-6f,0,s->h);
        if (fused<0) return 1;
    }
    if (!fused) {
        norm(s->x,b->post,s->h,n);
        if (q3_project(s,&b->gate,s->h,s->gate,n) || q3_project(s,&b->up,s->h,s->up,n)) return 1;
        if (rows) {
            if (!rows->residual) return 0;
            memcpy(rows->residual,s->x,n*Q3_D*sizeof(float));
            memcpy(rows->gate,s->gate,n*Q3_FF*sizeof(float));
            memcpy(rows->up,s->up,n*Q3_FF*sizeof(float));
        }
        activate(s,NULL,n);
        if (q3_project(s,&b->down,s->gate,s->h,n)) return 1;
    }
    for (int j=0;j<n*Q3_D;j++) s->x[j]+=s->h[j];
    return 0;
}

static int layer(Q3State *s,int index,int n) {
    return block(s,index,n,NULL);
}

static void angles(Q3State *s,int n) {
    for (int i=0;i<n;i++) {
        float *a=s->angles+i*Q3_HEAD;
        int position=s->positions ? s->positions[i] : s->pos+i;
        for (int j=0;j<64;j++) {
            float phase=position*s->freq[j];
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
    if (!s || !ids || n<1 || n>Q3_TILE || n>s->cap-s->pos ||
        (s->pos && s->depth!=Q3_LAYERS) || embed(s,ids,n)) return NULL;
    s->depth=Q3_LAYERS;
    for (int i=0;i<Q3_LAYERS;i++) if (layer(s,i,n)) return NULL;
    norm(s->x,s->model->norm,s->h,n);
    for (int i=0;i<n*Q3_D;i++) if (!isfinite(s->h[i])) return NULL;
    s->pos+=n;
    return s->h;
}

const float *q3_forward_packed(Q3State *s,const int *ids,const int *positions,int n) {
    if (!s || !ids || !positions || n<1 || n>Q3_TILE || positions[0]<0 ||
        positions[0]>s->pos || n>s->cap-positions[0]) return NULL;
    int rewinds=0;
    for (int i=1;i<n;i++) {
        if (positions[i]<0 || positions[i]>positions[i-1]+1) return NULL;
        if (positions[i]!=positions[i-1]+1) rewinds++;
    }
    s->pos=positions[0];
    if (rewinds) s->positions=positions;
    const float *out=q3_forward(s,ids,n);
    s->positions=NULL;
    if (out) s->pos=positions[n-1]+1;
    return out;
}

// Always checkpoint the residual entering every trainable layer.
typedef struct {
    float *inputs,*dx,*dk,*dv;
    int kept;
    float raw_q[Q3_TILE*Q3_D],raw_k[Q3_TILE*Q3_KV];
    float dq[Q3_TILE*Q3_D],ff[Q3_TILE*Q3_FF];
} Tape;

// With a frozen prefix, layers [0,first) never touch this state's KV
// memory. Borrow at most 64 MiB of it for whole tiles. Forward and
// reverse use the same positions, even on a short final tile.
enum { SavedWidth=2*Q3_D+Q3_KV+2*Q3_FF };
static int saved_rows(Q3State *s,Tape *t,int layer,int n,BlockRows *rows) {
    if (!t || !t->kept) return 0;
    int pos=(layer-s->lora.first)*s->cap+s->pos;
    if (pos+n>t->kept) return 0;
    rows->q=s->cache+pos*SavedWidth;
    rows->k=rows->q+n*Q3_D;
    rows->residual=rows->k+n*Q3_KV;
    rows->gate=rows->residual+n*Q3_D;
    rows->up=rows->gate+n*Q3_FF;
    return 1;
}

typedef struct {
    Q3State *s;
    Tape *t;
    float *k,*v;
    int n;
} Reverse;

static void attention_back(void *ctx,int lane,int lanes) {
    Reverse *r=ctx;
    Q3State *s=r->s;
    Tape *t=r->t;
    for (int h=lane;h<8;h+=lanes) {
        int kv=h*Q3_HEAD;
        float *p=s->scores+2*lane*s->cap;
        for (int i=r->n-1;i>=0;i--) {
            for (int j=0;j<4;j++) {
                int q=i*Q3_D+(4*h+j)*Q3_HEAD;
                cf_q3_attend_grad(s->q+q,r->k+kv,r->v+kv,s->a+q,t->dq+q,
                                  t->dk+kv,t->dv+kv,p,p+s->cap,s->pos+i+1);
            }
        }
    }
}

static void unrotate(const Q3State *s,const float *x,const unsigned short *w,float *dx,int heads,int n) {
    for (int i=0;i<n*heads;i++) {
        float *row=dx+i*Q3_HEAD;
        cf_q3_rope_grad(row,s->angles+(i/heads)*Q3_HEAD);
        cf_q3_rms_grad(x+i*Q3_HEAD,w,row,row,Q3_HEAD);
    }
}

static void residual(const float *x,const unsigned short *w,float *dy,float *dx,int n) {
    for (int i=0;i<n;i++) {
        float *row=dy+i*Q3_D;
        cf_q3_rms_grad(x+i*Q3_D,w,row,row,Q3_D);
        cf_q3_axpy(dx+i*Q3_D,row,1,Q3_D);
    }
}

static int pullback(Q3State *s,const Q3Linear *w,const unsigned short *head,
                    const float *dy,float *dx,int n) {
    if (s->model->grad) {
        LinearWeight matrix={LINEAR_BF16,head,NULL,1};
        if (w) matrix=q3_weight_view(w);
        int handled=s->model->grad(&matrix,w ? w->rows : Q3_VOCAB,w ? w->cols : Q3_D,dy,dx,n);
        if (handled) return handled<0;
    }
    return transpose(w,head,dy,dx,n);
}

// For a tile at [pos,pos+n), all later queries have already added their
// contributions to dk,dv. Earlier queries cannot see these positions.
static int reverse_queries(Q3State *s,Tape *t,int index,int n,const float *input,BlockRows *rows) {
    const Q3Block *b=s->model->layers+index;
    long span=(long)s->cap*Q3_KV;
    float *k=s->cache+2*index*span;
    float *dx=t->dx+s->pos*Q3_D;
    angles(s,n);
    if (saved_rows(s,t,index,n,rows)) {
        memcpy(s->q,rows->q,n*Q3_D*sizeof(float));
        rotate(s,b,s->q,NULL,n);
        memcpy(s->x,rows->residual,n*Q3_D*sizeof(float));
        memcpy(s->gate,rows->gate,n*Q3_FF*sizeof(float));
        memcpy(s->up,rows->up,n*Q3_FF*sizeof(float));
    } else {
        memcpy(s->x,input,n*Q3_D*sizeof(float));
        if (block(s,index,n,rows)) return 1;
    }

    // dx is the residual skip and also the gradient at the down projection.
    memset(t->ff,0,n*Q3_FF*sizeof(float));
    if (pullback(s,&b->down,NULL,dx,t->ff,n)) return 1;
    activate(s,t->ff,n);
    memset(s->h,0,n*Q3_D*sizeof(float));
    if (pullback(s,&b->gate,NULL,s->gate,s->h,n) || pullback(s,&b->up,NULL,s->up,s->h,n)) return 1;
    residual(s->x,b->post,s->h,dx,n);

    memset(s->a,0,n*Q3_D*sizeof(float));
    if (pullback(s,&b->o,NULL,dx,s->a,n)) return 1;
    Reverse job={s,t,k,k+span,n};
    q_parallel(attention_back,&job);
    unrotate(s,rows->q,b->qnorm,t->dq,32,n);
    return 0;
}

static int reverse_tile(Q3State *s,Tape *t,int index,int n,const float *input,float *dw,
                        int keys_only) {
    const Q3Block *b=s->model->layers+index;
    const Q3Lora *l=&s->lora;
    float *dx=t->dx+s->pos*Q3_D;
    float *dk=t->dk+s->pos*Q3_KV,*dv=t->dv+s->pos*Q3_KV;
    BlockRows rows={t->raw_q,t->raw_k};
    if (!keys_only && reverse_queries(s,t,index,n,input,&rows)) return 1;
    norm(input,b->input,s->x,n);
    // Later queries have already added their contributions to dk and
    // dv. Reconstruct the raw key only when propagating to another layer.
    if (index>l->first) {
        if (keys_only) {
            angles(s,n);
            if (q3_project(s,&b->k,s->x,t->raw_k,n)) return 1;
        }
        unrotate(s,rows.k,b->knorm,dk,8,n);
    }
    memset(s->h,0,n*Q3_D*sizeof(float));
    int rank=l->rank;
    const float *w=l->weights+(index-l->first)*Q3_PAIR*rank;
    for (int i=0;i<n;i++) {
        const float *x=s->x+i*Q3_D;
        float *dh=s->h+i*Q3_D;
        if (!keys_only)
            cf_lora_pullback(x,w,t->dq+i*Q3_D,dw,dh,Q3_D,Q3_D,rank,l->scale);
        cf_lora_pullback(x,w+2*Q3_D*rank,dv+i*Q3_KV,dw+2*Q3_D*rank,dh,Q3_KV,Q3_D,rank,l->scale);
    }
    if (index>l->first) {
        if ((!keys_only && pullback(s,&b->q,NULL,t->dq,s->h,n)) ||
            pullback(s,&b->k,NULL,dk,s->h,n) ||
            pullback(s,&b->v,NULL,dv,s->h,n)) return 1;
        residual(input,b->input,s->h,dx,n);
    }
    return 0;
}

static int backward(Q3State *s,Tape *t,int length,int start,float *grad) {
    int first=s->lora.first;
    for (int layer=Q3_LAYERS-1;layer>=first;layer--) {
        memset(t->dk,0,sizeof(float)*length*Q3_KV);
        memset(t->dv,0,sizeof(float)*length*Q3_KV);
        float *dw=grad+(layer-first)*Q3_PAIR*s->lora.rank;
        const float *input=t->inputs+(long)(layer-first)*length*Q3_D;
        for (int end=length;end>0;end=s->pos) {
            s->pos=(end-1)/Q3_TILE*Q3_TILE;
            int keys_only=layer==Q3_LAYERS-1 && end<start;
            if (reverse_tile(s,t,layer,end-s->pos,input+s->pos*Q3_D,dw,keys_only)) return 1;
        }
    }
    return 0;
}

int q3_prefix(Q3State *s,const int *ids,int length,int first,float *out) {
    if (!s || !ids || !out || first<0 || first>=Q3_LAYERS || length<1 ||
        length>s->cap || length<s->pos || s->lora.weights || (s->pos && s->depth!=first)) return 1;
    s->depth=first;
    int bad=0;
    while (!bad && s->pos<length) {
        int n=length-s->pos;
        if (n>Q3_TILE) n=Q3_TILE;
        bad=embed(s,ids+s->pos,n);
        for (int j=0;!bad && j<first;j++) bad=layer(s,j,n);
        if (!bad) memcpy(out+s->pos*Q3_D,s->x,n*Q3_D*sizeof(float));
        s->pos+=n;
    }
    return bad;
}

typedef struct {
    float *logits;
    const int *labels;
    int n,check;
    double loss[Q3_TILE];
    int match[Q3_TILE];
} Targets;

// Each vocabulary row has its own softmax. Only the final scalar sum
// crosses lanes and it must follow the original token order.
static void score_targets(void *arg,int lane,int lanes) {
    Targets *t=arg;
    for (int i=lane;i<t->n;i+=lanes) {
        float *row=t->logits+i*Q3_VOCAB;
        int label=t->labels[i];
        if (t->check) {
            int best=0;
            for (int j=1;j<Q3_VOCAB;j++) if (row[j]>row[best]) best=j;
            t->match[i]=best==label;
        }
        t->loss[i]=cross_entropy(row,Q3_VOCAB,label);
    }
}

static int objective_tile(Q3State *s,const int *ids,int length,int start,const float *prefix,
                          Tape *t,int first,float *logits,double *loss,int *exact) {
    int pos=s->pos,n=length-pos;
    if (n>Q3_TILE) n=Q3_TILE;
    if (prefix) {
        angles(s,n);
        memcpy(s->x,prefix+pos*Q3_D,n*Q3_D*sizeof(float));
    } else if (embed(s,ids+pos,n)) return 1;
    for (int j=prefix ? first : 0;j<Q3_LAYERS;j++) {
        if (t && j>=first) {
            float *saved=t->inputs+((long)(j-first)*length+pos)*Q3_D;
            memcpy(saved,s->x,n*Q3_D*sizeof(float));
        }
        if (j==Q3_LAYERS-1 && pos+n<start) {
            if (final_prefix(s,n)) return 1;
        } else {
            BlockRows rows;
            if (block(s,j,n,saved_rows(s,t,j,n,&rows) ? &rows : NULL)) return 1;
        }
    }
    s->pos+=n;
    int skip=start>pos+1 ? start-pos-1 : 0;
    if (skip>=n) return 0;
    pos+=skip;
    n-=skip;
    const float *x=s->x+skip*Q3_D;
    norm(x,s->model->norm,s->h,n);
    if (q3_head(s->model,s->h,logits,n)) return 1;
    Targets targets={logits,ids+pos+1,n,*exact};
    if (n>1) q_parallel(score_targets,&targets);
    else score_targets(&targets,0,1);
    for (int i=0;i<n;i++) {
        if (*exact && !targets.match[i]) *exact=0;
        *loss+=targets.loss[i];
    }
    if (!isfinite(*loss)) return 1;
    if (t) {
        float *dx=t->dx+pos*Q3_D;
        if (pullback(s,NULL,s->model->head,logits,dx,n)) return 1;
        for (int i=0;i<n;i++)
            cf_q3_rms_grad(x+i*Q3_D,s->model->norm,dx+i*Q3_D,dx+i*Q3_D,Q3_D);
    }
    return 0;
}

int q3_objective(const Q3Model *m,const Q3Lora *lora,const int *ids,int count,int start,
                 const float *prefix,float *grad,double *loss,int *exact) {
    if (!m || !ids || !lora || !loss || !exact || start<1 || start>=count || count>Q3_CONTEXT ||
        lora->first<0 || lora->first>=Q3_LAYERS || (grad && !lora->weights)) return 1;
    for (int i=0;i<count;i++) if (ids[i]<0 || ids[i]>=Q3_VOCAB) return 1;
    int length=count-1,first=lora->first;
    Q3State *s=q3_state(m,length);
    float *logits=malloc(sizeof(float)*Q3_TILE*Q3_VOCAB);
    Tape *t=NULL;
    int bad=1;
    if (!s || !logits || (lora->weights && q3_attach(s,lora))) goto done;
    // Backward recomputes softmax probabilities and any uncached tiles.
    // In adapted blocks use the same host attention and activation
    // arithmetic on both passes, retaining device matrix projections.
    s->fused_layers=first;
    if (grad) {
        t=calloc(1,sizeof(Tape));
        if (!t) goto done;
        if (prefix) {
            int room=(long)first*2*Q3_KV*length/SavedWidth;
            int limit=64*1024*1024/(sizeof(float)*SavedWidth);
            t->kept=room<limit ? room : limit;
        }
        t->inputs=malloc(sizeof(float)*(Q3_LAYERS-first)*length*Q3_D);
        t->dx=calloc(length*Q3_D,sizeof(float));
        t->dk=malloc(sizeof(float)*length*Q3_KV);
        t->dv=malloc(sizeof(float)*length*Q3_KV);
        if (!t->inputs || !t->dx || !t->dk || !t->dv) goto done;
    }
    *loss=0;
    *exact=1;
    while (s->pos<length)
        if (objective_tile(s,ids,length,start,prefix,t,first,logits,loss,exact)) goto done;
    if (grad && backward(s,t,length,start,grad)) goto done;
    bad=0;
done:
    if (t) {
        free(t->inputs);
        free(t->dx);
        free(t->dk);
        free(t->dv);
        free(t);
    }
    free(logits);
    q3_free(s);
    return bad;
}
