// CPU reference for one causal position. Matrix rows and heads are
// independent, the sequence of residual and cache updates is ordered.
#include "fdecode.h"
#include "qwen4.h"
#include "../kernels/dense.h"
#include "../kernels/ggml.h"
#include <math.h>
#include <string.h>

extern float cf_dot(const float *,const float *,int);

typedef struct {
    const FlashMatrix *m;
    const float *x;
    float *out;
    const int *ids;
    int n,step;
} Rows;

static void rows(void *arg,int lane,int lanes) {
    Rows *r=arg;
    const FlashMatrix *m=r->m;
    float row[27648];
    int count=m->rows*r->n;
    for (int i=count*lane/lanes;i<count*(lane+1)/lanes;i++) {
        int j=i/m->rows, slice=r->ids ? r->ids[j] : j;
        const unsigned char *src=m->data+((long)slice*m->rows+i%m->rows)*m->stride;
        const float *w=(const float *)src;
        if (m->type!=GG_F32) {
            gg_unpack(src,m->type,row,m->cols);
            w=row;
        }
        r->out[i]=cf_dot(w,r->x+j*r->step,m->cols);
    }
}

static void project(FlashState *s,const FlashMatrix *m,const float *x,float *out,int n,int step,int routed) {
    Rows r={m,x,out,routed ? s->w->ids : NULL,n,step};
    q_parallel(rows,&r);
}

static void norm(FlashState *s,const float *x,const FlashMatrix *m,float *y,int count,int stride) {
    for (int i=0;i<count;i++)
        cf_rms_row(x+i*stride,(const float *)m->data,y+i*stride,m->cols,s->model->shape->eps);
}

static void add(FlashState *s,float *x,const float *y,int n) {
    for (int i=0;i<n;i++) x[i]+=y[i];
}

static void activate(FlashState *s,float *gate,const float *up,int n) {
    for (int i=0;i<n;i++) gate[i]=gate[i]/(1+expf(-gate[i]))*up[i];
}

// Bias affects selection only. Visit IDs in order to break equal scores.
void flash_route(float *scores,const float *bias,int *ids,float *prob,int n,int count) {
    float high=scores[0];
    for (int j=1;j<n;j++) if (scores[j]>high) high=scores[j];
    for (int j=0;j<n;j++) scores[j]=bias ? 1/(1+expf(-scores[j])) : expf(scores[j]-high);
    float sum=0;
    for (int i=0;i<count;i++) {
        int best=-1;
        float top=0;
        for (int j=0;j<n;j++) {
            if (scores[j]<0) continue;
            float v=scores[j]+(bias ? bias[j] : 0);
            if (best<0 || v>top) { best=j; top=v; }
        }
        ids[i]=best;
        prob[i]=scores[best];
        scores[best]=-1;
        sum+=prob[i];
    }
    for (int i=0;i<count;i++) prob[i]=prob[i]/sum*(bias ? 1.8f : 1);
}

static void route(FlashState *s,const FlashLayer *b,int n) {
    FlashWork *w=s->w;
    flash_route(w->scores,(const float *)b->bias.data,w->ids,w->prob,b->router.rows,n);
}

static void combine(FlashState *s,int n,int width,int shared) {
    FlashWork *w=s->w;
    for (int j=0;j<width;j++) {
        float a=0;
        for (int i=0;i<n;i++) a+=w->prob[i]*w->experts[i*width+j];
        w->out[j]=a+(shared ? w->out[j] : 0);
    }
}

static void feed(FlashState *s,const FlashLayer *b) {
    FlashWork *w=s->w;
    if (b->down.data) {
        if (b->gate.data) {
            project(s,&b->gate,w->h,w->gate,1,0,0);
            project(s,&b->up,w->h,w->up,1,0,0);
            activate(s,w->gate,w->up,b->down.cols);
        } else {
            project(s,&b->up,w->h,w->gate,1,0,0);
            activate(s,w->gate,w->gate+b->down.cols,b->down.cols);
        }
        project(s,&b->down,w->gate,w->out,1,0,0);
    }
    if (!b->router.data) return;
    int count=b->bias.data ? 4 : 8;
    project(s,&b->router,w->h,w->scores,1,0,0);
    route(s,b,count);
    project(s,&b->eg,w->h,w->gate,count,0,1);
    project(s,&b->eu,w->h,w->up,count,0,1);
    activate(s,w->gate,w->up,b->eg.rows*count);
    project(s,&b->ed,w->gate,w->experts,count,b->ed.cols,1);
    combine(s,count,b->ed.rows,b->down.data!=NULL);
}

// Round a float to binary16, nearest with even ties, including subnormals.
static unsigned short narrow(float x) {
    union { float f; unsigned u; } v;
    v.f=x;
    unsigned sign=(v.u>>16)&32768,u=v.u&0x7fffffff;
    if (u>=0x47800000) return sign|(u>0x7f800000 ? 0x7e00 : 0x7c00);
    if (u<0x33000000) return sign;
    if (u<0x38800000) {
        unsigned shift=126-(u>>23),mant=(u&0x7fffff)|0x800000;
        return sign|((mant+((1u<<(shift-1))-1)+((mant>>shift)&1))>>shift);
    }
    return sign|((u-0x38000000+4095+((u>>13)&1))>>13);
}

static void rotate(FlashState *s,float *x,int count,int step,int adjacent) {
    int half=s->model->shape->rot/2;
    for (int h=0;h<count;h++,x+=step) {
        if (!adjacent) cf_rotate_halves(x,s->angle,half);
        else for (int i=0;i<half;i++) {
            float a=x[2*i],b=x[2*i+1],c=s->angle[i],d=s->angle[half+i];
            x[2*i]=c*a-d*b;
            x[2*i+1]=c*b+d*a;
        }
    }
}

typedef struct {
    const FlashShape *shape;
    FlashWork *w;
    const unsigned short *cache;
    int visible;
} Attend;

// GLM scores the normalized latent after absorbing K_B into Q. The
// non-rotary dot and rotary dot share one softmax. V_B follows the sum.
static void heads(void *arg,int lane,int lanes) {
    Attend *a=arg;
    const FlashShape *p=a->shape;
    FlashWork *w=a->w;
    int mla=p->family==FLASH_GLM,d=mla ? 512 : p->head;
    int stride=mla ? 576 : 2*p->kv*d;
    float scale=1/sqrtf(p->head);
    for (int h=lane;h<p->heads;h+=lanes) {
        int offset=mla ? 0 : h/(p->heads/p->kv)*d;
        float *q=mla ? w->tmp+h*d : w->q+h*d*(p->family==FLASH_HYBRID ? 2 : 1);
        float *y=w->a+h*d;
        float peak=-INFINITY,mass=0;
        memset(y,0,d*sizeof(float));
        for (int t=0;t<a->visible;t++) {
            const unsigned short *k=a->cache+(long)t*stride+offset;
            float key[576],v[256];
            gg_unpack((const unsigned char *)k,GG_F16,key,mla ? 576 : d);
            float z=cf_dot(q,key,d);
            if (mla) z+=cf_dot(w->q+h*256+192,key+512,64);
            else gg_unpack((const unsigned char *)(k+p->kv*d),GG_F16,v,d);
            z*=scale;
            float high=z>peak ? z : peak;
            float old=expf(peak-high),weight=expf(z-high);
            mass=mass*old+weight;
            peak=high;
            for (int j=0;j<d;j++) y[j]=y[j]*old+weight*(mla ? key[j] : v[j]);
        }
        for (int j=0;j<d;j++) {
            y[j]/=mass;
            if (p->family==FLASH_HYBRID) y[j]/=1+expf(-q[d+j]);
        }
    }
}

static void attend(FlashState *s,unsigned short *cache) {
    const FlashShape *p=s->model->shape;
    FlashWork *w=s->w;
    int mla=p->family==FLASH_GLM,k=mla ? 576 : p->kv*p->head;
    int stride=mla ? k : 2*k;
    for (int i=0;i<stride;i++) cache[(long)s->pos*stride+i]=narrow(i<k ? w->k[i] : w->v[i-k]);
    Attend a={p,w,cache,s->pos+1};
    q_parallel(heads,&a);
}

static void attention(FlashState *s,const FlashLayer *b,unsigned short *cache) {
    FlashWork *w=s->w;
    const FlashShape *p=s->model->shape;
    if (p->family==FLASH_GLM) {
        project(s,&b->qa,w->h,w->tmp,1,0,0);
        norm(s,w->tmp,&b->qn,w->tmp,1,0);
        project(s,&b->q,w->tmp,w->q,1,0,0);
        project(s,&b->ka,w->h,w->k,1,0,0);
        norm(s,w->k,&b->kn,w->k,1,0);
        rotate(s,w->q+192,20,256,1);
        rotate(s,w->k+512,1,0,1);
        project(s,&b->k,w->q,w->tmp,20,256,0);
        attend(s,cache);
        project(s,&b->v,w->a,w->heads,20,512,0);
        project(s,&b->o,w->heads,w->out,1,0,0);
    } else {
        int step=p->head*(p->family==FLASH_HYBRID ? 2 : 1);
        project(s,&b->q,w->h,w->q,1,0,0);
        project(s,&b->k,w->h,w->k,1,0,0);
        project(s,&b->v,w->h,w->v,1,0,0);
        if (b->qb.data) {
            add(s,w->q,(const float *)b->qb.data,b->qb.cols);
            add(s,w->k,(const float *)b->kb.data,b->kb.cols);
            add(s,w->v,(const float *)b->vb.data,b->vb.cols);
        }
        if (b->qn.data) {
            norm(s,w->q,&b->qn,w->q,p->heads,step);
            norm(s,w->k,&b->kn,w->k,p->kv,p->head);
        }
        rotate(s,w->q,p->heads,step,p->family==FLASH_REKA);
        rotate(s,w->k,p->kv,p->head,p->family==FLASH_REKA);
        attend(s,cache);
        project(s,&b->o,w->a,w->out,1,0,0);
    }
}

static int choose(FlashState *s,int *best) {
    float *scores=s->w->logits;
    *best=0;
    for (int i=0;i<s->model->shape->vocab;i++) {
        if (!isfinite(scores[i])) return 1;
        if (scores[i]>scores[*best]) *best=i;
    }
    return 0;
}

int flash_step(FlashState *s,int token,int *best) {
    const Flash *m=s->model;
    const FlashShape *p=m->shape;
    FlashWork *w=s->w;
    if (token<0 || token>=p->vocab || s->pos>=s->cap || p->family==FLASH_HYBRID) return 1;
    const unsigned char *embed=m->embed.data+(long)token*m->embed.stride;
    if (m->embed.type==GG_F32) memcpy(w->x,embed,4*p->width);
    else if (gg_unpack(embed,m->embed.type,w->x,p->width)) return 1;
    for (int i=0;i<p->rot/2;i++) {
        double a=s->pos*pow(p->base,-2.0*i/p->rot);
        s->angle[i]=cos(a); s->angle[i+p->rot/2]=sin(a);
    }
    unsigned short *cache=w->cache;
    for (int l=0;l<p->layers;l++) {
        const FlashLayer *b=m->layer+l;
        norm(s,w->x,&b->norm,w->h,1,0);
        attention(s,b,cache);
        cache+=(long)s->cap*(p->family==FLASH_GLM ? 576 : 2*p->kv*p->head);
        if (b->post.data) norm(s,w->out,&b->post,w->out,1,0);
        add(s,w->x,w->out,p->width);
        norm(s,w->x,&b->ffn,w->h,1,0);
        feed(s,b);
        if (b->postff.data) norm(s,w->out,&b->postff,w->out,1,0);
        add(s,w->x,w->out,p->width);
    }
    s->pos++;
    if (!best) return 0;
    norm(s,w->x,&m->final,w->h,1,0);
    project(s,&m->out,w->h,w->logits,1,0,0);
    return choose(s,best);
}
