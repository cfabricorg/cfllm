// Character MDLM. The external TinyShakespeare checkpoint and local models
// share the same noncausal RMSNorm/RoPE/SwiGLU transformer and time MLP.
#include "../models/diffusion.h"
#include "../models/qwen4.h"
#include "../timing.h"
#include "lora.h"
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

void cf_diff_norm(const float *,float *,int,int);
void cf_diff_grad(const float *,const float *,const float *,float *,float *,int,int,int,int);

enum { MAX_LAYERS=12, MAX_WIDTH=384, MAX_WEIGHTS=6+MAX_LAYERS*5 };
typedef struct {
    char name[80];
    int rows,cols,offset;
    FlashMatrix mat;
} Weight;
typedef struct { Weight *qkv,*out,*gate,*up,*down; } Layer;
typedef struct {
    float *x,*norm,*qkv,*prob,*mix,*mid,*post,*gate,*up,*act;
} Block;
typedef struct {
    float *storage,*time,*linear,*silu,*bias,*last,*hidden;
    Block block[MAX_LAYERS];
} Trace;

struct TinyDenoiser {
    int width,ff,head,layers,vocab,count,params,space;
    Weight weights[MAX_WEIGHTS],*embed,*out,*t1,*b1,*t2,*b2;
    Layer layer[MAX_LAYERS];
    float *values,*grad,*mom,*var;
    float angles[DIFF_TILE*64];
    Trace a,g;
};

static Weight *matrix(TinyDenoiser *m,int l,const char *name,int rows,int cols) {
    Weight *w=m->weights+m->count++;
    if (l<0) strcpy(w->name,name);
    else snprintf(w->name,sizeof(w->name),"blocks.%d.%s.weight",l,name);
    w->rows=rows;
    w->cols=cols;
    w->offset=m->params;
    m->params+=rows*cols;
    w->mat=(FlashMatrix){NULL,0,cols,rows,1,4*cols};
    return w;
}

static int trace(TinyDenoiser *m,Trace *a,int n) {
    int d=m->width,f=m->ff,h=d/m->head;
    m->space=4*d+2*n*d+m->layers*n*(8*d+3*f+h*n);
    float *p=a->storage=calloc(m->space,sizeof(float));
    if (!p) return 1;
#define TAKE(field,size) field=p; p+=(size)
    TAKE(a->time,d); TAKE(a->linear,d); TAKE(a->silu,d); TAKE(a->bias,d);
    for (int l=0;l<m->layers;l++) {
        Block *b=a->block+l;
        TAKE(b->x,n*d); TAKE(b->norm,n*d); TAKE(b->qkv,n*3*d); TAKE(b->prob,h*n*n);
        TAKE(b->mix,n*d); TAKE(b->mid,n*d); TAKE(b->post,n*d);
        TAKE(b->gate,n*f); TAKE(b->up,n*f); TAKE(b->act,n*f);
    }
    TAKE(a->last,n*d); TAKE(a->hidden,n*d);
#undef TAKE
    return 0;
}

void tiny_close(TinyDenoiser *m) {
    if (!m) return;
    free(m->values);
    free(m->a.storage);
    free(m->g.storage);
    free(m);
}

// Shape limits also bound int32 products in the Chapel kernels.
static TinyDenoiser *create(int d,int layers,int v,int n,int train) {
    if (d<32 || d>MAX_WIDTH || (d!=32 && d%64) || layers<1 || layers>MAX_LAYERS ||
        (v!=98 && (v!=65 || layers!=6 || d!=384)) || n<1 || n>DIFF_TILE) return NULL;
    TinyDenoiser *m=calloc(1,sizeof(*m));
    if (!m) return NULL;
    m->width=d;
    m->layers=layers;
    m->vocab=v;
    int r=m->head=d<64 ? d : 64;
    int f=m->ff=v==65 ? 1087 : ((8*d/3+31)/32)*32;
    m->embed=matrix(m,-1,"embed.weight",v+1,d);
    m->out=matrix(m,-1,"head.weight",v,d);
    m->t1=matrix(m,-1,"time_mlp.0.weight",d,d);
    m->b1=matrix(m,-1,"time_mlp.0.bias",1,d);
    m->t2=matrix(m,-1,"time_mlp.2.weight",d,d);
    m->b2=matrix(m,-1,"time_mlp.2.bias",1,d);
    for (int i=0;i<layers;i++) {
        Layer *w=m->layer+i;
        w->qkv=matrix(m,i,"attn.qkv",3*d,d);
        w->out=matrix(m,i,"attn.proj",d,d);
        w->gate=matrix(m,i,"ffn.w1",f,d);
        w->up=matrix(m,i,"ffn.w2",f,d);
        w->down=matrix(m,i,"ffn.w3",d,f);
    }
    for (int i=0;i<n;i++) for (int j=0;j<r/2;j++) {
        double angle=i*pow(10000.,-2.*j/r);
        m->angles[i*r+j]=cos(angle);
        m->angles[i*r+r/2+j]=sin(angle);
    }
    if (trace(m,&m->a,n) || (train && trace(m,&m->g,n))) { tiny_close(m); return NULL; }
    return m;
}

int tiny_open(Diffusion *d) {
    TensorFile *f=&d->file;
    Tensor t;
    if (tensor_get(f,"head.weight",&t) || t.rank!=2 || t.shape[0]>98 || t.shape[1]>MAX_WIDTH ||
        f->count<11 || f->count>MAX_WEIGHTS || (f->count-6)%5) return 1;
    TinyDenoiser *m=d->tiny=create(t.shape[1],(f->count-6)/5,t.shape[0],DIFF_TILE,0);
    if (!m) return 1;
    for (int i=0;i<m->count;i++) {
        Weight *w=m->weights+i;
        if (tensor_get(f,w->name,&t) || strcmp(t.dtype,"F32") || (unsigned long)t.data%4 ||
            t.rank!=(w->rows==1 ? 1 : 2) || t.shape[t.rank-1]!=w->cols ||
            (t.rank==2 && t.shape[0]!=w->rows)) return 1;
        w->mat.data=(const unsigned char *)t.data;
    }
    d->dim=m->width;
    d->mask=d->vocab=m->vocab;
    d->context=DIFF_TILE;
    d->model.out=m->out->mat;
    return 0;
}

static int save(TinyDenoiser *m,const char *path) {
    char header[16384];
    long n=0;
    for (int i=0;i<m->count;i++) {
        Weight *w=m->weights+i;
        char shape[32];
        if (w->rows==1) snprintf(shape,sizeof(shape),"%d",w->cols);
        else snprintf(shape,sizeof(shape),"%d,%d",w->rows,w->cols);
        int used=snprintf(header+n,sizeof(header)-n,
            "%c\"%s\":{\"dtype\":\"F32\",\"shape\":[%s],\"data_offsets\":[%d,%d]}",
            i ? ',' : '{',w->name,shape,4*w->offset,4*(w->offset+w->rows*w->cols));
        if (used<0 || used>=sizeof(header)-n-8) return 1;
        n+=used;
    }
    header[n++]='}';
    while (n%8) header[n++]=' ';
    int fd=open(path,O_WRONLY|O_CREAT|O_EXCL,0600);
    if (fd<0) { perror(path); return 1; }
    FILE *f=fdopen(fd,"wb");
    int bad=!f || fwrite(&n,8,1,f)!=1 || fwrite(header,n,1,f)!=1 ||
            fwrite(m->values,sizeof(float),m->params,f)!=m->params;
    if (f) bad|=fclose(f)!=0;
    else close(fd);
    if (bad) unlink(path);
    return bad;
}

static void rotate(TinyDenoiser *m,float *qkv,int n,int inverse) {
    int d=m->width,r=m->head;
    for (int t=0;t<n;t++) for (int h=0;h<2*d;h+=r) {
        float *x=qkv+t*3*d+h,*a=m->angles+t*r;
        for (int j=0;j<r/2;j++) {
            float u=x[j],v=x[j+r/2],s=inverse ? -a[j+r/2] : a[j+r/2];
            x[j]=u*a[j]-v*s;
            x[j+r/2]=u*s+v*a[j];
        }
    }
}

typedef struct { TinyDenoiser *m; Block *a,*g; int n; } Attention;
static void attend(void *arg,int lane,int lanes) {
    Attention *job=arg;
    Block *a=job->a,*g=job->g;
    int d=job->m->width,r=job->m->head,n=job->n;
    float scale=1/sqrtf(r);
    // Each lane owns complete heads, including all key and value gradients.
    for (int h=lane*r;h<d;h+=lanes*r) for (int t=0;t<n;t++) {
        float *q=a->qkv+t*3*d+h,*p=a->prob+(h/r*n+t)*n,*y=a->mix+t*d+h;
        if (!g) {
            float peak=-3.4e38f,mass=0;
            for (int j=0;j<n;j++) {
                float *k=a->qkv+j*3*d+d+h;
                float z=0;
                for (int i=0;i<r;i++) z+=q[i]*k[i];
                p[j]=z*scale;
                if (p[j]>peak) peak=p[j];
            }
            for (int j=0;j<n;j++) mass+=(p[j]=expf(p[j]-peak));
            memset(y,0,r*sizeof(float));
            for (int j=0;j<n;j++) {
                float *v=a->qkv+j*3*d+2*d+h;
                p[j]/=mass;
                for (int i=0;i<r;i++) y[i]+=p[j]*v[i];
            }
        } else {
            float *dy=g->mix+t*d+h,*dq=g->qkv+t*3*d+h;
            for (int j=0;j<n;j++) {
                float *k=a->qkv+j*3*d+d+h,*dk=g->qkv+j*3*d+d+h;
                float z=0;
                for (int i=0;i<r;i++) z+=dy[i]*(k[d+i]-y[i]);
                z*=scale*p[j];
                for (int i=0;i<r;i++) {
                    dk[d+i]+=p[j]*dy[i];
                    dk[i]+=z*q[i];
                    dq[i]+=z*k[i];
                }
            }
        }
    }
}

static void attention(TinyDenoiser *m,Block *a,Block *g,int n) {
    Attention job={m,a,g,n};
    if (n>=64 && m->width>64) q_parallel(attend,&job);
    else attend(&job,0,1);
}

static float sigmoid(float x) { return 1/(1+expf(-x)); }
static const float *data(Weight *w) { return (const float *)w->mat.data; }

void tiny_predict(TinyDenoiser *m,const int *ids,int n,float t,float *hidden) {
    Trace *a=&m->a;
    int d=m->width,f=m->ff;
    for (int i=0;i<d/2;i++) {
        double angle=t*1000.*pow(10000.,-2.*i/d);
        a->time[i]=cos(angle);
        a->time[d/2+i]=sin(angle);
    }
    diff_project(&m->t1->mat,a->time,a->linear,1);
    for (int i=0;i<d;i++) {
        float z=a->linear[i]+=data(m->b1)[i];
        a->silu[i]=z*sigmoid(z);
    }
    diff_project(&m->t2->mat,a->silu,a->bias,1);
    for (int i=0;i<d;i++) a->bias[i]+=data(m->b2)[i];
    for (int j=0;j<n;j++) for (int i=0;i<d;i++)
        a->block[0].x[j*d+i]=data(m->embed)[ids[j]*d+i]+a->bias[i];
    for (int l=0;l<m->layers;l++) {
        Block *b=a->block+l;
        Layer *w=m->layer+l;
        float *next=l+1==m->layers ? a->last : b[1].x;
        cf_diff_norm(b->x,b->norm,n,d);
        diff_project(&w->qkv->mat,b->norm,b->qkv,n);
        rotate(m,b->qkv,n,0);
        attention(m,b,NULL,n);
        diff_project(&w->out->mat,b->mix,b->mid,n);
        for (int i=0;i<n*d;i++) b->mid[i]+=b->x[i];
        cf_diff_norm(b->mid,b->post,n,d);
        diff_project(&w->gate->mat,b->post,b->gate,n);
        diff_project(&w->up->mat,b->post,b->up,n);
        for (int i=0;i<n*f;i++) b->act[i]=b->up[i]*b->gate[i]*sigmoid(b->gate[i]);
        diff_project(&w->down->mat,b->act,next,n);
        for (int i=0;i<n*d;i++) next[i]+=b->mid[i];
    }
    cf_diff_norm(a->last,hidden,n,d);
}

typedef struct { Weight *w; float *x,*dy,*dw,*dx; int n; } Gradient;
static void gradient(void *arg,int lane,int lanes) {
    Gradient *j=arg;
    int cols=j->w->cols,start=cols*lane/lanes,end=cols*(lane+1)/lanes;
    cf_diff_grad(data(j->w)+start,j->x+start,j->dy,j->dw+start,j->dx+start,
                 j->w->rows,cols,end-start,j->n);
}

static void backward(TinyDenoiser *m,Weight *w,float *x,float *dy,float *dx,int n) {
    Gradient g={w,x,dy,m->grad+w->offset,dx,n};
    if (w->cols*w->rows*n>=262144) q_parallel(gradient,&g);
    else gradient(&g,0,1);
}

static void norm_grad(float *x,float *y,float *dy,float *dx,int n,int d) {
    for (int t=0;t<n;t++,x+=d,y+=d,dy+=d,dx+=d) {
        float ss=0,dot=0;
        for (int i=0;i<d;i++) { ss+=x[i]*x[i]; dot+=dy[i]*y[i]; }
        float scale=1/sqrtf(ss/d+1e-6f);
        for (int i=0;i<d;i++) dx[i]+=scale*(dy[i]-y[i]*(dot/d));
    }
}

static void propagate(TinyDenoiser *m,const int *ids,int n) {
    int d=m->width,f=m->ff;
    Trace *a=&m->a,*g=&m->g;
    norm_grad(a->last,a->hidden,g->hidden,g->last,n,d);
    for (int l=m->layers-1;l>=0;l--) {
        Block *b=a->block+l,*z=g->block+l;
        Layer *w=m->layer+l;
        float *dy=l+1==m->layers ? g->last : z[1].x;
        memcpy(z->mid,dy,n*d*sizeof(float));
        backward(m,w->down,b->act,dy,z->act,n);
        for (int i=0;i<n*f;i++) {
            float u=b->gate[i],s=sigmoid(u);
            z->gate[i]=z->act[i]*b->up[i]*s*(1+u*(1-s));
            z->up[i]=z->act[i]*u*s;
        }
        backward(m,w->up,b->post,z->up,z->post,n);
        backward(m,w->gate,b->post,z->gate,z->post,n);
        norm_grad(b->mid,b->post,z->post,z->mid,n,d);
        memcpy(z->x,z->mid,n*d*sizeof(float));
        backward(m,w->out,b->mix,z->mid,z->mix,n);
        attention(m,b,z,n);
        rotate(m,z->qkv,n,1);
        backward(m,w->qkv,b->norm,z->qkv,z->norm,n);
        norm_grad(b->x,b->norm,z->norm,z->x,n,d);
    }
    for (int t=0;t<n;t++) for (int i=0;i<d;i++) {
        float u=g->block[0].x[t*d+i];
        m->grad[m->embed->offset+ids[t]*d+i]+=u;
        g->bias[i]+=u;
    }
    backward(m,m->t2,a->silu,g->bias,g->silu,1);
    for (int i=0;i<d;i++) {
        float x=a->linear[i],s=sigmoid(x);
        g->linear[i]=g->silu[i]*s*(1+x*(1-s));
        m->grad[m->b2->offset+i]+=g->bias[i];
        m->grad[m->b1->offset+i]+=g->linear[i];
    }
    backward(m,m->t1,a->time,g->linear,g->time,1);
}

typedef struct { unsigned char *ids; int length; } Corpus;
static int corpus(Corpus *c,const char *path,int n) {
    FILE *f=fopen(path,"rb");
    if (!f) { perror(path); return 1; }
    long size;
    int bad=fseek(f,0,SEEK_END) || (size=ftell(f))<n || size>1073741824 ||
        fseek(f,0,SEEK_SET) || !(c->ids=malloc(size)) || fread(c->ids,1,size,f)!=size;
    fclose(f);
    if (bad) {
        fprintf(stderr,"Need %d to 1073741824 bytes of training text in %s\n",n,path);
        return 1;
    }
    c->length=size;
    for (int i=0;i<size;i++) {
        int id=diff_ascii(c->ids[i]);
        if (id<0) { fprintf(stderr,"Unsupported ASCII byte at %s offset %d\n",path,i); return 1; }
        c->ids[i]=id;
    }
    return 0;
}

// Linear mask schedule. A zero-mask example contributes zero, avoiding
// a conditional resampling bias at small t. Only score corrupted rows.
static double example(TinyDenoiser *m,Corpus *c,int n,unsigned *rng,int train) {
    const unsigned char *x=c->ids+diff_random(rng)%(c->length-n+1);
    float t=.001f+.999f*diff_uniform(rng);
    int ids[DIFF_TILE],count=0,d=m->width,v=m->vocab;
    for (int i=0;i<n;i++) {
        ids[i]=diff_uniform(rng)<t ? v : x[i];
        count+=ids[i]==v;
    }
    if (!count) return 0;
    tiny_predict(m,ids,n,t,m->a.hidden);
    if (train) memset(m->g.storage,0,m->space*sizeof(float));
    double loss=0;
    for (int i=0;i<n;i++) if (ids[i]==v) {
        float logits[98],*h=m->a.hidden+i*d;
        diff_project(&m->out->mat,h,logits,1);
        loss+=cross_entropy(logits,v,x[i]);
        if (train) {
            for (int j=0;j<v;j++) logits[j]/=t*n;
            backward(m,m->out,h,logits,m->g.hidden+i*d,1);
        }
    }
    if (train) propagate(m,ids,n);
    return loss/(t*n);
}

static double validation(TinyDenoiser *m,Corpus *c,int n) {
    unsigned seed=21991;
    double sum=0;
    for (int i=0;i<32;i++) sum+=example(m,c,n,&seed,0);
    return sum/32;
}

int tiny_train(const char *text,const char *output,int width,int layers,int length,
               int steps,int batch,unsigned seed,float lr,const char *eval) {
    if (!access(output,F_OK)) { fprintf(stderr,"File exists: %s\n",output); return 1; }
    Corpus train={0},dev={0};
    int bad=1;
    TinyDenoiser *m=create(width,layers,98,length,1);
    if (!m || corpus(&train,text,length) || (eval && corpus(&dev,eval,length))) goto done;
    int p=m->params;
    m->values=calloc(4L*p,sizeof(float));
    if (!m->values) goto done;
    m->grad=m->values+p;
    m->mom=m->grad+p;
    m->var=m->mom+p;
    for (int i=0;i<m->count;i++) {
        Weight *w=m->weights+i;
        float *a=m->values+w->offset;
        w->mat.data=(const unsigned char *)a;
        if (w->rows>1) for (int j=0;j<w->cols*w->rows;j++)
            a[j]=(diff_uniform(&seed)-.5f)*.069282032f;
    }
    fprintf(stderr,"MDLM params=%d context=%d batch=%d\n",p,length,batch);
    if (eval) fprintf(stderr,"step=0 eval_loss=%.6f\n",validation(m,&dev,length));
    double start=seconds(),loss=0;
    int interval=steps<10 ? 1 : steps/10,seen=0;
    for (int step=1;step<=steps;step++) {
        memset(m->grad,0,p*sizeof(float));
        for (int b=0;b<batch;b++) loss+=example(m,&train,length,&seed,1);
        double square=0;
        for (int i=0;i<p;i++) square+=(double)m->grad[i]*m->grad[i];
        if (!isfinite(square) || !isfinite(loss)) goto done;
        float scale=square>batch*batch ? 1/sqrt(square) : 1.f/batch;
        cf_adamw(m->values,m->mom,m->var,m->grad,p,scale,lr,
                 1/(1-pow(.9,step)),1/(1-pow(.999,step)),.01f);
        seen++;
        if (step%interval==0 || step==steps) {
            fprintf(stderr,"step=%d train_loss=%.6f tokens/s=%.2f\n",step,loss/(seen*batch),
                    (double)step*batch*length/(seconds()-start));
            seen=0; loss=0;
        }
    }
    if (eval) fprintf(stderr,"step=%d eval_loss=%.6f\n",steps,validation(m,&dev,length));
    bad=save(m,output);
done:
    tiny_close(m);
    free(train.ids);
    free(dev.ids);
    return bad;
}
