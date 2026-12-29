#include "../experts.h"
// Standalone, single-sequence decoder for SC117 Inkling 2 Mini SQ-15.
#include "../cli.h"
#include "../local.h"
#include "../timing.h"
#include "../pull.h"
#include "inkling.h"
#include "ink-layout.h"
#include "qtoken.h"
#include "json.h"
#include "../guide.h"
#include "../speculative.h"
#include "../config.h"
#include "../kernels/hip.h"
#include "../kernels/qwen4.h"
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
extern int pthread_detach(pthread_t);

enum { D=INK_D,F=INK_F,K=1024,Q=3072,V=INK_V };
extern float cf_dot(const float *,const float *,int);
typedef unsigned short BF;
typedef unsigned char Byte;
typedef void (*Task)(void *,int,int);

// The dispatching thread also computes its share. No task allocation on
// the decode path. One synchronous job per layer phase, never per row.
typedef struct {
    pthread_mutex_t lock;
    pthread_cond_t ready,done;
    Task task;
    void *arg;
    int epoch,workers,pending;
} Pool;
static Pool pool={PTHREAD_MUTEX_INITIALIZER,PTHREAD_COND_INITIALIZER,PTHREAD_COND_INITIALIZER};

static void *worker(void *arg) {
    int epoch=0;
    pthread_mutex_lock(&pool.lock);
    for (;;) {
        while (epoch==pool.epoch) pthread_cond_wait(&pool.ready,&pool.lock);
        epoch=pool.epoch;
        pthread_mutex_unlock(&pool.lock);
        pool.task(pool.arg,(int)(intptr_t)arg,pool.workers);
        pthread_mutex_lock(&pool.lock);
        if (!--pool.pending) pthread_cond_signal(&pool.done);
    }
    return NULL;
}

static void parallel(Task task,void *arg) {
    pthread_mutex_lock(&pool.lock);
    pool.arg=arg;
    pool.task=task;
    pool.pending=pool.workers-1;
    pool.epoch++;
    pthread_cond_broadcast(&pool.ready);
    pthread_mutex_unlock(&pool.lock);
    task(arg,0,pool.workers);
    pthread_mutex_lock(&pool.lock);
    while (pool.pending) pthread_cond_wait(&pool.done,&pool.lock);
    pthread_mutex_unlock(&pool.lock);
}

typedef struct {
    float *kv;
    int capacity;
    float history[6*K+6*D];
} Cache;

// One server owns the checkpoint. Global KV rows never wrap. Save local
// rows only as the continuation is about to overwrite them in the ring.
typedef struct {
    int ids[32768],count;
    float history[48][6*K+6*D];
    float *saved[1025];
} InkPrefix;

typedef struct Model {
    InkPrefix *prefix;
    InkPack pack;
    InkExpert (*experts)[128];
    struct Model *peer;
    CfLookup lookup;
    int cost[3];
    int *tokens;
    HipProject hip;
    int cuda;
    int (*upload)(const void *,size_t,void **);
    size_t available;
    unsigned cold;
    int gpu_error;
    float gu[8][D],activated[8][F];
    Cache cache[48];
    const BF *weights[24][6], *head;
    float states[5][D], bank[2][D], msg[4][D], in[3][D];
    float q[Q],gate[Q],k[K],v[K],rel[384],sink[24],attn[Q];
    float prob[128], partial[8][D], scratch[D], hidden[D], logits[V];
    int top[8],routes,depth,pos,layer,visit;
} Model;

static const float *fp(Model *m,unsigned off) {
    return (const float *)(m->pack.trunk+off);
}

static void norm(float *y,const float *x,const float *w,int n) {
    float inv=1.f/sqrtf(cf_dot(x,x,n)/n+1e-6f);
    for (int i=0;i<n;i++) y[i]=x[i]*inv*(w ? w[i] : 1.f);
}

static float sigmoid(float x) { return 1.f/(1.f+expf(-x)); }

// Frozen depth states are stored normalized. The newest residual remains
// unnormalized so both sublayers can accumulate into it.
static void mix(float *out,float states[][D],int n,const float *query) {
    float score[5],max=-1e30f,sum=0;
    for (int i=0;i<n;i++) {
        score[i]=cf_dot(states[i],query,D)/48.f;
        if (score[i]>max) max=score[i];
    }
    for (int i=0;i<n;i++) sum+=(score[i]=expf(score[i]-max));
    memset(out,0,D*sizeof(float));
    for (int j=0;j<n;j++) {
        float a=score[j]/sum;
        for (int i=0;i<D;i++) out[i]+=a*states[j][i];
    }
}

static void control(Model *m,float *x,int channel) {
    const unsigned *w=ink_layers[m->layer].controller[channel];
    const float *msg=m->msg[channel];
    float cat[2*D],z[64];
    norm(cat,x,NULL,D);
    norm(cat+D,msg,NULL,D);
    for (int i=0;i<64;i++) z[i]=cf_dot(cat,fp(m,w[0])+2*D*i,2*D);
    for (int i=0;i<D;i++) {
        float gain=tanhf(cf_dot(z,fp(m,w[1])+64*i,64));
        float forget=tanhf(cf_dot(z,fp(m,w[2])+64*i,64));
        x[i]=(1-forget)*x[i]+gain*msg[i];
    }
}

static void inputs(void *arg,int id,int workers) {
    Model *m=arg;
    int l=m->layer,global=l%6==5,loop=m->visit>=18 && m->visit<42;
    const InkLayer *w=ink_layers+l;
    for (int j=id;j<(global || loop ? 3 : 1);j+=workers) {
        float *x=m->in[j];
        if (!l) memcpy(x,m->hidden,D*sizeof(float));
        else mix(x,m->states,m->depth+1,fp(m,w->mix)+(global ? j*D : 0));
        if (loop) {
            unsigned off=j ? INK_PASS_KV : INK_PASS;
            mix(m->msg[j],m->bank,2,fp(m,off)+(2*(l-6)+(j==2))*D);
            control(m,x,j);
        }
        norm(x,x,fp(m,w->norm[j]),D);
    }
}

static void conv(float *x,float *history,int n,const float *w,const float *dyn) {
    float scale=dyn ? 1.f/3 : 1.f/sqrtf(5);
    for (int i=0;i<n;i++) {
        float y=x[i];
        for (int j=0;j<4;j++) {
            float a=dyn ? w[(3-j)*n+i]+dyn[(i/128)*4+3-j] : w[4*i+j];
            y+=a*(j==3 ? x[i] : history[j*n+i]);
        }
        history[i]=history[n+i];
        history[n+i]=history[2*n+i];
        history[2*n+i]=x[i];
        x[i]=y*scale;
    }
}

static void clip(float *x,const float *w,int n,float tau) {
    if (w) for (int i=0;i<n;i++) x[i]*=w[i];
    float ratio=2*sqrtf(n)/(sqrtf(cf_dot(x,x,n))+1e-6f);
    float scale=tau*(ratio<1 ? ratio : 1);
    for (int i=0;i<n;i++) x[i]*=scale;
}

static void attention(void *arg,int id,int workers) {
    Model *m=arg;
    Cache *c=m->cache+m->visit;
    const InkLayer *w=ink_layers+m->layer;
    int start=ink_first(m->layer,c->capacity,m->pos);
    const float *bias=fp(m,w->bias);
    float tau=m->layer%6==5 && m->pos>=8192 ? 1+.1f*logf((m->pos+1)/8192.f) : 1;
    for (int h=id;h<24;h+=workers) {
        float *q=m->q+h*128,*r=m->rel+h*16,*out=m->attn+h*128;
        clip(q,fp(m,w->qclip)+h*128,128,tau);
        clip(r,fp(m,w->rclip)+h*16,16,tau);
        float max=m->sink[h],sum=1;
        memset(out,0,128*sizeof(float));
        for (int t=start;t<=m->pos;t++) {
            const float *kv=c->kv+(t%c->capacity)*2*K+(h/3)*128;
            int d=m->pos-t;
            float score=cf_dot(q,kv,128)/sqrtf(128);
            if (d<1024) for (int j=0;j<16;j++) score+=r[j]*bias[j*1024+d];
            float next=score>max ? score : max;
            float prev=expf(max-next),p=expf(score-next);
            for (int j=0;j<128;j++) out[j]=prev*out[j]+p*kv[K+j];
            sum=prev*sum+p;
            max=next;
        }
        for (int j=0;j<128;j++) out[j]*=sigmoid(m->gate[128*h+j])/sum;
    }
}

static void cache_kv(Model *m) {
    const InkLayer *w=ink_layers+m->layer;
    Cache *c=m->cache+m->visit;
    float *kv=c->kv+(m->pos%c->capacity)*2*K;
    for (int j=0;j<2;j++) {
        float taps[32],*x=j ? m->v : m->k;
        if (w->taps[j]) for (int i=0;i<32;i++)
            taps[i]=cf_dot(m->in[j+1],fp(m,w->taps[j])+i*D,D);
        conv(x,c->history+j*3*K,K,fp(m,w->conv[j]),w->taps[j] ? taps : NULL);
        for (int i=0;i<K;i+=128) {
            if (j) norm(x+i,x+i,NULL,128);
            else clip(x+i,NULL,128,1);
        }
        memcpy(kv+j*K,x,K*sizeof(float));
    }
}

static void route(Model *m) {
    const InkLayer *w=ink_layers+m->layer;
    float scores[128],total=0;
    m->routes=expert_policy.top ? expert_policy.top : 8;
    int seen=0;
    for (int i=0;i<128;i++) {
        if (expert_policy.drop[m->layer][i]) continue;
        m->prob[i]=sigmoid(cf_dot(m->in[0],fp(m,w->router)+D*i,D));
        scores[i]=m->prob[i]+fp(m,w->correction)[i];
        int j=seen<m->routes ? seen : m->routes;
        seen++;
        while (j && scores[m->top[j-1]]<scores[i]) {
            if (j<m->routes) m->top[j]=m->top[j-1];
            j--;
        }
        if (j<m->routes) m->top[j]=i;
    }
    for (int i=0;i<m->routes;i++) total+=m->prob[m->top[i]];
    for (int i=0;i<m->routes;i++) m->prob[m->top[i]]*=8.f/(total+1e-20f);
}

static size_t packed_bytes(int fmt,int cols) {
    return 128+(D*cols/128)*(fmt==15 ? 80 : 68);
}

static InkExpert *selected(Model *m,int k) {
    return &m->experts[m->layer][m->top[k]];
}

// Reserve the whole expert before either projection becomes visible.
// Each routed ID appears once, so workers own disjoint cache entries.
static void upload_experts(void *arg,int id,int workers) {
    Model *m=arg;
    for (int k=id;k<m->routes;k+=workers) {
        if (!(m->cold&(1<<k))) continue;
        InkExpert *w=selected(m,k);
        size_t split=packed_bytes(w->gate,D);
        size_t size=split+packed_bytes(w->down,F);
        Byte *buffer=malloc(size);
        if (!buffer) continue;
        const float *sc=(const float *)w->body;
        int sf=w->gate==15;
        ink_indexed(buffer,w->body+(sf ? 16 : D),w->gate,D*D,sf ? sc[0]/sc[1] : 1);
        ink_indexed(buffer+split,w->body+w->split,w->down,D*F,sf ? sc[2]/sc[3] : 1);
        void *ptr=NULL;
        if (!m->upload(buffer,size,&ptr)) w->device=ptr;
        free(buffer);
    }
}

static float activate(float gate,float up,const Byte *scales,int i) {
    float a=4*tanhf(gate/4)*sigmoid(gate)*25*tanhf(up/25);
    return scales ? a/ink_half(scales[2*i]+256*scales[2*i+1]) : a;
}

static int cache_experts(Model *m) {
    m->cold=0;
    for (int k=0;k<m->routes;k++) {
        InkExpert *w=selected(m,k);
        if (w->device || w->gate==5 || w->down==5) continue;
        size_t bytes=packed_bytes(w->gate,D)+packed_bytes(w->down,F);
        if (bytes>m->available) continue;
        m->available-=bytes;
        m->cold|=1<<k;
    }
    if (m->cold) parallel(upload_experts,m);
    int count=0;
    for (int k=0;k<m->routes;k++) {
        InkExpert *w=selected(m,k);
        if (w->device) count++;
        else if (m->cold&(1<<k)) m->available+=packed_bytes(w->gate,D)+packed_bytes(w->down,F);
    }
    return count;
}

static int packed_group(Model *m,const float *x,int inputs,const CudaOutput *ops,
                        int count,const Byte *indices,unsigned compact) {
    if (m->cuda) return cuda_ink_project(x,inputs,ops,count,indices,1,compact);
    return hip_indexed(x,inputs,ops,count,indices,compact);
}

static int gpu_experts(Model *m) {
    CudaOutput gu[8],down[8];
    Byte common[8]={0},indices[8];
    const Byte *scales[8];
    unsigned compact=0;
    int count=0;
    for (int k=0;k<m->routes;k++) {
        InkExpert *w=selected(m,k);
        if (!w->device) continue;
        if (w->gate!=15) compact|=1u<<count;
        scales[count]=w->gate==15 ? NULL : w->body;
        gu[count]=(CudaOutput){w->device,m->gu[count],D,D};
        down[count]=(CudaOutput){w->device+packed_bytes(w->gate,D),m->partial[k],D,F};
        indices[count]=count;
        count++;
    }
    if (packed_group(m,m->in[0],1,gu,count,common,compact)) return -1;
    for (int k=0;k<count;k++) {
        const float *pair=m->gu[k];
        for (int i=0;i<F;i++)
            m->activated[k][i]=activate(pair[2*i],pair[2*i+1],scales[k],i);
    }
    if (packed_group(m,m->activated[0],count,down,count,indices,compact)) return -1;
    return 0;
}

static void experts(void *arg,int id,int workers) {
    Model *m=arg;
    float row[D],act[F];
    for (int k=id;k<m->routes;k+=workers) {
        const InkExpert *w=selected(m,k);
        if (w->device) continue;
        const Byte *body=w->body,*dn=body+w->split;
        const float *sc=(const float *)body;
        int sf=w->gate==15;
        for (int i=0;i<F;i++) {
            float pair[2];
            for (int j=0;j<2;j++) {
                int r=2*i+j;
                if (sf) ink_sf4(row,body+16+r*D/2,body+16+D*D/2+r*D/16,sc[0]/sc[1],D);
                else ink_unpack(row,body+D+r*9*(6+32*w->gate),w->gate,D);
                pair[j]=cf_dot(row,m->in[0],D);
            }
            act[i]=activate(pair[0],pair[1],sf ? NULL : body,i);
        }
        for (int r=0;r<D;r+=2) {
            if (sf) ink_sf4(row,dn+r*F/2,dn+D*F/2+r*F/16,sc[2]/sc[3],D);
            else ink_unpack(row,dn+r/2*9*(6+32*w->down),w->down,D);
            m->partial[k][r]=cf_dot(row,act,F);
            m->partial[k][r+1]=cf_dot(row+F,act,F);
        }
    }
}

// The calling thread owns the device stream. Helpers write only the output
// slots for nonresident experts. The reduction waits for both paths.
static void mixed_experts(void *arg,int id,int workers) {
    Model *m=arg;
    if (id) experts(arg,id-1,workers-1);
    else {
        m->gpu_error=gpu_experts(m);
        if (workers==1) experts(arg,0,1);
    }
}

static int run_experts(Model *m) {
    int resident=m->upload ? cache_experts(m) : 0;
    if (resident==m->routes) return gpu_experts(m);
    if (!resident) {
        parallel(experts,m);
        return 0;
    }
    parallel(mixed_experts,m);
    return m->gpu_error;
}

static void q8(float *x,const Byte *base,int rows,int cols,int i) {
    const signed char *q=(const signed char *)(base+4*rows+i*cols);
    float scale=((const float *)base)[i];
    for (int j=0;j<cols;j++) x[j]=scale*q[j];
}

typedef struct {
    const Byte *packed;
    BF *dst;
    int rows,cols;
} Expand;

// Expand immutable Q8 and S6 rows once. Native BF16 matrices stay mapped.
static void expand(void *arg,int id,int workers) {
    Expand *e=arg;
    float row[Q];
    for (int i=e->rows*id/workers;i<e->rows*(id+1)/workers;i++) {
        if (e->rows==V) ink_unpack(row,e->packed+i*9*198,6,D);
        else q8(row,e->packed,e->rows,e->cols,i);
        for (int j=0;j<e->cols;j++) {
            union { float f; unsigned u; } x;
            x.f=row[j];
            e->dst[i*e->cols+j]=(x.u+32767+((x.u>>16)&1))>>16;
        }
    }
}

static const BF *convert(Model *m,unsigned off,int rows,int cols) {
    Expand e={m->pack.trunk+off,malloc(rows*cols*sizeof(BF)),rows,cols};
    if (e.dst) parallel(expand,&e);
    return e.dst;
}

typedef struct {
    const float *x;
    CudaOutput *ops;
    int count;
} Job;

static void cpu_projection(void *arg,int id,int workers) {
    Job *job=arg;
    for (int j=0;j<job->count;j++) {
        CudaOutput *op=job->ops+j;
        const BF *w=op->weights;
        for (int i=op->rows*id/workers;i<op->rows*(id+1)/workers;i++)
            op->out[i]=cf_bf16_dot(job->x,w+i*op->cols,op->cols);
    }
}

static int project(Model *m,const float *x,CudaOutput *ops,int count) {
    if (m->cuda) return cuda_ink_project(x,1,ops,count,NULL,0,0);
    if (m->hip) return m->hip(1,x,ops,count);
    Job job={x,ops,count};
    parallel(cpu_projection,&job);
    return 0;
}

static void input_group(Model *m,CudaOutput *ops) {
    int l=m->layer,loop=m->visit>=18 && m->visit<42;
    const BF **b=m->weights[l];
    norm(m->states[m->depth],m->hidden,NULL,D);
    if (loop || l%6==5) parallel(inputs,m);
    else inputs(m,0,1);
    ops[0]=(CudaOutput){b[0],m->q,Q,D};
    ops[1]=(CudaOutput){b[1],m->gate,Q,D};
    ops[2]=(CudaOutput){b[2],m->rel,384,D};
    ops[3]=(CudaOutput){b[3],m->k,K,D};
    ops[4]=(CudaOutput){b[4],m->v,K,D};
}

static void attend_row(Model *m) {
    const InkLayer *w=ink_layers+m->layer;
    for (int h=0;h<24;h++) m->sink[h]=cf_dot(m->in[0],fp(m,w->sink)+h*D,D);
    cache_kv(m);
    parallel(attention,m);
}

static int finish_visit(Model *m) {
    int l=m->layer,loop=m->visit>=18 && m->visit<42;
    const InkLayer *w=ink_layers+l;
    float *hist=m->cache[m->visit].history+6*K;
    conv(m->scratch,hist,D,fp(m,w->conv[2]),NULL);
    if (l%6==0) {
        m->depth++;
        memcpy(m->hidden,m->scratch,D*sizeof(float));
    } else for (int i=0;i<D;i++) m->hidden[i]+=m->scratch[i];
    norm(m->states[m->depth],m->hidden,NULL,D);
    mix(m->in[0],m->states,m->depth+1,fp(m,w->mlp_mix));
    if (loop) {
        mix(m->msg[3],m->bank,2,fp(m,INK_PASS)+(2*(l-6)+1)*D);
        control(m,m->in[0],3);
    }
    norm(m->in[0],m->in[0],fp(m,w->mlp_norm),D);
    route(m);
    if (run_experts(m)) return 1;
    memset(m->scratch,0,D*sizeof(float));
    for (int k=0;k<m->routes;k++) {
        float a=m->prob[m->top[k]];
        for (int i=0;i<D;i++) m->scratch[i]+=a*m->partial[k][i];
    }
    conv(m->scratch,hist+3*D,D,fp(m,w->conv[3]),NULL);
    for (int i=0;i<D;i++) m->hidden[i]+=m->scratch[i];
    return 0;
}

// Two adjacent token positions share both dense projection launches.
// Attention and the four convolution histories still advance in order.
static int visit(Model *m,Model *peer) {
    int l=m->layer,v=m->visit;
    int separate=(v>=18 && v<42) || l%6==5;
    CudaOutput ops[10];
    input_group(m,ops);
    static const Byte indices[]={0,0,0,1,2,3,3,3,4,5};
    if (peer) {
        input_group(peer,ops+5);
        static const Byte common[]={0,0,0,0,0,1,1,1,1,1};
        int count=separate ? 3 : 1;
        float rows[6*D];
        memcpy(rows,m->in,count*D*sizeof(float));
        memcpy(rows+count*D,peer->in,count*D*sizeof(float));
        if (cuda_ink_project(rows,2*count,ops,10,separate ? indices : common,0,0)) return 1;
    } else if (separate) {
        if (m->cuda) {
            if (cuda_ink_project(m->in[0],3,ops,5,indices,0,0)) return 1;
        } else if (m->hip) {
            if (hip_project_rows(m->in[0],3,ops,5,indices)) return 1;
        } else if (project(m,m->in[0],ops,3) || project(m,m->in[1],ops+3,1) ||
                   project(m,m->in[2],ops+4,1)) return 1;
    } else if (project(m,m->in[0],ops,5)) return 1;
    attend_row(m);
    CudaOutput out[2]={{m->weights[l][5],m->scratch,D,Q}};
    if (!peer) return project(m,m->attn,out,1) || finish_visit(m);

    float *first=m->cache[v].history,*second=peer->cache[v].history;
    memcpy(second,first,6*K*sizeof(float));
    attend_row(peer);
    float rows[2*Q];
    memcpy(rows,m->attn,Q*sizeof(float));
    memcpy(rows+Q,peer->attn,Q*sizeof(float));
    out[1]=(CudaOutput){m->weights[l][5],peer->scratch,D,Q};
    const Byte pair[]={0,1};
    if (cuda_ink_project(rows,2,out,2,pair,0,0) || finish_visit(m)) return 1;
    memcpy(second+6*K,first+6*K,6*D*sizeof(float));
    // Both positions use the same immutable weights and expert cache.
    peer->available=m->available;
    int bad=finish_visit(peer);
    m->available=peer->available;
    return bad;
}

static int physical(int v) { return v<18 ? v : v<42 ? 6+(v-6)%12 : v-24; }

static void prefix_rows(Model *m,int restore) {
    InkPrefix *p=m->prefix;
    for (int i=0;i<1025;i++) {
        float *row=p->saved[i];
        if (!row) continue;
        if (restore) for (int v=0;v<48;v++) {
            if (physical(v)%6==5) continue;
            memcpy(m->cache[v].kv+i*2*K,row,2*K*sizeof(float));
            row+=2*K;
        }
        free(p->saved[i]);
        p->saved[i]=NULL;
    }
}

static void preserve_row(Model *m,int pos) {
    InkPrefix *p=m->prefix;
    int slots=m->cache[0].capacity;
    // The local query at count needs the preceding 1023 rows. A paired
    // proposal can overwrite a row even if the second token is rejected.
    int i=ink_preserve_slot(slots,p->count,pos);
    if (i<0 || p->saved[i]) return;
    float *row=malloc(40*2*K*sizeof(float));
    if (!row) {
        prefix_rows(m,0);
        p->count=0;
        return;
    }
    p->saved[i]=row;
    for (int v=0;v<48;v++) {
        if (physical(v)%6==5) continue;
        memcpy(row,m->cache[v].kv+i*2*K,2*K*sizeof(float));
        row+=2*K;
    }
}

static void embed(Model *m,int token) {
    q8(m->hidden,m->pack.trunk+INK_EMBED,201024,D,token);
    norm(m->hidden,m->hidden,fp(m,INK_EMBED_NORM),D);
    m->depth=0;
}

static void enter_visit(Model *m,int v,float *prelude) {
    if (v==6) memcpy(prelude,m->hidden,D*sizeof(float));
    if (v==18 || v==30) {
        memcpy(m->bank[0],m->states[2],D*sizeof(float));
        norm(m->bank[1],m->hidden,NULL,D);
        m->depth=1;
        memcpy(m->hidden,prelude,D*sizeof(float));
    }
    m->visit=v;
    m->layer=physical(v);
}

static int predict(Model *m) {
    norm(m->states[4],m->hidden,NULL,D);
    mix(m->scratch,m->states,5,fp(m,INK_MIX));
    norm(m->scratch,m->scratch,fp(m,INK_NORM),D);
    CudaOutput head={m->head,m->logits,V,D};
    if (project(m,m->scratch,&head,1)) return -1;
    // The final tanh soft cap preserves greedy order.
    int best=-1;
    for (int i=0;i<V;i++) {
        if (!isfinite(m->logits[i])) return -1;
        if (output_allowed && !output_allowed[i]) continue;
        if (best<0 || m->logits[i]>m->logits[best]) best=i;
    }
    return best;
}

static int forward(Model *m,int token,int predict_next,Model *peer,int guess) {
    if (m->prefix && m->prefix->count) {
        preserve_row(m,m->pos);
        if (peer) preserve_row(m,m->pos+1);
    }
    float prelude[D],second[D];
    embed(m,token);
    if (peer) {
        peer->pos=m->pos+1;
        embed(peer,guess);
    }
    for (int v=0;v<48;v++) {
        enter_visit(m,v,prelude);
        if (peer) enter_visit(peer,v,second);
        if (visit(m,peer) || !isfinite(m->hidden[0]) || (peer && !isfinite(peer->hidden[0]))) {
            fprintf(stderr,"Inkling failed at position %d visit %d\n",m->pos,v);
            return -1;
        }
        if (expert_probe) {
            float weights[8];
            for (int i=0;i<m->routes;i++) weights[i]=m->prob[m->top[i]];
            expert_probe(m->pos,m->layer,token,m->top,weights,m->routes);
        }
    }
    m->pos++;
    return predict_next ? predict(m) : 0;
}

static int step(Model *m,int token,int predict_next) {
    return forward(m,token,predict_next,NULL,0);
}

static void begin_lookup(Model *m,const QTokens *t) {
    Sampling greedy={0};
    memset(m->cost,0,sizeof(m->cost));
    // Plan at width three to filter weak one-token suffix matches.
    cf_lookup_init(&m->lookup,&greedy,m->peer ? 3 : 0);
    if (m->lookup.width) memcpy(m->tokens,t->ids,t->count*sizeof(int));
}


static int advance(Model *m,int token,int remaining) {
    CfLookup *d=&m->lookup;
    if (!d->width) return step(m,token,1);
    int id=cf_lookup_take(d);
    if (id>=0) return id;
    int start=m->pos;
    double before=seconds();
    m->tokens[start]=token;
    if (remaining<2 || cf_lookup_plan(d,m->tokens,start+1,2,199998,199999,200006)!=2) {
        int next=step(m,token,1);
        cf_draft_delay(m->cost,1,1,(int)((seconds()-before)*1e6));
        return next;
    }
    Model *peer=m->peer;
    d->ready[0]=forward(m,token,1,peer,d->ids[1]);
    if (d->ready[0]<0) return -1;
    if (d->ready[0]==d->ids[1]) {
        d->ready[1]=predict(peer);
        if (d->ready[1]<0) return -1;
        for (int v=0;v<48;v++)
            memcpy(m->cache[v].history,peer->cache[v].history,sizeof(m->cache[v].history));
        m->tokens[m->pos++]=d->ids[1];
    }
    int used=cf_lookup_commit(d,2,199999,200006);
    int wait=cf_draft_delay(m->cost,2,used,(int)((seconds()-before)*1e6));
    if (wait>d->delay) d->delay=wait;
    if (d->trace) fprintf(stderr,"Inkling lookup position=%d proposed=1 matched=%d\n",start,used-1);
    return cf_lookup_take(d);
}

// Upload each dense matrix once. Converted host buffers can be released
// immediately on CUDA. HIP keeps host addresses as immutable cache keys.
static const BF *dense_weight(Model *m,unsigned off,int rows,int cols,int expand_row) {
    const BF *b=expand_row ? convert(m,off,rows,cols) : (const BF *)(m->pack.trunk+off);
    if (!m->cuda || !b) return b;
    void *device=NULL;
    int failed=m->upload(b,(size_t)rows*cols*sizeof(BF),&device);
    if (expand_row) free((void *)b);
    return failed ? NULL : device;
}

static int prepare(Model *m,int context,int threads) {
    m->experts=m->pack.experts;
    if (m->hip) m->available=hip_expert_capacity();
    pool.workers=1;
    for (int i=1;i<threads;i++) {
        pthread_t thread;
        if (pthread_create(&thread,NULL,worker,(void *)(intptr_t)i)) return 1;
        pthread_detach(thread);
        pool.workers++;
    }
    if (m->cuda && cf_draft_enabled()) {
        m->tokens=malloc(context*sizeof(int));
        if (m->tokens) m->peer=malloc(sizeof(Model));
        if (!m->peer) { free(m->tokens); m->tokens=NULL; }
    }
    for (int v=0;v<48;v++) {
        int n=ink_slots(physical(v),context,m->peer!=NULL);
        m->cache[v].capacity=n;
        m->cache[v].kv=malloc(n*2*K*sizeof(float));
        if (!m->cache[v].kv) return 1;
    }
    for (int l=0;l<24;l++) {
        const InkLayer *w=ink_layers+l;
        unsigned offsets[]={w->q,w->gate,w->rel,w->k,w->v,w->out};
        const int rows[]={Q,Q,384,K,K,D};
        for (int i=0;i<6;i++) {
            int q8=l%6!=5 && (i<2 || i==5);
            m->weights[l][i]=dense_weight(m,offsets[i],rows[i],i==5 ? Q : D,q8);
            if (!m->weights[l][i]) return 1;
        }
    }
    m->head=dense_weight(m,INK_HEAD,V,D,1);
    if (m->cuda) m->available=cuda_ink_capacity();
    if (m->peer) memcpy(m->peer,m,sizeof(Model));
    return !m->head;
}

static int message(QTokens *t,int role,const char *s) {
    if (t->count+3>t->capacity) return 1;
    t->ids[t->count++]=role;
    t->ids[t->count++]=200004;
    if (q_text(t,s) || t->count>=t->capacity) return 1;
    t->ids[t->count++]=200010;
    return 0;
}

static Model *server;
static int server_context,predicted,previous,cached;

int ink_cached(void) { return cached; }

// At effort zero start the text channel explicitly. The checkpoint may
// otherwise choose a thinking message despite the system instruction.
static int text_channel(QTokens *t) {
    if (t->count+2>t->capacity) return 1;
    t->ids[t->count++]=200001;
    t->ids[t->count++]=200004;
    return 0;
}

int ink_main(int argc,char **argv) {
    InkOptions opts={.device=DEVICE_AUTO,.context=8192,.limit=32,.threads=8};
    int i=2,automatic=0,threads_set=0;
    while (i<argc && argv[i][0]=='-') {
        const char *arg=argv[i++];
        if (!automatic && !strcmp(arg,"--auto")) automatic=1;
        else if (!strcmp(arg,"--cpu")) opts.device=DEVICE_CPU;
        else if (!strcmp(arg,"--hip")) opts.device=DEVICE_HIP;
        else if (!strcmp(arg,"--cuda")) opts.device=DEVICE_CUDA;
        else if (!strcmp(arg,"--raw")) opts.raw=1;
        else if (i<argc && !strcmp(arg,"--port")) opts.port=atoi(argv[i++]);
        else if (i<argc && !strcmp(arg,"--context")) opts.context=cli_context(argv[i++]);
        else if (i<argc && !strcmp(arg,"-n")) opts.limit=atoi(argv[i++]);
        else if (i<argc && !strcmp(arg,"--threads")) { opts.threads=atoi(argv[i++]); threads_set=1; }
        else if (i<argc && !strcmp(arg,"--tokenizer")) opts.tokenizer=argv[i++];
        else goto usage;
    }
    if (argc-i!=(opts.port ? 1 : 2)) goto usage;
    if (opts.device<0) opts.device=automatic ? cli_auto_device(LOCAL_INK,1) : DEVICE_HIP;
    if (automatic && !threads_set) opts.threads=cli_auto_threads(opts.threads,1);
    return ink_run(argv[i],opts.port ? NULL : argv[i+1],&opts);
usage:
    return cli_usage("inkling");
}

int ink_run(const char *path,const char *prompt,const InkOptions *options) {
    if (!strcmp(path,"inkling:sq15")) path=INK_PATH;
    int device=options->device,port=options->port,context=options->context;
    int limit=options->limit,threads=options->threads,raw=options->raw;
    const char *dir=options->tokenizer;
    if ((device!=DEVICE_CPU && device!=DEVICE_HIP && device!=DEVICE_CUDA) ||
        port<0 || port>65535 || context<1 || context>32768 || threads<1 || threads>64 ||
        limit<(expert_probe ? 0 : 1) || limit>32768 || (!options->inspect && !options->console && (!!port==!!prompt))) goto usage;
    char folder[1024];
    if (!dir) {
        const char *slash=strrchr(path,'/');
        int len=slash ? slash-path+1 : 0;
        if (len>990) goto usage;
        memcpy(folder,path,len);
        strcpy(folder+len,"strata-tokenizer");
        dir=folder;
    }
    Model *m=calloc(1,sizeof(Model));
    if (!m || ink_open(&m->pack,path)) {
        fprintf(stderr,"Expected SC117 Inkling 2 Mini abliterated SQ15 layout\n");
        return 1;
    }
    if (options->inspect) {
        printf("model=%s format=SQ15 context=%d tokenizer=%s\n",INK_NAME,context,dir);
        return 0;
    }
    if (device==DEVICE_HIP) {
        if (!(m->hip=cfllm_hip_init())) return 1;
        m->upload=hip_expert_upload;
    } else if (device==DEVICE_CUDA) {
        if (cuda_ink_start()) return 1;
        m->cuda=1;
        m->upload=cuda_ink_upload;
    }
    QTokens t;
    if (qtoken_inkling(dir) || (!port && !options->console && q_tokens(&t,context))) {
        fprintf(stderr,"Cannot load Inkling o200k vocab, merges or PCRE2 from %s\n",dir);
        return 1;
    }
    if (port || options->console) {
        if (prepare(m,context,threads)) return 1;
        m->prefix=calloc(1,sizeof(InkPrefix));
        server=m;
        server_context=context;
        if (options->console) {
            Console *c=options->console;
            c->model=LOCAL_INK;
            c->limit=limit;
            c->context=context;
            return console_chat(c);
        }
        return ink_listen(port,context);
    }
    int bad=0;
    if (expert_probe && options->probe_ids) {
        if (options->probe_count<1 || options->probe_count>context) return 1;
        for (int i=0;i<options->probe_count;i++) {
            int id=options->probe_ids[i];
            if (id<0 || id>=INK_V) return 1;
            t.ids[t.count++]=id;
        }
    } else bad=raw ? q_text(&t,prompt) :
        message(&t,200002,"Thinking effort level: 0") || message(&t,200000,prompt) || text_channel(&t);
    if (bad || t.count<1 || t.count+limit>context) goto usage;
    if (!quiet) fprintf(stderr,"Inkling SQ15 %s, %d threads, %d prompt tokens\n",device==DEVICE_CPU ? "CPU" : device==DEVICE_CUDA ? "CUDA" : "gfx1030",threads,t.count);
    if (prepare(m,t.count+limit,threads)) return 1;
    double start=seconds();
    int next=0;
    for (int j=0;j<t.count;j++) {
        next=step(m,t.ids[j],j==t.count-1);
        if (next<0) return 1;
    }
    if (expert_probe) {
        *options->probe_prompt=t.count;
        for (int i=0;i<limit && next!=200006 && next!=199999;i++) {
            next=step(m,next,i+1<limit);
            if (next<0) break;
        }
        q_tokens_free(&t);
        return next<0;
    }
    begin_lookup(m,&t);
    double first=seconds();
    int generated=0;
    while (generated<limit && next!=200006 && next!=199999) {
        if (next<199998 || raw) fputs(q_piece(next),stdout);
        fflush(stdout);
        if (++generated==limit) break;
        next=advance(m,next,limit-generated);
        if (next<0) return 1;
    }
    putchar('\n');
    bench_tokens(t.count,generated,start,first,seconds());
    if (quiet) return 0;
    fprintf(stderr,"First token %.3f s, generated %d",first-start,generated);
    if (m->pos>t.count) fprintf(stderr,", %.3f decode tok/s",(m->pos-t.count)/(seconds()-first));
    fputc('\n',stderr);
    return 0;
usage:
    fprintf(stderr,"Invalid native Inkling options or prompt exceeds context (maximum 32768)\n");
    return 1;
}

// One gateway worker owns the live decoder and the last prompt checkpoint.
static int chat_tokens(QTokens *t,const char *body) {
    Json j;
    int bad=1,effort=0;
    if (!json_parse(&j,body)) { json_free(&j); return 1; }
    size_t messages=json_get(&j,1,"messages");
    if (!json_is(&j,messages,'[') || json_get(&j,1,"tools") ||
        json_get(&j,1,"tool_choice")) goto done;
    const char *level="0";
    size_t opt=json_get(&j,1,"reasoning_effort");
    if (opt) {
        char *value=json_string(&j,opt);
        const char *names[]={"none","minimal","low","medium","high","xhigh","max"};
        const char *values[]={"0","0.1","0.2","0.7","0.9","0.99","0.99"};
        int i=0;
        while (value && i<7 && strcmp(value,names[i])) i++;
        if (!value || i==7) { free(value); goto done; }
        level=values[i];
        free(value);
    }
    for (size_t p=json_first(&j,messages);p;p=json_next(&j,messages,p)) {
        char *role=json_string(&j,json_get(&j,p,"role"));
        char *text=json_string(&j,json_get(&j,p,"content"));
        int id=!role ? 0 : !strcmp(role,"user") ? 200000 : !strcmp(role,"assistant") ? 200001 :
            (!strcmp(role,"system") || !strcmp(role,"developer")) ? 200002 : 0;
        free(role);
        if (!text || !id || json_get(&j,p,"tool_calls")) { free(text); goto done; }
        if (!effort && id!=200002) {
            char line[64];
            snprintf(line,sizeof(line),"Thinking effort level: %s",level);
            if (message(t,200002,line)) { free(text); goto done; }
            effort=1;
        }
        int error=message(t,id,text);
        free(text);
        if (error) goto done;
        if (id==200001) {
            if (t->count==t->capacity) goto done;
            t->ids[t->count++]=200006;
        }
    }
    bad=!effort || (!strcmp(level,"0") && text_channel(t));
done:
    json_free(&j);
    return bad;
}

int ink_begin(const char *text,int chat) {
    QTokens t;
    if (q_tokens(&t,server_context)) return -2;
    int bad=chat ? chat_tokens(&t,text) : q_text(&t,text);
    int n=t.count;
    if (bad || !n) { q_tokens_free(&t); return -1; }
    begin_lookup(server,&t);
    InkPrefix *p=server->prefix;
    cached=0;
    if (p && p->count) {
        if (p->count<n && !memcmp(t.ids,p->ids,p->count*sizeof(int))) cached=p->count;
        prefix_rows(server,cached);
        p->count=0;
    }
    server->pos=cached;
    for (int v=0;v<48;v++) {
        float *h=server->cache[v].history;
        if (cached) memcpy(h,p->history[v],sizeof(p->history[v]));
        else memset(h,0,sizeof(server->cache[v].history));
    }
    for (int i=cached;i<n;i++) {
        // Leave the last row for the current logits and sampling settings.
        if (p && i==n-1 && i) {
            if (cached!=i) {
                memcpy(p->ids,t.ids,i*sizeof(int));
                for (int v=0;v<48;v++)
                    memcpy(p->history[v],server->cache[v].history,sizeof(p->history[v]));
            }
            p->count=i;
        }
        predicted=step(server,t.ids[i],i==n-1);
        if (predicted<0) { n=-2; break; }
    }
    q_tokens_free(&t);
    previous=-1;
    return n;
}

static const char *ink_piece(void *model,int row,size_t *len) {
    (void)model;
    const char *p=q_piece(row);
    *len=strlen(p);
    return p;
}

int ink_next(const char **piece,int *marker,const Sampling *sampling,int remaining) {
    if (previous>=0) predicted=sampling->guide ? step(server,previous,1) : advance(server,previous,remaining);
    if (predicted<0) return -1;
    if (sampling->guide) {
        // Only ordinary BPE pieces can contribute to the guided JSON.
        unsigned rng=0;
        predicted=sample_row(sampling,&rng,server->logits,199998,ink_piece,NULL);
        if (predicted<0) return -1;
    }
    previous=predicted;
    if (predicted==200006 || predicted==199999) return 0;
    if (predicted==200008) *marker=Q_THINK;
    if (predicted==200010 || predicted==200004) *marker=Q_THINK_END;
    *piece=predicted<199998 ? q_piece(predicted) : "";
    return 1;
}
