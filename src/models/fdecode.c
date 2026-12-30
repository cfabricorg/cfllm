#include "../experts.h"
// CPU reference for one causal position. Matrix rows and heads are
// independent, the sequence of residual and cache updates is ordered.
#include "../kernels/fcuda.h"
#include "qwen4.h"
#include "../kernels/dense.h"
#include "../kernels/qwen4.h"
#include "../kernels/ggml.h"
#include "../kernels/ggdot.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>

extern float cf_dot(const float *,const float *,int);

// Optional phase timing for the CPU prefill chunk, enabled with CF_PHASE.
// Accumulates over a prompt and reports once per chunk, so the split
// between projections, attention and the rest is measured rather than
// inferred from dispatch counts.
static int phase_on(void) {
    static int cached=-1;
    if (cached<0) {
        const char *e=getenv("CF_PHASE");
        cached=e && *e && strcmp(e,"0");
    }
    return cached;
}

static double phase_gemm[3];  // pack, rows, scatter wall time
static double phase_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return ts.tv_sec+ts.tv_nsec*1e-9;
}


typedef struct {
    const FlashMatrix *m;
    const float *x;
    float *out;
    const int *ids;
    int n,step,shared;
    int nact;   // activations when shared (0 means the classic 4)
    const float *table;
} Rows;

static void rows(void *arg,int lane,int lanes) {
    Rows *r=arg;
    const FlashMatrix *m=r->m;
    float row[32768];
    int count=m->rows*r->n;
    for (int i=count*lane/lanes;i<count*(lane+1)/lanes;i++) {
        int j=i/m->rows, slice=r->ids ? r->ids[j] : j;
        const unsigned char *src=m->data+((long)slice*m->rows+i%m->rows)*m->stride;
        // Stream ahead: weight rows are read once per tile, so DRAM
        // latency must be hidden by prefetching upcoming rows.
        if (i%m->rows+48<m->rows) {
            gg_prefetch(src+48L*m->stride);
            gg_prefetch(src+48L*m->stride+64);
        }
        if (r->table) {
            for (int t=0;t<r->nact;t++)
                r->out[t*m->rows+i]=gg_q1_dot(src,m->cols,r->table+t*4*m->cols);
            continue;
        }
        if (gg_dot_supported(m->type,m->cols)) {
            // Fused packed dot: no FP32 row materialization. The shared
            // prefill tile dequantizes each packed block once per group
            // of four activations (gg_dot4, or eight with AVX-512 gg_dot8); the packed row stays in L1
            // across groups, so weight traffic is once per row per tile
            // regardless of tile width.
            if (r->shared) {
                int nact=r->nact>0 ? r->nact : 4;
                for (int t0=0;t0<nact;) {
                    if (nact-t0>=8) {
                        float dots[8];
                        gg_dot8(src,m->type,r->x+(long)t0*m->cols,m->cols,dots);
                        for (int t=0;t<8;t++) r->out[(t0+t)*m->rows+i]=dots[t];
                        t0+=8;
                    } else if (nact-t0>=4) {
                        float dots[4];
                        gg_dot4(src,m->type,r->x+(long)t0*m->cols,m->cols,dots);
                        for (int t=0;t<4;t++) r->out[(t0+t)*m->rows+i]=dots[t];
                        t0+=4;
                    } else {
                        r->out[t0*m->rows+i]=gg_dot(src,m->type,r->x+(long)t0*m->cols,m->cols);
                        t0++;
                    }
                }
            } else r->out[i]=gg_dot(src,m->type,r->x+j*r->step,m->cols);
            continue;
        }
        const float *w=(const float *)src;
        if (m->type!=GG_F32) {
            if ((m->type!=GG_F16 && m->type!=GG_BF16) ||
                !gg_f16_expand(src,row,m->cols,m->type==GG_BF16))
                gg_unpack(src,m->type,row,m->cols);
            w=row;
        }
        if (r->shared) {
            int nact=r->nact>0 ? r->nact : 4;
            for (int t=0;t<nact;t++)
                r->out[t*m->rows+i]=gg_f32_dot(w,r->x+(long)t*m->cols,m->cols);
        } else r->out[i]=gg_f32_dot(w,r->x+j*r->step,m->cols);
    }
}

// Bound the lookup workspace even for a long prefill chunk. A failed
// allocation falls back to the ordinary unpacked reference path.
static void host_rows(Rows *r) {
    const FlashMatrix *m=r->m;
    if (m->type==GG_Q1_0 && r->n==1 && !r->ids) {
        int n=r->shared ? (r->nact ? r->nact : 4) : 1;
        float *table=malloc(4L*m->cols*(n<4 ? n : 4)*sizeof(float));
        if (table) {
            Rows tile=*r;
            tile.table=table;
            for (int i=0;i<n;i+=4) {
                tile.nact=n-i<4 ? n-i : 4;
                tile.out=r->out+i*m->rows;
                for (int t=0;t<tile.nact;t++)
                    gg_q1_table(r->x+(i+t)*m->cols,m->cols,table+t*4*m->cols);
                q_parallel(rows,&tile);
            }
            free(table);
            return;
        }
    }
    q_parallel(rows,r);
}

// Ternary projections use the same per-token signed activation on every
// output row. The dense layouts leave the expert scratch idle.
typedef struct {
    const FlashMatrix *m;
    const signed char *q;
    float *out,scale[4];
    int count;
} TernaryRows;

static void ternary_matrix(TernaryRows *r,int lane,int lanes) {
    const FlashMatrix *m=r->m;
    int start=m->rows*lane/lanes,end=m->rows*(lane+1)/lanes;
    if (start<end)
        gg_ternary(m->data+(long)start*m->stride,r->q,r->out+start,r->scale,
                   m->cols,m->rows,end-start,r->count);
}

static void ternary_rows(void *arg,int lane,int lanes) {
    TernaryRows *group=arg;
    for (int i=0;i<3 && group[i].m;i++) ternary_matrix(group+i,lane,lanes);
}

// Q/K/V and gate/up share an input. Quantize once and submit all their
// rows together. The second and third matrix, when both present, have
// the same output width. Each matrix keeps its own trailing scale.
static void ternary(FlashState *s,const float *x,int count,const FlashMatrix *m,float *out,
                    const FlashMatrix *n,float *y,const FlashMatrix *v,float *z) {
    signed char *q=(signed char *)s->w->experts;
    if (s->gpu) {
        FAddr a[]={(FAddr)x,(FAddr)q,(FAddr)s->w->scores,m->cols};
        fg_launch(s,FQUANT,count,256,a,sizeof(a));
        FAddr b[]={fg_weight(s,m->data),(FAddr)q,(FAddr)s->w->scores,(FAddr)out,
                   m->rows,m->cols,count==4,n ? fg_weight(s,n->data) : 0,(FAddr)y,
                   n ? n->rows : 0,v ? fg_weight(s,v->data) : 0,(FAddr)z};
        int rows=m->rows+(n ? n->rows : 0)+(v ? v->rows : 0);
        fg_launch(s,FTERNARY,(rows+3)/4,128,b,sizeof(b));
        return;
    }
    TernaryRows group[]={{m,q,out,{0},count},{n,q,y,{0},count},{v,q,z,{0},count}};
    for (int t=0;t<count;t++,x+=m->cols,q+=m->cols) {
        float peak=1e-5f;
        for (int j=0;j<m->cols;j++) if (fabsf(x[j])>peak) peak=fabsf(x[j]);
        float factor=127.f/peak;
        for (int j=0;j<m->cols;j++) q[j]=(signed char)((x[j]*factor+12582912.f)-12582912.f);
        for (int i=0;i<3 && group[i].m;i++) {
            const FlashMatrix *w=group[i].m;
            float scale;
            memcpy(&scale,w->data+(long)w->stride*w->rows,4);
            group[i].scale[t]=scale*(1.f/factor);
        }
    }
    q_parallel(ternary_rows,group);
}

static void project_gpu(FlashState *s,const FlashMatrix *m,const float *x,float *out,int n,int step,const int *ids) {
    FAddr data=fg_weight(s,m->data);
    if (m->type==GG_Q1_0 && n==1 && !ids) {
        FAddr a[]={data,(FAddr)x,(FAddr)out,m->rows,m->cols,0};
        fg_launch(s,FBINARY,(m->rows+7)/8,128,a,sizeof(a));
    } else if (m->type==GG_Q8_0 || m->type==GG_Q4_K || m->type==GG_Q5_K || m->type==GG_Q6_K) {
        FAddr a[]={data,(FAddr)x,(FAddr)out,m->rows,m->cols,n,(FAddr)ids,step};
        int op=m->type==GG_Q8_0 ? FQ8 : m->type==GG_Q4_K ? FSQ4 : m->type==GG_Q5_K ? FSQ5 : FSQ6;
        if (op==FSQ4 && !(m->rows%8) && m->rows*n>=4096 &&
            (n==1 || m->rows==1536 || m->rows==2048)) {
            fg_launch(s,FDUAL,m->rows*n/8,128,a,sizeof(a));
        } else fg_launch(s,op,(m->rows*n+3)/4,128,a,sizeof(a));
    } else {
        FAddr a[]={data,(FAddr)x,(FAddr)out,m->type,m->rows,m->cols,m->stride,step,n,
                   (FAddr)ids};
        fg_launch(s,FPROJECT,(m->rows*n+3)/4,128,a,sizeof(a));
    }
}

static void project(FlashState *s,const FlashMatrix *m,const float *x,float *out,int n,int step,int routed) {
    if (m->type==FLASH_I2_S) { ternary(s,x,1,m,out,NULL,NULL,NULL,NULL); return; }
    const int *ids=routed ? s->w->ids : NULL;
    if (s->gpu) {
        project_gpu(s,m,x,out,n,step,ids);
        return;
    }
    if (s->linear) {
        // Here n counts different matrix slices, not prompt rows.
        for (int i=0;i<n;i++) {
            int slice=ids ? ids[i] : i;
            if (s->failed || slice<0 || slice>=m->slices ||
                s->linear(m->type,m->data+(long)slice*m->rows*m->stride,NULL,1,
                          m->rows,m->cols,x+i*step,out+i*m->rows,1)) {
                s->failed=1;
                memset(out,0,n*m->rows*sizeof(float));
                break;
            }
        }
        return;
    }
    Rows r={m,x,out,ids,n,step};
    host_rows(&r);
}

typedef struct {
    const float *x,*weight;
    float *y;
    int count,stride,cols;
    float eps;
} NormJob;

static void norm_rows(void *arg,int lane,int lanes) {
    NormJob *j=arg;
    for (int i=j->count*lane/lanes;i<j->count*(lane+1)/lanes;i++)
        cf_rms_row(j->x+i*j->stride,j->weight,j->y+i*j->stride,j->cols,j->eps);
}

static void norm(FlashState *s,const float *x,const FlashMatrix *m,float *y,int count,int stride) {
    if (s->gpu) {
        FAddr a[]={(FAddr)x,fg_weight(s,m->data),(FAddr)y,m->cols,stride,fg_float(s->model->shape->eps)};
        fg_launch(s,FNORM,count,256,a,sizeof(a));
        return;
    }
    // Metal tiles contain at most eight positions. Waking the CPU pool
    // for these norms costs more than running them on the submitting core.
    if (count>=8 && !s->metal) {
        NormJob j={x,(const float *)m->data,y,count,stride,m->cols,s->model->shape->eps};
        q_parallel(norm_rows,&j);
        return;
    }
    for (int i=0;i<count;i++)
        cf_rms_row(x+i*stride,(const float *)m->data,y+i*stride,m->cols,s->model->shape->eps);
}

static void add(FlashState *s,float *x,const float *y,int n) {
    if (s->gpu) {
        FAddr a[]={(FAddr)x,fg_weight(s,y),n,0,0,0,0};
        fg_launch(s,FVEC,(n+255)/256,256,a,sizeof(a));
        return;
    }
    for (int i=0;i<n;i++) x[i]+=y[i];
}

typedef struct {
    float *gate,*up;
    int n,relu2;
} ActJob;

static void act_rows(void *arg,int lane,int lanes) {
    ActJob *j=arg;
    for (int i=j->n*lane/lanes;i<j->n*(lane+1)/lanes;i++) {
        float a=j->gate[i];
        j->gate[i]=j->relu2 ? (a>0 ? (a*a)*j->up[i] : 0) : a/(1+expf(-a))*j->up[i];
    }
}

static void activate(FlashState *s,float *gate,const float *up,int n) {
    int relu2=s->model->shape->family==FLASH_BITNET;
    if (s->gpu) {
        FAddr a[]={(FAddr)gate,(FAddr)up,n,relu2 ? 5 : 1,0,0,0};
        fg_launch(s,FVEC,(n+255)/256,256,a,sizeof(a));
        return;
    }
    if (n>=4096 || relu2) {
        ActJob j={gate,(float *)up,n,relu2};
        q_parallel(act_rows,&j);
        return;
    }
    for (int i=0;i<n;i++) gate[i]=gate[i]/(1+expf(-gate[i]))*up[i];
}

// Bias affects selection only. Visit IDs in order to break equal scores.
static void choose_route(float *scores,const float *bias,int *ids,float *prob,int n,int count,
                         const unsigned char *drop) {
    float high=-INFINITY;
    for (int j=0;j<n;j++) if ((!drop || !drop[j]) && scores[j]>high) high=scores[j];
    for (int j=0;j<n;j++) scores[j]=bias ? 1/(1+expf(-scores[j])) : expf(scores[j]-high);
    float sum=0;
    for (int i=0;i<count;i++) {
        int best=-1;
        float top=0;
        for (int j=0;j<n;j++) {
            if (scores[j]<0 || (drop && drop[j])) continue;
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

void flash_route(float *scores,const float *bias,int *ids,float *prob,int n,int count) {
    choose_route(scores,bias,ids,prob,n,count,NULL);
}

static void route(FlashState *s,const FlashLayer *b,int n) {
    if (s->gpu) {
        FlashWork *w=s->w;
        FAddr a[]={(FAddr)w->scores,fg_weight(s,b->bias.data),(FAddr)w->ids,(FAddr)w->prob,b->router.rows,n};
        fg_launch(s,FROUTE,1,32,a,sizeof(a));
        return;
    }
    FlashWork *w=s->w;
    int layer=b-s->model->layer;
    choose_route(w->scores,(const float *)b->bias.data,w->ids,w->prob,b->router.rows,n,
                 expert_policy.masked[layer] ? expert_policy.drop[layer] : NULL);
}

static void combine(FlashState *s,int n,int width,int shared) {
    if (s->gpu) {
        FlashWork *w=s->w;
        FAddr a[]={(FAddr)w->out,(FAddr)w->experts,width,2,(FAddr)w->prob,n,shared};
        fg_launch(s,FVEC,(width+255)/256,256,a,sizeof(a));
        return;
    }
    FlashWork *w=s->w;
    for (int j=0;j<width;j++) {
        float a=0;
        for (int i=0;i<n;i++) a+=w->prob[i]*w->experts[i*width+j];
        w->out[j]=a+(shared ? w->out[j] : 0);
    }
}

// Both matrices have identical output axes and independent packed
// formats. Each lane owns the same row range through the activation.
// This saves one wakeup and join per separate gate/up pair on CPU.
static void gated_rows(void *arg,int lane,int lanes) {
    Rows *pair=arg;
    rows(pair,lane,lanes);
    rows(pair+1,lane,lanes);
    int n=pair->n*pair->m->rows;
    for (int i=n*lane/lanes;i<n*(lane+1)/lanes;i++) {
        float a=pair[0].out[i];
        pair[0].out[i]=a/(1+expf(-a))*pair[1].out[i];
    }
}

static void gated(FlashState *s,const FlashMatrix *gate,const FlashMatrix *up,int n) {
    FlashWork *w=s->w;
    int gemma=s->model->shape->family==FLASH_GEMMA3;
    if (gate->type==FLASH_I2_S) {
        ternary(s,w->h,1,gate,w->gate,up,w->up,NULL,NULL);
        activate(s,w->gate,w->up,gate->rows);
    } else if (s->gpu || s->linear || gemma || gate->type==GG_Q1_0 || up->type==GG_Q1_0) {
        project(s,gate,w->h,w->gate,n,0,gate->slices>1);
        project(s,up,w->h,w->up,n,0,gate->slices>1);
        if (gemma) cf_geglu(w->gate,w->up,gate->rows*n);
        else activate(s,w->gate,w->up,gate->rows*n);
    } else {
        const int *ids=gate->slices>1 ? w->ids : NULL;
        Rows pair[]={{gate,w->h,w->gate,ids,n,0},{up,w->h,w->up,ids,n,0}};
        q_parallel(gated_rows,pair);
    }
}

static int glm_gated(FlashState *s,const FlashLayer *b,const float *x,float *y,const int *ids,int rows) {
    if (!s->gpu || s->model->shape->family!=FLASH_GLM ||
        b->eg.type!=GG_Q4_K || b->eu.type!=GG_Q4_K) return 0;
    FAddr a[]={fg_weight(s,b->eg.data),fg_weight(s,b->eu.data),(FAddr)x,(FAddr)y,(FAddr)ids};
    fg_launch(s,FGLU,rows*1536,128,a,sizeof(a));
    return 1;
}

static void feed(FlashState *s,const FlashLayer *b) {
    FlashWork *w=s->w;
    if (s->metal) {
        s->failed=s->metal->feed(b,w->h,w->out,1);
        return;
    }
    if (b->down.data) {
        if (b->gate.data) {
            gated(s,&b->gate,&b->up,1);
        } else {
            project(s,&b->up,w->h,w->gate,1,0,0);
            activate(s,w->gate,w->gate+b->down.cols,b->down.cols);
        }
        if (b->ffn_sub.data) norm(s,w->gate,&b->ffn_sub,w->gate,1,0);
        project(s,&b->down,w->gate,w->out,1,0,0);
    }
    if (!b->router.data) return;
    int count=expert_policy.top ? expert_policy.top : b->bias.data ? 4 : 8;
    if (count>8 || b->router.rows-expert_policy.masked[b-s->model->layer]<count) {
        s->failed=1;
        return;
    }
    project(s,&b->router,w->h,w->scores,1,0,0);
    if (s->failed) return;
    route(s,b,count);
    int staged=s->ffn!=NULL;
    if (staged) {
        const FlashMatrix *matrix[]={&b->eg,&b->eu,&b->ed};
        for (int i=0;i<count;i++) {
            LinearWeight weights[3];
            for (int j=0;j<3;j++) {
                const FlashMatrix *m=matrix[j];
                const void *slice=m->data+(long)w->ids[i]*m->rows*m->stride;
                weights[j]=(LinearWeight){m->type,slice,NULL,1};
            }
            int rc=s->ffn(weights,b->ed.rows,b->ed.cols,1,w->h,NULL,0,0,0,
                          w->experts+i*b->ed.rows);
            if (rc<0) { s->failed=1; return; }
            if (!rc) { staged=0; break; }
        }
    }
    if (!staged) {
        if (!glm_gated(s,b,w->h,w->gate,w->ids,1)) gated(s,&b->eg,&b->eu,count);
        project(s,&b->ed,w->gate,w->experts,count,b->ed.cols,1);
    }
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
    if (s->gpu) {
        int half=s->model->shape->rot/2;
        FAddr a[]={(FAddr)x,(FAddr)s->angles,half,count,step,adjacent,0};
        fg_launch(s,FROPE,(half*count+127)/128,128,a,sizeof(a));
        return;
    }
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

// Batched CPU rotary across tile positions: angles holds one rot
// row per position, so no per-position s->angle staging is needed.
typedef struct {
    float *x;
    const float *angles;
    int rot,heads,step,adjacent,npos;
} RotMulti;

static void rot_multi_rows(void *arg,int lane,int lanes) {
    RotMulti *j=arg;
    int half=j->rot/2,total=j->npos*j->heads;
    for (int idx=total*lane/lanes;idx<total*(lane+1)/lanes;idx++) {
        int i=idx/j->heads,h=idx%j->heads;
        float *x=j->x+((long)i*j->heads+h)*j->step;
        const float *ang=j->angles+(long)i*j->rot;
        if (!j->adjacent) cf_rotate_halves(x,ang,half);
        else for (int t=0;t<half;t++) {
            float a=x[2*t],b=x[2*t+1],c=ang[t],d=ang[half+t];
            x[2*t]=c*a-d*b;
            x[2*t+1]=c*b+d*a;
        }
    }
}

static void rotate_positions(FlashState *s,float *x,const float *angles,int npos,
                             int heads,int step,int adjacent) {
    RotMulti j={x,angles,s->model->shape->rot,heads,step,adjacent,npos};
    q_parallel(rot_multi_rows,&j);
}

typedef struct {
    const FlashShape *shape;
    FlashWork *w;
    const unsigned short *cache;
    int visible;
} Attend;

static void unpack_f16(const unsigned char *src,float *out,int n) {
    if (!gg_f16_expand(src,out,n,0)) gg_unpack(src,GG_F16,out,n);
}

// One KV-head group at one query position: every q head sharing a KV
// head is scored and mixed from a single unpack of that KV row. The
// cache stores kv rows, so the per-q-head loop read and unpacked the
// same row heads/kv times (4x on Sophon, 8x on Qwen3-Coder).
static void attend_group(const FlashShape *p,const unsigned short *cache,int stride,
                         const float *qbase,int qstep,int outstep,int kg,
                         int first,int visible,float scale,float *out) {
    int d=p->head,g=p->heads/p->kv,hybrid=p->family==FLASH_HYBRID;
    float peak[16],mass[16],y[16][256];
    int k,j;
    for (k=0;k<g;k++) {
        peak[k]=-INFINITY; mass[k]=0;
        for (j=0;j<d;j++) y[k][j]=0;
    }
    const float *qgroup=qbase+(long)kg*g*qstep;
    for (int t=first;t<visible;t++) {
        const unsigned short *row=cache+(long)t*stride;
        gg_attend_row(qgroup,qstep,g,d,row+kg*d,row+p->kv*d+kg*d,
                      scale,peak,mass,&y[0][0],256);
    }
    for (k=0;k<g;k++) {
        float *o=out+(long)(kg*g+k)*outstep;
        const float *q=qbase+(long)(kg*g+k)*qstep;
        for (j=0;j<d;j++) {
            float val=y[k][j]/mass[k];
            if (hybrid) val/=1+expf(-q[d+j]);
            o[j]=val;
        }
    }
}

// GLM scores the normalized latent after absorbing K_B into Q. The
// non-rotary dot and rotary dot share one softmax. V_B follows the sum.
static void heads(void *arg,int lane,int lanes) {
    Attend *a=arg;
    const FlashShape *p=a->shape;
    FlashWork *w=a->w;
    int mla=p->family==FLASH_GLM,d=mla ? 512 : p->head;
    int stride=mla ? 576 : 2*p->kv*d;
    float scale=1/sqrtf(p->family==FLASH_GEMMA3 && p->layers==62 ? p->width/p->heads : p->head);
    if (mla) {
        for (int h=lane;h<p->heads;h+=lanes) {
            float *q=w->tmp+h*d;
            float *y=w->a+h*d;
            float peak=-INFINITY,mass=0;
            memset(y,0,d*sizeof(float));
            for (int t=0;t<a->visible;t++) {
                const unsigned short *k=a->cache+(long)t*stride;
                float key[576];
                unpack_f16((const unsigned char *)k,key,576);
                float z=gg_f32_dot(q,key,d);
                z+=gg_f32_dot(w->q+h*256+192,key+512,64);
                z*=scale;
                float high=z>peak ? z : peak;
                float old=expf(peak-high),weight=expf(z-high);
                mass=mass*old+weight;
                peak=high;
                gg_fmadd_into(y,key,old,weight,d);
            }
            for (int j=0;j<d;j++) y[j]/=mass;
        }
        return;
    }
    int g=p->heads/p->kv;
    int qstep=d*(p->family==FLASH_HYBRID ? 2 : 1);
    if (g>16 || d>256) {
        // Fallback for shapes outside the grouped tile.
        for (int h=lane;h<p->heads;h+=lanes) {
            int offset=h/g*d;
            float *q=w->q+(long)h*qstep;
            float *y=w->a+(long)h*d;
            float peak=-INFINITY,mass=0;
            memset(y,0,(size_t)d*sizeof(float));
            for (int t=0;t<a->visible;t++) {
                const unsigned short *k=a->cache+(long)t*stride+offset;
                float key[256],v[256];
                unpack_f16((const unsigned char *)k,key,d);
                unpack_f16((const unsigned char *)(k+p->kv*d),v,d);
                float z=gg_f32_dot(q,key,d)*scale;
                float high=z>peak ? z : peak;
                float old=expf(peak-high),weight=expf(z-high);
                mass=mass*old+weight;
                peak=high;
                gg_fmadd_into(y,v,old,weight,d);
            }
            for (int j=0;j<d;j++) {
                y[j]/=mass;
                if (p->family==FLASH_HYBRID) y[j]/=1+expf(-q[d+j]);
            }
        }
        return;
    }
    for (int kg=lane;kg<p->kv;kg+=lanes)
        attend_group(p,a->cache,stride,w->q,qstep,d,kg,0,a->visible,scale,w->a);
}

// Both prompt tiles and decode choose the span count from the visible
// length, so the same position always has the same reduction order.
static void glm_attend(FlashState *s,const float *latent,const float *q,
                       unsigned short *cache,float *out,int visible) {
    int schedule=fg_schedule(s->model->shape,visible);
    int parts=schedule==2 ? 32 : schedule ? 16 : 1;
    if (schedule==2) {
        FAddr args[]={(FAddr)latent,(FAddr)q,(FAddr)cache,(FAddr)s->partial,
                      visible,fg_float(0.0625f),parts};
        fg_launch(s,FMLAPAIR,10*parts/4,128,args,sizeof(args));
    } else {
        FAddr args[]={(FAddr)latent,(FAddr)q,(FAddr)cache,(FAddr)(parts>1 ? s->partial : out),
                      visible,20,1,512,512,fg_float(0.0625f),parts};
        fg_launch(s,FMLA,5*parts,128,args,sizeof(args));
    }
    if (parts>1) {
        FAddr merge[]={(FAddr)s->partial,0,(FAddr)out,parts,20,512,512};
        fg_launch(s,FMERGE,80,128,merge,sizeof(merge));
    }
}

static void dense_attend(FlashState *s,unsigned short *cache,float *q,float *key,float *v,float *out,int pos) {
    const FlashShape *p=s->model->shape;
    int k=p->kv*p->head,stride=2*k;
    FAddr store[]={(FAddr)(cache+(long)pos*stride),(FAddr)key,(FAddr)v,k,stride};
    fg_launch(s,FSTORE,(stride+255)/256,256,store,sizeof(store));
    int d=p->head;
    int parts=pos<fg_window(p) ? 1 : s->parts;
    int step=d*(p->family==FLASH_HYBRID ? 2 : 1);
    FAddr args[]={(FAddr)q,0,(FAddr)cache,
                  (FAddr)(parts>1 ? s->partial : out),pos+1,p->heads,p->kv,d,step,
                  fg_float(1/sqrtf(p->head)),parts};
    fg_launch(s,FATTEND,(p->heads*parts+3)/4,128,args,sizeof(args));
    if (parts>1) {
        FAddr merge[]={(FAddr)s->partial,(FAddr)q,(FAddr)out,parts,p->heads,d,step};
        fg_launch(s,FMERGE,(p->heads*d+127)/128,128,merge,sizeof(merge));
    }
}

static void attend(FlashState *s,unsigned short *cache) {
    const FlashShape *p=s->model->shape;
    FlashWork *w=s->w;
    int mla=p->family==FLASH_GLM,k=mla ? 576 : p->kv*p->head;
    int stride=mla ? k : 2*k;
    if (s->gpu) {
        if (mla) {
            FAddr store[]={(FAddr)(cache+(long)s->pos*stride),(FAddr)w->k,(FAddr)w->v,k,stride};
            fg_launch(s,FSTORE,(stride+255)/256,256,store,sizeof(store));
            glm_attend(s,w->tmp,w->q,cache,w->a,s->pos+1);
            return;
        }
        dense_attend(s,cache,w->q,w->k,w->v,w->a,s->pos);
        return;
    }
    {
        unsigned short *dst=cache+(long)s->pos*stride;
        if (gg_f16_pack(w->k,dst,k)) gg_f16_pack(w->v,dst+k,k);
        else for (int i=0;i<stride;i++) dst[i]=narrow(i<k ? w->k[i] : w->v[i-k]);
    }
    Attend a={p,w,cache,s->pos+1};
    if (s->window && a.visible>s->window) {
        a.cache+=(long)(a.visible-s->window)*stride;
        a.visible=s->window;
    }
    // Short Metal chats can avoid the pool entirely until the KV scan grows.
    if (s->metal && a.visible<=32) heads(&a,0,1);
    else q_parallel(heads,&a);
}

// Packed K/V rows for a whole prompt chunk, one dispatch instead of one
// per position.
typedef struct {
    const FlashShape *p;
    unsigned short *cache;
    const float *kall,*vall;
    int n,start,stride,width;
} PackKv;

static void pack_kv_rows(void *arg,int lane,int lanes) {
    PackKv *j=arg;
    for (int i=lane;i<j->n;i+=lanes) {
        unsigned short *dst=j->cache+(long)(j->start+i)*j->stride;
        const float *k=j->kall+(long)i*j->width;
        const float *v=j->vall+(long)i*j->width;
        if (gg_f16_pack(k,dst,j->width)) gg_f16_pack(v,dst+j->width,j->width);
        else for (int x=0;x<j->stride;x++)
            dst[x]=narrow(x<j->width ? k[x] : v[x-j->width]);
    }
}

// Chunk attention: one task per (position, KV head). Each task scans the
// visible cache once for its KV head and produces every q head that
// shares it, so the cache row is unpacked once per group instead of once
// per q head, and the whole chunk costs one dispatch per layer.
typedef struct {
    const FlashShape *p;
    const unsigned short *cache;
    const float *qall;
    float *aall;
    int n,start,stride,window;
    float scale;
} ChunkAttn;

static void chunk_attn_rows(void *arg,int lane,int lanes) {
    ChunkAttn *c=arg;
    const FlashShape *p=c->p;
    int d=p->head,h=p->heads*d;
    int tasks=c->n*p->kv;
    for (int idx=lane;idx<tasks;idx+=lanes) {
        int pi=idx/p->kv,kg=idx%p->kv;
        int visible=c->start+pi+1;
        int first=0;
        if (c->window && visible>c->window) first=visible-c->window;
        attend_group(p,c->cache,c->stride,c->qall+(long)pi*h,d,d,kg,
                     first,visible,c->scale,c->aall+(long)pi*h);
    }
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
        if (s->metal) {
            if (s->metal->qkv(b,w->h,w->q,w->k,w->v,1)) { s->failed=1; return; }
        } else if (b->q.type==FLASH_I2_S) ternary(s,w->h,1,&b->q,w->q,&b->k,w->k,&b->v,w->v);
        else {
            project(s,&b->q,w->h,w->q,1,0,0);
            project(s,&b->k,w->h,w->k,1,0,0);
            project(s,&b->v,w->h,w->v,1,0,0);
        }
        if (b->qb.data) {
            add(s,w->q,(const float *)b->qb.data,b->qb.cols);
            add(s,w->k,(const float *)b->kb.data,b->kb.cols);
            add(s,w->v,(const float *)b->vb.data,b->vb.cols);
        }
        if (b->qn.data) {
            norm(s,w->q,&b->qn,w->q,p->heads,step);
            norm(s,w->k,&b->kn,w->k,p->kv,p->head);
        }
        rotate(s,w->q,p->heads,step,p->family==FLASH_REKA || p->family==FLASH_LLAMA3 || p->family==FLASH_FALCON);
        rotate(s,w->k,p->kv,p->head,p->family==FLASH_REKA || p->family==FLASH_LLAMA3 || p->family==FLASH_FALCON);
        attend(s,cache);
        if (b->attn_sub.data) norm(s,w->a,&b->attn_sub,w->a,1,0);
        project(s,&b->o,w->a,w->out,1,0,0);
    }
}

typedef struct {
    const FlashLayer *b;
    const float *x,*rates,*logits;
    float *state,*target,*out;
    int pos;
} DeltaJob;

// Convolution has finished for all shared query and key channels.
// Heads own disjoint state matrices, including in-place decode.
static void delta_heads(void *arg,int lane,int lanes) {
    DeltaJob *job=arg;
    const FlashLayer *b=job->b;
    for (int h=lane;h<b->decay.cols;h+=lanes) {
        const float *q=job->x+h%16*128,*k=q+2048;
        float beta=1/(1+expf(-job->rates[h]));
        float alpha=job->logits[h]+((const float *)b->dt.data)[h];
        float soft=alpha>20 ? alpha : log1pf(expf(alpha));
        float decay=expf(soft*((const float *)b->decay.data)[h]);
        float *state=job->state+h*128*128;
        if (!job->pos) memset(state,0,128*128*sizeof(float));
        cf_flash_delta(q,k,job->x+4096+h*128,state,job->target+h*128*128,
                       job->out+h*128,decay,beta);
    }
}

// A normal step updates in place. Verification keeps its intermediate
// states by writing each position into a different buffer.
static void delta_step(FlashState *s,const FlashLayer *b,float *x,const float *rates,
                       const float *logits,float *history,float *next,float *out,int pos) {
    int n=b->decay.cols,channels=b->conv.rows;
    float *state=history+3*channels,*target=next+3*channels;
    if (s->gpu) {
        FAddr conv[]={(FAddr)x,fg_weight(s,b->conv.data),(FAddr)history,pos,channels,(FAddr)next};
        fg_launch(s,FCONV,(channels+255)/256,256,conv,sizeof(conv));
        FAddr delta[]={(FAddr)x,(FAddr)rates,fg_weight(s,b->dt.data),fg_weight(s,b->decay.data),
                       (FAddr)state,(FAddr)out,n,pos,(FAddr)target,(FAddr)logits};
        fg_launch(s,FDELTA,n*32,128,delta,sizeof(delta));
    } else {
        const float *filter=(const float *)b->conv.data;
        for (int i=0;i<channels;i++) {
            float *p=history+3*i;
            if (!pos) p[0]=p[1]=p[2]=0;
            float v=cf_dot(p,filter+4*i,3)+x[i]*filter[4*i+3];
            float *r=next+3*i;
            r[0]=p[1]; r[1]=p[2]; r[2]=x[i];
            x[i]=v/(1+expf(-v));
        }
        DeltaJob job={b,x,rates,logits,state,target,out,pos};
        q_parallel(delta_heads,&job);
    }
}

// Qwen3.5 GGUF concatenates Q/K/V followed by the optional gate, and
// beta followed by alpha. Both representations feed the same recurrence.
static void recurrent(FlashState *s,const FlashLayer *b,float *history,float *next) {
    FlashWork *w=s->w;
    int n=b->decay.cols,channels=b->conv.rows;
    if (s->metal) {
        s->failed=s->metal->recurrent(b,w->h,w->out,history,&next,s->pos,1,s->metal_workspace);
        return;
    }
    float *x=w->q,*ba=w->scores,*gate=x+channels;
    project(s,&b->q,w->h,x,1,0,0);
    if (b->z.data) project(s,&b->z,w->h,gate,1,0,0);
    project(s,&b->beta,w->h,ba,1,0,0);
    if (b->alpha.data) project(s,&b->alpha,w->h,ba+n,1,0,0);
    delta_step(s,b,x,ba,ba+n,history,next,w->a,s->pos);
    norm(s,w->a,&b->qn,w->a,n,128);
    activate(s,gate,w->a,n*128);
    project(s,&b->o,gate,w->out,1,0,0);
}

// Four consecutive GLM prompt positions share the decode workspace.
// Cache layout and attention visibility stay identical to four steps.
typedef struct {
    float x[4*2048],h[4*2048],out[4*2048];
    float q[4*5120],k[4*576],latent[4*10240],att[4*10240],heads[4*5120];
    float gate[4*10240],up[4*10240],experts[16*2048],scores[4*64],prob[16];
    int ids[16];
} FlashTile;
typedef char TileFits[sizeof(FlashTile)<=sizeof(FlashWork) ? 1 : -1];

static int glm_tile(const FlashState *s) {
    return s->gpu && s->model->shape->family==FLASH_GLM;
}

int flash_can_tile(const FlashState *s) {
    if (s->gpu) return glm_tile(s) || ((s->model->yarn_gain || s->model->hist[FLASH_I2_S]) && flash_can_verify(s));
    return !s->image && ((s->metal && s->cap>=4) || flash_can_verify(s));
}

static void four_project(FlashState *s,const FlashMatrix *m,const float *x,float *out,int step) {
    if (m->type==FLASH_I2_S) { ternary(s,x,4,m,out,NULL,NULL,NULL,NULL); return; }
    if (!s->gpu) {
        if (s->linear) {
            if (s->linear(m->type,m->data,NULL,1,m->rows,m->cols,x,out,4)) s->failed=1;
        } else {
            Rows r={m,x,out,NULL,1,0,1};
            host_rows(&r);
        }
        return;
    }
    FAddr data=fg_weight(s,m->data);
    if (m->type==GG_Q1_0 && m->slices==1) {
        FAddr a[]={data,(FAddr)x,(FAddr)out,m->rows,m->cols,1};
        fg_launch(s,FBINARY,(m->rows+3)/4,128,a,sizeof(a));
    } else if (m->type==GG_Q8_0) {
        FAddr a[]={data,(FAddr)x,(FAddr)out,m->rows,m->cols,m->slices,step ? step : m->cols};
        fg_launch(s,FBQ8,(m->rows*m->slices+3)/4,128,a,sizeof(a));
    } else if (m->slices>1) {
        // Non-Q8 latent expansions have a distinct matrix per head.
        for (int i=0;i<4;i++)
            project_gpu(s,m,x+i*m->slices*step,out+i*m->slices*m->rows,m->slices,step,NULL);
    } else if (m->type==GG_Q4_K || m->type==GG_Q5_K || m->type==GG_Q6_K) {
        FAddr a[]={data,(FAddr)x,(FAddr)out,m->rows,m->cols,4};
        int op=m->type==GG_Q4_K ? FQ4 : m->type==GG_Q5_K ? FQ5 : FQ6;
        fg_launch(s,op,(m->rows+3)/4,128,a,sizeof(a));
    } else {
        FAddr a[]={data,(FAddr)x,(FAddr)out,m->type,m->rows,m->cols,m->stride,0,0,0};
        fg_launch(s,FPROJECT,(m->rows+3)/4,128,a,sizeof(a));
    }
}

// N-activation projection for CPU prefill chunks. Only the CPU
// no-linear path is generalized (gg_dot groups over activations);
// GPU/linear callers keep the classic four-wide four_project.
//
// For a wide enough tile of activations and a supported packed format
// this runs the batched GEMM, which expands every weight once for the
// whole tile instead of once per activation group. The row split is
// handed to the same lane pool the per-row kernels use.
static void project_n(FlashState *s,const FlashMatrix *m,const float *x,float *out,int nact) {
    if (!s->gpu && !s->linear) {
        if (nact>=8 && gg_gemm_supported(m->type,m->cols)) {
            GgGemm g;
            if (gg_gemm_begin(&g,&s->gemm,m->type,m->data,m->stride,m->rows,m->cols,x,nact,out)) {
                int prof=phase_on();
                double a=prof ? phase_now() : 0;
                if (g.Yt) q_parallel(gg_gemm_pack_rows,&g);
                double b=prof ? phase_now() : 0;
                q_parallel(gg_gemm_rows,&g);
                double c=prof ? phase_now() : 0;
                if (g.Yt) q_parallel(gg_gemm_scatter_rows,&g);
                double d=prof ? phase_now() : 0;
                if (prof) {
                    phase_gemm[0]+=b-a;
                    phase_gemm[1]+=c-b;
                    phase_gemm[2]+=d-c;
                }
                gg_gemm_end(&g);
                return;
            }
        }
        Rows r={m,x,out,NULL,1,0,1,nact};
        host_rows(&r);
        return;
    }
    for (int t=0;t<nact;t++)
        project(s,m,x+(long)t*m->cols,out+(long)t*m->rows,1,0,0);
}

static void four_attention(FlashState *s,FlashTile *w,const FlashLayer *b,unsigned short *cache) {
    norm(s,w->x,&b->norm,w->h,4,2048);
    four_project(s,&b->qa,w->h,w->latent,0);
    norm(s,w->latent,&b->qn,w->latent,4,768);
    four_project(s,&b->q,w->latent,w->q,0);
    four_project(s,&b->ka,w->h,w->k,0);
    norm(s,w->k,&b->kn,w->k,4,576);
    FAddr q[]={(FAddr)(w->q+192),(FAddr)s->angles,32,80,256,1,20};
    FAddr k[]={(FAddr)(w->k+512),(FAddr)s->angles,32,4,576,1,1};
    fg_launch(s,FROPE,20,128,q,sizeof(q));
    fg_launch(s,FROPE,1,128,k,sizeof(k));
    four_project(s,&b->k,w->q,w->latent,256);

    // All four keys can be written together. Query i reads only [0,pos+i].
    FAddr store[]={(FAddr)(cache+(long)s->pos*576),(FAddr)w->k,0,4*576,4*576};
    fg_launch(s,FSTORE,9,256,store,sizeof(store));
    for (int i=0;i<4;i++)
        glm_attend(s,w->latent+i*10240,w->q+i*5120,cache,w->att+i*10240,s->pos+i+1);
    four_project(s,&b->v,w->att,w->heads,512);
    four_project(s,&b->o,w->heads,w->out,0);
    add(s,w->x,w->out,4*2048);
}

static void four_feed(FlashState *s,FlashTile *w,const FlashLayer *b) {
    norm(s,w->x,&b->ffn,w->h,4,2048);
    four_project(s,&b->gate,w->h,w->gate,0);
    four_project(s,&b->up,w->h,w->up,0);
    activate(s,w->gate,w->up,4*b->gate.rows);
    four_project(s,&b->down,w->gate,w->out,0);
    if (b->router.data) {
        for (int i=0;i<4;i++) project_gpu(s,&b->router,w->h+i*2048,w->scores+i*64,1,0,NULL);
        FAddr route[]={(FAddr)w->scores,fg_weight(s,b->bias.data),(FAddr)w->ids,(FAddr)w->prob,64,4};
        fg_launch(s,FROUTE,4,32,route,sizeof(route));
        if (!glm_gated(s,b,w->h,w->gate,w->ids,4)) {
            // Reuse the expert output buffer until the down projection.
            FAddr expand[]={(FAddr)w->experts,(FAddr)w->h,16*2048,4,0,4,2048};
            fg_launch(s,FVEC,128,256,expand,sizeof(expand));
            project_gpu(s,&b->eg,w->experts,w->gate,16,2048,w->ids);
            project_gpu(s,&b->eu,w->experts,w->up,16,2048,w->ids);
            activate(s,w->gate,w->up,16*1536);
        }
        project_gpu(s,&b->ed,w->gate,w->experts,16,1536,w->ids);
        for (int i=0;i<4;i++) {
            FAddr mix[]={(FAddr)(w->out+i*2048),(FAddr)(w->experts+i*8192),2048,2,(FAddr)(w->prob+i*4),4,1};
            fg_launch(s,FVEC,8,256,mix,sizeof(mix));
        }
    }
    add(s,w->x,w->out,4*2048);
}

// Single-position logits are dead during verification. Smaller Qwen3.5
// layouts fit up to eight prompt rows in the same four-row workspace.
typedef struct {
    float x[4*8192],h[4*8192],out[4*8192];
    float q[4*16384],k[4*4096],v[4*4096],a[4*12288];
    float scores[4*128],prob[4*8];
    int ids[4*8];
} DenseTile;
typedef char DenseFits[sizeof(DenseTile)<=sizeof(((FlashWork *)0)->logits) ? 1 : -1];

// Layer groups contain three recurrent layers followed by one KV layer.
// The main bank follows the ordinary interleaved layout. For each recurrent
// layer the other three banks are adjacent in optional verification storage.
static float *recurrent_bank(FlashState *s,int l,unsigned short *cache,int bank) {
    if (!bank) return (float *)cache;
    const FlashLayer *b=s->model->layer+l;
    int words=3*b->conv.rows+b->decay.cols*128*128;
    return s->snapshots+((l-l/4)*3+bank-1)*words;
}

static float *saved_layer(const FlashLayer *b,int l,float *state) {
    return state+(l-l/4)*(3*b->conv.rows+b->decay.cols*128*128);
}

static float *recurrent_input(FlashState *s,int l,unsigned short *cache) {
    const FlashLayer *b=s->model->layer+l;
    if (s->pos && s->pos==s->prompt_pos) return saved_layer(b,l,s->prompt_state);
    if (s->pos && s->pos==s->history_pos) return saved_layer(b,l,s->history_state);
    if (s->pos && s->pos==s->system_pos) return saved_layer(b,l,s->system_state);
    if (s->pos && s->pos==s->prefix_pos) return saved_layer(b,l,s->prefix_state);
    return recurrent_bank(s,l,cache,s->bank);
}

static void metal_state(FlashState *s,int l,unsigned short *cache,int verify,int count,
                        int history_row,FlashMetalState *state) {
    const FlashLayer *b=s->model->layer+l;
    state->history=recurrent_input(s,l,cache);
    if (verify) for (int i=0;i<3;i++) state->next[i]=recurrent_bank(s,l,cache,(s->bank+i+1)%4);
    if (history_row) state->next[history_row-1]=saved_layer(b,l,s->history_state);
    state->next[count-1]=s->save ? saved_layer(b,l,s->save) : recurrent_bank(s,l,cache,s->bank);
    // When the boundary lands on the last row, the next batch resumes
    // directly from this bank, just as it does from the history bank.
    int row=s->system_pos-s->pos;
    if (!verify && row>0 && row<=count) state->next[row-1]=saved_layer(b,l,s->system_state);
    if (!verify && s->prefix_row) state->next[s->prefix_row-1]=saved_layer(b,l,s->prefix_state);
}

static void dense_recurrent(FlashState *s,DenseTile *w,int l,unsigned short *cache,int verify,int count,int history_row) {
    const FlashLayer *b=s->model->layer+l;
    int n=b->decay.cols,h=n*128;
    float *gate=s->partial;
    if (s->metal) {
        FlashMetalState state={0};
        metal_state(s,l,cache,verify,count,history_row,&state);
        s->failed=s->metal->recurrent(b,w->h,w->out,state.history,state.next,s->pos,count,s->metal_workspace);
        return;
    }
    // The Q, K and V buffers are free on recurrent layers. Use them for
    // QKV (possibly with a gate), beta and the optional separate alpha.
    four_project(s,&b->q,w->h,w->q,0);
    if (b->z.data) four_project(s,&b->z,w->h,gate,0);
    four_project(s,&b->beta,w->h,w->k,0);
    if (b->alpha.data) four_project(s,&b->alpha,w->h,w->v,0);
    if (s->failed) return;
    float *from=recurrent_input(s,l,cache);
    for (int i=0;i<4;i++) {
        float *x=w->q+i*b->q.rows,*beta=w->k+i*b->beta.rows;
        const float *alpha=b->alpha.data ? w->v+i*n : beta+n;
        float *to=recurrent_bank(s,l,cache,(s->bank+i+1)%4);
        if (!b->z.data) {
            float *src=x+b->conv.rows;
            if (s->gpu) {
                FAddr copy[]={(FAddr)(gate+i*h),(FAddr)src,h,3,0,0,0};
                fg_launch(s,FVEC,(h+255)/256,256,copy,sizeof(copy));
            } else memcpy(gate+i*h,src,h*sizeof(float));
        }
        delta_step(s,b,x,beta,alpha,from,to,w->a+i*h,s->pos+i);
        from=to;
    }
    norm(s,w->a,&b->qn,w->a,4*n,128);
    activate(s,gate,w->a,4*h);
    four_project(s,&b->o,gate,w->out,0);
}

static void dense_attention(FlashState *s,DenseTile *w,const FlashLayer *b,unsigned short *cache,
                            const float *angles,int count) {
    const FlashShape *p=s->model->shape;
    int d=p->head,h=d*p->heads,k=d*p->kv;
    int step=p->family==FLASH_HYBRID ? 2*d : d;
    if (s->metal) s->failed=s->metal->qkv(b,w->h,w->q,w->k,w->v,count);
    else if (b->q.type==FLASH_I2_S) ternary(s,w->h,4,&b->q,w->q,&b->k,w->k,&b->v,w->v);
    else {
        four_project(s,&b->q,w->h,w->q,0);
        four_project(s,&b->k,w->h,w->k,0);
        four_project(s,&b->v,w->h,w->v,0);
    }
    if (s->failed) return;
    if (b->qb.data) for (int i=0;i<4;i++) {
        add(s,w->q+i*h,(const float *)b->qb.data,h);
        add(s,w->k+i*k,(const float *)b->kb.data,k);
        add(s,w->v+i*k,(const float *)b->vb.data,k);
    }
    if (b->qn.data) {
        norm(s,w->q,&b->qn,w->q,count*p->heads,step);
        norm(s,w->k,&b->kn,w->k,count*p->kv,d);
    }
    int adjacent=p->family==FLASH_REKA || p->family==FLASH_LLAMA3 || p->family==FLASH_FALCON;
    if (!s->gpu) {
        // Q, K, V and the output projection each read a weight row
        // once. Keep the serial rotary and causal cache operations.
        FlashWork *one=s->w;
        int start=s->pos;
        for (int i=0;i<count;i++) {
            s->pos=start+i;
            memcpy(s->angle,angles+i*p->rot,p->rot*sizeof(float));
            memcpy(one->q,w->q+i*b->q.rows,b->q.rows*sizeof(float));
            memcpy(one->k,w->k+i*k,k*sizeof(float));
            memcpy(one->v,w->v+i*k,k*sizeof(float));
            rotate(s,one->q,p->heads,step,adjacent);
            rotate(s,one->k,p->kv,d,adjacent);
            attend(s,cache);
            memcpy(w->a+i*h,one->a,h*sizeof(float));
        }
        s->pos=start;
        if (b->attn_sub.data) norm(s,w->a,&b->attn_sub,w->a,4,h);
        if (s->metal) s->failed=s->linear(b->o.type,b->o.data,NULL,1,b->o.rows,b->o.cols,w->a,w->out,count);
        else four_project(s,&b->o,w->a,w->out,0);
        return;
    }
    int half=p->rot/2;
    FAddr qr[]={(FAddr)w->q,(FAddr)s->angles,half,4*p->heads,step,adjacent,p->heads};
    FAddr kr[]={(FAddr)w->k,(FAddr)s->angles,half,4*p->kv,d,adjacent,p->kv};
    fg_launch(s,FROPE,(half*4*p->heads+127)/128,128,qr,sizeof(qr));
    fg_launch(s,FROPE,(half*4*p->kv+127)/128,128,kr,sizeof(kr));
    for (int i=0;i<4;i++)
        dense_attend(s,cache,w->q+i*b->q.rows,w->k+i*k,w->v+i*k,w->a+i*h,s->pos+i);
    if (b->attn_sub.data) norm(s,w->a,&b->attn_sub,w->a,4,h);
    four_project(s,&b->o,w->a,w->out,0);
}

static void dense_experts(FlashState *s,DenseTile *w,const FlashLayer *b) {
    int width=b->eg.cols,hidden=b->eg.rows;
    float *gate=s->partial,*up=gate+32*hidden,*tmp=up+32*hidden;
    four_project(s,&b->router,w->h,w->scores,0);
    FAddr route[]={(FAddr)w->scores,0,(FAddr)w->ids,(FAddr)w->prob,128,8};
    fg_launch(s,FROUTE,4,32,route,sizeof(route));
    FAddr expand[]={(FAddr)tmp,(FAddr)w->h,32*width,4,0,8,width};
    fg_launch(s,FVEC,(32*width+255)/256,256,expand,sizeof(expand));
    project_gpu(s,&b->eg,tmp,gate,32,width,w->ids);
    project_gpu(s,&b->eu,tmp,up,32,width,w->ids);
    activate(s,gate,up,32*hidden);
    project_gpu(s,&b->ed,gate,tmp,32,hidden,w->ids);
    for (int i=0;i<4;i++) {
        FAddr a[]={(FAddr)(w->out+i*width),(FAddr)(tmp+i*8*width),width,2,(FAddr)(w->prob+i*8),8,0};
        fg_launch(s,FVEC,(width+255)/256,256,a,sizeof(a));
    }
}

static void dense_feed(FlashState *s,DenseTile *w,const FlashLayer *b,int count) {
    if (s->metal) {
        s->failed=s->metal->feed(b,w->h,w->out,count);
        return;
    }
    int f=b->down.cols;
    float *gate=s->partial,*up=gate+4*f;
    if (b->router.data) {
        if (s->gpu) dense_experts(s,w,b);
        else for (int i=0;i<4;i++) {
            int width=s->model->shape->width;
            memcpy(s->w->h,w->h+i*width,width*sizeof(float));
            feed(s,b);
            memcpy(w->out+i*width,s->w->out,width*sizeof(float));
        }
    } else if (b->gate.data) {
        if (b->gate.type==FLASH_I2_S) ternary(s,w->h,4,&b->gate,gate,&b->up,up,NULL,NULL);
        else {
            four_project(s,&b->gate,w->h,gate,0);
            four_project(s,&b->up,w->h,up,0);
        }
        if (s->failed) return;
        if (s->model->shape->family==FLASH_GEMMA3) cf_geglu(gate,up,4*f);
        else activate(s,gate,up,4*f);
        if (b->ffn_sub.data) norm(s,gate,&b->ffn_sub,gate,4,f);
        four_project(s,&b->down,gate,w->out,0);
    } else {
        // GLM-4.6V interleaves a gate and an up row per position.
        four_project(s,&b->up,w->h,gate,0);
        if (s->failed) return;
        for (int i=0;i<4;i++) {
            float *row=gate+i*2*f;
            activate(s,row,row+f,f);
            project(s,&b->down,row,w->out+i*b->down.rows,1,0,0);
        }
    }
}

static int choose(FlashState *s,const float *scores,int *best);

// GLM-4.6V packs the image into a 12x12 grid. Subsequent text advances
// from its last rotary position while the cache retains all patch rows.
static int text_position(const FlashState *s,int pos) {
    return s->image && pos>=s->image_start+FV_TOKENS ? pos-(FV_TOKENS-12) : pos;
}

static void angles_at(const Flash *m,int pos,int j,float *angle) {
    const FlashShape *p=m->shape;
    double gain=m->yarn_gain ? m->yarn_gain : 1;
    double a=pos*(m->yarn_gain ? m->yarn_freq[j] : pow(p->base,-2.0*j/p->rot));
    if (p->family==FLASH_GEMMA3) a/=m->rope_scale;
    if (m->freqs.data) a/=((const float *)m->freqs.data)[j];
    angle[j]=gain*cos(a);
    angle[j+p->rot/2]=gain*sin(a);
}

// Keep cache layout and rollback decisions on the host. The GPU consumes
// all layer addresses in one command without a per-layer readback.
static int metal_layers(FlashState *s,DenseTile *w,const float *angles,int verify,
                        int count,int history_row,long stride,int predictions,int *pick) {
    unsigned short *cache=s->w->cache;
    FlashMetalState states[32]={0};
    for (int l=0;l<32;l++) {
        const FlashLayer *b=s->model->layer+l;
        if (b->conv.data) {
            metal_state(s,l,cache,verify,count,history_row,states+l);
            cache+=2*(3*b->conv.rows+b->decay.cols*128*128);
        } else {
            states[l].kv=cache;
            cache+=stride;
        }
    }
    return s->metal->layers(s->model,states,s->w->logits,angles,s->pos,count,s->metal_workspace,
                            verify ? w->h : s->w->h,verify ? s->tile_scores : s->w->logits,predictions,pick);
}

static int dense_verify(FlashState *s,const int *tokens,int *best,int count,int history_row,int *predict_last) {
    const Flash *m=s->model;
    const FlashShape *p=m->shape;
    int d=p->width;
    DenseTile *w=(DenseTile *)s->w->logits;
    float staging[4*8192],global[FLASH_METAL_ROWS*64],local[4*256];
    // Shared Metal stages embeddings directly in the unused logits buffer.
    float *input=s->metal_workspace ? s->w->logits : staging;
    int gemma=p->family==FLASH_GEMMA3;
    s->failed=0;
    for (int i=0;i<count;i++) {
        if (tokens[i]<0 || tokens[i]>=p->vocab) return 1;
        const unsigned char *src=m->embed.data+(long)tokens[i]*m->embed.stride;
        if (m->embed.type==GG_F32) memcpy(input+i*d,src,d*sizeof(float));
        else if (gg_unpack(src,m->embed.type,input+i*d,d)) return 1;
        if (gemma) for (int j=0;j<d;j++) input[i*d+j]*=sqrtf(d);
        for (int j=0;j<p->rot/2;j++) {
            angles_at(m,text_position(s,s->pos+i),j,(s->metal_workspace ? global : s->angle)+i*p->rot);
            if (gemma) {
                double b=(s->pos+i)*pow(m->local_base,-2.0*j/p->rot);
                local[i*p->rot+j]=cos(b);
                local[i*p->rot+j+p->rot/2]=sin(b);
            }
        }
    }
    if (s->gpu) {
        s->tile=2;
        fg_begin(s,input);
    } else if (!s->metal_workspace) {
        memcpy(global,s->angle,count*p->rot*sizeof(float));
        memcpy(w->x,input,count*d*sizeof(float));
    }
    long stride=(p->family==FLASH_GLM ? 576L : 2L*p->kv*p->head)*s->cap;
    unsigned short *cache=s->w->cache;
    if (s->metal_workspace) {
        int *pick=s->metal_pick && !s->sampling ? (best ? best : predict_last) : NULL;
        int predictions=best ? (pick || s->tile_scores ? count : 0) : predict_last!=NULL;
        if (metal_layers(s,w,global,best!=NULL,count,history_row,stride,predictions,pick)) return 1;
        if (predictions) {
            if (best && !pick && !s->sampling) for (int i=0;i<count;i++)
                if (choose(s,s->tile_scores+i*p->vocab,best+i)) return 1;
            s->pos+=count;
            return 0;
        }
    } else for (int l=0;l<p->layers;l++) {
        const FlashLayer *b=m->layer+l;
        norm(s,w->x,&b->norm,w->h,count,d);
        if (b->conv.data) dense_recurrent(s,w,l,cache,best!=NULL,count,history_row);
        else if (p->family!=FLASH_GLM) {
            s->window=gemma && (l+1)%m->period ? m->window : 0;
            dense_attention(s,w,b,cache,s->window ? local : global,count);
        } else {
            int start=s->pos;
            for (int i=0;i<4;i++) {
                s->pos=start+i;
                memcpy(s->angle,global+i*p->rot,p->rot*sizeof(float));
                memcpy(s->w->h,w->h+i*d,d*sizeof(float));
                attention(s,b,cache);
                if (s->failed) return 1;
                memcpy(w->out+i*d,s->w->out,d*sizeof(float));
            }
            s->pos=start;
        }
        if (s->failed) return 1;
        cache+=b->conv.data ? 2*(3*b->conv.rows+b->decay.cols*128*128) : stride;
        if (b->post.data) norm(s,w->out,&b->post,w->out,4,d);
        add(s,w->x,w->out,count*d);
        int fused=0;
        if (s->ffn && b->gate.data && !b->router.data) {
            LinearWeight weights[]={{b->gate.type,b->gate.data,NULL,1},
                                    {b->up.type,b->up.data,NULL,1},
                                    {b->down.type,b->down.data,NULL,1}};
            fused=s->ffn(weights,d,b->gate.rows,4,w->x,b->ffn.data,0,p->eps,gemma,w->out);
            if (fused<0) return 1;
        }
        if (!fused) {
            norm(s,w->x,&b->ffn,w->h,count,d);
            dense_feed(s,w,b,count);
            if (s->failed) return 1;
        }
        if (b->postff.data) norm(s,w->out,&b->postff,w->out,4,d);
        add(s,w->x,w->out,count*d);
    }
    // Prompt-only tiles stop before the vocabulary projection.
    if (!best) {
        s->pos+=count;
        int bad=s->gpu && fg_finish(s,NULL);
        s->tile=0;
        return bad;
    }
    norm(s,w->x,&m->final,w->h,4,d);
    if (!s->gpu) {
        // On the CPU each unpacked vocabulary row can serve all four
        // queries. Keep the low-memory and device argmax paths below.
        if (s->sampling || (s->tile_scores && !s->greedy)) {
            four_project(s,&m->out,w->h,s->tile_scores,0);
            if (s->failed) return 1;
            if (!s->sampling) for (int i=0;i<4;i++)
                if (choose(s,s->tile_scores+i*p->vocab,best+i)) return 1;
            s->pos+=4;
            return 0;
        }
        if (!s->head_skip) for (int i=0;i<4;i++) {
            const FlashMatrix *head=&m->out;
            if (s->greedy) {
                if (s->greedy(head->type,head->data,head->rows,d,w->h+i*d,best+i)) return 1;
            } else {
                project(s,head,w->h+i*d,s->partial,1,0,0);
                if (s->failed || choose(s,s->partial,best+i)) return 1;
            }
        }
        s->pos+=4;
        return 0;
    }
    four_project(s,&m->out,w->h,s->partial,0);
    s->pos+=4;
    int bad=fg_finish(s,best);
    s->tile=0;
    return bad;
}

// CPU prompt prefill in chunks of up to 256 positions: every weight
// matrix is streamed once per chunk (activations grouped through
// gg_dot4 inside project_n), instead of once per token. Restricted to
// dense single-slice layouts whose tile forms are fully batched here;
// everything else keeps the tile-4/single paths.
int flash_can_prefill_chunk(const FlashState *s) {
    if (s->gpu || s->linear || s->sampling || s->image || !s->w) return 0;
    const Flash *m=s->model;
    const FlashShape *p=m->shape;
    if (p->family!=FLASH_Q3 && p->family!=FLASH_LLAMA3 && p->family!=FLASH_GEMMA3 &&
        p->family!=FLASH_MOE)
        return 0;
    for (int l=0;l<p->layers;l++) {
        const FlashLayer *b=&m->layer[l];
        if (b->q.slices!=1 || b->k.slices!=1 || b->v.slices!=1 || b->o.slices!=1) return 0;
        if (b->router.data) {
            // Routed layers batch their experts per chunk. Only the plain
            // top-k form is handled: no shared dense branch, no bias
            // gating beyond what choose_route already implements.
            if (b->gate.data || b->up.data || b->down.data) return 0;
            if (b->router.slices!=1 || b->eg.slices<1 || b->eu.slices<1 || b->ed.slices<1)
                return 0;
            if (b->eg.slices!=b->eu.slices || b->eg.slices!=b->ed.slices) return 0;
            if (b->eg.cols!=p->width || b->eu.cols!=p->width || b->ed.rows!=p->width)
                return 0;
        } else {
            if (!b->gate.data || !b->up.data || !b->down.data) return 0;
            if (b->gate.slices!=1 || b->up.slices!=1 || b->down.slices!=1) return 0;
        }
    }
    return 1;
}

typedef struct {
    float *x,*h,*out,*q,*k,*v,*a,*gate,*up,*global,*local;
    // Routed layers only: gathered inputs, one expert's output, router
    // scores and routing weights. The routed sum lands in out(), which
    // the attention residual has just released.
    float *gather,*eout,*rscores,*rprob,*wts;
    int *rids,*cnt,*off,*cur,*toks,*rpos;
} ChunkWs;

static int chunk_ws(FlashState *s,ChunkWs *w,int nmax) {
    const Flash *m=s->model;
    const FlashShape *p=m->shape;
    long d=p->width,h=(long)p->heads*p->head,k=(long)p->kv*p->head,f=0,router=0;
    int routed=0;
    for (int l=0;l<p->layers;l++) {
        const FlashLayer *b=&m->layer[l];
        if (b->gate.rows>f) f=b->gate.rows;
        if (b->eg.rows>f) f=b->eg.rows;
        if (b->router.data) {
            routed=1;
            if (b->router.rows>router) router=b->router.rows;
        }
    }
    long count=routed ? (expert_policy.top ? expert_policy.top : 8) : 0;
    long npair=routed ? (long)nmax*count : 0;
    // Size every region explicitly, then hand out pointers in the same
    // order. A mismatch between the two is caught below rather than
    // writing past the allocation.
    long floats=0,ints=0;
    floats+=nmax*d;          // x
    floats+=nmax*d;          // h
    floats+=nmax*d;          // out
    floats+=nmax*h;          // q
    floats+=nmax*k;          // k
    floats+=nmax*k;          // v
    floats+=nmax*h;          // a
    floats+=(routed ? npair : nmax)*f; // gate
    floats+=(routed ? npair : nmax)*f; // up
    floats+=nmax*p->rot;     // global
    floats+=nmax*p->rot;     // local
    if (routed) {
        floats+=nmax*router; // rscores
        floats+=npair;       // rprob
        floats+=npair;       // wts
        floats+=npair*d;     // gather
        floats+=npair*d;     // eout
        floats+=3;           // rounding the int region to a float boundary
        ints+=npair;         // rids
        ints+=router+1;      // cnt
        ints+=router+1;      // off
        ints+=router+1;      // cur
        ints+=npair;         // toks
        ints+=npair;         // rpos
    }
    long total=floats+ints;
    if (!s->tile_ws || s->tile_ws_floats<total) {
        free(s->tile_ws);
        s->tile_ws=malloc((size_t)total*sizeof(float));
        s->tile_ws_floats=s->tile_ws ? total : 0;
        if (!s->tile_ws) return 0;
    }
    float *c=s->tile_ws;
    w->x=c; c+=nmax*d;
    w->h=c; c+=nmax*d;
    w->out=c; c+=nmax*d;
    w->q=c; c+=nmax*h;
    w->k=c; c+=nmax*k;
    w->v=c; c+=nmax*k;
    w->a=c; c+=nmax*h;
    long mul=routed ? npair : nmax;
    w->gate=c; c+=mul*f;
    w->up=c; c+=mul*f;
    w->global=c; c+=nmax*p->rot;
    w->local=c; c+=nmax*p->rot;
    w->gather=w->eout=w->rscores=w->rprob=w->wts=NULL;
    w->rids=w->cnt=w->off=w->cur=w->toks=w->rpos=NULL;
    if (routed) {
        w->rscores=c; c+=nmax*router;
        w->rprob=c; c+=npair;
        w->wts=c; c+=npair;
        w->gather=c; c+=npair*d;
        w->eout=c; c+=npair*d;
        long used=c-s->tile_ws;
        long base=(used+3)&~3L;
        // Every region must land inside the allocation. A stale count in
        // the sizing above shows up here as a clean failure instead of a
        // corrupted heap.
        if (used>floats || base+ints>total) return 0;
        int *iv=(int *)s->tile_ws+base;
        w->rids=iv; iv+=npair;
        w->cnt=iv; iv+=router+1;
        w->off=iv; iv+=router+1;
        w->cur=iv; iv+=router+1;
        w->toks=iv; iv+=npair;
        w->rpos=iv;
    }
    return 1;
}

// Serial packed projection for one routed expert on one lane. Uses the
// lane's private GEMM workspace when the expert has enough tokens, and
// the same per-row kernel the single-position path uses otherwise.
static void project_serial(FlashState *s,GgScratch *scratch,const FlashMatrix *m,
                           const float *x,float *out,int nact) {
    if (nact>=8 && gg_gemm_supported(m->type,m->cols)) {
        GgGemm g;
        if (gg_gemm_begin(&g,scratch,m->type,m->data,m->stride,m->rows,m->cols,x,nact,out)) {
            gg_gemm_pack_rows(&g,0,1);
            gg_gemm_rows(&g,0,1);
            gg_gemm_scatter_rows(&g,0,1);
            gg_gemm_end(&g);
            return;
        }
    }
    Rows r={m,x,out,NULL,1,0,1,nact};
    rows(&r,0,1);
}

typedef struct {
    FlashState *s;
    const FlashLayer *b;
    ChunkWs *w;
    int experts,width,d,next;
} MoeExperts;

static void moe_experts(void *arg,int lane,int lanes) {
    MoeExperts *j=arg;
    FlashState *s=j->s;
    const FlashLayer *b=j->b;
    ChunkWs *w=j->w;
    int d=j->d,width=j->width;
    GgScratch *scratch=&s->egemm[lane];
    for (;;) {
        int e=__atomic_fetch_add(&j->next,1,__ATOMIC_RELAXED);
        if (e>=j->experts) break;
        int m=w->cnt[e+1]-w->cnt[e];
        if (!m) continue;
        int base=w->off[e];
        float *x=w->gather+(long)base*d;
        for (int i=0;i<m;i++)
            memcpy(x+(long)i*d,w->h+(long)w->toks[base+i]*d,(size_t)d*sizeof(float));
        float *gate=w->gate+(long)base*width;
        float *up=w->up+(long)base*width;
        FlashMatrix view=b->eg;
        view.data=b->eg.data+(long)e*b->eg.rows*b->eg.stride;
        view.slices=1;
        project_serial(s,scratch,&view,x,gate,m);
        view=b->eu;
        view.data=b->eu.data+(long)e*b->eu.rows*b->eu.stride;
        view.slices=1;
        project_serial(s,scratch,&view,x,up,m);
        cf_swiglu(gate,up,m*width);
        view=b->ed;
        view.data=b->ed.data+(long)e*b->ed.rows*b->ed.stride;
        view.slices=1;
        project_serial(s,scratch,&view,gate,w->eout+(long)base*d,m);
    }
}

typedef struct {
    const float *eout,*wts;
    const int *rpos;
    float *out;
    int n,d,count;
} MoeAccum;

static void moe_accum_rows(void *arg,int lane,int lanes) {
    MoeAccum *a=arg;
    for (int t=lane;t<a->n;t+=lanes) {
        float *dst=a->out+(long)t*a->d;
        const int *pos=a->rpos+t*a->count;
        int k=0;
#ifdef __aarch64__
        // Other hosts retain the AVX or portable single-route path.
        for (;k+1<a->count;k+=2) {
            int i=pos[k],j=pos[k+1];
            cf_moe_pair(a->eout+(long)i*a->d,a->eout+(long)j*a->d,dst,
                        a->wts[i],a->wts[j],a->d,k==0);
        }
#endif
        if (!k) memset(dst,0,(size_t)a->d*sizeof(float));
        for (;k<a->count;k++) {
            int g=pos[k];
            gg_axpy(dst,a->eout+(long)g*a->d,a->wts[g],a->d);
        }
    }
}

// Routed feed-forward for a chunk of n positions. Experts are claimed
// dynamically by the lane pool, each with its own GEMM workspace, so a
// chunk of small expert batches costs one dispatch per layer instead of
// three per expert projection. The weighted routed sum is accumulated
// afterwards over query positions without races.
static void moe_chunk_ffn(FlashState *s,const FlashLayer *b,ChunkWs *ws,int n) {
    const FlashShape *p=s->model->shape;
    int d=p->width,layer=(int)(b-s->model->layer);
    int experts=b->router.rows,width=b->eg.rows;
    int count=expert_policy.top ? expert_policy.top : b->bias.data ? 4 : 8;
    if (count>8 || experts-expert_policy.masked[layer]<count) { s->failed=1; return; }
    project_n(s,&b->router,ws->h,ws->rscores,n);
    if (s->failed) return;
    const unsigned char *drop=expert_policy.masked[layer] ? expert_policy.drop[layer] : NULL;
    const float *bias=b->bias.data ? (const float *)b->bias.data : NULL;
    int *ids=ws->rids;
    float *prob=ws->rprob;
    for (int t=0;t<n;t++)
        choose_route(ws->rscores+(long)t*experts,bias,ids+t*count,prob+t*count,
                     experts,count,drop);
    // Counting sort of the (position, expert) pairs by expert.
    int *cnt=ws->cnt,*off=ws->off,*cur=ws->cur,*toks=ws->toks,*rpos=ws->rpos;
    float *wts=ws->wts;
    memset(cnt,0,(size_t)(experts+1)*sizeof(int));
    for (int i=0;i<n*count;i++) cnt[ids[i]+1]++;
    for (int e=0;e<experts;e++) cnt[e+1]+=cnt[e];
    memcpy(off,cnt,(size_t)(experts+1)*sizeof(int));
    memcpy(cur,cnt,(size_t)experts*sizeof(int));
    for (int t=0;t<n;t++) for (int k=0;k<count;k++) {
        int e=ids[t*count+k],at=cur[e]++;
        toks[at]=t;
        wts[at]=prob[t*count+k];
        rpos[t*count+k]=at;
    }
    MoeExperts job={s,b,ws,experts,width,d,0};
    q_parallel(moe_experts,&job);
    MoeAccum acc={ws->eout,ws->wts,ws->rpos,ws->out,n,d,count};
    q_parallel(moe_accum_rows,&acc);
}
int flash_prefill_chunk(FlashState *s,const int *tokens,int n) {
    const Flash *m=s->model;
    const FlashShape *p=m->shape;
    int d=p->width,h=p->heads*p->head,k=p->kv*p->head;
    int gemma=p->family==FLASH_GEMMA3;
    ChunkWs ws;
    if (n<1 || n>256 || !chunk_ws(s,&ws,256)) return 1;
    s->failed=0;
    int start=s->pos;
    for (int i=0;i<n;i++) {
        if (tokens[i]<0 || tokens[i]>=p->vocab) return 1;
        const unsigned char *src=m->embed.data+(long)tokens[i]*m->embed.stride;
        if (m->embed.type==GG_F32) memcpy(ws.x+i*d,src,d*sizeof(float));
        else if (gg_unpack(src,m->embed.type,ws.x+i*d,d)) return 1;
        if (gemma) for (int j=0;j<d;j++) ws.x[i*d+j]*=sqrtf(d);
        for (int j=0;j<p->rot/2;j++) {
            angles_at(m,start+i,j,ws.global+i*p->rot);
            if (gemma) {
                double b=(start+i)*pow(m->local_base,-2.0*j/p->rot);
                ws.local[i*p->rot+j]=cos(b);
                ws.local[i*p->rot+j+p->rot/2]=sin(b);
            }
        }
    }
    long stride=2L*p->kv*p->head*s->cap;
    FlashWork *sw=s->w;
    int prof=phase_on();
    double t0=0,t1=0,t2=0,t3=0,t4=0,t5=0;
    double tqkv=0,tattn=0,to=0,tffn=0,ttot=0;
    for (int l=0;l<p->layers;l++) {
        const FlashLayer *b=&m->layer[l];
        unsigned short *cache=s->w->cache+l*stride;
        if (prof) t0=phase_now();
        norm(s,ws.x,&b->norm,ws.h,n,d);
        s->window=gemma && (l+1)%m->period ? m->window : 0;
        project_n(s,&b->q,ws.h,ws.q,n);
        project_n(s,&b->k,ws.h,ws.k,n);
        project_n(s,&b->v,ws.h,ws.v,n);
        if (s->failed) return 1;
        if (b->qb.data) for (int i=0;i<n;i++) {
            add(s,ws.q+i*h,(const float *)b->qb.data,h);
            add(s,ws.k+i*k,(const float *)b->kb.data,k);
            add(s,ws.v+i*k,(const float *)b->vb.data,k);
        }
        if (b->qn.data) {
            norm(s,ws.q,&b->qn,ws.q,n*p->heads,p->head);
            norm(s,ws.k,&b->kn,ws.k,n*p->kv,p->head);
        }
        int adjacent=p->family==FLASH_LLAMA3;
        rotate_positions(s,ws.q,s->window ? ws.local : ws.global,n,p->heads,p->head,adjacent);
        rotate_positions(s,ws.k,s->window ? ws.local : ws.global,n,p->kv,p->head,adjacent);
        if (prof) { t1=phase_now(); tqkv+=t1-t0; }
        if (p->head<=256 && p->heads%p->kv==0 && p->heads/p->kv<=16) {
            int rowstride=2*p->kv*p->head;
            PackKv pk={p,cache,ws.k,ws.v,n,start,rowstride,k};
            q_parallel(pack_kv_rows,&pk);
            ChunkAttn ca={p,cache,ws.q,ws.a,n,start,rowstride,s->window,
                          1/sqrtf(p->family==FLASH_GEMMA3 && p->layers==62 ? p->width/p->heads : p->head)};
            q_parallel(chunk_attn_rows,&ca);
        } else {
            for (int i=0;i<n;i++) {
                s->pos=start+i;
                memcpy(sw->q,ws.q+i*h,h*sizeof(float));
                memcpy(sw->k,ws.k+i*k,k*sizeof(float));
                memcpy(sw->v,ws.v+i*k,k*sizeof(float));
                attend(s,cache);
                if (s->failed) { s->pos=start; return 1; }
                memcpy(ws.a+i*h,sw->a,h*sizeof(float));
            }
            s->pos=start;
        }
        if (prof) { t2=phase_now(); tattn+=t2-t1; }
        project_n(s,&b->o,ws.a,ws.out,n);
        if (s->failed) return 1;
        if (b->post.data) norm(s,ws.out,&b->post,ws.out,n,d);
        add(s,ws.x,ws.out,n*d);
        if (prof) { t3=phase_now(); to+=t3-t2; }
        norm(s,ws.x,&b->ffn,ws.h,n,d);
        if (b->router.data) {
            moe_chunk_ffn(s,b,&ws,n);
            if (s->failed) return 1;
        } else {
            project_n(s,&b->gate,ws.h,ws.gate,n);
            project_n(s,&b->up,ws.h,ws.up,n);
            if (s->failed) return 1;
            if (gemma) cf_geglu(ws.gate,ws.up,n*(int)b->gate.rows);
            else activate(s,ws.gate,ws.up,n*(int)b->gate.rows);
            project_n(s,&b->down,ws.gate,ws.out,n);
            if (s->failed) return 1;
        }
        if (b->postff.data) norm(s,ws.out,&b->postff,ws.out,n,d);
        add(s,ws.x,ws.out,n*d);
        if (prof) { t4=phase_now(); tffn+=t4-t3; }
    }
    if (prof) {
        ttot=tqkv+tattn+to+tffn;
        fprintf(stderr,"chunk n=%d start=%d qkv=%.3f attn=%.3f o=%.3f ffn=%.3f total=%.3f (attn %.1f%%) gemm pack=%.3f rows=%.3f scatter=%.3f\n",
                n,start,tqkv,tattn,to,tffn,ttot,100.0*tattn/ttot,
                phase_gemm[0],phase_gemm[1],phase_gemm[2]);
        phase_gemm[0]=phase_gemm[1]=phase_gemm[2]=0;
    }
    s->pos=start+n;
    return 0;
}

int flash_hidden(FlashState *s,float *out,int rows) {
    if (!out || (rows!=1 && rows!=4) || s->pos<rows) return 1;
    const float *x=rows==1 ? s->w->h : glm_tile(s) ? ((FlashTile *)s->w)->h :
                   ((DenseTile *)s->w->logits)->h;
    int n=s->model->shape->width*rows;
    if (s->gpu) return fg_read_hidden(s,x,out,n);
    memcpy(out,x,n*sizeof(float));
    return 0;
}

int flash_can_verify(const FlashState *s) {
    return s->partial && (!s->sampling || s->tile_scores) && s->cap>=4 &&
           (s->model->shape->family!=FLASH_HYBRID || s->snapshots);
}

// Each verified tile writes four consecutive states, ending in the
// original bank. The accepted prefix is always at least the anchor.
void flash_commit4(FlashState *s,int used) {
    s->pos-=4-used;
    if (s->snapshots) s->bank=(s->bank+used)%4;
}

static int tile4(FlashState *s,const int *tokens,int *best) {
    const Flash *m=s->model;
    FlashTile *w=(FlashTile *)s->w;
    float input[4*2048];
    if (!s->gpu || m->shape->family!=FLASH_GLM || s->pos+4>s->cap) return 1;
    for (int i=0;i<4;i++) {
        if (tokens[i]<0 || tokens[i]>=m->shape->vocab) return 1;
        const unsigned char *p=m->embed.data+(long)tokens[i]*m->embed.stride;
        if (m->embed.type==GG_F32) memcpy(input+2048*i,p,2048*sizeof(float));
        else if (gg_unpack(p,m->embed.type,input+2048*i,2048)) return 1;
        for (int j=0;j<32;j++) {
            double a=(s->pos+i)*pow(m->shape->base,-2.0*j/64);
            s->angle[64*i+j]=cos(a);
            s->angle[64*i+j+32]=sin(a);
        }
    }
    s->tile=1;
    fg_begin(s,input);
    for (int l=0;l<m->shape->layers;l++) {
        const FlashLayer *b=m->layer+l;
        four_attention(s,w,b,s->w->cache+(long)l*s->cap*576);
        four_feed(s,w,b);
    }
    if (best) {
        // Attention has consumed its partials. Reuse that allocation for
        // four complete vocabulary rows until the peak reduction finishes.
        norm(s,w->x,&m->final,w->h,4,2048);
        four_project(s,&m->out,w->h,s->partial,0);
    }
    s->pos+=4;
    int bad=fg_finish(s,best);
    s->tile=0;
    return bad;
}

int flash_prompt4(FlashState *s,const int *tokens) {
    if (s->pos>s->cap-4 || !flash_can_tile(s)) return 1;
    return glm_tile(s) ? tile4(s,tokens,NULL) : dense_verify(s,tokens,NULL,4,0,NULL);
}

// A prompt tile can end exactly at the prediction boundary. Only its
// last activation needs the expensive vocabulary projection.
static int prefill_impl(FlashState *s,const int *tokens,int count,int *best,int history_row) {
    // Without a shared Metal buffer, the four-row workspace fits eight rows:
    // width <= 4096, Q <= 8192, KV <= 1024, rotary width 64.
    if (!s->metal || count<1 || count>(s->metal_workspace ? FLASH_METAL_ROWS : 8) ||
        s->pos>s->cap-count ||
        history_row<0 || history_row>=count || (history_row && !s->history_state) ||
        dense_verify(s,tokens,NULL,count,history_row,best)) return 1;
    if (!best || (s->metal_workspace && s->metal_pick && !s->sampling)) return 0;
    if (!s->metal_workspace) {
        const Flash *m=s->model;
        DenseTile *w=(DenseTile *)s->w->logits;
        norm(s,w->x+(count-1)*m->shape->width,&m->final,s->w->h,1,0);
        project(s,&m->out,s->w->h,s->w->logits,1,0,0);
    }
    return s->failed || (!s->sampling && choose(s,s->w->logits,best));
}

// The caller checks flash_can_verify once per request. Never capture
// a mixed attention schedule in a graph for a uniform four-row tile.
static int verify_impl(FlashState *s,const int *tokens,int *best) {
    const FlashShape *p=s->model->shape;
    if (!best || !flash_can_verify(s) || s->pos>s->cap-4 ||
        (s->image && s->pos<s->image_start+FV_TOKENS) ||
        (s->gpu && fg_schedule(p,s->pos+1)!=fg_schedule(p,s->pos+4))) return 1;
    return glm_tile(s) ? tile4(s,tokens,best) : dense_verify(s,tokens,best,4,0,NULL);
}

static int choose(FlashState *s,const float *scores,int *best) {
    *best=0;
    for (int i=0;i<s->model->shape->vocab;i++) {
        if (!isfinite(scores[i])) return 1;
        if (scores[i]>scores[*best]) *best=i;
    }
    return 0;
}

static int step_impl(FlashState *s,int token,int *best) {
    if (s->metal_workspace && !s->image) return prefill_impl(s,&token,1,best,0);
    const Flash *m=s->model;
    const FlashShape *p=m->shape;
    FlashWork *w=s->w;
    s->failed=0;
    if (token<0 || token>=p->vocab || s->pos>=s->cap) return 1;
    const unsigned char *embed=m->embed.data+(long)token*m->embed.stride;
    float input[8192];
    float *x=s->gpu ? input : w->x;
    int patch=s->pos-s->image_start;
    int visual=s->image && patch>=0 && patch<FV_TOKENS;
    if (visual) memcpy(x,s->image+patch*FV_WIDTH,FV_WIDTH*sizeof(float));
    else if (m->embed.type==GG_F32) memcpy(x,embed,4*p->width);
    else if (gg_unpack(embed,m->embed.type,x,p->width)) return 1;
    float local[256];
    if (p->family==FLASH_GEMMA3) {
        float gain=sqrtf(p->width);
        for (int i=0;i<p->width;i++) x[i]*=gain;
    }
    for (int i=0;i<p->rot/2;i++) {
        int pos=text_position(s,s->pos);
        if (visual) pos=s->image_start+(i<8 ? 0 : i<20 ? patch/12 : patch%12);
        angles_at(m,pos,i,s->angle);
        if (p->family==FLASH_GEMMA3) {
            double b=pos*pow(m->local_base,-2.0*i/p->rot);
            local[i]=cos(b); local[i+p->rot/2]=sin(b);
        }
    }
    float global[256];
    if (p->family==FLASH_GEMMA3) memcpy(global,s->angle,4*p->rot);
    if (s->gpu) fg_begin(s,x);
    unsigned short *cache=w->cache;
    for (int l=0;l<p->layers;l++) {
        const FlashLayer *b=m->layer+l;
        if (p->family==FLASH_GEMMA3) {
            s->window=(l+1)%m->period ? m->window : 0;
            memcpy(s->angle,s->window ? local : global,4*p->rot);
        }
        norm(s,w->x,&b->norm,w->h,1,0);
        if (b->conv.data) {
            float *next=s->save ? saved_layer(b,l,s->save) : recurrent_bank(s,l,cache,s->bank);
            recurrent(s,b,recurrent_input(s,l,cache),next);
            cache+=2*(3*b->conv.rows+b->decay.cols*128*128);
        } else {
            attention(s,b,cache);
            cache+=(long)s->cap*(p->family==FLASH_GLM ? 576 : 2*p->kv*p->head);
        }
        if (s->failed) return 1;
        if (b->post.data) norm(s,w->out,&b->post,w->out,1,0);
        add(s,w->x,w->out,p->width);
        int fused=0;
        if (s->ffn && b->gate.data && !b->router.data) {
            LinearWeight weights[]={{b->gate.type,b->gate.data,NULL,1},
                                    {b->up.type,b->up.data,NULL,1},
                                    {b->down.type,b->down.data,NULL,1}};
            fused=s->ffn(weights,p->width,b->gate.rows,1,w->x,b->ffn.data,0,p->eps,
                         p->family==FLASH_GEMMA3,w->out);
            if (fused<0) return 1;
        }
        if (!fused) {
            norm(s,w->x,&b->ffn,w->h,1,0);
            feed(s,b);
            if (expert_probe && b->router.data && !s->failed && !s->gpu)
                expert_probe(s->pos,l,token,w->ids,w->prob,expert_policy.top ? expert_policy.top : b->bias.data ? 4 : 8);
        }
        if (s->failed) return 1;
        if (b->postff.data) norm(s,w->out,&b->postff,w->out,1,0);
        add(s,w->x,w->out,p->width);
#ifdef FLASH_OBSERVE
        extern int flash_observe(FlashState *,int);
        if (flash_observe(s,l)) return 1;
#endif
    }
    s->pos++;
    if (!best) return s->gpu ? fg_finish(s,NULL) : 0;
    norm(s,w->x,&m->final,w->h,1,0);
    if (s->greedy && !s->sampling)
        return s->greedy(m->out.type,m->out.data,m->out.rows,m->out.cols,w->h,best);
    project(s,&m->out,w->h,w->logits,1,0,0);
    if (s->failed) return 1;
    return s->gpu ? fg_finish(s,best) : choose(s,w->logits,best);
}

typedef struct {
    FlashMetalStats gpu;
    QPoolStats pool;
    struct timespec start;
} FlashProfile;

static void profile_begin(FlashState *s,FlashProfile *p) {
    memset(p,0,sizeof(*p));
    q_pool_profile(&p->pool);
    s->metal->profile(&p->gpu);
    clock_gettime(CLOCK_MONOTONIC,&p->start);
}

static void profile_end(FlashState *s,FlashProfile *p,const char *op,int rows) {
    struct timespec end;
    clock_gettime(CLOCK_MONOTONIC,&end);
    s->metal->profile(NULL);
    q_pool_profile(NULL);
    double wall=(end.tv_sec-p->start.tv_sec)*1e3+(end.tv_nsec-p->start.tv_nsec)*1e-6;
    FlashMetalStats *g=&p->gpu;
    QPoolStats *q=&p->pool;
    fprintf(stderr,"Flash Metal %s rows=%d pos=%d wall_ms=%.3f commands=%d dispatches=%d "
        "waits=%d wait_ms=%.3f commit_ms=%.3f timestamps=%d gpu_ms=%.3f gap_ms=%.3f "
        "view_locks=%d view_lock_ms=%.3f pool_jobs=%d pool_locks=%d pool_lock_ms=%.3f "
        "pool_waits=%d pool_wait_ms=%.3f\n",
        op,rows,s->pos,wall,g->commands,g->dispatches,g->waits,g->wait_s*1000,
        g->commit_s*1000,g->timestamps,g->gpu_s*1000,g->gap_s*1000,g->view_locks,
        g->view_s*1000,q->jobs,q->locks,q->lock_s*1000,q->waits,q->wait_s*1000);
}

int flash_step(FlashState *s,int token,int *best) {
    if (!s->metal || !s->metal->profile) return step_impl(s,token,best);
    FlashProfile p;
    profile_begin(s,&p);
    int rc=step_impl(s,token,best);
    profile_end(s,&p,"step",1);
    return rc;
}

int flash_verify4(FlashState *s,const int *tokens,int *best) {
    if (!s->metal || !s->metal->profile) return verify_impl(s,tokens,best);
    FlashProfile p;
    profile_begin(s,&p);
    int rc=verify_impl(s,tokens,best);
    profile_end(s,&p,"verify",4);
    return rc;
}

int flash_metal_prefill(FlashState *s,const int *tokens,int count,int *best,int history_row) {
    if (!s->metal || !s->metal->profile) return prefill_impl(s,tokens,count,best,history_row);
    FlashProfile p;
    profile_begin(s,&p);
    int rc=prefill_impl(s,tokens,count,best,history_row);
    profile_end(s,&p,"prefill",count);
    return rc;
}
