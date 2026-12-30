// A2D Qwen3 0.6B. A block reads the immutable KV prefix plus all its
// own rows. A completed block must be encoded again with its final IDs.
#include "diffusion.h"
#include "qtoken.h"
#include "../kernels/linear.h"
#include "qwen4.h"
#include "../kernels/ggml.h"
#include "../kernels/ggdot.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

void cf_diff_project(const float *,const float *,float *,int,int,int,int);
typedef struct { const FlashMatrix *w; const float *x; float *y; int n; } Project;

static void band(void *arg,int lane,int lanes) {
    Project *p=arg;
    const FlashMatrix *w=p->w;
    int rows=w->rows,cols=w->cols;
    int lo=rows/4*lane/lanes*4,hi=lane+1==lanes ? rows : rows/4*(lane+1)/lanes*4;
    float temp[4*3072];
    for (int j=lo;j<hi;) {
        int size=hi-j<4 ? hi-j : 4;
        const float *weight=(const float *)w->data;
        if (w->type==GG_F32) weight+=j*cols;
        else {
            const unsigned char *src=w->data+(long)j*w->stride;
            if (p->n==1 && w->type!=GG_BF16) {
                p->y[j++]=gg_dot(src,w->type,p->x,cols);
                continue;
            }
            if (w->type!=GG_BF16 || !gg_f16_expand(src,temp,cols*size,1))
                gg_unpack(src,w->type,temp,cols*size);
            weight=temp;
        }
        int start=gg_neon_project4(weight,p->x,p->y+j,size,cols,rows,p->n) ? p->n/4*4 : 0;
        if (start<p->n)
            cf_diff_project(weight,p->x+start*cols,p->y+start*rows+j,size,cols,rows,p->n-start);
        j+=size;
    }
}

void diff_project(const FlashMatrix *w,const float *x,float *y,int n) {
    Project p={w,x,y,n};
    if ((long)n*w->cols*w->rows>=262144) q_parallel(band,&p);
    else band(&p,0,1);
}

static int bind_weight(TensorFile *file,FlashMatrix *w,int layer,const char *name,int rows,int cols) {
    char key[128];
    if (layer<0) snprintf(key,sizeof(key),"%s.weight",name);
    else snprintf(key,sizeof(key),"model.layers.%d.%s.weight",layer,name);
    Tensor t;
    if (tensor_get(file,key,&t) || strcmp(t.dtype,"BF16") || (unsigned long)t.data%4 ||
        t.rank!=(rows ? 2 : 1) || t.shape[t.rank-1]!=cols || (rows && t.shape[0]!=rows)) {
        fprintf(stderr,"Invalid A2D tensor %s\n",key);
        return 1;
    }
    *w=(FlashMatrix){(const unsigned char *)t.data,GG_BF16,cols,rows ? rows : 1,1,cols*2};
    return 0;
}

static int a2d(Diffusion *d,const char *path) {
    Flash *m=&d->model;
    char file[1200];
    if (strlen(path)>1100) return 1;
    snprintf(file,sizeof(file),"%s/config.json",path);
    TensorFile cfg;
    if (tensor_open(&cfg,file,1)) return 1;
    Json *j=&cfg.json;
    char *type=json_string(j,json_get(j,1,"model_type"));
#define DIM(name) json_integer(j,json_get(j,1,name))
    size_t eps=json_get(j,1,"rms_norm_eps");
    char *end,*act=json_string(j,json_get(j,1,"hidden_act"));
    int ok=eps && strtod(j->text+j->tokens[eps].start,&end)==1e-6 && end==j->text+j->tokens[eps].end &&
        act && !strcmp(act,"silu") && DIM("rope_theta")==1000000 && json_is(j,json_get(j,1,"rope_scaling"),'n') &&
        json_is(j,json_get(j,1,"attention_bias"),'f') && json_is(j,json_get(j,1,"use_sliding_window"),'f') &&
        type && !strcmp(type,d->causal ? "qwen3" : "a2d-qwen3") && DIM("hidden_size")==1024 &&
        DIM("num_attention_heads")==16 && DIM("num_key_value_heads")==8 &&
        DIM("num_hidden_layers")==28 && DIM("head_dim")==128 && DIM("vocab_size")==DIFF_QVOCAB &&
        DIM("intermediate_size")==3072 && DIM("eos_token_id")==151645;
#undef DIM
    free(act); free(type);
    tensor_close(&cfg);
    snprintf(file,sizeof(file),"%s/model.safetensors",path);
    if (!ok || tensor_open(&d->file,file,0)) return 1;
    m->map=d->file.data;
    m->size=d->file.size;
    m->dense=(FlashShape){"a2d-qwen3","Qwen3 A2D","qwen2",FLASH_Q3,28,1024,3072,16,8,128,
                          128,DIFF_QVOCAB,151645,1e6f,1e-6f,311};
    m->shape=&m->dense;
    if (bind_weight(&d->file,&m->embed,-1,"model.embed_tokens",DIFF_QVOCAB,1024) ||
        bind_weight(&d->file,&m->final,-1,"model.norm",0,1024)) return 1;
    if (d->file.count==310) m->out=m->embed;
    else if (d->file.count!=311 || bind_weight(&d->file,&m->out,-1,"lm_head",DIFF_QVOCAB,1024)) return 1;
    for (int l=0;l<28;l++) {
        FlashLayer *w=m->layer+l;
#define W(dst,key,r,c) if (bind_weight(&d->file,&w->dst,l,key,r,c)) return 1
        W(norm,"input_layernorm",0,1024);
        W(q,"self_attn.q_proj",2048,1024);
        W(k,"self_attn.k_proj",1024,1024);
        W(v,"self_attn.v_proj",1024,1024);
        W(qn,"self_attn.q_norm",0,128);
        W(kn,"self_attn.k_norm",0,128);
        W(o,"self_attn.o_proj",1024,2048);
        W(ffn,"post_attention_layernorm",0,1024);
        W(gate,"mlp.gate_proj",3072,1024);
        W(up,"mlp.up_proj",3072,1024);
        W(down,"mlp.down_proj",1024,3072);
#undef W
    }
    return qtoken_load(path,DIFF_QVOCAB,151643) ||
        strcmp(q_piece(151644),"<|im_start|>") || strcmp(q_piece(151645),"<|im_end|>") ||
        strcmp(q_piece(151667),"<think>") || strcmp(q_piece(151668),"</think>") ||
        (!d->causal && strcmp(q_piece(DIFF_QMASK),"<|mask|>"));
}

int diff_qwen_open(Diffusion *d,const char *path,int cuda) {
    if (gguf_magic(path)) {
        if (!d->blocked || flash_diffusion_open(&d->model,path) || !(d->tokens=ft_open(&d->model))) return 1;
    } else if (a2d(d,path)) return 1;
    d->context=d->blocked ? DIFF_CONTEXT : DIFF_TILE;
    d->dim=1024;
    d->mask=DIFF_QMASK;
    d->vocab=DIFF_QVOCAB;
    d->work=malloc((DIFF_TILE*12288+128*d->context)*sizeof(float));
    if (!d->work) return 1;
    for (int t=0;t<d->context;t++) for (int i=0;i<64;i++) {
        double angle=t*pow(1e6,-i/64.);
        d->work[128*t+i]=cos(angle);
        d->work[128*t+i+64]=sin(angle);
    }
    if (cuda) return diff_cuda_open(d,cuda);
    d->kv=malloc(2L*28*d->context*1024*sizeof(float));
    return !d->kv;
}

static void norm(const FlashMatrix *w,float *x,float *y,int n) {
    float weights[1024];
    if (w->type==GG_F32) memcpy(weights,w->data,w->cols*sizeof(float));
    else gg_unpack(w->data,w->type,weights,w->cols);
    for (int t=0;t<n;t++,x+=w->cols,y+=w->cols) {
        float ss=0;
        for (int j=0;j<w->cols;j++) ss+=x[j]*x[j];
        float inv=1/sqrtf(ss/w->cols+1e-6f);
        for (int j=0;j<w->cols;j++) y[j]=x[j]*inv*weights[j];
    }
}

static void rope(float *x,const float *angles,int n,int heads) {
    for (int t=0;t<n;t++,angles+=128) for (int h=0;h<heads;h++,x+=128)
        for (int j=0;j<64;j++) {
            float a=x[j],b=x[j+64];
            x[j]=a*angles[j]-b*angles[j+64];
            x[j+64]=a*angles[j+64]+b*angles[j];
        }
}

typedef struct { float *q,*k,*v,*y; int n,end,causal; } Context;
static void context(void *arg,int lane,int lanes) {
    Context *c=arg;
    float scores[DIFF_CONTEXT];
    for (int i=lane;i<c->n*16;i+=lanes) {
        float *q=c->q+i*128,*y=c->y+i*128;
        int offset=i%16/2*128;
        int end=c->causal ? c->end-c->n+i/16+1 : c->end;
        float peak=-3.4e38f,sum=0;
        for (int j=0;j<end;j++) {
            scores[j]=gg_f32_dot(q,c->k+j*1024+offset,128)*.08838834765f;
            if (scores[j]>peak) peak=scores[j];
        }
        memset(y,0,128*sizeof(float));
        for (int j=0;j<end;j++) {
            float a=expf(scores[j]-peak);
            sum+=a;
            gg_fmadd_into(y,c->v+j*1024+offset,1,a,128);
        }
        for (int j=0;j<128;j++) y[j]/=sum;
    }
}

int diff_qwen_forward(Diffusion *d,int pos,int n,int count) {
    Flash *m=&d->model;
    float *x=d->work+128*d->context,*a=x+1024*n,*q=a+1024*n,*mix=q+2048*n;
    float *gate=q,*up=q+3072*n;
    for (int i=0;i<n;i++)
        if (gg_unpack(m->embed.data+(long)d->ids[pos+i]*m->embed.stride,m->embed.type,x+1024*i,1024)) return 1;
    for (int l=0;l<28;l++) {
        FlashLayer *w=m->layer+l;
        float *keys=d->kv+l*2*d->context*1024,*values=keys+d->context*1024;
        float *k=keys+pos*1024;
        norm(&w->norm,x,a,n);
        diff_project(&w->q,a,q,n);
        diff_project(&w->k,a,k,n);
        diff_project(&w->v,a,values+pos*1024,n);
        norm(&w->qn,q,q,n*16);
        norm(&w->kn,k,k,n*8);
        rope(q,d->work+128*pos,n,16);
        rope(k,d->work+128*pos,n,8);
        Context c={q,keys,values,mix,n,pos+n,d->causal};
        q_parallel(context,&c);
        diff_project(&w->o,mix,a,n);
        for (int i=0;i<n*1024;i++) x[i]+=a[i];
        norm(&w->ffn,x,a,n);
        diff_project(&w->gate,a,gate,n);
        diff_project(&w->up,a,up,n);
        for (int i=0;i<n*3072;i++) gate[i]=gate[i]/(1+expf(-gate[i]))*up[i];
        diff_project(&w->down,gate,a,n);
        for (int i=0;i<n*1024;i++) x[i]+=a[i];
    }
    if (count) {
        for (int i=0;i<count;i++) memcpy(a+i*1024,x+d->positions[i]*1024,4096);
        norm(&m->final,a,d->hidden,count);
        diff_project(&m->out,d->hidden,d->logits,count);
    }
    return 0;
}


enum { DIFF_GRAPHS=6 };
typedef struct { int key; void *exec; } DiffGraph;

struct DiffCuda {
    LinearDriver driver;
    DiffGraph graph[DIFF_GRAPHS];
    int next,no_graphs;
    int seen[DIFF_GRAPHS],next_seen;
    Address weights,arena,angles,ids,kv,x,a,q,mix,logits,selected;
    Address packed,tiles[28*7+1],embed,final;
    struct { Address norm,qn,kn,ffn; } layer[28];
};

void diff_cuda_close(DiffCuda *g) {
    if (!g) return;
    if (g->arena || g->weights) cuda_diff_wait();
    for (int i=0;i<DIFF_GRAPHS;i++) cuda_diff_release(g->graph[i].exec);
    if (g->arena) g->driver.release(g->arena);
    if (g->packed) g->driver.release(g->packed);
    if (g->weights) g->driver.release(g->weights);
    free(g);
}

int diff_cuda_open(Diffusion *d,int cuda) {
    DiffCuda *g=d->gpu=calloc(1,sizeof(*g));
    Flash *m=&d->model;
    if (!g || cuda_linear_driver(&g->driver)) return 1;
    g->no_graphs=cuda!=2 || d->causal || getenv("CFLLM_NO_DIFF_GRAPH")!=NULL;
    LinearDriver *drv=&g->driver;
    int cap=d->context;
    int tile=d->blocked ? d->options.block : cap;
    int pitch=((tile+15)/16)*16;
    // Only packed activations need dedicated scratch. Until the head runs,
    // logits can hold all eight planes of the widest group (8 * 6144).
    int pack_words=3072;
    long words=cap*(128+2*28*1024)+pitch*(pack_words+2+8192+DIFF_QVOCAB+2);
    FlashMatrix *resident[28*4+2];
    Address *binding[28*4+2];
    int keep=0;
#define KEEP(host,device) resident[keep]=&(host); binding[keep++]=&(device)
    KEEP(m->embed,g->embed);
    KEEP(m->final,g->final);
    for (int l=0;l<28;l++) {
        KEEP(m->layer[l].norm,g->layer[l].norm);
        KEEP(m->layer[l].qn,g->layer[l].qn);
        KEEP(m->layer[l].kn,g->layer[l].kn);
        KEEP(m->layer[l].ffn,g->layer[l].ffn);
    }
#undef KEEP
    long size=m->size;
    if (cuda==2) {
        size=0;
        for (int i=0;i<keep;i++) size+=(long)resident[i]->stride*resident[i]->rows;
    }
    d->device_bytes=4*words+size;
    if (drv->alloc(&g->weights,size) || drv->alloc(&g->arena,4*words) ||
        cuda_diff_start(drv,g->arena)) return 1;
    g->angles=g->arena+4L*pitch*pack_words;
    g->ids=g->angles+4L*128*cap;
    g->kv=g->ids+4L*pitch*2;
    g->x=g->kv+4L*2*28*1024*cap;
    g->a=g->x+4L*pitch*1024;
    g->q=g->a+4L*pitch*1024;
    g->mix=g->q+4L*pitch*2048;
    g->logits=g->q+4L*pitch*6144;
    g->selected=g->logits+4L*pitch*DIFF_QVOCAB;
    if (drv->put(g->angles,d->work,4L*128*cap)) return 1;
    if (cuda==1) {
        for (int i=0;i<keep;i++)
            *binding[i]=g->weights+(resident[i]->data-(const unsigned char *)m->map);
        return drv->put(g->weights,m->map,m->size);
    }
    FlashMatrix *matrices[28*7+1];
    int count=0;
    for (int l=0;l<28;l++) {
        FlashLayer *w=m->layer+l;
        matrices[count++]=&w->q;
        matrices[count++]=&w->k;
        matrices[count++]=&w->v;
        matrices[count++]=&w->o;
        matrices[count++]=&w->gate;
        matrices[count++]=&w->up;
        matrices[count++]=&w->down;
    }
    matrices[count++]=&m->out;
    long bytes=0;
    for (int i=0;i<count;i++)
        bytes+=cuda_diff_bytes(matrices[i]->rows,matrices[i]->cols,matrices[i]->type);
    d->device_bytes+=bytes;
    if (drv->alloc(&g->packed,bytes)) return 1;
    Address dest=g->packed;
    for (int i=0;i<count;i++) {
        FlashMatrix *w=matrices[i];
        g->tiles[i]=dest;
        // Reuse the future embedding allocation as input staging. Each
        // upload and pack uses the same stream, including the final head.
        long length=(long)w->stride*w->rows;
        if (length>size || drv->put(g->weights,w->data,length) ||
            cuda_diff_pack(g->weights,dest,w->rows,w->cols,w->type)) return 1;
        dest+=cuda_diff_bytes(w->rows,w->cols,w->type);
    }
    dest=g->weights;
    for (int i=0;i<keep;i++) {
        long length=(long)resident[i]->stride*resident[i]->rows;
        *binding[i]=dest;
        if (drv->put(dest,resident[i]->data,length)) return 1;
        dest+=length;
    }
    return cuda_diff_wait();
}

static Address weight(Diffusion *d,FlashMatrix *w) {
    return d->gpu->weights+(w->data-(const unsigned char *)d->model.map);
}

static int compact(Diffusion *d,FlashMatrix *w,Address x,Address y,int n) {
    return d->gpu->driver.launch(w->type,weight(d,w),0,1,w->rows,w->cols,x,y,n);
}

static int reduce_planes(int op,Address p,Address y,int size) {
    Address args[]={p,y,size};
    return cuda_diff_grid(op,args,size);
}

static int point(Address dst,Address src,Address ids,int type,int op,int threads) {
    Address args[]={dst,src,ids,type,op};
    return cuda_diff_grid(DIFF_POINT,args,threads);
}

static int qkv(Diffusion *d,int l,Address k,Address v,int n) {
    DiffCuda *g=d->gpu;
    FlashLayer *w=d->model.layer+l;
    if (!g->packed) return compact(d,&w->q,g->a,g->q,n) ||
        compact(d,&w->k,g->a,k,n) || compact(d,&w->v,g->a,v,n);
    Address args[]={g->logits,g->q,g->q+4L*n*1024,k,v,n*1024};
    return cuda_diff_project(g->tiles[7*l],g->a,g->logits,4096,1024,n,w->q.type==GG_BF16,8) ||
        cuda_diff_grid(DIFF_QKV,args,n*1024);
}

static int residual(Diffusion *d,FlashMatrix *w,int index,Address x,int n) {
    DiffCuda *g=d->gpu;
    if (!g->packed) return compact(d,w,x,g->a,n) || point(g->x,g->a,0,0,1,n*1024);
    return cuda_diff_project(g->tiles[index],x,g->logits,1024,w->cols,n,w->type==GG_BF16,8) ||
        reduce_planes(DIFF_ADD,g->logits,g->x,n*1024);
}

static int swiglu(Diffusion *d,int l,int n) {
    DiffCuda *g=d->gpu;
    FlashLayer *w=d->model.layer+l;
    Address up=g->q+4L*n*3072;
    if (!g->packed) return compact(d,&w->gate,g->a,g->q,n) || compact(d,&w->up,g->a,up,n) ||
        g->driver.stage(g->q,up,g->q,3072,n,2,0);
    return cuda_diff_project(g->tiles[7*l+4],g->a,g->logits,6144,1024,n,w->gate.type==GG_BF16,8) ||
        reduce_planes(DIFF_GLU,g->logits,g->q,n*3072);
}

static int layers(Diffusion *d,int pos,int n,int count,int frozen) {
    DiffCuda *g=d->gpu;
    Flash *m=&d->model;
    int type=m->embed.type,bf=type==GG_BF16;
    Address x=g->x,a=g->a,q=g->q,angle=g->angles+4L*128*pos;
    for (int l=0;l<28;l++) {
        FlashLayer *w=m->layer+l;
        Address keys=g->kv+4L*l*2*d->context*1024,values=keys+4L*d->context*1024;
        Address k=keys+4096L*pos;
        Address rope[]={q,k,g->layer[l].qn,g->layer[l].kn,angle,n,bf};
        Address attention[]={q,keys,values,g->mix,pos+n,d->causal ? n : 0,n,frozen};
        if (cuda_diff_norm(x,g->layer[l].norm,a,n,bf) ||
            qkv(d,l,k,values+4096L*pos,n) ||
            cuda_diff_grid(DIFF_ROPE,rope,n*24*32)) return 1;
        // A prefix refresh only needs the final layer's keys and values.
        if (!count && l==27) return 0;
        if (cuda_diff_grid(DIFF_ATTEND,attention,n*16*32) ||
            residual(d,&w->o,l*7+3,g->mix,n) ||
            cuda_diff_norm(x,g->layer[l].ffn,a,n,bf) ||
            swiglu(d,l,n) || residual(d,&w->down,l*7+6,q,n)) return 1;
    }
    return 0;
}

// A denoising pass changes the tokens and the list of holes. All 28
// layers between embedding and the vocabulary head keep the same device
// pointers, rotary offset and visible prefix for a given (pos,n,frozen).
static int denoise(Diffusion *d,int pos,int n,int count,int frozen) {
    DiffCuda *g=d->gpu;
    if (g->no_graphs) return layers(d,pos,n,count,frozen);
    // A boundary pass and the later refresh can have identical offsets
    // and lengths but different attention masks.
    int key=(pos*(DIFF_TILE+1)+n)*(DIFF_TILE+1)+frozen;
    for (int i=0;i<DIFF_GRAPHS;i++) {
        DiffGraph *slot=&g->graph[i];
        if (slot->exec && slot->key==key)
            return cuda_diff_replay(slot->exec);
    }
    // A one-off prefix or single prediction does not repay capture.
    // Promote a shape on reuse, e.g. a full prefix block in later turns.
    if (count<=1 || frozen) {
        int found=0;
        for (int i=0;i<DIFF_GRAPHS;i++) if (g->seen[i]==key) found=1;
        if (!found) {
            g->seen[g->next_seen]=key;
            g->next_seen=(g->next_seen+1)%DIFF_GRAPHS;
            return layers(d,pos,n,count,frozen);
        }
    }
    if (cuda_diff_capture()) {
        // A later denoising pass may also need the last layer output.
        void *exec=cuda_diff_finish(layers(d,pos,n,1,frozen));
        if (exec) {
            DiffGraph *slot=&g->graph[g->next];
            g->next=(g->next+1)%DIFF_GRAPHS;
            cuda_diff_release(slot->exec);
            *slot=(DiffGraph){key,exec};
            return cuda_diff_replay(exec);
        }
    }
    // A failed capture never ran. Retry normally and avoid further setup.
    g->no_graphs=1;
    return layers(d,pos,n,count,frozen);
}

int diff_cuda_forward(Diffusion *d,int pos,int n,int count,int greedy,int frozen) {
    DiffCuda *g=d->gpu;
    LinearDriver *r=&g->driver;
    Flash *m=&d->model;
    int type=m->embed.type,bf=type==GG_BF16;
    Address x=g->x,a=g->a,q=g->q;
    int indices[DIFF_TILE*2];
    memcpy(indices,d->ids+pos,4*n);
    memcpy(indices+n,d->positions,4*count);
    if (r->put(g->ids,indices,4*(n+count)) ||
        point(x,g->embed,g->ids,type,0,n*1024)) return 1;
    if (denoise(d,pos,n,count,frozen)) return 1;
    if (!count) return 0;
    if (point(a,x,g->ids+4*n,0,2,count*1024) ||
        cuda_diff_norm(a,g->final,q,count,bf) ||
        (g->packed ? cuda_diff_project(g->tiles[196],q,g->logits,DIFF_QVOCAB,1024,count,bf,1)
                   : compact(d,&m->out,q,g->logits,count))) return 1;
    if (!greedy) return r->get(d->hidden,q,4096L*count) ||
        r->get(d->logits,g->logits,4L*DIFF_QVOCAB*count);
    Address args[]={g->logits,g->selected,greedy==1};
    float result[DIFF_TILE*2];
    if (cuda_diff_grid(DIFF_PICK,args,count*256) ||
        r->get(result,g->selected,8*count)) return 1;
    for (int i=0;i<count;i++) {
        float id=result[2*i],p=result[2*i+1];
        if (!(id>=0 && id<=151645 && p>0 && p<=1)) return 1;
        d->choices[i]=(DiffChoice){(int)id,d->positions[i],p};
    }
    return 0;
}
