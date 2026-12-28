// Qwen4 DFlash2, causal GQA with two-tap dynamic grouped convolutions.
// The target owns the embedding and vocabulary head. Only target inputs
// advance the persistent draft context. The query block reuses its tail.
#include "dflash.h"
#include "../kernels/qwen4.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern float cf_dot(const float *, const float *, int);
extern void cf_hc_silu_row(const float *, float *, int, int);
enum { H=2048, K=256, B=DFLASH_STEPS+1, N=Q_CONTEXT+B };

typedef struct {
    Tensor coeff;
    float base[4*H];
} Conv;

typedef struct {
    Conv attention, mlp;
    Tensor q,k,v,o,gate,up,down;
    float input[H], post[H], qnorm[128], knorm[128];
} Block;

static struct {
    TensorFile file;
    Tensor embed, head, fc, hidden, predecessor, successor;
    float context[H], norm[H], inv[64];
    Block layer[5];
    int mask, ready;
} model;

typedef struct {
    float keys[N][K], values[N][K];
} Cache;

struct DFlash {
    int pos;
    Cache kv[5];
    float taps[DFLASH_FEATURES];
    float x[B][H], tmp[B][H], coeff[B][512];
    float *scores;
};

static void unpack(float *dst,const char *src,int n) {
    const unsigned short *w=(const unsigned short *)src;
    for (int i=0; i<n; i++) {
        union { unsigned bits; float f; } u;
        u.bits=(unsigned)w[i]<<16;
        dst[i]=u.f;
    }
}

static int weight(Tensor *t,int layer,const char *name,int rows,int cols) {
    char key[160];
    if (layer>=0) {
        snprintf(key,sizeof(key),"layers.%d.%s",layer,name);
        name=key;
    }
    if (tensor_get(&model.file,name,t) || strcmp(t->dtype,"BF16") ||
        ((unsigned long)t->data&3) || t->shape[0]!=rows) return 1;
    if (cols<0) return t->rank!=3 || t->shape[1]!=2 || t->shape[2]!=H;
    return t->rank!=(cols ? 2 : 1) || (cols && t->shape[1]!=cols);
}

static int scale(float *out,int layer,const char *name,int n) {
    Tensor t;
    if (weight(&t,layer,name,n,0)) return 1;
    unpack(out,t.data,n);
    return 0;
}

static int conv_weights(Conv *c,int layer,const char *prefix) {
    Tensor t;
    char key[128];
    snprintf(key,sizeof(key),"%s_conv.base_kernel",prefix);
    if (weight(&t,layer,key,2,-1)) return 1;
    unpack(c->base,t.data,4*H);
    snprintf(key,sizeof(key),"%s_conv.kernel_projection.weight",prefix);
    return weight(&c->coeff,layer,key,512,H);
}

static int load_weights(void) {
    if (q_shared_weights(&model.embed,&model.head) ||
        weight(&model.fc,-1,"fc.weight",H,DFLASH_FEATURES) ||
        weight(&model.hidden,-1,"candidate_selector.hidden_projection.weight",256,H) ||
        weight(&model.predecessor,-1,"candidate_selector.predecessor_codebook",q_vocab(),256) ||
        weight(&model.successor,-1,"candidate_selector.successor_codebook",q_vocab(),256) ||
        scale(model.context,-1,"hidden_norm.weight",H) ||
        scale(model.norm,-1,"norm.weight",H)) return 1;
    for (int i=0; i<5; i++) {
        Block *b=model.layer+i;
        if (conv_weights(&b->attention,i,"attention") || conv_weights(&b->mlp,i,"mlp") ||
            scale(b->input,i,"input_layernorm.weight",H) ||
            scale(b->post,i,"post_attention_layernorm.weight",H) ||
            scale(b->qnorm,i,"self_attn.q_norm.weight",128) ||
            scale(b->knorm,i,"self_attn.k_norm.weight",128) ||
            weight(&b->q,i,"self_attn.q_proj.weight",H,H) ||
            weight(&b->k,i,"self_attn.k_proj.weight",K,H) ||
            weight(&b->v,i,"self_attn.v_proj.weight",K,H) ||
            weight(&b->o,i,"self_attn.o_proj.weight",H,H) ||
            weight(&b->gate,i,"mlp.gate_proj.weight",6144,H) ||
            weight(&b->up,i,"mlp.up_proj.weight",6144,H) ||
            weight(&b->down,i,"mlp.down_proj.weight",H,6144)) return 1;
    }
    return 0;
}

static int config(Json *j) {
    size_t d=json_get(j,1,"dflash_config");
    if (!d || q_vocab()<16 || !json_is(j,json_get(j,1,"is_causal"),'t') ||
        !json_is(j,json_get(j,1,"rope_is_neox_style"),'t') ||
        json_integer(j,json_get(j,1,"sliding_window"))<N ||
        json_integer(j,json_get(j,1,"block_size"))!=B ||
        json_integer(j,json_get(j,1,"vocab_size"))!=q_vocab() ||
        json_integer(j,json_get(j,1,"draft_vocab_size"))!=q_vocab() ||
        json_integer(j,json_get(j,1,"num_hidden_layers"))!=5 ||
        json_integer(j,json_get(j,1,"hidden_size"))!=H ||
        json_integer(j,json_get(j,1,"head_dim"))!=128 ||
        json_integer(j,json_get(j,1,"num_attention_heads"))!=16 ||
        json_integer(j,json_get(j,1,"num_key_value_heads"))!=2 ||
        json_integer(j,json_get(j,1,"rope_theta"))!=10000000 ||
        json_integer(j,json_get(j,d,"block_size"))!=B ||
        json_integer(j,json_get(j,d,"conv_kernel_size"))!=2 ||
        json_integer(j,json_get(j,d,"conv_group_size"))!=16 ||
        json_integer(j,json_get(j,d,"selector_rank"))!=256 ||
        json_integer(j,json_get(j,d,"selector_top_k"))!=16) return 1;
    size_t ids=json_get(j,d,"target_layer_ids");
    if (!json_is(j,ids,'[')) return 1;
    int count=0;
    for (size_t t=json_first(j,ids); t; t=json_next(j,ids,t)) {
        if (count>=5 || json_integer(j,t)!=19+count*4) return 1;
        count++;
    }
    long mask=json_integer(j,json_get(j,d,"mask_token_id"));
    if (count!=5 || mask<0 || mask>=q_vocab()) return 1;
    model.mask=mask;
    return 0;
}

int dflash_load(const char *dir) {
    char path[1152];
    TensorFile f;
    if (!dir || strlen(dir)>=1024 || model.ready) return 1;
    snprintf(path,sizeof(path),"%s/config.json",dir);
    if (tensor_open(&f,path,1)) return 1;
    int bad=config(&f.json);
    tensor_close(&f);
    if (bad) return 1;
    snprintf(path,sizeof(path),"%s/model.safetensors",dir);
    if (tensor_open(&model.file,path,0)) return 1;
    if (load_weights()) { tensor_close(&model.file); return 1; }
    for (int i=0; i<64; i++) model.inv[i]=pow(10000000.0,-i/64.0);
    model.ready=1;
    return 0;
}

int dflash_enabled(void) { return model.ready; }

DFlash *dflash_new(void) {
    if (!model.ready) return NULL;
    DFlash *d=calloc(1,sizeof(DFlash));
    if (!d) return NULL;
    d->scores=malloc(q_vocab()*sizeof(float));
    if (!d->scores) { free(d); return NULL; }
    return d;
}

void dflash_free(DFlash *d) {
    if (d) free(d->scores);
    free(d);
}

float *dflash_taps(DFlash *d) { return d ? d->taps : NULL; }

static void norm(float *x,const float *scale,int n) {
    float a=1.0/sqrt(cf_energy(x,n)/n+1e-6);
    for (int i=0; i<n; i++) x[i]=x[i]*a*scale[i];
}

static void rope(float *x,const float *scale,int pos) {
    norm(x,scale,128);
    for (int i=0; i<64; i++) {
        float a=x[i], b=x[i+64];
        float theta=model.inv[i]*pos, c=cos(theta), s=sin(theta);
        x[i]=a*c-b*s;
        x[i+64]=b*c+a*s;
    }
}

static int store(Block *b,Cache *cache,int pos,const float *x) {
    float *key=cache->keys[pos];
    if (q_project(x,&b->k,key) || q_project(x,&b->v,cache->values[pos])) return 1;
    rope(key,b->knorm,pos);
    rope(key+128,b->knorm,pos);
    return 0;
}

int dflash_append(DFlash *d,const float *taps) {
    float x[H];
    if (!d || d->pos>=Q_CONTEXT || q_project(taps,&model.fc,x)) return 1;
    norm(x,model.context,H);
    for (int i=0; i<5; i++)
        if (store(model.layer+i,d->kv+i,d->pos,x)) return 1;
    d->pos++;
    return 0;
}

// A two-tap dynamic filter per channel, with deltas shared in groups of 16.
// Traverse backwards to leave the preceding row intact for the second tap.
static void convolve(DFlash *d,Conv *c,int rows,int side) {
    const float *base=c->base+side*2*H;
    for (int r=rows-1; r>=0; r--) {
        float *x=d->tmp[r], *a=d->coeff[r]+side*256;
        for (int j=0; j<H; j++) {
            float y=(base[j]+a[j/16])*x[j];
            if (r) y+=(base[H+j]+a[128+j/16])*d->tmp[r-1][j];
            x[j]=y;
        }
    }
}

static int attend(Block *b,Cache *cache,int pos,float *x,float *out) {
    float query[H], y[H], scores[N];
    if (store(b,cache,pos,x) || q_project(x,&b->q,query)) return 1;
    for (int h=0; h<16; h++) {
        float *q=query+128*h, *v=y+128*h;
        int offset=h/8*128;
        rope(q,b->qnorm,pos);
        float peak=-1e30f;
        for (int t=0; t<=pos; t++) {
            scores[t]=cf_dot(q,cache->keys[t]+offset,128)*0.08838834765f;
            if (scores[t]>peak) peak=scores[t];
        }
        float mass=0;
        for (int j=0; j<128; j++) v[j]=0;
        for (int t=0; t<=pos; t++) {
            float a=exp(scores[t]-peak);
            mass+=a;
            const float *row=cache->values[t]+offset;
            for (int j=0; j<128; j++) v[j]+=a*row[j];
        }
        for (int j=0; j<128; j++) v[j]/=mass;
    }
    return q_project(y,&b->o,out);
}

static int run_block(DFlash *d,int layer,int rows) {
    Block *b=model.layer+layer;
    for (int step=0; step<2; step++) {
        Conv *c=step ? &b->mlp : &b->attention;
        for (int r=0; r<rows; r++) {
            memcpy(d->tmp[r],d->x[r],H*sizeof(float));
            norm(d->tmp[r],step ? b->post : b->input,H);
            if (q_project(d->tmp[r],&c->coeff,d->coeff[r])) return 1;
        }
        convolve(d,c,rows,0);
        for (int r=0; r<rows; r++) {
            float *x=d->tmp[r];
            if (!step) {
                if (attend(b,d->kv+layer,d->pos+r,x,x)) return 1;
            } else {
                float gate[6144], up[6144], a[6144];
                if (q_project(x,&b->gate,gate) || q_project(x,&b->up,up)) return 1;
                cf_hc_silu_row(gate,a,6144,1);
                for (int j=0; j<6144; j++) a[j]*=up[j];
                if (q_project(a,&b->down,x)) return 1;
            }
        }
        convolve(d,c,rows,1);
        for (int r=0; r<rows; r++)
            for (int j=0; j<H; j++) d->x[r][j]+=d->tmp[r][j];
    }
    return 0;
}

// Evaluate just the predecessor row selected by the greedy path through
// the 16 candidates. Other rows of the 16 by 16 edge matrix are unused.
static int select_id(DFlash *d,float *x,int previous) {
    norm(x,model.norm,H);
    float h[256], pred[256];
    if (q_project(x,&model.head,d->scores) || q_project(x,&model.hidden,h)) return -1;
    int ids[16]={0};
    float logits[16];
    for (int j=0; j<16; j++) logits[j]=-1e30f;
    for (int i=0; i<q_vocab(); i++) {
        float v=d->scores[i];
        if (!(v>-1e20f && v<1e20f)) return -1;
        if (v<=logits[15]) continue;
        int j=15;
        while (j && v>logits[j-1]) {
            ids[j]=ids[j-1];
            logits[j]=logits[j-1];
            j--;
        }
        ids[j]=i;
        logits[j]=v;
    }
    unpack(pred,model.predecessor.data+previous*512,256);
    for (int i=0; i<256; i++) h[i]*=pred[i];
    int best=-1;
    float high=-1e30f;
    const unsigned short *table=(const unsigned short *)model.successor.data;
    for (int j=0; j<16; j++) {
        float score=logits[j]+cf_bf16_dot(h,table+ids[j]*256,256);
        if (score>high) { high=score; best=ids[j]; }
    }
    return best;
}

int dflash_propose(DFlash *d,int anchor,int count,int *ids) {
    if (!d || !ids || anchor<0 || anchor>=q_vocab() ||
        count<1 || count>DFLASH_STEPS || d->pos+count>Q_CONTEXT) return 1;
    unpack(d->x[0],model.embed.data+anchor*H*2,H);
    unpack(d->x[1],model.embed.data+model.mask*H*2,H);
    for (int i=2; i<=count; i++) memcpy(d->x[i],d->x[1],H*sizeof(float));
    for (int i=0; i<5; i++) if (run_block(d,i,count+1)) return 1;
    for (int i=0; i<count; i++) {
        anchor=select_id(d,d->x[i+1],anchor);
        if (anchor<0) return 1;
        ids[i]=anchor;
    }
    return 0;
}
