// Qwen4 DFlash2, causal GQA with two-tap dynamic grouped convolutions.
// The target owns the embedding and vocabulary head. Only target inputs
// advance the persistent draft context. The query block reuses its tail.
#include "dflash.h"
#include "../kernels/qwen4.h"
#include "../kernels/cuda.h"
#include "../kernels/draft.h"
#include "../kernels/exuo.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { H=2048, K=256, B=DFLASH_STEPS+1, WINDOW=DRAFT_WINDOW, N=DRAFT_CAPACITY };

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
    float context[H], norm[H];
    Block layer[DRAFT_LAYERS];
    int mask, ready;
    float inverse[64];
} model;

typedef struct {
    float keys[N*K], values[N*K];
} Cache;

struct DFlash {
    // Keep every projection input pair-aligned relative to the allocation.
    Cache kv[DRAFT_LAYERS];
    float taps[Q_PROMPT_MAX*DFLASH_FEATURES];
    float x[B*H], tmp[B*H], coeff[B*512];
    float q[B*H], y[B*H], gate[B*6144], up[B*6144];
    int pos;
    // Positions are stored plus one so a fresh allocation starts empty.
    int position[N];
    float cosine[N][64], sine[N][64];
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
    for (int i=0; i<DRAFT_LAYERS; i++) {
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
        json_integer(j,json_get(j,1,"sliding_window"))!=WINDOW ||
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
    // The CPU selector reads one predecessor and 16 successor rows.
    tensor_sparse(&model.predecessor);
    tensor_sparse(&model.successor);
    tensor_warm(&model.fc);
    tensor_warm(&model.hidden);
    for (int i=0; i<DRAFT_LAYERS; i++) {
        Block *b=model.layer+i;
        tensor_warm(&b->attention.coeff);
        tensor_warm(&b->mlp.coeff);
        tensor_warm(&b->q);
        tensor_warm(&b->k);
        tensor_warm(&b->v);
        tensor_warm(&b->o);
        tensor_warm(&b->gate);
        tensor_warm(&b->up);
        tensor_warm(&b->down);
    }
    for (int i=0; i<64; i++) model.inverse[i]=pow(10000000.0,-i/64.0);
    model.ready=1;
    return 0;
}

int dflash_enabled(void) { return model.ready; }

// Reuse a single worker-private allocation. The next request must fill
// its own live window and rotary tags before a proposal can read them.
static _Thread_local DFlash *spare;

DFlash *dflash_new(void) {
    if (!model.ready) return NULL;
    DFlash *d=spare ? spare : malloc(sizeof(DFlash));
    spare=NULL;
    if (d) {
        // Position bounds every KV read. A zero tag forces RoPE to
        // populate that slot, and each projection writes its own rows.
        d->pos=0;
        memset(d->position,0,sizeof(d->position));
    }
    return d;
}

// Copy the committed window in at most two spans. Leave tentative
// proposals and unfilled slots out of the cached prefix.
DFlash *dflash_clone_prefix(const DFlash *src) {
    DFlash *d=dflash_new();
    if (!d) return NULL;
    d->pos=src->pos;
    int start=d->pos>WINDOW ? d->pos-WINDOW : 0;
    while (start<d->pos) {
        int slot=start%N, rows=d->pos-start;
        if (rows>N-slot) rows=N-slot;
        size_t bytes=rows*K*sizeof(float);
        for (int i=0; i<DRAFT_LAYERS; i++) {
            memcpy(d->kv[i].keys+slot*K,src->kv[i].keys+slot*K,bytes);
            memcpy(d->kv[i].values+slot*K,src->kv[i].values+slot*K,bytes);
        }
        start+=rows;
    }
    return d;
}

void dflash_free(DFlash *d) {
    if (d && q_on_cuda() && !spare) spare=d;
    else free(d);
}

float *dflash_taps(DFlash *d) { return d ? d->taps : NULL; }

static void norm(float *x,const float *scale,int n) {
    float a=1.0/sqrt(cf_energy(x,n)/n+1e-6);
    for (int i=0; i<n; i++) x[i]=x[i]*a*scale[i];
}

static void angles(DFlash *d,int pos) {
    int slot=pos%N;
    if (d->position[slot]!=pos+1) {
        for (int i=0; i<64; i++) {
            double angle=model.inverse[i]*(double)pos;
            d->cosine[slot][i]=cos(angle);
            d->sine[slot][i]=sin(angle);
        }
        d->position[slot]=pos+1;
    }
}

static void rope(DFlash *d,float *x,const float *scale,int pos) {
    norm(x,scale,128);
    angles(d,pos);
    int slot=pos%N;
    for (int i=0; i<64; i++) {
        float a=x[i], b=x[i+64];
        float c=d->cosine[slot][i], s=d->sine[slot][i];
        x[i]=a*c-b*s;
        x[i+64]=b*c+a*s;
    }
}

static int project_rows(const float *x,Tensor *w,float *out,int n) {
    Projection op={x,w,out};
    return q_projections(n,&op,1);
}

// Committed context supplies all five layers from the same input. A draft
// block supplies one layer and also needs its queries. Split at ring wrap
// so both spans are contiguous and already committed rows stay untouched.
static int store(DFlash *d,Block *b,Cache *cache,int pos,const float *x,int count,float *queries) {
    int slot=pos%N;
    if (slot+count>N) {
        int first=N-slot;
        return store(d,b,cache,pos,x,first,queries) ||
               store(d,b,cache,pos+first,x+first*H,count-first,queries ? queries+first*H : NULL);
    }
    int depth=queries ? 1 : DRAFT_LAYERS;
    Projection ops[2*DRAFT_LAYERS];
    for (int i=0; i<depth; i++) {
        ops[2*i]=(Projection){x,&b[i].k,cache[i].keys+slot*K};
        ops[2*i+1]=(Projection){x,&b[i].v,cache[i].values+slot*K};
    }
    if (queries) ops[2]=(Projection){x,&b->q,queries};
    if (q_projections(count,ops,queries ? 3 : 2*depth)) return 1;
    for (int i=0; i<depth; i++) {
        float *key=cache[i].keys+slot*K;
        for (int r=0; r<count; r++) {
            rope(d,key+r*K,b[i].knorm,pos+r);
            rope(d,key+r*K+128,b[i].knorm,pos+r);
        }
    }
    return 0;
}

// Draft KV rows are projections of target features, independent of all
// preceding draft rows. Advance the absolute RoPE position without copying
// features or launching projections for tiles outside the next live window.
float *dflash_prompt_taps(DFlash *d,int rows,int end) {
    if (!d) return NULL;
    if (end-d->pos-rows>=WINDOW) {
        d->pos+=rows;
        return NULL;
    }
    return d->taps;
}

#ifdef CFLLM_TEST
int dflash_host_filters;
#endif

static int contiguous_cuda(const DFlash *d,int rows) {
#ifdef CFLLM_TEST
    if (dflash_host_filters) return 0;
#endif
    return q_on_cuda() && d->pos%N+rows<=N;
}

static int append_rows(DFlash *d,int rows,float *taps) {
    if (contiguous_cuda(d,rows)) {
        int slot=d->pos%N;
        for (int r=0;r<rows;r++) angles(d,d->pos+r);
        CudaOutput kv[2*DRAFT_LAYERS];
        const float *norms[DRAFT_LAYERS];
        for (int i=0;i<DRAFT_LAYERS;i++) {
            Block *b=model.layer+i;
            kv[2*i]=(CudaOutput){b->k.data,d->kv[i].keys+slot*K,K,H};
            kv[2*i+1]=(CudaOutput){b->v.data,d->kv[i].values+slot*K,K,H};
            norms[i]=b->knorm;
        }
        if (cuda_draft_context(rows,taps,model.fc.data,model.context,kv,norms,
                               d->cosine[slot],d->sine[slot])) return 1;
    } else {
        if (project_rows(taps,&model.fc,d->tmp,rows)) return 1;
        for (int i=0; i<rows; i++) norm(d->tmp+i*H,model.context,H);
        if (store(d,model.layer,d->kv,d->pos,d->tmp,rows,NULL)) return 1;
    }
    d->pos+=rows;
    return 0;
}

// Group contiguous prompt features. At wraparound keep the original
// eight-token appends and split the crossing tile at the ring boundary.
int dflash_append(DFlash *d,int rows) {
    if (!d || rows<1 || (rows>Q_TILE && (rows>Q_PROMPT_MAX || rows%Q_TILE)) || d->pos>q_context-rows) return 1;
    if (rows>Q_TILE && contiguous_cuda(d,rows)) return append_rows(d,rows,d->taps);
    for (int i=0; i<rows; i+=Q_TILE)
        if (append_rows(d,rows-i>Q_TILE ? Q_TILE : rows-i,d->taps+i*DFLASH_FEATURES)) return 1;
    return 0;
}

// A two-tap dynamic filter per channel, with deltas shared in groups of 16.
// Traverse backwards to leave the preceding row intact for the second tap.
static void convolve(DFlash *d,Conv *c,int rows,int side) {
    const float *base=c->base+side*2*H;
    for (int r=rows-1; r>=0; r--) {
        float *x=d->tmp+r*H, *a=d->coeff+r*512+side*256;
        for (int j=0; j<H; j++) {
            float y=(base[j]+a[j/16])*x[j];
            if (r) y+=(base[H+j]+a[128+j/16])*d->tmp[(r-1)*H+j];
            x[j]=y;
        }
    }
}

#ifdef CFLLM_TEST

// Inspect only the rows written by this proposal. Unused ring storage
// and the temporary projection buffers need not have identical contents.
int dflash_same_block(const DFlash *a,const DFlash *b,int rows) {
    if (a->pos!=b->pos || memcmp(a->x,b->x,rows*H*sizeof(float)) ||
        memcmp(a->coeff,b->coeff,rows*512*sizeof(float))) return 0;
    for (int i=0; i<DRAFT_LAYERS; i++) {
        for (int r=0; r<rows; r++) {
            int offset=(a->pos+r)%N*K;
            if (memcmp(a->kv[i].keys+offset,b->kv[i].keys+offset,K*sizeof(float)) ||
                memcmp(a->kv[i].values+offset,b->kv[i].values+offset,K*sizeof(float))) return 0;
        }
    }
    return 1;
}
#endif

static int run_block(DFlash *d,int layer,int rows) {
    Block *b=model.layer+layer;
    for (int step=0; step<2; step++) {
        Conv *c=step ? &b->mlp : &b->attention;
        for (int r=0; r<rows; r++) {
            const float *x=d->x+r*H, *scale=step ? b->post : b->input;
            float a=1.0/sqrt(cf_energy(x,H)/H+1e-6);
            for (int j=0; j<H; j++) d->tmp[r*H+j]=x[j]*a*scale[j];
        }
        if (project_rows(d->tmp,&c->coeff,d->coeff,rows)) return 1;
        convolve(d,c,rows,0);
        if (!step) {
            Cache *kv=d->kv+layer;
            if (store(d,b,kv,d->pos,d->tmp,rows,d->q)) return 1;
            for (int r=0; r<rows; r++)
                for (int h=0; h<16; h++) rope(d,d->q+r*H+128*h,b->qnorm,d->pos+r);
            if (q_on_cuda()) {
                CudaOutput op={b->o.data,d->tmp,H,H};
                if (cuda_draft_attention(rows,d->pos,d->q,kv->keys,kv->values,NULL,&op,NULL)) return 1;
            } else {
                for (int r=0; r<rows; r++)
                    qwen4_draft_row(d->pos+r,d->q+r*H,kv->keys,kv->values,d->y+r*H);
                if (project_rows(d->y,&b->o,d->tmp,rows)) return 1;
            }
        } else if (q_on_cuda()) {
            if (cuda_draft_mlp(rows,d->tmp,b->gate.data,b->up.data,b->down.data,NULL)) return 1;
        } else {
            Projection ops[]={{d->tmp,&b->gate,d->gate},{d->tmp,&b->up,d->up}};
            if (q_projections(rows,ops,2)) return 1;
            cf_swiglu(d->gate,d->up,rows*6144);
            if (project_rows(d->gate,&b->down,d->tmp,rows)) return 1;
        }
        convolve(d,c,rows,1);
        for (int j=0; j<rows*H; j++) d->x[j]+=d->tmp[j];
    }
    return 0;
}

static int run_layers(DFlash *d,int rows,const QVocab *selection,float *scores,float *peaks) {
    // At ring wrap convolve the whole input before splitting the KV write.
    int slot=d->pos%N;
    if (!contiguous_cuda(d,rows)) {
        for (int i=0; i<DRAFT_LAYERS; i++) if (run_block(d,i,rows)) return 1;
        float *hidden=d->x+H;
        for (int i=0;i<rows-1;i++) norm(hidden+i*H,model.norm,H);
        return project_rows(hidden,&model.hidden,d->q,rows-1) ||
               q_project_head(selection,rows-1,&model.head,hidden,scores,NULL,peaks);
    }
    for (int r=0; r<rows; r++) angles(d,d->pos+r);
    CudaDraftLayer layers[DRAFT_LAYERS];
    for (int i=0; i<DRAFT_LAYERS; i++) {
        Block *b=model.layer+i;
        CudaDraftLayer layer={
            {b->attention.coeff.data,b->attention.base,d->coeff,d->x},
            {b->mlp.coeff.data,b->mlp.base,d->coeff,d->x},
            b->k.data,b->v.data,b->q.data,b->o.data,b->gate.data,b->up.data,b->down.data,
            b->input,b->post,b->qnorm,b->knorm,d->kv[i].keys,d->kv[i].values
        };
        layers[i]=layer;
    }
    CudaDraftHead head={model.norm,model.hidden.data,model.head.data,d->q,scores,peaks,
                        q_output_pages(selection),q_output_rows(selection)};
    return cuda_draft_layers(rows,d->pos,layers,d->cosine[slot],d->sine[slot],&head);
}

// A slice outside the first 16 by peak already has 16 tokens ahead
// of it. Visit the strongest slices first and stop as soon as the
// remaining peaks cannot beat our last choice. Resolve ties by row ID
// even when a stronger peak caused a later slice to be read first.
static int draft_top16(const float *scores,int vocab,const float *maxima,int *ids,float *logits) {
    int parts[16];
    int count=maxima ? head_rank(maxima,(vocab+HEAD_SLICE-1)/HEAD_SLICE,parts,16) : 1;
    for (int j=0; j<16; j++) { logits[j]=-1e30f; ids[j]=0; }
    for (int p=0; p<count; p++) {
        int begin=0,end=vocab;
        if (maxima) {
            begin=parts[p]*HEAD_SLICE;
            float peak=maxima[parts[p]];
            if (peak<logits[15] || (peak==logits[15] && begin>=ids[15])) break;
            if (end>begin+HEAD_SLICE) end=begin+HEAD_SLICE;
        }
        for (int i=begin; i<end; i++) {
            float v=scores[i];
            // The CUDA peak reduction already rejects invalid scores.
            if (!maxima && !(v>-1e20f && v<1e20f)) return -1;
            if (v<logits[15]) continue;
            if (v==logits[15] && i>=ids[15]) continue;
            int j=15;
            while (j && (v>logits[j-1] || (v==logits[j-1] && i<ids[j-1]))) {
                ids[j]=ids[j-1];
                logits[j]=logits[j-1];
                j--;
            }
            ids[j]=i;
            logits[j]=v;
        }
    }
    return 0;
}

#ifdef CFLLM_TEST
int dflash_test_top16(const float *scores,int vocab,const float *maxima,int *ids,float *logits) {
    return draft_top16(scores,vocab,maxima,ids,logits);
}
#endif

// Evaluate just the predecessor row selected by the greedy path through
// the 16 candidates. Other rows of the 16 by 16 edge matrix are unused.
static int select_id(const QVocab *selection,const float *scores,float *h,int previous,const float *maxima,float *corrected) {
    float pred[256];
    int ids[16];
    float logits[16];
    if (draft_top16(scores,q_output_rows(selection),maxima,ids,logits)) return -1;
    unpack(pred,model.predecessor.data+previous*512,256);
    for (int i=0; i<256; i++) h[i]*=pred[i];
    int best=-1;
    float high=-1e30f;
    const unsigned short *table=(const unsigned short *)model.successor.data;
    for (int j=0; j<16; j++) {
        int token=q_output_token(selection,ids[j]);
        float score=logits[j]+cf_bf16_dot(h,table+token*256,256);
        corrected[j]=score;
        if (score>high) { high=score; best=token; }
    }
    return best;
}

int dflash_propose(DFlash *d,const QVocab *selection,int anchor,int count,int *ids,float *scores,int *wide) {
    if (!d || !ids || !scores || !wide || anchor<0 || anchor>=q_vocab() ||
        count<1 || count>DFLASH_STEPS || d->pos+count>q_context) return 1;
    unpack(d->x,model.embed.data+anchor*H*2,H);
    unpack(d->x+H,model.embed.data+model.mask*H*2,H);
    for (int i=2; i<=count; i++) memcpy(d->x+i*H,d->x+H,H*sizeof(float));
    // Reuse the target's logit storage for all seven proposals.
    float peaks[Q_TILE*HEAD_PARTS];
    int gpu=q_on_cuda();
    int rows=q_output_rows(selection);
    if (run_layers(d,count+1,selection,scores,gpu ? peaks : NULL)) return 1;
    float corrected[DFLASH_STEPS*16];
    for (int j=0; j<count; j++) {
        anchor=select_id(selection,scores+j*rows,d->q+j*256,anchor,gpu ? peaks+j*HEAD_PARTS : NULL,corrected+j*16);
        if (anchor<0) return 1;
        ids[j]=anchor;
    }
    *wide=gpu && count>=4 && cf_dflash_wide(corrected,q_has_tiles());
    return 0;
}
