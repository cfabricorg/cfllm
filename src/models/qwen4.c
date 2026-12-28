// Qwen4-35B-A3B native checkpoint validation and first decoder layer.
#include "safetensors.h"
#include "../kernels/qwen4.h"
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

extern void cf_gemma_group(const float *, const float *, float *, int, float);
extern void cf_hc_silu_row(const float *, float *, int, int);
extern void cf_hc_gate_mix(const float *, const float *, float *, int);
extern float cf_dot(const float *, const float *, int);

static void widen(float *out, const char *src, int count) {
    for (int i=0; i<count; i++) {
        unsigned short word;
        memcpy(&word,src+2*i,2);
        unsigned bits=(unsigned)word<<16;
        memcpy(out+i,&bits,4);
    }
}

static void project(const float *x, Tensor *w, float *y, float *row) {
    int cols=w->shape[1];
    for (int i=0; i<w->shape[0]; i++) {
        widen(row,w->data+i*cols*2,cols);
        y[i]=cf_dot(x,row,cols);
    }
}

static int bf16(TensorFile *f, const char *name, Tensor *t, long rows, long cols) {
    if (tensor_get(f,name,t) || strcmp(t->dtype,"BF16") ||
        t->rank!=(cols ? 2 : 1) || t->shape[0]!=rows || (cols && t->shape[1]!=cols)) {
        fprintf(stderr,"Unexpected or missing BF16 tensor %s\n",name);
        return 1;
    }
    return 0;
}

#define LAYER "model.language_model.layers.0."
#define EMBED "model.language_model.embed_tokens.weight"
#define LINEAR LAYER "linear_attn."
#define MLP LAYER "mlp."

extern void cf_delta_conv(float *, const float *, float *);
extern void cf_hc_add(float *, const float *, const float *);

static int embedding(TensorFile *f, long vocab, long token, float *x) {
    Tensor emb;
    if (token<0 || token>=vocab || bf16(f,EMBED,&emb,vocab,2048)) return 1;
    widen(x,emb.data+token*4096,2048);
    for (int i=1; i<4; i++) memcpy(x+i*2048,x,8192);
    return 0;
}

static int mix_streams(TensorFile *f, const char *block, float *x, float *mix, float *injection) {
    const char *names[]={"hc_norm","input_mix_weight_down","input_mix_weight_up","block_inject_weight"};
    int rows[]={8192,256,8192,4}, cols[]={0,8192,256,8192};
    Tensor w[4];
    for (int i=0; i<4; i++) {
        char name[160];
        snprintf(name,sizeof(name),LAYER "%s_hyper_connection.%s.weight",block,names[i]);
        if (bf16(f,name,w+i,rows[i],cols[i])) return 1;
    }
    float row[8192], xn[8192], gates[8192], low[256], activated[256];
    widen(row,w[0].data,8192);
    for (int i=0; i<8192; i+=2048)
        cf_gemma_group(x+i,row+i,xn+i,2048,0.000001f);
    project(xn,w+1,low,row);
    project(xn,w+3,injection,row);
    cf_hc_silu_row(low,activated,256,4);
    project(activated,w+2,gates,row);
    cf_hc_gate_mix(xn,gates,mix,2048);
    return 0;
}

int qwen4_first_mix(TensorFile *f, long vocab, long token, float *mix, float *injection) {
    float x[8192];
    return !mix || !injection || embedding(f,vocab,token,x) ||
           mix_streams(f,"attn",x,mix,injection);
}

typedef struct {
    float history[8192*3];
    float memory[32*128*128];
} DeltaState;

static int linear_attention(TensorFile *f, DeltaState *state, float *x, float *out) {
    Tensor qkv,z,a,b,conv,log_a,bias,norm,proj;
    if (bf16(f,LINEAR "in_proj_qkv.weight",&qkv,8192,2048) ||
        bf16(f,LINEAR "in_proj_z.weight",&z,4096,2048) ||
        bf16(f,LINEAR "in_proj_a.weight",&a,32,2048) ||
        bf16(f,LINEAR "in_proj_b.weight",&b,32,2048) ||
        bf16(f,LINEAR "A_log",&log_a,32,0) ||
        bf16(f,LINEAR "dt_bias",&bias,32,0) ||
        bf16(f,LINEAR "norm.weight",&norm,128,0) ||
        bf16(f,LINEAR "out_proj.weight",&proj,2048,4096) ||
        tensor_get(f,LINEAR "conv1d.weight",&conv) || strcmp(conv.dtype,"BF16") ||
        conv.rank!=3 || conv.shape[0]!=8192 || conv.shape[1]!=1 || conv.shape[2]!=4) return 1;
    float packed[8192], gate[4096], y[4096], row[4096], filter[32768], w[128];
    float alpha[32], beta[32], log_decay[32], dt[32];
    project(x,&qkv,packed,row);
    project(x,&z,gate,row);
    project(x,&a,alpha,row);
    project(x,&b,beta,row);
    widen(filter,conv.data,32768);
    widen(w,norm.data,128);
    widen(log_decay,log_a.data,32);
    widen(dt,bias.data,32);
    cf_delta_conv(packed,filter,state->history);
    for (int h=0; h<32; h++) {
        float *q=packed+h/2*128;
        double u=alpha[h]+dt[h];
        double step=u>20 ? u : log1p(exp(u));
        float decay=exp(-exp(log_decay[h])*step);
        float rate=1.0/(1.0+exp(-beta[h]));
        cf_delta_head(q,q+2048,packed+4096+h*128,gate+h*128,w,
                      state->memory+h*16384,y+h*128,decay,rate);
    }
    project(y,&proj,out,row);
    return 0;
}

// NVFP4 uses low nibble first, one E4M3 scale per 16 weights and one
// FP32 scale for the entire matrix. Keep activations in FP32 on the CPU.
static int packed_projection(TensorFile *f, int id, const char *part, int rows,
                             int cols, float *x, float *out) {
    char key[160];
    int n=snprintf(key,sizeof(key),MLP "experts.%d.%s_proj.weight",id,part);
    Tensor w,scale,global;
    if (tensor_get(f,key,&w) || strcmp(w.dtype,"U8") || w.rank!=2 ||
        w.shape[0]!=rows || w.shape[1]!=cols/2) return 1;
    strcpy(key+n,"_scale");
    if (tensor_get(f,key,&scale) || strcmp(scale.dtype,"F8_E4M3") || scale.rank!=2 ||
        scale.shape[0]!=rows || scale.shape[1]!=cols/16) return 1;
    strcpy(key+n,"_scale_2");
    if (tensor_get(f,key,&global) || strcmp(global.dtype,"F32") || global.rank) return 1;
    float factor;
    memcpy(&factor,global.data,4);
    return qwen4_nvfp4((const unsigned char *)w.data,(const unsigned char *)scale.data,
                       factor,x,out,rows,cols);
}

static int moe(TensorFile *f, float *x, float *out) {
    Tensor router,gate,up,down,shared;
    if (tensor_get(f,MLP "gate.weight",&router) || strcmp(router.dtype,"BF16") ||
        router.rank!=2 || router.shape[0]<8 || router.shape[0]>256 || router.shape[1]!=2048 ||
        bf16(f,MLP "shared_expert.gate_proj.weight",&gate,512,2048) ||
        bf16(f,MLP "shared_expert.up_proj.weight",&up,512,2048) ||
        bf16(f,MLP "shared_expert.down_proj.weight",&down,2048,512) ||
        bf16(f,MLP "shared_expert_gate.weight",&shared,1,2048)) return 1;
    float scores[256], row[2048], a[512], b[512], hidden[512], y[2048], logit;
    project(x,&router,scores,row);
    project(x,&shared,&logit,row);
    int top[8];
    for (int i=0; i<router.shape[0]; i++) {
        int j=i<8 ? i : 8;
        while (j>0 && scores[i]>scores[top[j-1]]) {
            if (j<8) top[j]=top[j-1];
            j--;
        }
        if (j<8) top[j]=i;
    }
    double sum=0;
    for (int k=0; k<8; k++) sum+=exp(scores[top[k]]-scores[top[0]]);
    memset(out,0,2048*sizeof(float));
    for (int k=0; k<=8; k++) {
        float weight;
        if (k==8) {
            project(x,&gate,a,row);
            project(x,&up,b,row);
            weight=1.0/(1.0+exp(-logit));
        } else {
            if (packed_projection(f,top[k],"gate",512,2048,x,a) ||
                packed_projection(f,top[k],"up",512,2048,x,b)) return 1;
            weight=exp(scores[top[k]]-scores[top[0]])/sum;
        }
        cf_hc_silu_row(a,hidden,512,1);
        for (int i=0; i<512; i++) hidden[i]*=b[i];
        if (k==8) project(hidden,&down,y,row);
        else if (packed_projection(f,top[k],"down",2048,512,hidden,y)) return 1;
        for (int i=0; i<2048; i++) out[i]+=weight*y[i];
    }
    printf("router=%ld top_expert=%d ",router.shape[0],top[0]);
    return 0;
}

static int first_layer(TensorFile *f, long vocab, long token) {
    float x[8192], mix[2048], injection[4], out[2048];
    if (embedding(f,vocab,token,x) || mix_streams(f,"attn",x,mix,injection)) return 1;
    float energy=cf_dot(mix,mix,2048);
    if (!(energy>0 && energy<1e30f)) return 1;
    printf("token=%ld layer=0 attention_input[0]=%.8g squared_norm=%.8g injection[0]=%.8g\n",
           token,(double)mix[0],(double)energy,(double)injection[0]);
    DeltaState *state=calloc(1,sizeof(DeltaState));
    if (!state) return 1;
    int bad=linear_attention(f,state,mix,out);
    free(state);
    if (bad) return 1;
    cf_hc_add(x,out,injection);
    if (mix_streams(f,"mlp",x,mix,injection) || moe(f,mix,out)) return 1;
    cf_hc_add(x,out,injection);
    energy=cf_dot(x,x,8192);
    printf("layer_output_squared_norm=%.8g\n",(double)energy);
    return !(energy>0 && energy<1e30f);
}

// Keep names after releasing the index header. Each entry must be consumed exactly once.
typedef struct { char *key; int shard, seen; } Entry;
typedef struct {
    Entry *slots;
    unsigned mask;
    char files[64][128];
    int count, tensors;
} Index;

static Entry *lookup(Index *idx, const char *name) {
    unsigned h=0;
    while (*name) h=h*31+(unsigned char)*name++;
    return idx->slots+(h & idx->mask);
}

static Entry *find(Index *idx, const char *name) {
    Entry *e=lookup(idx,name);
    while (e->key && strcmp(e->key,name))
        e=idx->slots+((e-idx->slots+1)&idx->mask);
    return e;
}

static int index_map(Index *idx, Json *j) {
    size_t map=json_get(j,1,"weight_map");
    if (!json_is(j,map,'{')) return 1;
    unsigned capacity=1;
    while (capacity<j->count) capacity*=2;
    idx->mask=capacity-1;
    idx->slots=calloc(capacity,sizeof(Entry));
    if (!idx->slots) return 1;
    for (size_t i=map+1; i<j->tokens[map].next; i+=2) {
        char *name=json_string(j,i), *file=json_string(j,i+1);
        if (!name || !file || !*file || strchr(file,'/') || strlen(file)>=128) {
            free(name); free(file); return 1;
        }
        int k=0;
        while (k<idx->count && strcmp(idx->files[k],file)) k++;
        if (k==64) { free(name); free(file); return 1; }
        if (k==idx->count) strcpy(idx->files[idx->count++],file);
        free(file);
        Entry *e=find(idx,name);
        if (e->key) { free(name); return 1; }
        e->key=name;
        e->shard=k;
        idx->tensors++;
    }
    return !idx->tensors;
}

static int open_in(TensorFile *f, const char *dir, const char *name, int index) {
    char path[1200];
    snprintf(path,sizeof(path),"%s/%s",dir,name);
    return tensor_open(f,path,index);
}

static int check_shard(Index *idx, int shard, TensorFile *f, long vocab, long token) {
    Json *j=&f->json;
    for (size_t i=2; i<j->count; i=j->tokens[i+1].next) {
        char *name=json_string(j,i);
        if (!name) return 1;
        int meta=!strcmp(name,"__metadata__");
        Entry *e=find(idx,name);
        free(name);
        if (meta) continue;
        if (!e->key || e->seen || e->shard!=shard) return 1;
        e->seen=1;
    }
    Entry *emb=find(idx,EMBED);
    if (!emb->key) return 1;
    if (emb->shard==shard) return first_layer(f,vocab,token);
    return 0;
}

static int target_check(const char *dir, long vocab, long token) {
    TensorFile index;
    if (open_in(&index,dir,"model.safetensors.index.json",1)) return 1;
    Json *j=&index.json;
    long total=json_integer(j,json_get(j,json_get(j,1,"metadata"),"total_size"));
    Index idx={0};
    int bad=index_map(&idx,j);
    tensor_close(&index);
    long bytes=0, tensors=0;
    for (int i=0; !bad && i<idx.count; i++) {
        TensorFile shard;
        if (open_in(&shard,dir,idx.files[i],0)) { bad=1; break; }
        bad=check_shard(&idx,i,&shard,vocab,token);
        bytes+=shard.size-shard.base;
        tensors+=shard.count;
        tensor_close(&shard);
    }
    if (idx.slots) for (unsigned i=0; i<=idx.mask; i++) free(idx.slots[i].key);
    free(idx.slots);
    if (bad || bytes!=total || tensors!=idx.tensors) {
        fprintf(stderr,"Checkpoint does not match the Qwen4 index or layer layout\n");
        return 1;
    }
    printf("Qwen4 shards=%d tensors=%ld payload=%ld vocab=%ld\n",idx.count,tensors,bytes,vocab);
    return 0;
}

int inspect_qwen4(const char *target, const char *draft, const char *tokenizer, long token) {
    char path[1200];
    snprintf(path,sizeof(path),"%s/tokenizer.json",tokenizer);
    if (access(path,R_OK)) { perror(path); return 1; }
    TensorFile f;
    if (open_in(&f,target,"config.json",1)) return 1;
    Json *j=&f.json;
    size_t text=json_get(j,1,"text_config");
    long vocab=json_integer(j,json_get(j,text,"vocab_size"));
    char *type=json_string(j,json_get(j,text,"model_type"));
    int bad=!type || strcmp(type,"qwen4_moe_text") || token<0 || token>=vocab ||
        json_integer(j,json_get(j,text,"hidden_size"))!=2048 ||
        json_integer(j,json_get(j,text,"num_hidden_layers"))!=40 ||
        json_integer(j,json_get(j,text,"hc_count"))!=4;
    free(type);
    tensor_close(&f);
    if (bad) { fprintf(stderr,"Unsupported Qwen4 configuration or token ID\n"); return 1; }
    if (target_check(target,vocab,token) || open_in(&f,draft,"model.safetensors",0)) return 1;
    Tensor fc;
    bad=bf16(&f,"fc.weight",&fc,2048,10240);
    if (!bad) printf("DFlash2 tensors=%ld payload=%ld projection=2048x10240\n",f.count,f.size-f.base);
    tensor_close(&f);
    return bad;
}
