// Qwen4-35B-A3B native checkpoint validation and first attention input.
#include "safetensors.h"
#include <stdio.h>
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

#define HC "model.language_model.layers.0.attn_hyper_connection."
#define EMBED "model.language_model.embed_tokens.weight"
int qwen4_first_mix(TensorFile *f, long vocab, long token, float *mix, float *injection) {
    if (token<0 || token>=vocab || !mix || !injection) return 1;
    Tensor emb,norm,down,up,inject;
    if (bf16(f,EMBED,&emb,vocab,2048) || bf16(f,HC "hc_norm.weight",&norm,8192,0) ||
        bf16(f,HC "input_mix_weight_down.weight",&down,256,8192) ||
        bf16(f,HC "input_mix_weight_up.weight",&up,8192,256) ||
        bf16(f,HC "block_inject_weight.weight",&inject,4,8192)) return 1;
    float x[2048], row[8192], xn[8192], gates[8192];
    float low[256], activated[256];
    widen(x,emb.data+token*4096,2048);
    widen(row,norm.data,8192);
    for (int i=0; i<8192; i+=2048)
        cf_gemma_group(x,row+i,xn+i,2048,0.000001f);
    project(xn,&down,low,row);
    project(xn,&inject,injection,row);
    cf_hc_silu_row(low,activated,256,4);
    project(activated,&up,gates,row);
    cf_hc_gate_mix(xn,gates,mix,2048);
    return 0;
}

static int first_mix(TensorFile *f, long vocab, long token) {
    float mix[2048], injection[4];
    if (qwen4_first_mix(f,vocab,token,mix,injection)) return 1;
    float energy=cf_dot(mix,mix,2048);
    if (!(energy>0 && energy<1e30f)) return 1;
    printf("token=%ld layer=0 attention_input[0]=%.8g squared_norm=%.8g injection[0]=%.8g\n",
           token,(double)mix[0],(double)energy,(double)injection[0]);
    return 0;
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
    if (emb->shard==shard) return first_mix(f,vocab,token);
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
