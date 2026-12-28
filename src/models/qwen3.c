// Checked views of the two SafeTensors shards of Qwen3-8B.
#include "qwen3.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const char *names[]={"model-00001-of-00002.safetensors","model-00002-of-00002.safetensors"};

static int read_file(TensorFile *f,const char *dir,const char *name,int json) {
    char path[1200];
    int n=snprintf(path,sizeof(path),"%s/%s",dir,name);
    return n<0 || n>=sizeof(path) || tensor_open(f,path,json);
}

static int equals(Json *j,size_t token,const char *want) {
    char *s=json_string(j,token);
    int ok=s && !strcmp(s,want);
    free(s);
    return ok;
}

static int literal(Json *j,const char *name,const char *value) {
    size_t i=json_get(j,1,name);
    return i && j->tokens[i].end-j->tokens[i].start==strlen(value) &&
           !memcmp(j->text+j->tokens[i].start,value,strlen(value));
}

static int valid_config(Json *j) {
    size_t quant=json_get(j,1,"quantization_config");
    size_t types=json_get(j,1,"layer_types");
    int n=0;
    for (size_t t=json_first(j,types);t;t=json_next(j,types,t)) {
        if (!equals(j,t,"full_attention")) return 0;
        n++;
    }
    size_t eps=json_get(j,1,"rms_norm_eps");
    return n==Q3_LAYERS && equals(j,json_get(j,1,"model_type"),"qwen3") &&
        equals(j,json_get(j,quant,"quant_algo"),"NVFP4") &&
        equals(j,json_get(j,1,"hidden_act"),"silu") &&
        json_integer(j,json_get(j,1,"hidden_size"))==Q3_D &&
        json_integer(j,json_get(j,1,"intermediate_size"))==Q3_FF &&
        json_integer(j,json_get(j,1,"num_hidden_layers"))==Q3_LAYERS &&
        json_integer(j,json_get(j,1,"vocab_size"))==Q3_VOCAB &&
        json_integer(j,json_get(j,1,"head_dim"))==Q3_HEAD &&
        json_integer(j,json_get(j,1,"num_attention_heads"))==32 &&
        json_integer(j,json_get(j,1,"num_key_value_heads"))==8 &&
        json_integer(j,json_get(j,1,"max_position_embeddings"))==Q3_CONTEXT &&
        json_integer(j,json_get(j,1,"eos_token_id"))==151645 &&
        json_integer(j,json_get(j,1,"rope_theta"))==1000000 &&
        eps && strtod(j->text+j->tokens[eps].start,NULL)==1e-6 &&
        literal(j,"rope_scaling","null") && literal(j,"attention_bias","false") &&
        literal(j,"tie_word_embeddings","false") && literal(j,"use_sliding_window","false");
}

typedef struct {
    Q3Model *model;
    Json *index;
    size_t map;
    int layer,count;
} Reader;

static const void *get(Reader *r,const char *part,const char *suffix,
                       const char *dtype,int rows,int cols) {
    char key[160];
    int n=r->layer<0 ? 0 : snprintf(key,sizeof(key),"model.layers.%d.",r->layer);
    snprintf(key+n,sizeof(key)-n,"%s.%s",part,suffix);
    Json *j=r->index;
    size_t t=json_get(j,r->map,key);
    int which=equals(j,t,names[0]) ? 0 : 1;
    Tensor a;
    if ((which && !equals(j,t,names[1])) || tensor_get(&r->model->shards[which],key,&a) ||
        strcmp(a.dtype,dtype) || a.rank!=(cols ? 2 : rows ? 1 : 0) ||
        (rows && a.shape[0]!=rows) || (cols && a.shape[1]!=cols) ||
        (!strcmp(dtype,"BF16") && ((unsigned long)a.data&1))) {
        fprintf(stderr,"Missing or incompatible Qwen3 tensor: %s\n",key);
        return NULL;
    }
    r->count++;
    return a.data;
}

static float factor(Reader *r,const char *part,const char *name) {
    const void *data=get(r,part,name,"F32",0,0);
    float f=0;
    if (data) memcpy(&f,data,sizeof(f));
    return f>0 && f<1e30f ? f : 0;
}

static int linear(Reader *r,Q3Linear *w,const char *name,int rows,int cols) {
    w->rows=rows;
    w->cols=cols;
    w->packed=get(r,name,"weight","U8",rows,cols/2);
    w->scales=get(r,name,"weight_scale","F8_E4M3",rows,cols/16);
    w->factor=factor(r,name,"weight_scale_2");
    // FP32 activations and KV storage bypass the optional low-precision
    // activation and cache quantizers. Still require well-formed factors.
    return !w->packed || !w->scales || !w->factor || !factor(r,name,"input_scale");
}

static int block(Reader *r,Q3Block *b) {
    b->input=get(r,"input_layernorm","weight","BF16",Q3_D,0);
    b->post=get(r,"post_attention_layernorm","weight","BF16",Q3_D,0);
    b->qnorm=get(r,"self_attn.q_norm","weight","BF16",Q3_HEAD,0);
    b->knorm=get(r,"self_attn.k_norm","weight","BF16",Q3_HEAD,0);
    return !b->input || !b->post || !b->qnorm || !b->knorm ||
        !factor(r,"self_attn.k_proj","k_scale") || !factor(r,"self_attn.v_proj","v_scale") ||
        linear(r,&b->q,"self_attn.q_proj",Q3_D,Q3_D) ||
        linear(r,&b->k,"self_attn.k_proj",Q3_KV,Q3_D) ||
        linear(r,&b->v,"self_attn.v_proj",Q3_KV,Q3_D) ||
        linear(r,&b->o,"self_attn.o_proj",Q3_D,Q3_D) ||
        linear(r,&b->gate,"mlp.gate_proj",Q3_FF,Q3_D) ||
        linear(r,&b->up,"mlp.up_proj",Q3_FF,Q3_D) ||
        linear(r,&b->down,"mlp.down_proj",Q3_D,Q3_FF);
}

void q3_close(Q3Model *m) {
    for (int i=0;i<2;i++) tensor_close(m->shards+i);
    memset(m,0,sizeof(*m));
}

int q3_open(Q3Model *m,const char *dir) {
    memset(m,0,sizeof(*m));
    TensorFile config={0},index={0};
    Json *j=&index.json;
    int bad=1;
    if (read_file(&config,dir,"config.json",1) || !valid_config(&config.json) ||
        read_file(&index,dir,"model.safetensors.index.json",1)) goto done;
    size_t map=json_get(j,1,"weight_map");
    int entries=0;
    if (!json_is(j,map,'{')) goto done;
    for (size_t k=map+1;k<j->tokens[map].next;k=j->tokens[k+1].next) entries++;
    if (entries!=34*Q3_LAYERS+3) goto done;
    for (int i=0;i<2;i++) if (read_file(m->shards+i,dir,names[i],0)) goto done;
    if (m->shards[0].count+m->shards[1].count!=entries) goto done;
    Reader r={m,j,map,-1,0};
    m->embed=get(&r,"model.embed_tokens","weight","BF16",Q3_VOCAB,Q3_D);
    m->head=get(&r,"lm_head","weight","BF16",Q3_VOCAB,Q3_D);
    m->norm=get(&r,"model.norm","weight","BF16",Q3_D,0);
    if (!m->embed || !m->head || !m->norm) goto done;
    for (int i=0;i<Q3_LAYERS;i++) {
        r.layer=i;
        if (block(&r,m->layers+i)) goto done;
    }
    bad=r.count!=entries;
done:
    tensor_close(&config);
    tensor_close(&index);
    if (bad) {
        fprintf(stderr,"Expected a two-shard Qwen3-8B ModelOpt NVFP4 checkpoint in %s\n",dir);
        q3_close(m);
    }
    return bad;
}

int q3_inspect(const char *dir) {
    Q3Model m;
    if (q3_open(&m,dir)) return 1;
    printf("{\"model\":\"qwen3-8b\",\"weights\":\"NVFP4\",\"layers\":%d,\"tensors\":%ld,"
           "\"hidden_size\":%d,\"vocab\":%d}\n",Q3_LAYERS,m.shards[0].count+m.shards[1].count,Q3_D,Q3_VOCAB);
    q3_close(&m);
    return fflush(stdout) || ferror(stdout);
}
